"""Check that a staged engine folder loads on its own.

    python3 packaging/check_engine_links.py <engine-dir>
    python3 packaging/check_engine_links.py --own-name <library>

Windows bundles (baseRT.dll beside basert.exe) have no symlinks or recorded
names: their check is only that every DLL of ours a file imports, directly or
delay-loaded, is in the folder (Windows matches DLL names without case).

Wheels and npm tarballs cannot carry symlinks, so stage-engine.sh ships the
engine library as real files: under the name the bindings load
(libbaseRT.dylib / libbaseRT.so), and under the name the library records for
itself (its install name, @rpath/libbaseRT.0.dylib, or its SONAME,
libbaseRT.so.0), which is what a program linked against it asks for at run
time. Every other libbaseRT name is dropped. This fails, naming each, if

* any Mach-O or ELF file in the folder needs a library of ours the folder
  does not hold: a libbaseRT of any name, or on macOS anything loaded through
  @rpath, @loader_path or @executable_path; or
* a library in the folder records a name for itself the folder does not
  hold, so a program linked against it after installation (a Rust or C
  consumer pointed at the folder with BASERT_LIB_DIR) would build and then
  not start.

System libraries (libSystem, libcuda, libcublas) are the machine's to
provide. --own-name prints the name a library records for itself (nothing if
it records none); stage-engine.sh uses it to place that copy.

The load commands are read from the files themselves, not through otool or
ldd, so one runner checks both platforms' bundles.
"""

from __future__ import annotations

import struct
import sys
from pathlib import Path

MH_MAGIC_64 = 0xFEEDFACF
# LC_LOAD_DYLIB, LC_LOAD_WEAK_DYLIB, LC_REEXPORT_DYLIB, LC_LAZY_LOAD_DYLIB,
# LC_LOAD_UPWARD_DYLIB: what a file needs. LC_ID_DYLIB is a library's own name.
MACHO_LOADS = {0xC, 0x80000018, 0x8000001F, 0x20, 0x80000023}
LC_ID_DYLIB = 0xD
ELF_MAGIC = b"\x7fELF"
PT_LOAD, PT_DYNAMIC = 1, 2
DT_NULL, DT_NEEDED, DT_STRTAB, DT_SONAME = 0, 1, 5, 14


def _cstr(data: bytes, off: int) -> str:
    return data[off : data.index(b"\0", off)].decode()


def macho_names(data: bytes) -> tuple[list[str], str | None]:
    """(the libraries a Mach-O file loads, its own install name or None)."""
    ncmds = struct.unpack_from("<I", data, 16)[0]
    deps, own, off = [], None, 32
    for _ in range(ncmds):
        cmd, size = struct.unpack_from("<II", data, off)
        if cmd in MACHO_LOADS or cmd == LC_ID_DYLIB:
            name = _cstr(data, off + struct.unpack_from("<I", data, off + 8)[0])
            if cmd == LC_ID_DYLIB:
                own = name
            else:
                deps.append(name)
        off += size
    return deps, own


def elf_names(data: bytes) -> tuple[list[str], str | None]:
    """(an ELF file's DT_NEEDED libraries, its DT_SONAME or None)."""
    if data[4] != 2 or data[5] != 1:
        raise ValueError("not a 64-bit little-endian ELF")
    phoff = struct.unpack_from("<Q", data, 0x20)[0]
    phentsize, phnum = struct.unpack_from("<HH", data, 0x36)
    loads, dynamic = [], None
    for i in range(phnum):
        p_type, _, p_offset, p_vaddr, _, p_filesz = struct.unpack_from("<IIQQQQ", data, phoff + i * phentsize)
        if p_type == PT_LOAD:
            loads.append((p_vaddr, p_offset, p_filesz))
        elif p_type == PT_DYNAMIC:
            dynamic = (p_offset, p_filesz)
    if dynamic is None:
        return [], None  # statically linked
    needed, soname, strtab = [], None, None
    for off in range(dynamic[0], dynamic[0] + dynamic[1], 16):
        tag, val = struct.unpack_from("<qQ", data, off)
        if tag == DT_NULL:
            break
        if tag == DT_NEEDED:
            needed.append(val)
        elif tag == DT_SONAME:
            soname = val
        elif tag == DT_STRTAB:
            strtab = val
    if not needed and soname is None:
        return [], None
    # DT_STRTAB is an address; the segment that maps it gives its file offset.
    base = next((off + strtab - vaddr for vaddr, off, size in loads if vaddr <= strtab < vaddr + size), None)
    if base is None:
        raise ValueError("DT_STRTAB is outside every PT_LOAD segment")
    return [_cstr(data, base + n) for n in needed], None if soname is None else _cstr(data, base + soname)


def is_pe(data: bytes) -> bool:
    """A Windows program or DLL: the MZ stub, then the PE signature it points at."""
    if len(data) < 0x40 or data[:2] != b"MZ":
        return False
    pe = struct.unpack_from("<I", data, 0x3C)[0]
    return data[pe : pe + 4] == b"PE\0\0"


def pe_machine(data: bytes) -> int:
    """The COFF header's Machine field (0x8664: x86-64)."""
    return struct.unpack_from("<H", data, struct.unpack_from("<I", data, 0x3C)[0] + 4)[0]


def pe_names(data: bytes) -> tuple[list[str], None]:
    """(the DLLs a PE file imports, directly or delay-loaded; None: Windows
    records no name a program asks for in place of the file's)."""
    coff = struct.unpack_from("<I", data, 0x3C)[0] + 4
    nsec, opt_size = struct.unpack_from("<H", data, coff + 2)[0], struct.unpack_from("<H", data, coff + 16)[0]
    opt = coff + 20
    plus = struct.unpack_from("<H", data, opt)[0] == 0x20B  # PE32+ (64-bit), else PE32
    ndirs = struct.unpack_from("<I", data, opt + (108 if plus else 92))[0]
    dirs = opt + (112 if plus else 96)
    sections = []
    for i in range(nsec):
        sec = opt + opt_size + 40 * i
        vsize, va, rawsize, raw = struct.unpack_from("<IIII", data, sec + 8)
        sections.append((va, max(vsize, rawsize), raw))

    def at(rva: int) -> int:
        for va, size, raw in sections:
            if va <= rva < va + size:
                return raw + rva - va
        raise ValueError(f"RVA {rva:#x} is outside every section")

    def directory(index: int) -> tuple[int, int]:
        return struct.unpack_from("<II", data, dirs + 8 * index) if index < ndirs else (0, 0)

    names = []
    # The import directory (1): 20-byte descriptors, the DLL name's RVA at +12;
    # the delay-load directory (13): 32-byte descriptors, the name at +4.
    for index, step, name_at in ((1, 20, 12), (13, 32, 4)):
        rva, size = directory(index)
        if not rva:
            continue
        off = at(rva)
        while True:
            desc = data[off : off + step]
            if len(desc) < step or not any(desc):
                break
            names.append(_cstr(data, at(struct.unpack_from("<I", desc, name_at)[0])))
            off += step
    return names, None


def link_names(f: Path) -> tuple[list[str], str | None] | None:
    """What a Mach-O, ELF or PE file loads and the name it records for itself; None for any other file."""
    data = f.read_bytes()
    if len(data) >= 32 and struct.unpack_from("<I", data)[0] == MH_MAGIC_64:
        return macho_names(data)
    if data[:4] == ELF_MAGIC:
        return elf_names(data)
    if is_pe(data):
        return pe_names(data)
    return None


def ours(dep: str) -> bool:
    name = dep.rsplit("/", 1)[-1]
    return name.startswith("libbaseRT") or dep.startswith("@") or (name.lower().startswith("basert") and name.lower().endswith(".dll"))


def present(engine: Path, name: str) -> bool:
    """`name` is in the folder; a DLL's name matched without case, as Windows does."""
    if (engine / name).is_file():
        return True
    return name.lower().endswith(".dll") and any(f.name.lower() == name.lower() and f.is_file() for f in engine.iterdir())


def missing_links(engine: Path) -> list[tuple[str, str]]:
    """(file, library) for each library of ours a file needs that `engine` lacks."""
    missing = []
    for f in sorted(engine.iterdir()):
        if not f.is_file() or f.is_symlink():
            continue
        names = link_names(f)
        for dep in names[0] if names else []:
            name = dep.rsplit("/", 1)[-1]
            if ours(dep) and not present(engine, name):
                missing.append((f.name, name))
    return missing


def missing_own_names(engine: Path) -> list[tuple[str, str]]:
    """(library, name) for each library of ours whose own recorded name `engine` lacks."""
    missing = []
    for f in sorted(engine.iterdir()):
        if not f.is_file() or f.is_symlink():
            continue
        names = link_names(f)
        own = names[1] if names else None
        if own is not None and ours(own) and not (engine / own.rsplit("/", 1)[-1]).is_file():
            missing.append((f.name, own.rsplit("/", 1)[-1]))
    return missing


def main() -> None:
    if len(sys.argv) == 3 and sys.argv[1] == "--own-name":
        names = link_names(Path(sys.argv[2]))
        if names and names[1]:
            print(names[1].rsplit("/", 1)[-1])
        return
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    engine = Path(sys.argv[1])
    missing = missing_links(engine)
    for f, name in missing:
        print(f"{engine}: {f} needs {name}, which is not in the folder", file=sys.stderr)
    unnamed = missing_own_names(engine)
    for f, name in unnamed:
        print(f"{engine}: {f} calls itself {name}, which is not in the folder: a program linked against it would not start", file=sys.stderr)
    if missing or unnamed:
        sys.exit(1)


if __name__ == "__main__":
    main()
