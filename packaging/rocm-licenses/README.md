Licenses ROCm does not install, for the parts of the ROCm runtime the Linux
ROCm bundle carries in rocm/lib (.github/scripts/bundle_rocm_runtime.py copies
them into rocm/licenses beside AMD's own, which come from the ROCm install's
share/doc). Only the texts a license asks to go with a library are here:
zlib's, xz's and bzip2's ask for none (see the table).

AMD builds ROCm 10 with TheRock (https://github.com/ROCm/TheRock), which
carries its own copies of the system libraries it needs, renamed
librocm_sysdeps_* so they never meet the system's (third-party/sysdeps in
TheRock), and its own LLVM (https://github.com/ROCm/llvm-project).

| Library in rocm/lib | Project | License | File here |
|---|---|---|---|
| llvm/lib/libLLVM, libclang-cpp | LLVM | Apache-2.0 WITH LLVM-exception | LLVM-LICENSE.txt |
| librocm_kpack | rocm-kpack (ROCm/rocm-systems, shared/kpack) | MIT | rocm-kpack-LICENSE.txt |
| rocm_sysdeps/lib/librocm_sysdeps_drm, _drm_amdgpu | libdrm | MIT (Expat) | libdrm-copyright.txt |
| rocm_sysdeps/lib/librocm_sysdeps_numa | numactl (libnuma) | LGPL-2.1 | numactl-LGPL-2.1.txt |
| rocm_sysdeps/lib/librocm_sysdeps_elf | elfutils (libelf) | LGPL-3.0-or-later or GPL-2.0-or-later; carried under LGPL-3.0, which is GPL-3.0 plus additional permissions | elfutils-copyright.txt, LGPL-3.0.txt, GPL-3.0.txt |
| rocm_sysdeps/lib/librocm_sysdeps_zstd | zstd 1.5.7 | BSD-3-Clause | zstd-LICENSE.txt |
| rocm_sysdeps/lib/librocm_sysdeps_z | zlib 1.3.2 | Zlib: its notice may not be removed from a source distribution; nothing asked of a binary | none |
| rocm_sysdeps/lib/librocm_sysdeps_liblzma | xz 5.8.1 | 0BSD: no notice asked | none |
| rocm_sysdeps/lib/librocm_sysdeps_bz2 | bzip2 1.0.8 | bzip2 (BSD-style): its notice with source; an acknowledgment with a binary "appreciated but not required" | none |

The versions given are what the libraries in ROCm 10.0.0-4 report; libdrm,
libnuma and libelf report none. libnuma and libelf are LGPL shared libraries
the ROCm runtime loads; baseRT links neither. Their sources are upstream
(https://github.com/numactl/numactl, https://sourceware.org/elfutils/) and the
tarballs TheRock builds them from are named in TheRock's
third-party/sysdeps/linux/<library>/CMakeLists.txt.

Sources of the files here: LLVM-LICENSE.txt is llvm/LICENSE.TXT of
llvm/llvm-project; rocm-kpack-LICENSE.txt is shared/kpack/LICENSE of
ROCm/rocm-systems; zstd-LICENSE.txt and numactl-LGPL-2.1.txt are the projects'
own; the *-copyright.txt files are Ubuntu's (/usr/share/doc/<package>/copyright)
for libdrm2 and libelf1t64, and the GPL / LGPL texts Ubuntu's
/usr/share/common-licenses.
