//! What basert asks of the operating system beyond `std`, once for each
//! system: advisory file locks, positional reads and writes, a file that
//! holds only what is written to it, a link to a file, whether a file is a
//! program, and running a program in this process's place.
//!
//! On Unix these are `flock`, `FileExt`, any file, a symbolic link and
//! `exec`. On Windows: `LockFileEx`, `seek_read` / `seek_write`, a file
//! marked sparse, a hard link (an ordinary Windows user may make no
//! symbolic link) or a copy across volumes, and, as Windows has no `exec`,
//! the program run as a child that this process waits for and exits with.
//! Windows alone has a directory junction (the link to a directory an
//! ordinary user may make) and a list of the processes with the files each
//! has loaded.

use std::fs::File;
use std::io;
use std::path::{Path, PathBuf};
use std::process::Command;

/// Take `file`'s exclusive lock. With `wait` false, `Ok(false)` when another
/// process holds it.
pub fn lock_exclusive(file: &File, wait: bool) -> io::Result<bool> {
    imp::lock(file, true, wait)
}

/// Take `file`'s shared lock, waiting for an exclusive holder to let go.
pub fn lock_shared(file: &File) -> io::Result<bool> {
    imp::lock(file, false, true)
}

/// Read exactly `buf.len()` bytes at `offset`.
pub fn read_exact_at(file: &File, buf: &mut [u8], offset: u64) -> io::Result<()> {
    imp::read_exact_at(file, buf, offset)
}

/// Write all of `buf` at `offset`.
pub fn write_all_at(file: &File, buf: &[u8], offset: u64) -> io::Result<()> {
    imp::write_all_at(file, buf, offset)
}

/// Make `file` one that holds only the parts written to it, whatever its
/// length (`sparse`), or an ordinary file again. On Unix every file is the
/// first kind and this does nothing. On Windows it sets or clears the
/// file's sparse mark: NTFS gives an ordinary file its whole length when it
/// is sized, and fills it with zeros up to a write that lands past what was
/// written before. An error where the volume has no sparse files (FAT,
/// exFAT).
pub fn set_sparse(file: &File, sparse: bool) -> io::Result<()> {
    imp::set_sparse(file, sparse)
}

/// The bytes `path` holds on disk, which for a file sized before it is
/// written is less than its length.
#[cfg(test)]
pub(crate) fn allocated(path: &Path) -> io::Result<u64> {
    imp::allocated(path)
}

/// Make `link` name the file `target` names: a symbolic link on Unix; on
/// Windows a hard link, or a copy where the two are on different volumes.
pub fn link_file(target: &Path, link: &Path) -> io::Result<()> {
    imp::link_file(target, link)
}

/// Whether `path` is a program this system runs: an executable file on
/// Unix, an `.exe` on Windows.
pub fn is_executable(path: &Path) -> bool {
    imp::is_executable(path)
}

/// Run `command` in this process's place. On Unix the process becomes the
/// program (`exec`) and this returns only the error that stopped it. On
/// Windows the program runs as a child that Ctrl+C and Ctrl+Break reach
/// (this process ignores both and leaves them to it), tied to this process
/// by a job object so ending this one ends it too, and this process exits
/// with its exit status.
pub fn replace_process(command: &mut Command) -> io::Error {
    imp::replace_process(command)
}

/// Whether process `pid` is running (one this user may not signal counts).
pub fn process_alive(pid: i32) -> bool {
    imp::process_alive(pid)
}

/// Whether this user may write `path`, a file or a directory.
pub fn writable(path: &Path) -> bool {
    imp::writable(path)
}

/// Make `command` start apart from this process: in a process group of its
/// own on Unix (a Ctrl-C at the terminal is not for it), detached from the
/// console on Windows, so that it outlives this process.
pub fn detach(command: &mut Command) -> &mut Command {
    imp::detach(command)
}

/// `path` as a user writes it: on Windows without the `\\?\` that
/// `canonicalize` puts before a drive path (`\\?\C:\Users\..`); any other
/// path, and every path elsewhere, as it is.
pub fn plain_path(path: PathBuf) -> PathBuf {
    if cfg!(windows) {
        if let Some(rest) = path.to_str().and_then(|s| s.strip_prefix(r"\\?\")) {
            let b = rest.as_bytes();
            if b.len() >= 3 && b[0].is_ascii_alphabetic() && b[1] == b':' && b[2] == b'\\' {
                return PathBuf::from(rest);
            }
        }
    }
    path
}

/// Make `link`, which must not exist, a directory junction to the directory
/// `target`, an absolute path: a link to a directory that an ordinary
/// Windows user may make (a symbolic link needs an administrator or
/// developer mode). Removing it (`remove_dir`) leaves `target` as it is, and
/// it is renamed as a directory is.
#[cfg(windows)]
pub fn junction(target: &Path, link: &Path) -> io::Result<()> {
    imp::junction(target, link)
}

/// The processes this user may look into, but this one, each with its
/// executable's path as Windows reports it (as the process was started:
/// through a junction, or by a short name, it may differ from the real path).
#[cfg(windows)]
pub fn processes() -> Vec<(i32, PathBuf)> {
    imp::processes()
}

/// The files process `pid` has loaded: its executable and its DLLs.
#[cfg(windows)]
pub fn modules_of(pid: i32) -> Vec<PathBuf> {
    imp::modules_of(pid)
}

/// A program's file name on this system: `name` itself, or `name.exe` on
/// Windows.
pub fn exe_name(name: &str) -> String {
    if cfg!(windows) {
        format!("{name}.exe")
    } else {
        name.to_string()
    }
}

#[cfg(unix)]
mod imp {
    use std::fs::File;
    use std::io;
    use std::os::fd::AsRawFd;
    use std::os::unix::fs::FileExt;
    use std::os::unix::process::CommandExt;
    use std::path::Path;
    use std::process::Command;

    pub fn lock(file: &File, exclusive: bool, wait: bool) -> io::Result<bool> {
        let mut op = if exclusive {
            libc::LOCK_EX
        } else {
            libc::LOCK_SH
        };
        if !wait {
            op |= libc::LOCK_NB;
        }
        loop {
            // SAFETY: flock on a descriptor this process holds open.
            if unsafe { libc::flock(file.as_raw_fd(), op) } == 0 {
                return Ok(true);
            }
            let e = io::Error::last_os_error();
            match e.raw_os_error() {
                Some(libc::EINTR) => continue,
                Some(libc::EWOULDBLOCK) if !wait => return Ok(false),
                _ => return Err(e),
            }
        }
    }

    pub fn read_exact_at(file: &File, buf: &mut [u8], offset: u64) -> io::Result<()> {
        file.read_exact_at(buf, offset)
    }

    pub fn write_all_at(file: &File, buf: &[u8], offset: u64) -> io::Result<()> {
        file.write_all_at(buf, offset)
    }

    pub fn set_sparse(_file: &File, _sparse: bool) -> io::Result<()> {
        Ok(())
    }

    #[cfg(test)]
    pub fn allocated(path: &Path) -> io::Result<u64> {
        use std::os::unix::fs::MetadataExt;
        // st_blocks counts 512-byte units, whatever the file system's block.
        Ok(std::fs::metadata(path)?.blocks() * 512)
    }

    pub fn link_file(target: &Path, link: &Path) -> io::Result<()> {
        std::os::unix::fs::symlink(target, link)
    }

    pub fn is_executable(path: &Path) -> bool {
        use std::os::unix::fs::PermissionsExt;
        std::fs::metadata(path).is_ok_and(|m| m.is_file() && m.permissions().mode() & 0o111 != 0)
    }

    pub fn replace_process(command: &mut Command) -> io::Error {
        command.exec()
    }

    pub fn process_alive(pid: i32) -> bool {
        // SAFETY: signal 0 delivers nothing; it only asks whether the process exists.
        let r = unsafe { libc::kill(pid, 0) };
        r == 0 || io::Error::last_os_error().raw_os_error() == Some(libc::EPERM)
    }

    pub fn writable(path: &Path) -> bool {
        use std::os::unix::ffi::OsStrExt;
        let Ok(c) = std::ffi::CString::new(path.as_os_str().as_bytes()) else {
            return false;
        };
        // SAFETY: `c` is a NUL-terminated path that outlives the call.
        unsafe { libc::access(c.as_ptr(), libc::W_OK) == 0 }
    }

    pub fn detach(command: &mut Command) -> &mut Command {
        command.process_group(0)
    }
}

#[cfg(windows)]
mod imp {
    use std::fs::File;
    use std::io;
    use std::os::windows::fs::FileExt;
    use std::os::windows::io::AsRawHandle;
    use std::path::Path;
    use std::process::Command;

    use windows_sys::Win32::Foundation::{ERROR_LOCK_VIOLATION, HANDLE};
    use windows_sys::Win32::Storage::FileSystem::{
        LockFileEx, LOCKFILE_EXCLUSIVE_LOCK, LOCKFILE_FAIL_IMMEDIATELY,
    };
    use windows_sys::Win32::System::IO::OVERLAPPED;

    pub fn lock(file: &File, exclusive: bool, wait: bool) -> io::Result<bool> {
        let mut flags = 0;
        if exclusive {
            flags |= LOCKFILE_EXCLUSIVE_LOCK;
        }
        if !wait {
            flags |= LOCKFILE_FAIL_IMMEDIATELY;
        }
        // SAFETY: an all-zero OVERLAPPED is valid; the handle is open for
        // the call. The whole file's range (and beyond) is the lock.
        let ok = unsafe {
            let mut ov: OVERLAPPED = std::mem::zeroed();
            LockFileEx(
                file.as_raw_handle() as HANDLE,
                flags,
                0,
                u32::MAX,
                u32::MAX,
                &mut ov,
            )
        };
        if ok != 0 {
            return Ok(true);
        }
        let e = io::Error::last_os_error();
        if !wait && e.raw_os_error() == Some(ERROR_LOCK_VIOLATION as i32) {
            return Ok(false);
        }
        Err(e)
    }

    pub fn read_exact_at(file: &File, mut buf: &mut [u8], mut offset: u64) -> io::Result<()> {
        while !buf.is_empty() {
            match file.seek_read(buf, offset) {
                Ok(0) => {
                    return Err(io::Error::new(
                        io::ErrorKind::UnexpectedEof,
                        "failed to fill whole buffer",
                    ))
                }
                Ok(n) => {
                    buf = &mut buf[n..];
                    offset += n as u64;
                }
                Err(e) if e.kind() == io::ErrorKind::Interrupted => {}
                Err(e) => return Err(e),
            }
        }
        Ok(())
    }

    pub fn write_all_at(file: &File, mut buf: &[u8], mut offset: u64) -> io::Result<()> {
        while !buf.is_empty() {
            match file.seek_write(buf, offset) {
                Ok(0) => {
                    return Err(io::Error::new(
                        io::ErrorKind::WriteZero,
                        "failed to write whole buffer",
                    ))
                }
                Ok(n) => {
                    buf = &buf[n..];
                    offset += n as u64;
                }
                Err(e) if e.kind() == io::ErrorKind::Interrupted => {}
                Err(e) => return Err(e),
            }
        }
        Ok(())
    }

    pub fn set_sparse(file: &File, sparse: bool) -> io::Result<()> {
        use windows_sys::Win32::System::IO::DeviceIoControl;
        const FSCTL_SET_SPARSE: u32 = 0x0009_00C4;
        // FILE_SET_SPARSE_BUFFER: one BOOLEAN, SetSparse.
        let set = [u8::from(sparse)];
        let mut got = 0u32;
        // SAFETY: the one-byte input buffer is this function's and its
        // length is what is passed; the handle is open for the call; no
        // output buffer.
        let ok = unsafe {
            DeviceIoControl(
                file.as_raw_handle() as HANDLE,
                FSCTL_SET_SPARSE,
                set.as_ptr() as *const _,
                set.len() as u32,
                std::ptr::null_mut(),
                0,
                &mut got,
                std::ptr::null_mut(),
            )
        };
        match ok {
            0 => Err(io::Error::last_os_error()),
            _ => Ok(()),
        }
    }

    #[cfg(test)]
    pub fn allocated(path: &Path) -> io::Result<u64> {
        use std::os::windows::ffi::OsStrExt;
        use windows_sys::Win32::Foundation::{GetLastError, NO_ERROR};
        use windows_sys::Win32::Storage::FileSystem::{GetCompressedFileSizeW, INVALID_FILE_SIZE};
        let wide: Vec<u16> = path.as_os_str().encode_wide().chain([0]).collect();
        let mut high = 0u32;
        // SAFETY: `wide` is a NUL-terminated path that outlives the call,
        // and `high` is this function's.
        let low = unsafe { GetCompressedFileSizeW(wide.as_ptr(), &mut high) };
        // SAFETY: reads this thread's last error, set by the call above.
        if low == INVALID_FILE_SIZE && unsafe { GetLastError() } != NO_ERROR {
            return Err(io::Error::last_os_error());
        }
        Ok((u64::from(high) << 32) | u64::from(low))
    }

    pub fn link_file(target: &Path, link: &Path) -> io::Result<()> {
        match std::fs::hard_link(target, link) {
            Ok(()) => Ok(()),
            // ERROR_NOT_SAME_DEVICE (17): another volume, which no hard link
            // reaches.
            Err(e) if e.raw_os_error() == Some(17) => std::fs::copy(target, link).map(|_| ()),
            Err(e) => Err(e),
        }
    }

    pub fn is_executable(path: &Path) -> bool {
        path.extension()
            .is_some_and(|e| e.eq_ignore_ascii_case("exe"))
            && std::fs::metadata(path).is_ok_and(|m| m.is_file())
    }

    pub fn process_alive(pid: i32) -> bool {
        use windows_sys::Win32::Foundation::{CloseHandle, STILL_ACTIVE};
        use windows_sys::Win32::System::Threading::{
            GetExitCodeProcess, OpenProcess, PROCESS_QUERY_LIMITED_INFORMATION,
        };
        if pid <= 0 {
            return false;
        }
        // SAFETY: a handle opened here and closed before returning.
        unsafe {
            let h = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, 0, pid as u32);
            if h.is_null() {
                // Access denied: the process exists and is another user's.
                return io::Error::last_os_error().raw_os_error() == Some(5);
            }
            let mut code = 0u32;
            let ok = GetExitCodeProcess(h, &mut code);
            CloseHandle(h);
            ok != 0 && code == STILL_ACTIVE as u32
        }
    }

    pub fn writable(path: &Path) -> bool {
        // Windows' access lists decide, not the read-only attribute: try it.
        if path.is_dir() {
            let probe = path.join(format!(".basert-write-probe-{}", std::process::id()));
            let ok = std::fs::OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(&probe)
                .is_ok();
            let _ = std::fs::remove_file(&probe);
            ok
        } else {
            std::fs::OpenOptions::new().append(true).open(path).is_ok()
        }
    }

    pub fn junction(target: &Path, link: &Path) -> io::Result<()> {
        use std::os::windows::ffi::OsStrExt;
        use std::os::windows::fs::OpenOptionsExt;
        use windows_sys::Win32::Storage::FileSystem::{
            FILE_FLAG_BACKUP_SEMANTICS, FILE_FLAG_OPEN_REPARSE_POINT,
        };
        use windows_sys::Win32::System::IO::DeviceIoControl;
        const FSCTL_SET_REPARSE_POINT: u32 = 0x0009_00A4;
        const IO_REPARSE_TAG_MOUNT_POINT: u32 = 0xA000_0003;
        let target = super::plain_path(target.to_path_buf());
        if !target.is_absolute() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("a junction's target must be absolute: {}", target.display()),
            ));
        }
        // REPARSE_DATA_BUFFER for a mount point: the NT path (`\??\C:\..`)
        // the system follows, then the path shown, each ending in a NUL.
        let print: Vec<u16> = target.as_os_str().encode_wide().collect();
        let subst: Vec<u16> = r"\??\"
            .encode_utf16()
            .chain(print.iter().copied())
            .collect();
        let (subst_bytes, print_bytes) = (subst.len() * 2, print.len() * 2);
        let data = 8 + subst_bytes + 2 + print_bytes + 2;
        if data > 16 * 1024 - 8 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("{} is too long for a junction", target.display()),
            ));
        }
        let mut buf: Vec<u8> = Vec::with_capacity(8 + data);
        buf.extend(IO_REPARSE_TAG_MOUNT_POINT.to_le_bytes());
        buf.extend((data as u16).to_le_bytes());
        buf.extend(0u16.to_le_bytes());
        buf.extend(0u16.to_le_bytes());
        buf.extend((subst_bytes as u16).to_le_bytes());
        buf.extend(((subst_bytes + 2) as u16).to_le_bytes());
        buf.extend((print_bytes as u16).to_le_bytes());
        for w in subst.iter().chain(&[0]).chain(print.iter()).chain(&[0]) {
            buf.extend(w.to_le_bytes());
        }
        std::fs::create_dir(link)?;
        let made = (|| {
            let dir = std::fs::OpenOptions::new()
                .write(true)
                .custom_flags(FILE_FLAG_OPEN_REPARSE_POINT | FILE_FLAG_BACKUP_SEMANTICS)
                .open(link)?;
            let mut got = 0u32;
            // SAFETY: the buffer is this function's and its length is what
            // is passed; the handle is open for the call; no output buffer.
            let ok = unsafe {
                DeviceIoControl(
                    dir.as_raw_handle() as HANDLE,
                    FSCTL_SET_REPARSE_POINT,
                    buf.as_ptr() as *const _,
                    buf.len() as u32,
                    std::ptr::null_mut(),
                    0,
                    &mut got,
                    std::ptr::null_mut(),
                )
            };
            match ok {
                0 => Err(io::Error::last_os_error()),
                _ => Ok(()),
            }
        })();
        if made.is_err() {
            let _ = std::fs::remove_dir(link);
        }
        made
    }

    pub fn processes() -> Vec<(i32, std::path::PathBuf)> {
        use windows_sys::Win32::Foundation::{CloseHandle, INVALID_HANDLE_VALUE};
        use windows_sys::Win32::System::Diagnostics::ToolHelp::{
            CreateToolhelp32Snapshot, Process32FirstW, Process32NextW, PROCESSENTRY32W,
            TH32CS_SNAPPROCESS,
        };
        use windows_sys::Win32::System::Threading::{
            OpenProcess, QueryFullProcessImageNameW, PROCESS_QUERY_LIMITED_INFORMATION,
        };
        let me = std::process::id();
        let mut found = Vec::new();
        // SAFETY: the snapshot and each process handle are closed here;
        // `entry` is plain data whose size is set as the call requires; the
        // path buffer's length is what is passed, and only what the call
        // filled is read.
        unsafe {
            let snapshot = CreateToolhelp32Snapshot(TH32CS_SNAPPROCESS, 0);
            if snapshot == INVALID_HANDLE_VALUE {
                return found;
            }
            let mut entry: PROCESSENTRY32W = std::mem::zeroed();
            entry.dwSize = std::mem::size_of::<PROCESSENTRY32W>() as u32;
            let mut more = Process32FirstW(snapshot, &mut entry) != 0;
            while more {
                let pid = entry.th32ProcessID;
                if pid != 0 && pid != me {
                    // Another user's process gives no handle.
                    let process = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, 0, pid);
                    if !process.is_null() {
                        let mut path = [0u16; 1024];
                        let mut len = path.len() as u32;
                        if QueryFullProcessImageNameW(process, 0, path.as_mut_ptr(), &mut len) != 0
                        {
                            found.push((
                                pid as i32,
                                std::path::PathBuf::from(String::from_utf16_lossy(
                                    &path[..len as usize],
                                )),
                            ));
                        }
                        CloseHandle(process);
                    }
                }
                more = Process32NextW(snapshot, &mut entry) != 0;
            }
            CloseHandle(snapshot);
        }
        found
    }

    pub fn modules_of(pid: i32) -> Vec<std::path::PathBuf> {
        use windows_sys::Win32::Foundation::{CloseHandle, INVALID_HANDLE_VALUE};
        use windows_sys::Win32::System::Diagnostics::ToolHelp::{
            CreateToolhelp32Snapshot, Module32FirstW, Module32NextW, MODULEENTRY32W,
            TH32CS_SNAPMODULE, TH32CS_SNAPMODULE32,
        };
        let mut found = Vec::new();
        // SAFETY: the snapshot is closed here; `entry` is plain data whose
        // size is set as the call requires, and only the part of its path
        // the call filled is read.
        unsafe {
            let snapshot =
                CreateToolhelp32Snapshot(TH32CS_SNAPMODULE | TH32CS_SNAPMODULE32, pid as u32);
            if snapshot == INVALID_HANDLE_VALUE {
                return found;
            }
            let mut entry: MODULEENTRY32W = std::mem::zeroed();
            entry.dwSize = std::mem::size_of::<MODULEENTRY32W>() as u32;
            let mut more = Module32FirstW(snapshot, &mut entry) != 0;
            while more {
                let len = entry
                    .szExePath
                    .iter()
                    .position(|&c| c == 0)
                    .unwrap_or(entry.szExePath.len());
                found.push(std::path::PathBuf::from(String::from_utf16_lossy(
                    &entry.szExePath[..len],
                )));
                more = Module32NextW(snapshot, &mut entry) != 0;
            }
            CloseHandle(snapshot);
        }
        found
    }

    pub fn detach(command: &mut Command) -> &mut Command {
        use std::os::windows::process::CommandExt;
        // DETACHED_PROCESS | CREATE_NEW_PROCESS_GROUP | CREATE_NO_WINDOW
        command.creation_flags(0x0000_0008 | 0x0000_0200 | 0x0800_0000)
    }

    pub fn replace_process(command: &mut Command) -> io::Error {
        use windows_sys::Win32::System::Console::SetConsoleCtrlHandler;
        use windows_sys::Win32::System::JobObjects::{
            AssignProcessToJobObject, CreateJobObjectW, JobObjectExtendedLimitInformation,
            SetInformationJobObject, JOBOBJECT_EXTENDED_LIMIT_INFORMATION,
            JOB_OBJECT_LIMIT_BREAKAWAY_OK, JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE,
        };
        // SAFETY: plain Win32 calls on handles this process owns; the job
        // handle is kept open for the life of the process, so the child ends
        // with it (KILL_ON_JOB_CLOSE) and not before.
        unsafe {
            // Ctrl+C / Ctrl+Break are the child's to answer: it shares this
            // console, and this process only waits for it.
            SetConsoleCtrlHandler(None, 1);
            let job = CreateJobObjectW(std::ptr::null(), std::ptr::null());
            if !job.is_null() {
                let mut info: JOBOBJECT_EXTENDED_LIMIT_INFORMATION = std::mem::zeroed();
                // BREAKAWAY_OK: what the program starts detached may outlive it.
                info.BasicLimitInformation.LimitFlags =
                    JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE | JOB_OBJECT_LIMIT_BREAKAWAY_OK;
                SetInformationJobObject(
                    job,
                    JobObjectExtendedLimitInformation,
                    &info as *const _ as *const _,
                    std::mem::size_of::<JOBOBJECT_EXTENDED_LIMIT_INFORMATION>() as u32,
                );
            }
            let mut child = match command.spawn() {
                Ok(c) => c,
                Err(e) => return e,
            };
            if !job.is_null() {
                AssignProcessToJobObject(job, child.as_raw_handle() as HANDLE);
            }
            match child.wait() {
                Ok(status) => {
                    if let Some(note) =
                        super::dll_not_found_note(command.get_program(), status.code())
                    {
                        eprintln!("{note}");
                    }
                    std::process::exit(status.code().unwrap_or(1))
                }
                Err(e) => e,
            }
        }
    }
}

/// Windows' exit status for a program that did not start because a DLL it
/// imports was not found (STATUS_DLL_NOT_FOUND).
#[cfg_attr(not(windows), allow(dead_code))]
const STATUS_DLL_NOT_FOUND: i32 = 0xC000_0135_u32 as i32;

/// What to say after `program` ended with `code`, when that is Windows'
/// "a DLL was not found": the dialog Windows may show names only the DLL.
#[cfg_attr(not(windows), allow(dead_code))]
fn dll_not_found_note(program: &std::ffi::OsStr, code: Option<i32>) -> Option<String> {
    (code == Some(STATUS_DLL_NOT_FOUND)).then(|| {
        // The last part of the path, split on either separator so a test
        // on any system reads a Windows path as Windows does.
        let path = program.to_string_lossy();
        let name = path.rsplit(['\\', '/']).next().unwrap_or(&path);
        format!(
            "basert: {name} did not start: Windows did not find a DLL it needs \
             (0xC0000135). The engine needs AMD's display driver (AMD Software: \
             Adrenalin Edition, https://www.amd.com/en/support); with the driver \
             installed, reinstall BaseRT."
        )
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_program_windows_could_not_start_for_a_missing_dll_is_explained() {
        let exe = std::ffi::OsStr::new(r"C:\Users\u\.basert\versions\current\basert-chat.exe");
        let note = dll_not_found_note(exe, Some(0xC000_0135_u32 as i32)).expect("a note");
        assert!(
            note.starts_with("basert: basert-chat.exe did not start"),
            "{note}"
        );
        assert!(note.contains("https://www.amd.com/en/support"), "{note}");
        assert_eq!(dll_not_found_note(exe, Some(1)), None);
        assert_eq!(dll_not_found_note(exe, Some(0)), None);
        assert_eq!(dll_not_found_note(exe, None), None);
    }

    #[test]
    fn an_exclusive_lock_refuses_a_second_holder_without_waiting() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("lock");
        let a = File::create(&path).unwrap();
        let b = File::options().write(true).open(&path).unwrap();
        assert!(lock_exclusive(&a, false).unwrap());
        assert!(
            !lock_exclusive(&b, false).unwrap(),
            "a second handle must not take a held lock"
        );
        drop(a);
        assert!(
            lock_exclusive(&b, false).unwrap(),
            "the lock is free once its holder closes"
        );
    }

    #[test]
    fn positional_writes_and_reads_meet() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("f");
        let f = File::options()
            .read(true)
            .write(true)
            .create(true)
            .truncate(true)
            .open(&path)
            .unwrap();
        write_all_at(&f, b"world", 6).unwrap();
        write_all_at(&f, b"hello ", 0).unwrap();
        let mut buf = [0u8; 11];
        read_exact_at(&f, &mut buf, 0).unwrap();
        assert_eq!(&buf, b"hello world");
    }

    #[test]
    fn a_sparse_file_holds_only_what_is_written_to_it() {
        // 64 MiB: APFS gives a file of 16 MiB or less all of its blocks on
        // the first write to it.
        const SIZE: u64 = 64 << 20;
        const CHUNK: u64 = 1 << 20;
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("blob.partial");
        let f = File::options()
            .read(true)
            .write(true)
            .create(true)
            .truncate(true)
            .open(&path)
            .unwrap();
        set_sparse(&f, true).unwrap();
        f.set_len(SIZE).unwrap();
        assert_eq!(f.metadata().unwrap().len(), SIZE);
        let sized = allocated(&path).unwrap();
        assert!(sized < CHUNK, "nothing is written, yet it holds {sized}");
        write_all_at(&f, &vec![7u8; CHUNK as usize], SIZE - CHUNK).unwrap();
        f.sync_all().unwrap();
        let held = allocated(&path).unwrap();
        assert!(
            (CHUNK..SIZE / 2).contains(&held),
            "{CHUNK} bytes are written, and it holds {held}"
        );
        // Ordinary again: what was written is still there, and on Windows
        // the mark is gone.
        set_sparse(&f, false).unwrap();
        let mut tail = [0u8; 4];
        read_exact_at(&f, &mut tail, SIZE - 4).unwrap();
        assert_eq!(tail, [7u8; 4]);
        #[cfg(windows)]
        {
            use std::os::windows::fs::MetadataExt;
            const FILE_ATTRIBUTE_SPARSE_FILE: u32 = 0x200;
            let attributes = f.metadata().unwrap().file_attributes();
            assert_eq!(attributes & FILE_ATTRIBUTE_SPARSE_FILE, 0);
        }
    }

    #[test]
    fn a_linked_file_reads_as_its_target() {
        let dir = tempfile::tempdir().unwrap();
        let target = dir.path().join("blob");
        std::fs::write(&target, b"weights").unwrap();
        let link = dir.path().join("model.safetensors");
        link_file(&target, &link).unwrap();
        assert_eq!(std::fs::read(&link).unwrap(), b"weights");
    }

    #[test]
    fn a_plain_path_loses_only_the_verbatim_prefix_of_a_drive_path() {
        let same = |p: &str| assert_eq!(plain_path(PathBuf::from(p)), PathBuf::from(p));
        same("/home/me/.basert");
        same(r"\\server\share\x");
        if cfg!(windows) {
            assert_eq!(
                plain_path(PathBuf::from(r"\\?\C:\Users\me\.basert")),
                PathBuf::from(r"C:\Users\me\.basert")
            );
            same(r"\\?\UNC\server\share\x");
        } else {
            same(r"\\?\C:\Users\me\.basert");
        }
    }

    #[cfg(windows)]
    #[test]
    fn a_junction_reads_as_its_target_and_goes_without_it() {
        let dir = tempfile::tempdir().unwrap();
        let target = dir.path().join("0.6.0");
        std::fs::create_dir(&target).unwrap();
        std::fs::write(target.join("basert.exe"), b"launcher").unwrap();
        let link = dir.path().join("current");
        junction(&target, &link).unwrap();
        assert_eq!(std::fs::read(link.join("basert.exe")).unwrap(), b"launcher");
        let to = std::fs::read_link(&link).unwrap();
        assert_eq!(to.file_name().unwrap(), "0.6.0");
        // Renamed as a directory is, and removed without what it reaches.
        let moved = dir.path().join(".current.old");
        std::fs::rename(&link, &moved).unwrap();
        assert!(moved.join("basert.exe").is_file());
        std::fs::remove_dir(&moved).unwrap();
        assert!(target.join("basert.exe").is_file());
        // A relative target is refused, and leaves nothing behind.
        assert!(junction(Path::new("0.6.0"), &link).is_err());
        assert!(std::fs::symlink_metadata(&link).is_err());
    }

    #[cfg(windows)]
    #[test]
    fn a_running_child_is_listed_with_its_executable() {
        let mut child = Command::new("cmd")
            .args(["/c", "ping -n 30 127.0.0.1 >nul"])
            .spawn()
            .unwrap();
        let pid = child.id() as i32;
        let found = processes().into_iter().find(|(p, _)| *p == pid);
        // Right after the spawn the child has only its image and ntdll
        // mapped: its DLLs load as it starts, so it is waited for.
        let kernel32 = |m: &PathBuf| m.to_string_lossy().to_lowercase().ends_with("kernel32.dll");
        let started = std::time::Instant::now();
        let mut modules = modules_of(pid);
        while !modules.iter().any(kernel32)
            && started.elapsed() < std::time::Duration::from_secs(10)
        {
            std::thread::sleep(std::time::Duration::from_millis(50));
            modules = modules_of(pid);
        }
        let _ = child.kill();
        let _ = child.wait();
        let (_, exe) = found.expect("the child is listed");
        assert!(
            exe.to_string_lossy().to_lowercase().ends_with("cmd.exe"),
            "{exe:?}"
        );
        assert!(modules.iter().any(kernel32), "{modules:?}");
        assert!(processes()
            .iter()
            .all(|(p, _)| *p != std::process::id() as i32));
    }
}
