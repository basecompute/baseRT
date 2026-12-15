//! `basert self` on Windows, end to end, with the launcher under test: the
//! install script's step (`self install`) places a bundle under
//! `versions\` and makes `versions\current` a junction to it; `self use`
//! goes back; `self update` fetches a release from a listing in a file,
//! checks it and turns the junction while the launcher it runs from is the
//! version it replaces; a version a program still runs from stays until that
//! program stops. Every release's launcher is a copy of the one under test,
//! so a version other than its own is one placed here by hand (which `self
//! use` takes as it is). No superfluid is installed: superfluid's part is
//! the same code as on the other systems.
#![cfg(windows)]

use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant};

use sha2::{Digest, Sha256};
use tempfile::TempDir;

/// The version of the launcher under test.
const HERE: &str = env!("CARGO_PKG_VERSION");
/// Versions placed by hand, older than the one under test.
const OLDER: &str = "0.0.2";
const OLDEST: &str = "0.0.1";

fn sha256(path: &Path) -> String {
    format!("{:x}", Sha256::digest(fs::read(path).unwrap()))
}

fn system32(program: &str) -> PathBuf {
    Path::new(&std::env::var_os("SystemRoot").unwrap())
        .join("System32")
        .join(program)
}

/// A release bundle in `dir`: the launcher under test, a stand-in engine
/// library, and the header stating engine ABI 1.
fn bundle(dir: &Path, version: &str) {
    fs::create_dir_all(dir.join("include").join("baseRT")).unwrap();
    fs::copy(env!("CARGO_BIN_EXE_basert"), dir.join("basert.exe")).unwrap();
    fs::write(dir.join("baseRT.dll"), version).unwrap();
    fs::write(
        dir.join("include").join("baseRT").join("baseRT.h"),
        "#pragma once\n#define BASERT_ABI_VERSION 1\n",
    )
    .unwrap();
    fs::write(dir.join("LICENSE"), "engine").unwrap();
}

struct Fixture {
    tmp: TempDir,
    root: PathBuf,
    releases: Vec<serde_json::Value>,
}

impl Fixture {
    fn new() -> Fixture {
        let tmp = TempDir::new().unwrap();
        // As a user writes it: what the launcher reports is compared to it.
        let base = PathBuf::from(
            fs::canonicalize(tmp.path())
                .unwrap()
                .to_string_lossy()
                .trim_start_matches(r"\\?\"),
        );
        Fixture {
            root: base.join(".basert"),
            tmp,
            releases: Vec::new(),
        }
    }

    fn path(&self, rel: &str) -> PathBuf {
        self.tmp.path().join(rel)
    }

    fn version_dir(&self, v: &str) -> PathBuf {
        self.root.join("versions").join(v)
    }

    /// The launcher on PATH: through the junction.
    fn on_path(&self) -> PathBuf {
        self.root
            .join("versions")
            .join("current")
            .join("basert.exe")
    }

    /// The version `versions\current` reaches.
    fn current(&self) -> Option<String> {
        fs::read_link(self.root.join("versions").join("current"))
            .ok()
            .and_then(|t| t.file_name().map(|n| n.to_string_lossy().into_owned()))
    }

    fn previous(&self) -> String {
        fs::read_to_string(self.root.join("versions").join("previous"))
            .unwrap()
            .trim()
            .to_string()
    }

    /// A copy of version `from` as version `v`, as a release `v` would be
    /// placed (its launcher still says it is `from`).
    fn placed_by_hand(&self, from: &str, v: &str) {
        let to = self.version_dir(v);
        fs::create_dir_all(&to).unwrap();
        for entry in fs::read_dir(self.version_dir(from)).unwrap().flatten() {
            if entry.file_type().unwrap().is_file() {
                fs::copy(entry.path(), to.join(entry.file_name())).unwrap();
            }
        }
        fs::write(to.join(".release"), format!("v{v}\n")).unwrap();
    }

    /// Release `version` in the listing, its tarball and checksum on disk.
    fn release(&mut self, version: &str) {
        let tree = self.path(&format!("build-{version}"));
        bundle(&tree, version);
        let assets = self.path(&format!("assets-{version}"));
        fs::create_dir_all(&assets).unwrap();
        let name = format!("basert-engine-windows-x64-rocm-{version}.tar.gz");
        let tarball = assets.join(&name);
        assert!(Command::new(system32("tar.exe"))
            .arg("-czf")
            .arg(&tarball)
            .arg("-C")
            .arg(&tree)
            .arg(".")
            .status()
            .unwrap()
            .success());
        let checksum = assets.join(format!("{name}.sha256"));
        fs::write(&checksum, format!("{}  {name}\n", sha256(&tarball))).unwrap();
        let marker = assets.join("basert-engine-abi-1.txt");
        fs::write(&marker, "1\n").unwrap();
        let listed: Vec<serde_json::Value> = [&tarball, &checksum, &marker]
            .iter()
            .map(|p| {
                serde_json::json!({
                    "name": p.file_name().unwrap().to_str().unwrap(),
                    "browser_download_url": p.to_str().unwrap(),
                })
            })
            .collect();
        self.releases.push(serde_json::json!({
            "tag_name": format!("v{version}"),
            "published_at": "2026-01-01T00:00:00Z",
            "draft": false,
            "prerelease": false,
            "assets": listed,
        }));
    }

    /// `launcher self <args>` against this fixture's listing, state and
    /// settings, with no superfluid installed.
    fn run(&self, launcher: &Path, args: &[&str]) -> (i32, String, String) {
        let listing = self.path("releases.json");
        fs::write(&listing, serde_json::to_string(&self.releases).unwrap()).unwrap();
        fs::create_dir_all(self.path("no-superfluid")).unwrap();
        let out = Command::new(launcher)
            .arg("self")
            .args(args)
            .env("BASERT_STATE_DIR", self.path("state"))
            .env("BASERT_CONFIG_DIR", self.path("config"))
            .env("BASERT_RELEASES", &listing)
            .env("BASERT_SUPERFLUID_RELEASES", self.path("none.json"))
            .env("BASERT_SUPERFLUID_DIR", self.path("no-superfluid"))
            .env("BASERT_NO_UPDATE_CHECK", "1")
            .env("BASERT_NO_UPDATE", "1")
            .env_remove("BASERT_UPDATED_FROM")
            .env_remove("BASERT_INSTALL_DIR")
            .env_remove("BASERT_LIB")
            .output()
            .unwrap();
        (
            out.status.code().unwrap_or(-1),
            String::from_utf8_lossy(&out.stdout).into_owned(),
            String::from_utf8_lossy(&out.stderr).into_owned(),
        )
    }

    /// `basert.exe --version` of the launcher on PATH.
    fn says(&self) -> String {
        let out = Command::new(self.on_path())
            .arg("--version")
            .output()
            .unwrap();
        String::from_utf8_lossy(&out.stdout).trim().to_string()
    }

    /// The install script's step: `self install` of a bundle of `version`.
    fn install(&self, version: &str) {
        let stage = self.path(&format!("stage-{version}"));
        bundle(&stage, version);
        let (code, out, err) = self.run(
            Path::new(env!("CARGO_BIN_EXE_basert")),
            &[
                "install",
                "--from",
                stage.to_str().unwrap(),
                "--root",
                self.root.to_str().unwrap(),
            ],
        );
        assert_eq!(code, 0, "{out}{err}");
        assert!(!stage.exists(), "the bundle is moved into place");
    }
}

/// A program running from `dir`: a copy of cmd there that waits.
fn running_in(dir: &Path) -> Child {
    let cmd = dir.join("basert-chat.exe");
    fs::copy(system32("cmd.exe"), &cmd).unwrap();
    let child = Command::new(&cmd)
        .args(["/c", "ping -n 120 127.0.0.1 >nul"])
        .stdout(Stdio::null())
        .spawn()
        .unwrap();
    // Listed once it has started.
    let started = Instant::now();
    while started.elapsed() < Duration::from_secs(2) {
        std::thread::sleep(Duration::from_millis(100));
    }
    child
}

#[test]
fn the_install_step_makes_current_a_junction_to_the_version_it_places() {
    let f = Fixture::new();
    f.install(HERE);
    assert_eq!(f.current().as_deref(), Some(HERE));
    assert!(f.version_dir(HERE).join("basert.exe").is_file());
    assert_eq!(f.says(), format!("basert {HERE}"));
    assert_eq!(
        fs::read_to_string(f.root.join(".release")).unwrap().trim(),
        format!("v{HERE}")
    );
    // Nothing is linked in the root: PATH names versions\current.
    let mut in_root: Vec<String> = fs::read_dir(&f.root)
        .unwrap()
        .flatten()
        .map(|e| e.file_name().to_string_lossy().into_owned())
        .collect();
    in_root.sort();
    assert_eq!(in_root, [".release", "versions"]);
    let (code, out, err) = f.run(&f.on_path(), &["list"]);
    assert_eq!(code, 0, "{out}{err}");
    assert!(out.contains(&format!("* {HERE} (in use)")), "{out}");
    // Placing the same release again keeps the one there.
    f.install(HERE);
    assert_eq!(f.current().as_deref(), Some(HERE));
}

#[test]
fn update_fetches_a_release_and_turns_current_under_the_launcher_it_runs_from() {
    let mut f = Fixture::new();
    f.install(HERE);
    f.placed_by_hand(HERE, OLDER);
    let (code, out, err) = f.run(&f.on_path(), &["use", OLDER]);
    assert_eq!(code, 0, "{out}{err}");
    assert_eq!(f.current().as_deref(), Some(OLDER));
    assert_eq!(f.previous(), HERE);
    assert!(out.contains(&format!("basert {OLDER} is in use")), "{out}");
    // The release goes, so that the update has to fetch it.
    fs::remove_dir_all(f.version_dir(HERE)).unwrap();
    f.release(HERE);
    // Run from OLDER's own launcher, through the junction it turns.
    let (code, out, err) = f.run(&f.on_path(), &["update"]);
    assert_eq!(code, 0, "{out}{err}");
    assert!(err.contains(&format!("basert {OLDER} -> {HERE}")), "{err}");
    assert_eq!(f.current().as_deref(), Some(HERE));
    assert_eq!(f.previous(), OLDER);
    assert_eq!(f.says(), format!("basert {HERE}"));
    assert_eq!(
        fs::read_to_string(f.version_dir(HERE).join("baseRT.dll")).unwrap(),
        HERE
    );
    assert_eq!(
        fs::read_to_string(f.root.join(".release")).unwrap().trim(),
        format!("v{HERE}")
    );
    // Nothing is left from the switch or the download.
    for left in [".current.tmp", ".current.old"] {
        assert!(fs::symlink_metadata(f.root.join("versions").join(left)).is_err());
    }
    // Up to date now; and back again.
    let (code, _, err) = f.run(&f.on_path(), &["update"]);
    assert_eq!(code, 0, "{err}");
    assert!(err.contains(&format!("basert {HERE} is in use")), "{err}");
    let (code, out, err) = f.run(&f.on_path(), &["use", OLDER]);
    assert_eq!(code, 0, "{out}{err}");
    assert_eq!(f.current().as_deref(), Some(OLDER));
}

#[test]
fn a_version_a_program_runs_from_stays_until_it_stops() {
    let f = Fixture::new();
    f.install(HERE);
    f.placed_by_hand(HERE, OLDEST);
    f.placed_by_hand(HERE, OLDER);
    let mut chat = running_in(&f.version_dir(OLDEST));
    let (code, out, err) = f.run(&f.on_path(), &["use", OLDER]);
    assert_eq!(code, 0, "{out}{err}");
    // OLDEST is neither in use nor the one before, but a program runs from it.
    assert!(
        err.contains(&format!("{OLDEST} stays while a program uses it")),
        "{err}"
    );
    assert!(f.version_dir(OLDEST).join("basert.exe").is_file());
    assert!(f.version_dir(OLDEST).join("baseRT.dll").is_file());
    let _ = chat.kill();
    let _ = chat.wait();
    let (code, out, err) = f.run(&f.on_path(), &["use", HERE]);
    assert_eq!(code, 0, "{out}{err}");
    assert!(err.contains(&format!("removed {OLDEST}")), "{err}");
    assert!(!f.version_dir(OLDEST).exists());
    assert_eq!(f.current().as_deref(), Some(HERE));
    assert_eq!(f.previous(), OLDER);
}
