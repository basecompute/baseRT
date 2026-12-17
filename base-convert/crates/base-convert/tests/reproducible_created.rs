//! `basert convert --created <unix seconds>`: the header's `created` stamp
//! is the given value, so two conversions of the same input write the same
//! bytes (a bundle's digest does not depend on when it was converted).

use std::path::Path;
use std::process::Command;

fn basert() -> Command {
    Command::new(env!("CARGO_BIN_EXE_basert"))
}

fn convert_synthetic(out: &Path, created: Option<&str>) {
    let mut cmd = basert();
    cmd.args([
        "convert",
        "--synthetic",
        "demo",
        "-o",
        out.to_str().unwrap(),
    ]);
    if let Some(c) = created {
        cmd.args(["--created", c]);
    }
    let res = cmd.output().unwrap();
    assert!(
        res.status.success(),
        "convert failed: {}",
        String::from_utf8_lossy(&res.stderr)
    );
}

fn inspected_created(path: &Path) -> String {
    let out = basert()
        .args(["inspect", path.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "inspect failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let text = String::from_utf8_lossy(&out.stdout).into_owned();
    text.lines()
        .find_map(|l| l.strip_prefix("created:").map(|v| v.trim().to_string()))
        .unwrap_or_else(|| panic!("no created line in:\n{text}"))
}

#[test]
fn two_conversions_with_the_same_created_are_byte_identical() {
    let a = tempfile::tempdir().unwrap();
    let b = tempfile::tempdir().unwrap();
    let pa = a.path().join("one.base");
    let pb = b.path().join("two.base");
    convert_synthetic(&pa, Some("1700000000"));
    // A second later, so a wall-clock stamp would differ.
    std::thread::sleep(std::time::Duration::from_millis(1100));
    convert_synthetic(&pb, Some("1700000000"));
    assert_eq!(inspected_created(&pa), "1700000000");
    assert!(
        std::fs::read(&pa).unwrap() == std::fs::read(&pb).unwrap(),
        "the two bundles differ"
    );
}

#[test]
fn without_created_the_header_stamps_the_time_of_the_run() {
    let d = tempfile::tempdir().unwrap();
    let p = d.path().join("now.base");
    let before = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_secs();
    convert_synthetic(&p, None);
    let stamp: u64 = inspected_created(&p)
        .parse()
        .expect("created is unix seconds");
    assert!(
        stamp >= before,
        "created {stamp} is before the run ({before})"
    );
}

#[test]
fn created_must_be_unix_seconds() {
    let d = tempfile::tempdir().unwrap();
    let out = basert()
        .args(["convert", "--synthetic", "demo", "-o"])
        .arg(d.path().join("x.base"))
        .args(["--created", "yesterday"])
        .output()
        .unwrap();
    assert_eq!(
        out.status.code(),
        Some(2),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
}
