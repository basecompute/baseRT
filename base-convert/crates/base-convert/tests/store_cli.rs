//! The `--store` CLI surface: a refused policy exits 1 with a message that
//! starts `store:` (STORE_CONTRACT.md §2), and `basert formats --json`
//! reports what the converter can store each way.

use std::process::Command;

fn basert() -> Command {
    Command::new(env!("CARGO_BIN_EXE_basert"))
}

#[test]
fn a_refused_policy_exits_1_with_a_store_message() {
    let tmp = tempfile::tempdir().unwrap();
    std::fs::write(
        tmp.path().join("config.json"),
        br#"{"model_type": "llama"}"#,
    )
    .unwrap();
    for bad in ["original:fp9", "nonsense"] {
        let out = basert()
            .args([
                "convert",
                tmp.path().to_str().unwrap(),
                "--target",
                "bf16",
                "--store",
                bad,
            ])
            .output()
            .unwrap();
        assert_eq!(out.status.code(), Some(1), "{bad}");
        let err = String::from_utf8_lossy(&out.stderr);
        let line = err.lines().find(|l| l.starts_with("store:"));
        assert!(line.is_some(), "{bad}: {err}");
    }
}

#[test]
fn formats_json_is_static() {
    let out = basert().args(["formats", "--json"]).output().unwrap();
    assert!(out.status.success());
    let j: serde_json::Value = serde_json::from_slice(&out.stdout).unwrap();
    assert_eq!(
        j["store"]["fp8"],
        serde_json::json!({"dense": true, "original": "fp8_e4m3", "scales": ["block", "per_tensor"]})
    );
    assert_eq!(
        j["store"]["mxfp8"],
        serde_json::json!({"dense": true, "original": "mxfp8"})
    );
    assert_eq!(j["store"]["nvfp4"]["original"], "nvfp4");
}
