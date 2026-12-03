//! Generate catalog entries from `.base` files.
//!
//! The hub catalog has grown one hand-edited JSON row per (model, quant,
//! backend). That does not scale: the `size`/`sha256`/`backend` fields must
//! stay byte-exact with what clients download, and hand-maintaining them is
//! error-prone. Every `.base` header already records the `arch` and the
//! `target_backend` the bundle was packed for; combined with the file's size
//! and sha256 that is all a [`CatalogEntry`] needs except the publish
//! coordinates (`id`, `hf_repo`, quant identity). This module derives an entry
//! straight from the file so a publisher generates rows instead of editing
//! JSON — the catalog becomes a build artifact.

use crate::catalog::CatalogEntry;
use anyhow::{Context, Result};
use base_format::TargetBackend;
use std::io::Read;
use std::path::Path;

/// Map a bundle's packed `target_backend` to the catalog `backend` field the
/// resolver filters on. `None` = universal (resolves on every backend). The
/// Apple/MLX-affine packing is the portable base, so `Metal` maps to universal;
/// the CUDA / ROCm / CPU tile layouts are backend-locked and only resolve for a
/// client of that backend.
pub fn backend_tag(target: TargetBackend) -> Result<Option<String>> {
    Ok(match target {
        TargetBackend::Metal => None,
        // GB10 (sm121) serializes to `cuda_sm121`, which the CUDA runtime accepts
        // alongside a generic `cuda`; we advertise the generic tag. sm89/sm90 are
        // NOT accepted by the current reader, so refuse to generate an entry that
        // would download and then fail to load.
        TargetBackend::CudaSm121 => Some("cuda".to_string()),
        TargetBackend::CudaSm89 | TargetBackend::CudaSm90 => anyhow::bail!(
            "{target:?} is not supported for catalog publishing yet — the runtime accepts \
             cuda / cuda_sm121; rebuild the bundle with --target=cuda_sm121"
        ),
        TargetBackend::RocmCdna3 => Some("rocm".to_string()),
        TargetBackend::CpuAvx2 | TargetBackend::CpuNeon => Some("cpu".to_string()),
    })
}

/// Why a bundle loads only on Metal, whatever its header's `target_backend`
/// says, or None when it does not: the first tensor (of the model, its vision
/// tower or its speculator) whose weights have kernels only in the Metal
/// backend, and how many there are.
///
/// The engine's bundle reader refuses these on every other backend
/// (`tensor_dtype_supported`, src/weight/base_format_reader.cpp): a GGUF
/// super-block tensor (`source_ggml_type` set; the BaseQuant-V1 bundles'
/// k-quants) and an affine `base_q2` / `base_q3` / `base_q5` one. Their
/// headers still read `target_backend: metal`, which [`backend_tag`] takes
/// for the portable packing, so without this a CUDA or ROCm client learns
/// it cannot run one only after downloading it. Keep the two rules in step:
/// when another backend gains these kernels, both change.
pub fn metal_only_reason(header: &base_format::Header) -> Option<String> {
    use base_format::TensorDtype;
    let tensors = header
        .tensors
        .iter()
        .chain(header.mmproj.iter().flat_map(|m| &m.tensors))
        .chain(header.speculator.iter().flat_map(|s| &s.tensors));
    let why = |t: &base_format::TensorEntry| -> Option<String> {
        match (t.source_ggml_type.filter(|c| *c != 0), t.dtype) {
            (Some(code), _) => Some(format!("GGUF super-blocks of ggml type {code}")),
            (None, TensorDtype::BaseQ2 | TensorDtype::BaseQ3 | TensorDtype::BaseQ5) => Some(
                serde_json::to_string(&t.dtype)
                    .unwrap_or_default()
                    .trim_matches('"')
                    .to_string(),
            ),
            _ => None,
        }
    };
    let mut hits = tensors.filter_map(|t| why(t).map(|w| (t, w)));
    let (first, what) = hits.next()?;
    Some(match hits.count() {
        0 => format!("tensor {} is {what}", first.name),
        more => format!(
            "{} tensors, among them {}, which is {what}",
            more + 1,
            first.name
        ),
    })
}

/// sha256 of a file, streamed in 1 MiB chunks (bounded memory, no mmap dep).
fn sha256_file(path: &Path) -> Result<String> {
    use sha2::{Digest, Sha256};
    let mut f = std::fs::File::open(path).with_context(|| format!("open {}", path.display()))?;
    let mut hasher = Sha256::new();
    let mut buf = vec![0u8; 1024 * 1024];
    loop {
        let n = f.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    Ok(hasher
        .finalize()
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect())
}

/// Derive a catalog entry from a local `.base` file. The publisher supplies only
/// the coordinates the header cannot know — `id` and `hf_repo`. Everything the
/// resolver, cache layout, and integrity check depend on — `arch`, `backend`,
/// the quant IDENTITY, `size`, `sha256` — is read/derived from the bytes, so a
/// generated entry can never drift from what clients download.
///
/// The quant identity is `<slot>-<bits>` where `<bits>` is the header's quant
/// bit-token (`q4`/`q8`/…) and `<slot>` is `default` for a universal bundle or
/// the backend tag for a backend-locked one (`cuda-q4`). Keeping the bits as the
/// LAST segment lets `quant_tag`/`pull id:q4` match it; using a distinct slot
/// per backend gives universal and native variants distinct cache dirs and a
/// distinct catalog uniqueness key, so both can coexist for one model.
pub fn entry_from_base(path: &Path, id: &str, hf_repo: &str) -> Result<CatalogEntry> {
    let header = base_format::BaseReader::read_header(path)
        .with_context(|| format!("read .base header {}", path.display()))?;
    let size = std::fs::metadata(path)
        .with_context(|| format!("stat {}", path.display()))?
        .len();
    let sha256 = sha256_file(path)?;
    let file = path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("model.base")
        .to_string();
    entry_from_header(&header, id, hf_repo, &file, size, sha256)
}

/// Build the entry once the header and the file's identity are known, whatever
/// read them.
///
/// Split out from [`entry_from_base`] so a bundle that is published but not
/// present locally derives the SAME row: [`crate::scan`] reads the header over
/// two ranged requests and takes size/sha256 from the Hub's own listing, and
/// must not invent a second interpretation of the same bytes.
/// A drafter sidecar's (DFlash / DSpark / EAGLE-3) own storage width. Its
/// header's scheme and profile name the target it was converted beside, so an
/// f16 sidecar and its `--quantize-drafter` twin both read `base_q4` and would
/// claim one catalog identity; the transformer layers' dtype tells them apart
/// (`f16` vs `q4`, the names the hand-kept rows used). `None` for any other
/// arch, or a sidecar with no layer weights to read.
fn sidecar_bits(header: &base_format::Header) -> Option<String> {
    if !matches!(header.arch.as_str(), "dflash" | "dspark" | "eagle3") {
        return None;
    }
    let layer = header.tensors.iter().find(|t| {
        t.name.starts_with("layers.") && t.name.ends_with(".weight") && t.shape.len() == 2
    })?;
    let tag = format!("{:?}", layer.dtype).to_ascii_lowercase();
    Some(tag.strip_prefix("base").map(str::to_string).unwrap_or(tag))
}

pub fn entry_from_header(
    header: &base_format::Header,
    id: &str,
    hf_repo: &str,
    file: &str,
    size: u64,
    sha256: String,
) -> Result<CatalogEntry> {
    // A Metal-packed bundle is universal unless its weights have kernels only
    // on Metal (see [`metal_only_reason`]): then the row says so, and a
    // client of another backend refuses it before the download.
    let backend = match backend_tag(header.target_backend)? {
        None if metal_only_reason(header).is_some() => Some("metal".to_string()),
        b => b,
    };
    let bits = sidecar_bits(header).unwrap_or_else(|| {
        crate::registry::quant_bits(&header.quant_profile)
            .map(str::to_string)
            .unwrap_or_else(|| format!("{:?}", header.quant_scheme).to_ascii_lowercase())
    });
    let quant = match &backend {
        Some(b) => format!("{b}-{bits}"),
        None => format!("default-{bits}"),
    };
    Ok(CatalogEntry {
        id: id.to_string(),
        hf_repo: hf_repo.to_string(),
        file: file.to_string(),
        revision: "main".to_string(),
        source_repo: None,
        arch: Some(header.arch.clone()),
        quant,
        size: Some(size),
        sha256: Some(sha256),
        parts_sha256: None,
        backend,
        // The selectable strategy kind: a target's in-bundle head says so in
        // `speculator.config.kind` ("mtp"; its `arch` is model-specific, e.g.
        // qwen35-mtp; "gemma4-mtp" for Gemma 4's separate head embedded by
        // `basert add-speculator`), a sidecar IS the drafter, so its own
        // architecture is the kind (dflash / dspark / eagle3).
        speculator: header
            .speculator
            .as_ref()
            .and_then(|s| {
                s.config
                    .get("kind")
                    .and_then(|v| v.as_str())
                    .map(str::to_string)
            })
            .or_else(|| match header.arch.as_str() {
                "dflash" | "dspark" | "eagle3" => Some(header.arch.clone()),
                _ => None,
            }),
        speculator_version: header.speculator.as_ref().and_then(|s| {
            s.config
                .get("head_version")
                .and_then(|v| v.as_str())
                .map(str::to_string)
        }),
        speculator_for: None,
        speculator_rank: None,
        speculator_auto: None,
    })
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    #[test]
    fn backend_tag_maps_target_to_catalog_field() {
        assert_eq!(backend_tag(TargetBackend::Metal).unwrap(), None); // universal base
        assert_eq!(
            backend_tag(TargetBackend::CudaSm121).unwrap().as_deref(),
            Some("cuda")
        );
        assert_eq!(
            backend_tag(TargetBackend::RocmCdna3).unwrap().as_deref(),
            Some("rocm")
        );
        assert_eq!(
            backend_tag(TargetBackend::CpuNeon).unwrap().as_deref(),
            Some("cpu")
        );
        // sm89 / sm90 aren't accepted by the runtime → refuse to generate an
        // entry that would download and then fail to load.
        assert!(backend_tag(TargetBackend::CudaSm89).is_err());
        assert!(backend_tag(TargetBackend::CudaSm90).is_err());
    }

    /// A header with the given model tensors (JSON objects) and, optionally,
    /// speculator tensors: the fields the rules here read, nothing else.
    pub(crate) fn header_with(tensors: &str, speculator: Option<&str>) -> base_format::Header {
        let spec = speculator.map_or_else(String::new, |t| {
            format!(
                r#","speculator":{{"arch":"qwen35-mtp","config":{{"kind":"mtp"}},"tensors":[{t}]}}"#
            )
        });
        let json = format!(
            r#"{{"schema":1,"arch":"qwen35","quant_scheme":"base_q4","min_hw":"apple_m1",
                "created":"0","baserT_version":"0.5.7",
                "source":{{"format":"hf_safetensors","sha256":"","filename":"m"}},
                "tokenizer":{{}},"config":{{}},"target_backend":"metal",
                "tensors":[{tensors}]{spec}}}"#
        );
        base_format::Header::from_json_bytes(json.as_bytes()).expect("test header parses")
    }

    const F16: &str =
        r#"{"name":"a.weight","dtype":"f16","shape":[256,256],"offset":0,"length":131072}"#;
    pub(crate) const Q4: &str = r#"{"name":"b.weight","dtype":"base_q4","shape":[256,256],"offset":0,"length":32768,
        "scale_offset":32768,"scale_length":2048,"bias_offset":34816,"bias_length":2048,"group_size":64}"#;
    const Q5_AFFINE: &str = r#"{"name":"c.weight","dtype":"base_q5","shape":[256,256],"offset":0,"length":40960,
        "scale_offset":40960,"scale_length":2048,"bias_offset":43008,"bias_length":2048,"group_size":64}"#;
    pub(crate) const IQ4_XS: &str = r#"{"name":"lm_head.weight","dtype":"base_q4","shape":[256,256],"offset":0,
        "length":34816,"group_size":256,"layout":"gguf_super","source_ggml_type":23}"#;

    /// The engine's reader refuses GGUF super-blocks and affine q2 / q3 / q5
    /// off Metal; a bundle of q4 / q8 / f16 affine weights runs everywhere.
    #[test]
    fn metal_only_reason_follows_the_engines_non_metal_refusals() {
        assert_eq!(
            metal_only_reason(&header_with(&format!("{F16},{Q4}"), None)),
            None
        );

        let r = metal_only_reason(&header_with(&format!("{F16},{IQ4_XS}"), None)).unwrap();
        assert_eq!(
            r,
            "tensor lm_head.weight is GGUF super-blocks of ggml type 23"
        );

        let r = metal_only_reason(&header_with(&format!("{Q5_AFFINE},{IQ4_XS}"), None)).unwrap();
        assert_eq!(r, "2 tensors, among them c.weight, which is base_q5");

        // The speculator's tensors load through the same reader.
        let r = metal_only_reason(&header_with(F16, Some(Q5_AFFINE))).unwrap();
        assert_eq!(r, "tensor c.weight is base_q5");
    }

    /// A Metal-packed bundle is a universal row unless its weights are
    /// Metal-only, which the row then says, so other clients refuse it
    /// before the download.
    #[test]
    fn a_metal_only_bundle_derives_a_metal_row() {
        let universal = entry_from_header(
            &header_with(Q4, None),
            "o/m",
            "o/m",
            "m-Q4.base",
            1,
            "s".into(),
        )
        .unwrap();
        assert_eq!(universal.backend, None);
        assert_eq!(universal.quant, "default-baseq4");

        let kq = entry_from_header(
            &header_with(IQ4_XS, None),
            "o/m",
            "o/m",
            "m-Medium.base",
            1,
            "s".into(),
        )
        .unwrap();
        assert_eq!(kq.backend.as_deref(), Some("metal"));
        assert_eq!(kq.quant, "metal-baseq4");
    }

    #[test]
    fn sha256_file_matches_known_vector() {
        // sha256("") = e3b0c442...
        let tmp = tempfile::tempdir().unwrap();
        let p = tmp.path().join("empty.base");
        std::fs::write(&p, b"").unwrap();
        assert_eq!(
            sha256_file(&p).unwrap(),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
    }
}
