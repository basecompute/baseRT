//! `convert --store` (STORE_CONTRACT.md) on tiny synthesized checkpoints in
//! every vendor format: fp8 block + per tensor, nvfp4 modelopt (with and
//! without `input_scale`) and stacked (Inkling 2), mxfp8, a stack of
//! per-expert modelopt tensors, a stacked expert tensor de-interleaved by a
//! mapper's row permutation. Each is converted `dense` and `original`; the
//! original entry decodes (base_format::vendor) to the dense carry's values,
//! its codes and scales are the checkpoint's bytes, and the provenance names
//! the format, the policy and every consumed tensor.
//!
//! `write_store_fixtures` (ignored; `BASERT_STORE_FIXTURES_OUT=<dir>`) writes
//! the checkpoints and both bundles for the engine's load test (dense loads,
//! original resident as stored and refused by the shared helpers:
//! `tests/test_base_store_formats.cpp`, `tests/scripts/test_store_formats.sh`).

use super::*;
use base_format::vendor::{decode_entry, RowPermutation};
use base_format::{BaseReader, TensorDtype};
use std::io::Write;
use std::path::{Path, PathBuf};

// ── synthetic checkpoints ──────────────────────────────────────────────

pub(crate) struct Rng(u64);
impl Rng {
    pub(crate) fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    /// e4m3 code, never NaN (S.1111.111).
    fn e4m3(&mut self) -> u8 {
        let b = self.next() as u8;
        if b & 0x7F == 0x7F {
            b ^ 1
        } else {
            b
        }
    }
    /// Positive e4m3 block scale in [0.5, 8).
    fn e4m3_scale(&mut self) -> u8 {
        0x30 + (self.next() % 0x18) as u8
    }
    fn f32_in(&mut self, lo: f32, hi: f32) -> f32 {
        lo + (hi - lo) * ((self.next() % 1_000_003) as f32 / 1_000_003.0)
    }
}

pub(crate) type StTensor = (String, &'static str, Vec<u64>, Vec<u8>);

pub(crate) fn write_safetensors(path: &Path, tensors: &[StTensor]) {
    let mut header = serde_json::Map::new();
    let mut off = 0u64;
    for (name, dtype, shape, bytes) in tensors {
        header.insert(
            name.clone(),
            serde_json::json!({"dtype": dtype, "shape": shape, "data_offsets": [off, off + bytes.len() as u64]}),
        );
        off += bytes.len() as u64;
    }
    let mut hb = serde_json::Value::Object(header).to_string().into_bytes();
    while hb.len() % 8 != 0 {
        hb.push(b' ');
    }
    let mut f = std::fs::File::create(path).unwrap();
    f.write_all(&(hb.len() as u64).to_le_bytes()).unwrap();
    f.write_all(&hb).unwrap();
    for (_, _, _, b) in tensors {
        f.write_all(b).unwrap();
    }
}

fn f32s(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

fn bf16s(r: &mut Rng, n: u64) -> Vec<u8> {
    (0..n)
        .flat_map(|_| half::bf16::from_f32(r.f32_in(-1.0, 1.0)).to_le_bytes())
        .collect()
}

fn bf16_t(r: &mut Rng, name: &str, shape: &[u64]) -> StTensor {
    let n = shape.iter().product();
    (name.into(), "BF16", shape.to_vec(), bf16s(r, n))
}

/// nvfp4 modelopt: `<s>.weight` U8 [N, K/2], `<s>.weight_scale` F8 [N, K/16],
/// `<s>.weight_scale_2` F32 [], optional `<s>.input_scale` F32 [].
fn modelopt(r: &mut Rng, stem: &str, n: u64, k: u64, g: f32, input: Option<f32>) -> Vec<StTensor> {
    let mut v = vec![
        (
            format!("{stem}.weight"),
            "U8",
            vec![n, k / 2],
            (0..n * k / 2).map(|_| r.next() as u8).collect(),
        ),
        (
            format!("{stem}.weight_scale"),
            "F8_E4M3",
            vec![n, k / 16],
            (0..n * k / 16).map(|_| r.e4m3_scale()).collect(),
        ),
        (format!("{stem}.weight_scale_2"), "F32", vec![], f32s(&[g])),
    ];
    if let Some(i) = input {
        v.push((format!("{stem}.input_scale"), "F32", vec![], f32s(&[i])));
    }
    v
}

fn fp8_codes(r: &mut Rng, name: &str, shape: &[u64]) -> StTensor {
    let n = shape.iter().product();
    (
        name.into(),
        "F8_E4M3",
        shape.to_vec(),
        (0..n).map(|_| r.e4m3()).collect(),
    )
}

fn fp8_block(r: &mut Rng, stem: &str, n: u64, k: u64, b: u64) -> Vec<StTensor> {
    let grid = [n.div_ceil(b), k.div_ceil(b)];
    let scales: Vec<f32> = (0..grid[0] * grid[1])
        .map(|_| r.f32_in(1e-3, 0.1))
        .collect();
    vec![
        fp8_codes(r, &format!("{stem}.weight"), &[n, k]),
        (
            format!("{stem}.weight_scale_inv"),
            "F32",
            grid.to_vec(),
            f32s(&scales),
        ),
    ]
}

fn fp8_per_tensor(r: &mut Rng, stem: &str, shape: &[u64], scale: f32) -> Vec<StTensor> {
    vec![
        fp8_codes(r, &format!("{stem}.weight"), shape),
        (
            format!("{stem}.weight_scale"),
            "BF16",
            vec![1],
            half::bf16::from_f32(scale).to_le_bytes().to_vec(),
        ),
    ]
}

/// mxfp8: `<p>` F8 [.., N, K] + `<p>_scale` U8 [.., N, ceil(K/32)].
fn mxfp8(r: &mut Rng, p: &str, shape: &[u64]) -> Vec<StTensor> {
    let mut sshape = shape.to_vec();
    *sshape.last_mut().unwrap() = shape.last().unwrap().div_ceil(32);
    let ns = sshape.iter().product::<u64>();
    vec![
        fp8_codes(r, p, shape),
        (
            format!("{p}_scale"),
            "U8",
            sshape,
            (0..ns).map(|_| 118 + (r.next() % 13) as u8).collect(),
        ),
    ]
}

/// nvfp4 stacked: `<p>` U8 [E, N, K/2], `<p>_scale` F8 [E, N, K/16],
/// `<p>_amax` F32 [E], `<p>_outer_scale_denominator` F32 [].
fn stacked_nvfp4(r: &mut Rng, p: &str, e: u64, n: u64, k: u64) -> Vec<StTensor> {
    let amax: Vec<f32> = (0..e).map(|_| r.f32_in(1.0, 9.0)).collect();
    vec![
        (
            p.into(),
            "U8",
            vec![e, n, k / 2],
            (0..e * n * k / 2).map(|_| r.next() as u8).collect(),
        ),
        (
            format!("{p}_scale"),
            "F8_E4M3",
            vec![e, n, k / 16],
            (0..e * n * k / 16).map(|_| r.e4m3_scale()).collect(),
        ),
        (format!("{p}_amax"), "F32", vec![e], f32s(&amax)),
        (
            format!("{p}_outer_scale_denominator"),
            "F32",
            vec![],
            f32s(&[2688.0]),
        ),
    ]
}

const H: u64 = 64;
const FF: u64 = 128;
const V: u64 = 160;

/// A one-layer Llama with every dense projection in a vendor format. The
/// nvfp4 globals are powers of two (`pow2_globals`) or not: modelopt's dense
/// order `e2m1 * (s * g)` and the `.base` nvfp4 order `(e2m1 * s) * g` agree
/// exactly only when g is a power of two (see `modelopt_order_differs`).
pub(crate) fn llama_vendor(dir: &Path, pow2_globals: bool) {
    std::fs::create_dir_all(dir).unwrap();
    let cfg = serde_json::json!({"model_type": "llama", "architectures": ["LlamaForCausalLM"],
        "hidden_size": H, "intermediate_size": FF, "num_hidden_layers": 1, "num_attention_heads": 2,
        "num_key_value_heads": 1, "head_dim": 32, "vocab_size": V, "rms_norm_eps": 1e-5,
        "rope_theta": 10000.0, "max_position_embeddings": 512, "tie_word_embeddings": true,
        "bos_token_id": 1, "eos_token_id": 2,
        "quantization_config": {"quant_method": "fp8", "fmt": "e4m3", "weight_block_size": [48, 48]}});
    std::fs::write(dir.join("config.json"), cfg.to_string()).unwrap();
    let mut r = Rng(0x5eed_1234_abcd_0001);
    let (gq, gk) = if pow2_globals {
        (2f32.powi(-7), 2f32.powi(-6))
    } else {
        (0.0123, 0.00731)
    };
    let p = "model.layers.0";
    let mut ts: Vec<StTensor> = vec![
        bf16_t(&mut r, "model.embed_tokens.weight", &[V, H]),
        bf16_t(&mut r, "model.norm.weight", &[H]),
        bf16_t(&mut r, &format!("{p}.input_layernorm.weight"), &[H]),
        bf16_t(
            &mut r,
            &format!("{p}.post_attention_layernorm.weight"),
            &[H],
        ),
    ];
    // q: modelopt + input_scale (and the llama rope row permutation);
    // k: modelopt, no input_scale; v: fp8 per tensor (bf16 scalar);
    // o / down: fp8 block [48, 48] (ragged grid); gate / up: mxfp8.
    ts.extend(modelopt(
        &mut r,
        &format!("{p}.self_attn.q_proj"),
        64,
        H,
        gq,
        Some(0.25),
    ));
    ts.extend(modelopt(
        &mut r,
        &format!("{p}.self_attn.k_proj"),
        32,
        H,
        gk,
        None,
    ));
    ts.extend(fp8_per_tensor(
        &mut r,
        &format!("{p}.self_attn.v_proj"),
        &[32, H],
        0.0371,
    ));
    ts.extend(fp8_block(
        &mut r,
        &format!("{p}.self_attn.o_proj"),
        H,
        64,
        48,
    ));
    ts.extend(mxfp8(
        &mut r,
        &format!("{p}.mlp.gate_proj.weight"),
        &[FF, H],
    ));
    ts.extend(mxfp8(&mut r, &format!("{p}.mlp.up_proj.weight"), &[FF, H]));
    ts.extend(fp8_block(&mut r, &format!("{p}.mlp.down_proj"), H, FF, 48));
    write_safetensors(&dir.join("model.safetensors"), &ts);
}

const E: u64 = 4;
const MF: u64 = 64;

/// A two-layer Qwen3-MoE: layer 0's experts are per-expert modelopt nvfp4
/// tensors (stacked by the converter, one pair per source); layer 1's are a
/// stacked nvfp4 gate_up `[E, 2*MF, H]` (Inkling flavour) and an mxfp8
/// down stack `[E, H, MF]`. Attention and routers stay bf16.
pub(crate) fn qwen3_moe_vendor(dir: &Path) {
    std::fs::create_dir_all(dir).unwrap();
    let cfg = serde_json::json!({"model_type": "qwen3_moe", "architectures": ["Qwen3MoeForCausalLM"],
        "hidden_size": H, "intermediate_size": FF, "moe_intermediate_size": MF, "num_hidden_layers": 2,
        "num_attention_heads": 2, "num_key_value_heads": 1, "head_dim": 32, "vocab_size": V,
        "rms_norm_eps": 1e-6, "rope_theta": 1000000.0, "max_position_embeddings": 512,
        "num_experts": E, "num_experts_per_tok": 2, "norm_topk_prob": true, "decoder_sparse_step": 1,
        "mlp_only_layers": [], "tie_word_embeddings": false, "bos_token_id": 1, "eos_token_id": 2});
    std::fs::write(dir.join("config.json"), cfg.to_string()).unwrap();
    let mut r = Rng(0x5eed_9876_0002);
    let mut ts: Vec<StTensor> = vec![
        bf16_t(&mut r, "model.embed_tokens.weight", &[V, H]),
        bf16_t(&mut r, "model.norm.weight", &[H]),
        bf16_t(&mut r, "lm_head.weight", &[V, H]),
    ];
    for l in 0..2 {
        let p = format!("model.layers.{l}");
        for (n, s) in [
            ("self_attn.q_proj.weight", vec![64, H]),
            ("self_attn.k_proj.weight", vec![32, H]),
            ("self_attn.v_proj.weight", vec![32, H]),
            ("self_attn.o_proj.weight", vec![H, 64]),
            ("self_attn.q_norm.weight", vec![32]),
            ("self_attn.k_norm.weight", vec![32]),
            ("input_layernorm.weight", vec![H]),
            ("post_attention_layernorm.weight", vec![H]),
            ("mlp.gate.weight", vec![E, H]),
        ] {
            ts.push(bf16_t(&mut r, &format!("{p}.{n}"), &s));
        }
    }
    // A bf16 projection with values f16 cannot hold (1e5, 1e-7): the dense
    // carry keeps it bf16, so the engine's bf16 load path is exercised too.
    let o = ts
        .iter_mut()
        .find(|t| t.0 == "model.layers.0.self_attn.o_proj.weight")
        .unwrap();
    o.3[..2].copy_from_slice(&half::bf16::from_f32(1e5).to_le_bytes());
    o.3[2..4].copy_from_slice(&half::bf16::from_f32(1e-7).to_le_bytes());
    for e in 0..E {
        let p = format!("model.layers.0.mlp.experts.{e}");
        let g = 2f32.powi(-6 - e as i32);
        ts.extend(modelopt(
            &mut r,
            &format!("{p}.gate_proj"),
            MF,
            H,
            g,
            Some(0.5),
        ));
        ts.extend(modelopt(
            &mut r,
            &format!("{p}.up_proj"),
            MF,
            H,
            g * 2.0,
            Some(0.5),
        ));
        ts.extend(modelopt(
            &mut r,
            &format!("{p}.down_proj"),
            H,
            MF,
            g,
            Some(0.5),
        ));
    }
    ts.extend(stacked_nvfp4(
        &mut r,
        "model.layers.1.mlp.experts.gate_up_proj",
        E,
        2 * MF,
        H,
    ));
    ts.extend(mxfp8(
        &mut r,
        "model.layers.1.mlp.experts.down_proj",
        &[E, H, MF],
    ));
    write_safetensors(&dir.join("model.safetensors"), &ts);
}

// ── converting ─────────────────────────────────────────────────────────

pub(crate) fn convert(input: &Path, out: &Path, extra: &[&str]) -> Result<()> {
    let mut argv = vec![
        "convert".to_string(),
        input.display().to_string(),
        "-o".into(),
        out.display().to_string(),
        "--target".into(),
        "bf16".into(),
    ];
    argv.extend(extra.iter().map(|s| s.to_string()));
    let Args { cmd } = Args::try_parse_from(std::iter::once("basert".to_string()).chain(argv))?;
    match cmd {
        Cmd::Convert(a) => cmd_convert(*a),
        _ => unreachable!(),
    }
}

fn convert_with_perm(input: &Path, out: &Path, store: &str, perm: RowPermFn<'_>) -> Result<()> {
    let args = ConvertArgs::try_parse_from([
        "convert",
        &input.display().to_string(),
        "-o",
        &out.display().to_string(),
        "--target",
        "bf16",
        "--store",
        store,
    ])?;
    let ctx = QuantContext::from_args(&args)?;
    convert_hf_with(input, out, &ctx, Some(perm))
}

pub(crate) struct Bundle {
    reader: BaseReader,
    prov: serde_json::Value,
}

impl Bundle {
    pub(crate) fn open(p: &Path) -> Bundle {
        let reader = BaseReader::open(p).unwrap();
        let prov = reader.header().provenance.clone().unwrap();
        Bundle { reader, prov }
    }
    fn entry(&self, name: &str) -> &base_format::TensorEntry {
        self.reader
            .header()
            .tensors
            .iter()
            .find(|t| t.name == name)
            .unwrap_or_else(|| panic!("{name} not in the bundle"))
    }
    fn bytes(&self, name: &str) -> &[u8] {
        self.reader.tensor_bytes(name).unwrap()
    }
    /// The exact f32 image of a tensor (vendor decode, or the dense dtype).
    fn values(&self, name: &str) -> Vec<f32> {
        overlay::dequant_entry(self.entry(name), self.bytes(name)).unwrap()
    }
    fn prov(&self, name: &str) -> &serde_json::Value {
        &self.prov["tensors"][name]
    }
}

fn tmp() -> tempfile::TempDir {
    tempfile::tempdir().unwrap()
}

/// Every vendor bundle tensor: (canonical, dtype stored original, format,
/// flavour).
const LLAMA_VENDOR: &[(&str, TensorDtype, &str, Option<&str>)] = &[
    (
        "layers.0.self_attn.q_proj.weight",
        TensorDtype::Nvfp4,
        "nvfp4",
        Some("modelopt"),
    ),
    (
        "layers.0.self_attn.k_proj.weight",
        TensorDtype::Nvfp4,
        "nvfp4",
        Some("modelopt"),
    ),
    (
        "layers.0.self_attn.v_proj.weight",
        TensorDtype::Fp8E4m3,
        "fp8",
        None,
    ),
    (
        "layers.0.self_attn.o_proj.weight",
        TensorDtype::Fp8E4m3,
        "fp8",
        None,
    ),
    (
        "layers.0.mlp.gate_proj.weight",
        TensorDtype::Mxfp8,
        "mxfp8",
        None,
    ),
    (
        "layers.0.mlp.up_proj.weight",
        TensorDtype::Mxfp8,
        "mxfp8",
        None,
    ),
    (
        "layers.0.mlp.down_proj.weight",
        TensorDtype::Fp8E4m3,
        "fp8",
        None,
    ),
];

fn canonical_names(b: &Bundle) -> Vec<String> {
    b.reader
        .header()
        .tensors
        .iter()
        .map(|t| t.name.clone())
        .collect()
}

#[test]
fn llama_dense_and_original_store_the_same_values() {
    let d = tmp();
    let src = d.path().join("src");
    llama_vendor(&src, true);
    let (dense_p, orig_p) = (d.path().join("dense.base"), d.path().join("orig.base"));
    convert(&src, &dense_p, &[]).unwrap(); // `--store` absent = dense
    convert(&src, &orig_p, &["--store", "original"]).unwrap();
    let (dense, orig) = (Bundle::open(&dense_p), Bundle::open(&orig_p));
    assert_eq!(canonical_names(&dense), canonical_names(&orig));
    // No scale / sidecar tensor of a vendor format reaches either bundle.
    for n in canonical_names(&orig) {
        assert!(
            !n.contains("weight_scale") && !n.contains("input_scale") && !n.ends_with("_scale"),
            "{n}"
        );
    }
    for &(name, dtype, fmt, flavour) in LLAMA_VENDOR {
        let (de, oe) = (dense.entry(name), orig.entry(name));
        assert_eq!(oe.dtype, dtype, "{name}");
        assert!(
            matches!(de.dtype, TensorDtype::F16 | TensorDtype::F32),
            "{name}: dense {:?}",
            de.dtype
        );
        // Dense carry rule: f16 exactly when every value is f16-exact.
        let dv = dense.values(name);
        let f16_exact = dv
            .iter()
            .all(|&v| half::f16::from_f32(v).to_f32().to_bits() == v.to_bits());
        assert_eq!(de.dtype == TensorDtype::F16, f16_exact, "{name}");
        // The original entry decodes to the dense carry's values, bit for bit.
        let ov = orig.values(name);
        assert_eq!(ov.len(), dv.len(), "{name}");
        assert!(
            ov.iter().zip(&dv).all(|(a, b)| a.to_bits() == b.to_bits()),
            "{name}: original decode != dense values"
        );
        for (b, store) in [(&dense, "dense"), (&orig, "original")] {
            let p = b.prov(name);
            assert_eq!(p["source_format"], fmt, "{name}");
            assert_eq!(p["store"], store, "{name}");
            assert_eq!(p["flavour"].as_str(), flavour, "{name}");
            assert_eq!(
                p["transplanted"].as_bool().unwrap_or(false),
                store == "original",
                "{name}"
            );
        }
    }
    // Every consumed checkpoint tensor is named.
    let src_of =
        |n: &str| -> Vec<String> { serde_json::from_value(orig.prov(n)["src"].clone()).unwrap() };
    assert_eq!(
        src_of("layers.0.self_attn.q_proj.weight"),
        [
            "model.layers.0.self_attn.q_proj.weight",
            "model.layers.0.self_attn.q_proj.weight_scale",
            "model.layers.0.self_attn.q_proj.weight_scale_2",
            "model.layers.0.self_attn.q_proj.input_scale",
        ]
    );
    assert_eq!(
        src_of("layers.0.self_attn.k_proj.weight"),
        [
            "model.layers.0.self_attn.k_proj.weight",
            "model.layers.0.self_attn.k_proj.weight_scale",
            "model.layers.0.self_attn.k_proj.weight_scale_2",
        ]
    );
    assert_eq!(
        src_of("layers.0.mlp.gate_proj.weight"),
        [
            "model.layers.0.mlp.gate_proj.weight",
            "model.layers.0.mlp.gate_proj.weight_scale"
        ]
    );
    assert_eq!(
        src_of("layers.0.self_attn.o_proj.weight"),
        [
            "model.layers.0.self_attn.o_proj.weight",
            "model.layers.0.self_attn.o_proj.weight_scale_inv"
        ]
    );
    assert_eq!(
        dense.prov("layers.0.self_attn.k_proj.weight")["src"],
        orig.prov("layers.0.self_attn.k_proj.weight")["src"]
    );
    // The rope row permutation moved whole rows of the q codes (permuted).
    assert_eq!(
        orig.prov("layers.0.self_attn.q_proj.weight")["permuted"],
        true
    );
}

#[test]
fn original_entries_carry_the_checkpoint_bytes() {
    let d = tmp();
    let src = d.path().join("src");
    llama_vendor(&src, false);
    let orig_p = d.path().join("orig.base");
    convert(&src, &orig_p, &["--store", "original"]).unwrap();
    let orig = Bundle::open(&orig_p);
    let hf = base_readers::hf::HfDir::open(&src).unwrap();
    let raw = |n: &str| hf.tensor_bytes(n).unwrap().to_vec();
    let region = |name: &str| {
        let e = orig.entry(name).clone();
        let b = orig.bytes(name).to_vec();
        let (c, s, p) = base_format::vendor::entry_regions(&e, &b);
        (e, c.to_vec(), s.to_vec(), p.to_vec())
    };
    // k_proj (no rope on a 1-kv-head k? llama permutes k too) — use the
    // un-permuted tensors for the byte identity: v, o, gate, up, down.
    let p = "model.layers.0";
    let (e, c, s, b) = region("layers.0.self_attn.v_proj.weight");
    assert_eq!(c, raw(&format!("{p}.self_attn.v_proj.weight")));
    assert_eq!(
        s,
        f32s(&[half::bf16::from_f32(0.0371).to_f32()]),
        "the bf16 scalar widened to f32"
    );
    assert!(b.is_empty());
    assert_eq!(
        e.block,
        Some([32, 64]),
        "per tensor: block = [every row, K]"
    );
    let (e, c, s, _) = region("layers.0.self_attn.o_proj.weight");
    assert_eq!(c, raw(&format!("{p}.self_attn.o_proj.weight")));
    assert_eq!(s, raw(&format!("{p}.self_attn.o_proj.weight_scale_inv")));
    assert_eq!(e.block, Some([48, 48]));
    assert_eq!(e.group_size, None);
    let (e, c, s, b) = region("layers.0.mlp.gate_proj.weight");
    assert_eq!(c, raw(&format!("{p}.mlp.gate_proj.weight")));
    assert_eq!(s, raw(&format!("{p}.mlp.gate_proj.weight_scale")));
    assert!(b.is_empty());
    assert_eq!(
        (e.group_size, e.scale_dtype),
        (Some(32), Some(base_format::ScaleDtype::E8m0))
    );
    assert_eq!(e.block, None);
    // nvfp4 modelopt pairs: [weight_scale_2, input_scale or 1.0].
    let (e, _, s, b) = region("layers.0.self_attn.q_proj.weight");
    assert_eq!(b, f32s(&[0.0123, 0.25]));
    assert_eq!(s.len(), 64 * 4);
    assert_eq!(
        (e.group_size, e.scale_dtype),
        (Some(16), Some(base_format::ScaleDtype::E4m3))
    );
    let (_, _, _, b) = region("layers.0.self_attn.k_proj.weight");
    assert_eq!(b, f32s(&[0.00731, 1.0]));
    // The header JSON spells the new dtypes and the block.
    let json = String::from_utf8(orig.reader.header().to_canonical_json().unwrap()).unwrap();
    assert!(json.contains("\"dtype\":\"fp8_e4m3\"") && json.contains("\"dtype\":\"mxfp8\""));
    assert!(json.contains("\"block\":[48,48]"));
}

/// modelopt's dense order forms the block scale first, `e2m1 * (s * g)`;
/// the `.base` nvfp4 value is `(e2m1 * s) * g`. With g not a power of two
/// they differ by at most one f32 ulp, only on codes ±1.5 / ±3 / ±6 (the
/// e2m1 levels that are not powers of two). The stacked flavour's dense
/// order IS the `.base` order, so it is exact for every global.
#[test]
fn modelopt_order_differs_by_at_most_one_ulp() {
    let d = tmp();
    let src = d.path().join("src");
    llama_vendor(&src, false);
    let (dense_p, orig_p) = (d.path().join("dense.base"), d.path().join("orig.base"));
    convert(&src, &dense_p, &[]).unwrap();
    convert(&src, &orig_p, &["--store", "original"]).unwrap();
    let (dense, orig) = (Bundle::open(&dense_p), Bundle::open(&orig_p));
    let mut differ = 0;
    for name in [
        "layers.0.self_attn.q_proj.weight",
        "layers.0.self_attn.k_proj.weight",
    ] {
        for (a, b) in orig.values(name).iter().zip(dense.values(name)) {
            if a.to_bits() != b.to_bits() {
                differ += 1;
                assert!(
                    (a.to_bits() as i64 - b.to_bits() as i64).abs() <= 1,
                    "{name}: {a} vs {b}"
                );
            }
        }
    }
    assert!(
        differ > 0,
        "the fixture should exercise the order difference"
    );
    // Everything else is exact for any scale.
    for &(name, ..) in &LLAMA_VENDOR[2..] {
        assert_eq!(orig.values(name), dense.values(name), "{name}");
    }
}

#[test]
fn a_format_list_stores_only_its_formats_original() {
    let d = tmp();
    let src = d.path().join("src");
    llama_vendor(&src, true);
    let out = d.path().join("mx.base");
    convert(&src, &out, &["--store", "original:mxfp8,fp8"]).unwrap();
    let b = Bundle::open(&out);
    for &(name, dtype, fmt, _) in LLAMA_VENDOR {
        let want_original = fmt != "nvfp4";
        assert_eq!(b.entry(name).dtype == dtype, want_original, "{name}");
        assert_eq!(
            b.prov(name)["store"],
            if want_original { "original" } else { "dense" }
        );
    }
    // bf16 tensors are the same under every policy.
    let dense_p = d.path().join("dense.base");
    convert(&src, &dense_p, &["--store", "dense"]).unwrap();
    let dense = Bundle::open(&dense_p);
    assert_eq!(
        dense.bytes("embed_tokens.weight"),
        b.bytes("embed_tokens.weight")
    );
    assert_eq!(
        dense.entry("embed_tokens.weight").dtype,
        b.entry("embed_tokens.weight").dtype
    );
}

fn store_message(r: Result<()>) -> String {
    let e = r.expect_err("must refuse");
    let s = e
        .chain()
        .find_map(|c| c.downcast_ref::<StoreRefusal>())
        .unwrap_or_else(|| panic!("not a store refusal: {e:#}"));
    s.to_string()
}

#[test]
fn unknown_policies_and_formats_are_refused() {
    for bad in [
        "originl",
        "original:fp9",
        "original:nvfp4,",
        "dense:fp8",
        "original:",
    ] {
        let m = store_message(StorePolicy::parse(bad).map(|_| ()));
        assert!(m.starts_with("store: "), "{bad}: {m}");
    }
    assert_eq!(
        StorePolicy::parse(" dense ").unwrap(),
        StorePolicy::default()
    );
    let all = StorePolicy::parse("original").unwrap();
    assert_eq!(all, StorePolicy::parse("original:fp8,nvfp4,mxfp8").unwrap());
}

/// fp8 scales cover blocks of rows: the llama rope permutation of q / k moves
/// rows within each head, so it is lossless on a per-tensor scale (one block)
/// and on blocks a head never straddles — the codes move, the scales stay —
/// and refused on blocks smaller than a head.
#[test]
fn an_fp8_rope_permutation_is_original_only_within_its_scale_blocks() {
    let d = tmp();
    let src = d.path().join("src");
    std::fs::create_dir_all(&src).unwrap();
    let cfg = serde_json::json!({"model_type": "llama", "hidden_size": H, "intermediate_size": FF,
        "num_hidden_layers": 1, "num_attention_heads": 2, "num_key_value_heads": 1, "head_dim": 32,
        "vocab_size": V, "rms_norm_eps": 1e-5, "rope_theta": 10000.0, "max_position_embeddings": 512,
        "tie_word_embeddings": true, "bos_token_id": 1, "eos_token_id": 2});
    std::fs::write(src.join("config.json"), cfg.to_string()).unwrap();
    let mut r = Rng(7);
    let p = "model.layers.0";
    let mut ts = vec![
        bf16_t(&mut r, "model.embed_tokens.weight", &[V, H]),
        bf16_t(&mut r, "model.norm.weight", &[H]),
        bf16_t(&mut r, &format!("{p}.input_layernorm.weight"), &[H]),
        bf16_t(
            &mut r,
            &format!("{p}.post_attention_layernorm.weight"),
            &[H],
        ),
        bf16_t(&mut r, &format!("{p}.self_attn.k_proj.weight"), &[32, H]),
        bf16_t(&mut r, &format!("{p}.self_attn.v_proj.weight"), &[32, H]),
        bf16_t(&mut r, &format!("{p}.self_attn.o_proj.weight"), &[H, 64]),
        bf16_t(&mut r, &format!("{p}.mlp.gate_proj.weight"), &[FF, H]),
        bf16_t(&mut r, &format!("{p}.mlp.up_proj.weight"), &[FF, H]),
        bf16_t(&mut r, &format!("{p}.mlp.down_proj.weight"), &[H, FF]),
    ];
    ts.extend(fp8_per_tensor(
        &mut r,
        &format!("{p}.self_attn.q_proj"),
        &[64, H],
        0.5,
    ));
    write_safetensors(&src.join("model.safetensors"), &ts);
    // per tensor: stored original, its provenance names the permutation's heads
    convert(&src, &d.path().join("o.base"), &["--store", "original"]).unwrap();
    let o = Bundle::open(&d.path().join("o.base"));
    let q = &o.prov["tensors"]["layers.0.self_attn.q_proj.weight"];
    assert_eq!(q["transplanted"], true, "{q}");
    assert_eq!(q["permuted"], true, "{q}");
    assert_eq!(q["rope_heads"], 2, "{q}");
    convert(&src, &d.path().join("d.base"), &[]).unwrap();
    // [16, 16] blocks under 32-row heads: a row leaves its block, refused
    let mut cfg = cfg;
    cfg["quantization_config"] =
        serde_json::json!({"quant_method": "fp8", "fmt": "e4m3", "weight_block_size": [16, 16]});
    std::fs::write(src.join("config.json"), cfg.to_string()).unwrap();
    let blk: Vec<StTensor> = fp8_block(&mut r, &format!("{p}.self_attn.q_proj"), 64, H, 16);
    ts.retain(|t| !t.0.starts_with(&format!("{p}.self_attn.q_proj")));
    ts.extend(blk);
    write_safetensors(&src.join("model.safetensors"), &ts);
    let m = store_message(convert(
        &src,
        &d.path().join("o2.base"),
        &["--store", "original"],
    ));
    assert!(
        m.starts_with("store: layers.0.self_attn.q_proj.weight"),
        "{m}"
    );
    assert!(m.contains("out of its block"), "{m}");
    convert(&src, &d.path().join("d2.base"), &[]).unwrap();
}

#[test]
fn moe_stacks_store_region_wise() {
    let d = tmp();
    let src = d.path().join("src");
    qwen3_moe_vendor(&src);
    let (dense_p, orig_p) = (d.path().join("dense.base"), d.path().join("orig.base"));
    convert(&src, &dense_p, &[]).unwrap();
    convert(&src, &orig_p, &["--store", "original"]).unwrap();
    let (dense, orig) = (Bundle::open(&dense_p), Bundle::open(&orig_p));
    assert_eq!(canonical_names(&dense), canonical_names(&orig));
    let hf = base_readers::hf::HfDir::open(&src).unwrap();
    let raw = |n: &str| hf.tensor_bytes(n).unwrap().to_vec();
    // Layer 0: a stack of per-expert modelopt tensors, one pair per source.
    let up = "layers.0.mlp.experts.up_proj.weight";
    let up = canonical_names(&orig)
        .into_iter()
        .find(|n| n.starts_with("layers.0.") && n.contains("up") && n.contains("exps"))
        .unwrap_or(up.to_string());
    let e = orig.entry(&up).clone();
    assert_eq!(e.dtype, TensorDtype::Nvfp4);
    assert_eq!(e.shape, [E, MF, H]);
    let (codes, scales, pairs) = base_format::vendor::entry_regions(&e, orig.bytes(&up));
    let want_codes: Vec<u8> = (0..E)
        .flat_map(|x| raw(&format!("model.layers.0.mlp.experts.{x}.up_proj.weight")))
        .collect();
    let want_scales: Vec<u8> = (0..E)
        .flat_map(|x| {
            raw(&format!(
                "model.layers.0.mlp.experts.{x}.up_proj.weight_scale"
            ))
        })
        .collect();
    let want_pairs: Vec<f32> = (0..E)
        .flat_map(|x| [2f32.powi(-5 - x as i32), 0.5])
        .collect();
    assert_eq!(codes, want_codes, "codes region-wise, expert 0 first");
    assert_eq!(scales, want_scales, "scales region-wise, expert 0 first");
    assert_eq!(
        pairs,
        f32s(&want_pairs),
        "one [scale_2, input_scale] per source"
    );
    assert_eq!(orig.prov(&up)["stack"]["count"], E);
    assert_eq!(
        orig.prov(&up)["src"].as_array().unwrap().len() as u64,
        4 * E
    );
    // Layer 1: the stacked flavour (one pair per expert: amax / den, 1.0)
    // and an mxfp8 stack.
    let gu = canonical_names(&orig)
        .into_iter()
        .find(|n| n.starts_with("layers.1.") && n.contains("gate_up"))
        .expect("a layer-1 gate_up stack");
    let e = orig.entry(&gu).clone();
    assert_eq!(e.dtype, TensorDtype::Nvfp4);
    assert_eq!(orig.prov(&gu)["flavour"], "stacked");
    let amax = hf
        .tensor_to_f32("model.layers.1.mlp.experts.gate_up_proj_amax")
        .unwrap();
    let (_, _, pairs) = base_format::vendor::entry_regions(&e, orig.bytes(&gu));
    let want: Vec<f32> = amax.iter().flat_map(|a| [a / 2688.0, 1.0]).collect();
    assert_eq!(pairs, f32s(&want));
    assert_eq!(
        orig.prov(&gu)["src"],
        serde_json::json!([
            "model.layers.1.mlp.experts.gate_up_proj",
            "model.layers.1.mlp.experts.gate_up_proj_scale",
            "model.layers.1.mlp.experts.gate_up_proj_amax",
            "model.layers.1.mlp.experts.gate_up_proj_outer_scale_denominator",
        ])
    );
    let down = canonical_names(&orig)
        .into_iter()
        .find(|n| n.starts_with("layers.1.") && n.contains("down") && n.contains("exps"))
        .expect("a layer-1 down stack");
    assert_eq!(orig.entry(&down).dtype, TensorDtype::Mxfp8);
    // Every vendor tensor decodes to the dense carry exactly (powers-of-two
    // modelopt globals; stacked and mxfp8 exact for any).
    for n in [up.as_str(), gu.as_str(), down.as_str()] {
        assert_eq!(orig.values(n), dense.values(n), "{n}");
        assert_eq!(dense.prov(n)["store"], "dense");
    }
}

/// The mapper's row-permutation hook (`HfMapper::row_permutation`), on a
/// stacked gate/up shipped interleaved: the dense values and the original
/// rows of codes and scales are permuted the same way, per expert, and the
/// provenance says `interleave_rows`.
#[test]
fn interleave_rows_permutes_values_and_whole_rows() {
    let d = tmp();
    let src = d.path().join("src");
    qwen3_moe_vendor(&src);
    let hook = |n: &str, _: &[u64]| {
        n.ends_with("experts.gate_up_proj")
            .then_some(RowPermutation::InterleaveRows)
    };
    let (dense_p, orig_p) = (d.path().join("dense.base"), d.path().join("orig.base"));
    convert_with_perm(&src, &dense_p, "dense", &hook).unwrap();
    convert_with_perm(&src, &orig_p, "original", &hook).unwrap();
    let (dense, orig) = (Bundle::open(&dense_p), Bundle::open(&orig_p));
    let gu = canonical_names(&orig)
        .into_iter()
        .find(|n| n.starts_with("layers.1.") && n.contains("gate_up"))
        .unwrap();
    for b in [&dense, &orig] {
        assert_eq!(b.prov(&gu)["transform"], "interleave_rows");
    }
    let hf = base_readers::hf::HfDir::open(&src).unwrap();
    let shape = [E, 2 * MF, H];
    let map = RowPermutation::InterleaveRows.map(2 * MF as usize).unwrap();
    let want = base_format::vendor::permute_rows_f32(
        &hf.tensor_to_f32("model.layers.1.mlp.experts.gate_up_proj")
            .unwrap(),
        &shape,
        &map,
    )
    .unwrap();
    assert_eq!(dense.values(&gu), want);
    assert_eq!(orig.values(&gu), want);
    // Whole rows of codes moved: expert 1's output row 1 is its input row 2.
    let e = orig.entry(&gu).clone();
    let (codes, scales, _) = base_format::vendor::entry_regions(&e, orig.bytes(&gu));
    let raw = hf
        .tensor_bytes("model.layers.1.mlp.experts.gate_up_proj")
        .unwrap();
    let (rows, row) = (2 * MF as usize, H as usize / 2);
    let at =
        |b: &[u8], e: usize, r: usize| b[(e * rows + r) * row..(e * rows + r + 1) * row].to_vec();
    assert_eq!(at(codes, 1, 1), at(raw, 1, 2));
    assert_eq!(at(codes, 1, MF as usize), at(raw, 1, 1));
    let raw_s = hf
        .tensor_bytes("model.layers.1.mlp.experts.gate_up_proj_scale")
        .unwrap();
    let srow = H as usize / 16;
    assert_eq!(
        scales[(rows + 1) * srow..(rows + 2) * srow],
        raw_s[(rows + 2) * srow..(rows + 3) * srow]
    );
    // The tensors the hook does not name are untouched.
    let down = canonical_names(&orig)
        .into_iter()
        .find(|n| n.starts_with("layers.1.") && n.contains("down") && n.contains("exps"))
        .unwrap();
    assert!(orig.prov(&down).get("transform").is_none());
}

#[test]
fn activations_are_recorded_in_the_header() {
    let d = tmp();
    let src = d.path().join("src");
    llama_vendor(&src, true);
    let spec = serde_json::json!({"format": "nvfp4", "scope": "experts"});
    let out = d.path().join("a.base");
    convert(&src, &out, &["--activations", &spec.to_string()]).unwrap();
    assert_eq!(
        BaseReader::open(&out).unwrap().header().activations,
        Some(spec)
    );
    let out = d.path().join("n.base");
    convert(&src, &out, &["--activations", "null"]).unwrap();
    let r = BaseReader::open(&out).unwrap();
    assert_eq!(r.header().activations, Some(serde_json::Value::Null));
    assert!(String::from_utf8(r.header().to_canonical_json().unwrap())
        .unwrap()
        .contains("\"activations\":null"));
    let out = d.path().join("x.base");
    convert(&src, &out, &[]).unwrap();
    let r = BaseReader::open(&out).unwrap();
    assert_eq!(r.header().activations, None);
    assert!(!String::from_utf8(r.header().to_canonical_json().unwrap())
        .unwrap()
        .contains("activations"));
}

/// `merge` carries vendor entries through (the full rewrite: the overlay
/// replaces an mxfp8 entry by an f16 one), and `fakequant` decodes them.
#[test]
fn merge_and_fakequant_handle_vendor_entries() {
    let d = tmp();
    let src = d.path().join("src");
    llama_vendor(&src, true);
    let orig_p = d.path().join("orig.base");
    convert(&src, &orig_p, &["--store", "original"]).unwrap();
    let orig = Bundle::open(&orig_p);
    // An overlay that replaces the final norm (dense, same length: in place)
    // and the gate projection (f16 over mxfp8: a full rewrite).
    let ov_p = d.path().join("ov.base");
    {
        let mut h = orig.reader.header().clone();
        h.tensors.clear();
        h.mmproj = None;
        h.speculator = None;
        h.provenance = None;
        let mut w = base_format::BaseWriter::create(&ov_p, h).unwrap();
        let norm = orig
            .reader
            .header()
            .tensors
            .iter()
            .find(|t| t.shape.len() == 1)
            .unwrap()
            .name
            .clone();
        for name in [norm.as_str(), "layers.0.mlp.gate_proj.weight"] {
            let mut e = orig.entry(name).clone();
            let n: u64 = e.shape.iter().product();
            let data: Vec<u8> = (0..n)
                .flat_map(|_| half::f16::from_f32(0.5).to_le_bytes())
                .collect();
            e.dtype = TensorDtype::F16;
            e.length = data.len() as u64;
            (e.scale_offset, e.scale_length, e.bias_offset, e.bias_length) =
                (None, None, None, None);
            (e.group_size, e.scale_dtype, e.block) = (None, None, None);
            w.add_tensor(base_format::TensorPayload { entry: e, data });
        }
        w.finish().unwrap();
    }
    let merged_p = d.path().join("merged.base");
    overlay::cmd_merge(overlay::MergeArgs {
        base: orig_p.clone(),
        overlays: vec![ov_p],
        output: merged_p.clone(),
        lm_only: false,
        keep_speculator: false,
    })
    .unwrap();
    let merged = Bundle::open(&merged_p);
    assert_eq!(
        merged.entry("layers.0.mlp.gate_proj.weight").dtype,
        TensorDtype::F16
    );
    for &(name, ..) in LLAMA_VENDOR
        .iter()
        .filter(|v| v.0 != "layers.0.mlp.gate_proj.weight")
    {
        let (a, b) = (orig.entry(name), merged.entry(name));
        assert_eq!(
            (a.dtype, a.block, a.group_size, a.scale_dtype),
            (b.dtype, b.block, b.group_size, b.scale_dtype)
        );
        assert_eq!(
            (a.scale_length, a.bias_length),
            (b.scale_length, b.bias_length)
        );
        assert_eq!(orig.bytes(name), merged.bytes(name), "{name}");
    }
    // fakequant's f32 image is the exact decode.
    let name = "layers.0.self_attn.o_proj.weight";
    let e = orig.entry(name);
    let want = decode_entry(e, orig.bytes(name)).unwrap().unwrap();
    assert_eq!(orig.values(name), want);
}

#[test]
fn formats_json_lists_every_format_both_ways() {
    let j = formats_json();
    assert_eq!(j["store"]["fp8"]["original"], "fp8_e4m3");
    assert_eq!(j["store"]["nvfp4"]["original"], "nvfp4");
    assert_eq!(
        j["store"]["nvfp4"]["flavours"],
        serde_json::json!(["modelopt", "stacked"])
    );
    assert_eq!(j["store"]["mxfp8"]["original"], "mxfp8");
    for f in ["fp8", "nvfp4", "mxfp8"] {
        assert_eq!(j["store"][f]["dense"], true);
    }
    let dtypes: Vec<String> = serde_json::from_value(j["dtypes"].clone()).unwrap();
    for d in ["f16", "bf16", "f32", "nvfp4", "mxfp8", "fp8_e4m3"] {
        assert!(dtypes.iter().any(|x| x == d), "{d}");
    }
}

/// Writes `<dir>/{llama,moe}/` checkpoints and `<dir>/{llama,moe}.{dense,original}.base`
/// for the engine's load test (run by `tests/scripts/test_store_formats.sh`).
#[test]
#[ignore]
fn write_store_fixtures() {
    let Some(dir) = std::env::var_os("BASERT_STORE_FIXTURES_OUT").map(PathBuf::from) else {
        panic!("set BASERT_STORE_FIXTURES_OUT");
    };
    std::fs::create_dir_all(&dir).unwrap();
    llama_vendor(&dir.join("llama"), true);
    qwen3_moe_vendor(&dir.join("moe"));
    for m in ["llama", "moe"] {
        convert(
            &dir.join(m),
            &dir.join(format!("{m}.dense.base")),
            &["--store", "dense"],
        )
        .unwrap();
        convert(
            &dir.join(m),
            &dir.join(format!("{m}.original.base")),
            &["--store", "original"],
        )
        .unwrap();
    }
}
