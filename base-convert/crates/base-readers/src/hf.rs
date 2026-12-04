//! HuggingFace safetensors directory reader.
//!
//! A HF model directory looks like:
//! ```text
//!   model_dir/
//!     config.json                      (required)
//!     tokenizer.json                   (preferred)
//!     tokenizer_config.json            (optional)
//!     model.safetensors                (single-shard case)
//!   OR
//!     model-00001-of-00004.safetensors (sharded)
//!     ...
//!     model.safetensors.index.json     (maps tensor name → shard)
//! ```
//!
//! This reader opens all shards mmap-style and presents a unified
//! tensor listing. Safetensors from HF is mostly unquantized
//! (F32/F16/BF16); MLX-quantized safetensors go through the `mlx`
//! module instead. The vendor-quantized HF layouts are recognised per
//! tensor at open (`STORE_CONTRACT.md` §1) and presented as ONE logical
//! tensor under the codes' name, its scale / sidecar tensors hidden from
//! `tensor_names`:
//!
//! - `fp8`: e4m3 `<s>.weight` with an f32 `<s>.weight_scale_inv` block
//!   grid (`quantization_config.weight_block_size`, DeepSeek-V3 / GLM-5.3)
//!   or a one-value `<s>.weight_scale` (per tensor);
//! - `nvfp4`, flavour `modelopt`: U8 `<s>.weight` codes + F8_E4M3
//!   `<s>.weight_scale` + `<s>.weight_scale_2` (+ optional `input_scale`);
//! - `nvfp4`, flavour `stacked` (Inkling 2): U8 `<p>` + `<p>_scale` +
//!   `<p>_amax` + `<p>_outer_scale_denominator`;
//! - `mxfp8`: F8_E4M3 `<p>` + U8 ue8m0 `<p>_scale` per (row, 32 columns).
//!
//! `tensor_to_f32` decodes each exactly (the flavour's own order, in f32);
//! `stored_payload` hands back the source's bytes in the `.base` layout of
//! the format (`base_format::vendor`) for `--store original`. Which one the
//! converter uses is its `--store` policy's business, never this reader's.

use crate::safetensors::{SafetensorsFile, StDtype, StTensorInfo};
use anyhow::{bail, Context, Result};
pub use base_format::vendor::e4m3fn_to_f32;
use base_format::vendor::StoredPayload;
use base_format::{ScaleDtype, TensorDtype};
use serde::Deserialize;
use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

pub struct HfDir {
    pub model_dir: PathBuf,
    pub config: serde_json::Value,
    pub tokenizer_json: Option<serde_json::Value>,
    pub tokenizer_config: Option<serde_json::Value>,
    /// Contents of `chat_template.jinja` if the HF checkpoint stores its
    /// chat template as a separate file (Gemma 4 family does this — the
    /// template uses `<|turn>` / `<|channel>` markers with conditional
    /// thinking-mode logic that doesn't fit the JSON `chat_template`
    /// string convention older Gemmas used). The converter copies this
    /// verbatim into the bundle's tokenizer header so the runtime can
    /// reach it without re-downloading the source dir.
    pub chat_template_jinja: Option<String>,
    shards: Vec<SafetensorsFile>,
    /// name → (shard_idx, tensor_idx)
    lookup: BTreeMap<String, (usize, usize)>,
    /// Vendor-quantized tensors, by the codes tensor's name.
    vendor: BTreeMap<String, VendorTensor>,
    /// Their scale / sidecar tensors, hidden from `tensor_names`.
    vendor_parts: BTreeSet<String>,
}

/// A checkpoint's vendor quantization format (`STORE_CONTRACT.md` §1).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum VendorFormat {
    Fp8,
    Nvfp4,
    Mxfp8,
}

impl VendorFormat {
    pub const ALL: [VendorFormat; 3] =
        [VendorFormat::Fp8, VendorFormat::Nvfp4, VendorFormat::Mxfp8];

    /// Canonical name: `fp8` | `nvfp4` | `mxfp8`.
    pub fn name(self) -> &'static str {
        match self {
            VendorFormat::Fp8 => "fp8",
            VendorFormat::Nvfp4 => "nvfp4",
            VendorFormat::Mxfp8 => "mxfp8",
        }
    }

    pub fn from_name(s: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|f| f.name() == s)
    }

    /// The `.base` dtype `--store original` writes it as.
    pub fn stored_dtype(self) -> TensorDtype {
        match self {
            VendorFormat::Fp8 => TensorDtype::Fp8E4m3,
            VendorFormat::Nvfp4 => TensorDtype::Nvfp4,
            VendorFormat::Mxfp8 => TensorDtype::Mxfp8,
        }
    }
}

/// The two nvfp4 layouts: ModelOpt per-tensor (`weight_scale_2`) and the
/// stacked expert form with a per-expert `amax / outer_scale_denominator`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Nvfp4Flavour {
    Modelopt,
    Stacked,
}

impl Nvfp4Flavour {
    pub fn name(self) -> &'static str {
        match self {
            Nvfp4Flavour::Modelopt => "modelopt",
            Nvfp4Flavour::Stacked => "stacked",
        }
    }
}

/// One vendor-quantized checkpoint tensor: its format and the checkpoint
/// tensors that make it up.
#[derive(Debug, Clone)]
pub struct VendorTensor {
    pub format: VendorFormat,
    /// nvfp4 only.
    pub flavour: Option<Nvfp4Flavour>,
    /// Logical (decoded) shape, outermost first (nvfp4: K = 2 x code bytes).
    pub shape: Vec<u64>,
    /// fp8: the `[bo, bi]` scale block (per tensor: `[every row, K]`).
    pub block: Option<[u64; 2]>,
    /// The codes tensor (the name the tensor is listed under).
    pub codes: String,
    /// The block scales (fp8 `weight_scale_inv` / `weight_scale`, nvfp4 e4m3,
    /// mxfp8 ue8m0).
    pub scale: String,
    /// nvfp4 modelopt: `weight_scale_2`, and `input_scale` when shipped.
    pub scale_2: Option<String>,
    pub input_scale: Option<String>,
    /// nvfp4 stacked: `_amax` and `_outer_scale_denominator`.
    pub amax: Option<String>,
    pub denominator: Option<String>,
}

impl VendorTensor {
    /// Every checkpoint tensor consumed, codes first.
    pub fn sources(&self) -> Vec<String> {
        let mut v = vec![self.codes.clone(), self.scale.clone()];
        for p in [
            &self.scale_2,
            &self.input_scale,
            &self.amax,
            &self.denominator,
        ]
        .into_iter()
        .flatten()
        {
            v.push(p.clone());
        }
        v
    }
}

#[derive(Deserialize)]
struct ShardIndex {
    weight_map: BTreeMap<String, String>,
}

impl HfDir {
    pub fn open<P: AsRef<Path>>(dir: P) -> Result<Self> {
        let dir = dir.as_ref().to_path_buf();
        if !dir.is_dir() {
            bail!("{:?} is not a directory", dir);
        }

        let config_path = dir.join("config.json");
        let config_bytes =
            std::fs::read(&config_path).with_context(|| format!("reading {:?}", config_path))?;
        let (config_bytes, n_nonfinite) = sanitize_python_json(&config_bytes);
        if n_nonfinite > 0 {
            eprintln!(
                "  note: config.json contains {n_nonfinite} bare Infinity/NaN literal(s) \
                 (Python's json.dump emits these; they are not valid JSON) — read as null"
            );
        }
        let config: serde_json::Value =
            serde_json::from_slice(&config_bytes).context("parsing config.json")?;

        // Qwen4 ships a tiktoken-based remote-code tokenizer at the root
        // (`tiktoken.model`, a `tokenizer_config.json` naming
        // `Qwen4Tokenizer`) and the HF-compatible set — `tokenizer.json`, its
        // own `tokenizer_config.json` and `chat_template.jinja` — under
        // `tokenizer-compat/`. With no root `tokenizer.json`, read all three
        // from there as one set: the root config describes the remote-code
        // tokenizer, not the BPE one the runtime loads.
        let tok_dir = {
            let compat = dir.join("tokenizer-compat");
            if !dir.join("tokenizer.json").exists() && compat.join("tokenizer.json").exists() {
                compat
            } else {
                dir.to_path_buf()
            }
        };
        let tokenizer_json = read_optional_json(&tok_dir.join("tokenizer.json"))?;
        let tokenizer_config = read_optional_json(&tok_dir.join("tokenizer_config.json"))?;
        // HF stores the chat template in one of two places. Recent checkpoints
        // (Gemma 4 onwards) put it in a standalone `chat_template.jinja` file —
        // useful when the template wants multi-line Jinja or conditional
        // thinking-mode logic that doesn't survive JSON string escaping.
        // Older checkpoints (Qwen, Llama, Mistral, Gemma 3) keep it inside
        // `tokenizer_config.json` under the `chat_template` key. Read either,
        // preferring the standalone file when both exist.
        let chat_template_jinja = {
            let p = tok_dir.join("chat_template.jinja");
            if p.exists() {
                Some(std::fs::read_to_string(&p).with_context(|| format!("reading {:?}", p))?)
            } else {
                tokenizer_config
                    .as_ref()
                    .and_then(|tc| tc.get("chat_template"))
                    .and_then(|v| v.as_str())
                    .map(|s| s.to_string())
            }
        };

        // Discover shards. Prefer the index.json path if present.
        let index_path = dir.join("model.safetensors.index.json");
        let (shard_paths, routing): (Vec<PathBuf>, Option<BTreeMap<String, String>>) =
            if index_path.exists() {
                let idx_bytes = std::fs::read(&index_path)?;
                let idx: ShardIndex =
                    serde_json::from_slice(&idx_bytes).context("parsing shard index")?;
                let mut shards: Vec<PathBuf> = idx
                    .weight_map
                    .values()
                    .cloned()
                    .collect::<std::collections::HashSet<_>>()
                    .into_iter()
                    .map(|name| dir.join(name))
                    .collect();
                shards.sort();
                (shards, Some(idx.weight_map))
            } else {
                // Glob for model*.safetensors.
                let mut paths: Vec<PathBuf> = std::fs::read_dir(&dir)?
                    .filter_map(|e| e.ok().map(|e| e.path()))
                    .filter(|p| {
                        p.extension().and_then(|e| e.to_str()) == Some("safetensors")
                            && p.file_name()
                                .and_then(|n| n.to_str())
                                .map(|n| n.starts_with("model"))
                                .unwrap_or(false)
                    })
                    .collect();
                paths.sort();
                if paths.is_empty() {
                    bail!("no .safetensors shards in {:?}", dir);
                }
                (paths, None)
            };

        let mut shards = Vec::with_capacity(shard_paths.len());
        for p in &shard_paths {
            shards
                .push(SafetensorsFile::open(p).with_context(|| format!("opening shard {:?}", p))?);
        }

        // Build a name → (shard_idx, tensor_idx) lookup.
        let mut lookup = BTreeMap::new();
        if let Some(map) = &routing {
            for (tensor_name, shard_name) in map {
                let shard_idx = shard_paths
                    .iter()
                    .position(|p| {
                        p.file_name().and_then(|n| n.to_str()) == Some(shard_name.as_str())
                    })
                    .with_context(|| format!("shard {shard_name} not found"))?;
                let tensor_idx = shards[shard_idx]
                    .tensors
                    .iter()
                    .position(|t| t.name == *tensor_name)
                    .with_context(|| {
                        format!("tensor {tensor_name} declared in index but missing in shard")
                    })?;
                lookup.insert(tensor_name.clone(), (shard_idx, tensor_idx));
            }
        } else {
            for (si, shard) in shards.iter().enumerate() {
                for (ti, t) in shard.tensors.iter().enumerate() {
                    if lookup.insert(t.name.clone(), (si, ti)).is_some() {
                        bail!("duplicate tensor across shards: {}", t.name);
                    }
                }
            }
        }

        let mut hf = Self {
            model_dir: dir,
            config,
            tokenizer_json,
            tokenizer_config,
            chat_template_jinja,
            shards,
            lookup,
            vendor: BTreeMap::new(),
            vendor_parts: BTreeSet::new(),
        };
        hf.detect_vendor_tensors()?;
        Ok(hf)
    }

    /// `quantization_config.weight_block_size` of a `quant_method: fp8`
    /// checkpoint (refusing a non-e4m3 `fmt` or a malformed block).
    fn fp8_config_block(&self) -> Result<Option<[u64; 2]>> {
        let Some(qc) = self.config.get("quantization_config") else {
            return Ok(None);
        };
        if qc.get("quant_method").and_then(|v| v.as_str()) != Some("fp8") {
            return Ok(None);
        }
        if let Some(fmt) = qc.get("fmt").and_then(|v| v.as_str()) {
            if fmt != "e4m3" {
                bail!("fp8 checkpoint with fmt {fmt:?}: only e4m3 is supported");
            }
        }
        let Some(bs) = qc.get("weight_block_size") else {
            return Ok(None); // a per-tensor fp8 checkpoint declares no block
        };
        let bs: Vec<u64> = bs
            .as_array()
            .map(|a| a.iter().filter_map(|x| x.as_u64()).collect())
            .unwrap_or_default();
        if bs.len() != 2 || bs.contains(&0) {
            bail!(
                "fp8 checkpoint: quantization_config.weight_block_size must be \
                 [rows, cols], got {:?}",
                qc.get("weight_block_size")
            );
        }
        Ok(Some([bs[0], bs[1]]))
    }

    fn info_of(&self, name: &str) -> Option<&StTensorInfo> {
        let &(si, ti) = self.lookup.get(name)?;
        Some(&self.shards[si].tensors[ti])
    }

    /// Recognise every vendor-quantized tensor (`STORE_CONTRACT.md` §1) and
    /// check its parts' shapes, so a malformed checkpoint fails at open
    /// rather than mid-convert.
    fn detect_vendor_tensors(&mut self) -> Result<()> {
        let block = self.fp8_config_block()?;
        let numel = |i: &StTensorInfo| -> u64 { i.shape.iter().product() };
        let float_dtype = |d: StDtype| matches!(d, StDtype::F32 | StDtype::Bf16 | StDtype::F16);
        let mut found: Vec<VendorTensor> = Vec::new();
        for (name, &(si, ti)) in &self.lookup {
            let info = &self.shards[si].tensors[ti];
            let get = |n: &str| self.info_of(n);
            match info.dtype {
                StDtype::F8E4m3 => {
                    // fp8 block (`<s>.weight_scale_inv`) first, then the one
                    // `_scale` name that is fp8 per-tensor (a float scalar)
                    // or mxfp8 (U8 ue8m0 grid): `<s>.weight` + `_scale` is
                    // both `<s>.weight_scale` and `<p>_scale`.
                    if let Some(stem) = name.strip_suffix(".weight") {
                        let inv = format!("{stem}.weight_scale_inv");
                        if let Some(sinfo) = get(&inv) {
                            let Some([bo, bi]) = block else {
                                bail!(
                                    "{name} is F8_E4M3 with a weight_scale_inv sibling, but config.json \
                                     declares no fp8 quantization_config (weight_block_size unknown)"
                                );
                            };
                            if info.shape.len() != 2 {
                                bail!(
                                    "fp8 block weight {name} has shape {:?}; only 2-D is supported",
                                    info.shape
                                );
                            }
                            let want = [info.shape[0].div_ceil(bo), info.shape[1].div_ceil(bi)];
                            if sinfo.shape != want || !float_dtype(sinfo.dtype) {
                                bail!(
                                    "{inv} has shape {:?} ({:?}); {name} {:?} at block [{bo}, {bi}] needs \
                                     {:?} (F32 / BF16)",
                                    sinfo.shape,
                                    sinfo.dtype,
                                    info.shape,
                                    want
                                );
                            }
                            found.push(VendorTensor {
                                format: VendorFormat::Fp8,
                                flavour: None,
                                shape: info.shape.clone(),
                                block: Some([bo, bi]),
                                codes: name.clone(),
                                scale: inv,
                                scale_2: None,
                                input_scale: None,
                                amax: None,
                                denominator: None,
                            });
                            continue;
                        }
                    }
                    let scale = format!("{name}_scale");
                    let Some(sinfo) = get(&scale) else {
                        continue; // unscaled e4m3: refused by tensor_to_f32
                    };
                    if info.shape.len() < 2 {
                        bail!(
                            "{name}: an F8_E4M3 weight must be at least 2-D, got {:?}",
                            info.shape
                        );
                    }
                    let k = info.shape[info.shape.len() - 1];
                    let rows: u64 = info.shape[..info.shape.len() - 1].iter().product();
                    if float_dtype(sinfo.dtype) && numel(sinfo) == 1 {
                        // Per tensor: one scale whose block is the whole
                        // tensor, [every row, K].
                        found.push(VendorTensor {
                            format: VendorFormat::Fp8,
                            flavour: None,
                            shape: info.shape.clone(),
                            block: Some([rows, k]),
                            codes: name.clone(),
                            scale,
                            scale_2: None,
                            input_scale: None,
                            amax: None,
                            denominator: None,
                        });
                    } else if sinfo.dtype == StDtype::U8 {
                        if get(&format!("{name}_amax")).is_some() {
                            bail!("{name}: F8_E4M3 codes with a U8 `_scale` and an `_amax` match no known vendor layout");
                        }
                        let mut want = info.shape.clone();
                        *want.last_mut().unwrap() = k.div_ceil(32);
                        if sinfo.shape != want {
                            bail!(
                                "mxfp8 {name} {:?}: {scale} has shape {:?}, one ue8m0 per (row, 32 columns) is {want:?}",
                                info.shape,
                                sinfo.shape
                            );
                        }
                        found.push(VendorTensor {
                            format: VendorFormat::Mxfp8,
                            flavour: None,
                            shape: info.shape.clone(),
                            block: None,
                            codes: name.clone(),
                            scale,
                            scale_2: None,
                            input_scale: None,
                            amax: None,
                            denominator: None,
                        });
                    } else {
                        bail!(
                            "{name}: F8_E4M3 codes with {scale} {:?} {:?}: neither a one-value fp8 \
                             scale nor an mxfp8 U8 ue8m0 grid",
                            sinfo.dtype,
                            sinfo.shape
                        );
                    }
                }
                StDtype::U8 => {
                    let nvfp4_shape = |scale: &str| -> Result<Vec<u64>> {
                        let sinfo = get(scale).expect("caller checked");
                        if info.shape.is_empty() {
                            bail!("nvfp4 codes {name} are a scalar");
                        }
                        let mut logical = info.shape.clone();
                        *logical.last_mut().unwrap() *= 2;
                        let k = *logical.last().unwrap();
                        let mut want = logical.clone();
                        *want.last_mut().unwrap() = k / 16;
                        if k % 16 != 0 || sinfo.shape != want || sinfo.dtype != StDtype::F8E4m3 {
                            bail!(
                                "nvfp4 {name} (logical {logical:?}): {scale} is {:?} {:?}, one e4m3 per 16 \
                                 along K is F8_E4M3 {want:?}",
                                sinfo.dtype,
                                sinfo.shape
                            );
                        }
                        Ok(logical)
                    };
                    if let Some(stem) = name.strip_suffix(".weight") {
                        let scale = format!("{stem}.weight_scale");
                        let scale_2 = format!("{stem}.weight_scale_2");
                        if get(&scale).is_some_and(|i| i.dtype == StDtype::F8E4m3) {
                            if let Some(s2) = get(&scale_2) {
                                let shape = nvfp4_shape(&scale)?;
                                if numel(s2) != 1 || !float_dtype(s2.dtype) {
                                    bail!(
                                        "{scale_2} must be one f32 value, got {:?} {:?}",
                                        s2.dtype,
                                        s2.shape
                                    );
                                }
                                let input = format!("{stem}.input_scale");
                                let input_scale = match get(&input) {
                                    Some(i) if numel(i) == 1 && float_dtype(i.dtype) => Some(input),
                                    Some(i) => bail!(
                                        "{input} must be one f32 value, got {:?} {:?}",
                                        i.dtype,
                                        i.shape
                                    ),
                                    None => None,
                                };
                                found.push(VendorTensor {
                                    format: VendorFormat::Nvfp4,
                                    flavour: Some(Nvfp4Flavour::Modelopt),
                                    shape,
                                    block: None,
                                    codes: name.clone(),
                                    scale,
                                    scale_2: Some(scale_2),
                                    input_scale,
                                    amax: None,
                                    denominator: None,
                                });
                                continue;
                            }
                        }
                    }
                    let scale = format!("{name}_scale");
                    let amax = format!("{name}_amax");
                    let den = format!("{name}_outer_scale_denominator");
                    if get(&scale).is_some_and(|i| i.dtype == StDtype::F8E4m3) {
                        let (Some(ai), Some(di)) = (get(&amax), get(&den)) else {
                            bail!(
                                "{name}: U8 codes with an F8_E4M3 {scale} but no {amax} + {den} (stacked \
                                 nvfp4) nor a `.weight_scale_2` (modelopt nvfp4)"
                            );
                        };
                        let shape = nvfp4_shape(&scale)?;
                        let e: u64 = shape[..shape.len() - 2].iter().product();
                        if numel(ai) != e || !float_dtype(ai.dtype) {
                            bail!(
                                "{amax} is {:?} {:?}; {name} stacks {e} experts",
                                ai.dtype,
                                ai.shape
                            );
                        }
                        if !(numel(di) == 1 || numel(di) == e) || !float_dtype(di.dtype) {
                            bail!(
                                "{den} is {:?} {:?}; one value or one per expert ({e})",
                                di.dtype,
                                di.shape
                            );
                        }
                        found.push(VendorTensor {
                            format: VendorFormat::Nvfp4,
                            flavour: Some(Nvfp4Flavour::Stacked),
                            shape,
                            block: None,
                            codes: name.clone(),
                            scale,
                            scale_2: None,
                            input_scale: None,
                            amax: Some(amax),
                            denominator: Some(den),
                        });
                    } else if let Some(stem) = name.strip_suffix(".weight") {
                        if get(&format!("{stem}.weight_scale"))
                            .is_some_and(|i| i.dtype == StDtype::F8E4m3)
                        {
                            bail!(
                                "{name}: U8 codes with an F8_E4M3 {stem}.weight_scale but no \
                                 {stem}.weight_scale_2 (modelopt nvfp4 needs its global scale)"
                            );
                        }
                    }
                }
                _ => {}
            }
        }
        for v in found {
            for p in v.sources().into_iter().skip(1) {
                self.vendor_parts.insert(p);
            }
            self.vendor.insert(v.codes.clone(), v);
        }
        Ok(())
    }

    /// The vendor-quantized tensor listed under `name` (its codes), if any.
    pub fn vendor_tensor(&self, name: &str) -> Option<&VendorTensor> {
        self.vendor.get(name)
    }

    /// Every vendor-quantized tensor, by codes name.
    pub fn vendor_tensors(&self) -> impl Iterator<Item = &VendorTensor> {
        self.vendor.values()
    }

    /// `[rows, cols]` block size when this is a block-FP8 checkpoint.
    pub fn fp8_block_size(&self) -> Option<[u64; 2]> {
        self.vendor
            .values()
            .find(|v| v.format == VendorFormat::Fp8 && v.scale.ends_with("_scale_inv"))
            .and_then(|v| v.block)
    }

    /// Number of vendor tensors of `format`.
    pub fn vendor_count(&self, format: VendorFormat) -> usize {
        self.vendor.values().filter(|v| v.format == format).count()
    }

    /// Every tensor the checkpoint holds, minus the scale / sidecar tensors
    /// of its vendor-quantized tensors (consumed by `tensor_to_f32` /
    /// `stored_payload` of the codes tensor).
    pub fn tensor_names(&self) -> impl Iterator<Item = &str> {
        self.lookup
            .keys()
            .filter(|n| !self.vendor_parts.contains(*n))
            .map(|s| s.as_str())
    }

    /// The logical shape of a tensor: a vendor tensor's decoded shape (nvfp4
    /// codes hold two values a byte), the stored shape otherwise.
    pub fn logical_shape(&self, name: &str) -> Option<Vec<u64>> {
        if let Some(v) = self.vendor.get(name) {
            return Some(v.shape.clone());
        }
        self.tensor_info(name).map(|i| i.shape.clone())
    }

    /// A float tensor's values as f32 bytes (scale grids, scalar sidecars).
    fn f32_bytes(&self, name: &str) -> Result<Vec<u8>> {
        Ok(self
            .tensor_to_f32(name)?
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect())
    }

    fn raw(&self, name: &str) -> Result<&[u8]> {
        self.tensor_bytes(name)
            .with_context(|| format!("tensor {name} missing"))
    }

    /// The vendor tensor `name` in its `.base` stored layout (codes and
    /// scales copied byte for byte; scale grids and globals as f32): what
    /// `--store original` writes. None for a tensor that is not vendor-quantized.
    pub fn stored_payload(&self, name: &str) -> Result<Option<StoredPayload>> {
        let Some(v) = self.vendor.get(name) else {
            return Ok(None);
        };
        let codes = self.raw(&v.codes)?.to_vec();
        Ok(Some(match v.format {
            VendorFormat::Fp8 => {
                let scales = self.f32_bytes(&v.scale)?;
                let [bo, bi] = v.block.expect("fp8 has a block");
                StoredPayload {
                    dtype: TensorDtype::Fp8E4m3,
                    codes,
                    scales,
                    biases: Vec::new(),
                    group_size: None,
                    scale_dtype: None,
                    block: Some([u32::try_from(bo)?, u32::try_from(bi)?]),
                }
            }
            VendorFormat::Mxfp8 => StoredPayload {
                dtype: TensorDtype::Mxfp8,
                codes,
                scales: self.raw(&v.scale)?.to_vec(),
                biases: Vec::new(),
                group_size: Some(base_format::vendor::MXFP8_GROUP as u32),
                scale_dtype: Some(ScaleDtype::E8m0),
                block: None,
            },
            VendorFormat::Nvfp4 => {
                let pairs: Vec<[f32; 2]> = match v.flavour.expect("nvfp4 has a flavour") {
                    // One [weight_scale_2, input_scale] pair per source tensor
                    // (input scale 1.0 when none is shipped).
                    Nvfp4Flavour::Modelopt => {
                        let g = self.tensor_to_f32(v.scale_2.as_ref().unwrap())?[0];
                        let i = match &v.input_scale {
                            Some(n) => self.tensor_to_f32(n)?[0],
                            None => 1.0,
                        };
                        vec![[g, i]]
                    }
                    // One per expert: the f32 quotient amax[e] / denominator
                    // (transformers' Inkling2LoopDequantizeExperts), input 1.0.
                    Nvfp4Flavour::Stacked => self
                        .stacked_globals(v)?
                        .into_iter()
                        .map(|g| [g, 1.0])
                        .collect(),
                };
                StoredPayload {
                    dtype: TensorDtype::Nvfp4,
                    codes,
                    scales: self.raw(&v.scale)?.to_vec(),
                    biases: pairs
                        .iter()
                        .flat_map(|p| p.iter().flat_map(|x| x.to_le_bytes()))
                        .collect(),
                    group_size: Some(base_format::vendor::NVFP4_GROUP as u32),
                    scale_dtype: Some(ScaleDtype::E4m3),
                    block: None,
                }
            }
        }))
    }

    /// Stacked nvfp4: the per-expert global `f32(amax[e]) / f32(den)`.
    fn stacked_globals(&self, v: &VendorTensor) -> Result<Vec<f32>> {
        let amax = self.tensor_to_f32(v.amax.as_ref().unwrap())?;
        let den = self.tensor_to_f32(v.denominator.as_ref().unwrap())?;
        Ok(amax
            .iter()
            .enumerate()
            .map(|(e, &a)| a / if den.len() == 1 { den[0] } else { den[e] })
            .collect())
    }

    /// Exact f32 decode of a vendor tensor, in its flavour's own order
    /// (`STORE_CONTRACT.md` §1).
    fn vendor_to_f32(&self, v: &VendorTensor) -> Result<Vec<f32>> {
        if v.flavour == Some(Nvfp4Flavour::Modelopt) {
            // modelopt: the block scale is formed first,
            // e2m1 * (f32(weight_scale) * weight_scale_2).
            let codes = self.raw(&v.codes)?;
            let scales = self.raw(&v.scale)?;
            let g = self.tensor_to_f32(v.scale_2.as_ref().unwrap())?[0];
            let lut: [f32; 256] = std::array::from_fn(|i| e4m3fn_to_f32(i as u8) * g);
            let mut out = Vec::with_capacity(codes.len() * 2);
            for (i, &b) in codes.iter().enumerate() {
                let s = lut[scales[(2 * i) / 16] as usize];
                out.push(base_format::vendor::e2m1_to_f32(b & 0x0F) * s);
                out.push(base_format::vendor::e2m1_to_f32(b >> 4) * s);
            }
            return Ok(out);
        }
        // fp8, mxfp8 and stacked nvfp4: the stored layout's value is the
        // format's value (fp8 `e4m3 * scale`; mxfp8 `e4m3 * 2^(s-127)`;
        // stacked `(e2m1 * e4m3) * (amax / den)`), so decode that.
        let p = self.stored_payload(&v.codes)?.expect("a vendor tensor");
        p.decode(&v.shape)
            .map_err(|e| anyhow::anyhow!("{}: {e}", v.codes))
    }

    pub fn tensor_info(&self, name: &str) -> Option<&StTensorInfo> {
        let (si, ti) = *self.lookup.get(name)?;
        Some(&self.shards[si].tensors[ti])
    }

    pub fn tensor_bytes(&self, name: &str) -> Option<&[u8]> {
        let (si, ti) = *self.lookup.get(name)?;
        let info = &self.shards[si].tensors[ti];
        Some(self.shards[si].tensor_bytes(info))
    }

    pub fn model_type(&self) -> Option<&str> {
        self.config.get("model_type").and_then(|v| v.as_str())
    }

    /// True when config.json declares MLX-style quantization (bits +
    /// group_size), meaning tensor data is MLX-packed and needs the
    /// `mlx` reader to dequant rather than the plain safetensors path.
    pub fn is_mlx_quantized(&self) -> bool {
        self.config
            .get("quantization")
            .and_then(|v| v.get("bits"))
            .is_some()
    }

    /// Dequant a tensor's bytes to f32 using the declared safetensors
    /// dtype. Does not handle MLX-packed uint32 tensors; those are in
    /// the `mlx` module.
    pub fn tensor_to_f32(&self, name: &str) -> Result<Vec<f32>> {
        if let Some(v) = self.vendor.get(name) {
            return self.vendor_to_f32(v);
        }
        let info = self
            .tensor_info(name)
            .with_context(|| format!("tensor {name} not found"))?;
        let bytes = self
            .tensor_bytes(name)
            .with_context(|| format!("tensor_bytes({name}) missing after tensor_info()"))?;
        let n: usize = info.shape.iter().product::<u64>() as usize;
        use half::{bf16, f16};
        Ok(match info.dtype {
            StDtype::F32 => bytes
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
                .collect(),
            StDtype::F16 => bytes
                .chunks_exact(2)
                .map(|c| f16::from_le_bytes([c[0], c[1]]).to_f32())
                .collect(),
            StDtype::Bf16 => bytes
                .chunks_exact(2)
                .map(|c| bf16::from_le_bytes([c[0], c[1]]).to_f32())
                .collect(),
            // Index tables (EAGLE-3's d2t offsets) and masks: exact in f32
            // for the magnitudes they hold (token ids < 2^24).
            StDtype::I64 => bytes
                .chunks_exact(8)
                .map(|c| i64::from_le_bytes(c.try_into().unwrap()) as f32)
                .collect(),
            StDtype::I32 => bytes
                .chunks_exact(4)
                .map(|c| i32::from_le_bytes(c.try_into().unwrap()) as f32)
                .collect(),
            StDtype::Bool => bytes
                .iter()
                .map(|&b| if b != 0 { 1.0 } else { 0.0 })
                .collect(),
            // Unscaled e4m3 is off by the block scale (often 1e-3..1e-1),
            // so a weight without one is refused, never decoded raw.
            StDtype::F8E4m3 => bail!(
                "tensor {name} is F8_E4M3 with no <stem>.weight_scale_inv block scale \
                 (nor a one-value <stem>.weight_scale, nor an mxfp8 _scale) to dequantize it"
            ),
            other => bail!(
                "tensor_to_f32: unsupported safetensors dtype {:?} (tensor {name}, {n} values)",
                other
            ),
        })
    }
}

fn read_optional_json(path: &Path) -> Result<Option<serde_json::Value>> {
    if !path.exists() {
        return Ok(None);
    }
    let bytes = std::fs::read(path)?;
    let (bytes, _) = sanitize_python_json(&bytes);
    Ok(Some(serde_json::from_slice(&bytes)?))
}

/// Rewrite Python's non-standard JSON literals (`Infinity`, `-Infinity`,
/// `NaN`) to `null` so a strict parser accepts the document.
///
/// `json.dump` emits these by default and plenty of published checkpoints
/// carry them — NVIDIA's Nemotron-H config has
/// `"time_step_limit": [0.0, Infinity]`. They are not valid JSON (RFC 8259
/// has no non-finite numbers) and `serde_json` rejects the whole file, so
/// without this the model cannot be read at all.
///
/// `null` rather than a large finite float: consumers read this config as
/// a `serde_json::Value` and query keys with `.as_f64()`, so null reads as
/// "absent" and a consumer that actually needs the value sees nothing
/// rather than a silently wrong number.
///
/// Replacement happens only outside string literals, so a key or value
/// whose *text* contains `NaN` is untouched. Returns the rewritten bytes
/// and how many literals were replaced.
pub fn sanitize_python_json(bytes: &[u8]) -> (Vec<u8>, usize) {
    const LITERALS: [&[u8]; 3] = [b"-Infinity", b"Infinity", b"NaN"];

    // Fast path: nothing to do for the overwhelming majority of files.
    if !bytes.windows(3).any(|w| w == b"NaN") && !bytes.windows(8).any(|w| w == b"Infinity") {
        return (bytes.to_vec(), 0);
    }

    let mut out = Vec::with_capacity(bytes.len());
    let mut count = 0usize;
    let mut i = 0usize;
    let mut in_string = false;
    while i < bytes.len() {
        let b = bytes[i];
        if in_string {
            out.push(b);
            if b == b'\\' && i + 1 < bytes.len() {
                // Copy the escaped character verbatim so an escaped quote
                // does not look like the end of the string.
                out.push(bytes[i + 1]);
                i += 2;
                continue;
            }
            if b == b'"' {
                in_string = false;
            }
            i += 1;
            continue;
        }
        if b == b'"' {
            in_string = true;
            out.push(b);
            i += 1;
            continue;
        }
        if let Some(lit) = LITERALS.iter().find(|lit| bytes[i..].starts_with(lit)) {
            out.extend_from_slice(b"null");
            count += 1;
            i += lit.len();
            continue;
        }
        out.push(b);
        i += 1;
    }
    (out, count)
}

#[cfg(test)]
mod sanitize_tests {
    use super::sanitize_python_json;

    fn s(input: &str) -> (String, usize) {
        let (bytes, n) = sanitize_python_json(input.as_bytes());
        (String::from_utf8(bytes).unwrap(), n)
    }

    #[test]
    fn rewrites_nemotron_time_step_limit() {
        let (out, n) = s(r#"{"time_step_limit": [0.0, Infinity]}"#);
        assert_eq!(out, r#"{"time_step_limit": [0.0, null]}"#);
        assert_eq!(n, 1);
        serde_json::from_str::<serde_json::Value>(&out).unwrap();
    }

    #[test]
    fn rewrites_negative_infinity_and_nan() {
        let (out, n) = s(r#"{"a": -Infinity, "b": NaN}"#);
        assert_eq!(out, r#"{"a": null, "b": null}"#);
        assert_eq!(n, 2);
    }

    #[test]
    fn leaves_strings_alone() {
        // The words appear inside string literals, where they are data.
        let (out, n) = s(r#"{"note": "NaN and Infinity", "x": Infinity}"#);
        assert_eq!(out, r#"{"note": "NaN and Infinity", "x": null}"#);
        assert_eq!(n, 1);
    }

    #[test]
    fn escaped_quote_does_not_end_the_string() {
        let (out, n) = s(r#"{"note": "a \" NaN", "x": 1}"#);
        assert_eq!(out, r#"{"note": "a \" NaN", "x": 1}"#);
        assert_eq!(n, 0);
    }

    #[test]
    fn valid_json_is_untouched() {
        let src = r#"{"a": 1.0, "b": [1, 2], "c": "text"}"#;
        let (out, n) = s(src);
        assert_eq!(out, src);
        assert_eq!(n, 0);
    }
}

#[cfg(test)]
mod fp8_tests {
    use super::{e4m3fn_to_f32, HfDir};
    use std::io::Write;
    use std::path::Path;

    #[test]
    fn e4m3fn_edge_values() {
        assert_eq!(e4m3fn_to_f32(0x00), 0.0);
        assert_eq!(e4m3fn_to_f32(0x38), 1.0);
        assert_eq!(e4m3fn_to_f32(0xB8), -1.0);
        assert_eq!(e4m3fn_to_f32(0x7E), 448.0); // largest finite
        assert_eq!(e4m3fn_to_f32(0xFE), -448.0);
        assert_eq!(e4m3fn_to_f32(0x08), 2f32.powi(-6)); // smallest normal
        assert_eq!(e4m3fn_to_f32(0x01), 2f32.powi(-9)); // smallest subnormal
        assert_eq!(e4m3fn_to_f32(0x07), 7.0 * 2f32.powi(-9));
        assert_eq!(e4m3fn_to_f32(0x3C), 1.5);
        assert!(e4m3fn_to_f32(0x7F).is_nan());
        assert!(e4m3fn_to_f32(0xFF).is_nan());
        // Every other code is finite.
        let finite = (0u8..=255)
            .filter(|&b| e4m3fn_to_f32(b).is_finite())
            .count();
        assert_eq!(finite, 254);
    }

    fn write_safetensors(path: &Path, tensors: &[(&str, &str, &[u64], Vec<u8>)]) {
        let mut header = serde_json::Map::new();
        let mut offset = 0u64;
        for (name, dtype, shape, bytes) in tensors {
            let end = offset + bytes.len() as u64;
            header.insert(
                name.to_string(),
                serde_json::json!({ "dtype": dtype, "shape": shape, "data_offsets": [offset, end] }),
            );
            offset = end;
        }
        let hdr = serde_json::to_vec(&serde_json::Value::Object(header)).unwrap();
        let mut f = std::fs::File::create(path).unwrap();
        f.write_all(&(hdr.len() as u64).to_le_bytes()).unwrap();
        f.write_all(&hdr).unwrap();
        for (_, _, _, bytes) in tensors {
            f.write_all(bytes).unwrap();
        }
    }

    fn refusal<T>(r: anyhow::Result<T>) -> String {
        match r {
            Ok(_) => panic!("must refuse"),
            Err(e) => e.to_string(),
        }
    }

    fn f32_bytes(v: &[f32]) -> Vec<u8> {
        v.iter().flat_map(|x| x.to_le_bytes()).collect()
    }

    fn fp8_config(dir: &Path, block: serde_json::Value) {
        let config = serde_json::json!({
            "model_type": "test",
            "quantization_config": {
                "quant_method": "fp8", "fmt": "e4m3", "activation_scheme": "dynamic",
                "weight_block_size": block,
            },
        });
        std::fs::write(
            dir.join("config.json"),
            serde_json::to_vec(&config).unwrap(),
        )
        .unwrap();
    }

    /// A 3×5 weight at block [2, 2]: ragged edge tiles in both
    /// dimensions, a distinct scale per tile, and a bf16 tensor alongside
    /// that must pass through untouched.
    #[test]
    fn dequantizes_weight_times_block_scale() {
        let tmp = tempfile::tempdir().unwrap();
        fp8_config(tmp.path(), serde_json::json!([2, 2]));
        // Codes: 1.0 everywhere except a 1.5 and a -448.
        let mut q = vec![0x38u8; 15];
        q[4] = 0x3C; // [0][4] = 1.5
        q[10] = 0xFE; // [2][0] = -448
                      // scale [2, 3]: tile (r/2, c/2).
        let scale = [1.0f32, 2.0, 4.0, 0.5, 0.25, 0.125];
        let norm: Vec<u8> = [1.0f32, 2.0]
            .iter()
            .flat_map(|x| half::bf16::from_f32(*x).to_le_bytes())
            .collect();
        write_safetensors(
            &tmp.path().join("model.safetensors"),
            &[
                ("l.weight", "F8_E4M3", &[3, 5], q),
                ("l.weight_scale_inv", "F32", &[2, 3], f32_bytes(&scale)),
                ("n.weight", "BF16", &[2], norm),
            ],
        );
        let hf = HfDir::open(tmp.path()).unwrap();
        assert_eq!(hf.fp8_block_size(), Some([2, 2]));
        assert_eq!(hf.vendor_count(super::VendorFormat::Fp8), 1);
        let names: Vec<&str> = hf.tensor_names().collect();
        assert_eq!(
            names,
            ["l.weight", "n.weight"],
            "the scale is folded, not listed"
        );
        let w = hf.tensor_to_f32("l.weight").unwrap();
        #[rustfmt::skip]
        let want = [
            1.0,  1.0,  2.0,   2.0,   4.0 * 1.5,
            1.0,  1.0,  2.0,   2.0,   4.0,
            -448.0 * 0.5, 0.5, 0.25, 0.25, 0.125,
        ];
        assert_eq!(w, want);
        assert_eq!(hf.tensor_to_f32("n.weight").unwrap(), [1.0, 2.0]);
    }

    fn u8s(v: &[u8]) -> Vec<u8> {
        v.to_vec()
    }

    fn plain_config(dir: &Path) {
        std::fs::write(dir.join("config.json"), br#"{"model_type": "test"}"#).unwrap();
    }

    /// The §1 formulas, written out by hand on one 16-wide row each.
    #[test]
    fn nvfp4_flavours_decode_in_their_own_order() {
        let tmp = tempfile::tempdir().unwrap();
        plain_config(tmp.path());
        // modelopt: nibbles 0..16 (levels 0..6, then the negatives), block
        // scale e4m3 0x40 = 2.0, global 0.3: e2m1 * (2.0 * 0.3).
        let codes: Vec<u8> = (0..8u8).map(|i| (2 * i) | ((2 * i + 1) << 4)).collect();
        // stacked [2, 1, 16]: amax [3, 5], denominator 4: (e2m1 * 2.0) * (amax / 4).
        let mut st = codes.clone();
        st.extend_from_slice(&codes);
        write_safetensors(
            &tmp.path().join("model.safetensors"),
            &[
                ("m.weight", "U8", &[1, 8], codes.clone()),
                ("m.weight_scale", "F8_E4M3", &[1, 1], u8s(&[0x40])),
                ("m.weight_scale_2", "F32", &[], f32_bytes(&[0.3])),
                ("w13", "U8", &[2, 1, 8], st),
                ("w13_scale", "F8_E4M3", &[2, 1, 1], u8s(&[0x40, 0x40])),
                ("w13_amax", "F32", &[2], f32_bytes(&[3.0, 5.0])),
                ("w13_outer_scale_denominator", "F32", &[], f32_bytes(&[4.0])),
            ],
        );
        let hf = HfDir::open(tmp.path()).unwrap();
        let names: Vec<&str> = hf.tensor_names().collect();
        assert_eq!(names, ["m.weight", "w13"], "scales and sidecars are hidden");
        let levels = base_format::vendor::E2M1_LEVELS;
        let e2m1 = |i: usize| if i < 8 { levels[i] } else { -levels[i - 8] };
        let m = hf.tensor_to_f32("m.weight").unwrap();
        let want: Vec<f32> = (0..16).map(|i| e2m1(i) * (2.0f32 * 0.3f32)).collect();
        assert_eq!(m, want);
        assert_eq!(hf.logical_shape("m.weight").unwrap(), [1, 16]);
        let v = hf.tensor_to_f32("w13").unwrap();
        let want: Vec<f32> = [3.0f32, 5.0]
            .iter()
            .flat_map(|a| (0..16).map(move |i| (e2m1(i) * 2.0f32) * (a / 4.0f32)))
            .collect();
        assert_eq!(v, want);
        let w = hf.vendor_tensor("w13").unwrap();
        assert_eq!(w.flavour, Some(super::Nvfp4Flavour::Stacked));
        assert_eq!(w.sources().len(), 4);
        // The stored payload: codes and scales verbatim, one pair per expert.
        let p = hf.stored_payload("w13").unwrap().unwrap();
        assert_eq!(p.scales, [0x40, 0x40]);
        assert_eq!(p.biases, f32_bytes(&[0.75, 1.0, 1.25, 1.0]));
        // modelopt without input_scale: pair [scale_2, 1.0].
        let p = hf.stored_payload("m.weight").unwrap().unwrap();
        assert_eq!(p.biases, f32_bytes(&[0.3, 1.0]));
    }

    #[test]
    fn mxfp8_and_per_tensor_fp8_decode() {
        let tmp = tempfile::tempdir().unwrap();
        plain_config(tmp.path());
        // mxfp8 [1, 40]: two scale columns (32 + a ragged 8): 2^(126-127), 2^(130-127).
        // fp8 per tensor [2, 2] with a one-value F32 scale.
        write_safetensors(
            &tmp.path().join("model.safetensors"),
            &[
                ("x.weight", "F8_E4M3", &[1, 40], vec![0x38; 40]),
                ("x.weight_scale", "U8", &[1, 2], u8s(&[126, 130])),
                ("y.weight", "F8_E4M3", &[2, 2], vec![0x38, 0x3C, 0xB8, 0x00]),
                ("y.weight_scale", "F32", &[1], f32_bytes(&[0.125])),
            ],
        );
        let hf = HfDir::open(tmp.path()).unwrap();
        assert_eq!(
            hf.vendor_tensor("x.weight").unwrap().format,
            super::VendorFormat::Mxfp8
        );
        let x = hf.tensor_to_f32("x.weight").unwrap();
        assert!(x[..32].iter().all(|&v| v == 0.5) && x[32..].iter().all(|&v| v == 8.0));
        let y = hf.vendor_tensor("y.weight").unwrap();
        assert_eq!(
            (y.format, y.block),
            (super::VendorFormat::Fp8, Some([2, 2]))
        );
        assert_eq!(
            hf.tensor_to_f32("y.weight").unwrap(),
            [0.125, 0.1875, -0.125, 0.0]
        );
        let names: Vec<&str> = hf.tensor_names().collect();
        assert_eq!(names, ["x.weight", "y.weight"]);
    }

    #[test]
    fn malformed_vendor_layouts_fail_at_open() {
        let case = |ts: &[(&str, &str, &[u64], Vec<u8>)], want: &str| {
            let tmp = tempfile::tempdir().unwrap();
            plain_config(tmp.path());
            write_safetensors(&tmp.path().join("model.safetensors"), ts);
            let err = refusal(HfDir::open(tmp.path()));
            assert!(err.contains(want), "{want}: {err}");
        };
        // modelopt codes + block scales without the global.
        case(
            &[
                ("m.weight", "U8", &[1, 8], vec![0; 8]),
                ("m.weight_scale", "F8_E4M3", &[1, 1], vec![0x38]),
            ],
            "weight_scale_2",
        );
        // nvfp4 block scales of the wrong shape.
        case(
            &[
                ("m.weight", "U8", &[1, 8], vec![0; 8]),
                ("m.weight_scale", "F8_E4M3", &[1, 2], vec![0x38; 2]),
                ("m.weight_scale_2", "F32", &[], f32_bytes(&[1.0])),
            ],
            "one e4m3 per 16",
        );
        // mxfp8 scales of the wrong shape.
        case(
            &[
                ("x", "F8_E4M3", &[2, 64], vec![0x38; 128]),
                ("x_scale", "U8", &[2, 1], vec![127; 2]),
            ],
            "one ue8m0 per (row, 32 columns)",
        );
        // stacked amax that does not cover every expert.
        case(
            &[
                ("w", "U8", &[2, 1, 8], vec![0; 16]),
                ("w_scale", "F8_E4M3", &[2, 1, 1], vec![0x38; 2]),
                ("w_amax", "F32", &[1], f32_bytes(&[1.0])),
                ("w_outer_scale_denominator", "F32", &[], f32_bytes(&[1.0])),
            ],
            "stacks 2 experts",
        );
    }

    #[test]
    fn bf16_block_scales_are_accepted() {
        let tmp = tempfile::tempdir().unwrap();
        fp8_config(tmp.path(), serde_json::json!([128, 128]));
        let scale: Vec<u8> = half::bf16::from_f32(0.5).to_le_bytes().to_vec();
        write_safetensors(
            &tmp.path().join("model.safetensors"),
            &[
                ("l.weight", "F8_E4M3", &[2, 3], vec![0x38; 6]),
                ("l.weight_scale_inv", "BF16", &[1, 1], scale),
            ],
        );
        let hf = HfDir::open(tmp.path()).unwrap();
        assert_eq!(hf.tensor_to_f32("l.weight").unwrap(), [0.5; 6]);
    }

    #[test]
    fn scale_shape_mismatch_fails_at_open() {
        let tmp = tempfile::tempdir().unwrap();
        fp8_config(tmp.path(), serde_json::json!([2, 2]));
        write_safetensors(
            &tmp.path().join("model.safetensors"),
            &[
                ("l.weight", "F8_E4M3", &[3, 5], vec![0x38; 15]),
                ("l.weight_scale_inv", "F32", &[1, 3], f32_bytes(&[1.0; 3])),
            ],
        );
        let err = refusal(HfDir::open(tmp.path()));
        assert!(err.contains("needs [2, 3]"), "{err}");
    }

    #[test]
    fn unscaled_fp8_is_refused_not_decoded_raw() {
        let tmp = tempfile::tempdir().unwrap();
        fp8_config(tmp.path(), serde_json::json!([2, 2]));
        write_safetensors(
            &tmp.path().join("model.safetensors"),
            &[("l.weight", "F8_E4M3", &[2, 2], vec![0x38; 4])],
        );
        let hf = HfDir::open(tmp.path()).unwrap();
        assert_eq!(hf.fp8_block_size(), None);
        let err = refusal(hf.tensor_to_f32("l.weight"));
        assert!(err.contains("no <stem>.weight_scale_inv"), "{err}");
    }

    #[test]
    fn paired_scale_without_fp8_config_fails_at_open() {
        let tmp = tempfile::tempdir().unwrap();
        std::fs::write(tmp.path().join("config.json"), br#"{"model_type": "test"}"#).unwrap();
        write_safetensors(
            &tmp.path().join("model.safetensors"),
            &[
                ("l.weight", "F8_E4M3", &[2, 2], vec![0x38; 4]),
                ("l.weight_scale_inv", "F32", &[1, 1], f32_bytes(&[1.0])),
            ],
        );
        let err = refusal(HfDir::open(tmp.path()));
        assert!(err.contains("weight_block_size unknown"), "{err}");
    }

    /// Qwen4's layout: a remote-code tokenizer config at the root, the
    /// HF-compatible tokenizer set under `tokenizer-compat/`. With no root
    /// `tokenizer.json`, all three files come from the compat dir — the
    /// root config is not paired with them. A root `tokenizer.json` keeps
    /// the root set even when a compat dir exists.
    #[test]
    fn tokenizer_compat_dir_is_read_as_one_set() {
        let tmp = tempfile::tempdir().unwrap();
        let root = tmp.path();
        std::fs::write(root.join("config.json"), br#"{"model_type": "test"}"#).unwrap();
        write_safetensors(
            &root.join("model.safetensors"),
            &[("l.weight", "F32", &[1], f32_bytes(&[1.0]))],
        );
        std::fs::write(
            root.join("tokenizer_config.json"),
            br#"{"tokenizer_class": "Qwen4Tokenizer"}"#,
        )
        .unwrap();
        let compat = root.join("tokenizer-compat");
        std::fs::create_dir(&compat).unwrap();
        std::fs::write(
            compat.join("tokenizer.json"),
            br#"{"model": {"type": "BPE"}}"#,
        )
        .unwrap();
        std::fs::write(
            compat.join("tokenizer_config.json"),
            br#"{"tokenizer_class": "TokenizersBackend"}"#,
        )
        .unwrap();
        std::fs::write(compat.join("chat_template.jinja"), "{{ compat }}").unwrap();

        let hf = HfDir::open(root).unwrap();
        assert_eq!(hf.tokenizer_json.as_ref().unwrap()["model"]["type"], "BPE");
        assert_eq!(
            hf.tokenizer_config.as_ref().unwrap()["tokenizer_class"],
            "TokenizersBackend"
        );
        assert_eq!(hf.chat_template_jinja.as_deref(), Some("{{ compat }}"));

        std::fs::write(
            root.join("tokenizer.json"),
            br#"{"model": {"type": "WordPiece"}}"#,
        )
        .unwrap();
        let hf = HfDir::open(root).unwrap();
        assert_eq!(
            hf.tokenizer_json.as_ref().unwrap()["model"]["type"],
            "WordPiece"
        );
        assert_eq!(
            hf.tokenizer_config.as_ref().unwrap()["tokenizer_class"],
            "Qwen4Tokenizer"
        );
        assert_eq!(hf.chat_template_jinja, None);
    }
}
