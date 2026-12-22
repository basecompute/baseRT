use anyhow::{bail, Context, Result};
use clap::{Parser, Subcommand, ValueEnum};
use std::path::PathBuf;

mod embed;
mod gpt_oss;
mod hub;
mod lora;
mod overlay;
mod selfupdate;
mod serve;
#[cfg(test)]
mod store_tests;
mod superfluid;

/// Hand-written top-level help: the runtime commands are dispatched via
/// clap's external-subcommand catch-all (invisible to clap's auto listing),
/// so the whole command list is laid out here — runtime commands first,
/// grouped, with the built-in subcommands folded in.
const HELP_TEMPLATE: &str = "\
{about-with-newline}
{usage-heading} {usage}

Run models:
  serve       Start an OpenAI-compatible HTTP server (superfluid, installed on first use)
  superfluid  Install or check superfluid, the server `basert serve` runs
  chat        Chat with a model interactively
  complete    Generate a one-shot completion
  bench       Measure throughput
  computearena Run and manage ComputeArena benchmarks

Manage models:
  pull        Download a model from the BaseRT catalog or Hugging Face
  list        List installed models (`--remote` adds the catalog)

Convert & author:
  convert     Convert a GGUF / safetensors model to `.base`
  formats     What `convert --store` can store, per vendor format (JSON)
  inspect     Summarize a `.base` file (header, tensors, metadata)
  sign        Sign a `.base` file
  verify      Verify a signed `.base` file
  keygen      Generate a signing keypair

Keep up to date:
  self        Update basert (`basert self update`), or switch between installed versions
              basert updates itself when a newer release is out; `basert self auto-update off`
              turns that off, `basert self auto-update wait <days>` waits that long after a
              release (default 0; BASERT_UPDATE_WAIT_DAYS for a shell). BASERT_NO_UPDATE=1
              (a shell) or --no-update (one run) skips the daily look, updates and the notice

Options:
  -h, --help     Print help
  -V, --version  Print version
  --no-update    Don't look for, install or announce a newer basert on this run (any command)

Model variants — pick which quant build to run:
  <id>:<variant>   e.g. basert serve basecompute/Gemma-4-E2B-it:default-q8
  --variant <v>    same, as a flag (applies to ids without an inline ':variant')
Run `basert list` to see installed variants (default-q4, default-q8, …).

Run `basert <command> --help` for a command's options.";

/// The BaseRT CLI: run, download, and convert models.
#[derive(Parser, Debug)]
#[command(name = "basert", version, about, help_template = HELP_TEMPLATE)]
struct Args {
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand, Debug)]
enum Cmd {
    /// Convert a source model to `.base`.
    Convert(Box<ConvertArgs>),
    /// Convert a PEFT LoRA adapter directory to an adapter `.base`
    /// (loadable via `/v1/lora/load` / `baseRT_lora_load`).
    ConvertLora(lora::ConvertLoraArgs),
    /// Sign an existing unsigned `.base` file.
    Sign(SignArgs),
    /// Verify a signed `.base` file.
    Verify(VerifyArgs),
    /// Inspect a `.base` file (summary of header + tensors + slots).
    Inspect(InspectArgs),
    /// Embed a converted MTP head sidecar in a bundle as its built-in
    /// speculator head (Gemma 4's separate `-assistant` checkpoint).
    AddSpeculator(embed::AddSpeculatorArgs),
    /// Generate an ed25519 keypair for signing.
    Keygen(KeygenArgs),
    /// Download a model into the local hub cache (pre-converted `.base` from
    /// the BaseRT catalog, or an HF repo converted on the fly).
    Pull(PullArgs),
    /// List models in the local hub cache (and, with `--remote`, the catalog).
    List(ListArgs),
    /// Regenerate the model catalog by scanning a published HF organization.
    CatalogScan(CatalogScanArgs),
    /// Write the manifest a Hub-split `.base` needs beside its parts.
    CatalogManifest(CatalogManifestArgs),
    /// Install or check superfluid, the server `basert serve` runs.
    Superfluid(superfluid::SuperfluidArgs),
    /// Update basert itself, or switch between the versions installed here.
    #[command(name = "self")]
    SelfUpdate(selfupdate::SelfArgs),
    /// Quantize exactly the tensors an overlay spec names (plus what an AWQ
    /// fold modifies) into a small `.base` — the probe-server overlay.
    Overlay(overlay::OverlayArgs),
    /// Splice overlay bundles into a base bundle (tensors replaced verbatim).
    Merge(overlay::MergeArgs),
    /// Write the dequantized f32 image of one tensor at a quant dtype.
    Fakequant(overlay::FakequantArgs),
    /// Run the converter's AWQ alpha search for one or more fold groups of
    /// an HF checkpoint and report the chosen alpha + objective curve
    /// (probe/producer parity: autoquant prices AWQ cells at this alpha).
    AwqSearch(AwqSearchArgs),
    /// Print the inventory fingerprint of an HF checkpoint — the string an
    /// AWQ sidecar's `source_fingerprint` must carry.
    Fingerprint(FingerprintArgs),
    /// Print the canonical tensor inventory and the AWQ fold groups the
    /// converter would form for an HF checkpoint (JSON).
    Inventory(InventoryArgs),
    /// Print what the converter can store: per vendor source format
    /// (fp8, nvfp4, mxfp8) whether `--store dense` decodes it and the
    /// `.base` dtype `--store original` writes, and every `.base` dtype the
    /// converter writes (JSON; static, no checkpoint needed).
    Formats(FormatsArgs),
    /// Runtime commands — `serve`, `chat`, `complete`, `bench`, … — handled
    /// by the BaseRT runtime (dispatched in `hub::dispatch_external`).
    #[command(external_subcommand)]
    External(Vec<String>),
}

#[derive(Parser, Debug)]
struct ConvertArgs {
    /// Input model path. With `--synthetic`, this is a bundle name only —
    /// no file is read; a deterministic dummy model is generated.
    input: PathBuf,

    /// Output `.base` file. Defaults to <input>.base.
    #[arg(short = 'o', long)]
    output: Option<PathBuf>,

    /// Target quant scheme.
    #[arg(long, value_enum, default_value_t = TargetScheme::BaseQ4)]
    target: TargetScheme,

    /// Ignored. AWQ reads its calibration from the `--awq-profile` sidecar;
    /// this, `--calib-tokens` and `--awq-mode` are still accepted so scripts
    /// that pass them keep running.
    #[arg(long, hide = true)]
    calib: Option<PathBuf>,

    /// Ignored (see `--calib`).
    #[arg(long, hide = true, default_value_t = 512)]
    calib_tokens: u32,

    /// Ignored (see `--calib`).
    #[arg(long, hide = true, value_enum, default_value_t = AwqMode::Full)]
    awq_mode: AwqMode,

    /// Generate a synthetic end-to-end bundle instead of reading a real
    /// model. Used to exercise the full pipeline (quant → write → sign)
    /// in CI without depending on HuggingFace downloads.
    #[arg(long)]
    synthetic: bool,

    /// The header's `created` stamp, in unix seconds, instead of the time
    /// of the run. Two runs on the same input with the same value write
    /// identical files, so a bundle's digest does not depend on when it was
    /// converted. Without it the header records the current time.
    #[arg(long, value_name = "UNIX_SECONDS")]
    pub(crate) created: Option<u64>,

    /// Embed this converted Gemma 4 MTP head (a `gemma4-mtp` sidecar:
    /// `basert convert google/gemma-4-<size>-it-assistant`) in the bundle as
    /// its speculator head, as `basert add-speculator` does to an existing
    /// bundle. The output must not exist yet.
    #[arg(long, value_name = "HEAD.base")]
    mtp_head: Option<PathBuf>,

    /// With `--mtp-head`: the head's version, recorded in the bundle
    /// (`add-speculator --head-version`).
    #[arg(long, value_name = "V", requires = "mtp_head")]
    mtp_head_version: Option<String>,

    /// Canonical-quant profile JSON (e.g. `profiles/default-q4.json` in the
    /// converter's source tree). When set,
    /// per-tensor quant decisions come from the profile rules; the
    /// `--target` flag becomes the fallback for tensors the profile's
    /// catch-all `**.weight` rule should otherwise have covered. Sets
    /// `Header.target_backend = metal` and records the profile name in
    /// `Header.quant_profile`.
    #[arg(long)]
    profile: Option<PathBuf>,

    /// AWQ activation-stats sidecar JSON (produced by baseRT
    /// calibration mode). Needs `--profile`. Every tensor whose profile
    /// rule says `"algo": "awq"` with a canonical `base_qN` dtype runs AWQ
    /// search + rotation before the RTN pack; every other tensor is
    /// packed as its rule says, without AWQ.
    #[arg(long)]
    awq_profile: Option<PathBuf>,

    /// AWQ alpha search: score an evenly strided subset of N rows per
    /// member instead of every row (0 = all rows). Same stride autoquant's
    /// proxy search uses; the fold and the pack always touch every row.
    #[arg(long, default_value_t = 0)]
    awq_search_rows: usize,

    /// Override the spec-mandated "fp16/bf16/fp32 source only" check
    /// to allow `--profile` on already-quantized inputs (GGUF
    /// Q4_K_M / Q5_0 / Q8_0, MLX 4-bit/8-bit). Quant-from-quant
    /// compounds error vs converting from the original fp16; this
    /// flag is the explicit acknowledgment for users who don't have
    /// the fp16 checkpoint locally.
    #[arg(long)]
    allow_quant_from_quant: bool,

    /// Requantize MLX affine-q4 sources through f32 instead of
    /// transplanting their packed bytes into `base_q4`.
    ///
    /// The two schemes are identical (INT4 asymmetric, group 64, f16
    /// scale + bias), so `--target base-q4` from an MLX 4-bit source
    /// normally copies the codes verbatim and reproduces the source
    /// weights bit-for-bit. Requantizing instead re-derives each group's
    /// scale from already-quantized values, which lands on a different
    /// grid — use this only to reproduce a bundle built before the
    /// transplant path existed.
    #[arg(long)]
    no_mlx_passthrough: bool,
    /// Block-drafter / EAGLE-3 sidecars only: quantize the drafter's own
    /// transformer layers (`layers.*` q/k/v/o and FFN projections) and the
    /// block drafter's per-tap context projection `fc.{i}` with `--target`
    /// instead of keeping the whole sidecar f16. The remaining heads that
    /// define the scheme (hidden_norm, Markov / confidence heads, DFlash 2's
    /// selector codebooks, the EAGLE-3 lm_head and d2t) and every norm stay
    /// f16. A DFlash-b16 head for Qwen3-4B is 1 GB f16 — streamed on every
    /// block step; q8 halves it, q4 quarters it, at a small cost in
    /// acceptance. The fc taps are streamed on every round's context pass
    /// (262 MB f16 on Qwen3.8-27B-DFlash2, 67 MB on Qwen3.6-35B-A3B-DFlash2);
    /// measured 2026-10-19 at 4-bit: acceptance unchanged on both, 0.9 / 0.2 ms
    /// less per round. `basert pull` converts a drafter sidecar this way, the
    /// fc taps included for the DFlash family only, where that was measured.
    #[arg(long)]
    quantize_drafter: bool,
    /// With --quantize-drafter: keep the block drafter's `fc.{i}` taps in f16
    /// (the pre-2026-10-19 bundles). The 1/256 fold applies either way.
    #[arg(long, requires = "quantize_drafter")]
    keep_drafter_fc_f16: bool,
    /// Drafter sidecars (DFlash / DSpark / EAGLE-3): how a hyper-connection
    /// target (qwen4_exp: 4 residual streams) reduces its streams to the
    /// drafter's tap rows, recorded in the sidecar header as `tap_reduce`.
    /// `hc_mix`: the next layer's attention input (learned stream mix; engine
    /// default when absent — RadixArk Qwen4-35B-A3B-DFlash2). `hc_mean`: the
    /// unweighted mean of the streams leaving the completed layer (SGLang's
    /// capture — incoai/Qwen3.8-Flash-Next-DFlash2). No effect on other targets.
    #[arg(long, value_parser = ["hc_mix", "hc_mean"])]
    drafter_tap_reduce: Option<String>,
    /// GGUF sources only: copy Q2_K / Q3_K / Q4_K / Q5_K / Q6_K / IQ4_XS and
    /// IQ2_XS / IQ2_S / IQ3_XXS / IQ3_S super-blocks into the bundle VERBATIM
    /// instead of dequantizing and re-packing them.
    ///
    /// This is lossless — the exact block bytes land in the `.base`
    /// weights blob, tagged with `layout = gguf_super`, `group_size =
    /// 256` and the source `ggml_type` (10/11/12/13/14/23, 17/18/21/22) so the runtime can
    /// dispatch a native k-quant kernel. It is therefore NOT
    /// "quant-from-quant" and does not need `--allow-quant-from-quant`;
    /// the canonical-quant spec forbids dequant→requant precisely
    /// because it compounds error, and passthrough introduces none.
    ///
    /// Opt-in rather than automatic: a bundle written this way needs
    /// runtime kernels that read GGUF super-blocks, so flipping it on by
    /// default would change what existing GGUF conversions produce.
    /// Non-k-quant tensors (F32/F16 norms, Q4_0/Q8_0 weights) are
    /// unaffected and take the normal path.
    #[arg(long)]
    kquant_passthrough: bool,

    /// Do NOT materialize a separate `lm_head.weight` for a tied model.
    ///
    /// By default a `tie_word_embeddings` source gets a second copy of its
    /// embedding appended under `lm_head.weight`, so the profile's head rule
    /// (q6/q8, or the `**.weight` catch-all) sets the LOGIT-projection
    /// precision while `embed_tokens.weight` keeps its own (usually f16)
    /// rule — see `plan_tied_lm_head`. Relative to a bundle converted before
    /// that existed, the logits of Qwen3-0.6B/1.7B/4B or Llama-3.2 move from
    /// f16 to the head rule's dtype on reconvert. This flag reproduces the
    /// older layout: the runtime projects logits through the embedding
    /// tensor at the embedding's precision. Every conversion prints which
    /// of the two it did and which profile rule the head hit.
    ///
    /// Archs whose runtime never reads `output.weight` (Gemma 3/4) never
    /// synthesize a head regardless of this flag.
    #[arg(long)]
    no_synth_tied_head: bool,

    /// Give a bundle's MTP speculator head its OWN copy of the lm_head
    /// (`mtp.lm_head.weight`, quantized by the profile's rule for that
    /// name — the `**.weight` catch-all otherwise) instead of sharing the
    /// target's. On q4mix profiles the target's head is q8 for accuracy,
    /// and every chained draft of the speculator then streams the full q8
    /// head (the 27B's 1.27 GB is 8 of a draft's 10 ms on a GB10); the
    /// drafts are verified against the target anyway, so the head can use
    /// a q4 copy. Costs the copy's bytes (a q4 head is half the q8 one).
    #[arg(long)]
    speculator_lm_head: bool,

    /// Ship a drafting-vocabulary ranking with the bundle's MTP speculator
    /// head: a ranking JSON (`{"ranked_ids": [...]}`, token ids most frequent
    /// first — tools/mtp_draft_ranking.py writes one) stored as
    /// `mtp.draft_rank` (f32 ids) in the speculator section. The runtime's
    /// chain then scores only the top `--mtp-draft-vocab` rows of the lm_head
    /// per drafted token (plus every special token) instead of the whole
    /// vocabulary — FR-Spec; the target's verify is unchanged, so output is
    /// too. Refused on a bundle without an MTP speculator.
    #[arg(long, value_name = "RANKING_JSON")]
    mtp_draft_ranking: Option<PathBuf>,

    /// With `--mtp-draft-ranking`: the drafting vocabulary's default size
    /// (`draft_vocab_size` in the speculator config; BASERT_MTP_DRAFT_VOCAB
    /// overrides it at run time). Unset = the runtime's default.
    #[arg(long, value_name = "K", requires = "mtp_draft_ranking")]
    mtp_draft_vocab: Option<u32>,

    /// GGUF sources only: fold a companion `mmproj-*.gguf` perception tower
    /// into the bundle, so one `.base` carries both the text model and the
    /// vision encoder.
    ///
    /// Without this, a GGUF-sourced bundle is TEXT-ONLY: llama.cpp ships the
    /// tower as a separate `mmproj` file and the text GGUF contains none of
    /// its tensors. The HF/safetensors path has no equivalent flag because
    /// the tower already lives in the same checkpoint.
    ///
    /// The tower's tensors are renamed into the same canonical `vision.*`
    /// vocabulary the safetensors path produces (asserted by
    /// `mmproj_hf_and_gguf_agree`), so both sources yield interchangeable
    /// bundles. Tower weights honour `--kquant-passthrough` exactly like the
    /// text weights do.
    ///
    /// NOTE: an mmproj GGUF carries the tower geometry (`clip.vision.*`) but
    /// NOT the wrapper-level multimodal settings — image/video token ids,
    /// pooling kernel, soft-token count, tower RoPE theta. Those come from a
    /// per-projector-type table keyed on `clip.projector_type`, or from
    /// `--mmproj-config` when you have the original HF configs. Every
    /// assumed value is printed at conversion time.
    #[arg(long, value_name = "PATH")]
    mmproj: Option<PathBuf>,

    /// HF `config.json` (and sibling `processor_config.json`, if present)
    /// to source the multimodal settings an mmproj GGUF cannot carry.
    /// Overrides the built-in per-projector-type defaults.
    #[arg(long, value_name = "PATH", requires = "mmproj")]
    mmproj_config: Option<PathBuf>,

    /// Reuse an MLX checkpoint's already-quantized payloads verbatim
    /// (packed nibbles + bf16 scales/biases) instead of the lossy
    /// dequant→requant round trip. The written weights are
    /// bit-identical to the MLX source. Requires an MLX 4-bit
    /// group-size-64 source, `--target base-q4`, and no `--profile`.
    /// Tensors the runtime needs at f16 (MLA k_b/v_b, the MoE router)
    /// still dequantize exactly and store as f16.
    #[arg(long)]
    mlx_passthrough: bool,

    /// After a `--mlx-passthrough` conversion, re-open the written
    /// `.base` and byte-compare every tensor against the MLX source
    /// (packed/scales/biases verbatim for passthrough tensors; the
    /// recomputed f16 bytes for dequantized ones). Exact equality or
    /// error — this is the "oracle" gate for downstream DSA
    /// validation.
    #[arg(long)]
    validate: bool,

    /// Stream the blob straight into the output file behind a reserved
    /// header region instead of via a `.blobtmp` sibling — peak disk
    /// usage becomes the bundle size instead of 2×. The header is
    /// space-padded to the 64 MiB reserve (negligible on the huge
    /// bundles this exists for; don't use it on small models).
    #[arg(long)]
    direct_write: bool,

    /// Importance-weighted RTN ("imatrix"): use the `--awq-profile`
    /// sidecar's per-input-channel activation absmax as weights for the
    /// per-group affine fit, instead of AWQ's weight rotation. Unlike
    /// AWQ, the packed tensors still approximate the ORIGINAL weights —
    /// no runtime activation scaling exists or is needed; only where
    /// the quantization error lands changes (away from salient
    /// channels). Requires --awq-profile; mutually exclusive with the
    /// AWQ rotation path (this flag takes precedence).
    #[arg(long)]
    imatrix: bool,

    /// How the checkpoint's vendor-quantized tensors are stored
    /// (STORE_CONTRACT.md §2): `dense` (the default) decodes each one
    /// exactly, in its format's own order, to f32 and hands it to the target
    /// like any f32 source (under `--target bf16`: f16 when every value is
    /// f16-exact, else f32); `original` transplants every one's bytes into
    /// its `.base` vendor dtype (fp8 → `fp8_e4m3`, nvfp4 → `nvfp4`, mxfp8 →
    /// `mxfp8`), never decoded nor requantized; `original:<fmt>[,<fmt>…]`
    /// (fmt ∈ fp8, nvfp4, mxfp8) transplants the listed formats and decodes
    /// the rest. bf16 / f16 / f32 tensors are the same under every policy.
    /// A policy the converter cannot honour is refused (exit 1, message
    /// starting `store:`).
    #[arg(long, value_name = "POLICY", default_value = "dense")]
    store: String,

    /// The declared activation quantization (autoadd's spec.json
    /// `activations`), recorded verbatim as the header's top-level
    /// `activations`: inline JSON, or `@<path>` to a JSON file. `null`
    /// records `"activations": null` (none declared); absent, the key is
    /// not written (read as null).
    #[arg(long, value_name = "JSON")]
    activations: Option<String>,
}

/// A `--store` refusal: printed on its own (it starts `store:`) and the
/// process exits 1, whatever context the error picked up on the way out.
#[derive(Debug)]
struct StoreRefusal(String);

impl std::fmt::Display for StoreRefusal {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for StoreRefusal {}

fn store_refusal(msg: impl std::fmt::Display) -> anyhow::Error {
    anyhow::Error::new(StoreRefusal(format!("store: {msg}")))
}

/// The parsed `--store` policy: which vendor formats are stored original.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
struct StorePolicy {
    original: std::collections::BTreeSet<base_readers::hf::VendorFormat>,
}

impl StorePolicy {
    /// `dense | original | original:<fmt>[,<fmt>…]`, fmt ∈ {fp8, nvfp4, mxfp8}.
    fn parse(text: &str) -> Result<Self> {
        use base_readers::hf::VendorFormat;
        let all = || {
            VendorFormat::ALL
                .iter()
                .map(|f| f.name())
                .collect::<Vec<_>>()
                .join(", ")
        };
        let original = match text.trim() {
            "dense" => Default::default(),
            "original" => VendorFormat::ALL.into_iter().collect(),
            t => {
                let Some(list) = t.strip_prefix("original:") else {
                    return Err(store_refusal(format!(
                        "unknown policy {t:?} (dense | original | original:<fmt>[,<fmt>…], fmt ∈ {{{}}})",
                        all()
                    )));
                };
                let mut set = std::collections::BTreeSet::new();
                for f in list.split(',').map(str::trim) {
                    let fmt = VendorFormat::from_name(f).ok_or_else(|| {
                        store_refusal(format!("unknown format {f:?} in {t:?} (one of {})", all()))
                    })?;
                    set.insert(fmt);
                }
                set
            }
        };
        Ok(StorePolicy { original })
    }

    fn stores_original(&self, f: base_readers::hf::VendorFormat) -> bool {
        self.original.contains(&f)
    }

    /// The policy's provenance word for a format.
    fn store_word(&self, f: base_readers::hf::VendorFormat) -> &'static str {
        if self.stores_original(f) {
            "original"
        } else {
            "dense"
        }
    }
}

/// `--activations`: inline JSON or `@path`.
fn parse_activations(arg: Option<&str>) -> Result<Option<serde_json::Value>> {
    let Some(a) = arg else { return Ok(None) };
    let text = match a.strip_prefix('@') {
        Some(path) => std::fs::read_to_string(path)
            .with_context(|| format!("reading --activations {path}"))?,
        None => a.to_string(),
    };
    let v: serde_json::Value = serde_json::from_str(&text)
        .with_context(|| format!("--activations is not JSON: {text:?}"))?;
    Ok(Some(v))
}

#[derive(Parser, Debug)]
struct SignArgs {
    /// Unsigned input `.base` file.
    input: PathBuf,
    /// Signed output `.base` file.
    #[arg(short = 'o', long)]
    output: PathBuf,
    /// Path to a 32-byte ed25519 secret key.
    #[arg(long)]
    key: PathBuf,
    /// Human-readable key identifier stored in the signed file.
    #[arg(long, default_value = "baseRT-default")]
    key_id: String,
}

#[derive(Parser, Debug)]
struct VerifyArgs {
    /// Input `.base` file.
    input: PathBuf,
    /// Path to a 32-byte ed25519 public (verifying) key.
    #[arg(long)]
    pubkey: PathBuf,
}

#[derive(Parser, Debug)]
struct KeygenArgs {
    /// Output directory. Files written: <name>.secret (32 B) and
    /// <name>.pub (32 B).
    #[arg(short = 'o', long)]
    out: PathBuf,
    /// Base name for the key files.
    #[arg(long, default_value = "baseRT-key")]
    name: String,
}

#[derive(Parser, Debug)]
struct AwqSearchArgs {
    /// FP HF checkpoint directory (the convert source).
    input: PathBuf,
    /// AWQ activation sidecar (what `convert --awq-profile` takes).
    #[arg(long)]
    awq_profile: PathBuf,
    /// Canonical names of the AWQ members to search: `,` separates the
    /// members of one fold group, `;` separates groups. Every member is
    /// searched at `--cell`. Members of one group share one alpha.
    #[arg(long)]
    tensors: String,
    /// Quant cell `bits:group_size` (e.g. `4:64`) for every listed tensor.
    #[arg(long)]
    cell: String,
    /// Scale dtype of the cell.
    #[arg(long, default_value = "bf16")]
    scale_dtype: String,
    /// Search the symmetric (no-bias) grid instead of affine.
    #[arg(long)]
    symmetric: bool,
    /// Do not refuse a sidecar whose fingerprint mismatches the checkpoint.
    #[arg(long)]
    no_fingerprint_check: bool,
    /// Score an evenly strided subset of N rows per member (0 = all rows);
    /// pass the same value to `convert` for probe/producer parity.
    #[arg(long, default_value_t = 0)]
    awq_search_rows: usize,
    /// Write the JSON report here instead of stdout.
    #[arg(long)]
    out: Option<PathBuf>,
}

#[derive(Parser, Debug)]
struct FingerprintArgs {
    /// HF checkpoint directory.
    input: PathBuf,
}

#[derive(Parser, Debug)]
struct FormatsArgs {
    /// Print JSON (the only output form; accepted for scripts that pass it).
    #[arg(long)]
    json: bool,
}

/// `basert formats --json`: the converter's store capabilities.
fn formats_json() -> serde_json::Value {
    use base_readers::hf::VendorFormat;
    let mut store = serde_json::Map::new();
    for f in VendorFormat::ALL {
        let mut e = serde_json::json!({
            "dense": true,
            "original": f.stored_dtype(),
        });
        if f == VendorFormat::Nvfp4 {
            e["flavours"] = serde_json::json!(["modelopt", "stacked"]);
        }
        if f == VendorFormat::Fp8 {
            e["scales"] = serde_json::json!(["block", "per_tensor"]);
        }
        store.insert(f.name().to_string(), e);
    }
    use base_format::TensorDtype as D;
    let dtypes = [
        D::F16,
        D::Bf16,
        D::F32,
        D::BaseQ2,
        D::BaseQ3,
        D::BaseQ4,
        D::BaseQ5,
        D::BaseQ6,
        D::BaseQ8,
        D::Mxfp4,
        D::Nvfp4,
        D::Mxfp8,
        D::Fp8E4m3,
    ];
    serde_json::json!({
        "schema": 1,
        "policy": "dense | original | original:<fmt>[,<fmt>…]",
        "store": store,
        "dtypes": dtypes,
        "row_permutations": ["interleave_rows"],
        "activations_flag": "--activations <json | @path>",
    })
}

fn cmd_formats(_args: FormatsArgs) -> Result<()> {
    println!("{}", serde_json::to_string_pretty(&formats_json())?);
    Ok(())
}

#[derive(Parser, Debug)]
struct InventoryArgs {
    /// HF checkpoint directory.
    input: PathBuf,
    /// Write the JSON here instead of stdout.
    #[arg(long)]
    out: Option<PathBuf>,
}

#[derive(Parser, Debug)]
struct InspectArgs {
    /// Input `.base` file.
    input: PathBuf,
    /// Also verify per-tensor xxhash64 (slow for large models).
    #[arg(long)]
    verify_checksums: bool,
}

#[derive(Copy, Clone, Debug, PartialEq, Eq, ValueEnum)]
enum TargetScheme {
    BaseQ2,
    BaseQ3,
    BaseQ4,
    BaseQ5,
    BaseQ6,
    BaseQ8,
    Bf16,
    Mxfp4,
    /// NVIDIA fp4: e2m1 codes + e4m3 per-block-16 scales. Accepts the
    /// `base-nvfp4` spelling used by conversion harnesses.
    #[value(alias = "base-nvfp4")]
    Nvfp4,
}

#[derive(Copy, Clone, Debug, ValueEnum)]
enum AwqMode {
    Full,
    Lite,
    None,
}

#[derive(Parser, Debug)]
struct PullArgs {
    /// Model id: `basecompute/<name>` (pre-converted, from the catalog) or
    /// `org/model` (a raw HF repo, downloaded + converted locally). Add
    /// `:<variant>` for that variant, as `basert list` names it
    /// (`default-q8`, `cuda-q4mix`, `file-…`), a quant (`q8`), or a size
    /// (`small`) of a release that comes in sizes (`-XS`, `-Small`,
    /// `-Medium`, `-Large`, `-XL`); such a release's medium is the default.
    id: String,
    /// Override the auto-selected quant profile (path to a profile JSON).
    #[arg(long)]
    profile: Option<PathBuf>,
    /// Target quant scheme for convert-on-pull when no profile applies
    /// (base-q4 when not given). Given, it names the quant a pre-converted
    /// repo's file is picked by, so a release in sizes refuses it.
    #[arg(long, value_enum)]
    target: Option<TargetScheme>,
    /// HF revision / branch / tag.
    #[arg(long, default_value = "main")]
    revision: String,
    /// Take this `.base` file from the repo (e.g. `Foo-Medium.base`) rather
    /// than picking one by quant or size. A file the catalog lists installs
    /// under its catalog variant; any other under one of its own
    /// (`file-foo-medium-<hash>`), which `basert list --json` shows beside
    /// the file.
    #[arg(long)]
    file: Option<String>,
    /// Re-download / re-convert even if already cached.
    #[arg(long)]
    force: bool,
    /// Resolve and print the plan without downloading anything.
    #[arg(long)]
    dry_run: bool,
}

impl PullArgs {
    /// The quant scheme the pull converts to: the one named, else base-q4.
    fn target_scheme(&self) -> TargetScheme {
        self.target.unwrap_or(TargetScheme::BaseQ4)
    }
}

#[derive(Parser, Debug)]
struct CatalogScanArgs {
    /// Organization to scan.
    #[arg(long, default_value = "basecompute")]
    org: String,
    /// Where to write the catalog. Defaults to the bundled one, in place, when
    /// this launcher was built from source; to catalog.json here otherwise.
    #[arg(long)]
    out: Option<PathBuf>,
    /// Report what would change without writing anything.
    #[arg(long)]
    dry_run: bool,
}

#[derive(Parser, Debug)]
struct CatalogManifestArgs {
    /// The logical `.base` path the parts are named after, e.g.
    /// `parts/GLM-5.2-Q4.base` (its `.part-NNN` siblings are described).
    bundle: PathBuf,
}

#[derive(Parser, Debug)]
struct ListArgs {
    /// Also list catalog models that aren't installed yet.
    #[arg(long)]
    remote: bool,
    /// Emit JSON instead of a table.
    #[arg(long)]
    json: bool,
}

/// BaseRT wordmark banner (mirrors the C++ CLIs — tools/basert_banner.h).
/// White→lime vertical gradient anchored on brand Lime #E8FFBD (the brand
/// tone alone is too close to white to read as terminal text). Printed only
/// on an interactive terminal; NO_COLOR drops the colors.
pub(crate) fn print_banner() {
    use std::io::IsTerminal;
    if !std::io::stdout().is_terminal() {
        return;
    }
    let color = std::env::var_os("NO_COLOR").is_none();
    const ART: [&str; 8] = [
        " ███████████                             ███████████   ███████████",
        "░░███░░░░░███                           ░░███░░░░░███ ░█░░░███░░░█",
        " ░███    ░███  ██████    █████   ██████  ░███    ░███ ░   ░███  ░",
        " ░██████████  ░░░░░███  ███░░   ███░░███ ░██████████      ░███",
        " ░███░░░░░███  ███████ ░░█████ ░███████  ░███░░░░░███     ░███",
        " ░███    ░███ ███░░███  ░░░░███░███░░░   ░███    ░███     ░███",
        " ███████████ ░░████████ ██████ ░░██████  █████   █████    █████",
        "░░░░░░░░░░░   ░░░░░░░░ ░░░░░░   ░░░░░░  ░░░░░   ░░░░░    ░░░░░",
    ];
    const GRAD: [&str; 8] = [
        "\x1b[38;2;255;255;255m",
        "\x1b[38;2;248;255;232m",
        "\x1b[38;2;240;255;208m",
        "\x1b[38;2;232;255;189m",
        "\x1b[38;2;223;255;161m",
        "\x1b[38;2;213;255;133m",
        "\x1b[38;2;204;255;105m",
        "\x1b[38;2;195;255;77m",
    ];
    println!();
    for i in 0..8 {
        if color {
            println!("  \x1b[1m{}{}\x1b[0m", GRAD[i], ART[i]);
        } else {
            println!("  {}", ART[i]);
        }
    }
    let (dim, lime, rst) = if color {
        ("\x1b[2m", "\x1b[38;2;195;255;77m", "\x1b[0m")
    } else {
        ("", "", "")
    };
    println!("\n  {dim}{lime}https://basecompute.co{rst} {dim}·{rst} {dim}{lime}https://discord.gg/tB9YFTKZUV{rst}\n");
}

fn main() -> Result<()> {
    // Banner on the launcher's own help / no-args surface only — hub
    // subcommands (convert/pull/list/...) stay quiet, and the runtime tools
    // print their own banner (tools/basert_banner.h).
    // `--no-update` is any command's: taken out before the command sees it.
    let (argv, no_update) = selfupdate::strip_no_update(std::env::args_os().collect());
    selfupdate::note_no_update(no_update);
    let raw_arg1 = argv.get(1).map(|a| a.to_string_lossy().into_owned());
    if raw_arg1.is_none()
        || matches!(
            raw_arg1.as_deref(),
            Some("-h") | Some("--help") | Some("help")
        )
    {
        print_banner();
    }
    selfupdate::at_launch(argv.get(1..).unwrap_or_default(), no_update);
    let args = Args::parse_from(&argv);
    let result = run(args.cmd);
    if let Err(e) = &result {
        // A `--store` refusal prints as itself, `store: …`, never wrapped.
        if let Some(r) = e.chain().find_map(|c| c.downcast_ref::<StoreRefusal>()) {
            eprintln!("{r}");
            std::process::exit(1);
        }
    }
    result
}

fn run(cmd: Cmd) -> Result<()> {
    match cmd {
        Cmd::Formats(a) => cmd_formats(a),
        Cmd::Convert(a) => cmd_convert(*a),
        Cmd::ConvertLora(a) => lora::cmd_convert_lora(a),
        Cmd::Sign(a) => cmd_sign(a),
        Cmd::Verify(a) => cmd_verify(a),
        Cmd::Inspect(a) => cmd_inspect(a),
        Cmd::AddSpeculator(a) => embed::cmd_add_speculator(a),
        Cmd::Keygen(a) => cmd_keygen(a),
        Cmd::Pull(a) => hub::cmd_pull(a),
        Cmd::List(a) => hub::cmd_list(a),
        Cmd::CatalogScan(a) => hub::cmd_catalog_scan(a.org, a.out, a.dry_run),
        Cmd::CatalogManifest(a) => hub::cmd_catalog_manifest(a.bundle),
        Cmd::Superfluid(a) => superfluid::cmd(a),
        Cmd::SelfUpdate(a) => selfupdate::cmd(a),
        Cmd::Overlay(a) => overlay::cmd_overlay(a),
        Cmd::Merge(a) => overlay::cmd_merge(a),
        Cmd::Fakequant(a) => overlay::cmd_fakequant(a),
        Cmd::AwqSearch(a) => cmd_awq_search(a),
        Cmd::Fingerprint(a) => cmd_fingerprint(a),
        Cmd::Inventory(a) => cmd_inventory(a),
        Cmd::External(argv) => hub::dispatch_external(argv),
    }
}

fn cmd_keygen(args: KeygenArgs) -> Result<()> {
    use ed25519_dalek::SigningKey;
    use rand_core::OsRng;
    std::fs::create_dir_all(&args.out).with_context(|| format!("creating {:?}", args.out))?;
    let mut rng = OsRng;
    let sk = SigningKey::generate(&mut rng);
    let vk = sk.verifying_key();
    let sec_path = args.out.join(format!("{}.secret", args.name));
    let pub_path = args.out.join(format!("{}.pub", args.name));
    std::fs::write(&sec_path, sk.to_bytes())?;
    std::fs::write(&pub_path, vk.to_bytes())?;
    eprintln!("secret: {}", sec_path.display());
    eprintln!("public: {}", pub_path.display());
    Ok(())
}

fn cmd_convert(mut args: ConvertArgs) -> Result<()> {
    let Some(head) = args.mtp_head.take() else {
        return cmd_convert_bundle(args);
    };
    let args_head_version = args.mtp_head_version.take();
    // `--mtp-head`: the model is converted beside its final name, then the
    // head is embedded behind it into the final file (add_speculator copies
    // the blob), and the headless conversion goes — briefly the one extra
    // copy on disk, as the writer's own temp blob is.
    let output = args
        .output
        .clone()
        .unwrap_or_else(|| default_output(&args.input));
    let headless = output.with_extension("headless.base");
    for p in [&output, &headless] {
        if p.exists() {
            bail!("{}: exists; refusing to overwrite it", p.display());
        }
    }
    args.output = Some(headless.clone());
    cmd_convert_bundle(args)?;
    let embedded = embed::add_speculator(&headless, &head, &output, args_head_version.as_deref());
    let _ = std::fs::remove_file(&headless);
    let s = embedded?;
    eprintln!(
        "  mtp:     {} head ({} tensors, {} bytes) embedded as `{}`",
        s.head_arch, s.n_head_tensors, s.head_bytes, s.kind
    );
    Ok(())
}

/// `<input>.base`, the output `convert` writes when none is named.
fn default_output(input: &std::path::Path) -> PathBuf {
    let mut p = input.to_path_buf();
    p.set_extension("base");
    p
}

fn cmd_convert_bundle(args: ConvertArgs) -> Result<()> {
    eprintln!("base-convert v{}", env!("CARGO_PKG_VERSION"));
    eprintln!("  input:   {}", args.input.display());
    let output = args
        .output
        .clone()
        .unwrap_or_else(|| default_output(&args.input));
    eprintln!("  output:  {}", output.display());

    let ctx = QuantContext::from_args(&args)?;
    if let Some(name) = ctx.profile_name() {
        eprintln!("  profile: {}", name);
    } else {
        eprintln!("  target:  {:?}", args.target);
    }
    if let Some(awq) = ctx.awq_profile.as_ref() {
        eprintln!("  awq:     sidecar tokens={}", awq.calib_tokens);
    }

    if args.synthetic {
        return convert_synthetic_with_ctx(&output, &ctx);
    }

    // gpt-oss (OpenAI, MXFP4 MoE): a safetensors checkpoint whose expert
    // stacks are pre-quantized in a layout the generic paths cannot read.
    // Routed before format detection (its config.json has
    // `quantization_config`, not the MLX `quantization` block, so detect_format
    // would send it down the dequantize-and-requantize HF path).
    if args.input.is_dir() {
        if let Ok(bytes) = std::fs::read(args.input.join("config.json")) {
            if let Ok(cfg) = serde_json::from_slice::<serde_json::Value>(&bytes) {
                if gpt_oss::is_gpt_oss(&cfg) {
                    return gpt_oss::convert_gpt_oss(&args.input, &output, &ctx);
                }
            }
        }
    }

    // Detect source format: GGUF / HF-safetensors / MLX-safetensors.
    use base_readers::SourceFormat;
    let fmt = base_readers::detect_format(&args.input)
        .with_context(|| format!("detecting format for {:?}", args.input))?;

    let result = match fmt {
        SourceFormat::Gguf => convert_gguf(
            &args.input,
            &output,
            &ctx,
            args.mmproj.as_deref(),
            args.mmproj_config.as_deref(),
        ),
        SourceFormat::HfSafetensors => convert_hf(&args.input, &output, &ctx),
        SourceFormat::MlxSafetensors => convert_mlx(&args.input, &output, &ctx),
    };
    if result.is_ok()
        && ctx.awq_profile.is_some()
        && ctx.awq_applied.load(std::sync::atomic::Ordering::Relaxed) == 0
    {
        // Two different failures end in the same "0 rotated": no name in the
        // sidecar matched any tensor, or names matched but every absmax had
        // the wrong length. The fix differs (re-name vs re-capture), so say
        // which one happened.
        let shape_skipped = ctx
            .awq_shape_skipped
            .load(std::sync::atomic::Ordering::Relaxed);
        if shape_skipped == 0 {
            eprintln!(
                "  WARNING: --awq-profile matched ZERO tensors — every sidecar \
                 lookup missed and plain RTN was used throughout. The sidecar's \
                 tensor names do not correspond to this model."
            );
        } else {
            eprintln!(
                "  WARNING: --awq-profile rotated ZERO tensors — {shape_skipped} sidecar \
                 lookups hit but every absmax length differed from the tensor's \
                 in_features, so plain RTN was used throughout. The sidecar's names \
                 correspond to this model but its stats were captured at a different \
                 geometry (another size or variant); re-run calibration on this model."
            );
        }
    }
    result
}

/// Build the typed per-layer descriptors for the header. Homogeneous
/// transformers (empty `layer_types`) keep the historical all-GQA
/// layout; hybrid configs get their real schedule so the header states
/// which layers are SSM vs attention vs MoE-FFN and how many experts
/// they carry.
fn layer_descriptors_from_config(
    config: &base_arch::ArchConfig,
) -> Vec<base_format::LayerDescriptor> {
    use base_format::{ComputeRegion, LayerDescriptor, LayerKind, LayerPrecision};
    (0..config.num_hidden_layers as usize)
        .map(|i| {
            let kind = match config.layer_types.get(i).map(String::as_str) {
                // Nemotron-H vocabulary.
                Some("mamba") => LayerKind::Ssm,
                Some("moe") => LayerKind::MoeFfn,
                Some("mlp") => LayerKind::DenseMlp,
                // Qwen3.5 hybrid vocabulary: Gated-DeltaNet layers are
                // recurrent-state layers, closest to Ssm.
                Some("linear_attention") => LayerKind::Ssm,
                // "attention" / "full_attention" / unknown / homogeneous.
                _ => LayerKind::AttentionGqa,
            };
            let is_moe_layer = kind == LayerKind::MoeFfn;
            LayerDescriptor {
                kind,
                moe_n_experts: if is_moe_layer {
                    config.num_experts as u16
                } else {
                    0
                },
                moe_n_active: if is_moe_layer {
                    config.num_experts_per_tok as u16
                } else {
                    0
                },
                shared_attn_layer: None,
                compute_hint: Some(ComputeRegion::Accelerator),
                precision: LayerPrecision {
                    force_fp32_ssm: kind == LayerKind::Ssm,
                    ..LayerPrecision::default()
                },
            }
        })
        .collect()
}

/// Real-model conversion: read a GGUF, dequant per-tensor to f32,
/// remap tensor names to canonical .base convention, re-quantize to the
/// target scheme, write the .base file.
///
/// Plain round-trip-through-f32 then re-quantize (no AWQ on this path).
fn convert_gguf(
    input: &std::path::Path,
    output: &std::path::Path,
    ctx: &QuantContext,
    mmproj: Option<&std::path::Path>,
    mmproj_config: Option<&std::path::Path>,
) -> Result<()> {
    use base_arch::source_mapper_for_gguf;
    use base_format::{
        AlignmentConfig, BaseReader, BaseWriter, ComputeRegion, Header, HeaderFlags, ModelConfig,
        QuantScheme, SourceInfo, TargetBackend, TensorDtype, TensorFlags, TensorPayload,
        TokenizerBlob,
    };
    use base_readers::gguf::{dequant_to_f32, ggml_type_name, GgmlType, GgufFile};
    let target = ctx.target;

    let gguf = GgufFile::open(input).with_context(|| format!("opening GGUF {:?}", input))?;
    let arch = gguf
        .arch()
        .ok_or_else(|| anyhow::anyhow!("GGUF missing general.architecture"))?;
    eprintln!("  arch:    {}", arch);

    // `--kquant-passthrough`: which tensors will be copied verbatim.
    // Only the 256-element k-quant super-block families qualify — those
    // are the layouts `Layout::GgufSuper` + `source_ggml_type` describe
    // and the ones the runtime knows how to dispatch natively.
    let kquant_passthrough = ctx.kquant_passthrough;
    let has_kquant = gguf.tensors.iter().any(kquant_passes_through);
    if kquant_passthrough && !has_kquant {
        eprintln!(
            "  warning: --kquant-passthrough set but no Q2_K/Q3_K/Q4_K/Q5_K/Q6_K/IQ4_XS/\
             IQ2_XS/IQ2_S/IQ3_XXS/IQ3_S tensors outside the MoE expert stacks (nor Q4_K / \
             Q5_K / IQ4_XS expert stacks) in this GGUF; every tensor takes the normal convert path"
        );
    }
    let kquant_experts = gguf
        .tensors
        .iter()
        .filter(|t| {
            is_passthrough_kquant(t.ggml_type)
                && is_gguf_expert_stack(&t.name)
                && !expert_stack_kquant(t.ggml_type)
        })
        .count();
    if kquant_passthrough && kquant_experts > 0 {
        eprintln!(
            "  kquant:  {} MoE expert tensors take the normal convert path \
             (the expert GEMM has k-quant kernels for Q4_K, Q5_K and IQ4_XS only)",
            kquant_experts
        );
    }
    if kquant_passthrough {
        if let Some(t) = unconvertible_expert_stack(&gguf.tensors) {
            bail!(
                "MoE expert tensor `{}` is {}: --kquant-passthrough leaves expert stacks \
                 outside Q4_K / Q5_K / IQ4_XS to the normal convert path (the expert GEMM has \
                 no kernel for the other k-quant types), and that path cannot dequantize {}",
                t.name,
                ggml_type_name(t.ggml_type),
                ggml_type_name(t.ggml_type)
            );
        }
    }

    // Per CANONICAL_QUANT_SPEC.md: profile-driven canonical-quant
    // requires fp16/bf16/fp32 source. A GGUF with quantized weight
    // tensors (Q4_0/Q5_0/Q4_K/Q8_0/...) is already-quantized;
    // dequant→requant via the canonical profile compounds error.
    // Reject by default; users explicitly opt in via
    // `--allow-quant-from-quant`. F16/BF16/F32 only-tensor GGUFs
    // (rare; usually only norms are non-quant) pass through silently.
    //
    // Tensors headed for k-quant PASSTHROUGH are exempt: they are never
    // dequantized, so there is no compounded error to acknowledge. The
    // guard still fires for anything else quantized in the same file
    // (a stray Q4_0 / Q8_0 tensor, or a MoE expert stack in a k-quant type
    // the expert GEMM has no kernel for, does get dequant→requant).
    if ctx.profile.is_some() && !ctx.allow_quant_from_quant {
        for tensor in gguf.tensors.iter() {
            if kquant_passthrough && kquant_passes_through(tensor) {
                continue;
            }
            if !matches!(
                tensor.ggml_type,
                GgmlType::F32 | GgmlType::F16 | GgmlType::BF16
            ) {
                bail!(
                    "GGUF source contains quantized tensor `{}` (ggml_type={}). \
                     Canonical-quant requires fp16/bf16/fp32 source. \
                     Re-fetch the bf16 HF safetensors checkpoint, or pass \
                     --allow-quant-from-quant to accept the compounded quant error.",
                    tensor.name,
                    ggml_type_name(tensor.ggml_type)
                );
            }
        }
    }

    let mapper = source_mapper_for_gguf(arch)
        .ok_or_else(|| anyhow::anyhow!("arch {:?} not supported yet", arch))?;
    let mut config = mapper.config_from_gguf(&gguf.metadata)?;

    config.tie_word_embeddings = infer_gguf_tied_embeddings(
        mapper,
        config.tie_word_embeddings,
        gguf.tensors.iter().map(|t| t.name.as_str()),
    );
    let config = config;

    eprintln!(
        "  config:  hidden={}, layers={}, heads={}/{}, ffn={}, vocab={}",
        config.hidden_size,
        config.num_hidden_layers,
        config.num_attention_heads,
        config.num_kv_heads,
        config.intermediate_size,
        config.vocab_size
    );

    // With passthrough active on a file that actually has k-quants, the
    // bundle's dominant weight layout IS the GGUF super-block one — say
    // so in the header rather than advertising a canonical scheme the
    // big tensors don't use.
    let quant_scheme = if kquant_passthrough && has_kquant {
        QuantScheme::PassthroughGguf
    } else {
        match target {
            TargetScheme::BaseQ2 => QuantScheme::BaseQ2,
            TargetScheme::BaseQ3 => QuantScheme::BaseQ3,
            TargetScheme::BaseQ4 => QuantScheme::BaseQ4,
            TargetScheme::BaseQ5 => QuantScheme::BaseQ5,
            TargetScheme::BaseQ6 => QuantScheme::BaseQ6,
            TargetScheme::BaseQ8 => QuantScheme::BaseQ8,
            TargetScheme::Bf16 => QuantScheme::Bf16,
            TargetScheme::Mxfp4 => QuantScheme::Mxfp4,
            TargetScheme::Nvfp4 => QuantScheme::Nvfp4,
        }
    };

    let mut header = Header {
        schema: 1,
        arch: mapper.canonical_arch().to_string(),
        quant_scheme,
        min_hw: "apple_m1".to_string(),
        created: header_created(ctx.created),
        base_rt_version: env!("CARGO_PKG_VERSION").to_string(),
        source: SourceInfo {
            format: "gguf".to_string(),
            sha256: compute_sha256_streaming(input)?,
            filename: input
                .file_name()
                .and_then(|n| n.to_str())
                .unwrap_or("unknown")
                .to_string(),
        },
        tokenizer: TokenizerBlob {
            fields: base_arch::tokenizer::extract_from_gguf(&gguf.metadata),
        },
        config: ModelConfig {
            fields: config.to_config_map(),
        },
        metadata: Default::default(),
        target_backend: TargetBackend::Metal,
        quant_profile: ctx.profile_name().unwrap_or("").to_string(),
        // Accel tensors align to the 16 KiB Apple page (default is 64 B):
        // the runtime's BaseWeightStore can then always split its chunked
        // no-copy mmap at a tensor start. Mixed-dtype bundles with 64 B
        // alignment can run a whole max_buffer_size window without a
        // page-aligned start (seen on the GLM 5.2 q4/q5/q6 production
        // bundle), forcing overlap-mapped splits or per-tensor copies.
        // Padding cost: < tensor_count × 16 KiB — noise on any real model.
        alignment: AlignmentConfig {
            accel_align_log2: 14,
            ..Default::default()
        },
        flags: HeaderFlags::QUANTIZED,
        layers: layer_descriptors_from_config(&config),
        tensors: vec![],
        mmproj: None,
        speculator: None,
        calibration: None,
        provenance: None,
        activations: ctx.activations.clone(),
        sig: None,
    };

    if config.tie_word_embeddings {
        header.flags |= HeaderFlags::TIED_EMBEDDINGS;
    }
    // Heuristics: detect MoE / SSM / hybrid structure from tensor names.
    let has_moe = gguf
        .tensors
        .iter()
        .any(|t| t.name.contains("_exps") || t.name.contains("_shexp"));
    let has_ssm = gguf.tensors.iter().any(|t| t.name.contains("ssm_"));
    let has_attn = gguf
        .tensors
        .iter()
        .any(|t| t.name.contains("attn_q") || t.name.contains("attn_qkv"));
    if has_moe {
        header.flags |= HeaderFlags::HAS_MOE;
    }
    if has_ssm {
        header.flags |= HeaderFlags::HAS_SSM;
        if has_attn {
            header.flags |= HeaderFlags::HAS_HYBRID;
        }
    }

    let mut writer = BaseWriter::create(output, header).context("create writer")?;

    // Walk tensors in GGUF order (which roughly matches layer-major).
    // Norms → CPU region, large weights → Accelerator region, embeddings
    // → GPU region.
    let mut dropped = 0usize;
    let mut kept = 0usize;
    let mut passthrough_tensors = 0usize;
    let mut unpermuted = 0usize;
    // Resolve names first so a tie_word_embeddings model can append a synthetic
    // `lm_head.weight` sourced from the embedding (see plan_tied_lm_head). Index
    // into gguf.tensors rather than holding references so the extra entry can
    // alias an earlier tensor.
    let mut work: Vec<(usize, String)> = Vec::new();
    for (i, info) in gguf.tensors.iter().enumerate() {
        let Some(canonical) = mapper.map_tensor_name(&info.name) else {
            dropped += 1;
            continue;
        };
        work.push((i, canonical));
    }
    {
        let pairs: Vec<(String, String)> = work
            .iter()
            .map(|(i, c)| (gguf.tensors[*i].name.clone(), c.clone()))
            .collect();
        let plan = plan_tied_lm_head(
            &pairs,
            config.tie_word_embeddings,
            mapper.canonical_arch(),
            ctx.synth_tied_head,
        );
        let src_idx = match &plan {
            TiedHeadPlan::Synthesize { src } => gguf.tensors.iter().position(|t| t.name == *src),
            _ => None,
        };
        // The passthrough branch below copies k-quant super-blocks verbatim,
        // so a k-quant embedding yields a head at the SAME precision as the
        // embedding — the profile's head rule never runs. Say so.
        let copy = match src_idx {
            Some(idx) if kquant_passthrough && kquant_passes_through(&gguf.tensors[idx]) => {
                TiedHeadCopy::Verbatim {
                    ggml_type: ggml_type_name(gguf.tensors[idx].ggml_type),
                }
            }
            _ => TiedHeadCopy::Quantized,
        };
        report_tied_head_plan(&plan, ctx, mapper.canonical_arch(), copy);
        if let Some(idx) = src_idx {
            work.push((idx, "lm_head.weight".to_string()));
        }
    }
    for (idx, canonical) in work {
        let info = &gguf.tensors[idx];
        kept += 1;

        let raw = gguf
            .tensor_bytes(info)
            .with_context(|| format!("reading {:?}", info.name))?;

        // ── RoPE row layout fixup ───────────────────────────────────
        // Some exporters (llama.cpp's Llama-family converter, and the
        // Muse Glimmer converter derived from it) rewrite q/k rows from
        // the split-half rotary layout into the interleaved-pair one.
        // Archs whose runtime kernel is NeoX/split-half need that undone.
        // Done on the RAW bytes, before any dequant, so the packed and
        // the dequantized paths share one implementation — and so a
        // k-quant tensor can be un-permuted without unpacking it (the
        // permutation only ever moves whole rows).
        let unpermuted_bytes = match mapper.rope_unpermute_heads(&canonical, &config) {
            Some(n_heads) => {
                let out = unpermute_rope_rows(info, raw, n_heads)
                    .with_context(|| format!("rope row un-permute for {:?}", info.name))?;
                unpermuted += 1;
                Some(out)
            }
            None => None,
        };
        let bytes: &[u8] = unpermuted_bytes.as_deref().unwrap_or(raw);

        // The mapper's §4.8 class (never the name): the embedding routes
        // hot to the GPU region, whatever the source called it.
        let class = base_arch::declaring_mapper(mapper.canonical_arch())
            .map(|m| m.tensor_class(&canonical, &base_shape(info)))
            .unwrap_or(base_arch::decl::TensorClass::Other);
        let is_embedding = hot_placement(&canonical, class);

        // ── k-quant passthrough ─────────────────────────────────────
        // Copy the super-blocks in verbatim. Must come BEFORE the
        // dequant below: the canonical-quant spec forbids the
        // dequantize-and-repack round trip as lossy, and passthrough is
        // the lossless alternative. k-quants carry their scales and mins
        // INSIDE each 256-element block, so there are no separate
        // scale/bias regions — `scale_offset` / `bias_offset` stay None
        // and the runtime keys off `source_ggml_type` + `Layout::GgufSuper`.
        if kquant_passthrough && kquant_passes_through(info) {
            let (entry, data) = kquant_passthrough_entry(info, bytes, canonical, is_embedding);
            passthrough_tensors += 1;
            writer.add_tensor(TensorPayload { entry, data });
            continue;
        }

        let f32s = dequant_to_f32(info, bytes).with_context(|| {
            format!(
                "dequant {:?} type={}",
                info.name,
                ggml_type_name(info.ggml_type)
            )
        })?;

        // Route by tensor role, not by GGUF type. Norms / rope_freqs
        // → CPU region f32. Everything else → Accelerator region, which
        // gets quantized to the target scheme unless it's 1D (norm-like).
        //
        // SSM A-matrix (state transition) MUST be f32 in CPU region —
        // quantizing it produces NaN after ~100 recurrent steps.
        let is_ssm_a = canonical == "ssm.a_log"
            || canonical.ends_with(".ssm.a_log")
            || info.name.ends_with(".ssm_a");
        let is_ssm_sensitive = is_ssm_a
            || canonical.ends_with(".ssm.dt_bias")
            || canonical.ends_with(".ssm.d")
            // Grouped RMS-norm gains ([groups, d] — 2-D, so the 1-D
            // norm check misses them) and the short depthwise conv:
            // tiny tensors on the recurrent path; group-quantizing
            // them wrecks the state update. Keep f32 on CPU.
            || canonical.ends_with(".ssm.norm.weight")
            || canonical.ends_with(".ssm.conv1d.weight")
            || canonical.ends_with(".ssm.conv1d.bias");
        // SSM A-matrix (and adjacent SSM scalars) MUST stay f32 in CPU
        // region — quantizing them produces NaN after ~100 recurrent
        // steps. Regular 1-D norm weights and the embed/lm_head pair
        // get pre-converted to f16 in GPU region so the runtime can
        // hand out zero-copy views without a load-time conversion +
        // duplicate allocation (the source of the Phase-2/3 .base 3x
        // memory bloat).
        let is_norm_like = info.shape.len() == 1;
        // Emit at f16 (not the target quant) for two precision-sensitive
        // GLM 5.2 cases:
        //   * MLA k_b/v_b up-projections — consumed by dedicated absorb
        //     kernels that read the weights as RAW f16 (not the quant GEMM
        //     path) and encode the exact GGUF ne0-fastest 3-D layout;
        //     quantizing would corrupt those raw-half reads outright.
        //   * The MoE router (ffn_gate_inp → mlp.router) — llama.cpp keeps
        //     it F32; base_qN routing of this tiny [dim, n_experts] tensor
        //     can flip borderline sigmoid+bias top-k selections and diverge
        //     the whole expert mixture from the reference.
        let is_mla_absorb =
            canonical.ends_with(".k_b_proj.weight") || canonical.ends_with(".v_b_proj.weight");
        let is_moe_router = canonical.ends_with(".router.weight");
        let force_f16 = is_mla_absorb || is_moe_router;

        let (entry, data) = if is_ssm_sensitive {
            let mut flags = TensorFlags::empty();
            if is_ssm_a {
                flags |= TensorFlags::SSM_A_MATRIX;
            }
            let mut entry = base_format::TensorEntry {
                name: canonical,
                dtype: TensorDtype::F32,
                shape: base_shape(info),
                offset: 0,
                length: 0,
                scale_offset: None,
                scale_length: None,
                bias_offset: None,
                bias_length: None,
                awq_scale_offset: None,
                awq_scale_length: None,
                group_size: None,
                layout: None,
                residency: Some(base_format::ResidencyHint::Hot),
                compute_region: ComputeRegion::Cpu,
                scale_dtype: None,
                symmetric: false,
                flags,
                checksum_xxh64: None,
                source_ggml_type: None,
                algo: None,
                awq_alpha: None,
                block: None,
            };
            let data: Vec<u8> = f32s.iter().flat_map(|f| f.to_le_bytes()).collect();
            entry.length = data.len() as u64;
            (entry, data)
        } else if is_norm_like || force_f16 {
            // 1-D norms (and biases caught by the same shape check) are
            // always emitted at f16. A profile's catch-all `**.weight`
            // rule typically targets a quant bit-width; quantizing a
            // per-channel norm-gain wrecks the model. Override the
            // profile here so a profile that omits explicit norm
            // patterns still produces a working bundle.
            let (bytes, dtype) = (
                f32s.iter()
                    .flat_map(|&f| half::f16::from_f32(f).to_le_bytes())
                    .collect::<Vec<u8>>(),
                TensorDtype::F16,
            );
            let entry = base_format::TensorEntry {
                name: canonical,
                dtype,
                shape: base_shape(info),
                offset: 0,
                length: bytes.len() as u64,
                scale_offset: None,
                scale_length: None,
                bias_offset: None,
                bias_length: None,
                awq_scale_offset: None,
                awq_scale_length: None,
                group_size: None,
                layout: None,
                residency: Some(base_format::ResidencyHint::Hot),
                compute_region: ComputeRegion::Gpu,
                scale_dtype: None,
                symmetric: false,
                flags: TensorFlags::empty(),
                checksum_xxh64: None,
                source_ggml_type: None,
                algo: None,
                awq_alpha: None,
                block: None,
            };
            (entry, bytes)
        } else if is_embedding {
            // Embed/lm_head: pack at the target quant scheme. Earlier
            // revisions left these at f16/bf16 to "skip runtime conversion",
            // but a 525 MB f16 embed table burns L2/L3 cache during decode
            // (Llama-3.2-1B at MLX-direct ships embed at 4-bit ≈ 131 MB —
            // cache-friendly). Quantizing embed matches the source format
            // and is what the embedding_lookup_q4 kernel expects.
            // ne[0]: the row length (GGUF lists the fastest axis first).
            let in_features = info.shape.first().copied().map(|d| d as usize);
            let (packed, dtype) = if ctx.profile.is_some() {
                ctx.pack_tensor(&canonical, &f32s, in_features)?
            } else {
                pack_for_target_rows(&f32s, target, in_features, &canonical)?
            };
            let mut data = Vec::with_capacity(
                packed.packed_weights.len() + packed.scales.len() + packed.biases.len(),
            );
            data.extend_from_slice(&packed.packed_weights);
            let scale_off = data.len() as u64;
            data.extend_from_slice(&packed.scales);
            let bias_off = data.len() as u64;
            data.extend_from_slice(&packed.biases);
            let mut entry = base_format::TensorEntry {
                name: canonical,
                dtype,
                shape: base_shape(info),
                offset: 0,
                length: 0,
                scale_offset: if !packed.scales.is_empty() {
                    Some(scale_off)
                } else {
                    None
                },
                scale_length: if !packed.scales.is_empty() {
                    Some(packed.scales.len() as u64)
                } else {
                    None
                },
                bias_offset: if !packed.biases.is_empty() {
                    Some(bias_off)
                } else {
                    None
                },
                bias_length: if !packed.biases.is_empty() {
                    Some(packed.biases.len() as u64)
                } else {
                    None
                },
                awq_scale_offset: None,
                awq_scale_length: None,
                group_size: if packed.group_size > 0 {
                    Some(packed.group_size)
                } else {
                    None
                },
                layout: None,
                residency: Some(base_format::ResidencyHint::Hot),
                compute_region: ComputeRegion::Gpu,
                scale_dtype: packed.scale_dtype,
                symmetric: false,
                flags: TensorFlags::empty(),
                checksum_xxh64: None,
                source_ggml_type: None,
                algo: None,
                awq_alpha: None,
                block: None,
            };
            entry.length = data.len() as u64;
            (entry, data)
        } else {
            // Quantize to target scheme, Accelerator region.
            // ne[0]: the row length (GGUF lists the fastest axis first).
            let in_features = info.shape.first().copied().map(|d| d as usize);
            let (packed, dtype) = if ctx.profile.is_some() {
                ctx.pack_tensor(&canonical, &f32s, in_features)?
            } else {
                pack_for_target_rows(&f32s, target, in_features, &canonical)?
            };
            let mut data = Vec::with_capacity(
                packed.packed_weights.len() + packed.scales.len() + packed.biases.len(),
            );
            data.extend_from_slice(&packed.packed_weights);
            let scale_off = data.len() as u64;
            data.extend_from_slice(&packed.scales);
            let bias_off = data.len() as u64;
            data.extend_from_slice(&packed.biases);

            let mut entry = base_format::TensorEntry {
                name: canonical,
                dtype,
                shape: base_shape(info),
                offset: 0,
                length: packed.packed_weights.len() as u64,
                scale_offset: if !packed.scales.is_empty() {
                    Some(scale_off)
                } else {
                    None
                },
                scale_length: if !packed.scales.is_empty() {
                    Some(packed.scales.len() as u64)
                } else {
                    None
                },
                bias_offset: if !packed.biases.is_empty() {
                    Some(bias_off)
                } else {
                    None
                },
                bias_length: if !packed.biases.is_empty() {
                    Some(packed.biases.len() as u64)
                } else {
                    None
                },
                awq_scale_offset: None,
                awq_scale_length: None,
                group_size: if packed.group_size > 0 {
                    Some(packed.group_size)
                } else {
                    None
                },
                layout: None,
                residency: Some(base_format::ResidencyHint::Warm),
                compute_region: ComputeRegion::Accelerator,
                scale_dtype: packed.scale_dtype,
                symmetric: false,
                flags: TensorFlags::empty(),
                checksum_xxh64: None,
                source_ggml_type: None,
                algo: None,
                awq_alpha: None,
                block: None,
            };
            let _ = entry.length; // length will be overwritten by writer
            entry.length = data.len() as u64;
            (entry, data)
        };

        writer.add_tensor(TensorPayload { entry, data });
    }
    eprintln!("  mapped:  {} tensors kept, {} dropped", kept, dropped);
    if unpermuted > 0 {
        eprintln!(
            "  rope:    un-permuted {} q/k tensors into split-half (NeoX) row order",
            unpermuted
        );
    }
    if passthrough_tensors > 0 {
        eprintln!(
            "  kquant:  {} tensors passed through verbatim (no dequant/repack)",
            passthrough_tensors
        );
    }

    // ── Companion mmproj tower (--mmproj) ───────────────────────────
    //
    // llama.cpp ships the perception tower as a SEPARATE mmproj GGUF, so
    // without this a GGUF-sourced bundle is text-only. The tensors go into
    // the same blob but are listed under `header.mmproj.tensors`, so a
    // text-only runtime skips them.
    //
    // No SSM / embedding / rope-permute special cases apply here: a ViT has
    // none of those. What it does have is 1-D norms AND biases (every linear
    // in this tower is biased), which must not be quantized — the shape
    // check below catches both.
    if let Some(mmproj_path) = mmproj {
        let mm = GgufFile::open(mmproj_path)
            .with_context(|| format!("opening mmproj GGUF {:?}", mmproj_path))?;
        match mm.metadata.get("general.type").and_then(|v| v.as_str()) {
            Some("mmproj") => {}
            other => bail!(
                "{:?} is not an mmproj GGUF (general.type = {:?}); pass the companion \
                 mmproj-*.gguf, not the text model",
                mmproj_path,
                other.unwrap_or("<missing>")
            ),
        }

        let hf_cfg = match mmproj_config {
            Some(p) => {
                let bytes =
                    std::fs::read(p).with_context(|| format!("reading --mmproj-config {:?}", p))?;
                let v: serde_json::Value = serde_json::from_slice(&bytes)
                    .with_context(|| format!("parsing --mmproj-config {:?}", p))?;
                // Tower geometry still comes from the GGUF; this only
                // supplies the wrapper-level scalars, which sit at the top
                // level of an HF config.json.
                Some(v)
            }
            None => None,
        };
        let (mm_cfg, patch_expand) = mmproj_config_from_gguf(&mm, hf_cfg.as_ref())?;

        writer.set_mmproj_arch(format!("{}_mm", mapper.canonical_arch()));
        writer.set_mmproj_config(mm_cfg);

        let mut mm_kept = 0usize;
        let mut mm_passthrough = 0usize;
        for info in mm.tensors.iter() {
            // Unknown names are fatal, not skipped: a silently dropped tower
            // weight produces plausible-looking output, not an error.
            let canonical =
                base_arch::muse_glimmer::map_mmproj_gguf_name(&info.name).ok_or_else(|| {
                    anyhow::anyhow!(
                        "unmapped mmproj tensor {:?} — refusing to drop a tower weight",
                        info.name
                    )
                })?;
            let raw = mm
                .tensor_bytes(info)
                .with_context(|| format!("reading mmproj {:?}", info.name))?;

            // Same routing rule as the HF mmproj path (see convert_generic):
            // only a plain, group-aligned 2-D linear weight may carry a
            // packed dtype. The runtime reads pos_embed / patch_embed /
            // norms / biases as raw F16 via `tensor_raw_ptr`, so giving any
            // of them a packed dtype breaks the vision encoder — and
            // pos_embed is 2-D AND group-aligned, so a shape check alone
            // does not catch it. It surfaces as
            // "pos_embed missing/unsupported dtype" and a null tower.
            //
            // Evaluated BEFORE the passthrough branch so a k-quant tower
            // tensor cannot bypass it either.
            // The vision encoder sizes its GEMMs from this shape, so it must
            // be the declared [out, in] (see `base_shape`).
            let mm_shape = base_shape(info);
            let logical_count: usize = info.shape.iter().map(|d| *d as usize).product();
            let must_stay_raw = info.shape.len() != 2
                || logical_count < 64
                || logical_count % 64 != 0
                || canonical.contains("pos_embed")
                || canonical.contains("patch_embed")
                || canonical.ends_with(".bias");

            if !must_stay_raw && kquant_passthrough && kquant_passes_through(info) {
                let (entry, data) = kquant_passthrough_entry(info, raw, canonical, false);
                mm_passthrough += 1;
                mm_kept += 1;
                writer.add_mmproj_tensor(TensorPayload { entry, data });
                continue;
            }

            let mut f32s = dequant_to_f32(info, raw).with_context(|| {
                format!(
                    "dequant mmproj {:?} type={}",
                    info.name,
                    ggml_type_name(info.ggml_type)
                )
            })?;

            // MMPROJ_PATCH_EXPAND — widen the collapsed patch embedder back
            // to the checkpoint's temporal depth.
            //
            // llama.cpp stores `Wa + Wb` (the temporal halves SUMMED, verified
            // byte-exact against the bf16 checkpoint) at width 3*patch^2,
            // where the model's own embedder is a Linear over
            // temporal*3*patch^2. The preprocessor feeds `[f; f]` — the same
            // frame in every slice — so writing `[Wa+Wb | 0]` reproduces
            // `(Wa+Wb)·f` exactly while keeping the declared width, and hence
            // the encoder's whole dispatch, identical to the safetensors
            // path. Zero-padding rather than halving keeps it exact instead
            // of merely close.
            //
            // Row-major [out][in]: each output row gets its 588 real weights
            // followed by (expand-1)*588 zeros.
            let mut mm_shape = mm_shape;
            if patch_expand > 1 && canonical == "vision.patch_embed.weight" {
                let out_w = *info.shape.last().unwrap_or(&1) as usize;
                let in_w = f32s.len() / out_w.max(1);
                let new_in = in_w * patch_expand as usize;
                let mut wide = vec![0.0f32; out_w * new_in];
                for o in 0..out_w {
                    wide[o * new_in..o * new_in + in_w]
                        .copy_from_slice(&f32s[o * in_w..(o + 1) * in_w]);
                }
                f32s = wide;
                mm_shape = vec![out_w as u64, new_in as u64];
            }

            let (entry, data) = if must_stay_raw {
                let bytes: Vec<u8> = f32s
                    .iter()
                    .flat_map(|&f| half::f16::from_f32(f).to_le_bytes())
                    .collect();
                let entry = base_format::TensorEntry {
                    name: canonical,
                    dtype: TensorDtype::F16,
                    shape: mm_shape.clone(),
                    offset: 0,
                    length: bytes.len() as u64,
                    scale_offset: None,
                    scale_length: None,
                    bias_offset: None,
                    bias_length: None,
                    awq_scale_offset: None,
                    awq_scale_length: None,
                    group_size: None,
                    layout: None,
                    residency: Some(base_format::ResidencyHint::Hot),
                    compute_region: ComputeRegion::Gpu,
                    scale_dtype: None,
                    symmetric: false,
                    flags: TensorFlags::empty(),
                    checksum_xxh64: None,
                    source_ggml_type: None,
                    algo: None,
                    awq_alpha: None,
                    block: None,
                };
                (entry, bytes)
            } else {
                // Tower linears take the plain target packing — no profile
                // lookup. A quant profile's rules are written against text
                // tensor names and would not match `vision.*` anyway.
                let (packed, dtype) = pack_for_target(&f32s, target)?;
                let mut data = Vec::with_capacity(
                    packed.packed_weights.len() + packed.scales.len() + packed.biases.len(),
                );
                data.extend_from_slice(&packed.packed_weights);
                let scale_off = data.len() as u64;
                data.extend_from_slice(&packed.scales);
                let bias_off = data.len() as u64;
                data.extend_from_slice(&packed.biases);
                let mut entry = base_format::TensorEntry {
                    name: canonical,
                    dtype,
                    shape: mm_shape.clone(),
                    offset: 0,
                    length: 0,
                    scale_offset: (!packed.scales.is_empty()).then_some(scale_off),
                    scale_length: (!packed.scales.is_empty()).then_some(packed.scales.len() as u64),
                    bias_offset: (!packed.biases.is_empty()).then_some(bias_off),
                    bias_length: (!packed.biases.is_empty()).then_some(packed.biases.len() as u64),
                    awq_scale_offset: None,
                    awq_scale_length: None,
                    group_size: (packed.group_size > 0).then_some(packed.group_size),
                    layout: None,
                    residency: Some(base_format::ResidencyHint::Warm),
                    compute_region: ComputeRegion::Accelerator,
                    scale_dtype: packed.scale_dtype,
                    symmetric: false,
                    flags: TensorFlags::empty(),
                    checksum_xxh64: None,
                    source_ggml_type: None,
                    algo: None,
                    awq_alpha: None,
                    block: None,
                };
                entry.length = data.len() as u64;
                (entry, data)
            };
            mm_kept += 1;
            writer.add_mmproj_tensor(TensorPayload { entry, data });
        }
        eprintln!(
            "  mmproj:  {} tower tensors folded in{}",
            mm_kept,
            if mm_passthrough > 0 {
                format!(" ({} passed through verbatim)", mm_passthrough)
            } else {
                String::new()
            }
        );
    }

    writer.finish().context("writing bundle")?;

    // Sanity-check: reopen and verify zero-copy alignment.
    let reader = BaseReader::open(output).context("reopen for verification")?;
    for t in reader.header().tensors.iter() {
        if t.compute_region == ComputeRegion::Gpu
            && !reader.tensor_is_zero_copy_eligible(&t.name)?
        {
            bail!("tensor {:?} failed zero-copy alignment check", t.name);
        }
    }
    eprintln!(
        "  wrote {} tensors ({} MB)",
        reader.header().tensors.len(),
        std::fs::metadata(output)?.len() / (1024 * 1024)
    );
    Ok(())
}

/// Undo llama.cpp's per-head rotary ROW permutation on a GGUF tensor,
/// operating on the raw (possibly still packed) bytes.
///
/// `convert_hf_to_gguf.py::LlamaModel.permute` rewrites `q_proj`/`k_proj`
/// from the HF split-half layout into the interleaved-pair one:
///
/// ```text
///   gguf_row[h*HD + 2j + k] = hf_row[h*HD + k*HD/2 + j]
/// ```
///
/// so this applies the inverse, `dst[h*HD + k*HD/2 + j] = src[h*HD + 2j + k]`,
/// restoring the split-half order the NeoX rope kernel expects. The two
/// fixed points per head — rows `0` and `HD-1`, the only `(j,k)` with
/// `2j+k == k*HD/2 + j` — are why a permuted and an unpermuted tensor
/// still agree on exactly those rows; anything that "matches on rows 0 and
/// HD-1 only" is this permutation.
///
/// Why this is safe on packed k-quants: the permutation moves whole
/// ROWS (output features) and never reorders elements WITHIN a row. GGUF
/// stores `ne[0]` (the in-features axis) contiguously, so one row is a
/// contiguous byte run, and as long as the row length is a whole number
/// of quant blocks the reorder is a pure `memcpy` shuffle — bit-exact,
/// no dequantization. A row length that straddles a block boundary would
/// NOT be safe, so that is checked and rejected rather than assumed.
fn unpermute_rope_rows(
    info: &base_readers::gguf::TensorInfo,
    bytes: &[u8],
    n_heads: u32,
) -> Result<Vec<u8>> {
    let n_heads = n_heads as usize;
    if n_heads == 0 {
        bail!("head count is zero");
    }
    // GGUF dimension order: ne[0] is the fastest-varying axis (in
    // features); every later dim multiplies the row count.
    let row_elems = *info
        .shape
        .first()
        .ok_or_else(|| anyhow::anyhow!("tensor has no dimensions"))? as usize;
    let total_elems: u64 = info.shape.iter().product();
    if row_elems == 0 || total_elems % row_elems as u64 != 0 {
        bail!("shape {:?} is not a whole number of rows", info.shape);
    }
    let n_rows = (total_elems / row_elems as u64) as usize;

    let (block_elems, block_bytes) = info.ggml_type.block_geometry();
    if row_elems % block_elems != 0 {
        bail!(
            "row length {} is not a multiple of the {} block size {} — the rope \
             row permute cannot be applied to packed blocks that straddle rows; \
             re-convert this tensor from the fp16/bf16 checkpoint instead",
            row_elems,
            base_readers::gguf::ggml_type_name(info.ggml_type),
            block_elems
        );
    }
    let row_bytes = row_elems / block_elems * block_bytes;
    if bytes.len() != n_rows * row_bytes {
        bail!(
            "byte length {} != rows {} x row_bytes {}",
            bytes.len(),
            n_rows,
            row_bytes
        );
    }

    if n_rows % n_heads != 0 {
        bail!(
            "row count {} not divisible by head count {}",
            n_rows,
            n_heads
        );
    }
    let hd = n_rows / n_heads;
    if hd % 2 != 0 {
        bail!("head_dim {} is odd — rotary needs dimension pairs", hd);
    }
    let half = hd / 2;

    let mut out = vec![0u8; bytes.len()];
    for h in 0..n_heads {
        for k in 0..2usize {
            for j in 0..half {
                let src = h * hd + 2 * j + k;
                let dst = h * hd + k * half + j;
                out[dst * row_bytes..(dst + 1) * row_bytes]
                    .copy_from_slice(&bytes[src * row_bytes..(src + 1) * row_bytes]);
            }
        }
    }
    Ok(out)
}

/// The GGUF super-block types `--kquant-passthrough` can copy verbatim.
fn is_passthrough_kquant(t: base_readers::gguf::GgmlType) -> bool {
    use base_readers::gguf::GgmlType;
    matches!(
        t,
        GgmlType::Q2K
            | GgmlType::Q3K
            | GgmlType::Q4K
            | GgmlType::Q5K
            | GgmlType::Q6K
            | GgmlType::Iq4Xs
            | GgmlType::Iq2Xs
            | GgmlType::Iq2S
            | GgmlType::Iq3Xxs
            | GgmlType::Iq3S
    )
}

/// A GGUF MoE expert stack (`ffn_{gate,up,down,gate_up}_exps`).
fn is_gguf_expert_stack(name: &str) -> bool {
    name.contains("_exps")
}

/// The GGUF super-block types the engine's MoE expert class dispatches
/// (its `dt_is_moe_kquant`: the expert GEMV `moe_expert_gemm_<type>` and the
/// bucketed expert GEMM `moe_simd_gemm_<type>` exist for Q4_K, Q5_K and
/// IQ4_XS, Metal). An expert stack passes through, or packs from autoquant's
/// blocks (`overlay::emit_kquant_blocks`), only in these; the other types
/// have dense kernels only. Keep in step with the engine's list.
pub(crate) fn expert_stack_kquant(t: base_readers::gguf::GgmlType) -> bool {
    use base_readers::gguf::GgmlType;
    matches!(t, GgmlType::Q4K | GgmlType::Q5K | GgmlType::Iq4Xs)
}

/// The first expert stack in a type `--kquant-passthrough` copies but
/// `dequant_to_f32` cannot read (the grid i-quants). Expert stacks pass
/// through only as Q4_K / Q5_K / IQ4_XS, so such a tensor has no way into
/// the bundle.
fn unconvertible_expert_stack(
    tensors: &[base_readers::gguf::TensorInfo],
) -> Option<&base_readers::gguf::TensorInfo> {
    use base_readers::gguf::GgmlType;
    tensors.iter().find(|t| {
        is_gguf_expert_stack(&t.name)
            && matches!(
                t.ggml_type,
                GgmlType::Iq2Xs | GgmlType::Iq2S | GgmlType::Iq3Xxs | GgmlType::Iq3S
            )
    })
}

/// Whether `--kquant-passthrough` copies this tensor verbatim. An expert
/// stack does only in the types the MoE expert GEMM dispatches
/// (`expert_stack_kquant`: Q4_K, Q5_K, IQ4_XS); in any other super-block type a
/// copied stack would convert and then abort at the first expert dispatch,
/// so those take the normal convert path instead.
fn kquant_passes_through(t: &base_readers::gguf::TensorInfo) -> bool {
    is_passthrough_kquant(t.ggml_type)
        && (!is_gguf_expert_stack(&t.name) || expert_stack_kquant(t.ggml_type))
}

/// The declared `.base` shape of a GGUF tensor: its `ne` reversed. GGUF
/// lists the fastest-varying axis first (`[in, out]` for a Linear); the
/// header declares shapes outermost-first (`[out, in]`, experts
/// `[E, out, in]`), as the HF path does. The bytes are the same row-major
/// array either way, so only the declaration changes. `TensorInfo` itself
/// stays in `ne` order — the dequant and rope un-permute read it that way.
fn base_shape(info: &base_readers::gguf::TensorInfo) -> Vec<u64> {
    info.shape.iter().rev().copied().collect()
}

/// Build the `.base` entry for a GGUF k-quant tensor copied through
/// verbatim. The payload is the source super-block bytes unchanged.
///
/// A k-quant super-block is self-describing — the 256 elements, their
/// 6-bit sub-scales, the block `d`/`dmin` and (Q5_K/Q6_K) the high-bit
/// planes all live inside the block — so there are no separate scale or
/// bias regions to point at. `dtype` records the bit-width so any tool
/// that ignores `source_ggml_type` still sizes the tensor correctly,
/// while the runtime's `BaseWeightStore::get_dtype` short-circuits on
/// `source_ggml_type` and dispatches the native GGUF kernel.
/// The bundle dtype a passed-through GGUF super-block type is filed under
/// (the base_qN that sizes it from below) and the ggml code the entry
/// records. None for a type `--kquant-passthrough` does not copy.
fn kquant_passthrough_dtype(
    ty: base_readers::gguf::GgmlType,
) -> Option<(base_format::TensorDtype, u32)> {
    use base_format::TensorDtype;
    use base_readers::gguf::GgmlType;
    Some(match ty {
        // 2.625 bits per element: base_q2 sizes it from below.
        GgmlType::Q2K => (TensorDtype::BaseQ2, 10u32),
        // 3.4375 bits per element: base_q3 sizes it from below.
        GgmlType::Q3K => (TensorDtype::BaseQ3, 11u32),
        GgmlType::Q4K => (TensorDtype::BaseQ4, 12u32),
        GgmlType::Q5K => (TensorDtype::BaseQ5, 13u32),
        GgmlType::Q6K => (TensorDtype::BaseQ6, 14u32),
        // 4.25 bits per element: base_q4 sizes it from below, as for Q4_K.
        GgmlType::Iq4Xs => (TensorDtype::BaseQ4, 23u32),
        // The grid i-quants (2.31 / 2.56 / 3.06 / 3.44 bits per element):
        // base_q2 / base_q3 size them from below, as base_q4 does Q4_K.
        GgmlType::Iq2Xs => (TensorDtype::BaseQ2, 17u32),
        GgmlType::Iq2S => (TensorDtype::BaseQ2, 22u32),
        GgmlType::Iq3Xxs => (TensorDtype::BaseQ3, 18u32),
        GgmlType::Iq3S => (TensorDtype::BaseQ3, 21u32),
        _ => return None,
    })
}

fn kquant_passthrough_entry(
    info: &base_readers::gguf::TensorInfo,
    bytes: &[u8],
    canonical: String,
    is_embedding: bool,
) -> (base_format::TensorEntry, Vec<u8>) {
    use base_format::{ComputeRegion, Layout, TensorFlags};

    // Unreachable: the callers gate on `is_passthrough_kquant`.
    let (dtype, ggml_code) = kquant_passthrough_dtype(info.ggml_type)
        .unwrap_or_else(|| unreachable!("kquant passthrough called with {:?}", info.ggml_type));
    // Same class-based routing the re-quantizing path uses: an
    // `embedding` (the mapper's class) stays hot in the GPU region, bulk
    // layer weights go warm to the accelerator region.
    let (region, residency) = if is_embedding {
        (ComputeRegion::Gpu, base_format::ResidencyHint::Hot)
    } else {
        (ComputeRegion::Accelerator, base_format::ResidencyHint::Warm)
    };

    let data = bytes.to_vec();
    let entry = base_format::TensorEntry {
        name: canonical,
        dtype,
        shape: base_shape(info),
        offset: 0,
        length: data.len() as u64,
        // Scales/mins live inside each super-block — no side regions.
        scale_offset: None,
        scale_length: None,
        bias_offset: None,
        bias_length: None,
        awq_scale_offset: None,
        awq_scale_length: None,
        group_size: Some(256),
        layout: Some(Layout::GgufSuper),
        residency: Some(residency),
        compute_region: region,
        scale_dtype: None,
        symmetric: false,
        flags: TensorFlags::empty(),
        checksum_xxh64: None,
        source_ggml_type: Some(ggml_code),
        algo: None,
        awq_alpha: None,
        block: None,
    };
    (entry, data)
}

/// Convert from an HF safetensors directory.
/// Fold a checkpoint's `generation_config.json` into `config`: the generation
/// STOP SET and the author's recommended SAMPLING settings.
///
/// Shared by every directory-shaped conversion path. It used to live inline in
/// `convert_hf`, which meant an MLX checkpoint carrying the same file — and the
/// source downloader keeps it — silently lost both, and was served with runtime
/// fallbacks instead of what its author published.
fn apply_generation_config(input: &std::path::Path, config: &mut base_arch::ArchConfig) {
    let gc_path = input.join("generation_config.json");
    if let Ok(text) = std::fs::read_to_string(&gc_path) {
        if let Ok(gc) = serde_json::from_str::<serde_json::Value>(&text) {
            // The same file also carries the author's recommended SAMPLING
            // settings, which a serving runtime otherwise has to guess at (and
            // guessed wrong: Qwen3.8 asks for top_k 20 / top_p 0.95, and
            // sampling its whole 150K-id tail instead is what tipped agent
            // turns into verbatim repeat loops).
            config.sampling_defaults = base_arch::SamplingDefaults::from_generation_config(&gc);
            if !config.sampling_defaults.is_empty() {
                let sd = &config.sampling_defaults;
                eprintln!(
                    "  sampling: model defaults temp={:?} top_p={:?} top_k={:?} min_p={:?} \
                 (repetition_penalty={:?} recorded, not applied)",
                    sd.temperature, sd.top_p, sd.top_k, sd.min_p, sd.repetition_penalty
                );
            }
            let mut gen_ids: Vec<u32> = Vec::new();
            match &gc["eos_token_id"] {
                serde_json::Value::Number(n) => {
                    if let Some(u) = n.as_u64() {
                        gen_ids.push(u as u32);
                    }
                }
                serde_json::Value::Array(a) => {
                    for x in a {
                        if let Some(u) = x.as_u64() {
                            gen_ids.push(u as u32);
                        }
                    }
                }
                _ => {}
            }
            if !gen_ids.is_empty() {
                let mut ids: Vec<u32> = Vec::new();
                if config.eos_token_id != 0 {
                    ids.push(config.eos_token_id);
                }
                for &e in &config.eos_token_ids {
                    if !ids.contains(&e) {
                        ids.push(e);
                    }
                }
                for &g in &gen_ids {
                    if g != 0 && !ids.contains(&g) {
                        ids.push(g);
                    }
                }
                if ids.len() > config.eos_token_ids.len() + 1 {
                    eprintln!(
                        "  eos:     stop ids {:?} (merged generation_config.json)",
                        ids
                    );
                }
                config.eos_token_id = ids[0];
                config.eos_token_ids = ids[1..].to_vec();
            }
        }
    }
}

fn convert_hf(input: &std::path::Path, output: &std::path::Path, ctx: &QuantContext) -> Result<()> {
    convert_hf_with(input, output, ctx, None)
}

/// A source-row permutation hook: `(source name, logical shape)` → the
/// permutation the converter applies (see `HfMapper::row_permutation`).
type RowPermFn<'a> = &'a dyn Fn(&str, &[u64]) -> Option<base_format::vendor::RowPermutation>;

/// `convert_hf`, with the mapper's row-permutation hook replaced (tests
/// drive the hook on synthetic checkpoints; no shipped mapper declares one).
fn convert_hf_with(
    input: &std::path::Path,
    output: &std::path::Path,
    ctx: &QuantContext,
    row_permutation: Option<RowPermFn<'_>>,
) -> Result<()> {
    use base_arch::hf_mapper_for_model_type;
    use base_readers::hf::HfDir;
    let hf = HfDir::open(input)?;
    // RedHat's speculators packaging keeps model_type inside
    // `transformer_layer_config` (the EAGLE-3 layer's own config).
    let nested_model_type = hf
        .config
        .get("transformer_layer_config")
        .and_then(|t| t.get("model_type"))
        .and_then(|v| v.as_str())
        .map(str::to_string);
    let model_type: &str = hf
        .model_type()
        .or(nested_model_type.as_deref())
        .ok_or_else(|| anyhow::anyhow!("config.json missing model_type"))?;
    // Block drafters (DFlash / DSpark) carry the BACKBONE's model_type
    // (`qwen3`); their `architectures` entry is what tells them apart from
    // the LM they draft for.
    let mapper: &dyn base_arch::HfMapper = if let Some(m) =
        base_arch::dflash::hf_mapper_for_architectures(&hf.config)
    {
        let kind = if base_arch::dflash::is_mtp_sidecar_arch(m.canonical_arch()) {
            "MTP head sidecar"
        } else {
            "block drafter sidecar"
        };
        eprintln!("  arch:    {} ({kind}: {})", model_type, m.canonical_arch());
        m
    } else if let Some(m) = base_arch::dflash::hf_mapper_for_eagle3(&hf.config) {
        eprintln!("  arch:    {} (EAGLE-3 head sidecar)", model_type);
        m
    } else {
        eprintln!("  arch:    {}", model_type);
        hf_mapper_for_model_type(model_type)
            .ok_or_else(|| anyhow::anyhow!("HF model_type {:?} not supported yet", model_type))?
    };
    let config = mapper.config_from_hf(&hf.config)?;
    // Whisper is an encoder-decoder speech model with its own
    // engine-native tensor naming, flat `whisper.*` token metadata, and
    // an all-f16 tensor policy — none of which fit the decoder-only
    // quantize path below. Dedicated path.
    if mapper.canonical_arch() == "whisper" {
        return convert_whisper(input, output, ctx, &hf, config);
    }
    eprintln!(
        "  config:  hidden={}, layers={}, heads={}/{}, ffn={}, vocab={}",
        config.hidden_size,
        config.num_hidden_layers,
        config.num_attention_heads,
        config.num_kv_heads,
        config.intermediate_size,
        config.vocab_size
    );
    // Merge the generation stop set from generation_config.json. HF declares
    // the authoritative end-of-generation ids there; config.json often carries
    // only a single scalar eos. Phi-3 is the canonical case: config.json has
    // eos_token_id=32000 (<|endoftext|>) but generation_config.json has
    // [32000, 32001, 32007] where <|end|>(32007) ends every chat turn. Without
    // the full set the runtime never stops on <|end|>, so the model floods /
    // repeats past its turn (finish_reason=length forever). Keep config.json's
    // primary eos first; append any extra ids from generation_config.json.
    let mut config = config;
    apply_generation_config(input, &mut config);
    if let Some(r) = ctx.drafter_tap_reduce.as_deref() {
        let a = mapper.canonical_arch();
        if !(base_arch::dflash::is_block_drafter_arch(a) || base_arch::dflash::is_eagle3_arch(a)) {
            bail!("--drafter-tap-reduce applies to drafter sidecars (DFlash / DSpark / EAGLE-3), not {a}");
        }
        config
            .extra_config
            .insert("tap_reduce".into(), serde_json::json!(r));
        eprintln!("  drafter: tap_reduce {r} (hyper-connection target tap reduction)");
    }

    if let Some(awq) = ctx.awq_profile.as_ref() {
        if !ctx.awq_skip_fingerprint {
            let fp = hf_inventory_fingerprint(&hf);
            awq.check_fingerprint(&fp)
                .context("AWQ sidecar does not belong to this checkpoint")?;
        }
    }

    let provider = HfTensorProvider { hf: &hf };
    let mmproj_cfg = mmproj_config_from_hf(&hf);
    let config_for_permute = config.clone();
    // Vendor-quantized tensors (fp8 / nvfp4 / mxfp8) are recognised per
    // tensor by the reader; `--store` alone decides how each is stored.
    for f in base_readers::hf::VendorFormat::ALL {
        let n = hf.vendor_count(f);
        if n > 0 {
            eprintln!(
                "  source:  {n} {} tensor(s), stored {} (--store)",
                f.name(),
                ctx.store.store_word(f)
            );
        }
    }
    convert_generic(
        input,
        output,
        ctx,
        mapper.canonical_arch(),
        "hf_safetensors",
        config,
        &provider,
        hf.tensor_names().map(|s| s.to_string()).collect(),
        &tokenizer_from_hf(&hf),
        mmproj_cfg,
        &|n| mapper.norm_shift(n),
        &|n| mapper.rope_permute_heads(n, &config_for_permute),
        &|n| mapper.value_transform(n),
        mapper.shape_fastest_first(),
        // An HF source has nothing to mirror: its dense tensors are the
        // target scheme's business and its vendor tensors `--store`'s.
        false,
        &|n| mapper.row_rms_normalize(n, &config_for_permute),
        &|n, s, spec| {
            if spec {
                mapper.speculator_class(n, s)
            } else {
                mapper.tensor_class(n, s)
            }
        },
        row_permutation.unwrap_or(&|n, s| mapper.row_permutation(n, s)),
    )
}

/// Convert an HF whisper safetensors directory to `.base`.
///
/// Whisper diverges from the decoder-only path on every axis that
/// matters, so it gets its own writer loop:
///
/// - Tensor names map to the engine-native whisper convention
///   (`encoder.blocks.N.attn.query.weight`, …) via
///   `base_arch::whisper::map_hf_tensor_name`.
/// - Default (no `--profile`): EVERY tensor is written as raw f16 (f32
///   sources converted at write time) — the committed f16 bundle
///   behavior. With a quant profile (`profiles/whisper-q8.json` /
///   `whisper-q4.json`) ONLY the 2-D block linear projections
///   (`whisper::is_quantizable_linear`: attn/cross_attn
///   query/key/value/out + mlp.0/mlp.2, encoder and decoder) are packed
///   at the profile's canonical scheme ([W | scales | biases], same
///   layout as LLM tensors); conv1/conv2, positional embeddings,
///   token_embedding, norms and biases stay f16 regardless of the
///   profile's catch-alls. A bare `--target` is NOT honored: its
///   default (base-q4) is indistinguishable from an explicit request,
///   and the default whisper conversion must stay f16.
/// - `proj_out` / `lm_head` is tied to `decoder.token_embedding.weight`
///   (dropped by the name mapper; header carries TIED_EMBEDDINGS).
/// - Flat `whisper.*` special-token metadata is derived from the repo's
///   `tokenizer.json` added_tokens (exact IDs, never a vocab-size
///   table), and the tokenizer.json is embedded verbatim.
/// - Conversion fails loud when any contract-required tensor (derived
///   from the config's encoder/decoder depths) is missing, or when the
///   tokenizer lacks `<|startoftranscript|>`.
fn convert_whisper(
    input: &std::path::Path,
    output: &std::path::Path,
    ctx: &QuantContext,
    hf: &base_readers::hf::HfDir,
    config: base_arch::ArchConfig,
) -> Result<()> {
    use base_arch::whisper;
    use base_format::{
        AlignmentConfig, BaseReader, BaseWriter, ComputeRegion, Header, HeaderFlags,
        LayerDescriptor, LayerKind, LayerPrecision, ModelConfig, QuantScheme, ResidencyHint,
        SourceInfo, TargetBackend, TensorDtype, TensorFlags, TensorPayload, TokenizerBlob,
    };

    eprintln!(
        "  config:  d_model={}, enc_layers={}, dec_layers={}, heads={}, mels={}, vocab={}",
        config.hidden_size,
        config.encoder_layers,
        config.num_hidden_layers,
        config.num_attention_heads,
        config.num_mel_bins,
        config.vocab_size
    );
    if ctx.profile.is_none() && !matches!(ctx.target, TargetScheme::BaseQ4) {
        eprintln!(
            "  note:    whisper quantization is profile-driven; a bare --target is \
             ignored (its default is indistinguishable from an explicit request, and \
             the default whisper conversion stays f16). Pass --profile \
             profiles/whisper-q8.json (or whisper-q4.json). Writing f16."
        );
    }

    // Special-token metadata — hard requirement. A whisper bundle
    // without exact token ids mis-transcribes silently (the historic
    // vocab-size-table bug), so no tokenizer.json = no conversion.
    let tokenizer_json = hf.tokenizer_json.as_ref().context(
        "whisper: model dir has no tokenizer.json (required for whisper.* token metadata)",
    )?;
    let mut metadata =
        whisper::token_metadata_from_tokenizer(tokenizer_json, config.vocab_size as i64)?;
    // large-v3-turbo distillation dropped the translation task; record it so
    // the runtime rejects task=translate instead of silently emitting
    // source-language text (see whisper::supports_translate for the config
    // heuristic). 1 for every non-turbo checkpoint.
    let translate_ok = whisper::supports_translate(&config);
    metadata.insert(
        "whisper.supports_translate".to_string(),
        serde_json::Value::from(translate_ok as i64),
    );
    eprintln!(
        "  tokens:  sot={} eot={} langs={} multilingual={} translate={}",
        metadata["whisper.sot_token_id"],
        metadata["whisper.eot_token_id"],
        metadata["whisper.num_languages"],
        metadata["whisper.is_multilingual"],
        metadata["whisper.supports_translate"],
    );

    // Map source names → engine-native whisper names.
    let mut mapped: Vec<(String, String)> = Vec::new();
    let mut dropped = 0usize;
    for n in hf.tensor_names() {
        match whisper::map_hf_tensor_name(n) {
            Some(c) => mapped.push((n.to_string(), c)),
            None => {
                // The only silently-droppable payload tensor is a key-
                // projection bias, and only because whisper's k_proj is
                // bias-free by construction (HF declares bias=False).
                // A nonstandard export could materialize a NONZERO one —
                // dropping that would silently change attention outputs.
                if n.ends_with("k_proj.bias") {
                    let f32s = hf
                        .tensor_to_f32(n)
                        .with_context(|| format!("reading {n} for the zero check"))?;
                    if f32s.iter().any(|v| *v != 0.0) {
                        bail!(
                            "whisper: source ships a NONZERO {n} — the engine's attention \
                             has no k-bias input, so converting would silently change \
                             outputs. This checkpoint is not a standard whisper export."
                        );
                    }
                }
                dropped += 1;
            }
        }
    }
    eprintln!(
        "  mapped:  {} tensors kept, {} dropped",
        mapped.len(),
        dropped
    );

    // Sanity guard: every contract-required tensor must be present.
    let have: std::collections::BTreeSet<&str> = mapped.iter().map(|(_, c)| c.as_str()).collect();
    let missing: Vec<String> = whisper::required_tensor_names(&config)
        .into_iter()
        .filter(|t| !have.contains(t.as_str()))
        .collect();
    if !missing.is_empty() {
        bail!(
            "whisper: source is missing {} contract-required tensor(s): {}{}",
            missing.len(),
            missing[..missing.len().min(10)].join(", "),
            if missing.len() > 10 { ", …" } else { "" }
        );
    }

    // Per-tensor quant plan. Whisper quantization is profile-driven and
    // touches ONLY the 2-D block linear projections
    // (`whisper::is_quantizable_linear`); conv1/conv2 (3-D), positional
    // embeddings, token_embedding, every norm and every bias are forced
    // to f16 in the write loop below no matter what the profile says —
    // the engine's whisper conv/norm/embedding kernels read half, and
    // quantizing per-channel norm gains wrecks the model. The shipped
    // whisper profiles (whisper-q8.json / whisper-q4.json) encode the
    // same split; the code-side guard additionally makes a generic
    // profile (default-q8.json's `**.weight` catch-all) safe here.
    let quantizing = ctx.profile.is_some();
    // Header quant_scheme reflects what the profile assigns to the
    // linears (uniform across the shipped whisper profiles — probe the
    // first eligible tensor); plain f16 otherwise.
    let mut quant_scheme = QuantScheme::F16;
    if let Some(profile) = &ctx.profile {
        if let Some((_, canonical)) = mapped
            .iter()
            .find(|(_, c)| whisper::is_quantizable_linear(c))
        {
            let resolved = profile
                .resolve_or_err(canonical)
                .with_context(|| format!("profile lookup for tensor {canonical:?}"))?;
            quant_scheme = match resolved.dtype {
                TensorDtype::BaseQ2 => QuantScheme::BaseQ2,
                TensorDtype::BaseQ3 => QuantScheme::BaseQ3,
                TensorDtype::BaseQ4 => QuantScheme::BaseQ4,
                TensorDtype::BaseQ5 => QuantScheme::BaseQ5,
                TensorDtype::BaseQ6 => QuantScheme::BaseQ6,
                TensorDtype::BaseQ8 => QuantScheme::BaseQ8,
                TensorDtype::Mxfp4 => QuantScheme::Mxfp4,
                TensorDtype::Nvfp4 => QuantScheme::Nvfp4,
                TensorDtype::Bf16 => QuantScheme::Bf16,
                _ => QuantScheme::F16,
            };
        }
    }
    let has_quant_tensors = !matches!(quant_scheme, QuantScheme::F16 | QuantScheme::Bf16);

    let header = Header {
        schema: 1,
        arch: "whisper".to_string(),
        // Default f16; with a profile, the scheme of the quantized
        // linears (per-tensor dtypes below stay authoritative).
        quant_scheme,
        min_hw: "apple_m1".to_string(),
        created: header_created(ctx.created),
        base_rt_version: env!("CARGO_PKG_VERSION").to_string(),
        source: SourceInfo {
            format: "hf_safetensors".to_string(),
            sha256: "".to_string(), // streaming hash over a directory is a follow-up
            filename: input
                .file_name()
                .and_then(|n| n.to_str())
                .unwrap_or("unknown")
                .to_string(),
        },
        tokenizer: TokenizerBlob {
            fields: tokenizer_from_hf(hf),
        },
        config: ModelConfig {
            fields: config.to_config_map(),
        },
        metadata,
        target_backend: TargetBackend::Metal,
        quant_profile: ctx.profile_name().unwrap_or("").to_string(),
        alignment: AlignmentConfig::default(),
        // QUANTIZED only when a profile routed the linears to a packed
        // scheme; the default all-f16 bundle stays unflagged. lm_head
        // shares bytes with decoder.token_embedding.weight.
        flags: if has_quant_tensors {
            HeaderFlags::TIED_EMBEDDINGS | HeaderFlags::QUANTIZED
        } else {
            HeaderFlags::TIED_EMBEDDINGS
        },
        // Layer map covers the decoder stack (the half that drives KV
        // sizing); the encoder depth lives in config.encoder_layers.
        layers: (0..config.num_hidden_layers)
            .map(|_| LayerDescriptor {
                kind: LayerKind::AttentionDense,
                moe_n_experts: 0,
                moe_n_active: 0,
                shared_attn_layer: None,
                compute_hint: Some(ComputeRegion::Accelerator),
                precision: LayerPrecision::default(),
            })
            .collect(),
        tensors: vec![],
        mmproj: None,
        speculator: None,
        calibration: None,
        sig: None,
        provenance: None,
        activations: None,
    };

    let mut writer = BaseWriter::create(output, header).context("create writer")?;

    let pb = indicatif::ProgressBar::new(mapped.len() as u64);
    let pb_template = if quantizing {
        "  writing [{bar:28}] {pos}/{len} {msg}"
    } else {
        "  writing f16 [{bar:28}] {pos}/{len} {msg}"
    };
    pb.set_style(
        indicatif::ProgressStyle::with_template(pb_template)
            .expect("valid progress template")
            .progress_chars("=>-"),
    );
    for (src_name, canonical) in &mapped {
        pb.set_message(canonical.clone());
        let shape = hf
            .tensor_info(src_name)
            .map(|t| t.shape.clone())
            .ok_or_else(|| anyhow::anyhow!("tensor {src_name} missing"))?;
        let f32s = hf
            .tensor_to_f32(src_name)
            .with_context(|| format!("reading {src_name}"))?;

        // Embeddings / positional tables / 1-D norms+biases → GPU region
        // (page-aligned, zero-copy, always resident). Conv + linear
        // weights → Accelerator region, resident with their layer.
        let is_gpu_resident = shape.len() == 1
            || canonical == "decoder.token_embedding.weight"
            || canonical.ends_with("positional_embedding");
        let (region, residency) = if is_gpu_resident {
            (ComputeRegion::Gpu, ResidencyHint::Hot)
        } else {
            (ComputeRegion::Accelerator, ResidencyHint::Warm)
        };

        let (entry, data) =
            if quantizing && shape.len() == 2 && whisper::is_quantizable_linear(canonical) {
                // Profile-routed block linear: pack at the canonical scheme,
                // [W | scales | biases] in one blob — exactly the layout the
                // LLM quant tensors use. A profile may still route these to
                // f16 (whisper-f16.json); pack_tensor then returns raw f16
                // bytes with empty scale/bias streams and the entry
                // degenerates to the plain case.
                let in_features = shape.last().copied().map(|d| d as usize);
                let (packed, dtype) = ctx
                    .pack_tensor(canonical, &f32s, in_features)
                    .with_context(|| format!("packing {canonical}"))?;
                let mut data = Vec::with_capacity(
                    packed.packed_weights.len() + packed.scales.len() + packed.biases.len(),
                );
                data.extend_from_slice(&packed.packed_weights);
                let scale_off = data.len() as u64;
                data.extend_from_slice(&packed.scales);
                let bias_off = data.len() as u64;
                data.extend_from_slice(&packed.biases);
                let entry = base_format::TensorEntry {
                    name: canonical.clone(),
                    dtype,
                    shape,
                    offset: 0,
                    length: data.len() as u64,
                    scale_offset: if !packed.scales.is_empty() {
                        Some(scale_off)
                    } else {
                        None
                    },
                    scale_length: if !packed.scales.is_empty() {
                        Some(packed.scales.len() as u64)
                    } else {
                        None
                    },
                    bias_offset: if !packed.biases.is_empty() {
                        Some(bias_off)
                    } else {
                        None
                    },
                    bias_length: if !packed.biases.is_empty() {
                        Some(packed.biases.len() as u64)
                    } else {
                        None
                    },
                    awq_scale_offset: None,
                    awq_scale_length: None,
                    group_size: if packed.group_size > 0 {
                        Some(packed.group_size)
                    } else {
                        None
                    },
                    layout: None,
                    residency: Some(residency),
                    compute_region: region,
                    scale_dtype: packed.scale_dtype,
                    symmetric: false,
                    flags: TensorFlags::empty(),
                    checksum_xxh64: None,
                    source_ggml_type: None,
                    algo: None,
                    awq_alpha: None,
                    block: None,
                };
                (entry, data)
            } else {
                // Everything else — and every tensor on the default path —
                // is raw f16.
                let bytes: Vec<u8> = f32s
                    .iter()
                    .flat_map(|&f| half::f16::from_f32(f).to_le_bytes())
                    .collect();
                let entry = base_format::TensorEntry {
                    name: canonical.clone(),
                    dtype: TensorDtype::F16,
                    shape,
                    offset: 0,
                    length: bytes.len() as u64,
                    scale_offset: None,
                    scale_length: None,
                    bias_offset: None,
                    bias_length: None,
                    awq_scale_offset: None,
                    awq_scale_length: None,
                    group_size: None,
                    layout: None,
                    residency: Some(residency),
                    compute_region: region,
                    scale_dtype: None,
                    symmetric: false,
                    flags: TensorFlags::empty(),
                    checksum_xxh64: None,
                    source_ggml_type: None,
                    algo: None,
                    awq_alpha: None,
                    block: None,
                };
                (entry, bytes)
            };
        writer.add_tensor(TensorPayload { entry, data });
        pb.inc(1);
    }
    pb.finish_and_clear();

    writer.finish().context("writing bundle")?;

    let reader = BaseReader::open(output).context("reopen for verification")?;
    for t in reader.header().tensors.iter() {
        if t.compute_region == ComputeRegion::Gpu
            && !reader.tensor_is_zero_copy_eligible(&t.name)?
        {
            bail!("tensor {:?} failed zero-copy alignment check", t.name);
        }
    }
    eprintln!(
        "  wrote {} tensors ({} MB)",
        reader.header().tensors.len(),
        std::fs::metadata(output)?.len() / (1024 * 1024)
    );
    Ok(())
}

/// Convert from an MLX-quantized safetensors directory.
fn convert_mlx(
    input: &std::path::Path,
    output: &std::path::Path,
    ctx: &QuantContext,
) -> Result<()> {
    use base_arch::hf_mapper_for_model_type;
    use base_readers::mlx::MlxDir;
    let mlx = MlxDir::open(input)?;
    let model_type = mlx
        .hf
        .model_type()
        .ok_or_else(|| anyhow::anyhow!("config.json missing model_type"))?;
    eprintln!(
        "  arch:    {} (MLX-quantized bits={} group_size={})",
        model_type, mlx.quant.bits, mlx.quant.group_size
    );
    // Per `CANONICAL_QUANT_SPEC.md`: profile-driven canonical-quant
    // requires fp16/bf16/fp32 source. MLX 4-bit/8-bit checkpoints
    // are already-quantized; quant-from-quant compounds error and
    // contradicts the bit-budget contract. Reject by default; users
    // who explicitly accept the lossy path opt in via
    // `--allow-quant-from-quant`.
    if ctx.profile.is_some() && !ctx.allow_quant_from_quant {
        bail!(
            "MLX-quantized source ({}-bit, gs={}) is not a valid input for --profile (per \
             CANONICAL_QUANT_SPEC.md, canonical-quant requires fp16/bf16/fp32 source). \
             Re-fetch the fp16/bf16 HF checkpoint, or pass --allow-quant-from-quant to \
             accept the compounded quant error.",
            mlx.quant.bits,
            mlx.quant.group_size
        );
    }
    let mapper = hf_mapper_for_model_type(model_type)
        .ok_or_else(|| anyhow::anyhow!("model_type {:?} not supported yet", model_type))?;
    let mut config = mapper.config_from_hf(&mlx.hf.config)?;
    // An MLX checkpoint ships the same generation_config.json as its HF source
    // (the source downloader keeps it), so it gets the same stop set and the
    // same published sampling defaults.
    apply_generation_config(input, &mut config);
    eprintln!(
        "  config:  hidden={}, layers={}, heads={}/{}, ffn={}, vocab={}",
        config.hidden_size,
        config.num_hidden_layers,
        config.num_attention_heads,
        config.num_kv_heads,
        config.intermediate_size,
        config.vocab_size
    );
    if ctx.mlx_passthrough {
        if mlx.quant.bits != 4 || mlx.quant.group_size != 64 {
            bail!(
                "--mlx-passthrough requires a 4-bit group-size-64 MLX source (this one is \
                 {}-bit gs={})",
                mlx.quant.bits,
                mlx.quant.group_size
            );
        }
        eprintln!("  passthrough: reusing MLX q4 payloads verbatim (bit-identical weights)");
    }
    let names: Vec<String> = mlx
        .hf
        .tensor_names()
        .filter(|n| !n.ends_with(".scales") && !n.ends_with(".biases"))
        .map(|s| s.to_string())
        .collect();
    let provider = MlxTensorProvider { mlx: &mlx };
    let mmproj_cfg = mmproj_config_from_hf(&mlx.hf);
    let config_for_permute = config.clone();
    convert_generic(
        input,
        output,
        ctx,
        mapper.canonical_arch(),
        "mlx_safetensors",
        config,
        &provider,
        names.clone(),
        &tokenizer_from_hf(&mlx.hf),
        mmproj_cfg,
        // The MLX rule, not the HF one: mlx-lm may have baked a family's
        // norm offset into the stored values already (Qwen3.5+ does), and
        // shifting those again is BAS-959.
        &|n| mapper.mlx_norm_shift(n),
        &|n| mapper.rope_permute_heads(n, &config_for_permute),
        &|n| mapper.value_transform(n),
        mapper.shape_fastest_first(),
        // Quantized MLX source: mirror its per-tensor quantization
        // decisions (transplant what it quantized, carry what it kept
        // unquantized).
        true,
        &|n| mapper.row_rms_normalize(n, &config_for_permute),
        &|n, s, spec| {
            if spec {
                mapper.speculator_class(n, s)
            } else {
                mapper.tensor_class(n, s)
            }
        },
        &|_, _| None,
    )?;
    if ctx.validate {
        validate_mlx_bundle(output, &mlx, &names, mapper.canonical_arch(), &|n| {
            mapper.mlx_norm_shift(n)
        })?;
    }
    Ok(())
}

/// `--validate` gate for `--mlx-passthrough` conversions: re-open the
/// written `.base` and byte-compare every main-bundle tensor against
/// the MLX source. Acceptance is exact equality, not "close" — this is
/// what makes the bundle a trustworthy oracle for index-level DSA
/// validation later.
///
/// Coverage by stored dtype:
///   * `BaseQ4`/`BaseQ8` with a quantized MLX source — packed nibbles,
///     scales and biases must match the source verbatim.
///   * `BaseQ4`/`BaseQ8` from an unquantized source — recomputed via
///     the same deterministic pack path and compared.
///   * `F16` — recomputed dequant→f16 (norm shift applied on 1-D) and
///     compared.
///   * anything else (F32 SSM tensors etc.) is counted as skipped.
///
/// Note: assumes source names map 1:1 to written tensors (true for MLX
/// sources — the stacking/splitting providers are no-ops there).
fn validate_mlx_bundle(
    output: &std::path::Path,
    mlx: &base_readers::mlx::MlxDir,
    source_names: &[String],
    canonical_arch: &str,
    norm_shift: &dyn Fn(&str) -> f32,
) -> Result<()> {
    use base_format::{BaseReader, TensorDtype};
    let reader = BaseReader::open(output).context("re-opening written .base for --validate")?;
    let (mut n_pass, mut n_f16, mut n_repack, mut n_skip) = (0usize, 0usize, 0usize, 0usize);
    // 1-D tensors the converter offset from the source. The comparison
    // below mirrors the converter's own rule, so it cannot judge the rule;
    // the count makes the rule's effect visible (BAS-959 passed "byte-
    // identical" with every norm shifted — it should read 0 shifted for
    // a family whose MLX export already carries its offset).
    let mut n_shifted = 0usize;
    for n in source_names {
        let Some(Canonical::Main(canonical)) = to_canonical_name(n, canonical_arch) else {
            continue;
        };
        let entry = reader
            .header()
            .tensors
            .iter()
            .find(|t| t.name == canonical)
            .with_context(|| format!("--validate: {canonical} missing from written .base"))?
            .clone();
        let data = reader.tensor_bytes(&canonical)?;
        match entry.dtype {
            TensorDtype::BaseQ4 | TensorDtype::BaseQ8 => {
                let bits = if entry.dtype == TensorDtype::BaseQ4 {
                    4
                } else {
                    8
                };
                let gs = entry.group_size.unwrap_or(64);
                let scale_off = entry.scale_offset.unwrap_or(data.len() as u64) as usize;
                let bias_off = entry.bias_offset.unwrap_or(data.len() as u64) as usize;
                let (got_packed, got_scales, got_biases) = (
                    &data[..scale_off],
                    &data[scale_off..bias_off],
                    &data[bias_off..],
                );
                match mlx.tensor_packed(n, bits, gs)? {
                    Some(p) => {
                        // Scales/biases are compared against what the WRITE
                        // path emits, not the raw source bytes: base_q4 stores
                        // f16, so a bf16-scaled checkpoint (mlx-lm >= 0.20) is
                        // narrowed on the way in. Comparing raw bf16 here
                        // failed every such tensor deterministically, which
                        // made --validate unusable on current checkpoints. The
                        // packed weights themselves are still byte-verbatim.
                        let (want_scales, _) =
                            base_readers::mlx::narrow_to_f16_le(p.scales, p.scale_dtype)?;
                        let (want_biases, _) =
                            base_readers::mlx::narrow_to_f16_le(p.biases, p.scale_dtype)?;
                        ensure_bytes_eq(&canonical, "packed weights", got_packed, p.packed)?;
                        ensure_bytes_eq(&canonical, "scales", got_scales, &want_scales)?;
                        ensure_bytes_eq(&canonical, "biases", got_biases, &want_biases)?;
                        n_pass += 1;
                    }
                    None => {
                        let f32s = mlx.tensor_to_f32(n)?;
                        let target = if bits == 4 {
                            TargetScheme::BaseQ4
                        } else {
                            TargetScheme::BaseQ8
                        };
                        let (packed, _) = pack_for_target(&f32s, target)?;
                        ensure_bytes_eq(
                            &canonical,
                            "packed weights",
                            got_packed,
                            &packed.packed_weights,
                        )?;
                        ensure_bytes_eq(&canonical, "scales", got_scales, &packed.scales)?;
                        ensure_bytes_eq(&canonical, "biases", got_biases, &packed.biases)?;
                        n_repack += 1;
                    }
                }
            }
            TensorDtype::F16 => {
                let mut f32s = mlx.tensor_to_f32(n)?;
                if entry.shape.len() == 1 {
                    let s = norm_shift(&canonical);
                    if s != 0.0 {
                        n_shifted += 1;
                        for v in f32s.iter_mut() {
                            *v += s;
                        }
                    }
                }
                let expect: Vec<u8> = f32s
                    .iter()
                    .flat_map(|&f| half::f16::from_f32(f).to_le_bytes())
                    .collect();
                ensure_bytes_eq(&canonical, "f16 payload", data, &expect)?;
                n_f16 += 1;
            }
            _ => {
                n_skip += 1;
            }
        }
    }
    eprintln!(
        "  validate: OK — byte-identical to source ({n_pass} passthrough, {n_f16} f16 of which \
         {n_shifted} norm-shifted, {n_repack} repacked, {n_skip} skipped)"
    );
    Ok(())
}

fn ensure_bytes_eq(canonical: &str, what: &str, got: &[u8], want: &[u8]) -> Result<()> {
    if got.len() != want.len() {
        bail!(
            "--validate: {canonical} {what}: written length {} != source {}",
            got.len(),
            want.len()
        );
    }
    if got != want {
        let idx = got
            .iter()
            .zip(want.iter())
            .position(|(a, b)| a != b)
            .unwrap_or(0);
        bail!("--validate: {canonical} {what}: byte mismatch at offset {idx}");
    }
    Ok(())
}

fn tokenizer_from_hf(
    hf: &base_readers::hf::HfDir,
) -> std::collections::BTreeMap<String, serde_json::Value> {
    use serde_json::json;
    let mut m = std::collections::BTreeMap::new();
    m.insert("tokenizer_type".into(), json!("hf"));
    if let Some(tj) = &hf.tokenizer_json {
        m.insert("tokenizer.json".into(), tj.clone());
    }
    if let Some(tc) = &hf.tokenizer_config {
        m.insert("tokenizer_config.json".into(), tc.clone());
    }
    // Gemma 4 (and some other recent models) ship the chat template as a
    // separate `chat_template.jinja` file rather than inside
    // `tokenizer_config.json`. Mirror it into the runtime-visible
    // `tokenizer.chat_template` slot the BaseWeightStore already reads
    // (`base_weight_store.cpp:459`). Without this the runtime falls
    // back to its hardcoded chat template, which on Gemma 4 sends
    // `<start_of_turn>` markers the model has never seen during
    // training and silently corrupts long generations.
    if let Some(jinja) = &hf.chat_template_jinja {
        m.insert("tokenizer.chat_template".into(), json!(jinja));
    }
    m
}

/// Wrapper-level multimodal settings an mmproj GGUF cannot carry, keyed on
/// `clip.projector_type`.
///
/// An mmproj GGUF describes the TOWER (`clip.vision.*`: depth, widths, head
/// count, patch/image size, merge size) but nothing about how the text model
/// splices its output in — the image/video token ids, the pooling kernel, the
/// soft-token count and the tower's RoPE theta all live in the HF
/// `config.json` / `processor_config.json` that llama.cpp consumed and did
/// not re-emit. Without them the runtime cannot place image embeddings.
///
/// These values were read back out of a known-good HF-sourced bundle for the
/// same checkpoint, so they are transcriptions rather than guesses — but they
/// are still per-checkpoint constants, which is why an unknown projector type
/// is a hard error and `--mmproj-config` always wins.
struct ProjectorDefaults {
    image_token_id: u64,
    video_token_id: Option<u64>,
    vision_soft_tokens_per_image: u64,
    pooling_kernel_size: Option<u64>,
    rope_theta: f32,
    /// Temporal depth of the checkpoint's patch embedder. The published
    /// mmproj may store fewer slices (llama.cpp collapses them by summing);
    /// the tower is widened back to this before it reaches the runtime.
    temporal_patch_size: u64,
}

fn projector_defaults(projector_type: &str) -> Option<ProjectorDefaults> {
    match projector_type {
        // meta-models/Muse-Glimmer-30B. Verified against muse-glimmer-q4.base
        // (converted from the safetensors checkpoint): image token 200092,
        // one soft token per image, tower RoPE theta 10000.
        "muse-glimmer" => Some(ProjectorDefaults {
            image_token_id: 200092,
            video_token_id: None,
            vision_soft_tokens_per_image: 1,
            pooling_kernel_size: None,
            rope_theta: 10000.0,
            temporal_patch_size: 2,
        }),
        _ => None,
    }
}

/// Build the mmproj config block from an mmproj GGUF's `clip.*` metadata,
/// the tower's own tensor shapes, and either `--mmproj-config` or the
/// per-projector-type table above.
///
/// Emits the SAME schema `mmproj_config_from_hf` does — a `vision_config`
/// sub-object plus the wrapper-level scalars — because the runtime parses one
/// shape regardless of which converter path wrote the bundle.
fn mmproj_config_from_gguf(
    mm: &base_readers::gguf::GgufFile,
    hf_config: Option<&serde_json::Value>,
) -> Result<(std::collections::BTreeMap<String, serde_json::Value>, u64)> {
    use serde_json::json;
    let meta = &mm.metadata;
    let get_u64 = |k: &str| meta.get(k).and_then(|v| v.as_u64());
    let get_f32 = |k: &str| meta.get(k).and_then(|v| v.as_f32());

    let projector_type = meta
        .get("clip.projector_type")
        .and_then(|v| v.as_str())
        .ok_or_else(|| anyhow::anyhow!("mmproj GGUF missing clip.projector_type"))?
        .to_string();

    // Tower geometry — straight out of clip.vision.*.
    let hidden = get_u64("clip.vision.embedding_length")
        .ok_or_else(|| anyhow::anyhow!("mmproj missing clip.vision.embedding_length"))?;
    let layers = get_u64("clip.vision.block_count")
        .ok_or_else(|| anyhow::anyhow!("mmproj missing clip.vision.block_count"))?;
    let heads = get_u64("clip.vision.attention.head_count")
        .ok_or_else(|| anyhow::anyhow!("mmproj missing clip.vision.attention.head_count"))?;
    let ffn = get_u64("clip.vision.feed_forward_length")
        .ok_or_else(|| anyhow::anyhow!("mmproj missing clip.vision.feed_forward_length"))?;
    let patch = get_u64("clip.vision.patch_size")
        .ok_or_else(|| anyhow::anyhow!("mmproj missing clip.vision.patch_size"))?;
    let image_size = get_u64("clip.vision.image_size")
        .ok_or_else(|| anyhow::anyhow!("mmproj missing clip.vision.image_size"))?;
    let out_hidden = get_u64("clip.vision.projection_dim")
        .ok_or_else(|| anyhow::anyhow!("mmproj missing clip.vision.projection_dim"))?;
    let merge = get_u64("clip.vision.spatial_merge_size").unwrap_or(1);
    let eps = get_f32("clip.vision.attention.layer_norm_epsilon").unwrap_or(1e-5);

    // Derived from tensor shapes rather than metadata, because llama.cpp
    // does not record either. GGUF dims are innermost-first, so a Linear
    // stored [in, out] means ne[1] is the output width.
    let projector_hidden = mm
        .tensor_by_name("mm.1.weight")
        .and_then(|t| t.shape.get(1).copied())
        .ok_or_else(|| anyhow::anyhow!("mmproj missing mm.1.weight (projector hidden width)"))?;
    // The learned position table is a [pos_h * pos_w, dim] grid the runtime
    // bilinearly resamples per image. The reader wants the two sides, not the
    // product, and the grid is square for every projector shipped so far.
    let pos_embed_size = mm
        .tensor_by_name("v.position_embd.weight")
        .and_then(|t| t.shape.get(1).copied())
        .ok_or_else(|| anyhow::anyhow!("mmproj missing v.position_embd.weight"))?;
    let pos_embed_side = (pos_embed_size as f64).sqrt().round() as u64;
    if pos_embed_side * pos_embed_side != pos_embed_size {
        bail!(
            "position table has {} entries, which is not a square grid — cannot derive \
             pos_emb_height/pos_emb_width for projector {:?}",
            pos_embed_size,
            projector_type
        );
    }

    // Wrapper-level settings: --mmproj-config wins, else the table.
    let from_hf = |k: &str| hf_config.and_then(|c| c.get(k)).cloned();
    let defaults = projector_defaults(&projector_type);
    if defaults.is_none() && hf_config.is_none() {
        bail!(
            "unknown clip.projector_type {:?}: the multimodal token ids, pooling kernel, \
             soft-token count and tower RoPE theta are not present in any mmproj GGUF. \
             Pass --mmproj-config <config.json> from the HF checkpoint, or add a \
             projector_defaults() entry for this type.",
            projector_type
        );
    }

    let mut assumed: Vec<String> = Vec::new();
    let mut resolve_u64 = |key: &str, fallback: Option<u64>| -> Option<serde_json::Value> {
        if let Some(v) = from_hf(key) {
            return Some(v);
        }
        fallback.map(|n| {
            assumed.push(format!("{key}={n}"));
            json!(n)
        })
    };

    // Temporal depth of the patch embedder, derived from the weight itself.
    //
    // The HF checkpoint's patch embedding is a Linear over
    // `temporal_patch_size * 3 * patch^2` (2*3*14*14 = 1176 for Muse
    // Glimmer). llama.cpp's mmproj stores 3*patch^2 = 588 instead — NOT a
    // truncation: it is the two temporal halves SUMMED. Verified against the
    // bf16 checkpoint, `gguf == W[:, :588] + W[:, 588:]` to max|diff| = 0.0.
    //
    // That collapse is exact for still images, and only for them: the
    // preprocessor fills every temporal slice with the same frame, so
    // `W·[f;f] == (Wa+Wb)·f`. We therefore keep the CHECKPOINT's temporal
    // depth and widen the weight back to it (MMPROJ_PATCH_EXPAND), rather
    // than declaring a narrower tower — that way the encoder runs the exact
    // dispatch the safetensors path already exercises.
    //
    // Getting the declared width out of step with the stored weight is
    // silent at convert time and fatal at inference: the GEMM reads
    // `n * K` past the end of a too-narrow weight, and ~49% of patch_embed
    // comes back non-finite (750 of 1536 output columns), taking every
    // later stage to 100% NaN.
    let patch_in: u64 = mm
        .tensor_by_name("v.patch_embd.weight")
        .map(|pe| pe.shape.iter().rev().skip(1).product())
        .ok_or_else(|| anyhow::anyhow!("mmproj missing v.patch_embd.weight"))?;
    let per_frame = 3 * patch * patch;
    if per_frame == 0 || patch_in % per_frame != 0 {
        bail!(
            "mmproj patch embedder has {} input elements, which is not a multiple of \
             3 * patch^2 ({}) — cannot infer temporal_patch_size for projector {:?}",
            patch_in,
            per_frame,
            projector_type
        );
    }
    // The bundle always declares the checkpoint's own temporal depth, even
    // when the mmproj stores the collapsed single-frame weight: the tower is
    // widened back to `temporal_patch_size * 3 * patch^2` at write time (see
    // MMPROJ_PATCH_EXPAND in the tensor loop). Keeping the declared width at
    // the checkpoint's value means the encoder runs the exact same shape the
    // safetensors path produces, instead of a second, narrower code path.
    let gguf_temporal = patch_in / per_frame;
    let temporal_patch_size = defaults
        .as_ref()
        .map(|d| d.temporal_patch_size)
        .unwrap_or(gguf_temporal);
    if temporal_patch_size % gguf_temporal != 0 {
        bail!(
            "mmproj patch embedder has {} temporal slice(s) but projector {:?} expects {} — \
             not an integer multiple, cannot widen",
            gguf_temporal,
            projector_type,
            temporal_patch_size
        );
    }

    let mut m = std::collections::BTreeMap::new();
    m.insert(
        "vision_config".into(),
        json!({
            "hidden_size": hidden,
            "num_hidden_layers": layers,
            "num_attention_heads": heads,
            "intermediate_size": ffn,
            "patch_size": patch,
            "image_size": image_size,
            // Key names below are the ones base_weight_store.cpp's
            // muse_glimmer branch actually reads. They differ from the HF
            // config spelling (merge_size vs spatial_merge_size,
            // patch_temporal vs temporal_patch_size, pos_emb_height/width
            // vs a single size, and rope_theta NESTED under
            // rope_parameters). Every one of those has a default that
            // happens to be right for this checkpoint, so spelling them
            // the HF way looks correct in `basert inspect` and silently
            // ignores whatever the file actually says.
            "merge_size": merge,
            "patch_temporal": temporal_patch_size,
            "layer_norm_eps": eps,
            "pos_emb_height": pos_embed_side,
            "pos_emb_width": pos_embed_side,
            "rope_parameters": {
                "rope_theta": from_hf("rope_theta")
                    .and_then(|v| v.as_f64())
                    .unwrap_or_else(|| {
                        let t = defaults.as_ref().map(|d| d.rope_theta).unwrap_or(10000.0);
                        t as f64
                    })
            },
        }),
    );
    m.insert("out_hidden_size".into(), json!(out_hidden));
    m.insert("projector_hidden_size".into(), json!(projector_hidden));

    if let Some(v) = resolve_u64(
        "image_token_id",
        defaults.as_ref().map(|d| d.image_token_id),
    ) {
        m.insert("image_token_id".into(), v);
    }
    if let Some(v) = resolve_u64(
        "video_token_id",
        defaults.as_ref().and_then(|d| d.video_token_id),
    ) {
        m.insert("video_token_id".into(), v);
    }
    if let Some(v) = resolve_u64(
        "vision_soft_tokens_per_image",
        defaults.as_ref().map(|d| d.vision_soft_tokens_per_image),
    ) {
        m.insert("vision_soft_tokens_per_image".into(), v);
    }
    if let Some(v) = resolve_u64(
        "pooling_kernel_size",
        defaults.as_ref().and_then(|d| d.pooling_kernel_size),
    ) {
        m.insert("pooling_kernel_size".into(), v);
    }

    if !assumed.is_empty() {
        eprintln!(
            "  mmproj:  assumed from projector_type={:?}: {}",
            projector_type,
            assumed.join(", ")
        );
        eprintln!("           (pass --mmproj-config to take these from the HF checkpoint)");
    }
    Ok((m, temporal_patch_size / gguf_temporal))
}

/// Extract the mmproj config block from an HF directory's `config.json`
/// (and `processor_config.json`, when present). Returns an empty map for
/// text-only models. Captures the bits the runtime needs to drive the
/// vision / audio prefill paths: tower configs, multimodal token IDs,
/// soft-token counts, and image-pooling parameters.
fn mmproj_config_from_hf(
    hf: &base_readers::hf::HfDir,
) -> std::collections::BTreeMap<String, serde_json::Value> {
    let mut m = std::collections::BTreeMap::new();
    let cfg = &hf.config;

    // Multimodal sub-configs — passed through verbatim. Runtime parses
    // hidden_size / num_hidden_layers / patch_size / etc. from these.
    for key in ["vision_config", "audio_config"] {
        if let Some(v) = cfg.get(key) {
            m.insert(key.into(), v.clone());
        }
    }

    // Multimodal token IDs and soft-token counts (Gemma 4 family).
    for key in [
        "image_token_id",
        "boi_token_id",
        "eoi_token_id",
        "audio_token_id",
        "boa_token_id",
        "eoa_token_id",
        "vision_soft_tokens_per_image",
        // Muse Glimmer: video placeholder + projector widths (the ViT's
        // post-pixel-shuffle width and the adapter's hidden width, which
        // live at the wrapper level rather than inside `vision_config`).
        "video_token_id",
        "out_hidden_size",
        "projector_hidden_size",
    ] {
        if let Some(v) = cfg.get(key) {
            m.insert(key.into(), v.clone());
        }
    }

    // processor_config.json — image_processor.pooling_kernel_size and
    // audio sequence length live here, not in config.json. Read it from
    // the model_dir; tolerate absence (older checkpoints may omit it).
    let processor_path = hf.model_dir.join("processor_config.json");
    if let Ok(bytes) = std::fs::read(&processor_path) {
        if let Ok(pcfg) = serde_json::from_slice::<serde_json::Value>(&bytes) {
            for key in ["audio_seq_length", "audio_ms_per_token", "image_seq_length"] {
                if let Some(v) = pcfg.get(key) {
                    m.insert(key.into(), v.clone());
                }
            }
            // Pooling kernel size lives nested under image_processor.
            if let Some(ip) = pcfg.get("image_processor") {
                if let Some(pk) = ip.get("pooling_kernel_size") {
                    m.insert("pooling_kernel_size".into(), pk.clone());
                }
                if let Some(ps) = ip.get("patch_size") {
                    // Same key already present in vision_config; expose
                    // the processor-level one as a top-level fallback for
                    // simpler runtime parsing.
                    m.insert("processor_patch_size".into(), ps.clone());
                }
            }
        }
    }

    m
}

/// Abstraction over GGUF vs HF vs MLX so the shared convert logic
/// doesn't care where bytes come from. Sources are dequantized to f32
/// and re-packed via the profile-driven canonical path — except where
/// `packed_base_q4` can transplant an identically-schemed tensor whole.
/// True when every value survives an f32 -> f16 -> f32 round trip
/// bit-exactly (the "carry unquantized" dtype choice must be lossless —
/// in-range bf16 always passes because bf16's 7 mantissa bits fit in
/// f16's 10; an f32 source generally does not).
fn f16_lossless(vals: &[f32]) -> bool {
    vals.iter()
        .all(|&v| half::f16::from_f32(v).to_f32().to_bits() == v.to_bits())
}

/// True when every value survives an f32 -> bf16 -> f32 round trip
/// bit-exactly (covers bf16 sources whose values left f16's range).
fn bf16_lossless(vals: &[f32]) -> bool {
    vals.iter()
        .all(|&v| half::bf16::from_f32(v).to_f32().to_bits() == v.to_bits())
}

/// Stable label for a value transform, recorded in provenance so
/// verification tooling can re-derive the expectation independently.
fn vt_label(vt: base_arch::ValueTransform) -> &'static str {
    match vt {
        base_arch::ValueTransform::NegExp => "neg_exp",
        // The divisor is the drafter mappers' fixed FC_SCALE_DIV (256); the
        // header's `fc_scale` records the value.
        base_arch::ValueTransform::DivBy(_) => "div_by_fc_scale",
    }
}

trait TensorProvider {
    fn source_shape(&self, name: &str) -> Result<Vec<u64>>;
    fn to_f32(&self, name: &str) -> Result<Vec<f32>>;

    /// Hand back this tensor already in `base_q4`'s layout, when the
    /// source stores the identical scheme so the bytes can be
    /// transplanted rather than dequantized and requantized.
    ///
    /// Only MLX affine-q4 sources answer this; every other provider
    /// takes the default `None` and goes through the f32 path. See
    /// `base_readers::mlx::MlxDir::packed_base_q4` for why the round
    /// trip is not the identity, and therefore worth avoiding.
    fn packed_base_q4(&self, _name: &str, _group_size: u32) -> Result<Option<base_quant::Packed>> {
        Ok(None)
    }

    /// Whether the *source checkpoint* stores this tensor quantized.
    /// Drives the mirror policy: a tensor the source keeps unquantized
    /// must be carried unquantized, whatever the target scheme would
    /// otherwise do to a 2-D weight (a requantized MoE router — 0.03%
    /// of the parameters — once set a whole correctness run's accuracy
    /// floor). Only MLX sources answer `true`; unquantized sources are
    /// wholly the target scheme's business.
    fn source_is_quantized(&self, _name: &str) -> bool {
        false
    }

    /// The vendor format (`STORE_CONTRACT.md` §1) of the checkpoint
    /// tensor(s) behind this name, and every checkpoint tensor it consumes.
    /// HF sources answer for their fp8 / nvfp4 / mxfp8 tensors; a wrapper
    /// that derives a tensor from one (a split, a re-cut) reports it with
    /// `derived` set; every other provider takes the default `None`.
    fn vendor(&self, _name: &str) -> Option<VendorInfo> {
        None
    }
    /// This tensor in its `.base` vendor layout — the source's codes and
    /// scales, never decoded (`--store original`). None when the name is
    /// not a vendor tensor, or is one the converter derives values from.
    fn stored_payload(&self, _name: &str) -> Result<Option<base_format::vendor::StoredPayload>> {
        Ok(None)
    }
    /// The tensor's own f16/bf16 bytes when the source holds it plainly
    /// (no dequant, stacking or other rewrite): the AWQ alpha search
    /// reads rows straight off the shard's mmap instead of an f32 copy
    /// of the matrix. None → callers fall back to `to_f32`.
    fn raw_rows(&self, _name: &str) -> Option<base_awq::MemberData<'_>> {
        None
    }
}

/// `raw_rows` for a plain (non-MLX-packed) safetensors tensor.
fn hf_raw_rows<'a>(
    hf: &'a base_readers::hf::HfDir,
    name: &str,
) -> Option<base_awq::MemberData<'a>> {
    use base_readers::safetensors::StDtype;
    let info = hf.tensor_info(name)?;
    let bytes = hf.tensor_bytes(name)?;
    match info.dtype {
        StDtype::Bf16 => Some(base_awq::MemberData::Bf16(bytes)),
        StDtype::F16 => Some(base_awq::MemberData::F16(bytes)),
        _ => None,
    }
}

struct HfTensorProvider<'a> {
    hf: &'a base_readers::hf::HfDir,
}
impl<'a> TensorProvider for HfTensorProvider<'a> {
    fn source_shape(&self, name: &str) -> Result<Vec<u64>> {
        // A vendor tensor's logical (decoded) shape: nvfp4 stores two e2m1
        // codes per byte, like the MLX provider reports its unpacked shape.
        self.hf
            .logical_shape(name)
            .ok_or_else(|| anyhow::anyhow!("tensor {name} missing"))
    }
    fn to_f32(&self, name: &str) -> Result<Vec<f32>> {
        self.hf.tensor_to_f32(name)
    }
    fn vendor(&self, name: &str) -> Option<VendorInfo> {
        let v = self.hf.vendor_tensor(name)?;
        Some(VendorInfo {
            format: v.format,
            flavour: v.flavour,
            sources: v.sources(),
            derived: false,
        })
    }
    fn stored_payload(&self, name: &str) -> Result<Option<base_format::vendor::StoredPayload>> {
        self.hf.stored_payload(name)
    }
    fn raw_rows(&self, name: &str) -> Option<base_awq::MemberData<'_>> {
        if self.hf.vendor_tensor(name).is_some() {
            return None;
        }
        hf_raw_rows(self.hf, name)
    }
}

/// What a provider knows about a vendor-quantized source tensor.
#[derive(Debug, Clone)]
struct VendorInfo {
    format: base_readers::hf::VendorFormat,
    flavour: Option<base_readers::hf::Nvfp4Flavour>,
    /// Every checkpoint tensor consumed (codes, scales, sidecars).
    sources: Vec<String>,
    /// The bundle tensor's values are computed from the vendor tensor (a
    /// row / column split, a re-cut), so it cannot be stored `original`.
    derived: bool,
}

impl VendorInfo {
    fn derived(mut self) -> Self {
        self.derived = true;
        self
    }
}

/// The vendor info of a tensor assembled from parts (an expert stack, row
/// shards): the parts' common format and every part's sources, in order.
/// A part that is not a vendor tensor, or of another format, makes the
/// whole tensor `derived` (it is then not one stored format).
fn combine_vendor(parts: impl Iterator<Item = Option<VendorInfo>>) -> Option<VendorInfo> {
    let mut out: Option<VendorInfo> = None;
    let mut mixed = false;
    let mut any_plain = false;
    for p in parts {
        match (p, &mut out) {
            (None, _) => any_plain = true,
            (Some(v), None) => out = Some(v),
            (Some(v), Some(o)) => {
                if (v.format, v.flavour) != (o.format, o.flavour) {
                    mixed = true;
                }
                o.derived |= v.derived;
                o.sources.extend(v.sources);
            }
        }
    }
    let mut out = out?;
    if mixed || any_plain {
        out.derived = true;
    }
    Some(out)
}

struct MlxTensorProvider<'a> {
    mlx: &'a base_readers::mlx::MlxDir,
}
impl<'a> TensorProvider for MlxTensorProvider<'a> {
    fn source_shape(&self, name: &str) -> Result<Vec<u64>> {
        if let Some(s) = self.mlx.unpacked_shape(name) {
            return Ok(s);
        }
        self.mlx
            .hf
            .tensor_info(name)
            .map(|t| t.shape.clone())
            .ok_or_else(|| anyhow::anyhow!("tensor {name} missing"))
    }
    fn to_f32(&self, name: &str) -> Result<Vec<f32>> {
        self.mlx.tensor_to_f32(name)
    }
    fn packed_base_q4(&self, name: &str, group_size: u32) -> Result<Option<base_quant::Packed>> {
        let Some(p) = self.mlx.packed_base_q4(name, group_size)? else {
            return Ok(None);
        };
        if p.out_of_f16_range > 0 {
            // bf16 scales carry a wider exponent than f16. If any left
            // f16's range the transplanted tensor would decode to
            // inf/NaN — worse than requantizing, so refuse this tensor
            // and let the caller fall back.
            eprintln!(
                "  note: {name}: {} bf16 scale/bias value(s) outside f16 range — \
                 requantizing this tensor instead of transplanting",
                p.out_of_f16_range
            );
            return Ok(None);
        }
        Ok(Some(base_quant::Packed {
            packed_weights: p.packed_weights,
            scales: p.scales,
            biases: p.biases,
            group_size: p.group_size,
            scale_dtype: Some(base_format::ScaleDtype::F16),
        }))
    }
    fn source_is_quantized(&self, name: &str) -> bool {
        self.mlx.unpacked_shape(name).is_some()
    }
    fn raw_rows(&self, name: &str) -> Option<base_awq::MemberData<'_>> {
        if self.mlx.unpacked_shape(name).is_some() {
            return None; // MLX-packed: only the dequant path knows its layout
        }
        hf_raw_rows(&self.mlx.hf, name)
    }
}

/// Qwen3.8-Flash-Next ships its per-layer n-gram embedding (~320M rows x 160,
/// bf16) as `split_ngram_parts` row shards
/// (`…ple.ple_embedding.ngram_embedding.shard_{e}.weight`, concatenated on
/// dim 0 in shard order by the modeling code's loader). The runtime wants ONE
/// table it can index by hashed id, so this provider exposes the virtual name
/// `…ngram_embedding.weight` (shape [sum rows, dim]) and `raw_concat` hands
/// back the shards' bf16 bytes concatenated — a byte copy, never an f32 round
/// trip (205 GB at this size). Provenance records a `stack` over the shard
/// pattern. `build` refuses a checkpoint whose shards are not exactly
/// `shard_0..shard_{split_ngram_parts}` or whose rows do not add up to the
/// layer's `ngram_padded_vocab`: the shards are concatenated by position,
/// so a missing or extra shard shifts every later row id onto the wrong
/// data while the written shape still looks plausible. Pass-through for
/// every other name / source.
struct NgramStackingProvider<'a> {
    inner: &'a dyn TensorProvider,
    stacks: std::collections::BTreeMap<String, Vec<String>>,
    rewritten: Vec<String>,
}
impl<'a> NgramStackingProvider<'a> {
    fn build(
        inner: &'a dyn TensorProvider,
        source_names: &[String],
        config: &base_arch::ArchConfig,
    ) -> Result<Self> {
        use std::collections::{BTreeMap, BTreeSet, HashSet};
        const MARK: &str = ".ngram_embedding.shard_";
        let mut groups: BTreeMap<String, Vec<(usize, String)>> = BTreeMap::new();
        let mut consumed: HashSet<String> = HashSet::new();
        for n in source_names {
            let Some(idx) = n.find(MARK) else { continue };
            let rest = &n[idx + MARK.len()..];
            let Some(e_str) = rest.strip_suffix(".weight") else {
                continue;
            };
            if e_str.is_empty() || !e_str.bytes().all(|b| b.is_ascii_digit()) {
                continue;
            }
            let e: usize = e_str.parse().unwrap_or(usize::MAX);
            let vname = format!("{}.ngram_embedding.weight", &n[..idx]);
            groups.entry(vname).or_default().push((e, n.clone()));
            consumed.insert(n.clone());
        }
        let extra = &config.extra_config;
        let u64_at = |key: &str, i: usize| {
            extra
                .get(key)
                .and_then(|v| v.as_array())
                .and_then(|a| a.get(i))
                .and_then(|v| v.as_u64())
        };
        let mut stacks: BTreeMap<String, Vec<String>> = BTreeMap::new();
        for (v, mut es) in groups {
            let parts = extra
                .get("split_ngram_parts")
                .and_then(|p| p.as_u64())
                .ok_or_else(|| {
                    anyhow::anyhow!(
                        "{v}: the checkpoint ships n-gram shards but the config has no split_ngram_parts"
                    )
                })? as usize;
            es.sort_by_key(|(e, _)| *e);
            let have: BTreeSet<usize> = es.iter().map(|(e, _)| *e).collect();
            anyhow::ensure!(
                have.len() == es.len(),
                "{v}: n-gram shard indices repeat: {:?}",
                es.iter().map(|(_, n)| n.as_str()).collect::<Vec<_>>()
            );
            let want: BTreeSet<usize> = (0..parts).collect();
            let missing: Vec<usize> = want.difference(&have).copied().collect();
            let unexpected: Vec<usize> = have.difference(&want).copied().collect();
            anyhow::ensure!(
                missing.is_empty() && unexpected.is_empty(),
                "{v}: n-gram shards must be shard_0..shard_{} (split_ngram_parts {parts}): missing {missing:?}, unexpected {unexpected:?}",
                parts.saturating_sub(1)
            );
            stacks.insert(v, es.into_iter().map(|(_, n)| n).collect());
        }
        // A table may also arrive whole (`…ngram_embedding.weight`, no
        // shards): it passes through untouched and counts as that layer's
        // table, so a layer never has both.
        let whole: Vec<String> = source_names
            .iter()
            .filter(|n| n.ends_with(".ngram_embedding.weight"))
            .cloned()
            .collect();
        for w in &whole {
            anyhow::ensure!(
                !stacks.contains_key(w),
                "{w}: the checkpoint ships this n-gram table both whole and as shards"
            );
        }
        let mut rewritten: Vec<String> = source_names
            .iter()
            .filter(|n| !consumed.contains(*n))
            .cloned()
            .collect();
        rewritten.extend(stacks.keys().cloned());
        let me = NgramStackingProvider {
            inner,
            stacks,
            rewritten,
        };
        // Exactly one table (stacked or whole) per configured PLE layer: a
        // bundle must not advertise PLE without carrying its weights. The
        // rows are the layer's padded hash vocab: one entry of
        // `ngram_padded_vocab` per PLE layer, in `ple_layer_ids` order. The
        // tables pair with those entries by position (ascending layer index):
        // the checkpoint's `layers.N` is not the same numbering as the
        // config's `ple_layer_ids` (Qwen3.8-Flash-Next ships its table under
        // `layers.1` with `ple_layer_ids: [2]`).
        let n_ple = extra
            .get("ple_layer_ids")
            .and_then(|a| a.as_array())
            .map(|a| a.len())
            .unwrap_or(0);
        let tables: Vec<&String> = me.stacks.keys().chain(whole.iter()).collect();
        anyhow::ensure!(
            tables.len() == n_ple,
            "{} n-gram table(s) (`…ple.ple_embedding.ngram_embedding.weight`, sharded or whole) for {n_ple} PLE layer(s) in the config's ple_layer_ids: {tables:?}",
            tables.len()
        );
        let mut by_layer: Vec<(u64, &String)> = Vec::new();
        for v in tables {
            let layer: u64 = v
                .split(".layers.")
                .nth(1)
                .and_then(|rest| rest.split('.').next())
                .and_then(|l| l.parse().ok())
                .ok_or_else(|| anyhow::anyhow!("{v}: no `.layers.N.` in the n-gram table name"))?;
            by_layer.push((layer, v));
        }
        by_layer.sort();
        for (ple_index, (layer, v)) in by_layer.into_iter().enumerate() {
            // A stacked table is 2-D by construction (source_shape checks
            // each shard); a whole one is whatever the checkpoint stored.
            let shape = me.source_shape(v)?;
            anyhow::ensure!(
                shape.len() == 2,
                "{v}: the n-gram table is not 2-D ([rows, dim]): shape {shape:?}"
            );
            let rows = shape[0];
            let padded = u64_at("ngram_padded_vocab", ple_index).ok_or_else(|| {
                anyhow::anyhow!("{v}: the config has no ngram_padded_vocab entry {ple_index}")
            })?;
            let holds = match me.stacks.get(v) {
                Some(parts) => format!("the {} n-gram shards hold", parts.len()),
                None => "the n-gram table holds".to_string(),
            };
            anyhow::ensure!(
                rows == padded,
                "{v}: {holds} {rows} rows, PLE layer {ple_index} (layers.{layer})'s ngram_padded_vocab is {padded}"
            );
        }
        Ok(me)
    }
    fn rewritten_names(&self) -> Vec<String> {
        self.rewritten.clone()
    }
    /// The stacked table's bf16 bytes (shards concatenated in order), or None
    /// when a shard is not a plain bf16 tensor (the f32 path then applies).
    fn raw_concat(&self, name: &str) -> Option<Vec<u8>> {
        let parts = self.stacks.get(name)?;
        let mut total = 0usize;
        for p in parts {
            match self.inner.raw_rows(p)? {
                base_awq::MemberData::Bf16(b) => total += b.len(),
                _ => return None,
            }
        }
        let mut out: Vec<u8> = Vec::with_capacity(total);
        for p in parts {
            match self.inner.raw_rows(p)? {
                base_awq::MemberData::Bf16(b) => out.extend_from_slice(b),
                _ => return None,
            }
        }
        Some(out)
    }
}
impl TensorProvider for NgramStackingProvider<'_> {
    fn source_shape(&self, name: &str) -> Result<Vec<u64>> {
        match self.stacks.get(name) {
            Some(parts) => {
                let mut rows = 0u64;
                let mut cols = 0u64;
                for p in parts {
                    let sh = self.inner.source_shape(p)?;
                    anyhow::ensure!(sh.len() == 2, "ngram shard {p} is not 2-D");
                    if cols == 0 {
                        cols = sh[1];
                    }
                    anyhow::ensure!(sh[1] == cols, "ngram shard {p} width {} != {cols}", sh[1]);
                    rows += sh[0];
                }
                Ok(vec![rows, cols])
            }
            None => self.inner.source_shape(name),
        }
    }
    fn to_f32(&self, name: &str) -> Result<Vec<f32>> {
        match self.stacks.get(name) {
            Some(parts) => {
                let mut out: Vec<f32> = Vec::new();
                for p in parts {
                    out.extend(self.inner.to_f32(p)?);
                }
                Ok(out)
            }
            None => self.inner.to_f32(name),
        }
    }
    fn raw_rows(&self, name: &str) -> Option<base_awq::MemberData<'_>> {
        match self.stacks.get(name) {
            Some(_) => None,
            None => self.inner.raw_rows(name),
        }
    }
    fn packed_base_q4(&self, name: &str, group_size: u32) -> Result<Option<base_quant::Packed>> {
        match self.stacks.get(name) {
            Some(_) => Ok(None),
            None => self.inner.packed_base_q4(name, group_size),
        }
    }
    fn vendor(&self, name: &str) -> Option<VendorInfo> {
        match self.stacks.get(name) {
            // Row shards concatenated into one table: derived.
            Some(parts) => {
                combine_vendor(parts.iter().map(|p| self.inner.vendor(p))).map(VendorInfo::derived)
            }
            None => self.inner.vendor(name),
        }
    }
    fn stored_payload(&self, name: &str) -> Result<Option<base_format::vendor::StoredPayload>> {
        match self.stacks.get(name) {
            Some(_) => Ok(None),
            None => self.inner.stored_payload(name),
        }
    }
    fn source_is_quantized(&self, name: &str) -> bool {
        match self.stacks.get(name) {
            Some(_) => false,
            None => self.inner.source_is_quantized(name),
        }
    }
}

/// Wraps a provider to stack HF-mainline MoE *per-expert* tensors into the
/// fused 3D form the runtime requires. HF Qwen3-MoE (and Mixtral-style) ships
/// experts as `…layers.N.mlp.experts.{e}.{gate,up,down}_proj.weight` — one
/// matrix per expert. The runtime wants a single `layers.N.ffn_{…}_exps.weight`
/// of shape `[n_experts, out, in]`. We expose a *virtual* name with the expert
/// index dropped (`…layers.N.mlp.experts.{gate,up,down}_proj.weight`), which the
/// existing canonicalizer already remaps to `ffn_*_exps`; `to_f32` concatenates
/// the per-expert f32 in expert order so the unchanged 3D-expert quant path
/// handles it exactly like Gemma 4's already-fused experts. Pure pass-through
/// when no per-expert tensors are present (MLX / Gemma-4 sources).
struct StackingProvider<'a> {
    inner: &'a dyn TensorProvider,
    stacks: std::collections::BTreeMap<String, Vec<String>>, // virtual name -> per-expert names (expert order)
    rewritten: Vec<String>,
}
impl<'a> StackingProvider<'a> {
    fn build(inner: &'a dyn TensorProvider, source_names: &[String]) -> Self {
        use std::collections::{BTreeMap, HashSet};
        // `.experts.` rather than `.mlp.experts.`: Nemotron-H NVFP4
        // checkpoints hold per-expert tensors under `…mixer.experts.{e}.…`.
        // `shared_experts.` cannot match (no dot before "experts").
        const MARK: &str = ".experts.";
        let mut groups: BTreeMap<String, Vec<(usize, String)>> = BTreeMap::new();
        let mut consumed: HashSet<String> = HashSet::new();
        for n in source_names {
            let Some(idx) = n.find(MARK) else { continue };
            let before = &n[..idx];
            let rest = &n[idx + MARK.len()..];
            let Some(dot) = rest.find('.') else { continue };
            let (e_str, tail) = rest.split_at(dot);
            if e_str.is_empty() || !e_str.bytes().all(|b| b.is_ascii_digit()) {
                continue; // already-fused (`experts.gate_proj.weight`) — leave to canon
            }
            // `.weight_scale` (the e4m3 block scales) is deliberately NOT
            // stacked: it is consumed byte-verbatim by the nvfp4 weight
            // transplant. The f32 scalar sidecars stack into small arrays.
            if !matches!(
                tail,
                ".gate_proj.weight"
                    | ".up_proj.weight"
                    | ".down_proj.weight"
                    | ".up_proj.weight_scale_2"
                    | ".down_proj.weight_scale_2"
                    | ".up_proj.input_scale"
                    | ".down_proj.input_scale"
            ) {
                continue;
            }
            let e: usize = e_str.parse().unwrap_or(usize::MAX);
            let vname = format!("{before}{MARK}{tail_no_dot}", tail_no_dot = &tail[1..]);
            groups.entry(vname).or_default().push((e, n.clone()));
            consumed.insert(n.clone());
        }
        let mut stacks: BTreeMap<String, Vec<String>> = BTreeMap::new();
        for (v, mut es) in groups {
            es.sort_by_key(|(e, _)| *e);
            stacks.insert(v, es.into_iter().map(|(_, n)| n).collect());
        }
        let mut rewritten: Vec<String> = source_names
            .iter()
            .filter(|n| !consumed.contains(*n))
            .cloned()
            .collect();
        rewritten.extend(stacks.keys().cloned());
        StackingProvider {
            inner,
            stacks,
            rewritten,
        }
    }
    fn rewritten_names(&self) -> Vec<String> {
        self.rewritten.clone()
    }
}
impl TensorProvider for StackingProvider<'_> {
    fn source_shape(&self, name: &str) -> Result<Vec<u64>> {
        match self.stacks.get(name) {
            Some(parts) => {
                let per = self.inner.source_shape(&parts[0])?; // [out, in]
                let mut s = Vec::with_capacity(per.len() + 1);
                s.push(parts.len() as u64);
                s.extend_from_slice(&per);
                Ok(s)
            }
            None => self.inner.source_shape(name),
        }
    }
    fn to_f32(&self, name: &str) -> Result<Vec<f32>> {
        match self.stacks.get(name) {
            Some(parts) => {
                let mut out: Vec<f32> = Vec::new();
                for p in parts {
                    out.extend(self.inner.to_f32(p)?);
                }
                Ok(out)
            }
            None => self.inner.to_f32(name),
        }
    }
    fn raw_rows(&self, name: &str) -> Option<base_awq::MemberData<'_>> {
        match self.stacks.get(name) {
            Some(_) => None, // a stacked virtual tensor has no single byte range
            None => self.inner.raw_rows(name),
        }
    }
    fn packed_base_q4(&self, name: &str, group_size: u32) -> Result<Option<base_quant::Packed>> {
        // A stacked tensor is assembled from several source tensors with
        // independent scales — there are no contiguous bytes to hand
        // over. Only pass through for names we don't stack.
        match self.stacks.get(name) {
            Some(_) => Ok(None),
            None => self.inner.packed_base_q4(name, group_size),
        }
    }
    fn vendor(&self, name: &str) -> Option<VendorInfo> {
        match self.stacks.get(name) {
            Some(parts) => combine_vendor(parts.iter().map(|p| self.inner.vendor(p))),
            None => self.inner.vendor(name),
        }
    }
    fn stored_payload(&self, name: &str) -> Result<Option<base_format::vendor::StoredPayload>> {
        // A stack of per-expert vendor tensors CAN be transplanted: the
        // bundle's stacked layout is region-wise, expert 0 first — every
        // expert's codes, then every expert's scales, then (nvfp4) one pair
        // per source tensor.
        let Some(parts) = self.stacks.get(name) else {
            return self.inner.stored_payload(name);
        };
        let mut payloads = Vec::with_capacity(parts.len());
        for p in parts {
            let Some(payload) = self.inner.stored_payload(p)? else {
                return Ok(None); // a mixed stack: not one stored format
            };
            payloads.push(payload);
        }
        let rows = self.inner.source_shape(&parts[0])?;
        let rows = rows[..rows.len().saturating_sub(1)].iter().product::<u64>() as usize;
        base_format::vendor::StoredPayload::stack(payloads, rows)
            .map(Some)
            .map_err(|e| anyhow::anyhow!("{name}: {e}"))
    }
    fn source_is_quantized(&self, name: &str) -> bool {
        match self.stacks.get(name) {
            // Report the constituents' storage so the mirror policy sees
            // through the virtual name (all experts share one scheme).
            Some(parts) => parts
                .first()
                .is_some_and(|p| self.inner.source_is_quantized(p)),
            None => self.inner.source_is_quantized(name),
        }
    }
}

/// Inverse of [`StackingProvider`]: some HF checkpoints ship *fused* attention
/// and MLP projections that the canonical llama path expects to be separate.
/// Phi-3 stores `…self_attn.qkv_proj.weight` (output rows laid out as
/// `[q: n_heads·head_dim | k: n_kv·head_dim | v: n_kv·head_dim]`) and
/// `…mlp.gate_up_proj.weight` (`[gate: ffn | up: ffn]`, gate first). We expose
/// *virtual* separate names (`q_proj`/`k_proj`/`v_proj`, `gate_proj`/`up_proj`)
/// — which the canonicalizer already maps — and slice the fused matrix by
/// output rows in `to_f32`. Pure pass-through for sources that already ship
/// these separate (Llama, Qwen, Gemma, Mistral): no fused names → no splits.
#[derive(Clone)]
struct SplitSpec {
    src: String,
    row_off: u64,
    row_cnt: u64,
}
struct SplittingProvider<'a> {
    inner: &'a dyn TensorProvider,
    splits: std::collections::BTreeMap<String, SplitSpec>, // virtual name -> slice of fused src
    rewritten: Vec<String>,
}
impl<'a> SplittingProvider<'a> {
    fn build(
        inner: &'a dyn TensorProvider,
        source_names: &[String],
        config: &base_arch::ArchConfig,
    ) -> Result<Self> {
        use std::collections::{BTreeMap, HashSet};
        let mut splits: BTreeMap<String, SplitSpec> = BTreeMap::new();
        let mut consumed: HashSet<String> = HashSet::new();

        let hd = config.head_dim as u64;
        let nq = config.num_attention_heads as u64;
        let nkv = config.num_kv_heads as u64;
        let ffn = config.intermediate_size as u64;

        for n in source_names {
            if let Some(before) = n.strip_suffix(".self_attn.qkv_proj.weight") {
                if hd == 0 || nq == 0 || nkv == 0 {
                    bail!(
                        "fused {n}: head_dim/num_attention_heads/num_kv_heads must be set in \
                         config to split qkv_proj (got hd={hd}, nq={nq}, nkv={nkv})"
                    );
                }
                let (q, k, v) = (nq * hd, nkv * hd, nkv * hd);
                let shape = inner.source_shape(n)?; // [out, in]
                let rows = shape.first().copied().unwrap_or(0);
                if rows != q + k + v {
                    bail!(
                        "fused qkv_proj {n} has {rows} output rows but config implies \
                         n_heads·hd + 2·n_kv·hd = {} (nq={nq}, nkv={nkv}, hd={hd})",
                        q + k + v
                    );
                }
                splits.insert(
                    format!("{before}.self_attn.q_proj.weight"),
                    SplitSpec {
                        src: n.clone(),
                        row_off: 0,
                        row_cnt: q,
                    },
                );
                splits.insert(
                    format!("{before}.self_attn.k_proj.weight"),
                    SplitSpec {
                        src: n.clone(),
                        row_off: q,
                        row_cnt: k,
                    },
                );
                splits.insert(
                    format!("{before}.self_attn.v_proj.weight"),
                    SplitSpec {
                        src: n.clone(),
                        row_off: q + k,
                        row_cnt: v,
                    },
                );
                consumed.insert(n.clone());
            } else if let Some(before) = n.strip_suffix(".mlp.gate_up_proj.weight") {
                if ffn == 0 {
                    bail!(
                        "fused {n}: intermediate_size must be set in config to split gate_up_proj"
                    );
                }
                let shape = inner.source_shape(n)?;
                let rows = shape.first().copied().unwrap_or(0);
                if rows != 2 * ffn {
                    bail!(
                        "fused gate_up_proj {n} has {rows} output rows but config implies \
                         2·intermediate_size = {}",
                        2 * ffn
                    );
                }
                splits.insert(
                    format!("{before}.mlp.gate_proj.weight"),
                    SplitSpec {
                        src: n.clone(),
                        row_off: 0,
                        row_cnt: ffn,
                    },
                );
                splits.insert(
                    format!("{before}.mlp.up_proj.weight"),
                    SplitSpec {
                        src: n.clone(),
                        row_off: ffn,
                        row_cnt: ffn,
                    },
                );
                consumed.insert(n.clone());
            } else if n == base_arch::inkling2::HF_UNEMBED {
                // Inkling 2 Mini: the unembedding is padded to `vocab_size`
                // rows; the head keeps the first `unpadded_vocab_size` (the
                // mapper's config.vocab_size) — a row slice, recorded as such.
                let shape = inner.source_shape(n)?;
                let rows = shape.first().copied().unwrap_or(0);
                let keep = config.vocab_size as u64;
                if config.extra_config.contains_key("ink_embed_rows") && keep > 0 && keep < rows {
                    splits.insert(
                        base_arch::inkling2::HF_UNEMBED_HEAD.to_string(),
                        SplitSpec {
                            src: n.clone(),
                            row_off: 0,
                            row_cnt: keep,
                        },
                    );
                    consumed.insert(n.clone());
                }
            }
        }

        let mut rewritten: Vec<String> = source_names
            .iter()
            .filter(|n| !consumed.contains(*n))
            .cloned()
            .collect();
        rewritten.extend(splits.keys().cloned());
        Ok(SplittingProvider {
            inner,
            splits,
            rewritten,
        })
    }
    fn rewritten_names(&self) -> Vec<String> {
        self.rewritten.clone()
    }
}
impl TensorProvider for SplittingProvider<'_> {
    fn source_shape(&self, name: &str) -> Result<Vec<u64>> {
        match self.splits.get(name) {
            Some(spec) => {
                let full = self.inner.source_shape(&spec.src)?; // [out, in]
                if full.len() != 2 {
                    bail!("fused tensor {} is not 2-D (shape {:?})", spec.src, full);
                }
                Ok(vec![spec.row_cnt, full[1]])
            }
            None => self.inner.source_shape(name),
        }
    }
    fn to_f32(&self, name: &str) -> Result<Vec<f32>> {
        match self.splits.get(name) {
            Some(spec) => {
                let full = self.inner.source_shape(&spec.src)?;
                if full.len() != 2 {
                    bail!("fused tensor {} is not 2-D (shape {:?})", spec.src, full);
                }
                let in_dim = full[1] as usize;
                let data = self.inner.to_f32(&spec.src)?;
                let start = spec.row_off as usize * in_dim;
                let end = (spec.row_off + spec.row_cnt) as usize * in_dim;
                Ok(data[start..end].to_vec())
            }
            None => self.inner.to_f32(name),
        }
    }
    fn raw_rows(&self, name: &str) -> Option<base_awq::MemberData<'_>> {
        use base_awq::MemberData;
        match self.splits.get(name) {
            Some(spec) => {
                // a row slice of the fused source is a contiguous byte range
                let full = self.inner.source_shape(&spec.src).ok()?;
                if full.len() != 2 {
                    return None;
                }
                let in_dim = full[1] as usize;
                let start = spec.row_off as usize * in_dim;
                let end = (spec.row_off + spec.row_cnt) as usize * in_dim;
                Some(match self.inner.raw_rows(&spec.src)? {
                    MemberData::F32(w) => MemberData::F32(&w[start..end]),
                    MemberData::F16(b) => MemberData::F16(&b[2 * start..2 * end]),
                    MemberData::Bf16(b) => MemberData::Bf16(&b[2 * start..2 * end]),
                })
            }
            None => self.inner.raw_rows(name),
        }
    }
    fn packed_base_q4(&self, name: &str, group_size: u32) -> Result<Option<base_quant::Packed>> {
        match self.splits.get(name) {
            Some(_) => Ok(None),
            None => self.inner.packed_base_q4(name, group_size),
        }
    }
    fn vendor(&self, name: &str) -> Option<VendorInfo> {
        match self.splits.get(name) {
            Some(spec) => self.inner.vendor(&spec.src).map(VendorInfo::derived),
            None => self.inner.vendor(name),
        }
    }
    fn stored_payload(&self, name: &str) -> Result<Option<base_format::vendor::StoredPayload>> {
        match self.splits.get(name) {
            Some(_) => Ok(None),
            None => self.inner.stored_payload(name),
        }
    }
    fn source_is_quantized(&self, name: &str) -> bool {
        match self.splits.get(name) {
            Some(spec) => self.inner.source_is_quantized(&spec.src),
            None => self.inner.source_is_quantized(name),
        }
    }
}

/// GLM 5.2 (glm_dsa) HF checkpoints ship the MLA up-projection FUSED as
/// `self_attn.kv_b_proj.weight` `[n_heads·(qk_nope+v_head), kv_lora]`, but
/// the runtime's absorb kernels read the SPLIT per-head forms (k_b with the
/// per-head block transposed). Expose MLX-sanitize-equivalent virtual
/// tensors (mlx-lm `deepseek_v32.sanitize`:
/// `embed_q = kv_b[:, :nope, :].swapaxes(-1,-2)`,
/// `unembed_out = kv_b[:, nope:, :]`) and drop the fused source;
/// `glm_hf_canonical` renames them to `k_b_proj`/`v_b_proj` and the
/// force-f16 rule stores them raw f16 — the same layout an MLX-sourced
/// bundle carries (GLM5.2_DSA.md §3a). Pure pass-through for every other
/// arch and for sources that already ship them split.
struct GlmKvbSplitProvider<'a> {
    inner: &'a dyn TensorProvider,
    /// virtual name -> (fused source name, is_k_b)
    splits: std::collections::BTreeMap<String, (String, bool)>,
    rewritten: Vec<String>,
    n_heads: usize,
    qk_nope: usize,
    v_head: usize,
    kv_lora: usize,
}
impl<'a> GlmKvbSplitProvider<'a> {
    fn build(
        inner: &'a dyn TensorProvider,
        source_names: &[String],
        config: &base_arch::ArchConfig,
        canonical_arch: &str,
    ) -> Self {
        let mut splits = std::collections::BTreeMap::new();
        let mut rewritten = Vec::with_capacity(source_names.len());
        let applies = canonical_arch == "glm_dsa"
            && config.kv_lora_rank > 0
            && config.qk_nope_head_dim > 0
            && config.v_head_dim > 0;
        for n in source_names {
            if applies && n.ends_with(".self_attn.kv_b_proj.weight") {
                let kb = n.replace(".kv_b_proj.", ".embed_q.");
                let vb = n.replace(".kv_b_proj.", ".unembed_out.");
                splits.insert(kb.clone(), (n.clone(), true));
                splits.insert(vb.clone(), (n.clone(), false));
                rewritten.push(kb);
                rewritten.push(vb);
            } else {
                rewritten.push(n.clone());
            }
        }
        GlmKvbSplitProvider {
            inner,
            splits,
            rewritten,
            n_heads: config.num_attention_heads as usize,
            qk_nope: config.qk_nope_head_dim as usize,
            v_head: config.v_head_dim as usize,
            kv_lora: config.kv_lora_rank as usize,
        }
    }
    fn rewritten_names(&self) -> Vec<String> {
        self.rewritten.clone()
    }
}
impl TensorProvider for GlmKvbSplitProvider<'_> {
    fn source_shape(&self, name: &str) -> Result<Vec<u64>> {
        match self.splits.get(name) {
            Some((_, true)) => Ok(vec![
                self.n_heads as u64,
                self.kv_lora as u64,
                self.qk_nope as u64,
            ]),
            Some((_, false)) => Ok(vec![
                self.n_heads as u64,
                self.v_head as u64,
                self.kv_lora as u64,
            ]),
            None => self.inner.source_shape(name),
        }
    }
    fn to_f32(&self, name: &str) -> Result<Vec<f32>> {
        let Some((src, is_kb)) = self.splits.get(name) else {
            return self.inner.to_f32(name);
        };
        let (h, nope, v, lora) = (self.n_heads, self.qk_nope, self.v_head, self.kv_lora);
        let head_dim = nope + v;
        let data = self.inner.to_f32(src)?;
        if data.len() != h * head_dim * lora {
            bail!(
                "kv_b_proj {} has {} elements, expected n_heads({h})*(qk_nope({nope})+v_head({v}))*kv_lora({lora})",
                src,
                data.len()
            );
        }
        // Source is row-major [h*head_dim, lora]; row r of head hh is
        // data[(hh*head_dim + r)*lora ..][..lora].
        if *is_kb {
            // k_b: [h, lora, nope] — per-head transpose of the first `nope` rows.
            let mut out = vec![0f32; h * lora * nope];
            for hh in 0..h {
                let src_base = hh * head_dim * lora;
                let dst_base = hh * lora * nope;
                for r in 0..nope {
                    for l in 0..lora {
                        out[dst_base + l * nope + r] = data[src_base + r * lora + l];
                    }
                }
            }
            Ok(out)
        } else {
            // v_b: [h, v, lora] — the last `v` rows per head, layout kept.
            let mut out = Vec::with_capacity(h * v * lora);
            for hh in 0..h {
                let start = (hh * head_dim + nope) * lora;
                out.extend_from_slice(&data[start..start + v * lora]);
            }
            Ok(out)
        }
    }
    fn packed_base_q4(&self, name: &str, group_size: u32) -> Result<Option<base_quant::Packed>> {
        match self.splits.get(name) {
            Some(_) => Ok(None),
            None => self.inner.packed_base_q4(name, group_size),
        }
    }
    fn vendor(&self, name: &str) -> Option<VendorInfo> {
        match self.splits.get(name) {
            Some((src, _)) => self.inner.vendor(src).map(VendorInfo::derived),
            None => self.inner.vendor(name),
        }
    }
    fn stored_payload(&self, name: &str) -> Result<Option<base_format::vendor::StoredPayload>> {
        match self.splits.get(name) {
            Some(_) => Ok(None),
            None => self.inner.stored_payload(name),
        }
    }
    fn source_is_quantized(&self, name: &str) -> bool {
        match self.splits.get(name) {
            Some((src, _)) => self.inner.source_is_quantized(src),
            None => self.inner.source_is_quantized(name),
        }
    }
}

/// Column-block split of a fused projection into per-input GEMM operands,
/// so the runtime feeds each input through a plain GEMM instead of
/// assembling a concatenated activation:
///
/// * Qwen3.5/3.6/3.8 MTP head: `mtp.fc.weight` ([dim, 2*dim], the
///   projection of `concat(norm(embed(t+1)), norm(h_t))`) →
///   `mtp.fc_embed.weight` + `mtp.fc_hidden.weight` ([dim, dim] each).
/// * Block drafters (DFlash / DSpark sidecars): `fc.weight`
///   ([dim, n_taps * dim], the projection of the concatenated target taps)
///   → `fc.{i}.weight` per tap, [dim, dim] each, in target_layer_ids order.
///
/// Values are copied column-wise from the source (f32 here); each part is
/// then stored like any other tensor of the target scheme — under the
/// lossless carry (`--target bf16`) that is lossless, as for the rest of the
/// speculator / drafter tensors.
struct FcSplitProvider<'a> {
    inner: &'a dyn TensorProvider,
    /// virtual name -> (fused source name, column block index, block count)
    splits: std::collections::BTreeMap<String, (String, usize, usize)>,
    rewritten: Vec<String>,
}
impl<'a> FcSplitProvider<'a> {
    fn build(
        inner: &'a dyn TensorProvider,
        source_names: &[String],
        canonical_arch: &str,
        expected_taps: Option<usize>,
    ) -> Result<Self> {
        let mut splits = std::collections::BTreeMap::new();
        let mut rewritten = Vec::with_capacity(source_names.len());
        let mtp = canonical_arch.starts_with("qwen35");
        let mtp_sidecar = base_arch::dflash::is_mtp_sidecar_arch(canonical_arch);
        let eagle3 = base_arch::dflash::is_eagle3_arch(canonical_arch);
        let drafter = base_arch::dflash::is_block_drafter_arch(canonical_arch) || eagle3;
        for n in source_names {
            // EAGLE-3: q/k/v project from [normed embedding ; normed feature]
            // (2·dim columns) — split into the embedding half and the
            // feature half so the runtime runs two GEMMs over its two inputs.
            // (`layers.0.` is the speculators packaging's name for the midlayer.)
            if eagle3
                && (n.starts_with("midlayer.self_attn.") || n.starts_with("layers.0.self_attn."))
                && n.ends_with("_proj.weight")
                && !n.contains("o_proj")
            {
                let shape = inner.source_shape(n)?;
                if shape.len() != 2 || shape[1] % 2 != 0 {
                    bail!("{n}: expected a [out, 2*dim] EAGLE-3 projection, got {shape:?}");
                }
                let e = n.replace("_proj.weight", "_proj_emb.weight");
                let h = n.replace("_proj.weight", "_proj_hid.weight");
                splits.insert(e.clone(), (n.clone(), 0, 2));
                splits.insert(h.clone(), (n.clone(), 1, 2));
                rewritten.push(e);
                rewritten.push(h);
                continue;
            }
            if mtp && (n == "mtp.fc.weight" || n.ends_with(".mtp.fc.weight")) {
                let e = n.replace("mtp.fc.weight", "mtp.fc_embed.weight");
                let h = n.replace("mtp.fc.weight", "mtp.fc_hidden.weight");
                splits.insert(e.clone(), (n.clone(), 0, 2));
                splits.insert(h.clone(), (n.clone(), 1, 2));
                rewritten.push(e);
                rewritten.push(h);
            } else if mtp_sidecar && n == "pre_projection.weight" {
                // [hidden, 2 * backbone]: the reference concatenates
                // (token embedding, target hidden) on the input axis, so
                // column half 0 is the embedding projection.
                let shape = inner.source_shape(n)?;
                if shape.len() != 2 || shape[1] % 2 != 0 {
                    bail!("{n}: expected a [hidden, 2 * backbone] Gemma 4 MTP pre_projection, got {shape:?}");
                }
                splits.insert("fc_embed.weight".to_string(), (n.clone(), 0, 2));
                splits.insert("fc_hidden.weight".to_string(), (n.clone(), 1, 2));
                rewritten.push("fc_embed.weight".to_string());
                rewritten.push("fc_hidden.weight".to_string());
            } else if drafter && n == "fc.weight" {
                let shape = inner.source_shape(n)?;
                if shape.len() != 2
                    || shape[0] == 0
                    || shape[1] % shape[0] != 0
                    || shape[1] / shape[0] > 8
                {
                    bail!(
                        "{n}: expected a [dim, n_taps * dim] drafter fc (1..8 taps), got {shape:?}"
                    );
                }
                let parts = (shape[1] / shape[0]) as usize;
                // The runtime derives n_taps from the CONFIG and binds only
                // fc.0..fc.{n_taps-1}. A checkpoint whose fc carries more
                // blocks than the config declares taps would convert, load and
                // draft — with the extra trained projections silently dropped,
                // i.e. a different proposal model than the one that was
                // trained. Fewer blocks than taps fails later at bind; catch
                // both here, where the source is still in hand.
                if let Some(taps) = expected_taps {
                    if parts != taps {
                        bail!(
                            "{n}: the checkpoint splits into {parts} tap blocks but the config declares {taps} \
                             taps — convert the drafter against the config it was trained with"
                        );
                    }
                }
                for i in 0..parts {
                    let part = format!("fc.{i}.weight");
                    splits.insert(part.clone(), (n.clone(), i, parts));
                    rewritten.push(part);
                }
            } else {
                rewritten.push(n.clone());
            }
        }
        Ok(FcSplitProvider {
            inner,
            splits,
            rewritten,
        })
    }
    fn rewritten_names(&self) -> Vec<String> {
        self.rewritten.clone()
    }
    fn part_shape(&self, src: &str, parts: usize) -> Result<(usize, usize)> {
        let shape = self.inner.source_shape(src)?;
        if shape.len() != 2 || shape[1] as usize % parts != 0 {
            bail!("{src}: expected a [dim, {parts}*dim] fc, got {shape:?}");
        }
        Ok((shape[0] as usize, shape[1] as usize / parts))
    }
}
impl TensorProvider for FcSplitProvider<'_> {
    fn source_shape(&self, name: &str) -> Result<Vec<u64>> {
        match self.splits.get(name) {
            Some((src, _, parts)) => {
                let (rows, cols) = self.part_shape(src, *parts)?;
                Ok(vec![rows as u64, cols as u64])
            }
            None => self.inner.source_shape(name),
        }
    }
    fn to_f32(&self, name: &str) -> Result<Vec<f32>> {
        let Some((src, which, parts)) = self.splits.get(name) else {
            return self.inner.to_f32(name);
        };
        let (rows, cols) = self.part_shape(src, *parts)?;
        let data = self.inner.to_f32(src)?;
        if data.len() != rows * parts * cols {
            bail!(
                "{src}: {} elements, expected {}",
                data.len(),
                rows * parts * cols
            );
        }
        let mut out = Vec::with_capacity(rows * cols);
        for r in 0..rows {
            let start = r * parts * cols + which * cols;
            out.extend_from_slice(&data[start..start + cols]);
        }
        Ok(out)
    }
    fn packed_base_q4(&self, name: &str, group_size: u32) -> Result<Option<base_quant::Packed>> {
        match self.splits.get(name) {
            Some(_) => Ok(None),
            None => self.inner.packed_base_q4(name, group_size),
        }
    }
    fn vendor(&self, name: &str) -> Option<VendorInfo> {
        match self.splits.get(name) {
            Some((src, _, _)) => self.inner.vendor(src).map(VendorInfo::derived),
            None => self.inner.vendor(name),
        }
    }
    fn stored_payload(&self, name: &str) -> Result<Option<base_format::vendor::StoredPayload>> {
        match self.splits.get(name) {
            Some(_) => Ok(None),
            None => self.inner.stored_payload(name),
        }
    }
    fn source_is_quantized(&self, name: &str) -> bool {
        match self.splits.get(name) {
            Some(_) => false,
            None => self.inner.source_is_quantized(name),
        }
    }
    fn raw_rows(&self, name: &str) -> Option<base_awq::MemberData<'_>> {
        // k_b/v_b are per-head re-cuts of kv_b_proj, not a byte range of it.
        if self.splits.contains_key(name) {
            return None;
        }
        self.inner.raw_rows(name)
    }
}

/// Tensors the runtime reads at f16 rather than through a quant GEMM
/// route, so a quantized source must dequantize them rather than hand
/// them to the quantized transplant: the MoE router (`mlp.router` /
/// HF `mlp.gate`, canonical names the runtime aliases to
/// `ffn_gate_inp`), the Qwen3.5-MoE per-token shared-expert gate
/// (`ffn_shexp_gate`, a [1, dim] row) and the GLM MLA absorb
/// projections. `mlp.gate_proj` (a dense FFN) does not match.
/// Whether the profile rule that covers `name` is a catch-all (`**`,
/// `*.weight`, …) rather than one naming the tensor or its role. Under a
/// catch-all — as under a bare `--target` (no profile) — an `other`-class
/// tensor stays as stored (§4.8: it has no quant cells); a rule that
/// names it still decides.
/// Placement, not class: the tensors streamed on every decode step —
/// an `embedding` table (the lookup) and the logit projection — stay hot
/// in the GPU region; bulk layer weights go warm to the accelerator
/// region. The head keeps its hot placement whatever its class (`linear`,
/// or the embedding itself where the runtime projects through the tied
/// table).
fn hot_placement(canonical: &str, class: base_arch::decl::TensorClass) -> bool {
    class == base_arch::decl::TensorClass::Embedding
        || matches!(canonical, "lm_head.weight" | "output.weight")
}

fn profile_rule_is_catch_all(profile: Option<&base_quant::QuantProfile>, name: &str) -> bool {
    let Some(p) = profile else {
        return true;
    };
    match p
        .rules
        .iter()
        .find(|r| base_quant::profile::pattern_matches(&r.pattern, name))
    {
        Some(r) => {
            let core = r
                .pattern
                .trim_end_matches(".weight")
                .trim_end_matches(".bias");
            core.chars().all(|c| c == '*' || c == '.')
        }
        None => true,
    }
}

#[cfg(test)]
mod class_routing_tests {
    use super::{hot_placement, profile_rule_is_catch_all};
    use base_arch::decl::TensorClass;

    /// `other` stays as stored under a catch-all rule, not under a rule
    /// that names the tensor or its role.
    #[test]
    fn catch_all_rules_are_recognized() {
        let p = |rules: serde_json::Value| {
            let pj = serde_json::json!({"name": "t", "arch": "*", "rules": rules});
            base_quant::QuantProfile::from_json(pj.to_string().as_bytes()).unwrap()
        };
        assert!(profile_rule_is_catch_all(None, "layers.0.mlp.gate.weight"));
        let catch = p(serde_json::json!([{"pattern": "**", "dtype": "base_q4"}]));
        assert!(profile_rule_is_catch_all(
            Some(&catch),
            "layers.0.mlp.gate.weight"
        ));
        let catch_w = p(serde_json::json!([{"pattern": "**.weight", "dtype": "base_q4"}]));
        assert!(profile_rule_is_catch_all(
            Some(&catch_w),
            "layers.0.mlp.gate.weight"
        ));
        let named = p(serde_json::json!([
            {"pattern": "layers.*.mlp.gate.weight", "dtype": "base_q8"},
            {"pattern": "**", "dtype": "base_q4"}
        ]));
        assert!(!profile_rule_is_catch_all(
            Some(&named),
            "layers.0.mlp.gate.weight"
        ));
        assert!(profile_rule_is_catch_all(
            Some(&named),
            "layers.0.mlp.up_proj.weight"
        ));
    }

    /// The lookup table and the head stay hot whatever the head's class.
    #[test]
    fn hot_placement_is_the_embedding_and_the_head() {
        assert!(hot_placement("embed_tokens.weight", TensorClass::Embedding));
        assert!(hot_placement(
            "per_layer_token_embd.weight",
            TensorClass::Embedding
        ));
        assert!(hot_placement("lm_head.weight", TensorClass::Linear));
        assert!(!hot_placement(
            "layers.0.mlp.up_proj.weight",
            TensorClass::Linear
        ));
        assert!(!hot_placement(
            "layers.0.mlp.gate.weight",
            TensorClass::Other
        ));
    }
}

fn f16_consumer(canonical: &str) -> bool {
    canonical.ends_with(".mlp.router.weight")
        || canonical.ends_with(".mlp.gate.weight")
        || canonical.ends_with(".mlp.shared_expert_gate.weight")
        || canonical.ends_with(".k_b_proj.weight")
        || canonical.ends_with(".v_b_proj.weight")
}

/// Whether a tensor the source stores quantized is dequantized and
/// stored as f16 rather than handed to the quantized transplant: an
/// `f16_consumer` from an MLX source, whose affine tensors read back to
/// f32 exactly. A modelopt NVFP4 source is quantized too, but its packed
/// e2m1 codes have no f32 reader (`HfDir::tensor_to_f32` rejects U8), so
/// forcing one of its tensors to f16 failed the whole conversion; its
/// quantized tensors stay on the transplant.
fn dequant_to_f16(source_format: &str, src_quantized: bool, canonical: &str) -> bool {
    src_quantized && source_format == "mlx_safetensors" && f16_consumer(canonical)
}

/// Whether a drafter sidecar's tensor keeps f16: every one of them does
/// without `--quantize-drafter`; with it, the transformer layers (`layers.*`)
/// and, unless `keep_fc_f16`, the `fc.{i}` context taps follow the target
/// scheme. DFlash 2's conv `base_kernel` ([2, K, D]) is read as raw halves,
/// not a projection, so it stays f16 under either rule (its
/// `kernel_projection` quantizes). The norms, the selector codebooks, the
/// Markov / confidence heads and EAGLE-3's lm_head and d2t define the scheme
/// and stay f16. 1-D tensors and biases stay raw anyway (`must_stay_raw`).
fn drafter_tensor_stays_f16(quantize_drafter: bool, keep_fc_f16: bool, canonical: &str) -> bool {
    let follows_target =
        canonical.starts_with("layers.") || (!keep_fc_f16 && canonical.starts_with("fc."));
    !(quantize_drafter && follows_target && !canonical.ends_with(".base_kernel"))
}

#[cfg(test)]
mod drafter_policy_tests {
    use super::drafter_tensor_stays_f16;

    #[test]
    fn without_the_flag_every_sidecar_tensor_stays_f16() {
        for name in [
            "layers.0.self_attn.q_proj.weight",
            "fc.0.weight",
            "hidden_norm.weight",
            "lm_head.weight",
        ] {
            assert!(drafter_tensor_stays_f16(false, false, name), "{name}");
        }
    }

    #[test]
    fn the_flag_quantizes_the_layers_and_the_fc_taps_and_nothing_else() {
        for name in [
            "layers.0.self_attn.q_proj.weight",
            "layers.4.mlp.down_proj.weight",
            "fc.0.weight",
            "fc.7.weight",
        ] {
            assert!(!drafter_tensor_stays_f16(true, false, name), "{name}");
        }
        for name in [
            "hidden_norm.weight",
            "markov_head.weight",
            "confidence_head.weight",
            "lm_head.weight",
            "d2t",
            "layers.0.conv.base_kernel",
        ] {
            assert!(drafter_tensor_stays_f16(true, false, name), "{name}");
        }
    }

    #[test]
    fn keeping_the_fc_taps_f16_leaves_the_layers_quantized() {
        assert!(drafter_tensor_stays_f16(true, true, "fc.0.weight"));
        assert!(!drafter_tensor_stays_f16(
            true,
            true,
            "layers.0.mlp.up_proj.weight"
        ));
    }
}

#[allow(clippy::too_many_arguments)]
fn convert_generic(
    input: &std::path::Path,
    output: &std::path::Path,
    ctx: &QuantContext,
    canonical_arch: &str,
    source_format: &str,
    config: base_arch::ArchConfig,
    provider: &dyn TensorProvider,
    source_names: Vec<String>,
    tokenizer_fields: &std::collections::BTreeMap<String, serde_json::Value>,
    mmproj_config: std::collections::BTreeMap<String, serde_json::Value>,
    norm_shift: &dyn Fn(&str) -> f32,
    rope_permute: &dyn Fn(&str) -> Option<u32>,
    value_transform: &dyn Fn(&str) -> Option<base_arch::ValueTransform>,
    shape_fastest_first: bool,
    mirror_unquantized: bool,
    row_rms_normalize: &dyn Fn(&str) -> Option<f32>,
    // The mapper's §4.8 class of `(canonical, shape, is_speculator)`: the
    // embedding routing, the expert packing and the `other`-stays-stored
    // rule key on it, never on the name.
    class_of: &dyn Fn(&str, &[u64], bool) -> base_arch::decl::TensorClass,
    // The mapper's source-row permutation (`HfMapper::row_permutation`).
    row_permutation: RowPermFn<'_>,
) -> Result<()> {
    use base_format::{
        AlignmentConfig, BaseReader, BaseWriter, ComputeRegion, Header, HeaderFlags, ModelConfig,
        QuantScheme, SourceInfo, TargetBackend, TensorDtype, TensorFlags, TensorPayload,
        TokenizerBlob,
    };
    let target = ctx.target;
    // Transplanting only makes sense when the bundle's scheme *is* the
    // source's scheme. A `--profile` run picks a scheme per tensor, so
    // the packed source bytes may not be what that tensor should end up
    // as — leave those to the f32 path.
    let allow_q4_passthrough =
        ctx.q4_passthrough && ctx.profile.is_none() && target == TargetScheme::BaseQ4;
    // Mirror policy (quantized MLX sources only): the checkpoint's own
    // quantization decisions are the bundle's. Tensors it quantized are
    // transplanted (above); tensors it kept unquantized are carried
    // unquantized below, never requantized. Only meaningful alongside the
    // transplant — a profile / non-matching target already opted out of
    // holding the source's exact weights. Vendor-quantized HF tensors
    // (fp8 / nvfp4 / mxfp8) are not mirrored: `--store` decides each one,
    // and every other tensor follows the target.
    let mirror = mirror_unquantized && allow_q4_passthrough;
    let quant_scheme = match target {
        TargetScheme::BaseQ2 => QuantScheme::BaseQ2,
        TargetScheme::BaseQ3 => QuantScheme::BaseQ3,
        TargetScheme::BaseQ4 => QuantScheme::BaseQ4,
        TargetScheme::BaseQ5 => QuantScheme::BaseQ5,
        TargetScheme::BaseQ6 => QuantScheme::BaseQ6,
        TargetScheme::BaseQ8 => QuantScheme::BaseQ8,
        TargetScheme::Bf16 => QuantScheme::Bf16,
        TargetScheme::Mxfp4 => QuantScheme::Mxfp4,
        TargetScheme::Nvfp4 => QuantScheme::Nvfp4,
    };

    // Stack HF-mainline per-expert MoE tensors into fused 3D experts before
    // mapping/quantizing (no-op for MLX / Gemma-4 sources that are already
    // fused). Shadows `provider` + `source_names` for the rest of the function.
    let stacking = StackingProvider::build(provider, &source_names);
    if !stacking.stacks.is_empty() {
        eprintln!(
            "  moe:     stacked per-expert tensors into {} fused ffn_*_exps",
            stacking.stacks.len()
        );
    }
    let source_names = stacking.rewritten_names();
    let provider: &dyn TensorProvider = &stacking;

    // Qwen3.8-Flash-Next's row-sharded n-gram embedding → one table (see
    // NgramStackingProvider; written shard by shard below).
    let ngram = NgramStackingProvider::build(provider, &source_names, &config)?;
    if !ngram.stacks.is_empty() {
        eprintln!(
            "  ngram:   stacked {} sharded n-gram embedding table(s)",
            ngram.stacks.len()
        );
    }
    let source_names = ngram.rewritten_names();
    let provider: &dyn TensorProvider = &ngram;

    // Split HF fused attention/MLP projections (Phi-3: `qkv_proj`,
    // `gate_up_proj`) into the separate q/k/v + gate/up tensors the llama path
    // expects, slicing by output rows per the config dims. No-op for sources
    // that already ship them separate (Llama, Qwen, Gemma, Mistral). Shadows
    // `provider` + `source_names` again for the rest of the function.
    let splitting = SplittingProvider::build(provider, &source_names, &config)?;
    if !splitting.splits.is_empty() {
        eprintln!(
            "  fused:   split {} fused qkv_proj/gate_up_proj into q/k/v + gate/up",
            splitting.splits.len()
        );
    }
    let source_names = splitting.rewritten_names();
    let provider: &dyn TensorProvider = &splitting;

    // GLM 5.2: derive the split MLA up-projections (k_b/v_b in absorb
    // layout) from the fused kv_b_proj the HF bf16 checkpoint ships.
    let kvb = GlmKvbSplitProvider::build(provider, &source_names, &config, canonical_arch);
    if !kvb.splits.is_empty() {
        eprintln!(
            "  mla:     split {} fused kv_b_proj into k_b/v_b (absorb layout, f16)",
            kvb.splits.len() / 2
        );
    }
    let source_names = kvb.rewritten_names();
    let provider: &dyn TensorProvider = &kvb;

    // Fused input projections split by input column so the runtime feeds
    // each input through a plain GEMM: the Qwen3.5 MTP head's fc (two
    // halves), a block drafter's fc (one block per target tap).
    // How many tap blocks the config says the drafter has: EAGLE-3 is always
    // three, a block drafter names them in `target_layer_ids`.
    let expected_taps: Option<usize> = if base_arch::dflash::is_eagle3_arch(canonical_arch) {
        Some(3)
    } else if base_arch::dflash::is_block_drafter_arch(canonical_arch) {
        config
            .extra_config
            .get("target_layer_ids")
            .and_then(|v| v.as_array())
            .map(|a| a.len())
    } else {
        None
    };
    let fcs = FcSplitProvider::build(provider, &source_names, canonical_arch, expected_taps)?;
    if !fcs.splits.is_empty() {
        if base_arch::dflash::is_block_drafter_arch(canonical_arch)
            || base_arch::dflash::is_eagle3_arch(canonical_arch)
            || base_arch::dflash::is_mtp_sidecar_arch(canonical_arch)
        {
            eprintln!(
                "  drafter: split fused projections into {} column blocks",
                fcs.splits.len()
            );
        } else {
            eprintln!("  mtp:     split mtp.fc.weight into fc_embed / fc_hidden");
        }
    }
    let source_names = fcs.rewritten_names();
    let provider: &dyn TensorProvider = &fcs;

    // Map source names → canonical. Use the same llama-style map that
    // GGUF uses for blk.N.* tensors, plus a HF-style pass-through for
    // `model.layers.N.*` already-canonical names. Multimodal towers
    // get tagged for the mmproj sub-bundle so the runtime can choose
    // whether to materialize them.
    let mut mapped: Vec<(String, String)> = Vec::new();
    let mut mmproj_mapped: Vec<(String, String)> = Vec::new();
    let mut speculator_mapped: Vec<(String, String)> = Vec::new();
    let mut dropped_names: Vec<String> = Vec::new();
    // A Gemma 4-backbone block drafter's decoder layers take the Gemma 4
    // tensor names (four norms, layer_scalar, no v_proj on K=V layers);
    // its fc / hidden_norm / heads keep the block-drafter names.
    let gemma4_drafter = base_arch::dflash::is_block_drafter_arch(canonical_arch)
        && config
            .extra_config
            .get("drafter_backbone")
            .and_then(|v| v.as_str())
            == Some("gemma4");
    for n in &source_names {
        let canon = if gemma4_drafter && n.starts_with("layers.") {
            to_canonical_name(&format!("model.{n}"), "gemma4")
        } else {
            to_canonical_name(n, canonical_arch)
        };
        match canon {
            Some(Canonical::Main(c)) => mapped.push((n.clone(), c)),
            Some(Canonical::Mmproj(c)) => mmproj_mapped.push((n.clone(), c)),
            Some(Canonical::Speculator(c)) => speculator_mapped.push((n.clone(), c)),
            None => dropped_names.push(n.clone()),
        }
    }
    // A llama-labelled block drafter is accepted by its config only because
    // RedHat's Qwen-shaped heads carry that label; the runtime needs q/k
    // norms on every layer, so check the tensors before writing a sidecar
    // that could never load.
    if base_arch::dflash::is_block_drafter_arch(canonical_arch) {
        base_arch::dflash::check_block_drafter_qk_norms(
            &config,
            mapped.iter().map(|(_, c)| c.as_str()),
        )?;
    }
    let plan = plan_tied_lm_head(
        &mapped,
        config.tie_word_embeddings,
        canonical_arch,
        ctx.synth_tied_head,
    );
    report_tied_head_plan(&plan, ctx, canonical_arch, TiedHeadCopy::Quantized);
    if let TiedHeadPlan::Synthesize { src } = plan {
        mapped.push((src, "lm_head.weight".to_string()));
    }
    // --speculator-lm-head: the MTP head's own lm_head, from the same
    // source rows as the target's (the runtime's speculator view resolves
    // `mtp.lm_head.weight` before falling through to the shared head).
    if ctx.speculator_lm_head && !speculator_mapped.is_empty() {
        if let Some((src, _)) = mapped.iter().find(|(_, c)| c == "lm_head.weight") {
            eprintln!(
                "  mtp:     own lm_head for the speculator head (mtp.lm_head.weight from {src})"
            );
            speculator_mapped.push((src.clone(), "mtp.lm_head.weight".to_string()));
        } else {
            eprintln!("  mtp:     --speculator-lm-head: no lm_head source found, head keeps the shared one");
        }
    }
    if ctx.overlay.is_some() {
        // An overlay holds main-list tensors only: no mmproj tower, no
        // speculator sub-bundle (both come from the base bundle at merge).
        mmproj_mapped.clear();
        speculator_mapped.clear();
    }
    eprintln!(
        "  mapped:  {} tensors kept, {} mmproj, {} speculator, {} dropped",
        mapped.len(),
        mmproj_mapped.len(),
        speculator_mapped.len(),
        dropped_names.len()
    );
    if ctx.mtp_draft_ranking.is_some() && speculator_mapped.is_empty() {
        bail!("--mtp-draft-ranking: this checkpoint has no MTP speculator head to draft with");
    }

    let mut tok_fields = tokenizer_fields.clone();
    if !tok_fields.contains_key("tokenizer_type") {
        tok_fields.insert("tokenizer_type".into(), serde_json::json!("hf"));
    }

    // Per-layer FFN width: derive from each layer's down_proj inner dim.
    // HF text_config exposes only a single `intermediate_size`, but Gemma 4
    // E2B has heterogeneous FFN (6144 for own-KV layers, 12288 for shared-KV
    // late layers). Without this, the runtime falls back to the uniform
    // `intermediate_size` and dispatches FFN GEMMs at the wrong dimension
    // for the late layers — model output is garbage. Auto-derive from the
    // actual MLX/HF tensor shapes the source ships.
    let mut config = config;
    // DeepSpec's DSpark trains with the target's embedding and head COPIED
    // in and frozen: a sidecar whose embed_tokens and lm_head are the same
    // bytes carries two copies of a tied target's embedding (Gemma 4 12B:
    // 2 x 2 GB f16, the head streamed on every block step). Drop both and
    // draft through the target's own (quantized, already resident) table —
    // the tensors resolve through the sidecar's fallback to the target.
    if base_arch::dflash::is_block_drafter_arch(canonical_arch)
        && config
            .extra_config
            .get("speculator_kind")
            .and_then(|v| v.as_str())
            == Some("dspark")
        && !config.extra_config.contains_key("drafter_head")
    {
        let src_of = |c: &str| mapped.iter().find(|(_, m)| m == c).map(|(s, _)| s.clone());
        if let (Some(e), Some(h)) = (src_of("embed_tokens.weight"), src_of("lm_head.weight")) {
            if provider.source_shape(&e)? == provider.source_shape(&h)?
                && provider.to_f32(&e)? == provider.to_f32(&h)?
            {
                mapped.retain(|(_, c)| c != "embed_tokens.weight" && c != "lm_head.weight");
                config
                    .extra_config
                    .insert("drafter_head".into(), serde_json::json!("target"));
                config.tie_word_embeddings = true;
                eprintln!(
                    "  drafter: embed_tokens == lm_head (the target's frozen tied embedding) — \
                     both dropped, drafting through the target's table"
                );
            }
        }
    }
    if config.per_layer_ffn.is_empty() && config.num_hidden_layers > 0 {
        let mut per_layer_ffn = vec![0u32; config.num_hidden_layers as usize];
        let mut found_any = false;
        for (src_name, canonical) in &mapped {
            // canonical = "layers.{N}.mlp.down_proj.weight"
            let Some(rest) = canonical.strip_prefix("layers.") else {
                continue;
            };
            let Some((idx_str, tail)) = rest.split_once('.') else {
                continue;
            };
            if tail != "mlp.down_proj.weight" {
                continue;
            }
            let Ok(layer) = idx_str.parse::<usize>() else {
                continue;
            };
            if layer >= per_layer_ffn.len() {
                continue;
            }
            // down_proj shape (HF unpacked): [hidden_size, ffn_size]
            if let Ok(shape) = provider.source_shape(src_name) {
                if shape.len() == 2 {
                    per_layer_ffn[layer] = shape[1] as u32;
                    found_any = true;
                }
            }
        }
        if found_any {
            // Backfill any zero entries with the uniform intermediate_size
            // so the runtime has a value for every layer.
            let fallback = config.intermediate_size;
            for v in per_layer_ffn.iter_mut() {
                if *v == 0 {
                    *v = fallback;
                }
            }
            // Only emit per_layer_ffn when FFN width actually varies
            // layer-to-layer (Gemma 4 E2B: 6144 for own-KV, 12288 for
            // shared-KV). When every layer has the same width the
            // metadata is redundant and may push the runtime onto a
            // per-layer dispatch path that homogeneous archs (Gemma 3,
            // Llama, Qwen) don't expect.
            let uniform = per_layer_ffn.iter().all(|&w| w == per_layer_ffn[0]);
            if !uniform {
                config.per_layer_ffn = per_layer_ffn;
            }
        }
    }

    let mut header = Header {
        schema: 1,
        arch: canonical_arch.to_string(),
        quant_scheme,
        min_hw: "apple_m1".to_string(),
        created: header_created(ctx.created),
        base_rt_version: env!("CARGO_PKG_VERSION").to_string(),
        source: SourceInfo {
            format: source_format.to_string(),
            sha256: "".to_string(), // streaming hash over a directory is a follow-up
            filename: input
                .file_name()
                .and_then(|n| n.to_str())
                .unwrap_or("unknown")
                .to_string(),
        },
        tokenizer: TokenizerBlob { fields: tok_fields },
        config: ModelConfig {
            fields: config.to_config_map(),
        },
        metadata: Default::default(),
        target_backend: TargetBackend::Metal,
        quant_profile: ctx.profile_name().unwrap_or("").to_string(),
        // Accel tensors align to the 16 KiB Apple page (default is 64 B):
        // the runtime's BaseWeightStore can then always split its chunked
        // no-copy mmap at a tensor start. Mixed-dtype bundles with 64 B
        // alignment can run a whole max_buffer_size window without a
        // page-aligned start (seen on the GLM 5.2 q4/q5/q6 production
        // bundle), forcing overlap-mapped splits or per-tensor copies.
        // Padding cost: < tensor_count × 16 KiB — noise on any real model.
        alignment: AlignmentConfig {
            accel_align_log2: 14,
            ..Default::default()
        },
        flags: HeaderFlags::QUANTIZED,
        layers: layer_descriptors_from_config(&config),
        tensors: vec![],
        mmproj: None,
        speculator: None,
        calibration: None,
        provenance: None,
        activations: ctx.activations.clone(),
        sig: None,
    };

    if config.tie_word_embeddings {
        header.flags |= HeaderFlags::TIED_EMBEDDINGS;
    }
    // (HAS_SPECULATOR is raised by the writer when the speculator section
    // is installed.)
    let has_moe = source_names
        .iter()
        .any(|n| n.contains("experts") || n.contains("_exps") || n.contains("_shexp"));
    let has_ssm = source_names.iter().any(|n| n.contains(".ssm.") || n.contains("ssm_"))
        // HF Nemotron-H names carry no ".ssm." — detect on the canonical side.
        || mapped.iter().any(|(_, c)| c.contains(".ssm."));
    let has_attn = source_names
        .iter()
        .any(|n| n.contains("self_attn") || n.contains("attn_q"));
    if has_moe {
        header.flags |= HeaderFlags::HAS_MOE;
    }
    if has_ssm {
        header.flags |= HeaderFlags::HAS_SSM;
        if has_attn {
            header.flags |= HeaderFlags::HAS_HYBRID;
        }
    }

    // AWQ fold plan (empty without --awq-profile). Must be built before
    // any tensor is packed: a group's scale is shared by all its members
    // and its inverse lands on a different tensor (norm / up_proj).
    if ctx.awq_profile.is_some() && mirror {
        bail!("--awq-profile is not supported with a source-quantized (mirror) input: transplanted tensors cannot be re-scaled");
    }
    let fold = build_awq_fold_plan(ctx, &mapped, provider, &config, canonical_arch)?;
    // The fold plan is the only place AWQ is applied now (no per-tensor
    // rotation in the packer): count the folded groups so the post-convert
    // "AWQ matched zero tensors" diagnostic reflects what actually happened.
    ctx.awq_applied
        .fetch_add(fold.alpha.len(), std::sync::atomic::Ordering::Relaxed);
    // `basert overlay`: the tensors this conversion emits — the spec's plus
    // what the fold modified (carried through the catch-all so the bundle
    // stays exact); everything else is skipped before its bytes are read.
    let overlay_keep = match &ctx.overlay {
        Some(plan) => Some(overlay::overlay_keep_set(plan, &mapped, &fold)?),
        None => None,
    };
    if let Some((keep, fold_modified)) = &overlay_keep {
        eprintln!(
            "  overlay: {} tensors ({} from the spec, {} carried for the fold)",
            keep.len(),
            keep.len() - fold_modified.len(),
            fold_modified.len()
        );
    }

    // 64 MiB header reserve in direct-write mode: ~2k tensor entries at
    // ~400 B JSON each is well under 8 MiB even for GLM 5.2's 79-layer MoE;
    // the padding cost is invisible against a 400+ GB bundle.
    let mut writer = if ctx.direct_write {
        BaseWriter::create_direct(output, header, 64 * 1024 * 1024)
            .context("create writer (direct)")?
    } else {
        BaseWriter::create(output, header).context("create writer")?
    };

    let pb = indicatif::ProgressBar::new(mapped.len() as u64);
    pb.set_style(
        indicatif::ProgressStyle::with_template("  quantizing [{bar:28}] {pos}/{len} {msg}")
            .expect("valid progress template")
            .progress_chars("=>-"),
    );
    let mut n_passthrough = 0usize;
    let mut n_carried = 0usize;
    let mut prov_tensors: std::collections::BTreeMap<String, base_format::TensorProvenance> =
        Default::default();
    // Speculator tensors ride the same per-tensor pipeline (norm shift,
    // stacked experts, provenance) after every LM tensor, but stay f16 and
    // land in the speculator sub-bundle: the head's acceptance rate is what
    // the whole scheme buys, and a quantized MTP head measured near-zero
    // acceptance on MoE targets.
    let spec_names: std::collections::HashSet<String> =
        speculator_mapped.iter().map(|(_, c)| c.clone()).collect();
    if !speculator_mapped.is_empty() {
        writer.set_speculator_arch(format!("{canonical_arch}-mtp"));
        let mut n_spec_layers = 0u64;
        for (_, c) in &speculator_mapped {
            if let Some(r) = c.strip_prefix("mtp.layers.") {
                if let Some((i, _)) = r.split_once('.') {
                    if let Ok(i) = i.parse::<u64>() {
                        n_spec_layers = n_spec_layers.max(i + 1);
                    }
                }
            }
        }
        let spec_moe = speculator_mapped
            .iter()
            .any(|(_, c)| c.contains("_exps") || c.contains(".experts."));
        let mut spec_cfg = std::collections::BTreeMap::new();
        spec_cfg.insert("kind".to_string(), serde_json::json!("mtp"));
        spec_cfg.insert("num_layers".to_string(), serde_json::json!(n_spec_layers));
        spec_cfg.insert("moe".to_string(), serde_json::json!(spec_moe));
        spec_cfg.insert("shared_embeddings".to_string(), serde_json::json!(true));
        // `--speculator-lm-head` gave the head its own `mtp.lm_head.weight`:
        // say so, or a reader of this field falls back to the target's head.
        let private_lm_head = speculator_mapped
            .iter()
            .any(|(_, c)| c == "mtp.lm_head.weight");
        spec_cfg.insert(
            "shared_lm_head".to_string(),
            serde_json::json!(!private_lm_head),
        );
        spec_cfg.insert(
            "fc_inputs".to_string(),
            serde_json::json!(["embedding", "hidden"]),
        );
        if let (Some(_), Some(k)) = (&ctx.mtp_draft_ranking, ctx.mtp_draft_vocab) {
            spec_cfg.insert("draft_vocab_size".to_string(), serde_json::json!(k));
        }
        writer.set_speculator_config(spec_cfg);
        pb.set_length((mapped.len() + speculator_mapped.len()) as u64);
    }
    let mapped: Vec<(String, String)> = mapped
        .iter()
        .cloned()
        .chain(speculator_mapped.iter().cloned())
        .collect();
    // Drafter sidecars stay f16 (acceptance rate is what the scheme buys; the
    // block step is small next to the target's verify) except for what
    // --quantize-drafter names: see drafter_tensor_stays_f16.
    let is_drafter_arch = base_arch::dflash::is_block_drafter_arch(canonical_arch)
        || base_arch::dflash::is_eagle3_arch(canonical_arch)
        || base_arch::dflash::is_mtp_sidecar_arch(canonical_arch);
    for (src_name, canonical) in &mapped {
        // The Gemma 4 MTP sidecar scores with its own 262k-row table at the
        // head's width (`output.weight`, read on every chained draft: 134 MB
        // f16 on the E4B head, 537 MB on the 26B-A4B's): under
        // --quantize-drafter it follows --target too, as the embedded heads'
        // `mtp.lm_head.weight` does; its fc_embed / fc_hidden / post_fc and
        // norms stay f16 (drafter_tensor_stays_f16 quantizes `layers.*` only,
        // and `fc.*` taps, which the head has none of).
        let mtp_sidecar_head =
            base_arch::dflash::is_mtp_sidecar_arch(canonical_arch) && canonical == "output.weight";
        if let Some((keep, _)) = &overlay_keep {
            if !keep.contains(canonical) {
                pb.inc(1);
                continue; // never reads the bytes
            }
        }
        // --quantize-drafter: the drafter's transformer layers follow
        // --target; everything else in the sidecar (fc taps, norms, heads,
        // d2t) stays f16.
        // DFlash 2's conv `base_kernel` ([2, K, D]) is read as raw halves,
        // not a projection — it stays f16 (its kernel_projection quantizes).
        // The lossless carry (`--target bf16`, no profile, not mirroring a
        // quantized source) carries a speculator / drafter like every other
        // tensor: bf16 passthrough, f16 where exact, f32 where neither holds
        // the values (the carry-everything policy autoadd_verify gates). The
        // format a drafter RUNS at is a quant decision (a pin), not the
        // carry's; the runtime narrows bf16 / f32 to f16 at load as it does
        // for the target's own weights.
        let carry_lossless_all =
            matches!(target, TargetScheme::Bf16) && ctx.profile.is_none() && !mirror;
        let drafter_f16 = is_drafter_arch
            && !carry_lossless_all
            && !(ctx.quantize_drafter && mtp_sidecar_head)
            && drafter_tensor_stays_f16(ctx.quantize_drafter, ctx.keep_drafter_fc_f16, canonical);
        let is_spec = spec_names.contains(canonical);
        // --quantize-drafter also quantizes an in-bundle speculator's transformer
        // layer (`mtp.layers.*`): a Qwen3.8-27B MTP head is ~700 MB f16 and
        // streams on every chained draft; its fc / norms stay f16. The head's
        // own lm_head (--speculator-lm-head) is quantized too — the whole
        // point of the copy is a cheaper head stream than the target's.
        let spec_quantized = ctx.quantize_drafter
            && is_spec
            && (canonical.starts_with("mtp.layers.") || canonical == "mtp.lm_head.weight");
        pb.set_message(canonical.clone());
        let src_shape = provider.source_shape(src_name)?;
        let src_logical = src_shape.clone();
        // The reduction dim is the source's last (HF C-order [out, in]);
        // read it before any reordering of the reported shape.
        let in_features = src_shape.last().copied().map(|d| d as usize);
        let mut shape = if shape_fastest_first {
            src_shape.iter().rev().copied().collect::<Vec<u64>>()
        } else {
            src_shape
        };
        // Scalar sidecars (NVFP4 `weight_scale_2` / `input_scale`) are
        // rank-0 in safetensors; the bundle stores them as [1].
        if shape.is_empty() {
            shape = vec![1];
        }
        // Nemotron HF conv1d weights arrive as [channels, 1, taps]; the
        // canonical bundle shape is [1, taps, channels] (identical flat
        // data — taps contiguous per channel — so this is metadata only,
        // matching what MLX-sourced bundles record).
        if canonical.ends_with(".ssm.conv1d.weight") && shape.len() == 3 && shape[1] == 1 {
            shape = vec![1, shape[0], shape[2]];
        }
        let shape = shape;
        let ndims = shape.len();

        // Overlay gptq / k-quant / dense-values entry: producer codes packed
        // verbatim, GGUF super-blocks or given halves copied verbatim; the
        // f32 path below (and its dtype policy) is not consulted.
        if let Some(e) = ctx
            .overlay
            .as_ref()
            .and_then(|p| p.entry(canonical))
            .filter(|e| e.is_prepacked())
        {
            let is_embedding = hot_placement(canonical, class_of(canonical, &shape, is_spec));
            let (entry, data) = ctx.overlay.as_ref().unwrap().prepacked_payload(
                e,
                canonical,
                shape.clone(),
                is_embedding,
            )?;
            let (tag, transform) = if e.kquant.is_some() {
                ("kquant  ", "kquant_blocks")
            } else if e.values.is_some() {
                ("values  ", "values")
            } else {
                ("gptq    ", "gptq_codes")
            };
            eprintln!(
                "  {tag}  {canonical}  {:?} gs={}{}",
                entry.dtype,
                entry
                    .group_size
                    .map(|g| g.to_string())
                    .unwrap_or_else(|| "-".into()),
                entry
                    .source_ggml_type
                    .map(|c| format!(" ggml_type={c}"))
                    .unwrap_or_default()
            );
            writer.add_tensor(TensorPayload { entry, data });
            prov_tensors.insert(
                canonical.clone(),
                base_format::TensorProvenance {
                    src: vec![src_name.clone()],
                    transform: Some(transform.to_string()),
                    ..Default::default()
                },
            );
            pb.inc(1);
            continue;
        }

        // Stacked n-gram table (Qwen3.8-Flash-Next; class `embedding`):
        // written shard by shard, never as one f32 image (51B values).
        // Carried at bf16: bf16 shards' bytes concatenated, bit-exact; f16 /
        // f32 shards under `--target bf16` take the lossless carry a whole
        // table gets (`pack_carry_shards`: f16, bf16 or f32, one for all
        // shards); under a profile's bf16 rule they are rounded per shard,
        // as a whole table is (`pack_tensor`, the loop below).
        // Otherwise every shard is packed at the table's resolved dtype
        // and the packed regions are concatenated: the canonical quant
        // layouts are row-major per group and a shard holds whole rows, so
        // this is the pack of the whole table. Its 160-wide rows take the
        // `@32` embedding cell (`pack_for_target_rows` halves the group
        // size until it divides the row; a profile rule must say `@32`).
        if let Some(parts) = ngram.stacks.get(src_name) {
            // vendor-quantized shards (an fp8 table): re-cut into one table, so `--store original` cannot
            // transplant them; refused here rather than decoded by the table's own path below
            if let Some(v) = provider
                .vendor(src_name)
                .filter(|v| ctx.store.stores_original(v.format))
            {
                return Err(store_refusal(format!(
                    "{canonical} ({} source {}) cannot be stored original: the converter re-cuts its {} row shards into one table",
                    v.format.name(),
                    v.sources[0],
                    parts.len()
                )));
            }
            let in_features = Some(shape[1] as usize);
            let want = match &ctx.profile {
                Some(p) => p.resolve_or_err(canonical)?.dtype,
                None => match target {
                    TargetScheme::Bf16 => TensorDtype::Bf16,
                    TargetScheme::BaseQ2 => TensorDtype::BaseQ2,
                    TargetScheme::BaseQ3 => TensorDtype::BaseQ3,
                    TargetScheme::BaseQ4 => TensorDtype::BaseQ4,
                    TargetScheme::BaseQ5 => TensorDtype::BaseQ5,
                    TargetScheme::BaseQ6 => TensorDtype::BaseQ6,
                    TargetScheme::BaseQ8 => TensorDtype::BaseQ8,
                    other => {
                        bail!("{canonical}: a sharded n-gram table cannot be packed at {other:?}")
                    }
                },
            };
            let bf16_bytes = if want == TensorDtype::Bf16 {
                ngram.raw_concat(src_name)
            } else {
                None
            };
            let (data, dtype, scale_off, bias_off, group_size, scale_dtype) = if let Some(data) =
                bf16_bytes
            {
                anyhow::ensure!(
                    data.len() as u64 == shape.iter().product::<u64>() * 2,
                    "{src_name}: concatenated shard bytes do not match the stacked shape"
                );
                (data, TensorDtype::Bf16, None, None, None, None)
            } else if want == TensorDtype::Bf16 && ctx.profile.is_none() {
                let (data, dt) = pack_carry_shards(parts.iter().map(|p| {
                    provider
                        .to_f32(p)
                        .with_context(|| format!("reading n-gram shard {p}"))
                }))?;
                let elem = match dt {
                    TensorDtype::F32 => 4,
                    _ => 2,
                };
                anyhow::ensure!(
                    data.len() as u64 == shape.iter().product::<u64>() * elem,
                    "{src_name}: carried shard values do not match the stacked shape"
                );
                (data, dt, None, None, None, None)
            } else {
                let mut pw: Vec<u8> = Vec::new();
                let mut sc: Vec<u8> = Vec::new();
                let mut bs: Vec<u8> = Vec::new();
                let mut layout: Option<(TensorDtype, u32, Option<base_format::ScaleDtype>)> = None;
                for p in parts {
                    let f32s = provider
                        .to_f32(p)
                        .with_context(|| format!("reading n-gram shard {p}"))?;
                    let (packed, dt) = if ctx.profile.is_some() {
                        ctx.pack_tensor(canonical, &f32s, in_features)?
                    } else {
                        pack_for_target_rows(&f32s, target, in_features, canonical)?
                    };
                    let this = (dt, packed.group_size, packed.scale_dtype);
                    match &layout {
                        None => layout = Some(this),
                        Some(l) if *l == this => {}
                        Some(l) => bail!(
                            "{canonical}: n-gram shard {p} packed as {this:?}, earlier shards as {l:?}"
                        ),
                    }
                    pw.extend_from_slice(&packed.packed_weights);
                    sc.extend_from_slice(&packed.scales);
                    bs.extend_from_slice(&packed.biases);
                }
                let (dt, gs, sdt) = layout.expect("a stacked table has at least one shard");
                let mut data = pw;
                let scale_off = (!sc.is_empty()).then_some(data.len() as u64);
                data.extend_from_slice(&sc);
                let bias_off = (!bs.is_empty()).then_some(data.len() as u64);
                data.extend_from_slice(&bs);
                (
                    data,
                    dt,
                    scale_off.map(|o| (o, sc.len() as u64)),
                    bias_off.map(|o| (o, bs.len() as u64)),
                    (gs > 0).then_some(gs),
                    sdt,
                )
            };
            let entry = base_format::TensorEntry {
                name: canonical.clone(),
                dtype,
                shape,
                offset: 0,
                length: data.len() as u64,
                scale_offset: scale_off.map(|(o, _)| o),
                scale_length: scale_off.map(|(_, l)| l),
                bias_offset: bias_off.map(|(o, _)| o),
                bias_length: bias_off.map(|(_, l)| l),
                awq_scale_offset: None,
                awq_scale_length: None,
                group_size,
                layout: None,
                residency: Some(base_format::ResidencyHint::Hot),
                compute_region: ComputeRegion::Gpu,
                scale_dtype,
                symmetric: false,
                flags: TensorFlags::empty(),
                checksum_xxh64: None,
                source_ggml_type: None,
                algo: None,
                awq_alpha: None,
                block: None,
            };
            eprintln!(
                "  ngram    {canonical}  {:?} [{}] from {} shards ({:.1} GB)",
                entry.dtype,
                entry
                    .shape
                    .iter()
                    .map(|d| d.to_string())
                    .collect::<Vec<_>>()
                    .join(", "),
                parts.len(),
                data.len() as f64 / 1e9
            );
            writer.add_tensor(TensorPayload { entry, data });
            let pattern = parts[0]
                .rsplit_once(".shard_")
                .map(|(pre, _)| format!("{pre}.shard_{{e}}.weight"))
                .unwrap_or_else(|| parts[0].clone());
            prov_tensors.insert(
                canonical.clone(),
                base_format::TensorProvenance {
                    stack: Some(base_format::StackRef {
                        pattern,
                        count: parts.len() as u32,
                    }),
                    ..Default::default()
                },
            );
            pb.inc(1);
            continue;
        }

        // ── STORE: a vendor-quantized source tensor (fp8 / nvfp4 / mxfp8) ──
        // `--store` decides: `original` transplants the checkpoint's codes
        // and scales into the format's `.base` dtype here; `dense` decodes it
        // exactly (`to_f32`) and it takes the path every f32 source takes.
        let vinfo = provider.vendor(src_name);
        let row_perm = row_permutation(src_name, &src_logical);
        if let Some(v) = vinfo
            .as_ref()
            .filter(|v| ctx.store.stores_original(v.format))
        {
            let fmt = v.format.name();
            let refuse = |why: String| {
                store_refusal(format!(
                    "{canonical} ({fmt} source {}) cannot be stored original: {why}",
                    v.sources[0]
                ))
            };
            if v.derived {
                return Err(refuse(
                    "the converter derives this tensor's values from it (a split, re-cut or mixed stack)"
                        .into(),
                ));
            }
            if shape_fastest_first || ndims < 2 {
                return Err(refuse(format!(
                    "bundle shape {shape:?} is not the source's row-major layout"
                )));
            }
            if value_transform(canonical).is_some() || row_rms_normalize(canonical).is_some() {
                return Err(refuse("the mapper transforms its values".into()));
            }
            if fold.row_scale.contains_key(canonical.as_str())
                || fold.col_scale.contains_key(canonical.as_str())
            {
                return Err(refuse("an AWQ fold rescales it".into()));
            }
            let mut payload = provider
                .stored_payload(src_name)
                .with_context(|| format!("transplanting {src_name}"))?
                .ok_or_else(|| refuse("the provider has no stored payload for it".into()))?;
            let rows = src_logical[src_logical.len() - 2] as usize;
            let mut transform: Option<&str> = None;
            if let Some(n_heads) = rope_permute(canonical) {
                let map = rope_row_map(rows, n_heads);
                payload
                    .permute_rows(&src_logical, &map)
                    .map_err(|e| refuse(format!("rope row permutation: {e}")))?;
            }
            if let Some(rp) = row_perm {
                let map = rp.map(rows).map_err(refuse)?;
                payload
                    .permute_rows(&src_logical, &map)
                    .map_err(|e| refuse(format!("{}: {e}", rp.label())))?;
                transform = Some(rp.label());
            }
            let class = class_of(canonical, &shape, is_spec);
            let is_embedding = hot_placement(canonical, class);
            let mut data = payload.codes;
            let scale_off = data.len() as u64;
            let scale_len = payload.scales.len() as u64;
            data.extend_from_slice(&payload.scales);
            let bias_off = data.len() as u64;
            let bias_len = payload.biases.len() as u64;
            data.extend_from_slice(&payload.biases);
            let entry = base_format::TensorEntry {
                name: canonical.clone(),
                dtype: payload.dtype,
                shape: shape.clone(),
                offset: 0,
                length: data.len() as u64,
                scale_offset: (scale_len > 0).then_some(scale_off),
                scale_length: (scale_len > 0).then_some(scale_len),
                bias_offset: (bias_len > 0).then_some(bias_off),
                bias_length: (bias_len > 0).then_some(bias_len),
                awq_scale_offset: None,
                awq_scale_length: None,
                group_size: payload.group_size,
                layout: None,
                residency: Some(if is_embedding {
                    base_format::ResidencyHint::Hot
                } else {
                    base_format::ResidencyHint::Warm
                }),
                compute_region: if is_embedding {
                    ComputeRegion::Gpu
                } else {
                    ComputeRegion::Accelerator
                },
                scale_dtype: payload.scale_dtype,
                symmetric: false,
                flags: TensorFlags::empty(),
                checksum_xxh64: None,
                source_ggml_type: None,
                algo: None,
                awq_alpha: None,
                block: payload.block,
            };
            if is_spec {
                writer.add_speculator_tensor(TensorPayload { entry, data });
            } else {
                writer.add_tensor(TensorPayload { entry, data });
            }
            n_passthrough += 1;
            let mut rec = base_format::TensorProvenance {
                src: v.sources.clone(),
                transplanted: true,
                transform: transform.map(str::to_string),
                permuted: rope_permute(canonical).is_some(),
                rope_heads: rope_permute(canonical),
                source_format: Some(fmt.to_string()),
                flavour: v.flavour.map(|f| f.name().to_string()),
                store: Some("original".to_string()),
                ..Default::default()
            };
            if let Some(parts) = stacking.stacks.get(src_name) {
                rec.stack = Some(base_format::StackRef {
                    pattern: src_name.replace(".experts.", ".experts.{e}."),
                    count: parts.len() as u32,
                });
            }
            prov_tensors.insert(canonical.clone(), rec);
            pb.inc(1);
            continue;
        }

        let is_ssm_a = canonical == "ssm.a_log"
            || canonical.ends_with(".ssm.a_log")
            || src_name.ends_with(".ssm_a")
            || is_gdn_a_log(canonical);
        let is_ssm_sensitive = is_ssm_a
            || canonical.ends_with(".ssm.dt_bias")
            || canonical.ends_with(".ssm.d")
            // Mamba-2 conv1d and the grouped gated norm. The scan runs
            // its state in f32 and these feed it directly; the GGUF path
            // keeps them f32 for the same reason, and a bundle that
            // quantized them would not be interchangeable with one that
            // did not.
            || canonical.ends_with(".ssm.conv1d.weight")
            || canonical.ends_with(".ssm.conv1d.bias")
            || canonical.ends_with(".ssm.norm.weight")
            || is_gdn_f32(canonical);
        // NVFP4 sidecars: the per-tensor global scale and the calibrated
        // activation scale. Always f32 — they parameterize the dequant
        // itself, and the verify gate compares them value-exactly.
        // (EAGLE-3's `d2t` offset table rides the same f32 path: token ids
        // are exact in f32, not in f16.)
        let is_sidecar = canonical.ends_with(".weight_scale_2")
            || canonical.ends_with(".input_scale")
            || canonical == "d2t";
        // See GGUF path above for rationale on the f16/GPU route. The GDN
        // conv1d (the mapper's `other`) also routes here (f16 on GPU).
        let is_norm_like = !is_sidecar && (shape.len() == 1 || is_gdn_f16(canonical));
        // The mapper's class (§4.8), never the name: an `embedding` is
        // read by the lookup (hot in the GPU region, its rows packed at
        // the cell that divides them), an `expert_stack` / `linear` by the
        // shared GEMMs, and an `other` tensor by a model-specific kernel.
        let class = class_of(canonical, &shape, is_spec);
        let is_embedding = hot_placement(canonical, class);
        // GLM MLA k_b/v_b projections and router weights are raw-f16
        // consumers and must never enter the quantized transplant path.
        // Under the mirror policy the same holds for every tensor the
        // runtime reads at f16 that a quantized source keeps at a scheme
        // the transplant cannot carry: mlx-community stores the Qwen3.6-MoE
        // router and shared-expert gate at 8-bit inside a 4-bit checkpoint,
        // and requantizing them to base-q4 is neither bit-identical nor
        // what `--mlx-passthrough` promises — they dequantize exactly and
        // store as f16 (BAS-960). See `dequant_to_f16` for why MLX only.
        let src_quantized = mirror && provider.source_is_quantized(src_name);
        let force_f16 = (is_spec && !spec_quantized && !carry_lossless_all)
            || drafter_f16
            || (canonical_arch == "glm_dsa"
                && (canonical.ends_with(".k_b_proj.weight")
                    || canonical.ends_with(".v_b_proj.weight")
                    || canonical.ends_with(".mlp.router.weight")))
            || dequant_to_f16(source_format, src_quantized, canonical);
        // Mirror policy: this tensor is unquantized in the (quantized)
        // source checkpoint, so it must stay unquantized in the bundle.
        let src_unquantized = mirror && !provider.source_is_quantized(src_name);

        // Zero-loss path: when the source already stores exactly the
        // target scheme, transplant the packed bytes instead of
        // dequantizing and requantizing. Skipped for tensors that don't
        // reach the quantized branches at all, and for any tensor whose
        // rows get permuted on the way through (the permutation is
        // defined on values, not on packed groups).
        let passthrough = if allow_q4_passthrough
            && !is_ssm_sensitive
            && !is_norm_like
            && !is_sidecar
            && !force_f16
            && rope_permute(canonical).is_none()
            && row_perm.is_none()
        {
            provider
                .packed_base_q4(src_name, base_quant::base_q4::GROUP_SIZE as u32)
                .with_context(|| format!("transplanting {src_name}"))?
        } else {
            None
        };
        // §4.8: an `other` tensor has no quant cells. Under a bare
        // `--target`, or a profile whose only rule for it is a catch-all,
        // it stays as stored (the narrowest lossless dtype, like the mirror
        // carry); a rule that names it or its role still decides. The
        // name-keyed precision pins above (SSM / GDN / sidecar / forced
        // f16) and a transplant keep their precedence.
        let other_as_stored = class == base_arch::decl::TensorClass::Other
            && shape.len() >= 2
            && passthrough.is_none()
            && profile_rule_is_catch_all(ctx.profile.as_ref(), canonical);
        let transplant_dtype = TensorDtype::BaseQ4;
        // `--store dense` of a vendor tensor under the lossless carry
        // (`--target bf16`, no profile): STORE_CONTRACT §2 — f16 when every
        // decoded value is f16-exact, else f32 (no bf16 middle step; the
        // runtime narrows the f32 to f16 at load).
        let dense_vendor_carry =
            vinfo.is_some() && matches!(target, TargetScheme::Bf16) && ctx.profile.is_none();

        // Reading to f32 is the expensive step (and for a 30B model, the
        // memory-hungry one) — skip it entirely when transplanting.
        let mut f32s = if passthrough.is_some() {
            Vec::new()
        } else {
            provider
                .to_f32(src_name)
                .with_context(|| format!("reading {src_name}"))?
        };
        // The mapper's source-row permutation, on the values.
        if let (Some(rp), false) = (row_perm, f32s.is_empty()) {
            let rows = src_logical[src_logical.len().saturating_sub(2)] as usize;
            let map = rp
                .map(rows)
                .map_err(|e| anyhow::anyhow!("{src_name}: {e}"))?;
            f32s = base_format::vendor::permute_rows_f32(&f32s, &src_logical, &map)
                .map_err(|e| anyhow::anyhow!("{src_name}: {}: {e}", rp.label()))?;
        }

        // Transforms main's provenance record cannot re-derive from the
        // canonical name alone (value_transform labels are derived there).
        let mut prov_transform: Option<&str> = None;

        // Per-arch hook: bake the +1 unit-offset into Gemma 3's
        // zero-centered RMSNorm gamma so the runtime can use the plain
        // `rmsnorm(x) * weight` kernel and still produce
        // `rmsnorm(x) * (1 + weight)`. Mirrors `convert_hf_to_gguf.py`'s
        // `Gemma3Model.norm_shift`. Other archs no-op via the trait
        // default (returns 0.0).
        if shape.len() == 1 {
            let s = norm_shift(canonical);
            if s != 0.0 {
                for v in f32s.iter_mut() {
                    *v += s;
                }
            }
        }

        // Per-arch hook: undo a stored reparameterization (Mamba-2 keeps
        // the state-transition matrix as `A_log`; the scan wants
        // `A = -exp(A_log)`). Applied before packing so the bundle holds
        // the value the kernel consumes, matching the GGUF path.
        if let Some(vt) = value_transform(canonical) {
            vt.apply(&mut f32s);
        }

        // Per-arch hook: normalize HF "split-half" rotary q/k row layout to
        // the interleaved layout the runtime rope kernels (and GGUF sources)
        // use. Mirrors `convert_hf_to_gguf.py::LlamaModel.permute`.
        if shape.len() >= 2 {
            if let Some(n_heads) = rope_permute(canonical) {
                let rows = shape[0] as usize;
                let cols = f32s.len() / rows;
                f32s = rope_permute_rows(&f32s, rows, cols, n_heads);
            }
        }

        // Per-arch hook: fold a weightless post-lookup RMSNorm into the
        // embedding matrix (Muse Glimmer). Exact because an embedding
        // lookup returns one whole row and the norm mixes nothing across
        // rows, so normalizing every row up front is the same computation
        // moved to convert time. Runs on the f32 values BEFORE quantization
        // so the quantizer sees the final magnitudes.
        if shape.len() == 2 {
            if let Some(eps) = row_rms_normalize(canonical) {
                let rows = shape[0] as usize;
                let cols = f32s.len() / rows.max(1);
                for row in f32s.chunks_mut(cols) {
                    let mean_sq =
                        row.iter().map(|v| (*v as f64) * (*v as f64)).sum::<f64>() / cols as f64;
                    let inv = 1.0 / (mean_sq + eps as f64).sqrt();
                    for v in row.iter_mut() {
                        *v = (*v as f64 * inv) as f32;
                    }
                }
                prov_transform = Some("row_rms_norm");
            }
        }

        // ── AWQ fold (exact in FP; see FoldPlan) ─────────────────────
        if shape.len() == 1 {
            if let Some(inv) = fold.gamma_scale.get(canonical.as_str()) {
                base_awq::scale_vec_in_place(&mut f32s, inv);
            }
        } else if shape.len() == 2 {
            let k = shape[1] as usize;
            if let Some(r) = fold.row_scale.get(canonical.as_str()) {
                base_awq::scale_rows_in_place(&mut f32s, k, r);
            }
            if let Some(sc) = fold.col_scale.get(canonical.as_str()) {
                base_awq::scale_columns_in_place(&mut f32s, k, sc);
            }
        } else if shape.len() == 3 {
            // fused MoE experts [E, N, K], flat [E·N, K]: rows carry one
            // factor per (expert, row); columns either one shared `[K]`
            // vector (`moe`) or one per expert `[E·K]` (`moe_down`)
            apply_expert_fold(&mut f32s, &shape, &fold, canonical)?;
        }

        let f32s_for = || -> &[f32] { &f32s };
        let transplanted = passthrough.is_some();

        let (mut entry, data) = if is_ssm_sensitive || is_sidecar {
            let mut flags = TensorFlags::empty();
            if is_ssm_a {
                flags |= TensorFlags::SSM_A_MATRIX;
            }
            let mut entry = base_format::TensorEntry {
                name: canonical.clone(),
                dtype: TensorDtype::F32,
                shape,
                offset: 0,
                length: 0,
                scale_offset: None,
                scale_length: None,
                bias_offset: None,
                bias_length: None,
                awq_scale_offset: None,
                awq_scale_length: None,
                group_size: None,
                layout: None,
                residency: Some(base_format::ResidencyHint::Hot),
                compute_region: ComputeRegion::Cpu,
                scale_dtype: None,
                symmetric: false,
                flags,
                checksum_xxh64: None,
                source_ggml_type: None,
                algo: None,
                awq_alpha: None,
                block: None,
            };
            let data: Vec<u8> = f32s_for().iter().flat_map(|f| f.to_le_bytes()).collect();
            entry.length = data.len() as u64;
            (entry, data)
        } else if is_norm_like || force_f16 {
            // 1-D norms (and biases caught by the same shape check) are
            // emitted at f16. A profile's catch-all `**.weight` rule
            // typically targets a quant bit-width; quantizing a
            // per-channel norm-gain wrecks the model. Override the
            // profile here so a profile that omits explicit norm
            // patterns still produces a working bundle. GLM k_b/v_b and
            // router tensors also route here via force_f16.
            //
            // f16 must represent the source's values losslessly under the
            // mirror policy (an f32 source like Nemotron's
            // `e_score_correction_bias`) and under the HF lossless carry
            // (`--target bf16`, no profile, non-mirror: a +1-shifted bf16
            // norm gain carries more mantissa than f16 holds). Such tensors
            // widen to f32 instead of being silently rounded; they are tiny.
            let carry_lossless =
                matches!(target, TargetScheme::Bf16) && ctx.profile.is_none() && !mirror;
            let (bytes, dtype) =
                if !force_f16 && (src_unquantized || carry_lossless) && !f16_lossless(f32s_for()) {
                    (
                        f32s_for()
                            .iter()
                            .flat_map(|f| f.to_le_bytes())
                            .collect::<Vec<u8>>(),
                        TensorDtype::F32,
                    )
                } else {
                    (
                        f32s_for()
                            .iter()
                            .flat_map(|&f| half::f16::from_f32(f).to_le_bytes())
                            .collect::<Vec<u8>>(),
                        TensorDtype::F16,
                    )
                };
            let entry = base_format::TensorEntry {
                name: canonical.clone(),
                dtype,
                shape,
                offset: 0,
                length: bytes.len() as u64,
                scale_offset: None,
                scale_length: None,
                bias_offset: None,
                bias_length: None,
                awq_scale_offset: None,
                awq_scale_length: None,
                group_size: None,
                layout: None,
                residency: Some(base_format::ResidencyHint::Hot),
                compute_region: ComputeRegion::Gpu,
                scale_dtype: None,
                symmetric: false,
                flags: TensorFlags::empty(),
                checksum_xxh64: None,
                source_ggml_type: None,
                algo: None,
                awq_alpha: None,
                block: None,
            };
            (entry, bytes)
        } else if src_unquantized || other_as_stored {
            // Mirror policy, the 2-D case: the checkpoint keeps this
            // tensor unquantized (Nemotron's bf16 MoE router is the
            // canonical example), so requantizing it would make the
            // bundle differ from the reference weights — carry it at the
            // narrowest dtype that represents every value losslessly.
            // The runtime serves f16/bf16/f32 2-D weights natively
            // (f16 zero-copy; bf16/f32 converted to f16 at load).
            // An `other` tensor under a target / catch-all rule takes the
            // same path: it has no quant cell to pack at.
            n_carried += 1;
            let (bytes, dtype) = if f16_lossless(f32s_for()) {
                (
                    f32s_for()
                        .iter()
                        .flat_map(|&f| half::f16::from_f32(f).to_le_bytes())
                        .collect::<Vec<u8>>(),
                    TensorDtype::F16,
                )
            } else if bf16_lossless(f32s_for()) {
                (
                    f32s_for()
                        .iter()
                        .flat_map(|&f| half::bf16::from_f32(f).to_le_bytes())
                        .collect::<Vec<u8>>(),
                    TensorDtype::Bf16,
                )
            } else {
                (
                    f32s_for()
                        .iter()
                        .flat_map(|f| f.to_le_bytes())
                        .collect::<Vec<u8>>(),
                    TensorDtype::F32,
                )
            };
            let entry = base_format::TensorEntry {
                name: canonical.clone(),
                dtype,
                shape,
                offset: 0,
                length: bytes.len() as u64,
                scale_offset: None,
                scale_length: None,
                bias_offset: None,
                bias_length: None,
                awq_scale_offset: None,
                awq_scale_length: None,
                group_size: None,
                layout: None,
                residency: Some(if is_embedding {
                    base_format::ResidencyHint::Hot
                } else {
                    base_format::ResidencyHint::Warm
                }),
                compute_region: if is_embedding {
                    ComputeRegion::Gpu
                } else {
                    ComputeRegion::Accelerator
                },
                scale_dtype: None,
                symmetric: false,
                flags: TensorFlags::empty(),
                checksum_xxh64: None,
                source_ggml_type: None,
                algo: None,
                awq_alpha: None,
                block: None,
            };
            (entry, bytes)
        } else if is_embedding {
            // See GGUF path above for rationale on embed quantization.
            let (packed, dtype) = match passthrough {
                Some(p) => {
                    n_passthrough += 1;
                    (p, transplant_dtype)
                }
                None if ctx.profile.is_some() => {
                    ctx.pack_tensor(canonical, f32s_for(), in_features)?
                }
                None if dense_vendor_carry => pack_carry_f16_or_f32(f32s_for()),
                None => pack_for_target_rows(f32s_for(), target, in_features, canonical)?,
            };
            let mut data = Vec::with_capacity(
                packed.packed_weights.len() + packed.scales.len() + packed.biases.len(),
            );
            data.extend_from_slice(&packed.packed_weights);
            let scale_off = data.len() as u64;
            data.extend_from_slice(&packed.scales);
            let bias_off = data.len() as u64;
            data.extend_from_slice(&packed.biases);
            let mut entry = base_format::TensorEntry {
                name: canonical.clone(),
                dtype,
                shape,
                offset: 0,
                length: 0,
                scale_offset: if !packed.scales.is_empty() {
                    Some(scale_off)
                } else {
                    None
                },
                scale_length: if !packed.scales.is_empty() {
                    Some(packed.scales.len() as u64)
                } else {
                    None
                },
                bias_offset: if !packed.biases.is_empty() {
                    Some(bias_off)
                } else {
                    None
                },
                bias_length: if !packed.biases.is_empty() {
                    Some(packed.biases.len() as u64)
                } else {
                    None
                },
                awq_scale_offset: None,
                awq_scale_length: None,
                group_size: if packed.group_size > 0 {
                    Some(packed.group_size)
                } else {
                    None
                },
                layout: None,
                residency: Some(base_format::ResidencyHint::Hot),
                compute_region: ComputeRegion::Gpu,
                scale_dtype: packed.scale_dtype,
                symmetric: false,
                flags: TensorFlags::empty(),
                checksum_xxh64: None,
                source_ggml_type: None,
                algo: None,
                awq_alpha: None,
                block: None,
            };
            entry.length = data.len() as u64;
            (entry, data)
        } else {
            let (packed, dtype) = match passthrough {
                Some(p) => {
                    n_passthrough += 1;
                    (p, transplant_dtype)
                }
                None if ctx.profile.is_some() => {
                    ctx.pack_tensor(canonical, f32s_for(), in_features)?
                }
                None if dense_vendor_carry => pack_carry_f16_or_f32(f32s_for()),
                None => pack_for_target_rows(f32s_for(), target, in_features, canonical)?,
            };
            let mut data = Vec::with_capacity(
                packed.packed_weights.len() + packed.scales.len() + packed.biases.len(),
            );
            data.extend_from_slice(&packed.packed_weights);
            let scale_off = data.len() as u64;
            data.extend_from_slice(&packed.scales);
            let bias_off = data.len() as u64;
            data.extend_from_slice(&packed.biases);

            let mut entry = base_format::TensorEntry {
                name: canonical.clone(),
                dtype,
                shape,
                offset: 0,
                length: data.len() as u64,
                scale_offset: if !packed.scales.is_empty() {
                    Some(scale_off)
                } else {
                    None
                },
                scale_length: if !packed.scales.is_empty() {
                    Some(packed.scales.len() as u64)
                } else {
                    None
                },
                bias_offset: if !packed.biases.is_empty() {
                    Some(bias_off)
                } else {
                    None
                },
                bias_length: if !packed.biases.is_empty() {
                    Some(packed.biases.len() as u64)
                } else {
                    None
                },
                awq_scale_offset: None,
                awq_scale_length: None,
                group_size: if packed.group_size > 0 {
                    Some(packed.group_size)
                } else {
                    None
                },
                layout: None,
                residency: Some(base_format::ResidencyHint::Warm),
                compute_region: ComputeRegion::Accelerator,
                scale_dtype: packed.scale_dtype,
                symmetric: false,
                flags: TensorFlags::empty(),
                checksum_xxh64: None,
                source_ggml_type: None,
                algo: None,
                awq_alpha: None,
                block: None,
            };
            entry.length = data.len() as u64;
            (entry, data)
        };

        if ctx.profile.is_some()
            && matches!(
                entry.dtype,
                TensorDtype::BaseQ2
                    | TensorDtype::BaseQ3
                    | TensorDtype::BaseQ4
                    | TensorDtype::BaseQ5
                    | TensorDtype::BaseQ6
                    | TensorDtype::BaseQ8
            )
        {
            let a = fold.alpha.get(canonical.as_str()).copied();
            entry.algo = Some(if a.is_some() { "awq" } else { "rtn" }.to_string());
            entry.awq_alpha = a;
        }

        if is_spec {
            writer.add_speculator_tensor(TensorPayload { entry, data });
        } else {
            writer.add_tensor(TensorPayload { entry, data });
        }

        // Record where this tensor came from and what was done to it, so
        // verification tooling can check the bundle against the source
        // checkpoint without a hand-maintained name table.
        let mut rec = base_format::TensorProvenance {
            transplanted,
            carried: src_unquantized || other_as_stored,
            transform: value_transform(canonical)
                .map(|vt| vt_label(vt).to_string())
                .or(prov_transform.map(str::to_string))
                .or(row_perm.map(|rp| rp.label().to_string())),
            permuted: ndims >= 2 && rope_permute(canonical).is_some(),
            rope_heads: if ndims >= 2 {
                rope_permute(canonical)
            } else {
                None
            },
            ..Default::default()
        };
        if ndims == 1 {
            let s = norm_shift(canonical);
            if s != 0.0 {
                rec.norm_shift = Some(s);
            }
        }
        if let Some(spec) = splitting.splits.get(src_name) {
            rec.src = vec![spec.src.clone()];
            rec.rows = Some([spec.row_off, spec.row_cnt]);
        } else if let Some((fc_src, block, parts)) = fcs.splits.get(src_name) {
            // A column block of a fused projection: the checkpoint holds
            // only the fused source (the split name is virtual), so record
            // the real source and which input columns this block took.
            let (_, width) = fcs.part_shape(fc_src, *parts)?;
            rec.src = vec![fc_src.clone()];
            rec.cols = Some([(*block * width) as u64, width as u64]);
        } else if let Some(parts) = stacking.stacks.get(src_name) {
            rec.stack = Some(base_format::StackRef {
                pattern: src_name.replace(".experts.", ".experts.{e}."),
                count: parts.len() as u32,
            });
        } else {
            rec.src = vec![src_name.clone()];
        }
        // A decoded vendor tensor (`--store dense`): its format, and every
        // checkpoint tensor consumed (codes, scales, sidecars).
        if let Some(v) = &vinfo {
            rec.source_format = Some(v.format.name().to_string());
            rec.flavour = v.flavour.map(|f| f.name().to_string());
            rec.store = Some("dense".to_string());
            rec.src = v.sources.clone();
        }
        prov_tensors.insert(canonical.clone(), rec);
        pb.inc(1);
    }
    pb.finish_and_clear();
    // --mtp-draft-ranking: the ranked ids as `mtp.draft_rank` (f32 — ids are
    // exact in f32, the same encoding as an EAGLE-3 d2t table), after every
    // other speculator tensor.
    if let Some(ranked) = &ctx.mtp_draft_ranking {
        let vocab = config.vocab_size as u64;
        if let Some(bad) = ranked.iter().find(|&&id| id as u64 >= vocab) {
            bail!("--mtp-draft-ranking: token {bad} is outside the {vocab}-token vocabulary");
        }
        let data: Vec<u8> = ranked
            .iter()
            .flat_map(|&id| (id as f32).to_le_bytes())
            .collect();
        let entry = base_format::TensorEntry {
            name: "mtp.draft_rank".to_string(),
            dtype: TensorDtype::F32,
            shape: vec![ranked.len() as u64],
            offset: 0,
            length: data.len() as u64,
            scale_offset: None,
            scale_length: None,
            bias_offset: None,
            bias_length: None,
            awq_scale_offset: None,
            awq_scale_length: None,
            group_size: None,
            layout: None,
            residency: Some(base_format::ResidencyHint::Cold),
            compute_region: ComputeRegion::Cpu,
            scale_dtype: None,
            symmetric: false,
            flags: TensorFlags::empty(),
            checksum_xxh64: None,
            source_ggml_type: None,
            algo: None,
            awq_alpha: None,
            block: None,
        };
        writer.add_speculator_tensor(TensorPayload { entry, data });
        eprintln!(
            "  mtp:     drafting ranking of {} ids (mtp.draft_rank){}",
            ranked.len(),
            ctx.mtp_draft_vocab
                .map(|k| format!(", default K {k}"))
                .unwrap_or_default()
        );
    }
    if !fold.is_empty() {
        let sidecar = ctx
            .awq_profile
            .as_ref()
            .expect("fold plan implies a sidecar");
        writer.set_calibration(base_format::CalibrationInfo {
            mode: "awq".to_string(),
            calib_tokens: sidecar.calib_tokens as u32,
            per_layer_alpha: fold
                .alpha
                .iter()
                .map(|(k, v)| (k.clone(), vec![*v]))
                .collect(),
            dataset: ctx
                .profile
                .as_ref()
                .and_then(|p| p.calibration.as_ref())
                .map(|c| c.dataset.clone()),
            source_fingerprint: sidecar.source_fingerprint.clone(),
        });
    }
    if n_passthrough > 0 || n_carried > 0 {
        eprintln!(
            "  quantized {} tensors ({} transplanted from the source's own packed \
             bytes — no requantization; {} carried unquantized per the \
             source's own storage)",
            mapped.len(),
            n_passthrough,
            n_carried
        );
    } else {
        eprintln!("  quantized {} tensors", mapped.len());
    }
    // The source-tensor lists name checkpoint tensors: a virtual fc-split
    // name (mtp.fc_embed.weight, fc.0.weight, ...) maps back to the fused
    // source it came from, once.
    let real_sources = |names: &[(String, String)]| -> Vec<String> {
        let mut out: Vec<String> = Vec::new();
        for (s, _) in names {
            let real = fcs
                .splits
                .get(s)
                .map(|(src, _, _)| src.clone())
                .unwrap_or_else(|| s.clone());
            if !out.contains(&real) {
                out.push(real);
            }
        }
        out
    };
    writer.set_provenance(base_format::Provenance {
        schema: 1,
        mirror,
        dropped: dropped_names,
        mmproj: real_sources(&mmproj_mapped),
        speculator: real_sources(&speculator_mapped),
        tensors: prov_tensors,
        overlay: overlay_keep.as_ref().map(|(_, fold_modified)| {
            serde_json::json!({
                "spec": ctx.overlay.as_ref().unwrap().spec_json(),
                "fold_modified": fold_modified,
            })
        }),
    });

    // Multimodal towers — preserve their HF names verbatim and route
    // them into the mmproj sub-bundle. Tower weights stay on the same
    // f16 → bf16 / target-quant routing as the LM body so a future
    // multimodal runtime can dispatch on the same kernel set. We tag
    // them as `Accelerator` since they're large 2-D weight matrices
    // with the same memory characteristics as the LM weights.
    if !mmproj_mapped.is_empty() {
        writer.set_mmproj_arch(format!("{canonical_arch}_mm"));
        if !mmproj_config.is_empty() {
            writer.set_mmproj_config(mmproj_config);
        }
    }
    for (src_name, canonical) in &mmproj_mapped {
        let shape = provider.source_shape(src_name)?;
        let f32s = provider
            .to_f32(src_name)
            .with_context(|| format!("reading mmproj {src_name}"))?;
        let f32s_for = || -> &[f32] { &f32s };
        let logical_count: usize = shape.iter().map(|d| *d as usize).product();
        // A tower checkpoint sprays many small auxiliary tensors
        // (scalars, per-channel offsets, conv biases, lookup tables)
        // that aren't group-aligned. Route anything that isn't a plain
        // 2-D linear weight through the f16 path so the runtime can
        // read them via `tensor_raw_ptr` without dequant. The runtime
        // expects pos_embed / per_dim_scale / clip-bounds in raw
        // BF16/F16 — quantizing them silently breaks the vision encoder.
        let is_small_or_unaligned = shape.len() != 2
            || logical_count < 64
            || logical_count % 64 != 0
            || canonical.contains("position_embedding")
            || canonical.contains("pos_embed")
            || canonical.contains(".per_dim_scale")
            || canonical.ends_with(".bias")
            || canonical.contains(".relative_k_proj");
        let (entry, data) = if is_small_or_unaligned {
            let bytes: Vec<u8> = f32s_for()
                .iter()
                .flat_map(|&f| half::f16::from_f32(f).to_le_bytes())
                .collect();
            let entry = base_format::TensorEntry {
                name: canonical.clone(),
                dtype: TensorDtype::F16,
                shape,
                offset: 0,
                length: bytes.len() as u64,
                scale_offset: None,
                scale_length: None,
                bias_offset: None,
                bias_length: None,
                awq_scale_offset: None,
                awq_scale_length: None,
                group_size: None,
                layout: None,
                residency: Some(base_format::ResidencyHint::Cold),
                compute_region: ComputeRegion::Gpu,
                scale_dtype: None,
                symmetric: false,
                flags: TensorFlags::empty(),
                checksum_xxh64: None,
                source_ggml_type: None,
                algo: None,
                awq_alpha: None,
                block: None,
            };
            (entry, bytes)
        } else {
            // Pad if needed so pack's group-size invariant holds for
            // tower tensors of arbitrary shapes. Towers are rare and
            // large; group-aligned by construction in our current set,
            // but the runtime won't care if we drop a few mis-aligned
            // ones rather than break the convert.
            //
            // Profile-driven path takes priority — mmproj tensors are
            // matched against the profile rules just like LM tensors,
            // so vision/audio towers get the same canonical-quant
            // treatment (typically the catch-all `**.weight` rule).
            let in_features = shape.last().copied().map(|d| d as usize);
            let pack_n: Result<_> = if ctx.profile.is_some() {
                ctx.pack_tensor(canonical, f32s_for(), in_features)
            } else {
                pack_for_target_rows(f32s_for(), target, in_features, canonical)
            };
            match pack_n {
                Ok((packed, dtype)) => {
                    let mut data = Vec::with_capacity(
                        packed.packed_weights.len() + packed.scales.len() + packed.biases.len(),
                    );
                    data.extend_from_slice(&packed.packed_weights);
                    let scale_off = data.len() as u64;
                    data.extend_from_slice(&packed.scales);
                    let bias_off = data.len() as u64;
                    data.extend_from_slice(&packed.biases);
                    let mut entry = base_format::TensorEntry {
                        name: canonical.clone(),
                        dtype,
                        shape,
                        offset: 0,
                        length: 0,
                        scale_offset: if !packed.scales.is_empty() {
                            Some(scale_off)
                        } else {
                            None
                        },
                        scale_length: if !packed.scales.is_empty() {
                            Some(packed.scales.len() as u64)
                        } else {
                            None
                        },
                        bias_offset: if !packed.biases.is_empty() {
                            Some(bias_off)
                        } else {
                            None
                        },
                        bias_length: if !packed.biases.is_empty() {
                            Some(packed.biases.len() as u64)
                        } else {
                            None
                        },
                        awq_scale_offset: None,
                        awq_scale_length: None,
                        group_size: if packed.group_size > 0 {
                            Some(packed.group_size)
                        } else {
                            None
                        },
                        layout: None,
                        residency: Some(base_format::ResidencyHint::Cold),
                        compute_region: ComputeRegion::Accelerator,
                        scale_dtype: packed.scale_dtype,
                        symmetric: false,
                        flags: TensorFlags::empty(),
                        checksum_xxh64: None,
                        source_ggml_type: None,
                        algo: None,
                        awq_alpha: None,
                        block: None,
                    };
                    entry.length = data.len() as u64;
                    (entry, data)
                }
                Err(_) => {
                    // Fallback: emit as f16 GPU. Tower tensor whose
                    // last dim isn't group-aligned. Decode quality is
                    // not gated on this — runtime support is the
                    // bottleneck.
                    let bytes: Vec<u8> = f32s_for()
                        .iter()
                        .flat_map(|&f| half::f16::from_f32(f).to_le_bytes())
                        .collect();
                    let entry = base_format::TensorEntry {
                        name: canonical.clone(),
                        dtype: TensorDtype::F16,
                        shape,
                        offset: 0,
                        length: bytes.len() as u64,
                        scale_offset: None,
                        scale_length: None,
                        bias_offset: None,
                        bias_length: None,
                        awq_scale_offset: None,
                        awq_scale_length: None,
                        group_size: None,
                        layout: None,
                        residency: Some(base_format::ResidencyHint::Cold),
                        compute_region: ComputeRegion::Gpu,
                        scale_dtype: None,
                        symmetric: false,
                        flags: TensorFlags::empty(),
                        checksum_xxh64: None,
                        source_ggml_type: None,
                        algo: None,
                        awq_alpha: None,
                        block: None,
                    };
                    (entry, bytes)
                }
            }
        };
        writer.add_mmproj_tensor(TensorPayload { entry, data });
    }

    writer.finish().context("writing bundle")?;

    let reader = BaseReader::open(output).context("reopen for verification")?;
    for t in reader.header().tensors.iter() {
        if t.compute_region == ComputeRegion::Gpu
            && !reader.tensor_is_zero_copy_eligible(&t.name)?
        {
            bail!("tensor {:?} failed zero-copy alignment check", t.name);
        }
    }
    eprintln!(
        "  wrote {} tensors ({} MB)",
        reader.header().tensors.len(),
        std::fs::metadata(output)?.len() / (1024 * 1024)
    );
    Ok(())
}

/// Decide whether to materialize a standalone `lm_head.weight` for a
/// tie_word_embeddings model, returning the (source, canonical) pair to append
/// to the tensor work-list.
///
/// A tied checkpoint ships one matrix, used both to look up token embeddings
/// and — transposed — as the output projection. The quant profiles pin
/// `embed_tokens.weight` to f16 because a quantized lookup table costs quality
/// for no speed (a lookup touches one row per token). But under tying that same
/// f16 rule silently sets the precision of the LOGIT PROJECTION, which streams
/// the WHOLE table on every decode step: on Llama-3.2-1B that is 128256x2048 f16
/// = 525 MB/token, measured at 34% of decode GPU time in a rocprofv3 trace even
/// though the kernel itself runs at 189 GB/s (~73% of a Radeon 8060S's peak).
///
/// Emitting a second, quantized copy under `lm_head.weight` lets the profile's
/// existing `lm_head.weight` rule apply to it. The runtimes that consume it
/// (see `runtime_reads_output_weight`) prefer `output.weight` — the runtime
/// name of `lm_head.weight` — whenever it resolves and fall back to the
/// embedding otherwise, so the decode path picks up the quantized copy while
/// the embedding lookup keeps its f16 fidelity. Costs disk: +148 MB at base_q4
/// for a 128k x 2048 vocab.
///
/// Nothing is planned when the model is untied, or when the source already
/// carries an explicit head — some repackaged repos untie and ship
/// `lm_head.weight`, and duplicating it would write the tensor twice.
/// `RuntimeIgnoresHead` covers the archs whose runtime never looks the head up
/// (a synthesized copy there is dead weight), and `OptedOut` is
/// `--no-synth-tied-head`. Pure: the convert-time line is printed by
/// `report_tied_head_plan` at the call site, which knows how the copy will be
/// packed.
fn plan_tied_lm_head(
    mapped: &[(String, String)],
    tied: bool,
    canonical_arch: &str,
    synth_enabled: bool,
) -> TiedHeadPlan {
    if !tied {
        return TiedHeadPlan::Nothing;
    }
    if mapped
        .iter()
        .any(|(_, c)| c == "lm_head.weight" || c == "output.weight")
    {
        return TiedHeadPlan::Nothing;
    }
    if !runtime_reads_output_weight(canonical_arch) {
        return TiedHeadPlan::RuntimeIgnoresHead;
    }
    if !synth_enabled {
        return TiedHeadPlan::OptedOut;
    }
    match mapped.iter().find(|(_, c)| c == "embed_tokens.weight") {
        Some((src, _)) => TiedHeadPlan::Synthesize { src: src.clone() },
        None => TiedHeadPlan::Nothing,
    }
}

/// Outcome of `plan_tied_lm_head`.
#[derive(Debug, Clone, PartialEq, Eq)]
enum TiedHeadPlan {
    /// Append `lm_head.weight` as a second copy of this source tensor.
    Synthesize { src: String },
    /// Tied, but this arch's runtime never resolves `output.weight`.
    RuntimeIgnoresHead,
    /// Tied, but `--no-synth-tied-head` was passed.
    OptedOut,
    /// Untied, the source already ships a head, or it has no embedding.
    Nothing,
}

/// Whether the runtime that will execute `canonical_arch` resolves its logit
/// projection through `output.weight` — the runtime name of `lm_head.weight`
/// (`kBaseTopRules` in src/weight/base_weight_store.cpp). Only those archs
/// can consume a synthesized head; for the others it is bytes on disk the
/// runtime never touches.
///
/// Derived from the per-model prefill encoders, which are the only readers of
/// the logit tensor (prefill.cpp dispatches on descriptor flags and falls
/// through to `encode_prefill_llama`):
///
/// - `llama.cpp` (llama, qwen2/3, qwen MoE, mistral, phi — the fallthrough)
///   and `qwen3_5.cpp` (qwen35, qwen35moe) call
///   `weights.get_tensor("output.weight")` FIRST and only fall back to
///   `token_embedding.weight` when it is absent. Consumers.
/// - `muse_glimmer.cpp` keys on `arch.tie_embeddings`, which
///   `arch_muse_glimmer()` hardcodes false: it reads `output.weight`
///   unconditionally. Consumer (a tied Muse checkpoint would NEED the copy).
/// - `gemma.cpp` and `gemma4.cpp` key on `arch.tie_embeddings`, which
///   `arch_gemma()` / `arch_gemma4()` hardcode TRUE
///   (src/core/arch_descriptor.h): the logit name is always
///   `token_embedding.weight` and `output.weight` is never looked up. A
///   synthesized head is dead weight — ~335 MB at base_q4 for gemma-3-4b's
///   262k-row vocab. Not consumers.
/// - `bert.cpp` has no logit projection; whisper converts on its own path
///   (`convert_whisper`) and never reaches `plan_tied_lm_head`. Not consumers.
fn runtime_reads_output_weight(canonical_arch: &str) -> bool {
    match canonical_arch {
        "llama" | "qwen" | "qwen_moe" | "qwen3_moe" | "qwen35" | "qwen35moe" | "muse_glimmer" => {
            true
        }
        "gemma3" | "gemma4" | "nomic-bert" | "whisper" => false,
        // The runtime's arch_from_config matches these families by
        // substring, so a new "gemma*"/"*bert*" mapper lands on the same
        // encoders as above; anything else falls through to the llama
        // encoder, which reads output.weight.
        other => !other.starts_with("gemma") && !other.contains("bert"),
    }
}

/// GGUF carries no `tie_word_embeddings` key, so `config_from_gguf` leaves it
/// false and the header would claim an untied model (and drop the
/// TIED_EMBEDDINGS flag) for e.g. Llama-3.2, which IS tied. Infer it the way
/// llama.cpp does: a causal LM must have an output projection, so a source
/// with no head tensor is necessarily reusing its embedding as one. Skipped
/// for embedding-only archs (BERT), which legitimately have no head and must
/// not get a synthesized one. A config that already says tied stays tied.
fn infer_gguf_tied_embeddings<'a>(
    mapper: &dyn base_arch::GgufMapper,
    config_tied: bool,
    tensor_names: impl Iterator<Item = &'a str>,
) -> bool {
    if config_tied || mapper.canonical_arch().contains("bert") {
        return config_tied;
    }
    let has_head = tensor_names.into_iter().any(|n| {
        matches!(
            mapper.map_tensor_name(n).as_deref(),
            Some("lm_head.weight") | Some("output.weight")
        )
    });
    !has_head
}

/// How a synthesized head will physically be written, for the convert-time
/// line: dequantized and re-packed by the profile / `--target` like any other
/// tensor, or (GGUF `--kquant-passthrough` on a k-quant embedding) copied
/// verbatim, in which case no profile rule touches it.
enum TiedHeadCopy {
    Quantized,
    Verbatim { ggml_type: &'static str },
}

/// The first profile rule matching `name` — what `QuantProfile::resolve`
/// applies, with the pattern kept so the decision can be shown.
fn profile_rule_for<'a>(
    profile: &'a base_quant::QuantProfile,
    name: &str,
) -> Option<&'a base_quant::RuleEntry> {
    profile
        .rules
        .iter()
        .find(|r| base_quant::profile::pattern_matches(&r.pattern, name))
}

/// One line saying what happened to the tied head and why, so a precision
/// change on reconvert is visible in the log rather than only in the bundle.
fn report_tied_head_plan(
    plan: &TiedHeadPlan,
    ctx: &QuantContext,
    canonical_arch: &str,
    copy: TiedHeadCopy,
) {
    let describe = |name: &str| -> String {
        match &ctx.profile {
            Some(p) => match profile_rule_for(p, name) {
                Some(r) => {
                    let resolved = p.resolve(name).expect("rule matched");
                    // gs is meaningless for the float dtypes (resolves to 1).
                    let gs = if resolved.group_size > 1 {
                        format!(" gs={}", resolved.group_size)
                    } else {
                        String::new()
                    };
                    format!(
                        "profile {:?} rule `{}` -> {:?}{gs}",
                        p.name, r.pattern, resolved.dtype
                    )
                }
                None => format!("profile {:?} has NO rule for {name}", p.name),
            },
            None => format!("--target {:?}", ctx.target),
        }
    };
    match plan {
        TiedHeadPlan::Synthesize { src } => match copy {
            TiedHeadCopy::Quantized => eprintln!(
                "  tied:    materializing lm_head.weight from {src}: {}; \
                 embed_tokens.weight keeps {}. Logits now project at the head's \
                 precision (--no-synth-tied-head keeps them at the embedding's).",
                describe("lm_head.weight"),
                describe("embed_tokens.weight"),
            ),
            TiedHeadCopy::Verbatim { ggml_type } => eprintln!(
                "  tied:    materializing lm_head.weight from {src} as a VERBATIM \
                 {ggml_type} copy (--kquant-passthrough): no profile rule applies, \
                 so logits project at the embedding's own precision."
            ),
        },
        TiedHeadPlan::RuntimeIgnoresHead => eprintln!(
            "  tied:    no lm_head.weight synthesized — the {canonical_arch} runtime \
             projects logits through embed_tokens.weight and never reads output.weight."
        ),
        TiedHeadPlan::OptedOut => eprintln!(
            "  tied:    --no-synth-tied-head: logits project through embed_tokens.weight \
             at its own precision ({}).",
            describe("embed_tokens.weight"),
        ),
        TiedHeadPlan::Nothing => {}
    }
}

/// Routing decision for an HF/MLX tensor name.
#[derive(Debug, Clone)]
enum Canonical {
    /// Goes into the main LM bundle (header.tensors).
    Main(String),
    /// Goes into the mmproj sub-bundle (header.mmproj.tensors). The
    /// inner string is the name as it should appear in the manifest;
    /// for now we keep the HF prefix verbatim so the future runtime can
    /// dispatch on the canonical multimodal layout.
    Mmproj(String),
    /// Goes into the speculator sub-bundle (header.speculator.tensors):
    /// the checkpoint's own MTP head, named `mtp.<canonical>`.
    Speculator(String),
}

/// EAGLE-3 head sidecar tensor → canonical name: `midlayer.*` is the one
/// decoder layer (`layers.0.*` through the llama main-layer rules; the
/// split q/k/v parts and `hidden_norm` pass through under it), `norm` is
/// the head's output norm, `d2t` the draft→target offset table (f32), `t2d`
/// is derivable and dropped; `fc.weight` is split into `fc.{i}.weight`
/// before mapping; an `embed_tokens` copy and the reduced `lm_head` keep
/// their names.
fn eagle3_canonical(name: &str) -> Option<String> {
    if name == "fc.weight" || name == "t2d" {
        return None;
    }
    // SpecForge / AngelSlim call the one layer `midlayer`; RedHat's
    // speculators packaging calls it `layers.0`.
    if let Some(rest) = name
        .strip_prefix("midlayer.")
        .or_else(|| name.strip_prefix("layers.0."))
    {
        return match to_canonical_name(&format!("model.layers.0.{rest}"), "llama")? {
            Canonical::Main(c) => Some(c),
            _ => None,
        };
    }
    Some(match name {
        "norm.weight" => "final_norm.weight".to_string(),
        // norm_before_fc's weight over the concatenated taps [n_taps * H]
        // (RedHat's gpt-oss heads); a distinct name so no per-layer
        // `input_norm` alias can claim it.
        "input_norm.weight" => "fc_input_norm.weight".to_string(),
        other => other.to_string(),
    })
}

/// Gemma 4 MTP head sidecar tensor → runtime name. The decoder layers take
/// the Gemma 4 layer rules (four norms, layer_scalar, q-only attention). The
/// head's own tensors get names that do NOT collide with the target's, since
/// the runtime resolves what the sidecar lacks through the target: its
/// `embed_tokens` is the DRAFT logit projection (`output.weight`, hidden-width
/// rows — the INPUT embedding stays the target's `token_embedding.weight`),
/// `model.norm` is the head's final norm (`output_norm.weight`, the name the
/// encoder's output stage reads; the target's final norm is applied to the
/// tapped hidden in the prologue through the target's store), and
/// `pre_projection` is split by input column into the embedding half and the
/// hidden half (`fc_embed.weight` / `fc_hidden.weight`, as the Qwen MTP fc).
fn gemma4_mtp_canonical(name: &str) -> Option<String> {
    match name {
        "model.embed_tokens.weight" => Some("output.weight".to_string()),
        // The head's final norm takes the encoder's output-stage name: the
        // runtime norms the head's own residual with it before `output.weight`
        // (the TARGET's final norm is applied to the tapped hidden in the
        // prologue, reached through the target's own store).
        "model.norm.weight" => Some("output_norm.weight".to_string()),
        "fc_embed.weight" | "fc_hidden.weight" => Some(name.to_string()),
        "post_projection.weight" => Some("post_fc.weight".to_string()),
        "pre_projection.weight" => None, // split into fc_embed / fc_hidden by FcSplitProvider
        _ => {
            if name.starts_with("model.layers.") {
                match to_canonical_name(name, "gemma4")? {
                    Canonical::Main(c) => Some(c),
                    _ => None,
                }
            } else {
                None
            }
        }
    }
}

/// Block-drafter (DFlash / DSpark) sidecar tensor → canonical name. The
/// decoder layer goes through the qwen3 main-layer rules (so the runtime's
/// per-layer aliases apply as for the target's own layers); `norm.weight`
/// is the drafter's output norm (`final_norm.weight`, like an HF LM's);
/// DSpark's Markov / confidence heads get short canonical names; the fc
/// per-tap halves, hidden_norm, an own embed_tokens / lm_head, and DFlash
/// 2's conv / selector tensors keep their names. The fused `fc.weight` is
/// never written: FcSplitProvider splits it into `fc.{i}.weight` first.
fn block_drafter_canonical(name: &str) -> Option<String> {
    // `t2d` (a reduced-vocabulary head's target→draft mask) is derivable
    // from `d2t`, which keeps its name.
    if name == "fc.weight" || name == "t2d" {
        return None;
    }
    if let Some(rest) = name.strip_prefix("layers.") {
        return match to_canonical_name(&format!("model.layers.{rest}"), "qwen")? {
            Canonical::Main(c) => Some(c),
            _ => None,
        };
    }
    Some(match name {
        "norm.weight" => "final_norm.weight".to_string(),
        "markov_head.markov_w1.weight" => "markov.w1.weight".to_string(),
        "markov_head.markov_w2.weight" => "markov.w2.weight".to_string(),
        "confidence_head.proj.weight" => "confidence.proj.weight".to_string(),
        "confidence_head.proj.bias" => "confidence.proj.bias".to_string(),
        other => other.to_string(),
    })
}

/// Qwen3.5/3.6/3.8 MTP head tensor → speculator name. The head is one
/// decoder layer of the target's geometry (`mtp.layers.0.*`) plus `fc`,
/// the two pre-fc norms and its own output norm. The decoder layer goes
/// through the main-layer rules (HF renames, expert stacking canonical
/// forms) so the runtime's per-layer aliases apply under the `mtp.` prefix
/// unchanged; the head's own tensors keep their HF names under the prefix
/// (`mtp.norm.weight` stays — it is the head's output norm, not the model's
/// final norm).
fn mtp_speculator_name(rest: &str, arch: &str) -> Option<Canonical> {
    let inner = if rest.starts_with("layers.") {
        match to_canonical_name(&format!("model.{rest}"), arch)? {
            Canonical::Main(c) => c,
            _ => return None,
        }
    } else {
        rest.to_string()
    };
    Some(Canonical::Speculator(format!("mtp.{inner}")))
}

/// nomic-bert HF safetensors → canonical `.base` names. Targets the
/// same names the GGUF `NomicBertMapper` emits so the runtime
/// (`src/core/models/bert.cpp`) sees one form regardless of source.
fn nomic_bert_hf_rename(name: &str) -> Option<String> {
    match name {
        "embeddings.word_embeddings.weight" => return Some("embed_tokens.weight".into()),
        "embeddings.token_type_embeddings.weight" => return Some("token_types.weight".into()),
        "emb_ln.weight" => return Some("token_embd_norm.weight".into()),
        "emb_ln.bias" => return Some("token_embd_norm.bias".into()),
        // Pooling / classifier heads from sentence-transformers wrappers
        // — nomic-embed-text uses mean pooling, no learned head.
        "embeddings.position_embeddings.weight" => return None,
        _ => {}
    }
    let rest = name.strip_prefix("encoder.layers.")?;
    let (layer_str, suffix) = rest.split_once('.')?;
    let layer: u32 = layer_str.parse().ok()?;
    let canonical = match suffix {
        "attn.Wqkv.weight" => "self_attn.qkv_proj.weight",
        "attn.out_proj.weight" => "self_attn.o_proj.weight",
        "mlp.fc11.weight" => "mlp.gate_proj.weight",
        "mlp.fc12.weight" => "mlp.up_proj.weight",
        "mlp.fc2.weight" => "mlp.down_proj.weight",
        // Nomic block ordering is post-norm BERT-style: `norm1` wraps
        // attention, `norm2` wraps MLP. The runtime resolves the
        // cross-layer alias so blk.N's `layer_output_norm` is read as
        // layer N+1's input norm; converter just keeps the GGUF names.
        "norm1.weight" => "attn_output_norm.weight",
        "norm1.bias" => "attn_output_norm.bias",
        "norm2.weight" => "layer_output_norm.weight",
        "norm2.bias" => "layer_output_norm.bias",
        _ => return None,
    };
    Some(format!("layers.{layer}.{canonical}"))
}

// ── Qwen3.5 / 3.6 Gated-DeltaNet tensor precision ────────────────────────
// The GDN linear-attention block has params that the default profile's
// catch-all `**.weight` Q4 rule would wreck. These predicates (matched on
// canonical name) pin the precision-critical ones, mirroring how the GGUF
// SSM path protects Mamba's `ssm.*` scalars.

/// GDN log-space state-decay `A_log` (A = -exp(A_log)). Same
/// NaN-after-~100-recurrent-steps sensitivity as the Mamba A-matrix, so it
/// must stay f32 in the CPU region (and carries the SSM_A_MATRIX flag).
fn is_gdn_a_log(canonical: &str) -> bool {
    canonical.ends_with(".linear_attn.A_log")
}

/// GDN recurrence scalars that must stay f32: `A_log` + the `dt` bias that
/// feeds the exp-gating.
fn is_gdn_f32(canonical: &str) -> bool {
    is_gdn_a_log(canonical) || canonical.ends_with(".linear_attn.dt_bias")
}

/// GDN short causal conv (`conv1d.weight`, [3*dim, 1, K]): the mapper's
/// `other` — the recurrence's own kernel reads it, and its 4-wide last dim
/// cannot form a quant group — so it rides the f16-on-GPU route. The per-head
/// gate projections `in_proj_a` / `in_proj_b` ([n_heads, dim]) are NOT here:
/// the mapper declares them `linear` (qwen_decl::GDN_LINEARS — the encoder
/// reads them through `dispatch_gemm`), so a profile / overlay cell for them
/// is honoured like any linear's (§4.8: the class decides, never the name).
/// Until 2026-11-14 this rule kept them f16 whatever the profile said; the
/// first Flash-Next quant build then failed verify on 72 of them.
fn is_gdn_f16(canonical: &str) -> bool {
    canonical.ends_with(".linear_attn.conv1d.weight")
}

/// Map an HF-style or MLX-style tensor name to canonical `.base` name.
/// HF already uses the canonical `model.layers.N.*` convention, so we
/// mostly strip the `model.` prefix. For anything not in HF convention,
/// fall back to the llama-style GGUF mapper.
fn to_canonical_name(name: &str, arch: &str) -> Option<Canonical> {
    // Block-drafter sidecars (DFlash / DSpark): bare HF names (no `model.`
    // wrapper), a qwen3 decoder under `layers.N.*`, and the drafter's own
    // fc / hidden_norm / heads. Everything is a main tensor of the sidecar.
    if base_arch::dflash::is_block_drafter_arch(arch) {
        return block_drafter_canonical(name).map(Canonical::Main);
    }
    if base_arch::dflash::is_eagle3_arch(arch) {
        return eagle3_canonical(name).map(Canonical::Main);
    }
    if base_arch::dflash::is_mtp_sidecar_arch(arch) {
        return gemma4_mtp_canonical(name).map(Canonical::Main);
    }
    // Qwen3.5/3.6/3.8 checkpoints ship a Multi-Token-Prediction head (`mtp.*`
    // — one extra decoder layer + fc / pre-fc norms / output norm, its own
    // experts on the MoE variants). It is the bundle's speculator: routed
    // into the speculator sub-bundle (kept f16, skipped by a runtime that
    // does not speculate) under `mtp.<canonical>`.
    if arch.starts_with("qwen35") || arch == "qwen4_exp" {
        if name == "mtp" {
            return None;
        }
        if let Some(rest) = name.strip_prefix("mtp.") {
            return mtp_speculator_name(rest, arch);
        }
    }
    // Multimodal wrappers (Gemma-4) put the LLM under `language_model.model.*`
    // and the audio/vision towers under siblings. The towers ship in
    // the same .base bundle but live under `header.mmproj.tensors` so
    // a text-only runtime can skip them entirely.
    //
    // Apply the Gemma-4 mmproj canonical rename here so the runtime
    // sees runtime-canonical names (`vision.layers.N.attention.q.weight`,
    // `audio.sscp.layer0.conv.weight`, …) directly. Without this the
    // BaseWeightStore would have to carry a parallel rule table.
    // Tensors that don't match a known rule are passed through verbatim
    // (the runtime will simply not look them up).
    // HF mainline (Gemma 4 26B-A4B) wraps everything under `model.*`, so the
    // tower roots show up as `model.vision_tower.*` / `model.audio_tower.*` /
    // `model.embed_vision.*`. Strip a leading `model.` before the tower-prefix
    // check so HF-mainline towers route to mmproj just like MLX-source towers.
    let mm_name = name.strip_prefix("model.").unwrap_or(name);
    if mm_name.starts_with("audio_tower.")
        || mm_name.starts_with("vision_tower.")
        // Qwen3.5 / 3.6 wrap the vision tower under `model.visual.*`
        // (Qwen-VL naming) rather than Gemma-4's `vision_tower.*`. Route
        // it to the mmproj sub-bundle so a text-only runtime skips it and
        // a future multimodal path can materialize it — the weights stay
        // out of the main LM tensor set instead of being written as
        // unknown pass-through tensors.
        || mm_name.starts_with("visual.")
        || mm_name.starts_with("embed_audio")
        || mm_name.starts_with("embed_vision")
        // gemma4_unified (gemma-4-12B-it) names its encoder-free patch
        // embedder `vision_embedder.*` (pos_embedding, patch_dense,
        // patch_ln1/2, pos_norm) rather than `vision_tower.*`.
        || mm_name.starts_with("vision_embedder")
        || mm_name.starts_with("multi_modal_projector")
        // Muse Glimmer's projector is two siblings of the tower rather than
        // a `multi_modal_projector.*` subtree: `vision_adapter.{fc1,fc2}`
        // (6144→4096→4096, GELU) feeding `vision_projection` (4096→6656).
        || mm_name.starts_with("vision_adapter")
        || mm_name.starts_with("vision_projection")
    {
        let canonical = if arch == "muse_glimmer" {
            base_arch::muse_glimmer::map_mmproj_name(mm_name)
        } else {
            base_arch::gemma::map_gemma4_mmproj_name(mm_name)
        }
        .unwrap_or_else(|| mm_name.to_string());
        return Some(Canonical::Mmproj(canonical));
    }

    // nomic-bert HF safetensors use BERT-flavored names that don't match
    // the LLaMA `model.layers.N.*` convention the rest of this function
    // assumes. Handle them inline; the rename targets are the same
    // canonical names the GGUF nomic-bert mapper emits, so the runtime
    // path is identical regardless of source format.
    // Inkling 2 Mini: the text tower lives under `model.llm.*` with its own
    // naming (wq_du, attn_res.*, controllers.*); its mapper renames it.
    // (`model.visual.*` already went to the mmproj section above.)
    if arch == base_arch::inkling2::CANONICAL_ARCH {
        return base_arch::inkling2::hf_rename(name).map(Canonical::Main);
    }
    if arch == "nomic-bert" {
        return nomic_bert_hf_rename(name).map(Canonical::Main);
    }

    // Nemotron-H names everything `backbone.layers.N.mixer.*` regardless
    // of whether the mixer is a Mamba-2 scan, an attention block or an
    // MoE FFN, so the generic `model.layers.N.*` table below cannot tell
    // them apart. Its own rename splits them back out.
    if arch.starts_with("nemotron_h") && (name.starts_with("backbone.") || name == "lm_head.weight")
    {
        return base_arch::nemotron::nemotron_hf_rename(name).map(Canonical::Main);
    }

    // Strip HF naming prefix. Accept multiple multimodal wrapper
    // orderings:
    //   - `model.language_model.*` (Gemma 4 26B-A4B, mainline HF)
    //   - `language_model.model.*` (older/alternative wrapping)
    //   - `language_model.*`
    //   - `model.*` (text-only models)
    let stripped = name
        .strip_prefix("model.language_model.")
        .or_else(|| name.strip_prefix("language_model.model."))
        .or_else(|| name.strip_prefix("language_model."))
        .or_else(|| name.strip_prefix("model."))
        .unwrap_or(name);

    // MTP can also arrive wrapped (`model.mtp.*`, or `model.language_model.
    // mtp.*` on VL-style checkpoints); the bare-prefix route at the top of
    // this function runs before wrapper stripping and misses those.
    if arch.starts_with("qwen35") || arch == "qwen4_exp" {
        if stripped == "mtp" {
            return None;
        }
        if let Some(rest) = stripped.strip_prefix("mtp.") {
            return mtp_speculator_name(rest, arch);
        }
    }
    // Qwen3.8-Flash-Next: the PLE n-gram embedding's three i64 hash tables
    // (layer multipliers, per-head vocab sizes, per-head offsets) have no
    // .base dtype; the mapper re-derives them from the config exactly as the
    // modeling code does and records them in the header config, so the
    // tensors are dropped (declared in provenance.dropped).
    if arch == "qwen4_exp"
        && (stripped.ends_with(".ple_embedding.layer_multipliers")
            || stripped.ends_with(".ple_embedding.ngram_heads_offsets")
            || stripped.ends_with(".ple_embedding.ngram_heads_vocab_sizes"))
    {
        return None;
    }

    // GLM 5.2 (glm_dsa) MLX/HF checkpoints — dedicated rename table so the
    // bundle carries the same canonical names the GGUF mapper emits
    // (header-equivalent across sources) without routing GLM through the
    // generic MoE renames below (which would emit the ffn_*_exps forms).
    if arch == "glm_dsa" {
        return glm_hf_canonical(stripped).map(Canonical::Main);
    }
    // Bienenelfe 1: its checkpoint names collide with the generic renames
    // (`post_attn_norm` is its post-attention norm, `post_attention_layernorm`
    // its pre-FFN norm), so it gets its own table.
    if arch == base_arch::bienenelfe::CANONICAL_ARCH {
        return base_arch::bienenelfe::hf_canonical(stripped).map(Canonical::Main);
    }

    // HF native names → canonical.
    if stripped != name {
        if stripped == "rotary_emb.inv_freq" {
            return None;
        }
        // The HF model has `model.norm.weight` for the final pre-output
        // norm; the GGUF / runtime canonical name is `final_norm.weight`
        // (Llama mapper renames `output_norm.weight → final_norm.weight`,
        // and the runtime alias `output_norm ↔ final_norm` resolves the
        // runtime side). Without this rename, HF-sourced .base bundles
        // ship `norm.weight` and the runtime gets a null buffer for the
        // final norm, leaving the LM-head GEMV to read uninitialized
        // hidden state.
        if stripped == "norm.weight" {
            return Some(Canonical::Main("final_norm.weight".to_string()));
        }
        // Gemma 4 PLE globals — HF name → canonical name the runtime reads.
        if stripped == "embed_tokens_per_layer.weight" {
            return Some(Canonical::Main("per_layer_token_embd.weight".to_string()));
        }
        if stripped == "per_layer_model_projection.weight" {
            return Some(Canonical::Main("per_layer_model_proj.weight".to_string()));
        }
        if stripped == "per_layer_projection_norm.weight" {
            return Some(Canonical::Main("per_layer_proj_norm.weight".to_string()));
        }
        // MLX collapses per-expert MoE weights into a stacked
        // [n_experts, out, in] tensor. Different MLX checkpoints use
        // different parent paths:
        //   - Qwen3-MoE:   `mlp.switch_mlp.{gate,up,down}_proj.weight`
        //   - Gemma 4 MoE: `experts.switch_glu.{gate,up,down}_proj.weight`
        //                  (NO `mlp.` prefix; sibling `router.proj` instead
        //                   of `mlp.router`.)
        // Canonicalize both into the same `mlp.experts.{...}` shape so
        // the runtime's name-remap table only sees one form.
        let mut canon = stripped.replace(".mlp.switch_mlp.", ".mlp.experts.");
        canon = canon.replace(".experts.switch_glu.", ".mlp.experts.");
        // Gemma 4 MLX router: `router.proj.weight` is the routing
        // matrix; map to `.mlp.router.weight` (= GGUF .base form, which
        // base_weight_store remaps to runtime canonical
        // `ffn_gate_inp.weight`). `router.scale` is the per-layer
        // router input-RMS-norm scalar that gemma4.cpp reads directly
        // by its GGUF-style name `ffn_gate_inp.scale`. HF mainline
        // also has `router.per_expert_scale` (per-expert post-down
        // multiplier) which maps to `ffn_down_exps.scale`.
        canon = canon
            .replace(".router.proj.weight", ".mlp.router.weight")
            .replace(".router.per_expert_scale", ".ffn_down_exps.scale")
            .replace(".router.scale", ".ffn_gate_inp.scale");
        // Two MoE expert source-name conventions to canonicalize:
        //
        //   HF mainline (Gemma 4 26B-A4B):
        //     `.experts.gate_up_proj`  (bare, no `.weight` — 3D fused tensor)
        //     `.experts.down_proj`     (bare, no `.weight`)
        //   MLX / split convention:
        //     `.experts.gate_proj.weight`
        //     `.experts.up_proj.weight`
        //     `.experts.down_proj.weight`
        //
        // Match the longer-suffix `.weight` form first so the bare-suffix
        // rename doesn't double up the `.weight` tail. Pre-fix produced
        // `mlp.ffn_gate_exps.weight.weight` for MLX-style sources. Use
        // `.mlp.experts.X_proj` → `.ffn_X_exps` (drop the now-redundant
        // `.mlp.` prefix) so the runtime's BaseWeightStore alias catches
        // the canonical name without going through the legacy
        // `mlp.experts.X_proj.weight ↔ ffn_X_exps.weight` rule.
        canon = canon
            .replace(
                ".mlp.experts.gate_up_proj.weight",
                ".ffn_gate_up_exps.weight",
            )
            .replace(".mlp.experts.down_proj.weight", ".ffn_down_exps.weight")
            .replace(".mlp.experts.gate_proj.weight", ".ffn_gate_exps.weight")
            .replace(".mlp.experts.up_proj.weight", ".ffn_up_exps.weight")
            .replace(".experts.gate_up_proj.weight", ".ffn_gate_up_exps.weight")
            .replace(".experts.down_proj.weight", ".ffn_down_exps.weight")
            .replace(".experts.gate_proj.weight", ".ffn_gate_exps.weight")
            .replace(".experts.up_proj.weight", ".ffn_up_exps.weight")
            // Bare (no `.weight`) forms with a `.mlp.` parent — Qwen3.5/3.6
            // MoE ships `layers.N.mlp.experts.gate_up_proj` (pre-stacked 3D).
            // The `.mlp.` must be dropped here too, else the canonical comes
            // out `layers.N.mlp.ffn_gate_up_exps.weight` and the runtime's
            // alias table misses it (FATAL missing-tensor at load).
            .replace(".mlp.experts.gate_up_proj", ".ffn_gate_up_exps.weight")
            .replace(".mlp.experts.down_proj", ".ffn_down_exps.weight")
            .replace(".mlp.experts.gate_proj", ".ffn_gate_exps.weight")
            .replace(".mlp.experts.up_proj", ".ffn_up_exps.weight")
            .replace(".experts.gate_up_proj", ".ffn_gate_up_exps.weight")
            .replace(".experts.down_proj", ".ffn_down_exps.weight")
            .replace(".experts.gate_proj", ".ffn_gate_exps.weight")
            .replace(".experts.up_proj", ".ffn_up_exps.weight");
        // Gemma 4 PLE per-layer tensors. HF uses descriptive names; the
        // runtime reads the GGUF-flavored canonical names.
        canon = canon
            .replace(".per_layer_input_gate.", ".per_layer_inp_gate.")
            .replace(".per_layer_projection.", ".per_layer_proj.")
            .replace(".post_per_layer_input_norm.", ".per_layer_post_norm.");
        // Gemma 4 has four distinct per-layer norms (HF naming):
        //   input_layernorm                — pre-attention norm
        //   post_attention_layernorm       — post-attention pre-residual
        //   pre_feedforward_layernorm      — pre-FFN norm (= GGUF ffn_norm)
        //   post_feedforward_layernorm     — post-FFN pre-residual
        // Map all four to the GGUF-style canonicals that the runtime's
        // alias map resolves (`input_norm`, `post_attention_norm`,
        // `post_attn_norm`, `post_ffw_norm`). Without the rename the MLX
        // .base ships `input_layernorm` / `post_feedforward_layernorm` —
        // the runtime alias table accepts both forms, but emitting the
        // GGUF-canonical names keeps MLX-sourced and GGUF-sourced .base
        // bundles header-equivalent so per-tensor diffs surface real
        // structural divergence rather than naming noise.
        canon = canon.replace(".input_layernorm.", ".input_norm.");
        // `post_attention_layernorm` is one HF name with two meanings:
        //   - Llama / Qwen / Mistral: pre-FFN norm (= GGUF `ffn_norm`,
        //     base canonical `post_attn_norm`).
        //   - Gemma 4: post-attention pre-residual norm (Gemma-specific,
        //     kept verbatim in .base, paired with a SEPARATE pre-FFN
        //     `pre_feedforward_layernorm`).
        // Rename per-arch so a Llama-style HF/MLX bundle ships
        // `post_attn_norm.weight` (which kBasePerLayerRules then
        // remaps to runtime canonical `ffn_norm.weight`) while a
        // Gemma 4 bundle ships `post_attention_norm.weight` directly.
        // Pre-arch-aware code did the Gemma rename unconditionally,
        // silently breaking Llama-style MLX MoE (the pre-FFN norm
        // ended up under a name kBasePerLayerRules doesn't know).
        // Muse Glimmer carries the same four per-layer norms as Gemma 3/4
        // under the same HF names, so it shares the rename.
        if arch == "gemma4" || arch == "gemma3" || arch == "muse_glimmer" {
            // Gemma 3 and Gemma 4 both have four per-layer norms
            // (input + post-attn + pre-FFN + post-FFN). HF and GGUF use
            // different names; map HF → GGUF-canonical so the runtime's
            // alias table resolves identically regardless of source. The
            // earlier code skipped Gemma 3's `pre_feedforward_layernorm`
            // and `post_feedforward_layernorm` renames (they only fired
            // for arch == "gemma4"), so HF-derived Gemma 3 .base files
            // carried the Gemma-4-incompatible names and the runtime's
            // norm pipeline missed them.
            canon = canon
                .replace(".post_attention_layernorm.", ".post_attention_norm.")
                .replace(".pre_feedforward_layernorm.", ".post_attn_norm.")
                .replace(".post_feedforward_layernorm.", ".post_ffw_norm.")
                // Gemma 4 26B-A4B MoE has TWO parallel FFN streams
                // (shared dense + routed experts) with separate pre/post
                // norms for each — the HF names carry _1/_2 suffixes;
                // the runtime reads them under the GGUF-canonical names.
                .replace(".post_feedforward_layernorm_1.", ".post_ffw_norm_1.")
                .replace(".post_feedforward_layernorm_2.", ".post_ffw_norm_2.")
                .replace(".pre_feedforward_layernorm_2.", ".pre_ffw_norm_2.");
        } else {
            canon = canon.replace(".post_attention_layernorm.", ".post_attn_norm.");
        }
        // HF `layers.N.layer_scalar` (shape [1] BF16) ↔ GGUF
        // `blk.N.layer_output_scale.weight` ↔ canonical
        // `layers.N.layer_out_scale.weight`.
        if let Some(rest) = canon.strip_prefix("layers.") {
            if let Some((idx, tail)) = rest.split_once('.') {
                if tail == "layer_scalar" && idx.parse::<u32>().is_ok() {
                    return Some(Canonical::Main(format!(
                        "layers.{idx}.layer_out_scale.weight"
                    )));
                }
            }
        }
        return Some(Canonical::Main(canon));
    }
    // Top-level lm_head / embed_tokens / etc.
    if name == "lm_head.weight" || name == "embed_tokens.weight" {
        return Some(Canonical::Main(name.to_string()));
    }
    // Fall back to GGUF-style mapping (blk.N.*).
    base_arch::llama::map_llama_style(name).map(Canonical::Main)
}

/// Candidate calibration-sidecar keys for a canonical bundle tensor name,
/// most-specific first. The baseRT collector records the RUNTIME dispatch
/// names (`dispatch_gemm`'s tensor_name), which differ from bundle-canonical
/// for several GLM tensors; routed experts additionally fall back to the
/// shared expert's stats — the shared expert consumes the IDENTICAL
/// activation vector (post ffn-norm), so its per-channel absmax is exactly
/// the right importance for the routed gate/up projections (and the closest
/// available proxy for down).
fn imatrix_stats_keys(canonical: &str) -> Vec<String> {
    let mut keys = vec![canonical.to_string()];
    if let Some(rest) = canonical.strip_prefix("layers.") {
        if let Some((idx, tail)) = rest.split_once('.') {
            let mapped: Option<Vec<String>> = match tail {
                "self_attn.o_proj.weight" => {
                    Some(vec![format!("layers.{idx}.attention.output.weight")])
                }
                // Gate and up consume the IDENTICAL activation vector, and
                // the fused gate|up decode dispatches only record the gate
                // name — gate stats are exact for up, not a proxy.
                "mlp.gate_proj.weight" => Some(vec![format!("layers.{idx}.ffn.gate.weight")]),
                "mlp.up_proj.weight" => Some(vec![
                    format!("layers.{idx}.ffn.up.weight"),
                    format!("layers.{idx}.ffn.gate.weight"),
                ]),
                "mlp.down_proj.weight" => Some(vec![format!("layers.{idx}.ffn.down.weight")]),
                "mlp.shared_expert.gate_proj.weight" => {
                    Some(vec![format!("layers.{idx}.ffn_gate_shexp.weight")])
                }
                "mlp.shared_expert.up_proj.weight" => Some(vec![
                    format!("layers.{idx}.ffn_up_shexp.weight"),
                    format!("layers.{idx}.ffn_gate_shexp.weight"),
                ]),
                "mlp.shared_expert.down_proj.weight" => {
                    Some(vec![format!("layers.{idx}.ffn_down_shexp.weight")])
                }
                // Routed experts aren't captured (bespoke MoE dispatches).
                // Their gate/up input IS the shared expert's input (post
                // ffn-norm), so the shexp stats are exact; shexp down is
                // the closest available proxy for expert down.
                "mlp.experts.gate_proj.weight" => Some(vec![
                    format!("layers.{idx}.ffn_gate_exps.weight"),
                    format!("layers.{idx}.ffn_gate_shexp.weight"),
                ]),
                "mlp.experts.up_proj.weight" => Some(vec![
                    format!("layers.{idx}.ffn_up_exps.weight"),
                    format!("layers.{idx}.ffn_up_shexp.weight"),
                    format!("layers.{idx}.ffn_gate_shexp.weight"),
                ]),
                "mlp.experts.down_proj.weight" => Some(vec![
                    format!("layers.{idx}.ffn_down_exps.weight"),
                    format!("layers.{idx}.ffn_down_shexp.weight"),
                ]),
                _ => None,
            };
            if let Some(m) = mapped {
                keys.extend(m);
            }
        }
    }
    keys
}

/// GLM 5.2 MLX/HF tensor names → the canonical names the GGUF
/// `GlmDsaMapper` emits (see `base-arch/src/glm.rs`), so GGUF- and
/// MLX-sourced `.base` bundles differ only where the checkpoints
/// genuinely differ. Input is the wrapper-stripped name
/// (`layers.N.…`, `lm_head.weight`, `norm.weight`).
///
/// MLX-specific structure (from mlx-lm's `deepseek_v32.py`, which
/// `glm_moe_dsa` subclasses):
///   * `self_attn.embed_q` / `self_attn.unembed_out` are the per-head
///     nope/v split of the original `kv_b_proj` — exactly our
///     `k_b_proj` / `v_b_proj`, in the same memory layout
///     ([head, kv_lora, nope] row-major == GGUF ne0-fastest
///     [nope, kv_lora, head]; same for v_b).
///   * `indexer.wk` / `indexer.wq_b` ↔ GGUF `indexer.attn_k` /
///     `indexer.attn_q_b`; indexer weights exist only on the 21 "full"
///     layers (`indexer_types`) — the GGUF export carries junk copies
///     on all 79, so the MLX bundle legitimately has fewer tensors.
///   * `mlp.switch_mlp.*` is the stacked-expert block; `mlp.gate` is
///     the router; `mlp.shared_experts` (plural) is the single
///     ungated shared expert.
fn glm_hf_canonical(stripped: &str) -> Option<String> {
    if stripped == "norm.weight" {
        return Some("final_norm.weight".to_string());
    }
    Some(
        stripped
            .replace(".mlp.switch_mlp.", ".mlp.experts.")
            .replace(".mlp.shared_experts.", ".mlp.shared_expert.")
            .replace(".mlp.gate.weight", ".mlp.router.weight")
            .replace(".self_attn.embed_q.", ".self_attn.k_b_proj.")
            .replace(".self_attn.unembed_out.", ".self_attn.v_b_proj.")
            .replace(".indexer.wk.", ".indexer.k_proj.")
            .replace(".indexer.wq_b.", ".indexer.q_b_proj.")
            .replace(".input_layernorm.", ".input_norm.")
            .replace(".post_attention_layernorm.", ".post_attn_norm."),
    )
}

fn compute_sha256_streaming(path: &std::path::Path) -> Result<String> {
    use sha2::{Digest, Sha256};
    let f = std::fs::File::open(path)?;
    let mmap = unsafe { memmap2::Mmap::map(&f)? };
    let mut h = Sha256::new();
    // Hash in 1 MiB chunks to bound peak memory.
    for chunk in mmap.chunks(1024 * 1024) {
        h.update(chunk);
    }
    let digest = h.finalize();
    Ok(digest.iter().map(|b| format!("{b:02x}")).collect())
}

/// Pipeline exercise: build a deterministic 4-layer transformer-shaped
/// Synthetic-bundle generator with QuantContext (canonical-quant
/// path). When the context carries a profile, per-tensor quant is
/// driven by profile.resolve; otherwise falls back to convert_synthetic
/// for v1.0 behavior. Useful for end-to-end smoke testing the canonical
/// pipeline without a real model checkpoint.
fn convert_synthetic_with_ctx(output: &std::path::Path, ctx: &QuantContext) -> Result<()> {
    if ctx.profile.is_none() {
        return convert_synthetic(output, ctx.target, ctx.created);
    }
    use base_format::{
        AlignmentConfig, BaseReader, BaseWriter, ComputeRegion, Header, HeaderFlags,
        LayerDescriptor, LayerKind, LayerPrecision, ModelConfig, QuantScheme, SourceInfo,
        TargetBackend, TensorFlags, TensorPayload, TokenizerBlob,
    };
    use std::collections::BTreeMap;

    let hidden = 256usize;
    let n_layers = 4usize;
    let vocab = 512usize;

    // Bundle-default scheme echoes the most common dtype the profile
    // emits — informational, the runtime keys per-tensor on TensorEntry.dtype.
    let bundle_scheme = QuantScheme::BaseQ4;

    let header = Header {
        schema: 1,
        arch: "synthetic".to_string(),
        quant_scheme: bundle_scheme,
        min_hw: "apple_m1".to_string(),
        created: header_created(ctx.created),
        base_rt_version: env!("CARGO_PKG_VERSION").to_string(),
        source: SourceInfo {
            format: "synthetic".to_string(),
            sha256: "0".repeat(64),
            filename: "synthetic".to_string(),
        },
        tokenizer: TokenizerBlob {
            fields: BTreeMap::new(),
        },
        config: ModelConfig {
            fields: {
                let mut f = BTreeMap::new();
                f.insert("hidden_size".into(), serde_json::json!(hidden));
                f.insert("num_hidden_layers".into(), serde_json::json!(n_layers));
                f.insert("vocab_size".into(), serde_json::json!(vocab));
                f
            },
        },
        metadata: Default::default(),
        target_backend: TargetBackend::Metal,
        quant_profile: ctx.profile_name().unwrap_or("").to_string(),
        alignment: AlignmentConfig::default(),
        flags: HeaderFlags::QUANTIZED | HeaderFlags::TIED_EMBEDDINGS,
        layers: (0..n_layers)
            .map(|_| LayerDescriptor {
                kind: LayerKind::AttentionGqa,
                moe_n_experts: 0,
                moe_n_active: 0,
                shared_attn_layer: None,
                compute_hint: Some(ComputeRegion::Accelerator),
                precision: LayerPrecision::default(),
            })
            .collect(),
        tensors: vec![],
        mmproj: None,
        speculator: None,
        calibration: None,
        provenance: None,
        activations: None,
        sig: None,
    };

    let mut writer = BaseWriter::create(output, header.clone()).context("create writer")?;

    // Helper: pack via QuantContext + emit a TensorEntry with the
    // weights+scales+biases combined into one TensorPayload.
    let emit = |writer: &mut BaseWriter<_>,
                name: &str,
                dtype_intent: &str,
                weights: &[f32],
                shape: Vec<u64>,
                in_features: Option<usize>,
                region: ComputeRegion|
     -> Result<()> {
        let _ = dtype_intent; // dtype comes back from pack_tensor
        let (packed, dtype) = ctx.pack_tensor(name, weights, in_features)?;
        let mut data = Vec::with_capacity(
            packed.packed_weights.len() + packed.scales.len() + packed.biases.len(),
        );
        data.extend_from_slice(&packed.packed_weights);
        let scale_off = data.len() as u64;
        data.extend_from_slice(&packed.scales);
        let bias_off = data.len() as u64;
        data.extend_from_slice(&packed.biases);

        let mut entry = base_format::TensorEntry {
            name: name.to_string(),
            dtype,
            shape,
            offset: 0,
            length: 0,
            scale_offset: if !packed.scales.is_empty() {
                Some(scale_off)
            } else {
                None
            },
            scale_length: if !packed.scales.is_empty() {
                Some(packed.scales.len() as u64)
            } else {
                None
            },
            bias_offset: if !packed.biases.is_empty() {
                Some(bias_off)
            } else {
                None
            },
            bias_length: if !packed.biases.is_empty() {
                Some(packed.biases.len() as u64)
            } else {
                None
            },
            awq_scale_offset: None,
            awq_scale_length: None,
            group_size: if packed.group_size > 0 {
                Some(packed.group_size)
            } else {
                None
            },
            scale_dtype: packed.scale_dtype,
            symmetric: false,
            layout: None,
            residency: Some(base_format::ResidencyHint::Warm),
            compute_region: region,
            flags: TensorFlags::empty(),
            checksum_xxh64: None,
            source_ggml_type: None,
            algo: None,
            awq_alpha: None,
            block: None,
        };
        entry.length = data.len() as u64;
        writer.add_tensor(TensorPayload { entry, data });
        Ok(())
    };

    // Embedding (always bf16 per default profiles).
    let embed: Vec<f32> = (0..vocab * hidden)
        .map(|i| ((i as f32) % 17.0) * 0.01)
        .collect();
    emit(
        &mut writer,
        "model.embed_tokens.weight",
        "bf16",
        &embed,
        vec![vocab as u64, hidden as u64],
        Some(hidden),
        ComputeRegion::Gpu,
    )?;

    // Per-layer weights routed through the profile.
    for layer in 0..n_layers {
        // Attention projection (q): [hidden, hidden]
        let w: Vec<f32> = (0..hidden * hidden)
            .map(|i| (((layer * 7 + i) as f32) % 31.0 - 15.0) * 0.02)
            .collect();
        for proj in &["q_proj", "k_proj", "v_proj", "o_proj"] {
            emit(
                &mut writer,
                &format!("model.layers.{layer}.self_attn.{proj}.weight"),
                "qkvo",
                &w,
                vec![hidden as u64, hidden as u64],
                Some(hidden),
                ComputeRegion::Accelerator,
            )?;
        }
        // MLP gate/up/down — gate/up are [hidden*2, hidden]; down is [hidden, hidden*2].
        let mlp_w: Vec<f32> = (0..hidden * hidden * 2)
            .map(|i| (((layer * 13 + i) as f32) % 23.0 - 11.0) * 0.03)
            .collect();
        emit(
            &mut writer,
            &format!("model.layers.{layer}.mlp.gate_proj.weight"),
            "mlp",
            &mlp_w,
            vec![(hidden * 2) as u64, hidden as u64],
            Some(hidden),
            ComputeRegion::Accelerator,
        )?;
        emit(
            &mut writer,
            &format!("model.layers.{layer}.mlp.up_proj.weight"),
            "mlp",
            &mlp_w,
            vec![(hidden * 2) as u64, hidden as u64],
            Some(hidden),
            ComputeRegion::Accelerator,
        )?;
        let down_w: Vec<f32> = (0..hidden * hidden * 2)
            .map(|i| (((layer * 17 + i) as f32) % 19.0 - 9.0) * 0.025)
            .collect();
        emit(
            &mut writer,
            &format!("model.layers.{layer}.mlp.down_proj.weight"),
            "mlp",
            &down_w,
            vec![hidden as u64, (hidden * 2) as u64],
            Some(hidden * 2),
            ComputeRegion::Accelerator,
        )?;
        // Norms (bf16 per profile defaults).
        let norm: Vec<f32> = (0..hidden).map(|i| 1.0 + (i as f32) * 0.001).collect();
        emit(
            &mut writer,
            &format!("model.layers.{layer}.input_layernorm.weight"),
            "norm",
            &norm,
            vec![hidden as u64],
            Some(hidden),
            ComputeRegion::Cpu,
        )?;
        emit(
            &mut writer,
            &format!("model.layers.{layer}.post_attention_layernorm.weight"),
            "norm",
            &norm,
            vec![hidden as u64],
            Some(hidden),
            ComputeRegion::Cpu,
        )?;
    }

    // Final norm.
    let norm: Vec<f32> = (0..hidden).map(|i| 1.0 + (i as f32) * 0.001).collect();
    emit(
        &mut writer,
        "model.norm.weight",
        "norm",
        &norm,
        vec![hidden as u64],
        Some(hidden),
        ComputeRegion::Cpu,
    )?;

    // lm_head.
    let lm_w: Vec<f32> = (0..vocab * hidden)
        .map(|i| ((i as f32) % 11.0) * 0.04)
        .collect();
    emit(
        &mut writer,
        "lm_head.weight",
        "lm_head",
        &lm_w,
        vec![vocab as u64, hidden as u64],
        Some(hidden),
        ComputeRegion::Gpu,
    )?;

    writer
        .finish()
        .context("writing canonical synthetic bundle")?;

    // Read it back; verify the canonical fields populated correctly.
    let reader = BaseReader::open(output).context("reopen canonical bundle")?;
    let h = reader.header();
    assert_eq!(h.target_backend, TargetBackend::Metal);
    assert_eq!(h.quant_profile, ctx.profile_name().unwrap_or(""));
    eprintln!(
        "  ok: wrote {} tensors, profile={}",
        h.tensors.len(),
        h.quant_profile
    );
    Ok(())
}

/// bundle with synthetic weights, quantize per `--target`, write to
/// disk, and verify it reads back.
fn convert_synthetic(
    output: &std::path::Path,
    target: TargetScheme,
    created: Option<u64>,
) -> Result<()> {
    use base_format::{
        AlignmentConfig, BaseReader, BaseWriter, ComputeRegion, Header, HeaderFlags,
        LayerDescriptor, LayerKind, LayerPrecision, ModelConfig, QuantScheme, SourceInfo,
        TargetBackend, TensorDtype, TensorFlags, TensorPayload, TokenizerBlob,
    };
    use std::collections::BTreeMap;

    let hidden = 256usize;
    let n_layers = 4usize;
    let vocab = 512usize;

    let quant_scheme = match target {
        TargetScheme::BaseQ2 => QuantScheme::BaseQ2,
        TargetScheme::BaseQ3 => QuantScheme::BaseQ3,
        TargetScheme::BaseQ4 => QuantScheme::BaseQ4,
        TargetScheme::BaseQ5 => QuantScheme::BaseQ5,
        TargetScheme::BaseQ6 => QuantScheme::BaseQ6,
        TargetScheme::BaseQ8 => QuantScheme::BaseQ8,
        TargetScheme::Bf16 => QuantScheme::Bf16,
        TargetScheme::Mxfp4 => QuantScheme::Mxfp4,
        TargetScheme::Nvfp4 => QuantScheme::Nvfp4,
    };

    let header = Header {
        schema: 1,
        arch: "synthetic".to_string(),
        quant_scheme,
        min_hw: "apple_m1".to_string(),
        created: header_created(created),
        base_rt_version: env!("CARGO_PKG_VERSION").to_string(),
        source: SourceInfo {
            format: "synthetic".to_string(),
            sha256: "0".repeat(64),
            filename: "synthetic".to_string(),
        },
        tokenizer: TokenizerBlob {
            fields: BTreeMap::new(),
        },
        config: ModelConfig {
            fields: {
                let mut f = BTreeMap::new();
                f.insert("hidden_size".into(), serde_json::json!(hidden));
                f.insert("num_hidden_layers".into(), serde_json::json!(n_layers));
                f.insert("vocab_size".into(), serde_json::json!(vocab));
                f
            },
        },
        metadata: Default::default(),
        target_backend: TargetBackend::Metal,
        quant_profile: String::new(),
        alignment: AlignmentConfig::default(),
        flags: HeaderFlags::QUANTIZED | HeaderFlags::TIED_EMBEDDINGS,
        layers: (0..n_layers)
            .map(|_| LayerDescriptor {
                kind: LayerKind::AttentionGqa,
                moe_n_experts: 0,
                moe_n_active: 0,
                shared_attn_layer: None,
                compute_hint: Some(ComputeRegion::Accelerator),
                precision: LayerPrecision::default(),
            })
            .collect(),
        tensors: vec![],
        mmproj: None,
        speculator: None,
        calibration: None,
        provenance: None,
        activations: None,
        sig: None,
    };

    let mut writer = BaseWriter::create(output, header.clone()).context("create writer")?;

    // Embedding (GPU region, bf16).
    let embed: Vec<f32> = (0..vocab * hidden)
        .map(|i| ((i as f32) % 17.0) * 0.01)
        .collect();
    let embed_bytes: Vec<u8> = embed
        .iter()
        .flat_map(|&f| half::bf16::from_f32(f).to_le_bytes())
        .collect();
    writer.add_tensor(TensorPayload {
        entry: tensor_entry(
            "embed_tokens.weight",
            TensorDtype::Bf16,
            vec![vocab as u64, hidden as u64],
            ComputeRegion::Gpu,
            None,
            None,
            None,
        ),
        data: embed_bytes,
    });

    // Per-layer attention + MLP, quantized.
    for layer in 0..n_layers {
        // A deterministic weight matrix for each tensor.
        let w_attn: Vec<f32> = (0..hidden * hidden * 3)
            .map(|i| (((layer * 7 + i) as f32) % 31.0 - 15.0) * 0.02)
            .collect();
        let (packed, dtype) = pack_for_target(&w_attn, target)?;

        let packed_len = packed.packed_weights.len() as u64;
        let scales_len = packed.scales.len() as u64;
        let biases_len = packed.biases.len() as u64;

        // Concatenate weights || scales || biases into one TensorPayload,
        // with offsets pointing into the single payload. The writer
        // assigns a single offset; we record sub-offsets relative to it.
        let mut data = Vec::with_capacity(
            packed.packed_weights.len() + packed.scales.len() + packed.biases.len(),
        );
        data.extend_from_slice(&packed.packed_weights);
        let scale_off = data.len() as u64;
        data.extend_from_slice(&packed.scales);
        let bias_off = data.len() as u64;
        data.extend_from_slice(&packed.biases);

        let mut entry = tensor_entry(
            &format!("layers.{layer}.attn.qkv_proj.weight"),
            dtype,
            vec![(hidden * 3) as u64, hidden as u64],
            ComputeRegion::Accelerator,
            Some(packed.group_size),
            Some(packed_len),
            None,
        );
        entry.scale_offset = Some(scale_off);
        entry.scale_length = Some(scales_len);
        if biases_len > 0 {
            entry.bias_offset = Some(bias_off);
            entry.bias_length = Some(biases_len);
        }
        entry.flags = TensorFlags::empty();
        writer.add_tensor(TensorPayload { entry, data });
    }

    // Final norm — f32, CPU region.
    let norm: Vec<f32> = (0..hidden).map(|i| 1.0 + (i as f32) * 0.001).collect();
    let norm_bytes: Vec<u8> = norm.iter().flat_map(|f| f.to_le_bytes()).collect();
    writer.add_tensor(TensorPayload {
        entry: tensor_entry(
            "final_norm.weight",
            TensorDtype::F32,
            vec![hidden as u64],
            ComputeRegion::Cpu,
            None,
            None,
            None,
        ),
        data: norm_bytes,
    });

    writer.finish().context("writing synthetic bundle")?;

    // Read it back and assert invariants.
    let reader = BaseReader::open(output).context("reopen for verification")?;
    assert_eq!(reader.header().tensors.len(), n_layers + 2);
    for t in reader.header().tensors.iter() {
        assert!(
            reader.tensor_is_zero_copy_eligible(&t.name)?,
            "tensor {:?} not zero-copy aligned",
            t.name
        );
    }
    eprintln!(
        "  wrote {} tensors across {} layers ({} bytes on disk)",
        reader.header().tensors.len(),
        n_layers,
        std::fs::metadata(output)?.len()
    );
    let _ = header;
    Ok(())
}

fn tensor_entry(
    name: &str,
    dtype: base_format::TensorDtype,
    shape: Vec<u64>,
    region: base_format::ComputeRegion,
    group_size: Option<u32>,
    _weight_len: Option<u64>,
    _layout: Option<base_format::Layout>,
) -> base_format::TensorEntry {
    base_format::TensorEntry {
        name: name.to_string(),
        dtype,
        shape,
        offset: 0,
        length: 0,
        scale_offset: None,
        scale_length: None,
        bias_offset: None,
        bias_length: None,
        awq_scale_offset: None,
        awq_scale_length: None,
        group_size,
        scale_dtype: None,
        symmetric: false,
        layout: None,
        residency: None,
        compute_region: region,
        flags: base_format::TensorFlags::empty(),
        checksum_xxh64: None,
        source_ggml_type: None,
        algo: None,
        awq_alpha: None,
        block: None,
    }
}

fn pack_for_target(
    weights: &[f32],
    target: TargetScheme,
) -> Result<(base_quant::Packed, base_format::TensorDtype)> {
    use base_format::TensorDtype;
    match target {
        TargetScheme::BaseQ2 => Ok((base_quant::base_q2::pack(weights), TensorDtype::BaseQ2)),
        TargetScheme::BaseQ3 => Ok((base_quant::base_q3::pack(weights), TensorDtype::BaseQ3)),
        TargetScheme::BaseQ4 => Ok((base_quant::base_q4::pack(weights), TensorDtype::BaseQ4)),
        TargetScheme::BaseQ5 => Ok((base_quant::base_q5::pack(weights), TensorDtype::BaseQ5)),
        TargetScheme::BaseQ6 => Ok((base_quant::base_q6::pack(weights), TensorDtype::BaseQ6)),
        TargetScheme::BaseQ8 => Ok((base_quant::base_q8::pack(weights), TensorDtype::BaseQ8)),
        TargetScheme::Bf16 => Ok(pack_carry(weights)),
        TargetScheme::Mxfp4 => Ok((base_quant::mxfp4::pack(weights), TensorDtype::Mxfp4)),
        TargetScheme::Nvfp4 => Ok((base_quant::nvfp4::pack(weights), TensorDtype::Nvfp4)),
    }
}

/// Row-aware sibling of [`pack_for_target`] for the profile-less path: the
/// runtime GEMV / GEMM / MoE kernels index `K / group_size` scales per row,
/// so a group may never span a row boundary. When the in-features dim is not
/// a multiple of the scheme's default group size, pick the largest smaller
/// group (down to 32) that divides it — the kernels read the group size from
/// the tensor header — and fall back to bf16 only when none does. Before
/// this, `--target base-q8` packed Nemotron-3-Nano's routed down experts
/// (K = 1856 = 14.5 x 128) with row-spanning groups: every scale was read
/// against the wrong weights and the bundle decoded garbage (PPL ~1e6).
fn pack_for_target_rows(
    weights: &[f32],
    target: TargetScheme,
    in_features: Option<usize>,
    name: &str,
) -> Result<(base_quant::Packed, base_format::TensorDtype)> {
    use base_format::TensorDtype;
    let (default_gs, dtype): (usize, TensorDtype) = match target {
        TargetScheme::BaseQ4 => (base_quant::base_q4::GROUP_SIZE, TensorDtype::BaseQ4),
        TargetScheme::BaseQ6 => (base_quant::base_q6::GROUP_SIZE, TensorDtype::BaseQ6),
        TargetScheme::BaseQ8 => (base_quant::base_q8::GROUP_SIZE, TensorDtype::BaseQ8),
        _ => return pack_for_target(weights, target),
    };
    let k = match in_features {
        Some(k) if k > 0 && k % default_gs != 0 => k,
        _ => return pack_for_target(weights, target),
    };
    let mut gs = default_gs;
    while gs > 32 && k % gs != 0 {
        gs /= 2;
    }
    if k % gs != 0 || weights.len() % gs != 0 {
        eprintln!(
            "    note: {name} has in_features={k} (not a multiple of any {target:?} group size >= 32); \
             falling back to bf16 — quant grouping would misalign scales."
        );
        return Ok((pack_bf16(weights), TensorDtype::Bf16));
    }
    eprintln!(
        "    note: {name} has in_features={k} (not a multiple of gs={default_gs}); packing {target:?} at gs={gs}"
    );
    let packed = match target {
        TargetScheme::BaseQ4 => base_quant::base_q4::pack_with_group_size(weights, gs),
        TargetScheme::BaseQ6 => base_quant::base_q6::pack_with_group_size(weights, gs),
        _ => base_quant::base_q8::pack_with_group_size(weights, gs),
    };
    Ok((packed, dtype))
}

/// Wrap fp32 weights as bf16 raw bytes (no quant, no scales).
fn pack_bf16(weights: &[f32]) -> base_quant::Packed {
    let bytes: Vec<u8> = weights
        .iter()
        .flat_map(|&f| half::bf16::from_f32(f).to_le_bytes())
        .collect();
    base_quant::Packed {
        packed_weights: bytes,
        scales: vec![],
        biases: vec![],
        group_size: 0,
        scale_dtype: None,
    }
}

/// Lossless carry for full-precision sources (`--target bf16`): store at
/// the narrowest dtype that represents every value bit-exactly. f16 is
/// preferred (zero-copy at load); a bf16 source that doesn't fit f16 is
/// passed through byte-identically; anything else (f32 sources,
/// transformed values off both grids) widens to f32. Nothing is ever
/// rounded at conversion time — the bundle holds the checkpoint's
/// values exactly. (The Metal runtime still narrows bf16/f32 GEMM
/// weights to f16 at load; that is engine behavior, visible to and
/// improvable by engine work, not a conversion loss.)
fn pack_carry(weights: &[f32]) -> (base_quant::Packed, base_format::TensorDtype) {
    use base_format::TensorDtype;
    if f16_lossless(weights) {
        let bytes: Vec<u8> = weights
            .iter()
            .flat_map(|&f| half::f16::from_f32(f).to_le_bytes())
            .collect();
        (
            base_quant::Packed {
                packed_weights: bytes,
                scales: vec![],
                biases: vec![],
                group_size: 0,
                scale_dtype: None,
            },
            TensorDtype::F16,
        )
    } else if bf16_lossless(weights) {
        (pack_bf16(weights), TensorDtype::Bf16)
    } else {
        let bytes: Vec<u8> = weights.iter().flat_map(|f| f.to_le_bytes()).collect();
        (
            base_quant::Packed {
                packed_weights: bytes,
                scales: vec![],
                biases: vec![],
                group_size: 0,
                scale_dtype: None,
            },
            TensorDtype::F32,
        )
    }
}

/// `pack_carry` over a table that arrives in row shards (the stacked n-gram
/// table): ONE dtype for the whole table — the narrowest that holds every
/// value of every shard bit-exactly (f16, else bf16, else f32) — so the bytes
/// equal `pack_carry` of the concatenated values. Shards are read one at a
/// time; when a later shard leaves the current dtype's grid, the rows already
/// packed are re-encoded into the wider one (exact: they lie on both grids)
/// IN PLACE — f16 -> bf16 element by element, a 2-byte dtype -> f32 widened
/// back to front within the one buffer — so the peak stays the table being
/// written plus one shard, never a second image of the packed prefix.
fn pack_carry_shards<I>(shards: I) -> Result<(Vec<u8>, base_format::TensorDtype)>
where
    I: IntoIterator<Item = Result<Vec<f32>>>,
{
    use base_format::TensorDtype;
    fn half_to_f32(b: [u8; 2], dt: TensorDtype) -> f32 {
        match dt {
            TensorDtype::F16 => half::f16::from_le_bytes(b).to_f32(),
            _ => half::bf16::from_le_bytes(b).to_f32(),
        }
    }
    // Re-encode `out` (all `from`) as `to`, a wider-or-equal grid every value
    // already lies on. The only promotions are f16 -> bf16 and f16 / bf16 ->
    // f32 (fits_* only ever turn false).
    fn promote(out: &mut Vec<u8>, from: TensorDtype, to: TensorDtype) {
        if to == TensorDtype::F32 {
            let n = out.len() / 2;
            out.resize(n * 4, 0);
            // Back to front: element i moves from [2i, 2i+2) to [4i, 4i+4),
            // which only overlaps elements >= i, already moved.
            for i in (0..n).rev() {
                let v = half_to_f32([out[2 * i], out[2 * i + 1]], from);
                out[4 * i..4 * i + 4].copy_from_slice(&v.to_le_bytes());
            }
        } else {
            for c in out.chunks_exact_mut(2) {
                let v = half_to_f32([c[0], c[1]], from);
                c.copy_from_slice(&half::bf16::from_f32(v).to_le_bytes());
            }
        }
    }
    fn encode(out: &mut Vec<u8>, vals: &[f32], dt: TensorDtype) {
        for &v in vals {
            match dt {
                TensorDtype::F16 => out.extend_from_slice(&half::f16::from_f32(v).to_le_bytes()),
                TensorDtype::Bf16 => out.extend_from_slice(&half::bf16::from_f32(v).to_le_bytes()),
                _ => out.extend_from_slice(&v.to_le_bytes()),
            }
        }
    }
    let (mut fits_f16, mut fits_bf16) = (true, true);
    let mut dt = TensorDtype::F16;
    let mut out: Vec<u8> = Vec::new();
    for shard in shards {
        let vals = shard?;
        fits_f16 = fits_f16 && f16_lossless(&vals);
        fits_bf16 = fits_bf16 && bf16_lossless(&vals);
        let want = if fits_f16 {
            TensorDtype::F16
        } else if fits_bf16 {
            TensorDtype::Bf16
        } else {
            TensorDtype::F32
        };
        if want != dt {
            promote(&mut out, dt, want);
            dt = want;
        }
        encode(&mut out, &vals, dt);
    }
    Ok((out, dt))
}

/// `pack_carry_shards` must stay bounded by the table it writes: a late shard
/// that widens the dtype must not materialize the packed prefix again (as
/// f32 or otherwise). Peak live bytes on this thread are tracked by a
/// counting allocator (realloc counted as old + new, its worst case).
#[cfg(test)]
mod pack_carry_shards_memory {
    use super::pack_carry_shards;
    use base_format::TensorDtype;
    use std::alloc::{GlobalAlloc, Layout, System};
    use std::cell::Cell;

    struct Counting;
    thread_local! {
        static LIVE: Cell<isize> = const { Cell::new(0) };
        static PEAK: Cell<isize> = const { Cell::new(0) };
    }
    fn bump(d: isize) {
        let _ = LIVE.try_with(|l| {
            l.set(l.get() + d);
            let _ = PEAK.try_with(|p| p.set(p.get().max(l.get())));
        });
    }
    unsafe impl GlobalAlloc for Counting {
        unsafe fn alloc(&self, l: Layout) -> *mut u8 {
            let p = unsafe { System.alloc(l) };
            if !p.is_null() {
                bump(l.size() as isize);
            }
            p
        }
        unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
            unsafe { System.dealloc(p, l) };
            bump(-(l.size() as isize));
        }
        unsafe fn realloc(&self, p: *mut u8, l: Layout, new: usize) -> *mut u8 {
            let q = unsafe { System.realloc(p, l, new) };
            if !q.is_null() {
                bump(new as isize);
                bump(-(l.size() as isize));
            }
            q
        }
    }
    #[global_allocator]
    static COUNTING: Counting = Counting;

    /// Peak bytes above the starting level while packing `shards` shards of
    /// `len` values (1.0, the last one `last`), and the result's dtype / size.
    fn peak_for(shards: usize, len: usize, last: f32) -> (usize, TensorDtype, usize) {
        let base = LIVE.with(|l| l.get());
        PEAK.with(|p| p.set(base));
        let (data, dt) = pack_carry_shards(
            (0..shards).map(|i| Ok(vec![if i + 1 == shards { last } else { 1.0f32 }; len])),
        )
        .unwrap();
        let peak = PEAK.with(|p| p.get()) - base;
        eprintln!("{dt:?}: {} B table, peak {peak} B", data.len());
        (peak as usize, dt, data.len())
    }

    #[test]
    fn a_late_promotion_does_not_copy_the_packed_prefix() {
        const SHARDS: usize = 16;
        const LEN: usize = 256 * 1024;
        let shard_f32 = LEN * 4;
        // Bound: the final table, the growth of its buffer (amortized
        // doubling and the widening realloc, counted as old + new), and one
        // shard's f32 values in flight.
        let bound = |table: usize| table + table / 2 + 2 * shard_f32 + 64 * 1024;
        // Never promoted: f16 throughout.
        let (peak, dt, size) = peak_for(SHARDS, LEN, 1.0);
        assert_eq!((dt, size), (TensorDtype::F16, SHARDS * LEN * 2));
        assert!(peak <= bound(size), "f16: peak {peak} > {}", bound(size));
        // Promoted to bf16 by the last shard: same size, in place.
        let (peak, dt, size) = peak_for(SHARDS, LEN, 65536.0);
        assert_eq!((dt, size), (TensorDtype::Bf16, SHARDS * LEN * 2));
        assert!(peak <= bound(size), "bf16: peak {peak} > {}", bound(size));
        // Promoted to f32 by the last shard: widened within one buffer.
        let (peak, dt, size) = peak_for(SHARDS, LEN, f32::from_bits(0x3f80_0001));
        assert_eq!((dt, size), (TensorDtype::F32, SHARDS * LEN * 4));
        assert!(peak <= bound(size), "f32: peak {peak} > {}", bound(size));
    }
}

/// The dense carry of a decoded vendor tensor (STORE_CONTRACT §2): f16
/// when every value is f16-exact, else f32.
fn pack_carry_f16_or_f32(weights: &[f32]) -> (base_quant::Packed, base_format::TensorDtype) {
    use base_format::TensorDtype;
    let (bytes, dtype) = if f16_lossless(weights) {
        (
            weights
                .iter()
                .flat_map(|&f| half::f16::from_f32(f).to_le_bytes())
                .collect::<Vec<u8>>(),
            TensorDtype::F16,
        )
    } else {
        (
            weights.iter().flat_map(|f| f.to_le_bytes()).collect(),
            TensorDtype::F32,
        )
    };
    (
        base_quant::Packed {
            packed_weights: bytes,
            scales: vec![],
            biases: vec![],
            group_size: 0,
            scale_dtype: None,
        },
        dtype,
    )
}

/// The row map of `rope_permute_rows` (output row r takes input row
/// map[r]), for permuting whole rows of a stored vendor payload.
fn rope_row_map(rows: usize, n_heads: u32) -> Vec<usize> {
    let idx: Vec<f32> = (0..rows).map(|r| r as f32).collect();
    rope_permute_rows(&idx, rows, 1, n_heads)
        .into_iter()
        .map(|v| v as usize)
        .collect()
}

/// Profile-driven per-tensor quant context.
///
/// Holds the loaded profile + optional AWQ sidecar; produces
/// per-tensor packed bytes for canonical-quant bundles.
/// A drafting-vocabulary ranking JSON (tools/mtp_draft_ranking.py): the
/// `ranked_ids` array, most frequent first. Duplicates are refused — the
/// runtime takes the first K distinct ids, and a repeated id would quietly
/// shrink every K.
fn read_draft_ranking(path: &std::path::Path) -> Result<Vec<u32>> {
    let text = std::fs::read_to_string(path)
        .with_context(|| format!("reading --mtp-draft-ranking {}", path.display()))?;
    let v: serde_json::Value = serde_json::from_str(&text)
        .with_context(|| format!("--mtp-draft-ranking {} is not JSON", path.display()))?;
    let arr = v
        .get("ranked_ids")
        .and_then(|a| a.as_array())
        .with_context(|| {
            format!(
                "--mtp-draft-ranking {}: no `ranked_ids` array",
                path.display()
            )
        })?;
    let mut ids = Vec::with_capacity(arr.len());
    let mut seen = std::collections::HashSet::with_capacity(arr.len());
    for x in arr {
        let id = x
            .as_u64()
            .filter(|&i| i <= u32::MAX as u64)
            .with_context(|| {
                format!(
                    "--mtp-draft-ranking {}: `{x}` is not a token id",
                    path.display()
                )
            })? as u32;
        if !seen.insert(id) {
            bail!(
                "--mtp-draft-ranking {}: token {id} is ranked twice",
                path.display()
            );
        }
        ids.push(id);
    }
    if ids.is_empty() {
        bail!(
            "--mtp-draft-ranking {}: `ranked_ids` is empty",
            path.display()
        );
    }
    Ok(ids)
}

struct QuantContext {
    profile: Option<base_quant::QuantProfile>,
    awq_profile: Option<base_awq::AwqProfile>,
    /// Tensors AWQ actually rotated; 0 with a sidecar present means the run
    /// silently degraded to plain RTN — `awq_shape_skipped` says why.
    awq_applied: std::sync::atomic::AtomicUsize,
    /// Tensors whose sidecar lookup HIT but was skipped because the absmax
    /// length did not match the tensor's in_features. Distinguishes "the
    /// names do not correspond to this model" (0 hits) from "the names
    /// correspond but the stats were captured at another geometry".
    awq_shape_skipped: std::sync::atomic::AtomicUsize,
    awq_config: base_awq::AwqConfig,
    /// Fallback target when no profile is set.
    target: TargetScheme,
    /// Bypass the spec's already-quantized-source rejection.
    allow_quant_from_quant: bool,
    /// Transplant MLX affine-q4 tensors into `base_q4` verbatim instead
    /// of requantizing them through f32.
    q4_passthrough: bool,
    /// --quantize-drafter (sidecars): drafter `layers.*` follow the target scheme.
    quantize_drafter: bool,
    /// --keep-drafter-fc-f16: the drafter's `fc.{i}` taps stay f16 under it.
    keep_drafter_fc_f16: bool,
    /// --drafter-tap-reduce: the sidecar header's `tap_reduce` (None = omitted).
    drafter_tap_reduce: Option<String>,
    /// `--speculator-lm-head`: the MTP head gets its own `mtp.lm_head.weight`.
    speculator_lm_head: bool,
    /// `--mtp-draft-ranking`: ranked token ids for the MTP head's drafting
    /// vocabulary (`mtp.draft_rank`), and `--mtp-draft-vocab`, its default K.
    mtp_draft_ranking: Option<Vec<u32>>,
    mtp_draft_vocab: Option<u32>,
    /// Copy GGUF Q2_K/Q3_K/Q4_K/Q5_K/Q6_K/IQ4_XS/IQ2_XS/IQ2_S/IQ3_XXS/IQ3_S
    /// super-blocks through verbatim.
    kquant_passthrough: bool,
    /// Materialize `lm_head.weight` for tied models (`plan_tied_lm_head`);
    /// false under `--no-synth-tied-head`.
    synth_tied_head: bool,
    /// MLX sources only: reuse the source's packed q4 payloads
    /// verbatim instead of dequant→requant (see `--mlx-passthrough`).
    mlx_passthrough: bool,
    /// After an `--mlx-passthrough` conversion, byte-compare the
    /// written `.base` against the MLX source.
    validate: bool,
    /// Direct-write the blob behind a reserved header region (no
    /// `.blobtmp`, no 2× disk peak) — see `--direct-write`.
    direct_write: bool,
    /// Importance-weighted RTN from the awq_profile sidecar — see
    /// `--imatrix`.
    imatrix: bool,
    /// Accept an AWQ sidecar whose `source_fingerprint` is not this
    /// checkpoint's (`--no-fingerprint-check`).
    awq_skip_fingerprint: bool,
    /// `basert overlay`: convert only the tensors this plan keeps, gptq
    /// entries from their codes file (see `overlay.rs`).
    overlay: Option<overlay::OverlayPlan>,
    /// `--store`: which vendor formats are transplanted (the rest decode).
    store: StorePolicy,
    /// `--activations`: the header's `activations`.
    activations: Option<serde_json::Value>,
    /// `--created`: the header's `created` stamp (unix seconds); `None`
    /// stamps the time of the run.
    created: Option<u64>,
}

impl QuantContext {
    fn from_args(args: &ConvertArgs) -> Result<Self> {
        let profile = match &args.profile {
            Some(p) => Some(
                base_quant::QuantProfile::from_path(p)
                    .with_context(|| format!("loading profile {}", p.display()))?,
            ),
            None => None,
        };
        let awq_profile = match &args.awq_profile {
            Some(p) => Some(
                base_awq::AwqProfile::load(p)
                    .with_context(|| format!("loading AWQ sidecar {}", p.display()))?,
            ),
            None => None,
        };
        if awq_profile.is_some() && profile.is_none() {
            bail!(
                "--awq-profile requires --profile (AWQ only applies to canonical bit-widths from a profile)"
            );
        }
        if args.mlx_passthrough {
            if profile.is_some() {
                bail!("--mlx-passthrough and --profile are mutually exclusive (passthrough reuses the source's quant verbatim)");
            }
            if !matches!(args.target, TargetScheme::BaseQ4) {
                bail!("--mlx-passthrough requires --target base-q4 (the MLX 4-bit layout)");
            }
        }
        if args.validate && !args.mlx_passthrough {
            bail!(
                "--validate requires --mlx-passthrough (it byte-compares against the MLX source)"
            );
        }
        if args.imatrix && args.awq_profile.is_none() {
            bail!("--imatrix requires --awq-profile <sidecar> (the calibration absmax supplies the channel weights)");
        }
        let mtp_draft_ranking = match &args.mtp_draft_ranking {
            Some(p) => Some(read_draft_ranking(p)?),
            None => None,
        };
        Ok(Self {
            profile,
            awq_profile,
            awq_applied: std::sync::atomic::AtomicUsize::new(0),
            awq_shape_skipped: std::sync::atomic::AtomicUsize::new(0),
            awq_config: base_awq::AwqConfig {
                search_rows: args.awq_search_rows,
                ..Default::default()
            },
            awq_skip_fingerprint: false,
            overlay: None,
            target: args.target,
            allow_quant_from_quant: args.allow_quant_from_quant,
            q4_passthrough: !args.no_mlx_passthrough,
            quantize_drafter: args.quantize_drafter,
            keep_drafter_fc_f16: args.keep_drafter_fc_f16,
            drafter_tap_reduce: args.drafter_tap_reduce.clone(),
            speculator_lm_head: args.speculator_lm_head,
            mtp_draft_ranking,
            mtp_draft_vocab: args.mtp_draft_vocab,
            kquant_passthrough: args.kquant_passthrough,
            synth_tied_head: !args.no_synth_tied_head,
            mlx_passthrough: args.mlx_passthrough,
            validate: args.validate,
            direct_write: args.direct_write,
            imatrix: args.imatrix,
            store: StorePolicy::parse(&args.store)?,
            activations: parse_activations(args.activations.as_deref())?,
            created: args.created,
        })
    }

    fn profile_name(&self) -> Option<&str> {
        self.profile.as_ref().map(|p| p.name.as_str())
    }

    /// Pack a single tensor. With a profile set, looks up the tensor
    /// name and applies the profile's per-tensor rule. Without a
    /// profile, falls back to the CLI `--target`. With AWQ
    /// sidecar + a canonical bit-width rule, runs AWQ search +
    /// rotation before pack_rtn.
    ///
    /// `in_features` is the in-features dim of the tensor (last dim
    /// for row-major weight matrices). Used for AWQ which operates
    /// per-input-channel.
    fn pack_tensor(
        &self,
        name: &str,
        weights: &[f32],
        in_features: Option<usize>,
    ) -> Result<(base_quant::Packed, base_format::TensorDtype)> {
        use base_format::TensorDtype;
        // Without a profile: legacy uniform-target behavior.
        let Some(profile) = &self.profile else {
            return pack_for_target_rows(weights, self.target, in_features, name);
        };
        let resolved = profile
            .resolve_or_err(name)
            .with_context(|| format!("profile lookup for tensor {name:?}"))?;

        match resolved.dtype {
            TensorDtype::Bf16 => Ok((pack_bf16(weights), TensorDtype::Bf16)),
            TensorDtype::F16 => {
                let bytes: Vec<u8> = weights
                    .iter()
                    .flat_map(|&f| half::f16::from_f32(f).to_le_bytes())
                    .collect();
                Ok((
                    base_quant::Packed {
                        packed_weights: bytes,
                        scales: vec![],
                        biases: vec![],
                        group_size: 0,
                        scale_dtype: None,
                    },
                    TensorDtype::F16,
                ))
            }
            TensorDtype::F32 => {
                let bytes: Vec<u8> = weights.iter().flat_map(|f| f.to_le_bytes()).collect();
                Ok((
                    base_quant::Packed {
                        packed_weights: bytes,
                        scales: vec![],
                        biases: vec![],
                        group_size: 0,
                        scale_dtype: None,
                    },
                    TensorDtype::F32,
                ))
            }
            TensorDtype::Mxfp4 => Ok((base_quant::mxfp4::pack(weights), TensorDtype::Mxfp4)),
            TensorDtype::Nvfp4 => Ok((base_quant::nvfp4::pack(weights), TensorDtype::Nvfp4)),
            // The vendor fp8 formats are stored only as shipped (`--store
            // original`); the converter has no packer that would make them.
            TensorDtype::Mxfp8 | TensorDtype::Fp8E4m3 => bail!(
                "{name}: profile dtype {:?} is a vendor format, stored only as shipped \
                 (`--store original`), never packed from f32",
                resolved.dtype
            ),
            dtype @ (TensorDtype::BaseQ2
            | TensorDtype::BaseQ3
            | TensorDtype::BaseQ4
            | TensorDtype::BaseQ5
            | TensorDtype::BaseQ6
            | TensorDtype::BaseQ8) => {
                self.pack_canonical(name, weights, in_features, dtype, resolved)
            }
        }
    }

    fn pack_canonical(
        &self,
        name: &str,
        weights: &[f32],
        in_features: Option<usize>,
        dtype: base_format::TensorDtype,
        resolved: base_quant::ResolvedQuant,
    ) -> Result<(base_quant::Packed, base_format::TensorDtype)> {
        let bits = dtype.bits_per_weight().unwrap();
        let cfg = base_quant::RtnConfig {
            bits,
            group_size: resolved.group_size,
            symmetric: resolved.symmetric,
            scale_dtype: resolved.scale_dtype,
        };
        // Group-size divisibility check: tiny 1-D tensors (logit
        // softcap scalars, sliding-window mask params, etc.) can be
        // matched by a profile's catch-all rule that targets a quant
        // bit-width; we fall back to bf16 for those rather than
        // emitting an unloadable bundle.
        if weights.len() % cfg.group_size as usize != 0 {
            eprintln!(
                "    note: {name} has {} elements (not a multiple of gs={}); falling back to bf16",
                weights.len(),
                cfg.group_size
            );
            return Ok((pack_bf16(weights), base_format::TensorDtype::Bf16));
        }
        // Per-row divisibility check. Runtime GEMV/GEMM kernels assume
        // groups don't span row boundaries (each row is `K` weights +
        // `K/gs` scales). When K isn't a multiple of gs the flat pack
        // would silently produce groups that span rows; dequant would
        // read the wrong scale → offset-shifted output. Tiny model-glue
        // tensors (Gemma 3n AltUp coefs, K=4) can't satisfy gs=64 — fall
        // back to bf16 (no group structure) for those rather than
        // refusing the whole conversion. Earlier behavior bailed
        // outright; that broke Gemma 3n which has K=4 / K=16 AltUp
        // tensors that still need to land in the bundle.
        if let Some(k) = in_features {
            if k > 0 && k % cfg.group_size as usize != 0 {
                eprintln!(
                    "    note: {name} has in_features={k} (not a multiple of gs={}); \
                     falling back to bf16 — quant grouping would misalign scales.",
                    cfg.group_size
                );
                return Ok((pack_bf16(weights), base_format::TensorDtype::Bf16));
            }
        }

        // Importance-weighted RTN ("imatrix", --imatrix): fit each group's
        // (scale, bias) under per-input-channel activation weights from the
        // sidecar. Runtime-free (weights still approximate the originals) —
        // takes precedence over the AWQ rotation path, which would require
        // inference-side activation scaling the runtime doesn't implement.
        if self.imatrix && !cfg.symmetric {
            if let (Some(awq), Some(in_feat)) = (&self.awq_profile, in_features) {
                if in_feat > 0 && in_feat % cfg.group_size as usize == 0 {
                    for key in imatrix_stats_keys(name) {
                        if let Some(absmax) = awq.absmax(&key) {
                            if absmax.len() == in_feat {
                                // Second moment proxy: importance = absmax².
                                let w: Vec<f32> = absmax.iter().map(|&a| a * a).collect();
                                let packed =
                                    base_quant::rtn::pack_weighted(weights, cfg, &w, in_feat);
                                return Ok((packed, dtype));
                            }
                            eprintln!(
                                "    imatrix: skipping {name} — stats {key:?} len {} != in_features {}",
                                absmax.len(),
                                in_feat
                            );
                            break;
                        }
                    }
                }
            }
            // No stats → plain RTN below (uniform importance).
        }

        // AWQ (when requested) was already folded into `weights` by the
        // convert-time fold plan (see `build_awq_fold_plan`): consumer
        // columns carry `s`, the upstream norm/linear carries `1/s`, so
        // the packer sees final magnitudes and the runtime applies nothing.
        let packed = base_quant::pack_rtn(weights, cfg);
        Ok((packed, dtype))
    }
}

/// Convert-time AWQ fold plan.
///
/// AWQ scales a linear's input channels by `s` before rounding so the
/// grid spends its levels on salient channels; the runtime would have
/// to multiply activations by `1/s`. baseRT applies nothing at runtime
/// — instead the inverse is folded into whatever produced the input:
///
/// * norm-fed groups: `layers.N.input_norm` → {q,k,v} (full attention)
///   or {in_proj_qkv, in_proj_z, in_proj_a, in_proj_b} (linear
///   attention); `layers.N.post_attn_norm` → {gate, up}. One `s` per
///   group (searched on the AWQ-marked members jointly), every consumer
///   gets `columns *= s` (quantized or carried — carried members just
///   compensate, exactly), the norm gets `gamma *= 1/s`. RMSNorm makes
///   this exact: `rmsnorm(x) * (gamma/s) == (rmsnorm(x) * gamma) / s`.
/// * `mlp.down_proj`: `s` from its own absmax over the intermediate
///   channels; `down.columns *= s`, `up.rows *= 1/s`. Exact because
///   down's input is `silu(gate·x) ⊙ (up·x)`, and row scaling never
///   changes per-group affine codes along in_features.
/// * `self_attn.o_proj`: `s` over its input (attention output, one
///   channel per head×dim); `o.columns *= s`, `v_proj.rows *= 1/s`.
///   Exact because attention mixes positions, never channels: scaling
///   v's output channel scales the same channel of every head's output
///   by the same factor. With GQA one v row feeds every query head of
///   its group, so `s` is tied across those heads (their absmax merged
///   by max before the search). An elementwise output gate (Qwen3.5)
///   commutes with the scaling.
/// * `lm_head`: `final_norm` → `lm_head`, like a norm-fed group with
///   one consumer (refused when the embedding is tied or the MTP head
///   is kept — both share that norm output).
/// * no fold exists for linear_attn.out_proj (gated-norm input) and
///   embed_tokens: AWQ requests there fall back to RTN with a warning.
#[derive(Default)]
struct FoldPlan {
    /// canonical name → `s` (apply `columns *= s`)
    col_scale: std::collections::HashMap<String, Vec<f32>>,
    /// canonical name → `1/s` (apply `rows *= 1/s`)
    row_scale: std::collections::HashMap<String, Vec<f32>>,
    /// canonical 1-D name → `1/s` (apply `vec *= 1/s`): the norm gamma a
    /// group's consumers follow, and the bias of every projection whose
    /// rows take `1/s` (up_proj.bias under a down fold, v_proj.bias under
    /// an o fold, a norm's own bias) — a bias rides its rows' scale, or
    /// `W_down·s·(W_up·x/s + b)` leaves the bias term multiplied by `s`
    /// and the full-precision function changes before quantization.
    gamma_scale: std::collections::HashMap<String, Vec<f32>>,
    /// tensors that actually got AWQ, with the chosen alpha
    alpha: std::collections::BTreeMap<String, f32>,
    /// tensors whose rule asked for AWQ but that were packed RTN
    fallback: Vec<(String, String)>,
    /// one report per searched/explicit fold group (what `awq-search` prints)
    reports: Vec<FoldGroupReport>,
}

/// What the fold plan decided for one group — the converter's own record
/// of the search, reported by `basert awq-search` so a prober can price
/// the AWQ cell at exactly the alpha the producer will apply.
struct FoldGroupReport {
    kind: &'static str,
    layer: usize,
    /// AWQ-marked, quantized members that were searched
    members: Vec<String>,
    /// every tensor whose columns receive `s` (quantized or carried)
    consumers: Vec<String>,
    /// where `1/s` goes: the norm (gamma) or up_proj (rows)
    upstream: String,
    alpha: f32,
    /// weighted reconstruction MSE at `alpha` (NaN when explicit)
    mse: f32,
    /// `(alpha, weighted mse)` over the grid; empty when explicit
    curve: Vec<(f32, f32)>,
    explicit: bool,
    /// "meansq" (sidecar E[x²]) or "absmax2"
    weight: &'static str,
}

impl FoldPlan {
    fn is_empty(&self) -> bool {
        self.alpha.is_empty()
    }
}

/// The fold groups the architecture's mapper declares over a checkpoint's
/// canonical tensors (PIPELINE_V3 §4.8): the only source of folds, for
/// `basert inventory` and for the fold plan alike. An arch without a
/// declaring mapper (the synthetic bundle) has none.
fn declared_fold_groups(
    arch: &str,
    tensors: &[(String, Vec<u64>)],
    config: &base_arch::ArchConfig,
) -> Vec<base_arch::decl::FoldGroup> {
    match base_arch::declaring_mapper(arch) {
        Some(m) => m.fold_groups(tensors, config),
        None => Vec::new(),
    }
}

/// Tie a per-channel statistic across the repeats of a `period`-wide
/// gain: a gamma fold whose norm gain is narrower than its consumer's
/// input (Qwen3.5's Gated-DeltaNet output norm — one `head_dim` gain
/// applied to every head) needs one `s` per gain entry, so every channel
/// takes the max over the heads that share it.
fn periodic_tile_max(v: &[f32], period: usize) -> Vec<f32> {
    let mut m = vec![0f32; period];
    for (i, &x) in v.iter().enumerate() {
        m[i % period] = m[i % period].max(x);
    }
    (0..v.len()).map(|i| m[i % period]).collect()
}

/// Build the fold plan: which tensors get AWQ, with which shared scale
/// vector, and where the inverse goes. Reads the AWQ-marked members'
/// f32 weights once here (they are read again in the main loop; the
/// search needs the whole group before any member is packed).
/// A fold-group member's weights for the alpha search: borrowed from the
/// source mmap (bf16/f16, no copy) or upcast to f32 when the provider
/// cannot expose plain bytes.
enum MemberStore<'a> {
    Raw(base_awq::MemberData<'a>),
    Owned(Vec<f32>),
}

impl MemberStore<'_> {
    fn data(&self) -> base_awq::MemberData<'_> {
        match self {
            MemberStore::Raw(r) => *r,
            MemberStore::Owned(v) => base_awq::MemberData::F32(v.as_slice()),
        }
    }
}

/// A 1-D companion of a folded tensor takes the fold's `1/s` too: the
/// `.bias` of a projection whose rows are scaled (y = W x + b becomes
/// (W/s) x + b/s, so the consumer's `·s` reproduces y exactly) and the
/// `.bias` of a norm whose gamma is scaled. Qwen2-style attention biases
/// q/k/v, so an o_proj fold that scaled v's rows alone would change the
/// full-precision function before quantization. `weight` is the canonical
/// `.weight` name; its `.bias` sibling is recorded when the checkpoint has
/// one, and a sibling of the wrong length refuses the fold.
fn fold_companion_bias(
    plan: &mut FoldPlan,
    by_canon: &std::collections::HashMap<&str, (&str, Vec<u64>)>,
    weight: &str,
    inverse: &[f32],
) -> Result<()> {
    let Some(stem) = weight.strip_suffix(".weight") else {
        return Ok(());
    };
    let bias = format!("{stem}.bias");
    let Some((_, shape)) = by_canon.get(bias.as_str()) else {
        return Ok(());
    };
    if shape.len() != 1 || shape[0] as usize != inverse.len() {
        bail!(
            "AWQ fold: {bias} has shape {shape:?} but the row scale of {weight} has {} entries",
            inverse.len()
        );
    }
    plan.gamma_scale.insert(bias, inverse.to_vec());
    Ok(())
}

/// The AWQ fold on a fused 3-D expert tensor `[E, N, K]` (see
/// `moe_down_fold` / the `moe` group): `row_scale` holds `E·N` factors,
/// `col_scale` either `K` (shared by every expert) or `E·K`.
fn apply_expert_fold(
    f32s: &mut [f32],
    shape: &[u64],
    fold: &FoldPlan,
    canonical: &str,
) -> Result<()> {
    let (e_n, n, k) = (shape[0] as usize, shape[1] as usize, shape[2] as usize);
    if let Some(r) = fold.row_scale.get(canonical) {
        if r.len() != e_n * n {
            bail!(
                "{canonical}: fold row scale has {} factors, want E·N = {}",
                r.len(),
                e_n * n
            );
        }
        base_awq::scale_rows_in_place(f32s, k, r);
    }
    if let Some(sc) = fold.col_scale.get(canonical) {
        if sc.len() == k {
            base_awq::scale_columns_in_place(f32s, k, sc);
        } else if sc.len() == e_n * k {
            for (slab, s_e) in f32s.chunks_mut(n * k).zip(sc.chunks(k)) {
                base_awq::scale_columns_in_place(slab, k, s_e);
            }
        } else {
            bail!(
                "{canonical}: fold column scale has {} factors, want K = {k} or E·K = {}",
                sc.len(),
                e_n * k
            );
        }
    }
    Ok(())
}

fn build_awq_fold_plan(
    ctx: &QuantContext,
    mapped: &[(String, String)],
    provider: &dyn TensorProvider,
    config: &base_arch::ArchConfig,
    arch: &str,
) -> Result<FoldPlan> {
    use base_arch::decl::{FoldKind, FoldTile, UpstreamRows};
    use base_format::TensorDtype;
    use base_quant::QuantAlgo;
    use std::collections::{BTreeMap, HashMap};

    let mut plan = FoldPlan::default();
    let (Some(profile), Some(sidecar)) = (&ctx.profile, &ctx.awq_profile) else {
        return Ok(plan);
    };
    if ctx.imatrix {
        // --imatrix fits each group under the sidecar's activation weights
        // on the ORIGINAL weights; folding s in first would weight the wrong
        // magnitudes. imatrix keeps its precedence over AWQ.
        eprintln!("  awq:     --imatrix set — AWQ fold disabled (imatrix takes precedence)");
        return Ok(plan);
    }

    // canonical → (source name, shape)
    let mut by_canon: HashMap<&str, (&str, Vec<u64>)> = HashMap::new();
    for (src, canon) in mapped {
        by_canon.insert(canon.as_str(), (src.as_str(), provider.source_shape(src)?));
    }

    // The mapper's declared groups (§4.8) — the same list `basert
    // inventory` reports — and which group each consumer belongs to.
    let tensors: Vec<(String, Vec<u64>)> = mapped
        .iter()
        .map(|(_, c)| (c.clone(), by_canon[c.as_str()].1.clone()))
        .collect();
    let declared = declared_fold_groups(arch, &tensors, config);
    let mut group_of: HashMap<&str, usize> = HashMap::new();
    for (i, g) in declared.iter().enumerate() {
        for c in &g.consumers {
            group_of.entry(c.as_str()).or_insert(i);
        }
    }

    // AWQ-requested quantized 2-D tensors (and fused 3-D MoE experts),
    // grouped by their declared fold group, in declaration order.
    let mut groups: BTreeMap<usize, Vec<String>> = BTreeMap::new();
    for (_, canon) in mapped {
        let (_, shape) = &by_canon[canon.as_str()];
        if shape.len() < 2 {
            continue;
        }
        let Some(resolved) = profile.resolve(canon) else {
            continue;
        };
        if resolved.algo != QuantAlgo::Awq {
            continue;
        }
        let quant = matches!(
            resolved.dtype,
            TensorDtype::BaseQ2
                | TensorDtype::BaseQ3
                | TensorDtype::BaseQ4
                | TensorDtype::BaseQ5
                | TensorDtype::BaseQ6
                | TensorDtype::BaseQ8
        );
        if !quant {
            plan.fallback
                .push((canon.clone(), "rule dtype is not a canonical quant".into()));
            continue;
        }
        match group_of.get(canon.as_str()) {
            Some(&gi) => groups.entry(gi).or_default().push(canon.clone()),
            None => plan
                .fallback
                .push((canon.clone(), "no fold path for this tensor's input".into())),
        }
    }
    if groups.is_empty() {
        return Ok(plan);
    }

    let mut n_groups = 0usize;
    let mut groups_with_meansq = 0usize;
    let mut groups_explicit = 0usize;
    let mut alpha_hist: BTreeMap<String, usize> = BTreeMap::new();
    let mut disagreements = 0usize;
    let mut raw_members = 0usize;
    let tensor_set = base_arch::decl::TensorSet::new(&tensors);
    for (gi, requested) in &groups {
        let g = &declared[*gi];
        let kind = g.kind;
        let layer = g.layer.unwrap_or(0);
        let refuse = |plan: &mut FoldPlan, why: String| {
            for c in requested {
                plan.fallback.push((c.clone(), why.clone()));
            }
        };
        if !g.foldable {
            let why = g
                .refusal
                .clone()
                .unwrap_or_else(|| format!("{kind} fold declared not foldable"));
            refuse(&mut plan, why);
            continue;
        }
        // ── resolve the group's structure ─────────────────────────────
        // A rows fold whose consumer is a fused 3-D expert stack: one s per
        // expert, from the expert's own statistics.
        if g.fold == FoldKind::Rows && by_canon[requested[0].as_str()].1.len() == 3 {
            moe_down_fold(
                ctx,
                &mut plan,
                kind,
                layer,
                &requested[0],
                &g.upstream,
                g.upstream_rows,
                &by_canon,
                provider,
                &mut raw_members,
            )?;
            if let Some(a) = plan.alpha.get(&requested[0]) {
                *alpha_hist.entry(format!("{a:.2}")).or_default() += 1;
                n_groups += 1;
            }
            continue;
        }
        // the group's tiling and in_features, from the shapes (base_arch::decl::fold_tile — the
        // same derivation `basert inventory` writes as the group's `tile`)
        let (tile, width) = match base_arch::decl::fold_tile(g, &tensor_set, config) {
            Ok(x) => x,
            Err(why) => {
                refuse(&mut plan, why);
                continue;
            }
        };

        // ── absmax + weights for the AWQ-marked members ───────────────
        let mut abs_vecs: Vec<&[f32]> = Vec::new();
        let mut msq_vecs: Vec<&[f32]> = Vec::new();
        let mut members: Vec<(String, MemberStore, base_quant::ResolvedQuant)> = Vec::new();
        for canon in requested {
            let Some(absmax) = sidecar.absmax(canon) else {
                plan.fallback
                    .push((canon.clone(), "sidecar has no absmax for it".into()));
                continue;
            };
            if absmax.len() != width {
                plan.fallback.push((
                    canon.clone(),
                    format!("sidecar absmax len {} != in_features {width}", absmax.len()),
                ));
                continue;
            }
            let resolved = profile.resolve_or_err(canon)?;
            if width % resolved.group_size as usize != 0 {
                plan.fallback.push((
                    canon.clone(),
                    format!(
                        "in_features {width} % gs {} != 0 (packs bf16)",
                        resolved.group_size
                    ),
                ));
                continue;
            }
            abs_vecs.push(absmax);
            if let Some(m) = sidecar.meansq(canon) {
                if m.len() == width {
                    msq_vecs.push(m);
                }
            }
            let src = by_canon[canon.as_str()].0;
            // Search off the source's own bf16/f16 bytes when it holds the
            // tensor plainly; an f32 copy (2× the bf16 bytes) only for
            // stacked/dequantized sources.
            let store = match provider.raw_rows(src) {
                Some(raw) => {
                    raw_members += 1;
                    MemberStore::Raw(raw)
                }
                None => MemberStore::Owned(
                    provider
                        .to_f32(src)
                        .with_context(|| format!("reading {src} for AWQ search"))?,
                ),
            };
            members.push((canon.clone(), store, resolved));
        }
        if members.is_empty() {
            continue;
        }
        let (mut absmax, agree) = base_awq::merge_absmax(&abs_vecs, 1e-3);
        if !agree {
            disagreements += 1;
        }
        let tile_max = |v: &[f32]| -> Vec<f32> {
            match tile {
                FoldTile::Gqa {
                    heads,
                    kv,
                    head_dim,
                } => gqa_tile_max(v, heads, kv, head_dim),
                FoldTile::Period(period) => periodic_tile_max(v, period),
                FoldTile::Identity => v.to_vec(),
            }
        };
        absmax = tile_max(&absmax);
        let gm: Vec<base_awq::GroupMember> = members
            .iter()
            .map(|(_, w, r)| base_awq::GroupMember {
                weights: w.data(),
                in_features: width,
                bits: r.dtype.bits_per_weight().unwrap(),
                group_size: r.group_size,
                symmetric: r.symmetric,
                scale_dtype: r.scale_dtype,
            })
            .collect();
        // Error weight: E[x²] when every member carries it, else absmax².
        let meansq = if msq_vecs.len() == members.len() {
            let (m, _) = base_awq::merge_absmax(&msq_vecs, 1e-3);
            Some(tile_max(&m))
        } else {
            None
        };
        if meansq.is_some() {
            groups_with_meansq += 1;
        }
        // Explicit alpha from the profile wins over the proxy search. All
        // AWQ members share one s, so they must agree on the value.
        let explicit: Vec<Option<f32>> = members.iter().map(|(_, _, r)| r.awq_alpha).collect();
        let (awq, curve, is_explicit) =
            match explicit_group_alpha(&explicit).with_context(|| {
                format!(
                    "fold group {kind}/layer {layer}: {:?}",
                    members.iter().map(|m| &m.0).collect::<Vec<_>>()
                )
            })? {
                Some(alpha) => {
                    groups_explicit += 1;
                    (
                        base_awq::AwqConfig::plan_for_alpha(&absmax, alpha),
                        Vec::new(),
                        true,
                    )
                }
                None => {
                    let col_weight = base_awq::activation_weights_from(meansq.as_deref(), &absmax);
                    let (plan, curve) =
                        ctx.awq_config
                            .search_group_weighted_curve(&gm, &absmax, &col_weight);
                    (plan, curve, false)
                }
            };
        plan.reports.push(FoldGroupReport {
            kind,
            layer,
            members: members.iter().map(|m| m.0.clone()).collect(),
            consumers: g.consumers.clone(),
            upstream: g.upstream.clone(),
            alpha: awq.alpha,
            mse: awq.mse,
            curve,
            explicit: is_explicit,
            weight: if meansq.is_some() {
                "meansq"
            } else {
                "absmax2"
            },
        });

        // ── record the fold ───────────────────────────────────────────
        match g.fold {
            FoldKind::Rows => {
                let consumer = &g.consumers[0];
                plan.col_scale.insert(consumer.clone(), awq.scales.clone());
                let inv = match tile {
                    // 1/s per v row: the (tied) value of its query-head group
                    FoldTile::Gqa {
                        heads,
                        kv,
                        head_dim: hd,
                    } => {
                        let rep = heads / kv;
                        let mut inv_v = vec![1f32; kv * hd];
                        for grp in 0..kv {
                            for d in 0..hd {
                                inv_v[grp * hd + d] = awq.inverse_scales[(grp * rep) * hd + d];
                            }
                        }
                        inv_v
                    }
                    _ => awq.inverse_scales.clone(),
                };
                debug_assert_eq!(g.upstream_rows, UpstreamRows::All);
                // the upstream's `.bias` (Qwen2-style v_proj) takes 1/s too
                fold_companion_bias(&mut plan, &by_canon, &g.upstream, &inv)?;
                plan.row_scale.insert(g.upstream.clone(), inv);
            }
            FoldKind::Gamma => {
                for c in &g.consumers {
                    plan.col_scale.insert(c.clone(), awq.scales.clone());
                }
                // a tiled s is periodic: the gain takes one period
                let inv = match tile {
                    FoldTile::Period(period) => awq.inverse_scales[..period].to_vec(),
                    _ => awq.inverse_scales.clone(),
                };
                // the norm's `.bias` (same length as its gain) takes 1/s too
                fold_companion_bias(&mut plan, &by_canon, &g.upstream, &inv)?;
                plan.gamma_scale.insert(g.upstream.clone(), inv);
            }
        }
        for (canon, _, _) in &members {
            plan.alpha.insert(canon.clone(), awq.alpha);
        }
        *alpha_hist.entry(format!("{:.2}", awq.alpha)).or_default() += 1;
        n_groups += 1;
    }

    eprintln!(
        "  awq:     {} fold groups ({} with explicit awq_alpha, {} searched with sidecar E[x²], rest searched with absmax²), {} tensors folded, {} requested-but-RTN; alpha histogram {:?}; search streamed off {} source bf16/f16 members ({} upcast to f32), {}",
        n_groups,
        groups_explicit,
        groups_with_meansq,
        plan.alpha.len(),
        plan.fallback.len(),
        alpha_hist,
        raw_members,
        plan.alpha.len().saturating_sub(raw_members),
        if ctx.awq_config.search_rows > 0 {
            format!("{} strided rows per member", ctx.awq_config.search_rows)
        } else {
            "every row".to_string()
        }
    );
    if disagreements > 0 {
        eprintln!(
            "  awq:     warning: {disagreements} group(s) had disagreeing member absmax vectors (used elementwise max)"
        );
    }
    let mut reasons: BTreeMap<&str, usize> = BTreeMap::new();
    for (_, why) in &plan.fallback {
        *reasons.entry(why.as_str()).or_default() += 1;
    }
    for (why, n) in reasons {
        eprintln!("  awq:     RTN fallback ×{n}: {why}");
    }
    Ok(plan)
}

/// The `moe_down` fold of one layer's experts: expert e's down slab
/// `[D, F]` gets its columns scaled by `s_e` and its up rows by `1/s_e` —
/// the second half (rows `[F, 2F)` of `[2F, D]`) of a fused gate_up slab,
/// every row of a split up slab `[F, D]`, as the declared group's
/// `upstream_rows` says — down's input is `act(gate·x) ⊙ (up·x)`, linear
/// in up, so every expert computes the same function. `s_e` comes from
/// the expert's OWN statistics (the sidecar's `per_expert_*`); experts
/// that saw no calibration row keep `s_e = 1`. One alpha serves the
/// layer: the searched curve is the sum of the per-expert curves, each
/// weighted by the expert's activation energy (routed rows × mean E[x²]),
/// i.e. the expected output error.
#[allow(clippy::too_many_arguments)]
fn moe_down_fold(
    ctx: &QuantContext,
    plan: &mut FoldPlan,
    kind: &'static str,
    layer: usize,
    down: &String,
    up: &str,
    upstream_rows: base_arch::decl::UpstreamRows,
    by_canon: &std::collections::HashMap<&str, (&str, Vec<u64>)>,
    provider: &dyn TensorProvider,
    raw_members: &mut usize,
) -> Result<()> {
    use base_arch::decl::UpstreamRows;
    let sidecar = ctx
        .awq_profile
        .as_ref()
        .expect("fold plan runs with a sidecar");
    let profile = ctx.profile.as_ref().expect("fold plan runs with a profile");
    let gu = up.to_string();
    let mut refuse = |why: String| plan.fallback.push((down.clone(), why));
    let (src, down_shape) = &by_canon[down.as_str()];
    let (e_n, d, f) = (
        down_shape[0] as usize,
        down_shape[1] as usize,
        down_shape[2] as usize,
    );
    let Some((_, gu_shape)) = by_canon.get(gu.as_str()) else {
        refuse(format!(
            "{gu} missing; cannot fold 1/s into the experts' up rows"
        ));
        return Ok(());
    };
    // rows per expert of the upstream slab, and where its up rows start
    let (up_n, up_off) = match upstream_rows {
        UpstreamRows::SecondHalf => (2 * f, f),
        UpstreamRows::All => (f, 0),
    };
    if gu_shape.len() != 3
        || gu_shape[0] as usize != e_n
        || gu_shape[1] as usize != up_n
        || gu_shape[2] as usize != d
    {
        refuse(format!(
            "{gu} {gu_shape:?} does not feed {down} {down_shape:?} as [E, {up_n}, D]"
        ));
        return Ok(());
    }
    let Some(absmax) = sidecar.expert_absmax(down) else {
        refuse("sidecar has no per_expert_absmax for it (calibrated without MoE capture)".into());
        return Ok(());
    };
    if absmax.len() != e_n || absmax.iter().any(|v| v.len() != f) {
        refuse(format!("sidecar per_expert_absmax is not [{e_n}][{f}]"));
        return Ok(());
    }
    let meansq = sidecar
        .expert_meansq(down)
        .filter(|m| m.len() == e_n && m.iter().all(|v| v.len() == f));
    let rows: Vec<u64> = match sidecar.expert_rows(down) {
        Some(r) if r.len() == e_n => r.to_vec(),
        _ => absmax
            .iter()
            .map(|v| u64::from(v.iter().any(|&x| x > 0.0)))
            .collect(),
    };
    let resolved = profile.resolve_or_err(down)?;
    if f % resolved.group_size as usize != 0 {
        refuse(format!(
            "in_features {f} % gs {} != 0 (packs bf16)",
            resolved.group_size
        ));
        return Ok(());
    }
    let active: Vec<usize> = (0..e_n).filter(|&e| rows[e] > 0).collect();
    if active.is_empty() {
        refuse("no expert saw a calibration row".into());
        return Ok(());
    }
    let store = match provider.raw_rows(src) {
        Some(raw) => {
            *raw_members += 1;
            MemberStore::Raw(raw)
        }
        None => MemberStore::Owned(
            provider
                .to_f32(src)
                .with_context(|| format!("reading {src} for AWQ search"))?,
        ),
    };
    let data = store.data();
    let (alpha, mse, curve, explicit) = match resolved.awq_alpha {
        Some(a) => (a, f32::NAN, Vec::new(), true),
        None => {
            let grid = &ctx.awq_config.alpha_grid;
            let mut total = vec![0f64; grid.len()];
            let mut wsum = 0f64;
            for &e in &active {
                let msq = meansq.map(|m| m[e].as_slice());
                let energy = match msq {
                    Some(m) => m.iter().map(|&v| v as f64).sum::<f64>() / f as f64,
                    None => {
                        absmax[e]
                            .iter()
                            .map(|&v| (v as f64) * (v as f64))
                            .sum::<f64>()
                            / f as f64
                    }
                };
                let w = rows[e] as f64 * energy.max(1e-30);
                let gm = base_awq::GroupMember {
                    weights: data.slice(e * d * f, d * f),
                    in_features: f,
                    bits: resolved.dtype.bits_per_weight().unwrap(),
                    group_size: resolved.group_size,
                    symmetric: resolved.symmetric,
                    scale_dtype: resolved.scale_dtype,
                };
                let cw = base_awq::activation_weights_from(msq, &absmax[e]);
                let (_, c) = ctx
                    .awq_config
                    .search_group_weighted_curve(&[gm], &absmax[e], &cw);
                for (t, (_, m)) in total.iter_mut().zip(c) {
                    *t += w * m as f64;
                }
                wsum += w;
            }
            let curve: Vec<(f32, f32)> = grid
                .iter()
                .zip(&total)
                .map(|(&a, &t)| (a, (t / wsum) as f32))
                .collect();
            let mut best = (0f32, f32::INFINITY);
            for &(a, m) in &curve {
                if m < best.1 {
                    best = (a, m);
                }
            }
            (best.0, best.1, curve, false)
        }
    };
    // per-expert s_e at the chosen alpha; silent experts stay at 1
    let mut col = vec![1f32; e_n * f];
    let mut row = vec![1f32; e_n * up_n];
    for &e in &active {
        let p = base_awq::AwqConfig::plan_for_alpha(&absmax[e], alpha);
        col[e * f..(e + 1) * f].copy_from_slice(&p.scales);
        row[e * up_n + up_off..e * up_n + up_off + f].copy_from_slice(&p.inverse_scales);
    }
    plan.col_scale.insert(down.clone(), col);
    plan.row_scale.insert(gu.clone(), row);
    plan.alpha.insert(down.clone(), alpha);
    plan.reports.push(FoldGroupReport {
        kind,
        layer,
        members: vec![down.clone()],
        consumers: vec![down.clone()],
        upstream: gu,
        alpha,
        mse,
        curve,
        explicit,
        weight: if meansq.is_some() {
            "meansq"
        } else {
            "absmax2"
        },
    });
    if e_n > active.len() {
        eprintln!(
            "  awq:     layer {layer} moe_down: {} of {e_n} experts saw no calibration row (s = 1)",
            e_n - active.len()
        );
    }
    Ok(())
}

/// Tie a per-channel statistic of an attention output (`heads × hd`)
/// across the query heads that share one kv head: every channel takes
/// the max over its group, so the AWQ scale derived from it is identical
/// for those heads and can be pushed into the shared v row.
fn gqa_tile_max(v: &[f32], heads: usize, kv: usize, hd: usize) -> Vec<f32> {
    let rep = heads / kv;
    let mut out = v.to_vec();
    for g in 0..kv {
        for d in 0..hd {
            let mut m = 0f32;
            for r in 0..rep {
                m = m.max(v[(g * rep + r) * hd + d]);
            }
            for r in 0..rep {
                out[(g * rep + r) * hd + d] = m;
            }
        }
    }
    out
}

#[cfg(test)]
mod gqa_tile_tests {
    use super::gqa_tile_max;

    #[test]
    fn ties_channels_across_a_kv_group() {
        // heads=4, kv=2, hd=2 → groups {0,1} and {2,3}
        let v = [1., 2., 3., 4., 5., 6., 7., 8.];
        let t = gqa_tile_max(&v, 4, 2, 2);
        assert_eq!(t, vec![3., 4., 3., 4., 7., 8., 7., 8.]);
    }
}

/// Resolve the explicit alpha of a fold group: `Ok(None)` when no member
/// carries one (search), `Ok(Some(a))` when every member carries the
/// same value, an error when members disagree or only some carry it.
fn explicit_group_alpha(alphas: &[Option<f32>]) -> Result<Option<f32>> {
    let set: Vec<f32> = alphas.iter().flatten().copied().collect();
    if set.is_empty() {
        return Ok(None);
    }
    if set.len() != alphas.len() {
        bail!("some AWQ members carry awq_alpha and some do not; one shared scale needs one alpha");
    }
    let a0 = set[0];
    if set.iter().any(|&a| (a - a0).abs() > 1e-6) {
        bail!("AWQ members of one fold group disagree on awq_alpha: {set:?}");
    }
    Ok(Some(a0))
}

#[cfg(test)]
mod explicit_alpha_tests {
    use super::explicit_group_alpha;

    #[test]
    fn agreeing_alphas_resolve() {
        assert_eq!(
            explicit_group_alpha(&[Some(0.3), Some(0.3)]).unwrap(),
            Some(0.3)
        );
        assert_eq!(explicit_group_alpha(&[None, None]).unwrap(), None);
        assert_eq!(explicit_group_alpha(&[Some(0.45)]).unwrap(), Some(0.45));
    }

    #[test]
    fn disagreeing_alphas_are_rejected() {
        assert!(explicit_group_alpha(&[Some(0.3), Some(0.4)]).is_err());
        assert!(explicit_group_alpha(&[Some(0.3), None]).is_err());
    }
}

/// An HF checkpoint opened the way `convert` opens it: reader, arch
/// config and canonical arch name.
struct HfSource {
    hf: base_readers::hf::HfDir,
    config: base_arch::ArchConfig,
    canonical_arch: &'static str,
    model_type: String,
    /// The architecture's mapper: the declaring authority for classes
    /// and folds (§4.8).
    mapper: &'static dyn base_arch::HfMapper,
}

/// The checkpoint's tensors outside the main LM bundle, mapped as
/// `convert_hf` routes them: `(source name, canonical name)`.
#[derive(Default)]
struct HfSections {
    /// `header.mmproj.tensors` — a vision / audio tower and its projector.
    mmproj: Vec<(String, String)>,
    /// `header.speculator.tensors` — the MTP head, under `mtp.<name>`.
    speculator: Vec<(String, String)>,
}

fn open_hf_source(input: &std::path::Path) -> Result<HfSource> {
    use base_arch::hf_mapper_for_model_type;
    use base_readers::hf::HfDir;
    let hf = HfDir::open(input)?;
    let model_type = hf
        .model_type()
        .ok_or_else(|| anyhow::anyhow!("config.json missing model_type"))?
        .to_string();
    let mapper = hf_mapper_for_model_type(&model_type)
        .ok_or_else(|| anyhow::anyhow!("HF model_type {:?} not supported yet", model_type))?;
    let config = mapper.config_from_hf(&hf.config)?;
    Ok(HfSource {
        hf,
        config,
        canonical_arch: mapper.canonical_arch(),
        model_type,
        mapper,
    })
}

/// How many tap column blocks a drafter's fused `fc` splits into (the
/// `FcSplitProvider`'s expectation): EAGLE-3 is always three, a block
/// drafter names them in `target_layer_ids`, anything else has no taps.
fn expected_fc_taps(canonical_arch: &str, config: &base_arch::ArchConfig) -> Option<usize> {
    if base_arch::dflash::is_eagle3_arch(canonical_arch) {
        Some(3)
    } else if base_arch::dflash::is_block_drafter_arch(canonical_arch) {
        config
            .extra_config
            .get("target_layer_ids")
            .and_then(|v| v.as_array())
            .map(|a| a.len())
    } else {
        None
    }
}

/// Run `f` over the checkpoint's tensors mapped exactly as `convert_hf`
/// maps them — the same provider chain in the same order (expert
/// stacking, n-gram shard stacking, fused qkv / gate_up splitting, the
/// GLM kv_b split, the fc column split) and the same canonical renames,
/// so the names are the bundle header's names: `mapped` is `(source
/// name, canonical name)` for every tensor that lands in the main bundle
/// — the tied head copy `convert` synthesizes (`plan_tied_lm_head`)
/// included, listed under its embedding's source — `sections` holds the
/// mmproj and speculator tensors, and `provider` reads them as f32.
fn with_hf_mapped<R>(
    input: &std::path::Path,
    f: impl FnOnce(&HfSource, &dyn TensorProvider, &[(String, String)], &HfSections) -> Result<R>,
) -> Result<R> {
    let src = open_hf_source(input)?;
    if src.canonical_arch == "whisper" {
        bail!("whisper checkpoints have no canonical-quant mapping");
    }
    let arch = src.canonical_arch;
    let base = HfTensorProvider { hf: &src.hf };
    let names: Vec<String> = src.hf.tensor_names().map(|s| s.to_string()).collect();
    let stacking = StackingProvider::build(&base, &names);
    let names = stacking.rewritten_names();
    let ngram = NgramStackingProvider::build(&stacking, &names, &src.config)?;
    let names = ngram.rewritten_names();
    let splitting = SplittingProvider::build(&ngram, &names, &src.config)?;
    let names = splitting.rewritten_names();
    let kvb = GlmKvbSplitProvider::build(&splitting, &names, &src.config, arch);
    let names = kvb.rewritten_names();
    let fcs = FcSplitProvider::build(&kvb, &names, arch, expected_fc_taps(arch, &src.config))?;
    let names = fcs.rewritten_names();
    let mut mapped: Vec<(String, String)> = Vec::new();
    let mut sections = HfSections::default();
    for n in &names {
        match to_canonical_name(n, arch) {
            Some(Canonical::Main(c)) => mapped.push((n.clone(), c)),
            Some(Canonical::Mmproj(c)) => sections.mmproj.push((n.clone(), c)),
            Some(Canonical::Speculator(c)) => sections.speculator.push((n.clone(), c)),
            None => {}
        }
    }
    if let TiedHeadPlan::Synthesize { src: embed_src } =
        plan_tied_lm_head(&mapped, src.config.tie_word_embeddings, arch, true)
    {
        mapped.push((embed_src, "lm_head.weight".to_string()));
    }
    f(&src, &fcs, &mapped, &sections)
}

fn parse_cell(spec: &str) -> Result<(u32, u32)> {
    let (b, g) = spec
        .split_once(':')
        .ok_or_else(|| anyhow::anyhow!("--cell wants bits:group_size, got {spec:?}"))?;
    Ok((b.trim().parse()?, g.trim().parse()?))
}

fn cmd_fingerprint(args: FingerprintArgs) -> Result<()> {
    let hf = base_readers::hf::HfDir::open(&args.input)?;
    println!("{}", hf_inventory_fingerprint(&hf));
    Ok(())
}

fn cmd_awq_search(args: AwqSearchArgs) -> Result<()> {
    let (bits, gs) = parse_cell(&args.cell)?;
    if ![2, 3, 4, 5, 6, 8].contains(&bits) {
        bail!("--cell bits must be one of 2,3,4,5,6,8 (got {bits})");
    }
    let groups: Vec<Vec<String>> = args
        .tensors
        .split(';')
        .map(|g| {
            g.split(',')
                .map(|t| t.trim().to_string())
                .filter(|t| !t.is_empty())
                .collect::<Vec<_>>()
        })
        .filter(|g: &Vec<String>| !g.is_empty())
        .collect();
    if groups.is_empty() {
        bail!("--tensors names no tensor");
    }
    // A profile that marks exactly the requested tensors AWQ at the cell;
    // the fold plan then does what `convert` would do for that recipe.
    let mut rules: Vec<serde_json::Value> = Vec::new();
    for t in groups.iter().flatten() {
        let mut r = serde_json::json!({
            "pattern": t, "dtype": format!("base_q{bits}"), "group_size": gs,
            "scale_dtype": args.scale_dtype, "algo": "awq",
        });
        if args.symmetric {
            r["symmetric"] = serde_json::Value::Bool(true);
        }
        rules.push(r);
    }
    rules.push(serde_json::json!({"pattern": "**", "dtype": "f16"}));
    let profile_json = serde_json::json!({
        "name": "awq-search", "arch": "*",
        "calibration": {"method": "awq", "tokens": 0, "dataset": "n/a"},
        "rules": rules,
    });
    let profile = base_quant::QuantProfile::from_json(profile_json.to_string().as_bytes())
        .context("building the search profile")?;
    let sidecar = base_awq::AwqProfile::load(&args.awq_profile)
        .with_context(|| format!("loading AWQ sidecar {}", args.awq_profile.display()))?;
    let ctx = QuantContext {
        profile: Some(profile),
        awq_profile: Some(sidecar),
        awq_config: base_awq::AwqConfig {
            search_rows: args.awq_search_rows,
            ..Default::default()
        },
        target: TargetScheme::BaseQ4,
        allow_quant_from_quant: false,
        kquant_passthrough: false,
        // The search prices cells on the f32 path: no passthrough, no
        // validation pass, no direct write, plain (non-imatrix) RTN.
        q4_passthrough: false,
        quantize_drafter: false,
        keep_drafter_fc_f16: false,
        drafter_tap_reduce: None,
        speculator_lm_head: false,
        mtp_draft_ranking: None,
        mtp_draft_vocab: None,
        synth_tied_head: false,
        mlx_passthrough: false,
        validate: false,
        direct_write: false,
        imatrix: false,
        awq_applied: std::sync::atomic::AtomicUsize::new(0),
        awq_shape_skipped: std::sync::atomic::AtomicUsize::new(0),
        awq_skip_fingerprint: false,
        overlay: None,
        store: StorePolicy::default(),
        activations: None,
        created: None,
    };
    let report = with_hf_mapped(&args.input, |src, provider, mapped, _sections| {
        let fp = hf_inventory_fingerprint(&src.hf);
        if !args.no_fingerprint_check {
            ctx.awq_profile
                .as_ref()
                .unwrap()
                .check_fingerprint(&fp)
                .context("AWQ sidecar does not belong to this checkpoint")?;
        }
        let known: std::collections::HashSet<&str> =
            mapped.iter().map(|(_, c)| c.as_str()).collect();
        for t in groups.iter().flatten() {
            if !known.contains(t.as_str()) {
                bail!("{t} is not a canonical tensor of this checkpoint (see `basert inventory`)");
            }
        }
        let plan = build_awq_fold_plan(&ctx, mapped, provider, &src.config, src.canonical_arch)?;
        let groups_json: Vec<serde_json::Value> = plan
            .reports
            .iter()
            .map(|r| {
                serde_json::json!({
                    "kind": r.kind, "layer": r.layer, "members": r.members,
                    "consumers": r.consumers, "upstream": r.upstream,
                    "alpha": r.alpha,
                    "mse": if r.mse.is_nan() { serde_json::Value::Null } else { serde_json::json!(r.mse) },
                    "curve": r.curve.iter().map(|(a, m)| serde_json::json!([a, m])).collect::<Vec<_>>(),
                    "explicit": r.explicit, "weight": r.weight,
                })
            })
            .collect();
        Ok(serde_json::json!({
            "fingerprint": fp,
            "cell": {"bits": bits, "group_size": gs, "scale_dtype": args.scale_dtype,
                     "symmetric": args.symmetric},
            "alpha_grid": ctx.awq_config.alpha_grid,
            "search_rows": ctx.awq_config.search_rows,
            "alpha": plan.alpha,
            "groups": groups_json,
            "fallback": plan.fallback.iter().map(|(t, why)| serde_json::json!([t, why])).collect::<Vec<_>>(),
        }))
    })?;
    let text = serde_json::to_string_pretty(&report)?;
    match &args.out {
        Some(p) => std::fs::write(p, text).with_context(|| format!("writing {}", p.display()))?,
        None => println!("{text}"),
    }
    Ok(())
}

/// `basert inventory <hf-dir>`: the checkpoint's tensors as `convert`
/// would map them, each with its §4.8 class, and the AWQ fold groups —
/// both exactly as the architecture's mapper declares them (schema 3).
///
/// ```text
/// schema: 3
/// tensors[]:      {source, canonical, shape, dtype, class, section
///                  [, extension]}
///   class:        "linear" | "expert_stack" | "embedding" | "other"
///   extension:    {class, helper, needs} on an `other` tensor the mapper
///                 would declare `class` if `helper` could serve it: a §4.8
///                 extension request (the add record carries it, the bound
///                 does not price it, finish writes TODO_dispatch)
///   section:      "main" | "mmproj" | "speculator" (every bundle section
///                 is listed; the walks never fetch mmproj / speculator
///                 tensors, which the add record marks `unread`)
/// fold_groups[]:  {layer, kind, consumers, upstream, fold, foldable, tile}
///   tile:         how one s per upstream channel lands on the consumers'
///                 input columns, as the fold plan derives it from the
///                 shapes (base_arch::decl::fold_tile): null (one channel
///                 per column), {"gqa": [heads, kv, head_dim]} (an o_proj:
///                 column (h, d) takes v row (h / (heads/kv), d)) or
///                 {"period": n} (an n-wide gain in front of a wider input,
///                 every repeat takes the whole s). The fold probe applies
///                 it; nothing downstream infers a tiling from the kind.
///   refusal:      why `foldable` is false — the mapper's declaration, or
///                 shapes that do not fold as declared (then the plan's
///                 RTN fallback reason)
///   fold "gamma": + gamma_shift (0|1): the runtime uses the STORED gain g
///                 as (1+g), so a probe that rescales the stored gain writes
///                 (1+g)/s − 1 (1) or g/s (0). The converter bakes every
///                 mapper's norm_shift into the stored gain and the engines
///                 run the plain rmsnorm on it, so this is 0 for the bundles
///                 it writes; + norm_shift (when nonzero): the shift baked
///                 into the stored gain, informational
///   fold "rows":  + upstream_rows ("all" | "second_half"): the rows of
///                 `upstream` that absorb 1/s — every row of a plain
///                 up_proj / v_proj / split up stack, the second half of
///                 each expert's [E, 2F, K] fused gate_up slab
/// ```
///
/// The tied head copy `convert` synthesizes is listed like any tensor
/// (`lm_head.weight`, class `linear`, source = the embedding's); where the
/// runtime never reads a head (Gemma 3 / 4) the one table is `embedding`.
/// Every fold consumer is `linear` or `expert_stack` — the inventory
/// refuses a mapper that declares otherwise, as the add check would.
fn cmd_inventory(args: InventoryArgs) -> Result<()> {
    use base_arch::decl::FoldKind;
    let report = with_hf_mapped(&args.input, |src, provider, mapped, sections| {
        let mapper = src.mapper;
        let dtype_of = |s: &str| {
            src.hf
                .tensor_info(s)
                .map(|i| format!("{:?}", i.dtype).to_uppercase())
                .unwrap_or_else(|| "virtual".into())
        };
        let mut tensors: Vec<serde_json::Value> = Vec::new();
        let mut main: Vec<(String, Vec<u64>)> = Vec::new();
        let mut classes: std::collections::BTreeMap<&str, base_arch::decl::TensorClass> =
            std::collections::BTreeMap::new();
        for (s, c) in mapped {
            let shape = provider.source_shape(s)?;
            let class = mapper.tensor_class(c, &shape);
            let mut t = serde_json::json!({
                "source": s, "canonical": c, "shape": shape, "dtype": dtype_of(s),
                "class": class.as_str(), "section": "main",
            });
            // A vendor-quantized source: its format and every checkpoint
            // tensor it consumes (a stack's experts included).
            if let Some(v) = provider.vendor(s) {
                t["source_format"] = serde_json::json!(v.format.name());
                if let Some(f) = v.flavour {
                    t["flavour"] = serde_json::json!(f.name());
                }
                t["sources"] = serde_json::json!(v.sources);
            }
            if let Some(ext) = mapper.dispatch_extension(c, &shape) {
                // §4.8: a request is for an `other` tensor and names a quantizable class
                if class != base_arch::decl::TensorClass::Other {
                    bail!(
                        "{} mapper declares an extension request on {c}, which is class {} — a request is for an `other` tensor",
                        src.canonical_arch, class.as_str()
                    );
                }
                let Some(helper) = ext.class.helper() else {
                    bail!("{} mapper declares an extension request on {c} with class `other` — name the class the helper would serve", src.canonical_arch);
                };
                t["extension"] = serde_json::json!({"class": ext.class.as_str(), "helper": helper, "needs": ext.needs});
            }
            tensors.push(t);
            classes.insert(c.as_str(), class);
            main.push((c.clone(), shape));
        }
        for (s, c) in &sections.mmproj {
            let shape = provider.source_shape(s)?;
            tensors.push(serde_json::json!({
                "source": s, "canonical": c, "shape": shape, "dtype": dtype_of(s),
                "class": mapper.mmproj_class(c, &shape).as_str(), "section": "mmproj",
            }));
        }
        for (s, c) in &sections.speculator {
            let shape = provider.source_shape(s)?;
            tensors.push(serde_json::json!({
                "source": s, "canonical": c, "shape": shape, "dtype": dtype_of(s),
                "class": mapper.speculator_class(c, &shape).as_str(), "section": "speculator",
            }));
        }
        let groups = mapper.fold_groups(&main, &src.config);
        for g in &groups {
            for c in &g.consumers {
                match classes.get(c.as_str()) {
                    Some(k) if k.may_consume_fold() => {}
                    Some(k) => bail!(
                        "{} mapper declares fold {}/layer {:?} with consumer {c} of class {} — a fold may list only linear / expert_stack consumers (§4.8)",
                        src.canonical_arch, g.kind, g.layer, k.as_str()
                    ),
                    None => bail!(
                        "{} mapper declares fold {}/layer {:?} with consumer {c}, which the checkpoint does not carry",
                        src.canonical_arch, g.kind, g.layer
                    ),
                }
            }
        }
        // the group's tiling as the fold plan derives it (§4.8: the probe reads it, nothing downstream
        // infers it); shapes that do not fold as declared make the group unfoldable with the plan's reason
        let tensor_set = base_arch::decl::TensorSet::new(&main);
        let fold_groups: Vec<serde_json::Value> = groups
            .iter()
            .map(|g| {
                let (tile, foldable, refusal) = if !g.foldable {
                    (serde_json::Value::Null, false, g.refusal.clone())
                } else {
                    match base_arch::decl::fold_tile(g, &tensor_set, &src.config) {
                        Ok((t, _)) => (t.to_json(), true, None),
                        Err(why) => (serde_json::Value::Null, false, Some(why)),
                    }
                };
                let mut v = serde_json::json!({
                    "layer": g.layer,
                    "kind": g.kind, "consumers": g.consumers,
                    "upstream": g.upstream,
                    "fold": g.fold.as_str(),
                    "foldable": foldable,
                    "tile": tile,
                });
                if let Some(why) = refusal {
                    v["refusal"] = serde_json::json!(why);
                }
                match g.fold {
                    FoldKind::Gamma => {
                        v["gamma_shift"] = serde_json::json!(u8::from(g.gamma_shift));
                        if g.baked_shift != 0.0 {
                            v["norm_shift"] = serde_json::json!(g.baked_shift);
                        }
                    }
                    FoldKind::Rows => {
                        v["upstream_rows"] = serde_json::json!(g.upstream_rows.as_str());
                    }
                }
                v
            })
            .collect();
        Ok(serde_json::json!({
            "schema": 3,
            "model_type": src.model_type,
            "arch": src.canonical_arch,
            "fingerprint": hf_inventory_fingerprint(&src.hf),
            "config": {
                "hidden_size": src.config.hidden_size,
                "num_hidden_layers": src.config.num_hidden_layers,
                "num_attention_heads": src.config.num_attention_heads,
                "num_kv_heads": src.config.num_kv_heads,
                "head_dim": src.config.head_dim,
                "tie_word_embeddings": src.config.tie_word_embeddings,
            },
            "tensors": tensors,
            "fold_groups": fold_groups,
        }))
    })?;
    let text = serde_json::to_string_pretty(&report)?;
    match &args.out {
        Some(p) => std::fs::write(p, text).with_context(|| format!("writing {}", p.display()))?,
        None => println!("{text}"),
    }
    Ok(())
}

/// Inventory fingerprint of an HF safetensors source — the string an AWQ
/// sidecar's `source_fingerprint` must carry (contract documented in
/// base-awq `sidecar.rs`).
fn hf_inventory_fingerprint(hf: &base_readers::hf::HfDir) -> String {
    use sha2::{Digest, Sha256};
    let mut names: Vec<&str> = hf.tensor_names().collect();
    names.sort_unstable();
    let mut h = Sha256::new();
    for n in names {
        let Some(info) = hf.tensor_info(n) else {
            continue;
        };
        let dims: Vec<String> = info.shape.iter().map(|d| d.to_string()).collect();
        h.update(
            format!(
                "{n}\t{}\t{}\n",
                dims.join(","),
                format!("{:?}", info.dtype).to_uppercase()
            )
            .as_bytes(),
        );
    }
    format!("inv-sha256:{:x}", h.finalize())
}

fn cmd_sign(args: SignArgs) -> Result<()> {
    let key_bytes =
        std::fs::read(&args.key).with_context(|| format!("reading key {:?}", args.key))?;
    let key = base_sign::signing_key_from_bytes(&key_bytes)?;
    base_sign::sign_base_file(&args.input, &args.output, &key, &args.key_id)?;
    eprintln!("signed -> {}", args.output.display());
    Ok(())
}

fn cmd_verify(args: VerifyArgs) -> Result<()> {
    use ed25519_dalek::VerifyingKey;
    let bytes =
        std::fs::read(&args.pubkey).with_context(|| format!("reading pubkey {:?}", args.pubkey))?;
    if bytes.len() != 32 {
        bail!("ed25519 public key must be 32 bytes, got {}", bytes.len());
    }
    let mut arr = [0u8; 32];
    arr.copy_from_slice(&bytes);
    let vk = VerifyingKey::from_bytes(&arr).context("parsing pubkey")?;
    base_sign::verify_base_file(&args.input, &vk)?;
    eprintln!("OK — {} verifies", args.input.display());
    Ok(())
}

fn cmd_inspect(args: InspectArgs) -> Result<()> {
    use base_format::BaseReader;
    let reader = BaseReader::open(&args.input)?;
    let h = reader.header();
    println!("arch:          {}", h.arch);
    println!("quant_scheme:  {:?}", h.quant_scheme);
    println!("min_hw:        {}", h.min_hw);
    println!("base_rt:       {}", h.base_rt_version);
    println!("created:       {}", h.created);
    println!("flags:         {:?}", h.flags);
    println!("n_layers:      {}", h.layers.len());
    println!("n_tensors:     {}", h.tensors.len());
    println!("signed:        {}", h.sig.is_some());

    // Flat converter-derived metadata (whisper.* token ids, lora.*, …).
    if !h.metadata.is_empty() {
        println!("metadata:");
        for (k, v) in h.metadata.iter() {
            println!("  {k} = {v}");
        }
    }

    let mut total: u64 = 0;
    for t in h.tensors.iter() {
        total += t.length;
    }
    println!("weights bytes: {}", total);

    // Per-dtype tensor breakdown (count + bytes) — quick audit that a
    // quant profile routed the right tensors (e.g. whisper: linears
    // base_q8/base_q4, everything else f16).
    let mut by_dtype: std::collections::BTreeMap<String, (usize, u64)> =
        std::collections::BTreeMap::new();
    for t in h.tensors.iter() {
        let e = by_dtype.entry(format!("{:?}", t.dtype)).or_default();
        e.0 += 1;
        e.1 += t.length;
    }
    println!("dtypes:");
    for (dtype, (count, bytes)) in &by_dtype {
        println!("  {dtype:<8} {count:4} tensors  {bytes:>12} bytes");
    }

    if let Some(spec) = &h.speculator {
        println!(
            "speculator:    {} ({} tensors)",
            spec.arch,
            spec.tensors.len()
        );
        for (k, v) in &spec.config {
            println!("  {k} = {v}");
        }
        let spec_bytes: u64 = spec.tensors.iter().map(|t| t.length).sum();
        println!("  bytes = {spec_bytes}");
    }
    let slots = reader.slots()?;
    println!("n_slots:       {}", slots.len());
    for s in &slots {
        println!(
            "  slot kind={:?} raw=0x{:04x} len={}",
            s.kind(),
            s.kind_raw,
            s.payload.len()
        );
    }

    if args.verify_checksums {
        eprintln!("verifying all tensor checksums...");
        // The sub-bundles (mmproj towers, the speculator head) carry
        // checksums from the same writer: verify them too.
        let mut n = 0usize;
        for t in reader.all_entries() {
            reader
                .verify_tensor(&t.name)
                .with_context(|| format!("verifying {:?}", t.name))?;
            n += 1;
        }
        eprintln!("all checksums OK ({n} tensors incl. sub-bundles)");
    }
    Ok(())
}

/// A header's `created` stamp: the `--created` value when one was given
/// (reproducible output), else the time of the run.
pub(crate) fn header_created(fixed: Option<u64>) -> String {
    fixed.map_or_else(chrono_now, |secs| secs.to_string())
}

/// Minimal "current timestamp" without pulling in chrono. ISO 8601 UTC.
pub(crate) fn chrono_now() -> String {
    use std::time::{SystemTime, UNIX_EPOCH};
    let secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    format!("{}", secs) // unix epoch string; real chrono formatting is a post-MVP nicety
}

#[cfg(test)]
mod canonical_name_tests {
    use super::{to_canonical_name, Canonical};

    fn main_canon(name: &str, arch: &str) -> Option<String> {
        match to_canonical_name(name, arch)? {
            Canonical::Main(s) => Some(s),
            Canonical::Mmproj(_) | Canonical::Speculator(_) => None,
        }
    }

    #[test]
    fn gemma4_mtp_head_tensors_take_names_apart_from_the_targets() {
        // The runtime resolves what the sidecar lacks through the target, so
        // the head's own embedding / norm must not take the target's names.
        let a = "gemma4-mtp";
        for (src, want) in [
            ("model.embed_tokens.weight", "output.weight"),
            ("model.norm.weight", "output_norm.weight"),
            ("post_projection.weight", "post_fc.weight"),
            ("fc_embed.weight", "fc_embed.weight"),
            ("fc_hidden.weight", "fc_hidden.weight"),
        ] {
            assert_eq!(main_canon(src, a).as_deref(), Some(want), "{src}");
        }
        // pre_projection is split into fc_embed / fc_hidden before naming;
        // the clustered vocabulary is not read.
        for src in [
            "pre_projection.weight",
            "masked_embedding.centroids.weight",
            "masked_embedding.token_ordering",
        ] {
            assert_eq!(main_canon(src, a), None, "{src}");
        }
        // The layers take the Gemma 4 rules.
        let q = "model.layers.3.self_attn.q_proj.weight";
        assert!(main_canon(q, a).is_some());
        assert_eq!(main_canon(q, a), main_canon(q, "gemma4"));
    }

    #[test]
    fn block_drafter_qk_norm_check_sees_the_mapped_names() {
        // check_block_drafter_qk_norms looks for these exact canonical names;
        // if the drafter mapping renamed them, every sidecar (RedHat's
        // llama-labelled Qwen heads included) would be refused.
        for n in ["q_norm", "k_norm"] {
            let src = format!("layers.3.self_attn.{n}.weight");
            assert_eq!(main_canon(&src, "dflash"), Some(src.clone()));
            assert_eq!(main_canon(&src, "dspark"), Some(src));
        }
    }

    fn mmproj_canon(name: &str, arch: &str) -> Option<String> {
        match to_canonical_name(name, arch)? {
            Canonical::Mmproj(s) => Some(s),
            Canonical::Main(_) | Canonical::Speculator(_) => None,
        }
    }

    fn spec_canon(name: &str, arch: &str) -> Option<String> {
        match to_canonical_name(name, arch)? {
            Canonical::Speculator(s) => Some(s),
            Canonical::Main(_) | Canonical::Mmproj(_) => None,
        }
    }

    // Qwen3.5 / 3.6 (`Qwen3_5ForConditionalGeneration`) wraps the LM under
    // `model.language_model.*`. The Gated-DeltaNet ("linear_attn") tensors
    // have no GGUF analogue, so they must pass through to_canonical_name
    // verbatim (after prefix strip + the standard norm renames) — the
    // runtime reads them under `layers.N.linear_attn.*`. The vision tower
    // (`model.visual.*`, Qwen-VL naming) must route to the mmproj sub-bundle
    // so a text-only bundle keeps it out of the main LM tensor set.
    #[test]
    fn qwen35_hybrid_tensor_canonicalization() {
        // Gated-DeltaNet linear-attention block — verbatim passthrough.
        for (src, want) in [
            (
                "model.language_model.layers.0.linear_attn.in_proj_qkv.weight",
                "layers.0.linear_attn.in_proj_qkv.weight",
            ),
            (
                "model.language_model.layers.0.linear_attn.in_proj_z.weight",
                "layers.0.linear_attn.in_proj_z.weight",
            ),
            (
                "model.language_model.layers.0.linear_attn.in_proj_a.weight",
                "layers.0.linear_attn.in_proj_a.weight",
            ),
            (
                "model.language_model.layers.0.linear_attn.in_proj_b.weight",
                "layers.0.linear_attn.in_proj_b.weight",
            ),
            (
                "model.language_model.layers.0.linear_attn.conv1d.weight",
                "layers.0.linear_attn.conv1d.weight",
            ),
            (
                "model.language_model.layers.0.linear_attn.norm.weight",
                "layers.0.linear_attn.norm.weight",
            ),
            (
                "model.language_model.layers.0.linear_attn.out_proj.weight",
                "layers.0.linear_attn.out_proj.weight",
            ),
            // 1-D params without a `.weight` suffix must survive too.
            (
                "model.language_model.layers.0.linear_attn.A_log",
                "layers.0.linear_attn.A_log",
            ),
            (
                "model.language_model.layers.0.linear_attn.dt_bias",
                "layers.0.linear_attn.dt_bias",
            ),
        ] {
            assert_eq!(
                main_canon(src, "qwen35"),
                Some(want.to_string()),
                "src={src}"
            );
        }

        // Full-attention block: standard Qwen QK-norm + gate passthrough,
        // and the two per-layer norms get the usual HF→canonical renames.
        assert_eq!(
            main_canon(
                "model.language_model.layers.3.self_attn.q_norm.weight",
                "qwen35",
            ),
            Some("layers.3.self_attn.q_norm.weight".to_string()),
        );
        assert_eq!(
            main_canon(
                "model.language_model.layers.3.input_layernorm.weight",
                "qwen35",
            ),
            Some("layers.3.input_norm.weight".to_string()),
        );
        assert_eq!(
            main_canon(
                "model.language_model.layers.3.post_attention_layernorm.weight",
                "qwen35",
            ),
            Some("layers.3.post_attn_norm.weight".to_string()),
        );

        // Top-level final norm + embedding.
        assert_eq!(
            main_canon("model.language_model.norm.weight", "qwen35"),
            Some("final_norm.weight".to_string()),
        );
        assert_eq!(
            main_canon("model.language_model.embed_tokens.weight", "qwen35"),
            Some("embed_tokens.weight".to_string()),
        );

        // Vision tower routes to mmproj (kept out of the main LM tensors).
        assert_eq!(
            mmproj_canon("model.visual.patch_embed.proj.weight", "qwen35"),
            Some("visual.patch_embed.proj.weight".to_string()),
        );
        assert!(main_canon("model.visual.patch_embed.proj.weight", "qwen35").is_none());
    }

    // Qwen3.5 GDN precision policy: the delta-rule recurrence scalars stay
    // f32; the short conv + per-head gate projections escape Q4 to f16; the
    // big projections (in_proj_qkv/z, out_proj) and MLP quantize normally.
    // Verified end-to-end against a real Qwen3.5-2B conversion — under the
    // default profile these three would otherwise be Q4-quantized, which
    // corrupts the linear-attention recurrence.
    #[test]
    fn qwen35_gdn_tensor_precision() {
        use super::{is_gdn_a_log, is_gdn_f16, is_gdn_f32};
        // f32 recurrence scalars.
        assert!(is_gdn_a_log("layers.0.linear_attn.A_log"));
        assert!(is_gdn_f32("layers.0.linear_attn.A_log"));
        assert!(is_gdn_f32("layers.7.linear_attn.dt_bias"));
        assert!(!is_gdn_a_log("layers.0.linear_attn.dt_bias"));
        // f16 conv only; the gate projections are the mapper's `linear`.
        assert!(is_gdn_f16("layers.0.linear_attn.conv1d.weight"));
        assert!(!is_gdn_f16("layers.0.linear_attn.in_proj_a.weight"));
        assert!(!is_gdn_f16("layers.0.linear_attn.in_proj_b.weight"));
        // Big projections, the gate projections + everything else quantize normally (no override).
        for n in [
            "layers.0.linear_attn.in_proj_a.weight",
            "layers.0.linear_attn.in_proj_b.weight",
            "layers.0.linear_attn.in_proj_qkv.weight",
            "layers.0.linear_attn.in_proj_z.weight",
            "layers.0.linear_attn.out_proj.weight",
            "layers.0.linear_attn.norm.weight",
            "layers.0.mlp.gate_proj.weight",
            "layers.3.self_attn.q_proj.weight",
        ] {
            assert!(
                !is_gdn_f32(n) && !is_gdn_f16(n),
                "unexpected override for {n}"
            );
        }
    }

    // MLX Qwen3-MoE: `model.layers.N.mlp.switch_mlp.X_proj.weight`
    // (per-expert stack) must canonicalize to `layers.N.ffn_X_exps.weight`
    // without doubling the `.weight` suffix.
    /// A quantized source hands these to the dequant → f16 path rather
    /// than the quantized transplant (BAS-960: mlx-community keeps the
    /// Qwen3.6-MoE router and shared-expert gate at 8-bit in a 4-bit
    /// checkpoint). The dense FFN gate is not a router.
    #[test]
    fn f16_consumers_are_the_router_shared_gate_and_mla_absorb() {
        for n in [
            "layers.3.mlp.router.weight",
            "layers.3.mlp.gate.weight",
            "layers.3.mlp.shared_expert_gate.weight",
            "layers.3.self_attn.k_b_proj.weight",
            "layers.3.self_attn.v_b_proj.weight",
        ] {
            assert!(super::f16_consumer(n), "{n}");
        }
        for n in [
            "layers.3.mlp.gate_proj.weight",
            "layers.3.ffn_gate_exps.weight",
            "layers.3.mlp.shared_expert.gate_proj.weight",
            "layers.3.mlp.gate.e_score_correction_bias",
            "layers.3.mlp.router.bias",
        ] {
            assert!(!super::f16_consumer(n), "{n}");
        }
    }

    /// Only an MLX source dequantizes them: an NVFP4 source's packed codes
    /// have no f32 reader, so its router stays on the transplant.
    #[test]
    fn only_mlx_sources_dequantize_f16_consumers() {
        let router = "layers.3.mlp.gate.weight";
        assert!(super::dequant_to_f16("mlx_safetensors", true, router));
        assert!(!super::dequant_to_f16("nvfp4_safetensors", true, router));
        assert!(!super::dequant_to_f16("hf_safetensors", true, router));
        assert!(!super::dequant_to_f16("mlx_safetensors", false, router));
        assert!(!super::dequant_to_f16(
            "mlx_safetensors",
            true,
            "layers.3.mlp.gate_proj.weight"
        ));
    }

    #[test]
    fn mlx_qwen3_moe_split_experts_no_double_weight() {
        assert_eq!(
            main_canon("model.layers.5.mlp.switch_mlp.gate_proj.weight", "qwen3"),
            Some("layers.5.ffn_gate_exps.weight".to_string()),
        );
        assert_eq!(
            main_canon("model.layers.5.mlp.switch_mlp.up_proj.weight", "qwen3"),
            Some("layers.5.ffn_up_exps.weight".to_string()),
        );
        assert_eq!(
            main_canon("model.layers.5.mlp.switch_mlp.down_proj.weight", "qwen3"),
            Some("layers.5.ffn_down_exps.weight".to_string()),
        );
    }

    // MLX Gemma 4 MoE: `model.layers.N.experts.switch_glu.X_proj.weight`
    // (no `mlp.` parent). Switch_glu→experts canonicalization plus the
    // .weight-suffix-aware experts rename should produce the canonical
    // ffn_*_exps name.
    #[test]
    fn mlx_gemma4_moe_switch_glu_split_experts() {
        assert_eq!(
            main_canon(
                "model.layers.7.experts.switch_glu.gate_proj.weight",
                "gemma4",
            ),
            Some("layers.7.ffn_gate_exps.weight".to_string()),
        );
        assert_eq!(
            main_canon(
                "model.layers.7.experts.switch_glu.down_proj.weight",
                "gemma4",
            ),
            Some("layers.7.ffn_down_exps.weight".to_string()),
        );
    }

    // GLM 5.2 MLX (mlx-community/GLM-5.2-4bit) — the dedicated glm_dsa
    // rename table must reproduce the GGUF mapper's canonical names.
    #[test]
    fn glm_dsa_mlx_tensor_canonicalization() {
        let c = |n: &str| main_canon(n, "glm_dsa");
        // MoE: stacked experts, router, bias, shared expert (plural → singular).
        assert_eq!(
            c("model.layers.5.mlp.switch_mlp.down_proj.weight").as_deref(),
            Some("layers.5.mlp.experts.down_proj.weight")
        );
        assert_eq!(
            c("model.layers.5.mlp.gate.weight").as_deref(),
            Some("layers.5.mlp.router.weight")
        );
        assert_eq!(
            c("model.layers.5.mlp.gate.e_score_correction_bias").as_deref(),
            Some("layers.5.mlp.gate.e_score_correction_bias")
        );
        assert_eq!(
            c("model.layers.5.mlp.shared_experts.up_proj.weight").as_deref(),
            Some("layers.5.mlp.shared_expert.up_proj.weight")
        );
        // MLA absorb pair: MLX pre-absorbed names → k_b/v_b.
        assert_eq!(
            c("model.layers.5.self_attn.embed_q.weight").as_deref(),
            Some("layers.5.self_attn.k_b_proj.weight")
        );
        assert_eq!(
            c("model.layers.5.self_attn.unembed_out.weight").as_deref(),
            Some("layers.5.self_attn.v_b_proj.weight")
        );
        // Indexer (only the 21 "full" layers carry these).
        assert_eq!(
            c("model.layers.6.self_attn.indexer.wk.weight").as_deref(),
            Some("layers.6.self_attn.indexer.k_proj.weight")
        );
        assert_eq!(
            c("model.layers.6.self_attn.indexer.wq_b.weight").as_deref(),
            Some("layers.6.self_attn.indexer.q_b_proj.weight")
        );
        assert_eq!(
            c("model.layers.6.self_attn.indexer.k_norm.bias").as_deref(),
            Some("layers.6.self_attn.indexer.k_norm.bias")
        );
        assert_eq!(
            c("model.layers.6.self_attn.indexer.weights_proj.weight").as_deref(),
            Some("layers.6.self_attn.indexer.weights_proj.weight")
        );
        // Norms + globals.
        assert_eq!(
            c("model.layers.5.input_layernorm.weight").as_deref(),
            Some("layers.5.input_norm.weight")
        );
        assert_eq!(
            c("model.layers.5.post_attention_layernorm.weight").as_deref(),
            Some("layers.5.post_attn_norm.weight")
        );
        assert_eq!(c("model.norm.weight").as_deref(), Some("final_norm.weight"));
        assert_eq!(c("lm_head.weight").as_deref(), Some("lm_head.weight"));
        assert_eq!(
            c("model.embed_tokens.weight").as_deref(),
            Some("embed_tokens.weight")
        );
        // Already-canonical MLA names pass through untouched.
        assert_eq!(
            c("model.layers.5.self_attn.kv_a_proj_with_mqa.weight").as_deref(),
            Some("layers.5.self_attn.kv_a_proj_with_mqa.weight")
        );
    }

    // HF mainline Gemma 4 26B-A4B uses `model.language_model.layers.N.experts.X_proj`
    // bare (no `.weight` suffix; gate+up are 3D fused into a single tensor).
    #[test]
    fn hf_mainline_gemma4_moe_fused_bare() {
        assert_eq!(
            main_canon(
                "model.language_model.layers.0.experts.gate_up_proj",
                "gemma4",
            ),
            Some("layers.0.ffn_gate_up_exps.weight".to_string()),
        );
        assert_eq!(
            main_canon("model.language_model.layers.0.experts.down_proj", "gemma4"),
            Some("layers.0.ffn_down_exps.weight".to_string()),
        );
    }

    // Qwen3.5/3.6-MoE ships the pre-stacked expert tensors bare under a
    // `.mlp.` parent: `model.language_model.layers.N.mlp.experts.gate_up_proj`.
    // The `.mlp.` prefix must be dropped along with the rename — pre-fix the
    // canonical came out `layers.N.mlp.ffn_gate_up_exps.weight` and the
    // runtime FATALed with missing-tensor at load.
    #[test]
    fn qwen35_moe_fused_bare_mlp_parent() {
        assert_eq!(
            main_canon(
                "model.language_model.layers.7.mlp.experts.gate_up_proj",
                "qwen35moe",
            ),
            Some("layers.7.ffn_gate_up_exps.weight".to_string()),
        );
        assert_eq!(
            main_canon(
                "model.language_model.layers.7.mlp.experts.down_proj",
                "qwen35moe",
            ),
            Some("layers.7.ffn_down_exps.weight".to_string()),
        );
    }

    // The shared-expert path (Qwen2-MoE / some Qwen3 variants) uses
    // Block-drafter sidecars: bare HF names, the qwen3 layer through the
    // main-layer rules, the drafter's own tensors under short canonical names.
    #[test]
    fn block_drafter_names_are_main_tensors() {
        for arch in ["dflash", "dspark"] {
            for (src, want) in [
                ("fc.0.weight", "fc.0.weight"),
                ("fc.4.weight", "fc.4.weight"),
                ("hidden_norm.weight", "hidden_norm.weight"),
                ("norm.weight", "final_norm.weight"),
                ("embed_tokens.weight", "embed_tokens.weight"),
                ("lm_head.weight", "lm_head.weight"),
                ("markov_head.markov_w1.weight", "markov.w1.weight"),
                ("markov_head.markov_w2.weight", "markov.w2.weight"),
                ("confidence_head.proj.bias", "confidence.proj.bias"),
                (
                    "layers.0.self_attn.q_proj.weight",
                    "layers.0.self_attn.q_proj.weight",
                ),
                (
                    "layers.0.self_attn.k_norm.weight",
                    "layers.0.self_attn.k_norm.weight",
                ),
                (
                    "layers.2.input_layernorm.weight",
                    "layers.2.input_norm.weight",
                ),
                (
                    "layers.2.mlp.gate_proj.weight",
                    "layers.2.mlp.gate_proj.weight",
                ),
                // DFlash 2 extras ride along untouched for the runtime that reads them.
                (
                    "layers.1.attention_conv.kernel_projection.weight",
                    "layers.1.attention_conv.kernel_projection.weight",
                ),
            ] {
                assert_eq!(
                    main_canon(src, arch).as_deref(),
                    Some(want),
                    "{arch}: {src}"
                );
            }
            // The fused fc is split before mapping; a leftover is dropped, not written.
            assert!(main_canon("fc.weight", arch).is_none());
        }
    }

    #[test]
    fn eagle3_names_are_main_tensors() {
        for (src, want) in [
            ("fc.0.weight", "fc.0.weight"),
            ("fc.2.weight", "fc.2.weight"),
            ("d2t", "d2t"),
            ("norm.weight", "final_norm.weight"),
            ("lm_head.weight", "lm_head.weight"),
            ("embed_tokens.weight", "embed_tokens.weight"),
            ("midlayer.hidden_norm.weight", "layers.0.hidden_norm.weight"),
            (
                "midlayer.input_layernorm.weight",
                "layers.0.input_norm.weight",
            ),
            (
                "midlayer.self_attn.q_proj_emb.weight",
                "layers.0.self_attn.q_proj_emb.weight",
            ),
            (
                "midlayer.self_attn.k_proj_hid.weight",
                "layers.0.self_attn.k_proj_hid.weight",
            ),
            (
                "midlayer.self_attn.o_proj.weight",
                "layers.0.self_attn.o_proj.weight",
            ),
            (
                "midlayer.mlp.gate_proj.weight",
                "layers.0.mlp.gate_proj.weight",
            ),
        ] {
            assert_eq!(
                main_canon(src, "eagle3").as_deref(),
                Some(want),
                "eagle3: {src}"
            );
        }
        assert!(main_canon("t2d", "eagle3").is_none(), "t2d is derivable");
        assert!(
            main_canon("fc.weight", "eagle3").is_none(),
            "the fused fc is split first"
        );
    }

    // Qwen3.5/3.6/3.8 MTP (multi-token-prediction) head tensors route into
    // the speculator sub-bundle as `mtp.<canonical>`: the decoder layer takes
    // the main-layer canonical forms (so the runtime's per-layer aliases
    // apply under the prefix), the head's own fc / norms keep their names.
    #[test]
    fn qwen35_mtp_tensors_route_to_speculator() {
        for (src, want) in [
            ("mtp.fc.weight", "mtp.fc.weight"),
            ("mtp.fc_embed.weight", "mtp.fc_embed.weight"),
            ("mtp.fc_hidden.weight", "mtp.fc_hidden.weight"),
            ("mtp.norm.weight", "mtp.norm.weight"),
            (
                "mtp.pre_fc_norm_embedding.weight",
                "mtp.pre_fc_norm_embedding.weight",
            ),
            (
                "mtp.pre_fc_norm_hidden.weight",
                "mtp.pre_fc_norm_hidden.weight",
            ),
            (
                "mtp.layers.0.self_attn.q_proj.weight",
                "mtp.layers.0.self_attn.q_proj.weight",
            ),
            // `input_layernorm` takes the main layers' `input_norm` rename.
            (
                "mtp.layers.0.input_layernorm.weight",
                "mtp.layers.0.input_norm.weight",
            ),
            (
                "mtp.layers.0.mlp.experts.gate_up_proj",
                "mtp.layers.0.ffn_gate_up_exps.weight",
            ),
        ] {
            assert_eq!(
                spec_canon(src, "qwen35moe").as_deref(),
                Some(want),
                "speculator route: {src}"
            );
            assert_eq!(
                spec_canon(src, "qwen35").as_deref(),
                Some(want),
                "speculator route: {src}"
            );
            assert!(
                main_canon(src, "qwen35").is_none(),
                "never the main bundle: {src}"
            );
        }
        // Wrapped variants (`model.mtp.*`, VL-style `model.language_model.
        // mtp.*`) route the same way — the route re-applies after wrapper
        // prefix stripping.
        for (src, want) in [
            ("model.mtp.fc.weight", "mtp.fc.weight"),
            (
                "model.mtp.layers.0.mlp.experts.gate_up_proj",
                "mtp.layers.0.ffn_gate_up_exps.weight",
            ),
            ("model.language_model.mtp.fc.weight", "mtp.fc.weight"),
            ("language_model.mtp.norm.weight", "mtp.norm.weight"),
        ] {
            assert_eq!(
                spec_canon(src, "qwen35moe").as_deref(),
                Some(want),
                "wrapped: {src}"
            );
        }
        // Non-qwen35 arches keep their behavior for names that merely start
        // with "mtp" — the route is arch-gated.
        assert!(to_canonical_name("model.layers.0.mlp.gate_proj.weight", "qwen35moe").is_some());
        assert!(spec_canon("mtp.fc.weight", "llama").is_none());
    }

    // `mlp.shared_expert.X_proj.weight`. The experts-rename rules must NOT
    // touch it — shared-expert tensors map through `mlp.shared_expert.*`
    // aliases on the runtime side.
    #[test]
    fn shared_expert_not_rewritten_by_experts_rules() {
        assert_eq!(
            main_canon("model.layers.3.mlp.shared_expert.gate_proj.weight", "qwen3",),
            Some("layers.3.mlp.shared_expert.gate_proj.weight".to_string()),
        );
    }

    // Dense Llama-style FFN (`mlp.gate_proj.weight`, no `experts.` segment)
    // must not be confused with MoE experts.
    #[test]
    fn dense_mlp_not_rewritten_by_experts_rules() {
        assert_eq!(
            main_canon("model.layers.2.mlp.gate_proj.weight", "llama"),
            Some("layers.2.mlp.gate_proj.weight".to_string()),
        );
    }

    // Router naming is preserved on the canonical side: HF `mlp.gate.weight`
    // (Qwen3-MoE) and Gemma 4 `router.proj.weight` both end up at
    // `mlp.router.weight`, which the runtime alias resolves to
    // `ffn_gate_inp.weight`. HF mainline `router.per_expert_scale` becomes
    // `ffn_down_exps.scale` directly.
    #[test]
    fn moe_router_renames() {
        assert_eq!(
            main_canon("model.layers.4.router.proj.weight", "gemma4"),
            Some("layers.4.mlp.router.weight".to_string()),
        );
        assert_eq!(
            main_canon("model.layers.4.router.per_expert_scale", "gemma4"),
            Some("layers.4.ffn_down_exps.scale".to_string()),
        );
        assert_eq!(
            main_canon("model.layers.4.router.scale", "gemma4"),
            Some("layers.4.ffn_gate_inp.scale".to_string()),
        );
    }

    /// nomic-bert HF safetensors use BERT-flavored names (`emb_ln`,
    /// `encoder.layers.N.attn.Wqkv`, `mlp.fc11/fc12/fc2`, `norm1/2`).
    /// Each must land at the same canonical name the GGUF NomicBertMapper
    /// emits so the runtime path is identical for both sources.
    #[test]
    fn nomic_bert_hf_canonical_names() {
        let cases: &[(&str, &str)] = &[
            ("embeddings.word_embeddings.weight", "embed_tokens.weight"),
            (
                "embeddings.token_type_embeddings.weight",
                "token_types.weight",
            ),
            ("emb_ln.weight", "token_embd_norm.weight"),
            ("emb_ln.bias", "token_embd_norm.bias"),
            (
                "encoder.layers.0.attn.Wqkv.weight",
                "layers.0.self_attn.qkv_proj.weight",
            ),
            (
                "encoder.layers.11.attn.out_proj.weight",
                "layers.11.self_attn.o_proj.weight",
            ),
            (
                "encoder.layers.5.mlp.fc11.weight",
                "layers.5.mlp.gate_proj.weight",
            ),
            (
                "encoder.layers.5.mlp.fc12.weight",
                "layers.5.mlp.up_proj.weight",
            ),
            (
                "encoder.layers.5.mlp.fc2.weight",
                "layers.5.mlp.down_proj.weight",
            ),
            (
                "encoder.layers.0.norm1.weight",
                "layers.0.attn_output_norm.weight",
            ),
            (
                "encoder.layers.0.norm1.bias",
                "layers.0.attn_output_norm.bias",
            ),
            (
                "encoder.layers.0.norm2.weight",
                "layers.0.layer_output_norm.weight",
            ),
            (
                "encoder.layers.0.norm2.bias",
                "layers.0.layer_output_norm.bias",
            ),
        ];
        for (src, want) in cases {
            assert_eq!(
                main_canon(src, "nomic-bert"),
                Some(want.to_string()),
                "nomic rename for {src}",
            );
        }
        // Unrecognized sentence-transformers head tensors drop to None.
        assert_eq!(
            main_canon("embeddings.position_embeddings.weight", "nomic-bert"),
            None,
        );
        assert_eq!(
            main_canon("0.auto_model.pooler.dense.weight", "nomic-bert"),
            None
        );
    }
}

#[cfg(test)]
mod stacking_tests {
    use super::{StackingProvider, TensorProvider};
    use anyhow::Result;

    // Mock provider: each per-expert matrix is [out=4, in=2] = 8 elems, all
    // equal to the expert index, so stacking order is checkable.
    struct Mock;
    impl TensorProvider for Mock {
        fn source_shape(&self, _name: &str) -> Result<Vec<u64>> {
            Ok(vec![4, 2])
        }
        fn to_f32(&self, name: &str) -> Result<Vec<f32>> {
            let e: f32 = name
                .split(".mlp.experts.")
                .nth(1)
                .and_then(|s| s.split('.').next())
                .and_then(|s| s.parse().ok())
                .unwrap_or(-1.0);
            Ok(vec![e; 8])
        }
    }

    fn names() -> Vec<String> {
        // experts out of order incl. two-digit index to exercise numeric sort
        let mut v = vec!["model.layers.0.self_attn.q_proj.weight".to_string()];
        for e in [0u32, 1, 10, 2] {
            for p in ["gate", "up", "down"] {
                v.push(format!("model.layers.0.mlp.experts.{e}.{p}_proj.weight"));
            }
        }
        v
    }

    #[test]
    fn hf_per_expert_moe_stacks_into_fused_3d() {
        let mock = Mock;
        let sp = StackingProvider::build(&mock, &names());

        // three fused virtual tensors (gate/up/down), per-expert names consumed
        assert_eq!(sp.stacks.len(), 3);
        let gate = "model.layers.0.mlp.experts.gate_proj.weight";
        assert!(sp.stacks.contains_key(gate));

        // shape becomes [n_experts=4, out=4, in=2]
        assert_eq!(sp.source_shape(gate).unwrap(), vec![4, 4, 2]);

        // stacked in NUMERIC expert order 0,1,2,10 (not lexical 0,1,10,2)
        let d = sp.to_f32(gate).unwrap();
        assert_eq!(d.len(), 32);
        assert_eq!(d[0], 0.0); // expert 0
        assert_eq!(d[8], 1.0); // expert 1
        assert_eq!(d[16], 2.0); // expert 2
        assert_eq!(d[24], 10.0); // expert 10

        // rewritten names: per-expert dropped, attn kept, virtuals added
        let rw = sp.rewritten_names();
        assert!(rw
            .iter()
            .any(|n| n == "model.layers.0.self_attn.q_proj.weight"));
        assert!(rw.iter().any(|n| n == gate));
        assert!(!rw.iter().any(|n| n.contains(".mlp.experts.0.")));
    }

    #[test]
    fn no_experts_is_passthrough() {
        let mock = Mock;
        let plain = vec![
            "model.layers.0.self_attn.q_proj.weight".to_string(),
            "model.embed_tokens.weight".to_string(),
        ];
        let sp = StackingProvider::build(&mock, &plain);
        assert!(sp.stacks.is_empty());
        assert_eq!(sp.rewritten_names(), plain);
    }
}

#[cfg(test)]
mod splitting_tests {
    use super::{SplittingProvider, TensorProvider};
    use anyhow::Result;
    use base_arch::ArchConfig;

    // Mock: qkv_proj is [8, 2], gate_up_proj is [6, 2], anything else [4, 2].
    // Each element encodes its (row, col) as row*10 + col so slices are
    // checkable by output row.
    struct SplitMock;
    impl TensorProvider for SplitMock {
        fn source_shape(&self, name: &str) -> Result<Vec<u64>> {
            if name.ends_with(".self_attn.qkv_proj.weight") {
                Ok(vec![8, 2])
            } else if name.ends_with(".mlp.gate_up_proj.weight") {
                Ok(vec![6, 2])
            } else {
                Ok(vec![4, 2])
            }
        }
        fn to_f32(&self, name: &str) -> Result<Vec<f32>> {
            let s = self.source_shape(name)?;
            let (rows, cols) = (s[0] as usize, s[1] as usize);
            let mut v = Vec::with_capacity(rows * cols);
            for r in 0..rows {
                for c in 0..cols {
                    v.push((r * 10 + c) as f32);
                }
            }
            Ok(v)
        }
    }

    fn phi_config() -> ArchConfig {
        // qkv rows = nq*hd + 2*nkv*hd = 2*2 + 2*(1*2) = 8; gate_up rows = 2*ffn = 6
        ArchConfig {
            head_dim: 2,
            num_attention_heads: 2,
            num_kv_heads: 1,
            intermediate_size: 3,
            ..Default::default()
        }
    }

    #[test]
    fn phi_fused_qkv_and_gate_up_split_by_row() {
        let mock = SplitMock;
        let names = vec![
            "model.layers.0.self_attn.qkv_proj.weight".to_string(),
            "model.layers.0.mlp.gate_up_proj.weight".to_string(),
            "model.layers.0.self_attn.o_proj.weight".to_string(),
        ];
        let sp = SplittingProvider::build(&mock, &names, &phi_config()).unwrap();

        // 5 virtual splits (q/k/v + gate/up); the two fused tensors consumed.
        assert_eq!(sp.splits.len(), 5);
        let q = "model.layers.0.self_attn.q_proj.weight";
        let k = "model.layers.0.self_attn.k_proj.weight";
        let v = "model.layers.0.self_attn.v_proj.weight";
        let g = "model.layers.0.mlp.gate_proj.weight";
        let u = "model.layers.0.mlp.up_proj.weight";

        // sliced shapes: q=[nq*hd,in], k/v=[nkv*hd,in], gate/up=[ffn,in]
        assert_eq!(sp.source_shape(q).unwrap(), vec![4, 2]);
        assert_eq!(sp.source_shape(k).unwrap(), vec![2, 2]);
        assert_eq!(sp.source_shape(v).unwrap(), vec![2, 2]);
        assert_eq!(sp.source_shape(g).unwrap(), vec![3, 2]);
        assert_eq!(sp.source_shape(u).unwrap(), vec![3, 2]);

        // qkv layout = [q rows 0..4 | k rows 4..6 | v rows 6..8]
        assert_eq!(
            sp.to_f32(q).unwrap(),
            vec![0., 1., 10., 11., 20., 21., 30., 31.]
        );
        assert_eq!(sp.to_f32(k).unwrap(), vec![40., 41., 50., 51.]);
        assert_eq!(sp.to_f32(v).unwrap(), vec![60., 61., 70., 71.]);
        // gate_up layout = [gate rows 0..3 | up rows 3..6], gate first
        assert_eq!(sp.to_f32(g).unwrap(), vec![0., 1., 10., 11., 20., 21.]);
        assert_eq!(sp.to_f32(u).unwrap(), vec![30., 31., 40., 41., 50., 51.]);

        // rewritten: fused dropped, o_proj passed through, virtuals present
        let rw = sp.rewritten_names();
        assert!(rw
            .iter()
            .any(|n| n == "model.layers.0.self_attn.o_proj.weight"));
        assert!(rw.iter().any(|n| n == q));
        assert!(!rw.iter().any(|n| n.ends_with("qkv_proj.weight")));
        assert!(!rw.iter().any(|n| n.ends_with("gate_up_proj.weight")));
    }

    #[test]
    fn no_fused_is_passthrough() {
        let mock = SplitMock;
        let plain = vec![
            "model.layers.0.self_attn.q_proj.weight".to_string(),
            "model.embed_tokens.weight".to_string(),
        ];
        let sp = SplittingProvider::build(&mock, &plain, &phi_config()).unwrap();
        assert!(sp.splits.is_empty());
        assert_eq!(sp.rewritten_names(), plain);
    }

    #[test]
    fn mismatched_config_is_rejected() {
        let mock = SplitMock; // qkv_proj is [8, 2]
                              // nq=3 implies q+k+v = 3*2 + 2*(1*2) = 10 ≠ 8 rows → loud error, no garbage.
        let bad = ArchConfig {
            head_dim: 2,
            num_attention_heads: 3,
            num_kv_heads: 1,
            intermediate_size: 3,
            ..Default::default()
        };
        let names = vec!["model.layers.0.self_attn.qkv_proj.weight".to_string()];
        assert!(SplittingProvider::build(&mock, &names, &bad).is_err());
    }
}

/// HF "split-half" rotary q/k row layout -> Meta/GGUF interleaved layout.
/// Per head of HD rows: out[h*HD + 2j + k] = in[h*HD + k*HD/2 + j].
/// Mirrors `convert_hf_to_gguf.py::LlamaModel.permute`. Skipping this for
/// llama-family HF sources keeps attention internally consistent but assigns
/// every rotary dim-pair the wrong trained frequency — long-context
/// retrieval collapses while short prompts still look plausible.
fn rope_permute_rows(f32s: &[f32], rows: usize, cols: usize, n_heads: u32) -> Vec<f32> {
    let hd = rows / n_heads as usize;
    let half = hd / 2;
    let mut out = vec![0f32; f32s.len()];
    for h in 0..n_heads as usize {
        for j in 0..half {
            for k in 0..2usize {
                let dst = h * hd + 2 * j + k;
                let src = h * hd + k * half + j;
                out[dst * cols..(dst + 1) * cols]
                    .copy_from_slice(&f32s[src * cols..(src + 1) * cols]);
            }
        }
    }
    out
}

#[cfg(test)]
mod draft_ranking_tests {
    use super::read_draft_ranking;

    fn ranking(text: &str) -> anyhow::Result<Vec<u32>> {
        let dir = std::env::temp_dir().join(format!("draft-rank-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let p = dir.join(format!("r{}.json", text.len()));
        std::fs::write(&p, text).unwrap();
        let r = read_draft_ranking(&p);
        let _ = std::fs::remove_file(&p);
        r
    }

    #[test]
    fn reads_ranked_ids_in_order() {
        let ids =
            ranking(r#"{"kind":"mtp_draft_ranking","ranked_ids":[13,0,271,248046]}"#).unwrap();
        assert_eq!(ids, vec![13, 0, 271, 248046]);
    }

    /// A repeated id would silently shrink every K the runtime takes.
    #[test]
    fn refuses_duplicates_and_non_ids() {
        assert!(ranking(r#"{"ranked_ids":[5,6,5]}"#).is_err());
        assert!(ranking(r#"{"ranked_ids":[5,-1]}"#).is_err());
        assert!(ranking(r#"{"ranked_ids":[5,1.5]}"#).is_err());
        assert!(ranking(r#"{"ranked_ids":[]}"#).is_err());
        assert!(ranking(r#"{"ids":[1,2]}"#).is_err());
    }
}

#[cfg(test)]
mod rope_permute_tests {
    use super::rope_permute_rows;

    /// 2 heads x HD=4, cols=1: rows tagged h.r — split-half [h0r0,h0r1,h0r2,h0r3]
    /// where (r0,r1) are first-half dims and (r2,r3) second-half. Interleaved
    /// output must pair them as [r0,r2,r1,r3] per head.
    #[test]
    fn split_half_to_interleaved() {
        let input: Vec<f32> = vec![
            0.0, 1.0, 2.0, 3.0, // head 0
            10.0, 11.0, 12.0, 13.0, // head 1
        ];
        let out = rope_permute_rows(&input, 8, 1, 2);
        assert_eq!(out, vec![0.0, 2.0, 1.0, 3.0, 10.0, 12.0, 11.0, 13.0]);
    }

    /// Multi-column rows move as whole rows.
    #[test]
    fn rows_move_whole() {
        let input: Vec<f32> = vec![
            0.0, 0.5, // r0
            1.0, 1.5, // r1
            2.0, 2.5, // r2
            3.0, 3.5, // r3
        ];
        let out = rope_permute_rows(&input, 4, 2, 1);
        assert_eq!(out, vec![0.0, 0.5, 2.0, 2.5, 1.0, 1.5, 3.0, 3.5]);
    }

    /// The permutation is an involution-inverse pair with the GGUF->HF
    /// direction: applying it twice must NOT be identity (it is a genuine
    /// reordering), but it must be a bijection — every input row appears
    /// exactly once.
    #[test]
    fn is_bijection() {
        let rows = 64usize; // one llama-3.2 head
        let input: Vec<f32> = (0..rows).map(|i| i as f32).collect();
        let out = rope_permute_rows(&input, rows, 1, 1);
        let mut seen = out.clone();
        seen.sort_by(|a, b| a.partial_cmp(b).unwrap());
        assert_eq!(seen, input);
        assert_ne!(out, input);
    }
}

#[cfg(test)]
mod gguf_passthrough_tests {
    use super::{
        expert_stack_kquant, kquant_passes_through, kquant_passthrough_entry, rope_permute_rows,
        unconvertible_expert_stack, unpermute_rope_rows,
    };
    use base_readers::gguf::{GgmlType, TensorInfo};

    /// GGUF dimension order: ne[0] is the fastest-varying (in-features)
    /// axis, so `shape = [cols, rows]` for a `[rows, cols]` weight.
    fn info(cols: u64, rows: u64, ty: GgmlType) -> TensorInfo {
        TensorInfo {
            name: "blk.0.attn_q.weight".into(),
            shape: vec![cols, rows],
            ggml_type: ty,
            data_offset: 0,
        }
    }

    fn to_bytes(v: &[f32]) -> Vec<u8> {
        v.iter().flat_map(|f| f.to_le_bytes()).collect()
    }

    /// The un-permute must be the exact inverse of the forward permute the
    /// HF path applies (and that llama.cpp applies on export). Round-trip
    /// on a shape with a real head layout: 4 heads x HD=8, 3 columns.
    #[test]
    fn inverts_the_forward_rope_permute() {
        let (n_heads, hd, cols) = (4u32, 8usize, 3usize);
        let rows = n_heads as usize * hd;
        let original: Vec<f32> = (0..rows * cols).map(|i| i as f32).collect();
        // What llama.cpp would have written into the GGUF.
        let permuted = rope_permute_rows(&original, rows, cols, n_heads);
        assert_ne!(
            permuted, original,
            "forward permute must actually move rows"
        );

        let out = unpermute_rope_rows(
            &info(cols as u64, rows as u64, GgmlType::F32),
            &to_bytes(&permuted),
            n_heads,
        )
        .unwrap();
        assert_eq!(out, to_bytes(&original));
    }

    /// The permutation's only fixed points are rows 0 and HD-1 of each
    /// head — the experimental signature that identified it in the first
    /// place (a dequantized GGUF q/k matched the HF original on exactly
    /// those rows and nowhere else).
    #[test]
    fn fixed_points_are_first_and_last_row_of_each_head() {
        let (n_heads, hd, cols) = (2u32, 8usize, 1usize);
        let rows = n_heads as usize * hd;
        let original: Vec<f32> = (0..rows).map(|i| i as f32).collect();
        let permuted = rope_permute_rows(&original, rows, cols, n_heads);
        for h in 0..n_heads as usize {
            for r in 0..hd {
                let idx = h * hd + r;
                let is_fixed = permuted[idx] == original[idx];
                let should_be_fixed = r == 0 || r == hd - 1;
                assert_eq!(
                    is_fixed, should_be_fixed,
                    "head {h} row {r}: fixed={is_fixed}, expected {should_be_fixed}"
                );
            }
        }
    }

    /// The whole point of doing this on raw bytes: a PACKED k-quant tensor
    /// can be un-permuted without ever being dequantized, because rows are
    /// contiguous whole numbers of super-blocks. 2 heads x HD=4, row =
    /// 512 elements = 2 Q4_K super-blocks = 288 bytes.
    #[test]
    fn reorders_packed_q4k_rows_bit_exactly() {
        let (n_heads, hd) = (2u32, 4usize);
        let rows = n_heads as usize * hd;
        let row_bytes = 2 * 144; // 512 elements / 256 per block x 144 B
                                 // Give every row a distinct byte pattern so a mis-shuffle shows up.
        let src: Vec<u8> = (0..rows)
            .flat_map(|r| std::iter::repeat_n((r as u8) + 1, row_bytes))
            .collect();
        let out =
            unpermute_rope_rows(&info(512, rows as u64, GgmlType::Q4K), &src, n_heads).unwrap();
        assert_eq!(out.len(), src.len());
        // Expected destination rows: dst[h*HD + k*HD/2 + j] = src[h*HD + 2j + k].
        // Head 0 src rows 0,1,2,3 → dst 0,2,1,3.
        let dst_row = |i: usize| out[i * row_bytes] - 1;
        assert_eq!(
            (0..rows).map(dst_row).collect::<Vec<u8>>(),
            vec![0, 2, 1, 3, 4, 6, 5, 7]
        );
        // Every byte within a row must be untouched (no partial-block
        // rewriting, no dequant round trip).
        for r in 0..rows {
            let row = &out[r * row_bytes..(r + 1) * row_bytes];
            assert!(row.iter().all(|&b| b == row[0]), "row {r} was rewritten");
        }
    }

    /// A row that is not a whole number of quant blocks cannot be
    /// reordered in packed form — that must fail loud rather than emit
    /// silently scrambled attention weights.
    #[test]
    fn rejects_rows_that_straddle_blocks() {
        // 100 elements per row is not a multiple of Q4_K's 256.
        let err = unpermute_rope_rows(&info(100, 8, GgmlType::Q4K), &[], 2).unwrap_err();
        let msg = err.to_string();
        assert!(msg.contains("not a multiple"), "unhelpful error: {msg}");
    }

    /// Passthrough entries must describe a self-contained super-block
    /// tensor: no side scale/bias regions, group_size 256, the GGUF
    /// layout tag, and the source ggml code the runtime dispatches on.
    #[test]
    fn passthrough_entry_describes_gguf_super_blocks() {
        use base_format::{ComputeRegion, Layout, TensorDtype};
        for (ty, want_dtype, want_code) in [
            (GgmlType::Q2K, TensorDtype::BaseQ2, 10u32),
            (GgmlType::Q3K, TensorDtype::BaseQ3, 11u32),
            (GgmlType::Q4K, TensorDtype::BaseQ4, 12u32),
            (GgmlType::Q5K, TensorDtype::BaseQ5, 13u32),
            (GgmlType::Q6K, TensorDtype::BaseQ6, 14u32),
            (GgmlType::Iq4Xs, TensorDtype::BaseQ4, 23u32),
            (GgmlType::Iq2Xs, TensorDtype::BaseQ2, 17u32),
            (GgmlType::Iq2S, TensorDtype::BaseQ2, 22u32),
            (GgmlType::Iq3Xxs, TensorDtype::BaseQ3, 18u32),
            (GgmlType::Iq3S, TensorDtype::BaseQ3, 21u32),
        ] {
            let bytes: Vec<u8> = (0..64u8).collect();
            let (entry, data) = kquant_passthrough_entry(
                &info(256, 4, ty),
                &bytes,
                "layers.0.self_attn.q_proj.weight".into(),
                false,
            );
            assert_eq!(data, bytes, "payload must be byte-identical to the source");
            assert_eq!(entry.dtype, want_dtype);
            assert_eq!(entry.source_ggml_type, Some(want_code));
            assert_eq!(entry.layout, Some(Layout::GgufSuper));
            assert_eq!(entry.group_size, Some(256));
            assert_eq!(entry.scale_offset, None);
            assert_eq!(entry.scale_length, None);
            assert_eq!(entry.bias_offset, None);
            assert_eq!(entry.bias_length, None);
            assert_eq!(entry.scale_dtype, None);
            assert_eq!(entry.length, bytes.len() as u64);
            assert_eq!(entry.compute_region, ComputeRegion::Accelerator);
            // Declared [out, in] like every other path, not GGUF's ne order.
            assert_eq!(entry.shape, vec![4, 256]);
        }
    }

    /// MoE expert stacks pass through only in the types the expert GEMM
    /// dispatches (Q4_K, Q5_K, IQ4_XS — `expert_stack_kquant`) and stay off the
    /// passthrough path in every other type; dense and shared-expert weights
    /// of every type still pass through.
    #[test]
    fn expert_stacks_are_not_passed_through() {
        for ty in [
            GgmlType::Q2K,
            GgmlType::Q3K,
            GgmlType::Q4K,
            GgmlType::Q5K,
            GgmlType::Q6K,
            GgmlType::Iq4Xs,
            GgmlType::Iq2Xs,
            GgmlType::Iq2S,
            GgmlType::Iq3Xxs,
            GgmlType::Iq3S,
        ] {
            let expert = expert_stack_kquant(ty);
            assert_eq!(
                expert,
                matches!(ty, GgmlType::Q4K | GgmlType::Q5K | GgmlType::Iq4Xs),
                "{ty:?}"
            );
            for (name, want) in [
                ("blk.0.attn_q.weight", true),
                ("blk.0.ffn_gate_shexp.weight", true),
                ("blk.0.ffn_gate_exps.weight", expert),
                ("blk.0.ffn_up_exps.weight", expert),
                ("blk.0.ffn_down_exps.weight", expert),
                ("blk.0.ffn_gate_up_exps.weight", expert),
            ] {
                let t = TensorInfo {
                    name: name.into(),
                    ..info(256, 4, ty)
                };
                assert_eq!(kquant_passes_through(&t), want, "{ty:?} {name}");
            }
        }
        assert!(!kquant_passes_through(&info(256, 4, GgmlType::F16)));
        assert!(!kquant_passes_through(&info(256, 4, GgmlType::Q8_0)));
    }

    /// A grid i-quant expert stack is refused up front: it cannot pass
    /// through and cannot be dequantized. A dequantizable one (Q4_K) and a
    /// grid i-quant dense weight are not.
    #[test]
    fn grid_iquant_expert_stacks_are_refused() {
        let named = |name: &str, ty: GgmlType| TensorInfo {
            name: name.into(),
            ..info(256, 4, ty)
        };
        let ok = vec![
            named("blk.0.attn_q.weight", GgmlType::Iq2Xs),
            named("blk.0.ffn_gate_exps.weight", GgmlType::Q4K),
        ];
        assert!(unconvertible_expert_stack(&ok).is_none());
        for ty in [
            GgmlType::Iq2Xs,
            GgmlType::Iq2S,
            GgmlType::Iq3Xxs,
            GgmlType::Iq3S,
        ] {
            let mut tensors = ok.clone();
            tensors.push(named("blk.0.ffn_down_exps.weight", ty));
            let found = unconvertible_expert_stack(&tensors).map(|t| t.name.as_str());
            assert_eq!(found, Some("blk.0.ffn_down_exps.weight"), "{ty:?}");
        }
    }

    /// An `embedding`-class tensor keeps the hot GPU-region routing the
    /// re-quantizing path gives it; anything else goes warm.
    #[test]
    fn passthrough_keeps_embedding_routing() {
        use base_format::ComputeRegion;
        let (entry, _) = kquant_passthrough_entry(
            &info(256, 4, GgmlType::Q6K),
            &[0u8; 8],
            "embed_tokens.weight".into(),
            true,
        );
        assert_eq!(entry.compute_region, ComputeRegion::Gpu);
        let (entry, _) = kquant_passthrough_entry(
            &info(256, 4, GgmlType::Q6K),
            &[0u8; 8],
            "layers.0.mlp.up_proj.weight".into(),
            false,
        );
        assert_eq!(entry.compute_region, ComputeRegion::Accelerator);
    }
}

#[cfg(test)]
mod tied_head_tests {
    use super::{
        infer_gguf_tied_embeddings, plan_tied_lm_head, runtime_reads_output_weight, TiedHeadPlan,
    };
    use base_arch::source_mapper_for_gguf;

    fn pairs(v: &[(&str, &str)]) -> Vec<(String, String)> {
        v.iter()
            .map(|(s, c)| (s.to_string(), c.to_string()))
            .collect()
    }

    /// HF-style tied checkpoint: one matrix, no head.
    fn tied_hf() -> Vec<(String, String)> {
        pairs(&[
            ("model.embed_tokens.weight", "embed_tokens.weight"),
            ("model.norm.weight", "final_norm.weight"),
        ])
    }

    // ── GGUF `has_head` inference ──────────────────────────────────────

    #[test]
    fn gguf_with_output_weight_is_untied() {
        let m = source_mapper_for_gguf("llama").unwrap();
        let names = ["token_embd.weight", "output.weight", "output_norm.weight"];
        assert!(!infer_gguf_tied_embeddings(m, false, names.into_iter()));
        // And the mapped list carries the head, so nothing is synthesized
        // even if a caller claimed tied.
        let mapped = pairs(&[
            ("token_embd.weight", "embed_tokens.weight"),
            ("output.weight", "lm_head.weight"),
        ]);
        assert_eq!(
            plan_tied_lm_head(&mapped, true, "llama", true),
            TiedHeadPlan::Nothing
        );
    }

    #[test]
    fn gguf_without_head_is_tied() {
        let m = source_mapper_for_gguf("llama").unwrap();
        let names = [
            "token_embd.weight",
            "output_norm.weight",
            "blk.0.attn_q.weight",
        ];
        assert!(infer_gguf_tied_embeddings(m, false, names.into_iter()));
        let mapped = pairs(&[
            ("token_embd.weight", "embed_tokens.weight"),
            ("output_norm.weight", "final_norm.weight"),
        ]);
        assert_eq!(
            plan_tied_lm_head(&mapped, true, "llama", true),
            TiedHeadPlan::Synthesize {
                src: "token_embd.weight".into()
            }
        );
    }

    #[test]
    fn gguf_config_that_says_tied_stays_tied() {
        let m = source_mapper_for_gguf("qwen3").unwrap();
        let names = ["token_embd.weight", "output.weight"];
        assert!(infer_gguf_tied_embeddings(m, true, names.into_iter()));
    }

    #[test]
    fn nomic_bert_gguf_without_head_is_not_tied() {
        let m = source_mapper_for_gguf("nomic-bert").unwrap();
        let names = [
            "token_embd.weight",
            "token_embd_norm.weight",
            "blk.0.attn_qkv.weight",
        ];
        assert!(!infer_gguf_tied_embeddings(m, false, names.into_iter()));
        assert!(!runtime_reads_output_weight("nomic-bert"));
    }

    // ── plan_tied_lm_head ──────────────────────────────────────────────

    #[test]
    fn hf_checkpoint_that_ties_and_ships_lm_head_is_not_duplicated() {
        let mut mapped = tied_hf();
        mapped.push(("lm_head.weight".into(), "lm_head.weight".into()));
        assert_eq!(
            plan_tied_lm_head(&mapped, true, "llama", true),
            TiedHeadPlan::Nothing
        );
        assert_eq!(
            plan_tied_lm_head(&mapped, true, "qwen", true),
            TiedHeadPlan::Nothing
        );
    }

    #[test]
    fn untied_or_embeddingless_plans_nothing() {
        assert_eq!(
            plan_tied_lm_head(&tied_hf(), false, "llama", true),
            TiedHeadPlan::Nothing
        );
        let no_embed = pairs(&[("model.norm.weight", "final_norm.weight")]);
        assert_eq!(
            plan_tied_lm_head(&no_embed, true, "llama", true),
            TiedHeadPlan::Nothing
        );
    }

    /// The arch gate mirrors the runtime: gemma.cpp / gemma4.cpp select the
    /// logit tensor by arch.tie_embeddings (hardcoded true) and never look
    /// output.weight up, so a synthesized head is dead weight there.
    #[test]
    fn gemma_runtime_never_reads_output_weight() {
        for arch in ["gemma3", "gemma4"] {
            assert!(!runtime_reads_output_weight(arch), "{arch}");
            assert_eq!(
                plan_tied_lm_head(&tied_hf(), true, arch, true),
                TiedHeadPlan::RuntimeIgnoresHead,
                "{arch}"
            );
            // The opt-out flag is moot there; the arch gate reports first.
            assert_eq!(
                plan_tied_lm_head(&tied_hf(), true, arch, false),
                TiedHeadPlan::RuntimeIgnoresHead,
                "{arch}"
            );
        }
        // A hypothetical new gemma variant lands on the same encoders.
        assert!(!runtime_reads_output_weight("gemma5"));
    }

    /// llama.cpp / qwen3_5.cpp prefer output.weight when it resolves;
    /// muse_glimmer.cpp reads it unconditionally.
    #[test]
    fn head_consumers_get_a_synthesized_head() {
        for arch in [
            "llama",
            "qwen",
            "qwen_moe",
            "qwen3_moe",
            "qwen35",
            "qwen35moe",
            "muse_glimmer",
        ] {
            assert!(runtime_reads_output_weight(arch), "{arch}");
            assert_eq!(
                plan_tied_lm_head(&tied_hf(), true, arch, true),
                TiedHeadPlan::Synthesize {
                    src: "model.embed_tokens.weight".into()
                },
                "{arch}"
            );
        }
        // Unknown archs fall through to encode_prefill_llama in the runtime.
        assert!(runtime_reads_output_weight("mistral"));
    }

    #[test]
    fn no_synth_tied_head_opts_out() {
        assert_eq!(
            plan_tied_lm_head(&tied_hf(), true, "llama", false),
            TiedHeadPlan::OptedOut
        );
        assert_eq!(
            plan_tied_lm_head(&tied_hf(), true, "qwen35", false),
            TiedHeadPlan::OptedOut
        );
        // Opt-out never invents a head for an untied model either.
        assert_eq!(
            plan_tied_lm_head(&tied_hf(), false, "llama", false),
            TiedHeadPlan::Nothing
        );
    }
}

#[cfg(test)]
mod row_group_tests {
    use super::{pack_for_target_rows, TargetScheme};
    use base_format::TensorDtype;

    // The runtime's base_qN kernels read K / gs scales per row, so a group may
    // never run across a row end. gemma-4-26B-A4B-it's catalog Q8 was packed
    // before this choice existed: ffn_down_exps (K = 704) and mlp.down_proj
    // (K = 2112) at gs 128, with every row decoding against the wrong scales.
    fn pack(k: usize, rows: usize, target: TargetScheme) -> (base_quant::Packed, TensorDtype) {
        let w: Vec<f32> = (0..rows * k)
            .map(|i| ((i % 97) as f32 - 48.0) / 64.0)
            .collect();
        pack_for_target_rows(&w, target, Some(k), "layers.0.test.weight").unwrap()
    }

    #[test]
    fn q8_rows_that_split_gs128_pack_at_a_dividing_group() {
        for (k, gs) in [(704, 64), (2112, 64), (2816, 128), (1856, 64), (1888, 32)] {
            let (p, dt) = pack(k, 3, TargetScheme::BaseQ8);
            assert_eq!(dt, TensorDtype::BaseQ8, "K = {k}");
            assert_eq!(p.group_size as usize, gs, "K = {k}");
            // One f16 scale and one f16 bias per group, groups per row = K / gs.
            assert_eq!(p.scales.len(), 3 * (k / gs) * 2, "K = {k}");
            assert_eq!(p.biases.len(), 3 * (k / gs) * 2, "K = {k}");
        }
    }

    #[test]
    fn rows_no_group_divides_stay_unquantized() {
        // gemma-4's vision ffn.down: 4304 = 16 x 269, below the smallest group.
        let (p, dt) = pack(4304, 2, TargetScheme::BaseQ8);
        assert_eq!(dt, TensorDtype::Bf16);
        assert_eq!(p.group_size, 0);
        assert!(p.scales.is_empty() && p.biases.is_empty());
        assert_eq!(p.packed_weights.len(), 2 * 4304 * 2);
    }

    #[test]
    fn q4_keeps_its_default_group_where_it_divides() {
        let (p, dt) = pack(704, 2, TargetScheme::BaseQ4);
        assert_eq!((dt, p.group_size), (TensorDtype::BaseQ4, 64));
        let (p, _) = pack(1888, 2, TargetScheme::BaseQ4);
        assert_eq!(p.group_size, 32);
    }
}

#[cfg(test)]
mod moe_fold_tests {
    //! Fused 3-D MoE experts: the `moe` / `moe_down` AWQ folds preserve
    //! the expert FFN's function, the fold plan forms them from a sidecar
    //! with per-expert stats (and skips silent experts), Gemma 4 refuses
    //! the `o` fold, the router no longer blocks the dense-MLP fold, and
    //! a 3-D gptq overlay entry packs byte-identically to convert's RTN.
    use super::*;
    use std::collections::HashMap;

    const E: usize = 3; // experts
    const D: usize = 64; // hidden (gate_up in_features, down out_features)
    const F: usize = 64; // expert ffn width

    fn rng(seed: &mut u64) -> f32 {
        *seed = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((*seed >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
    }
    fn randv(n: usize, seed: &mut u64, amp: f32) -> Vec<f32> {
        (0..n).map(|_| amp * rng(seed)).collect()
    }
    fn gelu(x: f32) -> f32 {
        0.5 * x * (1.0 + (0.797_884_6 * (x + 0.044715 * x * x * x)).tanh())
    }
    fn rmsnorm(x: &[f32], g: &[f32]) -> Vec<f32> {
        let ms = x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32;
        let inv = 1.0 / (ms + 1e-6).sqrt();
        x.iter().zip(g).map(|(v, g)| v * inv * g).collect()
    }
    fn matvec(w: &[f32], rows: usize, k: usize, x: &[f32]) -> Vec<f32> {
        (0..rows)
            .map(|i| (0..k).map(|j| w[i * k + j] * x[j]).sum())
            .collect()
    }
    /// expert e on residual h: down_e · (gelu(gate_e·n) ⊙ up_e·n), n = rmsnorm(h)·gamma
    fn expert_out(gu: &[f32], down: &[f32], gamma: &[f32], h: &[f32], e: usize) -> Vec<f32> {
        let n = rmsnorm(h, gamma);
        let gu_e = &gu[e * 2 * F * D..(e + 1) * 2 * F * D];
        let y = matvec(gu_e, 2 * F, D, &n);
        let act: Vec<f32> = (0..F).map(|i| gelu(y[i]) * y[F + i]).collect();
        matvec(&down[e * D * F..(e + 1) * D * F], D, F, &act)
    }

    struct VecProvider(HashMap<String, (Vec<u64>, Vec<f32>)>);
    impl TensorProvider for VecProvider {
        fn source_shape(&self, name: &str) -> Result<Vec<u64>> {
            Ok(self.0[name].0.clone())
        }
        fn to_f32(&self, name: &str) -> Result<Vec<f32>> {
            Ok(self.0[name].1.clone())
        }
    }

    fn awq_ctx(names: &[&str], sidecar: base_awq::AwqProfile) -> QuantContext {
        let mut rules: Vec<serde_json::Value> = names
            .iter()
            .map(|t| {
                serde_json::json!({"pattern": t, "dtype": "base_q4", "group_size": 64,
                                        "scale_dtype": "bf16", "algo": "awq"})
            })
            .collect();
        rules.push(serde_json::json!({"pattern": "**", "dtype": "f16"}));
        let pj = serde_json::json!({"name": "t", "arch": "*",
            "calibration": {"method": "awq", "tokens": 0, "dataset": "n/a"}, "rules": rules});
        QuantContext {
            profile: Some(base_quant::QuantProfile::from_json(pj.to_string().as_bytes()).unwrap()),
            awq_profile: Some(sidecar),
            awq_config: base_awq::AwqConfig::default(),
            target: TargetScheme::BaseQ4,
            allow_quant_from_quant: false,
            kquant_passthrough: false,
            q4_passthrough: false,
            quantize_drafter: false,
            keep_drafter_fc_f16: false,
            drafter_tap_reduce: None,
            speculator_lm_head: false,
            mtp_draft_ranking: None,
            mtp_draft_vocab: None,
            synth_tied_head: false,
            mlx_passthrough: false,
            validate: false,
            direct_write: false,
            imatrix: false,
            awq_applied: std::sync::atomic::AtomicUsize::new(0),
            awq_shape_skipped: std::sync::atomic::AtomicUsize::new(0),
            awq_skip_fingerprint: false,
            overlay: None,
            store: StorePolicy::default(),
            activations: None,
            created: None,
        }
    }

    #[test]
    fn moe_folds_preserve_the_expert_function() {
        let mut seed = 7u64;
        let gu = randv(E * 2 * F * D, &mut seed, 0.3);
        let down = randv(E * D * F, &mut seed, 0.3);
        let gamma: Vec<f32> = randv(D, &mut seed, 0.5).iter().map(|v| 1.0 + v).collect();
        let gu_n = "layers.0.ffn_gate_up_exps.weight";
        let down_n = "layers.0.ffn_down_exps.weight";
        let norm_n = "layers.0.pre_ffw_norm_2.weight";
        let mut src = HashMap::new();
        src.insert(
            gu_n.to_string(),
            (vec![E as u64, 2 * F as u64, D as u64], gu.clone()),
        );
        src.insert(
            down_n.to_string(),
            (vec![E as u64, D as u64, F as u64], down.clone()),
        );
        src.insert(norm_n.to_string(), (vec![D as u64], gamma.clone()));
        // gemma4 attention + dense MLP next to the router, for the o / mlp checks
        for (n, sh) in [
            ("layers.0.self_attn.v_proj.weight", vec![64u64, D as u64]),
            ("layers.0.self_attn.o_proj.weight", vec![D as u64, 64]),
            ("layers.0.mlp.gate_proj.weight", vec![128, D as u64]),
            ("layers.0.mlp.up_proj.weight", vec![128, D as u64]),
            ("layers.0.mlp.router.weight", vec![E as u64, D as u64]),
        ] {
            let n_el = sh.iter().product::<u64>() as usize;
            src.insert(n.to_string(), (sh, randv(n_el, &mut seed, 0.3)));
        }
        src.insert(
            "layers.0.post_attn_norm.weight".into(),
            (vec![D as u64], vec![1.0; D]),
        );
        // sidecar: pooled + per-expert stats; expert 2 never routed
        let mut sc = base_awq::AwqProfile::default();
        let pos = |n: usize, seed: &mut u64| -> Vec<f32> {
            (0..n).map(|_| 0.05 + rng(seed).abs() * 4.0).collect()
        };
        for n in [
            "layers.0.self_attn.o_proj.weight",
            "layers.0.mlp.gate_proj.weight",
            "layers.0.mlp.up_proj.weight",
        ] {
            sc.per_tensor_absmax.insert(n.into(), pos(D, &mut seed));
        }
        sc.per_tensor_absmax.insert(gu_n.into(), pos(D, &mut seed));
        let mut pa = vec![pos(F, &mut seed), pos(F, &mut seed), vec![0.0; F]];
        pa[1][3] = 40.0; // an outlier channel so alpha > 0 pays
        sc.per_tensor_absmax.insert(down_n.into(), pa[0].clone());
        sc.per_expert_meansq.insert(
            down_n.into(),
            pa.iter()
                .map(|v| v.iter().map(|x| x * x / 4.0).collect())
                .collect(),
        );
        sc.per_expert_absmax.insert(down_n.into(), pa);
        sc.per_expert_rows.insert(down_n.into(), vec![11, 5, 0]);
        let names = [
            gu_n,
            down_n,
            "layers.0.self_attn.o_proj.weight",
            "layers.0.mlp.gate_proj.weight",
            "layers.0.mlp.up_proj.weight",
        ];
        let ctx = awq_ctx(&names, sc);
        let mapped: Vec<(String, String)> = src.keys().map(|k| (k.clone(), k.clone())).collect();
        let prov = VecProvider(src.clone());
        let plan = build_awq_fold_plan(
            &ctx,
            &mapped,
            &prov,
            &base_arch::ArchConfig::default(),
            "gemma4",
        )
        .unwrap();

        let kinds: Vec<&str> = plan.reports.iter().map(|r| r.kind).collect();
        assert!(
            kinds.contains(&"moe") && kinds.contains(&"moe_down") && kinds.contains(&"mlp"),
            "{kinds:?}"
        );
        assert!(
            plan.fallback
                .iter()
                .any(|(t, why)| t.ends_with("o_proj.weight") && why.contains("RMS-normalizes V")),
            "{:?}",
            plan.fallback
        );
        assert!(
            plan.col_scale.contains_key("layers.0.mlp.gate_proj.weight"),
            "router must not block the mlp fold"
        );
        let col = &plan.col_scale[down_n];
        assert_eq!(col.len(), E * F);
        assert!(
            col[2 * F..].iter().all(|&v| v == 1.0),
            "silent expert keeps s = 1"
        );
        let row = &plan.row_scale[gu_n];
        assert_eq!(row.len(), E * 2 * F);
        assert!(row[..F].iter().all(|&v| v == 1.0), "gate half untouched");
        assert!(
            plan.alpha[down_n] > 0.0,
            "outlier channel should pick alpha > 0"
        );
        assert_eq!(plan.col_scale[gu_n].len(), D);
        assert!(plan.gamma_scale.contains_key(norm_n));

        // apply exactly as convert does and compare every expert's output
        let mut gu2 = gu.clone();
        apply_expert_fold(&mut gu2, &[E as u64, 2 * F as u64, D as u64], &plan, gu_n).unwrap();
        let mut down2 = down.clone();
        apply_expert_fold(&mut down2, &[E as u64, D as u64, F as u64], &plan, down_n).unwrap();
        let mut gamma2 = gamma.clone();
        base_awq::scale_vec_in_place(&mut gamma2, &plan.gamma_scale[norm_n]);
        for e in 0..E {
            let h = randv(D, &mut seed, 1.0);
            let a = expert_out(&gu, &down, &gamma, &h, e);
            let b = expert_out(&gu2, &down2, &gamma2, &h, e);
            let scale = a.iter().map(|v| v.abs()).fold(0f32, f32::max).max(1e-6);
            for (x, y) in a.iter().zip(&b) {
                assert!((x - y).abs() / scale < 1e-4, "expert {e}: {x} vs {y}");
            }
        }
    }

    #[test]
    fn moe_down_without_expert_stats_falls_back() {
        let down_n = "layers.0.ffn_down_exps.weight";
        let gu_n = "layers.0.ffn_gate_up_exps.weight";
        let mut src = HashMap::new();
        src.insert(
            gu_n.to_string(),
            (
                vec![E as u64, 2 * F as u64, D as u64],
                vec![0.1; E * 2 * F * D],
            ),
        );
        src.insert(
            down_n.to_string(),
            (vec![E as u64, D as u64, F as u64], vec![0.1; E * D * F]),
        );
        let mut sc = base_awq::AwqProfile::default();
        sc.per_tensor_absmax.insert(down_n.into(), vec![1.0; F]); // pooled only: an old runtime
        let ctx = awq_ctx(&[down_n], sc);
        let mapped: Vec<(String, String)> = src.keys().map(|k| (k.clone(), k.clone())).collect();
        let plan = build_awq_fold_plan(
            &ctx,
            &mapped,
            &VecProvider(src),
            &Default::default(),
            "gemma4",
        )
        .unwrap();
        assert!(plan.col_scale.is_empty() && plan.row_scale.is_empty());
        assert!(plan
            .fallback
            .iter()
            .any(|(t, w)| t == down_n && w.contains("per_expert_absmax")));
    }

    // ── declared folds (§4.8): the plan follows the mapper, not the names ──

    /// The Gated-DeltaNet `gdn_out` fold: a `head_dim`-wide gated-norm gain
    /// in front of `out_proj`'s `n_heads·head_dim` columns. `s` is tied
    /// across heads (periodic), the gain takes one period of `1/s`, and
    /// every column's `s · (1/s)` is 1 — the fold is exact.
    #[test]
    fn gdn_out_fold_tiles_the_gain_across_heads() {
        // heads·hd = 128: a multiple of the profile's group size (64)
        let (hd, heads, d) = (16usize, 8usize, 16usize);
        let norm_n = "layers.0.linear_attn.norm.weight";
        let out_n = "layers.0.linear_attn.out_proj.weight";
        let mut seed = 3u64;
        let mut src = HashMap::new();
        src.insert(
            norm_n.to_string(),
            (
                vec![hd as u64],
                randv(hd, &mut seed, 0.5).iter().map(|v| 1.0 + v).collect(),
            ),
        );
        src.insert(
            out_n.to_string(),
            (
                vec![d as u64, (heads * hd) as u64],
                randv(d * heads * hd, &mut seed, 0.3),
            ),
        );
        let mut sc = base_awq::AwqProfile::default();
        let mut absmax: Vec<f32> = (0..heads * hd).map(|i| 0.1 + (i % 7) as f32).collect();
        absmax[hd + 3] = 40.0; // an outlier in head 1 ties head 0..3's channel 3
        sc.per_tensor_absmax.insert(out_n.into(), absmax);
        let ctx = awq_ctx(&[out_n], sc);
        let mapped: Vec<(String, String)> = src.keys().map(|k| (k.clone(), k.clone())).collect();
        let plan = build_awq_fold_plan(
            &ctx,
            &mapped,
            &VecProvider(src),
            &base_arch::ArchConfig::default(),
            "qwen35",
        )
        .unwrap();
        assert_eq!(plan.reports.len(), 1, "{:?}", plan.fallback);
        let r = &plan.reports[0];
        assert_eq!((r.kind, r.upstream.as_str()), ("gdn_out", norm_n));
        let col = &plan.col_scale[out_n];
        let inv = &plan.gamma_scale[norm_n];
        assert_eq!((col.len(), inv.len()), (heads * hd, hd));
        for (i, c) in col.iter().enumerate() {
            assert!((c - col[i % hd]).abs() < 1e-6, "s is periodic in head_dim");
            assert!(
                (c * inv[i % hd] - 1.0).abs() < 1e-5,
                "s · 1/s = 1 at column {i}"
            );
        }
        assert!(
            plan.alpha[out_n] > 0.0,
            "the outlier channel should pick alpha > 0"
        );
    }

    /// Split expert stacks (HF per-expert checkpoints stacked by the
    /// converter): the `moe_down` fold's upstream is the `up` stack and
    /// EVERY row of each expert's slab absorbs `1/s_e` (`upstream_rows:
    /// all`), where the fused layout scales the second half only.
    #[test]
    fn moe_down_over_a_split_up_stack_scales_every_up_row() {
        let gate_n = "layers.0.ffn_gate_exps.weight";
        let up_n = "layers.0.ffn_up_exps.weight";
        let down_n = "layers.0.ffn_down_exps.weight";
        let mut seed = 11u64;
        let mut src = HashMap::new();
        for n in [gate_n, up_n] {
            src.insert(
                n.to_string(),
                (
                    vec![E as u64, F as u64, D as u64],
                    randv(E * F * D, &mut seed, 0.3),
                ),
            );
        }
        src.insert(
            down_n.to_string(),
            (
                vec![E as u64, D as u64, F as u64],
                randv(E * D * F, &mut seed, 0.3),
            ),
        );
        let mut sc = base_awq::AwqProfile::default();
        let pos = |n: usize, seed: &mut u64| -> Vec<f32> {
            (0..n).map(|_| 0.05 + rng(seed).abs() * 4.0).collect()
        };
        let pa = vec![pos(F, &mut seed), pos(F, &mut seed), pos(F, &mut seed)];
        sc.per_tensor_absmax.insert(down_n.into(), pa[0].clone());
        sc.per_expert_absmax.insert(down_n.into(), pa);
        sc.per_expert_rows.insert(down_n.into(), vec![7, 5, 3]);
        let ctx = awq_ctx(&[down_n], sc);
        let mapped: Vec<(String, String)> = src.keys().map(|k| (k.clone(), k.clone())).collect();
        let plan = build_awq_fold_plan(
            &ctx,
            &mapped,
            &VecProvider(src),
            &base_arch::ArchConfig::default(),
            "qwen3_moe",
        )
        .unwrap();
        assert_eq!(plan.reports.len(), 1, "{:?}", plan.fallback);
        assert_eq!(plan.reports[0].upstream, up_n);
        let col = &plan.col_scale[down_n];
        let row = &plan.row_scale[up_n];
        assert_eq!((col.len(), row.len()), (E * F, E * F));
        for e in 0..E {
            for j in 0..F {
                assert!(
                    (col[e * F + j] * row[e * F + j] - 1.0).abs() < 1e-5,
                    "expert {e} row {j}"
                );
            }
        }
        assert!(
            !plan.row_scale.contains_key(gate_n),
            "the gate stack is untouched"
        );
    }

    /// The n-gram table is packed shard by shard: the canonical quant
    /// layouts are row-major per group, so concatenating the shards' packed
    /// regions is the pack of the whole table (160-wide rows → `@32`).
    #[test]
    fn shard_wise_packing_equals_whole_table_packing() {
        let (rows, k) = (24usize, 160usize);
        let mut seed = 5u64;
        let all = randv(rows * k, &mut seed, 1.0);
        let (whole, dt) =
            pack_for_target_rows(&all, TargetScheme::BaseQ4, Some(k), "ngram").unwrap();
        assert_eq!(
            (dt, whole.group_size),
            (base_format::TensorDtype::BaseQ4, 32)
        );
        let (mut pw, mut sc, mut bs) = (Vec::new(), Vec::new(), Vec::new());
        for shard in all.chunks(7 * k).chain(std::iter::empty()) {
            let (p, d) =
                pack_for_target_rows(shard, TargetScheme::BaseQ4, Some(k), "shard").unwrap();
            assert_eq!(
                (d, p.group_size, p.scale_dtype),
                (dt, whole.group_size, whole.scale_dtype)
            );
            pw.extend_from_slice(&p.packed_weights);
            sc.extend_from_slice(&p.scales);
            bs.extend_from_slice(&p.biases);
        }
        assert_eq!(pw, whole.packed_weights);
        assert_eq!(sc, whole.scales);
        assert_eq!(bs, whole.biases);
    }
}
