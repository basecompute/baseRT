# BaseRT

The `basert` CLI: a model hub, an offline converter from GGUF /
MLX-safetensors / HF-safetensors to the `.base` cache format, and a
launcher for the runtime tools (`basert serve`, `basert chat`, …).

See [FORMAT.md](FORMAT.md) for the on-disk layout.

## Workspace crates

| Crate           | Role                                                   |
|-----------------|--------------------------------------------------------|
| `base-format`   | `.base` file reader/writer, header schema              |
| `base-quant`    | Packing routines: `base_q2` … `base_q8`, `mxfp4`, `nvfp4`; quant profiles |
| `base-awq`      | Full AWQ calibration (clip + per-layer alpha search)   |
| `base-readers`  | Input readers: GGUF, MLX-safetensors, HF-safetensors   |
| `base-arch`     | Per-architecture tensor-name normalization             |
| `base-sign`     | ed25519 manifest signing + verification                |
| `base-hub`      | Model hub: HF download, cache layout, registry/catalog |
| `base-convert`  | CLI entry point (the `basert` binary)                   |

## Build

```
cargo build --release -p base-convert   # produces the `basert` binary
```

## Model hub: `pull` / `list`

`basert pull` fetches a model into a per-user cache
(`$BASERT_MODELS_DIR`, default `~/Library/Caches/baseRT/models` on macOS and
`~/.cache/baseRT/models` on Linux) laid out as
`<org>/<model>/<variant>/model.base`. The runtime reads the same
directory.

```
# Pre-converted model from the BaseRT catalog — downloaded directly, no
# local conversion:
basert pull basecompute/<name>

# Any HF repo — source safetensors are downloaded and converted locally
# (generic default-q4 profile; pass --profile / --target to override):
basert pull meta-llama/Llama-3.2-1B
basert pull Qwen/Qwen3-0.6B --target base-q8

# A variant by the name `basert list` gives it (`default-q8`, `cuda-q4mix`,
# a `file-…` variant), or a quant; the form `basert chat` and `serve` take:
basert pull basecompute/<name>:default-q8
basert pull Qwen/Qwen3-0.6B:q8

# A release that comes in sizes (the BaseQuant repos' -XS/-Small/-Medium/
# -Large/-XL files): its Medium by default, another by size or file name:
basert pull basecompute/Qwen3.8-27B-BaseQuant-V1
basert pull basecompute/Qwen3.8-27B-BaseQuant-V1:small
basert pull basecompute/Qwen3.8-27B-BaseQuant-V1 --file Qwen3.8-27B-BaseQuant-V1-XL.base

basert pull <id> --dry-run     # resolve + print the plan, download nothing
basert list                    # installed models (table; --json for JSON)
basert list --remote           # also show catalog models not yet installed
```

Downloads stage under `<models dir>/.src/hf` — not the global HuggingFace
cache — and are moved into place on success, so a pulled model exists
exactly once on disk. Interrupted pulls leave their partial download in
staging and resume on retry. Convert-on-pull deletes the downloaded
safetensors sources after a successful conversion; set
`BASERT_KEEP_HF_SOURCES=1` to keep them (faster re-pulls of another quant
of the same repo, at the cost of a second multi-GB copy).

A model's publisher can replace a file under the same name (a new MTP head,
a fixed tokenizer). An installed copy is never replaced on its own, but
basert says when its source publishes newer bytes than the ones installed
(the sha256 each pull records against the catalog row's, or the Hub's hash
of the file it was pulled from):

```
$ basert pull basecompute/Qwen4-35B-A3B-BaseQuant-V1
basecompute/Qwen4-35B-A3B-BaseQuant-V1 [file-qwen4-35b-a3b-basequant-v1-medium-…] already installed: …/model.base
  Hugging Face has a newer Qwen4-35B-A3B-BaseQuant-V1-Medium.base (46.8 GB), changed 2026-12-15: MTP head updated to …
  `basert pull basecompute/Qwen4-35B-A3B-BaseQuant-V1:file-qwen4-35b-a3b-basequant-v1-medium-… --force` downloads it in place of this copy; BASERT_NO_UPDATE_CHECK=1 turns this check off
```

`basert pull` of an installed model asks every time; `basert serve`, `chat`,
`complete` and `bench` started on a terminal ask at most once a day per
model (a 3-second wait at most) and say what they found once a day;
`basert list` shows what the last look found (`installed (update)`, and the
command under the table) without asking. Conversions, installs pinned to a
commit (`--revision <sha>`) and installs from before pulls recorded a sha256
are not looked at. `BASERT_NO_UPDATE_CHECK=1`, `BASERT_NO_UPDATE=1`,
`--no-update` and `HF_HUB_OFFLINE=1` turn the look off, as `--offline` does
for a start.

The command a notice gives is the one that takes the newer file:

- A file pulled from a branch other than `main` (`--revision dev`) is looked
  up on that branch, and the command names it (`basert pull <id>:<variant>
  --revision dev --force`). Without it the pull would take `main`'s file of
  the same name.
- For a catalog install the Hub is asked whether it publishes exactly what
  the catalog row names, which is all a forced pull of a row keeps. When it
  answers yes, the notice reads `Hugging Face has a newer …`; when it has
  moved on to a file the catalog does not list yet, nothing is reported
  until the catalog does.
- When the Hub was not asked (`basert list` before any pull or start has
  looked) or did not answer, a catalog install is judged by its row alone.
  That is a suggestion, not a confirmed update: the notice reads `the
  catalog lists a newer … (not confirmed with Hugging Face)`, `basert list`
  says so on the line under its command (the command's own line holds
  nothing else, so it can be pasted), and `--json` rows carry
  `"unconfirmed": true`. The pull may find the Hub publishes other bytes and fail its
  checksum, which leaves the installed file as it is.
- A catalog install is judged by the row of its variant that this client
  can run. A variant the catalog now lists for another backend only is no
  update: the pull would be refused.
- What a look found is kept for the install as it was looked at: the same
  bytes from the same repo, file and revision, judged by the same catalog
  row (its sha256 and, for a bundle in parts, its parts'). Pull the file again from another branch, or pin it to a commit
  (`--revision <sha> --force`), and the earlier notice is dropped even when
  the bytes are the same; so is a catalog install's when its row changes.
- A bundle published in parts (`<name>.base.part-000`, …) is compared by the
  whole-file sha256 in the manifest beside the parts.
- The waits (20 s for a pull, 3 s for a start) are for the whole look,
  however many pages the Hub answers in.

Gated/private repos use the standard HuggingFace token chain
(`$HF_TOKEN` / `~/.cache/huggingface/token`). Convert-on-pull in the
public build uses only generic profiles; tuned quantization is delivered
through pre-converted catalog artifacts.

## Runtime commands

Run a model with the BaseRT runtime:

```
basert serve    <model> [--model <model2> …]         # HTTP server: runs Superfluid, installed on first use
basert chat     <model>                              # interactive chat
basert complete <model> --prompt <text>              # one-shot completion
basert bench    <model>                              # throughput benchmark
```

## Updates

```
basert self check                # is a newer release out?
basert self update               # update now
basert self auto-update [on|off] # automatic updates: say which (and the wait), or turn them on or off
basert self auto-update wait 3   # wait 3 days after a release (default 0: as soon as it is out)
```

basert updates itself. Once a release is out (or has been out the wait:
`updateWaitDays` in `settings.json`, `BASERT_UPDATE_WAIT_DAYS` for a shell),
the next `basert` command run on a terminal updates it. A
`cargo install basert-cli` copy is updated in the background once that
command is done, with `cargo install basert-cli --version <that version>`
(a build from source, a few minutes), its output in `auto-update.log` in
basert's state directory. `basert self auto-update off` turns this off and
leaves a daily line naming the release; `BASERT_NO_UPDATE=1` or `--no-update`
(one run) turn off the daily look, the update and the line.

## Converter subcommands

```
basert convert  <path> --target base-q4 -o <out.base> [--store <policy>] [--activations <json|@file>]
basert formats  --json                            # what --store can store, per vendor format (static)
basert inspect  <path> [--verify-checksums]       # dump header + tensor inventory
basert keygen   --out <dir> [--name <name>]       # ed25519 keypair (<name>.secret, <name>.pub)
basert sign     <bundle> --key <secret> -o <out>  # writes a signed copy
basert verify   <bundle> --pubkey <pub>           # exits non-zero on a tampered or wrongly signed file; 0 on an unsigned one
```

### Vendor-quantized checkpoints: `--store`

An HF checkpoint may ship tensors vendor-quantized — `fp8` (e4m3 with a
block `weight_scale_inv` or a one-value `weight_scale`), `nvfp4` (ModelOpt
`weight_scale` + `weight_scale_2` [+ `input_scale`], or the stacked
`_scale` / `_amax` / `_outer_scale_denominator` form) or `mxfp8` (e4m3 with
a ue8m0 `_scale` per row and 32 columns). The reader recognises each per
tensor; `--store` alone decides how it lands in the bundle:

```
--store dense                      # default: decode exactly, in the format's own
                                   # order, to f32; then the target (under
                                   # --target bf16: f16 if every value is f16-exact,
                                   # else f32)
--store original                   # transplant every vendor tensor as shipped:
                                   # fp8 → fp8_e4m3, nvfp4 → nvfp4, mxfp8 → mxfp8
--store original:nvfp4,mxfp8       # the listed formats original, the rest dense
```

`original` is about memory, not disk: the runtime keeps such a tensor
resident as stored and never decodes it, so only a kernel that knows the
format reads it (CUDA's nvfp4 kernels, or a model kernel). On a backend
without one — Metal for all three formats today — the shared GEMV / GEMM /
expert / embedding helpers refuse the tensor by name and the load fails.
`baseRT_quant_caps` lists the dtypes the loader loads (`loadable`). Use
`dense` for a model whose kernels are the shared ones.

bf16 / f16 / f32 tensors are the same under every policy. A policy (or a
tensor) the converter cannot honour exits 1 with a message starting
`store:` — e.g. an unknown format, an `original` tensor the converter splits
or re-cuts, or an fp8 tensor whose row permutation would move a row out of
its scale block (a per-tensor scale, or blocks a head never straddles, keep
the llama rope reorder lossless: the codes move, the scales stay). The provenance of every vendor tensor records `source_format`,
`flavour` (nvfp4), `store`, `transplanted`, `src` (every checkpoint tensor
consumed: codes, scales, `_scale_2`, `_amax`, `_denominator`, `input_scale`)
`transform: "interleave_rows"` when the mapper's row permutation
(`HfMapper::row_permutation`) applied, and `permuted` with `rope_heads` (the
head count, so a verifier re-derives the reorder) for rope-permuted q / k. `--activations` records the declared
activation quantization as the header's `activations` (inline JSON or
`@file`; `null` records none). The `.base` layouts are in `FORMAT.md`
(*Vendor formats*); `basert formats --json` prints, per format, whether
`dense` decodes it and the dtype `original` writes.

Probe tooling for HF checkpoints (per-tensor quant search; everything is
mapped to the same canonical names `convert` uses — see `basert inventory`):

```
basert inventory  <hf-dir>                       # canonical tensors + AWQ fold groups (JSON)
basert awq-search <hf-dir> --awq-profile <sidecar.json> --tensors <a,b;c> --cell 4:64
basert overlay    <hf-dir> --spec <spec.json> -o <overlay.base> [--awq-profile <sidecar.json>]
basert merge      <base.base> <overlay.base>... -o <out.base>
basert fakequant  <hf-dir> --tensor <canonical> --dtype base_q4 --group-size 64 --out <w.f32>
```

* `overlay` quantizes ONLY the tensors named in the spec — byte-identical
  to what `convert --profile` produces for them (same header, value hooks,
  AWQ fold, dtype routing) — plus whatever the AWQ fold rescales (norm
  gamma, fold consumers, carried f16). No other tensor's bytes are read,
  so a probe costs well under a second. Spec schema:

  ```json
  {"tensors": {
    "layers.3.mlp.down_proj.weight":   {"dtype": "base_q4", "group_size": 64, "scale_dtype": "bf16", "algo": "rtn"},
    "layers.3.self_attn.q_proj.weight": {"dtype": "base_q4", "group_size": 64, "algo": "awq", "awq_alpha": 0.5},
    "layers.5.mlp.down_proj.weight":   {"dtype": "base_q3", "group_size": 64, "algo": "gptq", "codes": "/path/codes.safetensors"},
    "layers.9.input_norm.weight":      {"dtype": "f16"}
  }}
  ```

  `dtype` as in profile rules; `group_size` defaults per dtype,
  `scale_dtype` to `bf16`, `symmetric` to `false`, `algo` to `rtn`.
  `algo: "awq"` needs `--awq-profile`. `algo: "gptq"` packs externally
  searched codes verbatim: the safetensors file holds `<T>.codes` (U8,
  `[N, K]`, values `0..2^bits-1`), `<T>.scales` and `<T>.biases` (F32,
  `[N, K/group_size]`), laid out exactly like the RTN packer's output
  (`base_quant::pack_codes`). The header records
  `provenance.overlay = {spec, fold_modified}`; `quant_profile` is
  `"overlay"`.
* `merge` rewrites the base bundle with same-named tensors taken from the
  overlays (later overlays win), entries and bytes copied verbatim
  (checksums kept). Header, slots and the mmproj sub-bundle come from the
  base; an overlay tensor the base lacks is an error. Records
  `provenance.merge = {base, overlays, replaced}`; a signature on the base
  is dropped (re-sign the result).
* `merge` and `fakequant --bundle` read `nvfp4` / `mxfp8` / `fp8_e4m3`
  entries too (fakequant writes their exact decode).
* `fakequant` writes `unpack(pack(w))` of one canonical tensor as raw
  little-endian f32 (row-major, no header) after the converter's value
  hooks, and prints `{"shape": [N, K], "elements": n}` on stdout — the
  reference for parity-testing an external quantizer replica.

Run `basert --help` for the full flag matrix.

## Model signing workflow

BaseRT ships an ed25519 signing facility for `.base` bundles. The
runtime does **not** currently verify signatures at load time
(planned for v1.1; tracked as P1 item S4). Until then, signing is an
operator-side workflow you can use *out-of-band* to detect tampering
or corruption before a `.base` file reaches a host:

```sh
# 1. Generate a keypair once. Keep `<prefix>.key` secret; distribute
#    `<prefix>.pub` to anyone who needs to verify your bundles.
basert keygen ./signing

# 2. Sign a converted bundle.
basert sign ./model.base ./signing.key

# 3. On the deployment host, verify before loading.
basert verify ./model.base ./signing.pub \
    || { echo "tamper detected — refusing to deploy"; exit 1; }

# 4. Hand the verified file to the runtime.
basert chat --model ./model.base
```

Notes:

- The signature covers the file header plus a SHA-256 of the weight
  blob. A bit-flip anywhere in the bundle invalidates the signature.
- An unsigned `.base` file is loadable by the runtime — this is by
  design for development workflows. Production deployments should
  gate on `basert verify` in their release pipeline.
- v1.1 will plumb verification into the runtime behind an opt-in
  switch so the load path itself can refuse tampered bundles. Until
  then, treat `basert verify` as the canonical check.
