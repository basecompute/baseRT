//! Inkling 2 Mini (`model_type = "inkling2_loop"`, Thinking Machines) —
//! a looped MoE decoder with attention residuals.
//!
//! The text tower (`model.llm.*` in the checkpoint) is 24 layers of hidden
//! 2304; layers `loop_start..loop_end` (6..18) run `loop_passes` (3) times
//! with shared weights, the later passes fed per-layer "messages" from the
//! previous pass through rank-64 gates (`controllers.*`). Every layer:
//!
//!   - a *block attention residual* in front of the attention and the MLP:
//!     a learned query attends over the block-boundary states (every 6th
//!     layer's input) plus the running partial state, all RMS-normalized
//!     without a gain (`attn_res.attn_queries.N`, `attn_res.mlp_queries.N`,
//!     `attn_res.output_query`);
//!   - attention with no rotary: 20 sliding-window (1024) layers and 4 global
//!     layers (every 6th), per-head L2-clipped q / k, a short causal conv
//!     (kernel 4) on k and v (a token-dynamic one in the global layers), an
//!     unweighted RMSNorm on v, per-token relative-position bias
//!     (`wr_du` → `rel_logits_proj`), per-token attention sinks
//!     (`attn_sink_proj`), a sigmoid output gate (`gate_attn`);
//!   - a short causal conv on the attention and the MLP outputs
//!     (`attn_sconv`, `mlp_sconv`, f32);
//!   - MoE: 128 routed experts, top-8, sigmoid scores with a selection bias
//!     (`mlp.gate.bias`), route scale 8, a softcapped SwiGLU (gate 4, up 25);
//!     the expert stacks are NVFP4 (layers 0..19) / MXFP8 (20..23) in the
//!     checkpoint and are carried as stored (`convert --store original`:
//!     the vendor's codes and scales, PIPELINE_V3 §4.3), read in place by
//!     the encoder's own expert kernels — `other` with a §4.8
//!     `dispatch_extension` naming `expert_stack`, since Metal's
//!     `emit_moe_ffn` has no nvfp4 / mxfp8 expert GEMM;
//!   - final logit softcap 30; untied `unembed` (padded to 201024 rows, the
//!     head keeps the first `unpadded_vocab_size` = 200058).
//!
//! Canonical names (the bundle's, read by the `inkling2` encoder):
//!
//! ```text
//!   embed_tokens.weight            [201024, 2304]   embedding
//!   embed_norm.weight              [2304]           other
//!   final_norm.weight              [2304]           other
//!   lm_head.weight                 [200058, 2304]   linear (rows 0..200058 of unembed)
//!   final_in_query                 [2304]           other (f32)
//!   loop_message_queries           [24, 2304]       other (f32; [q, mlp] per loop layer)
//!   loop_message_kv_queries        [24, 2304]       other (f32; [k, v] per loop layer)
//!   layers.N.attn_norm.weight      sliding layers' input norm
//!   layers.N.{q,k,v}_norm.weight   global layers' per-stream input norms
//!   layers.N.ffn_norm.weight
//!   layers.N.attn.{q,k,v,o,gate,sink,rel}.weight            linear
//!   layers.N.attn.rel_proj [16,1024], attn.q_scale [24,128], attn.rel_scale [24,16]   other
//!   layers.N.attn.{k,v}_conv.weight [1024,1,4]              other (sliding layers)
//!   layers.N.attn.{k,v}_conv.static [4,1024]                other (global layers)
//!   layers.N.attn.{k,v}_conv.proj.weight [32,2304]          linear (global layers)
//!   layers.N.attn_conv.weight, ffn_conv.weight [2304,1,4]   other
//!   layers.N.attn_in_query [2304] | [3,2304] (N >= 1), ffn_in_query [2304]   other (f32)
//!   layers.N.gate_{q,k,v,ffn}.down.weight [64,4608]         linear (loop layers)
//!   layers.N.gate_{q,k,v,ffn}.{forget,gain}.weight [2304,64]  other
//!   layers.N.ffn_gate_inp.weight [128,2304], ffn_gate_inp.bias [128]   other (f32 router)
//!   layers.N.ffn_gate_up_exps.weight [128, 2304, 2304]      other + extension expert_stack (nvfp4 / mxfp8 as
//!                                                           stored; gate rows first: `interleave_rows`)
//!   layers.N.ffn_down_exps.weight   [128, 2304, 1152]       other + extension expert_stack (nvfp4 / mxfp8 as stored)
//! ```
//!
//! The vision tower (`model.visual.*`) is routed to the `mmproj` section
//! (never read by a text walk); `mtp.safetensors` is not in the index and
//! is not converted.

use anyhow::Result;

use crate::decl::{Declare, DispatchExtension, FoldGroup, TensorClass, TensorSet};
use crate::{ArchConfig, HfMapper};

pub struct Inkling2LoopHfMapper;

pub const CANONICAL_ARCH: &str = "inkling2_loop";

/// The checkpoint's padded unembedding, and the virtual name of its first
/// `unpadded_vocab_size` rows (the converter's SplittingProvider cuts it;
/// the head is `lm_head.weight`).
pub const HF_UNEMBED: &str = "model.llm.unembed.weight";
pub const HF_UNEMBED_HEAD: &str = "model.llm.unembed_head.weight";

/// The checkpoint's unpadded head rows (`text_config.unpadded_vocab_size`).
pub fn unpadded_vocab(c: &serde_json::Value) -> Option<u32> {
    let tc = c.get("text_config").unwrap_or(c);
    tc.get("unpadded_vocab_size")
        .and_then(|v| v.as_u64())
        .map(|n| n as u32)
}

impl HfMapper for Inkling2LoopHfMapper {
    fn canonical_arch(&self) -> &'static str {
        CANONICAL_ARCH
    }

    fn config_from_hf(&self, c: &serde_json::Value) -> Result<ArchConfig> {
        let tc = c.get("text_config").unwrap_or(c);
        let mut config = crate::llama::hf_generic_config(tc)?;
        crate::backfill_wrapper_token_ids(&mut config, c);
        let u32_v =
            |v: &serde_json::Value, k: &str| v.get(k).and_then(|x| x.as_u64()).map(|n| n as u32);
        let f32_v =
            |v: &serde_json::Value, k: &str| v.get(k).and_then(|x| x.as_f64()).map(|f| f as f32);

        let n_layers = config.num_hidden_layers as usize;
        // The head is the unpadded unembedding; the embedding table keeps
        // its padded rows (ids never reach them).
        let padded_vocab = config.vocab_size;
        config.vocab_size = unpadded_vocab(c).unwrap_or(padded_vocab);
        // No rotary embedding anywhere (relative position bias instead).
        config.rope_theta = 0.0;
        config.rope_scale = 1.0;
        config.rope_scaling_type.clear();
        if config.max_position_embeddings == 0 {
            config.max_position_embeddings = u32_v(tc, "model_max_length").unwrap_or(1_048_576);
        }
        // MoE: every layer; sigmoid scores + selection bias, top-k renorm,
        // route scale.
        config.num_experts = u32_v(tc, "n_routed_experts").unwrap_or(128);
        config.num_experts_per_tok = u32_v(tc, "num_experts_per_tok").unwrap_or(8);
        config.moe_intermediate_size =
            u32_v(tc, "intermediate_size").unwrap_or(config.intermediate_size);
        config.intermediate_size = config.moe_intermediate_size;
        config.norm_topk_prob = true;
        config.num_shared_experts = 0;
        // Attention schedule: `layer_types` ("hybrid_sliding" | "hybrid"),
        // else every `n_layers_per_attn_res_block`-th layer is global.
        let block = u32_v(tc, "n_layers_per_attn_res_block").unwrap_or(6) as usize;
        config.sliding_window = u32_v(tc, "sliding_window_size").unwrap_or(1024);
        let sliding: Vec<bool> = match tc.get("layer_types").and_then(|v| v.as_array()) {
            Some(arr) => arr
                .iter()
                .map(|v| v.as_str().map(|s| s == "hybrid_sliding").unwrap_or(false))
                .collect(),
            None => (0..n_layers).map(|i| (i + 1) % block != 0).collect(),
        };
        config.swa_layers = sliding.clone();
        config.per_layer_attn = sliding
            .iter()
            .map(|&s| if s { "sliding" } else { "global" }.to_string())
            .collect();
        config.logit_softcap = f32_v(tc, "final_logit_softcapping").unwrap_or(30.0);

        // The loop and the rest of the geometry, as flat header keys the
        // runtime reads (base_weight_store.cpp, `ink_*`).
        let loop_cfg = tc.get("loop_config");
        let lc_u32 = |k: &str, d: u32| {
            loop_cfg
                .and_then(|l| l.get(k))
                .and_then(|v| v.as_u64())
                .map(|n| n as u32)
                .unwrap_or(d)
        };
        let mut x = |k: &str, v: serde_json::Value| {
            config.extra_config.insert(k.to_string(), v);
        };
        x("ink_loop_start", serde_json::json!(lc_u32("core_start", 6)));
        x("ink_loop_end", serde_json::json!(lc_u32("core_end", 18)));
        x(
            "ink_loop_passes",
            serde_json::json!(lc_u32("num_passes", 3)),
        );
        x("ink_gate_rank", serde_json::json!(lc_u32("gate_rank", 64)));
        x("ink_block_layers", serde_json::json!(block as u32));
        x(
            "ink_d_rel",
            serde_json::json!(u32_v(tc, "d_rel").unwrap_or(16)),
        );
        x(
            "ink_rel_extent",
            serde_json::json!(u32_v(tc, "rel_extent").unwrap_or(1024)),
        );
        x(
            "ink_log_floor",
            serde_json::json!(u32_v(tc, "log_scaling_n_floor").unwrap_or(8192)),
        );
        x(
            "ink_log_alpha",
            serde_json::json!(f32_v(tc, "log_scaling_alpha").unwrap_or(0.1)),
        );
        x(
            "ink_qk_clip",
            serde_json::json!(f32_v(tc, "qk_l2_clip_threshold").unwrap_or(22.627_417)),
        );
        x(
            "ink_rel_clip",
            serde_json::json!(f32_v(tc, "rel_l2_clip_threshold").unwrap_or(8.0)),
        );
        x(
            "ink_gate_softcap",
            serde_json::json!(f32_v(tc, "mlp_gate_softcap").unwrap_or(4.0)),
        );
        x(
            "ink_up_softcap",
            serde_json::json!(f32_v(tc, "mlp_up_softcap").unwrap_or(25.0)),
        );
        x(
            "ink_route_scale",
            serde_json::json!(f32_v(tc, "route_scale").unwrap_or(8.0)),
        );
        x(
            "ink_conv_kernel",
            serde_json::json!(u32_v(tc, "sconv_kernel_size").unwrap_or(4)),
        );
        x("ink_embed_rows", serde_json::json!(padded_vocab));
        x(
            "ink_swa_head_dim",
            serde_json::json!(u32_v(tc, "swa_head_dim").unwrap_or(config.head_dim)),
        );
        x("expert_gating", serde_json::json!(1u32));
        x(
            "routed_scaling_factor",
            serde_json::json!(f32_v(tc, "route_scale").unwrap_or(8.0)),
        );
        if let Some(s) = tc
            .get("loop_config")
            .and_then(|l| l.get("is_varloop"))
            .and_then(|v| v.as_bool())
        {
            if s {
                anyhow::bail!("inkling2_loop: variable loop counts (is_varloop) are not supported");
            }
        }
        Ok(config)
    }

    fn tensor_class(&self, canonical: &str, shape: &[u64]) -> TensorClass {
        class_of(canonical, shape)
    }

    /// The expert stacks (§4.8): `other`, read in place by the encoder's
    /// own kernels, with the request for the shared helper that would serve
    /// them as `expert_stack` once it reads their dtype.
    fn dispatch_extension(&self, canonical: &str, shape: &[u64]) -> Option<DispatchExtension> {
        if !is_expert_stack(canonical, shape) {
            return None;
        }
        let dims = shape
            .iter()
            .map(|d| d.to_string())
            .collect::<Vec<_>>()
            .join(", ");
        Some(DispatchExtension {
            class: TensorClass::ExpertStack,
            needs: format!(
                "emit_moe_ffn on metal has no expert GEMV / bucketed GEMM for a stack stored as the checkpoint \
                 ships it (`--store original`): nvfp4 (e2m1 codes, e4m3 block-16 scales, one f32 global per \
                 expert from amax / outer_scale_denominator; Inkling-2-Mini layers 0..19) or mxfp8 (e4m3 codes, \
                 ue8m0 block-32 scales; layers 20..23), [{dims}] (E, N, K) with f32 activations. \
                 shared_helpers_read(nvfp4 | mxfp8, metal) is false (core/dtype_descriptor.h): the Metal \
                 expert kernels read f16 / bf16 / base_qN / mxfp4 stacks only. Meanwhile the inkling2 encoder \
                 reads the stack through its ink_moe_gemm_f32 / ink_moe_gemv_f32 kernels (decode in place, \
                 exact f32 weights, f32 accumulation)."
            ),
        })
    }

    /// The fused gate|up stack ships with gate and up rows alternating
    /// (transformers' `Interleave(dim=1)`): stored gate rows first.
    fn row_permutation(
        &self,
        name: &str,
        shape: &[u64],
    ) -> Option<base_format::vendor::RowPermutation> {
        if shape.len() == 3 && name.ends_with(".mlp.experts.w13_weight") {
            Some(base_format::vendor::RowPermutation::InterleaveRows)
        } else {
            None
        }
    }

    fn fold_groups(&self, tensors: &[(String, Vec<u64>)], _cfg: &ArchConfig) -> Vec<FoldGroup> {
        let set = TensorSet::new(tensors);
        let no_shift = |_: &str| 0.0f32;
        let mut d = Declare::new(&set, &no_shift);
        for layer in set.layers() {
            let p = format!("layers.{layer}.");
            let q_side = [
                format!("{p}attn.q.weight"),
                format!("{p}attn.gate.weight"),
                format!("{p}attn.sink.weight"),
                format!("{p}attn.rel.weight"),
            ];
            if set.has(&format!("{p}attn_norm.weight")) {
                // Sliding layer: one input norm in front of q / k / v / gate /
                // sink / rel (and, in the loop layers, the same gain applied
                // to the three message-gated streams — every consumer of
                // every application is in the group).
                let mut consumers = q_side.to_vec();
                consumers.push(format!("{p}attn.k.weight"));
                consumers.push(format!("{p}attn.v.weight"));
                d.gamma(
                    "attn",
                    Some(layer),
                    format!("{p}attn_norm.weight"),
                    &consumers,
                );
            } else {
                // Global layer: three norms, one per stream. The key and
                // value norms also feed the dynamic conv tap projections.
                d.gamma("attn", Some(layer), format!("{p}q_norm.weight"), &q_side);
                d.gamma(
                    "attn",
                    Some(layer),
                    format!("{p}k_norm.weight"),
                    &[
                        format!("{p}attn.k.weight"),
                        format!("{p}attn.k_conv.proj.weight"),
                    ],
                );
                d.gamma(
                    "attn",
                    Some(layer),
                    format!("{p}v_norm.weight"),
                    &[
                        format!("{p}attn.v.weight"),
                        format!("{p}attn.v_conv.proj.weight"),
                    ],
                );
            }
            // The MLP norm also feeds the f32 router (an `other` tensor):
            // no fold is declared on it (§4.8).
        }
        d.gamma(
            "head",
            None,
            "final_norm.weight".to_string(),
            &["lm_head.weight".to_string()],
        );
        d.finish()
    }
}

/// The class of a canonical tensor (see the module doc).
pub fn class_of(canonical: &str, shape: &[u64]) -> TensorClass {
    if canonical == "embed_tokens.weight" {
        return TensorClass::Embedding;
    }
    if canonical == "lm_head.weight" {
        return TensorClass::Linear;
    }
    // The expert stacks are `other` (read in place, see `dispatch_extension`).
    if is_expert_stack(canonical, shape) {
        return TensorClass::Other;
    }
    let t = crate::decl::tail(canonical);
    if shape.len() == 2 {
        const LINEARS: [&str; 7] = [
            "attn.q.weight",
            "attn.k.weight",
            "attn.v.weight",
            "attn.o.weight",
            "attn.gate.weight",
            "attn.sink.weight",
            "attn.rel.weight",
        ];
        if LINEARS.contains(&t)
            || t == "attn.k_conv.proj.weight"
            || t == "attn.v_conv.proj.weight"
            || (t.starts_with("gate_") && t.ends_with(".down.weight"))
        {
            return TensorClass::Linear;
        }
    }
    TensorClass::Other
}

/// A routed-expert stack (`[E, N, K]`).
pub fn is_expert_stack(canonical: &str, shape: &[u64]) -> bool {
    let t = crate::decl::tail(canonical);
    shape.len() == 3 && (t == "ffn_gate_up_exps.weight" || t == "ffn_down_exps.weight")
}

/// HF checkpoint name → canonical bundle name (`None` = dropped).
pub fn hf_rename(name: &str) -> Option<String> {
    let n = name.strip_prefix("model.llm.")?;
    match n {
        "embed.weight" => return Some("embed_tokens.weight".into()),
        "embed_norm.weight" => return Some("embed_norm.weight".into()),
        "norm.weight" => return Some("final_norm.weight".into()),
        // the padded unembedding (or the converter's row cut of it)
        "unembed.weight" | "unembed_head.weight" => return Some("lm_head.weight".into()),
        "attn_res.output_query" => return Some("final_in_query".into()),
        "middle_cycle_cross_pass_queries" => return Some("loop_message_queries".into()),
        "middle_cycle_cross_pass_kv_queries" => return Some("loop_message_kv_queries".into()),
        _ => {}
    }
    if let Some(rest) = n.strip_prefix("attn_res.attn_queries.") {
        // the checkpoint indexes the attention-input queries from layer 1
        // (layer 0 reads the embedding directly): attn_queries.N is layer N+1
        // (transformers' Inkling2IndexOffsetWeightRename, offset 1)
        let idx: u32 = rest.parse().ok()?;
        return Some(format!("layers.{}.attn_in_query", idx + 1));
    }
    if let Some(rest) = n.strip_prefix("attn_res.mlp_queries.") {
        let layer: u32 = rest.parse().ok()?;
        return Some(format!("layers.{layer}.ffn_in_query"));
    }
    let rest = n.strip_prefix("layers.")?;
    let (layer_str, tail) = rest.split_once('.')?;
    let layer: u32 = layer_str.parse().ok()?;
    let p = format!("layers.{layer}.");
    let mapped: String = match tail {
        "attn_norm.weight" => "attn_norm.weight".into(),
        "q_input_norm.weight" => "q_norm.weight".into(),
        "k_input_norm.weight" => "k_norm.weight".into(),
        "v_input_norm.weight" => "v_norm.weight".into(),
        "mlp_norm.weight" => "ffn_norm.weight".into(),
        "attn.wq_du.weight" => "attn.q.weight".into(),
        "attn.wk_dv.weight" => "attn.k.weight".into(),
        "attn.wv_dv.weight" => "attn.v.weight".into(),
        "attn.wo_ud.weight" => "attn.o.weight".into(),
        "attn.gate_attn.weight" => "attn.gate.weight".into(),
        "attn.attn_sink_proj.weight" => "attn.sink.weight".into(),
        "attn.wr_du.weight" => "attn.rel.weight".into(),
        "attn.rel_logits_proj.proj" => "attn.rel_proj".into(),
        "attn.q_l2_clip.scale" => "attn.q_scale".into(),
        "attn.rel_l2_clip.scale" => "attn.rel_scale".into(),
        "attn.k_sconv.weight" => "attn.k_conv.weight".into(),
        "attn.v_sconv.weight" => "attn.v_conv.weight".into(),
        "attn.k_sconv.static_w" => "attn.k_conv.static".into(),
        "attn.v_sconv.static_w" => "attn.v_conv.static".into(),
        "attn.k_sconv.weight_proj" => "attn.k_conv.proj.weight".into(),
        "attn.v_sconv.weight_proj" => "attn.v_conv.proj.weight".into(),
        "attn_sconv.weight" => "attn_conv.weight".into(),
        "mlp_sconv.weight" => "ffn_conv.weight".into(),
        "mlp.gate.weight" => "ffn_gate_inp.weight".into(),
        "mlp.gate.bias" => "ffn_gate_inp.bias".into(),
        // The vendor-quantized expert stacks, listed under their codes'
        // names (the reader hides `_scale` / `_amax` /
        // `_outer_scale_denominator` behind them).
        "mlp.experts.w13_weight" => "ffn_gate_up_exps.weight".into(),
        "mlp.experts.w2_weight" => "ffn_down_exps.weight".into(),
        _ => {
            // controllers.{attn,k,v,mlp}.{down,forget,gain}_weight
            let c = tail.strip_prefix("controllers.")?;
            let (which, w) = c.split_once('.')?;
            let gate = match which {
                "attn" => "gate_q",
                "k" => "gate_k",
                "v" => "gate_v",
                "mlp" => "gate_ffn",
                _ => return None,
            };
            let leaf = match w {
                "down_weight" => "down.weight",
                "forget_weight" => "forget.weight",
                "gain_weight" => "gain.weight",
                _ => return None,
            };
            format!("{gate}.{leaf}")
        }
    };
    Some(format!("{p}{mapped}"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn renames_the_text_tower() {
        assert_eq!(
            hf_rename("model.llm.embed.weight").as_deref(),
            Some("embed_tokens.weight")
        );
        assert_eq!(
            hf_rename("model.llm.unembed.weight").as_deref(),
            Some("lm_head.weight")
        );
        assert_eq!(
            hf_rename("model.llm.layers.5.attn.k_sconv.weight_proj").as_deref(),
            Some("layers.5.attn.k_conv.proj.weight")
        );
        assert_eq!(
            hf_rename("model.llm.layers.7.controllers.mlp.gain_weight").as_deref(),
            Some("layers.7.gate_ffn.gain.weight")
        );
        assert_eq!(
            hf_rename("model.llm.attn_res.attn_queries.10").as_deref(),
            Some("layers.11.attn_in_query")
        );
        assert_eq!(
            hf_rename("model.llm.layers.0.mlp.experts.w13_weight").as_deref(),
            Some("layers.0.ffn_gate_up_exps.weight")
        );
        assert_eq!(
            hf_rename("model.llm.layers.21.mlp.experts.w2_weight").as_deref(),
            Some("layers.21.ffn_down_exps.weight")
        );
        assert_eq!(
            hf_rename(HF_UNEMBED_HEAD).as_deref(),
            Some("lm_head.weight")
        );
        assert!(hf_rename("model.visual.proj_in.weight").is_none());
        assert!(hf_rename("model.llm.layers.0.mlp.experts.w13_weight_scale").is_none());
    }

    #[test]
    fn classes_and_config() {
        assert_eq!(
            class_of("layers.3.attn.gate.weight", &[3072, 2304]),
            TensorClass::Linear
        );
        assert_eq!(
            class_of("layers.3.ffn_gate_inp.weight", &[128, 2304]),
            TensorClass::Other
        );
        assert_eq!(
            class_of("layers.3.ffn_gate_up_exps.weight", &[128, 2304, 2304]),
            TensorClass::Other
        );
        let m = Inkling2LoopHfMapper;
        let ext = m
            .dispatch_extension("layers.3.ffn_gate_up_exps.weight", &[128, 2304, 2304])
            .expect("the stacks carry an extension request");
        assert_eq!(ext.class, TensorClass::ExpertStack);
        assert!(ext.needs.contains("nvfp4") && ext.needs.contains("mxfp8"));
        assert!(m
            .dispatch_extension("layers.3.ffn_gate_inp.weight", &[128, 2304])
            .is_none());
        assert_eq!(
            m.row_permutation(
                "model.llm.layers.3.mlp.experts.w13_weight",
                &[128, 2304, 2304]
            ),
            Some(base_format::vendor::RowPermutation::InterleaveRows)
        );
        assert!(m
            .row_permutation(
                "model.llm.layers.3.mlp.experts.w2_weight",
                &[128, 2304, 1152]
            )
            .is_none());
        assert_eq!(
            class_of("layers.9.gate_k.down.weight", &[64, 4608]),
            TensorClass::Linear
        );
        assert_eq!(
            class_of("layers.9.gate_k.gain.weight", &[2304, 64]),
            TensorClass::Other
        );
        assert_eq!(
            class_of("embed_tokens.weight", &[201024, 2304]),
            TensorClass::Embedding
        );
        let c: serde_json::Value = serde_json::json!({
            "model_type": "inkling2_loop", "eos_token_id": 200006,
            "text_config": {"hidden_size": 2304, "num_hidden_layers": 24, "num_attention_heads": 24,
                "num_key_value_heads": 8, "head_dim": 128, "intermediate_size": 1152, "vocab_size": 201024,
                "unpadded_vocab_size": 200058, "rms_norm_eps": 1e-6, "n_routed_experts": 128,
                "num_experts_per_tok": 8, "sliding_window_size": 1024, "final_logit_softcapping": 30.0,
                "loop_config": {"core_start": 6, "core_end": 18, "num_passes": 3, "gate_rank": 64, "is_varloop": false}}
        });
        let cfg = Inkling2LoopHfMapper.config_from_hf(&c).unwrap();
        assert_eq!(cfg.vocab_size, 200058);
        assert_eq!(cfg.num_experts, 128);
        assert_eq!(cfg.eos_token_id, 200006);
        assert_eq!(cfg.swa_layers.len(), 24);
        assert!(
            cfg.swa_layers[0] && !cfg.swa_layers[5] && cfg.swa_layers[6] && !cfg.swa_layers[23]
        );
        let m = cfg.to_config_map();
        assert_eq!(m["ink_loop_passes"], 3);
        assert_eq!(m["ink_embed_rows"], 201024);
        let tensors = vec![
            ("layers.0.attn_norm.weight".to_string(), vec![2304u64]),
            ("layers.0.attn.q.weight".to_string(), vec![3072, 2304]),
            ("layers.0.attn.k.weight".to_string(), vec![1024, 2304]),
            ("layers.5.q_norm.weight".to_string(), vec![2304]),
            ("layers.5.attn.q.weight".to_string(), vec![3072, 2304]),
            ("final_norm.weight".to_string(), vec![2304]),
            ("lm_head.weight".to_string(), vec![200058, 2304]),
        ];
        let groups = Inkling2LoopHfMapper.fold_groups(&tensors, &cfg);
        assert_eq!(groups.len(), 3);
        assert!(groups.iter().all(|g| g.foldable));
    }
}
