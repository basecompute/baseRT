//! Bienenelfe 1 (`model_type = "bienenelfe1"`, Aleph Alpha) — a sandwich-norm
//! MoE decoder with a hybrid sliding / global attention schedule.
//!
//! Every layer (transformers `modeling_bienenelfe1.py`):
//!
//!   - `input_layernorm` → attention → `post_attn_norm` (the post-attention
//!     norm, applied to the attention output before the residual add);
//!   - `post_attention_layernorm` (the pre-FFN norm) → MoE → `post_ffn_norm`
//!     (applied to the FFN output before the residual add);
//!   - attention: GQA, learned per-head q / k RMSNorm, NeoX rotary on the
//!     `sliding_attention` layers (window `sliding_window`, theta
//!     `rope_theta`), NO rotary on the `full_attention` layers (global NoPE),
//!     scale `head_dim^-0.5`;
//!   - MoE: `num_experts` routed SwiGLU experts, top-`num_experts_per_tok`
//!     selected by `router_logits + expert_bias` (f32 logits, the bias for
//!     the selection only), weighted by `sigmoid(router_logit)` of the
//!     selected experts (no renormalization, `norm_topk_prob = false`), plus
//!     one always-on, ungated shared SwiGLU expert;
//!   - plain (not zero-centered) RMSNorm gains everywhere; untied `lm_head`.
//!
//! Canonical names (the bundle's; the runtime alias table in
//! base_weight_store.cpp maps the runtime names onto them):
//!
//! ```text
//!   embed_tokens.weight                         embedding
//!   lm_head.weight                              linear
//!   final_norm.weight                           other
//!   layers.N.input_norm.weight                  other (pre-attention norm)
//!   layers.N.self_attn.{q,k,v,o}_proj.weight    linear
//!   layers.N.self_attn.{q,k}_norm.weight        other
//!   layers.N.post_attention_norm.weight         other (HF `post_attn_norm`: post-attention, pre-residual)
//!   layers.N.post_attn_norm.weight              other (HF `post_attention_layernorm`: pre-FFN)
//!   layers.N.post_ffw_norm.weight               other (HF `post_ffn_norm`: post-FFN, pre-residual)
//!   layers.N.mlp.gate.weight                    other (the f32 router, [E, dim])
//!   layers.N.mlp.gate.e_score_correction_bias   other (HF `moe.router.expert_bias`, f32 [E])
//!   layers.N.ffn_{gate,up,down}_exps.weight     expert_stack (stacked per-expert tensors)
//!   layers.N.mlp.shared_expert.{gate,up,down}_proj.weight   linear
//! ```

use anyhow::Result;

use crate::decl::{dense, moe, Declare, FoldGroup, TensorClass, TensorSet, UpstreamRows};
use crate::{ArchConfig, HfMapper};

pub struct Bienenelfe1HfMapper;

pub const CANONICAL_ARCH: &str = "bienenelfe1";

/// The checkpoint's (wrapper-stripped) tensor names → the canonical names.
/// `stripped` is the name with a leading `model.` removed (or the bare
/// top-level name, e.g. `lm_head.weight`). The per-expert tensors arrive
/// already stacked (`layers.N.mlp.experts.gate_proj.weight`).
pub fn hf_canonical(stripped: &str) -> Option<String> {
    if stripped == "norm.weight" {
        return Some("final_norm.weight".to_string());
    }
    if stripped == "rotary_emb.inv_freq" {
        return None;
    }
    if stripped == "lm_head.weight" || stripped == "embed_tokens.weight" {
        return Some(stripped.to_string());
    }
    // Order matters: the checkpoint's `post_attn_norm` (post-attention) must
    // become `post_attention_norm` before `post_attention_layernorm` (pre-FFN)
    // takes the `post_attn_norm` name.
    let c = stripped
        .replace(".post_attn_norm.", ".post_attention_norm.")
        .replace(".post_attention_layernorm.", ".post_attn_norm.")
        .replace(".post_ffn_norm.", ".post_ffw_norm.")
        .replace(".input_layernorm.", ".input_norm.")
        .replace(
            ".moe.router.expert_bias",
            ".mlp.gate.e_score_correction_bias",
        )
        .replace(".mlp.shared_experts.", ".mlp.shared_expert.")
        .replace(".mlp.experts.gate_proj.weight", ".ffn_gate_exps.weight")
        .replace(".mlp.experts.up_proj.weight", ".ffn_up_exps.weight")
        .replace(".mlp.experts.down_proj.weight", ".ffn_down_exps.weight");
    Some(c)
}

const SHEXP_LINEARS: [&str; 3] = [
    "mlp.shared_expert.gate_proj.weight",
    "mlp.shared_expert.up_proj.weight",
    "mlp.shared_expert.down_proj.weight",
];

fn class_of(canonical: &str, shape: &[u64]) -> TensorClass {
    if moe::is_stack(canonical, shape) {
        return TensorClass::ExpertStack;
    }
    if SHEXP_LINEARS.contains(&crate::decl::tail(canonical)) {
        return TensorClass::Linear;
    }
    // embed_tokens (embedding), lm_head + q/k/v/o (linear), the rest other
    // (norms, the f32 router and its selection bias).
    dense::class(canonical, shape)
}

impl HfMapper for Bienenelfe1HfMapper {
    fn canonical_arch(&self) -> &'static str {
        CANONICAL_ARCH
    }

    fn config_from_hf(&self, c: &serde_json::Value) -> Result<ArchConfig> {
        let tc = c.get("text_config").unwrap_or(c);
        let u32_v =
            |v: &serde_json::Value, k: &str| v.get(k).and_then(|x| x.as_u64()).map(|n| n as u32);
        // The config class deletes `intermediate_size`: the only dense FFN is
        // the shared expert, `shared_expert_intermediate_size` wide.
        let shexp = u32_v(tc, "shared_expert_intermediate_size")
            .or_else(|| u32_v(tc, "moe_intermediate_size"))
            .unwrap_or(0);
        let mut tcv = tc.clone();
        if tcv.get("intermediate_size").is_none() {
            if let Some(o) = tcv.as_object_mut() {
                o.insert("intermediate_size".into(), serde_json::json!(shexp));
            }
        }
        let mut config = crate::llama::hf_generic_config(&tcv)?;
        crate::backfill_wrapper_token_ids(&mut config, c);
        config.intermediate_size = shexp;
        config.tie_word_embeddings = tc
            .get("tie_word_embeddings")
            .and_then(|v| v.as_bool())
            .unwrap_or(false);

        // MoE: every layer.
        config.num_experts = u32_v(tc, "num_experts").unwrap_or(384);
        config.num_experts_per_tok = u32_v(tc, "num_experts_per_tok").unwrap_or(6);
        config.moe_intermediate_size = u32_v(tc, "moe_intermediate_size").unwrap_or(192);
        config.norm_topk_prob = tc
            .get("norm_topk_prob")
            .and_then(|v| v.as_bool())
            .unwrap_or(false);
        config.num_shared_experts = 1;
        config.expert_gating = 1; // sigmoid weights

        // Attention schedule: `layer_types`, else every 5th layer global.
        let n_layers = config.num_hidden_layers as usize;
        config.sliding_window = u32_v(tc, "sliding_window").unwrap_or(513);
        let sliding: Vec<bool> = match tc.get("layer_types").and_then(|v| v.as_array()) {
            Some(arr) => arr
                .iter()
                .map(|v| {
                    v.as_str()
                        .map(|s| s == "sliding_attention")
                        .unwrap_or(false)
                })
                .collect(),
            None => (0..n_layers).map(|i| (i + 1) % 5 != 0).collect(),
        };
        if sliding.len() != n_layers {
            anyhow::bail!(
                "bienenelfe1: layer_types has {} entries for {} layers",
                sliding.len(),
                n_layers
            );
        }
        // Global layers are NoPE (the reference ropes only the sliding ones
        // when a sliding window is configured).
        config.nope_layers = sliding.iter().map(|&s| !s).collect();
        config.swa_layers = sliding.clone();
        config.per_layer_attn = sliding
            .iter()
            .map(|&s| if s { "sliding" } else { "global" }.to_string())
            .collect();
        Ok(config)
    }

    fn tensor_class(&self, canonical: &str, shape: &[u64]) -> TensorClass {
        class_of(canonical, shape)
    }

    fn fold_groups(&self, tensors: &[(String, Vec<u64>)], cfg: &ArchConfig) -> Vec<FoldGroup> {
        let set = TensorSet::new(tensors);
        let no_shift = |_: &str| 0.0f32;
        let mut d = Declare::new(&set, &no_shift);
        for layer in set.layers() {
            let p = format!("layers.{layer}.");
            // input_norm → q / k / v (its only consumers).
            d.gamma(
                "attn",
                Some(layer),
                format!("{p}input_norm.weight"),
                &[
                    format!("{p}self_attn.q_proj.weight"),
                    format!("{p}self_attn.k_proj.weight"),
                    format!("{p}self_attn.v_proj.weight"),
                ],
            );
            // v rows → o columns (no v norm, attention is linear in V).
            d.rows(
                "o",
                Some(layer),
                format!("{p}self_attn.v_proj.weight"),
                format!("{p}self_attn.o_proj.weight"),
                UpstreamRows::All,
            );
            // No input-side `moe` group: the pre-FFN norm also feeds the f32
            // router (`other`). The experts' and the shared expert's down
            // projections take the up rows' scale (gated SwiGLU).
            moe::down_group(
                &mut d,
                layer,
                "ffn_gate_up_exps.weight",
                "ffn_up_exps.weight",
                "ffn_down_exps.weight",
            );
            dense::shared_expert_down(&mut d, layer);
        }
        dense::head_group(&mut d, cfg);
        d.finish()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn renames() {
        assert_eq!(
            hf_canonical("layers.3.post_attn_norm.weight").as_deref(),
            Some("layers.3.post_attention_norm.weight")
        );
        assert_eq!(
            hf_canonical("layers.3.post_attention_layernorm.weight").as_deref(),
            Some("layers.3.post_attn_norm.weight")
        );
        assert_eq!(
            hf_canonical("layers.3.post_ffn_norm.weight").as_deref(),
            Some("layers.3.post_ffw_norm.weight")
        );
        assert_eq!(
            hf_canonical("layers.3.moe.router.expert_bias").as_deref(),
            Some("layers.3.mlp.gate.e_score_correction_bias")
        );
        assert_eq!(
            hf_canonical("layers.3.mlp.shared_experts.up_proj.weight").as_deref(),
            Some("layers.3.mlp.shared_expert.up_proj.weight")
        );
        assert_eq!(
            hf_canonical("layers.3.mlp.experts.down_proj.weight").as_deref(),
            Some("layers.3.ffn_down_exps.weight")
        );
        assert_eq!(
            hf_canonical("norm.weight").as_deref(),
            Some("final_norm.weight")
        );
    }

    #[test]
    fn classes() {
        let m = Bienenelfe1HfMapper;
        assert_eq!(
            m.tensor_class("layers.0.ffn_gate_exps.weight", &[384, 192, 1024]),
            TensorClass::ExpertStack
        );
        assert_eq!(
            m.tensor_class("layers.0.mlp.shared_expert.down_proj.weight", &[1024, 192]),
            TensorClass::Linear
        );
        assert_eq!(
            m.tensor_class("layers.0.mlp.gate.weight", &[384, 1024]),
            TensorClass::Other
        );
        assert_eq!(
            m.tensor_class("layers.0.self_attn.q_proj.weight", &[2560, 1024]),
            TensorClass::Linear
        );
        assert_eq!(
            m.tensor_class("embed_tokens.weight", &[128000, 1024]),
            TensorClass::Embedding
        );
    }
}
