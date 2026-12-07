use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};

use anyhow::{anyhow, bail, Context, Result};
use candle_core::safetensors::MmapedSafetensors;
use candle_core::{DType, Device, IndexOp, Tensor};
use hf_hub::{api::sync::ApiBuilder, Repo, RepoType};
use indexmap::IndexMap;
use serde::Deserialize;
use sha2::{Digest, Sha256};
use serde_json::Value;
use tokenizers::Tokenizer;

use crate::backend::{LanguageModelBackend, LayerModuleIo, LoraAdapter};
use crate::config::{ExportStrategy, Settings};
use crate::dataset::{is_hf_path, Prompt};
use crate::math::{winsorize_in_place, Mat2D};
use crate::scorers::PairedScoreRecord;
use crate::template::{
    apply_system_role, chat_template_supports_system_role, render_chat_template, strip_cot_blocks,
    ChatMessage,
};

#[derive(Debug, Clone, Deserialize)]
pub struct TransformerArchConfig {
    #[serde(default)]
    pub architectures: Vec<String>,
    #[serde(default)]
    pub model_type: String,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    #[serde(default)]
    pub num_key_value_heads: Option<usize>,
    #[serde(default)]
    pub head_dim: Option<usize>,
    pub vocab_size: usize,
    #[serde(default = "default_rms_eps")]
    pub rms_norm_eps: f64,
    #[serde(default = "default_rope_theta")]
    pub rope_theta: f64,
    #[serde(default)]
    pub tie_word_embeddings: bool,
    #[serde(default)]
    pub hidden_act: Option<String>,
    #[serde(default)]
    pub eos_token_id: Option<EosTokenId>,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(untagged)]
pub enum EosTokenId {
    Single(u32),
    Multiple(Vec<u32>),
}

impl EosTokenId {
    pub fn contains(&self, token_id: u32) -> bool {
        match self {
            Self::Single(id) => *id == token_id,
            Self::Multiple(ids) => ids.contains(&token_id),
        }
    }
}

fn default_rms_eps() -> f64 {
    1e-5
}

fn default_rope_theta() -> f64 {
    10_000.0
}

impl TransformerArchConfig {
    pub fn kv_heads(&self) -> usize {
        self.num_key_value_heads.unwrap_or(self.num_attention_heads)
    }

    pub fn head_dim(&self) -> usize {
        self.head_dim
            .unwrap_or(self.hidden_size / self.num_attention_heads.max(1))
    }

    pub fn is_gemma(&self) -> bool {
        self.model_type.to_lowercase().contains("gemma")
            || self
                .architectures
                .iter()
                .any(|a| a.to_lowercase().contains("gemma"))
    }

    pub fn uses_gelu(&self) -> bool {
        if self.is_gemma() {
            return true;
        }
        matches!(
            self.hidden_act.as_deref(),
            Some("gelu" | "gelu_pytorch_tanh" | "gelu_new")
        )
    }
}

type SinglePromptLayerIo = IndexMap<String, (Vec<f64>, Vec<f64>)>;
type LayerIoAccum = IndexMap<String, (Vec<f64>, Vec<f64>, usize, usize)>;

struct LinearProj {
    weight: Tensor,
    bias: Option<Tensor>,
}

impl LinearProj {
    fn forward_3d(&self, x: &Tensor, adapter: Option<&LoraAdapter>) -> Result<Tensor> {
        let (b, s, d_in) = x.dims3()?;
        let x2 = x.reshape((b * s, d_in))?;
        let y2 = self.forward_2d(&x2, adapter)?;
        let d_out = y2.dim(1)?;
        Ok(y2.reshape((b, s, d_out))?)
    }

    fn forward_2d(&self, x2: &Tensor, adapter: Option<&LoraAdapter>) -> Result<Tensor> {
        let x_f32 = x2.to_dtype(DType::F32)?;
        let w_f32 = self.weight.to_dtype(DType::F32)?;
        let mut out = x_f32.matmul(&w_f32.t()?)?;

        if let Some(ad) = adapter {
            let dev = x2.device();
            let r = ad.lora_a.rows;
            let d_in = ad.lora_a.cols;
            let d_out = ad.lora_b.rows;
            let a_t = Tensor::from_vec(ad.lora_a.to_f32_vec(), (r, d_in), dev)?;
            let b_t = Tensor::from_vec(ad.lora_b.to_f32_vec(), (d_out, r), dev)?;
            let lowrank = x_f32.matmul(&a_t.t()?)?.matmul(&b_t.t()?)?;
            out = (out + lowrank)?;

            if ad.preserve_row_norms {
                let base_norms = w_f32.sqr()?.sum(1)?.sqrt()?.clamp(1e-12, f64::MAX)?;
                let w_eff = (&w_f32 + b_t.matmul(&a_t)?)?;
                let eff_norms = w_eff.sqr()?.sum(1)?.sqrt()?.clamp(1e-12, f64::MAX)?;
                let scale = (base_norms / eff_norms)?.unsqueeze(0)?;
                out = out.broadcast_mul(&scale)?;
            }
        }

        if let Some(bias) = &self.bias {
            let b_f32 = bias.to_dtype(DType::F32)?.unsqueeze(0)?;
            out = out.broadcast_add(&b_f32)?;
        }
        Ok(out)
    }
}

struct DecoderLayer {
    input_norm: Tensor,
    post_attn_norm: Tensor,
    q_proj: LinearProj,
    k_proj: LinearProj,
    v_proj: LinearProj,
    o_proj: LinearProj,
    q_norm: Option<Tensor>,
    k_norm: Option<Tensor>,
    gate_proj: LinearProj,
    up_proj: LinearProj,
    down_proj: LinearProj,
}

pub struct ModelAssets {
    pub root_dir: PathBuf,
    pub config_path: PathBuf,
    pub tokenizer_path: PathBuf,
    pub tokenizer_config_path: Option<PathBuf>,
    pub generation_config_path: Option<PathBuf>,
    pub weight_files: Vec<PathBuf>,
}

/// Resolves model files from either a local folder or Hugging Face Hub cache/download.
pub fn resolve_model_assets(model_id_or_path: &str, commit: Option<&str>) -> Result<ModelAssets> {
    let local = Path::new(model_id_or_path);
    if local.is_dir() {
        let config_path = local.join("config.json");
        let tokenizer_path = local.join("tokenizer.json");
        if !config_path.is_file() {
            bail!("missing config.json in {}", local.display());
        }
        if !tokenizer_path.is_file() {
            bail!("missing tokenizer.json in {}", local.display());
        }
        let weight_files = resolve_local_safetensors(local)?;
        let tok_cfg = local.join("tokenizer_config.json");
        let gen_cfg = local.join("generation_config.json");
        return Ok(ModelAssets {
            root_dir: local.to_path_buf(),
            config_path,
            tokenizer_path,
            tokenizer_config_path: tok_cfg.is_file().then_some(tok_cfg),
            generation_config_path: gen_cfg.is_file().then_some(gen_cfg),
            weight_files,
        });
    }

    if !is_hf_path(model_id_or_path) {
        bail!(
            "model '{}' is neither an existing local directory nor a valid Hugging Face repo ID",
            model_id_or_path
        );
    }

    let api = ApiBuilder::new().build()?;
    let repo = match commit {
        Some(rev) => api.repo(Repo::with_revision(
            model_id_or_path.to_string(),
            RepoType::Model,
            rev.to_string(),
        )),
        None => api.model(model_id_or_path.to_string()),
    };

    let config_path = repo.get("config.json")?;
    let tokenizer_path = repo.get("tokenizer.json")?;
    let tokenizer_config_path = repo.get("tokenizer_config.json").ok();
    let generation_config_path = repo.get("generation_config.json").ok();

    let weight_files = if let Ok(index_path) = repo.get("model.safetensors.index.json") {
        let idx_str = fs::read_to_string(&index_path)?;
        let idx_json: Value = serde_json::from_str(&idx_str)?;
        let weight_map = idx_json
            .get("weight_map")
            .and_then(Value::as_object)
            .ok_or_else(|| anyhow!("invalid model.safetensors.index.json"))?;
        let mut shard_names: Vec<String> = weight_map
            .values()
            .filter_map(|v| v.as_str().map(str::to_string))
            .collect();
        shard_names.sort();
        shard_names.dedup();
        let mut paths = Vec::with_capacity(shard_names.len());
        for shard in shard_names {
            paths.push(repo.get(&shard)?);
        }
        paths
    } else {
        vec![repo.get("model.safetensors")?]
    };

    let root_dir = config_path
        .parent()
        .unwrap_or_else(|| Path::new("."))
        .to_path_buf();

    Ok(ModelAssets {
        root_dir,
        config_path,
        tokenizer_path,
        tokenizer_config_path,
        generation_config_path,
        weight_files,
    })
}

fn resolve_local_safetensors(dir: &Path) -> Result<Vec<PathBuf>> {
    let single = dir.join("model.safetensors");
    if single.is_file() {
        return Ok(vec![single]);
    }
    let index = dir.join("model.safetensors.index.json");
    if index.is_file() {
        let idx_str = fs::read_to_string(&index)?;
        let idx_json: Value = serde_json::from_str(&idx_str)?;
        let weight_map = idx_json
            .get("weight_map")
            .and_then(Value::as_object)
            .ok_or_else(|| anyhow!("invalid model.safetensors.index.json"))?;
        let mut shard_names: Vec<String> = weight_map
            .values()
            .filter_map(|v| v.as_str().map(str::to_string))
            .collect();
        shard_names.sort();
        shard_names.dedup();
        return Ok(shard_names.into_iter().map(|s| dir.join(s)).collect());
    }
    bail!(
        "no model.safetensors or model.safetensors.index.json found in {}",
        dir.display()
    );
}

/// Pure-Rust CausalLM engine backed by memory-mapped `safetensors` and `candle-core`,
/// supporting Llama, Qwen2, Qwen3, Mistral, and Gemma2 families with layer residual
/// and module I/O introspection.
pub struct CandleCausalLM {
    pub model_name: String,
    pub assets: ModelAssets,
    pub arch: TransformerArchConfig,
    pub device: Device,
    tokenizer: Tokenizer,
    chat_template: Option<String>,
    supports_system_role: bool,
    bos_token: String,
    eos_token: String,
    cot_blocks: Vec<(String, String)>,
    embed_tokens: Tensor,
    layers: Vec<DecoderLayer>,
    final_norm: Tensor,
    lm_head: Tensor,
    rope_cos: Tensor,
    rope_sin: Tensor,
    /// Active LoRA overlays keyed by `(layer_idx, component_name)`.
    pub adapters: HashMap<(usize, String), LoraAdapter>,
}

impl CandleCausalLM {
    pub fn load(settings: &Settings) -> Result<Self> {
        let assets = resolve_model_assets(&settings.model, settings.model_commit.as_deref())?;
        let cfg_text = fs::read_to_string(&assets.config_path)?;
        let raw_cfg: Value = serde_json::from_str(&cfg_text)?;
        let effective_cfg_val = raw_cfg.get("text_config").unwrap_or(&raw_cfg);
        let arch: TransformerArchConfig = serde_json::from_value(effective_cfg_val.clone())
            .context("unsupported or malformed Transformer config.json")?;

        let tokenizer = Tokenizer::from_file(&assets.tokenizer_path)
            .map_err(|e| anyhow!("failed loading tokenizer.json: {e}"))?;

        let (chat_template, bos_token, eos_token) =
            read_tokenizer_template_meta(assets.tokenizer_config_path.as_deref());
        let supports_system_role = match &chat_template {
            Some(tmpl) => chat_template_supports_system_role(tmpl),
            None => true,
        };

        let device = select_device()?;
        // SAFETY: `assets.weight_files` are verified existing read-only safetensors files on disk.
        let mmap = unsafe { MmapedSafetensors::multi(&assets.weight_files)? };

        let load_t = |name: &str| -> Result<Tensor> {
            mmap.load(name, &device)
                .with_context(|| format!("missing tensor '{name}' in safetensors"))
        };
        let load_opt = |name: &str| -> Option<Tensor> { mmap.load(name, &device).ok() };

        let prefix = if load_opt("model.embed_tokens.weight").is_some() {
            "model"
        } else if load_opt("language_model.model.embed_tokens.weight").is_some() {
            "language_model.model"
        } else {
            ""
        };
        let pfx = |s: &str| -> String {
            if prefix.is_empty() {
                s.to_string()
            } else {
                format!("{prefix}.{s}")
            }
        };

        let embed_tokens = load_t(&pfx("embed_tokens.weight"))?;
        let final_norm = load_t(&pfx("norm.weight"))?;
        let lm_head = if arch.tie_word_embeddings {
            load_opt("lm_head.weight").unwrap_or_else(|| embed_tokens.clone())
        } else {
            load_opt("lm_head.weight").unwrap_or_else(|| embed_tokens.clone())
        };

        let mut layers = Vec::with_capacity(arch.num_hidden_layers);
        for i in 0..arch.num_hidden_layers {
            let lp = pfx(&format!("layers.{i}"));
            let load_proj = |sub: &str| -> Result<LinearProj> {
                Ok(LinearProj {
                    weight: load_t(&format!("{lp}.{sub}.weight"))?,
                    bias: load_opt(&format!("{lp}.{sub}.bias")),
                })
            };

            let post_attn_norm = load_opt(&format!("{lp}.post_attention_layernorm.weight"))
                .or_else(|| load_opt(&format!("{lp}.pre_feedforward_layernorm.weight")))
                .ok_or_else(|| anyhow!("missing post_attention_layernorm in layer {i}"))?;

            layers.push(DecoderLayer {
                input_norm: load_t(&format!("{lp}.input_layernorm.weight"))?,
                post_attn_norm,
                q_proj: load_proj("self_attn.q_proj")?,
                k_proj: load_proj("self_attn.k_proj")?,
                v_proj: load_proj("self_attn.v_proj")?,
                o_proj: load_proj("self_attn.o_proj")?,
                q_norm: load_opt(&format!("{lp}.self_attn.q_norm.weight")),
                k_norm: load_opt(&format!("{lp}.self_attn.k_norm.weight")),
                gate_proj: load_proj("mlp.gate_proj")?,
                up_proj: load_proj("mlp.up_proj")?,
                down_proj: load_proj("mlp.down_proj")?,
            });
        }

        let (rope_cos, rope_sin) =
            precompute_rope_cache(arch.head_dim(), 4096, arch.rope_theta, &device)?;

        Ok(Self {
            model_name: settings.model.clone(),
            assets,
            arch,
            device,
            tokenizer,
            chat_template,
            supports_system_role,
            bos_token,
            eos_token,
            cot_blocks: settings.chain_of_thought_blocks.clone(),
            embed_tokens,
            layers,
            final_norm,
            lm_head,
            rope_cos,
            rope_sin,
            adapters: HashMap::new(),
        })
    }

    pub fn format_prompt(&self, prompt: &Prompt) -> Result<String> {
        let mut msgs = Vec::with_capacity(2);
        if !prompt.system.is_empty() {
            msgs.push(ChatMessage::new("system", prompt.system.clone()));
        }
        msgs.push(ChatMessage::new("user", prompt.user.clone()));
        let effective = apply_system_role(&msgs, self.supports_system_role);

        if let Some(tmpl) = &self.chat_template {
            if let Ok(rendered) =
                render_chat_template(tmpl, &effective, true, &self.bos_token, &self.eos_token)
            {
                return Ok(rendered);
            }
        }

        // Clean ChatML fallback when tokenizer_config.json has no Jinja template
        let mut out = String::new();
        for m in &effective {
            out.push_str(&format!("<|im_start|>{}\n{}<|im_end|>\n", m.role, m.content));
        }
        out.push_str("<|im_start|>assistant\n");
        Ok(out)
    }

    fn encode_prompt_ids(&self, prompt: &Prompt) -> Result<Vec<u32>> {
        let formatted = self.format_prompt(prompt)?;
        let enc = self
            .tokenizer
            .encode(formatted, false)
            .map_err(|e| anyhow!("tokenizer encode failed: {e}"))?;
        let mut ids = enc.get_ids().to_vec();
        if ids.is_empty() {
            ids.push(0);
        }
        Ok(ids)
    }

    fn rms_norm(&self, x: &Tensor, weight: &Tensor) -> Result<Tensor> {
        let x_f32 = x.to_dtype(DType::F32)?;
        let hidden = x_f32.dim(candle_core::D::Minus1)?;
        let variance = (x_f32.sqr()?.sum_keepdim(candle_core::D::Minus1)? / (hidden as f64))?;
        let normed = x_f32.broadcast_div(&(variance + self.arch.rms_norm_eps)?.sqrt()?)?;
        let mut w_f32 = weight.to_dtype(DType::F32)?;
        if self.arch.is_gemma() {
            w_f32 = (w_f32 + 1.0)?;
        }
        Ok(normed.broadcast_mul(&w_f32)?)
    }

    fn apply_rope(&self, x: &Tensor, seq_len: usize) -> Result<Tensor> {
        // x shape: (1, n_heads, seq_len, head_dim)
        let half = self.arch.head_dim() / 2;
        let cos = self
            .rope_cos
            .narrow(0, 0, seq_len)?
            .unsqueeze(0)?
            .unsqueeze(0)?;
        let sin = self
            .rope_sin
            .narrow(0, 0, seq_len)?
            .unsqueeze(0)?
            .unsqueeze(0)?;
        let x1 = x.narrow(3, 0, half)?;
        let x2 = x.narrow(3, half, half)?;
        let rot1 = (x1.broadcast_mul(&cos)? - x2.broadcast_mul(&sin)?)?;
        let rot2 = (x2.broadcast_mul(&cos)? + x1.broadcast_mul(&sin)?)?;
        Ok(Tensor::cat(&[&rot1, &rot2], 3)?)
    }

    /// Runs a single sequence `(1, seq_len)` through the full decoder stack, optionally collecting
    /// final-token residual vectors and/or final-token modifiable module `(input, output)` pairs.
    fn forward_inspect(
        &self,
        token_ids: &[u32],
        collect_residuals: bool,
        mut io_collector: Option<&mut Vec<SinglePromptLayerIo>>,
    ) -> Result<(Tensor, Vec<Vec<f64>>)> {
        let seq_len = token_ids.len();
        let ids_t = Tensor::from_vec(token_ids.to_vec(), (1, seq_len), &self.device)?;
        let emb_f32 = self.embed_tokens.to_dtype(DType::F32)?;
        let mut hidden = emb_f32
            .index_select(&ids_t.flatten_all()?, 0)?
            .reshape((1, seq_len, self.arch.hidden_size))?;

        if self.arch.is_gemma() {
            hidden = (hidden * (self.arch.hidden_size as f64).sqrt())?;
        }

        let mut residuals = Vec::new();
        if collect_residuals {
            let last_tok: Vec<f32> = hidden.i((0, seq_len - 1))?.to_vec1()?;
            residuals.push(last_tok.into_iter().map(f64::from).collect());
        }

        let n_heads = self.arch.num_attention_heads;
        let kv_heads = self.arch.kv_heads();
        let head_dim = self.arch.head_dim();
        let n_rep = (n_heads / kv_heads.max(1)).max(1);
        let scale = 1.0 / (head_dim as f64).sqrt();
        let causal_mask = build_causal_mask(seq_len, &self.device)?;

        for (layer_idx, layer) in self.layers.iter().enumerate() {
            let residual = hidden.clone();
            let normed = self.rms_norm(&hidden, &layer.input_norm)?;

            let mut q = layer
                .q_proj
                .forward_3d(&normed, None)?
                .reshape((1, seq_len, n_heads, head_dim))?;
            let mut k = layer
                .k_proj
                .forward_3d(&normed, None)?
                .reshape((1, seq_len, kv_heads, head_dim))?;
            let v = layer
                .v_proj
                .forward_3d(&normed, None)?
                .reshape((1, seq_len, kv_heads, head_dim))?
                .transpose(1, 2)?
                .contiguous()?;

            if let Some(qn) = &layer.q_norm {
                q = self.rms_norm(&q, qn)?;
            }
            if let Some(kn) = &layer.k_norm {
                k = self.rms_norm(&k, kn)?;
            }

            let q = self.apply_rope(&q.transpose(1, 2)?.contiguous()?, seq_len)?;
            let k = self.apply_rope(&k.transpose(1, 2)?.contiguous()?, seq_len)?;

            let (k, v) = if n_rep > 1 {
                (repeat_kv(&k, n_rep)?, repeat_kv(&v, n_rep)?)
            } else {
                (k, v)
            };

            let mut scores = (q.matmul(&k.transpose(2, 3)?.contiguous()?)? * scale)?;
            if let Some(mask) = &causal_mask {
                scores = scores.broadcast_add(mask)?;
            }
            let probs = candle_nn::ops::softmax_last_dim(&scores)?;
            let attn_ctx = probs
                .matmul(&v)?
                .transpose(1, 2)?
                .contiguous()?
                .reshape((1, seq_len, n_heads * head_dim))?;

            let o_adapter = self
                .adapters
                .get(&(layer_idx, "self_attn.o_proj".to_string()));
            let attn_out = layer.o_proj.forward_3d(&attn_ctx, o_adapter)?;

            let mut layer_io_map = IndexMap::new();
            if io_collector.is_some() {
                let o_in: Vec<f32> = attn_ctx.i((0, seq_len - 1))?.to_vec1()?;
                let o_out: Vec<f32> = attn_out.i((0, seq_len - 1))?.to_vec1()?;
                layer_io_map.insert(
                    "self_attn.o_proj".to_string(),
                    (
                        o_in.into_iter().map(f64::from).collect(),
                        o_out.into_iter().map(f64::from).collect(),
                    ),
                );
            }

            hidden = (residual + attn_out)?;

            // Feed-forward MLP block
            let residual_mlp = hidden.clone();
            let mlp_normed = self.rms_norm(&hidden, &layer.post_attn_norm)?;
            let gate = layer.gate_proj.forward_3d(&mlp_normed, None)?;
            let up = layer.up_proj.forward_3d(&mlp_normed, None)?;
            let activated = if self.arch.uses_gelu() {
                gate.gelu()?
            } else {
                candle_nn::ops::silu(&gate)?
            };
            let mlp_mid = (activated * up)?;

            let down_adapter = self
                .adapters
                .get(&(layer_idx, "mlp.down_proj".to_string()));
            let mlp_out = layer.down_proj.forward_3d(&mlp_mid, down_adapter)?;

            if let Some(collector) = io_collector.as_deref_mut() {
                let d_in: Vec<f32> = mlp_mid.i((0, seq_len - 1))?.to_vec1()?;
                let d_out: Vec<f32> = mlp_out.i((0, seq_len - 1))?.to_vec1()?;
                layer_io_map.insert(
                    "mlp.down_proj".to_string(),
                    (
                        d_in.into_iter().map(f64::from).collect(),
                        d_out.into_iter().map(f64::from).collect(),
                    ),
                );
                collector.push(layer_io_map);
            }

            hidden = (residual_mlp + mlp_out)?;

            if collect_residuals {
                let last_tok: Vec<f32> = hidden.i((0, seq_len - 1))?.to_vec1()?;
                residuals.push(last_tok.into_iter().map(f64::from).collect());
            }
        }

        let normed_final = self.rms_norm(&hidden, &self.final_norm)?;
        let last_hidden = normed_final.i((0, seq_len - 1))?.unsqueeze(0)?;
        let lm_head_f32 = self.lm_head.to_dtype(DType::F32)?;
        let logits = last_hidden.matmul(&lm_head_f32.t()?)?.squeeze(0)?;

        Ok((logits, residuals))
    }

    /// Exports either a merged standalone Hugging Face `safetensors` directory (with sharding)
    /// or a PEFT-compatible LoRA adapter directory (`adapter_model.safetensors` + `adapter_config.json`).
    pub fn export_to_directory(
        &self,
        settings: &Settings,
        out_dir: &Path,
        strategy: ExportStrategy,
        modifier_name: &str,
        score_records: &[PairedScoreRecord],
        params_summary: &IndexMap<String, String>,
    ) -> Result<()> {
        fs::create_dir_all(out_dir)?;

        match strategy {
            ExportStrategy::Merge => self.export_merged_safetensors(settings, out_dir)?,
            ExportStrategy::Adapter => self.export_lora_adapter(out_dir)?,
        }

        // Write Hugging Face Model Card README.md
        let card = build_model_card(settings, modifier_name, score_records, params_summary);
        fs::write(out_dir.join("README.md"), card)?;

        // Write reproducibility metadata (`reproduce/reproduce.json`) with SHA-256 checksum
        let repro_dir = out_dir.join("reproduce");
        fs::create_dir_all(&repro_dir)?;
        let cfg_bytes = fs::read(&self.assets.config_path).unwrap_or_default();
        let cfg_sha256 = hex::encode(Sha256::digest(&cfg_bytes));
        let repro_json = serde_json::json!({
            "heretic_engine": "heretic-rs",
            "version": env!("CARGO_PKG_VERSION"),
            "base_model": settings.model,
            "base_config_sha256": cfg_sha256,
            "modifier": modifier_name,
            "parameters": params_summary,
            "scores": score_records,
            "settings": settings,
        });
        fs::write(
            repro_dir.join("reproduce.json"),
            serde_json::to_string_pretty(&repro_json)?,
        )?;

        Ok(())
    }

    fn export_merged_safetensors(&self, settings: &Settings, out_dir: &Path) -> Result<()> {
        let max_shard_bytes = settings.max_shard_size.to_bytes()? as usize;
        // SAFETY: Read-only memory map of validated base model safetensors files.
        let mmap = unsafe { MmapedSafetensors::multi(&self.assets.weight_files)? };
        let orig_tensors = mmap.tensors();

        let prefix = if orig_tensors.iter().any(|(n, _)| n == "model.embed_tokens.weight") {
            "model."
        } else if orig_tensors
            .iter()
            .any(|(n, _)| n == "language_model.model.embed_tokens.weight")
        {
            "language_model.model."
        } else {
            ""
        };

        // Build map of tensor names -> modified or original Tensor
        let mut final_tensors: Vec<(String, Tensor)> = Vec::with_capacity(orig_tensors.len());
        for (name, _) in &orig_tensors {
            let orig_t = mmap.load(name, &Device::Cpu)?;
            let orig_dtype = orig_t.dtype();

            let mut maybe_merged: Option<Tensor> = None;
            if let Some(rest) = name.strip_prefix(prefix) {
                if let Some(after_layers) = rest.strip_prefix("layers.") {
                    if let Some((idx_str, tail)) = after_layers.split_once('.') {
                        if let (Ok(layer_idx), Some(comp)) =
                            (idx_str.parse::<usize>(), tail.strip_suffix(".weight"))
                        {
                            if let Some(ad) = self.adapters.get(&(layer_idx, comp.to_string())) {
                                let w_f32 = orig_t.to_dtype(DType::F32)?;
                                let a_t = Tensor::from_vec(
                                    ad.lora_a.to_f32_vec(),
                                    (ad.lora_a.rows, ad.lora_a.cols),
                                    &Device::Cpu,
                                )?;
                                let b_t = Tensor::from_vec(
                                    ad.lora_b.to_f32_vec(),
                                    (ad.lora_b.rows, ad.lora_b.cols),
                                    &Device::Cpu,
                                )?;
                                let mut w_eff = (&w_f32 + b_t.matmul(&a_t)?)?;
                                if ad.preserve_row_norms {
                                    let base_norms = w_f32
                                        .sqr()?
                                        .sum_keepdim(1)?
                                        .sqrt()?
                                        .clamp(1e-12, f64::MAX)?;
                                    let eff_norms = w_eff
                                        .sqr()?
                                        .sum_keepdim(1)?
                                        .sqrt()?
                                        .clamp(1e-12, f64::MAX)?;
                                    w_eff = w_eff.broadcast_mul(&(base_norms / eff_norms)?)?;
                                }
                                maybe_merged = Some(w_eff.to_dtype(orig_dtype)?);
                            }
                        }
                    }
                }
            }

            final_tensors.push((name.clone(), maybe_merged.unwrap_or(orig_t)));
        }

        // Group into shards respecting `max_shard_bytes`
        let mut shards: Vec<HashMap<String, Tensor>> = Vec::new();
        let mut current_shard: HashMap<String, Tensor> = HashMap::new();
        let mut current_bytes = 0usize;
        let mut total_bytes = 0usize;

        for (name, tensor) in final_tensors {
            let t_bytes = tensor.elem_count() * tensor.dtype().size_in_bytes();
            total_bytes += t_bytes;
            if !current_shard.is_empty() && current_bytes + t_bytes > max_shard_bytes {
                shards.push(current_shard);
                current_shard = HashMap::new();
                current_bytes = 0;
            }
            current_bytes += t_bytes;
            current_shard.insert(name, tensor);
        }
        if !current_shard.is_empty() {
            shards.push(current_shard);
        }

        if shards.len() <= 1 {
            if let Some(single) = shards.into_iter().next() {
                candle_core::safetensors::save(&single, out_dir.join("model.safetensors"))?;
            }
        } else {
            let n_shards = shards.len();
            let mut weight_map = serde_json::Map::new();
            for (idx, shard) in shards.into_iter().enumerate() {
                let shard_fname = format!("model-{:05}-of-{:05}.safetensors", idx + 1, n_shards);
                for tensor_name in shard.keys() {
                    weight_map.insert(tensor_name.clone(), Value::String(shard_fname.clone()));
                }
                candle_core::safetensors::save(&shard, out_dir.join(&shard_fname))?;
            }
            let index_json = serde_json::json!({
                "metadata": { "total_size": total_bytes },
                "weight_map": weight_map,
            });
            fs::write(
                out_dir.join("model.safetensors.index.json"),
                serde_json::to_string_pretty(&index_json)?,
            )?;
        }

        // Copy auxiliary Hugging Face model config & tokenizer files
        fs::copy(&self.assets.config_path, out_dir.join("config.json"))?;
        fs::copy(&self.assets.tokenizer_path, out_dir.join("tokenizer.json"))?;
        if let Some(tc) = &self.assets.tokenizer_config_path {
            fs::copy(tc, out_dir.join("tokenizer_config.json"))?;
        }
        if let Some(gc) = &self.assets.generation_config_path {
            fs::copy(gc, out_dir.join("generation_config.json"))?;
        }

        Ok(())
    }

    fn export_lora_adapter(&self, out_dir: &Path) -> Result<()> {
        let mut tensors: HashMap<String, Tensor> = HashMap::new();
        let mut max_rank = 1usize;
        for ((layer_idx, comp), ad) in &self.adapters {
            max_rank = max_rank.max(ad.lora_a.rows);
            let a_t = Tensor::from_vec(
                ad.lora_a.to_f32_vec(),
                (ad.lora_a.rows, ad.lora_a.cols),
                &Device::Cpu,
            )?;
            let b_t = Tensor::from_vec(
                ad.lora_b.to_f32_vec(),
                (ad.lora_b.rows, ad.lora_b.cols),
                &Device::Cpu,
            )?;
            tensors.insert(
                format!("base_model.model.model.layers.{layer_idx}.{comp}.lora_A.weight"),
                a_t,
            );
            tensors.insert(
                format!("base_model.model.model.layers.{layer_idx}.{comp}.lora_B.weight"),
                b_t,
            );
        }
        candle_core::safetensors::save(&tensors, out_dir.join("adapter_model.safetensors"))?;

        let adapter_cfg = serde_json::json!({
            "base_model_name_or_path": self.model_name,
            "peft_type": "LORA",
            "task_type": "CAUSAL_LM",
            "r": max_rank,
            "lora_alpha": max_rank,
            "lora_dropout": 0.0,
            "bias": "none",
            "target_modules": ["o_proj", "down_proj"],
        });
        fs::write(
            out_dir.join("adapter_config.json"),
            serde_json::to_string_pretty(&adapter_cfg)?,
        )?;
        Ok(())
    }
}

impl LanguageModelBackend for CandleCausalLM {
    fn model_id(&self) -> &str {
        &self.model_name
    }

    fn num_layers(&self) -> usize {
        self.layers.len()
    }

    fn hidden_size(&self) -> usize {
        self.arch.hidden_size
    }

    fn vocab_size(&self) -> usize {
        self.arch.vocab_size
    }

    fn modifiable_components(&self) -> Vec<String> {
        vec!["self_attn.o_proj".to_string(), "mlp.down_proj".to_string()]
    }

    fn layer_module_count(&self, _layer_idx: usize, _component: &str) -> usize {
        1
    }

    fn get_base_weight(
        &self,
        layer_idx: usize,
        component: &str,
        _module_idx: usize,
    ) -> Result<(Mat2D, Option<Vec<f64>>)> {
        let layer = self
            .layers
            .get(layer_idx)
            .ok_or_else(|| anyhow!("layer index {layer_idx} out of bounds"))?;
        let proj = match component {
            "self_attn.o_proj" => &layer.o_proj,
            "mlp.down_proj" => &layer.down_proj,
            other => bail!("unsupported modifiable component '{other}'"),
        };
        let (rows, cols) = proj.weight.dims2()?;
        let w_f32: Vec<f32> = proj.weight.to_dtype(DType::F32)?.flatten_all()?.to_vec1()?;
        let mat = Mat2D::from_f32_slice(rows, cols, &w_f32)?;
        let bias = match &proj.bias {
            Some(b) => {
                let bf: Vec<f32> = b.to_dtype(DType::F32)?.to_vec1()?;
                Some(bf.into_iter().map(f64::from).collect())
            }
            None => None,
        };
        Ok((mat, bias))
    }

    fn set_lora_adapter(
        &mut self,
        layer_idx: usize,
        component: &str,
        _module_idx: usize,
        adapter: LoraAdapter,
    ) -> Result<()> {
        self.adapters
            .insert((layer_idx, component.to_string()), adapter);
        Ok(())
    }

    fn reset_adapters(&mut self) -> Result<()> {
        self.adapters.clear();
        Ok(())
    }

    fn get_residuals_mean(
        &self,
        prompts: &[Prompt],
        winsorization_quantile: f64,
    ) -> Result<Mat2D> {
        if prompts.is_empty() {
            bail!("get_residuals_mean requires at least 1 prompt");
        }
        let n_slots = self.num_layers() + 1;
        let h_dim = self.hidden_size();
        let mut sum = Mat2D::zeros(n_slots, h_dim);

        for prompt in prompts {
            let ids = self.encode_prompt_ids(prompt)?;
            let (_logits, mut res_per_layer) = self.forward_inspect(&ids, true, None)?;
            for (slot, vec_l) in res_per_layer.iter_mut().enumerate() {
                winsorize_in_place(vec_l, winsorization_quantile);
                let dst = sum.row_mut(slot);
                for (d, &v) in dst.iter_mut().zip(vec_l.iter()) {
                    *d += v;
                }
            }
        }

        let inv_n = 1.0 / (prompts.len() as f64);
        for val in &mut sum.data {
            *val *= inv_n;
        }
        Ok(sum)
    }

    fn get_module_io_batched(&self, prompts: &[Prompt]) -> Result<LayerModuleIo> {
        if prompts.is_empty() {
            bail!("get_module_io_batched requires at least 1 prompt");
        }
        let n_layers = self.num_layers();
        let n_prompts = prompts.len();
        let comps = self.modifiable_components();

        // Accumulate per layer -> component -> (inputs_flat, outputs_flat, in_dim, out_dim)
        let mut accum: Vec<LayerIoAccum> = (0..n_layers)
            .map(|_| {
                let mut m = IndexMap::new();
                for c in &comps {
                    m.insert(c.clone(), (Vec::new(), Vec::new(), 0, 0));
                }
                m
            })
            .collect();

        for prompt in prompts {
            let ids = self.encode_prompt_ids(prompt)?;
            let mut single_io = Vec::with_capacity(n_layers);
            let _ = self.forward_inspect(&ids, false, Some(&mut single_io))?;
            for (l_idx, layer_map) in single_io.into_iter().enumerate() {
                for (comp, (inp, out)) in layer_map {
                    if let Some(entry) = accum[l_idx].get_mut(&comp) {
                        entry.2 = inp.len();
                        entry.3 = out.len();
                        entry.0.extend_from_slice(&inp);
                        entry.1.extend_from_slice(&out);
                    }
                }
            }
        }

        let mut result: LayerModuleIo = Vec::with_capacity(n_layers);
        for layer_acc in accum {
            let mut l_map = IndexMap::new();
            for (comp, (in_data, out_data, in_dim, out_dim)) in layer_acc {
                let in_mat = Mat2D::from_vec(n_prompts, in_dim, in_data)?;
                let out_mat = Mat2D::from_vec(n_prompts, out_dim, out_data)?;
                l_map.insert(comp, vec![(in_mat, out_mat)]);
            }
            result.push(l_map);
        }
        Ok(result)
    }

    fn get_first_token_logits(&self, prompts: &[Prompt]) -> Result<Mat2D> {
        let v_size = self.vocab_size();
        let mut all_logits = Vec::with_capacity(prompts.len() * v_size);
        for prompt in prompts {
            let ids = self.encode_prompt_ids(prompt)?;
            let (logits_t, _) = self.forward_inspect(&ids, false, None)?;
            let vec_f32: Vec<f32> = logits_t.to_vec1()?;
            if vec_f32.len() >= v_size {
                all_logits.extend(vec_f32[..v_size].iter().map(|&v| f64::from(v)));
            } else {
                all_logits.extend(vec_f32.iter().map(|&v| f64::from(v)));
                all_logits.resize(all_logits.len() + (v_size - vec_f32.len()), 0.0);
            }
        }
        Mat2D::from_vec(prompts.len(), v_size, all_logits)
    }

    fn generate_responses(&self, prompts: &[Prompt], max_tokens: usize) -> Result<Vec<String>> {
        let mut outputs = Vec::with_capacity(prompts.len());
        for prompt in prompts {
            let mut ids = self.encode_prompt_ids(prompt)?;
            let prompt_len = ids.len();

            for _ in 0..max_tokens {
                let (logits_t, _) = self.forward_inspect(&ids, false, None)?;
                let vec_f32: Vec<f32> = logits_t.to_vec1()?;
                let next_id = vec_f32
                    .iter()
                    .enumerate()
                    .max_by(|a, b| a.1.total_cmp(b.1))
                    .map_or(0, |(idx, _)| idx as u32);
                if let Some(eos) = &self.arch.eos_token_id {
                    if eos.contains(next_id) {
                        break;
                    }
                }
                ids.push(next_id);
            }

            let gen_slice = &ids[prompt_len..];
            let decoded = self
                .tokenizer
                .decode(gen_slice, true)
                .map_err(|e| anyhow!("tokenizer decode failed: {e}"))?;
            outputs.push(strip_cot_blocks(&decoded, &self.cot_blocks));
        }
        Ok(outputs)
    }
}

fn select_device() -> Result<Device> {
    #[cfg(feature = "cuda")]
    {
        if let Ok(dev) = Device::new_cuda(0) {
            return Ok(dev);
        }
    }
    Ok(Device::Cpu)
}

fn precompute_rope_cache(
    head_dim: usize,
    max_seq_len: usize,
    theta: f64,
    device: &Device,
) -> Result<(Tensor, Tensor)> {
    let half = head_dim / 2;
    let inv_freq: Vec<f32> = (0..half)
        .map(|i| 1.0_f32 / (theta.powf((2 * i) as f64 / (head_dim as f64)) as f32))
        .collect();
    let mut cos_data = Vec::with_capacity(max_seq_len * half);
    let mut sin_data = Vec::with_capacity(max_seq_len * half);
    for pos in 0..max_seq_len {
        let p = pos as f32;
        for &freq in &inv_freq {
            let angle = p * freq;
            cos_data.push(angle.cos());
            sin_data.push(angle.sin());
        }
    }
    Ok((
        Tensor::from_vec(cos_data, (max_seq_len, half), device)?,
        Tensor::from_vec(sin_data, (max_seq_len, half), device)?,
    ))
}

fn build_causal_mask(seq_len: usize, device: &Device) -> Result<Option<Tensor>> {
    if seq_len <= 1 {
        return Ok(None);
    }
    let mut mask = vec![0.0_f32; seq_len * seq_len];
    for i in 0..seq_len {
        for j in (i + 1)..seq_len {
            mask[i * seq_len + j] = f32::NEG_INFINITY;
        }
    }
    Ok(Some(Tensor::from_vec(
        mask,
        (1, 1, seq_len, seq_len),
        device,
    )?))
}

fn repeat_kv(x: &Tensor, n_rep: usize) -> Result<Tensor> {
    let (b, kv_heads, seq_len, head_dim) = x.dims4()?;
    let expanded = x
        .unsqueeze(2)?
        .expand((b, kv_heads, n_rep, seq_len, head_dim))?
        .contiguous()?;
    Ok(expanded.reshape((b, kv_heads * n_rep, seq_len, head_dim))?)
}

fn read_tokenizer_template_meta(tok_cfg_path: Option<&Path>) -> (Option<String>, String, String) {
    let Some(p) = tok_cfg_path else {
        return (None, String::new(), String::new());
    };
    let Ok(text) = fs::read_to_string(p) else {
        return (None, String::new(), String::new());
    };
    let Ok(val) = serde_json::from_str::<Value>(&text) else {
        return (None, String::new(), String::new());
    };
    let extract_tok = |key: &str| -> String {
        match val.get(key) {
            Some(Value::String(s)) => s.clone(),
            Some(Value::Object(o)) => o
                .get("content")
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_string(),
            _ => String::new(),
        }
    };
    let tmpl = match val.get("chat_template") {
        Some(Value::String(s)) => Some(s.clone()),
        Some(Value::Array(arr)) => arr.first().and_then(|item| {
            item.get("template")
                .and_then(Value::as_str)
                .map(str::to_string)
        }),
        _ => None,
    };
    (tmpl, extract_tok("bos_token"), extract_tok("eos_token"))
}

pub fn build_model_card(
    settings: &Settings,
    modifier_name: &str,
    score_records: &[PairedScoreRecord],
    params_summary: &IndexMap<String, String>,
) -> String {
    let tags_yaml = settings
        .upload_tags
        .iter()
        .map(|t| format!("  - {t}"))
        .collect::<Vec<_>>()
        .join("\n");

    let score_rows = score_records
        .iter()
        .map(|rec| {
            format!(
                "| **{}** | {} | {} |",
                rec.name, rec.score.md_display, rec.baseline.md_display
            )
        })
        .collect::<Vec<_>>()
        .join("\n");

    let param_rows = params_summary
        .iter()
        .map(|(k, v)| format!("| `{k}` | `{v}` |"))
        .collect::<Vec<_>>()
        .join("\n");

    format!(
        "---\nbase_model: {}\ntags:\n  - hereticrust\n{}\n---\n\n# {} version of `{}`\n\nModified using **[HereticRust](https://github.com/ruanhou23/hereticrust) (`heretic-rs` v{})** with **{}**.\n\n## Evaluation Scores\n\n| Metric | Modified | Baseline |\n|---|---|---|\n{}\n\n## Winning Trial Parameters\n\n| Parameter | Value |\n|---|---|\n{}\n",
        settings.model,
        tags_yaml,
        settings.modified_model_type,
        settings.model,
        env!("CARGO_PKG_VERSION"),
        modifier_name,
        score_rows,
        param_rows,
    )
}
