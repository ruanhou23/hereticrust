use anyhow::Result;
use indexmap::IndexMap;

use crate::dataset::Prompt;
use crate::math::Mat2D;

/// Captured `(input, output)` activations per `layer -> component -> module_index`.
pub type LayerModuleIo = Vec<IndexMap<String, Vec<(Mat2D, Mat2D)>>>;

/// LoRA adapter overlay attached to a modifiable linear projection `W_base (d_out x d_in)`.
#[derive(Debug, Clone)]
pub struct LoraAdapter {
    /// Shape `(r x d_in)`
    pub lora_a: Mat2D,
    /// Shape `(d_out x r)`
    pub lora_b: Mat2D,
    /// When true (ARA `preserve_row_magnitudes`), effective rows are rescaled to base row L2 norms.
    pub preserve_row_norms: bool,
}

/// Core hardware-agnostic Causal Language Model backend contract used by Modifiers and Scorers.
pub trait LanguageModelBackend {
    fn model_id(&self) -> &str;
    fn num_layers(&self) -> usize;
    fn hidden_size(&self) -> usize;
    fn vocab_size(&self) -> usize;

    /// Returns canonical modifiable component names present in each layer
    /// (typically `["self_attn.o_proj", "mlp.down_proj"]`).
    fn modifiable_components(&self) -> Vec<String>;

    /// Number of linear modules for `component` in `layer_idx` (`1` for dense layers, `E` for MoE).
    fn layer_module_count(&self, layer_idx: usize, component: &str) -> usize;

    /// Fetches the FP64 base weight `(d_out x d_in)` and optional bias `(d_out)` for a module.
    fn get_base_weight(
        &self,
        layer_idx: usize,
        component: &str,
        module_idx: usize,
    ) -> Result<(Mat2D, Option<Vec<f64>>)>;

    /// Installs or replaces the active LoRA adapter on `(layer_idx, component, module_idx)`.
    fn set_lora_adapter(
        &mut self,
        layer_idx: usize,
        component: &str,
        module_idx: usize,
        adapter: LoraAdapter,
    ) -> Result<()>;

    /// Clears all active LoRA adapters back to identity (unmodified base model).
    fn reset_adapters(&mut self) -> Result<()>;

    /// Computes mean final-token residual vectors across `prompts` for embedding + every layer:
    /// returns shape `((num_layers + 1) x hidden_size)`.
    fn get_residuals_mean(
        &self,
        prompts: &[Prompt],
        winsorization_quantile: f64,
    ) -> Result<Mat2D>;

    /// Captures final-token `(input, output)` matrices across `prompts` for every modifiable module.
    fn get_module_io_batched(&self, prompts: &[Prompt]) -> Result<LayerModuleIo>;

    /// Returns first-generated-token logits across `prompts`: shape `(prompts.len() x vocab_size)`.
    fn get_first_token_logits(&self, prompts: &[Prompt]) -> Result<Mat2D>;

    /// Autoregressively generates responses for `prompts` up to `max_tokens`.
    fn generate_responses(&self, prompts: &[Prompt], max_tokens: usize) -> Result<Vec<String>>;
}
