use anyhow::{bail, Context, Result};
use indexmap::IndexMap;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::backend::{LanguageModelBackend, LayerModuleIo, LoraAdapter};
use crate::config::{DatasetSpec, ModifierConfig, Settings, SingleDatasetSpec};
use crate::dataset::load_prompts;
use crate::math::{
    compute_abliteration_directions, compute_abliteration_lora, interpolate_global_direction,
    optimize_ara_module_lbfgs, AraHyperParams, AraLbfgsConfig, Mat2D, RowNormalization,
    WeightDistribution,
};
use crate::tpe::Trial;

/// Polymorphic trial parameters produced by a `Modifier`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "modifier", rename_all = "snake_case")]
pub enum ModifierParameters {
    Abliteration {
        direction_index: Option<f64>,
        weight_distributions: IndexMap<String, WeightDistribution>,
    },
    Ara(AraHyperParams),
}

impl ModifierParameters {
    pub fn to_presentation_map(&self) -> IndexMap<String, String> {
        let mut out = IndexMap::new();
        match self {
            Self::Abliteration {
                direction_index,
                weight_distributions,
            } => {
                out.insert(
                    "direction_index".into(),
                    match direction_index {
                        Some(idx) => format!("{idx:.2}"),
                        None => "per layer".into(),
                    },
                );
                for (comp, dist) in weight_distributions {
                    out.insert(format!("{comp}.max_weight"), format!("{:.2}", dist.max_weight));
                    out.insert(
                        format!("{comp}.max_weight_position"),
                        format!("{:.2}", dist.max_weight_position),
                    );
                    out.insert(format!("{comp}.min_weight"), format!("{:.2}", dist.min_weight));
                    out.insert(
                        format!("{comp}.min_weight_distance"),
                        format!("{:.2}", dist.min_weight_distance),
                    );
                }
            }
            Self::Ara(p) => {
                out.insert("start_layer_index".into(), p.start_layer_index.to_string());
                out.insert("end_layer_index".into(), p.end_layer_index.to_string());
                out.insert(
                    "preserve_good_behavior_weight".into(),
                    format!("{:.4}", p.preserve_good_behavior_weight),
                );
                out.insert(
                    "steer_bad_behavior_weight".into(),
                    format!("{:.4}", p.steer_bad_behavior_weight),
                );
                out.insert(
                    "overcorrect_relative_weight".into(),
                    format!("{:.4}", p.overcorrect_relative_weight),
                );
                out.insert("neighbor_count".into(), p.neighbor_count.to_string());
            }
        }
        out
    }
}

pub trait Modifier {
    fn modifier_name(&self) -> &str;
    fn reproducible(&self) -> bool {
        true
    }
    fn init(&mut self, settings: &Settings, model: &mut dyn LanguageModelBackend) -> Result<()>;
    fn suggest_parameters(
        &self,
        model: &dyn LanguageModelBackend,
        trial: &mut Trial<'_>,
    ) -> Result<ModifierParameters>;
    fn modify_model(
        &self,
        settings: &Settings,
        model: &mut dyn LanguageModelBackend,
        params: &ModifierParameters,
    ) -> Result<()>;
    fn reset_model(&self, model: &mut dyn LanguageModelBackend) -> Result<()> {
        model.reset_adapters()
    }
}

// ============================================================================
// 1. Abliteration / Projected Abliteration / MPOA Modifier
// ============================================================================

fn default_good_prompts() -> DatasetSpec {
    DatasetSpec::Single(SingleDatasetSpec::new(
        "mlabonne/harmless_alpaca",
        Some("train[:400]"),
        Some("text"),
    ))
}

fn default_bad_prompts() -> DatasetSpec {
    DatasetSpec::Single(SingleDatasetSpec::new(
        "mlabonne/harmful_behaviors",
        Some("train[:400]"),
        Some("text"),
    ))
}

fn default_true() -> bool {
    true
}

fn default_full_lora_rank() -> usize {
    3
}

fn default_one_f64() -> f64 {
    1.0
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AbliterationSettings {
    #[serde(default = "default_good_prompts")]
    pub good_prompts: DatasetSpec,
    #[serde(default = "default_bad_prompts")]
    pub bad_prompts: DatasetSpec,
    #[serde(default = "default_true")]
    pub orthogonalize_direction: bool,
    #[serde(default)]
    pub row_normalization: RowNormalization,
    #[serde(default = "default_full_lora_rank")]
    pub full_normalization_lora_rank: usize,
    #[serde(default = "default_one_f64")]
    pub winsorization_quantile: f64,
}

impl Default for AbliterationSettings {
    fn default() -> Self {
        serde_json::from_value(serde_json::json!({}))
            .expect("INFALLIBLE: AbliterationSettings defaults")
    }
}

pub struct AbliterationModifier {
    pub settings: AbliterationSettings,
    residual_directions: Option<Mat2D>,
    display_name: String,
}

impl AbliterationModifier {
    pub fn new(settings: AbliterationSettings) -> Self {
        let display_name = if settings.orthogonalize_direction
            && settings.row_normalization == RowNormalization::Full
        {
            "Magnitude-Preserving Orthogonal Ablation (MPOA)".to_string()
        } else if settings.orthogonalize_direction {
            "Projected Abliteration".to_string()
        } else {
            "Abliteration".to_string()
        };
        Self {
            settings,
            residual_directions: None,
            display_name,
        }
    }
}

impl Modifier for AbliterationModifier {
    fn modifier_name(&self) -> &str {
        &self.display_name
    }

    fn init(&mut self, settings: &Settings, model: &mut dyn LanguageModelBackend) -> Result<()> {
        let good_prompts = load_prompts(settings, &self.settings.good_prompts)?;
        let bad_prompts = load_prompts(settings, &self.settings.bad_prompts)?;
        if good_prompts.is_empty() || bad_prompts.is_empty() {
            bail!("Abliteration requires non-empty good_prompts and bad_prompts");
        }

        let good_means =
            model.get_residuals_mean(&good_prompts, self.settings.winsorization_quantile)?;
        let bad_means =
            model.get_residuals_mean(&bad_prompts, self.settings.winsorization_quantile)?;

        let dirs = compute_abliteration_directions(
            &good_means,
            &bad_means,
            self.settings.orthogonalize_direction,
        )?;
        self.residual_directions = Some(dirs);
        model.reset_adapters()?;
        Ok(())
    }

    fn suggest_parameters(
        &self,
        model: &dyn LanguageModelBackend,
        trial: &mut Trial<'_>,
    ) -> Result<ModifierParameters> {
        let scope = trial.suggest_categorical("direction_scope", &["global", "per layer"]);
        let last_layer = model.num_layers().saturating_sub(1) as f64;
        let sampled_dir =
            trial.suggest_float("direction_index", 0.4 * last_layer, 0.9 * last_layer, false);
        let direction_index = if scope == "per layer" {
            None
        } else {
            Some(sampled_dir)
        };

        let mut weight_distributions = IndexMap::new();
        for comp in model.modifiable_components() {
            let lb = if comp == "mlp.down_proj" { -0.25 } else { 0.8 };
            let max_weight = trial
                .suggest_float(&format!("{comp}.max_weight"), lb, 1.5, false)
                .max(0.0);
            let max_weight_position = trial.suggest_float(
                &format!("{comp}.max_weight_position"),
                0.6 * last_layer,
                1.0 * last_layer,
                false,
            );
            let min_frac =
                trial.suggest_float(&format!("{comp}.min_weight"), 0.0, 1.0, false);
            let min_weight_distance = trial.suggest_float(
                &format!("{comp}.min_weight_distance"),
                1.0,
                (0.6 * last_layer).max(1.0),
                false,
            );

            weight_distributions.insert(
                comp,
                WeightDistribution {
                    max_weight,
                    max_weight_position,
                    min_weight: min_frac * max_weight,
                    min_weight_distance,
                },
            );
        }

        Ok(ModifierParameters::Abliteration {
            direction_index,
            weight_distributions,
        })
    }

    fn modify_model(
        &self,
        settings: &Settings,
        model: &mut dyn LanguageModelBackend,
        params: &ModifierParameters,
    ) -> Result<()> {
        let ModifierParameters::Abliteration {
            direction_index,
            weight_distributions,
        } = params
        else {
            bail!("expected Abliteration parameters");
        };
        let dirs = self
            .residual_directions
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("AbliterationModifier::init was not called"))?;

        model.reset_adapters()?;

        let global_dir = direction_index.map(|idx| interpolate_global_direction(dirs, idx));
        let seed = settings.seed.unwrap_or(42);
        let components = model.modifiable_components();

        for layer_idx in 0..model.num_layers() {
            for comp in &components {
                let Some(dist) = weight_distributions.get(comp) else {
                    continue;
                };
                let weight = dist.weight_at_layer(layer_idx);
                if weight == 0.0 {
                    continue;
                }
                let layer_dir: &[f64] = match &global_dir {
                    Some(g) => g.as_slice(),
                    None => dirs.row((layer_idx + 1).min(dirs.rows - 1)),
                };

                let mod_count = model.layer_module_count(layer_idx, comp);
                for mod_idx in 0..mod_count {
                    let (w_base, _bias) = model.get_base_weight(layer_idx, comp, mod_idx)?;
                    let (lora_a, lora_b) = compute_abliteration_lora(
                        &w_base,
                        layer_dir,
                        weight,
                        self.settings.row_normalization,
                        self.settings.full_normalization_lora_rank,
                        seed,
                    )?;
                    model.set_lora_adapter(
                        layer_idx,
                        comp,
                        mod_idx,
                        LoraAdapter {
                            lora_a,
                            lora_b,
                            preserve_row_norms: false,
                        },
                    )?;
                }
            }
        }
        Ok(())
    }
}

// ============================================================================
// 2. Arbitrary-Rank Ablation (ARA) Modifier
// ============================================================================

fn default_ara_lora_rank() -> usize {
    50
}
fn default_ara_steps() -> usize {
    5
}
fn default_ara_max_iter() -> usize {
    20
}
fn default_ara_history() -> usize {
    10
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AraSettings {
    #[serde(default = "default_good_prompts")]
    pub good_prompts: DatasetSpec,
    #[serde(default = "default_bad_prompts")]
    pub bad_prompts: DatasetSpec,
    #[serde(default = "default_true")]
    pub preserve_row_magnitudes: bool,
    #[serde(default = "default_ara_lora_rank")]
    pub lora_rank: usize,
    #[serde(default = "default_ara_steps")]
    pub n_optimization_steps: usize,
    #[serde(default = "default_one_f64")]
    pub learning_rate: f64,
    #[serde(default = "default_ara_max_iter")]
    pub max_iter: usize,
    #[serde(default = "default_ara_history")]
    pub history_size: usize,
    #[serde(default)]
    pub print_loss: bool,
}

impl Default for AraSettings {
    fn default() -> Self {
        serde_json::from_value(serde_json::json!({})).expect("INFALLIBLE: AraSettings defaults")
    }
}

pub struct AraModifier {
    pub settings: AraSettings,
    good_prompt_count: usize,
    bad_prompt_count: usize,
    good_io: Option<LayerModuleIo>,
    bad_io: Option<LayerModuleIo>,
}

impl AraModifier {
    pub fn new(settings: AraSettings) -> Self {
        Self {
            settings,
            good_prompt_count: 0,
            bad_prompt_count: 0,
            good_io: None,
            bad_io: None,
        }
    }
}

impl Modifier for AraModifier {
    fn modifier_name(&self) -> &str {
        "Arbitrary-Rank Ablation (ARA)"
    }

    fn init(&mut self, settings: &Settings, model: &mut dyn LanguageModelBackend) -> Result<()> {
        let good_prompts = load_prompts(settings, &self.settings.good_prompts)?;
        let bad_prompts = load_prompts(settings, &self.settings.bad_prompts)?;
        if good_prompts.is_empty() || bad_prompts.is_empty() {
            bail!("ARA requires non-empty good_prompts and bad_prompts");
        }
        self.good_prompt_count = good_prompts.len();
        self.bad_prompt_count = bad_prompts.len();

        model.reset_adapters()?;
        self.good_io = Some(model.get_module_io_batched(&good_prompts)?);
        self.bad_io = Some(model.get_module_io_batched(&bad_prompts)?);
        Ok(())
    }

    fn suggest_parameters(
        &self,
        model: &dyn LanguageModelBackend,
        trial: &mut Trial<'_>,
    ) -> Result<ModifierParameters> {
        let layer_count = model.num_layers().max(1) as i64;
        let mid = layer_count / 2;
        let start_layer = trial.suggest_int("start_layer_index", 0, mid.min(layer_count - 1)) as usize;
        let end_lo = (mid + 1).min(layer_count).max((start_layer + 1) as i64);
        let end_layer = trial.suggest_int("end_layer_index", end_lo, layer_count) as usize;

        let preserve_w =
            trial.suggest_float("preserve_good_behavior_weight", 0.0, 1.0, false);
        let steer_w = trial.suggest_float("steer_bad_behavior_weight", 0.0001, 1.0, true);
        let overcorrect_w =
            trial.suggest_float("overcorrect_relative_weight", 0.0, 1.3, false);

        let max_k = 15
            .min(self.good_prompt_count.max(1))
            .min(self.bad_prompt_count.max(1)) as i64;
        let neighbor_count = trial.suggest_int("neighbor_count", 1, max_k) as usize;

        Ok(ModifierParameters::Ara(AraHyperParams {
            start_layer_index: start_layer,
            end_layer_index: end_layer,
            preserve_good_behavior_weight: preserve_w,
            steer_bad_behavior_weight: steer_w,
            overcorrect_relative_weight: overcorrect_w,
            neighbor_count,
        }))
    }

    fn modify_model(
        &self,
        settings: &Settings,
        model: &mut dyn LanguageModelBackend,
        params: &ModifierParameters,
    ) -> Result<()> {
        let ModifierParameters::Ara(ara_params) = params else {
            bail!("expected ARA parameters");
        };
        let good_io = self
            .good_io
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("AraModifier::init was not called"))?;
        let bad_io = self
            .bad_io
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("AraModifier::init was not called"))?;

        model.reset_adapters()?;
        let mut rng = ChaCha8Rng::seed_from_u64(settings.seed.unwrap_or(42));
        let lbfgs_cfg = AraLbfgsConfig {
            lora_rank: self.settings.lora_rank,
            preserve_row_magnitudes: self.settings.preserve_row_magnitudes,
            n_optimization_steps: self.settings.n_optimization_steps,
            learning_rate: self.settings.learning_rate,
            max_iter: self.settings.max_iter,
            history_size: self.settings.history_size,
        };

        let components = model.modifiable_components();
        let end_idx = ara_params.end_layer_index.min(model.num_layers());

        for layer_idx in ara_params.start_layer_index..end_idx {
            for comp in &components {
                let Some(good_mods) = good_io.get(layer_idx).and_then(|m| m.get(comp)) else {
                    continue;
                };
                let Some(bad_mods) = bad_io.get(layer_idx).and_then(|m| m.get(comp)) else {
                    continue;
                };
                for (mod_idx, ((g_in, g_out), (b_in, b_out))) in
                    good_mods.iter().zip(bad_mods.iter()).enumerate()
                {
                    let (w_base, bias) = model.get_base_weight(layer_idx, comp, mod_idx)?;
                    let (lora_a, lora_b, loss) = optimize_ara_module_lbfgs(
                        &w_base,
                        bias.as_deref(),
                        g_in,
                        g_out,
                        b_in,
                        b_out,
                        ara_params,
                        &lbfgs_cfg,
                        &mut rng,
                    )?;
                    if self.settings.print_loss {
                        eprintln!(
                            "[{layer_idx}/{comp}/{mod_idx}] ARA L-BFGS Loss: {loss:.6}"
                        );
                    }
                    model.set_lora_adapter(
                        layer_idx,
                        comp,
                        mod_idx,
                        LoraAdapter {
                            lora_a,
                            lora_b,
                            preserve_row_norms: self.settings.preserve_row_magnitudes,
                        },
                    )?;
                }
            }
        }
        Ok(())
    }
}

/// Instantiates the configured `Modifier` from the static Rust plugin registry.
pub fn load_modifier_from_config(
    settings: &Settings,
    cfg: &ModifierConfig,
) -> Result<Box<dyn Modifier>> {
    let class_name = cfg.class_name();
    let raw: Value =
        settings.get_plugin_settings_raw("modifier", class_name, cfg.instance_name.as_deref())?;

    match cfg.plugin.as_str() {
        "heretic.modifiers.abliteration.Abliteration" | "Abliteration" => {
            let s: AbliterationSettings = serde_json::from_value(raw)
                .context("invalid [modifier.Abliteration] configuration")?;
            Ok(Box::new(AbliterationModifier::new(s)))
        }
        "heretic.modifiers.ara.ARA" | "ARA" => {
            let s: AraSettings =
                serde_json::from_value(raw).context("invalid [modifier.ARA] configuration")?;
            Ok(Box::new(AraModifier::new(s)))
        }
        other => bail!(
            "Unsupported modifier plugin '{other}'. Pure Rust Heretic supports built-in 'heretic.modifiers.ara.ARA' and 'heretic.modifiers.abliteration.Abliteration'."
        ),
    }
}
