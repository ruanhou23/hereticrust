use std::path::PathBuf;

use anyhow::{anyhow, bail, Result};
use indexmap::IndexMap;

use crate::backend::LanguageModelBackend;
use crate::config::Settings;
use crate::modifiers::{load_modifier_from_config, ModifierParameters};
use crate::scorers::{Evaluator, PairedScoreRecord};
use crate::tpe::Study;

#[derive(Debug, Clone)]
pub struct OptimizationResult {
    pub modifier_name: String,
    pub total_trials: usize,
    pub selected_trial_number: usize,
    pub selected_parameters: ModifierParameters,
    pub selected_scores: Vec<PairedScoreRecord>,
    pub pareto_trial_numbers: Vec<usize>,
}

/// Runs the complete Heretic study pipeline against any `LanguageModelBackend`:
/// 1. Initializes the configured `Modifier` (`ARA` or `Abliteration`) on baseline activations.
/// 2. Initializes all configured `Scorer`s and records baseline metrics.
/// 3. Loads/saves study checkpoints (`study.jsonl`) and runs multi-objective Bayesian TPE trials.
/// 4. Computes the Pareto front, restores the selected trial's weights onto `model`, and returns metrics.
pub fn run_optimization_study(
    settings: &Settings,
    model: &mut dyn LanguageModelBackend,
) -> Result<OptimizationResult> {
    let mod_cfg = settings
        .modifiers
        .first()
        .ok_or_else(|| anyhow!("no modifier configured"))?;
    let mut modifier = load_modifier_from_config(settings, mod_cfg)?;
    let modifier_name = modifier.modifier_name().to_string();

    println!(
        "Initializing modifier [{}] on model '{}' ({} layers, hidden_size={})...",
        modifier_name,
        model.model_id(),
        model.num_layers(),
        model.hidden_size()
    );
    modifier.init(settings, model)?;

    println!("Initializing scorers and computing baseline scores...");
    let evaluator = Evaluator::load_and_init(settings, model)?;
    for (name, base_sc) in &evaluator.baseline_scores {
        println!("  * Baseline {name}: {}", base_sc.display);
    }

    let directions = evaluator.objective_directions();
    if directions.is_empty() {
        bail!("At least one scorer must have optimization = 'minimize' or 'maximize'");
    }

    let mut study = Study::new(directions, settings.n_startup_trials, settings.seed);
    let checkpoint_file = checkpoint_path(settings);

    if settings.checkpoint_action.as_deref() != Some("restart") && checkpoint_file.is_file() {
        let loaded = study.load_jsonl(&checkpoint_file)?;
        if loaded > 0 {
            println!(
                "Resumed {loaded} completed trial(s) from {}",
                checkpoint_file.display()
            );
        }
    }

    let target_trials = settings.n_trials;
    while study.trials.len() < target_trials {
        let mut trial = study.ask();
        let trial_num = trial.number;
        let mod_params = modifier.suggest_parameters(model, &mut trial)?;
        let sampled_map = trial.params.clone();

        modifier.modify_model(settings, model, &mod_params)?;
        let scores = evaluator.get_scores(settings, model)?;
        let obj_values = evaluator.extract_objective_values(&scores);
        let paired = evaluator.paired_score_records(&scores);

        let score_summary = scores
            .iter()
            .map(|(n, s)| format!("{n}={}", s.display))
            .collect::<Vec<_>>()
            .join(", ");
        println!(
            "  [Trial {:>3}/{}] {}",
            trial_num + 1,
            target_trials,
            score_summary
        );

        let mut attrs = IndexMap::new();
        attrs.insert(
            "modifier_parameters".into(),
            serde_json::to_value(&mod_params)?,
        );
        attrs.insert("scores".into(), serde_json::to_value(&paired)?);

        study.tell(trial_num, sampled_map, obj_values, attrs);
        let _ = study.save_jsonl(&checkpoint_file);
        modifier.reset_model(model)?;
    }

    let pareto = study.pareto_front();
    if pareto.is_empty() {
        bail!("Optimization completed with no valid trials");
    }

    let pareto_numbers: Vec<usize> = pareto.iter().map(|t| t.number).collect();
    let pick_idx = settings
        .trial_index
        .unwrap_or(0)
        .min(pareto.len().saturating_sub(1));
    let chosen = pareto[pick_idx];

    let chosen_params: ModifierParameters = serde_json::from_value(
        chosen
            .user_attrs
            .get("modifier_parameters")
            .cloned()
            .ok_or_else(|| anyhow!("chosen trial missing modifier_parameters"))?,
    )?;
    let chosen_scores: Vec<PairedScoreRecord> = serde_json::from_value(
        chosen
            .user_attrs
            .get("scores")
            .cloned()
            .unwrap_or_else(|| serde_json::json!([])),
    )?;

    // Apply winning trial parameters onto `model` so it is ready for export or interactive chat!
    modifier.modify_model(settings, model, &chosen_params)?;

    Ok(OptimizationResult {
        modifier_name,
        total_trials: study.trials.len(),
        selected_trial_number: chosen.number,
        selected_parameters: chosen_params,
        selected_scores: chosen_scores,
        pareto_trial_numbers: pareto_numbers,
    })
}

fn checkpoint_path(settings: &Settings) -> PathBuf {
    let sanitized_model = settings.model.replace(['/', '\\', ':'], "__");
    PathBuf::from(&settings.study_checkpoint_dir)
        .join(format!("{sanitized_model}.study.jsonl"))
}
