use std::collections::HashMap;
use std::path::Path;

use anyhow::{bail, Result};
use clap::Parser;
use heretic_rs::config::{CliArgs, ExportStrategy, Settings};
use heretic_rs::model::CandleCausalLM;
use heretic_rs::runner::run_optimization_study;
use heretic_rs::scorers::Evaluator;

fn main() -> Result<()> {
    let cli = CliArgs::parse();
    let env_map: HashMap<String, String> = std::env::vars().collect();
    let cwd = std::env::current_dir()?;

    let settings = Settings::load_from_sources(&cli, &env_map, &cwd)?;

    if cli.check_config {
        println!(
            "{}",
            serde_json::to_string_pretty(&settings)?
        );
        return Ok(());
    }

    if settings.model.trim().is_empty() {
        bail!(
            "No target model specified. Usage: `heretic <MODEL_ID_OR_PATH>` or set `model = \"...\"` in config.toml."
        );
    }

    println!(
        "HereticRust v{} — loading model '{}'...",
        heretic_rs::version(),
        settings.model
    );
    let mut model = CandleCausalLM::load(&settings)?;

    if let Some(eval_target) = &settings.evaluate_model {
        println!("Evaluating '{}' relative to baseline '{}'...", eval_target, settings.model);
        let evaluator = Evaluator::load_and_init(&settings, &model)?;
        let mut eval_settings = settings.clone();
        eval_settings.model = eval_target.clone();
        let target_model = CandleCausalLM::load(&eval_settings)?;
        let scores = evaluator.get_scores(&settings, &target_model)?;
        for (name, sc) in scores {
            println!("  * {name}: {}", sc.display);
        }
        return Ok(());
    }

    let result = run_optimization_study(&settings, &mut model)?;
    println!(
        "\nOptimization complete ({} trials, Pareto front size: {}). Selected trial #{}:",
        result.total_trials,
        result.pareto_trial_numbers.len(),
        result.selected_trial_number + 1
    );
    for rec in &result.selected_scores {
        println!(
            "  * {}: {} (baseline: {})",
            rec.name, rec.score.display, rec.baseline.display
        );
    }

    let save_dir = settings.save_directory.clone().unwrap_or_else(|| {
        let base_name = Path::new(&settings.model)
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("modified-model");
        format!("{base_name}-{}", settings.modified_model_type)
    });

    if settings.model_action.as_deref() != Some("none") {
        let strategy = settings.export_strategy.unwrap_or(ExportStrategy::Merge);
        let out_path = Path::new(&save_dir);
        println!(
            "Exporting modified model ({strategy:?}) to '{}'...",
            out_path.display()
        );
        model.export_to_directory(
            &settings,
            out_path,
            strategy,
            &result.modifier_name,
            &result.selected_scores,
            &result.selected_parameters.to_presentation_map(),
        )?;
        println!("Saved modified model to '{}'.", out_path.display());
    }

    Ok(())
}
