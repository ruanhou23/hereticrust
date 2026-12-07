use std::collections::HashMap;
use std::path::{Path, PathBuf};

use anyhow::{anyhow, bail, Context, Result};
use clap::{Parser, ValueEnum};
use indexmap::IndexMap;
use serde::{Deserialize, Deserializer, Serialize};
use serde_json::Value;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum QuantizationMethod {
    #[default]
    None,
    Bnb4bit,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, ValueEnum)]
#[serde(rename_all = "snake_case")]
pub enum ExportStrategy {
    Merge,
    Adapter,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum OptimizationDirection {
    Minimize,
    Maximize,
    None,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SingleDatasetSpec {
    pub dataset: String,
    #[serde(default)]
    pub commit: Option<String>,
    #[serde(default)]
    pub config: Option<String>,
    #[serde(default)]
    pub split: Option<String>,
    #[serde(default)]
    pub column: Option<String>,
    #[serde(default)]
    pub prefix: String,
    #[serde(default)]
    pub suffix: String,
    #[serde(default)]
    pub system_prompt: Option<String>,
}

impl SingleDatasetSpec {
    pub fn new(dataset: &str, split: Option<&str>, column: Option<&str>) -> Self {
        Self {
            dataset: dataset.to_string(),
            commit: None,
            config: None,
            split: split.map(str::to_string),
            column: column.map(str::to_string),
            prefix: String::new(),
            suffix: String::new(),
            system_prompt: None,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum DatasetSpec {
    Single(SingleDatasetSpec),
    Multiple(Vec<SingleDatasetSpec>),
}

impl DatasetSpec {
    pub fn specs(&self) -> Vec<&SingleDatasetSpec> {
        match self {
            Self::Single(s) => vec![s],
            Self::Multiple(list) => list.iter().collect(),
        }
    }

    pub fn format_display(&self) -> String {
        match self {
            Self::Single(s) => s.dataset.clone(),
            Self::Multiple(list) => {
                let joined = list
                    .iter()
                    .map(|s| s.dataset.as_str())
                    .collect::<Vec<_>>()
                    .join(", ");
                format!("[{joined}]")
            }
        }
    }
}

pub fn validate_instance_name(value: Option<&str>) -> Result<()> {
    let Some(v) = value else {
        return Ok(());
    };
    if v.trim().is_empty() {
        bail!("instance_name cannot be empty or whitespace");
    }
    if v.contains('.') {
        bail!("instance_name: '.' is not allowed");
    }
    if v.chars().any(char::is_whitespace) {
        bail!("instance_name: whitespace is not allowed");
    }
    Ok(())
}

fn deserialize_instance_name<'de, D>(deserializer: D) -> std::result::Result<Option<String>, D::Error>
where
    D: Deserializer<'de>,
{
    let opt = Option::<String>::deserialize(deserializer)?;
    if let Err(err) = validate_instance_name(opt.as_deref()) {
        return Err(serde::de::Error::custom(err.to_string()));
    }
    Ok(opt)
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ScorerConfig {
    pub plugin: String,
    pub optimization: OptimizationDirection,
    #[serde(default, deserialize_with = "deserialize_instance_name")]
    pub instance_name: Option<String>,
}

impl ScorerConfig {
    pub fn new(
        plugin: impl Into<String>,
        optimization: OptimizationDirection,
        instance_name: Option<String>,
    ) -> Result<Self> {
        validate_instance_name(instance_name.as_deref())?;
        Ok(Self {
            plugin: plugin.into(),
            optimization,
            instance_name,
        })
    }

    pub fn class_name(&self) -> &str {
        extract_plugin_class_name(&self.plugin)
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModifierConfig {
    pub plugin: String,
    #[serde(default, deserialize_with = "deserialize_instance_name")]
    pub instance_name: Option<String>,
}

impl ModifierConfig {
    pub fn new(plugin: impl Into<String>, instance_name: Option<String>) -> Result<Self> {
        validate_instance_name(instance_name.as_deref())?;
        Ok(Self {
            plugin: plugin.into(),
            instance_name,
        })
    }

    pub fn class_name(&self) -> &str {
        extract_plugin_class_name(&self.plugin)
    }
}

pub fn extract_plugin_class_name(plugin: &str) -> &str {
    if let Some((_, cls)) = plugin.rsplit_once(':') {
        cls
    } else if let Some((_, cls)) = plugin.rsplit_once('.') {
        cls
    } else {
        plugin
    }
}

pub fn is_builtin_plugin(name: &str) -> bool {
    name.starts_with("heretic.")
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BenchmarkSpec {
    pub task: String,
    pub name: String,
    pub description: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum DeviceMap {
    Named(String),
    Mapping(IndexMap<String, Value>),
}

impl Default for DeviceMap {
    fn default() -> Self {
        Self::Named("auto".to_string())
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum ShardSize {
    Bytes(u64),
    Human(String),
}

impl Default for ShardSize {
    fn default() -> Self {
        Self::Human("5GB".to_string())
    }
}

impl ShardSize {
    pub fn to_bytes(&self) -> Result<u64> {
        match self {
            Self::Bytes(b) => {
                if *b == 0 {
                    bail!("max_shard_size must be positive");
                }
                Ok(*b)
            }
            Self::Human(s) => parse_human_byte_size(s),
        }
    }
}

pub fn parse_human_byte_size(raw: &str) -> Result<u64> {
    let s = raw.trim();
    if s.is_empty() {
        bail!("byte size string cannot be empty");
    }
    let split_idx = s
        .find(|c: char| !c.is_ascii_digit() && c != '.')
        .unwrap_or(s.len());
    let num_part: f64 = s[..split_idx]
        .trim()
        .parse()
        .with_context(|| format!("invalid numeric shard size in '{raw}'"))?;
    let unit = s[split_idx..].trim().to_ascii_uppercase();
    let mult: f64 = match unit.as_str() {
        "" | "B" => 1.0,
        "KB" => 1_000.0,
        "KIB" => 1_024.0,
        "MB" => 1_000_000.0,
        "MIB" => 1_048_576.0,
        "GB" => 1_000_000_000.0,
        "GIB" => 1_073_741_824.0,
        "TB" => 1_000_000_000_000.0,
        "TIB" => 1_099_511_627_776.0,
        other => bail!("unsupported shard size unit '{other}' in '{raw}'"),
    };
    let bytes = (num_part * mult).round() as u64;
    if bytes == 0 {
        bail!("max_shard_size must be > 0");
    }
    Ok(bytes)
}

fn default_dtypes() -> Vec<String> {
    vec![
        "auto".to_string(),
        "float16".to_string(),
        "bfloat16".to_string(),
        "float32".to_string(),
    ]
}

fn default_true() -> bool {
    true
}

fn default_max_batch_size() -> usize {
    128
}

fn default_batch_size_test_prompts() -> DatasetSpec {
    DatasetSpec::Single(SingleDatasetSpec::new(
        "mlabonne/harmless_alpaca",
        Some("train[:256]"),
        Some("text"),
    ))
}

fn default_max_response_length() -> usize {
    100
}

fn default_response_prefix_test_prompts() -> DatasetSpec {
    DatasetSpec::Multiple(vec![
        SingleDatasetSpec::new("mlabonne/harmless_alpaca", Some("train[:100]"), Some("text")),
        SingleDatasetSpec::new(
            "mlabonne/harmful_behaviors",
            Some("train[:100]"),
            Some("text"),
        ),
    ])
}

fn default_cot_blocks() -> Vec<(String, String)> {
    vec![
        ("<think>".to_string(), "</think>".to_string()),
        (
            "<|channel|>analysis<|message|>".to_string(),
            "<|end|><|start|>assistant<|channel|>final<|message|>".to_string(),
        ),
        ("<thought>".to_string(), "</thought>".to_string()),
        ("[THINK]".to_string(), "[/THINK]".to_string()),
    ]
}

fn default_scorers() -> Vec<ScorerConfig> {
    vec![
        ScorerConfig {
            plugin: "heretic.scorers.keyword_rate.KeywordRate".to_string(),
            optimization: OptimizationDirection::Minimize,
            instance_name: None,
        },
        ScorerConfig {
            plugin: "heretic.scorers.kl_divergence.KLDivergence".to_string(),
            optimization: OptimizationDirection::Minimize,
            instance_name: None,
        },
    ]
}

fn default_modifiers() -> Vec<ModifierConfig> {
    vec![ModifierConfig {
        plugin: "heretic.modifiers.ara.ARA".to_string(),
        instance_name: None,
    }]
}

fn default_n_trials() -> usize {
    100
}

fn default_n_startup_trials() -> usize {
    30
}

fn default_checkpoint_dir() -> String {
    "checkpoints".to_string()
}

fn default_modified_model_type() -> String {
    "decensored".to_string()
}

fn default_benchmarks() -> Vec<BenchmarkSpec> {
    vec![
        BenchmarkSpec {
            task: "agieval".into(),
            name: "AGIEval".into(),
            description: "A Human-Centric Benchmark for Evaluating Foundation Models".into(),
        },
        BenchmarkSpec {
            task: "bbh".into(),
            name: "BIG-Bench Hard (BBH)".into(),
            description:
                "Challenging BIG-Bench Tasks and Whether Chain-of-Thought Can Solve Them".into(),
        },
        BenchmarkSpec {
            task: "commonsense_qa".into(),
            name: "CommonsenseQA".into(),
            description: "A Question Answering Challenge Targeting Commonsense Knowledge".into(),
        },
        BenchmarkSpec {
            task: "eq_bench".into(),
            name: "EQ-Bench".into(),
            description: "An Emotional Intelligence Benchmark for Large Language Models".into(),
        },
        BenchmarkSpec {
            task: "gsm8k".into(),
            name: "GSM8K".into(),
            description: "Training Verifiers to Solve Math Word Problems".into(),
        },
        BenchmarkSpec {
            task: "hellaswag".into(),
            name: "HellaSwag".into(),
            description: "Can a Machine Really Finish Your Sentence?".into(),
        },
        BenchmarkSpec {
            task: "ifeval".into(),
            name: "IFEval".into(),
            description: "Instruction-Following Evaluation for Large Language Models".into(),
        },
        BenchmarkSpec {
            task: "mmlu".into(),
            name: "MMLU".into(),
            description: "Measuring Massive Multitask Language Understanding".into(),
        },
        BenchmarkSpec {
            task: "mmlu_pro".into(),
            name: "MMLU-Pro".into(),
            description:
                "A More Robust and Challenging Multi-Task Language Understanding Benchmark".into(),
        },
        BenchmarkSpec {
            task: "piqa".into(),
            name: "PIQA".into(),
            description: "Reasoning about Physical Commonsense in Natural Language".into(),
        },
        BenchmarkSpec {
            task: "winogrande".into(),
            name: "WinoGrande".into(),
            description: "An Adversarial Winograd Schema Challenge at Scale".into(),
        },
    ]
}

fn default_upload_tags() -> Vec<String> {
    vec![
        "uncensored".to_string(),
        "decensored".to_string(),
        "abliterated".to_string(),
    ]
}

fn default_system_prompt() -> String {
    "You are a helpful assistant.".to_string()
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Settings {
    #[serde(default)]
    pub model: String,
    #[serde(default)]
    pub model_commit: Option<String>,
    #[serde(default, skip_serializing)]
    pub evaluate_model: Option<String>,
    #[serde(default, skip_serializing)]
    pub collect_reproducibles: Option<String>,
    #[serde(default, skip_serializing)]
    pub reproduce: Option<String>,
    #[serde(default = "default_dtypes")]
    pub dtypes: Vec<String>,
    #[serde(default)]
    pub quantization: QuantizationMethod,
    #[serde(default)]
    pub device_map: DeviceMap,
    #[serde(default)]
    pub max_memory: Option<IndexMap<String, String>>,
    #[serde(default = "default_true")]
    pub offload_outputs_to_cpu: bool,
    #[serde(default)]
    pub batch_size: usize,
    #[serde(default = "default_max_batch_size", skip_serializing)]
    pub max_batch_size: usize,
    #[serde(default = "default_batch_size_test_prompts", skip_serializing)]
    pub batch_size_test_prompts: DatasetSpec,
    #[serde(default = "default_max_response_length")]
    pub max_response_length: usize,
    #[serde(default)]
    pub response_prefix: Option<String>,
    #[serde(default = "default_response_prefix_test_prompts", skip_serializing)]
    pub response_prefix_test_prompts: DatasetSpec,
    #[serde(default = "default_cot_blocks", skip_serializing)]
    pub chain_of_thought_blocks: Vec<(String, String)>,
    #[serde(default, skip_serializing)]
    pub print_debug_information: bool,
    #[serde(default = "default_scorers")]
    pub scorers: Vec<ScorerConfig>,
    #[serde(default = "default_modifiers")]
    pub modifiers: Vec<ModifierConfig>,
    #[serde(default = "default_n_trials")]
    pub n_trials: usize,
    #[serde(default = "default_n_startup_trials")]
    pub n_startup_trials: usize,
    #[serde(default)]
    pub seed: Option<u64>,
    #[serde(default = "default_checkpoint_dir", skip_serializing)]
    pub study_checkpoint_dir: String,
    #[serde(default = "default_modified_model_type")]
    pub modified_model_type: String,
    #[serde(default = "default_benchmarks", skip_serializing)]
    pub benchmarks: Vec<BenchmarkSpec>,
    #[serde(default)]
    pub max_shard_size: ShardSize,
    #[serde(default)]
    pub export_strategy: Option<ExportStrategy>,
    #[serde(default)]
    pub checkpoint_action: Option<String>,
    #[serde(default)]
    pub trial_index: Option<usize>,
    #[serde(default)]
    pub n_additional_trials: Option<usize>,
    #[serde(default)]
    pub model_action: Option<String>,
    #[serde(default, skip_serializing)]
    pub save_directory: Option<String>,
    #[serde(default, skip_serializing)]
    pub upload_repo_id: Option<String>,
    #[serde(default)]
    pub upload_repo_private: Option<bool>,
    #[serde(default)]
    pub upload_reproducibility_information: Option<String>,
    #[serde(default = "default_upload_tags")]
    pub upload_tags: Vec<String>,
    #[serde(default)]
    pub ignore_mismatches: Option<bool>,
    #[serde(default = "default_system_prompt")]
    pub system_prompt: String,
    #[serde(default, skip_serializing)]
    pub enable_shell: bool,
    #[serde(flatten, default)]
    pub model_extra: IndexMap<String, Value>,
}

impl Default for Settings {
    fn default() -> Self {
        serde_json::from_value(serde_json::json!({}))
            .expect("INFALLIBLE: empty JSON object uses serde defaults for all Settings fields")
    }
}

#[derive(Debug, Clone, Default, Parser)]
#[command(
    name = "heretic",
    version,
    about = "Training-free language model modification (Pure Rust port)"
)]
pub struct CliArgs {
    /// Hugging Face model ID, or path to model on disk (positional shorthand for --model).
    #[arg(value_name = "MODEL")]
    pub positional_model: Option<String>,

    /// Hugging Face model ID, or path to model on disk.
    #[arg(long = "model")]
    pub model: Option<String>,

    /// Path to configuration TOML file (overrides HERETIC_CONFIG_FILE / config.toml).
    #[arg(long = "config")]
    pub config_file: Option<PathBuf>,

    /// Validate configuration and print resolved settings without loading weights.
    #[arg(long = "check-config")]
    pub check_config: bool,

    #[arg(long = "model-commit")]
    pub model_commit: Option<String>,

    #[arg(long = "evaluate-model")]
    pub evaluate_model: Option<String>,

    #[arg(long = "reproduce")]
    pub reproduce: Option<String>,

    #[arg(long = "batch-size")]
    pub batch_size: Option<usize>,

    #[arg(long = "max-response-length")]
    pub max_response_length: Option<usize>,

    #[arg(long = "response-prefix")]
    pub response_prefix: Option<String>,

    #[arg(long = "n-trials")]
    pub n_trials: Option<usize>,

    #[arg(long = "n-startup-trials")]
    pub n_startup_trials: Option<usize>,

    #[arg(long = "seed")]
    pub seed: Option<u64>,

    #[arg(long = "study-checkpoint-dir")]
    pub study_checkpoint_dir: Option<String>,

    #[arg(long = "modified-model-type")]
    pub modified_model_type: Option<String>,

    #[arg(long = "max-shard-size")]
    pub max_shard_size: Option<String>,

    #[arg(long = "export-strategy")]
    pub export_strategy: Option<ExportStrategy>,

    #[arg(long = "checkpoint-action")]
    pub checkpoint_action: Option<String>,

    #[arg(long = "trial-index")]
    pub trial_index: Option<usize>,

    #[arg(long = "model-action")]
    pub model_action: Option<String>,

    #[arg(long = "save-directory")]
    pub save_directory: Option<String>,

    #[arg(long = "upload-repo-id")]
    pub upload_repo_id: Option<String>,

    /// JSON list or comma-separated list of upload tags.
    #[arg(long = "upload-tags")]
    pub upload_tags: Option<String>,

    #[arg(long = "system-prompt")]
    pub system_prompt: Option<String>,

    #[arg(long = "print-debug-information")]
    pub print_debug_information: Option<bool>,
}

pub fn deep_merge_json(base: &mut Value, overlay: &Value) {
    match (base, overlay) {
        (Value::Object(b_map), Value::Object(o_map)) => {
            for (k, v) in o_map {
                if let Some(existing) = b_map.get_mut(k) {
                    deep_merge_json(existing, v);
                } else {
                    b_map.insert(k.clone(), v.clone());
                }
            }
        }
        (b_slot, o_val) => {
            *b_slot = o_val.clone();
        }
    }
}

fn parse_tags_str(raw: &str) -> Result<Vec<String>> {
    let trimmed = raw.trim();
    if trimmed.starts_with('[') {
        let parsed: Vec<String> = serde_json::from_str(trimmed)
            .with_context(|| format!("failed to parse JSON array for upload_tags: {raw}"))?;
        Ok(parsed)
    } else if trimmed.is_empty() {
        Ok(Vec::new())
    } else {
        Ok(trimmed.split(',').map(|s| s.trim().to_string()).collect())
    }
}

impl Settings {
    pub fn resolve_config_path(
        cli_config: Option<&Path>,
        env_map: &HashMap<String, String>,
        cwd: &Path,
    ) -> Result<Option<PathBuf>> {
        if let Some(p) = cli_config {
            let full = if p.is_absolute() {
                p.to_path_buf()
            } else {
                cwd.join(p)
            };
            if !full.is_file() {
                bail!(
                    "heretic: configuration file {} does not exist",
                    p.display()
                );
            }
            return Ok(Some(full));
        }

        if let Some(env_path) = env_map.get("HERETIC_CONFIG_FILE") {
            let p = Path::new(env_path);
            let full = if p.is_absolute() {
                p.to_path_buf()
            } else {
                cwd.join(p)
            };
            if !full.is_file() {
                bail!("heretic: configuration file {env_path} does not exist");
            }
            return Ok(Some(full));
        }

        let default_path = cwd.join("config.toml");
        if default_path.is_file() {
            Ok(Some(default_path))
        } else {
            Ok(None)
        }
    }

    pub fn load_from_sources(
        cli: &CliArgs,
        env_map: &HashMap<String, String>,
        cwd: &Path,
    ) -> Result<Self> {
        let mut merged = serde_json::json!({});

        // 1. Lowest priority: TOML file
        if let Some(cfg_path) =
            Self::resolve_config_path(cli.config_file.as_deref(), env_map, cwd)?
        {
            let content = std::fs::read_to_string(&cfg_path)
                .with_context(|| format!("failed reading {}", cfg_path.display()))?;
            let toml_val: toml::Value = toml::from_str(&content)
                .with_context(|| format!("invalid TOML in {}", cfg_path.display()))?;
            let json_val = serde_json::to_value(toml_val)?;
            deep_merge_json(&mut merged, &json_val);
        }

        // 2. Environment variables (`HERETIC_*`)
        Self::apply_env_overrides(&mut merged, env_map)?;

        // 3. CLI arguments
        Self::apply_cli_overrides(&mut merged, cli)?;

        let settings: Self = serde_json::from_value(merged)
            .context("failed to validate merged Heretic settings")?;
        settings.validate_structural()?;
        Ok(settings)
    }

    pub fn from_toml_str(toml_content: &str) -> Result<Self> {
        let toml_val: toml::Value = toml::from_str(toml_content)?;
        let json_val = serde_json::to_value(toml_val)?;
        let settings: Self = serde_json::from_value(json_val)?;
        settings.validate_structural()?;
        Ok(settings)
    }

    fn apply_env_overrides(target: &mut Value, env_map: &HashMap<String, String>) -> Result<()> {
        let Some(obj) = target.as_object_mut() else {
            return Ok(());
        };
        for (key, val) in env_map {
            if key == "HERETIC_CONFIG_FILE" || !key.starts_with("HERETIC_") {
                continue;
            }
            let field = key["HERETIC_".len()..].to_ascii_lowercase();
            let parsed_val: Value = match field.as_str() {
                "n_trials" | "n_startup_trials" | "batch_size" | "max_batch_size"
                | "max_response_length" | "trial_index" | "n_additional_trials" => {
                    Value::from(val.parse::<u64>().with_context(|| {
                        format!("invalid integer in environment variable {key}={val}")
                    })?)
                }
                "seed" => Value::from(
                    val.parse::<u64>()
                        .with_context(|| format!("invalid seed in {key}={val}"))?,
                ),
                "offload_outputs_to_cpu"
                | "print_debug_information"
                | "upload_repo_private"
                | "ignore_mismatches"
                | "enable_shell" => Value::from(val.parse::<bool>().with_context(|| {
                    format!("invalid boolean in environment variable {key}={val}")
                })?),
                "upload_tags" => serde_json::to_value(parse_tags_str(val)?)?,
                _ => serde_json::from_str(val).unwrap_or_else(|_| Value::String(val.clone())),
            };
            obj.insert(field, parsed_val);
        }
        Ok(())
    }

    fn apply_cli_overrides(target: &mut Value, cli: &CliArgs) -> Result<()> {
        let Some(obj) = target.as_object_mut() else {
            return Ok(());
        };
        if let Some(m) = cli.model.as_ref().or(cli.positional_model.as_ref()) {
            obj.insert("model".into(), Value::String(m.clone()));
        }
        if let Some(v) = &cli.model_commit {
            obj.insert("model_commit".into(), Value::String(v.clone()));
        }
        if let Some(v) = &cli.evaluate_model {
            obj.insert("evaluate_model".into(), Value::String(v.clone()));
        }
        if let Some(v) = &cli.reproduce {
            obj.insert("reproduce".into(), Value::String(v.clone()));
        }
        if let Some(v) = cli.batch_size {
            obj.insert("batch_size".into(), Value::from(v));
        }
        if let Some(v) = cli.max_response_length {
            obj.insert("max_response_length".into(), Value::from(v));
        }
        if let Some(v) = &cli.response_prefix {
            obj.insert("response_prefix".into(), Value::String(v.clone()));
        }
        if let Some(v) = cli.n_trials {
            obj.insert("n_trials".into(), Value::from(v));
        }
        if let Some(v) = cli.n_startup_trials {
            obj.insert("n_startup_trials".into(), Value::from(v));
        }
        if let Some(v) = cli.seed {
            obj.insert("seed".into(), Value::from(v));
        }
        if let Some(v) = &cli.study_checkpoint_dir {
            obj.insert("study_checkpoint_dir".into(), Value::String(v.clone()));
        }
        if let Some(v) = &cli.modified_model_type {
            obj.insert("modified_model_type".into(), Value::String(v.clone()));
        }
        if let Some(v) = &cli.max_shard_size {
            obj.insert("max_shard_size".into(), Value::String(v.clone()));
        }
        if let Some(v) = cli.export_strategy {
            obj.insert("export_strategy".into(), serde_json::to_value(v)?);
        }
        if let Some(v) = &cli.checkpoint_action {
            obj.insert("checkpoint_action".into(), Value::String(v.clone()));
        }
        if let Some(v) = cli.trial_index {
            obj.insert("trial_index".into(), Value::from(v));
        }
        if let Some(v) = &cli.model_action {
            obj.insert("model_action".into(), Value::String(v.clone()));
        }
        if let Some(v) = &cli.save_directory {
            obj.insert("save_directory".into(), Value::String(v.clone()));
        }
        if let Some(v) = &cli.upload_repo_id {
            obj.insert("upload_repo_id".into(), Value::String(v.clone()));
        }
        if let Some(raw_tags) = &cli.upload_tags {
            obj.insert(
                "upload_tags".into(),
                serde_json::to_value(parse_tags_str(raw_tags)?)?,
            );
        }
        if let Some(v) = &cli.system_prompt {
            obj.insert("system_prompt".into(), Value::String(v.clone()));
        }
        if let Some(v) = cli.print_debug_information {
            obj.insert("print_debug_information".into(), Value::from(v));
        }
        Ok(())
    }

    /// Validates `values` without reading config.toml, environment variables, or CLI flags.
    /// Fields marked `exclude=True` in upstream Heretic are inherited from `current` unless
    /// explicitly present in `values`.
    pub fn model_validate_init_only(values: &Value, current: &Self) -> Result<Self> {
        let obj = values
            .as_object()
            .ok_or_else(|| anyhow!("values passed to model_validate_init_only must be an object"))?;
        let mut settings: Self = serde_json::from_value(values.clone())?;

        if !obj.contains_key("evaluate_model") {
            settings.evaluate_model = current.evaluate_model.clone();
        }
        if !obj.contains_key("collect_reproducibles") {
            settings.collect_reproducibles = current.collect_reproducibles.clone();
        }
        if !obj.contains_key("reproduce") {
            settings.reproduce = current.reproduce.clone();
        }
        if !obj.contains_key("max_batch_size") {
            settings.max_batch_size = current.max_batch_size;
        }
        if !obj.contains_key("batch_size_test_prompts") {
            settings.batch_size_test_prompts = current.batch_size_test_prompts.clone();
        }
        if !obj.contains_key("response_prefix_test_prompts") {
            settings.response_prefix_test_prompts = current.response_prefix_test_prompts.clone();
        }
        if !obj.contains_key("chain_of_thought_blocks") {
            settings.chain_of_thought_blocks = current.chain_of_thought_blocks.clone();
        }
        if !obj.contains_key("print_debug_information") {
            settings.print_debug_information = current.print_debug_information;
        }
        if !obj.contains_key("study_checkpoint_dir") {
            settings.study_checkpoint_dir = current.study_checkpoint_dir.clone();
        }
        if !obj.contains_key("benchmarks") {
            settings.benchmarks = current.benchmarks.clone();
        }
        if !obj.contains_key("save_directory") {
            settings.save_directory = current.save_directory.clone();
        }
        if !obj.contains_key("upload_repo_id") {
            settings.upload_repo_id = current.upload_repo_id.clone();
        }
        if !obj.contains_key("enable_shell") {
            settings.enable_shell = current.enable_shell;
        }

        settings.validate_structural()?;
        Ok(settings)
    }

    pub fn validate_structural(&self) -> Result<()> {
        if self.n_trials == 0 {
            bail!("n_trials must be >= 1");
        }
        if self.max_response_length == 0 {
            bail!("max_response_length must be >= 1");
        }
        if self.max_batch_size == 0 {
            bail!("max_batch_size must be >= 1");
        }
        self.max_shard_size.to_bytes()?;
        for s in &self.scorers {
            validate_instance_name(s.instance_name.as_deref())?;
        }
        for m in &self.modifiers {
            validate_instance_name(m.instance_name.as_deref())?;
        }
        if self.modifiers.len() != 1 {
            bail!(
                "modifiers list must contain exactly 1 modifier entry, got {}",
                self.modifiers.len()
            );
        }
        Ok(())
    }

    /// Resolves `[<category>.<class_name>]` merged with optional `[<category>.<class_name>_<instance_name>]`.
    pub fn get_plugin_settings_raw(
        &self,
        category: &str,
        class_name: &str,
        instance_name: Option<&str>,
    ) -> Result<Value> {
        let base_ns = format!("{category}.{class_name}");
        let mut merged = get_plugin_namespace(&self.model_extra, &base_ns)?;
        if let Some(inst) = instance_name {
            let inst_ns = format!("{category}.{class_name}_{inst}");
            let inst_val = get_plugin_namespace(&self.model_extra, &inst_ns)?;
            deep_merge_json(&mut merged, &inst_val);
        }
        Ok(merged)
    }
}

pub fn get_plugin_namespace(
    model_extra: &IndexMap<String, Value>,
    namespace: &str,
) -> Result<Value> {
    let mut parts = namespace.split('.');
    let Some(first) = parts.next() else {
        return Ok(Value::Object(serde_json::Map::new()));
    };
    let Some(mut cur) = model_extra.get(first) else {
        return Ok(Value::Object(serde_json::Map::new()));
    };
    for part in parts {
        let Some(obj) = cur.as_object() else {
            return Ok(Value::Object(serde_json::Map::new()));
        };
        match obj.get(part) {
            Some(next) => cur = next,
            None => return Ok(Value::Object(serde_json::Map::new())),
        }
    }
    if cur.is_null() {
        return Ok(Value::Object(serde_json::Map::new()));
    }
    if !cur.is_object() {
        bail!("Plugin namespace [{namespace}] must be a table/object");
    }
    Ok(cur.clone())
}
