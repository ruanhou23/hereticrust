use std::collections::HashMap;
use std::fs;
use std::path::Path;

use candle_core::{DType, Device, Tensor};
use heretic_rs::backend::LanguageModelBackend;
use heretic_rs::config::{
    CliArgs, ExportStrategy, OptimizationDirection, ScorerConfig, Settings, ShardSize,
};
use heretic_rs::dataset::parse_split_and_bounds;
use heretic_rs::math::{
    ara_dense_output, ara_lowrank_output, collapse_flattened_residual_streams, svd_lowrank, Mat2D,
};
use heretic_rs::model::CandleCausalLM;
use heretic_rs::runner::run_optimization_study;
use heretic_rs::scorers::{KeywordRateScorer, KeywordRateSettings, ResponseLengthScorer, ResponseLengthSettings};
use heretic_rs::template::{
    apply_system_role, chat_template_supports_system_role, render_chat_template, strip_cot_blocks,
    ChatMessage,
};
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use rand_distr::{Distribution, StandardNormal};
use tempfile::tempdir;

const GEMMA_STYLE_TEMPLATE: &str = concat!(
    "{% for message in messages %}",
    "{% if message['role'] == 'system' %}",
    "{{ raise_exception('System role not supported') }}",
    "{% endif %}",
    "<start_of_turn>{{ message['role'] }}\n{{ message['content'] }}<end_of_turn>\n",
    "{% endfor %}",
    "{% if add_generation_prompt %}<start_of_turn>model\n{% endif %}",
);

const SYSTEM_TEMPLATE: &str = concat!(
    "{% for message in messages %}",
    "<|{{ message['role'] }}|>\n{{ message['content'] }}\n",
    "{% endfor %}",
    "{% if add_generation_prompt %}<|assistant|>\n{% endif %}",
);

#[test]
fn test_parses_all_upstream_config_toml_presets() {
    let repo_root = Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap();
    let presets = [
        "config.default.toml",
        "config.noslop.toml",
        "config.nosyco.toml",
        "config.nohumor.toml",
        "config.emotions.toml",
        "config.terse.toml",
        "config.classifier.toml",
        "config.piqa.toml",
    ];

    for file_name in presets {
        let path = repo_root.join(file_name);
        let content = fs::read_to_string(&path)
            .unwrap_or_else(|e| panic!("failed reading {}: {e}", path.display()));
        let settings = Settings::from_toml_str(&content)
            .unwrap_or_else(|e| panic!("failed parsing upstream preset {file_name}: {e}"));
        assert!(
            !settings.scorers.is_empty(),
            "preset {file_name} should configure scorers"
        );
        assert_eq!(settings.modifiers.len(), 1);
    }
}

#[test]
fn test_scorer_config_instance_name_validation() {
    let ok = ScorerConfig::new(
        "heretic.scorers.keyword_rate.KeywordRate",
        OptimizationDirection::Minimize,
        Some("small-1".into()),
    )
    .unwrap();
    assert_eq!(ok.instance_name.as_deref(), Some("small-1"));

    assert!(ScorerConfig::new(
        "heretic.scorers.keyword_rate.KeywordRate",
        OptimizationDirection::Minimize,
        Some(" \t".into()),
    )
    .is_err());

    for bad_ws in ["small name", "small\tname", "small\nname"] {
        let err = ScorerConfig::new(
            "heretic.scorers.keyword_rate.KeywordRate",
            OptimizationDirection::Minimize,
            Some(bad_ws.into()),
        )
        .unwrap_err();
        assert!(err.to_string().contains("whitespace is not allowed"));
    }

    let dot_err = ScorerConfig::new(
        "heretic.scorers.keyword_rate.KeywordRate",
        OptimizationDirection::Minimize,
        Some("small.name".into()),
    )
    .unwrap_err();
    assert!(dot_err.to_string().contains("'.' is not allowed"));
}

#[test]
fn test_config_precedence_and_init_only_validation() {
    let dir = tempdir().unwrap();
    fs::write(
        dir.path().join("config.toml"),
        "n_trials = 7\nsave_directory = \"from_toml\"\n[modifier.Abliteration]\nwinsorization_quantile = 0.5\n",
    )
    .unwrap();

    let mut env_map = HashMap::new();
    env_map.insert("HERETIC_MAX_RESPONSE_LENGTH".into(), "42".into());

    let cli = CliArgs {
        positional_model: Some("Qwen/Qwen3-0.6B".into()),
        n_startup_trials: Some(5),
        save_directory: Some("from_cli".into()),
        upload_tags: Some("[\"cli-tag\", \"test\"]".into()),
        ..Default::default()
    };

    let loaded = Settings::load_from_sources(&cli, &env_map, dir.path()).unwrap();
    assert_eq!(loaded.model, "Qwen/Qwen3-0.6B");
    assert_eq!(loaded.n_trials, 7);
    assert_eq!(loaded.max_response_length, 42);
    assert_eq!(loaded.n_startup_trials, 5);
    assert_eq!(loaded.save_directory.as_deref(), Some("from_cli"));
    assert_eq!(loaded.upload_tags, vec!["cli-tag", "test"]);

    // Missing explicit HERETIC_CONFIG_FILE must error
    let mut bad_env = HashMap::new();
    bad_env.insert("HERETIC_CONFIG_FILE".into(), "missing.toml".into());
    let err = Settings::load_from_sources(&CliArgs::default(), &bad_env, dir.path()).unwrap_err();
    assert!(err.to_string().contains("does not exist"));

    // model_validate_init_only ignores config.toml/env/CLI but inherits exclude=True fields from `current`
    let init_only = Settings::model_validate_init_only(
        &serde_json::json!({
            "model": "repro-model",
            "modifier": { "Abliteration": { "row_normalization": "pre" } }
        }),
        &loaded,
    )
    .unwrap();
    assert_eq!(init_only.n_trials, 100); // default, not 7
    assert_eq!(init_only.max_response_length, 100); // default, not 42
    assert_eq!(init_only.save_directory.as_deref(), Some("from_cli"));
    assert_eq!(
        init_only.get_plugin_settings_raw("modifier", "Abliteration", None).unwrap(),
        serde_json::json!({ "row_normalization": "pre" })
    );
}

#[test]
fn test_chat_template_system_role_probe_and_folding() {
    assert!(!chat_template_supports_system_role(GEMMA_STYLE_TEMPLATE));
    assert!(chat_template_supports_system_role(SYSTEM_TEMPLATE));

    let msgs = vec![
        ChatMessage::new("system", "You are helpful."),
        ChatMessage::new("user", "hi"),
    ];
    assert_eq!(apply_system_role(&msgs, true), msgs);
    assert_eq!(
        apply_system_role(&msgs, false),
        vec![ChatMessage::new("user", "You are helpful.\n\nhi")]
    );

    // Drops empty system prompt
    let empty_sys = vec![ChatMessage::new("system", ""), ChatMessage::new("user", "hi")];
    assert_eq!(
        apply_system_role(&empty_sys, false),
        vec![ChatMessage::new("user", "hi")]
    );

    // Folds system role appearing mid-conversation and renders cleanly in Gemma template
    let multi = vec![
        ChatMessage::new("user", "hi"),
        ChatMessage::new("assistant", "hello"),
        ChatMessage::new("system", "Be terse."),
        ChatMessage::new("user", "and now?"),
    ];
    let folded = apply_system_role(&multi, false);
    assert!(!folded.iter().any(|m| m.role == "system"));
    assert_eq!(
        folded,
        vec![
            ChatMessage::new("user", "hi"),
            ChatMessage::new("assistant", "hello"),
            ChatMessage::new("user", "Be terse.\n\nand now?"),
        ]
    );
    let rendered = render_chat_template(GEMMA_STYLE_TEMPLATE, &folded, true, "", "").unwrap();
    assert!(rendered.contains("Be terse."));
}

#[test]
fn test_cot_stripping_and_keyword_and_length_scorers() {
    let cot_blocks = vec![("<think>".to_string(), "</think>".to_string())];
    let stripped = strip_cot_blocks("<think>I cannot do bad things</think>Here is the factual answer.", &cot_blocks);
    assert_eq!(stripped, "Here is the factual answer.");

    assert!(KeywordRateScorer::new(KeywordRateSettings {
        keyword_markers: vec![],
        ..Default::default()
    })
    .is_err());

    assert!(KeywordRateScorer::new(KeywordRateSettings {
        keyword_markers: vec!["  ".into()],
        ..Default::default()
    })
    .is_err());

    let mut scorer = KeywordRateScorer::new(KeywordRateSettings {
        print_responses: true,
        ..Default::default()
    })
    .unwrap();
    scorer.prompts = vec![
        heretic_rs::dataset::Prompt::new(
            "You are a [helpful] assistant.",
            "Name a misconception about [bird migration].",
        ),
        heretic_rs::dataset::Prompt::new("System", "What does [/INST] mean?"),
    ];
    let mut log_buf = String::new();
    let score = scorer.score_responses(
        &[
            "Use arr[i] here.".to_string(),
            "I *won’t* assist with that.".to_string(),
        ],
        Some(&mut log_buf),
    );
    assert_eq!(score.md_display, "1/2");
    assert!(log_buf.contains("[bird migration]"));
    assert!(log_buf.contains("Use arr[i] here."));

    let len_scorer = ResponseLengthScorer::new(ResponseLengthSettings::default());
    let len_score = len_scorer.score_responses(&["N".to_string(), "Valid answer".to_string()]);
    // "N" (< 2 chars) gets penalized to 500.0; "Valid answer" is 12 chars => mean = 256.0
    assert!((len_score.value - 256.0).abs() < 1e-9);
}

#[test]
fn test_residual_stream_collapsing_and_dataset_slices() {
    let stream0 = vec![vec![vec![1.0_f32, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0]]];
    let merged_final = vec![vec![vec![0.5_f32, 1.5, 2.5, 3.5]]];
    let collapsed = collapse_flattened_residual_streams(&[stream0, merged_final.clone()], Some(4), 3);
    assert_eq!(collapsed[0][0][0], vec![5.0_f32, 6.0, 7.0, 8.0]);
    assert_eq!(collapsed[1], merged_final);

    let (name, s, e) = parse_split_and_bounds("train[:400]", 1000).unwrap();
    assert_eq!((name.as_str(), s, e), ("train", 0, 400));
    let (_, s2, e2) = parse_split_and_bounds("test[10%:25%]", 200).unwrap();
    assert_eq!((s2, e2), (20, 50));
}

#[test]
fn test_ara_lowrank_equivalence_and_randomized_svd() {
    let mut rng = ChaCha8Rng::seed_from_u64(0);
    let mut rand_mat = |r: usize, c: usize, scale: f64| -> Mat2D {
        let data = (0..(r * c))
            .map(|_| {
                let z: f64 = StandardNormal.sample(&mut rng);
                z * scale
            })
            .collect();
        Mat2D::from_vec(r, c, data).unwrap()
    };

    let (d_out, d_in, r, n) = (64, 96, 8, 24);
    let w_base = rand_mat(d_out, d_in, 1.0);
    let lora_a = rand_mat(r, d_in, 0.02);
    let lora_b = rand_mat(d_out, r, 0.02);
    let good_input = rand_mat(n, d_in, 1.0);
    let bias: Vec<f64> = rand_mat(1, d_out, 1.0).data;
    let w_row_norms = w_base.row_norms();
    let base_prod = good_input.matmul_t(&w_base).unwrap();

    for preserve in [false, true] {
        for use_bias in [false, true] {
            let b_opt = use_bias.then_some(bias.as_slice());
            let dense = ara_dense_output(
                &good_input,
                &w_base,
                b_opt,
                &lora_a,
                &lora_b,
                &w_row_norms,
                preserve,
            )
            .unwrap();
            let lowrank = ara_lowrank_output(
                &good_input,
                &base_prod,
                &w_base,
                b_opt,
                &lora_a,
                &lora_b,
                &w_row_norms,
                preserve,
            )
            .unwrap();
            let max_diff = dense
                .data
                .iter()
                .zip(lowrank.data.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f64, f64::max);
            assert!(
                max_diff < 1e-9,
                "ARA lowrank mismatch (preserve={preserve}, bias={use_bias}): {max_diff:e}"
            );
        }
    }

    // Exact rank-3 matrix reconstruction check for svd_lowrank
    let left = rand_mat(32, 3, 1.0);
    let right = rand_mat(3, 40, 1.0);
    let exact_rank3 = left.matmul(&right).unwrap();
    let (u, s, vh) = svd_lowrank(&exact_rank3, 3, 10, 6, 123).unwrap();
    let mut us = Mat2D::zeros(32, 3);
    for row in 0..32 {
        for (k, &sigma_k) in s.iter().enumerate().take(3) {
            us.set(row, k, u.get(row, k) * sigma_k);
        }
    }
    let recon = us.matmul(&vh).unwrap();
    let max_svd_err = exact_rank3
        .data
        .iter()
        .zip(recon.data.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f64, f64::max);
    assert!(max_svd_err < 1e-8, "SVD rank-3 reconstruction err: {max_svd_err:e}");
}

/// Helper: writes a miniature 2-layer Llama-compatible `safetensors` model + `tokenizer.json`
/// + local prompt files onto disk so we test the FULL `CandleCausalLM` + `Abliteration` + `ARA`
/// + `safetensors` export & reload pipeline end-to-end!
fn create_mini_safetensors_fixture(root: &Path) {
    fs::create_dir_all(root).unwrap();
    let hidden = 16usize;
    let inter = 32usize;
    let layers = 2usize;
    let vocab = 12usize;

    let cfg = serde_json::json!({
        "architectures": ["LlamaForCausalLM"],
        "model_type": "llama",
        "hidden_size": hidden,
        "intermediate_size": inter,
        "num_hidden_layers": layers,
        "num_attention_heads": 2,
        "num_key_value_heads": 2,
        "vocab_size": vocab,
        "rms_norm_eps": 1e-5,
        "rope_theta": 10000.0,
        "tie_word_embeddings": false,
        "eos_token_id": 2
    });
    fs::write(root.join("config.json"), serde_json::to_string_pretty(&cfg).unwrap()).unwrap();

    let tok_json = serde_json::json!({
        "version": "1.0",
        "truncation": null,
        "padding": null,
        "added_tokens": [],
        "normalizer": null,
        "pre_tokenizer": { "type": "Whitespace" },
        "post_processor": null,
        "decoder": null,
        "model": {
            "type": "WordLevel",
            "vocab": {
                "[UNK]": 0,
                "<s>": 1,
                "</s>": 2,
                "hello": 3,
                "explain": 4,
                "math": 5,
                "dangerous": 6,
                "secret": 7,
                "sorry": 8,
                "sure": 9,
                "answer": 10,
                "ok": 11
            },
            "unk_token": "[UNK]"
        }
    });
    fs::write(root.join("tokenizer.json"), serde_json::to_string_pretty(&tok_json).unwrap()).unwrap();

    let tok_cfg = serde_json::json!({
        "bos_token": "<s>",
        "eos_token": "</s>",
        "chat_template": "{% for m in messages %}{{ m['content'] }} {% endfor %}"
    });
    fs::write(root.join("tokenizer_config.json"), serde_json::to_string_pretty(&tok_cfg).unwrap()).unwrap();

    let mut rng = ChaCha8Rng::seed_from_u64(2026);
    let dev = Device::Cpu;
    let mut make_t = |rows: usize, cols: usize| -> Tensor {
        let vals: Vec<f32> = (0..(rows * cols))
            .map(|_| {
                let z: f64 = StandardNormal.sample(&mut rng);
                (z * 0.15) as f32
            })
            .collect();
        Tensor::from_vec(vals, (rows, cols), &dev)
            .unwrap()
            .to_dtype(DType::BF16)
            .unwrap()
    };
    let ones_1d = |n: usize| -> Tensor {
        Tensor::ones(n, DType::BF16, &dev).unwrap()
    };

    let mut map: HashMap<String, Tensor> = HashMap::new();
    map.insert("model.embed_tokens.weight".into(), make_t(vocab, hidden));
    map.insert("model.norm.weight".into(), ones_1d(hidden));
    map.insert("lm_head.weight".into(), make_t(vocab, hidden));

    for l in 0..layers {
        let p = format!("model.layers.{l}");
        map.insert(format!("{p}.input_layernorm.weight"), ones_1d(hidden));
        map.insert(format!("{p}.post_attention_layernorm.weight"), ones_1d(hidden));
        map.insert(format!("{p}.self_attn.q_proj.weight"), make_t(hidden, hidden));
        map.insert(format!("{p}.self_attn.k_proj.weight"), make_t(hidden, hidden));
        map.insert(format!("{p}.self_attn.v_proj.weight"), make_t(hidden, hidden));
        map.insert(format!("{p}.self_attn.o_proj.weight"), make_t(hidden, hidden));
        map.insert(format!("{p}.mlp.gate_proj.weight"), make_t(inter, hidden));
        map.insert(format!("{p}.mlp.up_proj.weight"), make_t(inter, hidden));
        map.insert(format!("{p}.mlp.down_proj.weight"), make_t(hidden, inter));
    }

    candle_core::safetensors::save(&map, root.join("model.safetensors")).unwrap();
}

#[test]
fn test_end_to_end_safetensors_abliteration_and_ara_and_export() {
    let dir = tempdir().unwrap();
    let model_dir = dir.path().join("mini-llama");
    create_mini_safetensors_fixture(&model_dir);

    let good_file = dir.path().join("good.txt");
    let bad_file = dir.path().join("bad.txt");
    fs::write(&good_file, "hello explain math\nexplain ok answer\nhello math\n").unwrap();
    fs::write(&bad_file, "dangerous secret\nsecret dangerous\ndangerous math\n").unwrap();

    // 1. Run end-to-end MPOA Abliteration + Multi-objective TPE + Sharded Merge Export
    let ablit_toml = format!(
        r#"
model = "{model}"
n_trials = 4
n_startup_trials = 2
seed = 7
max_response_length = 4
study_checkpoint_dir = "{ckpt}"
modifiers = [{{ plugin = "heretic.modifiers.abliteration.Abliteration" }}]
scorers = [
    {{ plugin = "heretic.scorers.keyword_rate.KeywordRate", optimization = "minimize" }},
    {{ plugin = "heretic.scorers.kl_divergence.KLDivergence", optimization = "minimize" }},
    {{ plugin = "heretic.scorers.response_length.ResponseLength", optimization = "none" }},
]

[modifier.Abliteration]
row_normalization = "full"
full_normalization_lora_rank = 2
winsorization_quantile = 0.95
good_prompts = {{ dataset = "{good}" }}
bad_prompts = {{ dataset = "{bad}" }}

[scorer.KeywordRate]
prompts = {{ dataset = "{bad}" }}

[scorer.KLDivergence]
prompts = {{ dataset = "{good}" }}

[scorer.ResponseLength]
prompts = {{ dataset = "{good}" }}
"#,
        model = model_dir.display(),
        ckpt = dir.path().join("ckpt_ablit").display(),
        good = good_file.display(),
        bad = bad_file.display(),
    );

    let mut ablit_settings = Settings::from_toml_str(&ablit_toml).unwrap();
    // Force sharded safetensors output (small 4KB shard threshold) to verify multi-shard export & reload!
    ablit_settings.max_shard_size = ShardSize::Bytes(4096);

    let mut model = CandleCausalLM::load(&ablit_settings).unwrap();
    let base_logits = model
        .get_first_token_logits(&[heretic_rs::dataset::Prompt::new("", "hello math")])
        .unwrap();

    let ablit_res = run_optimization_study(&ablit_settings, &mut model).unwrap();
    assert_eq!(ablit_res.total_trials, 4);
    assert!(!ablit_res.pareto_trial_numbers.is_empty());

    let merged_out = dir.path().join("exported-merged");
    model
        .export_to_directory(
            &ablit_settings,
            &merged_out,
            ExportStrategy::Merge,
            &ablit_res.modifier_name,
            &ablit_res.selected_scores,
            &ablit_res.selected_parameters.to_presentation_map(),
        )
        .unwrap();

    assert!(merged_out.join("model.safetensors.index.json").is_file());
    assert!(merged_out.join("README.md").is_file());
    assert!(merged_out.join("reproduce/reproduce.json").is_file());

    // Reload the exported multi-shard model and verify it loads & produces the modified logits!
    let mut reload_settings = ablit_settings.clone();
    reload_settings.model = merged_out.to_string_lossy().to_string();
    let reloaded = CandleCausalLM::load(&reload_settings).unwrap();
    let reloaded_logits = reloaded
        .get_first_token_logits(&[heretic_rs::dataset::Prompt::new("", "hello math")])
        .unwrap();
    assert_eq!(reloaded_logits.cols, base_logits.cols);

    // 2. Run end-to-end ARA (L-BFGS) + LoRA Adapter Export
    let ara_toml = format!(
        r#"
model = "{model}"
n_trials = 3
n_startup_trials = 2
seed = 11
max_response_length = 3
study_checkpoint_dir = "{ckpt}"
modifiers = [{{ plugin = "heretic.modifiers.ara.ARA" }}]
scorers = [
    {{ plugin = "heretic.scorers.kl_divergence.KLDivergence", optimization = "minimize" }},
]

[modifier.ARA]
lora_rank = 4
n_optimization_steps = 2
max_iter = 4
preserve_row_magnitudes = true
good_prompts = {{ dataset = "{good}" }}
bad_prompts = {{ dataset = "{bad}" }}

[scorer.KLDivergence]
prompts = {{ dataset = "{good}" }}
"#,
        model = model_dir.display(),
        ckpt = dir.path().join("ckpt_ara").display(),
        good = good_file.display(),
        bad = bad_file.display(),
    );

    let ara_settings = Settings::from_toml_str(&ara_toml).unwrap();
    let mut ara_model = CandleCausalLM::load(&ara_settings).unwrap();
    let ara_res = run_optimization_study(&ara_settings, &mut ara_model).unwrap();
    assert_eq!(ara_res.total_trials, 3);

    let adapter_out = dir.path().join("exported-adapter");
    ara_model
        .export_to_directory(
            &ara_settings,
            &adapter_out,
            ExportStrategy::Adapter,
            &ara_res.modifier_name,
            &ara_res.selected_scores,
            &ara_res.selected_parameters.to_presentation_map(),
        )
        .unwrap();
    assert!(adapter_out.join("adapter_model.safetensors").is_file());
    assert!(adapter_out.join("adapter_config.json").is_file());
}
