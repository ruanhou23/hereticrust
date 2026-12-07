use std::fs;
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};

use anyhow::{anyhow, bail, Context, Result};
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::config::{DatasetSpec, Settings, SingleDatasetSpec};

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Prompt {
    pub system: String,
    pub user: String,
}

impl Prompt {
    pub fn new(system: impl Into<String>, user: impl Into<String>) -> Self {
        Self {
            system: system.into(),
            user: user.into(),
        }
    }
}

pub fn is_hf_path(path: &str) -> bool {
    if Path::new(path).exists() {
        return false;
    }
    let parts: Vec<&str> = path.split('/').collect();
    parts.len() == 2 && !parts[0].is_empty() && !parts[1].is_empty() && !parts[0].starts_with('.')
}

/// Parses Hugging Face split slice expressions such as:
/// - `"train"` -> `("train", 0, len)`
/// - `"train[:400]"` -> `("train", 0, min(400, len))`
/// - `"test[10:50]"` -> `("test", min(10, len), min(50, len))`
/// - `"train[:25%]"` -> `("train", 0, round(0.25 * len))`
/// - `"[:100]"` -> `("", 0, min(100, len))`
pub fn parse_split_and_bounds(split_str: &str, total_len: usize) -> Result<(String, usize, usize)> {
    let trimmed = split_str.trim();
    let Some(open_bracket) = trimmed.find('[') else {
        return Ok((trimmed.to_string(), 0, total_len));
    };
    if !trimmed.ends_with(']') {
        bail!("invalid dataset split specification '{split_str}': missing closing ']'");
    }
    let split_name = trimmed[..open_bracket].trim().to_string();
    let inner = &trimmed[open_bracket + 1..trimmed.len() - 1];
    let Some((left_raw, right_raw)) = inner.split_once(':') else {
        bail!("invalid slice '{inner}' in split '{split_str}': expected 'start:end'");
    };

    let parse_endpoint = |ep: &str, default_val: usize| -> Result<usize> {
        let s = ep.trim();
        if s.is_empty() {
            return Ok(default_val);
        }
        if let Some(pct_str) = s.strip_suffix('%') {
            let pct: f64 = pct_str
                .trim()
                .parse()
                .with_context(|| format!("invalid percentage '{s}' in split '{split_str}'"))?;
            let idx = ((pct / 100.0) * (total_len as f64)).round().max(0.0) as usize;
            return Ok(idx.min(total_len));
        }
        let raw_int: isize = s
            .parse()
            .with_context(|| format!("invalid slice index '{s}' in split '{split_str}'"))?;
        if raw_int < 0 {
            let from_end = total_len.saturating_sub(raw_int.unsigned_abs());
            Ok(from_end)
        } else {
            Ok((raw_int as usize).min(total_len))
        }
    };

    let start = parse_endpoint(left_raw, 0)?;
    let end = parse_endpoint(right_raw, total_len)?;
    Ok((split_name, start, end.max(start)))
}

/// Extracts a `[split_name, requested_start, requested_end]` hint before knowing `total_len`
/// so remote Hugging Face `datasets-server` queries only fetch the needed rows.
fn parse_remote_split_hint(split_str: &str) -> Result<(String, usize, Option<usize>)> {
    let trimmed = split_str.trim();
    let Some(open_bracket) = trimmed.find('[') else {
        return Ok((trimmed.to_string(), 0, None));
    };
    if !trimmed.ends_with(']') {
        bail!("invalid split specification '{split_str}'");
    }
    let split_name = trimmed[..open_bracket].trim().to_string();
    let inner = &trimmed[open_bracket + 1..trimmed.len() - 1];
    let Some((left, right)) = inner.split_once(':') else {
        bail!("invalid slice in '{split_str}'");
    };
    if left.contains('%') || right.contains('%') || left.contains('-') || right.contains('-') {
        return Ok((split_name, 0, None));
    }
    let start = if left.trim().is_empty() {
        0
    } else {
        left.trim().parse::<usize>()?
    };
    let end = if right.trim().is_empty() {
        None
    } else {
        Some(right.trim().parse::<usize>()?)
    };
    Ok((split_name, start, end))
}

pub fn load_prompts(settings: &Settings, spec: &DatasetSpec) -> Result<Vec<Prompt>> {
    let mut all = Vec::new();
    for single in spec.specs() {
        let mut chunk = load_prompts_single(settings, single)?;
        all.append(&mut chunk);
    }
    Ok(all)
}

pub fn load_prompts_single(settings: &Settings, spec: &SingleDatasetSpec) -> Result<Vec<Prompt>> {
    let p = Path::new(&spec.dataset);
    let raw_strings: Vec<String> = if p.is_file() {
        load_from_local_file(p, spec)?
    } else if p.is_dir() {
        load_from_local_dir(p, spec)?
    } else if is_hf_path(&spec.dataset) {
        load_from_hf_datasets_server(spec)?
    } else {
        bail!(
            "dataset source '{}' is neither an existing local path nor a valid Hugging Face dataset ID",
            spec.dataset
        );
    };

    let sys_prompt = spec
        .system_prompt
        .as_deref()
        .unwrap_or(&settings.system_prompt);

    Ok(raw_strings
        .into_iter()
        .map(|mut text| {
            if !spec.prefix.is_empty() {
                text = format!("{} {text}", spec.prefix);
            }
            if !spec.suffix.is_empty() {
                text = format!("{text} {}", spec.suffix);
            }
            Prompt::new(sys_prompt, text)
        })
        .collect())
}

fn load_from_local_file(path: &Path, spec: &SingleDatasetSpec) -> Result<Vec<String>> {
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();

    let all_rows: Vec<String> = match ext.as_str() {
        "jsonl" => {
            let col = spec.column.as_deref().ok_or_else(|| {
                anyhow!("The \"column\" field is required for JSONL dataset: {}", path.display())
            })?;
            let file = fs::File::open(path)?;
            let mut rows = Vec::new();
            for line in BufReader::new(file).lines() {
                let l = line?;
                if l.trim().is_empty() {
                    continue;
                }
                let obj: Value = serde_json::from_str(&l)?;
                if let Some(val) = obj.get(col).and_then(Value::as_str) {
                    rows.push(val.to_string());
                }
            }
            rows
        }
        "json" => {
            let col = spec.column.as_deref().ok_or_else(|| {
                anyhow!("The \"column\" field is required for JSON dataset: {}", path.display())
            })?;
            let content = fs::read_to_string(path)?;
            let parsed: Value = serde_json::from_str(&content)?;
            let arr = parsed
                .as_array()
                .ok_or_else(|| anyhow!("expected JSON array in {}", path.display()))?;
            arr.iter()
                .filter_map(|item| item.get(col).and_then(Value::as_str).map(str::to_string))
                .collect()
        }
        _ => {
            // Plain text file: one prompt per non-empty line (`column` ignored, `split` optional).
            let content = fs::read_to_string(path)?;
            content
                .lines()
                .map(str::trim)
                .filter(|l| !l.is_empty())
                .map(str::to_string)
                .collect()
        }
    };

    if let Some(split_str) = &spec.split {
        let normalized = if split_str.starts_with('[') {
            format!("_{split_str}")
        } else {
            split_str.clone()
        };
        let (_, start, end) = parse_split_and_bounds(&normalized, all_rows.len())?;
        Ok(all_rows[start..end].to_vec())
    } else {
        Ok(all_rows)
    }
}

fn load_from_local_dir(dir: &Path, spec: &SingleDatasetSpec) -> Result<Vec<String>> {
    let split_raw = spec.split.as_deref().ok_or_else(|| {
        anyhow!(
            "The \"split\" field is required for directory datasets: {}",
            dir.display()
        )
    })?;
    let col = spec.column.as_deref().ok_or_else(|| {
        anyhow!(
            "The \"column\" field is required for directory datasets: {}",
            dir.display()
        )
    })?;
    let split_name = split_raw.split('[').next().unwrap_or("train").trim();

    let candidates = [
        dir.join(format!("{split_name}.jsonl")),
        dir.join(format!("{split_name}.json")),
        dir.join(format!("{split_name}.txt")),
    ];
    for cand in &candidates {
        if cand.is_file() {
            let mut sub_spec = spec.clone();
            sub_spec.column = Some(col.to_string());
            return load_from_local_file(cand, &sub_spec);
        }
    }
    bail!(
        "no local split file ({split_name}.jsonl / .json / .txt) found in {}",
        dir.display()
    );
}

fn dataset_cache_dir() -> PathBuf {
    if let Ok(home) = std::env::var("HOME") {
        PathBuf::from(home).join(".cache/heretic-rs/datasets")
    } else {
        PathBuf::from(".heretic-cache/datasets")
    }
}

fn load_from_hf_datasets_server(spec: &SingleDatasetSpec) -> Result<Vec<String>> {
    let split_raw = spec
        .split
        .as_deref()
        .ok_or_else(|| anyhow!("The \"split\" field is required for datasets: {}", spec.dataset))?;
    let col = spec.column.as_deref().ok_or_else(|| {
        anyhow!(
            "The \"column\" field is required for datasets: {}",
            spec.dataset
        )
    })?;

    let (split_name, hint_start, hint_end) = parse_remote_split_hint(split_raw)?;
    let cfg_name = spec.config.as_deref().unwrap_or("default");

    let safe_key = format!(
        "{}__{}__{}__{}.json",
        spec.dataset.replace('/', "__"),
        cfg_name,
        split_raw.replace(['[', ']', ':', '%'], "_"),
        col
    );
    let cache_path = dataset_cache_dir().join(safe_key);
    if cache_path.is_file() {
        let cached = fs::read_to_string(&cache_path)?;
        let rows: Vec<String> = serde_json::from_str(&cached)?;
        return Ok(rows);
    }

    let max_needed = hint_end.unwrap_or(hint_start + 1_000);
    let mut offset = hint_start;
    let mut collected = Vec::new();

    while offset < max_needed {
        let length = (max_needed - offset).min(100);
        let url = format!(
            "https://datasets-server.huggingface.co/rows?dataset={}&config={}&split={}&offset={}&length={}",
            spec.dataset, cfg_name, split_name, offset, length
        );
        let resp: Value = ureq::get(&url)
            .call()
            .with_context(|| format!("failed fetching Hugging Face dataset rows from {url}"))?
            .into_json()?;

        let Some(rows) = resp.get("rows").and_then(Value::as_array) else {
            break;
        };
        if rows.is_empty() {
            break;
        }
        for entry in rows {
            if let Some(text) = entry
                .get("row")
                .and_then(|r| r.get(col))
                .and_then(Value::as_str)
            {
                collected.push(text.to_string());
            }
        }
        if rows.len() < length {
            break;
        }
        offset += rows.len();
    }

    if hint_end.is_none() {
        let (_, start, end) = parse_split_and_bounds(split_raw, collected.len())?;
        collected = collected[start..end].to_vec();
    }

    if let Some(parent) = cache_path.parent() {
        let _ = fs::create_dir_all(parent);
        if let Ok(serialized) = serde_json::to_string(&collected) {
            let _ = fs::write(&cache_path, serialized);
        }
    }

    Ok(collected)
}
