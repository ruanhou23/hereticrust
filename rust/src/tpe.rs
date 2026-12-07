use std::fs;
use std::io::{BufRead, BufReader, Write};
use std::path::Path;

use anyhow::{Context, Result};
use indexmap::IndexMap;
use rand::Rng;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use rand_distr::{Distribution, Normal};
use serde::{Deserialize, Serialize};

use crate::config::OptimizationDirection;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StudyDirection {
    Minimize,
    Maximize,
}

impl StudyDirection {
    pub fn from_opt(opt: OptimizationDirection) -> Option<Self> {
        match opt {
            OptimizationDirection::Minimize => Some(Self::Minimize),
            OptimizationDirection::Maximize => Some(Self::Maximize),
            OptimizationDirection::None => None,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", content = "value", rename_all = "snake_case")]
pub enum ParamValue {
    Float(f64),
    Int(i64),
    Categorical(String),
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CompletedTrial {
    pub number: usize,
    pub params: IndexMap<String, ParamValue>,
    pub values: Vec<f64>,
    #[serde(default)]
    pub user_attrs: IndexMap<String, serde_json::Value>,
}

/// Active trial passed to `Modifier::suggest_parameters`, implementing Optuna-compatible
/// `suggest_float` (linear & log), `suggest_int`, and `suggest_categorical` via TPE.
pub struct Trial<'a> {
    pub number: usize,
    pub params: IndexMap<String, ParamValue>,
    study: &'a mut Study,
}

impl<'a> Trial<'a> {
    pub fn suggest_float(&mut self, name: &str, low: f64, high: f64, log: bool) -> f64 {
        let lo = low.min(high);
        let hi = low.max(high);
        if (hi - lo).abs() <= 1e-15 {
            self.params
                .insert(name.to_string(), ParamValue::Float(lo));
            return lo;
        }
        let val = self.study.sample_float(name, lo, hi, log);
        self.params
            .insert(name.to_string(), ParamValue::Float(val));
        val
    }

    pub fn suggest_int(&mut self, name: &str, low: i64, high: i64) -> i64 {
        let lo = low.min(high);
        let hi = low.max(high);
        if lo == hi {
            self.params.insert(name.to_string(), ParamValue::Int(lo));
            return lo;
        }
        let val = self.study.sample_int(name, lo, hi);
        self.params.insert(name.to_string(), ParamValue::Int(val));
        val
    }

    pub fn suggest_categorical(&mut self, name: &str, choices: &[&str]) -> String {
        let chosen = self.study.sample_categorical(name, choices);
        self.params
            .insert(name.to_string(), ParamValue::Categorical(chosen.clone()));
        chosen
    }
}

/// Multi-objective Tree-structured Parzen Estimator (TPE) study with Pareto ranking
/// and JSONL checkpoint persistence (replacing Optuna `TPESampler` + `JournalStorage`).
pub struct Study {
    pub directions: Vec<StudyDirection>,
    pub n_startup_trials: usize,
    pub gamma: f64,
    pub n_ei_candidates: usize,
    pub trials: Vec<CompletedTrial>,
    rng: ChaCha8Rng,
}

impl Study {
    pub fn new(
        directions: Vec<StudyDirection>,
        n_startup_trials: usize,
        seed: Option<u64>,
    ) -> Self {
        let rng = match seed {
            Some(s) => ChaCha8Rng::seed_from_u64(s),
            None => ChaCha8Rng::from_entropy(),
        };
        Self {
            directions,
            n_startup_trials,
            gamma: 0.25,
            n_ei_candidates: 24,
            trials: Vec::new(),
            rng,
        }
    }

    pub fn ask(&mut self) -> Trial<'_> {
        let number = self.trials.len();
        Trial {
            number,
            params: IndexMap::new(),
            study: self,
        }
    }

    pub fn tell(
        &mut self,
        number: usize,
        params: IndexMap<String, ParamValue>,
        values: Vec<f64>,
        user_attrs: IndexMap<String, serde_json::Value>,
    ) {
        self.trials.push(CompletedTrial {
            number,
            params,
            values,
            user_attrs,
        });
    }

    pub fn save_jsonl(&self, path: &Path) -> Result<()> {
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent)?;
        }
        let mut file = fs::File::create(path)
            .with_context(|| format!("failed creating study checkpoint {}", path.display()))?;
        for t in &self.trials {
            let line = serde_json::to_string(t)?;
            writeln!(file, "{line}")?;
        }
        Ok(())
    }

    pub fn load_jsonl(&mut self, path: &Path) -> Result<usize> {
        if !path.is_file() {
            return Ok(0);
        }
        let file = fs::File::open(path)?;
        let reader = BufReader::new(file);
        let mut loaded = Vec::new();
        for line in reader.lines() {
            let l = line?;
            if l.trim().is_empty() {
                continue;
            }
            let t: CompletedTrial = serde_json::from_str(&l)?;
            loaded.push(t);
        }
        let count = loaded.len();
        self.trials = loaded;
        Ok(count)
    }

    /// Returns indices of Pareto-optimal trials sorted by the first objective.
    pub fn pareto_front(&self) -> Vec<&CompletedTrial> {
        let n = self.trials.len();
        let mut front = Vec::new();
        for i in 0..n {
            let mut dominated = false;
            for j in 0..n {
                if i != j && dominates(&self.trials[j].values, &self.trials[i].values, &self.directions) {
                    dominated = true;
                    break;
                }
            }
            if !dominated {
                front.push(&self.trials[i]);
            }
        }
        if let Some(first_dir) = self.directions.first().copied() {
            front.sort_by(|a, b| {
                let va = a.values.first().copied().unwrap_or(0.0);
                let vb = b.values.first().copied().unwrap_or(0.0);
                match first_dir {
                    StudyDirection::Minimize => va.total_cmp(&vb),
                    StudyDirection::Maximize => vb.total_cmp(&va),
                }
            });
        }
        front
    }

    /// Splits completed trials into `(good_indices, bad_indices)` using non-dominated Pareto fronts.
    fn split_good_bad(&self) -> (Vec<usize>, Vec<usize>) {
        let n = self.trials.len();
        let n_good = ((self.gamma * (n as f64)).ceil() as usize)
            .max(1)
            .min(n.saturating_sub(1));

        let mut remaining: Vec<usize> = (0..n).collect();
        let mut ranked: Vec<usize> = Vec::with_capacity(n);

        while !remaining.is_empty() {
            let mut layer = Vec::new();
            for &i in &remaining {
                let is_dom = remaining.iter().any(|&j| {
                    i != j
                        && dominates(
                            &self.trials[j].values,
                            &self.trials[i].values,
                            &self.directions,
                        )
                });
                if !is_dom {
                    layer.push(i);
                }
            }
            if layer.is_empty() {
                ranked.extend_from_slice(&remaining);
                break;
            }
            // Sort within front by normalized sum of objectives
            layer.sort_by(|&a, &b| {
                let sa = normalized_score_sum(&self.trials[a].values, &self.directions);
                let sb = normalized_score_sum(&self.trials[b].values, &self.directions);
                sa.total_cmp(&sb)
            });
            remaining.retain(|idx| !layer.contains(idx));
            ranked.extend(layer);
        }

        let good = ranked[..n_good].to_vec();
        let bad = ranked[n_good..].to_vec();
        (good, bad)
    }

    fn sample_float(&mut self, name: &str, low: f64, high: f64, log: bool) -> f64 {
        let (t_lo, t_hi) = if log {
            (low.max(1e-12).ln(), high.max(1e-12).ln())
        } else {
            (low, high)
        };

        if self.trials.len() < self.n_startup_trials.max(2) {
            let u: f64 = self.rng.gen_range(t_lo..=t_hi);
            return if log { u.exp().clamp(low, high) } else { u };
        }

        let (good_idx, bad_idx) = self.split_good_bad();
        let extract = |indices: &[usize]| -> Vec<f64> {
            indices
                .iter()
                .filter_map(|&idx| match self.trials[idx].params.get(name) {
                    Some(ParamValue::Float(v)) => {
                        Some(if log { v.max(1e-12).ln() } else { *v })
                    }
                    _ => None,
                })
                .collect()
        };

        let good_vals = extract(&good_idx);
        let bad_vals = extract(&bad_idx);
        if good_vals.is_empty() || bad_vals.is_empty() {
            let u: f64 = self.rng.gen_range(t_lo..=t_hi);
            return if log { u.exp().clamp(low, high) } else { u };
        }

        let span = (t_hi - t_lo).max(1e-9);
        let sigma_g = (span / ((good_vals.len() as f64).sqrt() + 1.0)).max(span * 0.05);
        let sigma_b = (span / ((bad_vals.len() as f64).sqrt() + 1.0)).max(span * 0.05);

        let mut best_x = self.rng.gen_range(t_lo..=t_hi);
        let mut best_ratio = f64::NEG_INFINITY;

        for _ in 0..self.n_ei_candidates {
            let center = good_vals[self.rng.gen_range(0..good_vals.len())];
            let cand = if let Ok(norm) = Normal::new(center, sigma_g) {
                norm.sample(&mut self.rng).clamp(t_lo, t_hi)
            } else {
                self.rng.gen_range(t_lo..=t_hi)
            };
            let l_density = kde_log_pdf(cand, &good_vals, sigma_g, t_lo, t_hi);
            let g_density = kde_log_pdf(cand, &bad_vals, sigma_b, t_lo, t_hi);
            let log_ratio = l_density - g_density;
            if log_ratio > best_ratio {
                best_ratio = log_ratio;
                best_x = cand;
            }
        }

        if log {
            best_x.exp().clamp(low, high)
        } else {
            best_x.clamp(low, high)
        }
    }

    fn sample_int(&mut self, name: &str, low: i64, high: i64) -> i64 {
        if self.trials.len() < self.n_startup_trials.max(2) {
            return self.rng.gen_range(low..=high);
        }
        let sampled = self.sample_float_for_int(name, low, high);
        sampled.round().clamp(low as f64, high as f64) as i64
    }

    fn sample_float_for_int(&mut self, name: &str, low: i64, high: i64) -> f64 {
        let t_lo = (low as f64) - 0.49;
        let t_hi = (high as f64) + 0.49;
        let (good_idx, bad_idx) = self.split_good_bad();
        let extract = |indices: &[usize]| -> Vec<f64> {
            indices
                .iter()
                .filter_map(|&idx| match self.trials[idx].params.get(name) {
                    Some(ParamValue::Int(v)) => Some(*v as f64),
                    _ => None,
                })
                .collect()
        };
        let good_vals = extract(&good_idx);
        let bad_vals = extract(&bad_idx);
        if good_vals.is_empty() || bad_vals.is_empty() {
            return self.rng.gen_range((low as f64)..=(high as f64));
        }

        let span = (t_hi - t_lo).max(1.0);
        let sigma_g = (span / ((good_vals.len() as f64).sqrt() + 1.0)).max(0.5);
        let sigma_b = (span / ((bad_vals.len() as f64).sqrt() + 1.0)).max(0.5);

        let mut best_x = self.rng.gen_range(t_lo..=t_hi);
        let mut best_ratio = f64::NEG_INFINITY;
        for _ in 0..self.n_ei_candidates {
            let center = good_vals[self.rng.gen_range(0..good_vals.len())];
            let cand = Normal::new(center, sigma_g)
                .map(|n| n.sample(&mut self.rng).clamp(t_lo, t_hi))
                .unwrap_or_else(|_| self.rng.gen_range(t_lo..=t_hi));
            let log_ratio = kde_log_pdf(cand, &good_vals, sigma_g, t_lo, t_hi)
                - kde_log_pdf(cand, &bad_vals, sigma_b, t_lo, t_hi);
            if log_ratio > best_ratio {
                best_ratio = log_ratio;
                best_x = cand;
            }
        }
        best_x
    }

    fn sample_categorical(&mut self, name: &str, choices: &[&str]) -> String {
        if choices.is_empty() {
            return String::new();
        }
        if self.trials.len() < self.n_startup_trials.max(2) {
            let idx = self.rng.gen_range(0..choices.len());
            return choices[idx].to_string();
        }

        let (good_idx, bad_idx) = self.split_good_bad();
        let k = choices.len() as f64;
        let mut weights = Vec::with_capacity(choices.len());

        for &choice in choices {
            let g_cnt = good_idx
                .iter()
                .filter(|&&i| {
                    matches!(self.trials[i].params.get(name), Some(ParamValue::Categorical(s)) if s == choice)
                })
                .count() as f64;
            let b_cnt = bad_idx
                .iter()
                .filter(|&&i| {
                    matches!(self.trials[i].params.get(name), Some(ParamValue::Categorical(s)) if s == choice)
                })
                .count() as f64;

            let p_l = (g_cnt + 1.0) / ((good_idx.len() as f64) + k);
            let p_g = (b_cnt + 1.0) / ((bad_idx.len() as f64) + k);
            weights.push((p_l / p_g).max(1e-6));
        }

        let total: f64 = weights.iter().sum();
        let mut draw = self.rng.gen_range(0.0..total);
        for (i, &w) in weights.iter().enumerate() {
            draw -= w;
            if draw <= 0.0 {
                return choices[i].to_string();
            }
        }
        choices[choices.len() - 1].to_string()
    }
}

pub fn dominates(a: &[f64], b: &[f64], directions: &[StudyDirection]) -> bool {
    if a.len() != b.len() || a.len() != directions.len() || a.is_empty() {
        return false;
    }
    let mut strictly_better = false;
    for ((&va, &vb), &dir) in a.iter().zip(b.iter()).zip(directions.iter()) {
        match dir {
            StudyDirection::Minimize => {
                if va > vb {
                    return false;
                }
                if va < vb {
                    strictly_better = true;
                }
            }
            StudyDirection::Maximize => {
                if va < vb {
                    return false;
                }
                if va > vb {
                    strictly_better = true;
                }
            }
        }
    }
    strictly_better
}

fn normalized_score_sum(vals: &[f64], directions: &[StudyDirection]) -> f64 {
    vals.iter()
        .zip(directions.iter())
        .map(|(&v, &d)| match d {
            StudyDirection::Minimize => v,
            StudyDirection::Maximize => -v,
        })
        .sum()
}

fn kde_log_pdf(x: f64, samples: &[f64], sigma: f64, lo: f64, hi: f64) -> f64 {
    // Mixture of uniform prior (weight 1) + Gaussian kernels around each sample
    let uniform_prob = 1.0 / (hi - lo).max(1e-9);
    let inv_s = 1.0 / sigma.max(1e-9);
    let norm_const = 0.398_942_280_401_432_7 * inv_s;
    let mut sum_prob = uniform_prob;
    for &mu in samples {
        let z = (x - mu) * inv_s;
        sum_prob += norm_const * (-0.5 * z * z).exp();
    }
    (sum_prob / ((samples.len() + 1) as f64)).max(1e-300).ln()
}
