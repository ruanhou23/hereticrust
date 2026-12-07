use anyhow::{bail, Result};
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use rand_distr::{Distribution, StandardNormal, Uniform};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

/// Dense 2D row-major matrix in `f64` for numerically accurate SVD, projections, and L-BFGS.
#[derive(Debug, Clone, PartialEq)]
pub struct Mat2D {
    pub rows: usize,
    pub cols: usize,
    pub data: Vec<f64>,
}

impl Mat2D {
    pub fn zeros(rows: usize, cols: usize) -> Self {
        Self {
            rows,
            cols,
            data: vec![0.0; rows * cols],
        }
    }

    pub fn from_vec(rows: usize, cols: usize, data: Vec<f64>) -> Result<Self> {
        if data.len() != rows * cols {
            bail!(
                "Mat2D shape mismatch: expected {}x{} = {}, got {}",
                rows,
                cols,
                rows * cols,
                data.len()
            );
        }
        Ok(Self { rows, cols, data })
    }

    pub fn from_f32_slice(rows: usize, cols: usize, slice: &[f32]) -> Result<Self> {
        if slice.len() != rows * cols {
            bail!(
                "Mat2D f32 shape mismatch: expected {}x{}, got {}",
                rows,
                cols,
                slice.len()
            );
        }
        Ok(Self {
            rows,
            cols,
            data: slice.iter().map(|&v| f64::from(v)).collect(),
        })
    }

    pub fn to_f32_vec(&self) -> Vec<f32> {
        self.data.iter().map(|&v| v as f32).collect()
    }

    #[inline]
    pub fn row(&self, r: usize) -> &[f64] {
        let start = r * self.cols;
        &self.data[start..start + self.cols]
    }

    #[inline]
    pub fn row_mut(&mut self, r: usize) -> &mut [f64] {
        let start = r * self.cols;
        &mut self.data[start..start + self.cols]
    }

    #[inline]
    pub fn get(&self, r: usize, c: usize) -> f64 {
        self.data[r * self.cols + c]
    }

    #[inline]
    pub fn set(&mut self, r: usize, c: usize, val: f64) {
        self.data[r * self.cols + c] = val;
    }

    pub fn transpose(&self) -> Self {
        let mut out = Self::zeros(self.cols, self.rows);
        for r in 0..self.rows {
            let row_slice = self.row(r);
            for (c, &v) in row_slice.iter().enumerate() {
                out.data[c * self.rows + r] = v;
            }
        }
        out
    }

    /// Matrix multiplication `self (M x K) @ rhs (K x N) -> (M x N)`.
    pub fn matmul(&self, rhs: &Self) -> Result<Self> {
        if self.cols != rhs.rows {
            bail!(
                "matmul dimension mismatch: ({}x{}) @ ({}x{})",
                self.rows,
                self.cols,
                rhs.rows,
                rhs.cols
            );
        }
        let m = self.rows;
        let k = self.cols;
        let n = rhs.cols;
        let mut out = vec![0.0; m * n];

        out.par_chunks_mut(n).enumerate().for_each(|(i, out_row)| {
            let a_row = &self.data[i * k..(i + 1) * k];
            for (p, &a_ip) in a_row.iter().enumerate() {
                if a_ip == 0.0 {
                    continue;
                }
                let b_row = &rhs.data[p * n..(p + 1) * n];
                for (o, &b_pj) in out_row.iter_mut().zip(b_row.iter()) {
                    *o += a_ip * b_pj;
                }
            }
        });

        Ok(Self {
            rows: m,
            cols: n,
            data: out,
        })
    }

    /// Matrix multiplication `self (M x K) @ rhs^T (N x K)^T -> (M x N)`.
    pub fn matmul_t(&self, rhs: &Self) -> Result<Self> {
        if self.cols != rhs.cols {
            bail!(
                "matmul_t dimension mismatch: ({}x{}) @ ({}x{})^T",
                self.rows,
                self.cols,
                rhs.rows,
                rhs.cols
            );
        }
        let m = self.rows;
        let k = self.cols;
        let n = rhs.rows;
        let mut out = vec![0.0; m * n];

        out.par_chunks_mut(n).enumerate().for_each(|(i, out_row)| {
            let a_row = &self.data[i * k..(i + 1) * k];
            for (j, slot) in out_row.iter_mut().enumerate() {
                let b_row = &rhs.data[j * k..(j + 1) * k];
                *slot = dot_slice(a_row, b_row);
            }
        });

        Ok(Self {
            rows: m,
            cols: n,
            data: out,
        })
    }

    pub fn row_norms(&self) -> Vec<f64> {
        self.data
            .par_chunks(self.cols)
            .map(l2_norm_slice)
            .collect()
    }

    pub fn normalize_rows(&self) -> Self {
        let mut out = self.clone();
        out.data
            .par_chunks_mut(self.cols)
            .for_each(normalize_l2_in_place);
        out
    }

    pub fn add(&self, rhs: &Self) -> Result<Self> {
        if self.rows != rhs.rows || self.cols != rhs.cols {
            bail!("Mat2D::add shape mismatch");
        }
        let data = self
            .data
            .iter()
            .zip(rhs.data.iter())
            .map(|(a, b)| a + b)
            .collect();
        Ok(Self {
            rows: self.rows,
            cols: self.cols,
            data,
        })
    }

    pub fn sub(&self, rhs: &Self) -> Result<Self> {
        if self.rows != rhs.rows || self.cols != rhs.cols {
            bail!("Mat2D::sub shape mismatch");
        }
        let data = self
            .data
            .iter()
            .zip(rhs.data.iter())
            .map(|(a, b)| a - b)
            .collect();
        Ok(Self {
            rows: self.rows,
            cols: self.cols,
            data,
        })
    }
}

#[inline]
pub fn dot_slice(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b.iter()).map(|(x, y)| x * y).sum()
}

#[inline]
pub fn l2_norm_slice(v: &[f64]) -> f64 {
    dot_slice(v, v).sqrt()
}

#[inline]
pub fn normalize_l2_in_place(v: &mut [f64]) {
    let norm = l2_norm_slice(v).max(1e-12);
    for x in v.iter_mut() {
        *x /= norm;
    }
}

/// Averages flattened multi-stream hidden states `(prompt, pos, streams * hidden_size)`
/// down to `(prompt, pos, hidden_size)`, leaving already-merged `(prompt, pos, hidden_size)`
/// tensors untouched. Matches `_collapse_flattened_residual_streams` in `model.py` and `test_residual_streams.py`.
pub fn collapse_flattened_residual_streams(
    hidden_states: &[Vec<Vec<Vec<f32>>>],
    hidden_size: Option<usize>,
    hc_count: usize,
) -> Vec<Vec<Vec<Vec<f32>>>> {
    let Some(h_size) = hidden_size else {
        return hidden_states.to_vec();
    };
    if hc_count <= 1 || h_size == 0 {
        return hidden_states.to_vec();
    }
    let flattened_width = h_size * hc_count;

    hidden_states
        .iter()
        .map(|layer_tensor| {
            let last_dim = layer_tensor
                .first()
                .and_then(|p| p.first())
                .map_or(0, Vec::len);
            if last_dim != flattened_width {
                return layer_tensor.clone();
            }
            layer_tensor
                .iter()
                .map(|prompt_seq| {
                    prompt_seq
                        .iter()
                        .map(|token_vec| {
                            let mut avg = vec![0.0_f32; h_size];
                            for s in 0..hc_count {
                                let offset = s * h_size;
                                for d in 0..h_size {
                                    avg[d] += token_vec[offset + d];
                                }
                            }
                            let inv = 1.0_f32 / (hc_count as f32);
                            for val in &mut avg {
                                *val *= inv;
                            }
                            avg
                        })
                        .collect()
                })
                .collect()
        })
        .collect()
}

/// Symmetric winsorization clamping `|v_i|` to the `quantile` of absolute component magnitudes.
pub fn winsorize_in_place(v: &mut [f64], quantile: f64) {
    if quantile >= 1.0 || v.is_empty() {
        return;
    }
    let q = quantile.clamp(0.0, 1.0);
    let mut mags: Vec<f64> = v.iter().map(|x| x.abs()).collect();
    mags.sort_by(|a, b| a.total_cmp(b));
    let pos = q * ((mags.len() - 1) as f64);
    let lo = pos.floor() as usize;
    let hi = pos.ceil() as usize;
    let frac = pos - (lo as f64);
    let threshold = mags[lo] * (1.0 - frac) + mags[hi] * frac;
    for x in v.iter_mut() {
        *x = x.clamp(-threshold, threshold);
    }
}

/// Modified Gram-Schmidt orthonormalization on columns of `mat` (`m x k`).
fn orthonormalize_columns(mat: &Mat2D) -> Mat2D {
    let m = mat.rows;
    let k = mat.cols;
    // Work in column-major (`k` columns of length `m`).
    let mut cols: Vec<Vec<f64>> = (0..k)
        .map(|c| (0..m).map(|r| mat.get(r, c)).collect())
        .collect();

    for i in 0..k {
        for j in 0..i {
            let proj = dot_slice(&cols[i], &cols[j]);
            for r in 0..m {
                cols[i][r] -= proj * cols[j][r];
            }
        }
        let norm = l2_norm_slice(&cols[i]);
        if norm > 1e-12 {
            for val in cols[i].iter_mut().take(m) {
                *val /= norm;
            }
        } else {
            cols[i].fill(0.0);
            if i < m {
                cols[i][i] = 1.0;
                for j in 0..i {
                    let proj = dot_slice(&cols[i], &cols[j]);
                    for r in 0..m {
                        cols[i][r] -= proj * cols[j][r];
                    }
                }
                normalize_l2_in_place(&mut cols[i]);
            }
        }
    }

    let mut q = Mat2D::zeros(m, k);
    for (c, col) in cols.iter().enumerate() {
        for (r, &val) in col.iter().enumerate() {
            q.set(r, c, val);
        }
    }
    q
}

/// Exact SVD of a tall/skinny matrix `a_tall` (`n x q`, with `q` small, e.g. `q <= 120`)
/// via One-Sided Jacobi Orthogonalization: computes `a_tall = V * diag(S) * U_small^T`.
fn jacobi_svd_tall(a_tall: &Mat2D, max_sweeps: usize) -> (Mat2D, Vec<f64>, Mat2D) {
    let n = a_tall.rows;
    let q = a_tall.cols;
    let mut w_cols: Vec<Vec<f64>> = (0..q)
        .map(|c| (0..n).map(|r| a_tall.get(r, c)).collect())
        .collect();
    let mut v_small: Vec<Vec<f64>> = (0..q)
        .map(|c| {
            let mut col = vec![0.0; q];
            col[c] = 1.0;
            col
        })
        .collect();

    for _ in 0..max_sweeps {
        let mut converged = true;
        for i in 0..q {
            for j in (i + 1)..q {
                let alpha = dot_slice(&w_cols[i], &w_cols[i]);
                let beta = dot_slice(&w_cols[j], &w_cols[j]);
                let gamma = dot_slice(&w_cols[i], &w_cols[j]);

                if gamma.abs() <= 1e-12 * (alpha * beta).sqrt().max(1e-30) {
                    continue;
                }
                converged = false;

                let zeta = (beta - alpha) / (2.0 * gamma);
                let t = if zeta >= 0.0 {
                    1.0 / (zeta + (1.0 + zeta * zeta).sqrt())
                } else {
                    -1.0 / (-zeta + (1.0 + zeta * zeta).sqrt())
                };
                let c = 1.0 / (1.0 + t * t).sqrt();
                let s = c * t;

                for r in 0..n {
                    let wi = w_cols[i][r];
                    let wj = w_cols[j][r];
                    w_cols[i][r] = c * wi - s * wj;
                    w_cols[j][r] = s * wi + c * wj;
                }
                for r in 0..q {
                    let vi = v_small[i][r];
                    let vj = v_small[j][r];
                    v_small[i][r] = c * vi - s * vj;
                    v_small[j][r] = s * vi + c * vj;
                }
            }
        }
        if converged {
            break;
        }
    }

    let mut order: Vec<(usize, f64)> = (0..q)
        .map(|c| (c, l2_norm_slice(&w_cols[c])))
        .collect();
    order.sort_by(|a, b| b.1.total_cmp(&a.1));

    let mut u_out = Mat2D::zeros(n, q);
    let mut s_out = Vec::with_capacity(q);
    let mut v_out = Mat2D::zeros(q, q);

    for (new_c, &(old_c, sigma)) in order.iter().enumerate() {
        s_out.push(sigma);
        if sigma > 1e-15 {
            for (r, &w_val) in w_cols[old_c].iter().enumerate().take(n) {
                u_out.set(r, new_c, w_val / sigma);
            }
        }
        for (r, &v_val) in v_small[old_c].iter().enumerate().take(q) {
            v_out.set(r, new_c, v_val);
        }
    }

    (u_out, s_out, v_out)
}

/// Deterministic Randomized Low-Rank SVD (`Halko-Martinsson-Tropp`, matching `torch.svd_lowrank`):
/// Approximates `mat (m x n) \approx U (m x rank) * diag(S (rank)) * Vh (rank x n)`.
pub fn svd_lowrank(
    mat: &Mat2D,
    rank: usize,
    oversample_q: usize,
    niter: usize,
    seed: u64,
) -> Result<(Mat2D, Vec<f64>, Mat2D)> {
    let m = mat.rows;
    let n = mat.cols;
    let r = rank.min(m).min(n);
    if r == 0 {
        bail!("svd_lowrank requires rank >= 1");
    }
    let q = oversample_q.max(r).min(m).min(n);

    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let mut omega_data = Vec::with_capacity(n * q);
    for _ in 0..(n * q) {
        omega_data.push(StandardNormal.sample(&mut rng));
    }
    let omega = Mat2D::from_vec(n, q, omega_data)?;

    let mut q_basis = orthonormalize_columns(&mat.matmul(&omega)?);
    let mat_t = mat.transpose();
    for _ in 0..niter {
        let z = orthonormalize_columns(&mat_t.matmul(&q_basis)?);
        q_basis = orthonormalize_columns(&mat.matmul(&z)?);
    }

    // B_small = Q^T * mat -> (q x n), so B_small^T = mat^T * Q -> (n x q).
    let b_t = mat_t.matmul(&q_basis)?;
    // b_t = V_n (n x q) * diag(S) * U_q^T (q x q) => B_small = U_q * diag(S) * V_n^T
    let (v_n, s_all, u_q) = jacobi_svd_tall(&b_t, 40);
    let u_full = q_basis.matmul(&u_q)?;

    let mut u_trunc = Mat2D::zeros(m, r);
    let mut vh_trunc = Mat2D::zeros(r, n);
    let s_trunc = s_all[..r].to_vec();

    for row in 0..m {
        for col in 0..r {
            u_trunc.set(row, col, u_full.get(row, col));
        }
    }
    for col in 0..r {
        for row_n in 0..n {
            vh_trunc.set(col, row_n, v_n.get(row_n, col));
        }
    }

    Ok((u_trunc, s_trunc, vh_trunc))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum RowNormalization {
    None,
    Pre,
    #[default]
    Full,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct WeightDistribution {
    pub max_weight: f64,
    pub max_weight_position: f64,
    pub min_weight: f64,
    pub min_weight_distance: f64,
}

impl WeightDistribution {
    pub fn weight_at_layer(&self, layer_index: usize) -> f64 {
        let distance = ((layer_index as f64) - self.max_weight_position).abs();
        if distance > self.min_weight_distance {
            return 0.0;
        }
        if self.min_weight_distance <= 1e-12 {
            return self.max_weight;
        }
        self.max_weight
            + (distance / self.min_weight_distance) * (self.min_weight - self.max_weight)
    }
}

/// Computes per-layer normalized refusal/steering directions from `good_means` and `bad_means`
/// (`(n_layers + 1) x hidden_size`), optionally orthogonalized against `good_means`.
pub fn compute_abliteration_directions(
    good_means: &Mat2D,
    bad_means: &Mat2D,
    orthogonalize: bool,
) -> Result<Mat2D> {
    let diff = bad_means.sub(good_means)?;
    let mut dirs = diff.normalize_rows();

    if orthogonalize {
        let good_dirs = good_means.normalize_rows();
        for l in 0..dirs.rows {
            let g_row = good_dirs.row(l);
            let d_row = dirs.row_mut(l);
            let proj = dot_slice(d_row, g_row);
            for (d_val, &g_val) in d_row.iter_mut().zip(g_row.iter()) {
                *d_val -= proj * g_val;
            }
            normalize_l2_in_place(d_row);
        }
    }

    Ok(dirs)
}

/// Linearly interpolates global direction from `residual_directions` shifted by `+1` for embeddings.
pub fn interpolate_global_direction(directions: &Mat2D, direction_index: f64) -> Vec<f64> {
    let shifted = (direction_index + 1.0).clamp(0.0, (directions.rows.saturating_sub(1)) as f64);
    let lo = shifted.floor() as usize;
    let hi = (lo + 1).min(directions.rows.saturating_sub(1));
    let frac = shifted - (lo as f64);

    let r0 = directions.row(lo);
    let r1 = directions.row(hi);
    let mut out: Vec<f64> = r0
        .iter()
        .zip(r1.iter())
        .map(|(&a, &b)| a + frac * (b - a))
        .collect();
    normalize_l2_in_place(&mut out);
    out
}

/// Computes LoRA factors `(lora_a: r x d_in, lora_b: d_out x r)` for Abliteration / MPOA.
pub fn compute_abliteration_lora(
    w_base: &Mat2D,
    v_dir: &[f64],
    weight: f64,
    row_norm_mode: RowNormalization,
    full_rank: usize,
    seed: u64,
) -> Result<(Mat2D, Mat2D)> {
    let d_out = w_base.rows;
    let d_in = w_base.cols;
    if v_dir.len() != d_out {
        bail!(
            "Abliteration direction length {} != weight out_features {}",
            v_dir.len(),
            d_out
        );
    }

    let row_norms = if row_norm_mode != RowNormalization::None {
        w_base.row_norms()
    } else {
        Vec::new()
    };

    let w_work = if row_norm_mode != RowNormalization::None {
        w_base.normalize_rows()
    } else {
        w_base.clone()
    };

    // lora_a_1 = v^T @ W_work -> (1 x d_in)
    let mut lora_a_vec = vec![0.0; d_in];
    for (r, &v_r) in v_dir.iter().enumerate() {
        if v_r == 0.0 {
            continue;
        }
        let w_row = w_work.row(r);
        for (c, &w_rc) in w_row.iter().enumerate() {
            lora_a_vec[c] += v_r * w_rc;
        }
    }

    // lora_b_1 = -weight * v -> (d_out x 1)
    let mut lora_b_vec: Vec<f64> = v_dir.iter().map(|&v_r| -weight * v_r).collect();

    match row_norm_mode {
        RowNormalization::None => Ok((
            Mat2D::from_vec(1, d_in, lora_a_vec)?,
            Mat2D::from_vec(d_out, 1, lora_b_vec)?,
        )),
        RowNormalization::Pre => {
            for (b_r, &rn) in lora_b_vec.iter_mut().zip(row_norms.iter()) {
                *b_r *= rn;
            }
            Ok((
                Mat2D::from_vec(1, d_in, lora_a_vec)?,
                Mat2D::from_vec(d_out, 1, lora_b_vec)?,
            ))
        }
        RowNormalization::Full => {
            let mut delta_w = Mat2D::zeros(d_out, d_in);
            delta_w
                .data
                .par_chunks_mut(d_in)
                .enumerate()
                .for_each(|(r, d_row)| {
                    let b_r = lora_b_vec[r];
                    let w_norm_row = w_work.row(r);
                    for (c, slot) in d_row.iter_mut().enumerate() {
                        *slot = w_norm_row[c] + b_r * lora_a_vec[c];
                    }
                    normalize_l2_in_place(d_row);
                    let rn = row_norms[r];
                    let orig_row = w_base.row(r);
                    for (c, slot) in d_row.iter_mut().enumerate() {
                        *slot = (*slot * rn) - orig_row[c];
                    }
                });

            let r = full_rank.max(1).min(d_out).min(d_in);
            let (u, s, vh) = svd_lowrank(&delta_w, r, 2 * r + 4, 6, seed)?;
            let mut lora_b = Mat2D::zeros(d_out, r);
            let mut lora_a = Mat2D::zeros(r, d_in);
            for (k, &sigma_k) in s.iter().enumerate().take(r) {
                let sqrt_s = sigma_k.max(0.0).sqrt();
                for row in 0..d_out {
                    lora_b.set(row, k, u.get(row, k) * sqrt_s);
                }
                for col in 0..d_in {
                    lora_a.set(k, col, sqrt_s * vh.get(k, col));
                }
            }
            Ok((lora_a, lora_b))
        }
    }
}

// ============================================================================
// Arbitrary-Rank Ablation (ARA) Math, Analytical Gradients & L-BFGS Optimizer
// ============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct AraHyperParams {
    pub start_layer_index: usize,
    pub end_layer_index: usize,
    pub preserve_good_behavior_weight: f64,
    pub steer_bad_behavior_weight: f64,
    pub overcorrect_relative_weight: f64,
    pub neighbor_count: usize,
}

/// Reference dense forward output `(input @ W_eff^T) + bias` for ARA equivalence testing.
pub fn ara_dense_output(
    input: &Mat2D,
    w_base: &Mat2D,
    bias: Option<&[f64]>,
    lora_a: &Mat2D,
    lora_b: &Mat2D,
    w_row_norms: &[f64],
    preserve_row_magnitudes: bool,
) -> Result<Mat2D> {
    let ba = lora_b.matmul(lora_a)?;
    let mut w_eff = w_base.add(&ba)?;
    if preserve_row_magnitudes {
        w_eff = w_eff.normalize_rows();
        for (r, &scale) in w_row_norms.iter().enumerate().take(w_eff.rows) {
            for val in w_eff.row_mut(r) {
                *val *= scale;
            }
        }
    }
    let mut out = input.matmul_t(&w_eff)?;
    if let Some(b) = bias {
        for r in 0..out.rows {
            for (val, &bv) in out.row_mut(r).iter_mut().zip(b.iter()) {
                *val += bv;
            }
        }
    }
    Ok(out)
}

/// Low-rank ARA forward reformulation matching `_lowrank_output` in `test_ara_lowrank_equivalence.py`.
#[expect(
    clippy::too_many_arguments,
    reason = "mirrors the exact 8-parameter low-rank equivalence formula from upstream ARA tests"
)]
pub fn ara_lowrank_output(
    input: &Mat2D,
    base_product: &Mat2D,
    w_base: &Mat2D,
    bias: Option<&[f64]>,
    lora_a: &Mat2D,
    lora_b: &Mat2D,
    w_row_norms: &[f64],
    preserve_row_magnitudes: bool,
) -> Result<Mat2D> {
    let inp_at = input.matmul_t(lora_a)?;
    let delta = inp_at.matmul_t(lora_b)?;
    let mut out = base_product.add(&delta)?;

    if preserve_row_magnitudes {
        let ba = lora_b.matmul(lora_a)?;
        let w_eff = w_base.add(&ba)?;
        let eff_norms = w_eff.row_norms();
        for r in 0..out.rows {
            let row_slice = out.row_mut(r);
            for c in 0..row_slice.len() {
                row_slice[c] *= w_row_norms[c] / eff_norms[c].max(1e-12);
            }
        }
    }

    if let Some(b) = bias {
        for r in 0..out.rows {
            for (val, &bv) in out.row_mut(r).iter_mut().zip(b.iter()) {
                *val += bv;
            }
        }
    }
    Ok(out)
}

/// Computes `mean(mean_knn_distances(a, b, k))` and analytical gradient `d(mean)/d(a)`.
pub fn mean_knn_distance_and_grad(a: &Mat2D, b: &Mat2D, k: usize) -> (f64, Mat2D) {
    let n = a.rows;
    let m = b.rows;
    let d = a.cols;
    let k_eff = k.max(1).min(m);
    let inv_nk = 1.0 / ((n * k_eff) as f64);

    let rows_res: Vec<(f64, Vec<f64>)> = (0..n)
        .into_par_iter()
        .map(|i| {
            let a_i = a.row(i);
            let mut dists: Vec<(usize, f64)> = (0..m)
                .map(|j| {
                    let b_j = b.row(j);
                    let sq: f64 = a_i
                        .iter()
                        .zip(b_j.iter())
                        .map(|(&x, &y)| {
                            let diff = x - y;
                            diff * diff
                        })
                        .sum();
                    (j, sq.sqrt())
                })
                .collect();

            dists.select_nth_unstable_by(k_eff - 1, |x, y| x.1.total_cmp(&y.1));
            let mut row_sum = 0.0;
            let mut grad_row = vec![0.0; d];
            for &(j, dist) in &dists[..k_eff] {
                row_sum += dist;
                if dist > 1e-12 {
                    let coeff = inv_nk / dist;
                    let b_j = b.row(j);
                    for col in 0..d {
                        grad_row[col] += coeff * (a_i[col] - b_j[col]);
                    }
                }
            }
            (row_sum * inv_nk, grad_row)
        })
        .collect();

    let mut total_loss = 0.0;
    let mut grad_data = Vec::with_capacity(n * d);
    for (l, g_row) in rows_res {
        total_loss += l;
        grad_data.extend_from_slice(&g_row);
    }

    (
        total_loss,
        Mat2D {
            rows: n,
            cols: d,
            data: grad_data,
        },
    )
}

/// Deterministic Kaiming Uniform initialization (`a = sqrt(5)` => `bound = 1 / sqrt(fan_in)`).
pub fn kaiming_uniform_matrix(rows: usize, fan_in: usize, rng: &mut ChaCha8Rng) -> Mat2D {
    let bound = 1.0 / (fan_in.max(1) as f64).sqrt();
    let dist = Uniform::new_inclusive(-bound, bound);
    let data = (0..(rows * fan_in)).map(|_| dist.sample(rng)).collect();
    Mat2D {
        rows,
        cols: fan_in,
        data,
    }
}

pub struct AraLbfgsConfig {
    pub lora_rank: usize,
    pub preserve_row_magnitudes: bool,
    pub n_optimization_steps: usize,
    pub learning_rate: f64,
    pub max_iter: usize,
    pub history_size: usize,
}

/// Optimizes LoRA adapters `(A: r x d_in, B: d_out x r)` for a single linear module under ARA's
/// k-NN steering objective using analytical gradients and two-loop L-BFGS with Armijo line search.
#[expect(
    clippy::too_many_arguments,
    reason = "module base weight/bias, good/bad I/O pairs, hyperparameters, L-BFGS config, and seeded RNG"
)]
pub fn optimize_ara_module_lbfgs(
    w_base: &Mat2D,
    bias: Option<&[f64]>,
    good_input: &Mat2D,
    good_output: &Mat2D,
    bad_input: &Mat2D,
    bad_output: &Mat2D,
    params: &AraHyperParams,
    cfg: &AraLbfgsConfig,
    rng: &mut ChaCha8Rng,
) -> Result<(Mat2D, Mat2D, f64)> {
    let d_out = w_base.rows;
    let d_in = w_base.cols;
    let r = cfg.lora_rank.max(1).min(d_out).min(d_in);

    let w_row_norms = w_base.row_norms();
    let good_product = good_input.matmul_t(w_base)?;
    let bad_product = bad_input.matmul_t(w_base)?;

    let init_a = kaiming_uniform_matrix(r, d_in, rng);
    let len_a = r * d_in;
    let len_b = d_out * r;
    let mut theta = vec![0.0; len_a + len_b];
    theta[..len_a].copy_from_slice(&init_a.data);

    let eval_loss_and_grad = |x: &[f64]| -> Result<(f64, Vec<f64>)> {
        let a_mat = Mat2D::from_vec(r, d_in, x[..len_a].to_vec())?;
        let b_mat = Mat2D::from_vec(d_out, r, x[len_a..].to_vec())?;

        // Forward pass
        let g_at = good_input.matmul_t(&a_mat)?; // (Ng x r)
        let b_at = bad_input.matmul_t(&a_mat)?; // (Nb x r)
        let pre_good = good_product.add(&g_at.matmul_t(&b_mat)?)?; // (Ng x d_out)
        let pre_bad = bad_product.add(&b_at.matmul_t(&b_mat)?)?; // (Nb x d_out)

        let mut new_good = pre_good.clone();
        let mut new_bad = pre_bad.clone();

        let mut w_eff_opt: Option<(Mat2D, Vec<f64>, Vec<f64>)> = None;
        if cfg.preserve_row_magnitudes {
            let ba = b_mat.matmul(&a_mat)?;
            let w_eff = w_base.add(&ba)?;
            let eff_norms = w_eff.row_norms();
            let scales: Vec<f64> = w_row_norms
                .iter()
                .zip(eff_norms.iter())
                .map(|(&wn, &en)| wn / en.max(1e-12))
                .collect();

            for row in 0..new_good.rows {
                for (c, val) in new_good.row_mut(row).iter_mut().enumerate() {
                    *val *= scales[c];
                }
            }
            for row in 0..new_bad.rows {
                for (c, val) in new_bad.row_mut(row).iter_mut().enumerate() {
                    *val *= scales[c];
                }
            }
            w_eff_opt = Some((w_eff, eff_norms, scales));
        }

        if let Some(bv) = bias {
            for row in 0..new_good.rows {
                for (val, &bi) in new_good.row_mut(row).iter_mut().zip(bv.iter()) {
                    *val += bi;
                }
            }
            for row in 0..new_bad.rows {
                for (val, &bi) in new_bad.row_mut(row).iter_mut().zip(bv.iter()) {
                    *val += bi;
                }
            }
        }

        // Loss & dL/d(new_good), dL/d(new_bad)
        let ng_elem = (new_good.rows * new_good.cols).max(1) as f64;
        let mse_coeff = params.preserve_good_behavior_weight * (2.0 / ng_elem);
        let mut mse_sum = 0.0;
        let mut d_new_good = Mat2D::zeros(new_good.rows, new_good.cols);
        for idx in 0..new_good.data.len() {
            let diff = new_good.data[idx] - good_output.data[idx];
            mse_sum += diff * diff;
            d_new_good.data[idx] = mse_coeff * diff;
        }
        let preserve_loss = mse_sum / ng_elem;

        let (knn_good, g_knn_good) =
            mean_knn_distance_and_grad(&new_bad, good_output, params.neighbor_count);
        let (knn_bad, g_knn_bad) =
            mean_knn_distance_and_grad(&new_bad, bad_output, params.neighbor_count);

        let steer_loss = knn_good - params.overcorrect_relative_weight * knn_bad;
        let total_loss = params.preserve_good_behavior_weight * preserve_loss
            + params.steer_bad_behavior_weight * steer_loss;

        let mut d_new_bad = Mat2D::zeros(new_bad.rows, new_bad.cols);
        for idx in 0..d_new_bad.data.len() {
            d_new_bad.data[idx] = params.steer_bad_behavior_weight
                * (g_knn_good.data[idx]
                    - params.overcorrect_relative_weight * g_knn_bad.data[idx]);
        }

        // Backprop through optional row-magnitude rescaling
        let (d_pre_good, d_pre_bad, extra_dw_eff) =
            if let Some((w_eff, eff_norms, scales)) = w_eff_opt {
                let mut dpg = d_new_good.clone();
                let mut dpb = d_new_bad.clone();
                let mut d_scale = vec![0.0; d_out];

                for row in 0..dpg.rows {
                    for c in 0..d_out {
                        d_scale[c] += d_new_good.get(row, c) * pre_good.get(row, c);
                        dpg.set(row, c, d_new_good.get(row, c) * scales[c]);
                    }
                }
                for row in 0..dpb.rows {
                    for c in 0..d_out {
                        d_scale[c] += d_new_bad.get(row, c) * pre_bad.get(row, c);
                        dpb.set(row, c, d_new_bad.get(row, c) * scales[c]);
                    }
                }

                // scale_c = w_row_norms_c / eff_norm_c => d(scale_c)/d(W_eff[c,:]) = -(w_row_norms_c / eff_norm_c^3) * W_eff[c,:]
                let mut dw = Mat2D::zeros(d_out, d_in);
                for c in 0..d_out {
                    let en = eff_norms[c].max(1e-12);
                    let factor = -d_scale[c] * w_row_norms[c] / (en * en * en);
                    let we_row = w_eff.row(c);
                    let dw_row = dw.row_mut(c);
                    for col in 0..d_in {
                        dw_row[col] = factor * we_row[col];
                    }
                }
                (dpg, dpb, Some(dw))
            } else {
                (d_new_good, d_new_bad, None)
            };

        // pre = base_prod + (X @ A^T) @ B^T
        // dB = d_pre_good^T @ (X_g @ A^T) + d_pre_bad^T @ (X_b @ A^T)
        let dpg_t = d_pre_good.transpose(); // (d_out x Ng)
        let dpb_t = d_pre_bad.transpose(); // (d_out x Nb)
        let mut grad_b = dpg_t.matmul(&g_at)?.add(&dpb_t.matmul(&b_at)?)?; // (d_out x r)

        // d(X @ A^T) = d_pre @ B -> dA = (d_pre_g @ B)^T @ X_g + (d_pre_b @ B)^T @ X_b
        let dg_at_t = d_pre_good.matmul(&b_mat)?.transpose(); // (r x Ng)
        let db_at_t = d_pre_bad.matmul(&b_mat)?.transpose(); // (r x Nb)
        let mut grad_a = dg_at_t
            .matmul(good_input)?
            .add(&db_at_t.matmul(bad_input)?)?; // (r x d_in)

        if let Some(dw) = extra_dw_eff {
            // W_eff = W_base + B @ A => dB += dw @ A^T, dA += B^T @ dw
            grad_b = grad_b.add(&dw.matmul_t(&a_mat)?)?;
            grad_a = grad_a.add(&b_mat.transpose().matmul(&dw)?)?;
        }

        let mut grad_flat = Vec::with_capacity(len_a + len_b);
        grad_flat.extend_from_slice(&grad_a.data);
        grad_flat.extend_from_slice(&grad_b.data);
        Ok((total_loss, grad_flat))
    };

    let mut s_hist: Vec<Vec<f64>> = Vec::with_capacity(cfg.history_size);
    let mut y_hist: Vec<Vec<f64>> = Vec::with_capacity(cfg.history_size);
    let mut rho_hist: Vec<f64> = Vec::with_capacity(cfg.history_size);

    let (mut loss, mut grad) = eval_loss_and_grad(&theta)?;
    let total_iters = cfg.n_optimization_steps.saturating_mul(cfg.max_iter.max(1));

    for _ in 0..total_iters {
        let g_norm = l2_norm_slice(&grad);
        if g_norm < 1e-8 {
            break;
        }

        // Two-loop L-BFGS search direction `dir = -H_k * grad`
        let mut q = grad.clone();
        let m_hist = s_hist.len();
        let mut alphas = vec![0.0; m_hist];
        for idx in (0..m_hist).rev() {
            let a_i = rho_hist[idx] * dot_slice(&s_hist[idx], &q);
            alphas[idx] = a_i;
            for (qv, &yv) in q.iter_mut().zip(y_hist[idx].iter()) {
                *qv -= a_i * yv;
            }
        }

        let gamma = if let Some((s_last, y_last)) = s_hist.last().zip(y_hist.last()) {
            let yy = dot_slice(y_last, y_last);
            if yy > 1e-18 {
                dot_slice(s_last, y_last) / yy
            } else {
                1.0
            }
        } else {
            (1.0 / g_norm).min(1.0)
        };

        for qv in &mut q {
            *qv *= gamma;
        }

        for idx in 0..m_hist {
            let beta = rho_hist[idx] * dot_slice(&y_hist[idx], &q);
            let diff = alphas[idx] - beta;
            for (qv, &sv) in q.iter_mut().zip(s_hist[idx].iter()) {
                *qv += diff * sv;
            }
        }

        let mut dir: Vec<f64> = q.into_iter().map(|v| -v).collect();
        let mut dir_deriv = dot_slice(&grad, &dir);
        if dir_deriv >= 0.0 {
            dir = grad.iter().map(|&g| -g).collect();
            dir_deriv = -dot_slice(&grad, &grad);
        }

        // Armijo backtracking line search
        let mut step = cfg.learning_rate.max(1e-4);
        let c1 = 1e-4;
        let mut accepted = None;
        let mut candidate = vec![0.0; theta.len()];

        for _ in 0..12 {
            for i in 0..theta.len() {
                candidate[i] = theta[i] + step * dir[i];
            }
            let (cand_loss, cand_grad) = eval_loss_and_grad(&candidate)?;
            if cand_loss.is_finite() && cand_loss <= loss + c1 * step * dir_deriv {
                accepted = Some((cand_loss, cand_grad));
                break;
            }
            step *= 0.5;
        }

        let Some((next_loss, next_grad)) = accepted else {
            break;
        };

        let s_vec: Vec<f64> = candidate
            .iter()
            .zip(theta.iter())
            .map(|(xn, xo)| xn - xo)
            .collect();
        let y_vec: Vec<f64> = next_grad
            .iter()
            .zip(grad.iter())
            .map(|(gn, go)| gn - go)
            .collect();
        let ys = dot_slice(&y_vec, &s_vec);

        theta.copy_from_slice(&candidate);
        loss = next_loss;
        grad = next_grad;

        if ys > 1e-14 {
            if s_hist.len() == cfg.history_size.max(1) {
                s_hist.remove(0);
                y_hist.remove(0);
                rho_hist.remove(0);
            }
            s_hist.push(s_vec);
            y_hist.push(y_vec);
            rho_hist.push(1.0 / ys);
        }
    }

    let final_a = Mat2D::from_vec(r, d_in, theta[..len_a].to_vec())?;
    let final_b = Mat2D::from_vec(d_out, r, theta[len_a..].to_vec())?;
    Ok((final_a, final_b, loss))
}
