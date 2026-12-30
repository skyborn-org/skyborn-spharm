//! On-the-fly polar-safe Legendre and vector harmonic recurrences using X-number scaling.
//!
//! Computes northern-hemisphere associated Legendre functions $\bar{P}_n^m(\theta)$ and vector
//! spherical harmonic functions $\bar{V}_n^m(\theta)$, $\bar{W}_n^m(\theta)$ in fixed-$m$,
//! ascending-$n$ order over contiguous latitude strips without materializing full 3D tables.
//!
//! Near the poles at high zonal wavenumber $m$, $\sin^m\theta$ underflows IEEE-754 `f64`
//! (`2^-1022`). [`FixedMState`] tracks an integer base-$2^{256}$ exponent (`X-number`) for
//! polar latitudes `0..polar_end`, while latitudes `polar_end..len` execute a branchless `f64`
//! three-term recurrence.

use std::f64::consts::FRAC_1_SQRT_2;

/// Scaling factor $2^{256}$ for X-number normalization.
const X_SCALE: f64 = f64::from_bits((1023 + 256) << 52);
/// Inverse scaling factor $2^{-256}$.
const X_INV_SCALE: f64 = f64::from_bits((1023 - 256) << 52);
/// $2^{-512}$.
const X_INV_SCALE_2: f64 = f64::from_bits((1023 - 512) << 52);
/// $2^{-768}$.
const X_INV_SCALE_3: f64 = f64::from_bits((1023 - 768) << 52);

/// Precomputed 1D northern-hemisphere geometry and sectorial seed constants $c_m$.
#[derive(Debug, Clone)]
pub struct GeometryTrig {
    /// Number of northern-hemisphere colatitudes `(nlat + 1) / 2`.
    pub imid: usize,
    /// Number of northern-hemisphere colatitudes strictly north of the equator `nlat / 2`.
    pub imm1: usize,
    /// Total number of colatitudes on the full sphere.
    pub nlat: usize,
    /// $\cos\theta_i$ for `i in 0..imid`.
    pub cos_th: Vec<f64>,
    /// $\sin\theta_i$ for `i in 0..imid`.
    pub sin_th: Vec<f64>,
    /// $1 / \sin\theta_i$ for `i in 0..imid` (`0.0` where $\sin\theta_i = 0$).
    pub inv_sin_th: Vec<f64>,
    /// $\cot\theta_i = \cos\theta_i / \sin\theta_i$ for `i in 0..imid` (`0.0` where $\sin\theta_i = 0$).
    pub cot_th: Vec<f64>,
    /// Whether `colats_nh[0]` lies on the North Pole ($\sin\theta_0 = 0$).
    pub has_north_pole: bool,
    /// Sectorial normalization constants $c_m$ for `m in 0..nlat` such that
    /// $\bar{P}_m^m(\theta) = c_m \sin^m\theta$.
    pub c_m: Vec<f64>,
}

impl GeometryTrig {
    /// Precompute trigonometric arrays and sectorial constants $c_m$ from northern-hemisphere
    /// colatitudes `colats_nh`.
    pub fn new(nlat: usize, colats_nh: &[f64]) -> Self {
        let imid = colats_nh.len();
        let imm1 = nlat / 2;
        let mut cos_th = Vec::with_capacity(imid);
        let mut sin_th = Vec::with_capacity(imid);
        let mut inv_sin_th = Vec::with_capacity(imid);
        let mut cot_th = Vec::with_capacity(imid);

        for &th in colats_nh {
            let (s, c) = th.sin_cos();
            cos_th.push(c);
            sin_th.push(s);
            if s == 0.0 {
                inv_sin_th.push(0.0);
                cot_th.push(0.0);
            } else {
                let inv = 1.0 / s;
                inv_sin_th.push(inv);
                cot_th.push(c * inv);
            }
        }

        let has_north_pole = sin_th.first().copied().unwrap_or(1.0) == 0.0;

        let mut c_m = Vec::with_capacity(nlat);
        if nlat > 0 {
            c_m.push(FRAC_1_SQRT_2);
            for m in 1..nlat {
                let prev = c_m[m - 1];
                let factor = ((2 * m + 1) as f64 / (2 * m) as f64).sqrt();
                c_m.push(prev * factor);
            }
        }

        Self {
            imid,
            imm1,
            nlat,
            cos_th,
            sin_th,
            inv_sin_th,
            cot_th,
            has_north_pole,
            c_m,
        }
    }
}

/// Number of equatorially even (`n - m` even) degree rows for wavenumber `m` up to `ntrunc`.
#[inline]
pub fn rows_even_for_m(m: usize, ntrunc: usize) -> usize {
    if ntrunc < m {
        0
    } else {
        (ntrunc - m) / 2 + 1
    }
}

/// Number of equatorially odd (`n - m` odd) degree rows for wavenumber `m` up to `ntrunc`.
#[inline]
pub fn rows_odd_for_m(m: usize, ntrunc: usize) -> usize {
    if ntrunc <= m {
        0
    } else {
        (ntrunc - m - 1) / 2 + 1
    }
}

/// Compute sectorial seed $\bar{P}_m^m(\theta) = c_m \sin^m\theta$ as an X-number `(mantissa, exp)`
/// representing `mantissa * 2^(256 * exp)`.
#[inline]
pub fn xnum_seed(c_m_val: f64, sin_th: f64, m: usize) -> (f64, i32) {
    if m == 0 {
        return (c_m_val, 0);
    }
    if sin_th == 0.0 {
        return (0.0, 0);
    }

    let mut acc = 1.0_f64;
    let mut acc_e = 0_i32;
    let mut base = sin_th;
    let mut base_e = 0_i32;
    while base.abs() < X_INV_SCALE {
        base *= X_SCALE;
        base_e -= 1;
    }

    let mut p = m;
    while p > 0 {
        if p & 1 == 1 {
            acc *= base;
            acc_e += base_e;
            if acc.abs() < X_INV_SCALE {
                acc *= X_SCALE;
                acc_e -= 1;
            } else if acc.abs() >= 1.0 && acc_e < 0 {
                acc *= X_INV_SCALE;
                acc_e += 1;
            }
        }
        p >>= 1;
        if p > 0 {
            base *= base;
            base_e *= 2;
            if base.abs() < X_INV_SCALE {
                base *= X_SCALE;
                base_e -= 1;
            } else if base.abs() >= 1.0 && base_e < 0 {
                base *= X_INV_SCALE;
                base_e += 1;
            }
        }
    }

    acc *= c_m_val;
    if acc == 0.0 {
        return (0.0, 0);
    }
    while acc.abs() < X_INV_SCALE {
        acc *= X_SCALE;
        acc_e -= 1;
    }
    while acc.abs() >= 1.0 && acc_e < 0 {
        acc *= X_INV_SCALE;
        acc_e += 1;
    }
    if acc_e == -1 && acc.abs() >= X_INV_SCALE {
        return (acc * X_INV_SCALE, 0);
    }
    (acc, acc_e)
}

/// Convert an X-number `(val, e)` representing `val * 2^(256 * e)` back to `f64`.
///
/// Values with `|out| < 1e-250` (including `e < -3`) flush cleanly to `0.0` so `f64`
/// computation never emits subnormals.
#[inline]
pub fn xnum_to_f64(val: f64, e: i32) -> f64 {
    let out = match e {
        0 => val,
        -1 => val * X_INV_SCALE,
        -2 => val * X_INV_SCALE_2,
        -3 => val * X_INV_SCALE_3,
        e if e < -3 => 0.0,
        _ => val * 2.0_f64.powi(e * 256),
    };
    if out.abs() < 1e-250 {
        0.0
    } else {
        out
    }
}

/// Reusable scratch state for fixed-`m` three-term Legendre recurrence across a latitude strip.
#[derive(Debug, Clone)]
pub struct FixedMState {
    p_prev: Vec<f64>,
    p_cur: Vec<f64>,
    exp: Vec<i32>,
    polar_end: usize,
    len: usize,
    i_start: usize,
}

impl FixedMState {
    /// Allocate state buffers for strips of up to `cap` latitudes.
    pub fn new(cap: usize) -> Self {
        Self {
            p_prev: vec![0.0; cap],
            p_cur: vec![0.0; cap],
            exp: vec![0; cap],
            polar_end: 0,
            len: 0,
            i_start: 0,
        }
    }

    /// Initialize state at degree `n = m` (`p_cur = P_m^m`, `p_prev = 0`) over colatitude strip
    /// `i_start..i_end`.
    pub fn init_strip(&mut self, geom: &GeometryTrig, m: usize, i_start: usize, i_end: usize) {
        let len = i_end - i_start;
        if self.p_cur.len() < len {
            self.p_prev.resize(len, 0.0);
            self.p_cur.resize(len, 0.0);
            self.exp.resize(len, 0);
        }
        self.i_start = i_start;
        self.len = len;

        let cm = geom.c_m[m];
        let mut polar_end = 0usize;
        for k in 0..len {
            let (val, e) = xnum_seed(cm, geom.sin_th[i_start + k], m);
            self.p_cur[k] = val;
            self.p_prev[k] = 0.0;
            self.exp[k] = e;
            if e < 0 {
                polar_end = k + 1;
            }
        }
        self.polar_end = polar_end;
    }

    /// Current degree values $\bar{P}_n^m$ (mantissas for `0..polar_end`, plain `f64` for `polar_end..len`).
    #[inline]
    pub fn p_cur_slice(&self) -> &[f64] {
        &self.p_cur[..self.len]
    }

    /// Previous degree values $\bar{P}_{n-1}^m$ sharing `exp_slice()` exponents.
    #[inline]
    pub fn p_prev_slice(&self) -> &[f64] {
        &self.p_prev[..self.len]
    }

    /// Index dividing X-number scaled polar latitudes `0..polar_end` from unscaled `polar_end..len`.
    #[inline]
    pub fn polar_end(&self) -> usize {
        self.polar_end
    }

    /// Base-$2^{256}$ exponent slice for `0..len`.
    #[inline]
    pub fn exp_slice(&self) -> &[i32] {
        &self.exp[..self.len]
    }

    /// Advance state from degree `n - 1` to degree `n` (`n >= m + 1`).
    #[inline]
    pub fn step_to_next(&mut self, geom: &GeometryTrig, m: usize, n: usize) {
        debug_assert!(n > m);
        let len = self.len;
        let i_start = self.i_start;
        let polar_end = self.polar_end;
        let cos_th = &geom.cos_th[i_start..i_start + len];

        if n == m + 1 {
            let a = ((2 * m + 3) as f64).sqrt();
            for k in 0..polar_end {
                let pn = a * cos_th[k] * self.p_cur[k];
                self.p_prev[k] = self.p_cur[k];
                self.p_cur[k] = pn;
                Self::normalize_pair(&mut self.p_prev[k], &mut self.p_cur[k], &mut self.exp[k]);
            }
            for k in polar_end..len {
                let pn = a * cos_th[k] * self.p_cur[k];
                self.p_prev[k] = self.p_cur[k];
                self.p_cur[k] = pn;
            }
        } else {
            let nf = n as f64;
            let mf = m as f64;
            let denom = (nf - mf) * (nf + mf);
            let a = ((2.0 * nf - 1.0) * (2.0 * nf + 1.0) / denom).sqrt();
            let b = ((2.0 * nf + 1.0) * (nf - 1.0 - mf) * (nf - 1.0 + mf)
                / ((2.0 * nf - 3.0) * denom))
                .sqrt();

            for k in 0..polar_end {
                let pn = (a * cos_th[k]).mul_add(self.p_cur[k], -b * self.p_prev[k]);
                self.p_prev[k] = self.p_cur[k];
                self.p_cur[k] = pn;
                Self::normalize_pair(&mut self.p_prev[k], &mut self.p_cur[k], &mut self.exp[k]);
            }
            for k in polar_end..len {
                let pn = (a * cos_th[k]).mul_add(self.p_cur[k], -b * self.p_prev[k]);
                self.p_prev[k] = self.p_cur[k];
                self.p_cur[k] = pn;
            }
        }

        while self.polar_end > 0 && self.exp[self.polar_end - 1] == 0 {
            self.polar_end -= 1;
        }
    }

    #[inline]
    fn normalize_pair(prev: &mut f64, cur: &mut f64, exp: &mut i32) {
        if *exp >= 0 {
            return;
        }
        while (cur.abs() >= 1.0 || prev.abs() >= 1.0) && *exp < 0 {
            *prev *= X_INV_SCALE;
            *cur *= X_INV_SCALE;
            *exp += 1;
        }
        if *exp < 0 {
            let mut mag = cur.abs().max(prev.abs());
            while mag > 0.0 && mag < X_INV_SCALE && *exp < 0 {
                *prev *= X_SCALE;
                *cur *= X_SCALE;
                *exp -= 1;
                mag *= X_SCALE;
            }
        }
    }

    /// Write current degree $\bar{P}_n^m$ values across the strip into `out[..len]`.
    #[inline]
    pub fn emit_p_into(&self, out: &mut [f64]) {
        let len = self.len;
        assert!(out.len() >= len);
        for k in 0..self.polar_end {
            out[k] = xnum_to_f64(self.p_cur[k], self.exp[k]);
        }
        if self.polar_end < len {
            out[self.polar_end..len].copy_from_slice(&self.p_cur[self.polar_end..len]);
        }
    }

    /// Write negated current degree $-\bar{P}_n^m$ values across the strip into `out[..len]`.
    ///
    /// Used for vector $m = 0$ where $\bar{V}_n^0 = -\bar{P}_n^1$ when seeded at `m = 1`.
    #[inline]
    pub fn emit_neg_p_into(&self, out: &mut [f64]) {
        let len = self.len;
        assert!(out.len() >= len);
        for k in 0..self.polar_end {
            out[k] = -xnum_to_f64(self.p_cur[k], self.exp[k]);
        }
        for k in self.polar_end..len {
            out[k] = -self.p_cur[k];
        }
    }

    /// Write vector harmonics $\bar{V}_n^m$ and $\bar{W}_n^m$ for `m >= 1` and `n >= m` across
    /// the strip into `v_out[..len]` and `w_out[..len]`.
    #[inline]
    pub fn emit_vw_into(
        &self,
        geom: &GeometryTrig,
        m: usize,
        n: usize,
        v_out: &mut [f64],
        w_out: &mut [f64],
    ) {
        debug_assert!(m >= 1 && n >= m);
        let len = self.len;
        assert!(v_out.len() >= len && w_out.len() >= len);
        let nf = n as f64;
        let mf = m as f64;
        let inv_sr = 1.0 / (nf * (nf + 1.0)).sqrt();
        let w_c = mf * inv_sr;
        let v_c1 = nf * inv_sr;
        let i_start = self.i_start;

        if n == m {
            for k in 0..self.polar_end {
                let i = i_start + k;
                let p = xnum_to_f64(self.p_cur[k], self.exp[k]);
                v_out[k] = v_c1 * geom.cot_th[i] * p;
                w_out[k] = w_c * geom.inv_sin_th[i] * p;
            }
            for k in self.polar_end..len {
                let i = i_start + k;
                let p = self.p_cur[k];
                v_out[k] = v_c1 * geom.cot_th[i] * p;
                w_out[k] = w_c * geom.inv_sin_th[i] * p;
            }
        } else {
            let v_c2 =
                (((2.0 * nf + 1.0) * (nf - mf) * (nf + mf)) / (2.0 * nf - 1.0)).sqrt() * inv_sr;
            for k in 0..self.polar_end {
                let i = i_start + k;
                let e = self.exp[k];
                let pc = xnum_to_f64(self.p_cur[k], e);
                let pp = xnum_to_f64(self.p_prev[k], e);
                v_out[k] = ((v_c1 * geom.cos_th[i]).mul_add(pc, -v_c2 * pp)) * geom.inv_sin_th[i];
                w_out[k] = (w_c * geom.inv_sin_th[i]) * pc;
            }
            for k in self.polar_end..len {
                let i = i_start + k;
                let pc = self.p_cur[k];
                let pp = self.p_prev[k];
                v_out[k] = ((v_c1 * geom.cos_th[i]).mul_add(pc, -v_c2 * pp)) * geom.inv_sin_th[i];
                w_out[k] = (w_c * geom.inv_sin_th[i]) * pc;
            }
        }

        if i_start == 0 && geom.has_north_pole && len > 0 {
            if m == 1 {
                let pole_val = 0.5 * (0.5 * (2.0 * nf + 1.0)).sqrt();
                v_out[0] = pole_val;
                w_out[0] = pole_val;
            } else {
                v_out[0] = 0.0;
                w_out[0] = 0.0;
            }
        }
    }

    /// Write polar-safe colatitude derivative $d\bar{P}_n^m / d\theta$ in `f64` for all `m >= 0`
    /// and `n >= max(1, m)` across the strip into `out[..len]`.
    ///
    /// Uses the identity
    /// $$\frac{d\bar{P}_n^m}{d\theta} = \frac{n\cos\theta\,\bar{P}_n^m - c_{nm}\bar{P}_{n-1}^m}{\sin\theta},
    /// \quad c_{nm} = \sqrt{\frac{(2n+1)(n^2-m^2)}{2n-1}}$$
    /// with the second term omitted when `n == m`, X-number scaling on polar latitudes `0..polar_end`,
    /// and exact North Pole limits when `geom.has_north_pole` is true.
    #[inline]
    pub fn emit_dp_into(&self, geom: &GeometryTrig, m: usize, n: usize, out: &mut [f64]) {
        debug_assert!(n >= m);
        let len = self.len;
        assert!(out.len() >= len);
        if n == 0 {
            out[..len].fill(0.0);
            return;
        }
        let nf = n as f64;
        let mf = m as f64;
        let i_start = self.i_start;

        if n == m {
            for k in 0..self.polar_end {
                let i = i_start + k;
                let dp_mant = nf * geom.cot_th[i] * self.p_cur[k];
                out[k] = xnum_to_f64(dp_mant, self.exp[k]);
            }
            for k in self.polar_end..len {
                let i = i_start + k;
                out[k] = nf * geom.cot_th[i] * self.p_cur[k];
            }
        } else {
            let coeff = (((2.0 * nf + 1.0) * (nf - mf) * (nf + mf)) / (2.0 * nf - 1.0)).sqrt();
            for k in 0..self.polar_end {
                let i = i_start + k;
                let dp_mant = (nf * geom.cos_th[i]).mul_add(self.p_cur[k], -coeff * self.p_prev[k])
                    * geom.inv_sin_th[i];
                out[k] = xnum_to_f64(dp_mant, self.exp[k]);
            }
            for k in self.polar_end..len {
                let i = i_start + k;
                out[k] = (nf * geom.cos_th[i]).mul_add(self.p_cur[k], -coeff * self.p_prev[k])
                    * geom.inv_sin_th[i];
            }
        }

        if i_start == 0 && geom.has_north_pole && len > 0 {
            if m == 1 {
                out[0] = 0.5 * (0.5 * nf * (nf + 1.0) * (2.0 * nf + 1.0)).sqrt();
            } else {
                out[0] = 0.0;
            }
        }
    }
}
