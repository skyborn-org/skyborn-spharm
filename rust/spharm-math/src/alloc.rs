//! Shared checked-size limits and fallible allocation helpers for `spharm-math` and `spharm-core`.
//!
//! Callers across the PyO3 FFI boundary can pass untrusted scalar parameters (`nlat`, `ntrunc`,
//! `m`, `pl`). Using [`try_vec_filled`] and [`try_vec_with_capacity`] ensures that any allocation
//! failure returns a structured error (mapped to Python `MemoryError` at the FFI boundary) instead
//! of aborting the host process with `SIGABRT`.

/// Prefix placed on allocation failure messages so FFI boundaries can map them to `MemoryError`.
pub const ALLOC_ERR_PREFIX: &str = "memory allocation failed:";

/// Generous upper bound on Gaussian latitude count `nlat`.
///
/// Covers grids far beyond operational Earth-system resolutions (~24 MiB of `f64` buffers)
/// while rejecting astronomical inputs before allocation or $O(n_{\text{lat}}^2)$ root-finding.
pub const MAX_GAUSSIAN_NLAT: usize = 1_048_576;

/// Generous upper bound on triangular spectral truncation `ntrunc` for single-latitude Legendre
/// evaluation (`legendre_pbar`).
///
/// Prevents `(ntrunc + 1) * (ntrunc + 2)` overflow and multi-terabyte buffer allocations while
/// supporting truncations up to T65535.
pub const MAX_LEGENDRE_NTRUNC: usize = 65_535;

/// Generous upper bound on geodesic triangle edge subdivision `m` (`icosahedral_geodesic`).
///
/// Prevents `idp * jdp * 5` overflow and multi-petabyte allocations while supporting meshes up
/// to ~2.68 billion points.
pub const MAX_GEODESIC_M: usize = 16_384;

/// Generous upper bound on total grid points `sum(pl)` in a single reduced Gaussian field.
///
/// 1,073,741,824 points corresponds to 8 GiB per `f64` field, far beyond operational reduced
/// Gaussian grids.
pub const MAX_REDUCED_NPOINTS: usize = 1 << 30;

/// Returns `true` if `msg` was produced by a fallible allocation helper in this module.
#[inline]
pub fn is_alloc_error(msg: &str) -> bool {
    msg.starts_with(ALLOC_ERR_PREFIX)
}

/// Format an allocation-failure message prefixed with [`ALLOC_ERR_PREFIX`].
#[cold]
pub fn format_alloc_error(len: usize, elem_size: usize) -> String {
    match len.checked_mul(elem_size) {
        Some(bytes) => {
            format!("{ALLOC_ERR_PREFIX} unable to allocate {len} elements ({bytes} bytes)")
        }
        None => format!("{ALLOC_ERR_PREFIX} unable to allocate {len} elements (size overflow)"),
    }
}

/// Fallibly allocate a `Vec<T>` of length `len` filled with `val` using [`Vec::try_reserve_exact`].
///
/// Resizes only once after `try_reserve_exact` succeeds so the hot path incurs no extra
/// reallocation overhead.
#[inline]
pub fn try_vec_filled<T: Clone>(val: T, len: usize) -> Result<Vec<T>, String> {
    let mut v = Vec::new();
    v.try_reserve_exact(len)
        .map_err(|_| format_alloc_error(len, std::mem::size_of::<T>()))?;
    v.resize(len, val);
    Ok(v)
}

/// Fallibly allocate an empty `Vec<T>` with exact capacity `cap` using [`Vec::try_reserve_exact`].
#[inline]
pub fn try_vec_with_capacity<T>(cap: usize) -> Result<Vec<T>, String> {
    let mut v = Vec::new();
    v.try_reserve_exact(cap)
        .map_err(|_| format_alloc_error(cap, std::mem::size_of::<T>()))?;
    Ok(v)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_try_vec_helpers_ok_and_oom() {
        let filled = try_vec_filled(1.5_f64, 16).unwrap();
        assert_eq!(filled.len(), 16);
        assert!(filled.iter().all(|&v| v == 1.5));

        let cap = try_vec_with_capacity::<f32>(32).unwrap();
        assert!(cap.is_empty());
        assert!(cap.capacity() >= 32);

        let err = try_vec_filled(0.0_f64, usize::MAX / 8).unwrap_err();
        assert!(is_alloc_error(&err), "unexpected error: {err}");

        let err2 = try_vec_with_capacity::<f64>(usize::MAX / 8).unwrap_err();
        assert!(is_alloc_error(&err2), "unexpected error: {err2}");
    }
}
