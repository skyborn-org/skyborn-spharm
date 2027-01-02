<p align="center">
  <img src="https://raw.githubusercontent.com/skyborn-org/skyborn-spharm/main/assets/skyborn_spharm_logo.svg" alt="skyborn-spharm" width="220">
</p>

<h1 align="center">skyborn-spharm (<code>skybornspharm</code>)</h1>

<p align="center">
  <strong>Pure-Rust spherical harmonic transforms for atmospheric &amp; oceanic sciences in Python</strong>
</p>

<p align="center">
  <a href="https://pypi.org/project/skyborn-spharm/"><img src="https://img.shields.io/pypi/v/skyborn-spharm" alt="PyPI version"/></a>
  <a href="https://pypi.org/project/skyborn-spharm/"><img src="https://img.shields.io/pypi/pyversions/skyborn-spharm" alt="Python versions"/></a>
  <a href="https://github.com/skyborn-org/skyborn-spharm/blob/main/LICENSE"><img src="https://img.shields.io/github/license/skyborn-org/skyborn-spharm" alt="License"/></a>
</p>

<p align="center">
  Part of the <a href="https://github.com/skyborn-org"><strong>Skyborn</strong> (<code>skyborn-org</code>)</a> ecosystem.
</p>

---

## Why `skyborn-spharm`?

- **Pure-Rust `_spharm_rs` Core**: Backed by `faer` SIMD matrix kernels, `realfft` / `rustfft`, and adaptive `rayon` multithreading with zero `gfortran` / `libgfortran` / OpenBLAS runtime dependencies.
- **Zero-Copy C-Order & South-to-North (`S2N`) Support**: Accepts modern `(..., nlat, nlon)` C-contiguous arrays and ERA5/CMIP6 `S2N` (`-90° -> +90°`) grids directly without Python flips or Fortran transpositions, while automatically recognizing legacy `(nlat, nlon, ...)` calls.
- **Native `float32` & `float64` Precision**: Full `f64` internal Legendre quadrature and recurrence tables supporting both fast single-precision (`~1e-6` round-trip) and machine-precision double (`~1e-14` round-trip).
- **High-Degree & Ultra-High-Resolution Stability**: Eliminates legacy `SPHEREPACK` `int32` workspace overflow (`F480` `960×1920`) and `real32` Legendre $2^{n-1-\text{nex}}$ underflow ($n \ge 149$).
- **Packed Reduced Gaussian Grids**: Native `ReducedGaussianTransform` / `ReducedGaussianSpharmt` for ECMWF IFS / ERA5 reduced Gaussian grids (`O80`–`O1280`, `N320`, etc.).
- **Drop-In `pyspharm` Compatibility**: Full **Python 3.10+** and NumPy support with prebuilt wheels for Linux (`manylinux_2_28 x86_64` &amp; `aarch64`), macOS (`arm64` &amp; `x86_64`), and Windows (`win_amd64`), providing `SpharmTransform` (C-order default) and `Spharmt` (`auto` layout).

---

## Spherical Harmonics Visual Primer: Analysis, Spectral Calculus & Synthesis

### Waves on a Sphere: Orthogonal Spherical Harmonic Basis

<p align="center"><img src="https://raw.githubusercontent.com/skyborn-org/skyborn-spharm/main/assets/skyborn_spharm_modes_primer.svg" alt="Spherical Harmonic Modes Primer" width="880"/></p>

Just as a 1D Fourier series decomposes a signal around a circle into pure sine and cosine waves, **spherical harmonics** $Y_n^m(\theta,\lambda) = \bar{P}_n^m(\sin\theta)e^{im\lambda}$ decompose global geophysical fields (such as wind, vorticity, geopotential, and temperature) into smooth, orthogonal 2D wave patterns over the entire sphere:

- **Zonal modes ($m = 0$)**: Symmetric latitude belts with no variation in longitude, capturing the pole-to-equator mean state and zonal jet bands.
- **Tesseral modes ($0 < m < n$)**: Checkerboard wave cells across midlatitudes, capturing planetary Rossby waves and storm tracks.
- **Sectorial modes ($m = n$)**: Orange-slice wave sectors peaking along the equator, capturing tropical wave trains and Walker-scale oscillations.

Because $Y_n^m(\theta,\lambda)$ are smooth global eigenfunctions of the spherical Laplacian, spectral transforms completely eliminate the latitude-longitude **"pole problem"** caused by converging meridians and polar finite-difference singularities (Swarztrauber 1979, 1993, 1996; Adams & Swarztrauber 1999; Swarztrauber & Spotz 2000).

### From Grid to Spectrum and Back: Analysis, Spectral Calculus & Synthesis

<p align="center"><img src="https://raw.githubusercontent.com/skyborn-org/skyborn-spharm/main/assets/skyborn_spharm_analysis_synthesis.svg" alt="Spherical Harmonic Analysis and Synthesis" width="880"/></p>

<p align="center"><img src="https://raw.githubusercontent.com/skyborn-org/skyborn-spharm/main/assets/skyborn_spharm_transforms_overview.svg" alt="Analysis, Synthesis, and Algebraic Spectral Calculus Overview" width="880"/></p>

---

## Pure-Rust (`_spharm_rs`) vs. Legacy Fortran (`_spherepack`) Comparison

All benchmarks below were measured after warmup (median wall time and physical peak `ru_maxrss` delta) on Apple Silicon (`arm64`, `--release` build) using realistic `S2N` C-order inputs (`Fortran E2E` includes the required `S2N -> N2S` flip and Fortran-order transpose/copy).

### 1. Architecture, Numerical Precision & Packaging

<p align="center"><img src="https://raw.githubusercontent.com/skyborn-org/skyborn-spharm/main/assets/skyborn_spharm_architecture.svg" alt="Pure-Rust vs. Legacy Fortran Architecture, Precision, and Packaging" width="880"/></p>

### 2. End-to-End Speed, Round-Trip Accuracy & Peak Working Memory

<p align="center"><img src="https://raw.githubusercontent.com/skyborn-org/skyborn-spharm/main/assets/skyborn_spharm_benchmark.svg" alt="Pure-Rust vs. Legacy Fortran Speed, Accuracy, and Peak Working Memory Benchmarks" width="880"/></p>

---

## Installation

```bash
pip install skyborn-spharm
```

## Quick Start

### Modern C-order & South-to-North (`S2N`) Zero-Copy API

```python
import numpy as np
from skybornspharm import SpharmTransform

# Typical ERA5 / CMIP6 C-order batch: (time, level, lat, lon), south-to-north
nlon, nlat = 360, 181
lats_s2n = np.linspace(-90.0, 90.0, nlat)
data_s2n = np.random.randn(12, 8, nlat, nlon).astype(np.float32)

sht = SpharmTransform(
    nlon=nlon,
    nlat=nlat,
    gridtype="regular",
    lat=lats_s2n,          # auto-detects S2N with zero Python flipping
    precision="auto",      # float32 -> single, float64 -> double
)

spec = sht.grdtospec(data_s2n)       # shape: (12, 8, nmdim)
inv_spec = sht.invlap(spec)          # spectral inverse Laplacian (-a^2 / [n(n+1)])
reconstructed = sht.spectogrd(spec)  # shape: (12, 8, 181, 360), S2N preserved
```

Standalone spectral utilities such as `skybornspharm.invlap(spec, rsphere=...)` also support 1D, C-order `(..., nmdim)`, and legacy `(nmdim, ...)` spectral arrays directly.

### Legacy `pyspharm`-Compatible & Reduced Gaussian Usage

```python
import numpy as np
from skybornspharm import Spharmt, ReducedGaussianTransform

# Drop-in Spharmt (auto-detects both (lat, lon, ...) legacy and (..., lat, lon) C-order)
sht = Spharmt(nlon=144, nlat=73, gridtype="gaussian")
field = np.random.randn(73, 144)
spec = sht.grdtospec(field)
reconstructed = sht.spectogrd(spec)

# Packed ECMWF reduced Gaussian grid (C-order leading batch axes)
pl = np.array([20, 28, 36, 40, 40, 36, 28, 20], dtype=np.int32)
rg = ReducedGaussianTransform(pl, precision="double")
packed_spec = rg.grdtospec(np.random.randn(4, int(pl.sum())))
```

### Worker Pool Controls (`set_workers` & `get_workers`)

Control Rayon parallelism per block with `set_workers` (matching `scipy.fft.set_workers` semantics, including negative counts like `-1` / `-2` and reusable context managers) or per transform call via `workers=`:

```python
import numpy as np
from skybornspharm import SpharmTransform, get_workers, set_workers

sht = SpharmTransform(nlon=64, nlat=32, gridtype="gaussian")
field = np.random.randn(4, 32, 64)

scope = set_workers(2)
with scope as active:
    assert active == get_workers() == 2
    spec = sht.grdtospec(field)

# Or scope a single call directly
spec_one = sht.grdtospec(field, workers=1)
```

### Spherical Gap Filling (`gridfill`, `gridfill_vector`, `GridFillPlan`, & `missing_policy`)

Fill missing (`NaN` / masked) values on regular, Gaussian, or reduced Gaussian grids before or during spectral analysis:

```python
import numpy as np
from skybornspharm import (
    GridFillPlan,
    SpharmTransform,
    gridfill,
    gridfill_vector,
)

nlat, nlon = 33, 64
mask = np.zeros((nlat, nlon), dtype=bool)
mask[12:18, 20:32] = True

# 1. One-shot scalar and vector wind gap filling
scalar = np.random.randn(nlat, nlon)
scalar[mask] = np.nan
filled = gridfill(scalar, mask=mask, method="harmonic")

u = np.random.randn(nlat, nlon)
v = np.random.randn(nlat, nlon)
u[mask] = np.nan
v[mask] = np.nan
u_filled, v_filled = gridfill_vector(u, v, mask=mask, method="harmonic")

# 2. Reusable plan for repeated timesteps sharing a fixed mask
plan = GridFillPlan(mask=mask, gridtype="regular", method="harmonic")
batch = np.random.randn(6, nlat, nlon)
batch[:, mask] = np.nan
batch_filled = plan.fill(batch)

# 3. Automatic gap filling during transforms via missing_policy="fill"
sht = SpharmTransform(nlon=nlon, nlat=nlat, gridtype="regular", missing_policy="fill")
spec = sht.grdtospec(scalar)  # fills NaNs automatically; use "error" to reject missing values
```

Note: `skyborn.spharm` and `skyborn.windspharm` in the `skyborn` package seamlessly wrap `skybornspharm` (with automatic C-order detection enabled by default).

## License

- Python wrappers, Pure-Rust engine, and modern extensions: BSD 3-Clause License ([LICENSE](LICENSE))
- SPHEREPACK mathematical reference attribution: SPHEREPACK License ([LICENSE.spherepack](LICENSE.spherepack))
