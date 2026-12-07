# ![StarWave](logo.png)

**StarWave** is a Python package for fitting stellar population parameters — initial mass function (IMF), star-formation history (SFH), distance modulus, and dust extinction — to resolved stellar populations observed as color-magnitude diagrams (CMDs). Inference is performed with **Sequential Neural Posterior Estimation (SNPE)**, making it both statistically rigorous and computationally efficient.

---

## Table of Contents

- [Overview](#overview)
- [Features](#features)
- [Installation](#installation)
- [Dependencies](#dependencies)
- [Package Structure](#package-structure)
- [Quick Start](#quick-start)
- [Core Concepts](#core-concepts)
  - [Generative Model](#generative-model)
  - [Summary Statistic](#summary-statistic)
  - [Inference with SNPE](#inference-with-snpe)
- [API Reference](#api-reference)
  - [StarWave](#starwave-class)
  - [Parameters](#parameters-module)
  - [Distributions](#distributions-module)
  - [Isochrone Interpolator](#isochrone-interpolator-intnn)
  - [Magnitude Utilities](#magnitude-utilities-getmags)
  - [Plotting](#plotting-module)
- [Model Options](#model-options)
  - [IMF Models](#imf-models)
  - [SFH Models](#sfh-models)
  - [Distance-Modulus Models](#distance-modulus-models)
  - [Extinction Models](#extinction-models)
- [Parameter Reference](#parameter-reference)
- [Advanced Usage](#advanced-usage)
  - [Fixing and Freeing Parameters](#fixing-and-freeing-parameters)
  - [Grid-Based SFH](#grid-based-sfh)
  - [Empirical Metallicity Distribution](#empirical-metallicity-distribution)
  - [Color Correction](#color-correction)
  - [Custom Priors](#custom-priors)
- [Citation](#citation)
- [License](#license)

---

## Overview

StarWave models the **stellar birth function** — the joint distribution of stellar masses, ages, and metallicities — in a resolved stellar population. Given a set of isochrones, an artificial-star (AS) database that characterises the photometric noise and incompleteness of the data, and an observed CMD, StarWave:

1. Simulates synthetic CMDs by drawing from parameterised IMF, SFH, distance, and extinction distributions.
2. Applies photometric noise and incompleteness by matching each simulated star to its nearest neighbour in the AS database.
3. Compresses CMDs into fixed-length summary statistics using a Nyström approximation of an RBF kernel.
4. Recovers the posterior over all free parameters using sequential neural posterior estimation via the [`sbi`](https://github.com/sbi-dev/sbi) library.

---

## Features

- **Three IMF parameterisations** — single power-law (Salpeter), broken power-law (Kroupa), and lognormal + power-law (Chabrier)
- **Three SFH models** — 2-D Gaussian in (age, [Fe/H]), discrete probability grid, or empirical metallicity distribution with a parametric age component
- **Flexible distance-modulus model** — single Gaussian or double-Gaussian for line-of-sight depth
- **Two dust-extinction models** — Gaussian or lognormal $A_V$, with CCM89 law applied per band
- **Binary star populations** — via a uniform mass-ratio distribution with a free binary fraction
- **Artificial-star noise model** — nearest-neighbour lookup on a KD-tree for realistic photometric scatter and incompleteness
- **Kernel summary statistics** — Nyström RBF kernel with automatic bandwidth selection
- **Full Bayesian posterior via SNPE** — multi-round sequential neural posterior estimation
- **Empirical color correction** — optional spline-based correction to synthetic CMDs

---

## Installation

Clone the repository and install the dependencies:

```bash
git clone https://github.com/<your-org>/starwave.git
cd starwave
pip install -r requirements.txt
```

Alternatively, install directly:

```bash
pip install .
```

> **Note:** StarWave requires PyTorch. If you need GPU support, install the appropriate PyTorch build for your CUDA version **before** installing StarWave. See [pytorch.org](https://pytorch.org/get-started/locally/).

---

## Dependencies

| Package | Purpose |
|---|---|
| `numpy` / `scipy` | Numerical computing and statistics |
| `pandas` | Isochrone and artificial-star DataFrames |
| `matplotlib` | Plotting |
| `scikit-learn` | KD-tree, Nyström kernel approximation, min-max scaling |
| `torch` | PyTorch tensors and distributions |
| `sbi` | Sequential Neural Posterior Estimation |
| `extinction` | CCM89 extinction law |
| `joblib` | Parallel simulation (via `loky` / `dill`) |
| `tqdm` | Progress bars during isochrone interpolation |
| `getdist` | Posterior corner plots |

---

## Package Structure

```
starwave/
├── starwave.py         # Main StarWave class — CMD fitting and simulation
├── parameters.py       # SWParameter, SWParameters, make_params factory
├── distributions.py    # IMF, SFH, DM, and Av distribution constructors
├── getmags.py          # Absolute → observable → noisy magnitude pipeline
├── intNN.py            # Nearest-neighbour isochrone interpolator
├── generalrandom.py    # Tabulated arbitrary-distribution sampler
├── findNN_arr.py       # Fast nearest-index lookup for sorted arrays
├── plot.py             # CMD, luminosity-function, and corner-plot utilities
├── data.py             # Data loading helpers
└── logo.png
```

---

## Quick Start

```python
import pandas as pd
import numpy as np
from starwave import StarWave

# --- Load pre-processed inputs ------------------------------------------
isodf  = pd.read_pickle("isochrones.pkl")   # multi-indexed on (age, [Fe/H], mass)
asdf   = pd.read_pickle("artstar_db.pkl")   # artificial-star database
obs    = np.load("observed_cmd.npy")         # shape (N_stars, N_bands)

# --- Instantiate StarWave -----------------------------------------------
sw = StarWave(
    isodf        = isodf,
    asdf         = asdf,
    bands        = ["F606W", "F814W"],
    band_lambdas = [5921.0, 8057.0],   # effective wavelengths in Å
    imf_type     = "bpl",              # broken power-law IMF
    sfh_type     = "gaussian",         # 2-D Gaussian SFH
    dm_type      = "gaussian",
    av_type      = "lognormal",
    age_range    = (1.0, 13.4),        # Gyr
    feh_range    = (-2.5, 0.0),
)

# --- (Optional) customise individual parameter priors -------------------
sw.params["dm"].set(value=18.5, bounds=[18.0, 19.0], fixed=False)
sw.params["sig_dm"].set(value=0.1, fixed=True)
sw.params["av_logn_mu"].set(value=0.15, bounds=[0.05, 0.4], fixed=False)

# Re-build the prior after any manual changes
sw.make_prior(sw.params)

# --- Run SNPE inference -------------------------------------------------
posterior = sw.fit_cmd(
    observed_cmd = obs,
    n_rounds     = 5,
    n_sims       = 500,
    n_components = 50,     # Nyström kernel dimensions
)

# --- Draw posterior samples ---------------------------------------------
samples = posterior.sample((2000,), x=sw.obs)
print(samples.shape)   # (2000, n_free_params)
```

---

## Core Concepts

### Generative Model

For each simulated star, StarWave:

1. **Draws system mass** in log space from the chosen IMF (single power-law, broken power-law, or lognormal + power-law).
2. **Draws a binary mass ratio** $q \in [0,1]$ from a uniform distribution with probability equal to the binary fraction $f_b$, or flags the system as a single star with probability $1 - f_b$.
3. **Draws age and [Fe/H]** from the chosen SFH distribution.
4. **Looks up absolute magnitudes** from the pre-built isochrone interpolator; for binary systems, component fluxes are summed in linear space.
5. **Applies distance modulus** drawn from the DM distribution.
6. **Applies dust extinction** using the CCM89 law with $R_V = 3.1$ (default), with $A_V$ drawn from the chosen extinction distribution.
7. **Injects photometric noise** by finding the nearest artificial star in input-magnitude space and adding its input-to-output magnitude offset.
8. **Applies quality cuts** — TRGB magnitude floor, color selection windows, and NaN rejection.

The number of simulated stars is drawn from a Poisson distribution with intensity $10^{\log\_\text{int}}$.

### Summary Statistic

Raw CMDs are variable-length point clouds and cannot be fed directly to a neural density estimator. StarWave compresses each CMD into a **fixed-length vector** as follows:

1. The observed CMD is min-max scaled to $[0,1]^D$.
2. A **Nyström approximation** of an RBF kernel is fitted to the scaled observed CMD. The kernel bandwidth $\gamma$ is chosen automatically by a nearest-neighbour heuristic (or can be set manually).
3. Each star $\mathbf{x}_i$ is mapped to a feature vector $\phi(\mathbf{x}_i) \in \mathbb{R}^K$, and the summary statistic is the **sum** $\Phi = \sum_i \phi(\mathbf{x}_i)$.

This sum-kernel embedding is permutation-invariant and captures the full density of the CMD in a compact, differentiable form.

### Inference with SNPE

StarWave uses **Sequential Neural Posterior Estimation** (SNPE-C / APT) from the [`sbi`](https://github.com/sbi-dev/sbi) library. In each round, synthetic CMDs are simulated from the current proposal distribution, their kernel summaries are computed, and a neural density estimator is trained to approximate the posterior. The posterior becomes the next round's proposal, concentrating simulations in the high-posterior region.

---

## API Reference

### `StarWave` Class

**`StarWave(isodf, asdf, bands, band_lambdas, imf_type, ...)`**

The main class. See [Model Options](#model-options) for the full list of `imf_type`, `sfh_type`, `dm_type`, and `av_type` choices.

| Parameter | Type | Description |
|---|---|---|
| `isodf` | `pd.DataFrame` | Isochrone table, multi-indexed on `(age, [Fe/H], mass)` |
| `asdf` | `pd.DataFrame` | Artificial-star database with `*_in` / `*_out` band columns |
| `bands` | `list[str]` | Photometric band names |
| `band_lambdas` | `list[float]` | Effective wavelengths in Å (one per band) |
| `imf_type` | `str` | `'spl'`, `'bpl'`, or `'ln'` |
| `sfh_type` | `str` | `'gaussian'`, `'grid'`, or `'empirical_mdf'` |
| `dm_type` | `str` | `'gaussian'` or `'dg'` |
| `av_type` | `str` | `'lognormal'` or `'gaussian'` |
| `Rv` | `float` | Total-to-selective extinction ratio (default `3.1`) |
| `trgb` | `float` | Magnitude of the TRGB; stars brighter are excluded (default `−100`) |
| `mass_range` | `tuple` | `(min, max)` stellar mass in M☉ |
| `color_range` | `list[tuple]` | Per-color selection windows |
| `age_range` | `tuple` | `(min, max)` age in Gyr |
| `feh_range` | `tuple` | `(min, max)` [Fe/H] |
| `sfh_grid` | `dict` | Required for `sfh_type='grid'` |
| `feh_dis` | `ndarray` | Required for `sfh_type='empirical_mdf'` |
| `age_type` | `str` | `'gaussian'` or `'exponential'` for `'empirical_mdf'` |
| `color_corr` | `BSpline` | Optional color-correction spline |
| `params_kwargs` | `dict` | Forwarded to `make_params` |

**Key methods:**

| Method | Description |
|---|---|
| `fit_cmd(observed_cmd, n_rounds, n_sims, ...)` | Run SNPE and return the posterior |
| `sample_cmd(params, model)` | Draw one synthetic CMD at a parameter point |
| `make_prior(parameters)` | Build the PyTorch prior from the current parameter definitions |
| `init_scaler(observed_cmd, gamma, n_components)` | Fit the CMD scaler and kernel mapping |
| `set_param_range(isodf, mass_range, age_range, feh_range)` | Set physical parameter ranges |

**`fit_cmd` signature:**

```python
posterior = sw.fit_cmd(
    observed_cmd,          # (N, D) array
    n_rounds    = 5,
    n_sims      = 500,
    gamma       = None,    # auto-select kernel bandwidth if None
    n_components= 50,      # Nyström kernel dimension
    train_kw    = {},      # kwargs forwarded to SNPE.train()
)
```

---

### Parameters Module

**`make_params(imf_type, sfh_type, dm_type, av_type, age_type=None, kwargs=None)`**

Factory function that assembles an `SWParameters` object for a given model configuration. All distance and extinction parameters are initialised as *fixed* by default; free them explicitly with `.set(fixed=False)`.

**`SWParameter(name, value, bounds, distribution='uniform', dist_kwargs=None, fixed=False)`**

Container for a single model parameter. Update attributes with `.set(...)`.

```python
sw.params["dm"].set(value=18.5, bounds=[18.0, 19.0], fixed=False)
sw.params["slope"].set(bounds=[-3.5, -1.0])
```

**`SWParameters`**

`OrderedDict` of `SWParameter` objects. Convenience methods:

- `.get_values()` — returns `{name: value}` dict
- `.summary()` — prints a human-readable prior table
- `.to_torch()` — returns a list of PyTorch distributions

---

### Distributions Module

IMF, SFH, and ancillary distribution constructors — all return a `GeneralRandom` or comparable sampler object.

| Function / Class | Description |
|---|---|
| `set_GR_spl(slope, mass_range)` | Single power-law (Salpeter) IMF |
| `set_GR_bpl(alow, ahigh, bm, mass_range)` | Broken power-law (Kroupa) IMF |
| `set_GR_ln10full(mc, sm, mt, sl, mass_range)` | Lognormal + power-law (Chabrier) IMF |
| `set_GR_dgdm(mu1, deltamu, sigma1, sigma2, amprat)` | Double-Gaussian distance-modulus sampler |
| `set_GR_unif(bf)` | Binary mass-ratio / single-star indicator |
| `SW_SFH(scipy_dist, age_range, feh_range)` | 2-D (age, [Fe/H]) SFH wrapper |
| `Emp_MDF_Sci_Age(age_dist, feh_gr, age_range, feh_range)` | Empirical MDF + parametric age SFH |
| `GridSFH(sfh_grid)` | Discrete probability-grid SFH sampler |
| `exponential_decay(loc, scale)` | Exponential SFH age distribution |
| `nearestPD(A)` | Project a matrix to the nearest positive-definite matrix |

---

### Isochrone Interpolator (`intNN`)

**`intNN(isoPD, photbands)`**

Pre-builds a linear mass interpolant for every `(age, [Fe/H])` grid node. At call time, the nearest grid node in `(age, [Fe/H])` is selected using fast sorted-array nearest-neighbour search, and the interpolant is evaluated at the requested mass.

```python
from intNN import intNN

interp = intNN(isodf, photbands=["F606W", "F814W"])
mags = interp(mass=0.8, age=10.0, met=-1.5)
# → {'F606W': 5.23, 'F814W': 4.87}
```

Returns `NaN` for all bands if the requested age falls outside the isochrone grid.

---

### Magnitude Utilities (`getmags`)

| Function | Description |
|---|---|
| `get_absolute_mags(logsysmass, age, met, binq, iso_int, bands)` | Isochrone lookup for single or binary systems |
| `get_observable_mags(absmags, DM, ext)` | Apply distance modulus and band-specific extinction |
| `get_noisy_mags(obsmags, ASKDtree, ...)` | Inject AS noise via nearest-neighbour lookup |

Binary stars are handled by decomposing the system mass into component masses $M_1 = M/(1+q)$ and $M_2 = qM_1$, summing fluxes in linear space, and converting back to magnitudes.



---

## Model Options

### IMF Models

| `imf_type` | Model | Free parameters |
|---|---|---|
| `'spl'` | Single power-law (Salpeter 1955): $\xi(\ln m) \propto m^{\alpha+1}$ | `slope` ($\alpha$) |
| `'bpl'` | Broken power-law (Kroupa 2001) | `alow` ($\alpha_\text{low}$), `ahigh` ($\alpha_\text{high}$), `bm` (break mass) |
| `'ln'` | Lognormal + power-law (Chabrier 2003) | `mean` ($m_c$), `sigma` ($\sigma$), `bm` (transition mass), `slope` ($\alpha$) |

All IMF samplers operate in **log-mass space** for numerical stability.

### SFH Models

| `sfh_type` | Model | Additional inputs |
|---|---|---|
| `'gaussian'` | 2-D Gaussian in (age, [Fe/H]) with correlation term | — |
| `'grid'` | Discrete (age, [Fe/H]) probability grid | `sfh_grid` dict |
| `'empirical_mdf'` | Empirical [Fe/H] distribution + parametric age | `feh_dis` array, `age_type` |

### Distance-Modulus Models

| `dm_type` | Model | Parameters |
|---|---|---|
| `'gaussian'` | $\mu \sim \mathcal{N}(\texttt{dm},\, \texttt{sig\_dm}^2)$ | `dm`, `sig_dm` |
| `'dg'` | Double Gaussian — models two populations at different distances | `mu1`, `deltamu`, `sigma1`, `sigma2`, `amprat` |

### Extinction Models

| `av_type` | Model | Parameters |
|---|---|---|
| `'lognormal'` | $A_V \sim \text{LogNormal}(\mu, \sigma)$ parameterised by mean and std | `av_logn_mu`, `av_logn_sigma` |
| `'gaussian'` | $A_V \sim \mathcal{N}(\texttt{av},\, \texttt{sig\_av}^2)$ | `av`, `sig_av` |

Extinction is applied per-band using the **CCM89 law** (`extinction.ccm89`) with the effective wavelength specified in `band_lambdas`.

---

## Parameter Reference

The table below lists all model parameters and their defaults. Parameters marked **Fixed** are excluded from inference unless explicitly freed with `.set(fixed=False)`.

| Parameter | Description | Default | Fixed? |
|---|---|---|---|
| `log_int` | $\log_{10}$ of the Poisson intensity (expected star count) | `2` | No |
| `bf` | Binary fraction | `0.2` | No |
| **Distance** | | | |
| `dm` | Distance modulus mean | `0` | **Yes** |
| `sig_dm` | Distance modulus spread | `0.1` | **Yes** |
| `mu1` | Nearer component DM (double-Gaussian) | `18.96` | **Yes** |
| `deltamu` | DM separation between components | `0.2` | **Yes** |
| `sigma1` / `sigma2` | Spreads of the two DM components | `0.3` / `0.1` | **Yes** |
| `amprat` | Amplitude ratio $A_1/A_2$ | `0.5` | **Yes** |
| **Extinction** | | | |
| `av_logn_mu` | Lognormal $A_V$ mean | `0.1` | **Yes** |
| `av_logn_sigma` | Lognormal $A_V$ std | `0.05` | **Yes** |
| `av` | Gaussian $A_V$ mean | `0` | **Yes** |
| `sig_av` | Gaussian $A_V$ spread | `0.015` | **Yes** |
| **IMF (spl)** | | | |
| `slope` | Power-law exponent $\alpha$ | `−2.3` | No |
| **IMF (bpl)** | | | |
| `alow` | Low-mass slope | `−1.3` | No |
| `ahigh` | High-mass slope | `−2.3` | No |
| `bm` | Break mass (M☉) | `0.5` | No |
| **IMF (ln)** | | | |
| `mean` | Lognormal characteristic mass $m_c$ (M☉) | `0.25` | No |
| `sigma` | Lognormal width (dex) | `0.6` | No |
| `bm` | Transition mass (M☉) | `1.0` | No |
| `slope` | High-mass slope $\alpha$ | `−2.3` | No |
| **SFH (gaussian)** | | | |
| `age` | Mean age (Gyr) | `5` | No |
| `sig_age` | Age spread (Gyr) | `1` | No |
| `feh` | Mean [Fe/H] | `−1` | No |
| `sig_feh` | Metallicity spread | `0.1` | No |
| `age_feh_corr` | Age-metallicity correlation coefficient | `−0.5` | No |
| **SFH (empirical_mdf, gaussian age)** | | | |
| `age` | Mean age (Gyr) | `5` | No |
| `sig_age` | Age spread (Gyr) | `1` | No |
| **SFH (empirical_mdf, exponential age)** | | | |
| `t0` | Onset age (Gyr) | `10` | **Yes** |
| `tau` | e-folding time (Gyr) | `1` | **Yes** |

---

## Advanced Usage

### Fixing and Freeing Parameters

By default, distance and extinction parameters are fixed at their initial values. Free them before calling `fit_cmd`:

```python
# Free the distance modulus and extinction
sw.params["dm"].set(value=18.5, bounds=[18.0, 19.0], fixed=False)
sw.params["av_logn_mu"].set(value=0.1, bounds=[0.02, 0.4], fixed=False)

# Fix the age and metallicity if known
sw.params["age"].set(value=10.0, fixed=True)
sw.params["feh"].set(value=-1.5, fixed=True)

# Rebuild the prior to reflect changes
sw.make_prior(sw.params)
```

### Grid-Based SFH

Pass a probability-weighted age–metallicity grid for complex, non-parametric SFHs:

```python
sfh_grid = {
    "mets":          np.linspace(-2.5, 0.0, 11),    # shape (M+1,)
    "ages":          np.linspace(1.0, 13.4, 14),    # shape (A+1,)
    "probabilities": weights_matrix,                 # shape (M*A,) or (M, A)
}

sw = StarWave(..., sfh_type="grid", sfh_grid=sfh_grid)
```

### Empirical Metallicity Distribution

Provide a tabulated [Fe/H] probability density and choose a parametric age model:

```python
# feh_dis: shape (N, 2) — column 0 is [Fe/H], column 1 is probability density
feh_dis = np.column_stack([feh_values, feh_weights])

sw = StarWave(
    ...,
    sfh_type = "empirical_mdf",
    feh_dis  = feh_dis,
    age_type = "gaussian",   # or "exponential"
)
```

### Color Correction

Apply an empirical spline correction to synthetic CMDs (e.g. to absorb systematic isochrone offsets):

```python
from scipy.interpolate import make_interp_spline

color_corr = make_interp_spline(reference_mags, color_offsets, k=3)

sw = StarWave(..., color_corr=color_corr)
```

### Custom Priors

Switch any free parameter from a uniform to a Gaussian prior:

```python
sw.params["slope"].set(
    distribution = "norm",
    dist_kwargs  = {"mean": -2.3, "sigma": 0.5},
    bounds       = [-4.0, -1.0],
    fixed        = False,
)
sw.make_prior(sw.params)
```

---

## Citation

If you use StarWave in your research, please cite:

```bibtex
@software{starwave,
  author  = {Ding, Keyi and Gennaro, Mario},
  title   = {StarWave: fitting the stellar birth function of resolved stellar
             populations with approximate Bayesian computation},
  url     = {https://github.com/<your-org>/starwave},
  year    = {2026},
}
```

---

## License

StarWave is released under the [MIT License](LICENSE).
