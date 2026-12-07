# External scientific validation against cluster_toolkit

This benchmark validates the theoretical galaxy–galaxy lensing
predictions of DSF against independent calculations from
cluster_toolkit and analytical NFW profiles implemented in CCL.

The benchmark does not modify DSF production code or introduce
additional runtime dependencies.

## NFW profile validation

The comparison uses isolated, untruncated NFW profiles with
the following configurations:

| Quantity | Values |
|---|---|
| Halo mass [Msun/h] | 1e12, 1e13, 1e14, 1e15 |
| Concentration | 3, 5, 8 |
| Omega_m | 0.25, 0.30, 0.35 |
| Mass definition | 200m |
| Scale factor | 1 |
| Projected radius [Mpc/h] | 0.01–100 |
| Pointwise radial samples | 200 |
| Logarithmic radial bins | 40 |
| Physical configurations | 36 |
| Distance convention | Comoving |

The benchmark compares:

- Three-dimensional NFW density.
- Projected surface mass density.
- Differential surface mass density.
- Area-weighted annular differential surface mass density.
- Fourier sampling and integration boundaries.
- Annular quadrature convergence.

## Scientific conventions

Halo masses are expressed in Msun/h, distances in Mpc/h,
three-dimensional densities in Msun h^2/Mpc^3, and projected
surface densities in Msun h/pc^2.

CCL quantities are converted from its native units before
comparison.

The analytical comparison considers both the native critical
density normalization of each package and a matched normalization.

The matched comparison accounts for the small difference between
the numerical critical density constants used by cluster_toolkit
and CCL.

The normalization adjustment is specific to this isolated NFW
benchmark and is not a general cosmological parameter correction.

Annular predictions use area weighting proportional to R dR.

## Reference generation

The independent cluster_toolkit reference is evaluated using
500, 1000, 2000 and 4000 radial samples.

The finest grid is retained as the reference.

Increasing the reference resolution from 2000 to 4000 samples
produces maximum fractional differences of approximately:

| Observable | Maximum fractional difference |
|---|---:|
| Pointwise DeltaSigma | 5.56e-11 |
| Annular DeltaSigma | 4.73e-8 |

These differences quantify reference grid convergence rather
than absolute numerical accuracy.

## Analytical validation

Maximum absolute fractional differences between cluster_toolkit
and analytical CCL predictions:

| Observable | Native normalization | Matched normalization |
|---|---:|---:|
| NFW density | 6.85e-6 | 7.00e-11 |
| Surface density | 6.10e-6 | 4.55e-9 |
| Pointwise DeltaSigma | 6.92e-6 | 4.33e-9 |
| Annular DeltaSigma | 6.92e-6 | 1.12e-8 |

The matched analytical comparison establishes numerical agreement
between the independent configuration-space calculations.

## DSF Fourier-space validation

DSF evaluates the differential surface mass density using its
Fourier-space projection machinery and the analytical Fourier
transform of the NFW profile supplied by CCL.

Tapering is disabled throughout.

The following table reports maximum absolute fractional
differences relative to cluster_toolkit across all 36 physical
configurations.

Annular results use eight-point Gauss-Legendre quadrature.

| k_min [h/Mpc] | k_max [h/Mpc] | N_k | Pointwise | Annular |
|---:|---:|---:|---:|---:|
| 1e-6 | 1e6 | 1000 | 4.933e-4 | 3.523e-4 |
| 1e-6 | 1e6 | 5000 | 2.013e-5 | 1.544e-5 |
| 1e-6 | 1e6 | 10000 | 5.029e-6 | 3.948e-6 |
| 1e-6 | 1e6 | 20000 | 1.907e-6 | 1.355e-6 |
| 1e-4 | 1e4 | 10000 | 8.187e-3 | 2.128e-3 |
| 1e-7 | 1e7 | 10000 | 6.834e-6 | 5.894e-6 |
| 1e-7 | 1e7 | 20000 | 1.711e-6 | 1.380e-6 |

The default DSF Fourier grid achieves agreement at approximately
five parts per million for pointwise predictions and four parts
per million for annular predictions.

The results support retaining the existing DSF Fourier projection
defaults for the tested NFW configurations.

## Annular quadrature convergence

For the default DSF Fourier grid:

| Gauss-Legendre order | Maximum fractional difference |
|---:|---:|
| 4 | 4.188e-6 |
| 8 | 3.948e-6 |
| 16 | 3.620e-6 |
| 32 | 3.563e-6 |

Increasing the quadrature order produces relatively small
improvements at fixed Fourier resolution.

## Performance

For the default Fourier grid and all 36 physical configurations:

| Operation | Runtime [s] |
|---|---:|
| Cosmology and Fourier profile setup | 0.362041 |
| Pointwise DSF projection | 0.033273 |
| Annular projection, order 8 | 0.032692 |

These are illustrative single-run timings rather than controlled
cross-package performance measurements.

## Reproduction

The validation environment used:

- DSF 1.2.0
- CCL 3.3.6
- NumPy 2.5.3
- Python 3.12.14
- cluster_toolkit revision
  7bbc4264012e6f1e9344c295e841bbcdba9bdb6a

The original cluster_toolkit installation was validated using
its upstream test suite, with all 51 tests passing.

### Using the saved reference

The saved reference allows the DSF and analytical comparisons
to be reproduced without installing cluster_toolkit.

From the DSF repository root:

    python benchmarks/external_validation/cluster_toolkit/benchmark_nfw_analytical.py
    python benchmarks/external_validation/cluster_toolkit/benchmark_nfw_dsf.py
    python benchmarks/external_validation/cluster_toolkit/plot_nfw_comparison.py

### Regenerating the independent reference

Install cluster_toolkit from the recorded Git revision in a
separate validation environment.

Its compiled extension requires a suitable C compiler and GSL.

    git clone https://github.com/tmcclintock/cluster_toolkit.git
    cd cluster_toolkit
    git checkout 7bbc4264012e6f1e9344c295e841bbcdba9bdb6a

    python -m pip install pytest-runner
    python -m pip install --no-build-isolation --no-deps .
    python -m pytest

Return to the DSF repository root and run:

    python benchmarks/external_validation/cluster_toolkit/generate_reference.py \
        --cluster-toolkit-repo /path/to/cluster_toolkit

Then rerun the analytical, DSF and plotting scripts.

The reference generator records the supplied checkout revision
and rejects tracked modifications.

The installed cluster_toolkit extension must have been built
from that checkout.

## Saved datasets

| Dataset | Contents |
|---|---|
| reference/nfw_profiles.npz | Independent cluster_toolkit predictions and reference convergence |
| reference/nfw_analytical_comparison.npz | Native and matched analytical CCL predictions and residuals |
| reference/nfw_dsf_comparison.npz | DSF predictions, residuals, Fourier settings and runtimes |

## Figures

- [Pointwise NFW profiles](figures/nfw_profiles.pdf)
- [Residuals across all configurations](figures/nfw_residuals.pdf)
- [Annular NFW profiles](figures/nfw_annular.pdf)
- [Numerical convergence](figures/nfw_convergence.pdf)

## Limitations

The benchmark validates isolated, untruncated NFW profiles at
a single scale factor.

It does not validate realistic galaxy populations, halo exclusion,
halo occupation distributions, redshift stacking, observational
estimators or covariance predictions.

An exploratory Fourier grid spanning 1e-8 to 1e8 h/Mpc produced
non-positive CCL Fourier NFW values during spectrum construction.

The precise origin of this failure was not established.

These configurations were excluded from the completed comparison,
without clipping or modifying the Fourier profile values.

## References

- cluster_toolkit:
  https://cluster-toolkit.readthedocs.io/
- Projected density profiles:
  https://cluster-toolkit.readthedocs.io/en/latest/source/projected_density_profiles.html
- Core Cosmology Library:
  https://ccl.readthedocs.io/
