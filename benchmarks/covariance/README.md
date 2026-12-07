# Covariance benchmarks

Benchmarks for the DSF Delta Sigma covariance calculation.

These scripts compare DSF covariance predictions against legacy or reference implementations.

## Compare to legacy code

### One lens / source bin pair:

We compare the covariance output from the legacy code from Dani Leonard et al. with the dsf covariance builder, using a single bin for DESI LRGs and the highest-z bin of sources in an LSST Year 1 set up with 5 equipopulated photometric bins. 

To run the benchmark, just run `python benchmark_covariance_scripy.py`. This will do a number of checks (see script for details), output the fractional difference in the diagonal elements between the dsf and legacy implementations, and tell you if the benchmark passed or not, and if not, why.

`generate_dNdz_for_legacy.py` generates the redshift distributions that are fed into the legacy code to produce the covariance.

`dNdz_source_LSSTY1Bin5.dat` contains (z, dNdz) for the sources

`dNdz_lens_DESI_LRG_1bin.dat` contains (z, dNdz) for the lenses

`rp_bin_edges.dat` contains the edges of the projected radial bins, in Mpc/h.

`rp_bin_centres.dat` contains the centres of the projected radial bins, in Mpc/h.

`cov_gmgm_LSSTY1Bin5_DESILRG_legacy.dat` contains the covariance of Delta Sigma gm from the legacy code, using projected radial bins defined by rp_bin_edges/centres, in units `Msun^2 h^2 / pc^4`.

`cov_gggg_LSSTY1Bin5_DESILRG_legacy.dat` contains the covariance of Delta Sigma gg from the legacy code, using projected radial bins defined by rp_bin_edges/centres, in units `Msun^2 h^2 / pc^4`.

`cov_gmgg_LSSTY1Bin5_DESILRG_legacy.dat` contains the cross-covariance of Delta Sigma gm x Delta Sigma gg from the legacy code, using projected radial bins defined by rp_bin_edges/centres, in units `Msun^2 h^2 / pc^4`.

`cov_joint_LSSTY1Bin5_DESILRG_legacy.dat` contains the joint covariance of Delta Sigma gm x gm, gm x gg, and gg x gg from the legacy code, using projected radial bins defined by rp_bin_edges/centres, in units `Msun^2 h^2 / pc^4`.

`vol_LSSTY1Bin5_DESILRG_legacy.dat` contains the volume associated with the lens sample in the legacy implementation, in units `Mpc/h`. Note this volume is different than dsf volume due to a change in approximation choice.

`shape_noise_LSSTY1Bin5_DESILRG_legacy.dat` contains the projected shape noise term in the legacy implementation, in units `h^2 / Mpc^2`.

`shot_noise_LSSTY1Bin5_DESILRG_legacy.dat` contains the projected shot noise term in the legacy implementation, in units `(Mpc / h)^3`.

## Untapered covariance convergence

Run the benchmark:

```bash
python benchmarks/covariance/benchmark_taper_convergence.py
```

Reuse saved covariance matrices:

```bash
python benchmarks/covariance/benchmark_taper_convergence.py --reuse
```

The benchmark investigates Fourier sampling, Fourier boundaries
and radial weighting for DESI LRG and LSST Y1 tomography.

Increasing Fourier sampling from 5000 to 10000 points changes
diagonal uncertainties by less than 1e-6 in relative terms.

Increasing k_max from 30 to 60 h/Mpc produces the following
maximum relative differences in diagonal uncertainties:

| Radial weighting | GM | GG |
|---|---:|---:|
| Gradient | 7.15% | 6.74% |
| Voronoi | 3.03% | 2.92% |

All five covariance configurations are finite, symmetric
and positive semidefinite.

![Radial weighting convergence](figures/covariance_radial_weight_convergence.png)

These results demonstrate sensitivity to Fourier boundaries
and radial discretization, particularly at small separations.
They do not establish absolute numerical convergence.

Further investigation is tracked separately.

## Analytical annular covariance convergence

The covariance implementation supports direct analytical
annular Bessel kernels for orders zero and two.

Constant pure-noise contributions are separated from the
scale-dependent spectral products and integrated exactly over
the full, untapered Fourier domain.

Both improvements are enabled by default for supported
covariance projections.

### Reproducing the convergence benchmarks

Run the standard convergence benchmark from the repository root:

    python benchmarks/covariance/benchmark_covariance_convergence.py

Include additional Fourier sampling and lower-boundary tests:

    python benchmarks/covariance/benchmark_covariance_convergence.py --extended

Reuse saved covariance matrices:

    python benchmarks/covariance/benchmark_covariance_convergence.py --reuse

The benchmark uses DESI LRG lenses and the highest-redshift
LSST Year 1 source bin, with 19 projected radial bins spanning
1 to 100 Mpc/h.

### Fourier-boundary convergence

Increasing k_max from 30 to 60 h/Mpc gives the following
maximum relative changes in diagonal uncertainties:

| Method | GM | GG |
|---|---:|---:|
| Numerical gradient averaging | 7.155% | 6.739% |
| Numerical Voronoi averaging | 3.030% | 2.922% |
| Analytical annular averaging | 2.482% | 2.388% |
| Analytical averaging and exact noise | 0.001516% | 0.002395% |

Analytical annular averaging removes the radial discretization
error, while exact pure-noise integration removes the slow
Fourier-boundary convergence of constant noise contributions.

All tested covariance configurations are finite, symmetric,
and positive definite.

### Combined numerical convergence

The efficient configuration uses:

- k_min = 1e-3 h/Mpc
- k_max = 30 h/Mpc
- 5000 input power-spectrum samples

The higher-resolution reference uses:

- k_min = 3e-4 h/Mpc
- k_max = 100 h/Mpc
- 20000 input power-spectrum samples

The maximum relative differences in diagonal uncertainties
are 0.001601% for GM and 0.002528% for GG.

The relative Frobenius difference of the joint covariance
matrix is 4.40e-5.

These results demonstrate numerical convergence relative to
the higher-resolution reference for the tested survey
configuration and physical model.

They do not establish universal Fourier boundaries for
arbitrary power spectra, tomography, or radial bins.

### Performance

Run the independent-process performance benchmark:

    python benchmarks/covariance/benchmark_covariance_performance.py \
        --runs 3 --repeats 3

The benchmark compares numerical gradient and Voronoi
averaging, analytical annular averaging, and analytical
annular averaging with exact pure-noise integration.

The following results are median measurements from three runs
with single-threaded BLAS settings.

| Metric | Gradient | Voronoi | Annular | Analytical |
|---|---:|---:|---:|---:|
| Initialization (s) | 0.264 | 0.264 | 0.264 | 0.263 |
| Cold covariance (s) | 10.701 | 10.698 | 1.105 | 1.105 |
| Warm covariance (s) | 2.571 | 2.566 | 0.191 | 0.192 |
| Total cold runtime (s) | 10.968 | 10.962 | 1.368 | 1.369 |
| Peak RSS (MiB) | 1093.81 | 1094.05 | 321.77 | 322.86 |
| Pointwise kernel storage (MiB) | 392.63 | 392.63 | 0 | 0 |
| Annular kernel storage (MiB) | 0 | 0 | 7.13 | 7.13 |

Relative to numerical Voronoi averaging, the analytical
implementation achieves approximately:

- 8 times faster total cold execution.
- 13 times faster repeated covariance evaluations.
- 70% lower peak process memory.
- 98% lower Bessel kernel storage.

The performance measurements are hardware-dependent and
compare the numerical and analytical paths within the same
implementation.

### Numerical compatibility

The previous numerical radial averaging and finite-wavenumber
noise integration remain available through the covariance
Hankel configuration:

    hankel_config = {
        "analytical_binning": False,
        "analytical_noise": False,
        "radial_weight_method": "voronoi",
    }

Analytical annular averaging can also be used independently
of exact noise integration by setting analytical_noise=False.

Exact pure-noise integration is not applied to explicitly
tapered noise projections.

### Saved results

The covariance matrices, convergence diagnostics, and
performance measurements are stored in figures/convergence/.

The numerical convergence results should be interpreted
separately from the physical approximations of the Gaussian
covariance model.
