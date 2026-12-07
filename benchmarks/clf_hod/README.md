# Cacciato CLF–HOD benchmarks

This directory contains scientific validation benchmarks for the Cacciato
conditional luminosity function (CLF) halo occupation model implemented
in DSF.

The implementation uses LFKit to evaluate the central and satellite
conditional luminosity functions and CCL to calculate halo-model power
spectra. DSF projects the galaxy–matter power spectrum into the excess
surface density, DeltaSigma.

The objective is to validate the CLF–HOD implementation within the CCL
halo-model framework, rather than reproduce the complete cosmological
analysis of Cacciato et al. (2013).

## References

- [van den Bosch et al. (2013), Paper I: Theoretical framework](https://arxiv.org/abs/1206.6890)
- [More et al. (2013), Paper II: Fisher matrix analysis](https://arxiv.org/abs/1207.0004)
- [Cacciato et al. (2013), Paper III: Cosmological constraints](https://arxiv.org/abs/1207.0503)
- [Mandelbaum et al. (2006), Galaxy halo masses and satellite fractions](https://arxiv.org/abs/astro-ph/0511164)
- [Mandelbaum observational data](https://github.com/rmandelb/mandelbaum-data)
- [CCL](https://github.com/LSSTDESC/CCL)
- [LFKit](https://github.com/cosmology-kit/lfkit)

## Reference configuration

The benchmarks adopt the published posterior median cosmological
and CLF parameters from Cacciato et al. (2013).

### Cosmology

| Parameter | Value |
|---|---:|
| Omega_m | 0.278 |
| Omega_b h^2 | 0.02279 |
| h | 0.739 |
| sigma8 | 0.763 |
| n_s | 0.978 |

The cosmology uses the Eisenstein–Hu transfer function and the
CCL Halofit nonlinear matter spectrum configuration.

The native CCL halo-model two-halo term uses the linear matter
power spectrum.

### CLF parameters

| Parameter | Value |
|---|---:|
| log_m1 | 11.24 |
| log_l0 | 9.95 |
| gamma1 | 3.18 |
| gamma2 | 0.245 |
| sigma_c | 0.157 |
| alpha_s | -1.18 |
| b0 | -1.17 |
| b1 | 1.53 |
| b2 | -0.217 |
| luminosity_fraction | 0.562 |
| m_reference | 4.76 |

### Halo model

The baseline configuration uses:

- Halo mass definition: 200m.
- Halo mass function: Tinker et al. (2010).
- Halo bias: Tinker et al. (2010).
- Halo concentration: Duffy et al. (2008).
- Matter profile: truncated NFW.
- Satellite profile: unbiased truncated NFW.
- Central occupation: luminosity-selected central CLF integral.
- Satellite occupation: luminosity-selected satellite CLF integral.
- Satellite statistics: Poisson.
- Central and satellite occupations: independent.
- Halo-model integration and normalization: native CCL.

### Units

- CCL halo masses are expressed in physical solar masses.
- CLF halo masses are expressed in h^-1 solar masses.
- CLF luminosities are expressed in h^-2 solar luminosities.
- Absolute magnitudes follow the adopted SDSS r-band convention.
- The solar reference magnitude is 4.76.
- CCL wavenumbers are expressed in Mpc^-1.
- Benchmark wavenumbers are generally expressed in h/Mpc.
- Projected separations are comoving, in Mpc/h.
- Excess surface densities are comoving, in h solar masses/pc^2.
- Galaxy number densities are expressed in h^3/Mpc^3.

### Luminosity samples

| Sample | Bright magnitude | Faint magnitude | Redshift |
|---|---:|---:|---:|
| L2 | -19.0 | -18.0 | 0.047 |
| L3 | -20.0 | -19.0 | 0.071 |
| L4 | -21.0 | -20.0 | 0.100 |
| L5faint | -21.5 | -21.0 | 0.140 |
| L5bright | -22.0 | -21.5 | 0.170 |
| L6faint | -22.5 | -22.0 | 0.200 |

## Benchmark overview

| Script | Purpose |
|---|---|
| `benchmark_clf.py` | Independent validation of the published CLF equations |
| `benchmark_occupation.py` | Independent validation of central and satellite occupations |
| `benchmark_population.py` | Galaxy number densities, satellite fractions, effective masses and bias |
| `benchmark_halo_ingredients.py` | Independent validation of CCL halo ingredients |
| `benchmark_independent_halo_model.py` | Independent numerical assembly of halo-model spectra |
| `benchmark_power_spectrum.py` | Central/satellite decomposition and DSF–CCL consistency |
| `benchmark_delta_sigma.py` | Independent numerical validation of the DeltaSigma projection |
| `benchmark_convergence.py` | Mass integration and Fourier-grid convergence |
| `benchmark_taper_convergence.py` | Fourier taper sensitivity and convergence |
| `benchmark_mass_function_normalization.py` | CCL and Cacciato mass-function normalization |
| `benchmark_halo_prescriptions.py` | Observable sensitivity to mass-function and halo-bias prescriptions |
| `benchmark_mandelbaum.py` | Observational comparison and concentration sensitivity |

## 1. Conditional luminosity functions

The central and satellite CLFs are compared against independent
implementations of the published Cacciato equations.

The comparison covers five halo masses between 10^11 and 10^15
h^-1 solar masses and 1000 absolute magnitudes.

| Component | Maximum relative difference |
|---|---:|
| Central CLF | 1.78e-13 |
| Satellite CLF | 4.85e-13 |

The LFKit implementation agrees with the independent reference
calculations to numerical precision.

![CLF comparison](figures/clf_comparison.png)

## 2. Halo occupations

Central and satellite occupations are obtained by integrating the
corresponding CLFs over finite luminosity selections.

The benchmark compares magnitude-space integration against independent
luminosity-space integration for six luminosity samples and 300 halo
masses.

| Component | Maximum relative difference | Maximum absolute difference |
|---|---:|---:|
| Central occupation | 6.81e-5 | 9.35e-7 |
| Satellite occupation | 7.48e-5 | 2.06e-6 |

The default CLF integration uses 512 magnitude samples.

Additional analytical and numerical integration benchmarks are
maintained in LFKit.

![Occupation comparison](figures/occupation_comparison.png)

## 3. Galaxy populations

The CLF-derived occupations are integrated over the halo mass function
to obtain:

- Central, satellite and total galaxy number densities.
- Satellite fractions.
- Effective halo masses.
- Large-scale galaxy bias.
- Galaxy luminosity functions.
- Characteristic central galaxy luminosities.

Across the six luminosity samples, the satellite fraction decreases
from approximately 0.297 to 0.038, while the galaxy bias increases
from approximately 1.026 to 2.271.

The effective halo mass increases from approximately 1.43e13 to
7.43e13 h^-1 solar masses.

These trends are consistent with the expected luminosity dependence
of the adopted CLF model.

![Population comparison](figures/population_comparison.png)

## 4. Independent halo ingredient validation

The native CCL halo ingredients are compared against independent
implementations of their defining equations.

The mass-function reference uses CCL's mass variance with independent
finite-difference derivatives. The Fourier-space NFW reference uses
direct numerical integration.

| Ingredient | Maximum relative difference |
|---|---:|
| Tinker10 mass function | 1.14e-8 |
| Mass-variance derivative convergence | 8.55e-9 |
| Tinker10 halo bias | 1.51e-12 |
| Duffy08 concentration | 2.22e-16 |
| Halo radius | 2.88e-13 |
| Matter NFW Fourier profile | 4.03e-12 |
| Satellite NFW Fourier profile | 4.03e-12 |

These comparisons validate the numerical implementation of the adopted
halo prescriptions, rather than their physical accuracy.

![Halo ingredients](figures/halo_ingredients_comparison.png)

![Halo profiles](figures/halo_profiles_comparison.png)

## 5. Independent halo-model integration

The one-halo and two-halo galaxy–matter and galaxy–galaxy power spectra
are independently assembled using SciPy mass integration.

The reference calculation shares the validated CCL halo ingredients,
linear matter power spectrum and CLF occupations, but does not use
CCL's halo-model spectrum assembly.

| Quantity | Maximum relative difference |
|---|---:|
| Galaxy–matter one-halo spectrum | 4.44e-16 |
| Galaxy–matter two-halo spectrum | 4.44e-16 |
| Total galaxy–matter spectrum | 6.66e-16 |
| Galaxy–galaxy one-halo spectrum | 6.66e-16 |
| Galaxy–galaxy two-halo spectrum | 8.88e-16 |
| Total galaxy–galaxy spectrum | 8.88e-16 |
| Large-scale galaxy bias | 4.47e-12 |

The population statistics agree to numerical precision.

### Halo normalization

The independent calculation reproduces CCL's low-mass normalization
corrections for the matter and bias-weighted mass integrals.

Before applying these corrections, the finite mass integration gives
matter normalization values of approximately 0.600–0.606 and
bias-weighted normalization values of approximately 0.754.

Omitting the corrections changes the total galaxy–matter power
spectrum by up to 24.4% over the tested wavenumber range.

The two-halo galaxy–matter contribution is particularly sensitive
to these corrections.

### Mass integration convergence

The following values give the maximum relative differences across
all six samples and tested spectrum components, relative to a
high-resolution trapezoidal reference.

| Mass samples | Maximum relative difference |
|---:|---:|
| 128 | 6.92e-3 |
| 256 | 2.27e-3 |
| 512 | 1.25e-4 |
| 1024 | 7.24e-10 |

These results apply to the adopted mass interval and reference
configuration.

![Independent halo model](figures/independent_halo_model.png)

![Halo normalization](figures/halo_normalization_corrections.png)

## 6. Power-spectrum decomposition

The galaxy–matter power spectrum is decomposed into central and
satellite contributions, each containing one-halo and two-halo terms.

The sum of the individual contributions reproduces the native CCL
galaxy–matter spectrum.

| Comparison | Maximum relative difference |
|---|---:|
| Component sum versus CCL | 1.11e-15 |
| DSF Model versus CCL | 9.10e-15 |

The large-scale two-halo spectrum also recovers the expected
galaxy-bias normalization.

![Power-spectrum comparison](figures/power_spectrum_comparison.png)

## 7. Excess surface density

The DSF FFTLog projection is compared against direct numerical
integration of the corresponding second-order Bessel transform.

| Comparison | Maximum relative difference |
|---|---:|
| Direct quadrature convergence | 2.22e-4 |
| FFTLog versus direct quadrature | 5.67e-4 |

Both calculations use untapered spectra.
The direct quadrature reference extends to 1e4 h/Mpc,
while the FFTLog projection extends to 1e6 h/Mpc.
The comparison therefore includes finite Fourier-boundary effects.

The Projection and DataVector interfaces also agree within the
specified numerical tolerance.

The sum of the central and satellite one-halo and two-halo
contributions reproduces the total projected signal.

![Excess surface density](figures/delta_sigma_comparison.png)

## 8. Numerical convergence

The numerical convergence benchmark investigates halo mass integration,
Fourier-grid extent, Fourier sampling and FFTLog offsets.

### Mass integration

Maximum relative differences in DeltaSigma with respect to the
1024-point mass integration reference:

| Mass samples | Maximum difference |
|---:|---:|
| 128 | 0.127980% |
| 256 | 0.041351% |
| 512 | 0.012560% |

### Fourier sampling

Maximum relative differences in DeltaSigma with respect to the
16384-point Fourier-grid reference:

| Fourier samples | Maximum difference |
|---:|---:|
| 2048 | 0.021775% |
| 4096 | 0.008499% |
| 8192 | 0.003565% |

### Fourier-grid extent

| Maximum wavenumber [h/Mpc] | Maximum difference |
|---:|---:|
| 1e3 | 0.088228% |
| 1e4 | 0.003351% |
| 1e5 | 0.004465% |

The reference maximum wavenumber is 1e6 h/Mpc.

The taper interval changes with the upper Fourier boundary in
this comparison.

These are finite-resolution convergence tests, not absolute
numerical error estimates.

![Numerical convergence](figures/convergence.png)

## 9. Fourier taper sensitivity

Fourier tapering suppresses numerical ringing but can also suppress
physical small-scale power when the taper begins too early.

The benchmark compares optional taper configurations against
the highest-resolution untapered reference.

| Taper configuration | Maximum DeltaSigma difference |
|---|---:|
| Grid-relative | 0.000019% |
| 10–100 h/Mpc | 40.170044% |
| 1000–10000 h/Mpc | 0.003221% |

DSF disables tapering by default.
When explicitly enabled without custom limits, tapering is
restricted to the boundaries of the supplied Fourier grid.

The grid-relative taper preserves the projected signal for
the tested configurations, while the 10–100 h/Mpc taper
substantially suppresses small-scale power.

The small-scale observational benchmark explicitly uses an extended
taper between 1000 and 10000 h/Mpc.

Tapering should be selected consistently with the projected radial
range and the available Fourier-space model.

![Taper convergence](figures/taper_convergence.png)

## 10. Mass-function normalization

The mass-function normalization benchmark compares:

- Native CCL Tinker10 normalization.
- CCL Tinker10 with redshift-dependent normalization.
- The bias-weighted normalization described in Cacciato Paper I.

At redshift 0.2, the corresponding bias-weighted peak-height
integrals, evaluated using the Cacciato bias relation, are:

| Prescription | Bias-weighted integral |
|---|---:|
| Native CCL default | 1.034582 |
| CCL redshift-dependent normalization | 1.002913 |
| Cacciato normalization | 1.000000 |

The Cacciato normalization enforces the bias-weighted integral
constraint by construction.

The benchmark also compares the collapse thresholds used in
the different prescriptions.

![Mass-function normalization](figures/mass_function_normalization.png)

![Normalization and bias](figures/normalization_and_bias_comparison.png)

## 11. Halo prescription sensitivity

Five configurations isolate the effects of changing the mass-function
normalization, collapse threshold and halo-bias prescription.

| Configuration | Description |
|---|---|
| A | Native CCL Tinker10 mass function and halo bias |
| B | CCL redshift-dependent mass-function normalization |
| C | Cacciato mass-function normalization |
| D | Cacciato normalization and collapse threshold |
| E | Cacciato normalization, collapse threshold and halo bias |

All other physical and numerical settings remain fixed.

| Comparison | Maximum DeltaSigma difference |
|---|---:|
| A to B | 0.012795% |
| B to C | 0.001161% |
| C to D | 1.382264% |
| D to E | 0.143903% |
| A to E | 1.272006% |

The combined changes in mass-function and halo-bias prescriptions
produce relatively small changes in the projected galaxy–matter
signal for these samples.

The corresponding maximum differences in the total galaxy–matter
and galaxy–galaxy spectra between A and E are approximately 1.32%
and 4.14%, respectively.

These results do not establish that the same sensitivity applies
to other galaxy selections or covariance calculations.

## 12. Mandelbaum observational comparison

The predicted excess surface density is compared with publicly
available measurements from Mandelbaum et al. (2006).

The early- and late-type measurements are combined using inverse
variance weighting, assuming independent errors.

The comparison uses six luminosity samples and twelve radial
measurements per sample between 0.04 and 2 Mpc/h.

No parameters are fitted to these measurements.

### Baseline results

| Sample | Measurements | Diagonal chi2 | chi2/N |
|---|---:|---:|---:|
| L2 | 12 | 26.5571 | 2.2131 |
| L3 | 12 | 9.5063 | 0.7922 |
| L4 | 12 | 37.5333 | 3.1278 |
| L5faint | 12 | 36.1721 | 3.0143 |
| L5bright | 12 | 25.1831 | 2.0986 |
| L6faint | 12 | 18.0980 | 1.5082 |
| Total | 72 | 153.0499 | 2.1257 |

The predictions reproduce the general amplitude, radial dependence
and luminosity dependence of the measured signal.

The remaining residuals indicate imperfect observational agreement.

The diagonal chi2 is a descriptive comparison statistic rather
than the result of a fitted likelihood analysis.

![Mandelbaum comparison](figures/mandelbaum_comparison.png)

![Mandelbaum residuals](figures/mandelbaum_residuals.png)

### Concentration sensitivity

The Duffy08 concentration relation is rescaled by a factor
of (1 + eta), keeping all other model parameters fixed.

| eta | Diagonal chi2 | chi2/N | Maximum DeltaSigma change |
|---:|---:|---:|---:|
| -0.20 | 128.6345 | 1.7866 | 22.5605% |
| -0.10 | 135.2132 | 1.8780 | 11.4163% |
| -0.04 | 144.6649 | 2.0092 | 4.5964% |
| 0.00 | 153.0499 | 2.1257 | 0.0000% |
| +0.10 | 180.6765 | 2.5094 | 11.6468% |
| +0.20 | 216.8893 | 3.0124 | 23.4880% |

The concentration sensitivity increases towards the brighter
luminosity samples.

Reducing the concentration improves the combined observational
comparison, although individual samples respond differently.

This is a physical sensitivity investigation, not a parameter fit
or a reproduction of the Macciò concentration prescription.

The unmodified Duffy08 relation remains the reference configuration.

## Scientific conclusions

The benchmarks establish numerical consistency of the following
components for the tested configurations:

- Published Cacciato central and satellite CLF equations.
- LFKit conditional luminosity integration.
- CLF-derived halo occupations.
- Native CCL halo ingredients.
- Halo-model integration and normalization.
- Galaxy–matter and galaxy–galaxy power spectra.
- DSF excess surface density projection.

With suitable numerical settings, the investigated numerical
differences in DeltaSigma are substantially smaller than the
physical sensitivity to halo concentration.

The observational comparison provides an additional plausibility
check using measured galaxy–galaxy lensing signals.

## Limitations

The DSF implementation is a Cacciato-style CLF–HOD model within
the CCL halo-model framework.

It is not an exact reproduction of the complete Cacciato et al.
(2013) analysis.

In particular:

- The baseline uses Duffy08 rather than Macciò concentrations.
- The native CCL two-halo term uses linear matter power.
- The original scale-dependent halo bias is not implemented.
- The original halo exclusion prescription is not implemented.
- Published marginal posterior medians are not necessarily a
  joint maximum-likelihood parameter configuration.
- The reconstructed Mandelbaum measurements are not the original
  observational data vector used by Cacciato et al.
- The observational reconstruction assumes independent errors.
- Each luminosity sample is evaluated at a representative redshift.
- Predictions are evaluated at the reported radial positions
  rather than through the original measurement estimator.
- Numerical convergence is established over finite tested
  mass, Fourier and radial ranges.
- The independent halo-model assembly shares CCL ingredients
  and therefore is not a fully independent cosmology calculation.
- Direct external comparison against the original Cacciato
  implementation remains outstanding.

The benchmarks do not establish the observational accuracy of
the model for arbitrary galaxy samples or survey selections.

## Reproducing the benchmarks

Run the benchmarks from the DSF repository root using an environment
containing DSF, LFKit, CCL, NumPy, SciPy and Matplotlib.

The reference validation used LFKit 1.1.0 and CCL 3.3.6.

### Analytical and numerical benchmarks

```bash
for benchmark in \
    clf \
    occupation \
    population \
    halo_ingredients \
    independent_halo_model \
    power_spectrum \
    delta_sigma \
    convergence \
    taper_convergence \
    mass_function_normalization
do
    python -u "benchmarks/clf_hod/benchmark_${benchmark}.py" || break
done
```

### Observational data

```bash
git clone https://github.com/rmandelb/mandelbaum-data.git \
    /tmp/mandelbaum-data

git -C /tmp/mandelbaum-data checkout \
    8f624d4b0953a1fe4b32a112b4972d370171ec76
```

### Baseline observational comparison

```bash
python -u benchmarks/clf_hod/benchmark_mandelbaum.py \
    --data-dir /tmp/mandelbaum-data
```

### Concentration sensitivity

```bash
for eta in -0.2 -0.1 -0.04 0 0.1 0.2; do
    python -u benchmarks/clf_hod/benchmark_mandelbaum.py \
        --data-dir /tmp/mandelbaum-data \
        --eta "$eta" || break
done
```

### Halo prescription sensitivity

```bash
for prescription in A B C D E; do
    python -u benchmarks/clf_hod/benchmark_halo_prescriptions.py \
        --data-dir /tmp/mandelbaum-data \
        --prescription "$prescription" || break
done
```

Generated figures and numerical tables are written to the
`figures/` directory.

The concentration and halo prescription sensitivity calculations
write their results to separate subdirectories to preserve the
baseline predictions.
