# DSF–OnePower scientific validation

This benchmark compares DSF's halo-model predictions against OnePower,
the halo-model backend used by the CosmoSIS standard library.

The comparison covers the Zheng HOD and Cacciato conditional luminosity
function models at redshifts 0, 0.25, 0.5, and 1.

## Scope

- Central and satellite galaxy occupation functions.
- Central and satellite galaxy number densities.
- Galaxy–matter power spectra.
- Galaxy–galaxy power spectra.
- Pointwise and annular excess surface density.

Three configurations are considered:

- Native: default halo-model prescriptions.
- Normalized: CCL Tinker10 with all-redshift normalization.
- Matched concentration: all-redshift normalization and the relaxed
  Duffy08 concentration prescription used by OnePower.

## Scientific findings

The Zheng occupation functions agree to numerical precision.
The Cacciato central and satellite occupations agree to within
0.029% and 0.0024%, respectively.

The default Duffy08 concentration prescriptions differ between
CCL and OnePower. CCL uses the full halo sample, whereas OnePower
uses the relaxed halo sample.

Matching the concentration prescription substantially improves
the agreement between the predicted galaxy–matter power spectra
and excess surface densities.

### Tinker10 mass function

The RMS fractional differences relative to OnePower are:

| Redshift | Native CCL | All-z CCL | Mass variance |
| --- | ---: | ---: | ---: |
| 0.00 | 2.334% | 2.334% | 0.1752% |
| 0.25 | 6.965% | 3.730% | 0.1751% |
| 0.50 | 12.720% | 5.509% | 0.1752% |
| 1.00 | 24.543% | 9.459% | 0.1752% |

The growth factors agree to better than 0.0002%.
The maximum fractional difference in the mass variance is below 0.461%.

The mass-function normalization convention explains a substantial
part of the redshift-dependent discrepancy.
CCL and hmf implement the all-redshift normalization differently.
The remaining mass-function discrepancies have not been fully isolated.

### Matched-concentration results

RMS fractional differences relative to OnePower:

| Observable | Zheng | Cacciato |
| --- | ---: | ---: |
| Total galaxy–matter power | 0.579% | 0.614% |
| Total galaxy–galaxy power | 2.359% | 1.984% |
| Excess surface density | 0.627% | 0.597% |

Large fractional residuals remain in individual two-halo contributions,
particularly where those contributions become small.

## Limitations

This is a comparison against the OnePower halo-model backend,
not an end-to-end CosmoSIS pipeline validation.

The excess surface density comparison tests the propagation of
independently calculated halo-model spectra into the observable.
It does not constitute an independent validation of the projection
algorithm itself.

Runtime measurements are illustrative rather than controlled
performance benchmarks.

No changes to DSF's production modelling prescriptions are required
by the results of this comparison.

## Reproduction

Validation environment:

- DSF 1.2.0
- CCL 3.3.6
- OnePower 1.0.0
- LFKit 1.1.0
- hmf 3.7.2
- halomod 2.2.3

Generate the reference data:

    python benchmarks/external_validation/onepower/benchmark_halo_model.py

Regenerate the figures and numerical summary:

    python benchmarks/external_validation/onepower/plot_halo_model_validation.py

The external validation dependencies are not DSF runtime dependencies.
