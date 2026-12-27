# Changelog

All notable changes to DSF are documented here.

## [Unreleased]

## [1.3.0] - 2026-12-26

### Changed
- Optimized critical surface density calculations for flat cosmologies
  by reusing angular diameter distances (#110).
- Accelerated source-averaged inverse critical surface density calculations
  using one-dimensional summations for flat cosmologies (#110).
- Reduced lensing-window interpolation costs by excluding lens redshifts
  with zero weight (#110).
- Optimized annular Bessel kernels using specialized SciPy functions
  and shared bin-edge evaluations (#110).
- Automated citation version synchronization during version bumps.
- Migrated lens-source bin selection to the Binny 2.6 analysis API.
- Raised the minimum Binny version to 2.6.0.
- Adopted the official DESI DR1 LRG SGC redshift distribution and tabulated population statistics as the default lens sample.
- Dropped Python 3.10 support and added Python 3.13 and 3.14 support.

### Fixed
- Resolved tomography import failures with recent Binny releases.

## [1.2.1] - 2026-12-07

### Added
- External scientific validation benchmarks against cluster_toolkit
  and OnePower (#102).
- Regression tests for concentration consistency in combined
  baryonic HOD and NLA models (#103).
- Independent quadrature regression tests for magnification shear (#109).

### Changed
- Improved source docstrings, type annotations, and scientific
  terminology throughout the package (#106).
- Standardized external validation figures to PNG format (#108).
- Added conda-forge installation instructions (#88).
- Improved magnification convergence benchmarks and multipole
  sampling defaults (#109).

### Fixed
- Resolved the population reference Hubble parameter from the supplied
  cosmology when no explicit reference value is provided (#105).
- Suppressed FFTLog boundary ringing in magnification shear projections
  using zero padding and an optimized transform offset (#107).

## [1.2.0] - 2026-12-07

### Added
- Analytical annular Bessel kernels for orders zero and two.
- Exact integration of constant pure-noise covariance contributions.
- Configurable analytical radial averaging and noise integration.
- Covariance convergence and performance benchmarks.
- Independent scientific regression tests for analytical covariance projections.

### Changed
- Enabled analytical annular averaging and exact pure-noise integration
  by default for supported covariance projections.
- Constructed pointwise Bessel kernels lazily to reduce memory consumption.
- Cached analytical annular kernels for repeated covariance calculations.
- Retained numerical radial averaging and finite-range noise integration
  for compatibility.
- Expanded covariance and Hankel-transform theory and examples.

### Fixed
- Small-scale covariance sensitivity to Fourier truncation and numerical
  radial discretization (#98).

## [1.1.1] - 2026-12-07

### Fixed
- Disabled spectrum tapering by default to prevent suppression of
  physically meaningful small-scale power (#97).
- Replaced hardcoded taper thresholds with grid-relative boundaries.
- Unified tapering across data-vector and covariance calculations.

### Changed
- Improved CLF-HOD projection and numerical convergence benchmarks.
- Added untapered covariance convergence benchmarks.
- Updated tapering documentation and regression tests.

## [1.1.0] - 2026-12-06

### Added
- Cacciato-style conditional luminosity function and halo occupation modelling
  through `HaloProfileCacciato`.
- Luminosity-selected galaxy-matter and galaxy-galaxy power spectra.
- CLF-HOD excess surface density predictions and Fisher and DALI forecasts.
- Comprehensive CLF-HOD scientific validation and numerical convergence benchmarks.
- Configurable Hankel-transform tapering in `Projection`, `DataVector`, and `Forecast`.

### Changed
- Added LFKit >= 1.1.0 as a direct runtime dependency.
- Expanded physical modelling examples and scientific visualizations.
- Unified standard HOD and CLF-HOD forecasting documentation.
- Expanded mathematical documentation, unit conventions, and API references.

## [1.0.1] - 2026-12-06

### Fixed
- Exposed the installed package version through `dsf.__version__` (#87).

## [1.0.0] - 2026-12-06

### Added
- Unified physical modelling interface through `Model`.
- Public `HankelTransform` interface with multiple numerical backends.
- DSF plotting style, color palette, and colormap utilities.
- Redshift-dependent and tomographic physical model parameters.
- Pair-weighted theoretical excess surface density predictions.
- Reference-cosmology geometry and radial-coordinate remapping.
- Tomographic intrinsic alignment and lens magnification modelling.
- Optional pair-weighted shape-noise normalization.
- Population statistics and survey-volume calculations.
- Scientific regression and numerical convergence benchmarks.
- Dedicated modelling examples and expanded mathematical documentation.

### Changed
- Reorganized the public API around `Model`, `Tomography`, `Projection`,
  `DataVector`, `Covariance`, `Forecast`, and `HankelTransform`.
- Updated the minimum supported Binny version to `2.3.1`.
- Exposed redshift-distribution and tomographic binning utilities through DSF.
- Centralized critical surface density and lensing geometry calculations.
- Standardized comoving units and reference little-h conventions.
- Delegated physical modelling to `Model` and `DataVector`.
- Simplified `Forecast` to consume theoretical predictions and covariance
  matrices and delegate statistical calculations to DerivKit.
- Separated scientific convergence benchmarks from unit tests.
- Reorganized documentation, API references, and executable examples.
- Updated Fisher and DALI forecast examples and generated figures.

### Fixed
- Consistency of halo mass, wavenumber, power spectrum, and surface
  density conversions.
- Redshift-dependent lens-source weighting in tomographic predictions.
- Consistency of intrinsic alignment and magnification contributions.
- Population density and survey-volume normalization.
- Effective critical surface density normalization in the covariance.

### Removed
- Legacy public calculator and builder class names.
- Redundant critical surface density definitions.
- Obsolete modelling interfaces and documentation examples.
- Cached forecast tensors from the documentation.

## [0.3.1] - 2026-12-04

### Changed
- Updated the dependency lockfile to Binny 2.1.0 and LFKit 1.1.0.
- Verified compatibility with both published releases.

## [0.3.0] - 2026-11-19

### Added
- Dedicated `tox -e benchmarks` environment for running scientific benchmarks and regenerating benchmark figures.
- Documentation for running the scientific benchmark suite.

### Changed
- Migrated tomography integration to Binny v2 (`pybinny>=2.0.0`).
- Updated Binny imports, tomography metadata handling, and predefined bin normalization.
- Updated compatibility tests, documentation examples, and benchmark scripts.
- Regenerated documentation forecast outputs and scientific benchmark figures.
- Condensed and reorganized `pyproject.toml`.
- Updated the dependency lockfile to Binny v2.

### Fixed
- Compatibility with the reorganized Binny v2 public API.
- Population fraction metadata handling for predefined tomographic bins.

## [0.2.0] - 2026-11-12

### Added
- Package import regression tests.
- Updated redshift-distribution inputs for legacy covariance benchmarks.

### Changed
- Migrated tomography integration to the new Binny API (`pybinny>=1.2.0`).
- Updated tomography configuration, metadata handling, documentation, tests, and benchmarks.
- Raised the minimum supported DerivKit version to `1.5.0`.
- Applied Ruff formatting throughout the codebase.

### Fixed
- Compatibility with updated Binny survey presets and binning configuration.
- Legacy covariance benchmark compatibility following the Binny migration.
