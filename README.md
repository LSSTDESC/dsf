
# DSF

[![CI](https://img.shields.io/github/actions/workflow/status/LSSTDESC/dsf/ci.yml?branch=main&label=CI&color=3b9ab2&style=flat-square)](https://github.com/LSSTDESC/dsf/actions/workflows/ci.yml)
[![Docs](https://img.shields.io/github/actions/workflow/status/LSSTDESC/dsf/docs.yml?branch=main&label=docs&color=3b9ab2&style=flat-square)](https://lsstdesc.org/dsf/)
[![PyPI](https://img.shields.io/pypi/v/lsst-desc-dsf?color=3b9ab2&style=flat-square)](https://pypi.org/project/lsst-desc-dsf/)
[![License](https://img.shields.io/github/license/LSSTDESC/dsf?color=3b9ab2&style=flat-square)](LICENSE)

Delta Sigma forecasting tools for LSST DESC galaxy-galaxy lensing analyses.

DSF is a Python package for theoretical modelling and forecasting of the
galaxy-galaxy lensing excess surface density, $\Delta\Sigma$.

## Capabilities

- Lens and source tomography with photometric-redshift uncertainties.
- Halo-model predictions with configurable galaxy and baryonic physics.
- Pair-weighted tomographic excess surface density.
- Intrinsic alignments and lens magnification.
- Gaussian covariance matrices and optional pair-weighted shape noise.
- Fisher and DALI forecasts through DerivKit.
- Numerical Hankel transforms and custom power-spectrum support.

DSF uses CCL for cosmological calculations, Binny for redshift distributions
and tomography, and DerivKit for forecasting.

DSF is a theoretical modelling package, not a galaxy catalogue measurement
pipeline.

## Contacts

For questions about DSF or contributing to the project, please contact:

- [Niko Sarcevic](https://github.com/nikosarcevic) — [email](mailto:nikolina.sarcevic@gmail.com)
- [Ben Levine](https://github.com/bclevine) — [email](mailto:benjamin.c.levine@stonybrook.edu)

DSF is developed collaboratively within the LSST Dark Energy Science
Collaboration. Contributions are welcome.

See the [contributing and development guide](https://lsstdesc.org/dsf/contributing.html)
for information about contributing, the development team, and the development
workflow.

## Installation

Install DSF from PyPI or conda-forge.
For PyPI:

```bash
pip install lsst-desc-dsf
```

For conda-forge:

```bash
conda install --channel conda-forge lsst-desc-dsf
```

Alternatively, install the latest development version from GitHub:

```bash
git clone https://github.com/LSSTDESC/dsf.git
cd dsf
pip install -e .
```

The package can then be imported using:

```python
from dsf import Model, Tomography, DataVector, Covariance, Forecast
```

## Documentation

The documentation is available at:

https://lsstdesc.org/dsf/
