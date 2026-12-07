.. |dsflogo| image:: ../_static/dsf_logo.svg
   :alt: DSF logo
   :height: 40px
   :class: inline-dsf-logo

|dsflogo| End-to-end forecast
=============================

These examples demonstrate end-to-end forecasts using
:class:`~dsf.forecast.Forecast` with two different galaxy
population models.

DSF constructs the theoretical data vector and covariance,
while DerivKit performs the Fisher and DALI calculations.

Both examples use the same forecasting interface.
The physical models are described in :doc:`modelling`,
and their excess surface density predictions are illustrated
in :doc:`data_vector`.

Standard halo occupation distribution
-------------------------------------

Forecast configuration
~~~~~~~~~~~~~~~~~~~~~~

We vary two halo occupation distribution (HOD) parameters,

.. math::

   \boldsymbol{\theta}
   =
   \left(
       \log_{10}\frac{M_{\min}}{h^{-1}M_\odot},
       \log_{10}\frac{M_1}{h^{-1}M_\odot}
   \right).

The fiducial parameter vector is

.. math::

   \boldsymbol{\theta}_0=(12.5,13.5).

The forecast uses the following configuration:

.. list-table::
   :header-rows: 1
   :widths: 45 55

   * - Quantity
     - Configuration
   * - Lens population
     - DESI LRG
   * - Source population
     - LSST Year 1
   * - Overlap threshold
     - 1.0
   * - Source behind lens
     - True
   * - Number of radial bins
     - 15
   * - Projected radial range
     - :math:`0.5` to :math:`30\,\mathrm{Mpc}/h`
   * - Survey area
     - :math:`350\,\mathrm{deg}^2`
   * - Intrinsic ellipticity dispersion
     - 0.26
   * - DALI forecast order
     - 2

The overlap threshold is deliberately permissive for this
illustrative forecast.

The physical model is constructed using
:class:`~dsf.modelling.model.Model`, and the lens and source
populations are constructed using
:class:`~dsf.tomography.builder.Tomography`.

Forecast workflow
~~~~~~~~~~~~~~~~~

Once the physical model and tomography are configured,
``Forecast`` prepares the fiducial theoretical data vector
and its matching covariance.

Given a configured ``Forecast`` instance, the direct
forecasting interface is

.. code-block:: python

   fisher = forecast.fisher()
   dali = forecast.dali()

For access to the full DerivKit functionality, use

.. code-block:: python

   kit = forecast.forecastkit()

   fisher = kit.fisher()
   dali = kit.dali(forecast_order=2)

DerivKit controls the numerical differentiation methods,
higher-order forecast calculations, and posterior sampling.

The covariance is evaluated at the fiducial parameters
and held fixed throughout the forecast.

For the mathematical formulation, see
:doc:`../theory/forecasting`.

Parameter priors
~~~~~~~~~~~~~~~~

We compare the forecasts with and without independent
Gaussian priors centered on the fiducial parameters.

The prior standard deviations are

.. math::

   \boldsymbol{\sigma}_{\rm prior}=(0.1,0.2).

For Fisher forecasts, the prior precision matrix is
added to the likelihood Fisher matrix.

For DALI forecasts, the Gaussian prior is included
when sampling the approximate posterior.

These priors are illustrative and are not derived
from external HOD measurements.

Forecast comparisons
~~~~~~~~~~~~~~~~~~~~

Fisher forecasts
^^^^^^^^^^^^^^^^

.. figure:: forecast_hod_output/fisher_priors.png
   :align: center
   :width: 85%
   :alt: Fisher forecasts with and without Gaussian priors.

   Fisher parameter constraints with and without
   Gaussian prior information.

DALI forecasts
^^^^^^^^^^^^^^

.. figure:: forecast_hod_output/dali_priors.png
   :align: center
   :width: 85%
   :alt: DALI forecasts with and without Gaussian priors.

   Second-order DALI parameter constraints with and
   without Gaussian prior information.

Fisher and DALI comparison
^^^^^^^^^^^^^^^^^^^^^^^^^^

.. figure:: forecast_hod_output/fisher_vs_dali.png
   :align: center
   :width: 85%
   :alt: Comparison of Fisher and DALI parameter constraints.

   Comparison of the Fisher and second-order DALI
   approximations without external priors.

Running the example
~~~~~~~~~~~~~~~~~~~

The complete executable example is available in
:download:`forecast_hod.py <forecast_hod.py>`.

Run it from the DSF repository root:

.. code-block:: bash

   python -u docs/examples/forecast_hod.py

The script constructs the theoretical forecast,
computes the Fisher and DALI tensors, samples the
approximate parameter distributions, and generates
the three comparison figures.

The figures are saved in ``forecast_hod_output/``.
The documentation displays these precomputed figures
without repeating the forecast calculations during
the documentation build.

Complete example
^^^^^^^^^^^^^^^^

.. literalinclude:: forecast_hod.py
   :language: python

Notes
~~~~~

This example illustrates the DSF forecasting interface
rather than a production survey analysis.

Fisher and DALI are local approximations to the likelihood.
The numerical settings and parameter ranges should be
validated for individual scientific applications.

Survey-specific analyses are maintained in the companion
`DSF analysis repository <https://github.com/LSSTDESC/dsf-analysis>`_.

Conditional luminosity function
-------------------------------

Forecast configuration
~~~~~~~~~~~~~~~~~~~~~~

We vary two CLF parameters,

.. math::

   \boldsymbol{\theta}
   =
   \left(
       \log_{10}\frac{M_1}{h^{-1}M_\odot},
       b_1
   \right).

The fiducial parameter vector is

.. math::

   \boldsymbol{\theta}_0=(11.24,1.53).

The parameter :math:`M_1` controls the characteristic halo
mass scale of the central galaxy luminosity relation,
while :math:`b_1` controls the halo mass dependence of the
satellite CLF normalization.

The forecast uses the following configuration:

.. list-table::
   :header-rows: 1
   :widths: 45 55

   * - Quantity
     - Configuration
   * - Galaxy model
     - Cacciato CLF-HOD
   * - Bright magnitude limit
     - -24.0
   * - Faint magnitude limit
     - -19.0
   * - Lens population
     - DESI LRG
   * - Source population
     - LSST Year 1
   * - Overlap threshold
     - 1.0
   * - Source behind lens
     - True
   * - Number of radial bins
     - 15
   * - Projected radial range
     - :math:`0.5` to :math:`30\,\mathrm{Mpc}/h`
   * - Survey area
     - :math:`5000\,\mathrm{deg}^2`
   * - Intrinsic ellipticity dispersion
     - 0.26
   * - DALI forecast order
     - 2

The magnitude interval and survey configuration are
illustrative and do not constitute a calibrated DESI
LRG selection.

Forecast workflow
~~~~~~~~~~~~~~~~~

The CLF-derived halo occupation profile is supplied to
:class:`~dsf.modelling.model.Model` together with the
CCL halo occupation two-point profile.

The resulting physical model is passed directly to
:class:`~dsf.forecast.Forecast`.

Once the forecast is configured, the direct forecasting
interface is

.. code-block:: python

   fisher = forecast.fisher()
   dali = forecast.dali()

For access to the full DerivKit functionality, use

.. code-block:: python

   kit = forecast.forecastkit()

   fisher = kit.fisher()
   dali = kit.dali(forecast_order=2)

The covariance is evaluated at the fiducial parameters
and held fixed throughout the forecast.

For the mathematical formulation, see
:doc:`../theory/forecasting`.

Parameter priors
~~~~~~~~~~~~~~~~

We compare the forecasts with and without independent
Gaussian priors centered on the fiducial parameters.

The prior standard deviations are

.. math::

   \boldsymbol{\sigma}_{\rm prior}=(0.1,0.1).

For Fisher forecasts, the prior precision matrix is
added to the likelihood Fisher matrix.

For DALI forecasts, the Gaussian prior is included
when sampling the approximate posterior.

These priors are illustrative and are not derived
from external CLF measurements.

Forecast comparisons
~~~~~~~~~~~~~~~~~~~~

Fisher forecasts
^^^^^^^^^^^^^^^^

.. figure:: forecast_clf_hod_output/fisher_priors.png
   :align: center
   :width: 85%
   :alt: CLF-HOD Fisher forecasts with and without Gaussian priors.

   Fisher parameter constraints with and without
   Gaussian prior information.

DALI forecasts
^^^^^^^^^^^^^^

.. figure:: forecast_clf_hod_output/dali_priors.png
   :align: center
   :width: 85%
   :alt: CLF-HOD DALI forecasts with and without Gaussian priors.

   Second-order DALI parameter constraints with and
   without Gaussian prior information.

Fisher and DALI comparison
^^^^^^^^^^^^^^^^^^^^^^^^^^

.. figure:: forecast_clf_hod_output/fisher_vs_dali.png
   :align: center
   :width: 85%
   :alt: Comparison of CLF-HOD Fisher and DALI parameter constraints.

   Comparison of the Fisher and second-order DALI
   approximations without external priors.

Running the example
~~~~~~~~~~~~~~~~~~~

The complete executable example is available in
:download:`forecast_clf_hod.py <forecast_clf_hod.py>`.

Run it from the DSF repository root:

.. code-block:: bash

   python -u docs/examples/forecast_clf_hod.py

The script constructs the theoretical forecast,
computes the Fisher and DALI tensors, samples the
approximate parameter distributions, and generates
the three comparison figures.

The figures are saved in ``forecast_clf_hod_output/``.
The documentation displays these precomputed figures
without repeating the forecast calculations during
the documentation build.

Complete example
^^^^^^^^^^^^^^^^

.. literalinclude:: forecast_clf_hod.py
   :language: python

Notes
~~~~~

This example illustrates the DSF forecasting interface
with a CLF-derived halo occupation model rather than
a production survey analysis.

The CLF magnitude convention, halo mass definition,
galaxy number densities and survey selection must be
made consistent for individual scientific applications.

Fisher and DALI are local approximations to the likelihood.
The numerical settings and parameter ranges should be
validated for individual scientific applications.

Survey-specific analyses are maintained in the companion
`DSF analysis repository <https://github.com/LSSTDESC/dsf-analysis>`_.
