Public API
==========

DSF provides a unified public interface for theoretical galaxy-galaxy
lensing modelling and forecasting.

Main classes
------------

The main classes can be imported directly from the package root.

.. code-block:: python

   from dsf import (
       Model,
       Tomography,
       DataVector,
       Covariance,
       Forecast,
       Projection,
       HankelTransform,
   )

.. list-table::
   :header-rows: 1
   :widths: 25 75

   * - Class
     - Purpose
   * - :class:`~dsf.modelling.model.Model`
     - Physical models and cosmological power spectra.
   * - :class:`~dsf.tomography.builder.Tomography`
     - Lens and source populations, binning, and redshift uncertainties.
   * - :class:`~dsf.data_vector.calculator.DataVector`
     - Theoretical excess surface density and physical systematics.
   * - :class:`~dsf.covariance.builder.Covariance`
     - Gaussian covariance matrices and noise contributions.
   * - :class:`~dsf.forecast.Forecast`
     - Forecast preparation and integration with DerivKit.
   * - :class:`~dsf.data_vector.projection.Projection`
     - Projected excess surface density and correlation profiles.
   * - :class:`~dsf.hankel.transform.HankelTransform`
     - Numerical Hankel transforms.

Physical modelling and tomography provide the inputs for the data vector
and covariance calculations.

Forecast combines these products and delegates derivative-based
forecasting to DerivKit.

Redshift distributions and binning
----------------------------------

DSF exposes selected redshift distribution and binning functions from
Binny, together with a comoving-distance utility.

.. code-block:: python

   from dsf import (
       available_models,
       nz_model,
       comoving_distance_h,
       equidistant_chi_edges,
       generalized_tomographic_edges,
   )

These functions can be used to configure lens and source populations
without importing Binny separately.

See :doc:`examples/tomography` for worked examples.

Plotting style
--------------

DSF provides a color palette, continuous and discrete colormaps,
and a consistent Matplotlib plotting style.

.. code-block:: python

   from dsf import style, palette, cmap, cmap_discrete, norm

   style.apply()

Importing DSF does not modify Matplotlib settings.
The plotting style is applied explicitly and can be customized.

.. code-block:: python

   style.apply(figsize=(10, 7), fontsize=18, dpi=300)

Additional plotting utilities are available through
:mod:`dsf.style`.

Further information
-------------------

See :doc:`examples/index` for practical workflows,
:doc:`theory/index` for the scientific foundations and assumptions,
and :doc:`api/index` for detailed class and function documentation.
