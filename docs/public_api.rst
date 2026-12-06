Public API
==========

The main DSF classes can be imported directly from the package root.

.. code-block:: python

   from dsf import (
       Forecast,
       Covariance,
       DataVector,
       Tomography,
       Projection,
       HankelTransform,
   )

Main classes
------------

.. autoclass:: dsf.Forecast
   :no-index:

.. autoclass:: dsf.Covariance
   :no-index:

.. autoclass:: dsf.DataVector
   :no-index:

.. autoclass:: dsf.Tomography
   :no-index:

.. autoclass:: dsf.Projection
   :no-index:

.. autoclass:: dsf.HankelTransform
   :no-index:

Redshift distributions
----------------------

DSF exposes Binny's analytical redshift distribution functions directly,
without requiring a separate Binny import.

.. code-block:: python

   import numpy as np

   from dsf import available_models, nz_model

   z = np.linspace(0.0, 4.0, 500)

   models = available_models()

   nz = nz_model(
       "smail", z,
       z0=0.5, alpha=2.0, beta=1.0,
       normalize=True,
   )

These functions are direct re-exports of Binny's public API.
The resulting redshift distributions can be passed to ``Tomography``.

See :doc:`examples/tomography` for complete examples.

Comoving-distance binning
-------------------------

DSF exposes Binny's distance-based and generalized bin-edge construction
functions directly.

.. code-block:: python

   import numpy as np
   import pyccl as ccl

   from dsf import comoving_distance_h, equidistant_chi_edges

   cosmo = ccl.CosmologyVanillaLCDM(transfer_function="bbks")
   z = np.linspace(0.1, 1.5, 5000)

   chi = comoving_distance_h(cosmo, z)
   edges = equidistant_chi_edges(z, chi, n_bins=5)

The returned boundaries are expressed in redshift and can be supplied
to the tomography configuration through ``bins={"edges": edges}``.

Equal comoving-distance bins do not generally enclose equal galaxy
populations or equal comoving volumes.

For photometric samples, the distance relation should be evaluated on
the observed redshift coordinate used to define the sample selection.

For cosmological forecasts, construct the boundaries using the fiducial
cosmology and keep them fixed during parameter differentiation.

.. autofunction:: dsf.comoving_distance_h
   :no-index:

.. autofunction:: dsf.equidistant_chi_edges
   :no-index:

.. autofunction:: dsf.generalized_tomographic_edges
   :no-index:

Plotting style
--------------

DSF provides a color palette, continuous and discrete colormaps,
and a consistent Matplotlib plotting style.

.. code-block:: python

   from dsf import style

   style.apply()

The plotting style uses inward-facing major ticks, no minor ticks,
larger fonts, and a figure resolution of 300 DPI.
Importing DSF does not change Matplotlib settings.

The palette and colormaps can also be imported directly.

.. code-block:: python

   from dsf import palette, cmap, cmap_discrete, norm

The default plotting settings can be customized.

.. code-block:: python

   style.apply(figsize=(10, 7), fontsize=18, dpi=300)

.. autofunction:: dsf.style.apply
   :no-index:

.. autofunction:: dsf.style.pastelize
   :no-index:

Modelling
---------

Modelling functions are available through ``dsf.modelling``.

.. code-block:: python

   from dsf.modelling import make_ccl_cosmology, pk2d_hod

For detailed documentation of individual modules, see the
:doc:`API reference <api/index>`.
