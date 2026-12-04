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
