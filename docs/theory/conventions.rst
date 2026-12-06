.. |dsflogo| image:: ../_static/dsf_logo.svg
   :alt: DSF logo
   :height: 40px
   :class: inline-dsf-logo

|dsflogo| Unit conventions
==========================

DSF uses consistent comoving distance and surface-density units
for data vectors, covariance matrices, and forecast inputs.
Conversions to native CCL units are handled internally.

Radial distances
----------------

Projected radii and radial bin edges are expressed in ``Mpc/h``
throughout the data-vector, covariance, and forecast interfaces.

The low-level ``Projection`` class uses native CCL distances in Mpc.

Excess surface density
----------------------

The excess surface density is defined as

.. math::

   \Delta\Sigma(R)
   =
   \overline{\Sigma}(<R)-\Sigma(R),

where :math:`\overline{\Sigma}(<R)` is the mean projected surface
density enclosed within radius :math:`R`, and :math:`\Sigma(R)` is
the projected surface density at that radius.

Data vectors and systematic contributions are expressed in
:math:`h M_\odot/\mathrm{pc}^2`.

The corresponding covariance matrices are expressed in
:math:`(h M_\odot/\mathrm{pc}^2)^2`.

Reference cosmology
-------------------

The reference Hubble parameter, :math:`h_{\rm ref}`, defines the
distance and surface-density units.

For standalone data-vector calculations, it defaults to the Hubble
parameter of the supplied cosmology.

For forecasts, DSF fixes the reference Hubble parameter to its
fiducial value throughout parameter-dependent model evaluations.

The conversions from reference radii to native CCL distances and
from native projected surface densities to reference units are

.. math::

   R_{\rm Mpc} = \frac{R_h}{h_{\rm ref}},

.. math::

   \Delta\Sigma_h =
   \frac{\Delta\Sigma_{\rm native}}{10^{12}h_{\rm ref}},

where the native projected surface density is expressed in
:math:`M_\odot/\mathrm{Mpc}^2`.

These conventions describe theoretical predictions at fixed comoving
radii. They do not include the remapping of an observational estimator
constructed using a different reference cosmology.

Number-density conventions
--------------------------

DSF supports two number-density conventions:

* ``n_gal_arcmin2``: Total angular number density in galaxies per square
  arcminute. Binny allocates this density across tomographic bins according
  to their population fractions.
* ``n_gal_comoving_h3_mpc3``: Constant comoving number density in
  :math:`h^3\,\mathrm{Mpc}^{-3}`, applied independently to each lens bin.

Population fractions and number densities are retained at full numerical
precision.
