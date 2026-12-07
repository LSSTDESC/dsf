.. |dsflogo| image:: ../_static/dsf_logo.svg
   :alt: DSF logo
   :height: 40px
   :class: inline-dsf-logo

|dsflogo| Unit conventions
==========================

DSF uses comoving quantities and standard cosmological units throughout
its modelling, data-vector, covariance, and forecasting interfaces.
Conversions to native CCL units are handled internally.

Units
-----

.. list-table::
   :header-rows: 1
   :widths: 55 45

   * - Quantity
     - Units
   * - Comoving distance and projected radius
     - :math:`\mathrm{Mpc}/h`
   * - Wavenumber
     - :math:`h/\mathrm{Mpc}`
   * - Halo mass
     - :math:`M_\odot/h`
   * - Comoving volume
     - :math:`(\mathrm{Mpc}/h)^3`
   * - Comoving number density
     - :math:`h^3\,\mathrm{Mpc}^{-3}`
   * - Comoving mass density
     - :math:`h^2 M_\odot/\mathrm{Mpc}^3`
   * - Density-contrast power spectrum
     - :math:`(\mathrm{Mpc}/h)^3`
   * - Excess surface density
     - :math:`h M_\odot/\mathrm{pc}^2`
   * - Critical surface density
     - :math:`h M_\odot/\mathrm{pc}^2`
   * - Excess surface density covariance
     - :math:`(h M_\odot/\mathrm{pc}^2)^2`
   * - Angular number density
     - :math:`\mathrm{arcmin}^{-2}`
   * - Survey area
     - :math:`\mathrm{deg}^2`
   * - Galaxy count
     - Dimensionless
   * - Redshift and scale factor
     - Dimensionless
   * - Shear and ellipticity dispersion
     - Dimensionless

Comoving quantities
-------------------

Projected radii, radial bin edges, volumes, and number densities
are defined in comoving coordinates.

Both the excess surface density and the critical surface density
use the comoving convention.
Physical and comoving surface densities are related by

.. math::

   \Sigma_{\rm com}
   =
   \frac{\Sigma_{\rm phys}}{(1+z)^2},

where :math:`z` is the lens redshift.

Reference cosmology
-------------------

The dimensionless Hubble parameter is defined as

.. math::

   h = \frac{H_0}{100\,\mathrm{km}\,\mathrm{s}^{-1}\,\mathrm{Mpc}^{-1}}.

For standalone calculations, the little-h defining the units defaults
to the value of the supplied cosmology.

During forecasts, DSF fixes this value to that of the fiducial
cosmology so that the units remain unchanged when cosmological
parameters are varied.

The optional ``h_ref`` argument allows the reference little-h to be
specified explicitly where supported.
Throughout the documentation, :math:`h` in unit expressions denotes
this reference value.

The reference cosmology also defines the projected radial coordinates
and the critical surface density used in the theoretical estimator.
When the model cosmology differs from the reference cosmology, the
tomographic data vector accounts for the corresponding geometric
remapping and lensing-efficiency changes.

The reference cosmology and the reference little-h serve distinct
purposes: the former defines the estimator geometry, while the latter
defines the units.

Native CCL units
----------------

CCL uses distances in Mpc, wavenumbers in inverse Mpc, and halo masses
in solar masses.

The corresponding conversions from DSF numerical values are

.. math::

   R_{\rm CCL} = \frac{R_{\rm DSF}}{h},

.. math::

   k_{\rm CCL} = h k_{\rm DSF},

.. math::

   M_{\rm CCL} = \frac{M_{\rm DSF}}{h}.

For density-contrast power spectra,

.. math::

   P_{\rm DSF}(k)
   =
   h^3 P_{\rm CCL}(hk).

A native comoving surface density expressed in
:math:`M_\odot/\mathrm{Mpc}^2` is converted according to

.. math::

   \Sigma_{\rm DSF}
   =
   \frac{\Sigma_{\rm native}}{10^{12}h}.

Native CCL objects, including ``Pk2D`` objects, retain their native
units when passed between DSF and CCL.
Density-weighted power spectra used for surface-density projections
have different dimensions from density-contrast power spectra.

Population densities
--------------------

Tomographic population statistics distinguish between angular
number density, comoving number density, galaxy count, and effective
source number density.

Angular number densities are expressed per square arcminute.
Comoving number densities are expressed in
:math:`h^3\,\mathrm{Mpc}^{-3}`.

Galaxy counts and number densities are related through the survey
area or the corresponding comoving volume.
Effective source number densities used for shape noise need not
equal the total source number densities.

Population fractions and number densities are retained at full
numerical precision.
