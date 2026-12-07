.. image:: _static/dsf_logo.svg
   :alt: DSF logo
   :width: 140px
   :align: center

DSF
===

Delta Sigma forecasting tools for LSST DESC galaxy-galaxy lensing analyses.

DSF is a Python package for theoretical modelling and forecasting of the
galaxy-galaxy lensing excess surface density, :math:`\Delta\Sigma`.

It connects physical models, tomographic galaxy populations, theoretical
data vectors, covariance matrices, and derivative-based forecasts.

The excess surface density is defined as

.. math::

   \Delta\Sigma(R) = \overline{\Sigma}(<R) - \Sigma(R),

where :math:`\Sigma(R)` is the projected surface mass density and
:math:`\overline{\Sigma}(<R)` is its mean within projected radius
:math:`R` :cite:p:`Mandelbaum_2005`.

Capabilities
------------

- Lens and source tomography, including photometric-redshift uncertainties.
- Halo-model predictions with configurable galaxy and baryonic physics.
- Pair-weighted tomographic excess surface density.
- Intrinsic alignments and lens magnification.
- Gaussian covariance matrices and optional pair-weighted shape noise.
- Fisher and DALI forecasts through DerivKit.
- Numerical Hankel transforms and custom power-spectrum support.

Workflow
--------

The main DSF classes can be imported directly from the package root.

.. code-block:: python

   from dsf import Model, Tomography, DataVector, Covariance, Forecast

``Model`` defines the physical power spectra, while ``Tomography``
describes the lens and source populations.

``DataVector`` and ``Covariance`` calculate the theoretical observable
and its statistical covariance.

``Forecast`` combines these products and provides inputs for
derivative-based forecasting with DerivKit.

DSF models the expectation of the galaxy-galaxy lensing observable.
It does not measure excess surface density from galaxy catalogues.

DSF uses CCL for cosmological calculations, Binny for redshift
distributions and tomography, and DerivKit for forecasting.

Documentation
-------------

.. toctree::
   :maxdepth: 1

   installation
   public_api
   examples/index
   theory/index
   ecosystem
   contributing
   team
   api/index

References
----------

.. bibliography::

Indices and tables
------------------

* :ref:`genindex`
* :ref:`modindex`
