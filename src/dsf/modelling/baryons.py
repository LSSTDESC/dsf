"""Baryonic modifications to halo concentration models."""

from __future__ import annotations

import pyccl as ccl

from dsf.utils.types import FloatArray
from dsf.utils.validators import validate_positive_scalar

__all__ = ["rescale_concentration"]


class _RescaledConcentration(ccl.halos.Concentration):
    """Apply a constant rescaling to a CCL concentration relation.

    Args:
        concentration: Original concentration mass relation.
        f_c: Dimensionless concentration rescaling factor.
    """

    name = "RescaledConcentration"

    def __init__(
        self,
        concentration: ccl.halos.Concentration,
        f_c: float,
    ) -> None:
        """Initialize the rescaled concentration relation."""
        self.concentration = concentration
        self.f_c = float(f_c)
        super().__init__(mass_def=concentration.mass_def)

    def _check_mass_def_strict(self, mass_def: ccl.halos.MassDef) -> bool:
        """Delegate mass definition compatibility checks to CCL."""
        return self.concentration._check_mass_def_strict(mass_def)

    def _concentration(
        self,
        cosmo: ccl.Cosmology,
        M: FloatArray,
        a: float,
    ) -> FloatArray:
        """Evaluate the rescaled concentration mass relation.

        Args:
            cosmo: Cosmology.
            M: Halo masses in solar masses.
            a: Scale factor.
        """
        return self.f_c * self.concentration(cosmo, M, a)


def rescale_concentration(
    concentration: ccl.halos.Concentration,
    f_c: float = 1.0,
) -> ccl.halos.Concentration:
    """Rescale halo concentrations by a constant factor.

    Args:
        concentration: Original concentration mass relation.
        f_c: Positive, dimensionless rescaling factor.

    Returns:
        Original relation if ``f_c == 1``, otherwise a rescaled relation.

    Raises:
        ValueError: If ``f_c`` is not finite and positive.
    """
    validate_positive_scalar(f_c, "f_c")

    if f_c == 1.0:
        return concentration

    return _RescaledConcentration(concentration, f_c)
