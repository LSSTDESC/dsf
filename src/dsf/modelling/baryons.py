"""Baryonic modifications to halo concentration models."""

from __future__ import annotations

import pyccl as ccl

from dsf.utils.validators import validate_positive_scalar

__all__ = ["rescale_concentration"]


class _RescaledConcentration(ccl.halos.Concentration):
    """Apply multiplicative rescaling to a CCL concentration model."""

    name = "RescaledConcentration"

    def __init__(
        self,
        concentration: ccl.halos.Concentration,
        f_c: float,
    ) -> None:
        self.concentration = concentration
        self.f_c = float(f_c)
        super().__init__(mass_def=concentration.mass_def)

    def _check_mass_def_strict(self, mass_def):
        return self.concentration._check_mass_def_strict(mass_def)

    def _concentration(self, cosmo, M, a):
        return self.f_c * self.concentration(cosmo, M, a)


def rescale_concentration(
    concentration: ccl.halos.Concentration,
    f_c: float = 1.0,
) -> ccl.halos.Concentration:
    """Rescale a native CCL concentration model.

    Args:
        concentration: Original CCL concentration model.
        f_c: Positive multiplicative concentration rescaling.

    Returns:
        Rescaled concentration model.
    """
    validate_positive_scalar(f_c, "f_c")

    if f_c == 1.0:
        return concentration

    return _RescaledConcentration(concentration, f_c)
