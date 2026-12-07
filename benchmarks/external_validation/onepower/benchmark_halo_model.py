"""Compare DSF halo-model predictions against OnePower."""

from importlib.metadata import version
from pathlib import Path
from time import perf_counter

import numpy as np
import pyccl as ccl
from numpy.polynomial.legendre import leggauss
from onepower import hod
from onepower.pk import Spectra
from scipy.integrate import simpson

import dsf
from dsf import DataVector
from dsf.modelling import HaloProfileCacciato
from dsf.modelling.halo import halo_power_spectra

ROOT = Path(__file__).resolve().parent

H = 0.7
OMEGA_M = 0.3
OMEGA_B = 0.05
SIGMA8 = 0.8
NS = 0.96

Z = np.array([0.0, 0.25, 0.5, 1.0])
A = 1.0 / (1.0 + Z)

K = np.geomspace(1e-4, 1e4, 600)
K_PROJECTION = np.geomspace(1e-6, 1e6, 10000)

R = np.geomspace(0.1, 100.0, 200)
R_EDGES = np.geomspace(0.1, 100.0, 31)

QUADRATURE_ORDER = 8
N_OBSERVABLE = 1024

MODELS = ("zheng", "cacciato")

CONFIGURATIONS = (
    ("native", False, False),
    ("normalized", True, False),
    ("matched_concentration", True, True),
)

TERMS = ("1h", "2h", "tot")


class ConcentrationDuffy08Relaxed(
    ccl.halos.ConcentrationDuffy08
):
    """Duffy08 relaxed halo sample for external validation."""

    name = "Duffy08Relaxed"

    def _setup(self):
        self.A = 11.93
        self.B = -0.09
        self.C = -0.99


def build_cosmology():
    """Construct the CCL cosmology."""
    return ccl.Cosmology(
        Omega_c=OMEGA_M - OMEGA_B,
        Omega_b=OMEGA_B,
        h=H,
        n_s=NS,
        sigma8=SIGMA8,
        m_nu=0.0,
        transfer_function="boltzmann_camb",
    )


def build_onepower(model):
    """Construct the independent OnePower halo model."""
    settings = dict(hod.hod_settings_defaults)

    settings.update(
        zmin=np.array([Z.min()]),
        zmax=np.array([Z.max()]),
        nz=5,
        nobs=N_OBSERVABLE,
    )

    if model == "cacciato":
        settings.update(
            obs_min=np.array([9.0]),
            obs_max=np.array([11.0]),
        )

    hod_class = {
        "zheng": hod.Zheng,
        "cacciato": hod.Cacciato,
    }[model]

    return Spectra(
        z_vec=Z,
        k_vec=K,
        h0=H,
        omega_c=OMEGA_M - OMEGA_B,
        omega_b=OMEGA_B,
        n_s=NS,
        sigma_8=SIGMA8,
        m_nu=0.0,
        hod_model=hod_class,
        hod_params=dict(hod_class._defaults),
        hod_settings=settings,
        nonlinear_mode=None,
        one_halo_ktrunc=None,
        two_halo_ktrunc=None,
        response=False,
        pointmass=False,
    )


def build_dsf_components(
    model,
    power,
    normalize,
    relaxed,
):
    """Construct CCL halo components for the DSF model."""
    mass_def = ccl.halos.MassDef200m

    concentration_class = (
        ConcentrationDuffy08Relaxed
        if relaxed
        else ccl.halos.ConcentrationDuffy08
    )

    concentration = concentration_class(
        mass_def=mass_def,
    )

    mass_function = ccl.halos.MassFuncTinker10(
        mass_def=mass_def,
        norm_all_z=normalize,
    )

    halo_bias = ccl.halos.HaloBiasTinker10(
        mass_def=mass_def,
    )

    hmc = ccl.halos.HMCalculator(
        mass_def=mass_def,
        mass_function=mass_function,
        halo_bias=halo_bias,
        log10M_min=np.log10(power.mass[0] / H),
        log10M_max=np.log10(power.mass[-1] / H),
        nM=len(power.mass),
        integration_method_M="simpson",
    )

    matter = ccl.halos.HaloProfileNFW(
        mass_def=mass_def,
        concentration=concentration,
        truncated=True,
        fourier_analytic=True,
    )

    if model == "zheng":
        params = power.hod.params

        galaxy = ccl.halos.HaloProfileHOD(
            mass_def=mass_def,
            concentration=concentration,
            log10Mmin_0=(
                params["log10_Mmin"] - np.log10(H)
            ),
            log10M0_0=(
                params["log10_M0"] - np.log10(H)
            ),
            log10M1_0=(
                params["log10_M1"] - np.log10(H)
            ),
            siglnM_0=params["sigma"] * np.log(10),
            alpha_0=params["alpha"],
            ns_independent=True,
        )

    else:
        galaxy = HaloProfileCacciato(
            mass_def=mass_def,
            concentration=concentration,
            m_bright=-27.5,
            m_faint=-22.5,
            h_ref=H,
            m_reference=0.0,
            n_m=N_OBSERVABLE,
        )

    return {
        "hmc": hmc,
        "mass_function": mass_function,
        "matter_profile": matter,
        "galaxy_profile": galaxy,
        "galaxy_2pt": ccl.halos.Profile2ptHOD(),
    }


def onepower_prediction(power):
    """Extract independent occupations and power spectra."""
    results = {
        "central": np.asarray(power.hod.hod_cen)[0],
        "satellite": np.asarray(power.hod.hod_sat)[0],
        "density_central": np.asarray(
            power.hod.number_density_cen
        )[0],
        "density_satellite": np.asarray(
            power.hod.number_density_sat
        )[0],
    }

    for name, spectrum in (
        ("gm", power.power_spectrum_gm),
        ("gg", power.power_spectrum_gg),
    ):
        for term in TERMS:
            results[f"pk_{name}_{term}"] = np.asarray(
                getattr(spectrum, f"pk_{term}")
            )[0]

    return results


def dsf_prediction(cosmo, power, components):
    """Calculate occupations and spectra using DSF and CCL."""
    hmc = components["hmc"]
    galaxy = components["galaxy_profile"]
    matter = components["matter_profile"]
    galaxy_2pt = components["galaxy_2pt"]
    mass_function = components["mass_function"]

    mass = np.asarray(power.mass)
    mass_native = mass / H

    pk_lin = cosmo.get_linear_power()

    spectra = halo_power_spectra(
        cosmo,
        k_array=H * K,
        a_array=np.sort(A),
        hmc=hmc,
        galaxy_profile=galaxy,
        matter_profile=matter,
        galaxy_2pt=galaxy_2pt,
        p_of_k_a=pk_lin,
    )

    results = {
        "central": [],
        "satellite": [],
        "density_central": [],
        "density_satellite": [],
    }

    for name in ("gm", "gg"):
        for term in TERMS:
            results[f"pk_{name}_{term}"] = []

    for a in A:
        central = galaxy._Nc(mass_native, a)
        satellite = galaxy._Ns(mass_native, a)

        mf = (
            mass_function(cosmo, mass_native, a)
            / np.log(10)
            / H**3
        )

        results["central"].append(central)
        results["satellite"].append(satellite)

        results["density_central"].append(
            simpson(mf * central, x=np.log(mass))
        )

        results["density_satellite"].append(
            simpson(mf * satellite, x=np.log(mass))
        )

        for name, kwargs in (
            ("gm", {"prof2": matter}),
            ("gg", {"prof_2pt": galaxy_2pt}),
        ):
            for term, one_halo, two_halo in (
                ("1h", True, False),
                ("2h", False, True),
            ):
                pk = ccl.halos.halomod_power_spectrum(
                    cosmo,
                    hmc,
                    H * K,
                    a,
                    galaxy,
                    p_of_k_a=pk_lin,
                    get_1h=one_halo,
                    get_2h=two_halo,
                    **kwargs,
                )

                results[f"pk_{name}_{term}"].append(
                    H**3 * pk
                )

            results[f"pk_{name}_tot"].append(
                H**3 * spectra[f"pk_{name}"](H * K, a)
            )

    return {
        name: np.asarray(values)
        for name, values in results.items()
    }


def project_delta_sigma(cosmo, pk_gm):
    """Project a galaxy-matter spectrum using common DSF settings."""
    rho_m = cosmo.rho_x(
        1.0,
        "matter",
        is_comoving=True,
    )

    pk_native = rho_m * pk_gm / H**3

    if not np.all(np.isfinite(pk_native)):
        raise RuntimeError("Non-finite galaxy-matter spectrum.")

    if not np.all(pk_native > 0):
        raise RuntimeError("Non-positive galaxy-matter spectrum.")

    order = np.argsort(A)

    spectrum = ccl.Pk2D(
        a_arr=A[order],
        lk_arr=np.log(H * K),
        pk_arr=np.log(pk_native[order]),
        is_logp=True,
        extrap_order_lok=1,
        extrap_order_hik=1,
    )

    calculator = DataVector(
        pk2d=spectrum,
        taper=False,
    )

    nodes, weights = leggauss(QUADRATURE_ORDER)

    lower = R_EDGES[:-1]**2
    upper = R_EDGES[1:]**2

    radii = np.sqrt(
        0.5 * (upper + lower)[:, None]
        + 0.5 * (upper - lower)[:, None] * nodes
    )

    pointwise = []
    annular = []

    for a in A:
        pointwise.append(
            calculator.delta_sigma(
                r=R,
                a=a,
                cosmo=cosmo,
                k=K_PROJECTION,
                h_ref=H,
            )
        )

        values = calculator.delta_sigma(
            r=radii.ravel(),
            a=a,
            cosmo=cosmo,
            k=K_PROJECTION,
            h_ref=H,
        )

        annular.append(
            0.5
            * values.reshape(-1, QUADRATURE_ORDER)
            @ weights
        )

    return np.asarray(pointwise), np.asarray(annular)


def add_projected_predictions(cosmo, results):
    """Add pointwise and annular total excess surface densities."""
    pointwise, annular = project_delta_sigma(
        cosmo,
        results["pk_gm_tot"],
    )

    results["delta_sigma"] = pointwise
    results["delta_sigma_annular"] = annular


def report(name, prediction, reference):
    """Report numerical agreement with the independent reference."""
    prediction = np.asarray(prediction)
    reference = np.asarray(reference)

    if prediction.shape != reference.shape:
        raise RuntimeError(f"Shape mismatch for {name}.")

    if not np.all(np.isfinite(prediction)):
        raise RuntimeError(f"Non-finite DSF {name}.")

    if not np.all(np.isfinite(reference)):
        raise RuntimeError(f"Non-finite OnePower {name}.")

    difference = prediction - reference

    threshold = (
        1e-6 * np.max(np.abs(reference))
        if name in ("central", "satellite")
        else 0.0
    )

    mask = np.abs(reference) > threshold

    fractional = np.abs(
        difference[mask] / reference[mask]
    )

    rms = (
        np.linalg.norm(difference)
        / np.linalg.norm(reference)
    )

    print(
        f"  {name:24s} "
        f"max={100*np.max(fractional):10.5f}% "
        f"median={100*np.median(fractional):10.5f}% "
        f"RMS={100*rms:10.5f}%"
    )


def main():
    """Run and save the combined external validation."""
    cosmo = build_cosmology()

    arrays = {}
    op_times = []
    dsf_times = []

    print("DSF:", dsf.__version__)
    print("CCL:", ccl.__version__)
    print("OnePower:", version("onepower"))

    for model in MODELS:
        print("\n" + "=" * 80)
        print(model.upper())
        print("=" * 80)

        start = perf_counter()

        power = build_onepower(model)
        reference = onepower_prediction(power)

        add_projected_predictions(cosmo, reference)

        op_times.append(perf_counter() - start)

        arrays[f"{model}_mass"] = np.asarray(power.mass)

        for name, values in reference.items():
            arrays[f"{model}_op_{name}"] = values

        for label, normalize, relaxed in CONFIGURATIONS:
            print(f"\nConfiguration: {label}")

            start = perf_counter()

            components = build_dsf_components(
                model,
                power,
                normalize,
                relaxed,
            )

            prediction = dsf_prediction(
                cosmo,
                power,
                components,
            )

            add_projected_predictions(cosmo, prediction)

            dsf_times.append(perf_counter() - start)

            for name, values in prediction.items():
                prefix = f"{model}_{label}"

                arrays[f"{prefix}_{name}"] = values

                ref = reference[name]

                residual = np.full(
                    ref.shape,
                    np.nan,
                    dtype=float,
                )

                np.divide(
                    values - ref,
                    ref,
                    out=residual,
                    where=ref != 0,
                )

                arrays[f"{prefix}_{name}_residual"] = (
                    residual
                )

                report(name, values, ref)

    output = (
        ROOT / "reference" / "halo_model_comparison.npz"
    )

    output.parent.mkdir(parents=True, exist_ok=True)

    np.savez_compressed(
        output,
        models=np.asarray(MODELS),
        configurations=np.array([
            item[0] for item in CONFIGURATIONS
        ]),
        redshifts=Z,
        scale_factors=A,
        k=K,
        k_projection=K_PROJECTION,
        r=R,
        r_edges=R_EDGES,
        h=H,
        omega_m=OMEGA_M,
        omega_b=OMEGA_B,
        sigma8=SIGMA8,
        n_s=NS,
        mass_definition="200m",
        mass_units="Msun/h",
        k_units="h/Mpc",
        power_units="(Mpc/h)^3",
        radius_units="Mpc/h",
        number_density_units="h^3/Mpc^3",
        surface_density_units="Msun h/pc^2",
        distance_convention="comoving",
        truncated=True,
        taper=False,
        quadrature_order=QUADRATURE_ORDER,
        n_observable=N_OBSERVABLE,
        extrap_order_lok=1,
        extrap_order_hik=1,
        dsf_version=dsf.__version__,
        ccl_version=ccl.__version__,
        onepower_version=version("onepower"),
        lfkit_version=version("py-lfkit"),
        hmf_version=version("hmf"),
        halomod_version=version("halomod"),
        numpy_version=np.__version__,
        scipy_version=version("scipy"),
        op_runtimes=np.asarray(op_times),
        dsf_runtimes=np.asarray(dsf_times),
        **arrays,
    )

    print("\nOnePower runtimes:", op_times)
    print("DSF runtimes:", dsf_times)
    print("\nSaved:", output)
    print(f"Size: {output.stat().st_size / 1024:.2f} KiB")


if __name__ == "__main__":
    main()
