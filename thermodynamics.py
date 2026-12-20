"""Standalone reproduction helper for thermodynamics calculations.
Coefficients from NIST WebBook (https://webbook.nist.gov/chemistry/).
EOS via thermo library (https://thermo.readthedocs.io/).
"""

import math
from collections.abc import Callable

# NIST Shomate coefficients: (A, B, C, D, E, F, G, Tmin, Tmax)
SHOMATE = {
    "NH3": (
        19.99563,
        49.77119,
        -15.37599,
        1.921168,
        0.189174,
        -53.30667,
        203.8591,
        298,
        1400,
    ),
    "N2": (
        19.50583,
        19.88705,
        -8.598535,
        1.369784,
        0.527601,
        -4.935202,
        212.3900,
        500,
        2000,
    ),
    "H2": (
        33.066178,
        -11.363417,
        11.432816,
        -2.772874,
        -0.158558,
        -9.980797,
        172.707974,
        298,
        1000,
    ),
    "CO": (
        25.56759,
        6.096130,
        4.054656,
        -2.671301,
        0.131021,
        -118.0089,
        227.3665,
        298,
        1300,
    ),
    "H2O": (
        30.09200,
        6.832514,
        6.793435,
        -2.534480,
        0.082139,
        -250.8810,
        223.3967,
        500,
        1700,
    ),
    "CO2": (
        24.99735,
        55.18696,
        -33.69137,
        7.948387,
        -0.136638,
        -403.6075,
        228.2431,
        298,
        1200,
    ),
}

CAS_MAP = {
    "N2": "7727-37-9",
    "H2": "1333-74-0",
    "NH3": "7664-41-7",
    "Ar": "7440-37-1",
    "CO": "630-08-0",
    "H2O": "7732-18-5",
    "CO2": "124-38-9",
}

R = 8.31446261815324


def _log_k_nist(
    species: tuple[str, ...], nu: tuple[float, ...], temperature: float
) -> float:
    """Compute ln(K) using NIST Shomate coefficients."""
    t = temperature / 1000.0
    sum_term = 0.0
    for sp, n in zip(species, nu, strict=True):
        if n == 0:
            continue
        if sp not in SHOMATE:
            raise ValueError(f"Unknown species {sp}")
        A, B, C, D, E, F, G, Tmin, Tmax = SHOMATE[sp]
        if not (Tmin <= temperature <= Tmax):
            raise ValueError(
                f"Temperature {temperature} out of Shomate range [{Tmin}, {Tmax}] for species {sp}"
            )
        h = A * t + B * t**2 / 2 + C * t**3 / 3 + D * t**4 / 4 - E / t + F
        s = A * math.log(t) + B * t + C * t**2 / 2 + D * t**3 / 3 - E / (2 * t**2) + G
        sum_term += n * (1000 * h - temperature * s)
    return -sum_term / (R * temperature)


def _log_k_thermo(
    species: tuple[str, ...], nu: tuple[float, ...], temperature: float
) -> float:
    """Compute ln(K) using thermo library public APIs."""
    from thermo import Chemical

    sum_term = 0.0
    for sp, n in zip(species, nu, strict=True):
        if n == 0:
            continue
        if sp not in CAS_MAP:
            raise ValueError(f"Unknown species {sp}")
        cas = CAS_MAP[sp]
        c = Chemical(cas)

        # Verify required properties exist and are finite
        if c.Hfgm is None or not math.isfinite(c.Hfgm):
            raise ValueError(f"Missing or non-finite Hfgm for species {sp}")
        if c.S0gm is None or not math.isfinite(c.S0gm):
            raise ValueError(f"Missing or non-finite S0gm for species {sp}")

        # Calculate integrals
        integral_cp = c.HeatCapacityGas.T_dependent_property_integral(
            298.15, temperature
        )
        integral_cp_over_t = c.HeatCapacityGas.T_dependent_property_integral_over_T(
            298.15, temperature
        )

        if integral_cp is None or integral_cp_over_t is None:
            raise ValueError(f"Missing heat capacity integrals for species {sp}")

        if not math.isfinite(integral_cp) or not math.isfinite(integral_cp_over_t):
            raise ValueError(f"Non-finite heat capacity integrals for species {sp}")

        # H(T) = Hfgm + integral Cp dT
        # S(T) = S0gm + integral (Cp/T) dT
        h_t = c.Hfgm + integral_cp
        s_t = c.S0gm + integral_cp_over_t

        # G(T) = H(T) - T*S(T)
        g_t = h_t - temperature * s_t

        sum_term += n * g_t

    return -sum_term / (R * temperature)


def log_k(
    species: tuple[str, ...],
    nu: tuple[float, ...],
    temperature: float,
    source: str = "thermo",
) -> float:
    """Compute ln(K) using specified source.

    Args:
        species: Tuple of species names.
        nu: Tuple of stoichiometric coefficients.
        temperature: Temperature in Kelvin.
        source: Source of thermodynamic data, either "thermo" or "nist".

    Returns:
        ln(K) value.
    """
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("Temperature must be finite and positive")
    if len(species) != len(nu):
        raise ValueError(
            "Species and stoichiometric coefficients must have the same length"
        )
    if source not in ("thermo", "nist"):
        raise ValueError(f"Unknown source {source}. Must be 'thermo' or 'nist'.")

    if source == "nist":
        return _log_k_nist(species, nu, temperature)
    else:
        return _log_k_thermo(species, nu, temperature)


def fugacity_function(
    species: tuple[str, ...], model: str, temperature: float, pressure: float
) -> Callable[[list[float]], list[float]]:
    """Return a callable that computes fugacity coefficients for given mole fractions."""
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("Temperature must be finite and positive")
    if not math.isfinite(pressure) or pressure <= 0:
        raise ValueError("Pressure must be finite and positive")

    if model == "ideal":

        def ideal_fugacity(y: list[float]) -> list[float]:
            return [1.0] * len(y)

        return ideal_fugacity

    if model not in ("PR", "SRK"):
        raise ValueError("Model must be 'ideal', 'PR', or 'SRK'")

    from chemicals import Pc, Tc, omega
    from thermo.eos_mix import PRMIX, SRKMIX

    tcs, pcs, omegas = [], [], []
    for sp in species:
        if sp not in CAS_MAP:
            raise ValueError(f"Unknown species {sp}")
        cas = CAS_MAP[sp]
        tcs.append(Tc(cas))
        pcs.append(Pc(cas))
        omegas.append(omega(cas))

    n = len(species)
    kijs = [[0.0] * n for _ in range(n)]

    if model == "PR":
        eos_class = PRMIX
    else:
        eos_class = SRKMIX

    def fugacity_calc(y: list[float]) -> list[float]:
        eos = eos_class(
            T=temperature, P=pressure, zs=y, Tcs=tcs, Pcs=pcs, omegas=omegas, kijs=kijs
        )
        # Get compressibility factors
        z_values = [
            z
            for attr in ("Z_g", "Z_l")
            if (z := getattr(eos, attr, None)) is not None
            and math.isfinite(z)
            and z > 0
        ]
        if not z_values:
            raise ValueError("No valid compressibility factor found")
        Z = max(z_values)

        phis = eos.fugacity_coefficients(Z)
        return [math.exp(phi) for phi in phis]

    return fugacity_calc
