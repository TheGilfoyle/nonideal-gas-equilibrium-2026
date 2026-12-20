"""Equilibrium calculations for a single reaction using fugacity coefficients."""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from scipy.optimize import brentq

Fugacity = Callable[[list[float]], list[float]]
RESIDUAL_LIMIT = 1e-8


@dataclass(frozen=True)
class Solution:
    """Result of an equilibrium calculation."""

    extent: float
    outlet_moles: list[float]
    outlet_mole_fractions: list[float]
    fugacity_coefficients: list[float]
    log_residual: float
    iterations: int


def _validate_inputs(
    nu: np.ndarray,
    n0: np.ndarray,
    log_pressure_ratio: float,
    log_k: float,
) -> None:
    """Validate input arrays and scalars."""
    if nu.ndim != 1 or n0.ndim != 1:
        raise ValueError("coefficients and feed_moles must be 1-D")
    if nu.shape != n0.shape:
        raise ValueError("coefficients and feed_moles must have the same length")
    if nu.size == 0:
        raise ValueError("arrays must be nonempty")
    if not np.all(np.isfinite(nu)) or not np.all(np.isfinite(n0)):
        raise ValueError("all inputs must be finite")
    if np.any(n0 < 0):
        raise ValueError("feed_moles must be nonnegative")
    n0_sum = n0.sum()
    if not math.isfinite(n0_sum) or n0_sum <= 0:
        raise ValueError("total feed moles must be finite and positive")
    if not np.any(nu > 0) or not np.any(nu < 0):
        raise ValueError("need both positive and negative stoichiometric coefficients")
    if not math.isfinite(log_pressure_ratio) or not math.isfinite(log_k):
        raise ValueError("log_pressure_ratio and log_k must be finite")


def _reaction_path(
    nu: np.ndarray,
    n0: np.ndarray,
    log_pressure_ratio: float,
    log_k: float,
    fugacity: Fugacity,
) -> tuple[
    float, float, Callable[[float], tuple[np.ndarray, np.ndarray, np.ndarray, float]]
]:
    """Compute bounds and state function for the reaction path."""
    pos = nu > 0
    neg = nu < 0

    low = float(np.max(-n0[pos] / nu[pos]))
    high = float(np.min(-n0[neg] / nu[neg]))

    if not (math.isfinite(low) and math.isfinite(high) and low < high):
        raise ValueError("invalid extent bounds")

    left = np.maximum(n0 + nu * low, 0.0)
    right = np.maximum(n0 + nu * high, 0.0)

    def state(s: float) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
        n = (1.0 - s) * left + s * right
        n_sum = n.sum()
        if not math.isfinite(n_sum) or n_sum <= 0:
            raise ValueError("total moles must be finite and positive")
        y = n / n_sum
        if not np.all(np.isfinite(y)):
            raise ValueError("y must be finite")
        phi = np.asarray(fugacity(y.tolist()), dtype=np.float64)
        if phi.shape != y.shape:
            raise ValueError("fugacity output shape mismatch")
        if not np.all(np.isfinite(phi)) or np.any(phi <= 0):
            raise ValueError("phi must be finite and strictly positive")

        # Compute log(y) only for active species (nu != 0) to avoid 0*log(0)
        # and handle inert species (y=0) correctly.
        active = nu != 0
        log_y = np.zeros_like(y)
        if np.any(active):
            y_active = y[active]
            # Ensure strictly positive for log calculation
            if np.any(y_active <= 0):
                raise ValueError(
                    "active species mole fractions must be strictly positive"
                )
            log_y[active] = np.log(y_active)

        residual = float(
            nu @ (log_y + np.log(phi)) + nu.sum() * log_pressure_ratio - log_k
        )
        return n, y, phi, residual

    return low, high, state


def find_equilibrium(
    coefficients: tuple[float, ...],
    feed_moles: tuple[float, ...],
    log_pressure_ratio: float,
    log_k: float,
    fugacity: Fugacity,
) -> Solution:
    """Find the equilibrium extent for a single reaction.

    Parameters
    ----------
    coefficients : tuple of float
        Stoichiometric coefficients (negative for reactants, positive for products).
    feed_moles : tuple of float
        Initial moles of each species.
    log_pressure_ratio : float
        Natural log of (P / P_ref).
    log_k : float
        Natural log of the equilibrium constant.
    fugacity : callable
        Function mapping mole fractions to fugacity coefficients.

    Returns
    -------
    Solution
        Equilibrium state.
    """
    nu = np.asarray(coefficients, dtype=np.float64)
    n0 = np.asarray(feed_moles, dtype=np.float64)

    _validate_inputs(nu, n0, log_pressure_ratio, log_k)

    low, high, state = _reaction_path(nu, n0, log_pressure_ratio, log_k, fugacity)

    def residual(s: float) -> float:
        return state(s)[3]

    eps = 1e-12
    r_low = residual(eps)
    r_high = residual(1.0 - eps)
    if not (r_low < 0 and r_high > 0):
        raise ValueError("residual does not bracket zero")

    s_root, info = brentq(
        residual, eps, 1.0 - eps, xtol=1e-14, rtol=1e-14, full_output=True
    )

    n, y, phi, res = state(s_root)
    if not info.converged:
        raise RuntimeError("brentq did not converge")
    if not math.isfinite(res) or abs(res) > RESIDUAL_LIMIT:
        raise RuntimeError("residual too large at solution")

    return Solution(
        extent=float(s_root * (high - low) + low),
        outlet_moles=n.tolist(),
        outlet_mole_fractions=y.tolist(),
        fugacity_coefficients=phi.tolist(),
        log_residual=res,
        iterations=info.iterations,
    )
