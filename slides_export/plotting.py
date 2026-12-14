"""Shared plotting of exchange-workflow results: palette, axes style and the panels of a VAMPIRE scan.

Each draw_* function draws one panel onto the Axes it is given, so a script can put
it in a figure of its own or stack it with others over a shared temperature axis.
"""

from __future__ import annotations

import numpy as np
from matplotlib.axes import Axes
from pymatgen.io.vampire import VampireOutput

SERIES_COLORS = [
    "#2a78d6",  # blue
    "#1baf7a",  # aqua
    "#eda100",  # yellow
    "#008300",  # green
    "#4a3aa7",  # violet
    "#e34948",  # red
    "#e87ba4",  # magenta
    "#eb6834",  # orange
]
INK_MUTED = "#898781"
GRIDLINE = "#e1e0d9"
TOTAL_COLOR = "black"
FIT_COLOR = SERIES_COLORS[5]  # red
FIT_WINDOW_ALPHA = 0.07
COMPONENT_ALPHA = 0.5  # sublattice and axis curves, behind the bold mean

# Curie-Weiss fit window (see ``curie_weiss_fit``): the lowest temperature the
# window may reach, in units of T_c; the top fraction of the allowed range taken
# as certainly linear; how many standard errors the leading edge of the window
# may drift off the line before it stops widening; how many candidates in a row
# must fail that test to stop the widening; and the number of points the edge
# test averages over, which is also the shortest window worth fitting.
CW_TC_FLOOR = 1.5
CW_ANCHOR_FRAC = 0.25
CW_NOISE_TOL = 2.0
CW_STOP_RUN = 3
CW_MIN_POINTS = 8


# --- Axes ------------------------------------------------------------------------------


def style_axes(axes: Axes, ylabel: str) -> None:
    """Give `axes` the shared grid, spines and y label."""
    axes.set_ylabel(ylabel)
    axes.grid(color=GRIDLINE, linewidth=0.5)
    axes.spines[["top", "right"]].set_visible(False)


def mark_transitions(axes: Axes, monte_carlo_tc: float | None, experimental_tc: float | None = None) -> None:
    """Draw the Monte Carlo Tc dashed and, if given, the experimental Tc dotted on `axes`."""
    if monte_carlo_tc is not None:
        axes.axvline(
            monte_carlo_tc, color=INK_MUTED, linestyle="--", linewidth=1.2, label=f"MC $T_c$ = {monte_carlo_tc:.0f} K"
        )
    if experimental_tc is not None:
        axes.axvline(
            experimental_tc, color=INK_MUTED, linestyle=":", linewidth=1.2, label=f"exp. $T_c$ = {experimental_tc:.0f} K"
        )


# --- Panels of a VAMPIRE scan ----------------------------------------------------------


def draw_magnetisation(axes: Axes, scan: VampireOutput, material_labels: list[str]) -> None:
    """Draw the total M/M_sat of `scan` bold and each material's thin, labelled by `material_labels`."""
    axes.plot(scan.temperature, scan.magnetisation, color=TOTAL_COLOR, linewidth=2, label="total")
    for index, (magnetisation, label) in enumerate(zip(scan.material_magnetisation, material_labels, strict=True)):
        axes.plot(
            scan.temperature, magnetisation, color=SERIES_COLORS[index % len(SERIES_COLORS)],
            linewidth=1.5, alpha=COMPONENT_ALPHA, label=label,
        )
    style_axes(axes, r"$M / M_\mathrm{sat}$")


def draw_specific_heat(axes: Axes, scan: VampireOutput) -> None:
    """Draw the specific heat of `scan`."""
    axes.plot(scan.temperature, scan.specific_heat, color=SERIES_COLORS[0], linewidth=2)
    style_axes(axes, r"$C_v$ (VAMPIRE units)")


def draw_susceptibility(axes: Axes, scan: VampireOutput, with_components: bool = False) -> None:
    """Draw the mean susceptibility of `scan` bold and, if asked, its x, y and z components thin."""
    axes.plot(scan.temperature, scan.susceptibility, color=SERIES_COLORS[0], linewidth=2, label="mean")
    if with_components:
        for index, (axis_name, component) in enumerate(zip("xyz", scan.susceptibility_components, strict=True)):
            axes.plot(
                scan.temperature, component, color=SERIES_COLORS[index + 1],
                linewidth=1.5, alpha=COMPONENT_ALPHA, label=rf"$\chi_{axis_name}$",
            )
    style_axes(axes, r"$\chi$ (VAMPIRE units)")


def draw_inverse_susceptibility(
    axes: Axes, scan: VampireOutput, monte_carlo_tc: float | None
) -> dict[str, float] | None:
    """Draw 1/chi of `scan` with the Curie-Weiss fit of its tail; return the fit, or None without one.

    Only the mean chi is inverted, since its components are too noisy to divide by.
    The fit needs the Monte Carlo Tc to place its window.
    """
    temperature = np.array(scan.temperature)
    susceptibility = np.array(scan.susceptibility)
    is_positive = susceptibility > 0  # a Monte Carlo run can give chi <= 0, which has no inverse
    temperature, inverse_susceptibility = temperature[is_positive], 1 / susceptibility[is_positive]
    axes.plot(temperature, inverse_susceptibility, color=SERIES_COLORS[0], linewidth=2)
    style_axes(axes, r"$1/\chi$ (VAMPIRE units)")

    fit = None if monte_carlo_tc is None else curie_weiss_fit(temperature, inverse_susceptibility, monte_carlo_tc)
    if fit is None:
        return None
    line_temperature = np.array([fit["theta"], temperature.max()])
    axes.plot(
        line_temperature, fit["slope"] * line_temperature + fit["intercept"], color=FIT_COLOR, linestyle="--",
        linewidth=1.5, label=rf"Curie-Weiss fit ($T \geq$ {fit['t_start']:.0f} K), $\theta$ = {fit['theta']:.0f} K",
    )
    axes.axvspan(fit["t_start"], temperature.max(), color=FIT_COLOR, alpha=FIT_WINDOW_ALPHA, linewidth=0)
    axes.scatter(fit["theta"], 0.0, color=FIT_COLOR, s=30, zorder=4)
    axes.set_ylim(bottom=0)
    return fit


# --- Curie-Weiss fit -------------------------------------------------------------------


def curie_weiss_fit(t: np.ndarray, inv_chi: np.ndarray, tc: float) -> dict[str, float] | None:
    """Fit 1/chi = a (T - theta) over the widest window that is still linear.

    The window always ends at the highest temperature sampled and grows
    downwards; the search never reaches below ``CW_TC_FLOOR * T_c``, because
    the critical region bends 1/chi over long before T_c itself and a window
    that dips into it drags the intercept towards the Monte Carlo T_c - which
    would make the mean-field estimate agree with it for the wrong reason.

    "Still linear" is judged against the run's own noise: the topmost
    ``CW_ANCHOR_FRAC`` of the allowed points is taken as certainly linear and
    its residual scatter is the reference sigma. The start is then walked down
    point by point, and each candidate is judged on the *mean* residual of the
    lowest ``CW_MIN_POINTS`` points in the window, accepted while that stays
    within ``CW_NOISE_TOL`` standard errors of zero. Testing the leading edge
    rather than the scatter of the whole window is what makes the cut sharp:
    a bend that has only reached the bottom few points is diluted to nothing in
    a residual RMS taken over a hundred, but it biases those points one way, so
    averaging them (noise falls as 1/sqrt(n), bias does not) sees it.

    It takes ``CW_STOP_RUN`` rejections in a row to stop the walk, and the
    window keeps the last accepted start, so it stays contiguous with the tail.
    Requiring a run is what separates noise from curvature: a lone point can
    scatter past the threshold anywhere in the linear region and would otherwise
    cut the window far above the real bend, while curvature only grows once it
    starts, so it fails every candidate from there down.

    Returns ``None`` when too few points sit above the floor to fit, otherwise
    ``{"t_start", "slope", "intercept", "theta", "n", "sigma"}`` with ``theta``
    the x-intercept, i.e. the mean-field T_C.
    """
    order = np.argsort(t)
    t, inv_chi = t[order], inv_chi[order]

    def fit(start: int) -> tuple[float, float, float, float]:
        """Line over ``t[start:]``: slope, intercept, scatter, edge bias.

        The edge bias is the mean residual of the lowest ``CW_MIN_POINTS``
        points, i.e. the end of the window where curvature creeps in first.
        """
        slope, intercept = np.polyfit(t[start:], inv_chi[start:], 1)
        resid = inv_chi[start:] - (slope * t[start:] + intercept)
        dof = max(len(resid) - 2, 1)
        sigma = float(np.sqrt(np.sum(resid**2) / dof))
        return slope, intercept, sigma, float(np.mean(resid[:CW_MIN_POINTS]))

    (above,) = np.nonzero(t >= CW_TC_FLOOR * tc)
    if len(above) < 2 * CW_MIN_POINTS:
        return None
    first = int(above[0])

    # Anchor: the top slice of the allowed range, never shorter than the minimum
    # window, fitted on its own to measure the scatter of pure linear data.
    anchor = min(
        len(t) - int(round(CW_ANCHOR_FRAC * len(above))), len(t) - CW_MIN_POINTS
    )
    sigma_ref = fit(anchor)[2]
    max_bias = CW_NOISE_TOL * sigma_ref / np.sqrt(CW_MIN_POINTS)

    best = anchor
    failures = 0
    for start in range(anchor - 1, first - 1, -1):
        if abs(fit(start)[3]) > max_bias:
            failures += 1
            if failures >= CW_STOP_RUN:
                break
        else:
            failures = 0
            best = start

    slope, intercept, sigma, _ = fit(best)
    if slope <= 0:  # no paramagnetic tail to extrapolate along
        return None
    return {
        "t_start": float(t[best]),
        "slope": float(slope),
        "intercept": float(intercept),
        "theta": float(-intercept / slope),
        "n": len(t) - best,
        "sigma": sigma,
    }
