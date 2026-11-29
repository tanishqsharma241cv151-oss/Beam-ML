
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from itertools import product

from src.beamml_fem_reference import fem_reference


def calculate_action_envelopes(
    lengths,
    dead_udl,
    live_udl,
    live_point,
    width_mm,
    depth_mm,
    dead_includes_self_weight=False
):
    """
    Factored FEM moment and shear envelopes
    for a three-span continuous beam.

    Uses 8 live-load patterns and 1.5(DL + LL).

    Matches the preliminary RCC design assumptions:
    fixed left end, interior vertical supports,
    roller right end, gross uniform section inertia.
    """

    lengths = np.asarray(lengths, dtype=float)
    dead = np.asarray(dead_udl, dtype=float)
    live = np.asarray(live_udl, dtype=float)
    point = np.asarray(live_point, dtype=float)

    if any(len(v) != 3 for v in (
        lengths, dead, live, point
    )):
        raise ValueError(
            "Expected three values for each span input."
        )

    if (
        np.any(lengths <= 0)
        or np.any(dead < 0)
        or np.any(live < 0)
        or np.any(point < 0)
    ):
        raise ValueError("Invalid beam loading or geometry.")

    b = width_mm / 1000
    D = depth_mm / 1000

    inertia = b * D**3 / 12
    self_weight = b * D * 25.0

    if not dead_includes_self_weight:
        dead = dead + self_weight

    M_max = np.full((3, 51), -np.inf)
    M_min = np.full((3, 51), np.inf)

    V_max = np.full((3, 51), -np.inf)
    V_min = np.full((3, 51), np.inf)

    for pattern in product([0, 1], repeat=3):

        beam = {
            "n_spans": 3,
            "E_GPa": 30.0,
            "left_support": 1,
            "right_support": 0
        }

        for i in range(1, 5):

            if i <= 3:
                j = i - 1

                beam[f"L{i}"] = lengths[j]
                beam[f"I{i}"] = inertia

                beam[f"w{i}"] = 1.5 * (
                    dead[j] + pattern[j] * live[j]
                )

                beam[f"P{i}"] = (
                    1.5 * pattern[j] * point[j]
                )

                beam[f"aP{i}"] = 0.5

            else:
                beam[f"L{i}"] = 0.0
                beam[f"I{i}"] = 0.0
                beam[f"w{i}"] = 0.0
                beam[f"P{i}"] = 0.0
                beam[f"aP{i}"] = 0.0

        fem = fem_reference(pd.Series(beam))

        M = np.asarray(
            fem["bending_moment_kNm"],
            dtype=float
        )[:3]

        V = np.asarray(
            fem["shear_force_kN"],
            dtype=float
        )[:3]

        if M.shape != (3, 51) or V.shape != (3, 51):
            raise ValueError(
                "Unexpected FEM diagram dimensions."
            )

        M_max = np.maximum(M_max, M)
        M_min = np.minimum(M_min, M)

        V_max = np.maximum(V_max, V)
        V_min = np.minimum(V_min, V)

    rows = []

    for j in range(3):
        rows.append({
            "Span": j + 1,
            "Max_sagging_kNm": max(
                0.0, float(M_max[j].max())
            ),
            "Max_hogging_kNm": max(
                0.0, float(-M_min[j].min())
            ),
            "Max_absolute_shear_kN": float(
                max(
                    np.max(np.abs(V_max[j])),
                    np.max(np.abs(V_min[j]))
                )
            )
        })

    return {
        "lengths": lengths,
        "M_max": M_max,
        "M_min": M_min,
        "V_max": V_max,
        "V_min": V_min,
        "summary": pd.DataFrame(rows)
    }


def plot_action_envelopes(result):
    """Plot factored moment and shear envelopes."""

    lengths = result["lengths"]

    fig, axes = plt.subplots(
        2, 1,
        figsize=(12, 8),
        sharex=True
    )

    configurations = [
        (
            "M_max", "M_min",
            "Bending Moment Envelope",
            "Moment (kN.m)"
        ),
        (
            "V_max", "V_min",
            "Shear Force Envelope",
            "Shear (kN)"
        )
    ]

    for ax, (upper, lower, title, ylabel) in zip(
        axes, configurations
    ):

        offset = 0.0

        for j, L in enumerate(lengths):

            x = np.linspace(
                offset, offset + L, 51
            )

            ax.plot(
                x,
                result[upper][j],
                linewidth=2,
                label="Upper envelope" if j == 0 else None
            )

            ax.plot(
                x,
                result[lower][j],
                linewidth=2,
                linestyle="--",
                label="Lower envelope" if j == 0 else None
            )

            offset += L

        for x_support in np.r_[
            0, np.cumsum(lengths)
        ]:
            ax.axvline(
                x_support,
                color="gray",
                linestyle=":",
                alpha=0.5
            )

        ax.axhline(0, color="black", linewidth=0.8)
        ax.set_title(title)
        ax.set_ylabel(ylabel)
        ax.grid(alpha=0.2)
        ax.legend()

    axes[-1].set_xlabel(
        "Distance along beam (m)"
    )

    fig.suptitle(
        "BeamML — Factored FEM Design Envelopes",
        fontsize=14
    )

    fig.tight_layout()

    return fig
