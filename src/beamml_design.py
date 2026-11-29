
from itertools import product
import numpy as np
import pandas as pd

from src.beamml_fem_reference import fem_reference


def design_three_span_beam(
    lengths=(5.0, 5.0, 5.0),
    dead_udl=(8.0, 8.0, 8.0),
    live_udl=(12.0, 12.0, 12.0),
    live_point=(0.0, 60.0, 0.0),
    b=300.0,
    D=450.0,
    dead_includes_self_weight=False,
    review_margin=0.05
):
    """
    Preliminary 3-span RCC design for M25/Fe415.

    Fixed left end, roller right end.
    Equal rectangular section in every span.
    Factored gravity loads: 1.5(DL + LL).
    Uses approximate IS 456 section-level checks.

    Not a construction-ready beam design.
    """

    lengths = np.asarray(lengths, dtype=float)
    dead_udl = np.asarray(dead_udl, dtype=float)
    live_udl = np.asarray(live_udl, dtype=float)
    live_point = np.asarray(live_point, dtype=float)

    for name, values in [
        ("lengths", lengths),
        ("dead_udl", dead_udl),
        ("live_udl", live_udl),
        ("live_point", live_point)
    ]:
        if values.shape != (3,) or not np.all(
            np.isfinite(values)
        ):
            raise ValueError(
                f"{name} must contain three finite values."
            )

    if (
        np.any(lengths <= 0)
        or np.any(dead_udl < 0)
        or np.any(live_udl < 0)
        or np.any(live_point < 0)
        or b <= 0
        or D <= 0
        or review_margin < 0
    ):
        raise ValueError("Invalid dimensions or loads.")

    # Material and trial reinforcement assumptions
    fck, fy, E_GPa = 25.0, 415.0, 30.0
    cover, stirrup_dia, bar_dia = 30.0, 8.0, 20.0

    d = D - cover - stirrup_dia - bar_dia / 2

    if d <= 0:
        raise ValueError("Effective depth must be positive.")

    I = (b / 1000) * (D / 1000)**3 / 12
    self_weight = (b / 1000) * (D / 1000) * 25

    total_dead = dead_udl.copy()

    if not dead_includes_self_weight:
        total_dead += self_weight

    # ---------------------------------------------
    # 1. FEM design-action envelopes
    # ---------------------------------------------

    base = {
        "n_spans": 3,
        "E_GPa": E_GPa,
        "left_support": 1,
        "right_support": 0
    }

    for i in range(1, 5):
        active = i <= 3

        base[f"L{i}"] = lengths[i-1] if active else 0.0
        base[f"I{i}"] = I if active else 0.0
        base[f"w{i}"] = 0.0
        base[f"P{i}"] = 0.0
        base[f"aP{i}"] = 0.5 if active else 0.0

    action_rows = []

    for pattern in product([0, 1], repeat=3):
        case = base.copy()

        for i in range(1, 4):
            j = i - 1

            case[f"w{i}"] = 1.5 * (
                total_dead[j] + pattern[j] * live_udl[j]
            )

            case[f"P{i}"] = (
                1.5 * pattern[j] * live_point[j]
            )

        fem = fem_reference(pd.Series(case))

        M = np.asarray(
            fem["bending_moment_kNm"], dtype=float
        )[:3]

        V = np.asarray(
            fem["shear_force_kN"], dtype=float
        )[:3]

        for j in range(3):
            action_rows.append({
                "Span": j + 1,
                "Pattern": "".join(map(str, pattern)),
                "M_negative": float(np.min(M[j])),
                "M_positive": float(np.max(M[j])),
                "V_absolute": float(np.max(np.abs(V[j])))
            })

    actions = pd.DataFrame(action_rows)

    envelope = actions.groupby("Span").agg(
        Mu_negative=("M_negative", "min"),
        Mu_positive=("M_positive", "max"),
        Vu=("V_absolute", "max")
    ).reset_index()

    # ---------------------------------------------
    # 2. Longitudinal reinforcement
    # ---------------------------------------------

    bar_area = np.pi * bar_dia**2 / 4
    Ast_min = 0.85 * b * d / fy
    Ast_max = 0.04 * b * D
    xu_lim = 0.48 * d

    Mu_lim = (
        0.36 * fck * b * xu_lim
        * (d - 0.42 * xu_lim) / 1e6
    )

    available_width = b - 2 * (cover + stirrup_dia)
    min_spacing = max(bar_dia, 25.0)

    steel_rows = []

    for _, row in envelope.iterrows():
        for face, Mu in [
            ("Top", max(0.0, -row["Mu_negative"])),
            ("Bottom", max(0.0, row["Mu_positive"]))
        ]:

            selected = None

            if Mu <= Mu_lim:
                discriminant = (
                    d**2
                    - 1.68 * Mu * 1e6 / (0.36 * fck * b)
                )

                xu_required = (
                    d - np.sqrt(max(0.0, discriminant))
                ) / 0.84

                Ast_required = (
                    0.36 * fck * b * xu_required
                    / (0.87 * fy)
                )

                Ast_design = max(Ast_required, Ast_min)

                for n in range(2, 11):
                    Ast = n * bar_area

                    xu = (
                        0.87 * fy * Ast
                        / (0.36 * fck * b)
                    )

                    Mu_capacity = (
                        0.87 * fy * Ast
                        * (d - 0.42 * xu) / 1e6
                    )

                    clear_spacing = (
                        available_width - n * bar_dia
                    ) / (n - 1)

                    if (
                        Ast >= Ast_design
                        and Ast <= Ast_max
                        and xu <= xu_lim
                        and clear_spacing >= min_spacing
                        and Mu_capacity >=
                            (1 + review_margin) * Mu
                    ):
                        selected = {
                            "Bars": f"{n}-{int(bar_dia)} mm",
                            "Ast_required_mm2": Ast_design,
                            "Ast_provided_mm2": Ast,
                            "Capacity_kNm": Mu_capacity,
                            "Clear_spacing_mm": clear_spacing,
                            "Status": "PRELIMINARY OK"
                        }
                        break

            if selected is None:
                selected = {
                    "Bars": "REVISE SECTION",
                    "Ast_required_mm2": np.nan,
                    "Ast_provided_mm2": np.nan,
                    "Capacity_kNm": np.nan,
                    "Clear_spacing_mm": np.nan,
                    "Status": "REVISE"
                }

            steel_rows.append({
                "Span": int(row["Span"]),
                "Face": face,
                "Mu_kNm": float(Mu),
                **selected
            })

    reinforcement = pd.DataFrame(steel_rows)

    # ---------------------------------------------
    # 3. Preliminary shear reinforcement
    # ---------------------------------------------

    Asv = 2 * np.pi * stirrup_dia**2 / 4
    fyv = min(fy, 415.0)

    # Assumed two continuous 20 mm longitudinal bars
    # Actual continuity must be verified separately
    pt = 100 * 2 * bar_area / (b * d)

    pt_table = np.array([
        0.15, 0.25, 0.50, 0.75, 1.00,
        1.25, 1.50, 1.75, 2.00, 2.25,
        2.50, 2.75, 3.00
    ])

    tau_table_M25 = np.array([
        0.29, 0.36, 0.49, 0.57, 0.64,
        0.70, 0.74, 0.78, 0.82, 0.85,
        0.88, 0.90, 0.92
    ])

    tau_c = float(np.interp(
        pt, pt_table, tau_table_M25
    ))

    tau_c_max = 3.10
    Vc = tau_c * b * d

    shear_rows = []

    for _, row in envelope.iterrows():
        Vu = float(row["Vu"])
        tau_v = Vu * 1000 / (b * d)

        selected_spacing = None
        selected_capacity = np.nan

        for spacing in range(300, 24, -25):
            if spacing > min(0.75 * d, 300):
                continue

            if Asv / spacing < 0.4 * b / (0.87 * fyv):
                continue

            Vus = 0.87 * fyv * Asv * d / spacing
            capacity = (Vc + Vus) / 1000

            if (
                tau_v <= tau_c_max
                and capacity >=
                    (1 + review_margin) * Vu
            ):
                selected_spacing = spacing
                selected_capacity = capacity
                break

        shear_rows.append({
            "Span": int(row["Span"]),
            "Vu_kN": Vu,
            "tau_v": tau_v,
            "tau_c": tau_c,
            "Stirrups": (
                "2-legged 8 mm"
                if selected_spacing is not None
                else "REVISE"
            ),
            "Spacing_mm": selected_spacing,
            "Capacity_kN": selected_capacity,
            "Status": (
                "PRELIMINARY OK"
                if selected_spacing is not None
                else "REVISE"
            )
        })

    shear = pd.DataFrame(shear_rows)

    # ---------------------------------------------
    # 4. Report results and outstanding checks
    # ---------------------------------------------

    needs_revision = (
        (reinforcement["Status"] == "REVISE").any()
        or (shear["Status"] == "REVISE").any()
    )

    return {
        "section": {
            "b_mm": b,
            "D_mm": D,
            "d_mm": d,
            "I_m4": I,
            "self_weight_kNm": self_weight,
            "Mu_lim_kNm": Mu_lim
        },
        "envelope": envelope,
        "reinforcement": reinforcement,
        "shear": shear,
        "needs_revision": bool(needs_revision),
        "warnings": [
            "Preliminary gravity-load design only.",
            "Confirm whether dead load includes self-weight.",
            "Check load combinations and actual support conditions.",
            "Verify shear at critical sections near supports.",
            "Verify bar continuity, anchorage and development length.",
            "Verify deflection, cracking and serviceability.",
            "Verify torsion, detailing and other applicable checks.",
            "Do not use as construction-ready reinforcement design."
        ]
    }
