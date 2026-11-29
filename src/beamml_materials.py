
import numpy as np
import pandas as pd
from src.beamml_design import design_three_span_beam


def estimate_materials(
    result,
    width,
    depth,
    lengths,
    concrete_rate=7500.0,
    steel_rate=75.0,
    concrete_carbon=300.0,
    steel_carbon=1.8
):
    """
    Comparative material quantities, costs and carbon.

    Uses full-span reinforcement quantity proxies and
    approximate uniform stirrup quantities.

    NOT a bar bending schedule or final cost estimate.
    """

    steel = result["reinforcement"]
    shear = result["shear"]

    bar_dia = 20.0
    stirrup_dia = 8.0
    cover = 30.0

    bar_area = np.pi * bar_dia**2 / 4

    # Approximate unit weights (kg/m)
    bar_weight = 0.006165 * bar_dia**2
    stirrup_weight_per_m = 0.006165 * stirrup_dia**2

    concrete_volume = (
        width * depth * sum(lengths) / 1e6
    )

    stirrup_width = width - 2 * cover - stirrup_dia
    stirrup_depth = depth - 2 * cover - stirrup_dia

    if min(stirrup_width, stirrup_depth) <= 0:
        raise ValueError("Invalid stirrup dimensions")

    # Approximate centerline perimeter + hook allowance
    stirrup_length = (
        2 * (stirrup_width + stirrup_depth)
        + 20 * stirrup_dia
    ) / 1000

    longitudinal_kg = 0.0
    stirrups_kg = 0.0

    for span in range(1, 4):

        L = float(lengths[span - 1])

        top = steel[
            (steel["Span"] == span)
            & (steel["Face"] == "Top")
        ].iloc[0]

        bottom = steel[
            (steel["Span"] == span)
            & (steel["Face"] == "Bottom")
        ].iloc[0]

        shear_row = shear[
            shear["Span"] == span
        ].iloc[0]

        n_top = round(
            float(top["Ast_provided_mm2"]) / bar_area
        )

        n_bottom = round(
            float(bottom["Ast_provided_mm2"]) / bar_area
        )

        if min(n_top, n_bottom) < 2:
            raise ValueError("Invalid bar count")

        longitudinal_kg += (
            (n_top + n_bottom) * L * bar_weight
        )

        spacing = float(shear_row["Spacing_mm"])

        if not np.isfinite(spacing) or spacing <= 0:
            raise ValueError("Invalid stirrup spacing")

        count = int(np.ceil(L * 1000 / spacing)) + 1

        stirrups_kg += (
            count * stirrup_length * stirrup_weight_per_m
        )

    total_steel = longitudinal_kg + stirrups_kg

    cost = (
        concrete_volume * concrete_rate
        + total_steel * steel_rate
    )

    carbon = (
        concrete_volume * concrete_carbon
        + total_steel * steel_carbon
    )

    return {
        "Concrete_m3": concrete_volume,
        "Longitudinal_steel_kg": longitudinal_kg,
        "Stirrup_steel_kg": stirrups_kg,
        "Total_steel_kg": total_steel,
        "Material_cost_INR": cost,
        "Total_CO2e_kg": carbon
    }


def optimize_materials(
    lengths,
    dead_udl,
    live_udl,
    live_point,
    dead_includes_self_weight=False,
    review_margin=0.05,
    concrete_rate=7500.0,
    steel_rate=75.0,
    concrete_carbon=300.0,
    steel_carbon=1.8,
    widths=(230, 250, 300, 350, 400),
    depths=(350, 400, 450, 500, 550, 600)
):
    """
    Evaluate trial sections and return:
      1. All candidate sections
      2. Preliminarily feasible sections
      3. Best sections for three objectives
    """

    rows = []

    for width in widths:
        for depth in depths:

            record = {
                "Width_mm": width,
                "Depth_mm": depth,
                "Section": f"{width} x {depth}",
                "Feasible": False,
                "Issue": ""
            }

            try:
                design = design_three_span_beam(
                    lengths=lengths,
                    dead_udl=dead_udl,
                    live_udl=live_udl,
                    live_point=live_point,
                    b=float(width),
                    D=float(depth),
                    dead_includes_self_weight=(
                        dead_includes_self_weight
                    ),
                    review_margin=review_margin
                )

                if design["needs_revision"]:
                    record["Issue"] = (
                        "Failed implemented design checks"
                    )

                else:
                    quantities = estimate_materials(
                        result=design,
                        width=width,
                        depth=depth,
                        lengths=lengths,
                        concrete_rate=concrete_rate,
                        steel_rate=steel_rate,
                        concrete_carbon=concrete_carbon,
                        steel_carbon=steel_carbon
                    )

                    record.update(quantities)
                    record["Feasible"] = True

            except Exception as exc:
                record["Issue"] = str(exc)

            rows.append(record)

    all_candidates = pd.DataFrame(rows)

    feasible = (
        all_candidates[all_candidates["Feasible"]]
        .copy()
        .reset_index(drop=True)
    )

    if feasible.empty:
        return all_candidates, feasible, pd.DataFrame()

    # Cost-carbon Pareto front
    costs = feasible["Material_cost_INR"].to_numpy()
    carbons = feasible["Total_CO2e_kg"].to_numpy()

    pareto = []

    for i in range(len(feasible)):

        dominated = np.any(
            (costs <= costs[i])
            & (carbons <= carbons[i])
            & (
                (costs < costs[i])
                | (carbons < carbons[i])
            )
        )

        pareto.append(not dominated)

    feasible["Pareto_optimal"] = pareto

    objectives = [
        ("Minimum concrete", "Concrete_m3"),
        ("Minimum cost", "Material_cost_INR"),
        ("Minimum carbon", "Total_CO2e_kg")
    ]

    winners = []

    for name, metric in objectives:

        best = feasible.loc[feasible[metric].idxmin()]

        winners.append({
            "Objective": name,
            "Section": best["Section"],
            "Width_mm": best["Width_mm"],
            "Depth_mm": best["Depth_mm"],
            "Concrete_m3": best["Concrete_m3"],
            "Total_steel_kg": best["Total_steel_kg"],
            "Material_cost_INR": best["Material_cost_INR"],
            "Total_CO2e_kg": best["Total_CO2e_kg"]
        })

    winners = pd.DataFrame(winners)

    return all_candidates, feasible, winners
