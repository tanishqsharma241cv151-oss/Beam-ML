
from pathlib import Path
import sys
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.beamml_fem_reference import fem_reference
from src.beamml_design import design_three_span_beam
from src.beamml_materials import optimize_materials

print("BEAMML — FINAL PROJECT VALIDATION")
print("=" * 65)

# ------------------------------------------
# TEST 1 — FEM equilibrium
# ------------------------------------------

b, D = 0.250, 0.500
I = b * D**3 / 12

w = 8 + 12 + 25 * b * D

beam = {
    "n_spans": 3,
    "E_GPa": 30.0,
    "left_support": 1,
    "right_support": 0
}

for i in range(1, 5):

    active = i <= 3

    beam[f"L{i}"] = 5.0 if active else 0.0
    beam[f"I{i}"] = I if active else 0.0
    beam[f"w{i}"] = w if active else 0.0
    beam[f"P{i}"] = 60.0 if i == 2 else 0.0
    beam[f"aP{i}"] = 0.5 if active else 0.0

fem = fem_reference(pd.Series(beam))

total_load = 3 * 5 * w + 60

total_reaction = np.sum(
    np.asarray(fem["reactions_kN"])[:4]
)

force_error = abs(total_load - total_reaction)

assert force_error < 0.01, (
    f"FEM equilibrium failed: {force_error}"
)

print(f"[PASS] FEM force equilibrium: {force_error:.6f} kN")


# ------------------------------------------
# TEST 2 — Internal moment continuity
# ------------------------------------------

moments = np.asarray(
    fem["bending_moment_kNm"]
)[:3]

continuity_error = max(
    abs(moments[0, -1] - moments[1, 0]),
    abs(moments[1, -1] - moments[2, 0])
)

assert continuity_error < 0.01

print(
    f"[PASS] Moment continuity: "
    f"{continuity_error:.6f} kN.m"
)


# ------------------------------------------
# TEST 3 — RCC design engine
# ------------------------------------------

design = design_three_span_beam(
    lengths=(5, 5, 5),
    dead_udl=(8, 8, 8),
    live_udl=(12, 12, 12),
    live_point=(0, 60, 0),
    b=250,
    D=500,
    dead_includes_self_weight=False,
    review_margin=0.05
)

assert not design["needs_revision"]
assert len(design["envelope"]) == 3
assert len(design["reinforcement"]) == 6
assert len(design["shear"]) == 3

print("[PASS] Preliminary RCC design engine")


# ------------------------------------------
# TEST 4 — Multi-objective optimizer
# ------------------------------------------

all_sections, feasible, winners = optimize_materials(
    lengths=(5, 5, 5),
    dead_udl=(8, 8, 8),
    live_udl=(12, 12, 12),
    live_point=(0, 60, 0),
    dead_includes_self_weight=False,
    review_margin=0.05
)

assert len(all_sections) == 30
assert len(feasible) == 18

print("[PASS] Optimization: 30 sections evaluated")
print("[PASS] Optimization: 18 preliminarily feasible")


# ------------------------------------------
# TEST 5 — Expected design winners
# ------------------------------------------

expected = {
    "Minimum concrete": "250 x 500",
    "Minimum cost": "230 x 550",
    "Minimum carbon": "230 x 550"
}

for objective, section in expected.items():

    actual = winners.loc[
        winners["Objective"] == objective,
        "Section"
    ].iloc[0]

    assert actual == section, (
        f"{objective}: expected {section}, got {actual}"
    )

    print(f"[PASS] {objective}: {actual} mm")


# ------------------------------------------
# TEST 6 — Cost and carbon consistency
# ------------------------------------------

for _, row in feasible.iterrows():

    expected_cost = (
        row["Concrete_m3"] * 7500
        + row["Total_steel_kg"] * 75
    )

    expected_carbon = (
        row["Concrete_m3"] * 300
        + row["Total_steel_kg"] * 1.8
    )

    assert np.isclose(
        row["Material_cost_INR"],
        expected_cost
    )

    assert np.isclose(
        row["Total_CO2e_kg"],
        expected_carbon
    )

print("[PASS] Cost and carbon arithmetic")

print("\n" + "=" * 65)
print("ALL SMOKE TESTS PASSED")
print("=" * 65)
print("Note: These are consistency checks, not")
print("complete structural design verification.")
