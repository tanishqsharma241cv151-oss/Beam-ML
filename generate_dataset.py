#!/usr/bin/env python3
"""
BeamML - Stage 4: synthetic dataset generator
=============================================
Samples random continuous beams (1-4 spans), solves each one with the FEM solver
(Structure2D from fem2d.py) and writes inputs + computed responses to a CSV.

    python generate_dataset.py                    # 20,000 beams -> beamml_dataset.csv
    python generate_dataset.py --n 50000 --seed 1 --out big.csv
    python generate_dataset.py --verify 0         # skip the cross-check against beamml_fem.py
    python generate_dataset.py --max-defl-ratio 0 # keep ALL beams, even absurdly flexible ones

Units: kN, m  ->  E in GPa (column) / kN/m^2 (solver), I in m^4, w in kN/m, P in kN,
moments in kN.m, deflections in mm.  Sign convention: gravity loads, sagging moment +ve,
hogging -ve, reactions +ve upward.

If your solver file has a different name, change the single import below.
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np
import pandas as pd

from fem2d import Structure2D          # <- the FEM solver

MAX_SPANS = 4
SUPPORT_NAMES = {0: "pinned/roller", 1: "fixed", 2: "free"}
# material mix: (E in GPa, probability)  steel, concrete M30, concrete M25, aluminium, timber
MATERIALS = [(200.0, 0.30), (30.0, 0.25), (25.0, 0.20), (70.0, 0.15), (11.0, 0.10)]
RANGES = dict(L=(2.0, 10.0), I=(5e-4, 1e-2), w=(5.0, 50.0), P=(10.0, 150.0), aP=(0.1, 0.9))
P_UDL, P_POINT, P_PRISMATIC = 0.8, 0.5, 0.5     # chance of a UDL on a span / a point load on a span / same I in every span
SPAN_PROBS = [0.15, 0.30, 0.30, 0.25]            # chance of 1, 2, 3, 4 spans
END_PROBS = [0.45, 0.35, 0.20]                   # end support: pinned/roller, fixed, free


# ------------------------------------------------------------------ sampling
def is_stable(n, left, right):
    """Enough vertical restraint to carry the load (vertical supports, or one fixed end)."""
    V = (left != 2) + (right != 2) + (n - 1)
    return V >= 2 or (V >= 1 and (left == 1 or right == 1))


def sample_config(rng):
    """One random beam. Arrays are length MAX_SPANS, zero-padded beyond n_spans."""
    while True:
        n = int(rng.choice([1, 2, 3, 4], p=SPAN_PROBS))
        left, right = (int(rng.choice([0, 1, 2], p=END_PROBS)) for _ in range(2))
        if is_stable(n, left, right):
            break
    E = float(rng.choice([m[0] for m in MATERIALS], p=[m[1] for m in MATERIALS]))
    L, I, w, P, aP = (np.zeros(MAX_SPANS) for _ in range(5))
    L[:n] = rng.uniform(*RANGES["L"], n)
    lo, hi = np.log(RANGES["I"][0]), np.log(RANGES["I"][1])
    I[:n] = np.exp(rng.uniform(lo, hi)) if rng.random() < P_PRISMATIC else np.exp(rng.uniform(lo, hi, n))
    for i in range(n):
        if rng.random() < P_UDL:
            w[i] = rng.uniform(*RANGES["w"])
        if rng.random() < P_POINT:
            P[i] = rng.uniform(*RANGES["P"])
            aP[i] = rng.uniform(*RANGES["aP"])           # position as a fraction of the span
    if not (w.any() or P.any()):                         # never an unloaded beam
        w[0] = rng.uniform(*RANGES["w"])
    return dict(n_spans=n, E_GPa=E, left=left, right=right, L=L, I=I, w=w, P=P, aP=aP)


# --------------------------------------------------------------------- solve
def solve_config(c, pts=201):
    """Run the FEM solver on one configuration and extract the response columns."""
    n = c["n_spans"]
    E = c["E_GPa"] * 1e6                                  # GPa -> kN/m^2
    s = Structure2D()
    xs = np.concatenate([[0.0], np.cumsum(c["L"][:n])])
    nodes = [s.add_node(x, 0.0) for x in xs]
    members = []
    for i in range(n):
        m = s.add_member(nodes[i], nodes[i + 1], E, 0.05, c["I"][i])    # A is irrelevant: no axial load
        if c["w"][i]:
            s.add_member_load(m, c["w"][i])
        if c["P"][i]:
            s.add_point_load(m, c["aP"][i] * c["L"][i], Fy=-c["P"][i])
        members.append(m)

    kinds = [None if k == 2 else ("fixed" if k == 1 else "roller") for k in (c["left"], c["right"])]
    support_kinds = [kinds[0]] + ["roller"] * (n - 1) + [kinds[1]]
    first = next(i for i, k in enumerate(support_kinds) if k is not None)
    if support_kinds[first] == "roller":
        support_kinds[first] = "pinned"                   # one horizontal restraint (no effect on vertical loads)
    for node, k in zip(nodes, support_kinds):
        if k is not None:
            s.add_support(node, k)
    res = s.solve()

    # equilibrium check (forces and moments about x = 0) - guards against any bad solve
    x0 = xs[:-1]
    total = float((c["w"] * c["L"]).sum() + c["P"].sum())
    mom_loads = float((c["w"][:n] * c["L"][:n] * (x0 + c["L"][:n] / 2)).sum()
                      + (c["P"][:n] * (x0 + c["aP"][:n] * c["L"][:n])).sum())
    Ry = sum(q["Ry"] for q in res.reactions)
    mom = sum(q["M"] + q["x"] * q["Ry"] for q in res.reactions)
    ok = abs(Ry - total) <= 1e-7 * max(total, 1) and abs(mom - mom_loads) <= 1e-7 * max(abs(mom_loads), 1)

    out = {}
    by_node = {q["node"]: q["Ry"] for q in res.reactions}
    for k in range(MAX_SPANS + 1):
        out[f"R{k + 1}"] = by_node.get(nodes[k], 0.0) if k <= n else 0.0
    resp = [res.member_response(m, pts) for m in members]
    for k in range(MAX_SPANS + 1):                        # moment at each support / span end
        if k < n:
            out[f"Msup{k + 1}"] = float(resp[k]["M"][0])
        elif k == n:
            out[f"Msup{k + 1}"] = float(resp[n - 1]["M"][-1])
        else:
            out[f"Msup{k + 1}"] = 0.0
    for i in range(MAX_SPANS):
        out[f"Msag{i + 1}"] = float(max(resp[i]["M"].max(), 0.0)) if i < n else 0.0
    M = np.concatenate([r["M"] for r in resp])
    V = np.concatenate([r["V"] for r in resp])
    v = np.concatenate([r["v"] for r in resp])
    out["max_sagging_moment"] = float(max(M.max(), 0.0))
    out["max_hogging_moment"] = float(min(M.min(), 0.0))
    out["max_abs_shear"] = float(np.abs(V).max())
    out["max_defl_down_mm"] = float(max(-v.min(), 0.0) * 1000)
    out["max_defl_up_mm"] = float(max(v.max(), 0.0) * 1000)
    return out, ok


INPUT_COLS = (["n_spans", "E_GPa", "left_support", "right_support"]
              + [f"{p}{i}" for p in ("L", "I", "w", "P", "aP") for i in range(1, MAX_SPANS + 1)])
TARGET_COLS = ([f"R{k}" for k in range(1, MAX_SPANS + 2)] + [f"Msup{k}" for k in range(1, MAX_SPANS + 2)]
               + [f"Msag{i}" for i in range(1, MAX_SPANS + 1)]
               + ["max_sagging_moment", "max_hogging_moment", "max_abs_shear", "max_defl_down_mm", "max_defl_up_mm"])


def config_row(c):
    r = dict(n_spans=c["n_spans"], E_GPa=c["E_GPa"], left_support=c["left"], right_support=c["right"])
    for name in ("L", "I", "w", "P", "aP"):
        for i in range(MAX_SPANS):
            r[f"{name}{i + 1}"] = float(c[name][i])
    return r


# --------------------------------------------------------- cross-check (optional)
def cross_check(df, n_check):
    """Re-solve some rows with the independent beamml_fem.py solver and compare."""
    try:
        from beamml_fem import ContinuousBeamFEM, Span
    except ImportError:
        print("cross-check skipped (beamml_fem.py not found)")
        return
    worst_R = worst_M = worst_d = 0.0
    names = {0: "pinned", 1: "fixed", 2: "free"}
    for _, row in df.head(n_check).iterrows():
        n = int(row.n_spans)
        spans = [Span(row[f"L{i}"], row.E_GPa * 1e6, row[f"I{i}"], row[f"w{i}"],
                      [(row[f"aP{i}"] * row[f"L{i}"], row[f"P{i}"])] if row[f"P{i}"] else [])
                 for i in range(1, n + 1)]
        sup = [names[int(row.left_support)]] + ["pinned"] * (n - 1) + [names[int(row.right_support)]]
        ref = ContinuousBeamFEM(spans, sup, elements_per_span=16).solve()
        sm = ref.summary()
        Rr = np.array([q["Ry"] for q in ref.reactions])
        Rm = np.array([row[f"R{k}"] for k in range(1, n + 2)])
        scale = max(np.abs(Rr).max(), 1e-9)
        worst_R = max(worst_R, np.abs(Rr - Rm).max() / scale)
        Ms = max(abs(sm["max_sagging_moment"]), abs(sm["max_hogging_moment"]), 1e-9)
        worst_M = max(worst_M, abs(sm["max_sagging_moment"] - row.max_sagging_moment) / Ms,
                      abs(sm["max_hogging_moment"] - row.max_hogging_moment) / Ms)
        dref = sm["max_downward_deflection"] * 1000
        worst_d = max(worst_d, abs(dref - row.max_defl_down_mm) / (abs(dref) + 1e-6))
    print(f"cross-check vs beamml_fem on {n_check} rows -> worst difference: "
          f"reactions {worst_R:.1e}, moments {worst_M:.1e}, deflection {worst_d:.1e} (relative)")


# ------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, default=20000, help="number of beams")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="beamml_dataset.csv")
    ap.add_argument("--verify", type=int, default=200, help="rows to re-solve with beamml_fem.py (0 = skip)")
    ap.add_argument("--max-defl-ratio", type=float, default=0.01,
                    help="reject beams whose largest deflection exceeds this fraction of the longest span "
                         "(default 0.01 = span/100; 0 = keep everything)")
    a = ap.parse_args()

    rng = np.random.default_rng(a.seed)
    rows, bad, flexible, t0 = [], 0, 0, time.perf_counter()
    while len(rows) < a.n:
        cfg = sample_config(rng)
        try:
            tgt, ok = solve_config(cfg)
        except ValueError:                      # unstable / invalid configuration -> resample
            bad += 1
            continue
        if not ok:
            bad += 1
            continue
        if a.max_defl_ratio and (max(tgt["max_defl_down_mm"], tgt["max_defl_up_mm"]) / 1000
                                 > a.max_defl_ratio * cfg["L"].max()):
            flexible += 1                        # unrealistically flexible: small-displacement theory stops being meaningful
            continue
        rows.append({**config_row(cfg), **tgt})
        if len(rows) % 5000 == 0:
            print(f"  {len(rows)}/{a.n} beams  ({time.perf_counter() - t0:.0f} s)")
    df = pd.DataFrame(rows)[INPUT_COLS + TARGET_COLS]
    df.insert(0, "sample_id", np.arange(len(df)))
    split = np.array(["train"] * int(0.70 * a.n) + ["val"] * int(0.15 * a.n))
    split = np.concatenate([split, ["test"] * (a.n - len(split))])
    df.insert(1, "split", rng.permutation(split))
    df.to_csv(a.out, index=False, float_format="%.8g")
    print(f"wrote {a.out}: {len(df)} rows x {df.shape[1]} columns  "
          f"(rejected: {bad} invalid, {flexible} too flexible; {time.perf_counter() - t0:.0f} s)")

    info = dict(
        description="BeamML synthetic dataset: continuous beams analysed with an Euler-Bernoulli FEM solver",
        n_rows=len(df), seed=a.seed, units="kN, m, kN.m, mm (deflection); E in GPa; I in m^4",
        sign_convention="gravity loads; sagging moment +ve, hogging -ve; reactions +ve upward",
        padding="spans beyond n_spans have L, I, w, P, aP = 0; supports beyond the last one have R, Msup = 0",
        encodings=dict(left_support=SUPPORT_NAMES, right_support=SUPPORT_NAMES,
                       note="interior supports are always pinned/roller; end 2 = free means an overhang/cantilever"),
        serviceability_filter=(f"beams with max deflection > {a.max_defl_ratio} x longest span were rejected "
                               f"({flexible} rejected while sampling)" if a.max_defl_ratio else "none"),
        sampling=dict(span_probs=dict(zip([1, 2, 3, 4], SPAN_PROBS)), end_support_probs=END_PROBS,
                      materials_GPa=dict(MATERIALS), ranges=RANGES, p_udl_per_span=P_UDL,
                      p_point_load_per_span=P_POINT, p_prismatic_I=P_PRISMATIC,
                      I_distribution="log-uniform", aP="point-load position / span length"),
        inputs=INPUT_COLS, targets=TARGET_COLS,
        target_notes=dict(
            R="support reactions in order left to right (kN)",
            Msup="bending moment at each support / beam end (kN.m); 0 at pinned and free ends",
            Msag="largest sagging moment in each span (kN.m), 0 if the span has none",
            max_defl_down_mm="largest downward deflection over the whole beam",
            max_defl_up_mm="largest upward deflection (overhangs can lift)"),
    )
    with open(a.out.rsplit(".", 1)[0] + "_info.json", "w") as f:
        json.dump(info, f, indent=2)
    if a.verify:
        cross_check(df, a.verify)


if __name__ == "__main__":
    main()
