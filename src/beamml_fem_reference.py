
import numpy as np
from fem2d import Structure2D

MAX_SPANS = 4
PROFILE_POINTS = 51


def fem_reference(row):
    """
    Run the original FEM solver for one BeamML input row.

    Returns FEM profiles and reactions in BeamML units.
    """

    n = int(row["n_spans"])
    E = float(row["E_GPa"]) * 1e6

    L = np.array(
        [float(row[f"L{i}"]) for i in range(1, n + 1)]
    )

    xs = np.concatenate([[0.0], np.cumsum(L)])

    s = Structure2D()

    nodes = [s.add_node(float(x), 0.0) for x in xs]

    members = []

    for i in range(n):
        k = i + 1

        m = s.add_member(
            nodes[i],
            nodes[i + 1],
            E,
            0.05,
            float(row[f"I{k}"])
        )

        w = float(row[f"w{k}"])
        P = float(row[f"P{k}"])
        aP = float(row[f"aP{k}"])

        if w != 0:
            s.add_member_load(m, w)

        if P != 0:
            s.add_point_load(
                m,
                aP * L[i],
                Fy=-P
            )

        members.append(m)

    support_map = {
        0: "roller",
        1: "fixed",
        2: None
    }

    left = support_map[int(row["left_support"])]
    right = support_map[int(row["right_support"])]

    support_kinds = (
        [left]
        + ["roller"] * (n - 1)
        + [right]
    )

    for node, kind in zip(nodes, support_kinds):
        if kind is not None:
            s.add_support(node, kind)

    result = s.solve()

    deflection = np.zeros((MAX_SPANS, PROFILE_POINTS))
    bending_moment = np.zeros((MAX_SPANS, PROFILE_POINTS))
    shear = np.zeros((MAX_SPANS, PROFILE_POINTS))

    for i, member in enumerate(members):

        response = result.member_response(
            member,
            points_per_element=51
        )

        x = np.asarray(response["x"], dtype=float)
        dy = np.asarray(response["dy"], dtype=float)
        M = np.asarray(response["M"], dtype=float)
        V = np.asarray(response["V"], dtype=float)

        target_x = np.linspace(0, L[i], PROFILE_POINTS)

        # Continuous quantities: remove duplicate mesh-boundary positions.
        unique_x, first_idx = np.unique(x, return_index=True)

        deflection[i] = (
            np.interp(target_x, unique_x, dy[first_idx]) * 1000
        )

        bending_moment[i] = np.interp(
            target_x, unique_x, M[first_idx]
        )

        # Shear is discontinuous at concentrated loads.
        # Use right-hand values at duplicate positions.
        _, reverse_idx = np.unique(x[::-1], return_index=True)
        last_idx = len(x) - 1 - reverse_idx

        shear_x = x[np.sort(last_idx)]
        shear_y = V[np.sort(last_idx)]

        shear[i] = np.interp(target_x, shear_x, shear_y)

        # Enforce exact shear jumps at point loads, including
        # when the load falls between FEM sample positions.
        P = float(row[f"P{i+1}"])
        aP = float(row[f"aP{i+1}"])

        if P != 0:
            load_x = aP * L[i]
            shear[i] -= P * (
                (target_x >= load_x).astype(float)
                - (shear_x >= load_x).astype(float)[
                    np.clip(
                        np.searchsorted(shear_x, target_x, side="right") - 1,
                        0,
                        len(shear_x) - 1
                    )
                ]
            )

    reactions = np.zeros(MAX_SPANS + 1)
    support_moments = np.zeros(MAX_SPANS + 1)

    for r in result.reactions:
        node = int(r["node"])

        if node in nodes:
            j = nodes.index(node)

            reactions[j] = float(r["Ry"])
            support_moments[j] = float(r["M"])

    return {
        "deflection_mm": deflection,
        "bending_moment_kNm": bending_moment,
        "shear_force_kN": shear,
        "reactions_kN": reactions,
        "support_moments_kNm": support_moments
    }
