"""
BeamML - general 2D truss / frame solver  (v2)
==============================================
Axial + bending + rotation, members at any angle, plus:
  * automatic meshing  - loads and supports can sit ANYWHERE on a member
  * deflection curve inside every member (exact for the supported load types)
  * partial / uniform / triangular / trapezoidal distributed loads
  * member-end releases (hinge_start / hinge_end)
  * support settlement (prescribed displacements)

Units: any consistent set, e.g. kN, m  (E in kN/m^2, A in m^2, I in m^4).

Conventions
    Global axes     : x right, y up.  3 DOFs per node: [ux, uy, rz], rz anticlockwise +ve.
    Member local x  : from start node to end node; local y is 90 deg anticlockwise of local x.
    Distributed load: direction = 'gravity'      downward, per unit MEMBER length
                                  'gravity_proj' downward, per unit HORIZONTAL length
                                  'perp'         along local +y, per unit member length
                                  'axial'        along local +x, per unit member length
    Member forces   : N tension +ve.  V upward-on-left-segment +ve (left-to-right member).
                      M sagging +ve  (tension on the local -y side).
    Reactions       : Rx, Ry, M acting on the structure (global sense, M anticlockwise +ve).
    Settlement      : (dx, dy, rz) prescribed at the RESTRAINED DOFs of a support.
    End release     : hinge_start / hinge_end release the moment at that end of a member; the
                      node's own rotation stays with the other members meeting there.
Limitations: members are not intersected automatically - make a node wherever two members meet.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

SUPPORTS = {                    # (restrain ux, restrain uy, restrain rz)
    "fixed": (True, True, True),
    "pinned": (True, True, False),
    "roller": (False, True, False),      # free to move horizontally
    "roller_x": (True, False, False),    # free to move vertically (e.g. against a wall)
    "guided": (False, False, True),      # only rotation held
}
TOL = 1e-9


@dataclass
class Member:
    n1: int
    n2: int
    E: float
    A: float
    I: float = 0.0
    kind: str = "frame"            # 'frame' or 'truss'
    hinge_start: bool = False
    hinge_end: bool = False


# ----------------------------------------------------------------- element
def local_stiffness(E, A, I, L, kind="frame") -> np.ndarray:
    """6x6 local stiffness, DOF order [u1, v1, th1, u2, v2, th2]."""
    k = np.zeros((6, 6))
    ea = E * A / L
    k[0, 0] = k[3, 3] = ea
    k[0, 3] = k[3, 0] = -ea
    if kind == "frame":
        ei = E * I
        b = np.array([
            [12 * ei / L**3,  6 * ei / L**2, -12 * ei / L**3,  6 * ei / L**2],
            [6 * ei / L**2,   4 * ei / L,    -6 * ei / L**2,   2 * ei / L],
            [-12 * ei / L**3, -6 * ei / L**2, 12 * ei / L**3, -6 * ei / L**2],
            [6 * ei / L**2,   2 * ei / L,    -6 * ei / L**2,   4 * ei / L],
        ])
        ix = [1, 2, 4, 5]
        k[np.ix_(ix, ix)] = b
    return k


def transformation(c: float, s: float) -> np.ndarray:
    """6x6 T so that u_local = T @ u_global and k_global = T.T @ k_local @ T."""
    T = np.zeros((6, 6))
    R = np.array([[c, s], [-s, c]])
    T[0:2, 0:2] = R
    T[3:5, 3:5] = R
    T[2, 2] = T[5, 5] = 1.0
    return T


def element_load_local(L, qa1, qt1, qa2, qt2) -> np.ndarray:
    """
    Equivalent nodal loads (local axes) for loads varying linearly along an element.
    qa = axial load per length, qt = transverse load per length (along +y); 1 = start, 2 = end.
    """
    d = qt2 - qt1
    return np.array([
        qa1 * L / 3 + qa2 * L / 6,
        qt1 * L / 2 + 3 * d * L / 20,
        qt1 * L**2 / 12 + d * L**2 / 30,
        qa1 * L / 6 + qa2 * L / 3,
        qt1 * L / 2 + 7 * d * L / 20,
        -(qt1 * L**2 / 12 + d * L**2 / 20),
    ])


def _load_components(direction, q, c, s):
    """(axial, transverse) local components of a load of intensity q per unit length."""
    if direction == "gravity":
        return -q * s, -q * c
    if direction == "gravity_proj":
        k = abs(c)
        return -q * k * s, -q * k * c
    if direction == "perp":
        return 0.0, q
    if direction == "axial":
        return q, 0.0
    raise ValueError("direction must be 'gravity', 'gravity_proj', 'perp' or 'axial'")


# ----------------------------------------------------------------- results
@dataclass
class Results2D:
    U: np.ndarray                      # (n_nodes_incl_internal, 3) global displacements
    reactions: list                    # [{node, x, y, Rx, Ry, M}, ...]
    members: list
    elements: list                     # internal sub-elements (after automatic meshing)
    coords: list                       # all node coordinates (user nodes first)
    _by_member: dict

    def axial_force(self, i: int) -> float:
        """Axial force at the start of member i (tension +ve); constant for unloaded bars."""
        return float(self.elements[self._by_member[i][0]]["N_start"])

    def member_response(self, i: int, points_per_element: int = 21) -> dict:
        """
        Everything along member i, sampled in every internal element:
        x (along member), N, V, M, local u/v displacement, global dx/dy displacement,
        and undeformed global position X0/Y0 (for plotting).
        """
        m = self.members[i]
        keys = ["x", "N", "V", "M", "u", "v", "dx", "dy", "X0", "Y0"]
        out = {k: [] for k in keys}
        x0, y0 = self.coords[m.n1]
        for ei in self._by_member[i]:
            e = self.elements[ei]
            L, c, s = e["L"], e["c"], e["s"]
            qa1, qt1, qa2, qt2 = e["q"]
            da, dt = qa2 - qa1, qt2 - qt1
            f, ul = e["f_local"], e["u_loc"]
            x = np.linspace(0.0, L, points_per_element)
            xi = x / L

            N = -f[0] - (qa1 * x + da * x**2 / (2 * L))
            V = f[1] + qt1 * x + dt * x**2 / (2 * L)
            M = -f[2] + f[1] * x + qt1 * x**2 / 2 + dt * x**3 / (6 * L)

            EA = m.E * m.A
            up = -(qa1 * x**2 / 2 + da * x**3 / (6 * L)) / EA + (qa1 * L / 2 + da * L / 6) * x / EA
            u = (1 - xi) * ul[0] + xi * ul[3] + up
            if m.kind == "frame":
                EI = m.E * m.I
                P = lambda t: qt1 * t**4 / 24 + dt * t**5 / (120 * L)
                A2 = np.array([[L**2, L**3], [2 * L, 3 * L**2]])
                b2 = -np.array([P(L), qt1 * L**3 / 6 + dt * L**3 / 24])
                c2, c3 = np.linalg.solve(A2, b2)
                vp = (P(x) + c2 * x**2 + c3 * x**3) / EI
                n1 = 1 - 3 * xi**2 + 2 * xi**3
                n2 = xi - 2 * xi**2 + xi**3
                n3 = 3 * xi**2 - 2 * xi**3
                n4 = -xi**2 + xi**3
                v = n1 * ul[1] + n2 * L * ul[2] + n3 * ul[4] + n4 * L * ul[5] + vp
            else:
                v = (1 - xi) * ul[1] + xi * ul[4]

            a_pos = e["a0"] + x
            out["x"].append(a_pos)
            out["N"].append(N); out["V"].append(V); out["M"].append(M)
            out["u"].append(u); out["v"].append(v)
            out["dx"].append(c * u - s * v)
            out["dy"].append(s * u + c * v)
            out["X0"].append(x0 + c * a_pos)
            out["Y0"].append(y0 + s * a_pos)
        return {k: np.concatenate(v) for k, v in out.items()}

    def member_diagram(self, i: int, points_per_element: int = 21):
        r = self.member_response(i, points_per_element)
        return r["x"], r["N"], r["V"], r["M"]


# ---------------------------------------------------------------- structure
class Structure2D:
    def __init__(self):
        self.coords: list = []
        self.members: list = []
        self.supports: dict = {}          # node -> (restraints, settlement)
        self.loads: dict = {}             # node -> [Fx, Fy, M]
        self.member_loads: dict = {}      # member -> [load dicts]
        self.point_loads: list = []       # (member, a, global [Fx, Fy, M])
        self.member_supports: list = []   # (member, a, restraints, settlement)

    # ------------------------------------------------------------ building
    def add_node(self, x: float, y: float) -> int:
        self.coords.append((float(x), float(y)))
        return len(self.coords) - 1

    def add_member(self, n1: int, n2: int, E: float, A: float, I: float = 0.0,
                   kind: str = "frame", hinge_start: bool = False, hinge_end: bool = False,
                   w_gravity: float = 0.0, w_perp: float = 0.0) -> int:
        if kind not in ("frame", "truss"):
            raise ValueError("kind must be 'frame' or 'truss'")
        if n1 == n2 or not (0 <= n1 < len(self.coords)) or not (0 <= n2 < len(self.coords)):
            raise ValueError("Invalid member nodes")
        if E <= 0 or A <= 0 or (kind == "frame" and I <= 0):
            raise ValueError("E, A (and I for frame members) must be positive")
        if kind == "truss" and (hinge_start or hinge_end):
            raise ValueError("Truss members are already pinned at both ends")
        self.members.append(Member(n1, n2, E, A, I, kind, hinge_start, hinge_end))
        i = len(self.members) - 1
        if w_gravity:
            self.add_member_load(i, w_gravity, direction="gravity")
        if w_perp:
            self.add_member_load(i, w_perp, direction="perp")
        return i

    def _geometry(self, m: Member):
        x1, y1 = self.coords[m.n1]
        x2, y2 = self.coords[m.n2]
        dx, dy = x2 - x1, y2 - y1
        L = float(np.hypot(dx, dy))
        if L == 0:
            raise ValueError("Zero-length member")
        return L, dx / L, dy / L

    def _check_pos(self, member: int, a: float, interior: bool = False) -> float:
        L = self._geometry(self.members[member])[0]
        lo, hi = (TOL * L, L - TOL * L) if interior else (-TOL * L, L + TOL * L)
        if not lo <= a <= hi:
            raise ValueError(f"Position {a} is outside member {member} (length {L})")
        return float(a)

    def add_support(self, node: int, kind="pinned", settlement=None):
        self.supports[node] = self._support_spec(kind, settlement)

    def add_support_on_member(self, member: int, a: float, kind="pinned", settlement=None):
        self.member_supports.append((member, self._check_pos(member, a),
                                     *self._support_spec(kind, settlement)))

    @staticmethod
    def _support_spec(kind, settlement):
        r = SUPPORTS[kind] if isinstance(kind, str) else tuple(bool(v) for v in kind)
        st = tuple(float(v) for v in (settlement if settlement is not None else (0, 0, 0)))
        if len(st) != 3:
            raise ValueError("settlement must be (dx, dy, rz)")
        for flag, val in zip(r, st):
            if val != 0 and not flag:
                raise ValueError("Settlement given for a DOF the support does not restrain")
        return r, st

    def add_load(self, node: int, Fx: float = 0.0, Fy: float = 0.0, M: float = 0.0):
        self.loads.setdefault(node, np.zeros(3))
        self.loads[node] += np.array([Fx, Fy, M], dtype=float)

    def add_point_load(self, member: int, a: float, Fx: float = 0.0, Fy: float = 0.0,
                       M: float = 0.0, local: bool = False):
        """Point load at distance a along a member. Global axes unless local=True
        (then Fx is axial along the member and Fy is perpendicular to it)."""
        m = self.members[member]
        if m.kind == "truss":
            raise ValueError("Truss members cannot carry point loads between joints")
        a = self._check_pos(member, a)
        _, c, s = self._geometry(m)
        if local:
            Fx, Fy = c * Fx - s * Fy, s * Fx + c * Fy
        self.point_loads.append((member, a, np.array([Fx, Fy, M], dtype=float)))

    def add_member_load(self, member: int, q1: float, q2=None, a: float = 0.0, b=None,
                        direction: str = "gravity"):
        """Uniform (q2=None), triangular or trapezoidal load between a and b along a member,
        intensity q1 at a and q2 at b (per unit length, positive as described in the header)."""
        m = self.members[member]
        if m.kind == "truss":
            raise ValueError("Truss members cannot carry member loads; put loads on nodes")
        L = self._geometry(m)[0]
        b = L if b is None else b
        a = self._check_pos(member, a)
        b = self._check_pos(member, b)
        if b - a <= TOL * L:
            raise ValueError("Load must have b > a")
        _load_components(direction, 1.0, 1.0, 0.0)       # validates the direction
        self.member_loads.setdefault(member, []).append(
            dict(a=a, b=b, q1=float(q1), q2=float(q1 if q2 is None else q2), dir=direction))

    # ---------------------------------------------------------- meshing
    def _build(self):
        coords = list(self.coords)
        elements, by_member = [], {}
        node_at = {}                                    # (member, pos index) -> node id
        member_pos = {}

        for mi, m in enumerate(self.members):
            L, c, s = self._geometry(m)
            raw = [0.0, L]
            raw += [a for (j, a, _) in self.point_loads if j == mi]
            raw += [a for (j, a, _, _) in self.member_supports if j == mi]
            for ld in self.member_loads.get(mi, []):
                raw += [ld["a"], ld["b"]]
            pos = []
            for a in sorted(raw):
                if not pos or a - pos[-1] > TOL * max(1.0, L):
                    pos.append(a)
            pos[0], pos[-1] = 0.0, L
            ids = [m.n1]
            x1, y1 = coords[m.n1]
            for a in pos[1:-1]:
                coords.append((x1 + c * a, y1 + s * a))
                ids.append(len(coords) - 1)
            ids.append(m.n2)
            member_pos[mi] = (pos, ids)

            by_member[mi] = []
            for k in range(len(pos) - 1):
                a0, a1 = pos[k], pos[k + 1]
                q = np.zeros(4)
                for ld in self.member_loads.get(mi, []):
                    if a0 >= ld["a"] - TOL * L and a1 <= ld["b"] + TOL * L:
                        for slot, xx in ((0, a0), (2, a1)):
                            qq = ld["q1"] + (ld["q2"] - ld["q1"]) * (xx - ld["a"]) / (ld["b"] - ld["a"])
                            ca, ct = _load_components(ld["dir"], qq, c, s)
                            q[slot] += ca
                            q[slot + 1] += ct
                elements.append(dict(
                    member=mi, a0=a0, a1=a1, L=a1 - a0, n1=ids[k], n2=ids[k + 1], c=c, s=s,
                    E=m.E, A=m.A, I=m.I, kind=m.kind, q=q,
                    hs=m.kind == "frame" and m.hinge_start and k == 0,
                    he=m.kind == "frame" and m.hinge_end and k == len(pos) - 2))
                by_member[mi].append(len(elements) - 1)

        nearest_node = lambda mi, a: member_pos[mi][1][
            min(range(len(member_pos[mi][0])), key=lambda k: abs(member_pos[mi][0][k] - a))]

        nodal = {n: v.copy() for n, v in self.loads.items()}
        for mi, a, vec in self.point_loads:
            nodal.setdefault(nearest_node(mi, a), np.zeros(3))
            nodal[nearest_node(mi, a)] += vec
        supports = dict(self.supports)
        for mi, a, r, st in self.member_supports:
            supports[nearest_node(mi, a)] = (r, st)

        N = len(coords)
        extra = 3 * N
        active = set()
        for e in elements:
            d = [3 * e["n1"], 3 * e["n1"] + 1, 3 * e["n1"] + 2,
                 3 * e["n2"], 3 * e["n2"] + 1, 3 * e["n2"] + 2]
            if e["hs"]:
                d[2] = extra; extra += 1
            if e["he"]:
                d[5] = extra; extra += 1
            e["dofs"] = d
            if e["kind"] == "frame":
                if not e["hs"]: active.add(e["n1"])
                if not e["he"]: active.add(e["n2"])

        presc = {}
        for node, (r, st) in supports.items():
            for k in range(3):
                if r[k]:
                    presc[3 * node + k] = st[k]
        for node in range(N):
            if node not in active and (3 * node + 2) not in presc:
                if abs(nodal.get(node, np.zeros(3))[2]) > 0:
                    raise ValueError("A moment is applied at a node with no rotational stiffness "
                                     "(truss joint or fully released node)")
                presc[3 * node + 2] = 0.0
        return dict(coords=coords, elements=elements, by_member=by_member, nodal=nodal,
                    supports=supports, ndof=extra, presc=presc, n_nodes=N)

    def _assemble(self, mdl):
        nd = mdl["ndof"]
        K, F = np.zeros((nd, nd)), np.zeros(nd)
        for e in mdl["elements"]:
            T = transformation(e["c"], e["s"])
            d = e["dofs"]
            K[np.ix_(d, d)] += T.T @ local_stiffness(e["E"], e["A"], e["I"], e["L"], e["kind"]) @ T
            F[d] += T.T @ element_load_local(e["L"], *e["q"])
        for node, v in mdl["nodal"].items():
            F[3 * node:3 * node + 3] += v
        return K, F

    def global_stiffness(self) -> np.ndarray:
        return self._assemble(self._build())[0]

    # ------------------------------------------- tutorial-style input / output
    @classmethod
    def from_tutorial(cls, coords, elements, E, A, I, nodalLoads=None, udlLoads=None,
                      supports=None, one_based: bool = True):
        """
        Build a structure from the same arrays the MATLAB tutorial uses:
            coords     rows [node, x, y]
            elements   rows [elementNumber, startNode, endNode]
            nodalLoads rows [node, Fx, Fy, Mz]        (global axes)
            udlLoads   rows [elementNumber, wy]       (wy > 0 acts along the element's local +y)
            supports   {node: 'pinned' | 'fixed' | 'roller' | ... or (rx, ry, rz)}
            E, A, I    scalars or one value per element
        """
        coords = np.atleast_2d(np.asarray(coords, float))
        elements = np.atleast_2d(np.asarray(elements, int))
        coords = coords[np.argsort(coords[:, 0])]
        elements = elements[np.argsort(elements[:, 0])]
        s = cls()
        node_ix = {int(row[0]): s.add_node(row[1], row[2]) for row in coords}
        nE = len(elements)
        Es, As, Is = (np.broadcast_to(np.asarray(v, float), (nE,)) for v in (E, A, I))
        el_ix = {}
        for k, (eid, a, b) in enumerate(elements):
            el_ix[int(eid)] = s.add_member(node_ix[int(a)], node_ix[int(b)], Es[k], As[k], Is[k])
        for row in (nodalLoads if nodalLoads is not None else []):
            s.add_load(node_ix[int(row[0])], Fx=row[1], Fy=row[2], M=row[3])
        for eid, wy in (udlLoads if udlLoads is not None else []):
            s.add_member_load(el_ix[int(eid)], wy, direction="perp")
        for node, kind in (supports or {}).items():
            s.add_support(node_ix[int(node)], kind)
        return s

    def inspect(self, one_based: bool = False) -> dict:
        """
        Everything the tutorial prints or stores, for the internal elements
        (members split automatically at loads/supports, so numEls can exceed
        the number of members you defined): DOF table n, L, cosT, sinT, ang (deg),
        k_local, T_elem, k_elem, mem_loc, global K and load vector F.
        """
        mdl = self._build()
        K, F = self._assemble(mdl)
        els = mdl["elements"]
        nE, N, off = len(els), mdl["n_nodes"], (1 if one_based else 0)
        d = dict(numNodes=N, numEls=nE, numDOFs=3, ndof_total=mdl["ndof"],
                 n=np.arange(3 * N).reshape(N, 3) + off,
                 L=np.zeros(nE), cosT=np.zeros(nE), sinT=np.zeros(nE), ang=np.zeros(nE),
                 k_local=np.zeros((6, 6, nE)), T_elem=np.zeros((6, 6, nE)),
                 k_elem=np.zeros((6, 6, nE)), mem_loc=np.zeros((nE, 6), dtype=int),
                 K=K, F=F)
        for i, e in enumerate(els):
            kl = local_stiffness(e["E"], e["A"], e["I"], e["L"], e["kind"])
            T = transformation(e["c"], e["s"])
            d["L"][i], d["cosT"][i], d["sinT"][i] = e["L"], e["c"], e["s"]
            d["ang"][i] = np.degrees(np.arctan2(e["s"], e["c"]))
            d["k_local"][:, :, i], d["T_elem"][:, :, i] = kl, T
            d["k_elem"][:, :, i] = T.T @ kl @ T
            d["mem_loc"][i] = np.array(e["dofs"]) + off
        return d

    def report(self, one_based: bool = True):
        """Print the same quantities the tutorial's 'Display results' step shows."""
        d = self.inspect(one_based)
        with np.printoptions(precision=4, linewidth=200, suppress=False):
            print(f"Global stiffness matrix K ({d['ndof_total']} x {d['ndof_total']}):\n{d['K']}")
            print(f"Element lengths (m):\n{d['L']}")
            print(f"Element angles (deg from +x, CCW):\n{d['ang']}")
            print(f"Global load vector F:\n{d['F']}")

    # --------------------------------------------------------------- solve
    def solve(self) -> Results2D:
        mdl = self._build()
        K, F = self._assemble(mdl)
        nd, presc = mdl["ndof"], mdl["presc"]
        rest = sorted(presc)
        free = [d for d in range(nd) if d not in presc]

        U = np.zeros(nd)
        if rest:
            U[rest] = [presc[d] for d in rest]
        if free:
            Kff = K[np.ix_(free, free)]
            if np.linalg.matrix_rank(Kff) < len(free):
                raise ValueError("Structure is unstable (mechanism) - check supports, end releases, connectivity")
            rhs = F[free] - (K[np.ix_(free, rest)] @ U[rest] if rest else 0.0)
            U[free] = np.linalg.solve(Kff, rhs)

        R = K @ U - F
        reactions = []
        for node, (r, st) in mdl["supports"].items():
            x, y = mdl["coords"][node]
            reactions.append({"node": node, "x": x, "y": y,
                              "Rx": float(R[3 * node]) if r[0] else 0.0,
                              "Ry": float(R[3 * node + 1]) if r[1] else 0.0,
                              "M": float(R[3 * node + 2]) if r[2] else 0.0})
        reactions.sort(key=lambda q: (q["x"], q["y"]))

        for e in mdl["elements"]:
            T = transformation(e["c"], e["s"])
            u_loc = T @ U[e["dofs"]]
            f = (local_stiffness(e["E"], e["A"], e["I"], e["L"], e["kind"]) @ u_loc
                 - element_load_local(e["L"], *e["q"]))
            e["u_loc"], e["f_local"], e["N_start"] = u_loc, f, -f[0]

        return Results2D(U[:3 * mdl["n_nodes"]].reshape(-1, 3), reactions, self.members,
                         mdl["elements"], mdl["coords"], mdl["by_member"])


# ------------------------------------------------------------ verification
def _self_test():
    E, A, I = 200e6, 1e-3, 8e-4
    EI = E * I
    ok = lambda name, extra="": print(f"{name:<40} OK  {extra}")

    def beam(L, supports=("pinned", "roller"), **kw):
        s = Structure2D()
        a, b = s.add_node(0, 0), s.add_node(L, 0)
        m = s.add_member(a, b, E, A, I, **kw)
        s.add_support(a, supports[0])
        s.add_support(b, supports[1])
        return s, m, a, b

    # 0) formulation sanity on the tutorial triangle (no extras, no internal nodes)
    s0 = Structure2D()
    a, b, c_ = s0.add_node(0, 0), s0.add_node(3, 0), s0.add_node(3, 4)
    for p, q in [(a, b), (b, c_), (a, c_)]:
        s0.add_member(p, q, 1, 1, kind="truss")
    K = s0.global_stiffness()
    assert np.allclose(K, K.T)
    assert np.allclose(K @ np.tile([1.0, 0, 0], 3), 0) and np.allclose(K @ np.tile([0, 1.0, 0], 3), 0)
    ok("0) K symmetric, rigid translation")

    # 1) triangle truss, horizontal load at the apex
    P = 10.0
    s = Structure2D()
    n1, n2, n3 = s.add_node(0, 0), s.add_node(3, 0), s.add_node(3, 4)
    for p, q in [(n1, n2), (n2, n3), (n1, n3)]:
        s.add_member(p, q, E, A, kind="truss")
    s.add_support(n1, "pinned"); s.add_support(n2, "roller"); s.add_load(n3, Fx=P)
    r = s.solve()
    N = [r.axial_force(i) for i in range(3)]
    assert np.allclose(N, [0.0, -4 * P / 3, 5 * P / 3])
    ok("1) triangle truss member forces", f"N = {np.round(N, 4)}")

    # 2) cantilever at 30 deg, perpendicular tip load
    th, L, P = np.radians(30), 4.0, 50.0
    s = Structure2D()
    a, b = s.add_node(0, 0), s.add_node(L * np.cos(th), L * np.sin(th))
    s.add_member(a, b, E, A, I)
    s.add_support(a, "fixed"); s.add_load(b, Fx=-P * np.sin(th), Fy=P * np.cos(th))
    r = s.solve()
    d = P * L**3 / (3 * E * I)
    assert np.allclose(r.U[b, :2], [-d * np.sin(th), d * np.cos(th)])
    assert np.isclose(r.reactions[0]["M"], -P * L)
    ok("2) inclined cantilever", f"tip delta = {d:.6e}")

    # 3) inclined simply supported beam: per member length and per horizontal length
    w, L, th = 10.0, 6.0, np.radians(35)
    for direction, factor in (("gravity", 1.0), ("gravity_proj", 1.0)):
        s = Structure2D()
        a, b = s.add_node(0, 0), s.add_node(L * np.cos(th), L * np.sin(th))
        m = s.add_member(a, b, E, A, I)
        s.add_member_load(m, w, direction=direction)
        s.add_support(a, "pinned"); s.add_support(b, "roller")
        r = s.solve()
        _, _, _, M = r.member_diagram(m, 201)
        tot = w * L if direction == "gravity" else w * L * np.cos(th)
        mt = w * L**2 * np.cos(th) / 8 if direction == "gravity" else w * (L * np.cos(th)) ** 2 / 8
        assert np.isclose(sum(q["Ry"] for q in r.reactions), tot)
        assert np.isclose(M.max(), mt) and abs(M[0]) < 1e-9 and abs(M[-1]) < 1e-9
    ok("3) inclined SS beam, both load bases", f"Mmax = {mt:.4f}")

    # 4) automatic meshing: point load at an arbitrary spot, deflection under the load
    L, P, a_ = 7.0, 80.0, 2.3
    s, m, _, _ = beam(L)
    s.add_point_load(m, a_, Fy=-P)
    r = s.solve()
    x, _, V, M = r.member_diagram(m)
    resp = r.member_response(m)
    b_ = L - a_
    assert np.isclose(r.reactions[0]["Ry"], P * b_ / L) and np.isclose(M.max(), P * a_ * b_ / L)
    v_at = resp["v"][np.argmin(np.abs(resp["x"] - a_))]
    assert np.isclose(-v_at, P * a_**2 * b_**2 / (3 * EI * L))
    ok("4) point load mid-member (auto-mesh)", f"Mmax = {M.max():.4f}, v = {v_at:.6e}")

    # 5) partial UDL
    s, m, _, _ = beam(8.0)
    s.add_member_load(m, 12.0, a=1.0, b=5.0)
    r = s.solve()
    assert np.isclose(r.reactions[0]["Ry"], 30.0) and np.isclose(r.reactions[1]["Ry"], 18.0)
    ok("5) partial UDL reactions", f"R = {[round(q['Ry'], 3) for q in r.reactions]}")

    # 6) triangular load on a fixed-fixed beam (end forces = fixed-end forces)
    L, q = 6.0, 20.0
    s, m, _, _ = beam(L, ("fixed", "fixed"))
    s.add_member_load(m, 0.0, q)                # 0 at the left end -> q at the right end
    r = s.solve()
    _, _, V, M = r.member_diagram(m, 11)
    assert np.isclose(r.reactions[0]["Ry"], 3 * q * L / 20) and np.isclose(r.reactions[1]["Ry"], 7 * q * L / 20)
    assert np.isclose(M[0], -q * L**2 / 30) and np.isclose(M[-1], -q * L**2 / 20)
    ok("6) triangular load fixed-fixed", f"M ends = {M[0]:.3f}, {M[-1]:.3f}")

    # 7) deflection curve inside one element: SS beam, UDL
    w, L = 10.0, 6.0
    s, m, _, _ = beam(L)
    s.add_member_load(m, w)
    r = s.solve()
    resp = r.member_response(m)
    assert np.isclose(-resp["v"][len(resp["v"]) // 2], 5 * w * L**4 / (384 * EI))
    ok("7) SS beam UDL mid-span deflection", f"{-resp['v'][len(resp['v']) // 2]:.6e}")

    # 8) member end release: fixed-fixed supports + hinge_end acts as fixed-pinned (propped cantilever)
    w, L = 10.0, 6.0
    s, m, _, _ = beam(L, ("fixed", "fixed"), hinge_end=True)
    s.add_member_load(m, w)
    r = s.solve()
    _, _, _, M = r.member_diagram(m)
    assert np.allclose([q["Ry"] for q in r.reactions], [5 * w * L / 8, 3 * w * L / 8])
    assert np.isclose(r.reactions[0]["M"], w * L**2 / 8) and abs(M[-1]) < 1e-8
    ok("8) member end release", f"R = {[round(q['Ry'], 2) for q in r.reactions]}, M_end = 0")

    # 9) settlement: indeterminate (2 spans) vs determinate (simply supported)
    L, dlt = 5.0, 0.01
    s = Structure2D()
    ns = [s.add_node(i * L, 0) for i in range(3)]
    ms = [s.add_member(p, q, E, A, I) for p, q in zip(ns[:-1], ns[1:])]
    s.add_support(ns[0], "pinned")
    s.add_support(ns[1], "roller", settlement=(0, -dlt, 0))
    s.add_support(ns[2], "roller")
    r = s.solve()
    _, _, _, M0 = r.member_diagram(ms[0])
    assert np.isclose(M0[-1], 3 * EI * dlt / L**2)
    assert np.allclose([q["Ry"] for q in r.reactions],
                       [3 * EI * dlt / L**3, -6 * EI * dlt / L**3, 3 * EI * dlt / L**3])
    s, m, a, b = beam(L)
    s.add_support(b, "roller", settlement=(0, -dlt, 0))
    r = s.solve()
    assert np.allclose(r.member_diagram(m)[3], 0.0, atol=1e-8)
    assert np.allclose([q["Ry"] for q in r.reactions], 0.0, atol=1e-8)
    ok("9) settlement (indet. and determinate)", f"M_B = {M0[-1]:.3f}")

    # 10) support in the middle of a member == v1 two-span solver
    from beamml_fem import Span, ContinuousBeamFEM
    w, L = 10.0, 5.0
    s, m, _, _ = beam(2 * L, ("pinned", "roller"))
    s.add_member_load(m, w)
    s.add_support_on_member(m, L, "roller")
    r = s.solve()
    ref = ContinuousBeamFEM([Span(L, E, I, w), Span(L, E, I, w)], ["pinned"] * 3).solve()
    assert np.allclose([q["Ry"] for q in r.reactions], [q["Ry"] for q in ref.reactions])
    assert np.isclose(r.member_diagram(m)[3].min(), ref.diagrams()[2].min())
    ok("10) support mid-member vs v1 solver", f"R = {[round(q['Ry'], 3) for q in r.reactions]}")

    # 11) portal frame: force and moment equilibrium
    H = 30.0
    s = Structure2D()
    p1, p2, p3, p4 = s.add_node(0, 0), s.add_node(0, 4), s.add_node(6, 4), s.add_node(6, 0)
    s.add_member(p1, p2, E, A, I); s.add_member(p2, p3, E, A, I); s.add_member(p3, p4, E, A, I)
    s.add_support(p1, "fixed"); s.add_support(p4, "fixed"); s.add_load(p2, Fx=H)
    r = s.solve()
    assert np.isclose(sum(q["Rx"] for q in r.reactions), -H)
    assert np.isclose(sum(q["Ry"] for q in r.reactions), 0.0)
    mom = sum(q["M"] + q["x"] * q["Ry"] - q["y"] * q["Rx"] for q in r.reactions) - 4 * H
    assert np.isclose(mom, 0.0)
    ok("11) portal frame equilibrium")

    # 12) end moment equals M(L) from the diagram (consistency of the force recovery)
    s, m, _, _ = beam(6.0, ("fixed", "pinned"))
    s.add_member_load(m, 5.0, 15.0, a=1.0, b=5.0)
    r = s.solve()
    resp = r.member_response(m, 5)
    e_last = r.elements[-1]
    assert np.isclose(resp["M"][-1], e_last["f_local"][5])
    ok("12) trapezoidal load, M(L) = end force")

    # 13) the tutorial's portal frame, step by step (screenshots: Steps 2 to 6)
    coords = np.array([[1, 0, 0], [2, 0, 3], [3, 6, 3], [4, 6, 0]], float)
    elements = np.array([[1, 1, 2], [2, 2, 3], [3, 3, 4]])
    s = Structure2D.from_tutorial(coords, elements, 200e9, 20 * 20 * 1e-6, (20**4 / 12) * 1e-12,
                                  nodalLoads=[[3, 0, -20e3, 0]], udlLoads=[[2, -10e3]],
                                  supports={1: "pinned", 4: "pinned"})
    d = s.inspect(one_based=True)
    assert (d["numNodes"], d["numEls"], d["numDOFs"], d["ndof_total"]) == (4, 3, 3, 12)
    assert np.array_equal(d["n"], np.arange(1, 13).reshape(4, 3))                 # DOF table
    assert np.allclose(d["L"], [3, 6, 3]) and np.allclose(d["ang"], [90, 0, -90])
    assert np.allclose(d["cosT"], [0, 1, 0], atol=1e-12) and np.allclose(d["sinT"], [1, 0, -1], atol=1e-12)
    k2 = d["k_elem"][:, :, 1]                                                     # slide "For element 2"
    assert np.allclose(k2[0], [1.3333e7, 0, 0, -1.3333e7, 0, 0], rtol=1e-4)
    assert np.allclose([k2[1, 1], k2[1, 2], k2[2, 2], k2[2, 5]],
                       [148.1481, 444.4444, 1777.7778, 888.8889], rtol=1e-6)
    assert np.allclose(d["T_elem"][:, :, 1], np.eye(6))
    assert np.array_equal(d["mem_loc"], [[1, 2, 3, 4, 5, 6], [4, 5, 6, 7, 8, 9], [7, 8, 9, 10, 11, 12]])
    assert np.allclose(d["K"], d["K"].T)
    assert np.allclose(d["F"], [0, 0, 0, 0, -30e3, -30e3, 0, -50e3, 30e3, 0, 0, 0])
    ok("13) tutorial portal frame, Steps 2-6", "n, L, ang, k_elem(el.2), mem_loc, K, F all match")

    print("\nAll checks passed.")


if __name__ == "__main__":
    _self_test()
