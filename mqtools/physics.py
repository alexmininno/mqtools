"""Physical invariants and moduli space dimensions for quiver gauge theories.

Computes node balance vectors, global flavor symmetry ranks, and exact
Higgs and Coulomb branch quaternionic dimensions for 3d N=4 gauge theories.
"""

from __future__ import annotations

import math
from collections import deque
from collections.abc import Sequence
from fractions import Fraction
from typing import TYPE_CHECKING, Any

from .utils import _emit_user_warning


if TYPE_CHECKING:
    from .quiver import Quiver


_SELF_LOOP_REP_ALIASES: dict[str, str] = {
    "fund": "fundamental",
    "fundamental": "fundamental",
    "vector": "fundamental",
    "vec": "fundamental",
    "defining": "fundamental",
    "def": "fundamental",
    "antifund": "antifundamental",
    "antifundamental": "antifundamental",
    "anti_fundamental": "antifundamental",
    "conj": "antifundamental",
    "conjugate": "antifundamental",
    "bar": "antifundamental",
    "adj": "adjoint",
    "adjoint": "adjoint",
    "asym": "antisymmetric",
    "antisym": "antisymmetric",
    "antisymmetric": "antisymmetric",
    "anti_symmetric": "antisymmetric",
    "lambda2": "antisymmetric",
    "exterior2": "antisymmetric",
    "wedge2": "antisymmetric",
    "rank2_antisymmetric": "antisymmetric",
    "sym": "symmetric",
    "symmetric": "symmetric",
    "sym2": "symmetric",
    "rank2_symmetric": "symmetric",
    "det": "determinant",
    "determinant": "determinant",
    "ab": "determinant",
    "abelian": "determinant",
}

_EXCEPTIONAL_DIM_G: dict[str, int] = {
    "G2": 14,
    "F4": 52,
    "E6": 78,
    "E7": 133,
    "E8": 248,
}

_EXCEPTIONAL_EXCESS_SHIFT: dict[str, int] = {
    "G2": 4,
    "F4": 3,
    "E6": 4,
    "E7": 3,
    "E8": 2,
}

_EXCEPTIONAL_ADJ_INDEX: dict[str, int] = {
    "G2": 4,
    "F4": 3,
    "E6": 4,
    "E7": 3,
    "E8": 1,
}

_REAL_OR_PSEUDOREAL_ALGEBRAS = ("SO", "USp", "G2", "F4", "E7", "E8")


def _normalize_self_loop_rep(rep: str | None) -> str | None:
    """Normalize a self-loop representation label to its canonical name.

    Args:
        rep (str | None): Raw representation string (`"adj"`, `"adjoint"`,
            `"asym"`, `"antisymmetric"`, `"sym"`, `"symmetric"`, `"det"`,
            `"determinant"`, or `None`).

    Returns:
        str | None: Canonical representation label (`"adjoint"`,
        `"antisymmetric"`, `"symmetric"`, `"determinant"`, or `None`).

    Raises:
        ValueError: If `rep` is not a recognized representation identifier.
    """
    if rep is None:
        return None
    key = str(rep).strip().lower().replace("-", "_").replace(" ", "_")
    if not key:
        return None
    if key not in _SELF_LOOP_REP_ALIASES:
        raise ValueError(f"Unsupported self-loop representation {rep!r}.")
    return _SELF_LOOP_REP_ALIASES[key]


def _unpack_self_loop_weight(
    w: Any,
    algebra: str | None = None,
) -> tuple[int, int, str | None, bool]:
    """Unpack a self-loop edge weight into `(mult, q_self, rep, traceless)`.

    Args:
        w (Any): Raw self-loop weight stored on `(u, u)`, given as an
            integer multiplicity, a charge/representation tuple, a
            multi-channel tuple of tuples, or a dictionary.
        algebra (str | None, optional): Host node gauge algebra (`"U"`,
            `"SU"`, `"SO"`, or `"USp"`). Defaults to `None`.

    Returns:
        tuple[int, int, str | None, bool]: Unpacked
        `(multiplicity, q_self, rep, traceless)` where `rep` is `"adjoint"`,
        `"antisymmetric"`, `"symmetric"`, `"determinant"`, or `None` when
        unspecified.

    Raises:
        ValueError: If `w` is a scalar tuple whose length is outside `2..5` or
            uses an unsupported representation for `algebra`.
    """

    def _check_rep(r_val: str | None) -> str | None:
        """Validate self-loop representation compatibility with `algebra`.

        Args:
            r_val (str | None): Normalized representation name or `None`.

        Returns:
            str | None: Validated representation name.

        Raises:
            ValueError: If `r_val == "determinant"` on a group with trivial
                determinant (`SU`, `USp`, or exceptional algebras).
        """
        if r_val == "determinant" and algebra in (
            "SU",
            "USp",
            "G2",
            "F4",
            "E6",
            "E7",
            "E8",
        ):
            raise ValueError(
                f"Representation 'determinant' is not supported for algebra "
                f"{algebra!r} (only U(N) and O(N) carry a non-trivial "
                "determinant character)."
            )
        return r_val

    if (
        isinstance(w, (tuple, list))
        and len(w) > 0
        and all(isinstance(item, (tuple, list, dict)) for item in w)
    ):
        channels = _unpack_self_loop_channels(w, algebra)
        if not channels:
            return 0, 1, None, False
        _, q0, rep0, tr0 = channels[0]
        return sum(c[0] for c in channels), q0, _check_rep(rep0), tr0
    if isinstance(w, dict):
        mult = int(w.get("weight", w.get("multiplicity", w.get("mult", 1))))
        q_self = int(w.get("q", w.get("charge", 1)))
        rep = _check_rep(_normalize_self_loop_rep(w.get("rep", w.get("kind"))))
        traceless = bool(w.get("traceless", False))
        return mult, q_self, rep, traceless
    if not isinstance(w, (tuple, list)):
        return int(w), 1, None, False
    if len(w) < 2 or len(w) > 5:
        raise ValueError(
            f"Malformed self-loop weight tuple {w!r} of length {len(w)}; "
            "expected length between 2 and 5, or nested channel tuples."
        )
    if len(w) == 2:
        if isinstance(w[1], str):
            return (
                int(w[0]),
                1,
                _check_rep(_normalize_self_loop_rep(w[1])),
                False,
            )
        q_self, mult = int(w[0]), int(w[1])
        return mult, q_self, None, False
    if len(w) == 3:
        if isinstance(w[1], str):
            return (
                int(w[0]),
                1,
                _check_rep(_normalize_self_loop_rep(w[1])),
                bool(w[2]),
            )
        if isinstance(w[2], str) or w[2] is None:
            return (
                int(w[0]),
                int(w[1]),
                _check_rep(_normalize_self_loop_rep(w[2])),
                False,
            )
        return int(w[0]), int(w[1]), None, False
    if len(w) == 4:
        if isinstance(w[2], str) or (w[2] is None and isinstance(w[3], bool)):
            return (
                int(w[0]),
                int(w[1]),
                _check_rep(_normalize_self_loop_rep(w[2])),
                bool(w[3]),
            )
        return (
            int(w[0]),
            int(w[1]),
            _check_rep(_normalize_self_loop_rep(w[3])),
            False,
        )
    return (
        int(w[0]),
        int(w[1]),
        _check_rep(_normalize_self_loop_rep(w[3])),
        bool(w[4]),
    )


def _unpack_self_loop_channels(
    w: Any,
    algebra: str | None = None,
) -> list[tuple[int, int, str | None, bool]]:
    """Unpack a self-loop weight into `(mult, q_self, rep, traceless)` tuples.

    Args:
        w (Any): Raw self-loop weight stored on `(u, u)`, given as an integer
            multiplicity, a single-channel tuple/dict, or a tuple of channel
            tuples.
        algebra (str | None, optional): Host node gauge algebra (`"U"`,
            `"SU"`, `"SO"`, or `"USp"`). Defaults to `None`.

    Returns:
        list[tuple[int, int, str | None, bool]]: List of unpacked channels
        `(multiplicity, q_self, rep, traceless)`.
    """
    if (
        isinstance(w, (tuple, list))
        and len(w) > 0
        and all(isinstance(item, (tuple, list, dict)) for item in w)
    ):
        out: list[tuple[int, int, str | None, bool]] = []
        for item in w:
            out.extend(_unpack_self_loop_channels(item, algebra))
        return out
    return [_unpack_self_loop_weight(w, algebra)]


def _unpack_edge_channels(
    w: Any,
    u: int,
    v: int,
    is_u_flavor: bool = False,
    is_v_flavor: bool = False,
) -> list[tuple[int, int, int]]:
    """Unpack an edge weight into a list of `(multiplicity, q_u, q_v)` channels.

    Normalizes each gauge-gauge or gauge-flavor channel on `u != v` so that on
    the canonical endpoint ordering `(min(u, v), max(u, v))`, the first charge
    is positive and the second charge carries `sign(q_u * q_v)`.

    Args:
        w (Any): Raw edge weight stored on a `Quiver` graph edge, given as an
            integer multiplicity, a single-channel charge tuple, or a tuple of
            channel tuples.
        u (int): First endpoint node index of the edge.
        v (int): Second endpoint node index of the edge.
        is_u_flavor (bool, optional): Whether `u` is a flavor node (`u < 0`).
            Defaults to `False`.
        is_v_flavor (bool, optional): Whether `v` is a flavor node (`v < 0`).
            Defaults to `False`.

    Returns:
        list[tuple[int, int, int]]: List of unpacked `(multiplicity, q_u, q_v)`
        tuples aligned with endpoints `u` and `v`.

    Raises:
        ValueError: If `w` is a scalar tuple whose length is neither 2 nor 3.
    """
    if u == v:
        return [
            (mult, q_s, q_s)
            for mult, q_s, _, _ in _unpack_self_loop_channels(w)
        ]
    if (
        isinstance(w, (tuple, list))
        and len(w) > 0
        and all(isinstance(item, (tuple, list)) for item in w)
    ):
        out: list[tuple[int, int, int]] = []
        for item in w:
            out.extend(
                _unpack_edge_channels(item, u, v, is_u_flavor, is_v_flavor)
            )
        return out
    if not isinstance(w, (tuple, list)):
        return [(int(w), 1, 1)]
    if len(w) > 3 or len(w) < 2:
        raise ValueError(
            f"Malformed edge weight tuple {w!r} of length {len(w)}; "
            "expected length 2 or 3, or nested channel tuples."
        )
    if len(w) == 3:
        mult, q0, q1 = int(w[0]), int(w[1]), int(w[2])
        if u > v:
            q0, q1 = q1, q0
    else:
        mult = 1
        q0, q1 = int(w[0]), int(w[1])
        if u > v:
            q0, q1 = q1, q0
        if is_u_flavor and not is_v_flavor and q1 == 1 and abs(q0) > 1:
            q0, q1 = 1, q0
        elif is_v_flavor and not is_u_flavor and q0 == 1 and abs(q1) > 1:
            q0, q1 = q1, 1
    q_lo, q_hi = (q0, q1) if u < v else (q1, q0)
    if q_lo * q_hi < 0:
        q_lo, q_hi = abs(q_lo), -abs(q_hi)
    else:
        q_lo, q_hi = abs(q_lo), abs(q_hi)
    q_u, q_v = (q_lo, q_hi) if u < v else (q_hi, q_lo)
    return [(mult, q_u, q_v)]


def _unpack_edge_weight(
    w: Any,
    u: int,
    v: int,
    is_u_flavor: bool = False,
    is_v_flavor: bool = False,
) -> tuple[int, int, int]:
    """Unpack an edge weight into `(multiplicity, q_u, q_v)`.

    Args:
        w (Any): Raw edge weight stored on a `Quiver` multigraph edge, given
            either as an integer multiplicity, a charge/representation
            tuple, a multi-channel tuple, or a self-loop dictionary.
        u (int): First endpoint node index of the edge.
        v (int): Second endpoint node index of the edge.
        is_u_flavor (bool, optional): Whether `u` is a flavor node (`u < 0`).
            Defaults to `False`.
        is_v_flavor (bool, optional): Whether `v` is a flavor node (`v < 0`).
            Defaults to `False`.

    Returns:
        tuple[int, int, int]: Unpacked `(multiplicity, q_u, q_v)` tuple
        aligned with endpoints `u` and `v`.

    Raises:
        ValueError: If `w` contains multiple hypermultiplet channels with
            distinct `(q_u, q_v)` charge pairs that cannot be collapsed into a
            single `(multiplicity, q_u, q_v)` tuple.
    """
    channels = _unpack_edge_channels(w, u, v, is_u_flavor, is_v_flavor)
    if not channels:
        return 0, 1, 1
    if len(channels) == 1:
        return channels[0]
    charge_pairs = {(c[1], c[2]) for c in channels}
    if len(charge_pairs) > 1:
        raise ValueError(
            f"Edge ({u}, {v}) carries multiple channels with distinct "
            f"charges {sorted(charge_pairs)}; use _unpack_edge_channels() "
            "instead of _unpack_edge_weight()."
        )
    return sum(c[0] for c in channels), channels[0][1], channels[0][2]


def _get_quiver_hyperedges(quiver: Any) -> list[dict[str, Any]]:
    """Return canonical hyperedge specifications active on `quiver.graph`.

    Args:
        quiver (Any): `Quiver` or `CoreQuiver` instance.

    Returns:
        list[dict[str, Any]]: Active hyperedge dictionaries whose member nodes
        all belong to `quiver.graph`.
    """
    graph = getattr(quiver, "graph", None)
    if graph is None:
        return []
    raw = graph.graph.get("hyperedges", [])
    if not raw:
        return []
    return [
        dict(he) for he in raw if all(u in graph for u in he.get("nodes", ()))
    ]


def _node_rep_dim_and_index(
    node_data: Any, rep: str | None = "fundamental", q: int = 1
) -> tuple[int, int | float, int]:
    """Return representation dimension, fundamental index, and U(1) shift.

    Evaluates `(dim(R), I(G, R, q), abelian_shift)` for a node `node_data`
    in representation `rep` with charge `q`, where `I(G, R, q)` is normalized
    so that the defining fundamental representation with `q = 1` has
    `I(G, fund, 1) = 1`.

    Args:
        node_data (Any): `QuiverNode` metadata instance.
        rep (str | None, optional): Canonical representation identifier
            (`"fundamental"`, `"antifundamental"`, `"adjoint"`,
            `"antisymmetric"`, `"symmetric"`, or `"determinant"`). Defaults to
            `"fundamental"`.
        q (int, optional): Integer charge multiplier. Defaults to 1.

    Returns:
        tuple[int, int | float, int]: Triple `(dim_R, index_1x, abelian_shift)`.

    Raises:
        ValueError: If `rep` is not a supported representation identifier.
    """
    if rep is None:
        r_clean = "fundamental"
    else:
        key = str(rep).strip().lower().replace("-", "_").replace(" ", "_")
        if key not in _SELF_LOOP_REP_ALIASES:
            raise ValueError(f"Unsupported representation {rep!r}.")
        r_clean = _SELF_LOOP_REP_ALIASES[key]

    alg = node_data.algebra
    n_val = int(node_data.N)
    abs_q = abs(int(q))

    if n_val <= 0:
        return 0, 0, 0

    if r_clean in ("fundamental", "antifundamental"):
        ab_s = (
            (int(q) if r_clean == "fundamental" else -int(q))
            if (alg == "U" and not node_data.is_flavor)
            else 0
        )
        return n_val, abs_q, ab_s

    if r_clean == "determinant":
        ab_s = int(q) * n_val if (alg == "U" and not node_data.is_flavor) else 0
        idx_det = 0 if alg in ("SO", "O") else abs_q
        return 1, idx_det, ab_s

    if r_clean == "adjoint":
        if alg in _EXCEPTIONAL_DIM_G:
            dim_g = _EXCEPTIONAL_DIM_G[alg]
            idx_g: int | float = abs_q * _EXCEPTIONAL_ADJ_INDEX[alg]
        elif alg == "U":
            dim_g = n_val * n_val
            idx_g = 0 if (n_val <= 1 and abs_q == 1) else abs_q * 2 * n_val
        elif alg == "SU":
            dim_g = max(0, n_val * n_val - 1)
            idx_g = 0 if n_val <= 1 else abs_q * 2 * n_val
        elif alg in ("SO", "O"):
            dim_g = n_val * (n_val - 1) // 2
            idx_g = abs_q * max(0, n_val - 2)
        elif alg == "USp":
            dim_g = n_val * (n_val + 1) // 2
            idx_g = abs_q * (n_val + 2)
        else:
            dim_g = n_val * n_val
            idx_g = abs_q * 2 * n_val
        return dim_g, idx_g, 0

    if r_clean == "antisymmetric":
        if n_val < 2:
            return 0, 0, 0
        dim_a = n_val * (n_val - 1) // 2
        ab_s = 2 * int(q) if (alg == "U" and not node_data.is_flavor) else 0
        idx_a = abs_q * (n_val - 1) if alg == "U" else abs_q * max(0, n_val - 2)
        return dim_a, idx_a, ab_s

    if r_clean == "symmetric":
        dim_s = n_val * (n_val + 1) // 2
        ab_s = 2 * int(q) if (alg == "U" and not node_data.is_flavor) else 0
        idx_s = abs_q * (n_val + 1) if alg == "U" else abs_q * (n_val + 2)
        return dim_s, idx_s, ab_s

    raise ValueError(f"Unsupported representation {rep!r}.")


def _has_non_unit_charges(quiver: Quiver) -> bool:
    """Return True if any edge in the quiver carries non-unit U(1) charges.

    Args:
        quiver (Quiver): Quiver object whose gauge-gauge and gauge-flavor
            edges are inspected.

    Returns:
        bool: `True` if any edge carries a hypermultiplet charge different
        from 1 or non-standard tensor/multi-channel structure, `False`
        otherwise.
    """
    if _get_quiver_hyperedges(quiver):
        return True
    for u, v, data in quiver.graph.edges(data=True):
        w = data.get("weight", 1)
        node_u = quiver.graph.nodes[u]["data"]
        node_v = quiver.graph.nodes[v]["data"]
        if u == v:
            for _, q_s, rep_s, _ in _unpack_self_loop_channels(
                w, node_u.algebra
            ):
                if abs(q_s) > 1 or rep_s in (
                    "antisymmetric",
                    "symmetric",
                    "determinant",
                ):
                    return True
        else:
            channels = _unpack_edge_channels(
                w, u, v, node_u.is_flavor, node_v.is_flavor
            )
            if len(channels) > 1:
                return True
            for _, q_u, q_v in channels:
                if q_u != 1 or q_v != 1:
                    return True
    return False


def _compute_gauge_lacing_ratios(
    quiver: Quiver,
    *,
    include_hyperedges: bool = True,
) -> tuple[
    dict[int, Fraction],
    dict[int, int],
    list[tuple[list[int], bool]],
]:
    """Compute per-node lacing ratios across connected gauge components.

    Traverses gauge-gauge bonds via BFS using `r_v / r_u = q_u / q_v` and
    normalizes each connected gauge component so its longest root(s) have
    magnitude ratio `abs_ratios[u] == 1` and shorter roots satisfy
    `abs_ratios[u] >= 1`.

    Args:
        quiver (Quiver): Quiver object whose gauge subgraph is analyzed.
        include_hyperedges (bool): If `True`, incorporate active multi-node
            hyperedge abelian charge constraints into component connectivity
            and kernel consistency. Defaults to `True`.

    Returns:
        tuple: Triple `(abs_ratios, signed_int_lacing, components)` where:
            - `abs_ratios` (`dict[int, Fraction]`) maps each gauge node index
              `u` to its normalized positive `Fraction` lacing multiplier
              (`>= 1`).
            - `signed_int_lacing` (`dict[int, int]`) maps each gauge node index
              `u` to its cleared-denominator signed integer ray weight `L_u`
              satisfying `q_u * L_u == q_v * L_v` on consistent components.
            - `components` (`list[tuple[list[int], bool]]`) lists
              `(comp_nodes, kernel_consistent)` pairs for each connected gauge
              component, where `kernel_consistent` is `True` iff all
              gauge-gauge charge ratios are cycle-consistent and no self-loop
              in the component carries net abelian charge.
    """
    gauge_nodes = [
        idx
        for idx in sorted(quiver.graph.nodes())
        if not quiver.graph.nodes[idx]["data"].is_flavor
    ]
    if not gauge_nodes:
        return {}, {}, []

    gauge_set = set(gauge_nodes)
    adj: dict[int, list[tuple[int, int, int]]] = {u: [] for u in gauge_nodes}
    conn_adj: dict[int, set[int]] = {u: set() for u in gauge_nodes}
    charged_self_loop: set[int] = set()
    for u, v, data in quiver.graph.edges(data=True):
        if u not in gauge_set or v not in gauge_set:
            continue
        w = data.get("weight", 1)
        nu = quiver.graph.nodes[u]["data"]
        nv = quiver.graph.nodes[v]["data"]
        if u == v:
            for mult_s, q_s, rep_s, _ in _unpack_self_loop_channels(
                w, nu.algebra
            ):
                if mult_s > 0 and (
                    abs(q_s) > 1
                    or rep_s
                    in (
                        "fundamental",
                        "antifundamental",
                        "antisymmetric",
                        "symmetric",
                        "determinant",
                    )
                ):
                    charged_self_loop.add(u)
            continue
        for mult_e, q_u, q_v in _unpack_edge_channels(
            w, u, v, nu.is_flavor, nv.is_flavor
        ):
            if mult_e > 0:
                adj[u].append((v, q_u, q_v))
                adj[v].append((u, q_v, q_u))
                conn_adj[u].add(v)
                conn_adj[v].add(u)

    hyperedges = _get_quiver_hyperedges(quiver) if include_hyperedges else []
    he_equations: list[tuple[set[int], dict[int, int], bool]] = []
    for he in hyperedges:
        if int(he.get("multiplicity", 1)) <= 0:
            continue
        he_nodes = he["nodes"]
        he_charges = he["charges"]
        he_reps = he["reps"]
        active_legs = [
            (he_nodes[a], he_charges[a], he_reps[a])
            for a in range(len(he_nodes))
            if quiver.graph.nodes[he_nodes[a]]["data"].N > 0
        ]
        if len(active_legs) != len(he_nodes):
            continue
        gauge_u_list = [u_a for u_a, _, _ in active_legs if u_a in gauge_set]
        if not gauge_u_list:
            continue
        for idx_a in range(len(gauge_u_list)):
            for idx_b in range(idx_a + 1, len(gauge_u_list)):
                ua = gauge_u_list[idx_a]
                ub = gauge_u_list[idx_b]
                if ua != ub:
                    conn_adj[ua].add(ub)
                    conn_adj[ub].add(ua)

        has_flavor_or_non_u = any(
            quiver.graph.nodes[u_a]["data"].is_flavor
            or quiver.graph.nodes[u_a]["data"].algebra != "U"
            for u_a, _, _ in active_legs
        )
        shift_by_u: dict[int, int] = {}
        for u_a, q_a, rep_a in active_legs:
            if u_a not in gauge_set:
                continue
            nd_a = quiver.graph.nodes[u_a]["data"]
            _, _, ab_s = _node_rep_dim_and_index(nd_a, rep_a, q_a)
            shift_by_u[u_a] = shift_by_u.get(u_a, 0) + int(ab_s)

        if not has_flavor_or_non_u:
            nz_shifts = {
                u_a: s_a for u_a, s_a in shift_by_u.items() if s_a != 0
            }
            if len(nz_shifts) == 1:
                charged_self_loop.add(next(iter(nz_shifts)))
            elif len(nz_shifts) == 2:
                (ua, sa), (ub, sb) = list(nz_shifts.items())
                adj[ua].append((ub, sa, -sb))
                adj[ub].append((ua, sb, -sa))
            elif len(nz_shifts) >= 3:
                he_equations.append((set(gauge_u_list), nz_shifts, False))
        else:
            he_equations.append((set(gauge_u_list), shift_by_u, True))

    abs_ratios: dict[int, Fraction] = {}
    signed_int_lacing: dict[int, int] = {}
    components: list[tuple[list[int], bool]] = []
    visited_comp: set[int] = set()

    for root in gauge_nodes:
        if root in visited_comp:
            continue
        comp: list[int] = []
        q_c: deque[int] = deque([root])
        visited_comp.add(root)
        while q_c:
            u = q_c.popleft()
            comp.append(u)
            for nb in sorted(conn_adj[u]):
                if nb not in visited_comp:
                    visited_comp.add(nb)
                    q_c.append(nb)
        comp.sort()
        comp_set = set(comp)

        consistent = not any(u in charged_self_loop for u in comp)
        max_edge_q = 1
        raw_signed: dict[int, Fraction] = {}
        sub_visited: set[int] = set()
        sub_trees: list[list[int]] = []
        for sub_root in comp:
            if sub_root in sub_visited:
                continue
            sub_nodes: list[int] = []
            raw_signed[sub_root] = Fraction(1, 1)
            sub_visited.add(sub_root)
            q_bfs: deque[int] = deque([sub_root])
            while q_bfs:
                u = q_bfs.popleft()
                sub_nodes.append(u)
                for v, q_u, q_v in adj[u]:
                    max_edge_q = max(max_edge_q, abs(q_u), abs(q_v))
                    if q_u == 0 or q_v == 0:
                        consistent = False
                        cand = raw_signed[u]
                    else:
                        cand = raw_signed[u] * Fraction(q_u, q_v)
                    if v not in sub_visited:
                        sub_visited.add(v)
                        raw_signed[v] = cand
                        q_bfs.append(v)
                    elif raw_signed[v] != cand:
                        consistent = False
            sub_trees.append(sub_nodes)

        comp_he_eqs = [
            (g_set, shifts, ext_bad)
            for g_set, shifts, ext_bad in he_equations
            if g_set & comp_set
        ]
        if any(
            ext_bad or not (g_set <= comp_set)
            for g_set, _, ext_bad in comp_he_eqs
        ):
            for _, shifts, _ in comp_he_eqs:
                for s_val in shifts.values():
                    max_edge_q = max(max_edge_q, abs(s_val))
        if len(sub_trees) > 1 or comp_he_eqs:
            # Solve linear neutrality system over sub_tree scale factors
            m_sub = len(sub_trees)
            u_to_sub = {
                u: s_idx
                for s_idx, s_nodes in enumerate(sub_trees)
                for u in s_nodes
            }
            rows: list[list[Fraction]] = []
            for g_set, shifts, ext_bad in comp_he_eqs:
                for s_val in shifts.values():
                    max_edge_q = max(max_edge_q, abs(s_val))
                if ext_bad or not (g_set <= comp_set):
                    continue
                row = [Fraction(0, 1)] * m_sub
                for u_a, s_a in shifts.items():
                    row[u_to_sub[u_a]] += s_a * raw_signed[u_a]
                if any(val != 0 for val in row):
                    rows.append(row)

            # Gaussian elimination over Fraction
            piv_cols: list[int] = []
            r_idx = 0
            for c_idx in range(m_sub):
                piv = next(
                    (i for i in range(r_idx, len(rows)) if rows[i][c_idx] != 0),
                    None,
                )
                if piv is None:
                    continue
                rows[r_idx], rows[piv] = rows[piv], rows[r_idx]
                pv = rows[r_idx][c_idx]
                rows[r_idx] = [val / pv for val in rows[r_idx]]
                for i in range(len(rows)):
                    if i != r_idx and rows[i][c_idx] != 0:
                        fac = rows[i][c_idx]
                        rows[i] = [
                            rows[i][j] - fac * rows[r_idx][j]
                            for j in range(m_sub)
                        ]
                piv_cols.append(c_idx)
                r_idx += 1

            null_dim = m_sub - len(piv_cols)
            if null_dim < 1:
                consistent = False
            elif consistent:
                free_cols = [c for c in range(m_sub) if c not in piv_cols]
                c_scales = [Fraction(0, 1)] * m_sub
                for fc in free_cols:
                    c_scales[fc] = Fraction(1, 1)
                for p_row, p_col in enumerate(piv_cols):
                    c_scales[p_col] = -sum(
                        (rows[p_row][fc] * c_scales[fc] for fc in free_cols),
                        Fraction(0, 1),
                    )
                if any(sc == 0 for sc in c_scales) and len(free_cols) > 1:
                    base_m = 2 + sum(
                        abs(rows[r_i][fc].numerator)
                        + abs(rows[r_i][fc].denominator)
                        for r_i in range(len(piv_cols))
                        for fc in free_cols
                    )
                    for idx_fc, fc in enumerate(free_cols):
                        c_scales[fc] = Fraction(base_m**idx_fc, 1)
                    for p_row, p_col in enumerate(piv_cols):
                        c_scales[p_col] = -sum(
                            (
                                rows[p_row][fc] * c_scales[fc]
                                for fc in free_cols
                            ),
                            Fraction(0, 1),
                        )
                if any(sc == 0 for sc in c_scales):
                    consistent = False
                else:
                    if c_scales[0] < 0:
                        c_scales = [-sc for sc in c_scales]
                    for s_idx, s_nodes in enumerate(sub_trees):
                        for u in s_nodes:
                            raw_signed[u] *= c_scales[s_idx]

        min_abs = min(abs(raw_signed[u]) for u in comp)
        if min_abs == 0:
            min_abs = Fraction(1, 1)

        if consistent:
            for u in comp:
                abs_ratios[u] = abs(raw_signed[u]) / min_abs
            denom_lcm = 1
            for u in comp:
                norm_s = raw_signed[u] / min_abs
                denom_lcm = math.lcm(denom_lcm, norm_s.denominator)
            for u in comp:
                norm_s = raw_signed[u] / min_abs
                signed_int_lacing[u] = int(norm_s * denom_lcm)
        else:
            fallback = Fraction(max_edge_q, 1)
            for u in comp:
                tree_r = abs(raw_signed[u]) / min_abs
                abs_ratios[u] = max(tree_r, fallback)
                signed_int_lacing[u] = 1

        components.append((comp, consistent))

    return abs_ratios, signed_int_lacing, components


def _count_decoupled_u1(quiver: Quiver) -> tuple[int, list[list[int]]]:
    """Count decoupled overall U(1) subgroups across connected gauge components.

    Each connected gauge component contributes one decoupled `U(1)` subgroup
    iff all of its gauge nodes have algebra `"U"` with `N > 0`, its gauge-gauge
    and hyperedge charge ratios admit a 1D neutral kernel (`consistent` is
    `True`), and no active 2-node edge or hyperedge couples the component to a
    flavor node (`N > 0`) or external gauge node (`N > 0`).

    Args:
        quiver (Quiver): The quiver object to inspect.

    Returns:
        tuple[int, list[list[int]]]: Pair `(count, decoupled_components)`
        giving the total number of decoupled `U(1)` factors and the ordered
        list of gauge-node index lists for each decoupled component.
    """
    _, _, components = _compute_gauge_lacing_ratios(quiver)
    if not components:
        return 0, []

    active_hyperedges = [
        he
        for he in _get_quiver_hyperedges(quiver)
        if int(he.get("multiplicity", 1)) > 0
        and all(
            quiver.graph.nodes[u_a]["data"].N > 0 for u_a in he.get("nodes", ())
        )
    ]

    if len(components) == 1:
        for i in quiver.graph.nodes():
            nd_i = quiver.graph.nodes[i]["data"]
            if (
                nd_i.is_flavor
                and nd_i.N > 0
                and all(nb == i for nb in quiver.graph.neighbors(i))
                and not any(i in he["nodes"] for he in active_hyperedges)
            ):
                return 0, []

    dec_comps: list[list[int]] = []
    for comp, consistent in components:
        if not consistent or not comp:
            continue
        comp_set = set(comp)
        if not all(
            quiver.graph.nodes[u]["data"].algebra == "U"
            and quiver.graph.nodes[u]["data"].N > 0
            for u in comp
        ):
            continue
        has_external = False
        for u in comp:
            for nb in quiver.graph.neighbors(u):
                if nb == u or nb in comp_set:
                    continue
                nd_nb = quiver.graph.nodes[nb]["data"]
                if nd_nb.N <= 0:
                    continue
                w_e = quiver.graph.edges[u, nb].get("weight", 1)
                if any(
                    m_e > 0
                    for m_e, _, _ in _unpack_edge_channels(
                        w_e, u, nb, False, nd_nb.is_flavor
                    )
                ):
                    has_external = True
                    break
            if has_external:
                break
        if has_external:
            continue
        for he in active_hyperedges:
            he_nodes = he["nodes"]
            if any(u_a in comp_set for u_a in he_nodes) and any(
                u_a not in comp_set for u_a in he_nodes
            ):
                has_external = True
                break
        if not has_external:
            dec_comps.append(list(comp))

    return len(dec_comps), dec_comps


def _has_decoupled_u1(quiver: Quiver) -> bool:
    """Return True if at least one gauge component has a decoupled U(1).

    Args:
        quiver (Quiver): The quiver object to inspect.

    Returns:
        bool: `True` if `_count_decoupled_u1(quiver)[0] > 0`, `False`
        otherwise.
    """
    return _count_decoupled_u1(quiver)[0] > 0


def _compute_node_excess(quiver: Quiver, node_idx: int) -> int | float:
    """Compute node excess for a single gauge node from algebra and neighbors.

    The excess number e_i measures the flavor balance at node i:

    * U(N): e_i = N_f - 2N
    * SU(N): e_i = N_f - 2N + 1
    * SO(N): e_i = N_f - N + 1
    * USp(2r): e_i = N_f - 2r - 1
    * G2, E6: e_i = N_f - 4
    * F4, E7: e_i = N_f - 3
    * E8: e_i = N_f - 2

    where N_f is the number of full hypermultiplets transforming in the
    fundamental representation of node i (for self-conjugate fundamentals on
    SO, USp, G2, F4, E7, and E8, N_f = n_half / 2 where n_half is the number
    of fundamental half-hypermultiplets). A standard adjoint self-loop on
    `U(1)` is gauge-neutral and contributes 0 to `n_half`.

    Args:
        quiver (Quiver): The quiver object.
        node_idx (int): Graph index of the target node.

    Returns:
        int | float: Computed excess number e_i.
    """
    node_data = quiver.graph.nodes[node_idx]["data"]

    n_half = 0
    for neighbor in quiver.graph.neighbors(node_idx):
        w = quiver.graph.edges[node_idx, neighbor].get("weight", 1)
        neigh_node = quiver.graph.nodes[neighbor]["data"]
        if neighbor == node_idx:
            scale_self = (
                2 if node_data.algebra in _REAL_OR_PSEUDOREAL_ALGEBRAS else 1
            )
            for mult, q_self, rep, _ in _unpack_self_loop_channels(
                w, node_data.algebra
            ):
                if mult <= 0:
                    continue
                if rep is None:
                    if abs(q_self) > 1:
                        eff_rep = "fundamental"
                    elif node_data.algebra == "USp":
                        eff_rep = "antisymmetric"
                    else:
                        eff_rep = "adjoint"
                else:
                    eff_rep = rep
                _, idx_loop, _ = _node_rep_dim_and_index(
                    node_data, eff_rep, q_self
                )
                n_half += scale_self * mult * idx_loop
        else:
            neigh_eff_n = neigh_node.N
            if (
                node_data.algebra in _REAL_OR_PSEUDOREAL_ALGEBRAS
                and neigh_node.algebra not in _REAL_OR_PSEUDOREAL_ALGEBRAS
            ):
                neigh_eff_n = 2 * neigh_node.N
            for mult, q_node, _ in _unpack_edge_channels(
                w, node_idx, neighbor, node_data.is_flavor, neigh_node.is_flavor
            ):
                n_half += mult * abs(q_node) * neigh_eff_n

    for he in _get_quiver_hyperedges(quiver):
        he_nodes = he["nodes"]
        if node_idx not in he_nodes:
            continue
        he_mult = int(he["multiplicity"])
        he_charges = he["charges"]
        he_reps = he["reps"]
        he_matter = he["matter"]
        leg_dims = [
            _node_rep_dim_and_index(
                quiver.graph.nodes[he_nodes[b]]["data"],
                he_reps[b],
                he_charges[b],
            )[0]
            for b in range(len(he_nodes))
        ]
        for a, u_a in enumerate(he_nodes):
            if u_a != node_idx:
                continue
            _, idx_a, _ = _node_rep_dim_and_index(
                node_data, he_reps[a], he_charges[a]
            )
            spec_dim = 1
            for b, d_b in enumerate(leg_dims):
                if b != a:
                    spec_dim *= d_b
            if node_data.algebra in _REAL_OR_PSEUDOREAL_ALGEBRAS:
                m_scale: int | float = 1 if he_matter == "half" else 2
            else:
                m_scale = 0.5 if he_matter == "half" else 1
            contrib = he_mult * m_scale * idx_a * spec_dim
            if isinstance(contrib, float) and contrib.is_integer():
                n_half += int(contrib)
            else:
                n_half += contrib

    if node_data.algebra in ("SO", "USp"):
        n_f: int | float = (
            int(n_half) // 2
            if isinstance(n_half, int) and n_half % 2 == 0
            else 0.5 * n_half
        )
        if isinstance(n_f, float) and n_f.is_integer():
            n_f = int(n_f)
        if node_data.algebra == "SO":
            return n_f - node_data.N + 1
        return n_f - node_data.N - 1
    if node_data.algebra in _EXCEPTIONAL_EXCESS_SHIFT:
        if node_data.algebra in _REAL_OR_PSEUDOREAL_ALGEBRAS:
            n_f = (
                int(n_half) // 2
                if isinstance(n_half, int) and n_half % 2 == 0
                else 0.5 * n_half
            )
            if isinstance(n_f, float) and n_f.is_integer():
                n_f = int(n_f)
        else:
            n_f = n_half
        return n_f - _EXCEPTIONAL_EXCESS_SHIFT[node_data.algebra]
    if isinstance(n_half, float) and n_half.is_integer():
        n_half = int(n_half)
    if node_data.algebra == "SU":
        return n_half - 2 * node_data.N + 1
    return n_half - 2 * node_data.N


def compute_excess(quiver: Quiver) -> dict[int, int | float]:
    """Compute and assign excess numbers for all gauge nodes in the quiver.

    Updates `excess_number` in place on every gauge node (setting flavor
    nodes to `None`) and returns a dictionary mapping gauge node indices to
    their computed excess numbers.

    Args:
        quiver (Quiver): The quiver object to update.

    Returns:
        dict[int, int | float]: Mapping `{gauge_node_id: excess_number}`.
    """
    excess_map: dict[int, int | float] = {}
    for i in sorted(quiver.graph.nodes()):
        node = quiver.graph.nodes[i]["data"]
        if node.is_flavor:
            node.excess_number = None
        else:
            excess = _compute_node_excess(quiver, i)
            node.excess_number = excess
            excess_map[i] = excess
    return excess_map


def dim_cb(quiver: Quiver) -> int:
    """Compute the quaternionic dimension of the Coulomb branch.

    Evaluates `dim_H(C) = sum_{v in gauge} r_v - n_decouple`, where `r_v` is
    the Cartan rank of gauge node `v` (`N` for `U(N)`, `N-1` for `SU(N)`,
    `floor(N/2)` for `SO(N)`, `r` for `USp(2r)`) and `n_decouple` counts
    connected gauge components that are unframed, purely `U(N)`, and carry a
    cycle-consistent 1D decoupled `U(1)` subgroup.

    Args:
        quiver (Quiver): The quiver object.

    Returns:
        int: Quaternionic dimension of the Coulomb branch.
    """
    if quiver.n == 0:
        return 0

    gauge_nodes = [node for node in quiver.nodes if not node.is_flavor]
    if not gauge_nodes:
        return 0

    n_decouple, _ = _count_decoupled_u1(quiver)

    return sum(node.rank for node in gauge_nodes) - n_decouple


def _is_u1_or_trivial_node(node: Any) -> bool:
    """Return True if `node` is abelian (`U(1)`, `SO(2)`, `O(2)`) or trivial.

    Args:
        node (Any): `QuiverNode` metadata object to inspect.

    Returns:
        bool: `True` when `node.N <= 0`, `(node.algebra == "U" and
        node.N == 1)`, or `(node.algebra in ("SO", "O") and node.N == 2)`,
        `False` otherwise.
    """
    return bool(
        node.N <= 0
        or (node.algebra == "U" and node.N == 1)
        or (node.algebra in ("SO", "O") and node.N == 2)
    )


def _self_dual_node_fs(node_data: Any) -> tuple[int, bool]:
    """Return `(fs_indicator, is_reducible_pair)` for a defining 2-node leg.

    Args:
        node_data (Any): `QuiverNode` metadata object.

    Returns:
        tuple[int, bool]: Pair `(fs_indicator, is_reducible_pair)` where
        `fs_indicator` is `+1` (real), `-1` (pseudoreal), or `0` (complex),
        and `is_reducible_pair` is `True` for trivial (`N <= 0`) or connected
        abelian `SO(2)` / `Spin(2)` nodes whose vector representation splits
        into a conjugate `(+1) + (-1)` pair.
    """
    if node_data.N <= 0:
        return 1, True
    if node_data.algebra in ("SO", "O"):
        if node_data.N == 2 and getattr(node_data, "global_form", None) not in (
            "O",
            "O+",
            "O-",
            "Pin+",
            "Pin-",
        ):
            return 1, True
        return 1, False
    if node_data.algebra in ("G2", "F4", "E8"):
        return 1, False
    if node_data.algebra in ("USp", "E7"):
        return -1, False
    return 0, False


def _hyperedge_leg_fs_indicator(node_data: Any, rep: str | None, q: int) -> int:
    """Return the Frobenius--Schur indicator (`-1`, `0`, `+1`) of a leg.

    Args:
        node_data (Any): `QuiverNode` metadata object.
        rep (str | None): Leg representation name.
        q (int): Integer charge on the leg.

    Returns:
        int: `+1` (real), `-1` (pseudoreal), or `0` (complex).
    """
    from .core import _leg_frobenius_schur

    return _leg_frobenius_schur(node_data, rep, q)


_EXCEPTIONAL_FUND_LONG_INDEX: dict[str, int] = {
    "G2": 2,
    "F4": 6,
    "E6": 6,
    "E7": 12,
    "E8": 60,
}

_EXCEPTIONAL_ADJ_LONG_INDEX: dict[str, int] = {
    "G2": 8,
    "F4": 18,
    "E6": 24,
    "E7": 36,
    "E8": 60,
}


def _long_root_dynkin_index(
    node_data: Any, rep: str | None = "fundamental", q: int = 1
) -> int:
    """Return the exact integer long-root Dynkin index `I_long(G, R)`.

    Normalized so that a defining fundamental doublet on a long-root `SU(2)`
    subgroup satisfies `I_long(SU(2), fund) = 1` (`I_long(G, adj) = 2 * h^v`
    on simple Lie algebras).

    Args:
        node_data (Any): `QuiverNode` metadata instance.
        rep (str | None, optional): Representation identifier (`"fundamental"`,
            `"antifundamental"`, `"adjoint"`, `"antisymmetric"`, `"symmetric"`,
            or `"determinant"`). Defaults to `"fundamental"`.
        q (int, optional): Integer abelian charge multiplier. Defaults to `1`.

    Returns:
        int: Exact integer long-root Dynkin index `I_long(G, R)`.

    Raises:
        ValueError: If `rep` is not a recognized representation identifier.
    """
    if rep is None:
        r_clean = "fundamental"
    else:
        key = str(rep).strip().lower().replace("-", "_").replace(" ", "_")
        if key not in _SELF_LOOP_REP_ALIASES:
            raise ValueError(f"Unsupported representation {rep!r}.")
        r_clean = _SELF_LOOP_REP_ALIASES[key]

    alg = node_data.algebra
    n_val = int(node_data.N)
    abs_q = abs(int(q))
    if n_val <= 0 or abs_q == 0:
        return 0

    if r_clean == "determinant":
        return abs_q * abs_q if (alg == "U" and n_val == 1) else 0

    if alg == "USp":
        i_fund = 1
    elif alg in ("SU", "U"):
        i_fund = 1 if n_val >= 2 else abs_q * abs_q
    elif alg in ("SO", "O"):
        if n_val <= 1:
            i_fund = 0
        elif n_val == 2:
            i_fund = 2 * abs_q * abs_q
        elif n_val == 3:
            i_fund = 4
        else:
            i_fund = 2
    elif alg in _EXCEPTIONAL_FUND_LONG_INDEX:
        i_fund = _EXCEPTIONAL_FUND_LONG_INDEX[alg]
    else:
        i_fund = 1

    if r_clean in ("fundamental", "antifundamental"):
        return i_fund

    if r_clean == "adjoint":
        if alg == "USp":
            return n_val + 2
        if alg in ("SU", "U"):
            return 2 * n_val if n_val >= 2 else 0
        if alg in ("SO", "O"):
            if n_val <= 2:
                return 0
            if n_val == 3:
                return 4
            return 2 * (n_val - 2)
        if alg in _EXCEPTIONAL_ADJ_LONG_INDEX:
            return _EXCEPTIONAL_ADJ_LONG_INDEX[alg]
        return 2 * n_val

    if r_clean == "antisymmetric":
        if n_val < 2:
            return 0
        return (n_val - 2) * i_fund

    if r_clean == "symmetric":
        if alg == "U" and n_val == 1:
            return 4 * abs_q * abs_q
        if alg in ("SO", "O") and n_val == 2:
            return 8 * abs_q * abs_q
        return (n_val + 2) * i_fund

    raise ValueError(f"Unsupported representation {rep!r}.")


def _find_parity_anomalous_nodes(quiver: Quiver) -> list[tuple[int, str, int]]:
    """Identify gauge nodes carrying an odd half-hypermultiplet Dynkin index.

    Sums the integer long-root Dynkin indices `I_long(G_v, R_j|_{G_v})` across
    all irreducible pseudoreal half-hypermultiplet channels coupled to each
    gauge node `v` with `rank >= 1` (`N > 0`). Full hypermultiplet channels
    (complex `R + R*`, real `R x C^2`, self-loops, `matter == "full"`
    hyperedges, or reducible `SO(2)` / `Spin(2)` vector pairs) induce integer
    Chern--Simons shifts and contribute `0` to `I_half`.

    Args:
        quiver (Quiver): The quiver object to inspect.

    Returns:
        list[tuple[int, str, int]]: Ordered list of `(node_id, label, i_half)`
        triples for all gauge nodes where `i_half % 2 == 1`.
    """
    graph = getattr(quiver, "graph", None)
    if graph is None:
        return []

    gauge_nodes = [
        v
        for v in sorted(graph.nodes())
        if not graph.nodes[v]["data"].is_flavor
        and graph.nodes[v]["data"].rank >= 1
        and graph.nodes[v]["data"].N > 0
    ]
    if not gauge_nodes:
        return []

    i_half_map: dict[int, int] = dict.fromkeys(gauge_nodes, 0)

    for u, v, data in graph.edges(data=True):
        if u == v:
            continue
        node_u = graph.nodes[u]["data"]
        node_v = graph.nodes[v]["data"]
        if node_u.N <= 0 or node_v.N <= 0:
            continue
        if (
            node_u.algebra not in _REAL_OR_PSEUDOREAL_ALGEBRAS
            or node_v.algebra not in _REAL_OR_PSEUDOREAL_ALGEBRAS
        ):
            continue
        fs_u, red_u = _self_dual_node_fs(node_u)
        fs_v, red_v = _self_dual_node_fs(node_v)
        if red_u or red_v or (fs_u * fs_v != -1):
            continue

        w = data.get("weight", 1)
        for mult, q_u, q_v in _unpack_edge_channels(
            w, u, v, node_u.is_flavor, node_v.is_flavor
        ):
            if mult <= 0 or q_u == 0 or q_v == 0:
                continue
            if (abs(q_u) != 1 and not _is_u1_or_trivial_node(node_u)) or (
                abs(q_v) != 1 and not _is_u1_or_trivial_node(node_v)
            ):
                continue
            if u in i_half_map and abs(q_u) == 1:
                i_half_map[u] += (
                    mult
                    * _long_root_dynkin_index(node_u, "fundamental", q_u)
                    * int(node_v.N)
                )
            if v in i_half_map and abs(q_v) == 1:
                i_half_map[v] += (
                    mult
                    * _long_root_dynkin_index(node_v, "fundamental", q_v)
                    * int(node_u.N)
                )

    for he in _get_quiver_hyperedges(quiver):
        if he.get("matter") != "half":
            continue
        mult_he = int(he.get("multiplicity", 1))
        if mult_he <= 0:
            continue
        he_nodes = he["nodes"]
        he_charges = he["charges"]
        he_reps = he["reps"]
        if not he_nodes or any(
            graph.nodes[u_a]["data"].N <= 0 for u_a in he_nodes
        ):
            continue

        non_lagrangian = False
        for a, u_a in enumerate(he_nodes):
            nd_a = graph.nodes[u_a]["data"]
            q_a = int(he_charges[a])
            r_a = _SELF_LOOP_REP_ALIASES.get(
                str(he_reps[a] or "fundamental").strip().lower(),
                "fundamental",
            )
            if q_a == 0 or (
                abs(q_a) != 1
                and r_a != "determinant"
                and not _is_u1_or_trivial_node(nd_a)
            ):
                non_lagrangian = True
                break
        if non_lagrangian:
            continue

        prod_fs = 1
        for a, u_a in enumerate(he_nodes):
            prod_fs *= _hyperedge_leg_fs_indicator(
                graph.nodes[u_a]["data"], he_reps[a], int(he_charges[a])
            )
        if prod_fs != -1:
            continue

        leg_dims = [
            _node_rep_dim_and_index(
                graph.nodes[he_nodes[b]]["data"],
                he_reps[b],
                int(he_charges[b]),
            )[0]
            for b in range(len(he_nodes))
        ]
        if any(d_b <= 0 for d_b in leg_dims):
            continue

        seen_v: set[int] = set()
        for v in he_nodes:
            if v in seen_v or v not in i_half_map:
                continue
            seen_v.add(v)
            nd_v = graph.nodes[v]["data"]
            pos_v = [a for a, u_a in enumerate(he_nodes) if u_a == v]
            spec_dim = math.prod(
                leg_dims[b] for b in range(len(he_nodes)) if he_nodes[b] != v
            )
            local_sum = 0
            for a in pos_v:
                idx_a = _long_root_dynkin_index(
                    nd_v, he_reps[a], int(he_charges[a])
                )
                other_v_dim = math.prod(leg_dims[ap] for ap in pos_v if ap != a)
                local_sum += idx_a * other_v_dim
            i_half_map[v] += mult_he * spec_dim * local_sum

    return [
        (v, graph.nodes[v]["data"].label, i_half_map[v])
        for v in gauge_nodes
        if i_half_map[v] % 2 == 1
    ]


def _warn_parity_anomaly(
    quiver: Quiver, *, warn: bool = True, stacklevel: int = 3
) -> None:
    """Emit a non-blocking `MqtoolsWarning` for parity-anomalous gauge nodes.

    Args:
        quiver (Quiver): The quiver object to inspect.
        warn (bool, optional): If `True`, emit an `MqtoolsWarning` when one or
            more gauge nodes have an odd half-hypermultiplet Dynkin index sum.
            Defaults to `True`.
        stacklevel (int, optional): Caller stack offset forwarded to
            `_emit_user_warning`. Defaults to `3`.
    """
    if not warn or not hasattr(quiver, "graph"):
        return
    anomalous = _find_parity_anomalous_nodes(quiver)
    if not anomalous:
        return
    max_report = 10
    shown = anomalous[:max_report]
    node_str = ", ".join(f"#{v} ({lbl}, I_half={ih})" for v, lbl, ih in shown)
    if len(anomalous) > max_report:
        node_str += ", ..."
    msg = (
        f"Nodes {node_str} carry an odd half-hypermultiplet Dynkin index "
        "sum, inducing a 3d Z_2 parity anomaly at zero Chern--Simons level. "
        "Proceeding with formal moduli-space evaluation..."
    )
    _emit_user_warning(msg, warn=warn, stacklevel=stacklevel)


def _diagnose_higgs_branch(
    quiver: Quiver,
    *,
    decoupling_node: int | bool | None = None,
    ungauge_mode: str = "standard",
    lattice_constraints: Sequence[dict[str, Any]] | None = None,
) -> tuple[int | None, str | None]:
    """Evaluate Lagrangian Higgs branch dimension or return a failure reason.

    Checks that every non-unit hypermultiplet charge sits exclusively on an
    abelian (`U(1)`, `SO(2)`, or `O(2)`) endpoint (so the quiver admits a
    3d N=4 Lagrangian hypermultiplet representation), that every non-decoupled
    rank-1 abelian gauge node couples to at least one charged hypermultiplet,
    and that complete Higgsing yields a non-negative quaternionic dimension
    `n_H - n_V >= 0` (including overall `U(1)` decoupling and optional linear
    determinant `lattice_constraints` when applicable).

    Args:
        quiver (Quiver): The quiver object to diagnose.
        decoupling_node (int | bool | None, optional): Explicit decoupling node
            selector or boolean toggle. Defaults to `None`.
        ungauge_mode (str, optional): Overall `U(1)` ungauging scheme
            (`"standard"` or `"fixed-charge"`). Defaults to `"standard"`.
        lattice_constraints (Sequence[dict[str, Any]] | None, optional):
            Linear determinant constraints on `U(N)` gauge factors. Defaults
            to `None`.

    Returns:
        tuple[int | None, str | None]: Pair `(dim_hb_value, failure_reason)`,
        where `dim_hb_value` is a non-negative integer when valid (`reason` is
        `None`) or `None` when invalid (`reason` explains the physical cause).

    Raises:
        ValueError: If an orthosymplectic quiver has an odd number of
            half-hypermultiplets.
    """
    if quiver.n == 0:
        return int(getattr(quiver, "free_hypers", 0)), None

    abelian_gauge_nodes: set[int] = set()
    for idx_g in sorted(quiver.graph.nodes()):
        nd_g = quiver.graph.nodes[idx_g]["data"]
        if not nd_g.is_flavor and (
            (nd_g.algebra == "U" and nd_g.N == 1)
            or (nd_g.algebra in ("SO", "O") and nd_g.N == 2)
        ):
            abelian_gauge_nodes.add(idx_g)
    abelian_charged: set[int] = set()

    for u, v, data in quiver.graph.edges(data=True):
        w = data.get("weight", 1)
        node_u = quiver.graph.nodes[u]["data"]
        node_v = quiver.graph.nodes[v]["data"]
        if u == v:
            for mult, q_u, rep_u, _ in _unpack_self_loop_channels(
                w, node_u.algebra
            ):
                if mult <= 0:
                    continue
                if u in abelian_gauge_nodes and (
                    rep_u in ("fundamental", "antifundamental", "symmetric")
                    or (rep_u is None and abs(q_u) > 1)
                    or (
                        node_u.algebra == "U"
                        and rep_u == "determinant"
                        and q_u != 0
                    )
                ):
                    abelian_charged.add(u)
                if node_u.N > 0:
                    if q_u == 0:
                        det_prefix = (
                            "determinant " if rep_u == "determinant" else ""
                        )
                        return None, (
                            "Higgs branch is not computable from the quiver: "
                            f"{det_prefix}self-loop on node {u} "
                            f"({node_u.label}) carries zero charge q=0."
                        )
                    if (
                        rep_u != "determinant"
                        and abs(q_u) != 1
                        and not _is_u1_or_trivial_node(node_u)
                    ):
                        return None, (
                            "Higgs branch is not computable from the quiver: "
                            f"self-loop on non-abelian node {u} "
                            f"({node_u.label}) carries charge q={q_u}, which "
                            "has no 3d N=4 Lagrangian hypermultiplet "
                            "representation."
                        )
        elif node_u.N > 0 and node_v.N > 0:
            for mult, q_u, q_v in _unpack_edge_channels(
                w, u, v, node_u.is_flavor, node_v.is_flavor
            ):
                if mult <= 0:
                    continue
                if q_u == 0 or q_v == 0:
                    return None, (
                        "Higgs branch is not computable from the quiver: edge "
                        f"({u}, {v}) carries zero hypermultiplet charge "
                        f"({q_u}, {q_v})."
                    )
                if u in abelian_gauge_nodes:
                    abelian_charged.add(u)
                if v in abelian_gauge_nodes:
                    abelian_charged.add(v)
                if abs(q_u) != 1 and not _is_u1_or_trivial_node(node_u):
                    return None, (
                        "Higgs branch is not computable from the quiver: "
                        f"non-simply-laced edge ({u}, {v}) with charges "
                        f"({q_u}, {q_v}) attaches non-unit charge q={q_u} to "
                        f"non-abelian node {u} ({node_u.label}), which has no "
                        "3d N=4 Lagrangian hypermultiplet representation."
                    )
                if abs(q_v) != 1 and not _is_u1_or_trivial_node(node_v):
                    return None, (
                        "Higgs branch is not computable from the quiver: "
                        f"non-simply-laced edge ({u}, {v}) with charges "
                        f"({q_u}, {q_v}) attaches non-unit charge q={q_v} to "
                        f"non-abelian node {v} ({node_v.label}), which has no "
                        "3d N=4 Lagrangian hypermultiplet representation."
                    )

    n_dec_u1, dec_comps = _count_decoupled_u1(quiver)
    eff_u1_reduction = n_dec_u1
    constrained_u1_support: set[int] = set()
    explicit_dec_set: set[int] = set()
    mode_norm = (
        str(ungauge_mode or "standard").strip().lower().replace("_", "-")
    )
    if decoupling_node is False:
        eff_u1_reduction = 0
    elif lattice_constraints or (
        mode_norm == "fixed-charge"
        and decoupling_node is not None
        and decoupling_node is not False
    ):
        from .hilbert_series.branches.coulomb.evaluation import (
            _normalize_lattice_constraints,
        )

        norm_c = _normalize_lattice_constraints(quiver, lattice_constraints)
        c_nodes = {u for w in norm_c for u in w}
        constrained_u1_support.update(c_nodes)
        u_gauge = [
            idx_g
            for idx_g in sorted(quiver.graph.nodes())
            if not quiver.graph.nodes[idx_g]["data"].is_flavor
            and quiver.graph.nodes[idx_g]["data"].algebra == "U"
        ]
        if (
            isinstance(decoupling_node, int)
            and not isinstance(decoupling_node, bool)
            and decoupling_node in u_gauge
        ):
            if mode_norm == "fixed-charge" or any(
                decoupling_node in c for c in dec_comps
            ):
                explicit_dec_set.add(decoupling_node)
            for comp in dec_comps:
                if decoupling_node not in comp and not (set(comp) & c_nodes):
                    for u_c in comp:
                        if u_c in u_gauge:
                            explicit_dec_set.add(u_c)
                            break
        elif decoupling_node is True and mode_norm == "fixed-charge":
            if dec_comps:
                for comp in dec_comps:
                    if not (set(comp) & c_nodes):
                        for u_c in comp:
                            if u_c in u_gauge:
                                explicit_dec_set.add(u_c)
                                break
            elif u_gauge:
                explicit_dec_set.add(u_gauge[0])
        else:
            for comp in dec_comps:
                if not (set(comp) & c_nodes):
                    for u_c in comp:
                        if u_c in u_gauge:
                            explicit_dec_set.add(u_c)
                            break

        rem_u = [u for u in u_gauge if u not in explicit_dec_set]
        c_rank = 0
        if norm_c and rem_u:
            import sympy as sp

            c_mat = sp.Matrix(
                [
                    [
                        w.get(u, 0) * int(quiver.graph.nodes[u]["data"].N)
                        for u in rem_u
                    ]
                    for w in norm_c
                ]
            )
            c_rank = int(c_mat.rank())
        eff_u1_reduction = len(explicit_dec_set) + c_rank

    dim_h = float(eff_u1_reduction)

    for u, v, data in quiver.graph.edges(data=True):
        if u != v:
            w = data.get("weight", 1)
            node_u = quiver.graph.nodes[u]["data"]
            node_v = quiver.graph.nodes[v]["data"]
            channels_uv = _unpack_edge_channels(
                w, u, v, node_u.is_flavor, node_v.is_flavor
            )
            mult = sum(m for m, _, _ in channels_uv)
            if (
                node_u.algebra in _REAL_OR_PSEUDOREAL_ALGEBRAS
                and node_v.algebra in _REAL_OR_PSEUDOREAL_ALGEBRAS
            ):
                fs_u, red_u = _self_dual_node_fs(node_u)
                fs_v, red_v = _self_dual_node_fs(node_v)
                if not red_u and not red_v and (fs_u * fs_v == 1):
                    for m_c, _, _ in channels_uv:
                        if m_c > 0 and m_c % 2 != 0:
                            return None, (
                                "Higgs branch is not computable from the "
                                f"quiver: edge ({u}, {v}) between "
                                f"{node_u.label} and {node_v.label} has "
                                "Frobenius--Schur indicator +1 (orthogonal) "
                                "and odd half-hypermultiplet multiplicity "
                                f"{m_c}, which has no 3d N=4 hypermultiplet "
                                "pairing."
                            )
                dim_h += 0.5 * mult * node_u.N * node_v.N
            else:
                dim_h += float(mult * node_u.N * node_v.N)

    for he in _get_quiver_hyperedges(quiver):
        he_nodes = he["nodes"]
        he_charges = he["charges"]
        he_reps = he["reps"]
        for a, u_a in enumerate(he_nodes):
            nd_a = quiver.graph.nodes[u_a]["data"]
            q_a = he_charges[a]
            if q_a == 0 and nd_a.N > 0:
                return None, (
                    "Higgs branch is not computable from the quiver: "
                    f"hyperedge {he_nodes} carries zero charge on node {u_a}."
                )
            if (
                abs(q_a) != 1
                and nd_a.N > 0
                and he_reps[a] != "determinant"
                and not _is_u1_or_trivial_node(nd_a)
            ):
                return None, (
                    "Higgs branch is not computable from the quiver: "
                    f"hyperedge {he_nodes} attaches non-unit charge q={q_a} "
                    f"to non-abelian node {u_a} ({nd_a.label})."
                )
        if he["matter"] == "half":
            prod_fs = 1
            for a, u_a in enumerate(he_nodes):
                nd_a = quiver.graph.nodes[u_a]["data"]
                prod_fs *= _hyperedge_leg_fs_indicator(
                    nd_a, he_reps[a], he_charges[a]
                )
            if prod_fs != -1:
                return None, (
                    "Higgs branch is not computable from the quiver: "
                    f"half-hypermultiplet hyperedge {he_nodes} has "
                    f"Frobenius--Schur indicator {prod_fs} (expected -1 for "
                    "pseudoreal pairing)."
                )
        prod_dim = 1
        for a, u_a in enumerate(he_nodes):
            nd_a = quiver.graph.nodes[u_a]["data"]
            d_a, _, _ = _node_rep_dim_and_index(nd_a, he_reps[a], he_charges[a])
            prod_dim *= d_a
        if int(he["multiplicity"]) > 0 and prod_dim > 0:
            for a, u_a in enumerate(he_nodes):
                if u_a in abelian_gauge_nodes:
                    nd_a = quiver.graph.nodes[u_a]["data"]
                    rep_a = he_reps[a]
                    q_a = he_charges[a]
                    if q_a != 0 and (
                        rep_a in ("fundamental", "antifundamental", "symmetric")
                        or (nd_a.algebra == "U" and rep_a == "determinant")
                    ):
                        abelian_charged.add(u_a)
        factor_he = 0.5 if he["matter"] == "half" else 1.0
        dim_h += factor_he * float(he["multiplicity"]) * float(prod_dim)

    for i in quiver.graph.nodes():
        node = quiver.graph.nodes[i]["data"]
        if not node.is_flavor:
            if node.algebra in _EXCEPTIONAL_DIM_G:
                dim_g = _EXCEPTIONAL_DIM_G[node.algebra]
            elif node.algebra == "U":
                dim_g = node.N**2
            elif node.algebra == "SU":
                dim_g = (node.N**2 - 1) if node.N > 0 else 0
            elif node.algebra == "USp":
                dim_g = node.rank * (2 * node.rank + 1)
            else:
                e_i = getattr(node, "epsilon", 0)
                dim_g = node.rank * (2 * node.rank - 1 + 2 * e_i)

            nh_self = 0.0
            if quiver.graph.has_edge(i, i):
                w_self = quiver.graph.edges[i, i].get("weight", 1)
                for mult, q_self, rep, traceless in _unpack_self_loop_channels(
                    w_self, node.algebra
                ):
                    if rep == "determinant":
                        nh_self += float(mult * (1 if node.N > 0 else 0))
                    elif rep in ("fundamental", "antifundamental") or (
                        rep is None and abs(q_self) > 1
                    ):
                        nh_self += float(mult * node.N)
                    elif node.algebra in ("USp", "E7"):
                        if rep == "antisymmetric" or (
                            rep is None and node.algebra == "USp"
                        ):
                            nh_self += float(
                                mult
                                * (
                                    node.N * (node.N - 1) // 2
                                    - (1 if traceless else 0)
                                )
                            )
                        elif rep == "symmetric":
                            nh_self += float(
                                mult * (node.N * (node.N + 1) // 2)
                            )
                        else:
                            nh_self += float(mult * dim_g)
                    elif node.algebra in ("SO", "G2", "F4", "E8"):
                        if rep == "symmetric":
                            nh_self += float(
                                mult
                                * (
                                    node.N * (node.N + 1) // 2
                                    - (1 if traceless else 0)
                                )
                            )
                        elif rep == "antisymmetric" and node.algebra != "SO":
                            nh_self += float(
                                mult * (node.N * (node.N - 1) // 2)
                            )
                        else:
                            nh_self += float(mult * dim_g)
                    elif rep == "antisymmetric":
                        nh_self += float(mult * (node.N * (node.N - 1) // 2))
                    elif rep == "symmetric":
                        nh_self += float(mult * (node.N * (node.N + 1) // 2))
                    else:
                        nh_self += float(
                            mult
                            * (
                                dim_g
                                - (
                                    1
                                    if (
                                        traceless
                                        and node.algebra == "U"
                                        and node.N > 0
                                    )
                                    else 0
                                )
                            )
                        )

            dim_h += nh_self - float(dim_g)

    if dim_h % 1 != 0:
        raise ValueError(
            "Anomalous theory: odd number of half-hypermultiplets detected."
        )

    val = int(dim_h)
    if val < 0:
        return None, (
            "Higgs branch dimension under complete Higgsing is negative "
            f"(n_H - n_V = {val} < 0): the gauge group is not completely "
            "Higgsed, so the Higgs branch cannot be evaluated via naive "
            "vector subtraction or Molien--Weyl integration."
        )

    uncharged_ab = abelian_gauge_nodes - abelian_charged
    if uncharged_ab:
        decoupled_ab: set[int] = set(explicit_dec_set) | (
            constrained_u1_support & uncharged_ab
        )
        if dec_comps and decoupling_node is not False:
            from .hilbert_series.branches.coulomb.utils import (
                _select_auto_decoupling_node_for_component,
            )

            for comp in dec_comps:
                auto_dec = _select_auto_decoupling_node_for_component(
                    quiver, comp
                )
                if (
                    isinstance(auto_dec, int)
                    and not isinstance(auto_dec, bool)
                    and auto_dec in uncharged_ab
                    and quiver.graph.nodes[auto_dec]["data"].algebra == "U"
                    and (
                        len(comp) >= 2
                        or quiver.graph.has_edge(auto_dec, auto_dec)
                        or any(
                            auto_dec in he["nodes"]
                            for he in _get_quiver_hyperedges(quiver)
                            if int(he.get("multiplicity", 1)) > 0
                        )
                    )
                ):
                    decoupled_ab.add(auto_dec)
        rem_uncharged = sorted(uncharged_ab - decoupled_ab)
        if rem_uncharged:
            u_un = rem_uncharged[0]
            nd_un = quiver.graph.nodes[u_un]["data"]
            return None, (
                "Higgs branch is not computable from the quiver: abelian "
                f"gauge node {u_un} ({nd_un.label}) carries no charged "
                "hypermultiplets, so the gauge group is not completely "
                "Higgsed."
            )

    if len(abelian_gauge_nodes) >= 2 and _has_uncharged_abelian_gauge_kernel(
        quiver,
        allow_decoupled_u1=(decoupling_node is not False),
        extra_fixed_nodes=explicit_dec_set,
        extra_constraints=(
            norm_c
            if (
                decoupling_node is not False
                and (
                    lattice_constraints
                    or (
                        mode_norm == "fixed-charge"
                        and decoupling_node is not None
                    )
                )
            )
            else None
        ),
    ):
        return None, (
            "Higgs branch is not computable from the quiver: an abelian "
            "gauge subgroup is uncharged under all hypermultiplets, so the "
            "gauge group is not completely Higgsed."
        )

    val += int(getattr(quiver, "free_hypers", 0))
    return val, None


def dim_hb(quiver: Quiver, *, warn: bool = True) -> int | None:
    """Compute the quaternionic dimension of the Higgs branch under Higgsing.

    Evaluates `dim_H(H) = n_H - n_V` across unitary, special unitary,
    orthosymplectic, and mixed unitary-orthosymplectic Lagrangian quivers
    assuming complete Higgsing. Each gauge node `G_i` contributes `dim(G_i)`
    to `n_V` (`N^2` for `U(N)`, `N^2 - 1` for `SU(N)`, `N(N-1)/2` for `SO(N)`,
    `r(2r+1)` for `USp(2r)`), self-loops `@` contribute `a_ii dim(G_i)` to
    `n_H`, and an overall `U(1)` decouples (`-1` to `n_V`) when all gauge
    nodes are `U(N)`, no flavor nodes are present, and a cycle-consistent 1D
    abelian gauge subgroup decouples. If a non-simply-laced edge attaches
    non-unit charge to a non-abelian node or `n_H - n_V < 0` (incomplete
    Higgsing), emits an `MqtoolsWarning` (`UserWarning`) when `warn=True` and
    returns `None`.

    Args:
        quiver (Quiver): The quiver object.
        warn (bool, optional): If `True`, emit an `MqtoolsWarning`
            (`UserWarning`) explaining why the Higgs branch dimension is
            undefined when returning `None`. Defaults to `True`.

    Returns:
        int | None: Quaternionic dimension of the Higgs branch, or `None` when
        the quiver is non-Lagrangian or not completely Higgsed.

    Raises:
        ValueError: If an orthosymplectic quiver has an odd number of
            half-hypermultiplets.
    """
    val, reason = _diagnose_higgs_branch(quiver)
    if val is None:
        if reason is not None:
            _emit_user_warning(reason, warn=warn, stacklevel=2)
        return None
    return val


def validate_excess(quiver: Quiver, strict: bool = False) -> bool:
    """Validate whether any gauge node in the quiver has negative excess.

    Args:
        quiver (Quiver): The quiver object.
        strict (bool): If True, raises a ValueError when underbalanced nodes are
            found. Defaults to False.

    Returns:
        bool: True if all gauge nodes have non-negative excess, False otherwise.

    Raises:
        ValueError: If `strict` is True and the quiver is underbalanced.
    """
    compute_excess(quiver)
    ub_nodes = [
        i
        for i, node in quiver.graph.nodes(data=True)
        if node["data"].excess_number is not None
        and node["data"].excess_number < 0
        and not node["data"].is_flavor
    ]
    if ub_nodes and strict:
        msg = f"This is an underbalanced quiver. See nodes: {ub_nodes}"
        raise ValueError(msg)
    return not ub_nodes


def _has_collective_ugly_monopole(quiver: Quiver) -> bool:
    """Detect collective or single-entry 2*Delta == 1 monopoles on U(N) blocks.

    Checks single-entry monopoles on adjoint-carrying `U(N >= 2)` nodes and
    center-of-mass 1-instanton block monopoles on framed or `U(1)`-leaf
    unframed affine Dynkin components where all local node excesses satisfy
    `e_i >= 0`.

    Args:
        quiver (Quiver): Quiver whose local gauge excesses are already `>= -1`.

    Returns:
        bool: `True` if a gauge-nontrivial block monopole satisfies
        `2*Delta == 1`, `False` otherwise.
    """
    _, signed_int_lacing, components = _compute_gauge_lacing_ratios(quiver)
    if not components:
        return False

    active_hyperedges = [
        he
        for he in _get_quiver_hyperedges(quiver)
        if int(he.get("multiplicity", 1)) > 0
        and all(
            quiver.graph.nodes[u_a]["data"].N > 0 for u_a in he.get("nodes", ())
        )
    ]

    def _leg_block_weights(
        nd_leg: Any, rep_leg: str | None, q_leg: int, nu_act: int, lu_s: int
    ) -> list[tuple[int, int]]:
        """Return `(weight_val, multiplicity)` pairs for a hyperedge leg.

        Evaluates the weight distribution of `nd_leg` in representation
        `rep_leg` with charge `q_leg` on the block flux `(lu_s^{nu_act},
        0^{N - nu_act})`.

        Args:
            nd_leg (Any): `QuiverNode` metadata on the hyperedge leg.
            rep_leg (str | None): Normalized representation label.
            q_leg (int): Integer charge on the leg.
            nu_act (int): Number of active block entries (`0 <= nu_act <= N`).
            lu_s (int): Signed integer lacing weight on the leg node.

        Returns:
            list[tuple[int, int]]: Non-empty `(weight_value, count)` pairs.
        """
        n_tot = int(nd_leg.N)
        if n_tot <= 0:
            return []
        if (
            nd_leg.is_flavor
            or nu_act <= 0
            or lu_s == 0
            or nd_leg.algebra != "U"
        ):
            d_leg, _, _ = _node_rep_dim_and_index(nd_leg, rep_leg, q_leg)
            return [(0, d_leg)] if d_leg > 0 else []
        n_zero = n_tot - nu_act
        r_key = _SELF_LOOP_REP_ALIASES.get(
            str(rep_leg or "fundamental").strip().lower(), "fundamental"
        )
        if r_key in ("fundamental", "antifundamental"):
            s_q = int(q_leg) if r_key == "fundamental" else -int(q_leg)
            out_w = [(s_q * lu_s, nu_act)]
            if n_zero > 0:
                out_w.append((0, n_zero))
            return out_w
        if r_key == "determinant":
            return [(int(q_leg) * nu_act * lu_s, 1)]
        if r_key == "antisymmetric":
            if n_tot < 2:
                return []
            out_w = []
            if nu_act >= 2:
                out_w.append(
                    (2 * int(q_leg) * lu_s, nu_act * (nu_act - 1) // 2)
                )
            if nu_act >= 1 and n_zero >= 1:
                out_w.append((int(q_leg) * lu_s, nu_act * n_zero))
            if n_zero >= 2:
                out_w.append((0, n_zero * (n_zero - 1) // 2))
            return out_w
        if r_key == "symmetric":
            out_w = [(2 * int(q_leg) * lu_s, nu_act * (nu_act + 1) // 2)]
            if n_zero >= 1:
                out_w.append((int(q_leg) * lu_s, nu_act * n_zero))
                out_w.append((0, n_zero * (n_zero + 1) // 2))
            return out_w
        # adjoint
        out_w = [(0, nu_act * nu_act + n_zero * n_zero)]
        if n_zero >= 1:
            out_w.append((int(q_leg) * lu_s, nu_act * n_zero))
            out_w.append((-int(q_leg) * lu_s, nu_act * n_zero))
        return out_w

    def _two_delta_block(
        comp_nodes: list[int],
        comp_set: set[int],
        n_tilde: dict[int, int],
        l_map: dict[int, int],
    ) -> int:
        """Evaluate `2 * Delta` for a block magnetic flux configuration.

        Args:
            comp_nodes (list[int]): Ordered gauge node indices in the
                connected unitary component.
            comp_set (set[int]): Set of gauge node indices in `comp_nodes`.
            n_tilde (dict[int, int]): Active block sizes `N_tilde_u` on each
                gauge node `u` (`0 <= N_tilde_u <= N_u`).
            l_map (dict[int, int]): Signed integer lacing weights `L_u` on
                each gauge node `u`.

        Returns:
            int: Twice the conformal dimension `2 * Delta` of the block
            monopole configuration.
        """
        total_2x: int | float = 0
        for u in comp_nodes:
            nu_val = n_tilde.get(u, 0)
            nd_u = quiver.graph.nodes[u]["data"]
            lu_s = l_map.get(u, 1)
            lu = abs(lu_s)
            if nu_val > 0:
                total_2x -= 2 * nu_val * (nd_u.N - nu_val) * lu
                if quiver.graph.has_edge(u, u):
                    w_s = quiver.graph.edges[u, u].get("weight", 1)
                    for (
                        mult_s,
                        q_s,
                        rep_s,
                        _,
                    ) in _unpack_self_loop_channels(w_s, nd_u.algebra):
                        if rep_s in (
                            "determinant",
                            "fundamental",
                            "antifundamental",
                        ) or (rep_s is None and abs(q_s) > 1):
                            total_2x += mult_s * abs(q_s) * nu_val * lu
                        elif rep_s == "antisymmetric":
                            total_2x += (
                                mult_s
                                * abs(q_s)
                                * (
                                    nu_val * (nu_val - 1) * lu
                                    + nu_val * (nd_u.N - nu_val) * lu
                                )
                            )
                        elif rep_s == "symmetric":
                            total_2x += (
                                mult_s
                                * abs(q_s)
                                * (
                                    nu_val * (nu_val + 1) * lu
                                    + nu_val * (nd_u.N - nu_val) * lu
                                )
                            )
                        else:
                            total_2x += (
                                2
                                * mult_s
                                * abs(q_s)
                                * nu_val
                                * (nd_u.N - nu_val)
                                * lu
                            )
            for nb in quiver.graph.neighbors(u):
                if nb == u:
                    continue
                nd_nb = quiver.graph.nodes[nb]["data"]
                w_e = quiver.graph.edges[u, nb].get("weight", 1)
                for mult_e, q_u, q_nb in _unpack_edge_channels(
                    w_e, u, nb, False, nd_nb.is_flavor
                ):
                    if nd_nb.is_flavor or nb not in comp_set:
                        if nu_val > 0 and nd_nb.N > 0:
                            total_2x += (
                                mult_e * nd_nb.N * nu_val * abs(q_u * lu_s)
                            )
                    elif nb in comp_set and u < nb:
                        nv_val = n_tilde.get(nb, 0)
                        if nu_val == 0 and nv_val == 0:
                            continue
                        lv_s = l_map.get(nb, 1)
                        active_diff = abs(q_u * lu_s - q_nb * lv_s)
                        total_2x += mult_e * (
                            nu_val * nv_val * active_diff
                            + nu_val * (nd_nb.N - nv_val) * abs(q_u * lu_s)
                            + (nd_u.N - nu_val) * nv_val * abs(q_nb * lv_s)
                        )

        for he in active_hyperedges:
            he_nodes = he["nodes"]
            if not any(
                u_a in comp_set and n_tilde.get(u_a, 0) > 0 for u_a in he_nodes
            ):
                continue
            conv: dict[int, int] = {0: 1}
            valid_he = True
            for a, u_a in enumerate(he_nodes):
                nd_a = quiver.graph.nodes[u_a]["data"]
                nu_a = n_tilde.get(u_a, 0) if u_a in comp_set else 0
                lu_a = l_map.get(u_a, 1) if u_a in comp_set else 0
                leg_ws = _leg_block_weights(
                    nd_a, he["reps"][a], he["charges"][a], nu_a, lu_a
                )
                if not leg_ws:
                    valid_he = False
                    break
                nxt_conv: dict[int, int] = {}
                for w_acc, c_acc in conv.items():
                    for w_l, c_l in leg_ws:
                        nxt_conv[w_acc + w_l] = (
                            nxt_conv.get(w_acc + w_l, 0) + c_acc * c_l
                        )
                conv = nxt_conv
            if not valid_he:
                continue
            sum_abs = sum(abs(w_tot) * cnt for w_tot, cnt in conv.items())
            m_scale = 0.5 if he["matter"] == "half" else 1.0
            total_2x += int(he["multiplicity"]) * m_scale * sum_abs

        return int(round(total_2x))

    for comp, consistent in components:
        if not all(quiver.graph.nodes[u]["data"].algebra == "U" for u in comp):
            continue
        comp_set = set(comp)
        comp_has_flavor = any(
            quiver.graph.nodes[nb]["data"].is_flavor
            and quiver.graph.nodes[nb]["data"].N > 0
            for u in comp
            for nb in quiver.graph.neighbors(u)
            if nb != u
        ) or any(
            any(u_a in comp_set for u_a in he["nodes"])
            and any(u_a not in comp_set for u_a in he["nodes"])
            for he in active_hyperedges
        )

        # 1. Single-entry probe on U(N >= 2) nodes carrying a self-loop
        for u in comp:
            nd_u = quiver.graph.nodes[u]["data"]
            if (
                nd_u.N >= 2
                and quiver.graph.has_edge(u, u)
                and _two_delta_block(comp, comp_set, {u: 1}, {u: 1}) == 1
            ):
                return True

        if not consistent:
            continue

        # 2. Collective GCD-comark and uniform-1 probes on framed components
        if comp_has_flavor:
            g_all = math.gcd(*(quiver.graph.nodes[u]["data"].N for u in comp))
            nt_gcd = {u: quiver.graph.nodes[u]["data"].N // g_all for u in comp}
            if _two_delta_block(comp, comp_set, nt_gcd, signed_int_lacing) == 1:
                return True
            if g_all != max(quiver.graph.nodes[u]["data"].N for u in comp):
                nt_one = dict.fromkeys(comp, 1)
                if (
                    _two_delta_block(comp, comp_set, nt_one, signed_int_lacing)
                    == 1
                ):
                    return True

        # 3. Unframed U(1)-leaf subquiver GCD-comark probe (1408.6835 family)
        if len(comp) >= 2:
            for u_leaf in comp:
                if quiver.graph.nodes[u_leaf]["data"].N != 1:
                    continue
                nb_in_comp: set[int] = {
                    nb
                    for nb in quiver.graph.neighbors(u_leaf)
                    if nb != u_leaf and nb in comp_set
                }
                for he in active_hyperedges:
                    if u_leaf in he["nodes"]:
                        nb_in_comp.update(
                            u_a
                            for u_a in he["nodes"]
                            if u_a != u_leaf and u_a in comp_set
                        )
                if len(nb_in_comp) != 1:
                    continue
                sub_h = [u for u in comp if u != u_leaf]
                g_sub = math.gcd(
                    *(quiver.graph.nodes[u]["data"].N for u in sub_h)
                )
                nt_sub = {
                    u: quiver.graph.nodes[u]["data"].N // g_sub for u in sub_h
                }
                if (
                    _two_delta_block(comp, comp_set, nt_sub, signed_int_lacing)
                    == 1
                ):
                    return True

    return False


def _has_uncharged_abelian_gauge_kernel(
    quiver: Quiver,
    *,
    allow_decoupled_u1: bool = True,
    extra_fixed_nodes: set[int] | None = None,
    extra_constraints: list[dict[int, int]] | None = None,
) -> bool:
    """Return True if a rank-1 abelian gauge subgroup has zero matter charges.

    Checks whether the linear charge matrix acting on rank-1 abelian gauge
    nodes (`U(1)` and `SO(2)` / `O(2)` / `Spin(2)` / `Pin+(2)` / `Pin-(2)`)
    across all active 2-node edges, self-loops, and multi-node hyperedges has
    nullity strictly exceeding the number of decoupled overall `U(1)`
    components supported entirely on those abelian nodes.

    Args:
        quiver (Quiver): Quiver object to inspect.
        allow_decoupled_u1 (bool, optional): Subtract legitimate unframed
            decoupled `U(1)` components supported on the abelian gauge nodes.
            Defaults to `True`.
        extra_fixed_nodes (set[int] | None, optional): Additional abelian gauge
            nodes fixed by explicit `decoupling_node` / `fixed-charge`.
            Defaults to `None`.
        extra_constraints (list[dict[int, int]] | None, optional): Normalized
            linear `lattice_constraints` rows `{node_id: coeff}`. Defaults to
            `None`.

    Returns:
        bool: `True` if a non-trivial uncharged abelian gauge direction
        persists, `False` otherwise.
    """
    abelian_list = [
        i
        for i in sorted(quiver.graph.nodes())
        if not quiver.graph.nodes[i]["data"].is_flavor
        and quiver.graph.nodes[i]["data"].rank == 1
        and quiver.graph.nodes[i]["data"].N > 0
        and quiver.graph.nodes[i]["data"].algebra in ("U", "SO")
    ]
    n_ab = len(abelian_list)
    if n_ab == 0:
        return False
    ab_idx = {u: idx for idx, u in enumerate(abelian_list)}
    ab_set = set(abelian_list)
    rows: list[list[int]] = []

    def _pin_node(u_pin: int, q_val: int = 1) -> None:
        """Append a single-node charge row `q_val * m_{u_pin} = 0`.

        Args:
            u_pin (int): Abelian gauge node index in `abelian_list`.
            q_val (int, optional): Non-zero integer charge coefficient.
                Defaults to `1`.
        """
        if q_val != 0 and u_pin in ab_idx:
            row = [0] * n_ab
            row[ab_idx[u_pin]] = int(q_val)
            rows.append(row)

    for u, v, data in quiver.graph.edges(data=True):
        nd_u = quiver.graph.nodes[u]["data"]
        nd_v = quiver.graph.nodes[v]["data"]
        w = data.get("weight", 1)
        if u == v:
            if u not in ab_set:
                continue
            for mult_s, q_s, rep_s, _ in _unpack_self_loop_channels(
                w, nd_u.algebra
            ):
                if mult_s <= 0 or q_s == 0:
                    continue
                if rep_s in (
                    "fundamental",
                    "antifundamental",
                    "determinant",
                    "symmetric",
                ) or (rep_s is None and abs(q_s) > 1):
                    _pin_node(u, q_s)
        elif nd_u.N > 0 and nd_v.N > 0:
            if u not in ab_set and v not in ab_set:
                continue
            for mult_e, q_u, q_v in _unpack_edge_channels(
                w, u, v, nd_u.is_flavor, nd_v.is_flavor
            ):
                if mult_e <= 0:
                    continue
                if u in ab_set and v in ab_set:
                    if nd_u.algebra == "SO" or nd_v.algebra == "SO":
                        _pin_node(u, q_u)
                        _pin_node(v, q_v)
                    else:
                        row = [0] * n_ab
                        row[ab_idx[u]] += int(q_u)
                        row[ab_idx[v]] -= int(q_v)
                        if any(row):
                            rows.append(row)
                elif u in ab_set:
                    _pin_node(u, q_u)
                else:
                    _pin_node(v, q_v)

    for he in _get_quiver_hyperedges(quiver):
        if int(he.get("multiplicity", 1)) <= 0:
            continue
        he_nodes = he["nodes"]
        if any(quiver.graph.nodes[u_a]["data"].N <= 0 for u_a in he_nodes):
            continue
        he_charges = he["charges"]
        he_reps = he["reps"]
        has_so_leg = False
        u1_row = [0] * n_ab
        for a, u_a in enumerate(he_nodes):
            if u_a not in ab_set:
                continue
            nd_a = quiver.graph.nodes[u_a]["data"]
            q_a = int(he_charges[a])
            rep_a = _SELF_LOOP_REP_ALIASES.get(
                str(he_reps[a] or "fundamental").strip().lower(), "fundamental"
            )
            if q_a == 0 or rep_a in ("adjoint", "antisymmetric"):
                continue
            if nd_a.algebra == "SO":
                has_so_leg = True
                _pin_node(u_a, q_a)
            else:
                s_q = (
                    -q_a
                    if rep_a == "antifundamental"
                    else (2 * q_a if rep_a == "symmetric" else q_a)
                )
                u1_row[ab_idx[u_a]] += s_q
        if not has_so_leg and any(u1_row):
            rows.append(u1_row)

    fixed_set = set(extra_fixed_nodes or ())
    if allow_decoupled_u1 and not fixed_set and not extra_constraints:
        _, dec_comps = _count_decoupled_u1(quiver)
        n_legit = sum(1 for comp in dec_comps if set(comp).issubset(ab_set))
    else:
        for u_f in fixed_set:
            _pin_node(u_f, 1)
        if extra_constraints:
            for w_c in extra_constraints:
                if all(u_c in ab_set for u_c in w_c if w_c[u_c] != 0):
                    row_c = [0] * n_ab
                    for u_c, val_c in w_c.items():
                        if u_c in ab_idx:
                            row_c[ab_idx[u_c]] += int(val_c)
                    if any(row_c):
                        rows.append(row_c)
        n_legit = 0

    if not rows:
        return n_ab > n_legit
    import sympy as sp

    rk = int(sp.Matrix(rows).rank())
    return (n_ab - rk) > n_legit


def _has_collective_zero_monopole(quiver: Quiver) -> bool:
    """Detect gauge-nontrivial `2*Delta <= 0` block monopoles on balanced U(N).

    Identifies unframed non-trivially scaled affine or adjoint-unitary
    components (such as `(2)@` or `k * g^(1)` for `k >= 2`) where all local
    node excesses satisfy `e_i >= 0` (`classify_quiver == 'Good'`), yet a
    proper block monopole `(L_u^{N_u / g}, 0^{N_u - N_u / g})` (`g >= 2`) has
    `2*Delta <= 0` even after decoupling the overall center-of-mass `U(1)`, as
    well as abelian gauge subsectors carrying a non-trivial uncharged `Delta=0`
    monopole kernel.

    Args:
        quiver (Quiver): Quiver object to inspect.

    Returns:
        bool: `True` if a gauge-nontrivial `2*Delta <= 0` block monopole is
        present, `False` otherwise.
    """
    if _has_uncharged_abelian_gauge_kernel(quiver, allow_decoupled_u1=True):
        return True
    _, signed_int_lacing, components = _compute_gauge_lacing_ratios(quiver)
    if not components:
        return False
    active_hyperedges = [
        he
        for he in _get_quiver_hyperedges(quiver)
        if int(he.get("multiplicity", 1)) > 0
        and all(
            quiver.graph.nodes[u_a]["data"].N > 0 for u_a in he.get("nodes", ())
        )
    ]
    for comp, consistent in components:
        if not consistent or not all(
            quiver.graph.nodes[u]["data"].algebra == "U"
            and quiver.graph.nodes[u]["data"].N > 0
            for u in comp
        ):
            continue
        comp_set = set(comp)
        comp_has_ext = any(
            quiver.graph.nodes[nb]["data"].N > 0
            for u in comp
            for nb in quiver.graph.neighbors(u)
            if nb != u and nb not in comp_set
        ) or any(
            any(u_a in comp_set for u_a in he["nodes"])
            and any(u_a not in comp_set for u_a in he["nodes"])
            for he in active_hyperedges
        )
        if comp_has_ext:
            continue
        g_all = math.gcd(*(quiver.graph.nodes[u]["data"].N for u in comp))
        if g_all >= 2 and all(
            (quiver.graph.nodes[u]["data"].excess_number or 0) == 0
            for u in comp
        ):
            return True
    return False


def _classify_non_alternating_os_monopole(quiver: Quiver) -> str:
    """Probe diagonal monopoles on same-algebra non-abelian OS subgraphs.

    Evaluates `2 * Delta(m)` on minimal GNO-admissible non-zero rank-1
    diagonal magnetic fluxes across connected components (and connected
    sub-clusters) of adjacent non-abelian `USp(2r)` (`r >= 1`) or
    `SO(N >= 3)` gauge nodes.

    Args:
        quiver (Quiver): Quiver object whose local node excesses were checked.

    Returns:
        str: `'Bad'` if a GNO-admissible diagonal monopole has `2*Delta <= 0`,
        `'Ugly'` if the minimum hits `2*Delta == 1`, or `'Good'` otherwise.
    """
    usp_nodes: list[int] = []
    so_nodes: list[int] = []
    for u in sorted(quiver.graph.nodes()):
        nd = quiver.graph.nodes[u]["data"]
        if nd.is_flavor or nd.rank < 1 or nd.N <= 0:
            continue
        if nd.algebra == "USp":
            usp_nodes.append(u)
        elif nd.algebra in ("SO", "O") and nd.N >= 3:
            so_nodes.append(u)

    if len(usp_nodes) < 2 and len(so_nodes) < 2:
        return "Good"

    delta_fn: Any = None
    found_ugly = False
    active_he_sets = [
        set(he["nodes"])
        for he in _get_quiver_hyperedges(quiver)
        if int(he.get("multiplicity", 1)) > 0
    ]

    def _connected_subcomps(
        nodes_sub: list[int],
        adj_map: dict[int, dict[int, tuple[int, int]]],
    ) -> list[list[int]]:
        """Extract connected components of size >= 2 within `nodes_sub`.

        Args:
            nodes_sub (list[int]): Candidate node subset.
            adj_map (dict[int, dict[int, tuple[int, int]]]): Adjacency map.

        Returns:
            list[list[int]]: Sorted connected components with `len >= 2`.
        """
        allow = set(nodes_sub)
        vis_s: set[int] = set()
        out_c: list[list[int]] = []
        for r_s in sorted(nodes_sub):
            if r_s in vis_s:
                continue
            c_cur: list[int] = []
            dq_s: deque[int] = deque([r_s])
            vis_s.add(r_s)
            while dq_s:
                u_s = dq_s.popleft()
                c_cur.append(u_s)
                for nb_s in sorted(adj_map[u_s]):
                    if nb_s in allow and nb_s not in vis_s:
                        vis_s.add(nb_s)
                        dq_s.append(nb_s)
            if len(c_cur) >= 2:
                c_cur.sort()
                out_c.append(c_cur)
        return out_c

    def _probe_template_min_cut(
        cluster_nodes: list[int],
        m_template: dict[int, tuple[int, ...]],
        adj_map: dict[int, dict[int, tuple[int, int]]],
        eval_delta: Any,
    ) -> str:
        """Minimize `2*Delta` over subsets of `cluster_nodes` (`|S| >= 2`).

        Uses exact submodular `s-t` minimum cuts over all edges `{u0, v0}` in
        `cluster_nodes` so connected sub-clusters of arbitrary size are found
        in polynomial time without any size cutoff.

        Args:
            cluster_nodes (list[int]): Connected component of `>= 2` OS nodes.
            m_template (dict[int, tuple[int, ...]]): GNO-admissible flux vector
                for each node in `cluster_nodes`.
            adj_map (dict[int, dict[int, tuple[int, int]]]): Adjacency map.
            eval_delta (Any): `delta_contribution` callable.

        Returns:
            str: `'Bad'`, `'Ugly'`, or `'Good'`.
        """
        c_set = set(cluster_nodes)
        local_ugly = False

        two_d_all = 2 * eval_delta(
            quiver,
            {w: m_template[w] for w in cluster_nodes},
            as_exponent=True,
        )
        if two_d_all <= 0:
            return "Bad"
        if two_d_all <= 1:
            local_ugly = True
        if len(cluster_nodes) == 2:
            return "Ugly" if local_ugly else "Good"

        import networkx as nx

        a2: dict[int, int] = {
            w: int(
                round(
                    4 * eval_delta(quiver, {w: m_template[w]}, as_exponent=True)
                )
            )
            for w in cluster_nodes
        }
        b2: dict[tuple[int, int], int] = {}
        for u_e in cluster_nodes:
            for v_e in sorted(adj_map[u_e]):
                if v_e in c_set and u_e < v_e:
                    two_d_uv = 2 * eval_delta(
                        quiver,
                        {u_e: m_template[u_e], v_e: m_template[v_e]},
                        as_exponent=True,
                    )
                    if two_d_uv <= 0:
                        return "Bad"
                    if two_d_uv <= 1:
                        local_ugly = True
                    f2_uv = int(round(2 * two_d_uv))
                    b2[(u_e, v_e)] = max(0, a2[u_e] + a2[v_e] - f2_uv)

        p2: dict[int, int] = {
            w: 2 * a2[w]
            - sum(cap for (u_k, v_k), cap in b2.items() if w in (u_k, v_k))
            for w in cluster_nodes
        }
        inf_cap = (
            1 + sum(abs(v_p) for v_p in p2.values()) + 2 * sum(b2.values())
        )

        checked_sets: set[tuple[int, ...]] = {tuple(cluster_nodes)}
        for u_e, v_e in b2:
            checked_sets.add((u_e, v_e))

        for u0, v0 in b2:
            dg = nx.DiGraph()
            dg.add_node("_src")
            dg.add_node("_snk")
            for w, pw in p2.items():
                if w in (u0, v0):
                    dg.add_edge("_src", w, capacity=inf_cap + max(0, -pw))
                    if pw > 0:
                        dg.add_edge(w, "_snk", capacity=pw)
                elif pw < 0:
                    dg.add_edge("_src", w, capacity=-pw)
                elif pw > 0:
                    dg.add_edge(w, "_snk", capacity=pw)
            for (u_e, v_e), cap_uv in b2.items():
                if cap_uv > 0:
                    dg.add_edge(u_e, v_e, capacity=cap_uv)
                    dg.add_edge(v_e, u_e, capacity=cap_uv)

            _, (reachable, _) = nx.minimum_cut(dg, "_src", "_snk")
            s_cut = sorted(w for w in reachable if isinstance(w, int))
            for s_sub in [s_cut, *_connected_subcomps(s_cut, adj_map)]:
                key_s = tuple(s_sub)
                if len(key_s) < 2 or key_s in checked_sets:
                    continue
                checked_sets.add(key_s)
                two_d_s = 2 * eval_delta(
                    quiver,
                    {w: m_template[w] for w in s_sub},
                    as_exponent=True,
                )
                if two_d_s <= 0:
                    return "Bad"
                if two_d_s <= 1:
                    local_ugly = True

        has_multi_he = any(len(he_s & c_set) >= 2 for he_s in active_he_sets)
        if has_multi_he and 3 < len(cluster_nodes) <= 6:
            import itertools

            for k_sz in range(3, len(cluster_nodes)):
                for comb in itertools.combinations(cluster_nodes, k_sz):
                    key_c = tuple(comb)
                    if key_c in checked_sets:
                        continue
                    if len(_connected_subcomps(list(comb), adj_map)) != 1:
                        continue
                    checked_sets.add(key_c)
                    two_d_c = 2 * eval_delta(
                        quiver,
                        {w: m_template[w] for w in comb},
                        as_exponent=True,
                    )
                    if two_d_c <= 0:
                        return "Bad"
                    if two_d_c <= 1:
                        local_ugly = True

        return "Ugly" if local_ugly else "Good"

    for is_so, pool in ((False, usp_nodes), (True, so_nodes)):
        if len(pool) < 2:
            continue
        pool_set = set(pool)
        adj: dict[int, dict[int, tuple[int, int]]] = {u: {} for u in pool}
        for u in pool:
            for nb in quiver.graph.neighbors(u):
                if nb in pool_set and u < nb:
                    w_raw = quiver.graph.edges[u, nb].get("weight", 1)
                    active_ch = [
                        (m_e, abs(q_u), abs(q_nb))
                        for m_e, q_u, q_nb in _unpack_edge_channels(
                            w_raw, u, nb, False, False
                        )
                        if m_e > 0 and q_u != 0 and q_nb != 0
                    ]
                    if active_ch:
                        _, qu0, qv0 = active_ch[0]
                        adj[u][nb] = (qu0, qv0)
                        adj[nb][u] = (qv0, qu0)

        visited: set[int] = set()
        for root in pool:
            if root in visited or not adj[root]:
                continue
            comp: list[int] = []
            q_bfs: deque[int] = deque([root])
            visited.add(root)
            while q_bfs:
                cur = q_bfs.popleft()
                comp.append(cur)
                for nb in sorted(adj[cur]):
                    if nb not in visited:
                        visited.add(nb)
                        q_bfs.append(nb)
            comp.sort()
            if len(comp) < 2:
                continue

            if delta_fn is None:
                from .hilbert_series.branches.coulomb.utils import (
                    delta_contribution,
                )

                delta_fn = delta_contribution

            tasks: list[tuple[list[int], dict[int, tuple[int, ...]]]] = []
            if not is_so:
                tasks.append(
                    (
                        comp,
                        {
                            w: (1,)
                            + (0,) * (quiver.graph.nodes[w]["data"].rank - 1)
                            for w in comp
                        },
                    )
                )
            else:
                spin_forms = ("Spin", "Pin+", "Pin-")
                has_spin = any(
                    getattr(quiver.graph.nodes[w]["data"], "global_form", None)
                    in spin_forms
                    for w in comp
                )
                if has_spin:
                    tasks.append(
                        (
                            comp,
                            {
                                w: (2,)
                                + (0,)
                                * (quiver.graph.nodes[w]["data"].rank - 1)
                                for w in comp
                            },
                        )
                    )
                    no_spin3 = [
                        w
                        for w in comp
                        if not (
                            quiver.graph.nodes[w]["data"].rank == 1
                            and getattr(
                                quiver.graph.nodes[w]["data"],
                                "global_form",
                                None,
                            )
                            in spin_forms
                        )
                    ]
                    for sub_ns3 in _connected_subcomps(no_spin3, adj):
                        tasks.append(
                            (
                                sub_ns3,
                                {
                                    w: (
                                        (1, 1)
                                        + (0,)
                                        * (
                                            quiver.graph.nodes[w]["data"].rank
                                            - 2
                                        )
                                        if quiver.graph.nodes[w]["data"].rank
                                        >= 2
                                        else (1,)
                                    )
                                    for w in sub_ns3
                                },
                            )
                        )
                non_spin = [
                    w
                    for w in comp
                    if getattr(
                        quiver.graph.nodes[w]["data"], "global_form", None
                    )
                    not in spin_forms
                ]
                for sub_ns in _connected_subcomps(non_spin, adj):
                    tasks.append(
                        (
                            sub_ns,
                            {
                                w: (1,)
                                + (0,)
                                * (quiver.graph.nodes[w]["data"].rank - 1)
                                for w in sub_ns
                            },
                        )
                    )

            comp_set = set(comp)
            has_nsl = any(
                adj[u_s][v_s][0] != adj[u_s][v_s][1]
                for u_s in comp
                for v_s in adj[u_s]
                if v_s in comp_set and u_s < v_s
            )
            if has_nsl:
                ratios: dict[int, Fraction] = {comp[0]: Fraction(1, 1)}
                dq_r: deque[int] = deque([comp[0]])
                while dq_r:
                    u_r = dq_r.popleft()
                    for v_r, (qu_r, qv_r) in adj[u_r].items():
                        if v_r in comp_set and v_r not in ratios:
                            ratios[v_r] = ratios[u_r] * Fraction(qu_r, qv_r)
                            dq_r.append(v_r)
                denom_l = 1
                for f_r in ratios.values():
                    denom_l = math.lcm(denom_l, f_r.denominator)
                int_l = {w: int(ratios[w] * denom_l) for w in comp}
                scale_s = (
                    2
                    if (
                        is_so
                        and any(
                            getattr(
                                quiver.graph.nodes[w]["data"],
                                "global_form",
                                None,
                            )
                            in ("Spin", "Pin+", "Pin-")
                            and int_l[w] % 2 == 1
                            for w in comp
                        )
                    )
                    else 1
                )
                tasks.append(
                    (
                        comp,
                        {
                            w: (scale_s * int_l[w],)
                            + (0,) * (quiver.graph.nodes[w]["data"].rank - 1)
                            for w in comp
                        },
                    )
                )

            for c_nodes, m_tmpl in tasks:
                res_status = _probe_template_min_cut(
                    c_nodes, m_tmpl, adj, delta_fn
                )
                if res_status == "Bad":
                    return "Bad"
                if res_status == "Ugly":
                    found_ugly = True

    return "Ugly" if found_ugly else "Good"


def classify_quiver(quiver: Quiver) -> str:
    """Classify quiver balance from gauge node excesses and minimal monopoles.

    Classes:
        - `'Good'`: All gauge nodes satisfy e_i >= 0 (or e_i >= -0.5 for
          `Spin(2)`, `Pin+(2)`, or `Pin-(2)`), no abelian gauge subgroup is
          uncharged, and no collective unitary or non-alternating
          orthosymplectic diagonal monopole hits 2*Delta <= 1.
        - `'Ugly'`: No gauge node or diagonal monopole is bad, and either at
          least one `U(N)` gauge node has e_i == -1, at least one `SU(N)`,
          `SO(N)`, or `USp(2r)` gauge node has -1 < e_i < 0 (or -1 < e_i < -0.5
          for `Spin(2)`, `Pin+(2)`, or `Pin-(2)`), or a collective unitary or
          non-alternating orthosymplectic diagonal monopole operator has
          2*Delta == 1 (Delta == 1/2 free hypermultiplet).
        - `'Bad'`: At least one `U(N)` gauge node has e_i < -1, at least one
          `SU(N)`, `SO(N)`, or `USp(2r)` gauge node has e_i <= -1, at least
          one exceptional gauge node (`G2`, `F4`, `E6`, `E7`, `E8`) has
          e_i < 0, a non-decoupled abelian gauge subgroup is completely
          uncharged, or a non-alternating orthosymplectic diagonal monopole
          has 2*Delta <= 0.

    Args:
        quiver (Quiver): The quiver object to classify.

    Returns:
        str: Classification label (`'Good'`, `'Bad'`, or `'Ugly'`).
    """
    compute_excess(quiver)
    has_ugly = False
    for _i, node in quiver.graph.nodes(data=True):
        node_data = node["data"]
        exc = node_data.excess_number
        if exc is not None and not node_data.is_flavor:
            if node_data.algebra in _EXCEPTIONAL_EXCESS_SHIFT:
                if exc < 0:
                    return "Bad"
            elif (
                node_data.algebra == "SO"
                and node_data.N == 2
                and getattr(node_data, "global_form", None)
                in ("Spin", "Pin+", "Pin-")
            ):
                if exc <= -1:
                    return "Bad"
                if exc < -0.5:
                    has_ugly = True
            elif node_data.algebra in ("SU", "SO", "USp"):
                if exc <= -1:
                    return "Bad"
                if exc < 0:
                    has_ugly = True
            else:
                if exc < -1:
                    return "Bad"
                if exc == -1:
                    has_ugly = True

    if _has_uncharged_abelian_gauge_kernel(quiver, allow_decoupled_u1=True):
        return "Bad"
    os_mono_status = _classify_non_alternating_os_monopole(quiver)
    if os_mono_status == "Bad":
        return "Bad"
    if os_mono_status == "Ugly":
        has_ugly = True
    if has_ugly or _has_collective_ugly_monopole(quiver):
        return "Ugly"
    return "Good"
