"""Tests for the wreathed Coulomb branch monopole formula and chiral-ring lifts.

Covers wreathed cut-cycle `2 * Delta` grading grids, 2-cycle transposition
signs in doubled gradings and multi-leg hyperedges, symmetry-breaking
`decoupling_node` fallback and redirection, refined character integrity across
`D_4^(1)`, `E_6^(1)`, and `A_3^(1)`, Bourget--Dancer--Grimminger chiral-ring
wreathing lifts across all 41 subgroup conjugacy classes of `A_2^(1)`..`A_7^(1)`
(Appendix A of `Arias-Tamargo:2026rrf`, `arXiv:2609.20917`) and all 8 subgroup
conjugacy classes of `Aut(D_5^(1)) = D_8` (Section 3.7 of `arXiv:2609.20917`),
abelian complete graphs `K_3`, `K_4^(1)`, `K_4^(2)`, and `K_5` including
`H^2(Gamma, Hom(Lambda_top, Z_2))` discrete wreathing anomaly detection, `S_5`
subgroup restriction functoriality, and non-abelian edge cutting with
uneven-rank extension anomalies.
"""

from __future__ import annotations

from typing import Any

import pytest
import sympy as sp

import mqtools as mq
from mqtools.hilbert_series.branches.coulomb.evaluation import (
    _solve_bdg_wreathing_parities,
)


def _complete_graph_quiver(
    n_nodes: int,
    edge_multiplicity: int = 1,
    *,
    rank: int = 1,
    algebra: str = "U",
) -> mq.Quiver:
    """Construct an unframed complete-graph magnetic quiver `K_{n_nodes}`.

    Args:
        n_nodes (int): Number of gauge vertices (`n_nodes >= 0`).
        edge_multiplicity (int): Uniform bifundamental multiplicity between
            distinct vertex pairs.
        rank (int): Cartan rank assigned to each gauge node.
        algebra (str): Gauge algebra label on each vertex.

    Returns:
        mq.Quiver: Complete-graph quiver with automatic `U(1)` decoupling.
    """
    eff_dec: bool = n_nodes > 0
    nodes = [mq.QuiverNode(rank=rank, algebra=algebra) for _ in range(n_nodes)]
    edges = (
        [
            (u, v, edge_multiplicity)
            for u in range(n_nodes)
            for v in range(u + 1, n_nodes)
        ]
        if edge_multiplicity > 0
        else []
    )
    return mq.Quiver(nodes, edges, hs_kwargs={"decoupling_node": eff_dec})


def _wreathing_subgroup_reps(quiver: mq.Quiver) -> list[mq.SymmetryGroup]:
    """Return one `SymmetryGroup` per `Aut(quiver)`-conjugacy class.

    Uses a normalizer-pruned Cayley-table breadth-first search over
    `Aut(quiver)` and selects orbit representatives keeping node `0` in a
    minimal-size orbit so automatic `U(1)` decoupling preserves integer
    topological fugacity powers whenever a fixed gauge vertex exists.

    Args:
        quiver (mq.Quiver): Target quiver whose subgroups are classified.

    Returns:
        list[mq.SymmetryGroup]: Canonical subgroup representatives.
    """
    nodes = sorted(quiver.graph.nodes())
    full_sym = quiver.get_symmetries()
    if len(full_sym) <= 1 or not nodes:
        return [mq.SymmetryGroup([[]], nodes=nodes)]

    n_nodes = len(nodes)
    node_to_idx = {n: i for i, n in enumerate(nodes)}
    idx_to_node = dict(enumerate(nodes))

    def cycles_to_perm(cycles: list[tuple[int, ...]]) -> tuple[int, ...]:
        """Convert disjoint cycle tuples on node IDs to a `0..n-1` image tuple.

        Args:
            cycles (list[tuple[int, ...]]): Disjoint cycle tuples on node IDs.

        Returns:
            tuple[int, ...]: Zero-indexed permutation image tuple.
        """
        perm = list(range(n_nodes))
        for cycle in cycles:
            c_len = len(cycle)
            for i in range(c_len):
                perm[node_to_idx[cycle[i]]] = node_to_idx[
                    cycle[(i + 1) % c_len]
                ]
        return tuple(perm)

    def perm_to_cycles(perm: tuple[int, ...]) -> list[tuple[int, ...]]:
        """Decompose a `0..n-1` permutation tuple into disjoint node cycles.

        Args:
            perm (tuple[int, ...]): Zero-indexed permutation image tuple.

        Returns:
            list[tuple[int, ...]]: Non-trivial disjoint cycle tuples on nodes.
        """
        visited: set[int] = set()
        cycles: list[tuple[int, ...]] = []
        for i in range(n_nodes):
            if i not in visited:
                curr = i
                cyc: list[int] = []
                while curr not in visited:
                    visited.add(curr)
                    cyc.append(idx_to_node[curr])
                    curr = perm[curr]
                if len(cyc) > 1:
                    cycles.append(tuple(cyc))
        return cycles

    g_perms = [cycles_to_perm(g) for g in full_sym]
    id_perm = tuple(range(n_nodes))
    if id_perm not in g_perms:
        g_perms.insert(0, id_perm)
    elif g_perms[0] != id_perm:
        g_perms.remove(id_perm)
        g_perms.insert(0, id_perm)

    order_g = len(g_perms)
    perm_to_id = {p: idx for idx, p in enumerate(g_perms)}
    cycles_by_id = [perm_to_cycles(p) for p in g_perms]
    moved_by_id = [
        frozenset(u for c in cyc for u in c) for cyc in cycles_by_id
    ]

    mul_table: list[list[int]] = []
    inv_ids = [0] * order_g
    for a_id, pa in enumerate(g_perms):
        inv_p = [0] * n_nodes
        for i, img in enumerate(pa):
            inv_p[img] = i
        inv_ids[a_id] = perm_to_id[tuple(inv_p)]
        mul_table.append(
            [
                perm_to_id[tuple(pa[pb[i]] for i in range(n_nodes))]
                for pb in g_perms
            ]
        )

    conj_table: list[list[int]] = []
    for g_id in range(order_g):
        g_row = mul_table[g_id]
        gi_id = inv_ids[g_id]
        conj_table.append(
            [mul_table[g_row[h_id]][gi_id] for h_id in range(order_g)]
        )

    cyclic_gens: dict[frozenset[int], int] = {}
    for g_id in range(1, order_g):
        curr = g_id
        sg = {0}
        g_row = mul_table[g_id]
        while curr != 0:
            sg.add(curr)
            curr = g_row[curr]
        fs = frozenset(sg)
        if fs not in cyclic_gens:
            cyclic_gens[fs] = g_id
    cyclic_items = sorted(
        cyclic_gens.items(), key=lambda kv: (len(kv[0]), kv[1])
    )

    node0 = nodes[0]

    def canonical_in_orbit(
        h_fs: frozenset[int],
    ) -> tuple[
        frozenset[int], set[frozenset[int]], list[list[tuple[int, ...]]]
    ]:
        """Select the canonical subgroup representative in `h_fs`'s orbit.

        Args:
            h_fs (frozenset[int]): Subgroup represented as Cayley element IDs.

        Returns:
            tuple[frozenset[int], set[frozenset[int]], list[Any]]: Canonical
            subgroup ID set, full `G`-conjugacy orbit, and sorted disjoint
            cycle elements of the canonical representative.
        """
        orbit = {frozenset(c_row[x] for x in h_fs) for c_row in conj_table}
        best_fs: frozenset[int] = h_fs
        best_elems: list[list[tuple[int, ...]]] = []
        best_key: tuple[Any, ...] | None = None
        for cand in orbit:
            orb0_size = len({g_perms[x][0] for x in cand})
            moved_union: set[int] = set()
            for x in cand:
                moved_union.update(moved_by_id[x])
            elems = sorted(
                (cycles_by_id[x] for x in cand), key=lambda e: (len(e), e)
            )
            neg_moved = [-u for u in sorted(moved_union)]
            key = (
                orb0_size,
                int(node0 in moved_union),
                len(moved_union),
                neg_moved,
                elems,
            )
            if best_key is None or key < best_key:
                best_key = key
                best_fs = cand
                best_elems = elems
        return best_fs, orbit, best_elems

    id_fs = frozenset([0])
    visited_all: set[frozenset[int]] = {id_fs}
    reps_data: list[list[list[tuple[int, ...]]]] = [[[]]]
    queue: list[tuple[frozenset[int], tuple[int, ...]]] = [(id_fs, ())]

    while queue:
        curr_rep, curr_gens = queue.pop(0)
        norm_rows = [
            c_row
            for c_row in conj_table
            if frozenset(c_row[x] for x in curr_rep) == curr_rep
        ]
        tried_cyc: set[frozenset[int]] = set()
        for cyc_fs, gen_id in cyclic_items:
            if cyc_fs in tried_cyc or cyc_fs.issubset(curr_rep):
                continue
            for n_row in norm_rows:
                tried_cyc.add(frozenset(n_row[x] for x in cyc_fs))
            gens = (*curr_gens, gen_id)
            new_set = set(curr_rep)
            work = [gen_id]
            new_set.add(gen_id)
            while work:
                x = work.pop()
                x_row = mul_table[x]
                for g in gens:
                    y1 = x_row[g]
                    if y1 not in new_set:
                        new_set.add(y1)
                        work.append(y1)
                    y2 = mul_table[g][x]
                    if y2 not in new_set:
                        new_set.add(y2)
                        work.append(y2)
            cand_fs = frozenset(new_set)
            if cand_fs in visited_all:
                continue
            rep_fs, orbit, rep_elems = canonical_in_orbit(cand_fs)
            visited_all.update(orbit)
            reps_data.append(rep_elems)
            rep_gens = gens
            if rep_fs != cand_fs:
                for c_row in conj_table:
                    if frozenset(c_row[x] for x in cand_fs) == rep_fs:
                        rep_gens = tuple(c_row[g] for g in gens)
                        break
            queue.append((rep_fs, rep_gens))

    result = [mq.SymmetryGroup(el, nodes=nodes) for el in reps_data]
    result.sort(key=lambda sg: (len(sg), sg.cycle_strings()))
    return result


def _assert_integer_polynomial_coefficients(expr: sp.Expr) -> None:
    """Assert every additive term in `expr` has an integer coefficient.

    Args:
        expr (sp.Expr): Symbolic series expression to inspect.
    """
    expanded = sp.expand(expr)
    for term in sp.Add.make_args(expanded):
        coeff, _ = term.as_coeff_Mul()
        assert coeff.is_integer, (
            f"Fractional polynomial coefficient {coeff} in term {term} "
            f"of refined series {expanded}"
        )


def _assert_integer_series_coefficients(
    expr: sp.Expr, grading_name: str = "t"
) -> None:
    """Assert every monomial in `expr` has integer coeff and `t`-power.

    Clears rational topological-fugacity exponents (`z_i**(p/q)` from
    orbit-eliminated `U(1)` constraints) via an injective rescale
    `z_i -> z_i**12` before expanding, leaving numerical coefficients and
    `t`-exponents invariant.

    Args:
        expr (sp.Expr): Symbolic series expression in `t` and fugacities.
        grading_name (str): Name of the R-charge grading variable.
    """
    free_syms = list(expr.free_symbols)
    rescale = {
        s: sp.Symbol(s.name, positive=True) ** 12
        for s in free_syms
        if getattr(s, "name", "") != grading_name
    }
    cleared = sp.expand(expr.subs(rescale) if rescale else expr)
    for term in sp.Add.make_args(cleared):
        coeff, rest = term.as_coeff_Mul()
        assert coeff.is_Integer, (
            f"Non-integer numerical coefficient {coeff} in term {term}"
        )
        if rest is sp.S.One:
            continue
        for base, exp in rest.as_powers_dict().items():
            if base is sp.S.One:
                continue
            assert isinstance(base, sp.Symbol), (
                f"Unexpected non-symbol base {base} in term {term}"
            )
            if base.name == grading_name:
                assert exp.is_Integer and int(exp) >= 0, (
                    f"Invalid {grading_name}-exponent {exp} in term {term}"
                )
            else:
                assert exp.is_Rational, (
                    f"Non-rational exponent {exp} on {base} in term {term}"
                )


def _canonicalize_alg_string(alg: str | None) -> str:
    """Normalize semisimple + `U1` algebra strings to canonical order.

    Args:
        alg (str | None): Raw Lie algebra label or `None`.

    Returns:
        str: Canonicalized sum of simple and abelian factors (`""` if trivial).
    """
    if not alg or alg.strip() == "0":
        return ""
    parts = [
        p.strip() for p in alg.split("+") if p.strip() and p.strip() != "0"
    ]
    canon_parts: list[str] = []
    for p in parts:
        if p in {"U1", "u(1)", "U(1)"}:
            canon_parts.append("U1")
        else:
            c = mq.canonicalize_algebra(p)
            if c == "C2":
                c = "B2"
            elif c in {"B1", "C1"}:
                c = "A1"
            elif c == "D2":
                c = "A1 + A1"
            elif c == "D3":
                c = "A3"
            for sub in c.split("+"):
                canon_parts.append(sub.strip())
    return " + ".join(sorted(canon_parts))


def _reductive_dim(alg: str | None) -> int:
    """Compute adjoint dimension of a reductive Lie algebra string.

    Args:
        alg (str | None): Semisimple + `U1` direct-sum string or `None`.

    Returns:
        int: Total Lie algebra dimension (`0` if empty/`"0"`/`None`).
    """
    if not alg or alg.strip() == "0":
        return 0
    total = 0
    for part in alg.split("+"):
        p = part.strip()
        if not p or p == "0":
            continue
        if p in {"U1", "u(1)", "U(1)"}:
            total += 1
        else:
            total += int(mq.dim_of(p))
    return total


def test_wreathed_cut_cycle_as_list_grid() -> None:
    """Verify wreathed cut-cycle `as_list=True` uses the `2 * Delta` grid."""
    q_d4 = mq.affine_dynkin_quiver("D4")
    hs_list = q_d4.wreathed_hs("S2", branch="coulomb", order=3, as_list=True)
    hs_sr = q_d4.wreathed_hs("S2", branch="coulomb", order=3, as_list=False)
    assert hs_list == [1, 0, 21, 0, 195, 0, 1155]
    assert hs_sr.to_list() == [1, 21, 195, 1155]


def test_wreathed_2cycle_sign_in_doubled_grading_and_hyperedges() -> None:
    """Verify wreathed 2-cycle transposition signs in doubled and hyperedges."""
    t = sp.Symbol("t", positive=True)
    q_joint = mq.Quiver(
        ["U(1)", "U(1)", "[U(1)]", "SO(2)", "[USp(4)]"],
        [(0, 1, 1), (0, 2, 1), (1, 2, 1), (3, 4, 1)],
    )
    q_u1_part = mq.Quiver(
        ["U(1)", "U(1)", "[U(1)]"], [(0, 1, 1), (0, 2, 1), (1, 2, 1)]
    )
    q_so2_part = mq.Quiver(["SO(2)", "[USp(4)]"], [(0, 1, 1)])

    hs_joint = q_joint.wreathed_hs(generators=[[(0, 1)]], order=2)
    hs_prod = sp.expand(
        q_u1_part.wreathed_hs(generators=[[(0, 1)]], order=2).expr
        * q_so2_part.coulomb_hs(order=2).expr
    )
    trunc_prod = sp.Add(
        *(
            term
            for term in sp.Add.make_args(hs_prod)
            if term.as_powers_dict().get(t, 0) <= 2
        )
    )
    assert hs_joint.expr == 1 + 6 * t + 29 * t**2
    assert sp.expand(hs_joint.expr - trunc_prod) == 0

    q_he = mq.Quiver(
        ["U(1)", "U(1)", "[U(2)]", "[U(2)]", "[U(1)]"],
        [(0, 2, 1), (1, 3, 1)],
        hyperedges=[[0, 1, 4]],
    )
    q_ed = mq.Quiver(
        ["U(1)", "U(1)", "[U(2)]", "[U(2)]"],
        [(0, 2, 1), (1, 3, 1), (0, 1, (1, 1, -1))],
    )
    hs_he = q_he.wreathed_hs(generators=[[(0, 1), (2, 3)]], order=3)
    hs_ed = q_ed.wreathed_hs(generators=[[(0, 1), (2, 3)]], order=3)
    assert hs_he.expr == hs_ed.expr
    assert (
        hs_he.expr
        == 1
        + t
        + 2 * t ** sp.Rational(3, 2)
        + 3 * t**2
        + 4 * t ** sp.Rational(5, 2)
        + 6 * t**3
    )


def test_wreathed_symmetry_breaking_decoupling_warning_and_redirect() -> None:
    """Verify wreathed decoupling warnings avoid `None` and select fixed U."""
    t = sp.Symbol("t", positive=True)
    q_a2 = mq.affine_dynkin_quiver("A2")
    with pytest.warns(mq.MqtoolsWarning, match="breaks the symmetry") as rec_z3:
        hs_z3 = q_a2.wreathed_hs("Z3", order=1, decoupling_node=0)
    assert hs_z3.expr == 1 + 2 * t
    assert all("pivotal node None" not in str(w.message) for w in rec_z3)
    assert all("None" not in str(w.message) for w in rec_z3)

    with pytest.warns(
        mq.MqtoolsWarning, match="symmetry-invariant node 2"
    ) as rec_z2:
        hs_z2_redirect = q_a2.wreathed_hs(
            generators=[[(0, 1)]], order=1, decoupling_node=0
        )
    hs_z2_direct = q_a2.wreathed_hs(
        generators=[[(0, 1)]], order=1, decoupling_node=2
    )
    assert hs_z2_redirect.expr == hs_z2_direct.expr == 1 + 3 * t
    assert all("None" not in str(w.message) for w in rec_z2)

    # Behavioral check: tuple discrete_gauging specs and tuple node sequences
    # match list specifications on public coulomb_hs evaluation.
    hs_dg_list = q_a2.coulomb_hs(
        order=2,
        discrete_gauging=[
            {"action": "charge_conjugation", "nodes": [0, 1, 2]}
        ],
    )
    hs_dg_tuple = q_a2.coulomb_hs(
        order=2,
        discrete_gauging=(
            {"action": "charge_conjugation", "nodes": (0, 1, 2)},
        ),
    )
    assert hs_dg_tuple.expr == hs_dg_list.expr == 1 + 3 * t + 15 * t**2


@pytest.mark.slow
def test_wreathed_refined_integer_coefficients_and_characters() -> None:
    """Verify wreathed refined HS preserves integer coefficients and HWGs."""
    q_d4 = mq.affine_dynkin_quiver("D4")
    d4_subs = q_d4.get_subgroups()
    assert len(d4_subs) == 30
    d4_by_name: dict[str, list[int]] = {}
    for sub in d4_subs:
        hs_ref_dp = q_d4.wreathed_hs(
            group=sub, order=2, refined=True, force_dfs=False, num_cpus=1
        )
        hs_ref_p4 = q_d4.wreathed_hs(
            group=sub, order=2, refined=True, force_dfs=False, num_cpus=4
        )
        hs_unref_dp = q_d4.wreathed_hs(
            group=sub, order=2, refined=False, force_dfs=False, num_cpus=1
        )
        hs_unref_dfs = q_d4.wreathed_hs(
            group=sub, order=2, refined=False, force_dfs=True, num_cpus=1
        )
        _assert_integer_polynomial_coefficients(hs_ref_dp.expr)
        assert sp.expand(hs_ref_dp.expr - hs_ref_p4.expr) == 0
        assert hs_ref_dp.unrefine() == hs_unref_dp == hs_unref_dfs
        d4_by_name[sub.name] = hs_unref_dp.to_list()
    assert d4_by_name["1"] == [1, 28, 300]
    assert d4_by_name["S4"] == [1, 8, 48]

    hs_part = q_d4.wreathed_hs(
        "S4", order=2, refined=[0, 1], force_dfs=False, num_cpus=1
    )
    _assert_integer_polynomial_coefficients(hs_part.expr)
    assert hs_part.unrefine().to_list() == [1, 8, 48]

    q_e6 = mq.affine_dynkin_quiver("E6")
    e6_subs = q_e6.get_subgroups()
    assert len(e6_subs) == 6
    expected_e6 = {
        "1": ("E6", [1, 78, 2430]),
        "Z2": ("F4", [1, 52, 1377]),
        "Z3": ("D4 + U1 + U1", [1, 30, 828]),
        "S3": ("D4", [1, 28, 576]),
    }
    for sub in e6_subs:
        hs_e6_ref = q_e6.wreathed_hs(group=sub, order=2, refined=True)
        _assert_integer_polynomial_coefficients(hs_e6_ref.expr)
        match = hs_e6_ref.identify_algebra(nodes=q_e6, use_pl=True)
        assert (
            match["algebra"],
            hs_e6_ref.unrefine().to_list(),
        ) == expected_e6[sub.name]
        hwg = match.to_hwg()
        _assert_integer_polynomial_coefficients(hwg.expr)

    q_a3 = mq.affine_dynkin_quiver("A3")
    a3_subs = q_a3.get_subgroups()
    assert len(a3_subs) == 10
    a3_by_name: dict[str, list[int]] = {}
    for sub in a3_subs:
        hs_a3_ref = q_a3.wreathed_hs(
            group=sub, order=2, refined=True, warn=False
        )
        hs_a3_unref = q_a3.wreathed_hs(
            group=sub, order=2, refined=False, warn=False
        )
        _assert_integer_polynomial_coefficients(hs_a3_ref.expr)
        assert hs_a3_ref.unrefine() == hs_a3_unref
        a3_by_name[sub.name] = hs_a3_unref.to_list()
    assert a3_by_name["1"] == [1, 15, 84]
    assert a3_by_name["D4"] == [1, 2, 16]


def test_affine_a2_s3_and_a4_d5_closed_forms_arxiv_2609_20917() -> None:
    """Verify closed-form `A_2^(1) wr S_3` and `A_4^(1) wr D_5` (App. A)."""
    t = sp.Symbol("t", positive=True)

    q_a2 = mq.affine_dynkin_quiver("A2")
    hs_a2_s3 = q_a2.wreathed_hs("S3", order=5, double_charge=True)
    pl_a2_s3 = hs_a2_s3.pl()
    assert (
        hs_a2_s3.expr
        == 1 + 6 * t**4 + 9 * t**6 + 23 * t**8 + 33 * t**10
    )
    assert pl_a2_s3.expr == 6 * t**4 + 9 * t**6 + 2 * t**8 - 21 * t**10

    q_a4 = mq.affine_dynkin_quiver("A4")
    hs_a4_d5 = q_a4.wreathed_hs("D5", order=5, double_charge=True)
    pl_a4_d5 = hs_a4_d5.pl()
    assert (
        hs_a4_d5.expr
        == 1 + 25 * t**4 + 90 * t**6 + 385 * t**8 + 1070 * t**10
    )
    assert (
        pl_a4_d5.expr
        == 25 * t**4 + 90 * t**6 + 60 * t**8 - 1180 * t**10
    )


@pytest.mark.parametrize("rank_n", [2, 3, 4, 5, 6, 7])
def test_affine_a2_to_a7_all_subgroups_match_canonical_lift(
    rank_n: int,
) -> None:
    """Verify all 41 subgroup classes of `A_2^(1)`..`A_7^(1)` vs Appendix A.

    Args:
        rank_n (int): Finite `A_{rank_n}` rank (`2 <= rank_n <= 7`).
    """
    q = mq.affine_dynkin_quiver(f"A{rank_n}")
    lift = mq.canonical_automorphism_lift(f"A{rank_n}")
    reps = _wreathing_subgroup_reps(q)
    expected_class_counts = {2: 4, 3: 8, 4: 4, 5: 10, 6: 4, 7: 11}
    assert len(reps) == expected_class_counts[rank_n]
    ref_order = 2 if rank_n <= 5 else 1

    for sg in reps:
        pred_alg = lift.fixed_point_subalgebra(sg, quiver=q)
        pred_dim = _reductive_dim(pred_alg)
        hs_unr = q.wreathed_hs(sg, order=3, double_charge=True)
        _assert_integer_series_coefficients(hs_unr.expr)
        coeffs = hs_unr.to_list()
        assert coeffs[0] == 1
        assert all(isinstance(c, int) and c >= 0 for c in coeffs)
        assert int(hs_unr.coeff(2)) == pred_dim, (
            f"A{rank_n}^(1) wr {sg.name}: spin-1 dim {hs_unr.coeff(2)} != "
            f"predicted {pred_dim} ({pred_alg})"
        )

        hs_ref = q.wreathed_hs(
            sg, order=ref_order, refined=True, double_charge=True
        )
        _assert_integer_series_coefficients(hs_ref.expr)
        assert hs_ref.unrefine().to_list(
            order=2 * ref_order
        ) == hs_unr.to_list(order=2 * ref_order)

        alg_info = hs_ref.identify_algebra()
        ident_str = _canonicalize_alg_string(
            alg_info.algebra if alg_info is not None else None
        )
        pred_str = _canonicalize_alg_string(pred_alg)
        has_semisimple = any(p != "U1" for p in pred_str.split(" + ") if p)
        if not has_semisimple:
            assert ident_str == (pred_str if pred_dim in (1, 2) else "")
        elif ident_str != pred_str:
            assert len(hs_ref.fugacities) == 1
            z_diag = hs_ref.fugacities[0]
            m_rot = (rank_n + 1) // 2
            assert pred_str == _canonicalize_alg_string(
                " + ".join(["A1"] * m_rot + ["U1"] * (m_rot - 1))
            )
            assert sp.expand(hs_ref.coeff(2)) == sp.expand(
                m_rot * (z_diag + 1 + 1 / z_diag) + (m_rot - 1)
            )


def test_rank1_d5_all_d8_subgroups_arxiv_2609_20917() -> None:
    """Verify `D_5^(1)` across all 8 `D_8` classes (arXiv:2609.20917 §3.7)."""
    q_d5 = mq.affine_dynkin_quiver("D5")
    lift_d5 = mq.canonical_automorphism_lift("D5")
    reps = _wreathing_subgroup_reps(q_d5)
    assert len(reps) == 8

    spin1_dims_by_order: dict[int, list[int]] = {}
    for sg in reps:
        pred_alg = lift_d5.fixed_point_subalgebra(sg, quiver=q_d5)
        hs_unr = q_d5.wreathed_hs(sg, order=3, double_charge=True)
        hs_ref = q_d5.wreathed_hs(sg, order=2, refined=True, double_charge=True)
        _assert_integer_series_coefficients(hs_unr.expr)
        _assert_integer_series_coefficients(hs_ref.expr)
        assert hs_ref.unrefine().to_list(order=4) == hs_unr.to_list(order=4)
        assert int(hs_unr.coeff(2)) == _reductive_dim(pred_alg)
        spin1_dims_by_order.setdefault(sg.order, []).append(
            int(hs_unr.coeff(2))
        )

    assert spin1_dims_by_order[1] == [45]
    assert sorted(spin1_dims_by_order[2]) == [20, 29, 36]
    assert sorted(spin1_dims_by_order[4]) == [12, 13, 28]
    assert spin1_dims_by_order[8] == [12]


def test_complete_graphs_k3_k4_k5_and_discrete_wreathing_anomaly() -> None:
    """Verify `K_3`, `K_4^(1)`, `K_4^(2)`, and `K_5` wreathings & anomalies."""
    t = sp.Symbol("t", positive=True)

    q_k3 = _complete_graph_quiver(3, edge_multiplicity=1)
    reps_k3 = _wreathing_subgroup_reps(q_k3)
    assert len(reps_k3) == 4
    k3_lists: list[list[int]] = []
    for sg in reps_k3:
        hs_u = q_k3.wreathed_hs(sg, order=3, double_charge=True)
        hs_r = q_k3.wreathed_hs(sg, order=2, refined=True, double_charge=True)
        _assert_integer_series_coefficients(hs_u.expr)
        _assert_integer_series_coefficients(hs_r.expr)
        assert hs_r.unrefine().to_list() == hs_u.to_list(order=4)
        k3_lists.append(hs_u.to_list())
    assert k3_lists == [
        [1, 0, 8, 0, 27, 0, 64],
        [1, 0, 3, 0, 15, 0, 30],
        [1, 0, 2, 0, 9, 0, 22],
        [1, 0, 0, 0, 6, 0, 9],
    ]

    q_k4 = _complete_graph_quiver(4, edge_multiplicity=1)
    reps_k4 = _wreathing_subgroup_reps(q_k4)
    assert len(reps_k4) == 11
    valid_k4_names: list[str] = []
    valid_k4_lists: list[list[int]] = []
    anomalous_k4_names: list[str] = []
    for sg in reps_k4:
        try:
            hs_u = q_k4.wreathed_hs(sg, order=3, double_charge=True)
        except ValueError as exc:
            assert "Discrete wreathing anomaly:" in str(exc)
            anomalous_k4_names.append(sg.name)
            continue
        valid_k4_names.append(sg.name)
        hs_r = q_k4.wreathed_hs(sg, order=2, refined=True, double_charge=True)
        _assert_integer_series_coefficients(hs_u.expr)
        _assert_integer_series_coefficients(hs_r.expr)
        assert hs_r.unrefine().to_list() == hs_u.to_list(order=4)
        valid_k4_lists.append(hs_u.to_list())

    assert len(valid_k4_names) == 7
    assert sorted(anomalous_k4_names) == ["D4", "S4", "Z2 x Z2", "Z4"]
    assert valid_k4_lists == [
        [1, 0, 3, 8, 12, 24, 48],
        [1, 0, 1, 4, 6, 12, 24],
        [1, 0, 2, 4, 6, 12, 25],
        [1, 0, 1, 4, 4, 8, 18],
        [1, 0, 0, 2, 3, 6, 12],
        [1, 0, 1, 2, 2, 4, 10],
        [1, 0, 0, 2, 1, 2, 6],
    ]

    q_k4_k2 = _complete_graph_quiver(4, edge_multiplicity=2)
    reps_k4_k2 = _wreathing_subgroup_reps(q_k4_k2)
    assert len(reps_k4_k2) == 11
    k4_k2_lists: list[list[int]] = []
    for sg in reps_k4_k2:
        hs_u = q_k4_k2.wreathed_hs(sg, order=3, double_charge=True)
        _assert_integer_series_coefficients(hs_u.expr)
        k4_k2_lists.append(hs_u.to_list())
    assert k4_k2_lists == [
        [1, 0, 3, 0, 6, 0, 18],
        [1, 0, 1, 0, 4, 0, 8],
        [1, 0, 2, 0, 4, 0, 12],
        [1, 0, 1, 0, 2, 0, 8],
        [1, 0, 0, 0, 2, 0, 4],
        [1, 0, 1, 0, 3, 0, 7],
        [1, 0, 0, 0, 3, 0, 3],
        [1, 0, 1, 0, 2, 0, 7],
        [1, 0, 0, 0, 2, 0, 3],
        [1, 0, 0, 0, 1, 0, 3],
        [1, 0, 0, 0, 1, 0, 3],
    ]
    assert (
        q_k4_k2.wreathed_hs(
            reps_k4_k2[-1], order=4, double_charge=True
        ).expr
        == 1 + t**4 + 3 * t**6 + 5 * t**8
    )

    q_k5 = _complete_graph_quiver(5, edge_multiplicity=1)
    reps_k5 = _wreathing_subgroup_reps(q_k5)
    assert len(reps_k5) == 19
    k5_lists: list[list[int]] = []
    k5_ref_lists: list[list[int]] = []
    for sg in reps_k5:
        hs_u = q_k5.wreathed_hs(sg, order=2, double_charge=True)
        _assert_integer_series_coefficients(hs_u.expr)
        k5_lists.append(hs_u.to_list())
        if sg.order in {1, 2, 5, 120}:
            hs_r = q_k5.wreathed_hs(
                sg, order=2, refined=True, double_charge=True
            )
            _assert_integer_series_coefficients(hs_r.expr)
            if sg.order in {1, 2}:
                assert len(hs_r.fugacities) > 0
            assert hs_r.unrefine().to_list() == hs_u.to_list()
            k5_ref_lists.append(hs_r.unrefine().to_list())

    assert k5_lists == [
        [1, 0, 4, 0, 20],
        [1, 0, 2, 0, 12],
        [1, 0, 3, 0, 9],
        [1, 0, 2, 0, 10],
        [1, 0, 1, 0, 5],
        [1, 0, 2, 0, 5],
        [1, 0, 1, 0, 8],
        [1, 0, 0, 0, 4],
        [1, 0, 1, 0, 5],
        [1, 0, 1, 0, 7],
        [1, 0, 2, 0, 4],
        [1, 0, 1, 0, 3],
        [1, 0, 0, 0, 4],
        [1, 0, 1, 0, 3],
        [1, 0, 1, 0, 6],
        [1, 0, 0, 0, 1],
        [1, 0, 1, 0, 2],
        [1, 0, 0, 0, 3],
        [1, 0, 0, 0, 1],
    ]
    assert k5_ref_lists == [
        [1, 0, 4, 0, 20],
        [1, 0, 2, 0, 12],
        [1, 0, 3, 0, 9],
        [1, 0, 0, 0, 4],
        [1, 0, 0, 0, 1],
    ]

    hs_k5_s5 = q_k5.wreathed_hs(reps_k5[-1], order=4, double_charge=True)
    assert hs_k5_s5.expr == 1 + t**4 + t**6 + 7 * t**8


def test_symmetry_breaking_decoupling_fallback_on_a2_s3() -> None:
    """Verify `decoupling_node=0` fallback under full `S_3` wreathing."""
    t = sp.Symbol("t", positive=True)
    q_a2 = mq.affine_dynkin_quiver("A2")
    with pytest.warns(mq.MqtoolsWarning, match="breaks the symmetry"):
        hs_fallback = q_a2.wreathed_hs(
            "S3", order=3, double_charge=True, decoupling_node=0
        )
    assert hs_fallback.expr == 1 + 6 * t**4 + 9 * t**6


def test_k5_subgroup_functoriality_and_centralizer_symmetry() -> None:
    """Verify `S_5` subgroup restriction functoriality and fixed symmetry."""
    q_k5 = _complete_graph_quiver(5, edge_multiplicity=1)
    nodes5 = list(range(5))
    par_s5 = _solve_bdg_wreathing_parities(q_k5, q_k5.symmetries, nodes5)
    assert len(par_s5) == 120
    k5_reps = _wreathing_subgroup_reps(q_k5)
    assert len(k5_reps) == 19
    checked_parities = 0
    for sg in k5_reps:
        par_sg = _solve_bdg_wreathing_parities(q_k5, sg, nodes5)
        for pk, cmap in par_sg.items():
            assert cmap == par_s5[pk], f"Functoriality mismatch on {sg}: {pk}"
            checked_parities += 1
    assert checked_parities > 0

    # At order=3, double_charge=True (t^6, arXiv:2306.17682), z1 and z2 survive
    # BDG transposition signs via multiplication by odd Cartan phi_3 - phi_4.
    hs_z2_ref = q_k5.wreathed_hs(
        generators=[[(3, 4)]], order=3, refined=True, double_charge=True
    )
    z1, z2 = sp.Symbol("z1", positive=True), sp.Symbol("z2", positive=True)
    assert {z1, z2}.issubset(hs_z2_ref.expr.free_symbols)
    expr_swapped = sp.expand(
        hs_z2_ref.expr.subs(
            {z1: sp.Symbol("_tmp", positive=True), z2: z1}
        ).subs({sp.Symbol("_tmp", positive=True): z2})
    )
    assert sp.expand(hs_z2_ref.expr - expr_swapped) == 0
    assert hs_z2_ref.unrefine().to_list() == [1, 0, 3, 0, 9, 0, 39]

    s4_fix0 = mq.generate_subgroup([[(1, 2)], [(2, 3)], [(3, 4)]], nodes=nodes5)
    hs_s4 = q_k5.wreathed_hs(s4_fix0, order=4, double_charge=True)
    assert hs_s4.to_list() == [1, 0, 1, 0, 2, 0, 5, 0, 18]


def test_nonabelian_edge_cutting_and_uneven_rank_anomalies() -> None:
    """Verify `D_5^(1) / D_4`, rank-2 complete graphs, and uneven-rank `H^2`."""
    q_d5 = mq.affine_dynkin_quiver("D5")
    hs_d5_d4 = q_d5.wreathed_hs("D4", order=4)
    assert hs_d5_d4.pl().to_list() == [0, 12, 114, -188, -4834]

    # Evaluate up to order=3, double_charge=True (t^6) so Delta=3 monopoles
    # and S_3 non-abelian edge-cutting signs contribute (arXiv:2306.17682).
    q_k3_u2 = mq.Quiver([2, 2, 2], [(0, 1, 2), (1, 2, 2), (0, 2, 2)])
    hs_k3_u2_s3 = q_k3_u2.wreathed_hs("S3", order=3, double_charge=True)
    hs_k3_u2_s3_ref = q_k3_u2.wreathed_hs(
        "S3", order=3, refined=True, double_charge=True
    )
    assert hs_k3_u2_s3.to_list() == [1, 0, 0, 0, 2, 0, 5]
    assert hs_k3_u2_s3_ref.unrefine().to_list() == [1, 0, 0, 0, 2, 0, 5]

    q_k4_u2 = mq.Quiver(
        [2, 2, 2, 2], [(i, j, 1) for i in range(4) for j in range(i + 1, 4)]
    )
    assert q_k4_u2.wreathed_hs("Z4", order=2, double_charge=True).to_list() == [
        1,
        0,
        0,
        0,
        5,
    ]

    q_uneven = mq.Quiver(
        [1, 1, 2, 2], [(i, j, 1) for i in range(4) for j in range(i + 1, 4)]
    )
    with pytest.raises(ValueError, match="Discrete wreathing anomaly"):
        q_uneven.wreathed_hs(generators=[[(0, 1)]], order=2)


def test_wreathed_cyclic_quotient_a3_e6_and_psu3_trinion_polya() -> None:
    """Verify `Z_2` and `S_3` wreathing on `Z_3` cosets (`arXiv:2203.16550`).

    Swapping the two `U(1) - U(2)` legs of `(A_3, E_6)` transposes the `3 x 3`
    bifundamental hypermultiplet matrix `X_{ij} -> X_{ji}` on `H^9`, splitting
    `C^18` into `12` even (`Sym^2(C^3)`) and `6` odd (`Lambda^2(C^3)`)
    half-hypermultiplets. Also checks `Z_2` and `S_3` leg permutations on the
    3-leg `PSU(3)` vs `SU(3)` trinion (`arXiv:2007.00012` Table 1).
    """
    t = sp.Symbol("t", positive=True)
    tau = sp.Symbol("tau", positive=True)

    edges_a3e6 = [(0, 1), (1, 2), (2, 3), (3, 4), (2, 5)]
    q_a3e6_su3 = mq.Quiver(
        ["U(1)", "U(2)", "SU(3)", "U(2)", "U(1)", "U(1)"], edges_a3e6
    )
    q_a3e6_psu3 = mq.Quiver(
        ["U(1)", "U(2)", "PSU(3)", "U(2)", "U(1)", "U(1)"], edges_a3e6
    )
    gen_swap_legs = [[(0, 4), (1, 3)]]

    polya_h9_z2 = (
        sp.series(
            sp.Rational(1, 2)
            * (
                1 / (1 - tau) ** 18
                + 1 / ((1 - tau) ** 12 * (1 + tau) ** 6)
            ),
            tau,
            0,
            7,
        )
        .removeO()
        .subs(tau, t ** sp.Rational(1, 2))
    )
    exp_psu3_z2 = (
        1
        + 12 * t ** sp.Rational(1, 2)
        + 99 * t
        + 616 * t ** sp.Rational(3, 2)
        + 3129 * t**2
        + 13524 * t ** sp.Rational(5, 2)
        + 51331 * t**3
    )
    assert sp.expand(polya_h9_z2 - exp_psu3_z2) == 0

    hs_w_psu3 = q_a3e6_psu3.wreathed_hs(generators=gen_swap_legs, order=3)
    hs_w_cq3 = q_a3e6_su3.wreathed_hs(
        generators=gen_swap_legs, order=3, cyclic_quotient=3
    )
    hs_free_z2 = mq.free_hypers_hilbert_series(
        9,
        order=3,
        quotient={"orders": [2], "charges": [(0,)] * 6 + [(1,)] * 3},
    )
    assert sp.expand(hs_w_psu3.expr - exp_psu3_z2) == 0
    assert sp.expand(hs_w_cq3.expr - exp_psu3_z2) == 0
    assert sp.expand(hs_free_z2.expr - exp_psu3_z2) == 0

    hs_w_su3 = q_a3e6_su3.wreathed_hs(generators=gen_swap_legs, order=3)
    hs_free_z3_z2 = mq.free_hypers_hilbert_series(
        9,
        order=3,
        quotient={
            "orders": [3, 2],
            "charges": [(1, 0)] * 6 + [(1, 1)] * 3,
        },
    )
    exp_su3_z2 = (
        1
        + 45 * t
        + 184 * t ** sp.Rational(3, 2)
        + 1053 * t**2
        + 4572 * t ** sp.Rational(5, 2)
        + 16915 * t**3
    )
    assert sp.expand(hs_w_su3.expr - exp_su3_z2) == 0
    assert sp.expand(hs_free_z3_z2.expr - exp_su3_z2) == 0

    # Symmetric 3-leg PSU(3) and SU(3) trinion under Z_2 and S_3
    edges_trin = [(0, 1), (1, 6), (2, 3), (3, 6), (4, 5), (5, 6)]
    q_trin_su3 = mq.Quiver(
        ["U(1)", "U(2)", "U(1)", "U(2)", "U(1)", "U(2)", "SU(3)"], edges_trin
    )
    q_trin_psu3 = mq.Quiver(
        ["U(1)", "U(2)", "U(1)", "U(2)", "U(1)", "U(2)", "PSU(3)"], edges_trin
    )
    gen_trin_z2 = [[(0, 2), (1, 3)]]
    gen_trin_s3 = [[(0, 2), (1, 3)], [(2, 4), (3, 5)]]

    exp_trin_psu3_z2 = 1 + 52 * t + 1377 * t**2
    exp_trin_psu3_s3 = 1 + 28 * t + 576 * t**2
    assert (
        sp.expand(
            q_trin_su3.wreathed_hs(
                generators=gen_trin_z2, order=2, cyclic_quotient=3
            ).expr
            - exp_trin_psu3_z2
        )
        == 0
    )
    assert (
        sp.expand(
            q_trin_psu3.wreathed_hs(generators=gen_trin_z2, order=2).expr
            - exp_trin_psu3_z2
        )
        == 0
    )
    assert (
        sp.expand(
            q_trin_su3.wreathed_hs(
                generators=gen_trin_s3, order=2, cyclic_quotient=3
            ).expr
            - exp_trin_psu3_s3
        )
        == 0
    )
    assert (
        sp.expand(
            q_trin_psu3.wreathed_hs(generators=gen_trin_s3, order=2).expr
            - exp_trin_psu3_s3
        )
        == 0
    )
    assert (
        sp.expand(
            q_trin_su3.wreathed_hs(generators=gen_trin_z2, order=2).expr
            - (1 + 16 * t + 459 * t**2)
        )
        == 0
    )
    assert (
        sp.expand(
            q_trin_su3.wreathed_hs(generators=gen_trin_s3, order=2).expr
            - (1 + 8 * t + 192 * t**2)
        )
        == 0
    )


def test_wreathed_mixed_coset_residue_vanishing_and_free_twisted_hypers() -> (
    None
):
    """Verify mixed-residue cycle vanishing and wreathed `free_twisted_hypers`.

    In the trifundamental quiver `U(1)_0 - SU(2)_1`, `U(1)_2 - SU(2)_3`,
    `SU(2)_4` coupled via `[1, 3, 4]`, `cyclic_quotient=2` produces 4 `Z_2^2`
    cosets. Under `g = (0, 2)(1, 3)`, the two asymmetric cosets with
    `(r_1, r_3) = (1, 0)` and `(0, 1)` mix shifted and unshifted residues in
    the same permutation cycle, so their `g`-twisted sectors vanish cleanly.
    """
    t = sp.Symbol("t", positive=True)
    tau = sp.Symbol("tau", positive=True)

    q_tri = mq.Quiver(
        ["U(1)", "SU(2)", "U(1)", "SU(2)", "SU(2)"],
        [(0, 1), (2, 3)],
    ).add_hyperedge([1, 3, 4], matter="full")
    gen_z2 = [[(0, 2), (1, 3)]]

    hs_base_unw = q_tri.coulomb_hs(order=1.5).expr
    assert sp.expand(hs_base_unw - (1 + 12 * t)) == 0

    coset_10_unw = sp.expand(
        q_tri.coulomb_hs(order=1.5, cyclic_quotient=[1, 4]).expr - hs_base_unw
    )
    coset_01_unw = sp.expand(
        q_tri.coulomb_hs(order=1.5, cyclic_quotient=[3, 4]).expr - hs_base_unw
    )
    exp_mixed_single = 2 * t ** sp.Rational(1, 2) + 30 * t ** sp.Rational(3, 2)
    assert sp.expand(coset_10_unw - exp_mixed_single) == 0
    assert sp.expand(coset_01_unw - exp_mixed_single) == 0

    hs_w_sym = q_tri.wreathed_hs(
        generators=gen_z2, order=1.5, cyclic_quotient=[1, 3]
    ).expr
    hs_w_all = q_tri.wreathed_hs(
        generators=gen_z2, order=1.5, cyclic_quotient=2
    ).expr
    assert sp.expand(hs_w_sym - (1 + 12 * t)) == 0
    assert (
        sp.expand(
            hs_w_all
            - (
                1
                + 2 * t ** sp.Rational(1, 2)
                + 12 * t
                + 30 * t ** sp.Rational(3, 2)
            )
        )
        == 0
    )
    mixed_twisted_contrib = sp.expand(
        2 * (hs_w_all - hs_w_sym) - (coset_10_unw + coset_01_unw)
    )
    assert mixed_twisted_contrib == 0

    # Wreathed free_twisted_hypers + free_twisted_hypers_quotient convolution
    q_a2 = mq.affine_dynkin_quiver("A2")
    q_a2_fth = mq.Quiver(
        [1, 1, 1],
        [(0, 1), (1, 2), (2, 0)],
        free_twisted_hypers=2,
        free_twisted_hypers_quotient=3,
    )
    hs_w_a2 = q_a2.wreathed_hs("S3", order=2)
    hs_w_a2_fth = q_a2_fth.wreathed_hs("S3", order=2)
    hs_free_2_q3 = mq.free_hypers_hilbert_series(2, order=2, quotient=3)
    exp_w_conv = (
        sp.series(
            (hs_w_a2.expr * hs_free_2_q3.expr).subs(t, tau**2), tau, 0, 5
        )
        .removeO()
        .subs(tau, t ** sp.Rational(1, 2))
    )
    assert (
        sp.expand(
            hs_w_a2_fth.expr
            - (1 + 4 * t + 8 * t ** sp.Rational(3, 2) + 15 * t**2)
        )
        == 0
    )
    assert sp.expand(hs_w_a2_fth.expr - exp_w_conv) == 0
    assert mq.hilbert_series_coulomb_branch_wreathed(
        q_a2_fth, group="S3", order=4, double_charge=True, as_list=True
    ) == [1, 0, 4, 8, 15, 20, 63, 84, 170]


def test_wreathed_unitary_full_and_partial_hl_tail_collapse() -> None:
    """Verify wreathed unitary full/partial HL tail collapse and algebra IDs.

    Tests full Hall--Littlewood tail replacement (`arXiv:1403.0585` Section 3;
    `arXiv:2007.04667` Appendix A) under `Z_2`, `Z_3`, and `S_3` diagram
    wreathings of `E_6^(1)` and `D_4^(1)` (`arXiv:2005.05273` Table 1),
    partial Hall--Littlewood tail replacement under `Z_2` wreathing of an
    asymmetric `U(4)` star with two permuted `T_[1^4][SU(4)]` legs and one
    fixed `U(2) - [2]` non-HL leg, and `wreathed_hs(..., branch="both",
    method="hall_littlewood")` on `D_4^(1)` where both branches are
    non-trivial at `order=2`.
    """
    t = sp.Symbol("t", positive=True)

    # 1a. Full HL replacement on wreathed E_6^(1) and D_4^(1)
    q_e6 = mq.Quiver.affine("E6")
    exp_e6_algs = {"Z2": "F4", "Z3": "D4 + U1 + U1", "S3": "D4"}
    for grp, exp_alg in exp_e6_algs.items():
        hs_hl = q_e6.wreathed_hs(
            grp, order=2, refined=True, method="hall_littlewood"
        )
        hs_mo = q_e6.wreathed_hs(
            grp, order=2, refined=True, method="monopole"
        )
        assert hs_hl == hs_mo
        assert hs_hl.identify_algebra().algebra == exp_alg

    q_d4 = mq.Quiver.affine("D4")
    exp_d4_algs = {"Z2": "B3", "Z3": "G2", "S3": "G2"}
    for grp, exp_alg in exp_d4_algs.items():
        hs_hl = q_d4.wreathed_hs(
            grp, order=2, refined=True, method="hall_littlewood"
        )
        hs_mo = q_d4.wreathed_hs(
            grp, order=2, refined=True, method="monopole"
        )
        assert hs_hl == hs_mo
        assert hs_hl.identify_algebra().algebra == exp_alg

    # 1b. Partial HL tail replacement under Z_2 wreathing
    q_asym = mq.Quiver(
        [
            "U(4)",
            "U(3)",
            "U(2)",
            "U(1)",
            "U(3)",
            "U(2)",
            "U(1)",
            "U(2)",
            "[2]",
        ],
        [
            (0, 1),
            (1, 2),
            (2, 3),
            (0, 4),
            (4, 5),
            (5, 6),
            (0, 7),
            (7, 8),
        ],
    )
    hs_wr_a = q_asym.wreathed_hs(
        "Z2", order=2, refined=True, method="auto"
    )
    hs_wr_m = q_asym.wreathed_hs(
        "Z2", order=2, refined=True, method="monopole"
    )
    hs_wr_h = q_asym.wreathed_hs(
        "Z2", order=2, refined=True, method="hall_littlewood"
    )
    assert hs_wr_a == hs_wr_m
    assert hs_wr_a == hs_wr_h
    exp_asym_wr = 1 + 37 * t + 1142 * t**2
    assert sp.expand(hs_wr_a.unrefine().expr - exp_asym_wr) == 0
    assert hs_wr_a.identify_algebra().algebra == "C4 + U1"
    assert hs_wr_m.identify_algebra().algebra == "C4 + U1"
    assert hs_wr_h.identify_algebra().algebra == "C4 + U1"

    # 1c. branch="both" with method="hall_littlewood" on D_4^(1)
    hs_cb, hs_hb = q_d4.wreathed_hs(
        "Z2", order=2, branch="both", method="hall_littlewood"
    )
    assert sp.expand(hs_cb.expr - (1 + 21 * t + 195 * t**2)) == 0
    assert (
        sp.expand(hs_hb.expr.subs(hs_hb.grading_var, t) - (1 + t**2)) == 0
    )


def test_wreathed_orthosymplectic_hl_refinement_arxiv_2504_03830() -> None:
    """Verify wreathed orthosymplectic continuous HL refinement on 2504.03830.

    Benchmarks partial Hall--Littlewood tail collapse under `Z_2` wreathing on
    Theory 1 (`A_3^{so(6)}([3, 1^3], [3, 1^3])`, Section 5 Eq. (5.21)) and
    Theory 4 (`A_2^{so(8)}([3^2, 1^2], [3^2, 1^2])`, Section 6 Eqs.
    (6.1)--(6.2) and Table 4 row 4) of `arXiv:2504.03830`, confirming `B2`
    (`usp(4)`) enhancement on Theory 1 and resolving the open 11-dimensional
    `Z_2`-wreathed global symmetry of Theory 4 directly via
    `identify_algebra()` to `su(2) + su(3)` (`A1 + A2`) over `usp(4) + u(1)`
    (`B2 + U1`).
    """
    t = sp.Symbol("t", positive=True)
    w = sp.Symbol("w", positive=True)

    # 2a. Theory 1 (arXiv:2504.03830 Sec. 5 Eq. (5.21)): Z_2 -> usp(4) (B2)
    q_th1 = mq.Quiver(
        ["SO(2)", "USp(2)", "SO(6)", "USp(2)", "SO(2)", "USp(8)"],
        [
            (0, 1),
            (1, 2),
            (2, 3),
            (3, 4),
            (2, 5),
            (5, 5, (1, 1, "antisymmetric")),
        ],
    )
    # PE[(4 + 6*w)*t + (19 + 18*w)*t^2] expanded to t^2 with w^2 = 1:
    # coeff(t^2) = (19 + 18*w) + (4 + 6)/2 + (4 + 6*w)^2/2 = 50 + 42*w
    exp_th1_wr_w = 1 + (4 + 6 * w) * t + (50 + 42 * w) * t**2
    hs_w1_mono = q_th1.wreathed_hs(
        "Z2", order=2, refined="w", method="monopole"
    )
    hs_w1_auto = q_th1.wreathed_hs("Z2", order=2, refined="w", method="auto")
    assert sp.expand(hs_w1_mono.expr - exp_th1_wr_w) == 0
    assert sp.expand(hs_w1_auto.expr - exp_th1_wr_w) == 0

    hs_w1_ref = q_th1.wreathed_hs("Z2", order=2, refined=True)
    cont_w1 = [s for s in hs_w1_ref.fugacities if s != w]
    assert w in hs_w1_ref.fugacities
    assert len(cont_w1) == 1
    assert cont_w1[0].name.startswith("x")
    assert (
        sp.expand(hs_w1_ref.expr.subs({cont_w1[0]: 1}) - exp_th1_wr_w) == 0
    )

    q_th1_unitary = mq.Quiver(
        ["U(2)", "U(4)", "U(2)", "U(4)"],
        [(0, 1), (1, 2), (1, 3), (3, 3)],
    )
    exp_th1_wr_unr = 1 + 10 * t + 92 * t**2
    assert sp.expand(hs_w1_ref.unrefine().expr - exp_th1_wr_unr) == 0
    assert (
        sp.expand(
            q_th1_unitary.wreathed_hs("Z2", order=2).expr - exp_th1_wr_unr
        )
        == 0
    )
    assert hs_w1_ref.identify_algebra().algebra == "B2"

    # 2b. Theory 4 (arXiv:2504.03830 Sec. 6 Eqs. (6.1)-(6.2), Table 4 row 4)
    q_th4 = mq.Quiver(
        ["SO(2)", "USp(4)", "SO(8)", "USp(4)", "SO(2)", "USp(6)"],
        [
            (0, 1),
            (1, 2),
            (2, 3),
            (3, 4),
            (2, 5),
            (5, 5, (1, 1, "antisymmetric")),
        ],
    )
    # Unwreathed Eq. (6.1): PE[(8 + 8*w)*t + (32 + 32*w)*t^2] -> (104 + 96*w)t^2
    exp_th4_unw_w = 1 + (8 + 8 * w) * t + (104 + 96 * w) * t**2
    hs_th4_w = q_th4.coulomb_hs(order=2, refined="w")
    assert sp.expand(hs_th4_w.expr - exp_th4_unw_w) == 0

    hs_th4_ref = q_th4.coulomb_hs(order=2, refined=True)
    cont_th4 = [s for s in hs_th4_ref.fugacities if s != w]
    assert w in hs_th4_ref.fugacities
    assert len(cont_th4) == 4
    assert (
        sp.expand(
            hs_th4_ref.expr.subs(dict.fromkeys(cont_th4, 1)) - exp_th4_unw_w
        )
        == 0
    )
    m_th4_direct = hs_th4_ref.identify_algebra()
    assert m_th4_direct is not None
    assert m_th4_direct.algebra == "A2 + A2"
    assert m_th4_direct.manifest_algebra == "A1 + A1 + U1 + U1"

    # Z_2-wreathed Eq. (6.2): PE[(5 + 6*w)*t + (29 + 26*w)*t^2]
    hs_th4_wr_mo1 = q_th4.wreathed_hs(
        "Z2", order=1, refined="w", method="monopole"
    )
    assert sp.expand(hs_th4_wr_mo1.expr - (1 + (5 + 6 * w) * t)) == 0
    exp_th4_wr_w = 1 + (5 + 6 * w) * t + (65 + 56 * w) * t**2
    hs_th4_wr_w = q_th4.wreathed_hs("Z2", order=2, refined="w")
    assert sp.expand(hs_th4_wr_w.expr - exp_th4_wr_w) == 0
    w_only_cands = {
        m.algebra for m in hs_th4_wr_w.identify_algebra(return_all=True)
    }
    assert {"A1 + A2", "B2 + U1"} <= w_only_cands

    hs_th4_wr_ref = q_th4.wreathed_hs("Z2", order=2, refined=True)
    cont_th4_wr = [s for s in hs_th4_wr_ref.fugacities if s != w]
    assert w in hs_th4_wr_ref.fugacities
    assert len(cont_th4_wr) == 2
    assert (
        sp.expand(
            hs_th4_wr_ref.expr.subs(dict.fromkeys(cont_th4_wr, 1))
            - exp_th4_wr_w
        )
        == 0
    )
    x_1, x_2 = cont_th4_wr
    exp_th4_wr_t1 = (1 + 2 * w) + (
        2
        + x_1**2 * x_2**2
        + 1 / (x_1**2 * x_2**2)
        + w * (x_1**2 + x_2**2 + x_1 ** (-2) + x_2 ** (-2))
    )
    assert sp.expand(hs_th4_wr_ref[1] - exp_th4_wr_t1) == 0
    res_th4_wr_direct = hs_th4_wr_ref.identify_algebra(return_all=True)
    assert [m.algebra for m in res_th4_wr_direct] == ["A1 + A2"]
