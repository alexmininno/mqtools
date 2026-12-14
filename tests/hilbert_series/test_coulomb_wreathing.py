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

import inspect
from typing import Any

import pytest
import sympy as sp

import mqtools as mq
from mqtools.hilbert_series.branches.coulomb import evaluation as ev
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
    q_a2 = mq.affine_dynkin_quiver("A2")
    with pytest.warns(mq.MqtoolsWarning, match="breaks the symmetry") as rec_z3:
        hs_z3 = q_a2.wreathed_hs("Z3", order=1, decoupling_node=0)
    assert hs_z3.coeff(0) == 1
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
    assert hs_z2_redirect == hs_z2_direct
    assert all("None" not in str(w.message) for w in rec_z2)
    assert "isinstance(g_set, list)" not in inspect.getsource(
        ev._normalize_discrete_gauging
    )


@pytest.mark.slow
def test_wreathed_refined_integer_coefficients_and_characters() -> None:
    """Verify wreathed refined HS preserves integer coefficients and HWGs."""
    q_d4 = mq.affine_dynkin_quiver("D4")
    for sub in q_d4.get_subgroups():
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

    hs_part = q_d4.wreathed_hs(
        "S4", order=2, refined=[0, 1], force_dfs=False, num_cpus=1
    )
    _assert_integer_polynomial_coefficients(hs_part.expr)
    assert hs_part.unrefine() == q_d4.wreathed_hs(
        "S4", order=2, refined=False, num_cpus=1
    )

    q_e6 = mq.affine_dynkin_quiver("E6")
    for sub in q_e6.get_subgroups():
        hs_e6_ref = q_e6.wreathed_hs(group=sub, order=2, refined=True)
        _assert_integer_polynomial_coefficients(hs_e6_ref.expr)
        match = hs_e6_ref.identify_algebra(nodes=q_e6, use_pl=True)
        assert isinstance(match, dict)
        hwg = match.to_hwg()
        _assert_integer_polynomial_coefficients(hwg.expr)

    q_a3 = mq.affine_dynkin_quiver("A3")
    for sub in q_a3.get_subgroups():
        hs_a3_ref = q_a3.wreathed_hs(
            group=sub, order=2, refined=True, warn=False
        )
        hs_a3_unref = q_a3.wreathed_hs(
            group=sub, order=2, refined=False, warn=False
        )
        _assert_integer_polynomial_coefficients(hs_a3_ref.expr)
        assert hs_a3_ref.unrefine() == hs_a3_unref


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
    ref_order = 2 if rank_n <= 5 else 1

    for sg in reps:
        pred_alg = lift.fixed_point_subalgebra(sg, quiver=q)
        pred_dim = _reductive_dim(pred_alg)
        hs_unr = q.wreathed_hs(sg, order=3, double_charge=True)
        _assert_integer_series_coefficients(hs_unr.expr)
        coeffs = hs_unr.to_list(order=3)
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
        assert (
            hs_ref.unrefine().to_list(order=ref_order)
            == hs_unr.to_list(order=ref_order)
        )

        alg_info = hs_ref.identify_algebra()
        ident_str = _canonicalize_alg_string(
            alg_info.algebra if alg_info is not None else None
        )
        pred_str = _canonicalize_alg_string(pred_alg)
        has_semisimple = any(p != "U1" for p in pred_str.split(" + ") if p)
        if not has_semisimple:
            assert ident_str == ""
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
        assert hs_ref.unrefine().to_list(order=2) == hs_unr.to_list(order=2)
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
    for sg in reps_k3:
        hs_u = q_k3.wreathed_hs(sg, order=3, double_charge=True)
        hs_r = q_k3.wreathed_hs(sg, order=2, refined=True, double_charge=True)
        _assert_integer_series_coefficients(hs_u.expr)
        _assert_integer_series_coefficients(hs_r.expr)
        assert hs_r.unrefine().to_list(order=2) == hs_u.to_list(order=2)

    q_k4 = _complete_graph_quiver(4, edge_multiplicity=1)
    reps_k4 = _wreathing_subgroup_reps(q_k4)
    assert len(reps_k4) == 11
    valid_k4_names: list[str] = []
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
        assert hs_r.unrefine().to_list(order=2) == hs_u.to_list(order=2)

    assert len(valid_k4_names) == 7
    assert sorted(anomalous_k4_names) == ["D4", "S4", "Z2 x Z2", "Z4"]

    q_k4_k2 = _complete_graph_quiver(4, edge_multiplicity=2)
    reps_k4_k2 = _wreathing_subgroup_reps(q_k4_k2)
    assert len(reps_k4_k2) == 11
    for sg in reps_k4_k2:
        hs_u = q_k4_k2.wreathed_hs(sg, order=2, double_charge=True)
        _assert_integer_series_coefficients(hs_u.expr)

    q_k5 = _complete_graph_quiver(5, edge_multiplicity=1)
    reps_k5 = _wreathing_subgroup_reps(q_k5)
    assert len(reps_k5) == 19
    for sg in reps_k5:
        hs_u = q_k5.wreathed_hs(sg, order=2, double_charge=True)
        _assert_integer_series_coefficients(hs_u.expr)
        if sg.order in {1, 2, 5, 120}:
            hs_r = q_k5.wreathed_hs(
                sg, order=1, refined=True, double_charge=True
            )
            _assert_integer_series_coefficients(hs_r.expr)
            assert hs_r.unrefine().to_list(order=1) == hs_u.to_list(order=1)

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
    for sg in _wreathing_subgroup_reps(q_k5):
        par_sg = _solve_bdg_wreathing_parities(q_k5, sg, nodes5)
        for pk, cmap in par_sg.items():
            assert cmap == par_s5[pk], f"Functoriality mismatch on {sg}: {pk}"

    hs_z2_ref = q_k5.wreathed_hs(
        generators=[[(3, 4)]], order=2, refined=True, double_charge=True
    )
    z1, z2 = sp.Symbol("z1", positive=True), sp.Symbol("z2", positive=True)
    expr_swapped = sp.expand(
        hs_z2_ref.expr.subs(
            {z1: sp.Symbol("_tmp", positive=True), z2: z1}
        ).subs({sp.Symbol("_tmp", positive=True): z2})
    )
    assert sp.expand(hs_z2_ref.expr - expr_swapped) == 0
    assert hs_z2_ref.unrefine().to_list() == [1, 0, 3, 0, 9]

    s4_fix0 = mq.generate_subgroup([[(1, 2)], [(2, 3)], [(3, 4)]], nodes=nodes5)
    hs_s4 = q_k5.wreathed_hs(s4_fix0, order=4, double_charge=True)
    assert hs_s4.to_list() == [1, 0, 1, 0, 2, 0, 5, 0, 18]


def test_nonabelian_edge_cutting_and_uneven_rank_anomalies() -> None:
    """Verify `D_5^(1) / D_4`, rank-2 complete graphs, and uneven-rank `H^2`."""
    q_d5 = mq.affine_dynkin_quiver("D5")
    hs_d5_d4 = q_d5.wreathed_hs("D4", order=4)
    assert hs_d5_d4.pl().to_list() == [0, 12, 114, -188, -4834]

    q_k3_u2 = mq.Quiver([2, 2, 2], [(0, 1, 2), (1, 2, 2), (0, 2, 2)])
    hs_k3_u2_s3 = q_k3_u2.wreathed_hs("S3", order=2, double_charge=True)
    hs_k3_u2_s3_ref = q_k3_u2.wreathed_hs(
        "S3", order=2, refined=True, double_charge=True
    )
    assert hs_k3_u2_s3_ref.unrefine().to_list() == hs_k3_u2_s3.to_list()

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
