"""Tests for QuiverUnion inclusion-exclusion and generalized quiver quotients.

Covers four literature benchmark suites:
1. First-class multi-cone `QuiverUnion` moduli spaces and algebraic
   inclusion-exclusion Hilbert series (`arXiv:1909.00667`, `arXiv:2308.05853`),
   including `D4^(1) /// SU(2)`, Hasse-meet intersection inference, plotting,
   TikZ export, and `.json` / `.mqdb` persistence round-trips.
2. Multi-junction unitary and classical quotients (`arXiv:2308.05853`,
   `arXiv:2603.08774`), including `E8^(1) /// SU(4)`, `D5^(1) /// SU(2)`,
   partial broken-union rejection, surviving adjoint-loop nodes, `U(1)` and
   `U(n)` flavor-rebalanced quotients, and `USp(2n)+1/2F` half-flavor
   symplectic quotients.
3. Framed classical orthosymplectic quotients (`arXiv:2503.19954`), including
   `O^{SO(8)}_{(2^4)} /// SO(3)` and `O^{SO(12)}_{(2^6)} /// SO(4)`, testing
   `D_n - D_m -> B_{n-m}` and `B_n - B_m -> D_{n-m}` rank-parity flips and
   orthosymplectic flavor rebalancing.
4. Product-group quotients via symplectization (`arXiv:2610.38052`), including
   `U(n)xU(n')` on `T[SU(5)]` and `SU(2)xSU(2)` on `E7^(1)`, testing
   `U(2n') -> USp(2n')` symplectization and Coulomb-branch dimension drops.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pytest
import sympy as sp
from matplotlib.figure import Figure

import mqtools as mq


def _poly_t(
    coeffs: dict[int | sp.Rational, int],
    t_sym: sp.Symbol | None = None,
) -> sp.Expr:
    """Build a polynomial in grading symbol `t` from `{power: coeff}` pairs.

    Args:
        coeffs (dict[int | sp.Rational, int]): Mapping from `t`-exponents to
            integer coefficients.
        t_sym (sp.Symbol | None, optional): Explicit grading symbol to match
            series assumptions. Defaults to `mq.symbols("t")`.

    Returns:
        sp.Expr: Symbolic polynomial expression in `t`.
    """
    t = mq.symbols("t") if t_sym is None else t_sym
    expr: sp.Expr = sp.Integer(0)
    for power, val in coeffs.items():
        expr += sp.Integer(val) * (t**power)
    return sp.expand(expr)


class TestQuiverUnionAndInclusionExclusion:
    """Test `QuiverUnion` construction, Hasse meets, HS, plotting, and I/O."""

    def test_quiver_union_properties_and_shared_spine_inclusion_exclusion(
        self,
    ) -> None:
        """Verify direct `QuiverUnion` construction, properties, and HS."""
        cone = mq.Quiver("(1)=(1)=(1)")
        a1_slice = mq.elementary_slice_quiver("A1")

        shared_spine_intersections = {
            frozenset({0, 1}): a1_slice,
            frozenset({0, 2}): a1_slice,
            frozenset({1, 2}): a1_slice,
            frozenset({0, 1, 2}): a1_slice,
        }
        union = mq.QuiverUnion(
            [cone, cone.copy(), "(1)=(1)=(1)"],
            intersections=shared_spine_intersections,
            branch="coulomb",
            label="shared_A1_spine",
        )

        assert union.n_cones == 3
        assert len(union.cones) == 3
        assert union.dim_cb == 2
        assert union.coulomb_dim == 2
        assert union.dim_hb == 2
        assert union.higgs_dim == 2
        assert union.ncc == 3
        assert union.status == "Good"
        assert union.balance == "Good"
        assert union.classify_quiver() == "Good"
        assert "shared_A1_spine" in union.summary()

        packed = union.to_packed_quiver()
        assert isinstance(packed, mq.Quiver)
        assert packed.ncc == 3
        assert len(union.connected_components()) == 3

        cloned = union.copy()
        assert cloned.is_isomorphic(union)
        assert cloned.get_wl_hash() == union.get_wl_hash()

        # When all three A1 x A1 cones meet along the same A1 spine,
        # inclusion-exclusion evaluates analytically to:
        # 3 * ((1 + t)/(1 - t)^2)^2 - 2 * ((1 + t)/(1 - t)^2)
        # = 1 + 12*t + 47*t^2 + 118*t^3 + O(t^4).
        expected_shared = _poly_t({0: 1, 1: 12, 2: 47, 3: 118})
        assert sp.expand(union.coulomb_hs(order=3).expr) == expected_shared
        assert sp.expand(union.hilbert_series(order=3).expr) == expected_shared

    def test_d4_affine_su2_quotient_three_cone_union(self) -> None:
        """Verify `D4^(1) /// SU(2)` 3-cone union (`arXiv:1909.00667`)."""
        d4 = mq.affine_dynkin_quiver("D4")
        union = d4.quotient("SU(2)")
        assert isinstance(union, mq.QuiverUnion)

        union_top = mq.quotient_subtract(d4, target="SU(2)")
        union_hk = mq.hk_quotient(d4, "SU(2)")
        union_alias = d4.quotient_subtract("SU(2)")
        assert isinstance(union_top, mq.QuiverUnion)
        assert isinstance(union_hk, mq.QuiverUnion)
        assert union.is_isomorphic(union_top)
        assert union.is_isomorphic(union_hk)
        assert union.is_isomorphic(union_alias)

        assert union.n_cones == 3
        assert len(union.cones) == 3
        assert union.dim_cb == d4.dim_cb - 3 == 2
        assert union.dim_hb == 2
        assert union.ncc == 3
        assert union.status == "Good"

        inters = union.intersections(compute=True)
        for pair in (
            frozenset({0, 1}),
            frozenset({0, 2}),
            frozenset({1, 2}),
        ):
            assert pair in inters
            assert inters[pair].dim_cb == 1
            assert inters[pair].identify_slice() == "A1"
        triple = frozenset({0, 1, 2})
        assert triple in inters
        assert inters[triple].dim_cb == 0

        hs_cb = union.coulomb_hs(order=3)
        expected = _poly_t({0: 1, 1: 9, 2: 42, 3: 111})
        assert sp.expand(hs_cb.expr) == expected
        assert (
            sp.expand(union.hilbert_series(branch="coulomb", order=3).expr)
            == expected
        )

        # Pairwise A1 axes in (C^2 / Z_2)^3 intersect only at the origin {0}:
        # HS = sum_{i} HS(C_i) - sum_{i<j} HS(C_{ij}) + HS(C_{012}).
        cone_sum = sum(
            (c.coulomb_hs(order=3).expr for c in union.cones),
            sp.Integer(0),
        )
        pair_sum = sum(
            (
                inters[frozenset(p)].coulomb_hs(order=3).expr
                for p in ((0, 1), (0, 2), (1, 2))
            ),
            sp.Integer(0),
        )
        triple_hs = inters[triple].coulomb_hs(order=3).expr
        assert (
            sp.expand(cone_sum - pair_sum + triple_hs)
            == sp.expand(hs_cb.expr)
        )

        packed = d4.quotient("SU(2)", return_union=False)
        assert isinstance(packed, mq.Quiver)
        assert packed.ncc == 3
        assert packed.is_isomorphic(union.to_packed_quiver())

        packed_top = mq.quotient_subtract(
            d4, target="SU(2)", return_union=False
        )
        assert isinstance(packed_top, mq.Quiver)
        assert packed_top.is_isomorphic(packed)

        cone_list = d4.quotient("SU(2)", return_all=True)
        assert isinstance(cone_list, list)
        assert len(cone_list) == 3
        assert all(
            isinstance(c, mq.Quiver) and c.dim_cb == 2 for c in cone_list
        )

        cone_list_top = mq.quotient_subtract(
            d4, target="SU(2)", return_all=True
        )
        assert isinstance(cone_list_top, list)
        assert len(cone_list_top) == 3

    def test_quiver_union_higgs_branch_inclusion_exclusion(self) -> None:
        """Verify Higgs-branch `QuiverUnion` `.higgs_hs()` and HS dispatch."""
        cone_a2 = mq.Quiver("[3]-(1)")
        inter_a1 = mq.Quiver("[2]-(1)")

        u_higgs = mq.QuiverUnion(
            [cone_a2, cone_a2.copy()],
            intersections={(0, 1): inter_a1},
            branch="higgs",
            label="two_A2_on_A1",
        )
        assert u_higgs.dim_hb == 2

        hs_hb = u_higgs.higgs_hs(order=2)
        expected_hb = sp.expand(
            2 * cone_a2.higgs_hs(order=2).expr
            - inter_a1.higgs_hs(order=2).expr
        )
        assert sp.expand(hs_hb.expr) == _poly_t(
            {0: 1, 1: 13, 2: 49}, t_sym=hs_hb.grading_var
        )
        assert sp.expand(hs_hb.expr) == expected_hb
        assert (
            sp.expand(u_higgs.hilbert_series(order=2).expr)
            == sp.expand(hs_hb.expr)
        )
        assert (
            sp.expand(u_higgs.hilbert_series(branch="higgs", order=2).expr)
            == sp.expand(hs_hb.expr)
        )

    def test_quiver_union_plotting_tikz_and_io_round_trip(
        self, tmp_path: Path
    ) -> None:
        """Verify `QuiverUnion` Matplotlib plots, TikZ, and `.json`/`.mqdb` I/O.

        Args:
            tmp_path (Path): Pytest temporary directory fixture.
        """
        union = mq.affine_dynkin_quiver("D4").quotient("SU(2)")
        assert isinstance(union, mq.QuiverUnion)

        fig_method: Figure | None = None
        fig_top: Figure | None = None
        try:
            fig_method = union.plot(show=False, return_fig=True)
            assert isinstance(fig_method, Figure)
            assert len(fig_method.axes) == 3
            fig_top = mq.plot_quiver(union, show=False, return_fig=True)
            assert isinstance(fig_top, Figure)
            assert len(fig_top.axes) == 3
        finally:
            if fig_method is not None:
                plt.close(fig_method)
            if fig_top is not None:
                plt.close(fig_top)
            plt.close("all")

        tikz_method = union.to_tikz()
        tikz_top = mq.to_tikz(union)
        assert tikz_method.count("\\begin{tikzpicture}") == 3
        assert tikz_method.count("\\cup") == 2
        assert tikz_method == tikz_top

        json_path = tmp_path / "d4_su2_union.json"
        mqdb_path = tmp_path / "d4_su2_union.mqdb"
        mq.save(union, json_path)
        mq.save(union, mqdb_path)

        loaded_json = mq.load(json_path)
        loaded_mqdb = mq.load(mqdb_path)
        assert isinstance(loaded_json, mq.QuiverUnion)
        assert isinstance(loaded_mqdb, mq.QuiverUnion)
        assert loaded_json.is_isomorphic(union)
        assert loaded_mqdb.is_isomorphic(union)

        expected_ord2 = _poly_t({0: 1, 1: 9, 2: 42})
        assert (
            sp.expand(loaded_json.coulomb_hs(order=2).expr) == expected_ord2
        )
        assert (
            sp.expand(loaded_mqdb.coulomb_hs(order=2).expr) == expected_ord2
        )


class TestMultiJunctionUnitaryAndClassicalQuotients:
    """Test multi-junction, loop-tail, `U(n)`, and `USp(2n)+1/2F` quotients."""

    def test_e8_affine_su4_non_isomorphic_two_cone_union(self) -> None:
        """Verify `E8^(1) /// SU(4)` yields 2 non-isomorphic cones of dim 14."""
        e8 = mq.affine_dynkin_quiver("E8")
        union = e8.quotient("SU(4)")
        assert isinstance(union, mq.QuiverUnion)
        assert union.n_cones == 2
        assert union.dim_cb == e8.dim_cb - 15 == 14
        assert [c.dim_cb for c in union.cones] == [14, 14]
        assert not union.cones[0].is_isomorphic(union.cones[1])

        hs_ord1 = union.coulomb_hs(order=1)
        assert sp.expand(hs_ord1.expr) == _poly_t({0: 1, 1: 45})

    def test_d5_affine_su2_and_broken_multi_junction_rejection(self) -> None:
        """Verify `D5^(1) /// SU(2)` HS and partial broken-union rejection."""
        d5 = mq.affine_dynkin_quiver("D5")
        union = d5.quotient("SU(2)")
        assert isinstance(union, mq.QuiverUnion)
        assert union.n_cones == 2
        assert union.dim_cb == d5.dim_cb - 3 == 4
        assert sp.expand(union.coulomb_hs(order=2).expr) == _poly_t(
            {0: 1, 1: 18, 2: 154}
        )

        # Build a 2-junction quiver traversing two consecutive U(2) junctions
        # under template T4 = (1)-(2)-(2)-(1): every continuation branch from
        # both junctions has sufficient length, yielding a 3-cone union when
        # allow_multi_junction=True, whereas shortening the sibling branch on
        # the first junction to a single (1) leaf (i.e. D5^(1)) rejects the
        # entire union rather than returning a partial 2-cone subset.
        t_plateau = mq.Quiver("(1)-(2)-(2)-(1)")
        q_two_junc = mq.Quiver("(1)-(2)-(2)-(1)")
        leaf_j2 = q_two_junc.add_node(1)
        q_two_junc.add_edge(2, leaf_j2)
        mid_j1 = q_two_junc.add_node(2)
        leaf_j1 = q_two_junc.add_node(1)
        flav_j1 = q_two_junc.add_node("[1]")
        q_two_junc.add_edge(1, mid_j1)
        q_two_junc.add_edge(mid_j1, leaf_j1)
        q_two_junc.add_edge(mid_j1, flav_j1)
        assert q_two_junc.status == "Good"

        eng_mj = mq.UnitaryQuotientSubtraction(
            q_two_junc, allow_multi_junction=True
        )
        matches_from_leaf0 = [
            m
            for m in eng_mj.find_subtractions([("T4", t_plateau)])
            if m.subquivers[0].node_indices[0] == 0
        ]
        assert len(matches_from_leaf0) == 1
        assert len(matches_from_leaf0[0].subquivers) == 3

        eng_single = mq.UnitaryQuotientSubtraction(
            q_two_junc, allow_multi_junction=False
        )
        assert [
            m
            for m in eng_single.find_subtractions([("T4", t_plateau)])
            if m.subquivers[0].node_indices[0] == 0
        ] == []

        eng_broken = mq.UnitaryQuotientSubtraction(
            d5, allow_multi_junction=True
        )
        assert eng_broken.find_subtractions([("T4", t_plateau)]) == []

    def test_surviving_adjoint_loop_node_yields_adhm_quiver(self) -> None:
        """Verify `(1)-(2)-(3)@ /// SU(2)` yields ADHM `(2)@ = (1)`."""
        q_loop = mq.Quiver("(1)-(2)-(3)@")
        assert q_loop.dim_cb == 5

        adhm = q_loop.quotient("SU(2)")
        assert isinstance(adhm, mq.Quiver)
        assert adhm.dim_cb == 2
        assert adhm.status == "Good"
        assert sp.expand(adhm.coulomb_hs(order=2).expr) == _poly_t(
            {0: 1, 1: 3, 2: 11}
        )

        # If the adjoint-loop node would be fully depleted to rank 0, the
        # Adjoint Hypers Rule forbids the quotient subtraction.
        q_depleted_loop = mq.Quiver("(1)-(2)-(1)@-[2]")
        assert q_depleted_loop.available_quotients("SU(2)") == []

    def test_u1_and_un_flavor_rebalanced_quotients(self) -> None:
        """Verify `U(1)` and `U(n)` templates, flavor rebalancing, and dims."""
        t_u1 = mq.QuotientQuivers.get_u_1()
        t_u2 = mq.QuotientQuivers.get_u_n(2)
        assert t_u1.is_isomorphic(mq.quotient_quiver("U(1)"))
        assert t_u2.is_isomorphic(mq.quotient_quiver("U(2)"))
        assert [nd.rank for nd in t_u1.nodes] == [1]
        assert [nd.rank for nd in t_u2.nodes] == [1, 2, 1]

        tsu4 = mq.t_su(4)
        assert tsu4.dim_cb == 6

        q_u1 = tsu4.quotient("U(1)")
        assert isinstance(q_u1, mq.Quiver)
        assert q_u1.dim_cb == tsu4.dim_cb - 1 == 5
        assert q_u1.status == "Good"
        assert any(
            nd.is_flavor and nd.is_rebalancing and nd.label == "[U(1)]"
            for nd in q_u1.nodes
        )

        q_u2 = tsu4.quotient("U(2)")
        q_u2_top = mq.quotient_subtract(tsu4, target="U(2)")
        assert isinstance(q_u2, mq.Quiver)
        assert q_u2.is_isomorphic(q_u2_top)
        assert q_u2.dim_cb == tsu4.dim_cb - 4 == 2
        assert q_u2.status == "Good"
        assert q_u2.is_isomorphic(mq.Quiver("(2)-[4]"))

        e6 = mq.affine_dynkin_quiver("E6")
        e6_u1 = e6.quotient("U(1)")
        assert isinstance(e6_u1, mq.Quiver)
        assert e6_u1.dim_cb == e6.dim_cb - 1 == 10
        assert any(nd.is_flavor for nd in e6_u1.nodes)

    def test_half_flavor_symplectic_quotients_e6_and_e7(self) -> None:
        """Verify `USp(2n)+1/2F` quotients on `E6^(1)` and `E7^(1)`."""
        t_usp2_hf = mq.QuotientQuivers.get_usp_2n_half_flavor(1)
        t_usp4_hf = mq.QuotientQuivers.get_usp_2n_half_flavor(2)
        assert t_usp2_hf.is_isomorphic(mq.quotient_quiver("USp(2)+1/2F"))
        assert [nd.rank for nd in t_usp2_hf.nodes] == [1, 2]
        assert [nd.rank for nd in t_usp4_hf.nodes] == [1, 2, 3, 4]

        e6 = mq.affine_dynkin_quiver("E6")
        q_e6 = e6.quotient("USp(2)+1/2F")
        assert isinstance(q_e6, mq.Quiver)
        assert q_e6.dim_cb == 9
        assert sp.expand(q_e6.coulomb_hs(order=2).expr) == _poly_t(
            {0: 1, 1: 35, sp.Rational(3, 2): 20, 2: 594}
        )

        e7 = mq.affine_dynkin_quiver("E7")
        q_e7 = e7.quotient("USp(4)+1/2F")
        q_e7_hk = mq.hk_quotient(e7, "USp(4)+1/2F")
        eng_hf = mq.ClassicalQuotientSubtraction(
            e7, subtraction_type="USp_half"
        )
        q_e7_eng = eng_hf.apply_subtraction("USp(4)+1/2F")
        assert isinstance(q_e7, mq.Quiver)
        assert q_e7.is_isomorphic(q_e7_hk)
        assert q_e7.is_isomorphic(q_e7_eng)
        assert q_e7.dim_cb == 9
        assert sp.expand(q_e7.coulomb_hs(order=2).expr) == _poly_t(
            {0: 1, 1: 24, sp.Rational(3, 2): 16, 2: 320}
        )


class TestFramedOrthosymplecticQuotients:
    """Test framed classical orthosymplectic quotients (`arXiv:2503.19954`)."""

    def test_framed_os_templates_and_so8_orbit_so3_quotient(self) -> None:
        """Verify `O^{SO(8)}_{(2^4)} /// SO(3)` HS and `D_2 - D_1 -> B_1`."""
        t_so3 = mq.QuotientQuivers.get_framed_orthosymplectic("SO(3)")
        t_so4 = mq.QuotientQuivers.get_framed_orthosymplectic("SO(4)")
        t_usp2 = mq.QuotientQuivers.get_framed_orthosymplectic("USp(2)")
        assert t_so3.is_isomorphic(
            mq.quotient_quiver("SO(3)", orthosymplectic=True, framed=True)
        )
        assert [nd.label for nd in t_so3.nodes] == [
            "SO(2)",
            "USp(2)",
            "SO(2)",
        ]
        assert [nd.label for nd in t_so4.nodes] == [
            "SO(2)",
            "USp(2)",
            "SO(4)",
            "USp(2)",
            "SO(2)",
        ]
        assert [nd.label for nd in t_usp2.nodes] == [
            "SO(1)",
            "USp(2)",
            "SO(3)",
            "USp(2)",
            "SO(1)",
        ]

        cat = mq.quotient_quivers(
            rank_limit=3, orthosymplectic=True, framed=True
        )
        assert {"SO(2)", "SO(3)", "SO(4)", "USp(2)"} <= set(cat.names)

        q_so8_24 = mq.get_nilpotent_orbit("D4", [2, 2, 2, 2]).magnetic_quiver()
        assert q_so8_24.dim_cb == 6

        res_flag = q_so8_24.quotient("SO(3)", framed=True)
        res_tok = q_so8_24.quotient("SO(3)_framed")
        res_top = mq.quotient_subtract(q_so8_24, target="SO(3)", framed=True)
        res_eng = mq.OrthosymplecticQuotientSubtraction(
            q_so8_24, framed=True
        ).apply_subtraction("SO(3)")

        assert isinstance(res_flag, mq.Quiver)
        assert res_flag.is_isomorphic(res_tok)
        assert res_flag.is_isomorphic(res_top)
        assert res_flag.is_isomorphic(res_eng)
        assert res_flag.dim_cb == q_so8_24.dim_cb - 3 == 3
        assert res_flag.status == "Good"

        # Central SO(4) (D_2) minus terminal SO(2) (D_1) flips parity to SO(3)
        # (B_1), while the spectator USp(2) is rebalanced with [SO(1)].
        gauge_labels = [nd.label for nd in res_flag.nodes if not nd.is_flavor]
        assert "SO(3)" in gauge_labels
        assert any(
            nd.is_flavor and nd.is_rebalancing and nd.label == "[SO(1)]"
            for nd in res_flag.nodes
        )
        assert sp.expand(res_flag.coulomb_hs(order=2).expr) == _poly_t(
            {0: 1, 1: 10, 2: 49}
        )

    def test_framed_os_so4_quotient_and_bn_minus_bm_parity_flip(self) -> None:
        """Verify `SO(4)_framed` on `O^{SO(12)}_{(2^6)}` and `B_n` parity."""
        q_so12_26 = mq.get_nilpotent_orbit(
            "D6", [2, 2, 2, 2, 2, 2]
        ).magnetic_quiver()
        assert q_so12_26.dim_cb == 15

        res_so4 = q_so12_26.quotient("SO(4)_framed")
        assert isinstance(res_so4, mq.Quiver)
        assert res_so4.dim_cb == q_so12_26.dim_cb - 6 == 9
        assert res_so4.status == "Good"
        # SO(6) (D_3) minus SO(2) (D_1) -> SO(5) (B_2), with [SO(1)] flavors.
        assert "SO(5)" in [
            nd.label for nd in res_so4.nodes if not nd.is_flavor
        ]
        rebal_flavors = [
            nd.label
            for nd in res_so4.nodes
            if nd.is_flavor and nd.is_rebalancing
        ]
        assert rebal_flavors == ["[SO(1)]", "[SO(1)]"]

        # Verify B_n - B_m -> D_{n-m} parity flip (SO(7) - SO(3) -> SO(4) and
        # SO(3) - SO(1) -> SO(2)) plus [USp(2)] flavor rebalancing under the
        # framed USp(2) template (SO(1) - USp(2) - SO(3) - USp(2) - SO(1)).
        t_usp2 = mq.QuotientQuivers.get_framed_orthosymplectic("USp(2)")
        q_b_chain = mq.Quiver(
            "(SO(1))-(USp(2))-(SO(7))-(USp(6))-(SO(3))-[USp(4)]",
            graph_type="OS",
        )
        mapping = {0: 0, 1: 1, 2: 2, 3: 3, 4: 4}
        res_b = q_b_chain.quotient(t_usp2, mapping=mapping, framed=True)
        assert isinstance(res_b, mq.Quiver)
        assert [nd.label for nd in res_b.nodes if not nd.is_flavor] == [
            "SO(4)",
            "USp(4)",
            "SO(2)",
        ]

        # When subtracting SO(3) - SO(1) -> SO(2) reduces the effective flavor
        # seen by an adjacent surviving SO node, framed rebalancing attaches
        # a [USp(2k)] flavor node to restore the pre-subtraction excess.
        q_b_rebal = mq.Quiver(
            "(SO(1))-(USp(2))-(SO(5))-(USp(4))-(SO(3))-(USp(4))-[SO(6)]",
            graph_type="OS",
        )
        res_b_rebal = mq.OrthosymplecticQuotientSubtraction(
            q_b_rebal, framed=True
        ).apply_subtraction(mapping, t_usp2, framed=True)
        assert isinstance(res_b_rebal, mq.Quiver)
        assert [nd.label for nd in res_b_rebal.nodes if not nd.is_flavor] == [
            "SO(2)",
            "USp(2)",
            "SO(2)",
            "USp(4)",
        ]
        assert any(
            nd.is_flavor and nd.is_rebalancing and nd.algebra == "SO"
            for nd in res_b_rebal.nodes
        )


class TestProductGroupSymplectizationQuotients:
    """Test `U(n)xU(n')` and `SU(n)xSU(n')` quotients (`arXiv:2610.38052`)."""

    def test_product_templates_and_tsu5_unitary_product_quotients(
        self,
    ) -> None:
        """Verify `U(1)xU(1)`, `U(2)xU(2)`, and `U(2)xU(1)` on `T[SU(5)]`."""
        t_u22 = mq.QuotientQuivers.get_product_u(2, 2)
        t_u21 = mq.QuotientQuivers.get_product_u(2, 1)
        t_su22 = mq.QuotientQuivers.get_product_su(2, 2)
        assert t_u21.is_isomorphic(mq.quotient_quiver("U(2)xU(1)"))
        assert t_su22.is_isomorphic(mq.quotient_quiver("SU(2)xSU(2)"))
        assert [nd.rank for nd in t_u22.nodes] == [1, 2, 3]
        assert [nd.rank for nd in t_u21.nodes] == [1, 2, 1]
        assert [nd.rank for nd in t_su22.nodes] == [1, 2, 3]

        tsu5 = mq.t_su(5)
        assert tsu5.dim_cb == 10

        eng = mq.ProductGroupQuotientSubtraction(tsu5)
        discovered = set(eng.find_subtractions(rank_limit=3).names)
        assert {"U(1)xU(1)", "U(2)xU(1)", "U(2)xU(2)"} <= discovered

        # 1) T[SU(5)] /// (U(1) x U(1)): Delta dim_cb = -(1 + 1) = -2,
        # symplectizes U(2) -> USp(2) with [SO(2)] flavor rebalancing.
        r_u11 = tsu5.quotient("U(1)xU(1)")
        assert isinstance(r_u11, mq.Quiver)
        assert r_u11.dim_cb == tsu5.dim_cb - (1 + 1) == 8
        assert r_u11.status == "Good"
        assert [nd.label for nd in r_u11.nodes if not nd.is_flavor] == [
            "USp(2)",
            "U(3)",
            "U(4)",
        ]
        assert any(
            nd.is_flavor and nd.is_rebalancing and nd.label == "[SO(2)]"
            for nd in r_u11.nodes
        )
        assert sp.expand(r_u11.coulomb_hs(order=2).expr) == _poly_t(
            {0: 1, 1: 8, 2: 54}
        )

        # 2) T[SU(5)] /// (U(2) x U(2)): Delta dim_cb = -(4 + 4) = -8,
        # symplectizes U(4) -> USp(4) with [SO(12)] flavor rebalancing.
        r_u22 = tsu5.quotient("U(2)xU(2)")
        r_u22_eng = eng.apply_subtraction("U(2)xU(2)")
        assert isinstance(r_u22, mq.Quiver)
        assert r_u22.is_isomorphic(r_u22_eng)
        assert r_u22.dim_cb == tsu5.dim_cb - (4 + 4) == 2
        assert r_u22.status == "Good"
        assert [nd.label for nd in r_u22.nodes] == ["USp(4)", "[SO(12)]"]
        assert sp.expand(r_u22.coulomb_hs(order=2).expr) == _poly_t(
            {0: 1, 2: 2}
        )

        # 3) T[SU(5)] /// (U(2) x U(1)): Delta dim_cb = -(4 + 1) = -5,
        # symplectizes U(2) -> USp(2) coupled to U(4) - [U(6)].
        r_u21 = tsu5.quotient("U(2)xU(1)")
        r_u21_hk = mq.hk_quotient(tsu5, "U(2)xU(1)")
        assert isinstance(r_u21, mq.Quiver)
        assert r_u21.is_isomorphic(r_u21_hk)
        assert r_u21.dim_cb == tsu5.dim_cb - (4 + 1) == 5
        assert r_u21.status == "Good"
        assert [nd.label for nd in r_u21.nodes] == [
            "USp(2)",
            "U(4)",
            "[U(6)]",
        ]
        assert sp.expand(r_u21.coulomb_hs(order=2).expr) == _poly_t(
            {0: 1, 1: 3, 2: 14}
        )

    def test_e7_affine_su2_times_su2_symplectization_quotient(self) -> None:
        """Verify `E7^(1) /// (SU(2) x SU(2))` HS (`1 + 31*t + 579*t**2`)."""
        e7 = mq.affine_dynkin_quiver("E7")
        assert e7.dim_cb == 17

        res = e7.quotient("SU(2)xSU(2)")
        res_top = mq.quotient_subtract(e7, target="SU(2)xSU(2)")
        res_hk = mq.hk_quotient(e7, "SU(2)xSU(2)")
        res_eng = mq.ProductGroupQuotientSubtraction(e7).apply_subtraction(
            "SU(2)xSU(2)"
        )

        assert isinstance(res, mq.Quiver)
        assert res.is_isomorphic(res_top)
        assert res.is_isomorphic(res_hk)
        assert res.is_isomorphic(res_eng)
        assert res.dim_cb == e7.dim_cb - (3 + 3) == 11
        assert res.status == "Good"

        # Central U(4) node is symplectized to USp(4), and a single U(1) gauge
        # rebalancing node restores excess without introducing flavor framing.
        assert not any(nd.is_flavor for nd in res.nodes)
        assert any(nd.label == "USp(4)" for nd in res.nodes)
        assert any(
            nd.is_rebalancing and nd.label == "U(1)" for nd in res.nodes
        )

        hs_ord2 = res.coulomb_hs(order=2)
        assert sp.expand(hs_ord2.expr) == _poly_t({0: 1, 1: 31, 2: 579})

    def test_product_family_validation_raises_on_invalid_family(self) -> None:
        """Verify `ProductGroupQuotientSubtraction` rejects invalid families."""
        tsu5 = mq.t_su(5)
        with pytest.raises(ValueError, match="product_family"):
            mq.ProductGroupQuotientSubtraction(tsu5, product_family="G2")

    def test_union_hash_invariance_top_level_hs_and_framed_usp_discovery(
        self, tmp_path: Path
    ) -> None:
        """Verify `QuiverUnion` hash/HS dispatch and `USp(2)_framed` matching.

        Args:
            tmp_path (Path): Pytest temporary directory fixture.
        """
        d4 = mq.affine_dynkin_quiver("D4")
        u_fresh = d4.quotient("SU(2)")
        assert isinstance(u_fresh, mq.QuiverUnion)

        # Item 4: get_wl_hash must be invariant before vs after intersections()
        h_before = u_fresh.get_wl_hash()
        _ = u_fresh.intersections(compute=True)
        assert u_fresh.get_wl_hash() == h_before

        c_dec = mq.Quiver(["U(1){dec=a}", "U(1)"], [(0, 1, 2)])
        c_plain = mq.Quiver(["U(1)", "U(1)"], [(0, 1, 2)])
        u_dec = mq.QuiverUnion([c_dec])
        u_plain = mq.QuiverUnion([c_plain])
        assert u_dec.get_wl_hash(
            include_decoration=True
        ) != u_plain.get_wl_hash(include_decoration=True)
        assert u_dec.get_wl_hash(
            include_decoration=False
        ) == u_plain.get_wl_hash(include_decoration=False)
        assert not u_dec.is_isomorphic(u_plain, include_decoration=True)
        assert u_dec.is_isomorphic(u_plain, include_decoration=False)

        with pytest.raises(ValueError, match="Unsupported format"):
            u_fresh.save(tmp_path / "invalid.xyz", format="unsupported_fmt")

        # Item 8: top-level hilbert_series / coulomb / higgs QuiverUnion
        exp_d4_u = _poly_t({0: 1, 1: 9, 2: 42})
        assert sp.expand(mq.hilbert_series(u_fresh, order=2).expr) == exp_d4_u
        assert (
            sp.expand(mq.hilbert_series_coulomb_branch(u_fresh, order=2).expr)
            == exp_d4_u
        )

        cone_a2 = mq.Quiver("[3]-(1)")
        inter_a1 = mq.Quiver("[2]-(1)")
        u_hb = mq.QuiverUnion(
            [cone_a2, cone_a2.copy()],
            intersections={(0, 1): inter_a1},
            branch="higgs",
        )
        hs_hb_top = mq.hilbert_series_higgs_branch(u_hb, order=2)
        assert hs_hb_top is not None
        assert sp.expand(hs_hb_top.expr) == sp.expand(
            u_hb.higgs_hs(order=2).expr
        )
        assert sp.expand(
            mq.hilbert_series(u_hb, branch="higgs", order=2).expr
        ) == sp.expand(hs_hb_top.expr)

        # Item 6: automatic discovery of USp(2)_framed on SO(1)-USp(2)-SO(3)-...
        q_usp_chain = mq.Quiver(
            "(SO(1))-(USp(2))-(SO(3))-(USp(2))-(SO(3))-[USp(4)]",
            graph_type="OS",
        )
        avail_framed = q_usp_chain.available_quotients(framed=True)
        assert "USp(2)" in avail_framed.names
        res_auto = q_usp_chain.quotient("USp(2)", framed=True)
        assert isinstance(res_auto, mq.Quiver)
        assert res_auto.status == "Good"
        assert res_auto.dim_cb == q_usp_chain.dim_cb - 3


    def test_quiver_union_hilbert_series_both_returns_tuple(self) -> None:
        """Verify `QuiverUnion.hilbert_series(branch='both')` returns tuple."""
        # Two copies of SQED_3 ([3]-(1)) glued at the origin {0}:
        # Coulomb branch is A_2 U_{0} A_2 (2*(1 + t + 2*t^(3/2) + t^2) - 1),
        # Higgs branch is a_2 U_{0} a_2 (2*(1 + 8*t + 27*t^2) - 1).
        c1 = mq.Quiver("[3]-(1)")
        origin = mq.Quiver([])
        u = mq.QuiverUnion([c1, c1.copy()], intersections={(0, 1): origin})

        res_method = u.hilbert_series(branch="both", order=2)
        res_top = mq.hilbert_series(u, branch="both", order=2)
        assert isinstance(res_method, tuple) and len(res_method) == 2
        assert isinstance(res_top, tuple) and len(res_top) == 2
        cb_u, hb_u = res_method
        assert sp.expand(cb_u.expr) == _poly_t(
            {0: 1, 1: 2, sp.Rational(3, 2): 4, 2: 2},
            t_sym=cb_u.grading_var,
        )
        assert sp.expand(hb_u.expr) == _poly_t(
            {0: 1, 1: 16, 2: 54},
            t_sym=hb_u.grading_var,
        )
        assert sp.expand(res_top[0].expr) == sp.expand(cb_u.expr)
        assert sp.expand(res_top[1].expr) == sp.expand(hb_u.expr)

        # Self-mirror A_1 x A_1 = (1)=(1)=(1) glued along A_1 = (1)=(1):
        # 2 * ((1+t)/(1-t)^2)^2 - (1+t)/(1-t)^2 = 1 + 9*t + 33*t^2 + O(t^3).
        c_sm = mq.Quiver("(1)=(1)=(1)")
        inter_sm = mq.Quiver("(1)=(1)")
        u_sm = mq.QuiverUnion(
            [c_sm, c_sm.copy()], intersections={(0, 1): inter_sm}
        )
        cb_sm, hb_sm = u_sm.hilbert_series(branch="both", order=2)
        assert sp.expand(cb_sm.expr) == _poly_t(
            {0: 1, 1: 9, 2: 33}, t_sym=cb_sm.grading_var
        )
        assert sp.expand(hb_sm.expr) == _poly_t(
            {0: 1, 1: 9, 2: 33}, t_sym=hb_sm.grading_var
        )
