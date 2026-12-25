"""Tests for decorations, folding, slices, and decorated/Higgs subtraction.

Covers node decorations and diagrammatic quiver folding with Coulomb-branch
Hilbert series checks, Kac twisted affine Dynkin quivers, ICSS and
orthosymplectic elementary slice catalogs, decorated quiver subtraction across
symmetric-product, instanton, non-simply-laced, and O+ brane-web benchmarks,
built-in orthosymplectic subtraction with parity flips and flavor rebalancing,
direct Higgs-branch quiver subtraction with Namikawa--Weyl reflection groups,
inverse Kraft--Procesi quiver addition, and BFN affine Grassmannian quivers.
"""

from __future__ import annotations

import itertools

import networkx as nx
import pytest

import mqtools as mq
from mqtools import (
    AffineDynkinQuivers,
    DecoratedQuiverSubtraction,
    ElementarySliceQuivers,
    HasseDiagram,
    HiggsBranchSubtraction,
    OrthosymplecticSliceQuivers,
    Quiver,
    QuiverAddition,
    QuiverNode,
)
from mqtools.deformation.base import pack_disjoint_quivers


def _edge_slice_types(diagram: HasseDiagram) -> set[str]:
    """Collect all elementary slice labels present on Hasse diagram edges.

    Args:
        diagram (HasseDiagram): Built Hasse diagram instance.

    Returns:
        set[str]: Distinct transition slice labels across all directed edges.
    """
    found: set[str] = set()
    for _, _, data in diagram.edges:
        for label in data.get("types", ()):
            found.add(str(label))
    return found


def _maximal_transition_chains(diagram: HasseDiagram) -> list[tuple[str, ...]]:
    """Extract all root-to-sink transition label chains from a Hasse diagram.

    Args:
        diagram (HasseDiagram): Built Hasse diagram instance.

    Returns:
        list[tuple[str, ...]]: Directed maximal chains of primary slice labels
        from root nodes (in-degree 0) to sink nodes (out-degree 0).
    """
    graph = diagram.diagram
    roots = [n for n in graph.nodes if graph.in_degree(n) == 0]
    sinks = [n for n in graph.nodes if graph.out_degree(n) == 0]
    chains: list[tuple[str, ...]] = []
    for root in roots:
        for sink in sinks:
            if root == sink:
                continue
            for path in nx.all_simple_paths(graph, root, sink):
                labels: list[str] = []
                for u_node, v_node in itertools.pairwise(path):
                    edge_types = graph[u_node][v_node].get("types", [])
                    labels.append(str(edge_types[0]) if edge_types else "")
                chains.append(tuple(labels))
    return chains


def _su3_instanton_quiver(instanton_number: int) -> Quiver:
    """Build the unframed ADHM magnetic quiver for k SU(3) instantons on C^2.

    Args:
        instanton_number (int): Instanton charge k >= 1.

    Returns:
        Quiver: Balanced 4-node quiver M_{k, SU(3)} of dim_cb == 3 * k.
    """
    quiver = Quiver.affine("A2", scale=instanton_number)
    framing_u1 = quiver.add_node(1)
    quiver.add_edge(framing_u1, 0, 1)
    return quiver


class TestNodeDecorationsAndFolding:
    """Test node decorations, WL hashes, and diagrammatic quiver folding."""

    def test_quiver_node_decoration_parsing_and_formatting(self) -> None:
        """Verify QuiverNode decoration attributes and `{dec=...}` parsing."""
        node = QuiverNode(2, decoration="a")
        assert node.decoration == "a"
        assert node.label == "U(2)"
        assert node.decorated_label == "U(2){dec=a}"

        parsed = QuiverNode.from_str("U(2){dec=a}")
        assert parsed.rank == 2
        assert parsed.algebra == "U"
        assert parsed.decoration == "a"
        assert parsed.decorated_label == "U(2){dec=a}"

        quiver = Quiver.from_string("(1)-(2){dec=a}-(2){dec=a}-(1)")
        assert "{dec=a}" in str(quiver)
        assert quiver.decorations == {1: "a", 2: "a"}

        restored = Quiver.from_dict(quiver.to_dict())
        assert restored.decorations == {1: "a", 2: "a"}
        assert restored.is_isomorphic(quiver)

    def test_quiver_decoration_management_and_wl_hashes(self) -> None:
        """Verify decoration groups, mutators, and decoration-aware hashing."""
        undecorated = Quiver.from_string("(1)-(2)-(2)-(1)")
        base_hash = undecorated.get_wl_hash()
        assert mq.get_wl_hash(undecorated) == base_hash
        assert undecorated.decorations == {}
        assert undecorated.decoration_groups == []

        decorated = undecorated.copy().set_decoration(
            [1, 2], label="alpha", color="red"
        )
        assert decorated.decorations == {1: "alpha", 2: "alpha"}
        assert decorated.decoration_groups == [
            {"id": "alpha", "nodes": (1, 2), "color": "red"}
        ]
        assert decorated.get_wl_hash() != base_hash
        assert (
            mq.get_wl_hash(decorated, include_decoration=False) == base_hash
        )
        assert not decorated.is_isomorphic(undecorated)
        assert not mq.are_isomorphic(decorated, undecorated)
        assert mq.are_isomorphic(
            decorated, undecorated, include_decoration=False
        )

        asym_left = undecorated.copy().set_decoration(0, label="a")
        asym_right = undecorated.copy().set_decoration(3, label="a")
        asym_other_tag = undecorated.copy().set_decoration(0, label="b")
        assert asym_left.is_isomorphic(asym_right)
        assert asym_left.get_wl_hash() == asym_right.get_wl_hash()
        assert not asym_left.is_isomorphic(asym_other_tag)
        assert mq.get_symmetries(undecorated).order == 2
        assert mq.get_symmetries(asym_left).order == 1
        assert (
            mq.get_symmetries(asym_left, include_decoration=False).order == 2
        )

        cleared = decorated.clear_decorations()
        assert cleared is decorated
        assert decorated.decorations == {}
        assert decorated.decoration_groups == []
        assert decorated.get_wl_hash() == base_hash
        assert decorated.is_isomorphic(undecorated)

    def test_quiver_folding_and_coulomb_hs_agreement(self) -> None:
        """Verify folding on D4^(1), E6^(1), and A3 against closed-form HS."""
        t = mq.symbols("t")
        d4_aff = Quiver.affine("D4")
        b3_ref = Quiver.affine("B3")
        g2_ref = Quiver.affine("G2")

        b3_folded = mq.fold_quiver(d4_aff, [[3, 4]])
        g2_folded = d4_aff.fold([[1, 3, 4]])
        assert b3_folded.is_isomorphic(b3_ref)
        assert g2_folded.is_isomorphic(g2_ref)
        # Minimal nilpotent orbit closures of so_7 (dim 21) and g_2 (dim 14)
        # (arXiv:1403.0585, arXiv:1711.02378):
        assert b3_folded.coulomb_hs(order=2) == 1 + 21 * t + 168 * t**2
        assert g2_folded.coulomb_hs(order=2) == 1 + 14 * t + 77 * t**2

        e6_aff = Quiver.affine("E6")
        f4_ref = Quiver.affine("F4")
        f4_folded = e6_aff.fold([[1, 3], [0, 4]])
        assert f4_folded.is_isomorphic(f4_ref)
        # Minimal nilpotent orbit closure of f_4 (dim 52):
        assert f4_folded.coulomb_hs(order=2) == 1 + 52 * t + 1053 * t**2

        a3_dyn = mq.dynkin_quiver("A3")
        c2_dyn = mq.dynkin_quiver("C2")
        c2_dyn_folded = mq.fold_quiver(a3_dyn, [[0, 2]])
        assert c2_dyn_folded.is_isomorphic(c2_dyn)
        assert c2_dyn_folded.edges == [(0, 1, (1, 1, 2))]

        a3_bal = Quiver.linear([1, 2, 1], flavors={1: 2})
        c2_bal_ref = Quiver.from_string("(1)=(1,2)=(2)-[2]")
        c2_bal_folded = a3_bal.fold([[0, 2]])
        assert c2_bal_folded.is_isomorphic(c2_bal_ref)
        # Next-to-minimal orbit closure O_{(2^2)}(sp_4) (dim sp_4 = 10):
        assert c2_bal_folded.coulomb_hs(order=2) == 1 + 10 * t + 49 * t**2

        d4_dec = Quiver.affine("D4").set_decoration([3, 4], label="tag")
        assert d4_dec.fold(
            [[3, 4]], clear_folded_decoration=False
        ).decorations == {3: "tag"}
        assert (
            d4_dec.fold([[3, 4]], clear_folded_decoration=True).decorations
            == {}
        )

        with pytest.raises(ValueError, match="does not exist"):
            d4_aff.fold([[0, 99]])


class TestTwistedAffineAndSliceCatalogs:
    """Test twisted affine Dynkin, ICSS elementary, and OS slice catalogs."""

    def test_twisted_affine_dynkin_catalog_and_moment_maps(self) -> None:
        """Verify all 6 Kac twisted affine families, dim_cb, and moment maps."""
        catalog = AffineDynkinQuivers(rank_limit=6, include_twisted=True)
        helper_cat = mq.affine_dynkin_quivers(
            rank_limit=6, include_twisted=True
        )
        names = set(catalog.names)
        assert names == set(helper_cat.names)
        expected_twisted = {
            "A2^(2)",
            "A3^(2)",
            "A4^(2)",
            "A5^(2)",
            "A6^(2)",
            "D4^(2)",
            "D5^(2)",
            "D6^(2)",
            "E6^(2)",
            "D4^(3)",
        }
        assert expected_twisted.issubset(names)

        benchmarks = [
            ("A2", 2, 2, 8),
            ("A4", 2, 4, 24),
            ("A3", 2, 3, 15),
            ("A5", 2, 5, 35),
            ("D3", 2, 3, 15),
            ("D4", 2, 5, 28),
            ("E6", 2, 11, 78),
            ("D4", 3, 5, 28),
        ]
        for algebra, twist, exp_dim_cb, exp_moment_dim in benchmarks:
            q_facade = Quiver.affine(algebra, twist=twist)
            q_top = mq.affine_dynkin_quiver(algebra, twist=twist)
            q_sup = AffineDynkinQuivers.get(f"{algebra}^({twist})")
            assert q_facade.is_isomorphic(q_top)
            assert q_facade.is_isomorphic(q_sup)
            assert q_facade.status == "Good"
            assert all(val == 0 for val in q_facade.excess.values())
            comarks = mq.kac_marks(algebra, twist=twist, dual=True)
            assert q_facade.dim_cb == exp_dim_cb == sum(comarks) - 1
            hs1 = q_facade.coulomb_hs(order=1)
            assert int(hs1.coeff(1)) == exp_moment_dim == mq.dim_of(algebra)

    def test_elementary_slice_catalog_and_identification(self) -> None:
        """Verify ICSS elementary slices, (3,2)-edge gc_1, and (k+1)S unions."""
        cat = ElementarySliceQuivers(rank_limit=4, include_non_normal=True)
        cat_fn = mq.elementary_slice_quivers(
            rank_limit=4, include_non_normal=True
        )
        assert cat.names == cat_fn.names
        assert cat.count() == len(cat.to_list())

        expected_slices = [
            ("m", 0),
            ("h_{2,3}", 2),
            ("ag2", 2),
            ("cg2", 2),
            ("ac_2", 2),
            ("ac_3", 3),
            ("af4", 11),
            ("cf4", 4),
            ("ae6", 5),
            ("gb_2", 4),
            ("gc_1", 3),
            ("gc_2", 5),
            ("gd_3", 5),
            ("Y(4)", 2),
            ("J_{2,3}", 3),
        ]
        for label, exp_dim_cb in expected_slices:
            slice_q = mq.elementary_slice_quiver(label)
            assert slice_q.dim_cb == exp_dim_cb
            assert mq.identify_elementary_slice(slice_q) == label
            assert slice_q.identify_slice() == label

        gc1 = mq.elementary_slice_quiver("gc_1")
        assert [nd.rank for nd in gc1.nodes] == [2, 2]
        assert gc1.edges == [(0, 1, (1, 3, 2))]

        for mult, base_label in [(2, "A1"), (2, "a2"), (3, "a2"), (2, "af4")]:
            copies = [
                mq.elementary_slice_quiver(base_label) for _ in range(mult)
            ]
            union_q = pack_disjoint_quivers(copies)
            expected_union = f"{mult}{base_label}"
            assert mq.identify_elementary_slice(union_q) == expected_union
            assert union_q.identify_slice() == expected_union

    def test_orthosymplectic_slice_catalog(self) -> None:
        """Verify OrthosymplecticSliceQuivers unframed, framed, and chains."""
        os_cat = OrthosymplecticSliceQuivers(
            rank_limit=4, framed="both", subtraction_chains=True
        )
        os_cat_fn = mq.os_slice_quivers(
            rank_limit=4, framed="both", subtraction_chains=True
        )
        assert os_cat.names == os_cat_fn.names
        assert {"A1", "D4", "d4", "A1_framed", "d4_framed", "b3_sub"}.issubset(
            set(os_cat.names)
        )

        d4_unframed = mq.os_slice_quiver("d4", framed=False)
        d4_framed = mq.os_slice_quiver("d4", framed=True)
        b3_chain = mq.os_slice_quiver("b3", subtraction_chain=True)
        assert d4_unframed.dim_cb == 5
        assert not any(nd.is_flavor for nd in d4_unframed.nodes)
        assert d4_framed.dim_cb == 5
        assert any(nd.is_flavor for nd in d4_framed.nodes)
        assert b3_chain.is_isomorphic(mq.os_slice_quiver("b3_sub"))


class TestDecoratedAndOrthosymplecticSubtraction:
    """Test decorated quiver subtraction and built-in OS subtraction."""

    def test_decorated_subtraction_apis_and_sym4_c2(self) -> None:
        """Verify all decorated APIs and Sym^4(C^2) 5-leaf Hasse diagram."""
        sym4 = Quiver.from_string("U(4)@-(1)")
        assert sym4.dim_cb == 4

        engine = DecoratedQuiverSubtraction(sym4)
        m_engine = engine.find_subtractions()
        m_top = mq.available_decorated_subtractions(sym4)
        m_fac = sym4.available_decorated_subtractions()
        m_sub = sym4.available_subtractions(decorated=True)
        assert m_engine.names == m_top.names == m_fac.names == m_sub.names
        assert "A1" in m_top.names

        step_engine = engine.apply_subtraction("A1")
        step_top = mq.decorated_subtract(sym4, "A1")
        step_fac = sym4.decorated_subtract("A1")
        step_sub = sym4.subtract("A1", decorated=True)
        assert step_engine.is_isomorphic(step_top)
        assert step_top.is_isomorphic(step_fac)
        assert step_fac.is_isomorphic(step_sub)
        assert len(step_top.decorations) == 2

        next_names = set(step_top.available_decorated_subtractions().names)
        assert {"2A1", "m"}.issubset(next_names)

        hd = sym4.hasse_diagram(decorated=True)
        assert len(hd.nodes) == 5
        assert _edge_slice_types(hd) == {"A1", "2A1", "m"}

    def test_decorated_su3_instanton_moduli_spaces(self) -> None:
        """Verify M_{2,SU(3)} (a2->2a2->A1) and M_{4,SU(3)} (12 leaves)."""
        m2 = _su3_instanton_quiver(2)
        hd_m2 = m2.hasse_diagram(decorated=True)
        assert len(hd_m2.nodes) == 4
        assert _maximal_transition_chains(hd_m2) == [("a2", "2a2", "A1")]

        m4 = _su3_instanton_quiver(4)
        hd_m4 = m4.hasse_diagram(decorated=True)
        assert len(hd_m4.nodes) == 12
        assert {"2a2", "3a2", "4a2"}.issubset(_edge_slice_types(hd_m4))

    def test_decorated_nsl_nilpotent_orbits_and_twisted_e6(self) -> None:
        """Verify n.min B_3, n.n.min G_2, and T_{E6,2}^(2) Hasse chains."""
        nmin_b3 = mq.affine_grassmannian_quiver("B3", [2, 0, 0])
        hd_b3 = nmin_b3.hasse_diagram(decorated=True)
        assert _maximal_transition_chains(hd_b3) == [("A1", "b3")]

        nnmin_g2 = mq.slodowy_quiver("G2", "G2(a1)")
        hd_g2 = nnmin_g2.hasse_diagram(decorated=True)
        assert _maximal_transition_chains(hd_g2) == [("A1", "m", "g2")]

        t_e6_2 = Quiver.from_string("(1)-(2)-(4)-(6)=(1,2)=(8)-(4)")
        hd_te6 = t_e6_2.hasse_diagram(decorated=True)
        assert len(hd_te6.nodes) == 6
        chains_te6 = set(_maximal_transition_chains(hd_te6))
        assert chains_te6 == {
            ("af4", "2af4", "A1", "2A1"),
            ("af4", "c5", "f4"),
        }

    def test_decorated_loop_nsl_and_o_plus_q4_3(self) -> None:
        """Verify U(2)@ =2=> U(1) (A1 -> 2A1) and O+ brane-web Q_4(3)."""
        u2_nsl = Quiver.from_string("(2)@=(2,1)=(1)")
        hd_u2 = u2_nsl.hasse_diagram(decorated=True)
        assert len(hd_u2.nodes) == 3
        assert _maximal_transition_chains(hd_u2) == [("A1", "2A1")]

        q4_3 = Quiver.from_string("(1)-(2)=(1,2)=(3)-(3)@")
        assert q4_3.dim_cb == 8
        assert q4_3.status == "Good"
        hd_q4 = q4_3.hasse_diagram(decorated=True)
        assert len(hd_q4.nodes) == 7
        assert {"J_{2,3}", "ac_3"}.issubset(_edge_slice_types(hd_q4))
        assert ("A1", "m", "J_{2,3}", "ac_3") in set(
            _maximal_transition_chains(hd_q4)
        )

    def test_builtin_orthosymplectic_subtraction_and_flavor_rebalancing(
        self,
    ) -> None:
        """Verify T[SO(6)], T[SO(8)], T[USp(6)], parity flip, and flavor."""
        t_so6 = mq.t_so_even(6)
        assert mq.available_subtractions(t_so6).names == ["b3_sub"]
        after_so6 = mq.subtract_quiver(t_so6, "b3_sub")
        assert after_so6.dim_cb == 2
        assert after_so6.status == "Good"
        assert _maximal_transition_chains(t_so6.hasse_diagram()) == [
            ("b3_sub", "b2_sub")
        ]

        t_so8 = mq.t_so_even(8)
        assert _maximal_transition_chains(t_so8.hasse_diagram()) == [
            ("b4_sub", "b3_sub", "b2_sub")
        ]

        t_usp6 = mq.t_usp(6)
        assert mq.available_subtractions(t_usp6).names == ["d4_sub"]
        assert _maximal_transition_chains(t_usp6.hasse_diagram()) == [
            ("d4_sub", "d3_sub")
        ]

        os_star = Quiver(
            [
                "USp(6)",
                "SO(3)",
                "SO(3)",
                "SO(2)",
                "SO(2)",
                "SO(4)",
                "USp(2)",
                "SO(2)",
            ],
            [
                (0, 1, 1),
                (0, 2, 1),
                (0, 3, 1),
                (0, 4, 1),
                (0, 5, 1),
                (5, 6, 1),
                (6, 7, 1),
            ],
        )
        matches = mq.available_subtractions(os_star, algebra="d4")
        assert len(matches) >= 1
        res_gauge = mq.subtract_quiver(os_star, matches[0])
        assert res_gauge.dim_cb == os_star.dim_cb - 4
        assert res_gauge.status == "Good"
        so1_gauge = [
            nd
            for nd in res_gauge.nodes
            if not nd.is_flavor and nd.algebra == "SO" and nd.N == 1
        ]
        assert len(so1_gauge) == 2
        assert any(
            nd.is_rebalancing and not nd.is_flavor and nd.algebra == "USp"
            for nd in res_gauge.nodes
        )

        res_flavor = os_star.subtract(matches[0], rebalancing_mode="flavor")
        assert res_flavor.dim_cb == os_star.dim_cb - 5
        assert res_flavor.status == "Good"
        rebal_flavors = [
            nd
            for nd in res_flavor.nodes
            if nd.is_flavor and nd.is_rebalancing
        ]
        assert {nd.label for nd in rebal_flavors} == {"[SO(4)]", "[USp(2)]"}


class TestHiggsSubtractionAdditionAndAffineGrassmannian:
    """Test direct Higgs subtraction, inverse addition, and BFN Gr_G quivers."""

    def test_higgs_branch_subtraction_and_namikawa_weyl_groups(self) -> None:
        """Verify HiggsBranchSubtraction and Namikawa--Weyl groups."""
        sqcd_1_4 = Quiver.from_string("(1)-[4]")
        eng = HiggsBranchSubtraction(sqcd_1_4)
        assert eng.find_subtractions().names == ["a3"]
        assert mq.available_higgs_subtractions(sqcd_1_4).names == ["a3"]
        assert sqcd_1_4.available_higgs_subtractions().names == ["a3"]
        r_eng = eng.apply_subtraction("a3")
        r_top = mq.higgs_subtract(sqcd_1_4, "a3")
        r_fac = sqcd_1_4.higgs_subtract("a3")
        r_sub = sqcd_1_4.subtract("a3", branch="higgs")
        assert r_eng.is_isomorphic(r_top)
        assert r_top.is_isomorphic(r_fac)
        assert r_fac.is_isomorphic(r_sub)
        assert r_top.dim_hb == 0

        benchmarks = [
            (Quiver.from_string("(1)-[4]"), ["a3"], "1", 1, [("a3",)]),
            (
                Quiver.from_string("(2)-[4]"),
                ["a3"],
                "S2",
                2,
                [("A1", "a3")],
            ),
            (
                Quiver.from_string("(2)-[5]"),
                ["a4"],
                "1",
                1,
                [("a2", "a4")],
            ),
            (mq.t_su(3), ["a2"], "S3", 6, [("A2", "a2")]),
            (
                mq.t_su(4),
                ["a3"],
                "S4",
                24,
                [("A3", "A1", "A1", "a3")],
            ),
            (
                Quiver.from_string("(1)-(2)@-(1)"),
                ["A1"],
                "Z2^2 : S2",
                8,
                [("C2", "A1")],
            ),
            (
                Quiver.affine("D4").set_decoration([1, 3, 4], label="a"),
                ["G2"],
                "D6",
                12,
                [("G2",)],
            ),
        ]
        for quiver, exp_subs, exp_nw, exp_order, exp_chains in benchmarks:
            assert quiver.available_higgs_subtractions().names == exp_subs
            nw_top = mq.namikawa_weyl_group(quiver)
            nw_fac = quiver.namikawa_weyl_group()
            assert nw_top == nw_fac
            assert nw_top["label"] == exp_nw
            assert nw_top["order"] == exp_order
            hd_higgs = quiver.hasse_diagram(branch="higgs")
            assert _maximal_transition_chains(hd_higgs) == exp_chains
            assert hd_higgs.namikawa_weyl_group()["order"] == exp_order

    def test_inverse_quiver_addition_round_trip(self) -> None:
        """Verify QuiverAddition round-trip invertibility with subtraction."""
        seed = mq.t_su(3).subtract("A2", include_kleinian=True)
        adder = QuiverAddition(seed)
        slices = ["A2", "A3", "a2", "d4", "b3", "g2", "e6"]

        avail_cls = {name for name, _ in adder.find_additions(slices)}
        avail_top = {name for name, _ in mq.available_additions(seed, slices)}
        avail_fac = {name for name, _ in seed.available_additions(slices)}
        assert avail_cls == avail_top == avail_fac == set(slices)

        for slice_name in slices:
            grown_cls = adder.add_slice(slice_name)
            grown_top = mq.add_slice(seed, slice_name)
            grown_fac = seed.add_slice(slice_name)
            assert isinstance(grown_cls, Quiver)
            assert isinstance(grown_top, Quiver)
            assert isinstance(grown_fac, Quiver)
            assert grown_cls.is_isomorphic(grown_top)
            assert grown_top.is_isomorphic(grown_fac)
            assert grown_top.status == "Good"
            slice_dim = mq.elementary_slice_quiver(slice_name).dim_cb
            assert grown_top.dim_cb == seed.dim_cb + slice_dim

            recovered = mq.subtract_quiver(
                grown_top, slice_name, include_kleinian=True
            )
            assert isinstance(recovered, Quiver)
            assert recovered.is_isomorphic(seed)

    def test_affine_grassmannian_quivers(self) -> None:
        """Verify affine_grassmannian_quiver across A3, B3, C3, G2, and E6."""
        benchmarks = [
            ("A3", [1, 0, 1], 3, 15),
            ("B3", [2, 0, 0], 5, 21),
            ("C3", [2, 0, 0], 6, 21),
            ("G2", [1, 0], 5, 14),
            ("E6", [0, 1, 0, 0, 0, 0], 11, 78),
        ]
        for algebra, coweight, exp_dim_cb, exp_moment_dim in benchmarks:
            gr_framed = mq.affine_grassmannian_quiver(algebra, coweight)
            gr_unframed = mq.affine_grassmannian_quiver(
                algebra, coweight, unframed=True
            )
            assert gr_framed.status == "Good"
            assert gr_unframed.status == "Good"
            assert gr_framed.dim_cb == exp_dim_cb
            assert gr_unframed.dim_cb == exp_dim_cb
            assert any(nd.is_flavor for nd in gr_framed.nodes)
            assert not any(nd.is_flavor for nd in gr_unframed.nodes)
            hs1 = gr_framed.coulomb_hs(order=1)
            assert int(hs1.coeff(1)) == exp_moment_dim == mq.dim_of(algebra)

        with pytest.raises(ValueError, match="coroot lattice"):
            mq.affine_grassmannian_quiver("B3", [1, 0, 0])

    def test_nsl_g2_addition_parent_recovery_and_decorated_flag_forwarding(
        self,
    ) -> None:
        """Verify NSL `g2` parent recovery and decorated flag forwarding."""
        parent_nsl = Quiver(
            [1, 2, 2, 1],
            [(0, 1, 1), (1, 2, (1, 3, 1)), (2, 3, 2)],
        )
        daughter_g2 = parent_nsl.subtract("G2^(1)")
        assert isinstance(daughter_g2, Quiver)
        candidates = QuiverAddition(daughter_g2).find_additions(["g2"])
        assert any(
            q.is_isomorphic(parent_nsl, include_rebalancing=False)
            for _, q in candidates
        )

        # Explicit include_exotic_slices=False in decorated mode must suppress
        # exotic/twisted D3^(2) ("d3") templates rather than overriding to True.
        q_dec = Quiver(
            ["U(1){dec=a}", "U(2)", "U(1)"],
            [(0, 1, (1, 1, 2)), (1, 2, (1, 2, 1))],
        )
        assert q_dec.status == "Good"
        with_exotic = q_dec.available_subtractions(include_exotic_slices=True)
        without_exotic = mq.available_subtractions(
            q_dec, include_exotic_slices=False
        )
        assert with_exotic.names == ["d3"]
        assert without_exotic.names == []
