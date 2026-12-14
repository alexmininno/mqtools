"""Tests for SubQuiver enumeration, match containers, and quiver subtraction.

Covers `SubQuiver` inheritance and metadata preservation, connected and
disconnected `SubQuiverIterator` enumeration over standard edges and
hyperedges, `SubtractionMatch` and `SubtractionMatchList` ergonomics,
Crawley--Boevey unframing and index remapping, and Kraft--Procesi /
Cabrera--Hanany quiver subtraction across unitary, non-simply-laced, and
orthosymplectic magnetic quivers.
"""

from __future__ import annotations

import warnings

import matplotlib.pyplot as plt
import pytest

import mqtools as mq
from mqtools import (
    AffineDynkinQuivers,
    MqtoolsWarning,
    Quiver,
    QuiverNode,
    QuiverSubtraction,
    SubQuiver,
    SubQuiverIterator,
    SubtractionMatch,
    SubtractionMatchList,
    t_so_even,
)
from mqtools.deformation.base import pack_disjoint_quivers
from mqtools.physics import _unpack_edge_channels, _unpack_edge_weight


class TestSubQuiverAndEnumeration:
    """Test `SubQuiver` subclass behavior, enumeration bounds, and metadata."""

    def test_top_level_deformation_exports(self) -> None:
        """Verify top-level deformation helpers and match containers exist."""
        expected = {
            "SubtractionMatch",
            "SubtractionMatchList",
            "subquivers",
            "available_subtractions",
            "subtract_quiver",
            "available_deformations",
            "deform_quiver",
            "available_quotients",
            "quotient_subtract",
        }
        assert expected.issubset(set(mq.__all__))
        for name in (
            "subquivers",
            "available_subtractions",
            "subtract_quiver",
            "available_deformations",
            "deform_quiver",
            "available_quotients",
            "quotient_subtract",
        ):
            assert callable(getattr(mq, name))

    def test_subquiver_is_quiver_subclass(self) -> None:
        """Verify `SubQuiver` inherits `Quiver` methods and index mappings."""
        parent = Quiver.from_string("1 - 2 - 3 - 2 - 1")
        it = SubQuiverIterator(parent)
        subs = it.get_subquivers_of_size(3, connected=True)
        assert len(subs) == 3

        sub = subs[1]
        assert isinstance(sub, SubQuiver)
        assert isinstance(sub, Quiver)
        assert sub.node_indices == [1, 2, 3]
        assert sub.parent_quiver is parent
        assert sub.quiver is parent
        assert sub.parent_to_local == {1: 0, 2: 1, 3: 2}
        assert sub.local_to_parent == {0: 1, 1: 2, 2: 3}

        assert [n.rank for n in sub.nodes] == [2, 3, 2]
        assert sub.dim_cb() == 6
        assert int(sub.dim_cb) == 6
        with pytest.warns(UserWarning, match="not completely Higgsed"):
            assert sub.dim_hb is None

        framed_parent = Quiver.from_string("1 - 2 - [3]")
        framed_sub = SubQuiverIterator(framed_parent).get_subquivers_of_size(
            2, connected=True
        )[1]
        assert isinstance(framed_sub.dim_hb(), int)
        assert framed_sub.dim_hb() == 2
        assert sub.classify_quiver() in ("Good", "Ugly", "Bad")
        assert sub.adjacency_matrix().shape == (3, 3)
        assert len(sub.get_adj_matrix()) == 3

        fig, ax = plt.subplots()
        sub.plot(ax=ax)
        plt.close(fig)

        q_default = sub.get_quiver()
        assert isinstance(q_default, Quiver)
        assert [n.rank for n in q_default.nodes] == [2, 3, 2]
        q_custom = sub.get_quiver(ranks=[1, 2, 1])
        assert [n.rank for n in q_custom.nodes] == [1, 2, 1]

    def test_subquiver_preserves_orthosymplectic_and_graph_types(self) -> None:
        """Verify `SubQuiver` preserves `graph_type` and node algebras."""
        e8_os = mq.star_quiver([[1] * 8, [1] * 8, [5, 3]], "SO_even")
        t_so8 = mq.t_so_even(8)
        t_su3 = mq.t_su(3)
        assert e8_os.graph_type == "OS"
        assert t_so8.graph_type == "OS"
        assert t_su3.graph_type == "A"

        parent = t_so_even(4)
        subs = parent.subquivers(k=2, connected=True)
        assert len(subs) > 0
        sub = subs[0]
        assert isinstance(sub, Quiver)
        assert sub.graph_type == parent.graph_type
        parent_algs = [parent.nodes[idx].algebra for idx in sub.node_indices]
        sub_algs = [n.algebra for n in sub.nodes]
        assert sub_algs == parent_algs

        q_copy = sub.get_quiver()
        assert [n.algebra for n in q_copy.nodes] == parent_algs

    def test_subquivers_connected_disconnected_and_bounds(self) -> None:
        """Verify connected and disconnected `SubQuiver` counts and bounds."""
        e6_aff = mq.affine_dynkin_quiver("E6")

        conn_all = mq.subquivers(e6_aff)
        conn_k1 = e6_aff.subquivers(k=1)
        conn_k3 = e6_aff.subquivers(k=3, connected=True)
        bounded = e6_aff.subquivers(min_nodes=2, max_nodes=4)
        disc_all = e6_aff.subquivers(connected=False)

        assert len(conn_all) == 36
        assert len(conn_k1) == 7
        assert len(conn_k3) == 6
        assert len(bounded) == 19
        assert len(disc_all) == (2**e6_aff.n) - 1

        sq = conn_k3[0]
        assert isinstance(sq, Quiver)
        assert len(sq.node_indices) == 3
        detached = sq.get_quiver(ranks=1)
        assert detached.n == 3
        assert int(detached.dim_cb) == 2

    def test_subquiver_hyperedge_connectivity_and_remapping(self) -> None:
        """Verify hyperedge connectivity and induced node remapping."""
        q_he = Quiver([2, 2, 2], hyperedges=[([0, 1, 2], 1)])
        sqs = mq.subquivers(q_he, min_nodes=2, connected=True)
        assert [sq.node_indices for sq in sqs] == [[0, 1, 2]]
        assert len(sqs[0].connected_components()) == 1
        assert len(sqs[0].hyperedges) == 1

        sqs_all2 = mq.subquivers(q_he, k=2, connected=False)
        assert len(sqs_all2) == 3

        q_mixed = Quiver(
            [2, 2, 2, 2],
            [(2, 3, 1)],
            hyperedges=[([0, 1, 2], 1)],
        )
        sqs_mixed = mq.subquivers(q_mixed, min_nodes=2, connected=True)
        assert [sq.node_indices for sq in sqs_mixed] == [
            [2, 3],
            [0, 1, 2],
            [0, 1, 2, 3],
        ]
        assert all(len(sq.connected_components()) == 1 for sq in sqs_mixed)

        q_chain_he = Quiver(
            [2, 2, 2, 2],
            [(0, 1, 1), (1, 2, 1), (2, 3, 1)],
            hyperedges=[{"nodes": (1, 2, 3), "charges": (1, 1, 1), "mult": 1}],
        )
        subs3 = q_chain_he.subquivers(k=3, connected=True)
        sub_123 = [s for s in subs3 if s.node_indices == [1, 2, 3]][0]
        assert sub_123.graph.graph["hyperedges"][0]["nodes"] == (0, 1, 2)
        detached = sub_123.get_quiver()
        assert detached.graph.graph["hyperedges"][0]["nodes"] == (0, 1, 2)

    def test_subquiver_and_disjoint_packing_metadata_preservation(self) -> None:
        """Verify `free_hypers` and `hs_kwargs` in subquivers and packing."""
        q_full = Quiver(
            ["U(1)", "[U(2)]"],
            [(0, 1, 1)],
            free_hypers=3,
            hs_kwargs={
                "max_flux": 4,
                "decoupling_node": 0,
                "half_integer": [0],
            },
        )
        sub_all = SubQuiver(q_full, [0, 1])
        assert sub_all.free_hypers == 3
        assert sub_all.hs_kwargs == q_full.hs_kwargs
        assert sub_all.get_quiver().free_hypers == 3
        assert sub_all.get_quiver().hs_kwargs == q_full.hs_kwargs

        sub_part = SubQuiver(q_full, [0])
        assert sub_part.free_hypers == 0
        assert sub_part.hs_kwargs["max_flux"] == 4

        qa = Quiver(
            ["U(1)"],
            [],
            hs_kwargs={
                "max_flux": 3,
                "decoupling_node": 0,
                "half_integer": [0],
            },
        )
        qb = Quiver(
            ["U(2)", "U(1)"],
            [(0, 1, 1)],
            hs_kwargs={"max_flux": 3, "half_integer": [1]},
        )
        q_packed = pack_disjoint_quivers([qa, qb])
        assert q_packed.hs_kwargs["max_flux"] == 3
        assert q_packed.hs_kwargs["decoupling_node"] == [0, 1]
        assert q_packed.hs_kwargs["half_integer"] == [0, 2]

        branches = [
            Quiver([], free_hypers=2),
            Quiver("(1)-[2]"),
            Quiver("(1)-[3]"),
        ]
        packed = pack_disjoint_quivers(branches)
        assert packed.dim_hb == 5
        assert packed.graph.graph["_empty_branch_free_hypers"] == [2]

        comps = packed.connected_components()
        assert len(comps) == 3
        assert sum(c.dim_hb for c in comps) == 5
        assert [c.free_hypers for c in comps] == [0, 0, 2]

        p_single = pack_disjoint_quivers(
            [Quiver([], free_hypers=3), Quiver("(1)-[2]")]
        )
        comps_single = p_single.connected_components()
        assert len(comps_single) == 2
        assert sum(c.dim_hb for c in comps_single) == 4

        p_nested = pack_disjoint_quivers([packed, Quiver([], free_hypers=4)])
        comps_nested = p_nested.connected_components()
        assert len(comps_nested) == 4
        assert sum(c.dim_hb for c in comps_nested) == 9

        p_empty = pack_disjoint_quivers(
            [Quiver([], free_hypers=2), Quiver([], free_hypers=3)]
        )
        comps_empty = p_empty.connected_components()
        assert len(comps_empty) == 2
        assert [c.free_hypers for c in comps_empty] == [2, 3]

    def test_subquiver_and_subtraction_input_validation(self) -> None:
        """Verify `TypeError` and `ValueError` guards on invalid inputs."""
        with pytest.raises(TypeError):
            mq.subquivers([1, 2])  # type: ignore[arg-type]
        with pytest.raises(TypeError):
            mq.available_subtractions(123)  # type: ignore[arg-type]

        tsu3 = mq.t_su(3)
        with pytest.raises(ValueError, match="Duplicate"):
            SubQuiver(tsu3, [0, 0, 1])
        with pytest.raises(ValueError, match="not present"):
            SubQuiver(tsu3, [99])

        assert list(SubQuiverIterator(Quiver("(1)"))) == []
        assert list(SubQuiverIterator(Quiver([]))) == []
        with pytest.raises(ValueError, match="min_nodes must be <= max_nodes"):
            SubQuiverIterator(tsu3, min_nodes=3, max_nodes=2)

        with pytest.raises(ValueError, match="non-empty"):
            pack_disjoint_quivers([])

        a2_aff = mq.affine_dynkin_quiver("A2")
        a2_k2 = mq.affine_dynkin_quiver("A2", k=2)
        with pytest.raises(ValueError, match="Insufficient rank"):
            QuiverSubtraction(a2_aff).apply_subtraction(
                {0: 0, 1: 1, 2: 2}, a2_k2, allow_bad_quivers=True
            )
        with pytest.raises(ValueError, match="not found"):
            QuiverSubtraction(a2_aff).apply_subtraction(
                {99: 0}, Quiver("(1)"), allow_bad_quivers=True
            )

        assert _unpack_edge_channels((2, 1, 3), 0, 1) == [(2, 1, 3)]
        with pytest.raises(ValueError, match="Malformed edge weight tuple"):
            _unpack_edge_channels((1, 2, 1, 1, 2, 1), 0, 1)
        with pytest.raises(ValueError, match="Malformed edge weight tuple"):
            _unpack_edge_channels((5,), 0, 1)
        with pytest.raises(
            ValueError, match="multiple channels with distinct charges"
        ):
            _unpack_edge_weight([(1, 1, 1), (1, 2, 1)], 0, 1)

        q_mc = Quiver([1, 1], [(0, 1, [(1, 1, 1), (1, 2, 1)])])
        adj = q_mc.adjacency_matrix()
        assert adj[0, 1] == 3 and adj[1, 0] == 2
        fig, ax = plt.subplots()
        q_mc.plot(ax=ax)
        plt.close(fig)


class TestSubtractionMatchAndListErgonomics:
    """Test `SubtractionMatch` and `SubtractionMatchList` container APIs."""

    def test_quiver_subtraction_matches_and_apply_forms(self) -> None:
        """Verify 3-tuple unpacking, lookup helpers, and `apply_subtraction`."""
        e8 = AffineDynkinQuivers.get("E8")
        sub_engine = QuiverSubtraction(e8)
        matches = sub_engine.find_subtractions(rank_limit=8)

        assert isinstance(matches, SubtractionMatchList)
        assert len(matches) > 0
        assert "E8^(1)" in matches.names
        assert "E8^(1)" in matches.by_name
        assert "e8" in matches.by_name
        assert "<table" in matches._repr_html_()

        m0 = matches[0]
        assert isinstance(m0, SubtractionMatch)
        assert isinstance(m0, tuple)
        assert len(m0) == 3

        name, subq, tmpl = m0
        assert name == m0.name
        assert subq is m0.subquiver
        assert tmpl is m0.template
        assert m0.mode == "subtract"
        assert m0.multiplicity == 1
        assert len(m0.nodes) == len(m0.mapping)

        res_apply = m0.apply()
        res_legacy = sub_engine.apply_subtraction(subq, tmpl)
        res_match = sub_engine.apply_subtraction(m0)
        res_index = sub_engine.apply_subtraction(0, rank_limit=8)
        res_str = sub_engine.apply_subtraction("e8", rank_limit=8)
        res_dict = sub_engine.apply_subtraction(m0.mapping, tmpl)

        assert res_apply.is_isomorphic(res_legacy)
        assert res_match.is_isomorphic(res_legacy)
        assert res_index.is_isomorphic(res_legacy)
        assert res_str.is_isomorphic(res_legacy)
        assert res_dict.is_isomorphic(res_legacy)

        filtered = matches.filter("e8")
        assert isinstance(filtered, SubtractionMatchList)
        assert len(filtered) == 1
        all_applied = filtered.apply_all()
        assert len(all_applied) == 1
        assert isinstance(all_applied[0], Quiver)
        assert all_applied[0].is_isomorphic(res_legacy)

        d4 = Quiver.affine("D4")
        subs = d4.available_subtractions(rank_limit=4)
        assert isinstance(subs, SubtractionMatchList)
        assert len(subs) > 0
        assert d4.subtract("d4", rank_limit=4).is_isomorphic(subs[0].apply())
        assert d4.subtract(0, rank_limit=4).is_isomorphic(subs[0].apply())
        assert d4.subtract(subs[0]).is_isomorphic(subs[0].apply())

        all_subq = d4.subquivers(k=3, connected=True)
        assert all(
            isinstance(sq, SubQuiver) and isinstance(sq, Quiver)
            for sq in all_subq
        )

    def test_match_list_indexing_affine_disambiguation_and_warn_flag(
        self,
    ) -> None:
        """Verify affine vs finite filtering, summaries, and `warn=False`."""
        e6_k2 = mq.affine_dynkin_quiver("E6", k=2)
        defs_hb = e6_k2.available_deformations(check_hb=True)
        defs_all = e6_k2.available_deformations(check_hb=False)

        assert "D5" in defs_hb
        assert "E6^(1)" not in defs_hb
        assert "E6^(1)" in defs_all
        assert "NONEXISTENT_SLICE" not in defs_hb

        with pytest.raises(KeyError):
            _ = defs_hb["NONEXISTENT_SLICE"]

        d5_match = defs_hb["D5"]
        assert d5_match.transition == "D5"
        assert d5_match.multiplicity == 2
        assert d5_match.delta_cb == 12
        assert d5_match.delta_hb == 0
        assert int(d5_match.quiver.dim_cb) == 11
        assert "D5 (x2)" in d5_match.summary()
        assert "[0]" in defs_hb.summary() and "D5 (x2)" in defs_hb.summary()

        only_e6_finite = defs_all.filter("E6")
        only_e6_affine = defs_all.filter("E6^(1)")
        assert all(m.transition == "E6" for m in only_e6_finite)
        assert all(m.transition == "E6^(1)" for m in only_e6_affine)
        assert len(only_e6_finite) == 6
        assert len(defs_hb.filter("E6")) == 3
        assert len(only_e6_affine) >= 1

        sliced = defs_hb[:2]
        assert len(sliced) == 2
        assert len(sliced.results) == 2
        assert len(sliced.quivers) == 2
        assert isinstance(defs_hb.by_transition, dict)

        tmpl = mq.affine_dynkin_quiver("A2")
        sub_q = SubQuiver(tmpl, [0, 1, 2])
        m_aff = SubtractionMatch(
            ("A2^(1)", sub_q, tmpl, 1, Quiver([1], [])),
            mode="deform",
        )
        mlist = SubtractionMatchList([m_aff])
        assert "A2" in mlist
        assert mlist["A2"] is m_aff
        assert list(mlist.filter("A2")) == [m_aff]

        q_bad = Quiver(["U(3)", "[U(4)]"], [(0, 1, 1)])
        q_def = Quiver([2, 2], [(0, 1, 2)])
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            mq.available_subtractions(q_bad, allow_bad_quivers=True, warn=False)
            mq.available_deformations(q_bad, warn=False)
            mq.available_quotients(q_bad, warn=False)
            q_bad.available_subtractions(allow_bad_quivers=True, warn=False)
            q_bad.available_deformations(warn=False)
            q_bad.available_quotients(warn=False)
            q_def.deform("SU(2)", warn=False)
        mq_warns = [w for w in caught if issubclass(w.category, MqtoolsWarning)]
        assert mq_warns == []


class TestUnframingAndSubgraphHyperedgeGuards:
    """Test Crawley--Boevey unframing guards and hyperedge subgraph matching."""

    def test_nsl_unframe_attaches_u1_as_long_root_preserving_hs(self) -> None:
        """Verify `unframe()` attaches `U(1)` as a long root on NSL quivers."""
        cg2_framed = Quiver(
            [QuiverNode(1, is_flavor=True), 1, 1],
            [(0, 1, 1), (1, 2, (1, 1, 3))],
        )
        cg2_unframed = cg2_framed.unframe()
        assert cg2_unframed.status == "Good"
        assert int(cg2_unframed.dim_cb) == int(cg2_framed.dim_cb)
        assert str(cg2_unframed.coulomb_hs(order=3)) == str(
            cg2_framed.coulomb_hs(order=3)
        )

        ac2_framed = Quiver(
            [
                QuiverNode(1, is_flavor=True),
                1,
                1,
                QuiverNode(1, is_flavor=True),
            ],
            [(0, 1, 1), (1, 2, (1, 1, 2)), (2, 3, 1)],
        )
        ac2_unframed = ac2_framed.unframe()
        assert ac2_unframed.status == "Good"
        assert int(ac2_unframed.dim_cb) == int(ac2_framed.dim_cb)
        assert str(ac2_unframed.coulomb_hs(order=3)) == str(
            ac2_framed.coulomb_hs(order=3)
        )

    def test_unframe_rejects_non_unitary_and_preserves_hyperedges(self) -> None:
        """Verify `unframe()` rejects non-unitary framing and keeps edges."""
        with pytest.raises(ValueError, match="only to unitary quivers"):
            mq.t_so_even(6).unframe()

        q_su_framed = Quiver("SU(2)-[4]")
        with pytest.raises(
            ValueError, match=r"requires at least one unitary U\(N\)"
        ):
            q_su_framed.unframe()

        q_mixed_flav = Quiver(
            [
                QuiverNode(2, algebra="U"),
                QuiverNode(2, algebra="SO", is_flavor=True),
            ],
            [(0, 1, 1)],
        )
        with pytest.raises(ValueError, match="only to unitary quivers"):
            q_mixed_flav.unframe()

        decoupled_os = mq.t_so_even(4).unframe(decouple_node=2)
        assert not decoupled_os.nodes[2].is_flavor
        assert decoupled_os.nodes[2].algebra == "SO"

        q_hyp = Quiver(
            [QuiverNode(2, is_flavor=True), 2, 2, 2],
            [(0, 1, 1)],
        )
        q_hyp.add_hyperedge([1, 2, 3], multiplicity=1, matter="full")
        unframed_hyp = q_hyp.unframe()
        assert len(unframed_hyp.hyperedges) == 1
        assert unframed_hyp.hyperedges[0]["nodes"] == (0, 1, 2)

    def test_deformation_dispatch_preserves_non_u_and_remaps_indices(
        self,
    ) -> None:
        """Verify non-unitary framed skip and automatic index remapping."""
        q_su = Quiver("SU(2)-[4]")
        assert q_su.available_subtractions().transitions == []

        q_framed = Quiver(
            [
                QuiverNode(2, is_flavor=True),
                2,
                2,
                QuiverNode(2, is_flavor=True),
            ],
            [(0, 1, 1), (1, 2, 1), (2, 3, 1)],
        )
        res_fi = q_framed.deform(fi_nodes=[1, 2])
        assert res_fi is not None
        assert res_fi.status == "Good"
        assert int(res_fi.dim_hb) == int(q_framed.dim_hb)

        a2_fin = mq.dynkin_quiver("A2")
        sub_mapped = q_framed.subtract(template=a2_fin, mapping={1: 0, 2: 1})
        assert sub_mapped.status == "Good"
        assert int(sub_mapped.dim_cb) == 3

        with pytest.raises(ValueError, match="flavor node"):
            q_framed.subtract(template=a2_fin, mapping={0: 0, 1: 1})

    def test_subtraction_rejects_hyperedge_nodes_and_self_loops(self) -> None:
        """Verify subtraction rejects hyperedge-incident and self-loop nodes."""
        q = Quiver(
            [2, 2, 2],
            [(0, 1, 1), (1, 2, 1)],
            hyperedges=[
                {
                    "nodes": (0, 1, 2),
                    "charges": (1, -2, 1),
                    "mult": 1,
                    "matter": "full",
                }
            ],
        )
        sub = QuiverSubtraction(q)
        assert sub.find_subtractions() == []

        a1 = mq.dynkin_quiver("A1")
        with pytest.raises(ValueError, match="hyperedge"):
            sub.apply_subtraction({0: 0}, template=a1)

        q_loop = (
            Quiver(
                [1, 1, 2, 4],
                [(0, 1, 1), (1, 2, 1), (0, 2, 1), (2, 2, 1), (2, 3, 1)],
            )
            .frame(3)
            .unframe()
        )
        with pytest.raises(ValueError, match="self-loop"):
            QuiverSubtraction(q_loop).apply_subtraction(
                {0: 0, 1: 1, 2: 2},
                mq.affine_dynkin_quiver("A2"),
                allow_bad_quivers=True,
            )

    def test_subtraction_allows_disjoint_spectator_hyperedge(self) -> None:
        """Verify disjoint spectator hyperedges do not block subtractions."""
        q = Quiver(
            [2, 2, 2, 2, 4, "SO(4)", "USp(2)"],
            [(0, 4, 1), (1, 4, 1), (2, 4, 1), (3, 4, 1)],
            hyperedges=[
                {
                    "nodes": (5, 6),
                    "mult": 4,
                    "matter": "half",
                }
            ],
        )
        sub = QuiverSubtraction(q)
        avail = sub.find_subtractions(
            keep_connected=False, allow_bad_quivers=True
        )
        assert len(avail) > 0
        for item in avail:
            sub_q = item[1] if isinstance(item, tuple) else item
            node_set = set(getattr(sub_q, "node_indices", ()))
            assert node_set.isdisjoint({5, 6})


class TestKraftProcesiQuiverSubtraction:
    """Test Kraft--Procesi and Cabrera--Hanany quiver subtraction physics."""

    def test_kp_affine_subtractions_and_explicit_quiver_template(self) -> None:
        """Verify affine slices, explicit templates, and unframing."""
        q_su8_su2 = mq.star_quiver([[1, 1, 1, 1], [1, 1, 1, 1], [2, 1, 1]])
        e7_aff = mq.affine_dynkin_quiver("E7")
        a1_aff = mq.affine_dynkin_quiver("A1")

        matches = mq.available_subtractions(q_su8_su2)
        assert matches.transitions == ["E6^(1)", "E7^(1)"]

        leaf_a1 = q_su8_su2.subtract(e7_aff)
        assert int(leaf_a1.dim_cb) == 1
        assert not leaf_a1.is_isomorphic(a1_aff, include_rebalancing=True)
        assert leaf_a1.is_isomorphic(a1_aff, include_rebalancing=False)
        assert leaf_a1.reset_rebalancing().is_isomorphic(a1_aff)

        leaf_top = mq.subtract_quiver(leaf_a1, "A1^(1)")
        assert int(leaf_top.dim_cb) == 0
        assert mq.available_subtractions(leaf_top).transitions == []

        framed = Quiver("[1]-(2)-(2)-[1]")
        assert framed.available_subtractions().transitions == ["A2^(1)"]

    def test_nsl_rebalancing_attaches_long_root_u1(self) -> None:
        """Verify NSL rebalancing connects long `U(1)` via `(diff, 1, k_i)`."""
        q_d4_nsl = Quiver(
            [1, 1, 1, 1, 3, 2, 1],
            [
                (0, 4, 1),
                (1, 4, 1),
                (2, 4, 1),
                (3, 4, 1),
                (4, 5, (1, 2, 1)),
                (5, 6, 1),
            ],
        )
        res = q_d4_nsl.subtract("D4^(1)")
        assert res.status == "Good"
        assert int(q_d4_nsl.dim_cb - res.dim_cb) == 5
        assert res.edges == [
            (0, 1, (1, 2, 1)),
            (1, 2, 1),
            (1, 3, (2, 1, 2)),
        ]

        q_d4_del = Quiver(
            [1, 1, 1, 1, 2, 2, 1, 1],
            [
                (0, 4, 1),
                (1, 4, 1),
                (2, 4, 1),
                (3, 4, 1),
                (4, 5, (1, 2, 1)),
                (5, 6, 1),
                (5, 7, 1),
            ],
        )
        res_del = q_d4_del.subtract("D4^(1)")
        assert res_del.status == "Good"
        assert int(q_d4_del.dim_cb - res_del.dim_cb) == 5
        assert res_del.edges == [
            (0, 1, 1),
            (0, 2, 1),
            (0, 3, (2, 1, 2)),
        ]

        q_c3 = Quiver(
            [QuiverNode(1, is_flavor=True), 2, 3, 4, 2],
            [(0, 1, 1), (1, 2, 1), (2, 3, (1, 1, 2)), (3, 4, 1)],
        )
        res_c3 = q_c3.subtract("C3^(1)")
        assert res_c3.status == "Good"
        assert int(res_c3.dim_cb) == 8
        assert str(res_c3.coulomb_hs(order=2)) == "1 + 52*t + 1053*t**2"

    def test_two_rebalancing_u1_kleinian_slice_and_bad_quiver_guards(
        self,
    ) -> None:
        """Verify Kleinian slices across rebalancing `U(1)`s and bad guards."""
        q_two_reb = Quiver(
            [
                QuiverNode(1, is_rebalancing=True),
                QuiverNode(1, is_rebalancing=True),
            ],
            [(0, 1, 3)],
        )
        subs = mq.available_subtractions(q_two_reb, include_kleinian=True)
        assert subs.transitions == ["A2"]
        leaf = mq.subtract_quiver(q_two_reb, "A2", include_kleinian=True)
        assert int(leaf.dim_cb) == 0

        q_klein = Quiver("(1) === (1)")
        assert mq.available_subtractions(q_klein) == []
        matches_k = mq.available_subtractions(q_klein, include_kleinian=True)
        assert [m.name for m in matches_k] == ["A2"]
        res_k = mq.subtract_quiver(q_klein, "A2", include_kleinian=True)
        assert (
            res_k.n == 0 and int(res_k.dim_cb) == 0 and res_k.status == "Good"
        )

        decoupled_u1 = Quiver([1], [])
        assert decoupled_u1.status == "Bad"

        bad_q = Quiver("[2]-(2)")
        assert bad_q.status == "Bad"
        assert bad_q.available_subtractions().transitions == []
        assert len(bad_q.available_subtractions(allow_bad_quivers=True)) >= 1
        with pytest.raises(ValueError, match="allow_bad_quivers=True"):
            bad_q.subtract("A1^(1)")
        assert bad_q.subtract("A1^(1)", allow_bad_quivers=True).n == 1

    def test_zero_deficit_subtraction_and_auto_scaled_rank_limit(self) -> None:
        """Verify zero-deficit deletion and automatic `rank_limit` scaling."""
        d4_k2 = mq.affine_dynkin_quiver("D4", k=2)
        assert int(d4_k2.dim_cb) == 11
        step1 = d4_k2.subtract("D4^(1)")
        assert not any(nd.is_rebalancing for nd in step1.nodes)
        assert step1.status == "Good"
        assert step1.is_isomorphic(mq.affine_dynkin_quiver("D4"))
        assert int(step1.dim_cb) == 5
        step2 = step1.subtract("D4^(1)")
        assert step2.n == 0
        assert int(step2.dim_cb) == 0
        assert step2.status == "Good"

        os_d3 = Quiver(
            [QuiverNode(rank=1, algebra="USp")]
            + [QuiverNode(rank=1, algebra="SO") for _ in range(3)],
            [(0, 1, 1), (0, 2, 1), (0, 3, 1)],
            graph_type="OS",
        )
        os_zero = os_d3.subtract(os_d3)
        assert os_zero.n == 0
        assert int(os_zero.dim_cb) == 0

        q_su13 = mq.t_su(13)
        subs = q_su13.available_subtractions(include_kleinian=True)
        assert "A12" in subs.transitions

        a12_aff = mq.affine_dynkin_quiver("A12")
        assert a12_aff.available_subtractions().transitions == ["A12^(1)"]

    def test_orthosymplectic_defining_dimension_and_usp2_rebalancing(
        self,
    ) -> None:
        """Verify OS defining-dimension subtraction and `USp(2)` weights."""
        d5_os_star = mq.star_quiver([[3, 3]] * 5, "SO_even")
        assert d5_os_star.available_subtractions().transitions == []

        os_d3 = Quiver(
            [QuiverNode(rank=1, algebra="USp")]
            + [QuiverNode(rank=1, algebra="SO") for _ in range(3)],
            [(0, 1, 1), (0, 2, 1), (0, 3, 1)],
            graph_type="OS",
        )
        q_usp4 = Quiver(
            [QuiverNode(rank=2, algebra="USp")]
            + [QuiverNode(rank=1, algebra="SO") for _ in range(6)],
            [(0, i, 1) for i in range(1, 7)],
            graph_type="OS",
        )
        res_d3 = mq.subtract_quiver(q_usp4, os_d3)
        assert res_d3.graph_type == "OS"
        assert res_d3.status == "Good"
        assert int(q_usp4.dim_cb - res_d3.dim_cb) == 3
        reb = res_d3.nodes[-1]
        assert reb.algebra == "USp"
        assert reb.N == 2
        assert reb.is_rebalancing

        os_d4 = Quiver(
            [QuiverNode(rank=1, algebra="USp")]
            + [QuiverNode(rank=1, algebra="SO") for _ in range(4)],
            [(0, 1, 1), (0, 2, 1), (0, 3, 1), (0, 4, 1)],
            graph_type="OS",
        )
        os_parent = Quiver(
            [QuiverNode(rank=1, algebra="USp")]
            + [QuiverNode(rank=1, algebra="SO") for _ in range(4)]
            + [
                QuiverNode(rank=2, algebra="USp"),
                QuiverNode(rank=5, algebra="SO", is_flavor=True),
            ],
            [(0, 1, 1), (0, 2, 1), (0, 3, 1), (0, 4, 1), (4, 5, 1), (5, 6, 1)],
            graph_type="OS",
        )
        res_os = os_parent.subtract(os_d4)
        assert res_os.status == "Good"
        assert int(os_parent.dim_cb - res_os.dim_cb) == 4
        reb_idx = res_os.n - 1
        assert res_os.nodes[reb_idx].algebra == "USp"
        assert res_os.nodes[reb_idx].is_rebalancing
        reb_weights = [w for u, v, w in res_os.edges if reb_idx in (u, v)]
        assert reb_weights == [2]

        tmpl = Quiver(
            ["SO(3)", "USp(2)", "SO(3)"],
            [(0, 1, 2), (1, 2, 2)],
            graph_type="OS",
        )
        parent = Quiver(
            ["SO(5)", "USp(4)", "SO(5)", "[USp(4)]"],
            [(0, 1, 2), (1, 2, 2), (1, 3, 1)],
            graph_type="OS",
        )
        res = parent.subtract(tmpl, allow_bad_quivers=True)
        assert [nd.label for nd in res.nodes] == [
            "SO(2)",
            "USp(2)",
            "SO(2)",
            "[USp(4)]",
            "USp(2)",
        ]

        parent_exact = Quiver(
            ["Spin(3)", "USp(4)", "SO(3)", "[USp(6)]"],
            [(0, 1, 2), (1, 2, 2), (1, 3, 1)],
            graph_type="OS",
        )
        res_exact = parent_exact.subtract(tmpl, allow_bad_quivers=True)
        assert [nd.label for nd in res_exact.nodes] == [
            "USp(2)",
            "[USp(6)]",
            "USp(2)",
        ]

        q_quot = Quiver(
            ["SO(3)", "USp(4)", "[SO(6)]"],
            [(0, 1, 1), (1, 2, 1)],
            graph_type="OS",
        )
        t_quot = Quiver(["SO(3)"], [], graph_type="OS")
        res_q = mq.OrthosymplecticQuotientSubtraction(q_quot).apply_subtraction(
            {0: 0}, template=t_quot
        )
        assert all(nd.N > 0 for nd in res_q.nodes)
        assert [nd.label for nd in res_q.nodes] == [
            "USp(4)",
            "[SO(6)]",
            "USp(2)",
        ]

        q_odd_diff = Quiver(
            ["SO(7)", "USp(2)", "[SO(6)]"],
            [(0, 1, 1), (1, 2, 1)],
            graph_type="OS",
        )
        t_so7 = Quiver(["SO(7)"], [], graph_type="OS")
        with pytest.warns(MqtoolsWarning, match="odd half-hypermultiplet"):
            res_odd = q_odd_diff.subtract(
                t_so7, mapping={0: 0}, allow_bad_quivers=True
            )
        assert res_odd.graph[0][2]["weight"] == 4
