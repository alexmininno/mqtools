"""Tests for hyperkaehler quiver quotients and Fayet--Iliopoulos deformations.

Covers unitary, classical (`USp`/`SO`), and orthosymplectic hyperkaehler
quiver quotient subtractions (external leg discovery, self-loop guards,
per-component lacing, multi-cone unions, and `USp(2)` rebalancing), together
with `QuiverDeformer` scaled template subtractions, multi-node and weighted
Fayet--Iliopoulos cascades, decoupled `free_hypers` accounting, tensor-loop
and hyperedge guards, `U(1)` traceless-adjoint cleanup, and search cutoffs.
"""

from __future__ import annotations

import warnings
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import pytest

import mqtools as mq
from mqtools import (
    AffineDynkinQuivers,
    ClassicalQuotientSubtraction,
    MqtoolsWarning,
    OrthosymplecticQuotientSubtraction,
    Quiver,
    QuiverDeformer,
    QuiverNode,
    SubtractionMatch,
    SubtractionMatchList,
    UnitaryQuotientSubtraction,
    t_so_even,
)
from mqtools.deformation.base import pack_disjoint_quivers
from mqtools.deformation.quotient import BaseQuotientSubtraction


def _parity_anomaly_warnings(quiver: Quiver) -> list[str]:
    """Collect parity-anomaly `MqtoolsWarning` messages from `coulomb_hs`.

    Args:
        quiver (Quiver): Orthosymplectic or unitary quiver to inspect.

    Returns:
        list[str]: Recorded parity-anomaly warning messages.
    """
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        quiver.coulomb_hs(order=0, warn=True)
    return [
        str(w.message)
        for w in caught
        if issubclass(w.category, MqtoolsWarning)
        and "parity anomaly" in str(w.message).lower()
    ]


class TestQuotientErgonomicsAndValidation:
    """Test quotient engine discovery, convenience methods, and input guards."""

    def test_quotient_auto_templates_and_convenience_methods(self) -> None:
        """Verify auto-resolved templates and `apply_subtraction` forms."""
        e8 = AffineDynkinQuivers.get("E8")
        u_engine = UnitaryQuotientSubtraction(e8)

        matches = u_engine.find_subtractions(rank_limit=3)
        assert isinstance(matches, SubtractionMatchList)
        assert len(matches) > 0
        assert "SU(2)" in matches.names

        su2_matches = u_engine.find_subtractions("SU(2)", rank_limit=3)
        assert len(su2_matches) > 0
        m0 = su2_matches[0]
        assert len(m0) == 3
        name, subs, tmpl = m0
        assert name == "SU(2)"
        assert m0.mode == "quotient"

        # O_min(E_8) /// SU(2) has commutant E_7 (dim 133), dim_cb = 29 - 3 = 26
        # (arXiv:1909.00667, arXiv:2308.05853):
        res_legacy = u_engine.apply_subtraction(subs, tmpl)
        assert res_legacy.status == "Good"
        assert int(res_legacy.dim_cb) == 26
        assert str(res_legacy.coulomb_hs(order=1)) == "1 + 133*t"
        assert m0.apply().is_isomorphic(res_legacy)
        assert u_engine.apply_subtraction(m0).is_isomorphic(res_legacy)
        assert u_engine.apply_subtraction("SU(2)", rank_limit=3).is_isomorphic(
            res_legacy
        )
        assert u_engine.apply_subtraction(m0.mapping, tmpl).is_isomorphic(
            res_legacy
        )

        quots = e8.available_quotients(rank_limit=3)
        assert isinstance(quots, SubtractionMatchList)
        assert "SU(2)" in quots.names
        q_e8_su2 = e8.quotient("SU(2)", rank_limit=3)
        assert isinstance(q_e8_su2, Quiver)
        assert q_e8_su2.is_isomorphic(res_legacy)

        c_usp = ClassicalQuotientSubtraction(e8, subtraction_type="USp")
        usp_matches = c_usp.find_subtractions(rank_limit=3)
        assert isinstance(usp_matches, SubtractionMatchList)
        assert "USp(2)" in usp_matches.names

        c_so = ClassicalQuotientSubtraction(e8, subtraction_type="SO")
        so_matches = c_so.find_subtractions(rank_limit=3)
        assert isinstance(so_matches, SubtractionMatchList)
        assert so_matches.names == [
            "SO(2)",
            "SO(3)",
            "SO(4)",
            "SO(5)",
            "SO(6)",
        ]

        os_q = t_so_even(8)
        os_engine = OrthosymplecticQuotientSubtraction(
            os_q, rebalancing_mode="orthosymplectic", warn=False
        )
        assert os_engine.rebalancing_mode == "orthosymplectic"
        assert os_engine.warn is False
        os_matches = os_engine.find_subtractions(rank_limit=3)
        assert isinstance(os_matches, SubtractionMatchList)
        assert "SU(2)" in os_matches.names

        cat = mq.quotient_quivers(rank_limit=2, unique=True)
        cat_names = [n for n, _ in cat.items()]
        assert "USp(2)" in cat_names and "SO(3)" in cat_names
        assert "USp(4)" in cat_names and "SO(5)" in cat_names

        for cls_q in (
            BaseQuotientSubtraction,
            UnitaryQuotientSubtraction,
            OrthosymplecticQuotientSubtraction,
        ):
            assert "rebalancing_mode" in (cls_q.__doc__ or "")
            assert "warn" in (cls_q.__doc__ or "")
        assert "subtraction_type" in (
            ClassicalQuotientSubtraction.__doc__ or ""
        )

    def test_quotient_input_validation_and_disconnected_leg_scanning(
        self,
    ) -> None:
        """Verify input guards and 1-node disconnected leg discovery."""
        bad_none: Any = None
        bad_list: Any = [1]
        with pytest.raises(TypeError, match="Expected Quiver"):
            mq.deform_quiver(bad_none)
        with pytest.raises(TypeError, match="Expected Quiver"):
            mq.quotient_subtract(bad_list, "SU(2)")

        a2_aff = mq.affine_dynkin_quiver("A2")
        u_a2 = UnitaryQuotientSubtraction(a2_aff)
        t_u2 = Quiver("(2)")
        with pytest.raises(ValueError, match="Insufficient rank"):
            u_a2.apply_subtraction({0: 0}, template=t_u2)

        q_disc = pack_disjoint_quivers([Quiver([1], []), mq.t_su(3).unframe()])
        disc_matches = q_disc.available_quotients(
            templates=Quiver([1], []), allow_bad_quivers=True
        )
        assert [0] in [m.nodes for m in disc_matches]

    def test_self_loop_gauge_degree_and_excess_rank_quotient_guard(
        self,
    ) -> None:
        """Verify self-loops neither inflate leg degree nor match quotients."""
        q_plain = Quiver(
            [1, 2, 3, 2, 1],
            [(0, 1, 1), (1, 2, 1), (2, 3, 1), (3, 4, 1)],
        )
        q_loops = Quiver(
            [1, 2, 3, 2, 1],
            [
                (0, 1, 1),
                (1, 2, 1),
                (2, 3, 1),
                (3, 4, 1),
                (0, 0, 1),
                (2, 2, 1),
            ],
        )
        assert q_loops.status == "Good"
        assert [
            m.nodes for m in q_plain.available_quotients(templates="SU(3)")
        ] == [
            [0, 1, 2, 3, 4],
            [4, 3, 2, 1, 0],
        ]
        # Loop-bearing leaf 0 is excluded, whereas leaf 4 still traverses past
        # internal adjoint-loop node 2 with surviving rank 3 - 1 >= 1:
        assert [m.nodes for m in q_loops.available_quotients()] == [[4, 3, 2]]
        assert [
            m.nodes for m in q_loops.available_quotients(templates="SO(2)")
        ] == [[4]]

        q_excess_loop = Quiver(
            [5, 3, 2, 1, QuiverNode(rank=6, algebra="U", is_flavor=True)],
            [(0, 1, 1), (1, 2, 1), (2, 3, 1), (0, 4, 1), (0, 0, 1)],
        )
        uq = UnitaryQuotientSubtraction(q_excess_loop)
        matches = uq.find_subtractions()
        assert len(matches) == 1 and matches[0].name == "SU(2)"
        assert matches[0].nodes == [3, 2, 1]
        assert 0 not in matches[0].nodes
        assert len(matches[0][1]) == 1
        assert all(0 not in br.node_indices for br in matches[0][1])


class TestUnitaryAndClassicalQuotients:
    """Test unitary and classical (`USp`/`SO`) hyperkaehler quiver quotients."""

    def test_so_and_su_quotient_hilbert_series_and_nsl_rebalancing(
        self,
    ) -> None:
        """Verify Coulomb Hilbert series and NSL rebalancing under quotients."""
        f4 = mq.affine_dynkin_quiver("F4")
        e6 = mq.affine_dynkin_quiver("E6")
        e7 = mq.affine_dynkin_quiver("E7")
        e8 = mq.affine_dynkin_quiver("E8")

        f4_so2 = f4.quotient("SO(2)")
        assert f4_so2.status == "Good"
        assert int(f4_so2.dim_cb) == 7
        assert str(f4_so2.coulomb_hs(order=2)) == "1 + 21*t + 301*t**2"

        e7_so4 = e7.quotient("SO(4)")
        assert e7_so4.status == "Good"
        assert int(e7_so4.dim_cb) == 11
        assert str(e7_so4.coulomb_hs(order=1)) == "1 + 18*t"

        e8_so4 = e8.quotient("SO(4)")
        assert e8_so4.status == "Good"
        assert int(e8_so4.dim_cb) == 23
        assert str(e8_so4.coulomb_hs(order=1)) == "1 + 45*t"

        e6_so3 = e6.quotient("SO(3)")
        assert e6_so3.status == "Good"
        assert int(e6_so3.dim_cb) == 8
        assert str(e6_so3.coulomb_hs(order=2)) == "1 + 16*t + 207*t**2"

        f4_so3 = f4.quotient("SO(3)")
        assert f4_so3.status == "Good"
        assert int(f4_so3.dim_cb) == 5
        assert str(f4_so3.coulomb_hs(order=2)) == "1 + 8*t + 66*t**2"

        f4_su2 = f4.quotient("SU(2)")
        assert f4_su2.status == "Good"
        assert int(f4_su2.dim_cb) == 5
        assert str(f4_su2.coulomb_hs(order=2)) == "1 + 21*t + 216*t**2"

        q_so = Quiver([1, 2, 2], [(0, 1, 1), (1, 2, (1, 1, 2))])
        so_res = ClassicalQuotientSubtraction(
            q_so, subtraction_type="SO"
        ).apply_subtraction({0: 0}, template=Quiver([1], []))
        assert len(so_res.edges) >= 1
        assert all(
            not (isinstance(w, tuple) and w[1] == 2 and w[2] == 2)
            for _, _, w in so_res.edges
        )
        assert any(w == 1 for _, _, w in so_res.edges)

    def test_external_leg_exact_rank_long_root_and_loop_guards(self) -> None:
        """Verify quotient matching rejects short/non-exact legs and loops."""
        q_short_legs = Quiver(
            [1, 2, 2, 2, 1, 1],
            [
                (0, 1, 1),
                (1, 2, 1),
                (2, 3, 1),
                (3, 4, 1),
                (1, 5, (1, 1, 2)),
                (3, 5, (1, 1, 2)),
            ],
        )
        assert (
            q_short_legs.available_quotients(templates="SU(2)").transitions
            == []
        )

        f4 = mq.affine_dynkin_quiver("F4")
        assert len(f4.available_quotients(templates="SO(2)")) == 1
        assert len(f4.available_quotients(templates="SO(3)")) == 1

        e8 = mq.affine_dynkin_quiver("E8")
        assert len(e8.available_quotients(templates="USp(4)")) == 1
        assert len(e8.available_quotients(templates="SU(2)")) == 1
        assert len(e8.available_quotients(templates="SU(3)")) == 1
        assert len(e8.available_quotients(templates="SO(4)")) == 1

        e6 = mq.affine_dynkin_quiver("E6")
        assert len(e6.available_quotients(templates="SU(2)")) == 3
        e6_loop = e6.copy()
        e6_loop.add_matter(0, "adjoint", count=1)
        assert e6_loop.status == "Good"
        assert len(e6_loop.available_quotients(templates="SU(2)")) == 2

    def test_symmetric_union_branches_full_span_and_return_all(self) -> None:
        """Verify multi-branch unions, `keep_connected`, and full-leg span."""
        d4 = mq.affine_dynkin_quiver("D4")
        matches = d4.available_quotients(templates="SU(2)")
        assert len(matches) == 4
        for m in matches:
            branches = m.branches()
            assert len(branches) == 3
            assert m.delta_cb == 3
            assert all(int(b.dim_cb) == 2 for b in branches)

        d4_res = mq.quotient_subtract(d4, "SU(2)")
        assert d4_res.ncc == 3

        cones_by_name = d4.quotient("SU(2)", return_all=True)
        cones_by_idx = d4.quotient(0, return_all=True)
        assert isinstance(cones_by_name, list) and len(cones_by_name) == 3
        assert isinstance(cones_by_idx, list) and len(cones_by_idx) == 3
        assert all(c.ncc == 1 for c in cones_by_name)

        e8 = mq.affine_dynkin_quiver("E8")
        m_su4 = e8.available_quotients(templates="SU(4)")[0]
        cones = m_su4.branches()
        assert len(cones) == 2
        assert m_su4.delta_cb == 15
        assert [int(c.dim_cb) for c in cones] == [14, 14]
        assert e8.quotient("SU(4)").ncc == 2

        conn_only = e8.available_quotients(rank_limit=5, keep_connected=True)
        assert conn_only.transitions == ["SU(2)", "SU(3)"]
        assert "SU(4)" not in conn_only.transitions
        assert all(
            len(m.branches()) == 1 and m.apply().ncc == 1 for m in conn_only
        )
        assert (
            BaseQuotientSubtraction(e8).find_subtractions(
                templates="SU(4)", keep_connected=True
            )
            == []
        )

        e6 = mq.affine_dynkin_quiver("E6")
        e6_conn = e6.available_quotients(keep_connected=True)
        assert e6_conn.transitions == ["SU(2)", "SU(2)", "SU(2)"]
        for m_e6 in e6_conn:
            res_e6 = m_e6.apply()
            assert res_e6.status == "Good"
            assert res_e6.ncc == 1
            assert int(res_e6.dim_cb) == 8
            assert int(e6.dim_cb - res_e6.dim_cb) == 3
            assert str(res_e6.coulomb_hs(order=1)) == "1 + 35*t"
        assert (
            len(
                BaseQuotientSubtraction(e6).find_subtractions(
                    templates="SU(2)", keep_connected=True
                )
            )
            == 3
        )

        su2_chain = Quiver("(1)-(2)-(1)")
        full_q = su2_chain.quotient("SU(2)")
        assert int(full_q.dim_cb) == 0

        custom_su2 = Quiver("(1)-(2)-(1)")
        e8_from_custom = mq.quotient_subtract(e8, custom_su2)
        assert int(e8.dim_cb - e8_from_custom.dim_cb) == 3

        q_b1 = Quiver("(1)=2=(1)", free_hypers=2)
        q_b2 = Quiver(
            [2, 2, 2],
            [(0, 1, 1), (1, 2, 1)],
            hyperedges=[{"nodes": (0, 1, 2), "charges": (1, 1, 1), "mult": 1}],
            free_hypers=1,
        )
        packed = pack_disjoint_quivers([q_b1, q_b2])
        assert packed.free_hypers == 3
        assert packed.graph.graph["hyperedges"][0]["nodes"] == (2, 3, 4)
        comps = packed.connected_components()
        assert [c.free_hypers for c in comps] == [2, 1]

    def test_classical_quotient_staircase_aliases_and_mixed_dispatch(
        self,
    ) -> None:
        """Verify `SO` staircase matches, type aliases, and mixed dispatch."""
        tsu4 = mq.t_su(4)
        so2_matches = mq.available_quotients(tsu4, templates="SO(2)")
        assert len(so2_matches) == 1
        assert so2_matches[0].nodes == [0]
        assert so2_matches[0].apply().status == "Good"

        so_all = mq.available_quotients(tsu4, algebra="SO")
        assert so_all.transitions == ["SO(2)", "SO(3)", "SO(4)"]
        assert all(m.apply().status == "Good" for m in so_all)

        hd_tsu2 = mq.hasse_diagram("[2]-(1)", quotients=True)
        assert hd_tsu2.edges[0][2]["style"] == "both"

        e8 = mq.affine_dynkin_quiver("E8")
        for alias in ("usp", "USp", "Sp", "C", "USp(4)", "C2"):
            eng_u = ClassicalQuotientSubtraction(e8, subtraction_type=alias)
            assert eng_u.subtraction_type == "USp"
            assert eng_u.target_graph_type == "D"
            res_u = eng_u.find_subtractions(rank_limit=2)[1].apply()
            assert res_u.status == "Good"
            assert int(e8.dim_cb - res_u.dim_cb) == 10

        for alias in ("so", "SO", "B", "D", "SO(4)", "B2", "D3"):
            eng_s = ClassicalQuotientSubtraction(e8, subtraction_type=alias)
            assert eng_s.subtraction_type == "SO"
            assert eng_s.target_graph_type == "C"

        with pytest.raises(ValueError, match="subtraction_type"):
            ClassicalQuotientSubtraction(e8, subtraction_type="INVALID")

        default_eng = ClassicalQuotientSubtraction(e8)
        usp4_res = default_eng.apply_subtraction("USp(4)")
        assert usp4_res.graph_type == "D"
        assert usp4_res.status == "Good"
        assert int(e8.dim_cb - usp4_res.dim_cb) == 10

        e8_usp4 = e8.quotient("USp(4)")
        assert e8_usp4.graph_type == "D"
        assert int(e8_usp4.dim_cb) == 19

        e6_aff = mq.affine_dynkin_quiver("E6")
        e6_so3 = mq.quotient_subtract(e6_aff, "SO(3)")
        assert e6_so3.graph_type == "C"
        assert e6_so3.status == "Good"
        assert any(
            isinstance(w, tuple) and sorted(w[1:]) == [1, 2]
            for _, _, w in e6_so3.edges
        )

        mixed = mq.available_quotients(
            e8, algebra=["SU", "USp", "SO"], rank_limit=2
        )
        assert {"SU(2)", "USp(4)", "SO(5)"}.issubset(set(mixed.transitions))


class TestOrthosymplecticQuotients:
    """Test orthosymplectic quiver quotients and `USp(2)` rebalancing."""

    def test_orthosymplectic_flavor_rejection_and_framing_preservation(
        self,
    ) -> None:
        """Verify flavor-neighbor rejection, `[SO(8)]` retention, and parity."""
        assert mq.available_quotients(mq.t_so_even(6)).transitions == []
        assert mq.available_quotients(
            mq.t_so_even(8), rank_limit=3
        ).transitions == ["SU(2)"]
        assert (
            mq.available_quotients(
                mq.t_so_even(10), templates="G2"
            ).transitions
            == []
        )
        assert (
            mq.available_quotients(
                mq.t_so_even(12), templates="SO(7)"
            ).transitions
            == []
        )

        expected_quots = {
            8: ["SU(2)"],
            10: ["SU(2)", "SU(3)"],
            12: ["SU(2)", "SU(3)", "G2"],
        }
        for n_val, exp_names in expected_quots.items():
            q_parent = mq.t_so_even(n_val)
            quots_n = mq.available_quotients(q_parent)
            assert quots_n.transitions == exp_names
            for m in quots_n:
                q_child = m.apply()
                assert int(q_parent.dim_cb - q_child.dim_cb) == mq.dim_of(
                    m.name
                )

        t_so8 = mq.t_so_even(8)
        t_so8_q = t_so8.quotient("SU(2)")
        assert t_so8_q.graph_type == "OS"
        assert any(n.is_flavor and n.algebra == "SO" for n in t_so8_q.nodes)
        assert int(t_so8.dim_cb - t_so8_q.dim_cb) == 3

        odd_so = Quiver(
            [
                QuiverNode(algebra="SO", N=3),
                QuiverNode(algebra="USp", N=2),
                QuiverNode(algebra="SO", N=4),
            ],
            [(0, 1, 1), (1, 2, 1)],
            graph_type="OS",
        )
        assert odd_so.available_quotients().transitions == []

    def test_orthosymplectic_junction_guards_and_usp2_rebalancing_hs(
        self,
    ) -> None:
        """Verify OS junction bounds, `C_1` `USp(2)` weights, and Coulomb HS."""
        os_e6 = mq.star_quiver([[1] * 5, [1] * 5, [3, 1, 1]], "USp")
        assert os_e6.available_quotients().transitions == ["SU(2)", "SU(2)"]

        os_e7 = mq.star_quiver([[1] * 6, [1] * 6, [3, 1, 1, 1]], "SO_even")
        assert os_e7.available_quotients(templates="SU(2)").transitions == [
            "SU(2)",
            "SU(2)",
        ]
        assert os_e7.available_quotients(templates="SU(3)").transitions == [
            "SU(3)",
            "SU(3)",
        ]

        os_nmin_a5 = os_e6.quotient("SU(2)")
        matches = os_nmin_a5.available_quotients(templates="SU(2)")
        assert len(matches) == 1

        branches = matches[0].branches()
        assert len(branches) == 2
        assert all(b.status == "Good" and int(b.dim_cb) == 5 for b in branches)
        hs_set = {str(b.coulomb_hs(order=2)) for b in branches}
        assert hs_set == {
            "1 + 15*t + 119*t**2",
            "1 + 16*t + 132*t**2",
        }

        t = mq.symbols("t")
        e8_os = mq.star_quiver([[1] * 8, [1] * 8, [5, 3]], "SO_even")
        res_su2 = e8_os.quotient("SU(2)")
        res_su3 = e8_os.quotient("SU(3)")
        res_g2 = e8_os.quotient("G2")
        assert res_su2.graph_type == "OS"
        assert int(e8_os.dim_cb - res_su2.dim_cb) == 3
        assert int(e8_os.dim_cb - res_su3.dim_cb) == 8
        assert res_g2.ncc == 2 and res_g2.status == "Good"

        cones = e8_os.quotient("G2", return_all=True)
        assert isinstance(cones, list) and len(cones) == 2
        for cone in cones:
            assert cone.status == "Good"
            assert int(e8_os.dim_cb - cone.dim_cb) == 14

        g2_hs_set = {cone.coulomb_hs(order=2).expr for cone in cones}
        assert g2_hs_set == {
            1 + 52 * t + 1403 * t**2,
            1 + 52 * t + 1377 * t**2,
        }

    def test_quotient_framed_unitary_and_implicit_os_detection(self) -> None:
        """Verify direct framed unframing and implicit OS family detection."""
        q_d5_fr = Quiver(
            ["U(1)", "U(2)", "U(2)", "U(1)", "[U(1)]", "[U(1)]"],
            [(0, 1, 1), (1, 2, 1), (2, 3, 1), (1, 4, 1), (2, 5, 1)],
        )
        u_fr = UnitaryQuotientSubtraction(q_d5_fr)
        matches_fr = u_fr.find_subtractions(templates="SU(2)")
        assert len(matches_fr) == 2
        res_fr = u_fr.apply_subtraction("SU(2)")
        assert isinstance(res_fr, Quiver)
        assert res_fr.status == "Good"
        assert not any(n.is_flavor for n in res_fr.nodes)
        assert int(res_fr.dim_cb) == 3

        os_e6_impl = mq.star_quiver([[1] * 5, [1] * 5, [3, 1, 1]], "USp")
        os_e6_impl.graph_type = "A"
        quots_auto = mq.available_quotients(os_e6_impl, rank_limit=2)
        assert quots_auto.transitions == ["SU(2)", "SU(2)"]
        assert all(m.template.graph_type == "OS" for m in quots_auto)
        assert OrthosymplecticQuotientSubtraction(
            os_e6_impl
        ).find_subtractions(rank_limit=2).transitions == ["SU(2)", "SU(2)"]

        q_os_u_fl = Quiver(
            [
                "SO(2)",
                "USp(2)",
                "SO(4)",
                "USp(4)",
                "SO(6)",
                "USp(6)",
                "[U(4)]",
            ],
            [
                (0, 1, 1),
                (1, 2, 1),
                (2, 3, 1),
                (3, 4, 1),
                (4, 5, 1),
                (5, 6, 1),
            ],
            graph_type="A",
        )
        os_u_eng = OrthosymplecticQuotientSubtraction(q_os_u_fl)
        assert os_u_eng.find_subtractions(rank_limit=3).transitions == [
            "SU(2)"
        ]
        res_os_u = os_u_eng.apply_subtraction("SU(2)", rank_limit=3)
        assert isinstance(res_os_u, Quiver)
        assert res_os_u.graph_type == "OS"
        assert any(n.is_flavor and n.algebra == "U" for n in res_os_u.nodes)

        tmpl_os_a = Quiver(["SO(2)"], [], graph_type="A")
        assert (
            BaseQuotientSubtraction(Quiver("(1)-(2)-(1)")).find_subtractions(
                templates=tmpl_os_a
            )
            == []
        )

    def test_quotient_staircase_cb_remnant_peak_and_os_ascending_guards(
        self,
    ) -> None:
        """Verify staircase, CB-remnant, peak-rank, and OS ascending guards."""
        d4 = mq.affine_dynkin_quiver("D4")
        assert (
            UnitaryQuotientSubtraction(d4).find_subtractions(
                templates=Quiver("(1)-(2)")
            )
            == []
        )

        q_os_over = Quiver(
            [
                "SO(2)",
                "USp(2)",
                "SO(4)",
                "USp(6)",
                "SO(2)",
                "SO(10)",
                "[USp(18)]",
            ],
            [
                (0, 1, 1),
                (1, 2, 1),
                (2, 3, 1),
                (3, 4, 1),
                (3, 5, 1),
                (5, 6, 1),
            ],
            graph_type="OS",
        )
        assert q_os_over.status == "Good"
        t_os3 = Quiver(
            ["SO(2)", "USp(2)", "SO(4)"],
            [(0, 1, 1), (1, 2, 1)],
            graph_type="OS",
        )
        assert (
            OrthosymplecticQuotientSubtraction(q_os_over).find_subtractions(
                templates=t_os3, allow_bad_quivers=True
            )
            == []
        )

        q_2fl = Quiver(
            ["U(1)", "U(2)", "U(3)", "[U(2)]", "[U(2)]"],
            [(0, 1, 1), (1, 2, 1), (2, 3, 1), (2, 4, 1)],
        )
        assert (
            len(
                ClassicalQuotientSubtraction(
                    q_2fl, subtraction_type="SO"
                ).find_subtractions(templates="SO(4)")
            )
            == 1
        )

        q_fl_w2 = Quiver(
            ["U(1)", "U(2)", "[U(2)]"],
            [(0, 1, 1), (1, 2, 2)],
        )
        assert (
            len(
                ClassicalQuotientSubtraction(
                    q_fl_w2, subtraction_type="SO"
                ).find_subtractions(templates="SO(3)")
            )
            == 1
        )

        q_int_fl = Quiver(
            ["[U(1)]", "U(1)", "U(1)", "[U(1)]"],
            [(0, 1, 1), (1, 2, 1), (2, 3, 1)],
        )
        assert (
            ClassicalQuotientSubtraction(
                q_int_fl, subtraction_type="SO"
            ).find_subtractions(templates=Quiver("(1)-(1)"))
            == []
        )

        q_non_cb = Quiver("(1)-(2)=2=(2)=2=(1)")
        assert q_non_cb.status == "Good"
        assert (
            q_non_cb.available_quotients(templates="SO(3)").transitions == []
        )

        q_over_peak = Quiver(
            ["U(1)", "U(3)", "U(3)", "U(3)"],
            [(0, 1, 1), (1, 2, 1), (1, 3, 1), (2, 3, 2)],
        )
        assert q_over_peak.status == "Good"
        assert (
            q_over_peak.available_quotients(templates="SU(2)").transitions
            == []
        )

    def test_quotient_abstract_base_bad_filter_and_keep_connected(
        self,
    ) -> None:
        """Verify base matching, negative-excess filter, and connectivity."""
        e8 = mq.affine_dynkin_quiver("E8")
        base_eng = BaseQuotientSubtraction(e8)
        base_matches = base_eng.find_subtractions(
            templates="SU(2)", allow_bad_quivers=False
        )
        assert len(base_matches) == 1
        with pytest.raises(NotImplementedError, match="rebalance"):
            base_eng.apply_subtraction("SU(2)")

        uq_ugly = UnitaryQuotientSubtraction(Quiver("(1)-(1)"))
        assert (
            uq_ugly.find_subtractions(
                templates=Quiver("(1)"), allow_bad_quivers=False
            )
            == []
        )
        assert (
            len(
                uq_ugly.find_subtractions(
                    templates=Quiver("(1)"), allow_bad_quivers=True
                )
            )
            == 2
        )

        conn_e8 = e8.available_quotients(rank_limit=5, keep_connected=True)
        assert "SU(2)" in conn_e8.transitions
        assert all(m.apply().ncc == 1 for m in conn_e8)

        full_su2 = Quiver("(1)-(2)-(1)").available_quotients(
            templates="SU(2)", keep_connected=True
        )
        assert len(full_su2) == 2

        u_e8 = UnitaryQuotientSubtraction(e8)
        res_idx0 = u_e8.apply_subtraction(0, rank_limit=2)
        assert isinstance(res_idx0, Quiver)
        assert res_idx0.is_isomorphic(e8.quotient("SU(2)"))
        bad_bool_target: Any = True
        with pytest.raises(ValueError, match="Template quiver"):
            u_e8.apply_subtraction(bad_bool_target)

    def test_quotient_rebalance_nsl_multichannel_and_os_global_forms(
        self,
    ) -> None:
        """Verify quotient rebalancing edge cases and input validations."""
        q_tot = pack_disjoint_quivers(
            [Quiver("(2)=3=(2)"), Quiver("(2)=2=(2)")]
        )
        res_tot = UnitaryQuotientSubtraction(q_tot).apply_subtraction(
            {0: 0, 1: 1}, template=Quiver("(2)-(2)")
        )
        assert isinstance(res_tot, Quiver)
        assert res_tot.n == 2 and res_tot.is_isomorphic(Quiver("(2)=2=(2)"))

        q_inc = Quiver(
            [1, 2, 2],
            [(0, 1, (1, 2, 1)), (1, 2, 1), (0, 2, 1)],
        )
        res_inc = UnitaryQuotientSubtraction(q_inc).apply_subtraction(
            {0: 0}, template=Quiver("(1)")
        )
        assert isinstance(res_inc, Quiver) and res_inc.n == 3
        assert [nd.rank for nd in res_inc.nodes] == [2, 2, 1]
        assert res_inc.nodes[2].is_rebalancing
        assert res_inc.edges == [(0, 1, 1), (0, 2, 1), (1, 2, 1)]

        q_frac = Quiver([1, 2, 2], [(0, 1, 1), (1, 2, (1, 5, 2))])
        res_frac = UnitaryQuotientSubtraction(q_frac).apply_subtraction(
            {1: 0}, template=Quiver("(1)")
        )
        assert isinstance(res_frac, Quiver)
        assert res_frac.graph[2][3]["weight"] == 2

        bad_types: tuple[Any, ...] = ("", "   ", 123)
        for bad_type in bad_types:
            with pytest.raises(ValueError, match="subtraction_type"):
                ClassicalQuotientSubtraction(q_frac, subtraction_type=bad_type)

        q_spec0 = Quiver(["U(1)", "U(2)", "U(1)"], [(0, 1, 2), (1, 2, 1)])
        res_usp_s0 = ClassicalQuotientSubtraction(
            q_spec0, subtraction_type="USp"
        ).apply_subtraction({2: 0}, template=Quiver("(1)"))
        assert isinstance(res_usp_s0, Quiver)
        assert [nd.rank for nd in res_usp_s0.nodes] == [1, 1, 1]
        assert res_usp_s0.edges == [(0, 1, 2), (0, 2, 2)]

        res_so_s0 = ClassicalQuotientSubtraction(
            q_spec0, subtraction_type="SO", target_graph_type="B"
        ).apply_subtraction({2: 0}, template=Quiver("(1)"))
        assert isinstance(res_so_s0, Quiver)
        assert res_so_s0.graph_type == "B"
        assert res_so_s0.edges == [(0, 1, (2, 1, 2))]

        q_dead0 = Quiver(
            ["U(2)", "U(2)", "U(2)", "U(1)"],
            [(0, 1, 3), (1, 2, 1), (2, 3, 1)],
        )
        res_dead0 = ClassicalQuotientSubtraction(
            q_dead0, subtraction_type="USp"
        ).apply_subtraction({0: 0, 1: 1}, template=Quiver("(2)-(2)"))
        assert isinstance(res_dead0, Quiver)
        assert [nd.rank for nd in res_dead0.nodes] == [1, 1, 1]

        r_rk1 = ClassicalQuotientSubtraction(
            Quiver([1, 1, 1], [(0, 1, 1), (1, 2, 1)]), subtraction_type="USp"
        ).apply_subtraction({0: 0}, template=Quiver("(1)"))
        assert [nd.label for nd in r_rk1.nodes] == ["U(1)", "U(1)"]
        assert r_rk1.edges == [(0, 1, 1)]

        r_rk2_u = ClassicalQuotientSubtraction(
            Quiver([1, 2, 1], [(0, 1, 1), (1, 2, 1)]), subtraction_type="USp"
        ).apply_subtraction({0: 0}, template=Quiver("(1)"))
        assert [nd.label for nd in r_rk2_u.nodes] == ["U(1)", "U(1)", "U(1)"]
        assert r_rk2_u.edges == [(0, 1, 1), (1, 2, 1)]

        r_rk2_s = ClassicalQuotientSubtraction(
            Quiver([1, 2, 1], [(0, 1, 1), (1, 2, 1)]), subtraction_type="SO"
        ).apply_subtraction({0: 0}, template=Quiver("(1)"))
        assert [nd.label for nd in r_rk2_s.nodes] == ["U(2)", "U(1)"]
        assert r_rk2_s.edges == [(0, 1, (1, 2, 1))]

        q_nsl_usp = Quiver([1, 2, 2], [(0, 1, 1), (1, 2, (1, 1, 2))])
        res_nsl_usp = ClassicalQuotientSubtraction(
            q_nsl_usp, subtraction_type="USp"
        ).apply_subtraction({0: 0}, template=Quiver("(1)"))
        assert isinstance(res_nsl_usp, Quiver)
        assert res_nsl_usp.edges == [(0, 1, (1, 1, 2)), (1, 2, (1, 2, 1))]

        q_mc = Quiver(
            [1, 2, 2],
            [(0, 1, 1), (1, 2, ((1, 1, 1), (1, 1, 2)))],
        )
        res_mc_u = ClassicalQuotientSubtraction(
            q_mc, subtraction_type="USp"
        ).apply_subtraction({0: 0}, template=Quiver("(1)"))
        res_mc_s = ClassicalQuotientSubtraction(
            q_mc, subtraction_type="SO"
        ).apply_subtraction({0: 0}, template=Quiver("(1)"))
        assert isinstance(res_mc_u, Quiver) and isinstance(res_mc_s, Quiver)
        assert res_mc_u.edges == [
            (0, 1, ((1, 1, 1), (1, 1, 2))),
            (1, 2, ((1, 1, 1), (1, 2, 1))),
        ]
        assert res_mc_s.edges == [(0, 1, ((1, 2, 1), (1, 1, 1)))]

        q_odd_os = Quiver(
            ["SO(5)", "USp(6)", "[SO(10)]"],
            [(0, 1, 1), (1, 2, 1)],
            graph_type="OS",
        )
        res_odd_os = OrthosymplecticQuotientSubtraction(
            q_odd_os
        ).apply_subtraction({0: 0}, template=Quiver(["SO(3)"], []))
        assert isinstance(res_odd_os, Quiver)
        assert res_odd_os.nodes[0].label == "SO(2)"
        assert res_odd_os.nodes[0].N == 2

        q_gf_os = Quiver(
            ["O-(6)", "Spin(2)", "USp(6)"],
            [(0, 2, 1), (1, 2, 1)],
            graph_type="OS",
        )
        res_gf_os = OrthosymplecticQuotientSubtraction(
            q_gf_os
        ).apply_subtraction(
            {0: 0, 1: 1},
            template=Quiver(["SO(2)", "SO(2)"], [], graph_type="OS"),
        )
        assert isinstance(res_gf_os, Quiver)
        assert res_gf_os.nodes[0].global_form == "O-"
        assert res_gf_os.nodes[0].discrete_theta == "-"
        assert res_gf_os.nodes[0].N == 4

        q_os_part = Quiver(
            ["SO(4)", "USp(6)", "[SO(10)]"],
            [(0, 1, 1), (1, 2, 1)],
            graph_type="OS",
        )
        res_os_part = OrthosymplecticQuotientSubtraction(
            q_os_part
        ).apply_subtraction(
            {0: 0, 1: 1},
            template=Quiver(
                ["SO(2)", "USp(6)"], [(0, 1, 1)], graph_type="OS"
            ),
        )
        assert isinstance(res_os_part, Quiver)
        assert [nd.label for nd in res_os_part.nodes] == ["SO(2)", "[SO(10)]"]

        q_os_disc = pack_disjoint_quivers(
            [
                Quiver(["SO(2)"], [], graph_type="OS"),
                Quiver(["SO(2)", "USp(2)"], [(0, 1, 1)], graph_type="OS"),
            ]
        )
        res_os_disc = OrthosymplecticQuotientSubtraction(
            q_os_disc
        ).apply_subtraction({0: 0}, template=Quiver(["SO(2)"], []))
        assert isinstance(res_os_disc, Quiver)
        assert res_os_disc.n == 2
        assert not any(nd.is_rebalancing for nd in res_os_disc.nodes)

        q_os_warn = Quiver(
            ["SO(6)", "USp(4)", "[SO(6)]"],
            [(0, 1, 1), (1, 2, 1)],
            graph_type="OS",
        )
        with pytest.warns(MqtoolsWarning, match="odd half-hypermultiplet"):
            res_os_w = OrthosymplecticQuotientSubtraction(
                q_os_warn
            ).apply_subtraction({0: 0}, template=Quiver(["SO(6)"], []))
        assert isinstance(res_os_w, Quiver)
        assert res_os_w.graph[0][2]["weight"] == 4

        eng_fl = UnitaryQuotientSubtraction(
            Quiver(["[U(2)]", "U(2)"], [(0, 1, 1)])
        )
        t_u1 = Quiver("(1)")
        t_fl1 = Quiver("[1]")
        q_u2 = Quiver("(2)")
        sq_no_map = mq.SubQuiver(q_u2, [0])
        sq_bad_parent = mq.SubQuiver(q_u2, [0], mapping={9: 0})
        t_u55 = Quiver("(5)-(5)")
        bad_tmpl: Any = "bad"
        eng_loop = UnitaryQuotientSubtraction(Quiver([2], [(0, 0, 1)]))
        t_so2_plain = Quiver(["SO(2)"], [])
        eng_os_part = OrthosymplecticQuotientSubtraction(q_os_part)
        t_so6_plain = Quiver(["SO(6)"], [])
        q_he = Quiver([2, 2, 2], hyperedges=[([0, 1, 2], 1)])
        eng_he = UnitaryQuotientSubtraction(q_he)

        with pytest.raises(ValueError, match="flavor node"):
            eng_fl.apply_subtraction({0: 0}, template=t_u1)
        eng_u = UnitaryQuotientSubtraction(Quiver("(2)-(2)"))
        with pytest.raises(ValueError, match="flavor node"):
            eng_u.apply_subtraction({0: 0}, template=t_fl1)
        with pytest.raises(ValueError, match="Template quiver"):
            eng_u.apply_subtraction({0: 0})
        with pytest.raises(ValueError, match="Template quiver"):
            eng_u.apply_subtraction(sq_no_map)
        with pytest.raises(ValueError, match="must have mapping"):
            eng_u.apply_subtraction(sq_no_map, template=t_u1)
        with pytest.raises(ValueError, match="No valid quotient"):
            eng_u.apply_subtraction(t_u55)
        with pytest.raises(TypeError, match="Expected template Quiver"):
            eng_u.apply_subtraction({0: 0}, template=bad_tmpl)
        with pytest.raises(ValueError, match="cannot be empty"):
            eng_u.apply_subtraction({}, template=t_u1)
        with pytest.raises(ValueError, match="injective"):
            eng_u.apply_subtraction({0: 0, 1: 0}, template=t_u1)
        with pytest.raises(ValueError, match="not present in parent"):
            eng_u.apply_subtraction({9: 0}, template=t_u1)
        with pytest.raises(ValueError, match="not found in parent"):
            eng_u.apply_subtraction(sq_bad_parent, template=t_u1)
        with pytest.raises(ValueError, match="Template node index"):
            eng_u.apply_subtraction({0: 9}, template=t_u1)
        with pytest.raises(ValueError, match="self-loop"):
            eng_loop.apply_subtraction({0: 0}, template=t_u1)
        with pytest.raises(ValueError, match="Algebra mismatch"):
            eng_u.apply_subtraction({0: 0}, template=t_so2_plain)
        with pytest.raises(ValueError, match="Insufficient defining"):
            eng_os_part.apply_subtraction({0: 0}, template=t_so6_plain)
        with pytest.raises(ValueError, match="hyperedge"):
            eng_he.apply_subtraction({0: 0}, template=t_u1)

    def test_os_quotient_o1_spectators_flavor_exclusion_and_downgrades(
        self,
    ) -> None:
        """Verify `O(1)`/`SO(1)`/`O+(1)`/`O-(1)` OS quotients and downgrades."""
        for spec_lbl in ("O(1)", "SO(1)", "O+(1)", "O-(1)"):
            q_os = Quiver(
                [
                    "SO(2)",
                    "USp(2)",
                    "SO(4)",
                    "USp(4)",
                    spec_lbl,
                    "SO(5)",
                    "USp(4)",
                    "[SO(5)]",
                ],
                [
                    (0, 1, 1),
                    (1, 2, 1),
                    (2, 3, 1),
                    (3, 4, 1),
                    (3, 5, 1),
                    (5, 6, 1),
                    (6, 7, 1),
                ],
                graph_type="OS",
            )
            assert q_os.status == "Good"
            assert q_os.ncc == 1
            assert _parity_anomaly_warnings(q_os) == []

            quots_conn = q_os.available_quotients(keep_connected=True)
            assert quots_conn.transitions == ["SU(2)"]
            res_q = q_os.quotient("SU(2)", keep_connected=True)
            assert res_q.status == "Good"
            assert res_q.ncc == 1
            assert _parity_anomaly_warnings(res_q) == []
            assert int(q_os.dim_cb - res_q.dim_cb) == 3

            assert res_q.nodes[2].label == spec_lbl
            assert (
                res_q.nodes[2].excess_number == q_os.nodes[4].excess_number == 2
            )
            assert (
                res_q.nodes[3].excess_number == q_os.nodes[5].excess_number == 0
            )
            assert (
                res_q.nodes[4].excess_number == q_os.nodes[6].excess_number == 0
            )
            assert res_q.nodes[6].is_rebalancing
            assert res_q.nodes[6].label == "USp(2)"
            assert res_q.nodes[6].excess_number == 0
            assert res_q.graph.has_edge(2, 6)
            assert res_q.graph[2][6]["weight"] == 1

        q_fl = Quiver(
            ["SO(2)", "USp(4)", "O(1)", "[O(1)]", "[SO(6)]"],
            [(0, 1, 1), (1, 2, 1), (1, 3, 1), (1, 4, 1)],
            graph_type="OS",
        )
        t_fl = Quiver(["SO(2)", "USp(2)"], [(0, 1, 1)], graph_type="OS")
        res_fl = OrthosymplecticQuotientSubtraction(q_fl).apply_subtraction(
            {0: 0, 1: 1}, template=t_fl
        )
        assert isinstance(res_fl, Quiver)
        reb_idx = res_fl.n - 1
        assert res_fl.nodes[reb_idx].is_rebalancing
        assert res_fl.nodes[1].label == "O(1)"
        assert not res_fl.nodes[1].is_flavor
        assert res_fl.graph.has_edge(1, reb_idx)
        assert res_fl.nodes[2].label == "[O(1)]"
        assert res_fl.nodes[2].is_flavor
        assert not res_fl.graph.has_edge(2, reb_idx)
        assert res_fl.graph.degree(2) == 1

        t_so2 = Quiver(["SO(2)"], [], graph_type="OS")
        for src_lbl, exp_lbl, exp_gf, exp_theta in (
            ("Spin(3)", "SO(1)", None, None),
            ("Pin+(3)", "O+(1)", "O+", "+"),
            ("Pin-(3)", "O-(1)", "O-", "-"),
        ):
            q_src = Quiver(
                [src_lbl, "USp(2)", "[SO(5)]"],
                [(0, 1, 1), (1, 2, 1)],
                graph_type="OS",
            )
            res_dw = OrthosymplecticQuotientSubtraction(
                q_src
            ).apply_subtraction({0: 0}, template=t_so2)
            assert isinstance(res_dw, Quiver)
            assert res_dw.nodes[0].N == 1
            assert res_dw.nodes[0].rank == 0
            assert res_dw.nodes[0].epsilon == 1
            assert res_dw.nodes[0].label == exp_lbl
            assert res_dw.nodes[0].global_form == exp_gf
            assert res_dw.nodes[0].discrete_theta == exp_theta

        q_spin_th = Quiver(
            [QuiverNode("Spin(3)", discrete_theta="-"), QuiverNode("USp(2)")],
            [(0, 1, 1)],
            graph_type="OS",
        )
        res_spin_th = OrthosymplecticQuotientSubtraction(
            q_spin_th
        ).apply_subtraction({0: 0}, template=t_so2)
        assert isinstance(res_spin_th, Quiver)
        assert res_spin_th.nodes[0] == QuiverNode("SO(1)")
        assert res_spin_th.nodes[0].discrete_theta is None

        for hi_lbl, hi_gf in (("Spin(6)", "Spin"), ("Pin+(6)", "Pin+")):
            q_hi = Quiver([hi_lbl, "USp(2)"], [(0, 1, 1)], graph_type="OS")
            res_hi = OrthosymplecticQuotientSubtraction(
                q_hi
            ).apply_subtraction({0: 0}, template=t_so2)
            assert isinstance(res_hi, Quiver)
            assert res_hi.nodes[0].N == 4
            assert res_hi.nodes[0].global_form == hi_gf

        # Abstract BaseQuotientSubtraction full-depletion & hyperedge fallback
        assert (
            len(
                BaseQuotientSubtraction(
                    Quiver("(1)-(2)-(1)")
                ).find_subtractions(templates="SU(2)", keep_connected=True)
            )
            == 2
        )
        q_he_bridge = Quiver(
            [1, 2, 3, 2, 2, 2, "[U(1)]"],
            [(0, 1, 1), (1, 2, 1), (2, 3, 2), (4, 5, 2)],
            hyperedges=[([3, 4, 6], 1)],
        )
        assert (
            len(
                BaseQuotientSubtraction(q_he_bridge).find_subtractions(
                    templates="SU(2)",
                    keep_connected=True,
                    allow_bad_quivers=True,
                )
            )
            == 1
        )

        # DeformerDiagram retains hyperedge-connected Good deformations
        q_he_diag = Quiver(
            [1, 2, 3, 3, 3],
            [(0, 1, 2), (1, 2, 2), (3, 4, 2)],
            hyperedges=[([2, 3, 4], 1)],
        )
        dd_he = mq.deformation_diagram(q_he_diag, max_depth=1)
        assert len(dd_he.graph.nodes) >= 2

        q_cl_o1 = Quiver(["U(1)", "U(2)", "O(1)"], [(0, 1, 1), (1, 2, 1)])
        o1_u = ClassicalQuotientSubtraction(
            q_cl_o1, subtraction_type="USp"
        ).apply_subtraction({0: 0}, template=Quiver("(1)"))
        assert [nd.label for nd in o1_u.nodes] == ["U(1)", "O(1)", "U(1)"]
        assert o1_u.edges == [(0, 1, 1), (1, 2, 1)]

        o1_s = ClassicalQuotientSubtraction(
            q_cl_o1, subtraction_type="SO"
        ).apply_subtraction({0: 0}, template=Quiver("(1)"))
        assert [nd.label for nd in o1_s.nodes] == ["U(2)", "O(1)"]
        assert o1_s.edges == [(0, 1, (1, 2, 1))]


class TestQuiverDeformerTemplatesAndGuards:
    """Test `QuiverDeformer` templates, tensor/hyperedge guards, and cleanup."""

    def test_deformer_matches_convenience_and_double_edge_fi_template(
        self,
    ) -> None:
        """Verify 5-tuple matches, convenience methods, and `FI_(2)==(1)`."""
        d4 = Quiver.affine("D4")
        a1_aff = mq.affine_dynkin_quiver("A1")
        deformer = QuiverDeformer(d4)
        matches = deformer.find_subtractions(rank_limit=5)
        assert isinstance(matches, SubtractionMatchList)
        assert len(matches) > 0

        m_d4 = matches["D4"]
        d4_idx = list(matches).index(m_d4)
        assert isinstance(m_d4, SubtractionMatch)
        assert len(m_d4) == 5
        assert m_d4.delta_cb == 4

        name, subq, tmpl, mult, res = m_d4
        assert name == m_d4.name == "D4"
        assert subq is m_d4.subquiver
        assert tmpl is m_d4.template
        assert mult == m_d4.multiplicity == m_d4.multiplier == 1
        assert res is m_d4.result
        assert m_d4.mode == "deform"
        assert int(res.dim_cb) == 1 and int(res.dim_hb) == 1
        assert res.is_isomorphic(a1_aff, include_rebalancing=False)

        assert m_d4.apply().is_isomorphic(res)
        assert deformer.apply_subtraction(m_d4).is_isomorphic(res)
        assert deformer.apply_subtraction(d4_idx).is_isomorphic(res)
        res_by_name = deformer.apply_subtraction(name, multiplicity=mult)
        assert res_by_name.is_isomorphic(res)
        assert deformer.apply_subtraction(
            m_d4.mapping, tmpl, multiplicity=mult
        ).is_isomorphic(res)

        defs = d4.available_deformations(rank_limit=4)
        assert isinstance(defs, SubtractionMatchList)
        assert len(defs) == 15
        assert set(defs.names) == {"A1", "A3", "D4"}
        q_def = d4.deform("D4", multiplicity=1, rank_limit=4)
        assert q_def.is_isomorphic(a1_aff, include_rebalancing=False)

        q_dbl = Quiver("(2)==(2)-[2]")
        dbl_defs = mq.available_deformations(q_dbl)
        assert "C2" not in dbl_defs.names
        assert "FI_(2)==(1)" in dbl_defs.names
        assert (
            "FI_(2)==(1)"
            not in mq.available_deformations(q_dbl, algebra="A").names
        )
        assert (
            "FI_(2)==(1)"
            not in mq.available_deformations(q_dbl, unit_ranks=True).names
        )
        assert mq.available_deformations(
            q_dbl, algebra="FI_(2)==(1)"
        ).names == ["FI_(2)==(1)"] * 3
        res_fi = q_dbl.deform("FI_(2)==(1)")
        assert res_fi.status == "Good"
        assert res_fi.dim_hb == q_dbl.dim_hb

    def test_unit_rank_finite_dynkin_templates_and_deformations(
        self, tmp_path: Path
    ) -> None:
        """Verify `unit_ranks` finite Dynkin templates, I/O, and matching.

        Args:
            tmp_path (Path): Temporary directory fixture for JSON serialization.
        """
        e6_unit = mq.dynkin_quiver("E6", unit_ranks=True)
        e6_kac = mq.dynkin_quiver("E6", unit_ranks=False)
        assert [n.N for n in e6_unit.nodes] == [1] * 6
        assert sorted(n.N for n in e6_kac.nodes) == [1, 1, 2, 2, 2, 3]

        f4_unit = Quiver.from_dynkin("F4", affine=False, unit_ranks=True, k=2)
        assert [n.N for n in f4_unit.nodes] == [2] * 4

        db_unit = mq.dynkin_quivers(
            rank_limit=6, algebra="E6", unit_ranks=True
        )
        assert [n.N for n in db_unit[0].nodes] == [1] * 6

        with pytest.raises(ValueError, match="unit_ranks=True"):
            mq.dynkin_quiver("E6", affine=True, unit_ranks=True)

        out_file = tmp_path / "unit_dynkin.json"
        mq.save(db_unit, out_file)
        reloaded = mq.load(out_file)
        assert [n.N for n in reloaded[0].nodes] == [1] * 6

        q_unit_d4 = Quiver(
            [1, 1, 1, 1],
            [(0, 1, 2), (0, 2, 2), (0, 3, 2)],
        )
        assert q_unit_d4.status == "Good"
        default_defs = q_unit_d4.available_deformations()
        assert len(default_defs) == 7
        assert all(m.transition != "D4" for m in default_defs)
        unit_matches = q_unit_d4.available_deformations(unit_ranks=True)
        assert any(m.transition == "D4" for m in unit_matches)
        res_d4_unit = q_unit_d4.deform("D4", unit_ranks=True)
        assert res_d4_unit.n == 0 and res_d4_unit.free_hypers == 3
        assert int(res_d4_unit.dim_hb) == int(q_unit_d4.dim_hb) == 3

        q_both = Quiver(
            [2, 2, 2, 2],
            [(0, 1, 2), (0, 2, 2), (0, 3, 2)],
        )
        both_matches = q_both.available_deformations(
            algebra="D", unit_ranks="both"
        )
        d4_mults = {
            m.multiplicity for m in both_matches if m.transition == "D4"
        }
        assert d4_mults == {1, 2}

    def test_deformer_tensor_loops_hyperedges_per_component_nsl_and_u1_cleanup(
        self,
    ) -> None:
        """Verify tensor-loop/hyperedge guards, NSL lacing, and `U(1)` drops."""
        q_os = mq.t_so_even(6)
        assert q_os.available_deformations().transitions == []

        e6_k2 = mq.affine_dynkin_quiver("E6", k=2)
        deformer = QuiverDeformer(e6_k2)
        matches = deformer.find_subtractions(rank_limit=6, check_hb=True)
        real_matches = [m for m in matches if m.delta_cb > 0]
        assert len(real_matches) == 13
        for m in real_matches:
            res = m.apply()
            assert res.n >= 2
            assert all(nd.rank > 0 for nd in res.nodes)
            assert int(res.dim_cb) < int(e6_k2.dim_cb)
            assert int(res.dim_hb) == int(e6_k2.dim_hb) == 1
        assert matches["E6"].apply().is_isomorphic(
            mq.affine_dynkin_quiver("A1", k=2), include_rebalancing=False
        )

        bad_q = Quiver("[6]-(2)-(3)-(1)")
        assert bad_q.status == "Bad"
        assert bad_q.available_deformations() == []
        assert (
            len(
                bad_q.available_deformations(
                    allow_bad_quivers=True, allow_bad_leaves=True
                )
            )
            > 0
        )

        q_indiv = Quiver(
            [3, "USp(2)"],
            [(0, 1, 1)],
            hyperedges=[
                {
                    "nodes": (0, 1),
                    "charges": (0, 1),
                    "reps": ("adjoint", "fundamental"),
                    "mult": 1,
                    "matter": "half",
                }
            ],
        )
        a1_tmpl = mq.dynkin_quiver("A1")
        defm_indiv = QuiverDeformer(q_indiv)
        with pytest.raises(ValueError, match="hyperedge"):
            defm_indiv.apply_subtraction(
                {0: 0},
                template=a1_tmpl,
                multiplicity=2,
                check_hb=False,
                strict_divisibility=True,
            )

        q_asym = Quiver(
            [2, 3, 2],
            [(0, 1, 2), (1, 2, 2), (1, 1, (1, 2, "antisymmetric"))],
        )
        defm_asym = QuiverDeformer(q_asym)
        asym_matches = defm_asym.find_subtractions(
            allow_bad_quivers=True, allow_bad_leaves=True, check_hb=False
        )
        assert len(asym_matches) > 0
        assert {idx for m in asym_matches for idx in m.nodes} == {0, 2}
        assert all(1 not in m.nodes for m in asym_matches)
        with pytest.raises(ValueError, match="non-adjoint|hyperedge"):
            defm_asym.apply_subtraction(
                a1_tmpl, mapping={1: 0}, check_hb=False
            )

        q_tup = Quiver(
            [1, 2, 1],
            [(0, 1, 2), (1, 1, [(2, 1, "adjoint", False)]), (1, 2, 2)],
        )
        res_tup = q_tup.deform(fi_nodes=[0, 2])
        assert not any(u == v for u, v, _ in res_tup.edges)
        assert res_tup.free_hypers == 6
        assert int(res_tup.dim_hb) == int(q_tup.dim_hb) == 11

    def test_deformer_per_component_nsl_multiplicity_and_frozen_rebalancing(
        self,
    ) -> None:
        """Verify per-component NSL lacing, multiplicity, and frozen nodes."""
        a1_tmpl = mq.dynkin_quiver("A1")
        nsl_parent = Quiver(
            [2, 2, 2],
            [(0, 1, (1, 2, 1)), (1, 2, 2)],
        )
        nsl_res = QuiverDeformer(nsl_parent).apply_subtraction(
            {2: 0}, template=a1_tmpl, multiplicity=1, check_hb=False
        )
        assert nsl_res is not None
        assert any(
            isinstance(w, tuple) and sorted(w[1:]) == [1, 2]
            for _, _, w in nsl_res.edges
        )

        q_comp_nsl = Quiver(
            [2, 2, 2, 3],
            [
                (0, 1, (1, 2, 1)),
                (1, 2, 2),
                (3, 3, (1, 2, "symmetric")),
            ],
        )
        res_comp = QuiverDeformer(q_comp_nsl).apply_subtraction(
            a1_tmpl,
            mapping={2: 0},
            multiplicity=1,
            check_hb=False,
        )
        assert res_comp is not None
        reb_edges = [
            w for u, v, w in res_comp.edges if 1 in (u, v) and 4 in (u, v)
        ]
        assert reb_edges == [(2, 1, 2)]

        d4_aff = mq.affine_dynkin_quiver("D4")
        with pytest.warns(MqtoolsWarning, match="quotient"):
            res_su2_def = d4_aff.deform("SU(2)")
        assert isinstance(res_su2_def, Quiver)
        assert int(res_su2_def.dim_hb) == 1

        tsu3 = mq.t_su(3)
        bad_mults: tuple[tuple[Any, type[Exception]], ...] = (
            (0, ValueError),
            (-1, ValueError),
            (True, TypeError),
            ("1", TypeError),
        )
        for bad_m, exc_cls in bad_mults:
            with pytest.raises(exc_cls, match="multiplicity must be"):
                mq.available_deformations(tsu3, multiplicity=bad_m)
            with pytest.raises(exc_cls, match="multiplicity must be"):
                mq.deform_quiver(tsu3, "A1", multiplicity=bad_m)

        q_mid = Quiver([1, 2, 1, 1], [(0, 1, 2), (1, 2, 2), (1, 3, 2)])
        q_mid[3].is_rebalancing = True
        with pytest.raises(ValueError, match="No valid FI deformation"):
            mq.deform_quiver(q_mid, fi_nodes=[0, 2], freeze_rebalancing=True)
        with pytest.raises(ValueError, match="rebalancing node"):
            mq.deform_quiver(q_mid, fi_nodes=[0, 3], freeze_rebalancing=True)

        res_frozen_no_hb = q_mid.deform(
            fi_nodes=[0, 2], freeze_rebalancing=True, check_hb=False
        )
        assert res_frozen_no_hb.edges == [(0, 1, 2), (0, 2, 2)]
        assert res_frozen_no_hb.free_hypers == 2

    def test_deformer_keep_connected_partial_rank_and_hyperedges(self) -> None:
        """Verify `keep_connected=True` retains partial-rank deformations."""
        q_star = mq.star_quiver([[1, 1, 1, 1], [1, 1, 1, 1], [2, 2]])
        defs_conn = mq.available_deformations(
            q_star, fi_only=True, keep_connected=True
        )
        assert len(defs_conn) >= 4
        assert all(
            m.delta_cb > 0
            and not m.quiver.is_isomorphic(q_star, include_rebalancing=False)
            for m in defs_conn
        )
        top4 = [
            (m.name, m.multiplicity, int(m.quiver.dim_cb))
            for m in defs_conn[:4]
        ]
        assert top4 == [
            ("A3", 3, 11),
            ("A4", 2, 11),
            ("D4", 2, 9),
            ("A4", 2, 11),
        ]
        assert any(
            m.name == "A3" and m.multiplicity == 3 and 0 in m.nodes
            for m in defs_conn
        )
        assert any(
            m.name == "D4" and m.multiplicity == 2 and 0 in m.nodes
            for m in defs_conn
        )
        assert all(
            m.quiver.ncc <= 1 and int(m.quiver.dim_hb) == int(q_star.dim_hb)
            for m in defs_conn
        )

        q_he_bridge = Quiver(
            [2, 2, 2, 2],
            [(0, 1, 2), (2, 3, 2)],
            hyperedges=[([1, 2], 1, (1, 1), "full")],
        )
        defs_he = mq.available_deformations(
            q_he_bridge,
            algebra="A1",
            check_hb=False,
            allow_bad_quivers=True,
            allow_bad_leaves=True,
            keep_connected=True,
        )
        assert len(defs_he) > 0
        assert all(m.quiver.ncc == 1 for m in defs_he)


class TestFayetIliopoulosCascadesFreeHypersAndCutoffs:
    """Test FI cascades, Kac--Tits loop counting, `free_hypers`, and cutoffs."""

    def test_kac_tits_loop_count_cycle_paths_and_two_node_solvers(
        self,
    ) -> None:
        """Verify Kac--Tits `free_hypers`, cycle paths, and 2-node FI flows."""
        q_d4_dbl = Quiver([1, 1, 1, 2], [(0, 3, 2), (1, 3, 1), (2, 3, 1)])
        res_d4_dbl = q_d4_dbl.deform("D4")
        assert res_d4_dbl.n == 0 and res_d4_dbl.free_hypers == 2
        assert int(res_d4_dbl.dim_hb) == int(q_d4_dbl.dim_hb) == 2

        q_c2 = Quiver("(2)==(2)-[2]").unframe()
        res_c2 = q_c2.deform("FI_(2)==(1)")
        assert res_c2.free_hypers == 0
        assert int(res_c2.dim_hb) == int(q_c2.dim_hb) == 4

        q_loop = Quiver(
            [1, 2, 1],
            [(0, 1, 2), (1, 1, 1), (1, 2, 2)],
        )
        res_loop = q_loop.deform(fi_nodes=[0, 2])
        assert res_loop.free_hypers == 4
        assert int(res_loop.dim_hb) == int(q_loop.dim_hb) == 7

        q_chord = Quiver(
            [1, 2, 2, 2, 1],
            [
                (0, 1, 1),
                (1, 2, 1),
                (0, 2, 1),
                (0, 3, 2),
                (3, 4, 2),
                (2, 4, 1),
            ],
        )
        chord_branches = q_chord.deform(fi_nodes=[0, 4], return_all=True)
        assert len(chord_branches) == 2
        assert sorted(b.free_hypers for b in chord_branches) == [0, 2]

        q23 = Quiver("(2)=5=(3)")
        res23 = q23.deform(fi_nodes=[0, 1])
        assert int(res23.dim_hb) == int(q23.dim_hb) == 18

        e8_aff = mq.affine_dynkin_quiver("E8")
        a7_aff = mq.affine_dynkin_quiver("A7")
        e8_branches = e8_aff.deform(fi_nodes=[7, 8], return_all=True)
        assert len(e8_branches) == 1
        assert e8_branches[0].is_isomorphic(a7_aff)

        q_sym = Quiver(
            [1, 2, 2, 1],
            [(0, 1, 2), (1, 3, 2), (0, 2, 3), (2, 3, 2)],
        )
        branches = q_sym.deform(fi_nodes=[0, 3], return_all=True)
        assert len(branches) == 2
        packed = q_sym.deform(fi_nodes=[0, 3], return_all=False)
        assert len(packed.connected_components()) == 2

        bad_fi = Quiver("(1)=2=(3)=2=(1)")
        assert bad_fi.status == "Bad"
        with pytest.raises(ValueError, match="allow_bad_quivers=True"):
            bad_fi.deform(fi_nodes=[0, 2])
        res_bad_fi = bad_fi.deform(
            fi_nodes=[0, 2], allow_bad_quivers=True, allow_bad_leaves=True
        )
        assert int(res_bad_fi.dim_hb) == int(bad_fi.dim_hb) == 2

    def test_multi_node_fi_rules_weighted_cascades_and_class_s_flow(
        self,
    ) -> None:
        """Verify 2..6-node FI rules, weighted cascades, and star flows."""
        long_chain = Quiver("-".join(["(2)"] * 13))
        fi_defs = long_chain.available_deformations(
            check_hb=False, fi_only=True
        )
        assert "A13" in fi_defs
        assert all(not t.endswith("^(1)") for t in fi_defs.transitions)

        q_so16_su2 = mq.star_quiver([[1] * 6, [3, 3], [2, 2, 1, 1]])
        q_su8_su2 = mq.star_quiver([[1, 1, 1, 1], [1, 1, 1, 1], [2, 1, 1]])
        res_d5 = mq.deform_quiver(q_so16_su2, "D5")
        assert res_d5.is_isomorphic(q_su8_su2, include_rebalancing=False)
        assert int(res_d5.dim_hb) == int(q_so16_su2.dim_hb) == 2

        e8_aff = mq.affine_dynkin_quiver("E8")
        e7_aff = mq.affine_dynkin_quiver("E7")
        d6_aff = mq.affine_dynkin_quiver("D6")

        a7_res = e7_aff.deform(fi_nodes=[0, 6])
        assert int(a7_res.dim_hb) == 1 and int(a7_res.dim_cb) == 11
        assert e7_aff.deform(fi_nodes=[7, 3]).is_isomorphic(d6_aff)
        assert q_so16_su2.deform(fi_nodes=[8, 9]).is_isomorphic(q_su8_su2)
        assert e8_aff.deform(fi_nodes=[2, 3, 4]).is_isomorphic(e7_aff)
        assert e8_aff.deform(fi_nodes=[0, 7, 2]).is_isomorphic(e7_aff)

        a6_ug = Quiver("(1)-(1)-(1)-(1)-(1)-(1)")
        a3_ug = Quiver("(1)-(1)-(1)")
        assert a6_ug.status == "Ugly"
        mid = e8_aff.deform(
            a6_ug,
            multiplicity=2,
            mapping={2: 0, 3: 1, 4: 2, 5: 3, 6: 4, 7: 5},
            check_hb=False,
        )
        manual_e7 = mid.deform(
            a3_ug,
            multiplicity=1,
            mapping={0: 0, 1: 1, 2: 2},
            check_hb=False,
            freeze_rebalancing=True,
        ).reset_rebalancing()
        assert manual_e7.is_isomorphic(e7_aff)

        q_fig4 = mq.star_quiver([[1] * 8, [4, 4], [3, 3, 2]])
        assert q_fig4.deform(fi_nodes=[0, 7, 8, 10]).is_isomorphic(q_so16_su2)

        with pytest.raises(
            ValueError, match="at least 2 distinct gauge node indices"
        ):
            e8_aff.deform(fi_nodes=[0])
        with pytest.raises(
            ValueError, match=r"Unsupported 3-node FI ranks \(1, 2, 5\)"
        ):
            e8_aff.deform(fi_nodes=[0, 1, 4])

    def test_higher_arity_weighted_fi_cascades_and_star_quiver_flow(
        self,
    ) -> None:
        """Verify 3..6-node non-adjacent/weighted FI flows and star cascades."""
        e8_aff = mq.affine_dynkin_quiver("E8")
        e7_aff = mq.affine_dynkin_quiver("E7")
        d6_aff = mq.affine_dynkin_quiver("D6")
        res_3node = e8_aff.deform(fi_nodes=[0, 2, 4])
        assert res_3node.status == "Good"
        assert int(res_3node.dim_hb) == int(e8_aff.dim_hb) == 1

        t6_star = mq.star_quiver([[1] * 6, [1] * 6, [1] * 6])
        u4_nodes = [i for i in range(t6_star.n) if t6_star[i].rank == 4]
        assert len(u4_nodes) == 3
        res_4node = t6_star.deform(fi_nodes=[0, *u4_nodes])
        assert res_4node.status == "Good"
        assert int(res_4node.dim_hb) == int(t6_star.dim_hb)

        q_star5 = mq.star_quiver(
            [[1] * 7, [6, 1], [6, 1], [6, 1], [5, 2], [2, 1, 1, 1, 1, 1]]
        )
        nb0 = sorted(q_star5.graph.neighbors(0))
        fi5 = [i for i in nb0 if q_star5[i].rank in (1, 2, 5)]
        assert len(fi5) == 5
        res5 = q_star5.deform(fi_nodes=fi5)
        assert res5.status == "Good"
        assert int(res5.dim_hb) == int(q_star5.dim_hb)

        zeta5 = {i: (-1 if q_star5[i].rank == 5 else 1) for i in fi5}
        zeta5[0] = 0
        assert q_star5.deform(fi_nodes=zeta5).is_isomorphic(res5)
        assert e7_aff.deform(fi_nodes={7: 2, 3: -1}).is_isomorphic(d6_aff)
        with pytest.raises(ValueError, match="sum_i N_i"):
            e7_aff.deform(fi_nodes={7: 1, 3: -1})

        a5_aff = mq.affine_dynkin_quiver("A5")
        res_a5 = a5_aff.deform(fi_nodes=[0, 1, 2, 3, 4, 5])
        assert res_a5.status == "Good"
        assert int(res_a5.dim_hb) == int(a5_aff.dim_hb) == 1
        a5_branches = QuiverDeformer(a5_aff).deform_fi_branches(
            [0, 1, 2, 3, 4, 5]
        )
        assert len(a5_branches) >= 1
        assert all(
            int(b.dim_hb) == 1 and b.status == "Good" for b in a5_branches
        )

        d4 = mq.affine_dynkin_quiver("D4")
        a2_aff = mq.affine_dynkin_quiver("A2")
        a1_aff = mq.affine_dynkin_quiver("A1")
        res_pos = d4.deform(fi_nodes={0: 1, 1: 1, 3: -2})
        res_neg = d4.deform(fi_nodes={0: -1, 1: -1, 3: 2})
        assert res_pos.is_isomorphic(a2_aff)
        assert res_neg.is_isomorphic(a2_aff)
        assert res_pos.dim_hb == d4.dim_hb == 1
        res_4leaf = d4.deform(fi_nodes={0: 1, 1: 1, 3: 1, 4: -3})
        assert res_4leaf.is_isomorphic(a1_aff)
        assert res_4leaf.dim_hb == d4.dim_hb == 1

        q_e8 = mq.star_quiver([[1] * 9, [3, 3, 3], [5, 4]])
        q_e7_ref = mq.star_quiver([[1] * 6, [2, 1, 1, 1, 1], [3, 3]])
        q_t4_ref = mq.star_quiver(
            [[1, 1, 1, 1], [1, 1, 1, 1], [1, 1, 1, 1]]
        )
        q_5p_ref = mq.star_quiver(
            [[1, 1, 1], [2, 1], [2, 1], [2, 1], [2, 1]]
        )

        q_e7 = mq.deform_quiver(q_e8, fi_nodes=[1, 10, 7])
        assert q_e7.is_isomorphic(q_e7_ref)
        q_t4 = q_e7.deform(fi_nodes=[1, 7, 4])
        assert q_t4.is_isomorphic(q_t4_ref)
        q_p1 = q_t4.deform(fi_nodes=[1, 7])
        q_p2 = q_p1.deform(fi_nodes=[1, 3])
        q_5p = q_p2.deform(fi_nodes=[0, 4])

        assert not q_p1.is_star_shaped()
        assert not q_p2.is_star_shaped()
        assert q_5p.is_star_shaped()
        assert q_5p.is_isomorphic(q_5p_ref)
        cb_seq = [int(q.dim_cb) for q in (q_e8, q_e7, q_t4, q_p1, q_p2, q_5p)]
        assert cb_seq == [57, 33, 21, 15, 11, 9]
        assert all(
            int(q.dim_hb) == 3 for q in (q_e8, q_e7, q_t4, q_p1, q_p2, q_5p)
        )

    def test_decoupled_free_hypers_hilbert_series_and_cutoffs(self) -> None:
        """Verify `free_hypers` decoupling, Hilbert series, and cutoffs."""
        q_klein = Quiver("(1)=3=(1)")
        res_fi = q_klein.deform(fi_nodes=[0, 1])
        res_sub = q_klein.deform("A2")
        for res in (res_fi, res_sub):
            assert res.n == 0
            assert res.free_hypers == 2
            assert res.status == "Good"
            assert int(res.dim_cb) == 0
            assert int(res.dim_hb) == 2
            assert res.coulomb_hs(order=2).expr == 1

        hs_free2 = res_fi.higgs_hs(order=3)
        assert str(hs_free2) == (
            "1 + 4*t**(1/2) + 10*t + 20*t**(3/2) + 35*t**2 "
            "+ 56*t**(5/2) + 84*t**3"
        )
        assert (
            str(res_fi.higgs_hs(order=2, double_charge=True))
            == "1 + 4*t + 10*t**2 + 20*t**3 + 35*t**4"
        )

        tsu4 = mq.t_su(4)
        tsu4_a2 = tsu4.deform("A2")
        assert tsu4_a2.free_hypers == 3
        assert int(tsu4_a2.dim_hb) == int(tsu4.dim_hb) == 6
        assert tsu4_a2.interacting_quiver().free_hypers == 0
        assert int(tsu4_a2.interacting_quiver().dim_hb) == 3

        q_adj_tail = Quiver("(1)=2=(2)@1")
        step_a = q_adj_tail.deform("A2")
        assert step_a.free_hypers == 3
        assert step_a.interacting_quiver().is_isomorphic(
            Quiver("(1)=2=(1)"), include_rebalancing=False
        )
        assert int(step_a.dim_hb) == int(q_adj_tail.dim_hb) == 4
        step_b = step_a.deform(fi_nodes=[0, 1])
        assert step_b.n == 0 and step_b.free_hypers == 4
        assert int(step_b.dim_hb) == 4

        q_na = Quiver("(2)=3=(2)")
        res_na = q_na.deform(fi_nodes=[0, 1])
        assert res_na.free_hypers == 0
        assert res_na.is_isomorphic(Quiver("(2)@2"))
        assert int(res_na.dim_hb) == int(q_na.dim_hb) == 5

        q_loop = Quiver([1, 2, 1], [(0, 1, 2), (1, 1, 1), (1, 2, 2)])
        res_loop = q_loop.deform(fi_nodes=[0, 2])
        assert res_loop.free_hypers == 4
        assert res_loop.interacting_quiver().is_isomorphic(Quiver("(1)=4=(1)"))
        assert int(res_loop.dim_hb) == int(q_loop.dim_hb) == 7
        assert str(res_loop.higgs_hs(order=1)) == "1 + 8*t**(1/2) + 51*t"

        rebuilt = Quiver.from_dict(tsu4_a2.to_dict())
        assert rebuilt.free_hypers == 3
        assert rebuilt.is_isomorphic(tsu4_a2)
        assert not rebuilt.is_isomorphic(tsu4_a2.interacting_quiver())
        assert rebuilt.is_isomorphic(
            tsu4_a2.interacting_quiver(), include_free_hypers=False
        )
        assert rebuilt.get_wl_hash() != (
            tsu4_a2.interacting_quiver().get_wl_hash()
        )
        assert rebuilt.get_wl_hash(include_free_hypers=False) == (
            tsu4_a2.interacting_quiver().get_wl_hash(include_free_hypers=False)
        )
        assert "free_hypers=3" in repr(tsu4_a2)
        assert "free hypers" in str(tsu4_a2)
        assert "free hypers" in tsu4_a2._repr_html_()
        assert "free hypers" in tsu4_a2.to_tikz()

        fig, ax = plt.subplots()
        tsu4_a2.plot(ax=ax)
        assert len(ax.collections) >= 1
        plt.close(fig)
        fig2, ax2 = plt.subplots()
        res_fi.plot(ax=ax2)
        assert len(ax2.texts) >= 1
        plt.close(fig2)

    def test_deformer_active_node_cap_and_search_truncation_warnings(
        self,
    ) -> None:
        """Verify `>10`-node FI cap and public search truncation warnings."""
        q_chain12 = Quiver(
            [2] * 12,
            [(i, (i + 1) % 12, 1) for i in range(12)],
        )
        defm_chain12 = QuiverDeformer(q_chain12)
        active_11 = list(range(11))
        with pytest.raises(ValueError, match="<= 10 active nodes"):
            defm_chain12.deform_fi_branches(active_11)

        q_a3_aff = mq.affine_dynkin_quiver("A3", k=2)
        with pytest.warns(MqtoolsWarning, match="max_paths=1"):
            branches_p = QuiverDeformer(q_a3_aff).deform_fi_branches(
                [0, 2], max_paths=1, check_hb=False
            )
        assert len(branches_p) == 1

        q_e6_k2 = mq.affine_dynkin_quiver("E6", k=2)
        defm_e6_k2 = QuiverDeformer(q_e6_k2)
        with pytest.warns(MqtoolsWarning, match="max_visits=1"):
            branches_v = defm_e6_k2.deform_fi_branches([0, 1], max_visits=1)
        assert len(branches_v) == 1

        with (
            pytest.warns(MqtoolsWarning, match="max_states=1"),
            pytest.raises(ValueError, match="No valid FI deformation"),
        ):
            defm_e6_k2.deform_fi_branches({0: 1, 4: 1, 1: -1}, max_states=1)
