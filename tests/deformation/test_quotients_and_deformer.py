"""Tests for hyperkaehler quiver quotients and Fayet--Iliopoulos deformations.

Covers unitary, classical (`USp`/`SO`), and orthosymplectic hyperkaehler
quiver quotient subtractions (external leg discovery, self-loop guards,
per-component lacing, multi-cone unions, and `USp(2)` rebalancing), together
with `QuiverDeformer` scaled template subtractions, multi-node and weighted
Fayet--Iliopoulos cascades, decoupled `free_hypers` accounting, tensor-loop
and hyperedge guards, `U(1)` traceless-adjoint cleanup, and search cutoffs.
"""

from __future__ import annotations

from pathlib import Path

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
    QuiverSubtraction,
    SubtractionMatch,
    SubtractionMatchList,
    UnitaryQuotientSubtraction,
    t_so_even,
)
from mqtools.deformation.base import BaseDeformer, pack_disjoint_quivers
from mqtools.deformation.quotient import BaseQuotientSubtraction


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

        res_legacy = u_engine.apply_subtraction(subs, tmpl)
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
        assert isinstance(e8.quotient("SU(2)", rank_limit=3), Quiver)

        c_usp = ClassicalQuotientSubtraction(e8, subtraction_type="USp")
        usp_matches = c_usp.find_subtractions(rank_limit=3)
        assert isinstance(usp_matches, SubtractionMatchList)
        assert "USp(2)" in usp_matches.names

        c_so = ClassicalQuotientSubtraction(e8, subtraction_type="SO")
        so_matches = c_so.find_subtractions(rank_limit=3)
        assert isinstance(so_matches, SubtractionMatchList)

        os_q = t_so_even(8)
        os_engine = OrthosymplecticQuotientSubtraction(os_q)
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
        with pytest.raises(TypeError):
            mq.deform_quiver(None)  # type: ignore[arg-type]
        with pytest.raises(TypeError):
            mq.quotient_subtract([1], "SU(2)")  # type: ignore[arg-type]

        a2_aff = mq.affine_dynkin_quiver("A2")
        with pytest.raises(ValueError, match="Insufficient rank"):
            UnitaryQuotientSubtraction(a2_aff).apply_subtraction(
                {0: 0}, template=Quiver("(2)")
            )

        q_disc = pack_disjoint_quivers([Quiver([1], []), mq.t_su(3).unframe()])
        ext_legs = BaseDeformer(q_disc)._find_external_legs()
        assert [0] in ext_legs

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
        legs_plain = QuiverSubtraction(q_plain)._find_external_legs()
        legs_loops = QuiverSubtraction(q_loops)._find_external_legs()
        assert legs_loops == legs_plain

        q_excess_loop = Quiver(
            [5, 3, 2, 1, QuiverNode(rank=6, algebra="U", is_flavor=True)],
            [(0, 1, 1), (1, 2, 1), (2, 3, 1), (0, 4, 1), (0, 0, 1)],
        )
        uq = UnitaryQuotientSubtraction(q_excess_loop)
        for item in uq.find_subtractions():
            sub_q = item[1] if isinstance(item, tuple) else item
            assert 0 not in set(getattr(sub_q, "node_indices", ()))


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
        assert all(m.apply().ncc == 1 for m in conn_only)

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

        for n_val in (8, 10, 12):
            q_parent = mq.t_so_even(n_val)
            for m in mq.available_quotients(q_parent):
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


class TestQuiverDeformerTemplatesAndGuards:
    """Test `QuiverDeformer` templates, tensor/hyperedge guards, and cleanup."""

    def test_deformer_matches_convenience_and_double_edge_fi_template(
        self,
    ) -> None:
        """Verify 5-tuple matches, convenience methods, and `FI_(2)==(1)`."""
        d4 = Quiver.affine("D4")
        deformer = QuiverDeformer(d4)
        matches = deformer.find_subtractions(rank_limit=5)
        assert isinstance(matches, SubtractionMatchList)
        assert len(matches) > 0

        m0 = matches[0]
        assert isinstance(m0, SubtractionMatch)
        assert len(m0) == 5

        name, subq, tmpl, mult, res = m0
        assert name == m0.name
        assert subq is m0.subquiver
        assert tmpl is m0.template
        assert mult == m0.multiplicity == m0.multiplier
        assert res is m0.result
        assert m0.mode == "deform"

        assert m0.apply().is_isomorphic(res)
        assert deformer.apply_subtraction(m0).is_isomorphic(res)
        assert deformer.apply_subtraction(0).is_isomorphic(res)
        res_by_name = deformer.apply_subtraction(name, multiplicity=mult)
        assert res_by_name.is_isomorphic(res)
        assert deformer.apply_subtraction(
            m0.mapping, tmpl, multiplicity=mult
        ).is_isomorphic(res)

        defs = d4.available_deformations(rank_limit=4)
        assert isinstance(defs, SubtractionMatchList)
        q_def = d4.deform(
            defs[0].name, multiplicity=defs[0].multiplicity, rank_limit=4
        )
        assert q_def.is_isomorphic(defs[0].apply())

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
        assert all(
            m.transition != "D4" for m in q_unit_d4.available_deformations()
        )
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
        assert len(matches) > 0
        for m in matches[:4]:
            res = m.apply()
            assert all(nd.rank > 0 for nd in res.nodes)
            assert int(res.dim_hb) == int(e6_k2.dim_hb)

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
        with pytest.raises(ValueError, match="hyperedge"):
            QuiverDeformer(q_indiv).apply_subtraction(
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
        for _, sub_q, _, _, _ in defm_asym.find_subtractions(
            allow_bad_quivers=True, allow_bad_leaves=True, check_hb=False
        ):
            used = set(getattr(sub_q, "node_indices", ()))
            assert 1 not in used
        with pytest.raises(ValueError, match="non-adjoint|hyperedge"):
            defm_asym.apply_subtraction(
                a1_tmpl, mapping={1: 0}, check_hb=False
            )

        q_u1 = Quiver([1], [])
        q_u1.graph.add_edge(0, 0, weight=[(1, 2, "adjoint", True)])
        QuiverDeformer._strip_u1_neutral_loops_to_free_hypers(q_u1, 0)
        assert q_u1.free_hypers == 0
        assert not q_u1.graph.has_edge(0, 0)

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
            d4_aff.deform("SU(2)")

        tsu3 = mq.t_su(3)
        for bad_m, exc_cls in (
            (0, ValueError),
            (-1, ValueError),
            (True, TypeError),
            ("1", TypeError),
        ):
            with pytest.raises(exc_cls):
                mq.available_deformations(tsu3, multiplicity=bad_m)  # type: ignore[arg-type]
            with pytest.raises(exc_cls):
                mq.deform_quiver(tsu3, "A1", multiplicity=bad_m)  # type: ignore[arg-type]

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


class TestFayetIliopoulosCascadesFreeHypersAndCutoffs:
    """Test FI cascades, Kac--Tits loop counting, `free_hypers`, and cutoffs."""

    def test_kac_tits_loop_count_cycle_paths_and_two_node_solvers(
        self,
    ) -> None:
        """Verify Kac--Tits loop counts, cycle paths, and 2-node FI solvers."""
        q_d4_dbl = Quiver([1, 1, 1, 2], [(0, 3, 2), (1, 3, 1), (2, 3, 1)])
        t_vec = {0: 1, 1: 1, 2: 1, 3: 2}
        quad_rhs = (
            1
            - sum(t_i**2 for t_i in t_vec.values())
            + (2 * 1 * 2 + 1 * 1 * 2 + 1 * 1 * 2)
        )
        assert (
            QuiverDeformer._compute_fi_loop_count(q_d4_dbl, t_vec)
            == quad_rhs
            == 2
        )

        q_c2 = Quiver("(2)==(2)-[2]").unframe()
        assert QuiverDeformer._compute_fi_loop_count(q_c2, {0: 2, 1: 1}) == 0

        q_loop = Quiver(
            [1, 2, 1],
            [(0, 1, 2), (1, 1, 1), (1, 2, 2)],
        )
        assert (
            QuiverDeformer._compute_fi_loop_count(
                q_loop, {0: 1, 1: 1, 2: 1}
            )
            == 3
        )
        res_loop = q_loop.deform(fi_nodes=[0, 2])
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
        paths = QuiverDeformer._iter_fi_a_paths(q_chord, 0, 4, 1)
        assert [0, 3, 4] in paths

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

        with pytest.raises(ValueError):
            e8_aff.deform(fi_nodes=[0])
        with pytest.raises(ValueError):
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
        plt.close(fig)
        fig2, ax2 = plt.subplots()
        res_fi.plot(ax=ax2)
        plt.close(fig2)

    def test_deformer_active_node_cap_and_search_truncation_warnings(
        self,
    ) -> None:
        """Verify `>10`-node FI cap and search truncation warnings."""
        q_chain12 = Quiver(
            [2] * 12,
            [(i, (i + 1) % 12, 1) for i in range(12)],
        )
        with pytest.raises(ValueError, match="<= 10 active nodes"):
            QuiverDeformer(q_chain12).deform_fi_branches(list(range(11)))

        q_a3_aff = mq.affine_dynkin_quiver("A3", k=2)
        with pytest.warns(MqtoolsWarning, match="max_paths=1"):
            QuiverDeformer._iter_fi_a_paths(q_a3_aff, 0, 2, 1, max_paths=1)

        q_e6_k2 = mq.affine_dynkin_quiver("E6", k=2)
        with pytest.warns(MqtoolsWarning, match="max_visits=1"):
            _, _, ex_ok = QuiverDeformer._solve_2node_fi_extremal(
                q_e6_k2, 0, 2, max_visits=1
            )
        assert ex_ok is False

        with pytest.warns(MqtoolsWarning, match="max_states=1"):
            QuiverDeformer._iter_weighted_fi_cascades(
                q_e6_k2, {0: 1, 4: 1, 1: -1}, max_states=1
            )
