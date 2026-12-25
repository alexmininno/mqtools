"""Tests for FJLS orbit slices, special duality, and unified Hasse diagrams.

Covers:
1. Fu--Juteau--Levy--Sommers (`arXiv:1502.05770`) exceptional and
   Kraft--Procesi (`arXiv:1711.02378`) classical nilpotent orbit closure
   posets, `OrbitHasseDiagram`, `nilpotent_orbit_hasse_diagram`, Matplotlib
   plotting, TikZ export, and `mq.save` / `mq.load` round-trips.
2. Lusztig special pieces, canonical quotient groups `A_bar(O_sp)`, component
   group pairs `(A(O), C(O))`, orbit normality, special duality `d_SD`
   (`arXiv:2603.22433`), `slodowy_quiver`, and `NilpotentOrbit.magnetic_quiver`.
3. Unified `HasseDiagram` modes (`"auto"`, `"decorated"`, `"decay_fission"`,
   `"addition"`), branches (`"coulomb"`, `"higgs"`, `"full"`), 3d mirror
   duality (`dual_diagram`, `is_isomorphic`), Namikawa--Weyl reflection groups,
   discrete wreathing (`"S2"`, `"S3"`), mitosis (`mitosis=True`), full `A`--`G`
   slice-aware `identify_nilpotent_orbit` equidimensional disambiguation, and
   LaTeX transition label formatting in TikZ export.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pytest
from matplotlib.figure import Figure

import mqtools as mq
from mqtools import MqtoolsWarning, NilpotentOrbitCatalog, Quiver


_SLICE_SYNONYM_REMAP: dict[str, str] = {
    "A1": "A1^(1)",
    "b2": "B2^(1)",
    "d5": "D5^(1)",
    "G2": "D_4^++",
    "2A1": "[2A1]^+",
}


def _hasse_diagram_from_orbit_closure(
    algebra: str,
    root_orbit: str | list[int],
    *,
    use_synonyms: bool = False,
) -> mq.HasseDiagram:
    """Construct a dimension-graded `HasseDiagram` from an orbit closure.

    Args:
        algebra (str): Target Lie algebra or group name (e.g. `"E6"`, `"F4"`).
        root_orbit (str | list[int]): Root Bala--Carter label or partition.
        use_synonyms (bool, optional): If `True`, remap edge labels through
            quiver-subtraction / FJLS outer-automorphism synonyms to exercise
            Stage 1 normalization. Defaults to `False`.

    Returns:
        mq.HasseDiagram: Dimension-graded `HasseDiagram` encoding the
        slice-labeled covering transitions of `closure(root_orbit)`.
    """
    ohd = mq.OrbitHasseDiagram(algebra, root_orbit=root_orbit)
    hd = mq.HasseDiagram(Quiver([]), auto_build=True)
    hd.graph.clear()
    hd.theory_store.clear()
    hd.graph.graph["use_node_dim"] = True
    idx_map: dict[str, int] = {}
    for idx, lbl in enumerate(ohd.nodes):
        orb = ohd.orbits[lbl]
        idx_map[lbl] = idx
        hd.theory_store[idx] = Quiver([])
        hd.graph.add_node(idx, dim=orb.quaternionic_dim)
    for u_lbl, v_lbl, data in ohd.edge_data:
        raw_sl = str(data["slice"])
        sl = (
            _SLICE_SYNONYM_REMAP.get(raw_sl, raw_sl)
            if use_synonyms
            else raw_sl
        )
        hd.graph.add_edge(
            idx_map[u_lbl],
            idx_map[v_lbl],
            types=[sl],
            kp_types=[sl],
            style="solid",
        )
    return hd


class TestFJLSAndClassicalOrbitSlicePosets:
    """Test FJLS exceptional and Kraft--Procesi classical orbit slice posets."""

    def test_fjls_exceptional_poset_counts_and_landmark_slices(self) -> None:
        """Verify all 157 nodes and 212 FJLS covering edges across G2..E8."""
        expected = {
            "G2": (5, 4),
            "F4": (16, 18),
            "E6": (21, 24),
            "E7": (45, 66),
            "E8": (70, 100),
        }
        total_nodes = 0
        total_edges = 0
        seen_slices: set[str] = set()

        for alg, (exp_nodes, exp_edges) in expected.items():
            ohd = mq.nilpotent_orbit_hasse_diagram(alg)
            ohd_cls = mq.OrbitHasseDiagram(alg)
            dag = NilpotentOrbitCatalog.closure_hasse_diagram(alg)

            assert len(ohd.nodes) == exp_nodes
            assert len(ohd_cls.nodes) == exp_nodes
            assert dag.number_of_nodes() == exp_nodes
            assert len(ohd.edges) == exp_edges
            assert len(ohd.edge_data) == exp_edges
            assert dag.number_of_edges() == exp_edges

            total_nodes += exp_nodes
            total_edges += exp_edges

            for u_lbl, v_lbl, ed in dag.edges(data=True):
                sl = ed.get("slice")
                fjls_sl = ed.get("fjls_slice")
                assert isinstance(sl, str) and len(sl) > 0
                assert isinstance(fjls_sl, str) and len(fjls_sl) > 0
                u_dim = dag.nodes[u_lbl]["dim"]
                v_dim = dag.nodes[v_lbl]["dim"]
                assert u_dim > v_dim
                assert ed["slice_dim_h"] == (u_dim - v_dim) // 2
                assert int(ed["slice_branches"]) >= 1
                assert isinstance(ed["is_normal_slice"], bool)
                seen_slices.add(sl)

        assert total_nodes == 157
        assert total_edges == 212

        landmark_slices = {
            "m",
            "m'",
            "mu",
            "2A1",
            "3A1",
            "10G2",
            "tau",
            "chi",
            "a2/S2",
            "a4^+",
        }
        assert landmark_slices <= seen_slices

        dag_g2 = NilpotentOrbitCatalog.closure_hasse_diagram("G2")
        assert dag_g2.edges["~A1", "A1"]["slice"] == "m"
        assert dag_g2.edges["~A1", "A1"]["is_normal_slice"] is False

        dag_f4 = NilpotentOrbitCatalog.closure_hasse_diagram("F4")
        assert dag_f4.edges["C3(a1)", "B2"]["slice"] == "2A1"
        assert dag_f4.edges["C3(a1)", "B2"]["slice_branches"] == 2
        assert dag_f4.edges["C3", "F4(a3)"]["slice"] == "4G2"
        assert dag_f4.edges["C3", "F4(a3)"]["slice_branches"] == 4

        dag_e6 = NilpotentOrbitCatalog.closure_hasse_diagram("E6")
        assert dag_e6.edges["2A2+A1", "A2+2A1"]["slice"] == "tau"
        assert dag_e6.edges["A4", "D4(a1)"]["slice"] == "3C2"
        assert dag_e6.edges["D4", "D4(a1)"]["slice"] == "G2"

        dag_e7 = NilpotentOrbitCatalog.closure_hasse_diagram("E7")
        assert dag_e7.edges["A4+A1", "A3+A2+A1"]["slice"] == "a2/S2"
        assert dag_e7.edges["D4(a1)+A1", "D4(a1)"]["slice"] == "3A1"
        assert dag_e7.edges["D4(a1)+A1", "D4(a1)"]["slice_branches"] == 3

        dag_e8 = NilpotentOrbitCatalog.closure_hasse_diagram("E8")
        assert dag_e8.edges["A4+A1", "A4"]["slice"] == "a4^+"
        assert dag_e8.edges["A4+A1", "D4(a1)+A2"]["slice"] == "a2^+"
        assert dag_e8.edges["A3+2A1", "2A2+2A1"]["slice"] == "m'"
        assert dag_e8.edges["A3+2A1", "2A2+2A1"]["is_normal_slice"] is False
        assert dag_e8.edges["D7(a1)", "E8(b6)"]["slice"] == "mu"
        assert dag_e8.edges["D7(a1)", "E8(b6)"]["is_normal_slice"] is False
        assert dag_e8.edges["A4+A3", "A4+A2+A1"]["slice"] == "chi"
        assert dag_e8.edges["D6(a1)", "E8(a7)"]["slice"] == "10G2"
        assert dag_e8.edges["D6(a1)", "E8(a7)"]["slice_branches"] == 10

    def test_classical_kp_poset_slices_and_orbit_diagram_io(
        self, tmp_path: Path
    ) -> None:
        """Verify classical A3/B3/C3/D4 KP slices, plot, TikZ, and save/load.

        Args:
            tmp_path (Path): Temporary directory fixture for I/O round-trips.
        """
        classical_expected = {
            "A3": (5, 4),
            "B3": (7, 6),
            "C3": (8, 8),
            "D4": (12, 15),
        }
        for calg, (exp_n, exp_e) in classical_expected.items():
            ohd = mq.nilpotent_orbit_hasse_diagram(calg)
            assert len(ohd.nodes) == exp_n
            assert len(ohd.edges) == exp_e
            for _, _, sl in ohd.edges:
                assert isinstance(sl, str) and len(sl) > 0

        b3_map = {
            (u, v): s
            for u, v, s in mq.nilpotent_orbit_hasse_diagram("B3").edges
        }
        assert b3_map[("[7]", "[5, 1, 1]")] == "A5"
        assert b3_map[("[5, 1, 1]", "[3, 3, 1]")] == "D3"
        assert b3_map[("[3, 2, 2]", "[3, 1, 1, 1, 1]")] == "2A1"
        assert b3_map[("[2, 2, 1, 1, 1]", "[1, 1, 1, 1, 1, 1, 1]")] == "b3"

        c3_map = {
            (u, v): s
            for u, v, s in mq.nilpotent_orbit_hasse_diagram("C3").edges
        }
        assert c3_map[("[6]", "[4, 2]")] == "D4"
        assert c3_map[("[2, 1, 1, 1, 1]", "[1, 1, 1, 1, 1, 1]")] == "c3"

        d4_map = {
            (u, v): s
            for u, v, s in mq.nilpotent_orbit_hasse_diagram("D4").edges
        }
        assert d4_map[("[7, 1]", "[5, 3]")] == "D4"
        assert d4_map[("[5, 3]", "[4, 4]^I")] == "A1"
        assert d4_map[("[5, 3]", "[4, 4]^II")] == "A1"
        assert d4_map[("[4, 4]^I", "[3, 3, 1, 1]")] == "A3"
        assert d4_map[("[5, 1, 1, 1]", "[3, 3, 1, 1]")] == "D3"

        sub_ohd = mq.get_nilpotent_orbit("G2", "G2(a1)").hasse_diagram(
            min_dim=6
        )
        assert isinstance(sub_ohd, mq.OrbitHasseDiagram)
        assert sub_ohd.nodes == ["G2(a1)", "~A1", "A1"]
        assert len(sub_ohd.edges) == 2
        sub_alt = mq.get_nilpotent_orbit("G2", "G2(a1)").closure_hasse_diagram(
            min_dim=6, as_diagram=True
        )
        assert isinstance(sub_alt, mq.OrbitHasseDiagram)
        assert sub_alt.edges == sub_ohd.edges

        plt.close("all")
        ohd_g2 = mq.nilpotent_orbit_hasse_diagram("G2")
        fig = ohd_g2.plot(show=False, return_fig=True)
        assert isinstance(fig, Figure)
        assert len(fig.axes) == 1
        assert {"g2", "m", "A1", "G2"} <= {
            t.get_text() for t in fig.axes[0].texts
        }
        plt.close(fig)
        assert plt.get_fignums() == []

        tikz_g2 = ohd_g2.to_tikz()
        assert r"\begin{tikzpicture}" in tikz_g2
        assert "G_{2}" in tikz_g2
        assert ohd_g2.to_latex() == tikz_g2
        assert "OrbitHasseDiagram" in ohd_g2.summary()

        for ext in ("mqdb", "json", "pkl"):
            out_path = tmp_path / f"orbit_hasse_g2.{ext}"
            mq.save(ohd_g2, out_path)
            loaded = mq.load(out_path)
            assert isinstance(loaded, mq.OrbitHasseDiagram)
            assert loaded.nodes == ohd_g2.nodes
            assert loaded.edges == ohd_g2.edges


class TestSpecialPiecesSpecialDualAndSlodowyQuivers:
    """Test Lusztig special pieces, special dual d_SD, and Slodowy quivers."""

    def test_special_pieces_lusztig_quotients_component_groups_and_normality(
        self,
    ) -> None:
        """Verify special pieces, S3/S4/S5 Lusztig quotients, and normality."""
        for alg, exp_members in (
            ("E6", ["D4(a1)", "A3+A1", "2A2+A1"]),
            ("E7", ["D4(a1)", "(A3+A1)'", "2A2+A1"]),
            ("E8", ["D4(a1)", "A3+A1", "2A2+A1"]),
        ):
            parent = mq.get_nilpotent_orbit(alg, "D4(a1)")
            piece = parent.special_piece()
            assert piece.labels == exp_members
            assert parent.lusztig_quotient == "S3"
            assert parent.component_group == "(S3, 1)"
            assert parent.is_normal is True

            mid = piece[1]
            bot = piece[2]
            assert mid.special_piece_parent.label == "D4(a1)"
            assert bot.special_piece_parent.label == "D4(a1)"
            assert mid.component_group == "(1, S2)"
            assert mid.is_normal is False
            assert bot.component_group == "(1, S3)"
            assert bot.is_normal is True

        f4_a3 = mq.get_nilpotent_orbit("F4", "F4(a3)")
        assert f4_a3.lusztig_quotient == "S4"
        assert f4_a3.component_group == "(S4, 1)"
        assert f4_a3.special_piece().labels == [
            "F4(a3)",
            "C3(a1)",
            "B2",
            "~A2+A1",
            "A2+~A1",
        ]
        assert mq.get_nilpotent_orbit("F4", "B2").is_normal is False
        assert mq.get_nilpotent_orbit("F4", "A2+~A1").is_normal is True

        e8_a7 = mq.get_nilpotent_orbit("E8", "E8(a7)")
        assert e8_a7.lusztig_quotient == "S5"
        assert e8_a7.component_group == "(S5, 1)"
        assert e8_a7.special_piece().labels == [
            "E8(a7)",
            "E7(a5)",
            "D6(a2)",
            "E6(a3)+A1",
            "A5+A1",
            "D5(a1)+A2",
            "A4+A3",
        ]
        assert mq.get_nilpotent_orbit("E8", "D6(a2)").is_normal is False
        assert mq.get_nilpotent_orbit("E8", "A4+A3").is_normal is True

        g2_a1 = mq.get_nilpotent_orbit("G2", "G2(a1)")
        assert g2_a1.lusztig_quotient == "S3"
        assert g2_a1.special_piece().labels == ["G2(a1)", "~A1", "A1"]
        assert mq.get_nilpotent_orbit("G2", "~A1").is_normal is False
        assert mq.get_nilpotent_orbit("G2", "A1").is_normal is True

    def test_special_dual_involution_and_slodowy_magnetic_quivers(
        self,
    ) -> None:
        """Verify `special_dual()` involution and `slodowy_quiver` builders."""
        expected_special_counts = {
            "G2": 5,
            "F4": 15,
            "E6": 21,
            "E7": 43,
            "E8": 64,
            "A3": 5,
            "B3": 7,
            "C3": 7,
            "D4": 12,
        }
        dual_alg_map = {"B3": "C3", "C3": "B3"}
        for alg, exp_cnt in expected_special_counts.items():
            non_none = 0
            for orb in mq.nilpotent_orbits(alg):
                dual = orb.special_dual()
                if dual is not None:
                    non_none += 1
                    assert dual.algebra == dual_alg_map.get(alg, alg)
                    back = dual.special_dual()
                    assert back is not None
                    assert back.algebra == orb.algebra
                    assert back.label == orb.label
            assert non_none == exp_cnt

        assert (
            mq.get_nilpotent_orbit("E7", "(A3+A1)'").special_dual().label
            == "D6(a2)"
        )
        assert (
            mq.get_nilpotent_orbit("E8", "A3+A1").special_dual().label
            == "E7(a2)"
        )
        assert (
            mq.get_nilpotent_orbit("E8", "2A2+A1").special_dual().label
            == "E6+A1"
        )

        f4_min = mq.get_nilpotent_orbit("F4", "A1")
        assert f4_min.special_dual(strict=False) is None
        with pytest.raises(ValueError, match="special piece"):
            f4_min.special_dual(strict=True)

        q_a3_mag = mq.get_nilpotent_orbit("A3", [3, 1]).magnetic_quiver()
        assert q_a3_mag.dim_cb == 5
        q_a3_el = mq.slodowy_quiver("A3", [3, 1], None, quiver_type="electric")
        assert q_a3_el.dim_hb == 5

        q_slice_a3 = mq.slodowy_quiver("A3", [4], [2, 2])
        assert q_slice_a3.dim_cb == 2
        q_method = mq.get_nilpotent_orbit("A3", [4]).slodowy_quiver([2, 2])
        assert q_method.is_isomorphic(q_slice_a3)

        for alg, spec, exp_dim_h in [
            ("C2", [2, 2], 3),
            ("D4", [3, 3, 1, 1], 9),
            ("G2", "A1", 3),
            ("G2", "G2(a1)", 5),
            ("E6", "A1", 11),
        ]:
            orb = mq.get_nilpotent_orbit(alg, spec)
            q_mag = orb.magnetic_quiver()
            assert q_mag.dim_cb == exp_dim_h


class TestUnifiedHasseDiagramEngine:
    """Test unified `HasseDiagram` modes, branches, wreathing, and slices."""

    def test_modes_branches_mirror_duality_and_namikawa_weyl(self) -> None:
        """Verify subtraction modes, full phase diagram, and mirror duality."""
        q_tsu3 = mq.t_su(3)
        hd_auto = mq.hasse_diagram(q_tsu3, mode="auto")
        hd_dec = mq.hasse_diagram(q_tsu3, mode="decorated")
        hd_df = mq.hasse_diagram(q_tsu3, mode="decay_fission")
        assert len(hd_auto) == len(hd_dec) == len(hd_df) == 3
        assert len(hd_auto.edges) == len(hd_dec.edges) == len(hd_df.edges) == 2

        hd_add = mq.hasse_diagram(
            "(1)-[2]", mode="addition", max_depth=1, rank_limit=3
        )
        assert len(hd_add) == 30
        assert len(hd_add.edges) == 29
        assert int(hd_add[0].dim_cb) == 1
        assert all(
            v == 0 and int(hd_add[u].dim_cb) > int(hd_add[0].dim_cb)
            for u, v, _ in hd_add.edges
        )
        assert {d["types"][0] for _, _, d in hd_add.edges} == {
            "A1",
            "A2",
            "A3",
            "a2",
            "a3",
            "c2",
            "c3",
            "b3",
            "g2",
        }

        for q_spec in ("(2)-[4]", q_tsu3):
            hd_cb = mq.hasse_diagram(q_spec, branch="coulomb")
            hd_hb = mq.hasse_diagram(q_spec, branch="higgs")
            hd_full = mq.hasse_diagram(q_spec, branch="full")
            assert len(hd_cb) == 3 and len(hd_cb.edges) == 2
            assert len(hd_hb) == 3 and len(hd_hb.edges) == 2
            assert len(hd_full) == 6 and len(hd_full.edges) == 6

        hd_tsu4_cb = mq.hasse_diagram(mq.t_su(4)).transitive_reduction()
        hd_tsu4_hb = mq.hasse_diagram(
            mq.t_su(4), branch="higgs"
        ).transitive_reduction()
        assert hd_tsu4_cb.dual_diagram().is_isomorphic(hd_tsu4_hb) is True
        assert (
            hd_tsu4_cb.is_isomorphic(mq.nilpotent_orbit_hasse_diagram("A3"))
            is True
        )

        nw_hd = hd_tsu4_hb.namikawa_weyl_group()
        nw_fn = mq.namikawa_weyl_group(mq.t_su(4), branch="higgs")
        assert nw_hd["label"] == "S4" and nw_hd["order"] == 24
        assert nw_fn == nw_hd

    def test_wreathing_and_mitosis_stratifications(self) -> None:
        """Verify S2/S3 wreathing on D4^(1)/E6^(1) and mitosis=True splits."""
        q_d4 = mq.affine_dynkin_quiver("D4")
        hd_d4_s2 = mq.hasse_diagram(q_d4, wreathing="S2")
        hd_d4_s3 = mq.hasse_diagram(q_d4, wreathing="S3")
        assert len(hd_d4_s2) == 3
        assert [d["types"][0] for _, _, d in hd_d4_s2.edges] == ["A1", "b3"]
        assert len(hd_d4_s3) == 4
        assert [d["types"][0] for _, _, d in hd_d4_s3.edges] == [
            "A1",
            "m",
            "g2",
        ]

        q_e6 = mq.affine_dynkin_quiver("E6")
        hd_e6_s2 = mq.hasse_diagram(q_e6, wreathing="S2")
        assert len(hd_e6_s2) == 3
        assert [d["types"][0] for _, _, d in hd_e6_s2.edges] == ["c3", "f4"]

        q_mit = Quiver("[4]-(2)-(2)-[4]")
        hd_mit = mq.hasse_diagram(q_mit, mitosis=True)
        hd_nomit = mq.hasse_diagram(q_mit, mitosis=False)
        assert len(hd_mit) == 8
        assert len(hd_nomit) == 6
        root_out_mit = [d["types"][0] for u, _, d in hd_mit.edges if u == 0]
        assert root_out_mit == ["A3", "A3"]

    def test_slice_aware_orbit_identification_and_latex_edge_formatting(
        self,
    ) -> None:
        """Verify Stage 1 A--G slice disambiguation and TikZ edge LaTeX."""
        # Ground-truth FJLS (arXiv:1502.05770) and Kraft--Procesi
        # (arXiv:1711.02378) top slices distinguishing equidimensional pairs:
        dag_f4 = NilpotentOrbitCatalog.closure_hasse_diagram("F4")
        assert dag_f4.edges["B3", "F4(a3)"]["slice"] == "G2"
        assert dag_f4.edges["C3", "F4(a3)"]["slice"] == "4G2"

        dag_so10 = NilpotentOrbitCatalog.closure_hasse_diagram("SO(10)")
        assert dag_so10.edges["[7, 1, 1, 1]", "[5, 3, 1, 1]"]["slice"] == "D4"
        assert dag_so10.edges["[5, 5]", "[5, 3, 1, 1]"]["slice"] == "A3"

        # Equidimensional pairs with identical unlabeled closure posets,
        # tested with quiver-subtraction / FJLS synonym remapping:
        equidim_cases: list[tuple[str, str, str]] = [
            ("E6", "A4", "D4"),
            ("F4", "B3", "C3"),
            ("SO(10)", "[7, 1, 1, 1]", "[5, 5]"),
        ]
        for alg, lbl_a, lbl_b in equidim_cases:
            hd_a = _hasse_diagram_from_orbit_closure(
                alg, lbl_a, use_synonyms=True
            )
            hd_b = _hasse_diagram_from_orbit_closure(
                alg, lbl_b, use_synonyms=True
            )
            assert hd_a.identify_nilpotent_orbit(alg).labels == [lbl_a]
            assert hd_b.identify_nilpotent_orbit(alg).labels == [lbl_b]
            with pytest.warns(MqtoolsWarning, match="isomorphic closure"):
                unlabeled = hd_a.identify_nilpotent_orbit(
                    alg, match_slices=False
                )
                assert set(unlabeled.labels) == {lbl_a, lbl_b}

        # Live public HasseDiagram orbit identification on unitary and wreathed
        # non-simply-laced quivers:
        q_a7_4211 = mq.t_su([1] * 8, mq.dual_partition([4, 2, 1, 1]))
        q_a7_332 = mq.t_su([1] * 8, mq.dual_partition([3, 3, 2]))
        assert mq.hasse_diagram(q_a7_4211).identify_nilpotent_orbit(
            "A7"
        ).labels == ["[4, 2, 1, 1]"]
        assert mq.hasse_diagram(q_a7_332).identify_nilpotent_orbit(
            "A7"
        ).labels == ["[3, 3, 2]"]
        assert mq.hasse_diagram(
            mq.affine_dynkin_quiver("D4"), wreathing="S2"
        ).identify_nilpotent_orbit("B3", strict_poset=True).labels == [
            "[3, 1, 1, 1, 1]"
        ]
        assert mq.hasse_diagram(
            mq.affine_dynkin_quiver("D4"), wreathing="S3"
        ).identify_nilpotent_orbit("G2", strict_poset=True).labels == [
            "G2(a1)"
        ]
        assert mq.hasse_diagram(
            mq.affine_dynkin_quiver("E6"), wreathing="S2"
        ).identify_nilpotent_orbit("F4", strict_poset=True).labels == ["~A1"]

        # Public TikZ rendering of FJLS, ICSS, and wreathed slice tokens:
        tikz_e8 = mq.nilpotent_orbit_hasse_diagram("E8").to_tikz()
        for tok in (r"10G_{2}", r"\mu", r"\chi", "m'"):
            assert tok in tikz_e8

        tikz_e7_ohd = mq.nilpotent_orbit_hasse_diagram(
            "E7", root_orbit="A4+A1", min_dim=100
        ).to_tikz()
        assert r"a_{2}/\mathfrak{S}_{2}" in tikz_e7_ohd
        assert "a_{2}^{+}" in tikz_e7_ohd

        tikz_e6_ohd = mq.nilpotent_orbit_hasse_diagram("E6").to_tikz()
        assert r"\begin{tikzpicture}" in tikz_e6_ohd
        assert r"\tau" in tikz_e6_ohd

        tikz_d4_s3 = mq.hasse_diagram(
            mq.affine_dynkin_quiver("D4"), wreathing="S3"
        ).to_tikz()
        assert "A_{1}" in tikz_d4_s3 and "g_{2}" in tikz_d4_s3

        tikz_q4_dec = (
            Quiver.from_string("(1)-(2)=(1,2)=(3)-(3)@")
            .hasse_diagram(decorated=True)
            .to_tikz()
        )
        assert r"\mathcal{J}_{2,3}" in tikz_q4_dec


    def test_orbit_hasse_diagram_theories_extremals_and_isomorphism(
        self,
    ) -> None:
        """Verify `OrbitHasseDiagram` extremals and diagram isomorphism."""
        ohd_g2 = mq.nilpotent_orbit_hasse_diagram("G2")
        assert ohd_g2.get_minimal_theories() == ["0"]
        assert ohd_g2.get_maximal_theories() == ["G2"]
        assert "0" in ohd_g2.theories
        assert ohd_g2.theories["0"].dim == 0

        hd_tsu3 = mq.hasse_diagram(mq.t_su(3))
        ohd_a2 = mq.nilpotent_orbit_hasse_diagram("A2")
        assert hd_tsu3.is_isomorphic(ohd_a2)
        assert ohd_a2.is_isomorphic(hd_tsu3)
        assert ohd_a2.is_isomorphic(ohd_a2)
