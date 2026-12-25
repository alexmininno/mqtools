r"""Tests for Hasse diagrams, deformation diagrams, TikZ export, and spine CLI.

Covers `HasseDiagram` symplectic leaf stratification, poset-aware nilpotent
orbit identification, dynamic Kleinian and non-simply-laced evaluation,
`DeformerDiagram` (`deformation_diagram`) DAG construction and dimension
layouts, `BaseDiagram` persistence round-trips, Matplotlib callout cards
(`draw_quivers`), node sizing, self-loop placement, per-node RGB/HTML/`xcolor`
coloring in Matplotlib and TikZ, and `mqtools.diagrams.cli` spine plotting.
"""

from __future__ import annotations

import io
import math
import re
import sys
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pytest
from matplotlib.collections import PathCollection
from matplotlib.figure import Figure
from matplotlib.patches import FancyBboxPatch, PathPatch

import mqtools as mq
from mqtools import MqtoolsWarning, NilpotentOrbitCatalog, Quiver, QuiverNode


class TestHasseDiagramAndNilpotentOrbits:
    """Test `HasseDiagram` construction, stratification, and orbit posets."""

    def test_top_level_diagram_and_visualization_exports(self) -> None:
        """Verify hoisted diagram/plotting symbols and natural label sorting."""
        expected = (
            "HasseDiagram",
            "DeformerDiagram",
            "hasse_diagram",
            "deformer_diagram",
            "deformation_diagram",
            "interactive_spine_plot",
            "plot_quiver",
            "plot_quivers",
            "to_tikz",
            "tikz_preamble",
            "sort_algebra_labels",
        )
        for name in expected:
            assert hasattr(mq, name), f"Missing top-level export: {name}"
            assert name in mq.__all__, f"{name} missing from mqtools.__all__"

        labels = ["A10^(1)", "A2^(1)", "SU(10)", "SU(2)", "E6^(1)", "D4^(1)"]
        assert mq.sort_algebra_labels(labels) == [
            "A2^(1)",
            "A10^(1)",
            "D4^(1)",
            "E6^(1)",
            "SU(2)",
            "SU(10)",
        ]

    def test_hasse_diagram_stratification_and_nilpotent_orbit_matching(
        self,
    ) -> None:
        """Verify leaf stratification, Kleinian slices, and bad guards."""
        hd_su3 = mq.t_su(3).hasse_diagram()
        orbits_a2 = hd_su3.identify_nilpotent_orbit("A2")
        assert [o.partition for o in orbits_a2] == [[3]]
        assert orbits_a2[0].dim == 6

        hd_su6 = mq.hasse_diagram(mq.t_su(6))
        assert len(hd_su6) == 11
        assert len(hd_su6.edges) == 12
        assert hd_su6.get_minimal_theories() == [10]
        orbits_a5 = hd_su6.identify_nilpotent_orbit("A5")
        assert [o.partition for o in orbits_a5] == [[6]]
        assert orbits_a5[0].dim == 30

        cb_counts: dict[int, int] = {}
        for q_leaf in hd_su6.theories.values():
            cb = int(q_leaf.dim_cb)
            cb_counts[cb] = cb_counts.get(cb, 0) + 1
        assert cb_counts[12] == 2 and cb_counts[9] == 2

        hd_e6 = mq.affine_dynkin_quiver("E6").hasse_diagram()
        assert [o.label for o in hd_e6.identify_nilpotent_orbit("E6")] == ["A1"]
        hd_e8 = mq.affine_dynkin_quiver("E8").hasse_diagram()
        assert [o.label for o in hd_e8.identify_nilpotent_orbit("E8")] == ["A1"]

        hd_g2 = mq.affine_dynkin_quiver("G2").hasse_diagram()
        assert len(hd_g2) == 2
        assert hd_g2.get_spines()["Main KP Branch"] == ["G2^(1)"]

        q_sqcd = Quiver(
            [
                QuiverNode(2, is_flavor=True),
                2,
                2,
                QuiverNode(2, is_flavor=True),
            ],
            [(0, 1, 1), (1, 2, 2), (2, 3, 1)],
        )
        hd_sqcd = q_sqcd.hasse_diagram()
        assert len(hd_sqcd) == 7
        min_ids = hd_sqcd.get_minimal_theories()
        assert [int(hd_sqcd[i].dim_cb) for i in min_ids] == [0]
        assert hd_sqcd.get_spines()["Main KP Branch"] == [
            "A1^(1)",
            "A1^(1)",
            "A3",
            "A3",
        ]

        bad_q = Quiver("[2]-(2)")
        with pytest.raises(ValueError, match="allow_bad_quivers=True"):
            bad_q.hasse_diagram()
        hd_bad = bad_q.hasse_diagram(allow_bad_quivers=True)
        assert len(hd_bad) == 2

    def test_poset_aware_nilpotent_orbit_identification_and_closure_dominance(
        self,
    ) -> None:
        """Verify equidimensional orbit filtering and Spaltenstein posets."""
        q_4211 = mq.t_su([1] * 8, mq.dual_partition([4, 2, 1, 1]))
        q_332 = mq.t_su([1] * 8, mq.dual_partition([3, 3, 2]))
        hd_4211 = mq.HasseDiagram(q_4211)
        hd_332 = mq.HasseDiagram(q_332)

        res_4211 = hd_4211.identify_nilpotent_orbit("SU(8)")
        res_332 = hd_332.identify_nilpotent_orbit("SU(8)")
        assert [o.label for o in res_4211] == ["[4, 2, 1, 1]"]
        assert [o.label for o in res_332] == ["[3, 3, 2]"]

        with pytest.warns(MqtoolsWarning, match="check_poset=False"):
            both = hd_4211.identify_nilpotent_orbit("SU(8)", check_poset=False)
            assert len(both) == 2

        q_52211 = mq.t_su([1] * 11, mq.dual_partition([5, 2, 2, 1, 1]))
        q_4331 = mq.t_su([1] * 11, mq.dual_partition([4, 3, 3, 1]))
        orb_52211 = mq.HasseDiagram(q_52211).identify_nilpotent_orbit("SU(11)")
        orb_4331 = mq.HasseDiagram(q_4331).identify_nilpotent_orbit("SU(11)")
        assert [o.label for o in orb_52211] == ["[5, 2, 2, 1, 1]"]
        assert [o.label for o in orb_4331] == ["[4, 3, 3, 1]"]

        d4_orbs = {
            o.label: o for o in NilpotentOrbitCatalog.get_orbits("SO(8)")
        }
        assert not d4_orbs["[2, 2, 2, 2]^I"].dominates(
            d4_orbs["[2, 2, 2, 2]^II"]
        )
        assert d4_orbs["[3, 2, 2, 1]"].dominates(d4_orbs["[2, 2, 2, 2]^I"])

        assert (
            NilpotentOrbitCatalog.closure_hasse_diagram("E6").number_of_edges()
            == 24
        )
        assert (
            NilpotentOrbitCatalog.closure_hasse_diagram("E7").number_of_edges()
            == 66
        )
        assert (
            NilpotentOrbitCatalog.closure_hasse_diagram("E8").number_of_edges()
            == 100
        )
        e8_orbs = {o.label: o for o in NilpotentOrbitCatalog.get_orbits("E8")}
        assert e8_orbs["E6"].dominates(e8_orbs["E6(a1)"])
        assert not e8_orbs["E6"].dominates(e8_orbs["D5+A2"])
        assert not e8_orbs["A5"].dominates(e8_orbs["D5(a1)"])

    def test_hasse_dynamic_kleinian_nsl_unframe_invariance_and_quotient_cones(
        self,
    ) -> None:
        """Verify daughter Kleinian/NSL checks, unframing, and dual edges."""
        k4 = Quiver(
            [1, 1, 1, 1],
            [
                (0, 1, 1),
                (0, 2, 1),
                (0, 3, 1),
                (1, 2, 1),
                (1, 3, 1),
                (2, 3, 1),
            ],
        )
        hd_auto = mq.hasse_diagram(k4)
        hd_explicit = mq.hasse_diagram(k4, include_kleinian=True)
        assert len(hd_auto) == len(hd_explicit) == 3
        assert sorted(int(q.dim_cb) for q in hd_auto.theories.values()) == [
            0,
            1,
            3,
        ]

        q_framed_box = Quiver("1 - 2 - 3([1]) - 3([1]) - 2 - 1")
        hd_fold = mq.hasse_diagram(
            q_framed_box, quotients="SO", quotient_depth_limit=1
        )
        all_kp = {
            lbl
            for _, _, d in hd_fold.edges
            for lbl in d.get("kp_types", [])
        }
        assert "C2^(1)" in all_kp

        t_su5 = mq.t_su(5)
        hd_framed = t_su5.hasse_diagram()
        hd_unframed = t_su5.unframe().hasse_diagram()
        assert len(hd_framed) == len(hd_unframed) == 7
        assert hd_framed.get_spines() == hd_unframed.get_spines()

        q_framed_nsl = Quiver(
            [QuiverNode(1, is_flavor=True), 2, 3, 4, 2],
            [(0, 1, 1), (1, 2, 1), (2, 3, (1, 1, 2)), (3, 4, 1)],
        )
        hd_nsl = q_framed_nsl.hasse_diagram()
        edge_labels = [lbl for _, _, d in hd_nsl.edges for lbl in d["types"]]
        assert "C3^(1)" in edge_labels

        e6 = mq.affine_dynkin_quiver("E6")
        hd_ctor = mq.HasseDiagram(e6, quotients="SU(2)")
        hd_ctor.build()
        assert len(hd_ctor) == 4

        hd_lazy = e6.hasse_diagram(quotients="SU(2)", build=False)
        assert len(hd_lazy) == 4

        hd_tso6 = mq.t_so_even(6).hasse_diagram()
        assert any(
            nd.is_flavor and nd.algebra == "SO" for nd in hd_tso6[0].nodes
        )
        assert [
            o.partition for o in hd_tso6.identify_nilpotent_orbit("SO(6)")
        ] == [[5, 1]]

        e8_os = mq.star_quiver([[1] * 8, [1] * 8, [5, 3]], "SO_even")
        hd_e8_os = e8_os.hasse_diagram(
            quotients=["SU(2)", "G2"], max_depth=1
        )
        assert len(hd_e8_os) == 5
        edge_styles = {
            d["types"][0]: d["style"] for _, _, d in hd_e8_os.edges
        }
        assert edge_styles == {
            "e8": "solid",
            "SU(2)": "dashed",
            "G2": "dashed",
        }
        kp_targets = [
            v for _, v, d in hd_e8_os.edges if d["types"] == ["e8"]
        ]
        assert len(kp_targets) == 1
        assert int(hd_e8_os[kp_targets[0]].dim_cb) == 0

        e8 = mq.affine_dynkin_quiver("E8")
        hd_e8_usp = e8.hasse_diagram(quotients="USp(4)")
        assert len(hd_e8_usp) == 5
        spines_usp = hd_e8_usp.get_spines()
        assert len(spines_usp) == 2
        assert spines_usp["Main KP Branch"] == ["E8^(1)"]
        summary_txt = hd_e8_usp.summary()
        assert "HasseDiagram: 5 theories" in summary_txt
        assert "Spines: 2" in summary_txt

        hd_su4 = e8.hasse_diagram(quotients="SU(4)", max_depth=1)
        assert len(hd_su4) == 4
        cone_dims = sorted(int(q.dim_cb) for q in hd_su4.theories.values())
        assert cone_dims == [0, 14, 14, 29]

        q_tsu2 = Quiver("[2]-(1)")
        hd_dual = mq.HasseDiagram(q_tsu2, quotients=True, auto_build=True)
        assert len(hd_dual.edges) == 1
        _, _, ed = hd_dual.edges[0]
        assert ed["style"] == "both"
        assert ed["kp_types"] == ["A1^(1)"]
        assert ed["quotient_types"] == ["SO(2)"]

        spines_dual = hd_dual.get_spines()
        assert spines_dual["Main KP Branch"] == ["A1^(1)"]
        assert spines_dual["Quotient Jump: SO(2) (Q0 -> Q1)"] == ["SO(2)"]

        fig, ax = plt.subplots()
        hd_dual.plot(ax=ax)
        assert len(ax.patches) == 2
        assert {"A1^(1)", "SO(2)"} <= {t.get_text() for t in ax.texts}
        plt.close(fig)

        tikz_dual = hd_dual.to_tikz()
        assert "bend left=18" in tikz_dual
        assert "bend right=18" in tikz_dual
        assert "dashed" in tikz_dual

    def test_base_diagram_persistence_roundtrips(self, tmp_path: Path) -> None:
        """Verify `BaseDiagram`, `HasseDiagram`, and `DeformerDiagram` I/O.

        Args:
            tmp_path (Path): Temporary directory fixture for diagram files.
        """
        tsu3 = mq.t_su(3)
        bd = mq.BaseDiagram(tsu3)
        hd = mq.hasse_diagram(tsu3)
        dd = mq.deformation_diagram(tsu3)

        for ext in ("mqdb", "json", "pkl"):
            p_bd = tmp_path / f"bd.{ext}"
            p_hd = tmp_path / f"hd.{ext}"
            p_dd = tmp_path / f"dd.{ext}"
            bd.save(p_bd)
            hd.save(p_hd)
            dd.save(p_dd)

            assert type(mq.load(p_bd)) is mq.BaseDiagram
            assert type(mq.BaseDiagram.load(p_bd)) is mq.BaseDiagram
            loaded_hd = mq.HasseDiagram.load(p_hd)
            loaded_dd = mq.DeformerDiagram.load(p_dd)
            assert isinstance(loaded_hd, mq.HasseDiagram)
            assert isinstance(loaded_dd, mq.DeformerDiagram)
            assert len(loaded_hd) == len(hd) == 3
            assert loaded_hd.is_isomorphic(hd)
            assert [(u, v, d["types"]) for u, v, d in loaded_hd.edges] == [
                (u, v, d["types"]) for u, v, d in hd.edges
            ]
            assert [int(q.dim_cb) for q in loaded_hd.theories.values()] == [
                3,
                2,
                0,
            ]
            assert len(loaded_dd) == len(dd) == 3
            assert len(loaded_dd.edges) == len(dd.edges) == 3
            assert [(u, v, d["types"]) for u, v, d in loaded_dd.edges] == [
                (u, v, d["types"]) for u, v, d in dd.edges
            ]

        p_hd_mqdb = tmp_path / "hd.mqdb"
        with pytest.raises(TypeError, match="DeformerDiagram"):
            mq.DeformerDiagram.load(p_hd_mqdb)


class TestDeformationDiagramAndLayouts:
    """Test `DeformerDiagram` DAG construction, unframing, and layouts."""

    def test_deformation_diagram_root_unframing_and_inheritance(self) -> None:
        """Verify framed unitary root unframing and base hash inheritance."""
        q_tsu4 = mq.t_su(4)
        dd_framed = mq.deformation_diagram(q_tsu4)
        dd_unframed = mq.deformation_diagram(q_tsu4.unframe())

        assert len(dd_framed) == len(dd_unframed) == 5
        assert len(dd_framed.edges) == len(dd_unframed.edges) == 6
        assert dd_framed.is_isomorphic(dd_unframed)
        for th in dd_framed.theories.values():
            assert th.dim_hb == 6

    def test_deformation_diagram_strict_dag_fi_only_and_dimension_layouts(
        self,
    ) -> None:
        """Verify DAG acyclicity, `fi_only=True`, and dimension layouts."""
        e6_k2 = mq.affine_dynkin_quiver("E6", k=2)
        dd = mq.deformation_diagram(e6_k2)
        assert len(dd) == 9
        assert len(dd.edges) == 20
        assert nx.is_directed_acyclic_graph(dd.graph)
        assert list(nx.selfloop_edges(dd.graph)) == []
        assert {int(q.dim_hb) for q in dd.theories.values()} == {1}

        min_ids = dd.get_minimal_theories()
        assert len(min_ids) == 1
        assert int(dd[min_ids[0]].dim_cb) == 1

        fig_dim = dd.plot(layout="dimension", show=False, return_fig=True)
        fig_cb = dd.plot(layout="dim_cb", show=False, return_fig=True)
        fig_hb = dd.plot(layout="dim_hb", show=False, return_fig=True)
        assert isinstance(fig_dim, Figure)
        assert len(fig_dim.axes) == 1 and len(fig_dim.axes[0].patches) == 20
        assert isinstance(fig_cb, Figure)
        assert isinstance(fig_hb, Figure)
        colls_cb = [
            c
            for c in fig_cb.axes[0].collections
            if isinstance(c, PathCollection)
        ]
        colls_hb = [
            c
            for c in fig_hb.axes[0].collections
            if isinstance(c, PathCollection)
        ]
        y_cb = {round(float(y), 6) for y in colls_cb[0].get_offsets()[:, 1]}
        y_hb = {round(float(y), 6) for y in colls_hb[0].get_offsets()[:, 1]}
        assert len(y_cb) == 8 and max(y_cb) == 1.0 and min(y_cb) == 0.0
        assert y_hb == {0.5}
        plt.close(fig_dim)
        plt.close(fig_cb)
        plt.close(fig_hb)

        with pytest.raises(ValueError, match="Unsupported diagram layout"):
            dd.plot(layout="invalid_layout", show=False)

        t4 = mq.star_quiver([[1, 1, 1, 1]] * 3)
        dd_all = t4.deformer_diagram(check_hb=False, max_depth=1)
        dd_fi = t4.deformer_diagram(check_hb=False, fi_only=True, max_depth=1)
        assert len(dd_all) == 30
        assert len(dd_fi) == 24 and len(dd_fi.edges) == 23
        assert len(dd_fi) < len(dd_all)
        assert all(
            "^(1)" not in lbl for _, _, d in dd_fi.edges for lbl in d["types"]
        )

        dd_ctor = mq.DeformerDiagram(
            t4,
            check_hb=False,
            fi_only=True,
            max_depth=1,
        )
        dd_ctor.build()
        assert len(dd_ctor) == 24 and len(dd_ctor.edges) == 23
        assert dd_ctor.is_isomorphic(dd_fi)
        assert all(
            "^(1)" not in lbl
            for _, _, d in dd_ctor.edges
            for lbl in d["types"]
        )


class TestDiagramCalloutsPlottingAndTikZ:
    """Test Matplotlib callout cards, quiver galleries, colors, and TikZ."""

    def test_diagram_callout_cards_and_empty_quiver_rendering(self) -> None:
        r"""Verify `draw_quivers=True` callout cards and `\varnothing` cards."""
        hd = mq.hasse_diagram(mq.t_su(4))
        with pytest.raises(ValueError, match="cols must be >= 1"):
            hd.plot_theory_gallery(cols=0, show=False)

        fig_hd = hd.plot(draw_quivers=True, show=False, return_fig=True)
        assert isinstance(fig_hd, Figure)
        main_ax = fig_hd.axes[0]
        assert not any(
            isinstance(c, PathCollection) for c in main_ax.collections
        )
        assert sum(isinstance(p, FancyBboxPatch) for p in main_ax.patches) == (
            len(hd)
        )
        assert any(r"\varnothing" in t.get_text() for t in main_ax.texts)
        assert len(main_ax.child_axes) == 4
        plt.close(fig_hd)

        q_e6_k2 = mq.affine_dynkin_quiver("E6", k=2)
        fig_dd = mq.deformation_diagram(q_e6_k2).plot(
            draw_quivers=True, show=False, return_fig=True
        )
        assert isinstance(fig_dd, Figure)
        assert len(fig_dd.axes[0].child_axes) == 9
        plt.close(fig_dd)

    def test_plot_quiver_labels_node_sizing_marker_shapes_and_galleries(
        self,
    ) -> None:
        """Verify `N` vs `rank` labels, marker shapes, and `plot_quivers`."""
        plt.close("all")
        fig_os_n = mq.plot_quiver(
            "SO(8) - USp(6) - [SO(6)]",
            label="N",
            show=False,
            return_fig=True,
        )
        fig_os_r = mq.plot_quiver(
            "SO(8) - USp(6) - [SO(6)]",
            label="rank",
            show=False,
            return_fig=True,
        )
        assert [
            t.get_text() for t in fig_os_n.axes[0].texts if t.get_text().strip()
        ] == ["8", "6", "6"]
        assert [
            t.get_text() for t in fig_os_r.axes[0].texts if t.get_text().strip()
        ] == ["4", "3", "3"]
        plt.close(fig_os_n)
        plt.close(fig_os_r)

        fig_str = mq.plot_quiver(
            "SU(2) - SU(4) - [SU(4)]",
            label="rank",
            show=False,
            return_fig=True,
        )
        assert isinstance(fig_str, Figure)
        assert [
            t.get_text() for t in fig_str.axes[0].texts if t.get_text().strip()
        ] == ["1", "3", "3"]
        plt.close(fig_str)
        assert plt.get_fignums() == []

        q = mq.t_su(3)
        assert q.n == 3
        fig_seq = q.plot(
            node_size=[200, 320, 460],
            gauge_shape="h",
            flavor_shape="D",
            edge_width=1.2,
            show_legend=True,
            show=False,
            return_fig=True,
        )
        assert isinstance(fig_seq, Figure)
        colls_seq = [
            c
            for c in fig_seq.axes[0].collections
            if isinstance(c, PathCollection)
            and math.isclose(c.get_zorder(), 3.0)
        ]
        assert [[int(s) for s in c.get_sizes()] for c in colls_seq] == [
            [200, 320],
            [460],
        ]
        assert fig_seq.axes[0].get_legend() is not None
        plt.close(fig_seq)

        fig_dict = mq.plot_quiver(
            q,
            node_size={0: 210, 1: 310},
            flavor_node_size=500,
            gauge_shape="d",
            flavor_shape="^",
            font_size=8,
            show=False,
            return_fig=True,
        )
        assert isinstance(fig_dict, Figure)
        colls_dict = [
            c
            for c in fig_dict.axes[0].collections
            if isinstance(c, PathCollection)
            and math.isclose(c.get_zorder(), 3.0)
        ]
        assert [[int(s) for s in c.get_sizes()] for c in colls_dict] == [
            [210, 310],
            [500],
        ]
        plt.close(fig_dict)

        with pytest.raises(ValueError, match="Sequence node_size length"):
            q.plot(node_size=[200], show=False)

        hd = q.hasse_diagram()
        fig_hd = hd.plot(
            layout="dimension",
            draw_quivers=True,
            node_size=500,
            quiver_node_size=24,
            quiver_font_size=5,
            gauge_shape="h",
            flavor_shape="D",
            show=False,
            return_fig=True,
        )
        assert isinstance(fig_hd, Figure)
        assert len(fig_hd.axes[0].child_axes) == 2
        plt.close(fig_hd)

        fig_gal = hd.plot_theory_gallery(
            cols=2,
            node_size=260,
            flavor_node_size=400,
            font_size=7,
            gauge_shape="h",
            flavor_shape="D",
            edge_width=1.2,
            show=False,
            return_fig=True,
        )
        assert isinstance(fig_gal, Figure)
        assert len(fig_gal.axes) >= len(hd)
        plt.close(fig_gal)

        fig_map = mq.plot_quivers(
            {
                "T[SU(3)]": mq.t_su(3),
                "OS chain": "SO(4) - [USp(4)]",
                "Framed star": Quiver("1 - 2([2]) - 1"),
                "Empty": Quiver([]),
            },
            title="Benchmark Gallery",
            label=["N", "algebra", "excess", "N"],
            show=False,
            return_fig=True,
        )
        assert isinstance(fig_map, Figure)
        assert len(fig_map.axes) == 4
        assert len(fig_map.legends) == 1
        plt.close(fig_map)

        fig_grid = mq.plot_quivers(
            [mq.t_su(3), mq.affine_dynkin_quiver("A2")],
            titles=["Linear", "Necklace"],
            layout=["linear", "circular"],
            cols=2,
            show=False,
            return_fig=True,
        )
        assert isinstance(fig_grid, Figure)
        assert [ax.get_title() for ax in fig_grid.axes] == [
            "Linear",
            "Necklace",
        ]
        plt.close(fig_grid)

        with pytest.raises(ValueError, match="titles length"):
            mq.plot_quivers(["1 - [2]"], titles=["a", "b"], show=False)
        with pytest.raises(ValueError, match="cols must be >= 1"):
            mq.plot_quivers(["1 - [2]"], cols=0, show=False)
        assert plt.get_fignums() == []

    def test_circular_self_loop_angle_selection_and_scaling(self) -> None:
        """Verify screen-space self-loop angles and `sqrt(node_size)` scale."""
        plt.close("all")
        fig_iso = mq.plot_quiver(
            "(2)@", layout="linear", show=False, return_fig=True
        )
        fig_leaf = mq.plot_quiver(
            "(2)@ - (3)", layout="linear", show=False, return_fig=True
        )
        fig_chain = mq.plot_quiver(
            "(1) - (2)@ - (1)", layout="linear", show=False, return_fig=True
        )
        ext_iso = [
            p for p in fig_iso.axes[0].patches if isinstance(p, PathPatch)
        ][0].get_path().get_extents()
        ext_leaf = [
            p for p in fig_leaf.axes[0].patches if isinstance(p, PathPatch)
        ][0].get_path().get_extents()
        ext_chain = [
            p for p in fig_chain.axes[0].patches if isinstance(p, PathPatch)
        ][0].get_path().get_extents()
        assert 0.5 * (ext_iso.y0 + ext_iso.y1) > 10.0
        assert 0.5 * (ext_leaf.x0 + ext_leaf.x1) < -10.0
        assert 0.5 * (ext_chain.y0 + ext_chain.y1) > 10.0
        plt.close(fig_iso)
        plt.close(fig_leaf)
        plt.close(fig_chain)

        q_hub6 = Quiver(
            ["U(6)"] + ["U(1)"] * 6,
            [(0, 0, 1)] + [(0, k, 1) for k in range(1, 7)],
        )
        fig_hub6 = q_hub6.plot(show=False, return_fig=True)
        assert (
            sum(isinstance(p, PathPatch) for p in fig_hub6.axes[0].patches)
            == 1
        )
        plt.close(fig_hub6)

        fig_small = mq.plot_quiver(
            "[3] - 2@2", node_size=225, show=False, return_fig=True
        )
        fig_large = mq.plot_quiver(
            "[3] - 2@2", node_size=900, show=False, return_fig=True
        )
        assert isinstance(fig_small, Figure) and isinstance(fig_large, Figure)
        patches_small = [
            p for p in fig_small.axes[0].patches if isinstance(p, PathPatch)
        ]
        patches_large = [
            p for p in fig_large.axes[0].patches if isinstance(p, PathPatch)
        ]
        assert len(patches_small) == 1 and len(patches_large) == 1
        ext_small = patches_small[0].get_path().get_extents()
        ext_large = patches_large[0].get_path().get_extents()
        assert math.isclose(
            ext_large.width / ext_small.width, 2.0, rel_tol=1e-3
        )
        assert any(t.get_text() == "2" for t in fig_large.axes[0].texts)
        plt.close(fig_small)
        plt.close(fig_large)
        assert plt.get_fignums() == []

    def test_default_matplotlib_os_transparency_vs_opaque_tikz(self) -> None:
        r"""Verify Matplotlib `0.35` alpha on `SO`/`USp` vs opaque TikZ."""
        plt.close("all")
        q_os_mix = Quiver("SO(8) - USp(6) - U(2) - [SO(6)]")

        fig = q_os_mix.plot(show_legend=True, show=False, return_fig=True)
        assert isinstance(fig, Figure)
        fig.canvas.draw()
        ax = fig.axes[0]

        bg_colls = [
            c
            for c in ax.collections
            if isinstance(c, PathCollection)
            and math.isclose(c.get_zorder(), 2.8)
        ]
        fg_colls = [
            c
            for c in ax.collections
            if isinstance(c, PathCollection)
            and math.isclose(c.get_zorder(), 3.0)
        ]
        assert len(bg_colls) == 2
        assert len(fg_colls) == 2

        g_faces = fg_colls[0].get_facecolor()
        f_faces = fg_colls[1].get_facecolor()
        assert np.allclose(g_faces[0], (1.0, 0.0, 0.0, 0.35))
        assert np.allclose(g_faces[1], (0.0, 0.0, 1.0, 0.35))
        assert np.allclose(
            g_faces[2],
            (165.0 / 255.0, 223.0 / 255.0, 243.0 / 255.0, 1.0),
        )
        assert np.allclose(f_faces[0], (1.0, 0.0, 0.0, 0.35))

        for coll in fg_colls:
            edges = coll.get_edgecolor()
            assert np.allclose(edges[:, 3], 1.0)
            assert np.allclose(edges[:, :3], 0.0)
        plt.close(fig)

        fig_u = mq.plot_quiver(
            "U(1) - U(2) - [U(3)]", show=False, return_fig=True
        )
        assert isinstance(fig_u, Figure)
        assert not any(
            isinstance(c, PathCollection) and math.isclose(c.get_zorder(), 2.8)
            for c in fig_u.axes[0].collections
        )
        plt.close(fig_u)

        tikz_default = q_os_mix.to_tikz()
        assert ",fill=red]" in tikz_default
        assert ",fill=blue]" in tikz_default
        assert r"\definecolor" not in tikz_default
        assert "!35" not in tikz_default
        assert "opacity" not in tikz_default
        assert mq.to_tikz("SO(8) - USp(6)") == (
            Quiver("SO(8) - USp(6)").to_tikz()
        )

    def test_custom_node_colors_rgb_html_and_xcolor_in_plots_and_tikz(
        self,
    ) -> None:
        r"""Verify RGB, HTML hex, and `xcolor` fills in Matplotlib and TikZ."""
        plt.close("all")
        q_os = Quiver("SO(8) - USp(6) - [SO(6)]")
        rgb8_spec = {"SO": (230, 57, 70), "USp": (69, 123, 157)}
        fig_rgb8 = q_os.plot(
            node_color=rgb8_spec, show=False, return_fig=True
        )
        assert isinstance(fig_rgb8, Figure)
        fg8 = [
            c
            for c in fig_rgb8.axes[0].collections
            if isinstance(c, PathCollection)
            and math.isclose(c.get_zorder(), 3.0)
        ]
        assert np.allclose(
            fg8[0].get_facecolor()[0],
            (230 / 255, 57 / 255, 70 / 255, 1.0),
        )
        assert np.allclose(
            fg8[0].get_facecolor()[1],
            (69 / 255, 123 / 255, 157 / 255, 1.0),
        )
        assert np.allclose(
            fg8[1].get_facecolor()[0],
            (230 / 255, 57 / 255, 70 / 255, 1.0),
        )
        plt.close(fig_rgb8)
        tikz_rgb8 = q_os.to_tikz(node_color=rgb8_spec)
        assert tikz_rgb8.count(r"\definecolor{mqcol1}{HTML}{E63946}") == 1
        assert tikz_rgb8.count(r"\definecolor{mqcol2}{HTML}{457B9D}") == 1
        assert tikz_rgb8.count(",fill=mqcol1]") == 2
        assert tikz_rgb8.count(",fill=mqcol2]") == 1
        assert q_os.to_latex(node_color=rgb8_spec) == tikz_rgb8

        rgbf_spec = {"SO": (0.9, 0.2, 0.3), "USp": (0.1, 0.4, 0.8)}
        fig_rgbf = mq.plot_quiver(
            q_os, node_color=rgbf_spec, show=False, return_fig=True
        )
        assert isinstance(fig_rgbf, Figure)
        fgf = [
            c
            for c in fig_rgbf.axes[0].collections
            if isinstance(c, PathCollection)
            and math.isclose(c.get_zorder(), 3.0)
        ]
        assert np.allclose(fgf[0].get_facecolor()[0], (0.9, 0.2, 0.3, 1.0))
        assert np.allclose(fgf[0].get_facecolor()[1], (0.1, 0.4, 0.8, 1.0))
        plt.close(fig_rgbf)
        tikz_rgbf = mq.to_tikz(q_os, node_color=rgbf_spec)
        assert r"\definecolor{mqcol1}{HTML}{E6334C}" in tikz_rgbf
        assert r"\definecolor{mqcol2}{HTML}{1A66CC}" in tikz_rgbf

        q4 = Quiver("U(1) - U(2) - U(3) - U(4)")
        hex_seq = ["#E63946", "457B9D", "#F80", "0x2A9D8F"]
        fig_hex = q4.plot(node_color=hex_seq, show=False, return_fig=True)
        assert isinstance(fig_hex, Figure)
        fgh = [
            c
            for c in fig_hex.axes[0].collections
            if isinstance(c, PathCollection)
            and math.isclose(c.get_zorder(), 3.0)
        ]
        assert np.allclose(
            fgh[0].get_facecolor()[2], (1.0, 0x88 / 255, 0.0, 1.0)
        )
        plt.close(fig_hex)
        tikz_hex = q4.to_tikz(node_color=hex_seq)
        for code in ("E63946", "457B9D", "FF8800", "2A9D8F"):
            assert f"{{HTML}}{{{code}}}" in tikz_hex

        xbase_spec = {
            0: "purple",
            1: "darkgray",
            2: "red!30",
            3: "blue!25!yellow",
        }
        fig_xb = q4.plot(node_color=xbase_spec, show=False, return_fig=True)
        assert isinstance(fig_xb, Figure)
        fg_xb = [
            c
            for c in fig_xb.axes[0].collections
            if isinstance(c, PathCollection)
            and math.isclose(c.get_zorder(), 3.0)
        ]
        assert np.allclose(fg_xb[0].get_facecolor()[0], (0.75, 0.0, 0.25, 1.0))
        assert np.allclose(
            fg_xb[0].get_facecolor()[1], (0.25, 0.25, 0.25, 1.0)
        )
        assert np.allclose(fg_xb[0].get_facecolor()[2], (1.0, 0.7, 0.7, 1.0))
        assert np.allclose(
            fg_xb[0].get_facecolor()[3], (0.75, 0.75, 0.25, 1.0)
        )
        plt.close(fig_xb)
        tikz_xb = q4.to_tikz(node_color=xbase_spec)
        assert r"\definecolor" not in tikz_xb
        assert ",fill=purple]" in tikz_xb
        assert ",fill=darkgray]" in tikz_xb
        assert ",fill=red!30]" in tikz_xb
        assert ",fill=blue!25!yellow]" in tikz_xb

        dvips_spec = {"SO": "BrickRed", "USp": "RoyalBlue!40!white"}
        fig_dv = q_os.plot(node_color=dvips_spec, show=False, return_fig=True)
        assert isinstance(fig_dv, Figure)
        fg_dv = [
            c
            for c in fig_dv.axes[0].collections
            if isinstance(c, PathCollection)
            and math.isclose(c.get_zorder(), 3.0)
        ]
        assert np.allclose(fg_dv[0].get_facecolor()[0], (0.72, 0.0, 0.0, 1.0))
        assert np.allclose(fg_dv[0].get_facecolor()[1], (0.6, 0.8, 1.0, 1.0))
        plt.close(fig_dv)
        tikz_dv = q_os.to_tikz(node_color=dvips_spec)
        assert r"\definecolor{mqcol1}{HTML}{B80000}" in tikz_dv
        assert r"\definecolor{mqcol2}{HTML}{99CCFF}" in tikz_dv

    def test_node_color_precedence_alpha_legends_and_validation(self) -> None:
        """Verify `node_color` precedence, `U`/`SU` legends, and guards."""
        plt.close("all")
        q_usu = Quiver("U(2) - SU(3) - [U(4)]")
        fig_usu = q_usu.plot(
            node_color={"U": "teal", "SU": "orange", "flavor": "lightgray"},
            node_alpha=0.5,
            show=False,
            return_fig=True,
        )
        assert isinstance(fig_usu, Figure)
        leg = fig_usu.axes[0].get_legend()
        assert leg is not None
        leg_labels = [t.get_text() for t in leg.get_texts()]
        assert "U" in leg_labels and "SU" in leg_labels
        fg_usu = [
            c
            for c in fig_usu.axes[0].collections
            if isinstance(c, PathCollection)
            and math.isclose(c.get_zorder(), 3.0)
        ]
        assert np.allclose(fg_usu[0].get_facecolor()[0], (0.0, 0.5, 0.5, 0.5))
        assert np.allclose(fg_usu[0].get_facecolor()[1], (1.0, 0.5, 0.0, 0.5))
        assert np.allclose(fg_usu[1].get_facecolor()[0], (0.0, 0.5, 0.5, 0.5))
        plt.close(fig_usu)

        fig_grid = mq.plot_quivers(
            ["SO(4) - [USp(4)]", "U(1) - [U(2)]"],
            node_color={"SO": "BrickRed", "USp": "RoyalBlue"},
            node_alpha=0.6,
            show=False,
            return_fig=True,
        )
        assert isinstance(fig_grid, Figure)
        assert len(fig_grid.legends) == 1
        plt.close(fig_grid)

        hd_os = mq.t_so_even(4).hasse_diagram()
        fig_hd_os = hd_os.plot(
            draw_quivers=True,
            node_color="RoyalBlue!20",
            quiver_node_color={"SO": "BrickRed", "USp": "RoyalBlue"},
            quiver_node_alpha=0.45,
            show=False,
            return_fig=True,
        )
        assert isinstance(fig_hd_os, Figure)
        assert len(fig_hd_os.axes[0].child_axes) == 2
        plt.close(fig_hd_os)
        fig_gal_os = hd_os.plot_theory_gallery(
            node_color={"SO": "red!35", "USp": "blue!35"},
            show=False,
            return_fig=True,
        )
        assert isinstance(fig_gal_os, Figure)
        assert len(fig_gal_os.axes) == 3
        plt.close(fig_gal_os)

        with pytest.raises(ValueError, match="8-bit integer RGB"):
            q_usu.plot(node_color=(256, 0, 0), show=False)
        with pytest.raises(ValueError, match="Normalized float RGB"):
            q_usu.to_tikz(node_color=(1.5, 0.0, 0.0))
        with pytest.raises(ValueError, match="xcolor mix percentage"):
            q_usu.to_tikz(node_color="red!120")
        with pytest.raises(ValueError, match="Invalid HTML hexadecimal"):
            q_usu.plot(node_color="#12345", show=False)
        with pytest.raises(
            ValueError, match="Unrecognized node_color dictionary"
        ):
            q_usu.plot(node_color={"BAD_KEY": "red"}, show=False)
        with pytest.raises(ValueError, match="Sequence node_color length"):
            q_usu.plot(node_color=["red"], show=False)
        with pytest.raises(ValueError, match="node_alpha must lie in"):
            q_usu.plot(node_alpha=1.5, show=False)
        with pytest.raises(TypeError, match="node_alpha must be a float"):
            q_usu.plot(node_alpha=True, show=False)
        assert plt.get_fignums() == []

    def test_diagram_tikz_export_linear_summaries_and_scipy_fallback(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        r"""Verify diagram TikZ export, linear summaries, and spring fallback.

        Args:
            monkeypatch (pytest.MonkeyPatch): Pytest monkeypatch fixture for
                simulating an environment without `scipy`.
        """
        q_tsu = mq.t_su([1, 1, 1, 1], [2, 2])
        assert q_tsu.summary().splitlines()[0] == "(1) - (2)([U(2)]) - (1)"
        q_tso = mq.t_so_odd([1] * 6, [3, 2, 2])
        assert q_tso.summary().splitlines()[0] == (
            "(SO(1)) - (USp(2)) - (SO(3)) - (USp(4))([SO(1)]) - "
            "(SO(4))([USp(2)]) - (USp(2))"
        )

        hd = mq.hasse_diagram(mq.t_su(4))
        tikz_hd = hd.to_tikz()
        assert r"\begin{tikzpicture}" in tikz_hd
        assert "(Q0)" in tikz_hd and "(Q1)" in tikz_hd and "(Q4)" in tikz_hd
        assert mq.to_tikz(hd) == tikz_hd
        assert hd.to_latex() == tikz_hd

        dd = mq.deformation_diagram(Quiver("1 - 2([2]) - 1"))
        tikz_dd = dd.to_tikz(layout="hierarchical", show_dim=False)
        assert r"\begin{tikzpicture}" in tikz_dd
        assert (
            r"A_{3}\; (\times 1)" in tikz_dd
            and r"A_{2}\; (\times 1)" in tikz_dd
        )
        assert "(d=" not in tikz_dd

        hd_su3 = mq.hasse_diagram(mq.t_su(3))
        monkeypatch.setitem(sys.modules, "scipy", None)
        monkeypatch.setitem(sys.modules, "scipy.optimize", None)
        tikz_sp = hd_su3.to_tikz(layout="spring", scale=1.5)
        assert r"\begin{tikzpicture}" in tikz_sp
        assert all(f"(Q{k})" in tikz_sp for k in range(3))
        pts = [
            (float(x), float(y))
            for x, y in re.findall(
                r"\(Q\d+\)\s+at\s+\(([-\d.]+),\s*([-\d.]+)\)", tikz_sp
            )
        ]
        assert len(pts) == 3
        assert all(math.isfinite(x) and math.isfinite(y) for x, y in pts)
        assert len(set(pts)) == 3


class TestDiagramsSpineCLI:
    """Test `mqtools.diagrams.cli` spine extraction and selectors."""

    def test_multi_jump_spines_dual_edge_specialization_and_kleinian_matching(
        self,
    ) -> None:
        """Verify multi-jump spines, dual-edge styles, and `A2` vs `A2^(1)`."""
        hd_e8 = mq.hasse_diagram(
            mq.affine_dynkin_quiver("E8"),
            quotients="SU(2)",
            quotient_depth_limit=2,
            max_quotient_jumps=2,
        )
        spines = hd_e8.get_spines()
        assert len(spines) == 3
        for s_name, seq in spines.items():
            assert len(seq) >= 1, f"Empty spine {s_name}"
        assert any(seq.count("SU(2)") == 2 for seq in spines.values())

        figs = mq.interactive_spine_plot(
            hd_e8, spine_choice="all", show=False, return_fig=True
        )
        assert isinstance(figs, list) and len(figs) == 3
        assert all(
            len(f.axes) == 1 and len(f.axes[0].patches) >= 1 for f in figs
        )
        for f in figs:
            plt.close(f)

        hd_both = mq.hasse_diagram("[2]-(1)", quotients=True)
        figs_both = mq.interactive_spine_plot(
            hd_both, spine_choice="all", show=False, return_fig=True
        )
        assert isinstance(figs_both, list) and len(figs_both) == 2
        styles_fig0 = {
            p.get_linestyle()
            for ax in figs_both[0].axes
            for p in ax.patches
        }
        styles_fig1 = {
            p.get_linestyle()
            for ax in figs_both[1].axes
            for p in ax.patches
        }
        assert "dashed" not in styles_fig0 and "--" not in styles_fig0
        assert any(ls in ("--", "dashed") for ls in styles_fig1)
        for f in figs_both:
            plt.close(f)

        hd_su6 = mq.t_su(6).hasse_diagram()
        spine = hd_su6.get_spines()["Main KP Branch"]
        assert "A2" in spine and "A2^(1)" in spine

        fig_main = hd_su6.plot_spines(
            spine_choice="Main KP Branch",
            layout="dimension",
            draw_quivers=True,
            show=False,
            return_fig=True,
        )
        assert isinstance(fig_main, Figure)
        assert len(fig_main.axes[0].child_axes) == 8
        plt.close(fig_main)

        hd_e6_q = mq.affine_dynkin_quiver("E6").hasse_diagram(
            quotients="SU(2)"
        )
        fig_sbs = hd_e6_q.plot_spines(
            spine_choice="all",
            side_by_side=True,
            layout="dimension",
            draw_quivers=True,
            show=False,
            return_fig=True,
        )
        assert isinstance(fig_sbs, Figure)
        assert len(fig_sbs.axes) == 2
        assert [len(ax.child_axes) for ax in fig_sbs.axes] == [1, 3]
        plt.close(fig_sbs)
        assert plt.get_fignums() == []

    def test_spine_cli_selectors_silent_saves_interactive_prompt_and_errors(
        self,
        tmp_path: Path,
        capsys: pytest.CaptureFixture[str],
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Verify CLI spine selectors, silent exports, TTY prompts, and errors.

        Args:
            tmp_path (Path): Temporary directory fixture for saved plot files.
            capsys (pytest.CaptureFixture[str]): Pytest stdout/stderr capture.
            monkeypatch (pytest.MonkeyPatch): Pytest monkeypatch fixture for
                simulating interactive TTY input.
        """
        hd = mq.hasse_diagram(mq.t_su(4))
        bad_choices: tuple[Any, ...] = (
            99,
            "nonexistent_spine",
            True,
            "99",
            [1],
        )
        for bad_choice in bad_choices:
            with pytest.raises(ValueError, match="Invalid spine_choice"):
                mq.interactive_spine_plot(
                    hd,
                    spine_choice=bad_choice,
                    show=False,
                )

        capsys.readouterr()
        p_hd = tmp_path / "hd.png"
        p_gal = tmp_path / "gal.png"
        p_sp = tmp_path / "sp.png"
        hd.plot(filename=str(p_hd), show=False)
        hd.plot_theory_gallery(cols=2, filename=str(p_gal), show=False)
        mq.interactive_spine_plot(
            hd, spine_choice=0, filename=str(p_sp), show=False
        )
        captured = capsys.readouterr()
        assert captured.out == ""
        assert p_hd.exists() and p_gal.exists() and p_sp.exists()

        hd_dual = mq.hasse_diagram("[2]-(1)", quotients=True)
        p_multi = tmp_path / "multi.png"
        mq.interactive_spine_plot(
            hd_dual,
            spine_choice="all",
            side_by_side=False,
            save_to=str(p_multi),
            show=False,
        )
        assert (tmp_path / "multi_1.png").exists()
        assert (tmp_path / "multi_2.png").exists()

        p_sbs = tmp_path / "sbs.png"
        mq.interactive_spine_plot(
            hd_dual,
            spine_choice="all",
            side_by_side=True,
            filename=str(p_sbs),
            title="Dual Spines",
            verbose=True,
            show=False,
        )
        verbose_out = capsys.readouterr().out
        assert "Extracting spine:" in verbose_out
        assert p_sbs.exists()

        fig_str_idx = mq.interactive_spine_plot(
            hd_dual, spine_choice="1", show=False, return_fig=True
        )
        assert isinstance(fig_str_idx, Figure)
        assert len(fig_str_idx.axes) == 1
        assert len(fig_str_idx.axes[0].patches) == 3
        assert {"Q0 (d=1)", "Q1 (d=0)", "A1^(1)"} <= {
            t.get_text() for t in fig_str_idx.axes[0].texts
        }
        plt.close(fig_str_idx)

        class _FakeTTY(io.StringIO):
            """Simulated interactive TTY input stream."""

            def isatty(self) -> bool:
                """Report stream as an interactive terminal.

                Returns:
                    bool: Always `True`.
                """
                return True

        monkeypatch.setattr(sys, "stdin", _FakeTTY("q\n"))
        assert mq.interactive_spine_plot(hd_dual, show=False) is None
        assert "Available Spines" in capsys.readouterr().out

        monkeypatch.setattr(sys, "stdin", _FakeTTY("1\n"))
        fig_tty = mq.interactive_spine_plot(
            hd_dual, show=False, return_fig=True
        )
        assert isinstance(fig_tty, Figure)
        assert len(fig_tty.axes) == 1
        assert len(fig_tty.axes[0].patches) == 3
        assert {"Q0 (d=1)", "Q1 (d=0)", "A1^(1)"} <= {
            t.get_text() for t in fig_tty.axes[0].texts
        }
        plt.close(fig_tty)
        capsys.readouterr()
