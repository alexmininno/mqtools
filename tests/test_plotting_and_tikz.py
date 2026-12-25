"""Unit tests for Matplotlib plotting, layouts, coloring, TikZ, and LaTeX."""

from __future__ import annotations

import math
from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pytest
from matplotlib.collections import PathCollection
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, PathPatch

import mqtools as mq
from mqtools import Quiver
from mqtools.deformation.base import SubtractionMatch
from mqtools.deformation.subquiver import SubQuiver
from mqtools.plotting import (
    _resolve_legend_family_specs,
    _resolve_quiver_layout,
)
from mqtools.utils import (
    _compute_tikz_positions,
    _resolve_node_color_overrides,
)


def _fg_collections(ax: plt.Axes) -> list[PathCollection]:
    """Return foreground node `PathCollection` artists (`zorder == 3.0`).

    Args:
        ax (plt.Axes): Matplotlib axes to inspect.

    Returns:
        list[PathCollection]: Foreground node marker collections.
    """
    return [
        c
        for c in ax.collections
        if isinstance(c, PathCollection) and math.isclose(c.get_zorder(), 3.0)
    ]


def test_plot_quiver_labels_layouts_and_file_export(tmp_path: Path) -> None:
    """Verify `plot_quiver` label modes, layouts, saving, and dict coercion.

    Args:
        tmp_path (Path): Temporary directory fixture for PNG export checks.
    """
    q = Quiver.from_string("(1) - (2) - [3]")
    q_su = Quiver("SU(3)-[4]")
    expected_su_labels = {
        "N": ["3", "4"],
        "rank": ["2", "4"],
        "algebra": ["SU(3)", "U(4)"],
        "index": ["#0: SU(3)", "#1: U(4)"],
    }
    for lbl, exp_txts in expected_su_labels.items():
        fig_su = q_su.plot(label=lbl, show=False, return_fig=True)
        assert isinstance(fig_su, Figure)
        assert [t.get_text() for t in fig_su.axes[0].texts] == exp_txts
        plt.close(fig_su)

    for lbl in (
        "N",
        "rank",
        "algebra",
        "index",
        "excess",
        "excess_number",
        "cluster",
        "count",
    ):
        fig = q.plot(label=lbl, show=False, return_fig=True)
        assert isinstance(fig, Figure)
        assert len(fig.axes[0].texts) >= q.n
        plt.close(fig)

    fig_pos = q.plot("algebra", show=False, return_fig=True)
    assert isinstance(fig_pos, Figure)
    assert [t.get_text() for t in fig_pos.axes[0].texts] == [
        "U(1)",
        "U(2)",
        "U(3)",
    ]
    plt.close(fig_pos)

    assert q.plot(show=False, return_fig=False) is None

    for lay in (
        "auto",
        "linear",
        "kamada_kawai",
        "spring",
        "spectral",
        "circular",
    ):
        fig_l = q.plot(layout=lay, show=False, return_fig=True)
        assert isinstance(fig_l, Figure)
        pts = np.vstack(
            [c.get_offsets() for c in _fg_collections(fig_l.axes[0])]
        )
        assert pts.shape == (q.n, 2) and np.all(np.isfinite(pts))
        assert (
            len({(round(float(x), 5), round(float(y), 5)) for x, y in pts})
            == q.n
        )
        plt.close(fig_l)

    custom_pos = {0: (0.0, 0.0), 1: (1.0, 0.0), 2: (1.0, 1.0)}
    out_file = tmp_path / "quiver_test.png"
    fig_custom = mq.plot_quiver(
        q,
        layout=custom_pos,
        label="index",
        title="Custom Layout",
        figsize=(6, 4),
        filename=str(out_file),
        dpi=150,
        show=False,
        return_fig=True,
    )
    assert isinstance(fig_custom, Figure)
    assert out_file.exists()
    assert fig_custom.axes[0].get_title() == "Custom Layout"
    plt.close(fig_custom)

    q_nsl = Quiver([2, 2], [(0, 1, (1, 2, -1))])
    fig_en = mq.plot_quiver(
        q_nsl, label="excess_number", show=False, return_fig=True
    )
    assert isinstance(fig_en, Figure)
    texts_en = {t.get_text() for t in fig_en.axes[0].texts}
    assert {"0", "-2", "(2,-1)"}.issubset(texts_en)
    plt.close(fig_en)

    fig_cnt = mq.plot_quivers(
        [q_nsl], label="count", show=False, return_fig=True
    )
    assert isinstance(fig_cnt, Figure)
    texts_cnt = {t.get_text() for t in fig_cnt.axes[0].texts}
    assert {"0", "1"}.issubset(texts_cnt)
    plt.close(fig_cnt)

    d_sqed = Quiver("(1)-[2]").to_dict()
    fig_m1 = mq.plot_quiver(d_sqed, show=False, return_fig=True)
    fig_m2 = mq.plot_quivers([d_sqed, "1-2-[3]"], show=False, return_fig=True)
    fig_m3 = mq.plot_quivers(
        {"SQED": d_sqed, "TSU3": mq.t_su(3)}, show=False, return_fig=True
    )
    assert isinstance(fig_m1, Figure)
    assert [t.get_text() for t in fig_m1.axes[0].texts] == ["1", "2"]
    assert isinstance(fig_m2, Figure) and len(fig_m2.axes) >= 2
    assert [t.get_text() for t in fig_m2.axes[0].texts] == ["1", "2"]
    assert [t.get_text() for t in fig_m2.axes[1].texts] == ["1", "2", "3"]
    assert isinstance(fig_m3, Figure)
    assert [ax.get_title() for ax in fig_m3.axes] == ["SQED", "TSU3"]
    plt.close(fig_m1)
    plt.close(fig_m2)
    plt.close(fig_m3)
    assert "Mapping" in str(mq.plot_quiver.__annotations__["quiver"])
    assert "Mapping" in str(mq.plot_quivers.__annotations__["quivers"])


def test_plot_and_tikz_refresh_stale_excess_and_cluster() -> None:
    """Verify `plot_quiver` and `to_tikz` recompute stale excess and cluster."""
    q = Quiver("(2)-[4]")
    assert q[0].excess_number == 0
    q.graph.edges[0, 1]["weight"] = 2

    tikz_out = mq.to_tikz(q, show_excess=True)
    assert "e=4" in tikz_out

    q_disc = Quiver("(1)-[2]")
    q_disc.graph.remove_edge(0, 1)

    fig_e = mq.plot_quiver(q, label="excess", show=False, return_fig=True)
    assert fig_e is not None
    texts_e = [t.get_text() for t in fig_e.axes[0].texts]
    assert any("e=4" in txt for txt in texts_e)

    fig_c = mq.plot_quiver(q_disc, label="cluster", show=False, return_fig=True)
    assert fig_c is not None
    texts_c = {t.get_text() for t in fig_c.axes[0].texts}
    assert {"0", "1"}.issubset(texts_c)
    plt.close(fig_e)
    plt.close(fig_c)


def test_plot_and_tikz_layouts_with_tuple_edge_weights() -> None:
    """Verify tuple NSL edge weights work across all layouts and TikZ."""
    q_star_nsl = Quiver(
        [2, 1, 1, 1],
        [(0, 1, (1, 2, 1)), (0, 2, (2, 1)), (0, 3, ((1, 1, 1), (1, 2, 1)))],
    )
    q_cyclic_nsl = Quiver(
        [2, 2, 2],
        [(0, 1, (1, 2, -1)), (1, 2, 1), (2, 0, ((1, 1, 1), (1, 2, 1)))],
    )
    q_disc_nsl = Quiver(
        [1, 2, 1, 2],
        [(0, 1, (1, 2, 1)), (2, 3, (1, 3, 1))],
    )
    for q_cand in (q_star_nsl, q_cyclic_nsl, q_disc_nsl):
        for mode in (
            "auto",
            "kamada_kawai",
            "spring",
            "spectral",
            "circular",
        ):
            fig = mq.plot_quiver(
                q_cand, layout=mode, show=False, return_fig=True
            )
            assert fig is not None
            pts = np.vstack(
                [c.get_offsets() for c in _fg_collections(fig.axes[0])]
            )
            assert pts.shape == (q_cand.n, 2) and np.all(np.isfinite(pts))
            assert (
                len(
                    {
                        (round(float(x), 5), round(float(y), 5))
                        for x, y in pts
                    }
                )
                == q_cand.n
            )
            plt.close(fig)
        tikz_code = mq.to_tikz(q_cand)
        assert r"\begin{tikzpicture}" in tikz_code
        assert tikz_code.count(r"\node[") == q_cand.n
        assert r"\draw" in tikz_code
    assert "(2,-1)" in mq.to_tikz(q_cyclic_nsl)
    assert "(3,1)" in mq.to_tikz(q_disc_nsl)


def test_nsl_root_length_double_and_triple_bonds() -> None:
    """Verify oriented double/triple bonds on `F4^(1)`, `G2^(1)`, & `(2,3)`."""
    q_f4 = mq.affine_dynkin_quiver("F4")
    fig_f4 = q_f4.plot(show=False, return_fig=True)
    assert isinstance(fig_f4, Figure)
    ax_f4 = fig_f4.axes[0]
    assert len([ln for ln in ax_f4.lines if isinstance(ln, Line2D)]) == 2
    chev_f4 = [p for p in ax_f4.patches if isinstance(p, PathPatch)]
    assert len(chev_f4) == 1
    verts_f4 = chev_f4[0].get_path().vertices
    assert float(verts_f4[1][0]) > float(verts_f4[0][0])
    f4_texts = {t.get_text() for t in ax_f4.texts}
    assert "(2,1)" not in f4_texts and "(1,2)" not in f4_texts

    q_g2 = mq.affine_dynkin_quiver("G2")
    fig_g2 = q_g2.plot(show=False, return_fig=True)
    assert isinstance(fig_g2, Figure)
    ax_g2 = fig_g2.axes[0]
    assert len([ln for ln in ax_g2.lines if isinstance(ln, Line2D)]) == 3
    chev_g2 = [p for p in ax_g2.patches if isinstance(p, PathPatch)]
    assert len(chev_g2) == 1
    verts_g2 = chev_g2[0].get_path().vertices
    assert float(verts_g2[1][0]) > float(verts_g2[0][0])
    g2_texts = {t.get_text() for t in ax_g2.texts}
    assert "(3,1)" not in g2_texts and "(1,3)" not in g2_texts

    q_rev = Quiver("(1)<=2=(2)")
    fig_rev = q_rev.plot(show=False, return_fig=True)
    assert isinstance(fig_rev, Figure)
    chev_rev = [p for p in fig_rev.axes[0].patches if isinstance(p, PathPatch)]
    assert len(chev_rev) == 1
    verts_rev = chev_rev[0].get_path().vertices
    assert float(verts_rev[1][0]) < float(verts_rev[0][0])

    q_23 = Quiver([1, 1], [(0, 1, (1, 2, 3))])
    fig_23 = q_23.plot(show=False, return_fig=True)
    assert isinstance(fig_23, Figure)
    assert "(2,3)" in {t.get_text() for t in fig_23.axes[0].texts}
    for fig_nsl in (fig_f4, fig_g2, fig_rev, fig_23):
        plt.close(fig_nsl)


def test_plot_quiver_legends_self_loops_and_hyperedge_jitter(
    tmp_path: Path,
) -> None:
    """Verify legends, self-loop representation labels, and hyperedge jitter.

    Args:
        tmp_path (Path): Temporary directory fixture for PNG export check.
    """
    q_os = Quiver.from_string("SO(3) - USp(4) - [SO(6)]")
    fig_os = q_os.plot(show=False, return_fig=True)
    assert isinstance(fig_os, Figure)
    assert fig_os.axes[0].get_legend() is not None

    fig_no_leg = q_os.plot(show_legend=False, show=False, return_fig=True)
    assert fig_no_leg.axes[0].get_legend() is None

    q_loop = Quiver.from_string("(2)@2 ~2~ (1) == [2]")
    fig_loop = q_loop.plot(
        label="excess", show_legend=True, show=False, return_fig=True
    )
    assert isinstance(fig_loop, Figure)
    assert fig_loop.axes[0].get_legend() is not None

    q_rep_loops = Quiver(
        ["U(3)", "SO(4)", "[U(6)]"],
        [
            (0, 2, 1),
            (0, 0, (2, 1, "antisymmetric", True)),
            (1, 1, (1, 1, "symmetric", False)),
        ],
    )
    png_path = tmp_path / "loops.png"
    fig_rep = mq.plot_quiver(
        q_rep_loops, filename=str(png_path), show=False, return_fig=True
    )
    assert fig_rep is not None
    assert png_path.is_file()
    ann_texts = {t.get_text() for t in fig_rep.axes[0].texts}
    assert "2xasym(tr)" in ann_texts
    assert "sym" in ann_texts

    q_two_he = Quiver(
        ["SO(4)", "USp(2)", "SO(4)"],
        hyperedges=[
            {"nodes": [0, 1, 2], "multiplicity": 1, "matter": "half"},
            {"nodes": [0, 1, 2], "multiplicity": 1, "matter": "full"},
        ],
    )
    pos_small = {0: (0.0, 0.0), 1: (0.05, 0.0), 2: (0.1, 0.0)}
    pos_large = {0: (0.0, 0.0), 1: (50.0, 0.0), 2: (100.0, 0.0)}
    fig_s = mq.plot_quiver(
        q_two_he, layout=pos_small, show=False, return_fig=True
    )
    fig_l = mq.plot_quiver(
        q_two_he, layout=pos_large, show=False, return_fig=True
    )
    assert fig_s is not None and fig_l is not None
    hubs_s = [
        coll.get_offsets()[0]
        for coll in fig_s.axes[0].collections
        if len(coll.get_offsets()) == 1
    ]
    hubs_l = [
        coll.get_offsets()[0]
        for coll in fig_l.axes[0].collections
        if len(coll.get_offsets()) == 1
    ]
    assert len(hubs_s) == 2 and len(hubs_l) == 2
    dist_s = float(np.linalg.norm(hubs_s[1] - hubs_s[0]))
    dist_l = float(np.linalg.norm(hubs_l[1] - hubs_l[0]))
    assert np.isclose(dist_l / dist_s, 1000.0, rtol=1e-6)
    for fig_leg in (fig_os, fig_no_leg, fig_loop, fig_rep, fig_s, fig_l):
        plt.close(fig_leg)


def test_empty_quiver_varnothing_rendering() -> None:
    r"""Verify 0-node `Quiver([])` renders centered `$\varnothing$` text."""
    fig0 = Quiver([]).plot(show=False, return_fig=True)
    assert isinstance(fig0, Figure)
    assert [t.get_text() for t in fig0.axes[0].texts] == [r"$\varnothing$"]

    fig1 = Quiver([], free_hypers=1).plot(show=False, return_fig=True)
    assert isinstance(fig1, Figure)
    assert [t.get_text() for t in fig1.axes[0].texts] == [
        r"$\varnothing$ (+1 free hyper)"
    ]

    fig3 = Quiver([], free_hypers=3).plot(show=False, return_fig=True)
    assert isinstance(fig3, Figure)
    assert [t.get_text() for t in fig3.axes[0].texts] == [
        r"$\varnothing$ (+3 free hypers)"
    ]

    fig_grid = mq.plot_quivers(
        [Quiver([]), Quiver("(1)-[2]")], show=False, return_fig=True
    )
    assert isinstance(fig_grid, Figure)
    assert [t.get_text() for t in fig_grid.axes[0].texts] == [r"$\varnothing$"]
    for fig_emp in (fig0, fig1, fig3, fig_grid):
        plt.close(fig_emp)


def _assert_component_boxes_separated(
    quiver: Quiver,
    pos: dict[int, tuple[float, float]],
    min_gap: float,
) -> None:
    """Assert connected components have disjoint bounding boxes with `min_gap`.

    Args:
        quiver (Quiver): Disconnected quiver instance.
        pos (dict[int, tuple[float, float]]): Node coordinate mapping.
        min_gap (float): Minimum required coordinate gap between boxes.
    """
    simple_g = quiver.graph.copy()
    for u in list(simple_g.nodes()):
        if simple_g.has_edge(u, u):
            simple_g.remove_edge(u, u)
    comps = [sorted(c) for c in nx.connected_components(simple_g)]
    assert len(comps) >= 2

    boxes = []
    for c_nodes in comps:
        xs = [pos[u][0] for u in c_nodes]
        ys = [pos[u][1] for u in c_nodes]
        boxes.append((min(xs), max(xs), min(ys), max(ys)))

    for i, (ax0, ax1, ay0, ay1) in enumerate(boxes):
        for bx0, bx1, by0, by1 in boxes[i + 1 :]:
            x_sep = max(bx0 - ax1, ax0 - bx1, 0.0)
            y_sep = max(by0 - ay1, ay0 - by1, 0.0)
            assert max(x_sep, y_sep) >= min_gap - 1e-3


def test_multicomponent_quiver_layouts_non_overlapping() -> None:
    """Verify multi-component quivers never overlap in Matplotlib or TikZ."""
    q_d4_su2 = mq.quotient_subtract(mq.affine_dynkin_quiver("D4"), "SU(2)")
    q_e8_su4 = mq.quotient_subtract(mq.affine_dynkin_quiver("E8"), "SU(4)")
    q_os_g2 = mq.star_quiver([[1] * 8, [1] * 8, [5, 3]], "SO_even").quotient(
        "G2"
    )
    q_4comp = Quiver(
        [1, 2, 1, 2, 1, 2, 1, 2],
        [(0, 1, 1), (2, 3, 1), (4, 5, 1), (6, 7, 1)],
    )

    for q_disc in (q_d4_su2, q_e8_su4, q_os_g2, q_4comp):
        assert q_disc.ncc >= 2
        for lay_mode in (
            "auto",
            "linear",
            "kamada_kawai",
            "spring",
            "spectral",
        ):
            pos_mpl = _resolve_quiver_layout(q_disc, layout=lay_mode)
            assert set(pos_mpl.keys()) == set(q_disc.graph.nodes())
            _assert_component_boxes_separated(q_disc, pos_mpl, min_gap=1.6)

        pos_tikz = _compute_tikz_positions(q_disc, scale=1.5)
        assert set(pos_tikz.keys()) == set(q_disc.graph.nodes())
        _assert_component_boxes_separated(q_disc, pos_tikz, min_gap=1.6 * 1.5)


def test_radial_star_layout_15_node_non_overlap() -> None:
    """Verify radial Dynkin star layout on 15-node `[9, 3, 2]` star quivers."""
    q_star15 = Quiver.star(
        10, [[9, 8, 7, 6, 5, 4, 3, 2, 1], [7, 5, 2], [6, 3]]
    )
    assert q_star15.n == 15
    pos = _resolve_quiver_layout(q_star15, layout="auto")
    assert pos[0] == (0.0, 0.0)

    for step, nid in enumerate(range(1, 10), start=1):
        assert math.isclose(pos[nid][0], -float(step), abs_tol=1e-6)
        assert math.isclose(pos[nid][1], 0.0, abs_tol=1e-6)
    for step, nid in enumerate(range(10, 13), start=1):
        assert math.isclose(pos[nid][0], float(step), abs_tol=1e-6)
        assert math.isclose(pos[nid][1], 0.0, abs_tol=1e-6)
    for step, nid in enumerate(range(13, 15), start=1):
        assert math.isclose(pos[nid][0], 0.0, abs_tol=1e-6)
        assert math.isclose(pos[nid][1], float(step), abs_tol=1e-6)

    ids = sorted(pos.keys())
    min_dist = min(
        math.hypot(pos[a][0] - pos[b][0], pos[a][1] - pos[b][1])
        for idx, a in enumerate(ids)
        for b in ids[idx + 1 :]
    )
    assert min_dist >= 1.0 - 1e-6

    fig = q_star15.plot(show=False, return_fig=True)
    assert isinstance(fig, Figure)
    fig.canvas.draw()
    ax = fig.axes[0]
    r_px = 0.5 * math.sqrt(900.0) * float(fig.dpi) / 72.0
    px_pts = [ax.transData.transform(pos[i]) for i in ids]
    min_px = min(
        math.hypot(
            float(px_pts[i][0] - px_pts[j][0]),
            float(px_pts[i][1] - px_pts[j][1]),
        )
        for i in range(len(px_pts))
        for j in range(i + 1, len(px_pts))
    )
    assert min_px > 2.0 * r_px
    plt.close(fig)

    q_framed_star = Quiver.star(4, [[3, 2, 1], [3, 2], [2]])
    f_hub = q_framed_star.add_node("[2]")
    f_int = q_framed_star.add_node("[1]")
    f_leaf = q_framed_star.add_node("[3]")
    q_framed_star.add_edge(0, f_hub)
    q_framed_star.add_edge(1, f_int)
    q_framed_star.add_edge(3, f_leaf)
    pos_fr = _resolve_quiver_layout(q_framed_star, layout="auto")
    fr_ids = sorted(pos_fr.keys())
    min_fr_dist = min(
        math.hypot(pos_fr[a][0] - pos_fr[b][0], pos_fr[a][1] - pos_fr[b][1])
        for idx, a in enumerate(fr_ids)
        for b in fr_ids[idx + 1 :]
    )
    assert min_fr_dist >= 0.95


def test_node_color_precedence_rebalancing_tuples_and_global_forms() -> None:
    """Verify `node_color` key normalization, 8-level precedence, and TikZ."""

    class _PairMapping(Mapping[Any, Any]):
        """Minimal read-only mapping supporting unhashable keys for guards."""

        def __init__(self, pairs: list[tuple[Any, Any]]) -> None:
            self._pairs = pairs

        def __getitem__(self, key: Any) -> Any:
            for k_item, v_item in self._pairs:
                if k_item == key:
                    return v_item
            raise KeyError(key)

        def __iter__(self) -> Iterator[Any]:
            return (k_item for k_item, _ in self._pairs)

        def __len__(self) -> int:
            return len(self._pairs)

    q_keys = Quiver(["U(1)", "G2", "F4", "E6", "E7_Ad", "E8"])
    q_keys[0].is_rebalancing = True
    for rebal_alias in ("rebalancing", "Rebal", "REBALANCED"):
        assert "fill=orange!65] (n0)" in q_keys.to_tikz(
            node_color={rebal_alias: "orange!65"}
        )
    assert "fill=red] (n0)" in q_keys.to_tikz(
        node_color={(0, 2, np.int64(4)): "red"}
    )
    assert "fill=blue] (n1)" in q_keys.to_tikz(
        node_color={frozenset({3, 1}): "blue"}
    )

    for key, nid in (
        ("G2", 1),
        ("f_4", 2),
        ("E6", 3),
        ("E7_Ad", 4),
        ("E8", 5),
        ("all", 0),
    ):
        assert f"fill=green] (n{nid})" in q_keys.to_tikz(
            node_color={key: "green"}
        )

    with pytest.raises(ValueError, match="'G2'.*'E8'.*'all'"):
        q_keys.to_tikz(node_color={"not_a_key": "red"})

    bad_key_cases: list[tuple[Any, type[Exception], str]] = [
        ((), ValueError, "cannot be empty"),
        (frozenset(), ValueError, "cannot be empty"),
        ((True, 1), TypeError, "elements must be integers"),
        ((0, "2"), TypeError, "elements must be integers"),
        ((1.5,), TypeError, "elements must be integers"),
        (True, TypeError, "Unsupported node_color dictionary key"),
        ([0, 1], TypeError, "Unsupported node_color dictionary key"),
    ]
    for bad_val, exc_cls, pat in bad_key_cases:
        cmap_bad: Mapping[Any, Any] = _PairMapping([(bad_val, "red")])
        with pytest.raises(exc_cls, match=pat):
            q_keys.to_tikz(node_color=cmap_bad)

    q = Quiver(["U(1)", "U(2)", "U(1)", "E6_Ad", "SU(2)", "[U(3)]", "SO(4)"])
    q[1].is_rebalancing = True
    q[2].is_rebalancing = True

    cmap = {
        0: "red!65",
        (0, 1): "BrickRed",
        "rebal": "orange!65",
        "E6_Ad": "#2A9D8F",
        "U/SU": (69, 123, 157),
        "flavor": (0.8, 0.8, 0.2),
        "default": "lightgray",
    }
    ov = _resolve_node_color_overrides(q, cmap)
    assert np.allclose(ov[0][0], (1.0, 0.35, 0.35, 1.0))
    assert ov[0][1] == "red!65"
    assert np.allclose(ov[1][0], (0.72, 0.0, 0.0, 1.0))
    assert ov[1][1] is None
    assert np.allclose(ov[2][0], (1.0, 0.675, 0.35, 1.0))
    assert ov[2][1] == "orange!65"
    assert np.allclose(ov[3][0], (0x2A / 255, 0x9D / 255, 0x8F / 255, 1.0))
    assert np.allclose(ov[4][0], (69 / 255, 123 / 255, 157 / 255, 1.0))
    assert np.allclose(ov[5][0], (69 / 255, 123 / 255, 157 / 255, 1.0))
    assert np.allclose(ov[6][0], (0.75, 0.75, 0.75, 1.0))

    fig = mq.plot_quiver(
        q,
        node_color=cmap,
        show_legend=True,
        show=False,
        return_fig=True,
    )
    assert isinstance(fig, Figure)
    fgs = _fg_collections(fig.axes[0])
    assert len(fgs) == 2
    g_faces = fgs[0].get_facecolor()
    assert np.allclose(g_faces[0], (1.0, 0.35, 0.35, 1.0))
    assert np.allclose(g_faces[1], (0.72, 0.0, 0.0, 1.0))
    assert np.allclose(g_faces[2], (1.0, 0.675, 0.35, 1.0))
    leg = fig.axes[0].get_legend()
    assert leg is not None
    leg_texts = {t.get_text() for t in leg.get_texts()}
    assert "Rebalancing" in leg_texts
    plt.close(fig)

    specs, _ = _resolve_legend_family_specs(
        {(0, 2): "red!65", "rebalancing": "orange!65"}, None
    )
    assert any(
        k == "rebalancing" and lbl == "Rebalancing" for k, _, lbl in specs
    )

    tikz = q.to_tikz(node_color=cmap)
    assert "fill=red!65] (n0)" in tikz
    assert "fill=orange!65] (n2)" in tikz
    assert r"\definecolor{mqcol1}{HTML}{B80000}" in tikz
    assert "fill=mqcol1] (n1)" in tikz
    assert r"\definecolor{mqcol2}{HTML}{2A9D8F}" in tikz
    assert "fill=mqcol2] (n3)" in tikz

    q_gf = Quiver(["Spin(7)", "SO(4)", "O-(4)", "E6_Ad", "E6"])
    tikz_gf = q_gf.to_tikz(
        node_color={
            "Spin": "green",
            "SO": "red",
            "O-": "orange",
            "E6_Ad": "purple",
            "E6": "yellow",
        }
    )
    assert "fill=green] (n0)" in tikz_gf
    assert "fill=red] (n1)" in tikz_gf
    assert "fill=orange] (n2)" in tikz_gf
    assert "fill=purple] (n3)" in tikz_gf
    assert "fill=yellow] (n4)" in tikz_gf
    assert "green!35" in (Quiver.to_tikz.__doc__ or "")
    assert "green!35" in (mq.to_tikz.__doc__ or "")


def test_per_panel_node_color_and_legend_conflict_handling() -> None:
    """Verify per-panel `node_color` sequences and legend override behavior."""
    q0 = Quiver("(1)-(2)-(1)")
    q1 = Quiver("(1)-(2)-[3]")
    q1[0].is_rebalancing = True
    q2 = Quiver("SO(4)-[USp(4)]")

    per_panel_colors = [
        {(0, 2): "red!65", 1: "green!50"},
        {"rebalancing": "orange!65", "flavor": "#2A9D8F"},
        (69, 123, 157),
    ]
    fig = mq.plot_quivers(
        [q0, q1, q2],
        node_color=per_panel_colors,
        show_legend=True,
        show=False,
        return_fig=True,
    )
    assert isinstance(fig, Figure)
    p0_faces = _fg_collections(fig.axes[0])[0].get_facecolor()
    assert np.allclose(p0_faces[0], (1.0, 0.35, 0.35, 1.0))
    assert np.allclose(p0_faces[1], (0.5, 1.0, 0.5, 1.0))
    assert np.allclose(p0_faces[2], (1.0, 0.35, 0.35, 1.0))

    p1_cols = _fg_collections(fig.axes[1])
    assert np.allclose(p1_cols[0].get_facecolor()[0], (1.0, 0.675, 0.35, 1.0))
    assert np.allclose(
        p1_cols[1].get_facecolor()[0],
        (0x2A / 255, 0x9D / 255, 0x8F / 255, 1.0),
    )

    p2_cols = _fg_collections(fig.axes[2])
    assert np.allclose(
        p2_cols[0].get_facecolor()[0], (69 / 255, 123 / 255, 157 / 255, 1.0)
    )

    fig_single = mq.plot_quivers(
        ["(1)-(2)-(3)"],
        node_color=["red", "green", "blue"],
        show=False,
        return_fig=True,
    )
    assert isinstance(fig_single, Figure)
    s_faces = _fg_collections(fig_single.axes[0])[0].get_facecolor()
    assert np.allclose(s_faces[0], (1.0, 0.0, 0.0, 1.0))
    assert np.allclose(s_faces[1], (0.0, 1.0, 0.0, 1.0))
    assert np.allclose(s_faces[2], (0.0, 0.0, 1.0, 1.0))

    fig_rgb = mq.plot_quivers(
        [q0, q1], node_color=(230, 57, 70), show=False, return_fig=True
    )
    assert isinstance(fig_rgb, Figure)
    for ax_rgb in fig_rgb.axes[:2]:
        assert np.allclose(
            _fg_collections(ax_rgb)[0].get_facecolor()[0],
            (230 / 255, 57 / 255, 70 / 255, 1.0),
        )
    plt.close(fig_rgb)

    fig_map = mq.plot_quivers(
        [q0, q1], node_color={"U": "teal"}, show=False, return_fig=True
    )
    assert isinstance(fig_map, Figure)
    for ax_map in fig_map.axes[:2]:
        assert np.allclose(
            _fg_collections(ax_map)[0].get_facecolor()[0],
            (0.0, 0.5, 0.5, 1.0),
        )
    plt.close(fig_map)

    with pytest.raises(ValueError, match="node_color sequence length"):
        mq.plot_quivers(
            [q0, q2], node_color=["red", "green", "blue"], show=False
        )

    q_os = Quiver("SO(8) - USp(6) - [SO(6)]")
    fig_u = mq.plot_quiver(
        q_os,
        node_color={(0, 2): "red!65", "USp": "RoyalBlue"},
        node_alpha=0.65,
        show_legend=True,
        show=False,
        return_fig=True,
    )
    assert isinstance(fig_u, Figure)
    leg_u = fig_u.axes[0].get_legend()
    assert leg_u is not None
    by_lbl = {
        h.get_label(): h.get_markerfacecolor()
        for h in leg_u.legend_handles
        if isinstance(h, Line2D)
    }
    assert np.allclose(by_lbl["SO"], (1.0, 0.35, 0.35, 0.65))
    assert np.allclose(by_lbl["USp"], (0.0, 0.5, 1.0, 0.65))

    fig_amb = mq.plot_quivers(
        [q_os, q_os],
        node_color=[
            {"SO": "#fca5a5", "USp": "RoyalBlue"},
            {(0, 2): "Goldenrod", "USp": "RoyalBlue"},
        ],
        show_legend=True,
        show=False,
        return_fig=True,
    )
    assert isinstance(fig_amb, Figure)
    assert len(fig_amb.legends) == 1
    amb_lbls = {t.get_text() for t in fig_amb.legends[0].get_texts()}
    assert "SO" not in amb_lbls
    assert "USp" in amb_lbls
    for fig_pan in (fig, fig_single, fig_u, fig_amb):
        plt.close(fig_pan)


def test_subtraction_match_color_maps_plot_and_tikz() -> None:
    """Verify `SubtractionMatch.color_maps`, `plot`, and `to_tikz` modes."""
    t4_star = mq.star_quiver([[1, 1, 1, 1]] * 3)
    m_kp = mq.available_subtractions(t4_star)["E6^(1)"]
    p_col_kp, r_col_kp = m_kp.color_maps()
    assert "red!65" in p_col_kp.values()
    assert "green!50" in p_col_kp.values()
    assert r_col_kp == {"rebalancing": "orange!65"}

    m_quot = mq.available_quotients(mq.affine_dynkin_quiver("E6"))["SU(2)"]
    p_col_q, r_col_q = m_quot.color_maps(
        active_color="#E63946",
        junction_color="RoyalBlue",
        rebalancing_color=(255, 165, 0),
    )
    assert "#E63946" in p_col_q.values()
    assert "RoyalBlue" in p_col_q.values()
    assert r_col_q == {"rebalancing": (255, 165, 0)}

    m_def = mq.available_deformations(mq.affine_dynkin_quiver("D4", k=2))[0]
    p_col_d, r_col_d = m_def.color_maps()
    assert "red!65" in p_col_d.values()
    assert "green!50" in p_col_d.values()
    assert r_col_d == {"rebalancing": "orange!65"}

    for match_obj, mode_word in [
        (m_kp, "subtraction"),
        (m_quot, "quotient"),
        (m_def, "deformation"),
    ]:
        fig = match_obj.plot(show=False, return_fig=True)
        assert isinstance(fig, Figure)
        assert len(fig.axes) == 2
        assert "Parent (CB=" in fig.axes[0].get_title()
        assert mode_word in fig.axes[1].get_title()
        assert "(CB=" in fig.axes[1].get_title()
        plt.close(fig)

        t_both = match_obj.to_tikz(which="both")
        assert isinstance(t_both, tuple) and len(t_both) == 2
        assert "fill=red!65" in t_both[0]
        assert "fill=green!50" in t_both[0]
        assert "fill=orange!65" in t_both[1]
        assert match_obj.to_tikz(which="parent") == t_both[0]
        assert match_obj.to_tikz(which="result") == t_both[1]

    with pytest.raises(ValueError, match="Invalid which"):
        m_kp.to_tikz(which="invalid")

    tmpl = mq.affine_dynkin_quiver("A2")
    detached = SubtractionMatch(
        ("A2^(1)", SubQuiver(tmpl, [0, 1, 2]), tmpl, 1, Quiver([1], [])),
        mode="deform",
    )
    with pytest.raises(ValueError, match="parent deformer"):
        detached.plot(show=False)
    with pytest.raises(ValueError, match="parent deformer"):
        detached.to_tikz(which="parent")
    assert r"\begin{tikzpicture}" in detached.to_tikz(which="result")


def test_diagram_lazy_build_gallery_and_interactive_spine_plots(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify diagram lazy building, gallery export, and spine plots.

    Args:
        tmp_path (Path): Temporary directory fixture for gallery/spine PNGs.
        monkeypatch (pytest.MonkeyPatch): Pytest monkeypatch fixture.
    """
    q = Quiver.affine("D4", scale=2)
    hd = mq.HasseDiagram(q)
    assert not hd._built
    assert "built=False" in repr(hd)
    assert "unbuilt" in str(hd)
    assert "unbuilt" in hd._repr_html_()
    assert not hd._built

    q0 = hd["Q0"]
    assert hd._built
    assert isinstance(q0, Quiver)
    assert hd[0] is q0
    assert hd["0"] is q0
    assert "Q0" in hd
    assert 0 in hd
    assert len(hd) >= 3
    assert len(hd.nodes) == len(hd)
    assert len(hd.edges) >= 2
    assert hd.theories["Q0"] is q0

    assert "spines=" in repr(hd)
    assert "Spines:" in str(hd)
    assert "spines =" in hd._repr_html_()

    hd.build(max_depth=1)
    assert len(hd) == 2

    hd_framed = mq.HasseDiagram(mq.t_su([1, 1, 1], [1, 1, 1]))
    assert len(hd_framed) >= 2

    hd2 = mq.HasseDiagram(q)
    spines = hd2.get_spines()
    assert hd2._built
    assert "Main KP Branch" in spines

    hd3 = mq.HasseDiagram(mq.t_su([1, 1, 1, 1], [1, 1, 1, 1]))
    orbits = hd3.identify_nilpotent_orbit("A3")
    assert hd3._built
    assert len(orbits) >= 1

    hd4 = mq.HasseDiagram(q)
    fig_hd = hd4.plot(draw_quivers=True, show=False, return_fig=True)
    assert hd4._built
    assert isinstance(fig_hd, Figure)
    assert (
        len(
            [
                p
                for p in fig_hd.axes[0].patches
                if isinstance(p, FancyBboxPatch)
            ]
        )
        == len(hd4)
    )
    plt.close(fig_hd)

    gal_file = tmp_path / "gallery.png"
    fig_gal = hd4.plot_theory_gallery(
        cols=2, filename=str(gal_file), show=False, return_fig=True
    )
    assert isinstance(fig_gal, Figure)
    assert gal_file.exists()
    assert [ax.get_title() for ax in fig_gal.axes[: len(hd4)]] == [
        "Q0 (Node 0)",
        "Q1 (Node 1)",
        "Q2 (Node 2)",
    ]
    plt.close(fig_gal)

    dd = mq.DeformerDiagram(mq.affine_dynkin_quiver("E6", k=2), max_depth=1)
    assert not dd._built
    fig_dd = dd.plot(show=False, return_fig=True)
    assert dd._built
    assert isinstance(fig_dd, Figure)
    assert len(dd) == 2 and len(dd.edges) == 1
    assert (
        len(
            [
                p
                for p in fig_dd.axes[0].patches
                if isinstance(p, FancyArrowPatch)
            ]
        )
        == len(dd.edges)
    )
    plt.close(fig_dd)

    q_e6 = mq.AffineDynkinQuivers.get_e6()
    q_templates = [("SU(2)", mq.QuotientQuivers.get_su_n(2))]
    hd_e6 = mq.HasseDiagram(
        q_e6,
        quotient_templates=q_templates,
        quotient_depth_limit=1,
        allowed_transitions=["kraft_procesi", "unitary"],
    )
    monkeypatch.setattr("sys.stdin.isatty", lambda: False)
    fig_longest = mq.interactive_spine_plot(
        hd_e6, spine_choice=None, show=False, return_fig=True
    )
    assert hd_e6._built
    assert isinstance(fig_longest, Figure)

    fig_0 = mq.interactive_spine_plot(
        hd_e6, spine_choice=0, show=False, return_fig=True
    )
    fig_1 = mq.interactive_spine_plot(
        hd_e6, spine_choice=1, show=False, return_fig=True
    )
    fig_2 = mq.interactive_spine_plot(
        hd_e6, spine_choice=2, show=False, return_fig=True
    )
    assert isinstance(fig_0, Figure)
    assert isinstance(fig_1, Figure)
    assert isinstance(fig_2, Figure)
    assert (
        fig_0.axes[0].get_title()
        == fig_1.axes[0].get_title()
        == "Spine: Main KP Branch"
    )
    assert {"E6^(1)", "Q0 (d=11)", "Q1 (d=0)"}.issubset(
        {t.get_text() for t in fig_1.axes[0].texts}
    )
    assert (
        fig_2.axes[0].get_title()
        == fig_longest.axes[0].get_title()
        == "Spine: Quotient Jump: SU(2) (Q0 -> Q2)"
    )
    assert {
        "SU(2)",
        "A3^(1)",
        "A5^(1)",
        "Q0 (d=11)",
        "Q2 (d=8)",
        "Q3 (d=5)",
        "Q1 (d=0)",
    }.issubset({t.get_text() for t in fig_2.axes[0].texts})
    plt.close(fig_longest)
    plt.close(fig_0)
    plt.close(fig_1)
    plt.close(fig_2)

    sep_file = tmp_path / "spine_sep.png"
    figs_sep = mq.interactive_spine_plot(
        hd_e6,
        filename=str(sep_file),
        spine_choice="all",
        side_by_side=False,
        show=False,
        return_fig=True,
    )
    assert isinstance(figs_sep, list)
    assert len(figs_sep) >= 2
    assert (tmp_path / "spine_sep_1.png").exists()
    assert (tmp_path / "spine_sep_2.png").exists()

    sbs_file = tmp_path / "spine_sbs.png"
    fig_sbs = mq.interactive_spine_plot(
        hd_e6,
        filename=str(sbs_file),
        spine_choice="all",
        side_by_side=True,
        show=False,
        return_fig=True,
    )
    assert isinstance(fig_sbs, Figure)
    assert sbs_file.exists()
    for fig_sp in figs_sep:
        plt.close(fig_sp)
    plt.close(fig_sbs)


def test_diagram_anticollision_cards_skip_edge_pills_and_tikz_colors() -> None:
    r"""Verify non-overlapping diagram cards, skip-edge pills, and TikZ."""
    t4_star = mq.star_quiver([[1, 1, 1, 1]] * 3)
    hd_t4 = mq.hasse_diagram(t4_star)
    dd_2e6 = mq.deformation_diagram(mq.affine_dynkin_quiver("E6", k=2))

    pos_t4 = hd_t4._dimension_layout(branch="cb")
    ys_t4 = sorted({round(xy[1], 6) for xy in pos_t4.values()})
    assert len(ys_t4) == 5
    assert ys_t4[0] == 0.0 and ys_t4[-1] == 1.0
    min_dy_t4 = min(ys_t4[i + 1] - ys_t4[i] for i in range(len(ys_t4) - 1))
    assert min_dy_t4 >= 0.55 / 4.0

    fig_cards = hd_t4.plot(
        layout="dimension", draw_quivers=True, show=False, return_fig=True
    )
    assert isinstance(fig_cards, Figure)
    fig_cards.canvas.draw()
    ax_c = fig_cards.axes[0]
    cards = [p for p in ax_c.patches if isinstance(p, FancyBboxPatch)]
    assert len(cards) == len(hd_t4)

    card_boxes = []
    for p in cards:
        bb = p.get_boxstyle()
        pad = getattr(bb, "pad", 0.006)
        x0 = float(p.get_x()) - pad
        y0 = float(p.get_y()) - pad
        x1 = float(p.get_x() + p.get_width()) + pad
        y1 = float(p.get_y() + p.get_height()) + pad
        cx = 0.5 * (x0 + x1)
        cy = 0.5 * (y0 + y1)
        card_boxes.append((x0, x1, y0, y1, cx, cy, x1 - x0, y1 - y0))

    for i, (ax0, ax1, ay0, ay1, cxa, cya, wa, ha) in enumerate(card_boxes):
        for bx0, bx1, by0, by1, cxb, cyb, wb, hb in card_boxes[i + 1 :]:
            overlap_x = min(ax1, bx1) - max(ax0, bx0)
            overlap_y = min(ay1, by1) - max(ay0, by0)
            assert overlap_x <= 0.0 or overlap_y <= 0.0
            if abs(cxa - cxb) < 1e-4:
                assert max(ha, hb) <= 0.56 * abs(cya - cyb) + 1e-6
            if abs(cya - cyb) < 1e-4:
                assert max(wa, wb) <= 0.78 * abs(cxa - cxb) + 1e-6

    fig_dd = dd_2e6.plot(
        layout="dimension",
        draw_quivers=False,
        show=False,
        return_fig=True,
    )
    assert isinstance(fig_dd, Figure)
    fig_dd.canvas.draw()
    ax_d = fig_dd.axes[0]

    arrows = [p for p in ax_d.patches if isinstance(p, FancyArrowPatch)]
    assert len(arrows) == len(dd_2e6.edges)
    curved_arrows = [
        p
        for p in arrows
        if getattr(p.get_connectionstyle(), "rad", 0.0) != 0.0
    ]
    assert len(curved_arrows) >= 4
    assert all(
        abs(float(p.get_connectionstyle().rad)) >= 0.26 - 1e-6
        for p in curved_arrows
    )

    pill_texts = [t for t in ax_d.texts if t.get_bbox_patch() is not None]
    assert len(pill_texts) == len(dd_2e6.edges)
    for t in pill_texts:
        assert math.isclose(float(t.get_rotation()), 0.0, abs_tol=1e-6)
    plt.close(fig_cards)
    plt.close(fig_dd)

    tikz_empty = Quiver([]).to_tikz()
    assert r"\node at (0.0, 0.0) {$\varnothing$};" in tikz_empty
    tikz_fh = Quiver([], free_hypers=3).to_tikz()
    assert r"\node at (0.0, 0.0) {$\varnothing\; (+3\text{ free})$};" in tikz_fh

    hd = mq.hasse_diagram(mq.t_su(3))
    tikz_diag_map = hd.to_tikz(node_color={0: "gold", "Q2": "red!25"})
    assert r"\definecolor{mqdiagcol0}{HTML}{FFD700}" in tikz_diag_map
    assert "fill=mqdiagcol0" in tikz_diag_map and "(Q0)" in tikz_diag_map
    assert "fill=cyan!10" in tikz_diag_map and "(Q1)" in tikz_diag_map
    assert "fill=red!25" in tikz_diag_map and "(Q2)" in tikz_diag_map

    tikz_diag_seq = hd.to_tikz(node_color=["teal!20", "gold", None])
    assert "fill=teal!20" in tikz_diag_seq
    assert r"\definecolor{mqdiagcol1}{HTML}{FFD700}" in tikz_diag_seq
    assert "fill=mqdiagcol1" in tikz_diag_seq

    with pytest.raises(ValueError, match="Sequence node_color length"):
        hd.to_tikz(node_color=["red"])

    tikz_fwd = mq.to_tikz(
        hd, layout="dimension", show_dim=False, node_color={0: "gold"}
    )
    assert "(d=" not in tikz_fwd
    assert r"\definecolor{mqdiagcol0}{HTML}{FFD700}" in tikz_fwd


def test_tikz_latex_mathematica_and_html_rendering_fidelity() -> None:
    """Verify `to_tikz`, `to_latex`, `to_mathematica`, and `_repr_html_`."""
    q_nsl = Quiver([1, 2], [(0, 1, (2, 1))])
    html_str = q_nsl._repr_html_()
    assert "1 ((2,1))" in html_str
    assert "0 ((1,2))" in html_str

    q_nsl.graph.edges[0, 1]["weight"] = 2
    html_updated = q_nsl._repr_html_()
    assert ">2</td>" in html_updated

    q_he = Quiver([1, 1, "[2]"], [((0, 1, 2), 2)])
    assert "[1,2] (x2,full)" in q_he._repr_html_()

    q_star = Quiver.star(center=2, legs=[[1], [1], [1]])
    assert "Quiver(" in repr(q_star)
    assert "dim_CB" in str(q_star)
    assert "<table" in q_star._repr_html_()
    tikz_pre = q_star.to_tikz(include_preamble=True)
    assert r"\tikzset{" in tikz_pre
    assert r"\begin{tikzpicture}" in tikz_pre
    assert r"\end{tikzpicture}" in tikz_pre
    assert "Nodes" in q_star.to_mathematica()

    tikz_loop = mq.to_tikz(Quiver("(2)@2adj-[4]"))
    assert "snake it" not in tikz_loop
    assert r"2\,\text{adj}" in tikz_loop

    tikz_2t = mq.to_tikz(Quiver([1, 2], [(0, 1, (2, 1))]))
    tikz_3t = mq.to_tikz(Quiver([1, 2], [(0, 1, (1, 2, 1))]))
    assert "[snake it]" in tikz_2t
    assert "[snake it]" in tikz_3t

    tikz_g2 = mq.to_tikz(Quiver.affine("G2"))
    assert "(3,1)" in tikz_g2

    q_hyp = Quiver(
        ["SO(4)", "USp(2)", "SO(4)"],
        hyperedges=[{"nodes": [0, 1, 2], "multiplicity": 2, "matter": "half"}],
        free_hypers=3,
    )
    tikz_hyp = mq.to_tikz(q_hyp)
    assert "(he0)" in tikz_hyp
    assert "[dashed] (he0) -- (n0);" in tikz_hyp
    assert "[dashed] (he0) -- (n1);" in tikz_hyp
    assert "[dashed] (he0) -- (n2);" in tikz_hyp
    assert r"\scriptstyle 2" in tikz_hyp

    q_full_hyp = Quiver(
        [1, 1, "[2]"],
        hyperedges=[{"nodes": [0, 1, 2], "multiplicity": 1, "matter": "full"}],
    )
    tikz_full = mq.to_tikz(q_full_hyp)
    assert "\\draw (he0) -- (n0);" in tikz_full
    assert "dashed" not in tikz_full

    q_su = Quiver(["SU(3)"], [(0, 0, (2, 1, "antisymmetric", True))])
    tikz_su = mq.to_tikz(q_su)
    assert r"\mathrm{SU}(3)" in tikz_su
    assert r"2\,\Lambda^2_{0}" in tikz_su
    assert "snake it" not in tikz_su

    tikz_sqed = Quiver("(1)-[2]").to_tikz(style="colored", show_excess=True)
    expected_sqed = (
        "\\begin{tikzpicture}[baseline=0,font=\\footnotesize]\n"
        "    \\node[node, label=below:{$1\\,(e=0)$},fill=cyan!15] "
        "(n0) at (0.0, 0.0) {};\n"
        "    \\node[sqnode, label=right:{$2$}] (n1) at (0.0, 1.5) {};\n"
        "    \\draw (n0) -- (n1);\n"
        "\\end{tikzpicture}"
    )
    assert tikz_sqed == expected_sqed

    tikz_tsu3 = mq.t_su(3).to_tikz()
    assert "label=below:{$1$}] (n0)" in tikz_tsu3
    assert "label=below:{$2$}] (n1)" in tikz_tsu3
    assert "label=right:{$3$}] (n2)" in tikz_tsu3

    tikz_d4 = mq.affine_dynkin_quiver("D4").to_tikz()
    assert "label=left:{$1$}] (n3)" in tikz_d4
    tikz_e6 = mq.affine_dynkin_quiver("E6").to_tikz()
    assert "label=above:{$2$}] (n3)" in tikz_e6
    assert "label=left:{$1$}] (n4)" in tikz_e6
    tikz_d5 = mq.affine_dynkin_quiver("D5").to_tikz()
    assert "label=left:{$2$}] (n2)" in tikz_d5
    assert "label=left:{$1$}] (n4)" in tikz_d5

    m_str = q_hyp.to_mathematica()
    assert mq.to_mathematica(q_hyp) == m_str
    assert '"Hyperedges" -> {<|' in m_str
    assert '"Multiplicity" -> 2' in m_str
    assert '"Matter" -> "half"' in m_str
    assert '"FreeHypers" -> 3' in m_str

    q_opp = Quiver([2, 2], [(0, 1, (1, 1, -1)), (0, 1, (1, -1, 1))])
    m_opp = q_opp.to_mathematica()
    assert '"Edges" -> {{0, 1, 2, {1, -1}}}' in m_opp
    assert '"Adjacency" -> {{0, 2}, {2, 0}}' in m_opp

    q_theta = Quiver(
        [mq.QuiverNode("SO(4)", discrete_theta="-"), "[USp(4)]"], [(0, 1, 1)]
    )
    assert '"DiscreteTheta" -> <|0 -> "-"|>' in q_theta.to_mathematica()

    assert (
        Quiver([1, 2], []).to_latex(tikz=False)
        == r"\mathrm{U}(1) \sqcup \mathrm{U}(2)"
    )
    assert (
        Quiver("(1)=(1)", free_hypers=2).to_latex(tikz=False)
        == r"\mathrm{U}(1) = \mathrm{U}(1) + 2\text{ free hypers}"
    )
    assert r"\mathrm{HE}" in q_hyp.to_latex(tikz=False)
    assert r"\begin{tikzpicture}" in mq.to_latex(Quiver("(1)-[2]"))
