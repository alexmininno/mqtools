"""Tests for Dynkin diagram, root, weight, and branching visualizations."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pytest
from matplotlib.figure import Figure
from matplotlib.patches import FancyArrowPatch, PathPatch, Polygon

import mqtools as mq


ALL_SIMPLE_TEST_ALGEBRAS = (
    "A1",
    "A2",
    "A5",
    "B2",
    "B3",
    "B5",
    "C2",
    "C3",
    "C5",
    "D3",
    "D4",
    "D5",
    "E6",
    "E7",
    "E8",
    "F4",
    "G2",
)


def test_top_level_lie_plotting_and_kac_exports() -> None:
    """Verify public top-level and submodule exports for Lie plotting APIs."""
    expected = (
        "affine_marks",
        "coxeter_number",
        "dual_coxeter_number",
        "kac_marks",
        "plot_branching",
        "plot_dynkin",
        "plot_dynkins",
        "plot_roots",
        "plot_weights",
    )
    for name in expected:
        assert hasattr(mq, name), f"Missing top-level export: {name}"
        assert name in mq.__all__, f"{name} missing from mqtools.__all__"
        assert hasattr(mq.liealgebras, name)
        assert name in mq.liealgebras.__all__


@pytest.mark.parametrize("alg", ALL_SIMPLE_TEST_ALGEBRAS)
@pytest.mark.parametrize("slansky", [False, True])
def test_kac_marks_coxeter_numbers_and_affine_cartan_nullvectors(
    alg: str,
    slansky: bool,
) -> None:
    """Verify Kac marks, comarks, Coxeter numbers, and affine nullvectors.

    Args:
        alg (str): Simple Cartan Lie algebra identifier.
        slansky (bool): Whether to use Slansky node numbering.
    """
    rs = mq.parse_algebra(alg, slansky=slansky)
    marks_full = mq.kac_marks(alg, slansky=slansky, include_affine=True)
    marks_fin = mq.kac_marks(alg, slansky=slansky, include_affine=False)
    comarks_full = mq.kac_marks(
        alg, dual=True, slansky=slansky, include_affine=True
    )
    comarks_fin = mq.affine_marks(
        alg, dual=True, slansky=slansky, include_affine=False
    )

    assert marks_full[0] == 1 and comarks_full[0] == 1
    assert marks_full[1:] == marks_fin
    assert comarks_full[1:] == comarks_fin
    assert rs.highest_root_simple == marks_fin
    assert rs.kac_marks(dual=False, include_affine=True) == marks_full
    assert rs.kac_marks(dual=True, include_affine=True) == comarks_full

    h_num = mq.coxeter_number(alg)
    hv_num = mq.dual_coxeter_number(alg)
    assert rs.coxeter_number == h_num == sum(marks_full)
    assert rs.dual_coxeter_number == hv_num == sum(comarks_full)
    assert len(rs.positive_roots) * 2 == rs.rank * h_num

    assert rs.highest_root == mq.adjoint_highest_weight(alg, slansky=slansky)

    a_tilde = rs.affine_cartan_matrix()
    assert a_tilde.shape == (rs.rank + 1, rs.rank + 1)
    assert np.all(a_tilde[1:, 1:] == rs.cartan_matrix)
    a_vec = np.array(marks_full, dtype=int)
    av_vec = np.array(comarks_full, dtype=int)
    assert np.all(a_vec @ a_tilde == 0)
    assert np.all(a_tilde @ av_vec == 0)


def test_kac_marks_known_values_and_error_handling() -> None:
    """Verify reference Kac mark/comark tables and invalid input errors."""
    assert mq.kac_marks("E8", slansky=False) == (1, 2, 3, 4, 6, 5, 4, 3, 2)
    assert mq.kac_marks("E8", slansky=True) == (1, 2, 4, 6, 5, 4, 3, 2, 3)
    assert mq.kac_marks("F4", dual=False) == (1, 2, 3, 4, 2)
    assert mq.kac_marks("F4", dual=True) == (1, 2, 3, 2, 1)
    assert mq.kac_marks("G2", slansky=False, dual=False) == (1, 3, 2)
    assert mq.kac_marks("G2", slansky=False, dual=True) == (1, 1, 2)
    assert mq.kac_marks("G2", slansky=True, dual=False) == (1, 2, 3)
    assert mq.kac_marks("G2", slansky=True, dual=True) == (1, 2, 1)

    with pytest.raises(ValueError, match="simple"):
        mq.kac_marks("U1")
    with pytest.raises(ValueError, match="simple"):
        mq.kac_marks("A2 + A1")
    with pytest.raises(ValueError, match="simple"):
        mq.coxeter_number("D2")


@pytest.mark.parametrize("alg", ALL_SIMPLE_TEST_ALGEBRAS)
@pytest.mark.parametrize("affine", [False, True])
def test_plot_dynkin_all_simple_and_affine_diagrams(
    alg: str,
    affine: bool,
) -> None:
    """Render finite and affine Dynkin diagrams across all simple families.

    Args:
        alg (str): Simple Cartan Lie algebra identifier.
        affine (bool): Whether to render the untwisted affine extension.
    """
    fig = mq.plot_dynkin(
        alg,
        affine=affine,
        show_indices=True,
        marks=affine,
        show=False,
        return_fig=True,
    )
    assert isinstance(fig, Figure)
    ax = fig.axes[0]
    texts = [t.get_text() for t in ax.texts]
    rk = mq.rank_of(alg)
    expected_indices = (
        {str(k) for k in range(rk + 1)}
        if affine
        else {str(k) for k in range(1, rk + 1)}
    )
    assert expected_indices.issubset(set(texts))
    plt.close(fig)


def test_plot_dynkin_slansky_comarks_composite_and_fluent_methods(
    tmp_path: Path,
) -> None:
    """Verify Slansky numbering, comarks, node deletion, and fluent methods.

    Args:
        tmp_path (Path): Temporary directory fixture.
    """
    fig_e6 = mq.plot_dynkin(
        "E6",
        affine=True,
        slansky=True,
        show_indices=True,
        marks="comarks",
        removed_nodes=3,
        show_legend=True,
        show=False,
        return_fig=True,
    )
    assert isinstance(fig_e6, Figure)
    ax_e6 = fig_e6.axes[0]
    assert ax_e6.get_legend() is not None
    assert sum(1 for ln in ax_e6.lines if ln.get_linestyle() == "--") == 3
    assert len(ax_e6.patches) == 1
    assert [t.get_text() for t in ax_e6.texts] == [
        "0",
        "1",
        "2",
        "3",
        "4",
        "5",
        "6",
        "1",
        "1",
        "2",
        "3",
        "2",
        "1",
        "2",
    ]
    plt.close(fig_e6)

    fig_comp = mq.plot_dynkin(
        "SU(3) + SU(2) + U(1)",
        show_indices=True,
        weights=(1, 0, 1, -2),
        highlight_nonzero=True,
        show=False,
        return_fig=True,
    )
    assert isinstance(fig_comp, Figure)
    assert "-2" in {t.get_text() for t in fig_comp.axes[0].texts}
    plt.close(fig_comp)

    rs_g2 = mq.parse_algebra("G2", slansky=True)
    fig_rs = rs_g2.plot_dynkin(
        affine=True, show_indices=True, marks=True, show=False, return_fig=True
    )
    assert isinstance(fig_rs, Figure)
    assert len(fig_rs.axes[0].lines) == 4
    assert [t.get_text() for t in fig_rs.axes[0].texts] == [
        "0",
        "1",
        "2",
        "1",
        "2",
        "3",
    ]
    plt.close(fig_rs)

    rep_27 = mq.irrep("E6", "27")
    fig_rep = rep_27.plot_dynkin(show_indices=True, show=False, return_fig=True)
    assert isinstance(fig_rep, Figure)
    assert [t.get_text() for t in fig_rep.axes[0].texts] == [
        "1",
        "2",
        "3",
        "4",
        "5",
        "6",
        "1",
        "0",
        "0",
        "0",
        "0",
        "0",
    ]
    plt.close(fig_rep)

    hw_56 = mq.find_highest_weights_by_dimension("E7", 56)[0]
    fig_hw = hw_56.plot_dynkin(show_indices=True, show=False, return_fig=True)
    assert isinstance(fig_hw, Figure)
    assert [t.get_text() for t in fig_hw.axes[0].texts] == [
        "1",
        "2",
        "3",
        "4",
        "5",
        "6",
        "7",
        "0",
        "0",
        "0",
        "0",
        "0",
        "0",
        "1",
    ]
    plt.close(fig_hw)

    orb = mq.get_nilpotent_orbit("E6", "2A1")
    fig_orb = orb.plot_dynkin(show_indices=True, show=False, return_fig=True)
    assert isinstance(fig_orb, Figure)
    assert [t.get_text() for t in fig_orb.axes[0].texts[-6:]] == [
        "1",
        "0",
        "0",
        "0",
        "0",
        "1",
    ]
    plt.close(fig_orb)

    out_png = tmp_path / "dynkins_grid.png"
    fig_grid = mq.plot_dynkins(
        ["E6", "E6", "G2", "G2"],
        titles=["E6 fin", "E6^(1) B", "G2^(1) B", "G2^(1) S"],
        cols=2,
        affine=[False, True, True, True],
        slansky=[False, False, False, True],
        show_indices=True,
        marks=[False, True, True, "comarks"],
        save_to=str(out_png),
        show=False,
        return_fig=True,
    )
    assert isinstance(fig_grid, Figure)
    assert [ax.get_title() for ax in fig_grid.axes[:4]] == [
        "E6 fin",
        "E6^(1) B",
        "G2^(1) B",
        "G2^(1) S",
    ]
    assert out_png.exists() and out_png.stat().st_size > 0
    plt.close(fig_grid)

    fig_aff_forest = mq.plot_dynkin(
        "A2 + A1",
        affine=True,
        show_indices=True,
        marks=True,
        show=False,
        return_fig=True,
    )
    assert isinstance(fig_aff_forest, Figure)
    assert len(fig_aff_forest.axes[0].lines) == 5
    assert [t.get_text() for t in fig_aff_forest.axes[0].texts] == [
        "0",
        "1",
        "2",
        "0",
        "1",
        "1",
        "1",
        "1",
        "1",
        "1",
    ]
    plt.close(fig_aff_forest)

    with pytest.raises(ValueError, match=r"abelian u\(1\)"):
        mq.plot_dynkin("U1", affine=True, show=False)
    with pytest.raises(ValueError, match=r"abelian u\(1\)"):
        mq.plot_dynkin("A2 + U1", affine=True, show=False)
    with pytest.raises(ValueError, match="removed_nodes"):
        mq.plot_dynkin("A3", removed_nodes=9, show=False)


def test_twisted_dynkin_kac_automorphism_and_slansky_badges(
    tmp_path: Path,
) -> None:
    """Verify twisted Dynkin diagrams, Kac plots, and `[Slansky]` badges.

    Args:
        tmp_path (Path): Temporary directory fixture.
    """
    expected_bond_lines = {
        "A2^(2)": 4,
        "A4^(2)": 4,
        "A5^(2)": 4,
        "D5^(2)": 6,
        "E6^(2)": 5,
        "D4^(3)": 4,
    }
    for spec, exp_lines in expected_bond_lines.items():
        fig = mq.plot_dynkin(
            spec,
            show_indices=True,
            marks=True,
            show=False,
            return_fig=True,
        )
        assert isinstance(fig, Figure)
        assert len(fig.axes[0].lines) == exp_lines
        assert len(fig.axes[0].patches) >= 1
        marks_str = [str(m) for m in mq.kac_marks(spec)]
        assert [
            t.get_text() for t in fig.axes[0].texts[-len(marks_str) :]
        ] == marks_str
        plt.close(fig)

    e6_auts = mq.kac_automorphisms("E6", order=3, slansky=True)
    out_file = tmp_path / "e6_kac_grid.png"
    grid_fig = mq.plot_dynkins(
        e6_auts,
        show_indices=True,
        highlight_nonzero=True,
        filename=str(out_file),
        show=False,
        return_fig=True,
    )
    assert isinstance(grid_fig, Figure) and out_file.exists()
    assert len(grid_fig.axes) >= len(e6_auts)
    plt.close(grid_fig)

    single_fig = e6_auts[0].plot_dynkin(show=False, return_fig=True)
    assert isinstance(single_fig, Figure)
    assert [t.get_text() for t in single_fig.axes[0].texts[-7:]] == [
        str(x) for x in e6_auts[0].kac_labels
    ]
    plt.close(single_fig)

    # Twisted affine diagrams suppress [Slansky]; untwisted affine includes it
    ka_tw2 = mq.kac_automorphism("E6^(2)", (1, 0, 0, 0, 0)).in_slansky()
    rs_e6_sl = mq.RootSpace("E6", slansky=True)
    fig_tw = mq.plot_dynkins(
        ["E6^(2)", ka_tw2, rs_e6_sl],
        twist=[None, None, 2],
        slansky=True,
        show=False,
        return_fig=True,
    )
    assert isinstance(fig_tw, Figure)
    titles_tw = [ax.get_title() for ax in fig_tw.axes]
    assert all("[Slansky]" not in t for t in titles_tw)
    plt.close(fig_tw)

    fig_untw = mq.plot_dynkins(
        ["E6^(1)"], slansky=True, show=False, return_fig=True
    )
    assert isinstance(fig_untw, Figure)
    assert "[Slansky]" in fig_untw.axes[0].get_title()
    plt.close(fig_untw)


def test_plot_roots_and_composite_coxeter_plane_projections() -> None:
    """Verify `plot_roots` and composite `h_max` Coxeter plane projections."""
    for alg in ("A1", "A2", "B2", "G2", "A3", "D4", "F4", "E6", "E8"):
        fig = mq.plot_roots(
            alg,
            show_fundamental_weights=(mq.rank_of(alg) == 2),
            show=False,
            return_fig=True,
        )
        assert isinstance(fig, Figure)
        ax = fig.axes[0]
        n_roots = 2 * len(mq.RootSpace(alg).positive_roots)
        assert f"({n_roots} roots" in ax.get_title()
        if mq.rank_of(alg) == 2:
            ann_texts = {t.get_text() for t in ax.texts}
            assert {r"$\omega_{1}$", r"$\omega_{2}$"} <= ann_texts
        plt.close(fig)

    rs_g2_s = mq.parse_algebra("G2", slansky=True)
    fig_s = rs_g2_s.plot_roots(
        show_fundamental_weights=True, show=False, return_fig=True
    )
    assert isinstance(fig_s, Figure)
    assert "[Slansky]" in fig_s.axes[0].get_title()
    assert "(12 roots" in fig_s.axes[0].get_title()
    plt.close(fig_s)

    with pytest.raises(ValueError, match="no non-zero roots"):
        mq.plot_roots("U1", show=False)

    fig_comp = mq.plot_roots("E8 + A1", show=False, return_fig=True)
    assert isinstance(fig_comp, Figure)
    assert "242 roots, Coxeter projection" in fig_comp.axes[0].get_title()
    assert len(fig_comp.axes[0].collections[0].get_offsets()) > 0
    plt.close(fig_comp)

    fig_d2_u1 = mq.plot_roots("D2 + U1", show=False, return_fig=True)
    assert isinstance(fig_d2_u1, Figure)
    assert "4 roots, Coxeter projection" in fig_d2_u1.axes[0].get_title()
    assert len(fig_d2_u1.axes[0].collections[0].get_offsets()) > 0
    plt.close(fig_d2_u1)


def test_plot_weights_irreps_repsum_and_multiplicity_rings() -> None:
    """Verify `plot_weights` across rank-1, rank-2, high-rank, and `RepSum`."""
    fig_a1 = mq.irrep("A1", (3,)).plot_weights(show=False, return_fig=True)
    assert isinstance(fig_a1, Figure)
    assert "(dim=4)" in fig_a1.axes[0].get_title()
    assert len(fig_a1.axes[0].collections[0].get_offsets()) == 4
    plt.close(fig_a1)

    g2_adj = mq.irrep("G2", (0, 1))
    fig_g2 = g2_adj.plot_weights(
        show_chamber=True, show_labels="dominant", show=False, return_fig=True
    )
    assert isinstance(fig_g2, Figure)
    assert "(dim=14)" in fig_g2.axes[0].get_title()
    assert any(isinstance(p, Polygon) for p in fig_g2.axes[0].patches)
    plt.close(fig_g2)

    fig_a3 = mq.plot_weights("A3", (1, 0, 1), show=False, return_fig=True)
    assert isinstance(fig_a3, Figure)
    assert "(dim=15)" in fig_a3.axes[0].get_title()
    assert len(fig_a3.axes[0].collections[0].get_offsets()) == 9

    fig_a3_kw = mq.plot_weights(
        (1, 0, 1), algebra="A3", show=False, return_fig=True
    )
    assert isinstance(fig_a3_kw, Figure)
    assert fig_a3_kw.axes[0].get_title() == fig_a3.axes[0].get_title()
    plt.close(fig_a3)
    plt.close(fig_a3_kw)

    su3_3 = mq.irrep("A2", (1, 0))
    prod = su3_3 * su3_3.conjugate
    fig_sum = prod.plot_weights(show_labels="all", show=False, return_fig=True)
    assert isinstance(fig_sum, Figure)
    ax_sum = fig_sum.axes[0]
    assert "(dim=9)" in ax_sum.get_title()
    assert len(ax_sum.collections[0].get_offsets()) == 7
    assert sum(1 for p in ax_sum.patches if isinstance(p, PathPatch)) == 2
    assert sorted(t.get_text() for t in ax_sum.texts) == [
        "(-1,-1)",
        "(-1,2)",
        "(-2,1)",
        "(0,0)",
        "(1,-2)",
        "(1,1)",
        "(2,-1)",
    ]
    plt.close(fig_sum)


def test_plot_branching_single_step_chains_and_orientations(
    tmp_path: Path,
) -> None:
    """Verify `plot_branching` across 3-arg calls, chains, and orientations.

    Args:
        tmp_path (Path): Temporary directory fixture.
    """
    out_single = tmp_path / "branch_single.png"
    out_chain = tmp_path / "branch_chain.png"
    fig1 = mq.plot_branching(
        "E6",
        "27",
        "D5 + U1",
        filename=str(out_single),
        show=False,
        return_fig=True,
    )
    assert isinstance(fig1, Figure) and out_single.exists()
    assert (
        sum(1 for p in fig1.axes[0].patches if isinstance(p, FancyArrowPatch))
        == 3
    )
    assert "(dim=27)" in fig1.axes[0].get_title()
    plt.close(fig1)

    fig2 = mq.plot_branching(
        "E6",
        "27",
        ["D5 + U1", "A4 + U1 + U1"],
        filename=str(out_chain),
        show=False,
        return_fig=True,
    )
    assert isinstance(fig2, Figure) and out_chain.exists()
    assert (
        sum(1 for p in fig2.axes[0].patches if isinstance(p, FancyArrowPatch))
        >= 9
    )
    assert "A4 + U1 + U1" in {t.get_text() for t in fig2.axes[0].texts}
    plt.close(fig2)

    rep_27 = mq.irrep("E6", "27")
    fig_h = rep_27.plot_branching(
        ["SO(10)", "SU(5)", "SU(3) + SU(2)"],
        orientation="horizontal",
        show_dims=True,
        show=False,
        return_fig=True,
    )
    assert isinstance(fig_h, Figure)
    texts_h = [t.get_text() for t in fig_h.axes[0].texts]
    assert any("[d=27]" in t for t in texts_h)
    assert any("[d=16]" in t for t in texts_h)
    plt.close(fig_h)

    hw_27 = rep_27.highest_weight
    fig_v = hw_27.plot_branching(
        "A2 + G2",
        embedding_type="S",
        orientation="vertical",
        show=False,
        return_fig=True,
    )
    assert isinstance(fig_v, Figure)
    assert (
        sum(1 for p in fig_v.axes[0].patches if isinstance(p, FancyArrowPatch))
        == 2
    )
    assert "(3, 7)" in {t.get_text() for t in fig_v.axes[0].texts}
    plt.close(fig_v)

    repsum_so10 = rep_27.branch_to("SO(10)")
    fig_rs = repsum_so10.plot_branching(
        ["SU(5)", "SU(3) + SU(2)"], show=False, return_fig=True
    )
    assert isinstance(fig_rs, Figure)
    assert (
        sum(
            1
            for p in fig_rs.axes[0].patches
            if isinstance(p, FancyArrowPatch)
        )
        >= 4
    )
    plt.close(fig_rs)


def test_plotting_error_guards_and_figure_cleanup() -> None:
    """Verify plotting error paths close open Matplotlib figures cleanly."""
    plt.close("all")
    with pytest.raises(ValueError, match="no Dynkin nodes"):
        mq.plot_dynkin("A0")
    with pytest.raises(ValueError, match="non-empty representation"):
        mq.plot_weights(mq.RepSum("A2", {}))
    with pytest.raises(ValueError, match="non-empty representation"):
        mq.plot_weights(mq.irrep("A0", "trivial"))
    assert plt.get_fignums() == []

    bad_path = "/nonexistent_dir_lie_plotting_cleanup/plot.png"
    with pytest.raises(OSError, match="nonexistent_dir_lie_plotting_cleanup"):
        mq.plot_dynkin("A2", filename=bad_path)
    with pytest.raises(ValueError, match="no Dynkin nodes"):
        mq.plot_dynkins(["A2", "A0"])
    with pytest.raises(OSError, match="nonexistent_dir_lie_plotting_cleanup"):
        mq.plot_roots("A2", filename=bad_path)
    with pytest.raises(OSError, match="nonexistent_dir_lie_plotting_cleanup"):
        mq.plot_weights("A2", (1, 0), filename=bad_path)
    with pytest.raises(OSError, match="nonexistent_dir_lie_plotting_cleanup"):
        mq.plot_branching("A2", "A1 + U1", (1, 0), filename=bad_path)
    assert plt.get_fignums() == []
