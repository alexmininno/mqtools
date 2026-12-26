"""Tests for SeriesResult, plethystic operators, integration, and HWG functions.

Covers SeriesResult arithmetic, display, SymPy interoperability, selective
refinement and unrefinement, plethystic operators (PE, PL, PEF, PLF,
PolySeries), continuous Haar/Weyl and finite-group Molien integration, Highest
Weight Generating functions, and character decomposition utilities.
"""

from __future__ import annotations

import math
import time
import typing
from pathlib import Path

import pytest
import sympy as sp

import mqtools as mq
from mqtools.hilbert_series.utils.plethystics import PolySeries


def test_series_result_core_display_and_sympy_interop() -> None:
    """Verify SeriesResult display, indexing, coeff, subs, and SymPy ops."""
    t, z = sp.Symbol("t", positive=True), sp.Symbol("z_1", positive=True)
    raw = 5 * t**2 + (z + 1 / z) * t + 1
    sr = mq.SeriesResult(raw, order=2)

    s_txt = str(sr)
    assert s_txt.startswith("1 + ")
    assert s_txt.endswith("5*t**2")
    assert repr(sr) == s_txt

    assert sr[0] == 1
    assert sp.expand(sr[1] - (z + 1 / z)) == 0
    assert sr[2] == 5
    assert sr[3] == 0
    assert sr[0:3:2] == [1, 5]

    assert sr.coeff(0) == 1
    assert sr.coeff(2) == 5
    assert sr.coeff(1, "z_1") == t
    assert sr.coeff("z_1", 1) == t
    assert sr.coeff("z_1", -1) == t
    assert sr.coeff(0, "z_1") == 1 + 5 * t**2
    assert sr.coeff(t, 2) == 5

    coeffs = sr.coefficients()
    assert list(coeffs.keys()) == [0, 1, 2]
    assert coeffs[0] == 1
    assert coeffs[2] == 5
    assert sr.to_list() == [1, sp.expand(z + 1 / z), 5]

    sr_sub1 = sr.subs({"z_1": 1})
    sr_sub2 = sr.subs(z_1=1)
    sr_sub3 = sr.subs("z_1", 1)
    assert isinstance(sr_sub1, mq.SeriesResult)
    assert sr_sub1 == 1 + 2 * t + 5 * t**2
    assert sr_sub1 == sr_sub2 == sr_sub3
    assert sr_sub1.to_list() == [1, 2, 5]

    sr_twice = 2 * sr
    assert isinstance(sr_twice, mq.SeriesResult)
    assert sr_twice[0] == 2
    assert (sr + 3)[0] == 4
    assert (sr - sr) == 0
    assert sp.expand(sr) == sp.expand(raw)
    assert sr.free_symbols == raw.free_symbols

    sr_half = mq.SeriesResult(1 + 2 * t ** sp.Rational(1, 2) + 3 * t, order=1)
    assert sr_half[0] == 1
    assert sr_half[0.5] == 2
    assert sr_half[sp.Rational(1, 2)] == 2
    assert sr_half[1] == 3
    assert sr_half.to_list(order=1) == [1, 2, 3]
    assert str(sr_half) == "1 + 2*t**(1/2) + 3*t"


def test_series_result_arithmetic_truncation_and_double_charge() -> None:
    """Verify polynomial truncation and double_charge validation in dunders."""
    t = sp.Symbol("t", positive=True)
    s2 = mq.SeriesResult(1 + 2 * t + 3 * t**2, order=2)
    s4 = mq.SeriesResult(1 + t + t**2 + t**3 + t**4, order=4)

    prod = s2 * s4
    assert prod.order == 2
    assert prod.expr == 1 + 3 * t + 6 * t**2

    tot = s2 + s4
    assert tot.order == 2
    assert tot.expr == 2 + 3 * t + 4 * t**2

    sq = s2**2
    assert sq.order == 2
    assert sq.expr == 1 + 4 * t + 10 * t**2

    s_dc = mq.SeriesResult(1 + 3 * t**2, order=2, double_charge=True)
    with pytest.raises(ValueError, match="double_charge"):
        _ = s2 + s_dc
    with pytest.raises(ValueError, match="double_charge"):
        _ = s2 * s_dc

    z = sp.Symbol("z", positive=True)
    char_sr = mq.SeriesResult(z + 1 / z)
    comb = char_sr * s_dc
    assert comb.double_charge is True


def test_series_result_hash_and_equality_invariants() -> None:
    """Verify hash(a) == hash(b) whenever a == b across assumptions & forms."""
    t_raw = sp.Symbol("t")
    t_pos = sp.Symbol("t", positive=True)

    sr_raw = mq.SeriesResult(1 + t_raw)
    sr_pos = mq.SeriesResult(1 + t_pos)
    sr_rat = mq.SeriesResult((1 - t_pos**2) / (1 - t_pos))
    sr_lst = mq.SeriesResult([1, 0, 1])

    assert sr_raw == sr_pos == sr_rat == sr_lst
    assert len({sr_raw, sr_pos, sr_rat, sr_lst}) == 1

    sr_f = mq.SeriesResult(1 + t_pos, double_charge=False)
    sr_dc = mq.SeriesResult(1 + t_pos, double_charge=True)
    assert sr_pos == sr_f
    assert sr_pos != sr_dc
    assert sr_dc != sr_pos
    assert sr_f != sr_dc
    assert hash(sr_pos) == hash(sr_f)
    assert len({sr_pos, sr_f, sr_dc}) == 2 == len({sr_f, sr_dc, sr_pos})

    z1 = sp.Symbol("z1", positive=True)
    z_1 = sp.Symbol("z_1", positive=True)
    sr_z1 = mq.SeriesResult(1 + z1 * t_pos)
    sr_z_1 = mq.SeriesResult(1 + z_1 * t_pos)
    assert sr_z1 == sr_z_1
    assert hash(sr_z1) == hash(sr_z_1)
    assert len({sr_z1, sr_z_1}) == 1

    c_sum = mq.SeriesResult(1 + (z1 + z_1) * t_pos)
    d_sum = mq.SeriesResult(1 + 2 * z1 * t_pos)
    assert (c_sum == d_sum) == (d_sum == c_sum) is True
    assert hash(c_sum) == hash(d_sum)
    assert len({c_sum, d_sum}) == 1


def test_series_result_half_steps_list_round_trip_and_rational_slicing() -> (
    None
):
    """Verify half_steps in to_list/from_list and rational slicing."""
    t = sp.Symbol("t", positive=True)
    sr_int = mq.SeriesResult(1 + 3 * t + 5 * t**2, order=2)
    assert sr_int.to_list() == [1, 3, 5]
    assert sr_int.to_list(half_steps=True) == [1, 0, 3, 0, 5]
    assert mq.SeriesResult.from_list([1, 3, 5], half_steps=False) == sr_int
    assert (
        mq.SeriesResult.from_list([1, 0, 3, 0, 5], order=4, half_steps=True)
        .truncate(2)
        == sr_int
    )

    sr_half = mq.SeriesResult(
        1 + 2 * t ** sp.Rational(1, 2) + 3 * t + 4 * t ** sp.Rational(3, 2),
        order=1.5,
    )
    assert sr_half[:] == [1, 2, 3, 4]
    assert sr_half[0:1.5:0.5] == [1, 2, 3]
    half = sp.Rational(1, 2)
    assert sr_half[half : sp.Integer(2) : half] == [2, 3, 4]


def test_series_result_rational_coeffs_and_pl_algebra_id() -> None:
    """Verify coefficients() preserves Rational and identify_algebra use_pl."""
    t = sp.Symbol("t", positive=True)
    sr = mq.SeriesResult(1 + sp.Rational(1, 2) * t + 3 * t**2, t, order=2)
    coeffs = sr.coefficients(as_sympy=False)
    assert coeffs[0] == 1 and isinstance(coeffs[0], int)
    assert coeffs[1] == sp.Rational(1, 2) and isinstance(coeffs[1], sp.Rational)
    assert coeffs[1] == sr[1]

    hs_a1_ord1 = mq.Quiver("1-[2]").coulomb_hs(order=1, refined=True)
    m_ord1 = hs_a1_ord1.identify_algebra(use_pl=True)
    assert m_ord1.algebra == "A1"

    scaled = 2 * hs_a1_ord1
    m_scaled = scaled.identify_algebra(use_pl=True, warn=False)
    assert m_scaled.algebra == "A1"


def test_series_result_decompose_dict_serialization_round_trip() -> None:
    """Verify SeriesResult.decompose() survives to_dict and from_dict.

    Anchored to T(SU(3)) nilpotent-cone A2 HWG decomposition (arXiv:1408.6835).
    """
    hs = mq.hilbert_series_coulomb_branch(mq.t_su(3), order=2, refined=True)
    dec = hs.decompose("A2")
    payload = dec.to_dict()
    restored = mq.SeriesResult.from_dict(payload)
    assert restored == dec
    assert restored.algebra == "A2"
    assert restored.decompositions == dec.decompositions == {
        0: mq.RepSum("A2", {(0, 0): 1}),
        1: mq.RepSum("A2", {(1, 1): 1}),
        2: mq.RepSum("A2", {(2, 2): 1, (1, 1): 1}),
    }
    assert restored.unrefine() == hs.unrefine()
    assert restored.unrefine().to_list() == [1, 8, 35]


def test_resum_hilbert_series_termination_warning_and_strict_mode() -> None:
    """Verify resum warns on unverified low-order fits and honors strict."""
    q = mq.t_su(3)
    hs1 = q.coulomb_hs(order=1)

    with pytest.warns(mq.MqtoolsWarning, match="unverified"):
        assert hs1.resum() is not None
    with pytest.warns(mq.MqtoolsWarning, match="unverified"):
        assert mq.resum_hilbert_series(hs1) is not None

    assert hs1.resum(strict=True, warn=False) is None
    assert mq.resum_hilbert_series(hs1, strict=True, warn=False) is None

    hs6 = q.coulomb_hs(order=6)
    res_ok = hs6.resum(strict=True)
    assert res_ok is not None
    t = res_ok.grading_var
    expected = (1 + 2 * t + 2 * t**2 + t**3) / (1 - t) ** 6
    assert sp.simplify(res_ok.expr - expected) == 0


def test_coulomb_selective_refinement_fugacities_and_unrefine() -> None:
    """Verify Coulomb SeriesResult selective refinement and unrefine."""
    q = mq.Quiver.from_string("1 - 2 - [3]")

    hs_all = q.coulomb_hs(order=2, refined=True)
    assert isinstance(hs_all, mq.SeriesResult)
    assert hs_all.branch == "coulomb"
    assert set(hs_all.node_fugacities.keys()) == {0, 1}

    hs_un = q.coulomb_hs(order=2, refined=False)
    assert isinstance(hs_un, mq.SeriesResult)
    assert hs_all.unrefine() == hs_un
    assert mq.unrefine(hs_all) == hs_un
    assert hs_un.to_list() == [1, 8, 35]

    hs_only_0_dp = q.coulomb_hs(order=2, refined=[0])
    hs_only_0_dfs = q.coulomb_hs(order=2, refined=[0], force_dfs=True)
    hs_un_1 = q.coulomb_hs(order=2, refined=True, unrefine_nodes=[1])
    hs_post_un_1 = hs_all.unrefine(1)
    hs_post_un_str = hs_all.unrefine("z_1")

    assert hs_only_0_dp == hs_only_0_dfs
    assert hs_only_0_dp == hs_un_1
    assert hs_only_0_dp == hs_post_un_1
    assert hs_only_0_dp == hs_post_un_str
    assert set(hs_only_0_dp.node_fugacities.keys()) == {0}

    hs_custom = q.coulomb_hs(order=2, fugacities={0: "q_0", 1: "q_1"})
    assert {s.name for s in hs_custom.fugacities} == {"q_0", "q_1"}
    assert hs_custom.unrefine(1) == hs_only_0_dp.subs(
        {"z0": sp.Symbol("q_0", positive=True)}
    )

    hs_seq = q.coulomb_hs(order=2, refined=True, fugacities=["u_0", "u_1"])
    assert {s.name for s in hs_seq.fugacities} == {"u_0", "u_1"}
    assert hs_seq.unrefine() == hs_un


def test_coulomb_unframed_higher_rank_decoupling_with_unrefine_nodes() -> None:
    """Verify selective refinement when decoupling a rank > 1 gauge node."""
    q = mq.Quiver.affine("D4")
    center = 2

    hs_full = q.coulomb_hs(order=1, refined=True, decoupling_node=center)
    hs_part = q.coulomb_hs(
        order=1, refined=True, unrefine_nodes=[3], decoupling_node=center
    )
    hs_part_dfs = q.coulomb_hs(
        order=1,
        refined=True,
        unrefine_nodes=[3],
        decoupling_node=center,
        force_dfs=True,
    )
    assert hs_part == hs_part_dfs
    assert hs_part == hs_full.unrefine("z_3")
    # Affine D4 Coulomb branch O_min(D4) has dim so(8) = 28 (arXiv:1309.2657)
    t_var = hs_part.grading_var
    assert (
        hs_part.unrefine()
        == q.coulomb_hs(order=1, refined=False, decoupling_node=center)
        == 1 + 28 * t_var
    )


def test_higgs_branch_series_result_and_selective_refinement() -> None:
    """Verify Higgs SeriesResult selective refinement and custom fugacities.

    Anchored to SQED_4 = O_min(sl_4) Higgs branch HS (arXiv:0807.3720).
    """
    q = mq.Quiver.from_string("[2] - 1 - [2]")

    hs_hb_all = q.higgs_hs(order=2, refined=True)
    assert isinstance(hs_hb_all, mq.SeriesResult)
    assert hs_hb_all.branch == "higgs"
    assert set(hs_hb_all.node_fugacities.keys()) == {0, 2}

    hs_hb_un = q.higgs_hs(order=2, refined=False)
    assert isinstance(hs_hb_un, mq.SeriesResult)
    assert hs_hb_un.to_list() == [1, 15, 84]
    assert hs_hb_all.unrefine() == hs_hb_un

    hs_hb_0 = q.higgs_hs(order=2, refined=[0])
    hs_hb_un2 = q.higgs_hs(order=2, refined=True, unrefine_nodes=[2])
    assert hs_hb_0 == hs_hb_un2
    assert hs_hb_0 == hs_hb_all.unrefine(2)
    assert set(hs_hb_0.node_fugacities.keys()) == {0}

    hs_hb_custom = q.higgs_hs(
        order=2, refined=[0], fugacities={0: ["a_1", "b_1"]}
    )
    assert {s.name for s in hs_hb_custom.fugacities} == {"a_1", "b_1"}
    a1, b1 = sp.symbols("a_1 b_1")
    assert (
        sp.expand(
            hs_hb_custom[1]
            - (
                a1**2
                + 2 * a1 * b1
                + 2 * a1 / b1
                + 5
                + 2 * b1 / a1
                + 2 / (a1 * b1)
                + a1 ** (-2)
            )
        )
        == 0
    )
    assert hs_hb_custom.unrefine() == hs_hb_un


def test_wreathed_orthosymplectic_refinement_and_coulomb_helpers() -> None:
    """Verify wreathed orbit refinement, discrete w fugacity, and helpers."""
    q_wr = mq.Quiver.from_string("1 - [2] - 1")
    hs_wr_all = q_wr.wreathed_hs(order=2, refined=True, decoupling_node=False)
    hs_wr_orb = q_wr.wreathed_hs(order=2, refined=[0, 2], decoupling_node=False)
    assert isinstance(hs_wr_all, mq.SeriesResult)
    assert hs_wr_all == hs_wr_orb
    # Sym^2(C^2 / Z_2) wreathed Coulomb branch (arXiv:2007.04667)
    assert hs_wr_all.unrefine().to_list() == [1, 3, 11]
    assert hs_wr_all.unrefine() == q_wr.wreathed_hs(
        order=2, refined=False, decoupling_node=False
    )

    q_osp = mq.Quiver.from_string("SO(2) - [USp(2)]")
    hs_osp_w = q_osp.coulomb_hs(order=2, refined="w")
    hs_osp_unref = q_osp.coulomb_hs(order=2, refined=False)
    assert isinstance(hs_osp_w, mq.SeriesResult)
    t_s = sp.Symbol("t", positive=True)
    w_s = sp.Symbol("w", positive=True)
    # PE[2 * w * t^(1/2)]|_{w^2=1} for SO(2)-[USp(2)] (arXiv:1403.0585)
    assert (
        hs_osp_w
        == 1
        + 2 * w_s * t_s ** sp.Rational(1, 2)
        + 3 * t_s
        + 4 * w_s * t_s ** sp.Rational(3, 2)
        + 5 * t_s**2
    )
    assert hs_osp_w.unrefine("w") == hs_osp_unref

    q_u2 = mq.Quiver.from_string("2 - [4]")
    t_sym = sp.Symbol("t", positive=True)
    delta_sr = mq.delta_contribution(q_u2, {0: (1, -1)}, grading_var="t")
    assert isinstance(delta_sr, mq.SeriesResult)
    assert delta_sr.expr == t_sym**2
    assert mq.delta_contribution(q_u2, {0: (1, -1)}, as_exponent=True) == 2

    assert mq.local_monopole_dim_2x(q_u2, 0, (1, -1)) == 4
    assert mq.mixing_dim_2x(1, -1, edge_weight=1) == 2

    pf_sr = mq.prefactor((1, 1), grading_var="t", algebra="U")
    assert isinstance(pf_sr, mq.SeriesResult)
    assert pf_sr == 1 / ((1 - t_sym) * (1 - t_sym**2))

    fluxes = list(mq.generate_fluxes(2, 1))
    assert fluxes == [(1, 1), (1, 0), (1, -1), (0, 0), (0, -1), (-1, -1)]


def test_plethystics_and_polyseries_ergonomics() -> None:
    """Verify pe, pl, pef, plf operators and PolySeries formatting."""
    q = mq.Quiver.from_string("1 - [2]")
    hs = q.coulomb_hs(order=4, refined=True)

    pl_hs = hs.pl()
    assert isinstance(pl_hs, mq.SeriesResult)
    assert pl_hs.unrefine().to_list(order=4) == [0, 3, -1, 0, 0]

    reconstructed = pl_hs.pe(order=4)
    assert reconstructed == hs

    s_ferm = mq.pef("2*t", order=3)
    assert isinstance(s_ferm, mq.SeriesResult)
    assert s_ferm.to_list(order=3) == [1, 2, 1, 0]
    assert mq.plf(s_ferm, order=3).to_list(order=3) == [0, 2, 0, 0]

    t = sp.Symbol("t", positive=True)
    assert mq.plf(1 + t, order=6).expr == t
    # Fermionic plethystic inversion PEF/PLF across even/odd degrees
    # (arXiv:0710.1776)
    assert mq.plf(mq.pef(t + t**2 + t**3, order=6), order=6) == (
        t + t**2 + t**3
    )

    z = sp.Symbol("z")
    p1 = mq.PolySeries.from_sympy(
        z + 1 / z, [z], t_power=1, num_vars=1, order=2
    )
    p2 = 2 * p1
    p_diff = p2 - p1
    p_neg = -p1
    assert sp.expand(p_diff.to_sympy() - p1.to_sympy()) == 0
    assert sp.expand((p1 + p_neg).to_sympy()) == 0
    assert "t" in str(p1)
    assert p1.to_latex() != ""
    assert p1.to_mathematica() != ""
    assert p1._repr_latex_().startswith("$")


def test_half_integer_orders_across_plethystics_resum_and_hwg() -> None:
    """Verify half-integer orders are preserved without int() truncation."""
    t, z1, m1 = sp.symbols("t z1 m1", positive=True)

    s_in = mq.SeriesResult(2 * t ** sp.Rational(1, 2), order=2.5)
    s_pe = s_in.pe()
    assert s_pe.order == 2.5
    assert s_pe[sp.Rational(5, 2)] == 6
    assert s_pe.pl()[sp.Rational(1, 2)] == 2
    assert mq.pe(2 * t ** sp.Rational(1, 2), order=2.5)[sp.Rational(5, 2)] == 6

    s_pef = s_in.pef()
    assert s_pef.order == 2.5
    assert s_pef.plf()[sp.Rational(1, 2)] == 2

    hs_half = mq.pe(2 * t ** sp.Rational(1, 2), order=3.5)
    closed = hs_half.resum()
    assert closed is not None
    assert sp.simplify(closed.expr - (1 - t ** sp.Rational(1, 2)) ** (-2)) == 0

    hwg_sr = mq.SeriesResult(
        1
        + m1 * t ** sp.Rational(1, 2)
        + m1**2 * t
        + m1**3 * t ** sp.Rational(3, 2),
        order=1.5,
        algebra="A1",
    )
    hs_rec = hwg_sr.to_hs(fugacities=[z1])
    assert hs_rec.order == 1.5
    assert hs_rec.unrefine()[sp.Rational(3, 2)] == 4

    hs_list = hwg_sr.to_hs(fugacities=[z1], as_list=True)
    assert len(hs_list) == 4
    assert [sp.sympify(c).subs(z1, 1) for c in hs_list] == [1, 2, 3, 4]

    hs_dc = mq.t_su(2).coulomb_hs(2, refined=True, double_charge=True)
    assert hs_dc.order == 4
    assert hs_dc.double_charge is True
    hwg_dc = hs_dc.to_hwg(algebra="A1")
    assert hwg_dc.order == 4
    assert hwg_dc.double_charge is True
    hs_dc_rec = hwg_dc.to_hs()
    assert hs_dc_rec.double_charge is True
    assert hs_dc_rec.unrefine() == hs_dc.unrefine()


def test_plethystic_domain_validation_and_rational_grading() -> None:
    """Verify constant-term, negative-degree, and t^(1/3) plethystics."""
    t = sp.Symbol("t", positive=True)

    with pytest.raises(ValueError, match="constant term"):
        mq.pe([1, 2, 3])
    with pytest.raises(ValueError, match="constant term"):
        mq.pef([1, 2, 3])
    with pytest.raises(ValueError, match="constant term"):
        mq.pe(sp.Integer(1), order=3)
    with pytest.raises(ValueError, match="constant term"):
        mq.pe(1 + 2 * t, order=3)

    ps_bad = PolySeries.from_scalar(1, num_vars=1, order=3)
    with pytest.raises(ValueError, match="constant term"):
        ps_bad.pe()
    with pytest.raises(ValueError, match="constant term"):
        ps_bad.pef()

    with pytest.raises(ValueError, match="negative"):
        mq.pe(1 / t + t, order=2)
    with pytest.raises(ValueError, match="negative"):
        mq.pl(1 + 1 / t, order=2)

    res_third = mq.pe(t ** sp.Rational(1, 3), order=2)
    expected = sum(t ** sp.Rational(k, 3) for k in range(7))
    assert res_third.expr == expected
    assert mq.pl(res_third, order=2).expr == t ** sp.Rational(1, 3)


def test_exact_bigint_coefficients_above_float64_precision() -> None:
    """Verify PolySeries and pe/pl preserve exact integers above 2^53."""
    t, z = sp.symbols("t z", positive=True)
    expected_c20 = math.comb(119, 20)
    assert int(float(expected_c20)) != expected_c20

    hs_big = mq.pe(100 * z * t, order=20)
    assert hs_big[20] == expected_c20 * (z**20)
    pl_back = mq.pl(hs_big, order=20)
    assert pl_back.expr == 100 * z * t

    expected_c12 = math.comb(2500 + 12 - 1, 12)
    assert int(float(expected_c12)) != expected_c12
    hs_ng = mq.pe(2500 * z * t, order=12)
    assert hs_ng[12] == expected_c12 * (z**12)


def test_polyseries_and_list_plethystic_kwargs_and_errors() -> None:
    """Verify PolySeries and list inputs to pe, pef, pl, and plf."""
    z = mq.symbols("z")
    ps = mq.PolySeries.from_sympy(z + 1 / z, [z], order=2)
    assert mq.pe(ps).fugacities == [z]
    assert mq.pef(ps).fugacities == [z]
    assert mq.pl(mq.pe(ps)).fugacities == [z]
    assert mq.plf(mq.pef(ps)).fugacities == [z]
    assert mq.pe(ps, order=1, as_list=True) == [1, z + 1 / z]
    assert mq.pe([0, 1], order=5) == [1, 1, 1, 1, 1, 1]
    assert mq.pe([1], degree=1, order=3) == [1, 1, 1, 1]

    with pytest.raises(ValueError, match="starts with 0"):
        mq.PolySeries.zero(3).pl()
    with pytest.raises(ValueError, match="starts with 0"):
        mq.PolySeries.zero(3).plf()
    with pytest.raises(ValueError, match="empty"):
        mq.plf([])


def test_polyseries_bounds_arity_sympy_validation_and_complex_coeffs() -> None:
    """Verify PolySeries min-order arithmetic, bounds, and complex numbers."""
    z1, z2, w = sp.symbols("z1 z2 w")
    p2 = PolySeries.from_sympy(z1, [z1], t_power=1, order=2)
    p4 = PolySeries.from_sympy(z1, [z1], t_power=1, order=4)

    assert (p2 + p4).order == 2
    assert (p4 + p2).order == 2
    assert (p2 * p4).order == 2
    assert (p4 * p2).order == 2

    p_2var = PolySeries.from_sympy(z1 * z2, [z1, z2], t_power=1, order=2)
    with pytest.raises(ValueError, match="arities"):
        _ = p2 + p_2var
    with pytest.raises(ValueError, match="arities"):
        _ = p2 * p_2var

    assert p2.pe(order=5).order == 5
    assert p2.pef(order=5).order == 5

    s_unit = PolySeries.from_scalar(1, num_vars=1, order=2) + p2
    with pytest.raises(ValueError, match="order"):
        s_unit.pl(order=5)
    with pytest.raises(ValueError, match="order"):
        s_unit.plf(order=5)

    with pytest.raises(ValueError, match="out of range"):
        p2.integrate_vars([5])
    with pytest.raises(ValueError, match="out of range"):
        p2.integrate_vars([-1])

    with pytest.raises(ValueError, match="t_power"):
        PolySeries.from_sympy(z1, [z1], t_power=-1, order=2)
    with pytest.raises(ValueError, match="order"):
        PolySeries.from_sympy(z1, [z1], t_power=1, order=-1)
    with pytest.raises(ValueError, match="not in fugacities"):
        PolySeries.from_sympy(w, [z1], t_power=1, order=2)
    with pytest.raises(ValueError, match="integer"):
        PolySeries.from_sympy(sp.sqrt(z1), [z1], t_power=1, order=2)

    ps_im = PolySeries(
        [{(0,): 1 + 2j}, {(1,): -3j}], order=1, fugacities=[z1]
    )
    sr_im = ps_im.to_sympy(grading_var="t")
    t_sym = sr_im.grading_var
    assert sp.expand(sr_im.expr - (1 + 2 * sp.I - 3 * sp.I * z1 * t_sym)) == 0


def test_polyseries_memory_and_term_cap_checks() -> None:
    """Verify PolySeries check_memory enforces min_free_gb and max_terms."""
    ps_floor = PolySeries.zero(order=2, min_free_gb=1e9)
    with pytest.raises(MemoryError, match="min_free_gb") as exc_floor:
        ps_floor.check_memory()
    assert "--mem_limit" not in str(exc_floor.value)

    ps_terms = PolySeries([{(): 1, (1,): 1}], order=0, max_terms=1)
    with pytest.raises(MemoryError, match="max_terms") as exc_info:
        ps_terms.check_memory()
    assert len(exc_info.value.args) == 1
    assert "--mem_limit" not in str(exc_info.value)


def test_integrate_continuous_abelian_and_non_abelian_groups() -> None:
    """Verify SeriesResult.integrate across continuous and discrete groups."""
    t = sp.Symbol("t", positive=True)
    z = sp.Symbol("z_1", positive=True)
    x = sp.Symbol("x_1", positive=True)

    free_u1 = mq.pe((z + 1 / z) * t, order=4)
    u1_inv = free_u1.integrate("U1", "z_1")
    assert u1_inv.to_list(order=4) == [1, 0, 1, 0, 1]

    # 3d N=4 SU(2) SQCD with N_f = 2 fundamental hypers (arXiv:0807.3720)
    nf2_pe = mq.pe(4 * (x + 1 / x) * t ** sp.Rational(1, 2), order=2)
    su2_vec = nf2_pe.integrate("SU2", [x], vector_factor=True)
    assert isinstance(su2_vec, mq.SeriesResult)
    assert su2_vec == 1 + 6 * t + 10 * t**2

    nf2_pe_dc = mq.SeriesResult(
        mq.pe(4 * (x + 1 / x) * t, order=4).expr,
        order=4,
        double_charge=True,
    )
    su2_vec_dc = nf2_pe_dc.integrate("SU2", [x], vector_factor=True)
    assert su2_vec_dc == mq.SeriesResult(
        1 + 6 * t**2 + 10 * t**4, order=4, double_charge=True
    )
    assert su2_vec_dc[2] == su2_vec[1] == 6

    z2_orb = free_u1.integrate("Z2", "z_1")
    assert z2_orb.to_list(order=4) == [1, 0, 3, 0, 5]

    z2_sym = sp.Symbol("z_2", positive=True)
    prod_series = mq.SeriesResult(
        1 + z * t + z2_sym * t + (z**2) * (z2_sym**2) * t**2, order=2
    )
    z2xz2_inv = prod_series.integrate("Z2 x Z2", ["z_1", "z_2"])
    assert z2xz2_inv.to_list(order=2) == [1, 0, 1]

    c2_su2 = mq.pe((x + 1 / x) * t, order=8)
    hs_bd2 = c2_su2.integrate("BD2", "x_1", representation="fundamental")
    assert hs_bd2.to_list(order=8) == [1, 0, 0, 0, 2, 0, 1, 0, 3]

    hs_2t = c2_su2.integrate("2T", "x_1", representation="fundamental")
    assert hs_2t.to_list(order=8) == [1, 0, 0, 0, 0, 0, 1, 0, 1]

    adj_su2 = mq.SeriesResult(1 + (z + 1 + 1 / z) * t, order=1)
    inv_torus = adj_su2.integrate("BD2", "z_1", representation="torus")
    assert inv_torus.to_list(order=1) == [1, 0]

    poly_fund = mq.SeriesResult(
        1 + (x + sp.Symbol("x_2", positive=True)) * t, order=1
    )
    inv_fund = poly_fund.integrate(
        "BD2", ["x_1", "x_2"], representation="fundamental"
    )
    assert inv_fund.to_list(order=1) == [1, 0]


def test_integrate_series_expands_rational_functions() -> None:
    """Verify integrate_series Taylor-expands rational expressions in t."""
    t, z, w = sp.symbols("t z w", positive=True)

    rat_u1 = mq.SeriesResult(1 / ((1 - t * z) * (1 - t / z)), order=4)
    inv_u1 = rat_u1.integrate("U1", fugacities=[z])
    assert inv_u1.expr == 1 + t**2 + t**4

    rat_z2 = mq.SeriesResult(1 / (1 - w * t), order=4)
    inv_z2 = rat_z2.integrate("Z2", fugacities=[w])
    assert inv_z2.expr == 1 + t**2 + t**4

    x, y = sp.symbols("x y", positive=True)
    rat_c2 = mq.SeriesResult(1 / ((1 - x * t) * (1 - y * t)), order=4)
    inv_bd2 = rat_c2.integrate("BD2", fugacities=[x, y])
    assert inv_bd2.expr == 1 + 2 * t**4


def test_discrete_bd1_su1_abelian_su2_and_irrep_character_projections() -> None:
    """Verify BD1 classes, SU(1)/U(0), Z_n in SU(2), and abelian irrep_chi."""
    t, x, y, w = sp.symbols("t x y w", positive=True)

    free_c2 = mq.pe((x + y) * t ** sp.Rational(1, 2), order=4)
    hs_bd1 = free_c2.integrate("BD1", fugacities=[x, y])
    assert hs_bd1.expr == 1 + t + 3 * t**2 + 3 * t**3 + 5 * t**4

    hs_bd1_chi = free_c2.integrate(
        "BD1", fugacities=[x, y], irrep_chi=[1, -1, 1j, -1j]
    )
    assert hs_bd1_chi[sp.Rational(1, 2)] == 1

    hs_z4_su2 = free_c2.integrate(
        "Z4", fugacities=[x, y], representation="fundamental"
    )
    assert hs_z4_su2.expr == hs_bd1.expr

    s_ab = mq.SeriesResult(1 + w * t + w**2 * t**2, order=2)
    proj_ab = s_ab.integrate("Z2", fugacities=[w], irrep_chi=[1, -1])
    assert proj_ab.expr == t
    with pytest.raises(ValueError, match="irrep_chi"):
        s_ab.integrate("Z2", fugacities=[w], irrep_chi=[1, -1, 1])

    s_triv = mq.SeriesResult(1 + 3 * t, order=1)
    assert s_triv.integrate("SU(1)", fugacities=[]).expr == 1 + 3 * t
    with pytest.raises(ValueError, match=">= 1"):
        s_triv.integrate("SU(0)", fugacities=[])
    with pytest.raises(ValueError, match=">= 1"):
        s_triv.integrate("U(0)", fugacities=[])


def test_fast_continuous_f4_and_e6_haar_integration() -> None:
    """Verify F4 and E6 Haar + vector_factor integration completes quickly."""
    t0 = time.perf_counter()
    res_f4 = mq.integrate_series(1, "F4")
    res_e6 = mq.integrate_series(
        mq.SeriesResult(1, order=2), "E6", vector_factor=True
    )
    elapsed = time.perf_counter() - t0
    assert res_f4.expr == 1
    # H*(e_6) = (Lambda* e_6^*)^{E_6} vanishes at degrees 1 and 2
    assert res_e6.to_list(order=2) == [1, 0, 0]
    assert elapsed < 20.0


def test_integration_representation_validation_and_large_denominators() -> None:
    """Verify representation mode validation and large rational denominators."""
    c2 = mq.pe("(z_1 + z_2) * t", order=2)
    with pytest.raises(ValueError, match="representation"):
        c2.integrate("BD2", fugacities="z_1, z_2", representation="bogus")

    t, z = mq.symbols("t z")
    denom = 20003
    inv_s = mq.SeriesResult(
        1 + sp.Rational(1, denom) * (z + 1 + 1 / z) * t, order=1
    )
    proj = inv_s.integrate("U(1)", fugacities=[z])
    assert proj[0] == 1
    assert proj[1] == sp.Rational(1, 20003)


def test_haar_measure_manual_molien_weyl_and_permutation_projections() -> None:
    """Verify haar_measure, get_dynkin, manual Molien-Weyl, and S3/Alt3."""
    t = mq.var("t")

    h_su3, z_su3 = mq.haar_measure("SU(3)", fugacity_prefix="z")
    assert isinstance(h_su3, mq.SeriesResult)
    assert len(z_su3) == 2
    z1_s, z2_s = z_su3
    expected_haar = (
        (1 - z1_s**2 / z2_s) * (1 - z2_s**2 / z1_s) * (1 - z1_s * z2_s)
    )
    assert sp.expand(h_su3.expr - expected_haar) == 0

    assert mq.get_dynkin("D", 3, "fundamental") == [1, 0, 0]
    assert mq.get_dynkin("U(3)", "fundamental") == [1, 0]
    assert mq.get_dynkin("U(1)", "fundamental") == []

    chi_hyp = mq.higgs_bifundamental_character("U(1)", "U(2)", "x0", "y1_1, x1")
    pe_hyp = mq.pe(chi_hyp * t, order=4)
    hs_manual = pe_hyp.integrate(
        "U(1)", fugacities=["x0"], vector_factor=True, vector_power=2
    ).truncate(4)
    hs_kernel = mq.Quiver("1 - [2]").higgs_hs(
        order=2, refined=True, double_charge=True
    )
    t_sym = sp.Symbol("t", positive=True)
    expected_sqed2_dc = 1 + 3 * t_sym**2 + 5 * t_sym**4
    assert hs_manual.unrefine() == hs_kernel.unrefine()
    assert hs_manual.unrefine().expr == expected_sqed2_dc
    t_ker = hs_kernel.grading_var
    assert hs_kernel.unrefine().expr == 1 + 3 * t_ker**2 + 5 * t_ker**4

    x1_s, x2_s, x3_s = mq.symbols("x1 x2 x3")
    free_c3 = mq.pe((x1_s + x2_s + x3_s) * t, order=4)
    inv_s3 = free_c3.integrate("S3", [x1_s, x2_s, x3_s])
    sign_s3 = free_c3.integrate("S3", [x1_s, x2_s, x3_s], irrep_chi=[1, -1, 1])
    inv_alt3 = free_c3.integrate("Alt3", [x1_s, x2_s, x3_s])
    assert inv_s3.to_list(order=4) == [1, 1, 2, 3, 4]
    assert sign_s3.to_list(order=4) == [0, 0, 0, 1, 1]
    assert inv_alt3 == inv_s3 + sign_s3

    # 3d N=4 SU(2) SQCD with N_f = 4 -> O_min(D_4) (arXiv:0807.3720, 1408.6835)
    chi_su2_su4 = mq.higgs_bifundamental_character("SU(2)", "SU(4)", "z", 1)
    chi_adj_su2 = mq.adjoint_character("SU(2)", "z")
    chi_pe = chi_su2_su4.pe(order=4)
    hs_su2_sqcd = chi_pe.integrate(
        "SU(2)", fugacities="z_1", vector_factor=True, vector_power=2
    )
    chi_pe_dc = mq.SeriesResult(chi_pe.expr, order=4, double_charge=True)
    adj_pe_dc = mq.SeriesResult(
        (-chi_adj_su2).pe(order=4, degree=2).expr,
        order=4,
        double_charge=True,
    )
    hs_su2_explicit = (
        (chi_pe_dc * adj_pe_dc)
        .expand(order=4)
        .integrate("SU(2)", fugacities="z_1")
    )
    assert (
        hs_su2_sqcd
        == hs_su2_explicit
        == mq.Quiver("SU(2)-[4]").higgs_hs(order=2, double_charge=True)
    )
    assert hs_su2_sqcd.expr == 1 + 28 * t**2 + 300 * t**4
    chi_32 = mq.higgs_bifundamental_character("SU(3)", "SU(2)")
    assert chi_32.unrefine().expr == 12
    assert chi_adj_su2.at_degree(2).coeff(t, 2) == chi_adj_su2.expr

    assert mq.Quiver("SO(5)")[0] == mq.QuiverNode("SO(5)")
    hs_cb_str_fugs = mq.Quiver("1 - 2 - [3]").coulomb_hs(
        order=1, refined=True, fugacities="u1, u2"
    )
    assert {f.name for f in hs_cb_str_fugs.fugacities} == {"u1", "u2"}


def test_characters_hwg_decomposition_and_export_utilities() -> None:
    """Verify string fugacities in characters, decompose, HWG, and exports."""
    ch_fund = mq.irrep_character("A1", [1], "x")
    ch_adj = mq.adjoint_character("A1", "x")
    ch_made = mq.make_character("A1", {1: [2]}, "x")
    assert isinstance(ch_fund, mq.SeriesResult)
    assert isinstance(ch_adj, mq.SeriesResult)
    assert ch_adj == ch_made
    assert mq.monomial_coefficient(ch_adj, {"x_1": 2}) == 1
    assert mq.character_decomposition(ch_adj, "A1") == mq.RepSum({(2,): 1})

    q_su2 = mq.Quiver.from_string("1 - [2]")
    hs_su2 = q_su2.coulomb_hs(order=3, refined=True)

    hs_a1 = hs_su2.rewrite_in_fugacities("A1")
    assert isinstance(hs_a1, mq.SeriesResult)
    y1_a1 = hs_a1.fugacities[0]
    assert sp.expand(hs_a1[1] - (y1_a1**2 + 1 + y1_a1 ** (-2))) == 0

    hs_dec = hs_su2.decompose("A1")
    assert isinstance(hs_dec, mq.SeriesResult)
    decs = hs_dec.decompositions
    assert decs is not None
    assert decs[0] == mq.RepSum({(0,): 1})
    assert decs[1] == mq.RepSum({(2,): 1})
    assert decs[2] == mq.RepSum({(4,): 1})

    hwg = hs_su2.to_hwg("A1", hw_fugacities=["m_1"])
    assert isinstance(hwg, mq.SeriesResult)
    m1 = sp.Symbol("m_1", positive=True)
    assert sp.expand(hwg[1] - m1**2) == 0
    assert sp.expand(hwg[2] - m1**4) == 0

    hs_from_hwg = mq.hwg_to_hs(
        hwg, "A1", hw_fugacities=["m_1"], fugacities=["x_1"]
    )
    assert isinstance(hs_from_hwg, mq.SeriesResult)
    assert hs_from_hwg.unrefine() == hs_su2.unrefine()

    q_su3 = mq.Quiver.from_string("1 - 2 - [3]")
    hs_su3 = q_su3.coulomb_hs(order=1, refined=True)
    id_res = hs_su3.identify_algebra()
    assert id_res["config"] == "A2"
    rewritten_su3 = hs_su3.rewrite_in_fugacities(id_res)
    assert isinstance(rewritten_su3, mq.SeriesResult)
    assert (
        sp.expand(
            rewritten_su3[1]
            - mq.adjoint_character("A2", rewritten_su3.fugacities).expr
        )
        == 0
    )

    collected = hs_su2.collect()
    assert isinstance(collected, mq.SeriesResult)
    assert collected == hs_su2
    assert r"z_{0}" in collected.to_latex()
    assert "z[0]" in collected.to_mathematica()

    w = sp.Symbol("w", positive=True)
    t = sp.Symbol("t", positive=True)
    omega_series = mq.SeriesResult(1 + (w**3) * t + (w**2) * t**2, order=2)
    z2_rep = mq.omega_z2_replace(omega_series, omega_var="w")
    assert isinstance(z2_rep, mq.SeriesResult)
    assert z2_rep[1] == w
    assert z2_rep[2] == 1

    geom = mq.SeriesResult(sum(t**k for k in range(8)), order=7)
    resummed = geom.resum()
    assert isinstance(resummed, mq.SeriesResult)
    assert sp.simplify(resummed.expr - 1 / (1 - t)) == 0


def test_direct_highest_weight_generating_function_api() -> None:
    """Verify mq.highest_weight_generating_function directly across inputs."""
    t = sp.Symbol("t", positive=True)
    m1 = sp.Symbol("m_1", positive=True)

    # 1. Undecomposed SeriesResult with explicit algebra and hw_fugacities
    hs_su2 = mq.t_su(2).coulomb_hs(order=3, refined=True)
    hwg_direct = mq.highest_weight_generating_function(
        hs_su2, hw_fugacities=["m_1"], algebra="A1"
    )
    assert isinstance(hwg_direct, mq.SeriesResult)
    assert hwg_direct.algebra == "A1"
    assert hwg_direct.order == 3
    assert hwg_direct == hs_su2.to_hwg("A1", hw_fugacities=["m_1"])
    expected_hwg = 1 + m1**2 * t + m1**4 * t**2 + m1**6 * t**3
    assert sp.expand(hwg_direct.expr - expected_hwg) == 0

    # 2. Already-decomposed SeriesResult (algebra inferred) + order/max_t caps
    hs_su3_dec = mq.t_su(3).coulomb_hs(order=2, refined=True).decompose("A2")
    hwg_su3 = mq.highest_weight_generating_function(hs_su3_dec)
    assert hwg_su3.algebra == "A2"
    assert hwg_su3.order == 2
    assert [s.name for s in hwg_su3.fugacities] == ["m1_1", "m1_2"]
    m1_1, m1_2 = hwg_su3.fugacities
    assert sp.expand(hwg_su3[1] - m1_1 * m1_2) == 0
    assert sp.expand(hwg_su3[2] - (m1_1**2 * m1_2**2 + m1_1 * m1_2)) == 0

    hwg_su3_trunc = mq.highest_weight_generating_function(hs_su3_dec, max_t=1)
    assert hwg_su3_trunc.order == 1
    assert hwg_su3_trunc[2] == 0

    # 3. Raw SymPy expression input with explicit algebra and fugacities
    y = sp.Symbol("y_1", positive=True)
    raw_expr = 1 + (y**2 + 1 + y ** (-2)) * t
    hwg_from_expr = mq.highest_weight_generating_function(
        raw_expr,
        hw_fugacities=["m_1"],
        grading_var=t,
        algebra="A1",
        fugacities=[y],
    )
    assert sp.expand(hwg_from_expr.expr - (1 + m1**2 * t)) == 0

    # 4. Order-by-order list, degree-keyed dict, and static single-order dict
    hwg_from_list = mq.highest_weight_generating_function(
        [1, {(2,): 1}, {(4,): 1}], hw_fugacities=["m_1"], algebra="A1"
    )
    hwg_from_dict = mq.highest_weight_generating_function(
        {0: 1, 1: {(2,): 1}, 2: {(4,): 1}},
        hw_fugacities=["m_1"],
        algebra="A1",
    )
    assert hwg_from_list == hwg_from_dict
    assert sp.expand(hwg_from_list.expr - (1 + m1**2 * t + m1**4 * t**2)) == 0

    hwg_static = mq.highest_weight_generating_function(
        {(3,): 2}, hw_fugacities=["m_1"], algebra="A1"
    )
    assert sp.expand(hwg_static.expr - 2 * m1**3) == 0

    # 5. Direct-sum algebra A1 + U1 default symbols (m1_1, q1) and hwg_to_hs
    hwg_prod = mq.highest_weight_generating_function(
        {0: 1, 1: {(1, 2): 1, (1, -2): 1}}, algebra="A1 + U1"
    )
    assert [s.name for s in hwg_prod.fugacities] == ["m1_1", "q1"]
    hs_prod_rec = mq.hwg_to_hs(hwg_prod)
    assert hs_prod_rec.unrefine() == 1 + 4 * t

    # 6. Error validation on missing algebra or mismatched hw_fugacities rank
    with pytest.raises(ValueError, match="algebra"):
        mq.highest_weight_generating_function(hs_su2)
    with pytest.raises(ValueError, match="algebra"):
        mq.highest_weight_generating_function(raw_expr)
    with pytest.raises(ValueError, match="highest weight variables"):
        mq.highest_weight_generating_function(
            [{(1, 0): 1}], hw_fugacities=["m_1"], algebra="A2"
        )


def test_slansky_propagation_across_decompose_hwg_and_unrefine() -> None:
    """Verify slansky=True propagates through rewrite, decompose, HWG, & G2."""
    t = sp.Symbol("t", positive=True)
    y1, y2 = sp.symbols("y1 y2", positive=True)

    chi_7_sl = mq.irrep_character("G2", [0, 1], [y1, y2], slansky=True)
    chi_14_sl = mq.adjoint_character("G2", [y1, y2], slansky=True)
    hs_sl = mq.SeriesResult(
        1 + chi_14_sl.expr * t + chi_7_sl.expr * t**2,
        order=2,
    )

    dec_sl = hs_sl.decompose("G2", fugacities=[y1, y2], slansky=True)
    assert dec_sl.slansky is True
    assert dec_sl.unrefine() == 1 + 14 * t + 7 * t**2

    hwg_sl = dec_sl.to_hwg()
    assert hwg_sl.slansky is True
    assert mq.highest_weight_generating_function(dec_sl) == hwg_sl
    rec_sl = hwg_sl.to_hs(fugacities=[y1, y2])
    assert rec_sl.slansky is True
    assert rec_sl.unrefine() == 1 + 14 * t + 7 * t**2


def test_decompose_series_characters_half_integer_dense_grid() -> None:
    """Verify decompose_series_characters pads half-integer series densely."""
    t, y1 = sp.symbols("t y1", positive=True)
    hs = mq.SeriesResult(
        1
        + (y1 + 1 / y1) * t ** sp.Rational(1, 2)
        + (y1**2 + 1 + 1 / y1**2) * t,
        order=1.5,
    )
    dec_list = mq.decompose_series_characters(hs, [y1], "A1", order=1.5)
    assert len(dec_list) == 4
    assert dec_list[0] == 1
    assert dict(dec_list[1]) == {(1,): 1}
    assert dict(dec_list[2]) == {(2,): 1}
    assert dec_list[3] == 0


def test_hwg_direct_sum_ranks_nested_weights_and_truncation() -> None:
    """Verify HWG construction across direct sums, RootSpace, and limits."""
    t = sp.Symbol("t", positive=True)

    # Nested and scalar weight tuples + algebra=None rank inference
    hwg_nested = mq.highest_weight_generating_function(
        {0: 1, 1: {((1, 0), (2, (3,))): 1}}, algebra="A2 + U1 + U1"
    )
    m1_n, _m2_n, q1_n, q2_n = hwg_nested.fugacities
    assert sp.expand(hwg_nested[1] - m1_n * q1_n**2 * q2_n**3) == 0

    hwg_infer = mq.highest_weight_generating_function(
        [1, 2, {((2, 1),): 1}], algebra=None
    )
    assert hwg_infer.order == 2
    assert [s.name for s in hwg_infer.fugacities] == ["m1_1", "m1_2"]
    assert hwg_infer[0] == 1
    assert hwg_infer[1] == 2
    m1_1, m1_2 = hwg_infer.fugacities
    assert sp.expand(hwg_infer[2] - m1_1**2 * m1_2) == 0

    # Scalar weight key, zero entries, list order cap, float & Rational order
    hwg_list_cap = mq.highest_weight_generating_function(
        [1, 0, {2: 1, 4: 0}, {6: 1}],
        hw_fugacities="mu",
        algebra="A1",
        order=2.0,
    )
    assert hwg_list_cap.order == 2
    assert isinstance(hwg_list_cap.order, int)
    assert [s.name for s in hwg_list_cap.fugacities] == ["mu1"]
    mu1 = hwg_list_cap.fugacities[0]
    assert hwg_list_cap[1] == 0
    assert sp.expand(hwg_list_cap[2] - mu1**2) == 0
    assert hwg_list_cap[3] == 0

    hwg_rat_ord = mq.highest_weight_generating_function(
        {0: 1, sp.Rational(1, 2): {(1,): 1}, sp.Rational(3, 2): {(3,): 1}},
        algebra="A1",
        order=sp.Rational(3, 2),
    )
    assert hwg_rat_ord.order == sp.Rational(3, 2)
    assert hwg_rat_ord[sp.Rational(3, 2)] != 0

    # Boundary inclusive truncation (k <= lim_sym) on SeriesResult and dict
    hs_su3_dec = mq.t_su(3).coulomb_hs(order=2, refined=True).decompose("A2")
    hwg_sr_lim = mq.highest_weight_generating_function(hs_su3_dec, max_t=1)
    assert hwg_sr_lim.order == 1
    assert hwg_sr_lim[1] != 0
    assert hwg_sr_lim[2] == 0

    hwg_dict_lim = mq.highest_weight_generating_function(
        {0: 1, 1: {(2,): 1}, 2: {(4,): 1}},
        hw_fugacities=["m_1"],
        algebra="A1",
        max_order=1,
    )
    assert hwg_dict_lim.order == 1
    assert hwg_dict_lim[1] == sp.Symbol("m_1", positive=True) ** 2
    assert hwg_dict_lim[2] == 0

    # Multi-factor direct sums: A2 + U1 + U1 and A2 + A1 + A0
    assert (
        len(
            mq.highest_weight_generating_function(
                1, algebra=["A2", "U1", "A0", mq.RootSpace("A2")]
            ).fugacities
        )
        == 5
    )
    hwg_u1_pref = mq.highest_weight_generating_function(
        {0: 1, 1: {(1, 0, 2): 1}}, hw_fugacities="mu", algebra="A2 + U1"
    )
    assert [s.name for s in hwg_u1_pref.fugacities] == ["mu1", "mu2", "mu3"]
    hwg_a0_pref = mq.highest_weight_generating_function(
        {0: 1, 1: {(): 2}}, hw_fugacities="mu", algebra="A0"
    )
    assert hwg_a0_pref.fugacities == ()
    assert hwg_a0_pref == 1 + 2 * t
    hwg_a0_list = mq.highest_weight_generating_function(
        [1, 2], hw_fugacities="mu", algebra="A0"
    )
    assert hwg_a0_list.fugacities == ()
    assert hwg_a0_list == 1 + 2 * t

    hwg_u1s = mq.highest_weight_generating_function(
        {0: 1, 1: {(1, 0, 2, -1): 1}}, algebra="A2 + U1 + U1"
    )
    assert [s.name for s in hwg_u1s.fugacities] == ["m1_1", "m1_2", "q1", "q2"]

    hwg_semi = mq.highest_weight_generating_function(
        {0: 1, 1: {(1, 0, 2): 1}}, algebra="A2 + A1 + A0"
    )
    assert [s.name for s in hwg_semi.fugacities] == ["m1_1", "m1_2", "m2_1"]
    rec_semi = mq.hwg_to_hs(hwg_semi)
    assert rec_semi.unrefine() == 1 + 9 * t

    # Sequence of algebra specs and RootSpace objects + AlgebraMatch dict
    rs_a2 = mq.RootSpace("A2")
    rs_a1 = mq.RootSpace("A1")
    hwg_seq = mq.highest_weight_generating_function(
        {0: 1, 1: {(1, 2): 1}}, algebra=["A1", "U1"]
    )
    assert [s.name for s in hwg_seq.fugacities] == ["m1_1", "q1"]

    hwg_rs = mq.highest_weight_generating_function(
        {0: 1, 1: {(1, 1): 1}}, algebra=rs_a2
    )
    assert [s.name for s in hwg_rs.fugacities] == ["m1_1", "m1_2"]
    assert mq.hwg_to_hs(hwg_rs, algebra=rs_a2).unrefine() == 1 + 8 * t

    hwg_rs_list = mq.highest_weight_generating_function(
        {0: 1, 1: {(1, 1, 0): 1}}, algebra=[rs_a1, rs_a2, "A0"]
    )
    assert [s.name for s in hwg_rs_list.fugacities] == [
        "m1_1",
        "m2_1",
        "m2_2",
    ]
    assert (
        mq.hwg_to_hs(hwg_rs_list, algebra=[rs_a1, rs_a2, "A0"]).unrefine()
        == 1 + 6 * t
    )

    hs_a2 = mq.t_su(3).coulomb_hs(order=1, refined=True)
    id_a2 = hs_a2.identify_algebra()
    hwg_id = mq.highest_weight_generating_function(hs_a2, algebra=id_a2)
    assert hwg_id.algebra == "A2"
    assert mq.hwg_to_hs(hwg_id, algebra=id_a2).unrefine() == 1 + 8 * t

    hs_a1 = mq.t_su(2).coulomb_hs(order=1, refined=True)
    man_only = {"manifest_algebra": "A1"}
    hwg_man_only = mq.highest_weight_generating_function(
        hs_a1, algebra=man_only
    )
    assert hwg_man_only.algebra == "A1"
    assert mq.hwg_to_hs("1 + m1_1**2 * t", algebra=man_only).unrefine() == (
        1 + 3 * t
    )


def test_hwg_to_hs_rational_strings_lists_and_fugacity_overrides() -> None:
    """Verify hwg_to_hs across rational, string, list, and symbol modes."""
    t = sp.Symbol("t", positive=True)
    m1_pos = sp.Symbol("m1_1", positive=True)

    # Error guard when algebra is missing on string or SeriesResult
    with pytest.raises(ValueError, match="algebra"):
        mq.hwg_to_hs("1 + m1_1**2 * t")
    with pytest.raises(ValueError, match="algebra"):
        mq.hwg_to_hs(mq.SeriesResult(1 + t))

    # Scalar input without free_symbols + static HWG
    assert [
        s.name
        for s in mq.highest_weight_generating_function(
            1, algebra="A1"
        ).fugacities
    ] == ["m1_1"]
    hs_scalar = mq.hwg_to_hs(sp.Integer(1), algebra="A1")
    assert hs_scalar.expr == 1
    assert [s.name for s in hs_scalar.fugacities] == ["z1"]

    hs_static = mq.hwg_to_hs(m1_pos**2, algebra="A1")
    assert hs_static.unrefine().expr == 3

    # Raw SymPy expression with positive Symbol matched by name
    hs_from_sym = mq.hwg_to_hs(1 + m1_pos**2 * t, algebra="A1")
    assert [s.name for s in hs_from_sym.fugacities] == ["z1"]
    assert hs_from_sym.unrefine() == 1 + 3 * t

    hs_custom_z = mq.hwg_to_hs(
        1 + m1_pos**2 * t, algebra="A1", fugacities=["x_1"]
    )
    assert [s.name for s in hs_custom_z.fugacities] == ["x_1"]
    assert hs_custom_z.unrefine() == 1 + 3 * t

    # String inputs: default m1_1, legacy m_1, explicit hw_fugacities, rational
    hs_str_def = mq.hwg_to_hs("1 + m1_1**2 * t", algebra="A1")
    assert hs_str_def.unrefine() == 1 + 3 * t

    hs_str_leg = mq.hwg_to_hs("1 + m_1**2 * t", algebra="A1")
    assert hs_str_leg.unrefine() == 1 + 3 * t
    assert mq.hwg_to_hs("1 + m1**2 * t", algebra="A1").unrefine() == 1 + 3 * t
    hs_both_m = mq.hwg_to_hs("1 + m1_1**2 * m1 * t", algebra="A1")
    assert hs_both_m.subs(z1=1)[1] == 3 * sp.Symbol("m1")

    hs_str_mu = mq.hwg_to_hs(
        "1 + mu_1**2 * t", algebra="A1", hw_fugacities=["mu_1"]
    )
    assert hs_str_mu.unrefine() == 1 + 3 * t

    hs_rat_str = mq.hwg_to_hs("1 / (1 - m1_1**2 * t)", algebra="A1")
    assert hs_rat_str.order == 10
    assert hs_rat_str.unrefine()[2] == 5

    hs_rat_sr = mq.hwg_to_hs(
        mq.SeriesResult(1 / (1 - m1_pos**2 * t), order=2, algebra="A1")
    )
    assert hs_rat_sr.order == 2
    assert hs_rat_sr.unrefine().to_list() == [1, 3, 5]

    # SeriesResult fugacity matching vs extra parameter symbol vs override
    mu, nu, c_param = sp.symbols("mu nu c_param", positive=True)
    sr_custom_fug = mq.SeriesResult(
        1 + mu**2 * t, fugacities=[mu], order=1, algebra="A1"
    )
    assert mq.hwg_to_hs(sr_custom_fug).unrefine() == 1 + 3 * t

    sr_extra_param = mq.SeriesResult(
        1 + c_param * m1_pos**2 * t,
        fugacities=[c_param, m1_pos],
        order=1,
        algebra="A1",
    )
    hs_extra = mq.hwg_to_hs(sr_extra_param)
    assert sp.expand(hs_extra.subs(z1=1).expr - (1 + 3 * c_param * t)) == 0

    sr_two_fugs = mq.SeriesResult(
        1 + mu**2 * nu * t, fugacities=[mu, nu], order=1, algebra="A1 + U1"
    )
    hs_swapped = mq.hwg_to_hs(sr_two_fugs, hw_fugacities=[nu, mu])
    assert hs_swapped.unrefine() == 1 + 2 * t

    # List inputs (with zero entry, slicing, as_list=True and False)
    hs_from_list_true = mq.hwg_to_hs(
        [1, sp.Integer(0), m1_pos**2, m1_pos**4],
        algebra="A1",
        max_order=2,
        as_list=True,
    )
    assert len(hs_from_list_true) == 3
    assert hs_from_list_true[1] == 0
    assert hs_from_list_true[2].subs(sp.Symbol("z1", positive=True), 1) == 3
    assert (
        len(
            mq.hwg_to_hs(
                [1, m1_pos**2, m1_pos**4], algebra="A1", order=1, as_list=True
            )
        )
        == 2
    )
    assert (
        len(
            mq.hwg_to_hs(
                [1, m1_pos**2, m1_pos**4], algebra="A1", max_t=1, as_list=True
            )
        )
        == 2
    )

    hs_from_list_sr = mq.hwg_to_hs(
        [1, sp.Integer(0), m1_pos**2], algebra="A1", as_list=False
    )
    assert isinstance(hs_from_list_sr, mq.SeriesResult)
    assert hs_from_list_sr.order == 2
    assert hs_from_list_sr.unrefine().to_list() == [1, 0, 3]

    # Integer and half-integer as_list padding with explicit order / max_t
    int_as_list = mq.hwg_to_hs(
        mq.SeriesResult(1 + m1_pos**2 * t**2, order=2, algebra="A1"),
        as_list=True,
    )
    assert len(int_as_list) == 3
    assert int_as_list[1] == 0

    half_hwg = mq.SeriesResult(
        1 + m1_pos * t ** sp.Rational(1, 2), order=0.5, algebra="A1"
    )
    assert len(mq.hwg_to_hs(half_hwg, as_list=True, order=1.5)) == 4
    assert len(mq.hwg_to_hs(half_hwg, as_list=True, max_t=1.5)) == 4

    # Trivial A0 algebra with string hw_fugacities + Puiseux t^(1/3) HWG
    # (arXiv:1408.6835)
    hs_a0 = mq.hwg_to_hs(
        1 + t, algebra="A0", hw_fugacities="mu", fugacities="z"
    )
    assert hs_a0.fugacities == ()
    assert hs_a0 == 1 + t

    z1 = sp.Symbol("z1", positive=True)
    third_hwg = 1 + m1_pos**2 * t + (t ** sp.Rational(1, 3))
    hs_third = mq.hwg_to_hs(third_hwg, algebra="A1", order=1)
    assert hs_third == 1 + t ** sp.Rational(1, 3) + (
        z1**2 + 1 + z1 ** (-2)
    ) * t
    assert hs_third.unrefine() == 1 + t ** sp.Rational(1, 3) + 3 * t
    assert mq.hwg_to_hs(
        third_hwg, algebra="A1", order=1, as_list=True
    ) == [1, 1, 0, sp.expand(z1**2 + 1 + z1 ** (-2))]
    assert hs_third.to_hwg("A1").to_hs() == hs_third


def test_validate_hs_order_and_quiver_hs_kwargs_decorator() -> None:
    """Verify public order validation and quiver hs_kwargs forwarding."""
    t = sp.Symbol("t", positive=True)
    q = mq.Quiver("1-[2]")
    assert q.coulomb_hs(order=None).order == 10
    assert q.coulomb_hs(order=0) == 1
    assert q.coulomb_hs(order=4).order == 4
    r_int = q.coulomb_hs(order=3.0).order
    assert r_int == 3 and isinstance(r_int, int)
    assert q.coulomb_hs(order=2.5).order == 2.5
    assert q.coulomb_hs(order=sp.Integer(5)).order == 5
    assert q.coulomb_hs(order=sp.Rational(5, 2)).order == 2.5

    class _BadFloat:
        def __float__(self) -> float:
            raise ValueError("cannot convert")

    bad_types: tuple[typing.Any, ...] = (
        True,
        False,
        "3",
        1 + 2j,
        sp.I,
        sp.oo,
        _BadFloat(),
    )
    for bad_type in bad_types:
        with pytest.raises(TypeError, match="order"):
            q.coulomb_hs(order=bad_type)

    bad_vals: tuple[typing.Any, ...] = (
        -1,
        -0.5,
        float("nan"),
        float("inf"),
        -float("inf"),
    )
    for bad_val in bad_vals:
        with pytest.raises(ValueError, match="order"):
            q.coulomb_hs(order=bad_val)

    q_kw = mq.Quiver(
        "1 - [2] - 1",
        hs_kwargs={"order": 2.0, "wreathed": True, "group": "Z2"},
    )
    hs_kw_wr = q_kw.coulomb_hs(decoupling_node=False)
    assert hs_kw_wr.order == 2 and isinstance(hs_kw_wr.order, int)
    assert hs_kw_wr == 1 + 3 * t + 11 * t**2

    hs_kw_unwr = q_kw.coulomb_hs(
        order=1, wreathed=False, decoupling_node=False
    )
    assert hs_kw_unwr.order == 1
    assert hs_kw_unwr == 1 + 6 * t


def test_free_hyper_stripping_restoration_and_rewrite_in_fugacities() -> None:
    """Verify free-hyper stripping/restoration and rewrite_in_fugacities."""
    t, z0, x, u0, w = sp.symbols("t z_0 x u_0 w", positive=True)

    # Non-admissible t^(1/2) terms are not stripped as free hypermultiplets
    for non_free_half in (sp.Integer(0), z0, z0 - 1 / z0):
        sr_nf = mq.SeriesResult(
            1 + non_free_half * t ** sp.Rational(1, 2) + (z0 + 1 + 1 / z0) * t,
            order=1,
        )
        m_nf = sr_nf.identify_algebra()
        assert not m_nf.get("has_free_hypers", False)
        assert m_nf["config"] == "A1"

    # Z2-graded free hypermultiplet stripping via public identify_algebra
    z2_free = (
        mq.pe((1 + w) * t ** sp.Rational(1, 2), order=1)
        * mq.SeriesResult(1 + (1 + 2 * w) * t, order=1)
    ).truncate(1)
    m_z2 = z2_free.identify_algebra(orthosymplectic=True, use_pl=True)
    assert m_z2 is not None
    assert m_z2["has_free_hypers"] is True
    assert m_z2["free_hyper_count"] == 2
    assert m_z2["free_hyper_degree"] == sp.Rational(1, 2)
    assert m_z2["algebra"] == "A1"

    # Plethystic logarithm input with free hypermultiplets
    pl_with_free = mq.SeriesResult(
        (x + 1 / x) * t ** sp.Rational(1, 2) + (z0 + 1 + 1 / z0) * t, order=1
    )
    rew_pl = pl_with_free.rewrite_in_fugacities("A1")
    assert rew_pl[sp.Rational(1, 2)] == 2
    y_pl = rew_pl.fugacities[0]
    assert sp.expand(rew_pl[1] - (y_pl**2 + 1 + y_pl ** (-2))) == 0

    # Interacting + free hyper HS with identify_algebra & rewrite_in_fugacities
    pure_free = mq.pe((x + 1 / x) * t ** sp.Rational(1, 2), order=1)
    hs_su2 = mq.Quiver("1-[2]").coulomb_hs(order=1, refined=True)
    hs_mixed = (pure_free * hs_su2).truncate(1)
    id_mixed = hs_mixed.identify_algebra()
    assert id_mixed["has_free_hypers"] is True
    assert id_mixed["free_hyper_count"] == 2
    rew_same = hs_mixed.rewrite_in_fugacities(id_mixed)
    rew_copy = mq.SeriesResult(hs_mixed).rewrite_in_fugacities(id_mixed)
    rew_str = hs_mixed.rewrite_in_fugacities("A1")
    y_mix = rew_same.fugacities[0]
    expected_mix_t1 = y_mix**2 + 4 + y_mix ** (-2)
    assert sp.expand(rew_same[1] - expected_mix_t1) == 0
    assert rew_same == rew_copy == rew_str
    assert rew_same.unrefine() == hs_mixed.unrefine()

    # Dict maps, non-monomial expressions, list inputs, and algebra errors
    sr_simple = mq.SeriesResult(1 + (z0 + 1 + 1 / z0) * t, order=1)
    assert sr_simple.rewrite_in_fugacities({"z_0": "u_0"})[1] == (
        u0 + 1 + 1 / u0
    )
    assert sr_simple.rewrite_in_fugacities(
        {z0: mq.SeriesResult(u0 + 1)}
    ).subs(u_0=0)[1] == 3

    sr_trig = mq.SeriesResult(1 + sp.sin(z0) * t, order=1)
    assert sr_trig.rewrite_in_fugacities({z0: u0})[1] == sp.sin(u0)

    coeff_list = [1, z0 + 1 + 1 / z0]
    rew_list_alg = mq.rewrite_in_fugacities(
        coeff_list, "A1", fugacities=[z0], target_fugacities=["y_1"]
    )
    y_1 = sp.Symbol("y_1", positive=True)
    assert isinstance(rew_list_alg, list)
    assert [sp.expand(c) for c in rew_list_alg] == [
        1,
        sp.expand(y_1**2 + 1 + y_1 ** (-2)),
    ]

    raw_dc_expr = 1 + (z0 + 1 + 1 / z0) * t**2
    rew_raw = mq.rewrite_in_fugacities(raw_dc_expr, "A1")
    assert isinstance(rew_raw, mq.SeriesResult)
    y_raw = rew_raw.fugacities[0]
    assert sp.expand(rew_raw[2] - (y_raw**2 + 1 + y_raw ** (-2))) == 0
    assert rew_raw.unrefine() == 1 + 3 * t**2

    raw_u1 = 1 + (z0 + 2 + 1 / z0) * t + (x + 1 / x) * t**2
    rew_a1_u1 = mq.rewrite_in_fugacities(raw_u1, "A1 + U1")
    assert rew_a1_u1.algebra == "A1 + U1"
    f1, f2 = rew_a1_u1.fugacities
    assert sp.expand(rew_a1_u1[1] - (f1**2 + 2 + f1 ** (-2))) == 0
    assert sp.expand(rew_a1_u1[2] - (f2 + 1 / f2)) == 0

    with pytest.raises(ValueError, match="fugacity mapping"):
        mq.rewrite_in_fugacities(1 + (z0 + 1 / z0) * t, "A2", fugacities=[z0])
    bad_map: typing.Any = 123
    with pytest.raises(TypeError, match="fugacity_map"):
        mq.rewrite_in_fugacities(sr_simple, bad_map)


def test_decompose_collect_omega_exports_and_resum_edge_cases() -> None:
    """Verify character decomposition, exports, and resummation edge cases."""
    t, y1, z0 = sp.symbols("t y1 z0", positive=True)

    # decompose_series_characters modes: 2-arg, AlgebraMatch, list, rational
    sr_a1 = mq.SeriesResult(
        1 + (y1**2 + 1 + 1 / y1**2) * t, order=1, algebra="A1"
    )
    assert mq.decompose_series_characters(sr_a1)[1] == mq.RepSum(
        "A1", {(2,): 1}
    )
    assert mq.decompose_series_characters(sr_a1.expr, "A1")[1] == mq.RepSum(
        "A1", {(2,): 1}
    )
    hs_z0 = mq.Quiver("1-[2]").coulomb_hs(order=1, refined=True)
    id_a1 = hs_z0.identify_algebra()
    assert mq.decompose_series_characters(hs_z0, id_a1) == [
        1,
        mq.RepSum("A1", {(2,): 1}),
    ]
    assert mq.decompose_series_characters(sr_a1.expr, id_a1) == [
        1,
        mq.RepSum("A1", {(2,): 1}),
    ]

    with pytest.raises(ValueError, match="algebra"):
        mq.decompose_series_characters(1 + t)

    list_in = [1, mq.SeriesResult(y1 + 1 / y1), y1**2 + 1 + 1 / y1**2]
    assert mq.decompose_series_characters(
        list_in, [y1], "A1", max_t=1
    ) == [1, mq.RepSum("A1", {(1,): 1})]
    deg_pairs_list = mq.decompose_series_characters(
        list_in, [y1], "A1", max_order=1, _return_deg_pairs=True
    )
    assert len(deg_pairs_list) == 2 and deg_pairs_list[0] == (0, 1)

    rat_sr = mq.SeriesResult(1 / ((1 - y1 * t) * (1 - t / y1)), order=2)
    rat_dec = mq.decompose_series_characters(rat_sr, [y1], "A1")
    assert len(rat_dec) == 3
    assert dict(rat_dec[2]) == {(2,): 1}

    third_sr = mq.SeriesResult(1 + (y1 + 1 / y1) * t ** sp.Rational(1, 3))
    dec_third = mq.decompose_series_characters(third_sr, [y1], "A1")
    assert isinstance(dec_third, list)
    assert dec_third == [1, mq.RepSum("A1", {(1,): 1})]
    assert dict(mq.decompose_series_characters(y1 + 1 / y1, [y1], "A1")) == {
        (1,): 1
    }
    assert mq.decompose_series_characters(
        y1 + 1 / y1, [y1], "A1", _return_deg_pairs=True
    ) == [(sp.Integer(0), mq.RepSum("A1", {(1,): 1}))]

    # collect_expansion and omega_z2_replace edge cases
    assert mq.collect_expansion([1, 0, z0 + 1 / z0])[1] == z0 + 1 / z0
    assert isinstance(
        mq.collect_expansion(1 + z0 * t + t / z0), mq.SeriesResult
    )
    assert isinstance(mq.collect_expansion(1 / (1 - z0 * t)), mq.SeriesResult)

    w_plain = sp.Symbol("w")
    assert mq.omega_z2_replace(1 + w_plain**3 * t, omega_var=w_plain)[1] == (
        w_plain
    )
    assert mq.omega_z2_replace(1 + z0 * t, omega_var="w")[1] == z0

    # to_latex and to_mathematica across PolySeries, lists, chi, and rational
    ps = PolySeries.from_sympy(z0, [z0], t_power=1, order=1)
    assert mq.to_latex(ps) == ps.to_latex()
    assert mq.to_mathematica(ps) == ps.to_mathematica()
    assert "t" in mq.to_latex([1, 0, -1, 2])
    assert "t" in mq.to_mathematica([1, 0, -1, 2])
    assert mq.to_latex(sp.Integer(0)) == "0"
    assert mq.to_mathematica(sp.Integer(0)) == "0"

    chi_alg = sp.Symbol("chi(A2,[1,0])")
    chi_plain = sp.Symbol("chi[2]")
    m1_2 = sp.Symbol("m1_2")
    fancy_poly = (
        1
        - t
        + (chi_alg + chi_plain) * t ** sp.Rational(3, 2)
        + 2 * m1_2 * z0 * t**2
    )
    ltx_fancy = mq.to_latex(fancy_poly)
    mm_fancy = mq.to_mathematica(fancy_poly)
    assert r"\chi^{A_{2}}_{[1,0]}" in ltx_fancy
    assert r"\chi_{[2]}" in ltx_fancy
    assert "m_{1,2}" in ltx_fancy
    assert "chi[A2, {1, 0}]" in mm_fancy
    assert "chi[2]" in mm_fancy
    assert "m[1, 2]" in mm_fancy

    rat_closed = (1 + t + t**2) / ((1 - t) ** 2 * (1 - t**2))
    assert r"\frac{" in mq.to_latex(rat_closed)
    assert "/" in mq.to_mathematica(rat_closed)
    rat_frac_pow = 1 / sp.Pow(1 - t, sp.Rational(3, 2))
    assert "3/2" in mq.to_mathematica(rat_frac_pow)
    assert "z[0]" in mq.to_mathematica(z0 * t ** sp.Rational(1, 3))
    assert "z_{0}" in mq.to_latex(z0 * t ** sp.Rational(1, 3))

    # Anti-palindromic and constant numerator resummation via public API
    anti_poly = mq.SeriesResult(1 - t**3, order=5)
    res_anti = mq.resum_hilbert_series(anti_poly, strict=True)
    assert res_anti is not None
    assert sp.simplify(res_anti.expr - (1 - t**3)) == 0
    res_const = mq.resum_hilbert_series(mq.SeriesResult(1, order=4))
    assert res_const is not None and res_const.expr == 1

    res_list = mq.resum_hilbert_series([1, 0, 1, 0, 1, 0, 1], warn=False)
    assert res_list is not None
    assert sp.simplify(res_list.expr - 1 / (1 - t)) == 0

    res_from_rat = mq.resum_hilbert_series(1 / (1 - t), order=5)
    assert res_from_rat is not None
    assert sp.simplify(res_from_rat.expr - 1 / (1 - t)) == 0

    raw_half = sum(t ** sp.Rational(k, 2) for k in range(8))
    res_raw_half = mq.resum_hilbert_series(raw_half, order=3.5)
    assert res_raw_half is not None
    assert (
        sp.simplify(res_raw_half.expr - 1 / (1 - t ** sp.Rational(1, 2))) == 0
    )
    assert (
        mq.resum_hilbert_series(
            1 + t ** sp.Rational(1, 2) + 5 * t,
            order=1,
            max_denom_power=1,
            strict=True,
            warn=False,
        )
        is None
    )

    shifted_geom = sum(t**k for k in range(2, 8))
    res_shift = mq.resum_hilbert_series(shifted_geom, order=7)
    assert res_shift is not None
    assert sp.simplify(res_shift.expr - t**2 / (1 - t)) == 0

    assert mq.resum_hilbert_series(mq.SeriesResult(0, order=3)).expr == 0
    assert mq.resum_hilbert_series(sp.Integer(0), order=2).expr == 0
    assert mq.resum_hilbert_series(1 + z0 * t, order=1) is None
    assert (
        mq.resum_hilbert_series(
            1 + t + 3 * t**2 + 11 * t**3,
            order=3,
            max_denom_power=1,
            warn=False,
        )
        is None
    )


def test_resolve_symbol_list_and_rational_ascending_formatting() -> None:
    """Verify public fugacity resolution and rational ascending formatting."""
    t, z1, z2, z3, x = sp.symbols("t z1 z2 z3 x", positive=True)
    x_1, x_2 = sp.symbols("x_1 x_2", positive=True)

    # Public fugacity auto-detection, padding, rank-mismatch, and prefix modes
    dec_pad = mq.decompose_series_characters(
        1 + mq.adjoint_character("A3", [z1, z2, z3]).subs({z2: 1, z3: 1}) * t,
        None,
        "A1",
    )
    assert dec_pad == [1, mq.RepSum("A1", {(2,): 1, (1,): 4, (0,): 4})]

    with pytest.raises(ValueError, match="Expected 2"):
        mq.decompose_series_characters(1 + (z1 + z2 + z3) * t, None, "A2")

    assert mq.SeriesResult(z1 * t, fugacities=z1).fugacities == (z1,)
    assert mq.SeriesResult(x * t, fugacities="x").fugacities == (x,)
    assert mq.SeriesResult((x_1 + x_2) * t, fugacities="x").fugacities == (
        x_1,
        x_2,
    )
    sr_q = mq.SeriesResult(sp.Integer(1), fugacities="q")
    assert [s.name for s in sr_q.fugacities] == ["q"]
    assert mq.SeriesResult(
        sp.Integer(1), fugacities=[z1, "z_2", 7]
    ).fugacities == (z1, sp.Symbol("z_2", positive=True))

    # Public ascending Puiseux extraction and non-Taylor Laurent preservation
    assert mq.SeriesResult(5, grading_var=t).coefficients() == {0: 5}
    z_plain = sp.Symbol("z_plain")
    sr_pow_mix = mq.SeriesResult(
        sp.Pow(z_plain**2, sp.Rational(1, 2), evaluate=False) * t
        + (z1 + 1) * (z1 - 1) * t**2,
        grading_var=t,
    )
    assert sr_pow_mix[2] == sp.expand((z1 + 1) * (z1 - 1))

    unexp = mq.SeriesResult(
        t * (1 + t ** sp.Rational(1, 2) + t), grading_var=t
    )
    assert list(unexp.items()) == [
        (1, 1),
        (sp.Rational(3, 2), 1),
        (2, 1),
    ]
    assert mq.SeriesResult(1 / t, grading_var=t, order=2).expand().expr == (
        1 / t
    )

    # Public rational ascending string formatting via str(SeriesResult(...))
    assert str(mq.SeriesResult(5, grading_var=t)) == "5"
    assert str(mq.SeriesResult(1 + t, grading_var=t)) == "1 + t"

    sr_rat_multi = mq.SeriesResult(
        (1 + 2 * t + t**2) / (z1 * (1 - t) ** 3 * (1 - t**2))
    )
    txt_multi = str(sr_rat_multi)
    assert txt_multi.startswith("(1 + 2*t + t**2)/")
    assert "(1 - t)**3" in txt_multi
    assert "(1 - t**2)" in txt_multi

    sr_neg_pow = mq.SeriesResult(1 / sp.Pow(t - 1, 3, evaluate=False))
    assert str(sr_neg_pow) == "-1/(1 - t)**3"

    sr_neg_add = mq.SeriesResult(1 / (t - 1))
    assert str(sr_neg_add) == "-1/(1 - t)"

    neg_den = sp.Mul(sp.Integer(-2), 1 - t, evaluate=False)
    sr_neg_num = mq.SeriesResult(sp.Pow(neg_den, -1, evaluate=False))
    assert "-1/" in str(sr_neg_num)

    sr_frac_exp = mq.SeriesResult(1 / sp.Pow(1 - t, sp.Rational(3, 2)))
    assert "**(3/2)" in str(sr_frac_exp)

    assert "t**(1/3)" in str(mq.SeriesResult(1 + t ** sp.Rational(1, 3)))
    assert str(mq.SeriesResult(0)) == "0"
    sr_poly_fmt = mq.SeriesResult(t - t**2 + (z1 + 1) * t**3)
    assert "t - t**2 + " in str(sr_poly_fmt)
    assert sr_poly_fmt._repr_latex_().startswith("$")


def test_series_result_constructors_serialization_and_io(
    tmp_path: Path,
) -> None:
    """Verify SeriesResult constructors, to_dict/from_dict, and disk I/O.

    Args:
        tmp_path (Path): Temporary directory fixture for JSON/pickle files.
    """
    q_sym = sp.Symbol("q", positive=True)

    # sp.Dict and {degree: coeff} map constructors
    sr_sp_dict = mq.SeriesResult(sp.Dict({0: 1, 1: 3}))
    assert sr_sp_dict.to_list() == [1, 3]

    sr_deg_map = mq.SeriesResult(
        {0: 1, 0.5: 2, 1: mq.SeriesResult(3), 2: 0}, grading_var="q"
    )
    assert sr_deg_map.grading_var == q_sym
    assert sr_deg_map[sp.Rational(1, 2)] == 2
    assert sr_deg_map[1] == 3

    sr_deg_sym = mq.SeriesResult({0: 1, 1: 4}, grading_var=q_sym)
    assert sr_deg_sym[1] == 4

    with pytest.raises(TypeError, match="Unrecognized dictionary"):
        mq.SeriesResult({"not_a_degree": 1})

    # Serialized dict forms: hilbert_series, srepr, expr Basic, non-ident fugs
    sr_hs_key = mq.SeriesResult(
        {
            "hilbert_series": [1, 2, 3],
            "grading_var": "q",
            "order": 2,
            "branch": "coulomb",
            "node_fugacities": {"0": ["z_0"]},
            "double_charge": True,
            "slansky": True,
            "decompositions": {"0": {"0": 1}, "1": 0},
        }
    )
    assert sr_hs_key.double_charge is True
    assert sr_hs_key.slansky is True
    assert sr_hs_key.branch == "coulomb"
    assert 0 in sr_hs_key.node_fugacities
    assert sr_hs_key.decompositions == {0: {(0,): 1}, 1: 0}

    sr_srepr = mq.SeriesResult(
        {"srepr": sp.srepr(1 + 2 * q_sym), "decompositions": [1, 2]}
    )
    assert sr_srepr.decompositions == [1, 2]

    sr_basic_key = mq.SeriesResult({"expr": 1 + 5 * q_sym, "grading_var": "q"})
    assert sr_basic_key[1] == 5

    sr_chi_str = mq.SeriesResult(
        {
            "expr": "1 + chi(A1,[2])*t + z0*t**2",
            "fugacities": ["chi(A1,[2])", "z0"],
            "order": 2,
        }
    )
    assert sr_chi_str[2] == sp.Symbol("z0", positive=True)

    # Copy-wrapping SeriesResult, list grading_var variants, string errors
    sr_copy = mq.SeriesResult(sr_hs_key)
    assert sr_copy.double_charge is True
    assert sr_copy.slansky is True
    assert sr_copy.branch == "coulomb"
    assert sr_copy.order == 2

    sr_list_q = mq.SeriesResult([1, mq.SeriesResult(2)], grading_var="q")
    assert sr_list_q.grading_var == q_sym
    sr_list_qsym = mq.SeriesResult([1, 0, 3], grading_var=q_sym, order=2)
    assert sr_list_qsym.to_list() == [1, 0, 3]

    sr_from_list_q = mq.SeriesResult.from_list(
        [1, mq.SeriesResult(2), 0], grading_var="q", half_steps=True
    )
    assert sr_from_list_q[sp.Rational(1, 2)] == 2
    sr_from_list_sym = mq.SeriesResult.from_list(
        [1, 3], grading_var=q_sym, half_steps=False
    )
    assert sr_from_list_sym[1] == 3

    assert mq.SeriesResult("1 + 4*t")[1] == 4
    with pytest.raises(ValueError, match="Empty"):
        mq.SeriesResult("   ")
    with pytest.raises(ValueError, match="Invalid symbolic"):
        mq.SeriesResult("1 + * /")
    with pytest.raises(TypeError, match="symbolic expression"):
        mq.SeriesResult(sp.FiniteSet(1, 2))

    # to_dict integer coefficient packing, metadata keys, JSON/pickle/save
    sr_unref = mq.SeriesResult(
        1 + 2 * q_sym ** sp.Rational(1, 2) + 3 * q_sym,
        grading_var=q_sym,
        order=2.0,
    )
    d_unref = sr_unref.to_dict()
    assert d_unref["coefficients"] == [1, 2, 3, 0, 0]
    assert d_unref["order"] == 2
    assert d_unref["grading_var"] == "q"

    d_dc = sr_hs_key.to_dict()
    assert d_dc["double_charge"] is True
    assert d_dc["slansky"] is True
    assert d_dc["decompositions"]["1"] == 0

    json_txt = sr_unref.to_json()
    assert '"coefficients"' in json_txt
    json_path = tmp_path / "series.json"
    assert sr_unref.to_json(json_path) == str(json_path)
    assert json_path.exists()

    pkl_path = tmp_path / "series.pkl"
    assert sr_unref.to_pickle(pkl_path) == pkl_path
    assert mq.load(pkl_path) == sr_unref

    save_path = tmp_path / "saved_series.json"
    assert sr_unref.save(save_path) == save_path
    assert mq.load(save_path) == sr_unref


def test_series_result_delegation_dunders_rational_ops_and_unrefine() -> None:
    """Verify SeriesResult __getattr__, arithmetic dunders, subs, & unrefine."""
    t, z0, z1, u0 = sp.symbols("t z0 z1 u0", positive=True)
    sr = mq.SeriesResult(
        1 + (z0 + z1) * t + t**2,
        order=2,
        node_fugacities={0: (z0,), 1: (z1,)},
    )

    # __getattr__ delegation to SymPy Expr
    assert isinstance(sr.factor(), mq.SeriesResult)
    assert not isinstance(sr.as_poly(t), mq.SeriesResult)
    with pytest.raises(AttributeError, match="__nonexistent_dunder__"):
        _ = sr.__nonexistent_dunder__

    # Reverse arithmetic, division, power, unary, bool, and eq guards
    assert (3 + sr)[0] == 4
    assert (3 - sr)[0] == 2
    assert isinstance(sr / (1 - t), mq.SeriesResult)
    assert isinstance(1 / sr, mq.SeriesResult)
    assert (+sr) is sr
    assert (-sr)[0] == -1
    assert bool(sr) is True
    assert bool(mq.SeriesResult(0)) is False
    assert (sr == "1 + * /") is False

    sr_alg = mq.SeriesResult(1 + 3 * t, order=1, algebra="A1")
    assert (sr_alg**1).algebra == "A1"
    sr_shifted = mq.SeriesResult(t + 2 * t**2, order=2)
    assert (sr_shifted**2).order == 3
    assert (mq.SeriesResult(0, order=2) * sr).order == 2

    sr_nf2 = mq.SeriesResult(1 + u0 * t, order=3, node_fugacities={2: (u0,)})
    merged = sr + sr_nf2
    assert set(merged.node_fugacities.keys()) == {0, 1, 2}

    # Rational SeriesResult indexing, slicing, expand, coeff, coefficients, list
    sr_rat = mq.SeriesResult(1 / (1 - 2 * t), order=3)
    assert sr_rat[2] == 4
    assert sr_rat[2:0:-1] == [4, 2]
    with pytest.raises(ValueError, match="zero"):
        _ = sr_rat[0:2:0]
    assert sr_rat.expand(order=4)[4] == 16
    assert sr.expand() == sr
    assert sr_rat.coefficients(order=2) == {0: 1, 1: 2, 2: 4}
    assert sr_rat.to_list(order=3) == [1, 2, 4, 8]

    assert isinstance(sr.coeff(z0), mq.SeriesResult)
    assert mq.SeriesResult(5 * z0).coeff(z0) == 5
    assert sr.coeff(mq.SeriesResult(z0), 1) == t
    assert mq.SeriesResult(3 + z0).coeff(z0, 0) == 3
    assert mq.SeriesResult(z0 * z1).coeff(z0, 1) == z1

    # subs positional pairs, Symbol/SeriesResult keys & values, arity error
    assert sr.subs([("z0", "u0"), ("z1", 1)])[1] == u0 + 1
    assert sr.subs(z0, mq.SeriesResult(2))[1] == 2 + z1
    assert sr.subs(mq.SeriesResult(z0), 3)[1] == 3 + z1
    with pytest.raises(TypeError, match="at most 2"):
        sr.subs(z0, 1, 2)

    # unrefine: node list, chi symbols, heuristic names, Symbol, and rational
    assert sr.unrefine([0, 1]) == 1 + 2 * t + t**2

    chi_a1 = sp.Symbol("chi(A1,[2])")
    chi_u1 = sp.Symbol("chi(U1,[3])")
    chi_rep = sp.Symbol("chi[2]")
    sr_chis = mq.SeriesResult(
        1 + (chi_a1 + chi_u1) * t + chi_rep * t**2, order=2, algebra="A1"
    )
    assert sr_chis.unrefine() == 1 + 4 * t + 3 * t**2

    xf0, yf0_1 = sp.symbols("xf0 yf0_1", positive=True)
    sr_heur = mq.SeriesResult(1 + (z0 + xf0 + yf0_1) * t, order=1)
    assert sr_heur.unrefine(0) == 1 + 3 * t
    assert sr_heur.unrefine("yf0")[1] == z0 + xf0 + 1
    assert sr_heur.unrefine(z0)[1] == 1 + xf0 + yf0_1
    assert sr_heur.unrefine(z0="u0")[1] == u0 + xf0 + yf0_1

    sr_rat_f = mq.SeriesResult(1 / (1 - z0 * t), order=2)
    assert sr_rat_f.unrefine()[2] == 1


def test_series_result_auto_decompose_to_hs_and_identify_algebra_modes() -> (
    None
):
    """Verify auto-decompose, to_hs AlgebraMatch, and identify_algebra paths."""
    t, z0, x, w, extra = sp.symbols("t z_0 x w extra", positive=True)

    # decompose with algebra=None (auto-identify), AlgebraMatch, as_list, error
    hs_su3 = mq.t_su(3).coulomb_hs(order=1, refined=True)
    dec_auto = hs_su3.decompose()
    assert dec_auto.algebra == "A2"
    assert dec_auto.unrefine() == 1 + 8 * t

    id_su3 = hs_su3.identify_algebra()
    dec_from_id = hs_su3.decompose(id_su3)
    assert dec_from_id.algebra == "A2"

    hs_su2 = mq.t_su(2).coulomb_hs(order=1, refined=True)
    dec_as_list = hs_su2.decompose("A1", as_list=True)
    assert isinstance(dec_as_list, list) and len(dec_as_list) == 2

    sr_gap = mq.SeriesResult(1 + 2 * t**2, order=2)
    dec_gap = sr_gap.decompose("A1 + A0")
    assert dec_gap[0] == 1 and dec_gap[1] == 0 and dec_gap[2] == 2

    with pytest.raises(ValueError, match="identify"):
        mq.SeriesResult(1 + 7 * t, order=1).decompose()

    # to_hs with AlgebraMatch dict and missing-algebra error
    hwg_su3 = hs_su3.to_hwg(id_su3)
    assert hwg_su3.to_hs(id_su3).unrefine() == 1 + 8 * t
    with pytest.raises(ValueError, match="algebra"):
        mq.SeriesResult(1 + t, order=1).to_hs()

    # identify_algebra: doubled R-charge fallback warning at t^2
    sr_implicit_dc = mq.SeriesResult(1 + (z0 + 1 + 1 / z0) * t**2, order=2)
    with pytest.warns(mq.MqtoolsWarning, match="t\\^2"):
        m_dc = sr_implicit_dc.identify_algebra()
    assert m_dc["config"] == "A1"

    # identify_algebra: free hypers with return_all=True, Z2 w + use_pl, power
    free_h = mq.pe((x + 1 / x) * t ** sp.Rational(1, 2), order=1)
    hs_free_su2 = (free_h * hs_su2).truncate(1)
    all_matches = hs_free_su2.identify_algebra(return_all=True)
    assert isinstance(all_matches, list) and len(all_matches) >= 1
    assert all_matches[0]["has_free_hypers"] is True

    sr_osp = mq.SeriesResult(1 + (1 + 2 * w) * t, order=1)
    m_osp = sr_osp.identify_algebra(orthosymplectic=True, use_pl=True)
    assert m_osp is not None
    assert m_osp["algebra"] == "A1"
    assert m_osp["orthosymplectic"] is True
    assert (m_osp["d_plus"], m_osp["d_minus"]) == (1, 2)

    sr_pow3 = mq.SeriesResult(1 + (z0 + 1 + 1 / z0) * t**3, order=3)
    m_pow = sr_pow3.identify_algebra(power=3, source_fugacities=[z0])
    assert m_pow["config"] == "A1"

    m_static = mq.SeriesResult(z0 + 1 + 1 / z0).identify_algebra(
        source_fugacities=[z0]
    )
    assert m_static["config"] == "A1"

    # Extra unused fugacity in self.fugacities triggers adj_fugs retry
    sr_unused_fug = mq.SeriesResult(
        1 + (z0 + 1 + 1 / z0) * t,
        fugacities=[z0, extra],
        order=1,
    )
    m_retry = sr_unused_fug.identify_algebra(depth=2)
    assert m_retry["config"] == "A1"


def test_series_result_non_polynomial_formatting_no_temp_leak() -> None:
    """Verify non-Laurent expressions never leak temporary grading symbols."""
    t = sp.Symbol("t", positive=True)
    k = sp.Symbol("k")

    cases = [
        sp.sin(t),
        t * sp.sin(t),
        1 + t**k,
        sp.sqrt(1 + t),
        1 + t + sp.O(t**2),
        sp.sin(t) / (1 - t),
        (1 + t) / (1 - sp.sin(t)),
    ]

    leaked_tokens = ("u_grading", "u_taylor", "_u_grading", "_u_taylor")

    for expr in cases:
        sr = mq.SeriesResult(expr, grading_var=t)
        with pytest.raises(TypeError, match="truncate"):
            list(sr)

        rendered_outputs = [
            str(sr),
            repr(sr),
            sr.to_latex(),
            mq.to_latex(sr),
            sr._repr_latex_(),
        ]
        try:
            rendered_outputs.append(sr.to_mathematica())
            rendered_outputs.append(mq.to_mathematica(sr))
        except sp.printing.codeprinter.PrintMethodNotImplementedError as exc:
            assert expr.has(sp.Order)
            rendered_outputs.append(str(exc))

        for out_str in rendered_outputs:
            for tok in leaked_tokens:
                assert tok not in out_str, f"Leaked {tok!r} in {out_str!r}"

        for idx in (0, 1):
            c_val = sr[idx]
            c_str = str(c_val)
            for tok in leaked_tokens:
                assert tok not in c_str, f"Leaked {tok!r} in sr[{idx}]={c_str}"
            if isinstance(c_val, sp.Basic):
                assert not any(
                    isinstance(sym, sp.Dummy)
                    for sym in c_val.atoms(sp.Symbol)
                )

    assert mq.SeriesResult(sp.sin(t), grading_var=t)[0] == 0
    assert mq.SeriesResult(sp.sin(t), grading_var=t)[1] == 1
    assert mq.SeriesResult(t * sp.sin(t), grading_var=t)[0] == 0
    assert mq.SeriesResult(t * sp.sin(t), grading_var=t)[1] == 0
    assert mq.SeriesResult(t * sp.sin(t), grading_var=t)[2] == 1
    assert mq.SeriesResult(1 + t**k, grading_var=t)[1] == 0
    assert mq.SeriesResult(sp.sqrt(1 + t), grading_var=t)[0] == 1
    assert mq.SeriesResult(sp.sqrt(1 + t), grading_var=t)[1] == sp.Rational(
        1, 2
    )
    assert mq.SeriesResult(1 + t + sp.O(t**2), grading_var=t)[0] == 1
    assert mq.SeriesResult(1 + t + sp.O(t**2), grading_var=t)[1] == 1
    assert mq.SeriesResult(sp.sin(t) / (1 - t), grading_var=t)[0] == 0
    assert mq.SeriesResult(sp.sin(t) / (1 - t), grading_var=t)[1] == 1
    assert mq.SeriesResult((1 + t) / (1 - sp.sin(t)), grading_var=t)[0] == 1
    assert mq.SeriesResult((1 + t) / (1 - sp.sin(t)), grading_var=t)[1] == 2

    fallback_sr = mq.SeriesResult(1 + t**k, grading_var=t, order=2).expand()
    assert fallback_sr.expr == 1 + t**k
    assert not any(
        isinstance(sym, sp.Dummy) for sym in fallback_sr.expr.atoms(sp.Symbol)
    )


def test_hwg_and_plethystics_scalar_coercion_and_bool_guards() -> None:
    """Verify scalar/sequence/algebra coercion and bool TypeError guards."""
    t = sp.Symbol("t", positive=True)
    m1_pos = sp.Symbol("m1_1", positive=True)

    class _CustomSymScalar:
        def __sympy__(self) -> sp.Expr:
            return sp.Integer(4)

    # 1. hwg_to_hs on int, float, sp.Rational, custom __sympy__, and tuple
    assert mq.hwg_to_hs(0, algebra="A1").expr == 0
    hs_int = mq.hwg_to_hs(1, algebra="A1")
    assert hs_int.expr == 1 and hs_int.algebra == "A1"
    assert mq.hwg_to_hs(5, algebra="A1").expr == 5

    hs_flt = mq.hwg_to_hs(2.5, algebra="A1")
    assert sp.simplify(hs_flt.expr - sp.Float(2.5)) == 0
    hs_rat = mq.hwg_to_hs(sp.Rational(3, 2), algebra="A1")
    assert hs_rat.expr == sp.Rational(3, 2)
    assert mq.hwg_to_hs(_CustomSymScalar(), algebra="A1").expr == 4

    hs_tup = mq.hwg_to_hs((1, m1_pos**2), algebra="A1")
    assert isinstance(hs_tup, mq.SeriesResult)
    assert hs_tup.unrefine() == 1 + 3 * t
    hs_tup_list = mq.hwg_to_hs((1, 0, "m1_1**2"), algebra="A1", as_list=True)
    assert len(hs_tup_list) == 3 and hs_tup_list[1] == 0

    # 2. ["A1", "U(1)"] and ["U(2)"] canonicalization in HWG & hwg_to_hs
    assert [
        s.name
        for s in mq.highest_weight_generating_function(
            1, algebra=["A1", "U(1)"]
        ).fugacities
    ] == ["m1_1", "q1"]
    assert [
        s.name
        for s in mq.highest_weight_generating_function(
            1, algebra=["U(2)"]
        ).fugacities
    ] == [
        "m1_1",
        "q1",
    ]
    hwg_a1_u1 = mq.highest_weight_generating_function(
        {0: 1, 1: {(1, -2): 1}}, algebra=["A1", "U(1)"]
    )
    assert [s.name for s in hwg_a1_u1.fugacities] == ["m1_1", "q1"]
    hs_a1_u1 = mq.hwg_to_hs(
        "1 + m1_1 * q1**(-2) * t", algebra=["A1", "U(1)"]
    )
    assert hs_a1_u1.algebra == "A1 + U1"
    assert hs_a1_u1.unrefine() == 1 + 2 * t

    # 3. highest_weight_generating_function on 1, "12", and custom scalar
    hwg_one = mq.highest_weight_generating_function(1, algebra="A1")
    assert hwg_one.expr == 1 and hwg_one.order == 0 and hwg_one.algebra == "A1"
    hwg_twelve = mq.highest_weight_generating_function("12", algebra="A1")
    assert hwg_twelve.expr == 12 and hwg_twelve.order == 0
    assert (
        mq.highest_weight_generating_function(
            _CustomSymScalar(), algebra="A1"
        ).expr
        == 4
    )
    with pytest.raises(ValueError, match="algebra"):
        mq.highest_weight_generating_function(1)
    with pytest.raises(ValueError, match="algebra"):
        mq.highest_weight_generating_function("12")
    with pytest.raises(ValueError, match="Empty"):
        mq.highest_weight_generating_function("   ", algebra="A1")
    with pytest.raises(ValueError, match="Empty"):
        mq.hwg_to_hs("   ", algebra="A1")

    # 4. pe, pl, pef, plf on int and float
    assert mq.pe(0) == 1
    assert mq.pe(0.0) == 1
    assert mq.pe(2, degree=1, order=2) == 1 + 2 * t + 3 * t**2
    assert sp.nsimplify(mq.pe(2.0, degree=1, order=2).expr) == (
        1 + 2 * t + 3 * t**2
    )
    assert mq.pl(1) == 0
    assert mq.pl(1.0) == 0
    assert mq.pl(2, warn=False) == 0
    assert mq.pl(2.5, warn=False) == 0
    assert mq.pef(0) == 1
    assert mq.pef(0.0) == 1
    assert mq.pef(2, degree=1, order=2) == 1 + 2 * t + t**2
    assert sp.nsimplify(mq.pef(2.0, degree=1, order=2).expr) == (
        1 + 2 * t + t**2
    )
    assert mq.plf(1) == 0
    assert mq.plf(1.0) == 0
    assert mq.plf(2, warn=False) == 0
    assert mq.plf(2.5, warn=False) == 0
    with pytest.raises(ValueError, match="starts with 0"):
        mq.pl(0.0)
    with pytest.raises(ValueError, match="starts with 0"):
        mq.plf(0.0)

    # 5. TypeError on bool across HWG and plethystic operators
    for bad_bool in (True, False):
        with pytest.raises(TypeError, match="bool"):
            mq.hwg_to_hs(bad_bool, algebra="A1")
        with pytest.raises(TypeError, match="bool"):
            mq.hwg_to_hs((1, bad_bool), algebra="A1")
        with pytest.raises(TypeError, match="bool"):
            mq.highest_weight_generating_function(bad_bool, algebra="A1")
        with pytest.raises(TypeError, match="bool"):
            mq.pe(bad_bool)
        with pytest.raises(TypeError, match="bool"):
            mq.pl(bad_bool)
        with pytest.raises(TypeError, match="bool"):
            mq.pef(bad_bool)
        with pytest.raises(TypeError, match="bool"):
            mq.plf(bad_bool)

    for bad_obj in (None, {"a": 1}, sp.FiniteSet(1, 2)):
        with pytest.raises(
            TypeError,
            match="Unsupported expr type|symbolic expression or sequence",
        ):
            mq.hwg_to_hs(bad_obj, algebra="A1")

    for non_finite in (float("nan"), float("inf"), float("-inf")):
        for p_op in (mq.pe, mq.pl, mq.pef, mq.plf):
            with pytest.raises(ValueError, match="finite"):
                p_op(non_finite)



def test_series_result_finite_iteration_degrees_items_contains() -> None:
    """Verify `degrees`, `items`, `__iter__`, `__contains__`, and guards."""
    hs = mq.t_su(3).coulomb_hs(order=3)
    assert hs.degrees() == (0, 1, 2, 3)
    assert hs.degrees(max_degree=2) == (0, 1, 2)
    assert list(hs) == [(0, 1), (1, 8), (2, 35), (3, 111)]
    assert dict(hs) == {0: 1, 1: 8, 2: 35, 3: 111}
    assert 2 in hs
    assert 0 in hs
    assert 5 not in hs
    assert -1 not in hs
    assert True not in hs
    assert "t" not in hs
    assert float("nan") not in hs
    assert float("inf") not in hs

    t = mq.symbols("t")
    hs_half = mq.SeriesResult(
        1 + 2 * t ** sp.Rational(1, 2) + 3 * t, grading_var=t, order=1
    )
    assert hs_half.degrees() == (0, sp.Rational(1, 2), 1)
    assert sp.Rational(1, 2) in hs_half
    assert 0.5 in hs_half
    assert sp.Rational(3, 2) not in hs_half

    hs_zero = mq.SeriesResult(0, grading_var=t, order=3)
    assert hs_zero.degrees() == ()
    assert list(hs_zero) == []
    assert 0 not in hs_zero

    hs_rat = mq.SeriesResult(1 / (1 - t) ** 2, grading_var=t, order=None)
    with pytest.raises(TypeError, match="truncate"):
        list(hs_rat)
    assert list(hs_rat.items(max_degree=2)) == [(0, 1), (1, 2), (2, 3)]


def test_free_hypers_hilbert_series_literature_and_molien_oracles() -> None:
    """Verify `free_hypers_hilbert_series` against literature & Molien forms.

    Anchors:
        - `arXiv:2203.16550` Sec. 4.1.3: `H^9 / Z_3` up to `O(t^3)`.
        - `arXiv:2105.08064` Sec. 5.3: `H^4 / Z_2` closed rational & Taylor.
        - `Z_2 x Z_2` uniform diagonal vs independent rank-2 Molien average.
        - Spectator hypermultiplet factorization `A_2 x H` and `H^2/Z_3 x H`.
    """
    t = sp.Symbol("t", positive=True)
    tau = t ** sp.Rational(1, 2)

    # 1. arXiv:2203.16550 Sec. 4.1.3: H^9 / Z_3
    hs_h9_z3 = mq.free_hypers_hilbert_series(
        9, quotient=3, order=3, double_charge=False
    )
    expected_h9_z3 = (
        1
        + 81 * t
        + 330 * t ** sp.Rational(3, 2)
        + 2025 * t**2
        + 8910 * t ** sp.Rational(5, 2)
        + 33231 * t**3
    )
    assert hs_h9_z3 == expected_h9_z3
    assert hs_h9_z3.order == 3
    assert hs_h9_z3.double_charge is False

    # 2. arXiv:2105.08064 Sec. 5.3: H^4 / Z_2
    hs_h4_z2 = mq.free_hypers_hilbert_series(
        4, quotient=2, order=3, double_charge=False
    )
    assert hs_h4_z2 == 1 + 36 * t + 330 * t**2 + 1716 * t**3

    hs_h4_z2_rat = mq.free_hypers_hilbert_series(
        4, quotient=2, order=None, double_charge=False
    )
    expected_h4_z2_rat = (1 + 28 * t + 70 * t**2 + 28 * t**3 + t**4) / (
        1 - t
    ) ** 8
    assert hs_h4_z2_rat.order is None
    assert sp.simplify(hs_h4_z2_rat.expr - expected_h4_z2_rat) == 0
    assert hs_h4_z2_rat.truncate(3) == hs_h4_z2

    # 3a. Product abelian group Z_2 x Z_2 with uniform charge (1, 1) on H^3:
    # acts via effective order-2 diagonal subgroup, matching H^3 / Z_2.
    hs_h3_z2xz2_diag = mq.free_hypers_hilbert_series(
        3, quotient=(2, 2), order=3
    )
    hs_h3_z2 = mq.free_hypers_hilbert_series(3, quotient=2, order=3)
    expected_h3_z2 = 1 + 21 * t + 126 * t**2 + 462 * t**3
    assert hs_h3_z2xz2_diag == expected_h3_z2
    assert hs_h3_z2 == expected_h3_z2
    hs_h3_z2xz2_rat = mq.free_hypers_hilbert_series(
        3, quotient=(2, 2), order=None
    )
    assert (
        sp.simplify(
            hs_h3_z2xz2_rat.expr
            - (1 + 15 * t + 15 * t**2 + t**3) / (1 - t) ** 6
        )
        == 0
    )

    # 3b. Genuinely rank-2 independent Z_2 x Z_2 action on H^3 compared
    # against explicit 4-element Molien average over (s_1, s_2) in {+-1}^2.
    indep_q = {
        "orders": (2, 2),
        "charges": ((1, 0), (0, 1), (1, 1)),
    }
    molien_z2xz2 = sp.Rational(1, 4) * sum(
        1
        / (
            (1 - s1 * tau) ** 2
            * (1 - s2 * tau) ** 2
            * (1 - s1 * s2 * tau) ** 2
        )
        for s1 in (-1, 1)
        for s2 in (-1, 1)
    )
    hs_indep_rat = mq.free_hypers_hilbert_series(
        3, quotient=indep_q, order=None
    )
    hs_indep_ord4 = mq.free_hypers_hilbert_series(
        3, quotient=indep_q, order=4
    )
    assert sp.cancel(hs_indep_rat.expr - molien_z2xz2) == 0
    assert hs_indep_rat.truncate(4) == hs_indep_ord4
    assert hs_indep_ord4.truncate(2) == (
        1 + 9 * t + 8 * t ** sp.Rational(3, 2) + 42 * t**2
    )

    # 4. Partial actions with a neutral spectator hypermultiplet:
    # (a) H/Z_3 x H = A_2 x H (n_hypers=2, charges=((1,), (0,)))
    spec_a2_h = {"orders": (3,), "charges": ((1,), (0,))}
    closed_a2_h = (
        (1 - tau**6) / ((1 - tau**2) * (1 - tau**3) ** 2) * (1 - tau) ** (-2)
    )
    hs_a2_h_rat = mq.free_hypers_hilbert_series(
        2, quotient=spec_a2_h, order=None
    )
    hs_a2_h_ord4 = mq.free_hypers_hilbert_series(
        2, quotient=spec_a2_h, order=4
    )
    assert sp.cancel(hs_a2_h_rat.expr - closed_a2_h) == 0
    assert hs_a2_h_rat.truncate(4) == hs_a2_h_ord4

    # (b) H^2/Z_3 x H (n_hypers=3, charges=((1,), (1,), (0,)))
    spec_h2z3_h = {"orders": (3,), "charges": ((1,), (1,), (0,))}
    closed_h2z3_h = (
        (1 - 2 * tau + 5 * tau**2 - 2 * tau**3 + tau**4)
        / ((1 - tau) ** 2 * (1 - tau**3) ** 2)
        * (1 - tau) ** (-2)
    )
    hs_h2z3_h_rat = mq.free_hypers_hilbert_series(
        3, quotient=spec_h2z3_h, order=None
    )
    hs_h2z3_h_ord4 = mq.free_hypers_hilbert_series(
        3, quotient=spec_h2z3_h, order=4
    )
    assert sp.cancel(hs_h2z3_h_rat.expr - closed_h2z3_h) == 0
    assert hs_h2z3_h_rat.truncate(4) == hs_h2z3_h_ord4


def test_free_hypers_modes_convolve_and_validation_guards() -> None:
    """Verify `order=None`, `double_charge`, `refined`, `convolve`, & errors."""
    t = sp.Symbol("t", positive=True)
    tau = t ** sp.Rational(1, 2)
    yf0, yf1 = sp.symbols("yf0 yf1", positive=True)
    z0 = sp.Symbol("z0", positive=True)

    # 1. Zero hypers, trivial quotient=1, order=None vs order=4, double_charge
    hs_zero = mq.free_hypers_hilbert_series(0, order=4, branch="coulomb")
    assert hs_zero.expr == 1
    assert hs_zero.branch == "coulomb"

    hs_triv_rat = mq.free_hypers_hilbert_series(2, quotient=1, order=None)
    hs_triv_ord4 = mq.free_hypers_hilbert_series(2, quotient=None, order=4)
    assert sp.cancel(hs_triv_rat.expr - (1 - tau) ** (-4)) == 0
    assert hs_triv_rat.truncate(4) == hs_triv_ord4

    hs_dc_rat = mq.free_hypers_hilbert_series(
        4, quotient=2, order=None, double_charge=True
    )
    hs_dc_ord3 = mq.free_hypers_hilbert_series(
        4, quotient=2, order=3, double_charge=True
    )
    assert hs_dc_rat.double_charge is True
    assert hs_dc_ord3.double_charge is True
    assert hs_dc_ord3.order == 6
    assert hs_dc_ord3 == 1 + 36 * t**2 + 330 * t**4 + 1716 * t**6
    assert hs_dc_rat.truncate(6) == hs_dc_ord3

    hs_h2_dc_ord3 = mq.free_hypers_hilbert_series(
        2, order=3, double_charge=True
    )
    assert hs_h2_dc_ord3.order == 6
    assert hs_h2_dc_ord3 == mq.Quiver([], free_hypers=2).higgs_hs(
        order=3, double_charge=True
    )
    assert (
        mq.free_hypers_hilbert_series(0, order=3, double_charge=True).order
        == 6
    )

    # 2. Refined U(1)^H flavor fugacities yf0, yf1 (truncated and order=None)
    hs_ref_ord2 = mq.free_hypers_hilbert_series(
        2, quotient=2, order=2, refined=True
    )
    hs_ref_rat = mq.free_hypers_hilbert_series(
        2, quotient=2, order=None, refined=True
    )
    assert tuple(s.name for s in hs_ref_ord2.fugacities) == ("yf0", "yf1")
    expected_usp4_adj = (
        yf0**2
        + yf0 ** (-2)
        + yf1**2
        + yf1 ** (-2)
        + yf0 * yf1
        + yf0 / yf1
        + yf1 / yf0
        + 1 / (yf0 * yf1)
        + 2
    )
    assert sp.expand(hs_ref_ord2[1] - expected_usp4_adj) == 0
    assert hs_ref_ord2.unrefine() == 1 + 10 * t + 35 * t**2
    assert hs_ref_rat.truncate(2) == hs_ref_ord2

    molien_ref_triv = 1 / (
        (1 - yf0 * t) * (1 - t / yf0) * (1 - yf1 * t) * (1 - t / yf1)
    )
    hs_ref_dc_rat = mq.free_hypers_hilbert_series(
        2, order=None, refined=True, double_charge=True
    )
    assert sp.cancel(hs_ref_dc_rat.expr - molien_ref_triv) == 0

    # 3. SeriesResult.convolve_free_hypers across polynomial, rational, and dc
    sr_a1 = mq.SeriesResult(
        1
        + (z0 + 1 + 1 / z0) * t
        + (z0**2 + z0 + 1 + 1 / z0 + 1 / z0**2) * t**2,
        grading_var=t,
        fugacities=(z0,),
        node_fugacities={0: (z0,)},
        order=2,
        branch="coulomb",
    )
    assert sr_a1.convolve_free_hypers(0) is sr_a1

    conv_ref = sr_a1.convolve_free_hypers(2, quotient=2)
    assert conv_ref.branch == "coulomb"
    assert conv_ref.order == 2
    assert conv_ref.fugacities == (z0,)
    assert conv_ref.node_fugacities == {0: (z0,)}
    assert sp.expand(conv_ref[1] - (z0 + 1 / z0 + 11)) == 0
    assert (
        sp.expand(conv_ref[2] - (z0**2 + 11 * z0 + 46 + 11 / z0 + 1 / z0**2))
        == 0
    )
    assert conv_ref.unrefine() == 1 + 13 * t + 70 * t**2

    sr_a1_rat = mq.SeriesResult((1 + t) / (1 - t) ** 2, grading_var=t)
    conv_rat = sr_a1_rat.convolve_free_hypers(2, quotient=2)
    assert conv_rat.order is None
    expected_conv_rat = (
        (1 + t) / (1 - t) ** 2 * (1 + 6 * t + t**2) / (1 - t) ** 4
    )
    assert sp.cancel(conv_rat.expr - expected_conv_rat) == 0
    assert conv_rat.convolve_free_hypers(0, order=2) is conv_rat
    assert sr_a1_rat.convolve_free_hypers(2, quotient=2, order=2) == (
        1 + 13 * t + 70 * t**2
    )

    sr_dc = mq.SeriesResult(1 + 3 * t**2, order=2, double_charge=True)
    conv_dc = sr_dc.convolve_free_hypers(1)
    assert conv_dc.double_charge is True
    assert conv_dc.order == 2
    assert conv_dc == mq.SeriesResult(
        1 + 2 * t + 6 * t**2, order=2, double_charge=True
    )
    sr_dc_q = mq.Quiver("(1)-[2]").coulomb_hs(order=2, double_charge=True)
    conv_dc_4 = sr_dc_q.convolve_free_hypers(1, order=4)
    assert conv_dc_4.order == 4
    assert conv_dc_4 == mq.SeriesResult(
        1 + 2 * t + 6 * t**2 + 10 * t**3 + 19 * t**4,
        order=4,
        double_charge=True,
    )

    # 4. Strict TypeError and ValueError validation with explicit match=
    bad_bool: typing.Any = True
    bad_float: typing.Any = 1.5
    for bad_h in (bad_bool, bad_float):
        with pytest.raises(TypeError, match="n_hypers must be an integer"):
            mq.free_hypers_hilbert_series(bad_h)
        with pytest.raises(TypeError, match="n_hypers must be an integer"):
            sr_a1.convolve_free_hypers(bad_h)

    with pytest.raises(ValueError, match="n_hypers must be non-negative"):
        mq.free_hypers_hilbert_series(-1)
    with pytest.raises(ValueError, match="n_hypers must be non-negative"):
        sr_a1.convolve_free_hypers(-2)

    with pytest.raises(
        TypeError, match="order must be a non-negative real number"
    ):
        mq.free_hypers_hilbert_series(2, order=bad_bool)
    with pytest.raises(
        TypeError, match="order must be a non-negative real number"
    ):
        sr_a1.convolve_free_hypers(2, order=bad_bool)

    with pytest.raises(ValueError, match="order must be non-negative"):
        mq.free_hypers_hilbert_series(2, order=-1)
    with pytest.raises(ValueError, match="order must be non-negative"):
        sr_a1.convolve_free_hypers(2, order=-0.5)

    with pytest.raises(TypeError, match="cannot be a bool"):
        mq.free_hypers_hilbert_series(2, quotient=bad_bool)
    with pytest.raises(TypeError, match="cannot be a bool"):
        sr_a1.convolve_free_hypers(2, quotient=bad_bool)

    with pytest.raises(ValueError, match="must be >= 1"):
        mq.free_hypers_hilbert_series(2, quotient=0)
    with pytest.raises(ValueError, match="must be >= 1"):
        mq.free_hypers_hilbert_series(2, quotient=(2, 0))
    with pytest.raises(ValueError, match="exact keys"):
        mq.free_hypers_hilbert_series(2, quotient={"orders": (2,)})
    with pytest.raises(ValueError, match=">= 2"):
        mq.free_hypers_hilbert_series(
            1, quotient={"orders": (1,), "charges": ((0,),)}
        )
    with pytest.raises(ValueError, match="must match hypermultiplet count"):
        mq.free_hypers_hilbert_series(
            2, quotient={"orders": (2,), "charges": ((1,),)}
        )
    with pytest.raises(ValueError, match=r"len\(orders\)"):
        mq.free_hypers_hilbert_series(
            2, quotient={"orders": (2, 3), "charges": ((1,), (1,))}
        )
    with pytest.raises(TypeError, match="Unsupported free-sector quotient"):
        mq.free_hypers_hilbert_series(2, quotient="Z2")
    with pytest.raises(TypeError, match="grading_var"):
        mq.free_hypers_hilbert_series(2, grading_var="")
