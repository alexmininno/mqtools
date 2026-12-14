"""Tests for SeriesResult, plethystic operators, integration, and HWG functions.

Covers SeriesResult arithmetic, display, SymPy interoperability, selective
refinement and unrefinement, plethystic operators (PE, PL, PEF, PLF,
PolySeries), continuous Haar/Weyl and finite-group Molien integration, Highest
Weight Generating functions, and character decomposition utilities.
"""

from __future__ import annotations

import inspect
import math
import time

import pytest
import sympy as sp

import mqtools as mq
from mqtools.hilbert_series import result as res_mod
from mqtools.hilbert_series.utils import plethystics as pl_mod
from mqtools.hilbert_series.utils.plethystics import PolySeries


def test_series_result_core_display_and_sympy_interop() -> None:
    """Verify SeriesResult display, indexing, coeff, subs, and SymPy ops."""
    assert "simple-root" not in inspect.getsource(res_mod)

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
    assert sr_f != sr_dc
    assert len({sr_f, sr_dc}) == 2

    z1 = sp.Symbol("z1", positive=True)
    z_1 = sp.Symbol("z_1", positive=True)
    sr_z1 = mq.SeriesResult(1 + z1 * t_pos)
    sr_z_1 = mq.SeriesResult(1 + z_1 * t_pos)
    assert sr_z1 == sr_z_1
    assert hash(sr_z1) == hash(sr_z_1)
    assert len({sr_z1, sr_z_1}) == 1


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
    """Verify SeriesResult.decompose() survives to_dict and from_dict."""
    hs = mq.hilbert_series_coulomb_branch(mq.t_su(3), order=2, refined=True)
    dec = hs.decompose("A2")
    payload = dec.to_dict()
    restored = mq.SeriesResult.from_dict(payload)
    assert restored == dec
    assert restored.algebra == "A2"
    assert restored.decompositions is not None
    assert restored.unrefine() == hs.unrefine()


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
    assert hs_part.unrefine() == q.coulomb_hs(
        order=1, refined=False, decoupling_node=center
    )


def test_higgs_branch_series_result_and_selective_refinement() -> None:
    """Verify Higgs SeriesResult selective refinement and custom fugacities."""
    q = mq.Quiver.from_string("[2] - 1 - [2]")

    hs_hb_all = q.higgs_hs(order=2, refined=True)
    assert isinstance(hs_hb_all, mq.SeriesResult)
    assert hs_hb_all.branch == "higgs"
    assert set(hs_hb_all.node_fugacities.keys()) == {0, 2}

    hs_hb_un = q.higgs_hs(order=2, refined=False)
    assert isinstance(hs_hb_un, mq.SeriesResult)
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
    assert hs_hb_custom.unrefine() == hs_hb_un


def test_wreathed_orthosymplectic_refinement_and_coulomb_helpers() -> None:
    """Verify wreathed orbit refinement, discrete w fugacity, and helpers."""
    q_wr = mq.Quiver.from_string("1 - [2] - 1")
    hs_wr_all = q_wr.wreathed_hs(order=2, refined=True, decoupling_node=False)
    hs_wr_orb = q_wr.wreathed_hs(order=2, refined=[0, 2], decoupling_node=False)
    assert isinstance(hs_wr_all, mq.SeriesResult)
    assert hs_wr_all == hs_wr_orb
    assert hs_wr_all.unrefine() == q_wr.wreathed_hs(
        order=2, refined=False, decoupling_node=False
    )

    q_osp = mq.Quiver.from_string("SO(2) - [USp(2)]")
    hs_osp_w = q_osp.coulomb_hs(order=2, refined="w")
    hs_osp_unref = q_osp.coulomb_hs(order=2, refined=False)
    assert isinstance(hs_osp_w, mq.SeriesResult)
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

    fluxes = list(mq.generate_fluxes(2, 1))
    assert (0, 0) in fluxes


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

    for doc_str in (
        pl_mod.plf.__doc__ or "",
        PolySeries._fermionic_log.__doc__ or "",
    ):
        assert "(-1)^(k-1)" not in doc_str
        assert "(-1)**(k-1)" not in doc_str
        assert "h(k)" in doc_str
    assert "h(k) / k" in (pl_mod.plf.__doc__ or "")

    t = sp.Symbol("t", positive=True)
    assert mq.plf(1 + t, order=6).expr == t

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
    with pytest.raises(MemoryError) as exc_floor:
        ps_floor.check_memory()
    assert "min_free_gb" in str(exc_floor.value)
    assert "--mem_limit" not in str(exc_floor.value)

    ps_terms = PolySeries([{(): 1, (1,): 1}], order=0, max_terms=1)
    with pytest.raises(MemoryError) as exc_info:
        ps_terms.check_memory()
    assert len(exc_info.value.args) == 1
    assert "max_terms" in str(exc_info.value)
    assert "--mem_limit" not in str(exc_info.value)


def test_integrate_continuous_abelian_and_non_abelian_groups() -> None:
    """Verify SeriesResult.integrate across continuous and discrete groups."""
    t = sp.Symbol("t", positive=True)
    z = sp.Symbol("z_1", positive=True)
    x = sp.Symbol("x_1", positive=True)

    free_u1 = mq.pe((z + 1 / z) * t, order=4)
    u1_inv = free_u1.integrate("U1", "z_1")
    assert u1_inv.to_list(order=4) == [1, 0, 1, 0, 1]

    ch_adj = mq.adjoint_character("A1", [x])
    adj_pe = mq.pe(ch_adj.expr * t, order=3)
    su2_vec = adj_pe.integrate("SU2", [x], vector_factor=True)
    assert isinstance(su2_vec, mq.SeriesResult)
    assert su2_vec[0] == 1

    adj_pe_dc = mq.SeriesResult(
        mq.pe(ch_adj.expr * t**2, order=4).expr,
        order=4,
        double_charge=True,
    )
    su2_vec_dc = adj_pe_dc.integrate("SU2", [x], vector_factor=True)
    assert su2_vec_dc[0] == 1
    assert su2_vec_dc[2] == su2_vec[1]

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
    assert res_e6[0] == 1
    assert elapsed < 5.0


def test_integration_representation_validation_and_large_denominators() -> None:
    """Verify representation mode validation and large rational denominators."""
    assert '"Dn"' not in (mq.SeriesResult.integrate.__doc__ or "")
    c2 = mq.pe("(z_1 + z_2) * t", order=2)
    with pytest.raises(ValueError, match="representation"):
        c2.integrate("BD2", fugacities="z_1, z_2", representation="bogus")

    t, z = mq.symbols("t z")
    denom = 20003
    inv_s = mq.SeriesResult(
        1 + sp.Rational(1, denom) * (z + 1 / z) * t, order=1
    )
    proj = inv_s.integrate("U(1)", fugacities=[z])
    assert proj[0] == 1


def test_haar_measure_manual_molien_weyl_and_permutation_projections() -> None:
    """Verify haar_measure, get_dynkin, manual Molien-Weyl, and S3/Alt3."""
    t = mq.var("t")

    h_su3, z_su3 = mq.haar_measure("SU(3)", fugacity_prefix="z")
    assert isinstance(h_su3, mq.SeriesResult)
    assert len(z_su3) == 2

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
    assert hs_manual.unrefine() == hs_kernel.unrefine()

    x1_s, x2_s, x3_s = mq.symbols("x1 x2 x3")
    free_c3 = mq.pe((x1_s + x2_s + x3_s) * t, order=4)
    inv_s3 = free_c3.integrate("S3", [x1_s, x2_s, x3_s])
    sign_s3 = free_c3.integrate("S3", [x1_s, x2_s, x3_s], irrep_chi=[1, -1, 1])
    inv_alt3 = free_c3.integrate("Alt3", [x1_s, x2_s, x3_s])
    assert inv_s3.to_list(order=4) == [1, 1, 2, 3, 4]
    assert sign_s3.to_list(order=4) == [0, 0, 0, 1, 1]
    assert inv_alt3 == inv_s3 + sign_s3

    chi_su2_su4 = mq.higgs_bifundamental_character("SU(2)", "SU(4)", "z", 1)
    chi_adj_su2 = mq.adjoint_character("SU(2)", "z")
    hs_su2_sqcd = (chi_su2_sqcd := chi_su2_su4.pe(order=4)).integrate(
        "SU(2)", fugacities="z_1", vector_factor=True, vector_power=2
    )
    hs_su2_explicit = (
        (chi_su2_sqcd * (-chi_adj_su2).pe(order=4, degree=2))
        .expand(order=4)
        .integrate("SU(2)", fugacities="z_1")
    )
    assert hs_su2_sqcd == hs_su2_explicit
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

    collected = hs_su2.collect()
    assert isinstance(collected, mq.SeriesResult)
    assert collected.to_latex() != ""
    assert collected.to_mathematica() != ""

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
