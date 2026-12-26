"""Tests for Weyl characters, Haar measures, branching, and symmetry ID."""

from __future__ import annotations

import builtins
import math
import os
import time
from pathlib import Path

import numpy as np
import pytest
import sympy as sp

import mqtools as mq
from mqtools.liealgebras.branching_rules import BranchingEngine


def test_weyl_characters_fundamental_weight_basis_and_validation() -> None:
    """Verify Weyl character evaluation, `highest_weights_from`, and guards."""
    chi_fund = mq.irrep_character("SU(3)", "3")
    chi_adj = mq.adjoint_character("SU(3)")
    z1_def, z2_def = chi_adj.fugacities
    assert chi_fund.subs({z1_def: 1, z2_def: 1}) == 3
    assert chi_adj.subs({z1_def: 1, z2_def: 1}) == 8
    exp_su3_adj = (
        z1_def * z2_def
        + z1_def**2 / z2_def
        + z2_def**2 / z1_def
        + 2
        + z2_def / z1_def**2
        + z1_def / z2_def**2
        + 1 / (z1_def * z2_def)
    )
    assert sp.expand(chi_adj.expr - exp_su3_adj) == 0

    rep_su2 = mq.Representation("SU(2)", "3")
    chi_a1_adj = mq.adjoint_character("A1")
    [z_a1] = chi_a1_adj.fugacities
    exp_a1_adj = z_a1**2 + 1 + 1 / z_a1**2
    assert sp.expand(chi_a1_adj.expr - exp_a1_adj) == 0
    assert sp.expand(rep_su2.character().expr - exp_a1_adj) == 0

    y1, y2 = sp.symbols("y1 y2")
    rep_fund = mq.irrep("A2", (1, 0))
    manual = sum(
        mult * (y1 ** mu[0]) * (y2 ** mu[1])
        for mu, mult in rep_fund.weights.items()
    )
    chi_ref = mq.irrep_character("A2", (1, 0), [y1, y2]).expr
    assert sp.expand(manual - chi_ref) == 0

    sum_char = (
        mq.irrep_character("A2", (1, 0), [y1, y2]).expr
        + mq.irrep_character("A2", (1, 1), [y1, y2]).expr
    )
    hws = mq.highest_weights_from(sum_char, [y1, y2], "A2")
    assert {tuple(w) for w in hws} == {(1, 0), (1, 1)}

    with pytest.raises(ValueError, match="non-negative"):
        mq.irrep_character("A2", (-1, 0))
    with pytest.raises(ValueError, match="non-negative"):
        mq.decompose_irrep("E6", "D5", (-1, 0, 0, 0, 0, 0))
    with pytest.raises(ValueError, match="expected 2 Dynkin labels"):
        mq.irrep_character("A2", (1,))

    q = sp.Symbol("q")
    chi_u1 = mq.irrep_character("A2 + U1", ((1, 0), (-2,)), [y1, y2, q])
    assert sp.expand(chi_u1.expr - (y1 + y2 / y1 + 1 / y2) / q**2) == 0


def test_star_product_direct_evaluation() -> None:
    """Verify `mq.star_product` on symbols, string prefixes, and matrices."""
    assert mq.star_product([]) == []

    x1, x2 = sp.symbols("x1 x2")
    weight_rows = [(1, 0), (-1, 1), (0, -1)]
    monomials = mq.star_product(weight_rows, [x1, x2])
    assert monomials == [x1, x2 / x1, 1 / x2]
    chi_a2 = mq.irrep_character("A2", (1, 0), [x1, x2]).expr
    assert sp.expand(sum(monomials) - chi_a2) == 0

    prefixed = mq.star_product([(2, -1)], "u")
    f_map = {s: (x1 if "1" in s.name else x2) for s in prefixed[0].free_symbols}
    assert sp.expand(prefixed[0].subs(f_map) - x1**2 / x2) == 0

    default_fugs = mq.star_product([(1, 2)])
    assert len(default_fugs) == 1
    subs_two = dict.fromkeys(default_fugs[0].free_symbols, 2)
    assert default_fugs[0].subs(subs_two) == 8

    rat_rows = [(sp.Rational(1, 2),), (-sp.Rational(1, 2),)]
    single_var = mq.star_product(rat_rows, x1)
    assert single_var == [x1 ** sp.Rational(1, 2), x1 ** (-sp.Rational(1, 2))]


def test_find_fugacity_mapping_direct_isomorphisms() -> None:
    """Verify `mq.find_fugacity_mapping` recovers isomorphic transformations."""
    x1, x2 = sp.symbols("x1 x2", positive=True)
    y1, y2 = sp.symbols("y1 y2", positive=True)

    target_a2 = mq.adjoint_character("A2", [y1, y2])
    source_id = mq.adjoint_character("A2", [x1, x2])
    map_id = mq.find_fugacity_mapping(source_id, [x1, x2], target_a2, [y1, y2])
    assert map_id == {x1: y1, x2: y2}

    # Simultaneous SL(2, Z) Weyl + outer-automorphism fugacity transformation
    source_perm = sp.expand(
        target_a2.expr.subs({y1: x1 * x2, y2: 1 / x1}, simultaneous=True)
    )
    map_perm = mq.find_fugacity_mapping(
        source_perm, [x1, x2], target_a2.expr, [y1, y2]
    )
    assert map_perm is not None
    assert sp.expand(source_perm.subs(map_perm) - target_a2.expr) == 0

    # Non-isomorphic characters (B2 vs A2) return None
    source_b2 = mq.adjoint_character("B2", [x1, x2]).expr
    assert (
        mq.find_fugacity_mapping(source_b2, [x1, x2], target_a2.expr, [y1, y2])
        is None
    )


def test_haar_measure_variants_and_direct_sums() -> None:
    """Verify `haar_measure` for two-arg families, `RootSpace`, and sums."""
    m_su3_two, v_su3_two = mq.haar_measure("SU", 3)
    m_su3_one, v_su3_one = mq.haar_measure("SU(3)")
    assert v_su3_two == v_su3_one and len(v_su3_two) == 2
    z1, z2 = v_su3_one
    exp_su3_haar = (1 - z1**2 / z2) * (1 - z2**2 / z1) * (1 - z1 * z2)
    assert sp.expand(m_su3_one.expr - exp_su3_haar) == 0
    assert sp.expand(m_su3_two.expr - exp_su3_haar) == 0
    chi3 = mq.irrep_character("SU(3)", "3", [z1, z2]).expr
    chi3b = mq.irrep_character("SU(3)", "3bar", [z1, z2]).expr
    assert mq.integrate_series(chi3 * chi3b, "SU(3)", [z1, z2]) == 1
    assert mq.integrate_series(chi3 * chi3, "SU(3)", [z1, z2]) == 0

    m_su1, v_su1 = mq.haar_measure("SU", 1)
    assert v_su1 == [] and m_su1.expr == 1

    m_u3, v_u3 = mq.haar_measure("U", 3)
    assert len(v_u3) == 3 and m_u3.expr != 1
    assert mq.integrate_series(1, "U(3)", v_u3) == 1

    m_rs_a2, v_rs_a2 = mq.haar_measure(mq.RootSpace("A2"))
    assert len(v_rs_a2) == 2
    assert sp.expand(m_rs_a2.expr - m_su3_one.expr) == 0

    rs_e6_sl = mq.RootSpace("E6", slansky=True)
    m_rs_sl, _ = mq.haar_measure(rs_e6_sl)
    m_str_sl, _ = mq.haar_measure("E6", slansky=True)
    assert sp.expand(m_rs_sl.expr - m_str_sl.expr) == 0

    m_comp, v_comp = mq.haar_measure(mq.RootSpace("A2 + U1"))
    assert len(v_comp) == 3
    assert sp.expand(m_comp.expr - m_su3_one.expr) == 0

    for fam, rk, single in [
        ("A", 2, "A2"),
        ("B", 2, "B2"),
        ("C", 2, "C2"),
        ("D", 4, "D4"),
        ("G", 2, "G2"),
        ("F", 4, "F4"),
        ("E", 6, "E6"),
    ]:
        m_two, v_two = mq.haar_measure(fam, rk)
        m_one, v_one = mq.haar_measure(single)
        assert v_two == v_one
        assert sp.expand(m_two.expr - m_one.expr) == 0

    for bare in ("SU", "U", "SO", "USp", "A", "D", "E"):
        with pytest.raises(ValueError, match="Explicit integer 'rank'"):
            mq.haar_measure(bare)


@pytest.mark.slow
def test_maximal_subalgebras_rs_classification_and_no_d2() -> None:
    """Verify maximal R/S subalgebra classification and `D2 -> A1 + A1`."""
    assert "C2" not in mq.get_subalgebras("A9", include_types="S")
    assert "C3" not in mq.get_subalgebras("A20", include_types="S")
    assert "C4" not in mq.get_subalgebras("A35", include_types="S")

    f4_details = [
        (d["target"], d["type"])
        for d in mq.get_subalgebras("F4", include_details=True)
    ]
    assert ("B4", "R") in f4_details
    assert ("B4", "S") not in f4_details
    assert ("A1 + C3", "R") in f4_details
    assert ("A1 + C3", "S") not in f4_details
    assert "A1 + A1 + A1 + A1" not in mq.get_subalgebras(
        "D4", include_types="S"
    )
    assert "A1 + A1 + A1 + A1" in mq.get_subalgebras("D4", include_types="R")
    assert "A3 + C2" not in mq.get_subalgebras("B5", include_types="S")
    assert "A1 + A1" not in mq.get_subalgebras("C2", include_types="S")

    c36_s = mq.get_subalgebras("C36", include_types="S")
    d36_s = mq.get_subalgebras("D36", include_types="S")
    assert "C9 + D2" not in c36_s and "A1 + A1 + C9" in c36_s
    assert "D2 + D9" not in d36_s and "A1 + A1 + D9" in d36_s

    c36_fund = mq.irrep("C36", (1,) + (0,) * 35)
    assert dict(
        c36_fund.branch_to("A1 + A1 + C9", embedding_type="S")
    ) == {((1,), (1,), (1,) + (0,) * 8): 1}
    d36_fund = mq.irrep("D36", (1,) + (0,) * 35)
    assert dict(
        d36_fund.branch_to("A1 + A1 + D9", embedding_type="S")
    ) == {((1,), (1,), (1,) + (0,) * 8): 1}


def test_subalgebra_sorting_projections_levi_u1_and_cache_warning(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Verify subalgebra sorting, S-dedup, Levi `U(1)` rows, and cache warning.

    Args:
        monkeypatch (pytest.MonkeyPatch): Pytest monkeypatch fixture.
        tmp_path (Path): Temporary directory fixture.
    """
    subs = mq.get_subalgebras("E6")
    assert isinstance(subs, list) and len(subs) > 0
    subs_detail = mq.get_subalgebras("E6", include_details=True)
    assert isinstance(subs_detail, list) and "target" in subs_detail[0]

    for alg in ("E6", "D4", "F4", "G2", "A2 + A2 + U1"):
        names = mq.get_subalgebras(alg)
        assert names == sorted(names)

    with pytest.raises(ValueError, match="embedding_type"):
        mq.projection_matrix("E6", "A2", embedding_type="BOGUS")
    with pytest.raises(ValueError, match="Unrecognized embedding_type"):
        mq.get_subalgebras("E6", include_types="BOGUS")

    rs_subs = mq.get_subalgebras("E6", include_types="RS")
    assert "D5 + U1" in rs_subs and "F4" in rs_subs

    for emb_t, pat in (
        ("S", "topologically unreachable"),
        ("D", "topologically unreachable"),
        ("non-semisimple", "has no 'U1' factor"),
    ):
        with pytest.raises(ValueError, match=pat):
            mq.projection_matrix("A2", "A2", embedding_type=emb_t)

    r_mats = mq.projection_matrix(
        "E6", "A2", embedding_type="R", return_all=True
    )
    assert len(r_mats) >= 1

    t0 = time.monotonic()
    s_e6_a1 = mq.projection_matrix(
        "E6", "A1", embedding_type="S", return_all=True
    )
    s_e8_a1 = mq.projection_matrix(
        "E8", "A1", embedding_type="S", return_all=True
    )
    assert time.monotonic() - t0 < 10.0
    assert len(s_e6_a1) == 3
    assert len(s_e8_a1) == 6
    for p_mat in s_e6_a1:
        b78 = mq.decompose_irrep_by_projection(
            mq.irrep("E6", "78"), mq.RootSpace("A1"), p_mat
        )
        assert b78.get((0,), 0) == 0

    rep_a2 = mq.irrep("A2", (1, 0))
    with pytest.raises(ValueError, match="Expected projection_matrix of shape"):
        mq.decompose_irrep_by_projection(
            rep_a2, mq.RootSpace("A1"), np.zeros((1, 3), dtype=int)
        )

    for alg, exp_min in (
        ("A1", 1),
        ("E6", 4),
        ("F4", 3),
        ("G2", 2),
        ("A12", 6),
    ):
        cm = mq.RootSpace(alg).cartan_matrix
        levi_u1 = mq.get_subalgebras(
            alg, include_types="non-semisimple", include_details=True
        )
        assert len(levi_u1) >= exp_min
        for entry in levi_u1:
            assert "U1" in entry["target"]
            u1_row = entry["projection"][-1, :]
            assert math.gcd(*(int(x) for x in u1_row)) == 1
            assert int(np.count_nonzero(cm @ u1_row)) == 1

    assert mq.get_subalgebras("A5", include_types="S") == [
        "A1 + A2",
        "A2",
        "A3",
        "C3",
    ]
    r6 = mq.irrep("A5", "fundamental")
    assert dict(r6.branch_to("A2", embedding_type="S")) == {(0, 2): 1}
    assert dict(r6.branch_to("A3", embedding_type="S")) == {(0, 1, 0): 1}
    assert dict(r6.branch_to("C3", embedding_type="S")) == {(1, 0, 0): 1}
    assert dict(r6.branch_to("A1 + A2", embedding_type="S")) == {
        ((1,), (1, 0)): 1
    }

    orig_exists = os.path.exists
    orig_open = builtins.open
    bad_json = tmp_path / "corrupt_cache.json"
    bad_json.write_text("{corrupt_json:", encoding="utf-8")

    with monkeypatch.context() as mp:
        mp.setattr(BranchingEngine, "_branching_cache", None)
        mp.setattr(
            os.path,
            "exists",
            lambda p: True
            if str(p).endswith("branching_cache.json")
            else orig_exists(p),
        )
        mp.setattr(
            builtins,
            "open",
            lambda p, *a, **kw: orig_open(bad_json, *a, **kw)
            if str(p).endswith("branching_cache.json")
            else orig_open(p, *a, **kw),
        )
        with pytest.warns(mq.MqtoolsWarning, match=r"branching_cache\.json"):
            subs_g2 = mq.get_subalgebras("G2")
        assert "A2" in subs_g2


def test_branching_rules_fluent_apis_and_special_embeddings() -> None:
    r"""Verify `decompose_irrep`, fluent branching APIs, and S-embeddings."""
    branched = mq.decompose_irrep("SU(3)", "A1+U1", "3")
    assert isinstance(branched, mq.RepSum)
    assert branched.total_dimension == 3
    assert branched[((1,), (-1,))] == 1
    assert branched[(1, -1)] == 1

    r27 = mq.irrep("E6", "27")
    b_27 = r27.branch_to("D5+U1")
    assert isinstance(b_27, mq.RepSum) and b_27.total_dimension == 27
    assert r27.branch_to("A2 + A2 + A2", embedding_type="R").names == [
        r"(1, \overline{3}, \overline{3})",
        r"(\overline{3}, 3, 1)",
        "(3, 1, 3)",
    ]
    assert r27.branch_to("A2 + G2", embedding_type="S").names == [
        "(3, 7)",
        r"(\overline{6}, 1)",
    ]

    u1_rs = mq.parse_algebra("U1")
    assert u1_rs.algebra == "U1" and u1_rs.rank == 1

    g2_b = mq.parse_algebra("G2", slansky=False)
    g2_s = mq.parse_algebra("G2", slansky=True)
    assert g2_b.orthogonal_simple_roots.shape == (2, 3)
    assert g2_s.orthogonal_simple_roots.shape == (2, 3)
    assert len(mq.lowest_orbit("E7")) == 56
    assert len(mq.lowest_orbit("E8")) == 240
    assert len(mq.lowest_orbit("E7", slansky=True)) == 56

    e6 = mq.parse_algebra("E6")
    assert e6.irrep("27") == r27
    assert "F4" in e6.subalgebras(include_types="S")
    assert "D5 + U1" in e6.subalgebras(include_types="non-semisimple")
    assert e6.projection_matrix("F4", embedding_type="S").shape == (4, 6)
    assert dict(e6.decompose_irrep("F4", r27, embedding_type="S")) == {
        (0, 0, 0, 1): 1,
        (0, 0, 0, 0): 1,
    }

    hw_3 = mq.resolve_representation("A2", "3")
    hw_3bar = hw_3.conjugate
    assert hw_3.dimension == 3 and hw_3.is_complex is True
    assert hw_3.conjugate_weight == (0, 1)
    assert hw_3.weight_multiplicity((1, 0)) == 1
    assert sum(hw_3.weights.values()) == 3
    assert len(hw_3.orthogonal_weights) == 3
    prod_hw = hw_3 * hw_3bar
    assert prod_hw.dimension == 9 and set(prod_hw.names) == {"8", "1"}
    assert len(hw_3 * 2) == 4
    assert hw_3.branch_to("A1", embedding_type="R").dimension == 3

    comp_alg = "A2 + A1 + U1"
    rep_q = mq.irrep(comp_alg, ((1, 0), (1,), (1,)))
    rep_qbar = rep_q.conjugate
    assert rep_q.dimension == 6
    assert rep_qbar.highest_weight == (0, 1, 1, -1)
    comp_prod = rep_q * rep_qbar
    assert comp_prod.dimension == 36 and comp_prod.conjugate == comp_prod

    b_e6_b = mq.decompose_irrep(
        "E6", "D5 + U1", (1, 0, 0, 0, 0, 0), slansky=False
    )
    b_e6_s = mq.decompose_irrep(
        "E6", "D5 + U1", (1, 0, 0, 0, 0, 0), slansky=True
    )
    assert b_e6_b.dimension == b_e6_s.dimension == 27

    assert len(mq.projection_matrix("D4", "B3", return_all=True)) == 3
    assert (
        len(
            mq.projection_matrix(
                "A1 + A1 + A1",
                "A1 + A1",
                embedding_type="D",
                return_all=True,
            )
        )
        == 3
    )

    assert dict(r27.branch_to("SO(10)")) == {
        (0, 0, 0, 0, 1): 1,
        (1, 0, 0, 0, 0): 1,
        (0, 0, 0, 0, 0): 1,
    }
    assert dict(r27.branch_to("SU(5)")) == {
        (0, 1, 0, 0): 1,
        (1, 0, 0, 0): 1,
        (0, 0, 0, 1): 2,
        (0, 0, 0, 0): 2,
    }
    assert r27.branch_to("D5 + U1").branch_to("A4 + U1 + U1").dimension == 27
    assert dict(
        mq.irrep("D7", "fundamental").branch_to("G2", embedding_type="S")
    ) == {(0, 1): 1}


@pytest.mark.slow
def test_high_rank_special_subalgebra_embeddings() -> None:
    """Verify irreducible branching across high-rank special S-embeddings."""
    for src_alg, tgt_alg, exp_decomp in (
        ("A26", "E6", {(1, 0, 0, 0, 0, 0): 1}),
        ("C28", "E7", {(0, 0, 0, 0, 0, 0, 1): 1}),
        ("D12", "A1 + A1 + A3", {((1,), (1,), (0, 1, 0)): 1}),
        ("B17", "B3 + C2", {((1, 0, 0), (0, 1)): 1}),
        ("A34", "A6 + A4", {((1, 0, 0, 0, 0, 0), (1, 0, 0, 0)): 1}),
    ):
        branched = mq.irrep(src_alg, "fundamental").branch_to(
            tgt_alg, embedding_type="S"
        )
        assert dict(branched) == exp_decomp


def test_identify_algebra_basic_and_input_validation() -> None:
    """Verify `identify_algebra` basic matching, Depth-3 `D4`, and guards."""
    x, t = sp.symbols("x t")
    series = 1 + (x**2 + 1 + 1 / x**2) * t**2
    m_a1 = mq.identify_algebra(series)
    assert isinstance(m_a1, mq.AlgebraMatch) and m_a1["algebra"] == "A1"
    [y1] = m_a1.target_fugacities
    assert (
        sp.expand(
            m_a1.rewrite(series).expr - (1 + (y1**2 + 1 + 1 / y1**2) * t**2)
        )
        == 0
    )
    assert "$" in m_a1._repr_latex_() and "<div" in m_a1._repr_html_()

    with pytest.raises(ValueError, match="Empty expression"):
        mq.identify_algebra("")
    with pytest.raises(ValueError, match="Invalid symbolic expression"):
        mq.identify_algebra("x + * /")
    with pytest.raises(TypeError, match="expects a SymPy expression"):
        mq.identify_algebra({"a": 1})

    sr_deg_map = mq.SeriesResult({0: 1, 1: 14}, order=1)
    assert sr_deg_map[0] == 1 and sr_deg_map[1] == 14
    assert sr_deg_map.identify_algebra() is None
    with pytest.raises(TypeError, match="Unrecognized dictionary"):
        mq.SeriesResult({"invalid_key": 42})

    z1, z2, w = sp.symbols("z1 z2 w")
    assert mq.identify_algebra(z1**5 + 1, [z1], depth=3) is None
    assert mq.identify_algebra(z1**5 + 1, [z1], depth=3, return_all=True) == []
    assert mq.identify_algebra(1 + 999 * w, [w], orthosymplectic=True) is None

    # Depth-3 term-count relaxation on D4 -> A2
    d4_on_a2 = mq.irrep("D4", mq.adjoint_highest_weight("D4")).branch_to("A2")
    ch_d4_a2 = sp.expand(
        sum(
            m * mq.irrep_character("A2", hw, [z1, z2]).expr
            for hw, m in d4_on_a2.items()
        )
    )
    m_d4 = mq.identify_algebra(ch_d4_a2, [z1, z2], depth=3)
    assert isinstance(m_d4, mq.AlgebraMatch)
    assert m_d4.algebra == "D4" and m_d4.manifest_algebra == "A2"


def test_identify_algebra_depth3_exceptional_inequivalent_embeddings() -> None:
    """Verify Depth-2 cutoff and inequivalent `E_7`/`E_8 -> A_1` embeddings."""
    z1 = sp.Symbol("z1")
    e7_adj = mq.irrep("E7", mq.adjoint_highest_weight("E7"))
    b0 = e7_adj.branch_to("A1", embedding_type="S", embedding_index=0)
    b1 = e7_adj.branch_to("A1", embedding_type="S", embedding_index=1)
    ch0 = sum(
        m * mq.irrep_character("A1", hw, [z1]).expr for hw, m in b0.items()
    )
    ch1 = sum(
        m * mq.irrep_character("A1", hw, [z1]).expr for hw, m in b1.items()
    )

    assert mq.identify_algebra(ch0, [z1], depth=2) is None
    assert mq.identify_algebra(ch1, [z1], depth=2) is None

    m0 = mq.identify_algebra(ch0, [z1], depth=3)
    m1 = mq.identify_algebra(ch1, [z1], depth=3)
    assert isinstance(m0, mq.AlgebraMatch) and m0.depth == 3
    assert isinstance(m1, mq.AlgebraMatch) and m1.depth == 3
    assert m0.algebra == "E7" and m0.manifest_algebra == "A1"
    assert m1.algebra == "E7" and m1.manifest_algebra == "A1"

    e8_adj = mq.irrep("E8", mq.adjoint_highest_weight("E8"))
    for idx in range(3):
        b_e8 = e8_adj.branch_to("A1", embedding_type="S", embedding_index=idx)
        ch_e8 = sum(
            m * mq.irrep_character("A1", hw, [z1]).expr
            for hw, m in b_e8.items()
        )
        m_e8 = mq.identify_algebra(ch_e8, [z1], depth=3)
        assert isinstance(m_e8, mq.AlgebraMatch)
        assert m_e8.algebra == "E8" and m_e8.manifest_algebra == "A1"


@pytest.mark.slow
def test_identify_algebra_depth4_specializations_and_scalar_enumeration() -> (
    None
):
    """Verify Depth-4 non-invertible, fractional, large-dim, and `k=0` ID."""
    t, z1 = sp.symbols("t z1")

    # 1. Non-invertible Depth-4 partial specialization
    sr_d4 = mq.SeriesResult(
        1 + (z1**4 + 3 * z1**2 + 3 + 3 / z1**2 + 1 / z1**4) * t,
        fugacities=[z1],
        order=1,
        double_charge=False,
    )
    m_d4 = sr_d4.identify_algebra(depth=4, warn=False)
    assert isinstance(m_d4, mq.AlgebraMatch) and m_d4.depth == 4
    assert m_d4.forward_map == {}
    assert len(m_d4.inverse_map) == mq.rank_of(m_d4.manifest_algebra)
    adj_cand = mq.adjoint_character(
        m_d4.manifest_algebra, m_d4.target_fugacities
    ).expr
    assert sp.expand(adj_cand.subs(m_d4.inverse_map) - sr_d4[1]) == 0

    for fn in (
        m_d4.rewrite,
        m_d4.decompose,
        m_d4.to_hwg,
        lambda: sr_d4.rewrite_in_fugacities(m_d4),
        lambda: sr_d4.decompose(m_d4),
        lambda: sr_d4.to_hwg(m_d4),
    ):
        with pytest.raises(ValueError, match="non-invertible"):
            fn()

    # 2. Invertible Depth-4 fractional specialization (z1^(1/2))
    sr_inv_d4 = mq.SeriesResult(
        1 + (z1 + 1 + 1 / z1) * t,
        fugacities=[z1],
        order=1,
        double_charge=False,
    )
    assert sr_inv_d4.identify_algebra().algebra == "A1"

    e7_b = mq.irrep("E7", mq.adjoint_highest_weight("E7")).branch_to(
        "A1", embedding_type="S", embedding_index=0
    )
    ch_frac = sp.expand(
        sum(
            mult * mq.irrep_character("A1", hw, [z1 ** sp.Rational(1, 2)]).expr
            for hw, mult in e7_b.items()
        )
    )
    sr_frac = mq.SeriesResult(
        1 + ch_frac * t, fugacities=[z1], order=1, double_charge=False
    )
    m_frac = sr_frac.identify_algebra(depth=4, warn=False)
    assert isinstance(m_frac, mq.AlgebraMatch)
    assert m_frac.algebra == "E7" and m_frac.manifest_algebra == "A1"
    assert z1 in m_frac.forward_map and len(m_frac.inverse_map) == 1
    assert m_frac.decompose().decompositions[1] == dict(e7_b)
    m1_1 = sp.Symbol("m1_1")
    exp_hwg_t1 = (
        m1_1**26
        + m1_1**22
        + m1_1**18
        + m1_1**16
        + m1_1**14
        + 2 * m1_1**10
        + m1_1**6
        + m1_1**2
    )
    assert m_frac.to_hwg()[0] == 1
    assert sp.expand(m_frac.to_hwg()[1] - exp_hwg_t1) == 0

    # 3. Large-dimension float64 relative-tolerance pre-filter on F4
    y = sp.symbols("y1:5")
    adj_f4 = mq.adjoint_character("F4", list(y)).expr
    spec_char = sp.expand(
        adj_f4.subs({y[0]: z1, y[1]: z1, y[2]: z1, y[3]: z1})
    )
    m_f4 = mq.identify_algebra(spec_char, [z1], depth=4, nodes=5, warn=False)
    assert isinstance(m_f4, mq.AlgebraMatch) and m_f4.depth == 4
    assert m_f4.algebra == "F4" and m_f4.manifest_algebra == "F4"
    tgt_f4 = mq.adjoint_character("F4", m_f4.target_fugacities).expr
    assert sp.expand(tgt_f4.subs(m_f4.inverse_map) - spec_char) == 0

    # 4. Unrefined scalar dimension (k == 0) enumeration at Depth 4
    assert mq.identify_algebra(sp.Integer(14), [], depth=3) is None
    with pytest.warns(mq.MqtoolsWarning, match="Depth 4"):
        m14 = mq.identify_algebra(sp.Integer(14), [], depth=4)
    assert isinstance(m14, mq.AlgebraMatch) and m14.depth == 4
    assert m14.algebra == "G2"

    all_8 = mq.identify_algebra(
        sp.Integer(8), [], depth=4, return_all=True, warn=False
    )
    assert isinstance(all_8, list)
    algs_8 = {m.algebra for m in all_8}
    assert "A2" in algs_8 and "A1 + A1 + U1 + U1" in algs_8


def test_series_result_identify_algebra_grading_pl_and_hwg_helpers() -> None:
    r"""Verify `SeriesResult.identify_algebra` R-charge, PL, and HWG methods."""
    t, z1, z2 = sp.symbols("t z1 z2")
    adj1 = z1**2 + 1 + 1 / z1**2
    adj2 = z2**2 + 1 + 1 / z2**2

    # Explicit double_charge=False vs implicit MqtoolsWarning fallback
    s1 = mq.SeriesResult(
        1 + adj1 * t**2, fugacities=[z1], order=2, double_charge=False
    )
    assert s1.identify_algebra() is None

    s1_implicit = mq.SeriesResult(1 + adj1 * t**2, fugacities=[z1], order=2)
    with pytest.warns(mq.MqtoolsWarning, match="doubled R-charge"):
        m_imp = s1_implicit.identify_algebra()
    assert m_imp.algebra == "A1"

    # Explicit power=2 on double_charge=False preserves t^1 currents
    s2 = mq.SeriesResult(
        1
        + adj1 * t
        + (z1**4 + z1**2 + 2 + 1 / z1**2 + 1 / z1**4 + adj2) * t**2,
        fugacities=[z1, z2],
        order=2,
        double_charge=False,
    )
    assert s2.identify_algebra(power=2) is None

    s2_clean = mq.SeriesResult(
        1 + adj1 * t + adj2 * t**2,
        fugacities=[z1, z2],
        order=2,
        double_charge=False,
    )
    m2 = s2_clean.identify_algebra(power=2)
    assert isinstance(m2, mq.AlgebraMatch) and m2.algebra == "A1"
    assert not m2.get("has_free_hypers", False)
    assert m2.get("free_hyper_count", 0) == 0

    # Fractional powers t^(1/3)
    s3 = mq.SeriesResult(
        1 + (z1 + 1 / z1) * t ** sp.Rational(1, 3) + adj1 * t,
        fugacities=[z1],
        order=1,
        double_charge=False,
    )
    assert s3[sp.Rational(1, 3)] == z1 + 1 / z1
    assert s3[sp.Rational(1, 2)] == 0
    m3 = s3.identify_algebra()
    assert isinstance(m3, mq.AlgebraMatch) and m3.algebra == "A1"

    # use_pl=True extraction at power=2 and power=1
    sr_pe = mq.SeriesResult(
        adj1 * t + adj2 * t**2,
        grading_var=t,
        fugacities=[z1, z2],
        order=2,
        double_charge=False,
    ).pe(order=2)
    assert sr_pe.identify_algebra(power=2, use_pl=False) is None
    m_pl2 = sr_pe.identify_algebra(power=2, use_pl=True)
    assert isinstance(m_pl2, mq.AlgebraMatch) and m_pl2.algebra == "A1"

    sr_deg1 = mq.SeriesResult(
        (z1**4 + 1 / z1**4) * t ** sp.Rational(1, 2) + adj2 * t,
        grading_var=t,
        fugacities=[z1, z2],
        order=1,
        double_charge=False,
    ).pe(order=1)
    m_pl1 = sr_deg1.identify_algebra(power=1, use_pl=True)
    assert isinstance(m_pl1, mq.AlgebraMatch) and m_pl1.algebra == "A1"

    # Ugly linear quiver identification and zero-arg AlgebraMatch exports
    q_ugly = mq.Quiver("1 - 1 - 2([4])")
    hs_u_half = q_ugly.coulomb_hs(order=1, refined=True, double_charge=False)
    m_u_half = hs_u_half.identify_algebra(use_pl=True)
    assert m_u_half.algebra == "A1 + U1" and m_u_half["has_free_hypers"] is True

    hs_u_int = q_ugly.coulomb_hs(order=2, refined=True, double_charge=True)
    m_u_int = hs_u_int.identify_algebra(use_pl=True)
    assert m_u_int.algebra == "A1 + U1" and m_u_int["has_free_hypers"] is True

    hs_a2 = mq.Quiver("(1)-(2)-[3]").coulomb_hs(order=3, refined=True)
    m_a2 = hs_a2.identify_algebra()
    dec_a2 = m_a2.decompose()
    hwg_a2 = m_a2.to_hwg()
    assert dec_a2.unrefine() == hs_a2.unrefine()
    assert r"\chi^{A_{2}}_{[1,1]}" in dec_a2.to_latex()
    assert "chi[A2, {1, 1}]" in dec_a2.to_mathematica()
    assert "m_{1,1}" in hwg_a2.to_latex()
    assert "m[1, 1]" in hwg_a2.to_mathematica()
    assert hwg_a2.resum() is None

    # Affine E6 wreathed by Z3: parent algebra vs manifest algebra
    hs_z3 = mq.affine_dynkin_quiver("E6").wreathed_hs(
        "Z3", order=1, refined=True
    )
    m_z3 = hs_z3.identify_algebra(depth=3)
    assert m_z3.algebra == "D4 + U1 + U1"
    assert m_z3.manifest_algebra == "A2"
    assert m_z3.subalgebra == "A2 + U1 + U1"
    assert m_z3.decompose().unrefine() == hs_z3.unrefine()


def test_slansky_algebra_match_hwg_and_branching() -> None:
    """Verify `slansky` on `AlgebraMatch`, `hwg_to_hs`, and branching."""
    t = sp.Symbol("t")
    y = sp.symbols("y1:7")

    hs_e6 = mq.affine_dynkin_quiver("E6").coulomb_hs(order=1, refined=True)
    m = hs_e6.identify_algebra()
    assert isinstance(m, mq.AlgebraMatch)
    assert m.algebra == "E6"
    assert len(m.source_fugacities) == 6
    rw = m.rewrite()
    adj_e6_tgt = mq.adjoint_character("E6", m.target_fugacities).expr
    exp_rw = 1 + adj_e6_tgt * rw.grading_var
    assert sp.expand(rw.expr - exp_rw) == 0
    assert m.rewrite_series() == rw
    assert m.rewrite_in_fugacities() == rw

    hwg_s = m.to_hwg(slansky=True)
    assert str(hwg_s) == "1 + m1_6*t"
    dec_s = m.decompose(slansky=True)
    assert dec_s.decompositions[1] == {(0, 0, 0, 0, 0, 1): 1}

    hs_sl = mq.SeriesResult(
        1
        + mq.irrep_character("E6", (0, 0, 0, 0, 0, 1), y, slansky=True).expr
        * t,
        fugacities=list(y),
        order=1,
    )
    hwg_sl = hs_sl.to_hwg("E6", slansky=True)
    assert hwg_sl.to_hs("E6", fugacities=list(y), order=1) == hs_sl
    assert (
        mq.hwg_to_hs(
            hwg_sl.expr, "E6", fugacities=list(y), order=1, slansky=True
        )
        == hs_sl
    )

    rs_s = mq.RootSpace("E6", slansky=True)
    assert mq.decompose_irrep(rs_s, "F4", (0, 0, 0, 0, 0, 1)).dim == 78
    assert (
        mq.decompose_irrep(rs_s, "F4", (0, 0, 0, 0, 0, 1), slansky=False).dim
        == 27
    )

    s_subs = mq.get_subalgebras("E6", include_types="S")
    assert "F4" in s_subs and "D5 + U1" not in s_subs


def test_orthosymplectic_identify_algebra_and_lift_guards() -> None:
    r"""Verify `Z_2`-graded orthosymplectic identification and lift guards."""
    w, t = sp.symbols("w t")

    sr_os = mq.SeriesResult(
        1 + (69 + 64 * w) * t**2,
        grading_var=t,
        fugacities=[w],
        order=2,
        double_charge=True,
    )
    m_os = sr_os.identify_algebra(orthosymplectic=True)
    assert m_os.algebra == "E7" and m_os.manifest_algebra == "A1 + D6"
    assert m_os.forward_map == {} and len(m_os.inverse_map) == 7
    assert "Specialization" in m_os._repr_html_()
    assert r"\text{specialization}" in m_os._repr_latex_()
    for fn_os in (m_os.rewrite, m_os.decompose, m_os.to_hwg):
        with pytest.raises(ValueError, match="orthosymplectic"):
            fn_os()

    z2_graded_cases = [
        (16 + 8 * w, "A4", "A3 + U1"),
        (10 + 6 * w, "A3 + U1", "A2 + U1 + U1"),
        (29 + 16 * w, "D5", "D4 + U1"),
        (17 + 12 * w, "D4 + U1", "A3 + U1 + U1"),
        (46 + 32 * w, "E6", "D5 + U1"),
        (26 + 20 * w, "D5 + U1", "A4 + U1 + U1"),
        (69 + 64 * w, "E7", "A1 + D6"),
        (39 + 40 * w, "E6 + U1", "A1 + A5 + U1"),
        (120 + 128 * w, "E8", "D8"),
        (64 + 72 * w, "A1 + E7", "A7 + U1"),
    ]
    for char_expr, exp_alg, exp_man in z2_graded_cases:
        sr = mq.SeriesResult(
            1 + char_expr * t**2,
            grading_var=t,
            fugacities=(w,),
            order=2,
            double_charge=True,
        )
        m = sr.identify_algebra(orthosymplectic=True)
        assert isinstance(m, mq.AlgebraMatch)
        assert m.algebra == exp_alg and m.manifest_algebra == exp_man
        assert m["orthosymplectic"] is True and len(m.candidates) >= 1

        m_auto = mq.identify_algebra(char_expr)
        assert m_auto.algebra == exp_alg and m_auto.manifest_algebra == exp_man

    m_outer = mq.identify_algebra(3 + 5 * w, orthosymplectic=True)
    assert m_outer.algebra == "A2" and m_outer.manifest_algebra == "A1"

    q_c = mq.star_quiver(
        [[1, 1, 1], [1, 1, 1], [1, 1, 1], [1, 1, 1]],
        central_node_type="USp",
    )
    hs_c = q_c.wreathed_hs(
        order=1, group=[[()]], refined=True, double_charge=True
    )
    m_c = hs_c.identify_algebra(nodes=q_c)
    assert m_c.algebra == "D4" and m_c.manifest_algebra == "A1 + A1 + A1 + A1"

    q_b = mq.star_quiver([[2, 2, 2]] * 4, central_node_type="SO_odd")
    hs_b = q_b.wreathed_hs(
        order=1, group=[[()]], refined=True, double_charge=True
    )
    m_b = hs_b.identify_algebra(nodes=q_b, orthosymplectic=True)
    assert m_b.algebra == "A1 + A1 + A1 + A1"
    assert m_b.manifest_algebra == "A1 + A1 + A1 + A1"


def test_e5_wreathed_subalgebra_identifications_and_characters() -> None:
    """Verify symmetry ID and characters across all 10 `E_5` wreathings."""
    q_d5 = mq.affine_dynkin_quiver("D5")
    sgs = mq.find_all_subgroups(q_d5)
    assert len(sgs) == 10

    by_unref: dict[tuple[int, int, int], list[mq.SeriesResult]] = {}
    for sg in sgs:
        hs = q_d5.wreathed_hs(sg, order=2, refined=True, double_charge=False)
        key = (
            sg.order,
            int(hs.unrefine().coeff(1)),
            int(hs.unrefine().coeff(2)),
        )
        by_unref.setdefault(key, []).append(hs)

    t = by_unref[(1, 45, 770)][0].grading_var

    # 1. Identity subgroup: flavor so(10) = D5 (dim 45)
    hs1 = by_unref[(1, 45, 770)][0]
    m1 = hs1.identify_algebra(depth=3)
    assert isinstance(m1, mq.AlgebraMatch) and m1.algebra == "D5"
    rw1 = m1.rewrite().expr
    assert mq.character_decomposition(
        rw1.coeff(t, 1), "D5", m1.target_fugacities
    ) == {(0, 1, 0, 0, 0): 1}
    assert mq.character_decomposition(
        rw1.coeff(t, 2), "D5", m1.target_fugacities
    ) == {(0, 2, 0, 0, 0): 1}

    # 2. Single-fork Z_2 subgroups: flavor so(9) = B4 (dim 36)
    assert len(by_unref[(2, 36, 539)]) == 2
    for hs_z2 in by_unref[(2, 36, 539)]:
        m_z2 = hs_z2.identify_algebra(depth=3)
        assert m_z2.algebra == "B4"
        rw_z2 = m_z2.rewrite().expr
        assert mq.character_decomposition(
            rw_z2.coeff(t, 1), "B4", m_z2.target_fugacities
        ) == {(0, 1, 0, 0): 1}
        assert mq.character_decomposition(
            rw_z2.coeff(t, 2), "B4", m_z2.target_fugacities
        ) == {(0, 2, 0, 0): 1, (2, 0, 0, 0): 1}

    br_so9 = mq.decompose_irrep("SO(9)", "SU(2)+SU(4)", "36")
    assert br_so9.total_dimension == 36
    assert br_so9[((2,), (0, 0, 0))] == 1
    assert br_so9[((0,), (1, 0, 1))] == 1
    assert br_so9[((2,), (0, 1, 0))] == 1

    # 3. Double-transposition Z_2: so(8) + u(1) -> su(2) + usp(4) + u(1)
    m2 = by_unref[(2, 29, 434)][0].identify_algebra(depth=3)
    assert m2.get("parent") == "D4 + U1" and m2.algebra == "D4 + U1"
    assert m2.manifest_algebra == "A1 + C2"
    assert m2.subalgebra == "A1 + C2 + U1"
    pl2 = mq.pl(m2.rewrite(), order=2).expr
    assert mq.character_decomposition(
        pl2.coeff(t, 1), m2.manifest_algebra, m2.target_fugacities
    ) == {
        ((0,), (0, 0)): 1,
        ((0,), (2, 0)): 1,
        ((2,), (0, 0)): 1,
        ((2,), (0, 1)): 1,
    }
    assert mq.character_decomposition(
        pl2.coeff(t, 2), m2.manifest_algebra, m2.target_fugacities
    ) == {
        ((0,), (0, 0)): 1,
        ((4,), (0, 0)): 2,
        ((2,), (0, 1)): 2,
        ((0,), (0, 2)): 2,
        ((2,), (2, 0)): -2,
        ((0,), (0, 1)): -2,
    }

    # 4. Z_2 x Z_2 on both forks: so(8) -> su(2) + usp(4) (dim 28)
    m7 = by_unref[(4, 28, 371)][0].identify_algebra(depth=3)
    assert m7.get("parent") == "D4" and m7.algebra == "D4"
    assert m7.manifest_algebra == "A1 + C2"
    pl7 = mq.pl(m7.rewrite(), order=2).expr
    assert mq.character_decomposition(
        pl7.coeff(t, 1), m7.manifest_algebra, m7.target_fugacities
    ) == mq.decompose_irrep("D4", "A1 + C2", "28")
    assert mq.character_decomposition(
        pl7.coeff(t, 2), m7.manifest_algebra, m7.target_fugacities
    ) == {
        ((0,), (0, 0)): 1,
        ((4,), (0, 0)): 1,
        ((2,), (0, 1)): 1,
        ((0,), (0, 2)): 1,
        ((2,), (2, 0)): -2,
        ((0,), (0, 1)): -2,
    }

    # 5. Reflection Z_2 subgroups: so(5) + so(5) -> so(5)_diag (dim 20)
    assert len(by_unref[(2, 20, 395)]) == 2
    for hs_diag in by_unref[(2, 20, 395)]:
        m_diag = hs_diag.identify_algebra(depth=3)
        assert m_diag.get("parent") == "B2 + B2" and m_diag.algebra == "B2 + B2"
        assert m_diag.manifest_algebra == "B2"
        pl_diag = mq.pl(m_diag.rewrite(), order=2).expr
        fugs_diag = m_diag.target_fugacities
        assert mq.character_decomposition(
            pl_diag.coeff(t, 1), m_diag.manifest_algebra, fugs_diag
        ) == {(0, 2): 2}
        assert mq.character_decomposition(
            pl_diag.coeff(t, 2), m_diag.manifest_algebra, fugs_diag
        ) == {
            (0, 2): 1,
            (0, 4): 1,
            (1, 0): -2,
            (2, 0): 1,
            (2, 2): 1,
            (4, 0): 1,
        }

    # 6. Cyclic Z_4: so(4) + so(4) + u(1) -> su(2)_diag + u(1) (dim 13)
    m9 = by_unref[(4, 13, 220)][0].identify_algebra(depth=3)
    assert m9.algebra == "A1 + A1 + A1 + A1 + U1"
    assert m9.manifest_algebra == "A1" and m9.subalgebra == "A1 + U1"
    pl9 = mq.pl(m9.rewrite(), order=2).expr
    assert mq.character_decomposition(
        pl9.coeff(t, 1), "A1", m9.target_fugacities
    ) == {(2,): 4, (0,): 1}
    assert mq.character_decomposition(
        pl9.coeff(t, 2), "A1", m9.target_fugacities
    ) == {(8,): 1, (6,): 3, (4,): 10, (2,): 14, (0,): 7}

    # 7. Second Klein Z_2 x Z_2: so(4) + so(4) -> su(2)_diag (dim 12)
    m8 = by_unref[(4, 12, 227)][0].identify_algebra(depth=3)
    assert m8.algebra == "A1 + A1 + A1 + A1" and m8.manifest_algebra == "A1"
    pl8 = mq.pl(m8.rewrite(), order=2).expr
    assert mq.character_decomposition(
        pl8.coeff(t, 1), "A1", m8.target_fugacities
    ) == {(2,): 4}
    assert mq.character_decomposition(
        pl8.coeff(t, 2), "A1", m8.target_fugacities
    ) == {(8,): 1, (6,): 3, (4,): 12, (2,): 16, (0,): 11}

    # 8. Full D_4 (order 8): so(4) + so(4) -> su(2)_diag (dim 12)
    m10 = by_unref[(8, 12, 192)][0].identify_algebra(depth=3)
    assert m10.algebra == "A1 + A1 + A1 + A1" and m10.manifest_algebra == "A1"
    pl10 = mq.pl(m10.rewrite(), order=2).expr
    assert mq.character_decomposition(
        pl10.coeff(t, 1), "A1", m10.target_fugacities
    ) == {(2,): 4}
    assert mq.character_decomposition(
        pl10.coeff(t, 2), "A1", m10.target_fugacities
    ) == {(8,): 1, (6,): 3, (4,): 9, (2,): 11, (0,): 6}


def test_character_decomposition_truncation_virtual_pl_and_free_hypers() -> (
    None
):
    """Verify character decomposition, `max_iter` warnings, and free hypers."""
    x, y = sp.symbols("x y")
    char_a1_u1 = (x + 1 / x) * y + (x**2 + 1 + 1 / x**2) * (1 / y)
    decomp = mq.character_decomposition(char_a1_u1, "A1 + U1", [x, y])
    assert isinstance(decomp, mq.RepSum)
    assert decomp[((1,), (1,))] == 1 and decomp[((2,), (-1,))] == 1

    z1 = sp.Symbol("z1")
    ch_sum = sum(
        mq.irrep_character("A1", (k,), [z1]).expr for k in (1, 2, 3, 4)
    )
    with pytest.warns(mq.MqtoolsWarning, match="max_iter=2"):
        partial = mq.character_decomposition(ch_sum, [z1], "A1", max_iter=2)
    assert dict(partial) == {(4,): 1, (3,): 1}

    with pytest.warns(mq.MqtoolsWarning, match="max_iter=0"):
        empty_part = mq.character_decomposition(ch_sum, [z1], "A1", max_iter=0)
    assert dict(empty_part) == {}

    with pytest.raises(ValueError, match=">= 0"):
        mq.character_decomposition(ch_sum, [z1], "A1", max_iter=-1)
    with pytest.raises(TypeError, match="integer"):
        mq.character_decomposition(ch_sum, [z1], "A1", max_iter=True)
    with pytest.raises(ValueError, match="Cannot decompose character"):
        mq.character_decomposition(z1**3 + z1, [z1], "A1", max_iter=10)

    y1, t = sp.symbols("y1 t", positive=True)
    with pytest.raises(ValueError, match="Cannot decompose character"):
        mq.character_decomposition(y1 + 1 / y1 + y1**3, "A1", [y1])

    bad_higher = mq.SeriesResult(
        1 + (y1 + 1 + 1 / y1) * t**2 + (y1**3 + y1) * t**4,
        grading_var=t,
        fugacities=(y1,),
        order=2,
        double_charge=True,
    )
    assert bad_higher.identify_algebra(depth=2) is None

    # Ugly star quiver: 6 free half-hypers + D4 minimal nilpotent orbit
    q_ugly = mq.star_quiver(
        [[1, 1, 1], [2, 1], [2, 1], [2, 1]], central_node_type="U"
    )
    hs_ugly = q_ugly.wreathed_hs(
        order=2, group=[[()]], refined=True, double_charge=True
    )
    assert hs_ugly.unrefine().expr == (
        1 + 6 * t + 49 * t**2 + 224 * t**3 + 1014 * t**4
    )
    match_ugly = hs_ugly.identify_algebra(
        depth=3, nodes=q_ugly, use_pl=True, power=2
    )
    assert isinstance(match_ugly, mq.AlgebraMatch)
    assert match_ugly.algebra == "D4" and match_ugly.manifest_algebra == "D4"
    assert match_ugly["has_free_hypers"] is True
    assert match_ugly["free_hyper_count"] == 6

    hwg_ugly = hs_ugly.to_hwg(algebra=match_ugly)
    m1_2 = sp.Symbol("m1_2")
    assert sp.expand(hwg_ugly.pl().expr - (6 * t + m1_2 * t**2)) == 0

    # Purely free Z_2-refined orthosymplectic star quiver: w-only vs full HL
    w = sp.Symbol("w", positive=True)
    q_d5_free = mq.star_quiver(
        [[1] * 10, [3, 3, 3, 1], [5, 5]], central_node_type="SO_even"
    )
    hs_d5_w = q_d5_free.wreathed_hs(
        order=3, group=[[()]], refined="w", double_charge=True
    )
    assert mq.omega_z2_replace(hs_d5_w.pl(order=6)).expr == 64 * w * t
    assert (
        hs_d5_w.identify_algebra(
            nodes=q_d5_free, orthosymplectic=True, use_pl=True, power=2
        )
        is None
    )

    hs_d5_ref = q_d5_free.wreathed_hs(
        order=1, group=[[()]], refined=True, double_charge=True
    )
    x_fugs = [s for s in hs_d5_ref.fugacities if s != w]
    assert len(hs_d5_ref.fugacities) == 8 and w in hs_d5_ref.fugacities
    assert len(x_fugs) == 7 and all(s.name.startswith("x") for s in x_fugs)
    spec_w = hs_d5_ref.subs({s: 1 for s in hs_d5_ref.fugacities if s != w})
    assert spec_w.expr == 1 + 64 * w * t + 2080 * t**2
    assert hs_d5_ref.unrefine().expr == 1 + 64 * t + 2080 * t**2
    t1_coeff = sp.expand(hs_d5_ref.expr).coeff(t, 1)
    chi_64 = sp.expand(t1_coeff / w)
    assert sp.expand(t1_coeff - w * chi_64) == 0
    assert chi_64.free_symbols == set(x_fugs)
    chi_64_coeffs = [
        term.as_coeff_Mul()[0] for term in chi_64.as_ordered_terms()
    ]
    assert all(c.is_Integer and int(c) > 0 for c in chi_64_coeffs)
    assert sum(int(c) for c in chi_64_coeffs) == 64
    assert (
        hs_d5_ref.identify_algebra(
            nodes=q_d5_free, orthosymplectic=True, use_pl=True, power=2
        )
        is None
    )

    # Unbounded default peeling (> 30 irreps) and virtual PL signed cancellation
    f1, f2 = mq.symbols("f1 f2")
    many_char = sp.Add(
        *[mq.irrep_character("A1", (k,), [f1]).expr for k in range(1, 36)]
    )
    dec_many = mq.character_decomposition(many_char, [f1], "A1")
    assert len(dec_many) == 35
    assert all(dec_many[(k,)] == 1 for k in range(1, 36))

    c22 = mq.irrep_character("A2", (2, 2), [f1, f2]).expr
    c11 = mq.irrep_character("A2", (1, 1), [f1, f2]).expr
    c00 = mq.irrep_character("A2", (0, 0), [f1, f2]).expr
    virtual_pl = sp.expand(c22 - 2 * c11 - 5 * c00)
    dec_pl = mq.character_decomposition(virtual_pl, [f1, f2], "A2")
    assert dict(dec_pl) == {(2, 2): 1, (1, 1): -2, (0, 0): -5}



def test_sequential_chain_factor_branching_and_slansky_subalgebras() -> None:
    """Verify chain/per-factor `branch_to` and `RootSpace.subalgebras`."""
    r27 = mq.irrep("E6", "27")
    branched_chain = r27.branch_to(["D5 + U1", "A4 + U1 + U1"])
    branched_manual = r27.branch_to("D5 + U1").branch_to("A4 + U1 + U1")
    assert branched_chain == branched_manual

    step1 = r27.branch_to("D5 + U1")
    step2_factor = step1.branch_to("A4 + U1", factor=0)
    assert step2_factor.root_space is not None
    assert step2_factor.root_space.algebra == "A4 + U1 + U1"
    exp_a4_u1_u1 = {
        ((0, 1, 0, 0), (-1,), (1,)): 1,
        ((0, 0, 0, 1), (3,), (1,)): 1,
        ((0, 0, 0, 0), (-5,), (1,)): 1,
        ((1, 0, 0, 0), (2,), (-2,)): 1,
        ((0, 0, 0, 1), (-2,), (-2,)): 1,
        ((0, 0, 0, 0), (0,), (4,)): 1,
    }
    assert dict(branched_chain) == dict(step2_factor) == exp_a4_u1_u1

    rs_b = mq.RootSpace("E6", slansky=False)
    rs_s = mq.RootSpace("E6", slansky=True)
    subs_b = rs_b.subalgebras(include_details=True)
    subs_s = rs_s.subalgebras(include_details=True)
    d5_b = next(d for d in subs_b if d["target"] == "D5 + U1")
    d5_s = next(d for d in subs_s if d["target"] == "D5 + U1")
    perm_e6 = mq.get_slansky_permutation("E6")
    assert np.array_equal(d5_b["projection"][:, perm_e6], d5_s["projection"])


def test_slansky_character_inheritance_and_pure_abelian_identification() -> (
    None
):
    """Verify `slansky=None` character inheritance and `u(1)^d` matching."""
    rs_e6_sl = mq.RootSpace("E6", slansky=True)
    rs_g2_sl = mq.RootSpace("G2", slansky=True)

    adj_e6_sl = mq.adjoint_character(rs_e6_sl)
    adj_e6_sl_explicit = mq.adjoint_character(rs_e6_sl, slansky=True)
    ch_78_sl = mq.irrep_character(rs_e6_sl, (0, 0, 0, 0, 0, 1))
    adj_e6_exp = mq.irrep_character("E6", "78", slansky=True)
    assert sp.expand(adj_e6_sl.expr - adj_e6_exp.expr) == 0
    assert sp.expand(ch_78_sl.expr - adj_e6_sl_explicit.expr) == 0
    assert sp.expand(ch_78_sl.expr - adj_e6_sl.expr) == 0
    assert ch_78_sl.unrefine() == adj_e6_sl_explicit.unrefine() == 78
    adj_e6_b = mq.adjoint_character("E6")
    perm_e6 = mq.get_slansky_permutation("E6")
    perm_map = {
        adj_e6_b.fugacities[perm_e6[i]]: adj_e6_sl_explicit.fugacities[i]
        for i in range(6)
    }
    assert (
        sp.expand(
            adj_e6_b.expr.subs(perm_map, simultaneous=True)
            - adj_e6_sl_explicit.expr
        )
        == 0
    )

    adj_g2_sl = mq.adjoint_character(rs_g2_sl)
    adj_g2_exp = mq.irrep_character("G2", "14", slansky=True)
    assert sp.expand(adj_g2_sl.expr - adj_g2_exp.expr) == 0

    ch_351 = mq.irrep_character(rs_e6_sl, "351")
    dec = mq.character_decomposition(
        ch_351.expr + adj_e6_sl.expr, algebra=rs_e6_sl
    )
    assert dec.slansky is True
    assert dict(dec) == {(0, 1, 0, 0, 0, 0): 1, (0, 0, 0, 0, 0, 1): 1}
    assert dec.dimension == 351 + 78

    hws = mq.highest_weights_from(adj_e6_sl, algebra=rs_e6_sl)
    assert len(hws) == 1 and hws[0].slansky is True
    assert tuple(hws[0]) == (0, 0, 0, 0, 0, 1) and hws[0].dim == 78

    haar_sl, vars_sl = mq.haar_measure(rs_g2_sl)
    haar_b, vars_b = mq.haar_measure(rs_g2_sl, slansky=False)
    assert vars_sl == vars_b
    swap_g2 = {vars_b[0]: vars_b[1], vars_b[1]: vars_b[0]}
    assert (
        sp.expand(haar_sl.expr - haar_b.expr.subs(swap_g2, simultaneous=True))
        == 0
    )

    rs_comp_sl = mq.RootSpace("E6 + U1", slansky=True)
    adj_comp_sl = mq.adjoint_character(rs_comp_sl)
    assert adj_comp_sl.expr.subs(dict.fromkeys(adj_comp_sl.fugacities, 1)) == 79

    m1 = mq.identify_algebra(sp.Integer(1))
    assert m1 is not None and m1.algebra == "U1" and m1["depth"] == 1
    m2 = mq.identify_algebra(sp.Integer(2))
    assert m2 is not None and m2.algebra == "U1 + U1" and m2["depth"] == 2
    assert mq.identify_algebra(sp.Integer(3), depth=3) is None

    q_sqed3 = mq.Quiver("(1)-[3]")
    hs_ref = q_sqed3.coulomb_hs(order=3, refined=True)
    match_sqed3 = hs_ref.identify_algebra(nodes=q_sqed3)
    assert match_sqed3 is not None and match_sqed3.algebra == "U1"

    t, z1, z2, z3 = mq.symbols("t z1 z2 z3")
    hs_u1_sq = mq.SeriesResult(
        1 + 2 * t + (z1 * z3 + 1 / (z1 * z3) + z2 + 1 / z2 + 3) * t**2,
        grading_var=t,
        fugacities=[z1, z2, z3],
        order=2,
    )
    m_u1_sq = hs_u1_sq.identify_algebra()
    assert m_u1_sq is not None and m_u1_sq.algebra == "U1 + U1"

    # Live quivers with k = 2 > d = 1 flavor fugacities (pure U(1) on C^2/Z_3
    # and SU(2)-enhanced A1 on C^2/Z_2) and exact rewrite() reconstruction:
    hs_hb_u1 = mq.Quiver("[U(1)]-(U(1))-(U(1))-[U(1)]").higgs_hs(
        order=2, refined=True
    )
    assert len(hs_hb_u1.fugacities) == 2
    m_hb_u1 = hs_hb_u1.identify_algebra()
    assert m_hb_u1 is not None and m_hb_u1.algebra == "U1"
    [y_u1] = m_hb_u1.target_fugacities
    t_hb = hs_hb_u1.grading_var
    exp_hb_u1 = (
        1 + t_hb + (y_u1 + 1 / y_u1) * t_hb ** sp.Rational(3, 2) + t_hb**2
    )
    assert sp.expand(m_hb_u1.rewrite().expr - exp_hb_u1) == 0
    assert (
        sp.expand(
            hs_hb_u1.expr.subs(m_hb_u1.forward_map) - m_hb_u1.rewrite().expr
        )
        == 0
    )

    hs_hb_a1 = mq.Quiver("[U(1)]-(U(1))-[U(1)]").higgs_hs(
        order=2, refined=True
    )
    assert len(hs_hb_a1.fugacities) == 2
    m_hb_a1 = hs_hb_a1.identify_algebra()
    assert m_hb_a1 is not None and m_hb_a1.algebra == "A1"
    [y_a1] = m_hb_a1.target_fugacities
    exp_hb_a1 = (
        1
        + (y_a1**2 + 1 + 1 / y_a1**2) * t_hb
        + (y_a1**4 + y_a1**2 + 1 + 1 / y_a1**2 + 1 / y_a1**4) * t_hb**2
    )
    assert sp.expand(m_hb_a1.rewrite().expr - exp_hb_a1) == 0


def test_quiver_max_rank_bound_unitary_loop_and_orthosymplectic() -> None:
    """Verify quiver rank bounds in `_quiver_max_rank_bound` and public API."""
    from mqtools.liealgebras.characters import _quiver_max_rank_bound

    q_aff_e6 = mq.affine_dynkin_quiver("E6")
    assert len(q_aff_e6.nodes) == 7 and q_aff_e6.dim_cb == 11
    assert _quiver_max_rank_bound(q_aff_e6) == 6

    q_tsu3 = mq.Quiver("(1)-(2)-[3]")
    assert _quiver_max_rank_bound(q_tsu3) == 3

    # Unitary quiver with self-loop (arXiv:2504.03830 Sec. 5, Eq. (5.2)) raises
    # bound from n_nodes - 1 = 3 to dim_cb = 11; ADHM U(3) raises 2 -> 3.
    q_th1_loop = mq.Quiver([2, 4, 2, 4], [(0, 1), (1, 2), (1, 3), (3, 3)])
    assert _quiver_max_rank_bound(q_th1_loop) == 11
    q_adhm = mq.Quiver(["U(3)", "[U(1)]"], [(0, 0), (0, 1)])
    assert _quiver_max_rank_bound(q_adhm) == 3

    # Orthosymplectic quivers raise rank bound to dim_cb when dim_cb > n_nodes.
    q_osp_framed = mq.Quiver(["USp(6)", "[SO(10)]"], [(0, 1)])
    assert _quiver_max_rank_bound(q_osp_framed) == 3
    q_so8_star = mq.star_quiver(
        [[3, 3, 1, 1], [3, 3, 1, 1], [2, 2, 2, 2]], algebra="SO"
    )
    assert _quiver_max_rank_bound(q_so8_star) == 16

    assert _quiver_max_rank_bound(5) == 4
    assert _quiver_max_rank_bound(1) == 1
    assert _quiver_max_rank_bound(None) is None

    # Public identify_algebra(..., nodes=...): nodes=2 caps rank at 1 -> None,
    # whereas q_adhm and q_osp_framed raise max_rank to dim_cb = 3.
    w, x = sp.symbols("w x")
    ch_a1a1 = 2 * (x**2 + 1 + 1 / x**2)
    assert mq.identify_algebra(ch_a1a1, nodes=2) is None
    m_adhm = mq.identify_algebra(ch_a1a1, nodes=q_adhm)
    assert m_adhm is not None and m_adhm.algebra == "A1 + A1"

    ch_c3 = 13 + 8 * w
    assert mq.identify_algebra(ch_c3, nodes=2) is None
    m_osp = mq.identify_algebra(ch_c3, nodes=q_osp_framed)
    assert m_osp is not None and m_osp.algebra == "C3"
    assert m_osp.manifest_algebra == "A1 + B2"


def test_hybrid_xw_orthosymplectic_identify_algebra_arxiv_2504_03830() -> None:
    """Verify hybrid `(x, w)` Z_2 symmetry enhancement (`arXiv:2504.03830`)."""
    t, w, x, y, z = sp.symbols("t w x y z")
    adj_x = x**2 + 1 + 1 / x**2
    adj_y = y**2 + 1 + 1 / y**2
    fund_x = x + 1 / x
    fund_y = y + 1 / y

    def _pe_z2(gen_t1: sp.Expr, gen_t2: sp.Expr | int = 0) -> sp.Expr:
        raw = mq.pe(gen_t1 * t + gen_t2 * t**2, t, order=2)
        return mq.omega_z2_replace(raw, w).expr

    # 1. Theory 1 (arXiv:2504.03830 Sec. 5, Eqs. (5.9), (5.18)): 7 + 8*w -> A3.
    chi1_p = adj_x + adj_y + 1
    hs_th1 = _pe_z2(chi1_p + w * (z**2 + 1 / z**2) * fund_x * fund_y)
    m_th1 = mq.identify_algebra(hs_th1)
    assert m_th1 is not None
    assert m_th1.algebra == "A3"
    assert m_th1.manifest_algebra == "A1 + A1 + U1"
    assert (m_th1["d_plus"], m_th1["d_minus"]) == (7, 8)

    m_th1_unref = mq.identify_algebra(
        _pe_z2(chi1_p + w * 2 * fund_x * fund_y), warn=False
    )
    assert m_th1_unref is not None and m_th1_unref.algebra == "A3"

    # 2. Z_2-wreathed Theory 1 (arXiv:2504.03830 Sec. 5, Eqs. (5.13), (5.21)):
    # 4 + 6*w = 10 -> B2 (usp(4)), both 3_{+-2} and 1_{+-2} + 2_{+-1} & (x, w).
    chi2_p = adj_x + 1
    for chi2_m in (
        (z**2 + 1 / z**2) * adj_x,
        2 * adj_x,
        (z**2 + 1 / z**2) + (z + 1 / z) * fund_x,
        2 + 2 * fund_x,
    ):
        m_w1 = mq.identify_algebra(_pe_z2(chi2_p + w * chi2_m), warn=False)
        assert m_w1 is not None
        assert m_w1.algebra == "B2"
        assert m_w1.manifest_algebra == "A1 + U1"

    # 3. Theory 4 disambiguation (arXiv:2504.03830 Sec. 6, Eq. (6.2), 5 + 6*w):
    # (w)-only PE[(5+6*w)*t + (29+26*w)*t^2] lists both A1+A2 and B2+U1;
    # continuous Cartan fugacities separate B2+U1 from A1+A2 unambiguously.
    m_th4_w = mq.identify_algebra(
        _pe_z2(5 + 6 * w, 29 + 26 * w), return_all=True
    )
    algs_th4_w = [m.algebra for m in m_th4_w]
    assert "A1 + A2" in algs_th4_w and "B2 + U1" in algs_th4_w

    chi4_p = adj_x + 2
    t2_th4 = 29 + 26 * w
    for chi_b2u1_m in ((z**2 + 1 / z**2) * adj_x, 2 * adj_x):
        res_b2 = mq.identify_algebra(
            _pe_z2(chi4_p + w * chi_b2u1_m, t2_th4),
            return_all=True,
            warn=False,
        )
        assert [m.algebra for m in res_b2] == ["B2 + U1"]
        assert res_b2[0].manifest_algebra == "A1 + U1 + U1"

    for chi_a1a2_m in (
        (y**2 + 1 / y**2) + (z + 1 / z) * fund_x,
        3 * fund_x,
        2 + 2 * fund_x,
    ):
        res_a1a2 = mq.identify_algebra(
            _pe_z2(chi4_p + w * chi_a1a2_m, t2_th4),
            return_all=True,
            warn=False,
        )
        assert [m.algebra for m in res_a1a2] == ["A1 + A2"]
        assert res_a1a2[0].manifest_algebra == "A1 + U1 + U1"

    gen_th4_xy = (
        (1 + 2 * w)
        + 2
        + x**2 * y**2
        + 1 / (x**2 * y**2)
        + w * (x**2 + y**2 + 1 / x**2 + 1 / y**2)
    )
    res_th4_xy = mq.identify_algebra(
        _pe_z2(gen_th4_xy, t2_th4), return_all=True
    )
    assert [m.algebra for m in res_th4_xy] == ["A1 + A2"]
    assert res_th4_xy[0].manifest_algebra == "A1 + U1 + U1"

    # 4. Theory 5 (arXiv:2504.03830 Sec. 6, Eq. (6.3)): chi_minus == 0 at t^1.
    m_th5_full = mq.identify_algebra(
        _pe_z2(chi1_p, (z + 1 / z) + 3 + 8 * w)
    )
    assert m_th5_full is not None and m_th5_full.algebra == "A1 + A1 + U1"
    m_th5_xyw = mq.identify_algebra(_pe_z2(chi1_p, 5 + 8 * w), warn=False)
    assert m_th5_xyw is not None and m_th5_xyw.algebra == "A1 + A1 + U1"

    # 5. Negative test: negative multiplicity in chi_-(x) cannot match A3.
    hs_unphys = _pe_z2(chi1_p + w * (6 * fund_x - 4))
    assert mq.identify_algebra(hs_unphys, warn=False) is None
    assert mq.identify_algebra(hs_unphys, return_all=True, warn=False) == []
