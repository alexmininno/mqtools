"""Tests for Lie algebra properties, root systems, irreps, and tensors."""

from __future__ import annotations

import inspect
import pickle
import types
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import sympy as sp

import mqtools as mq
import mqtools.liealgebras.tensor_products as tp_mod
from mqtools.liealgebras.representations import HighestWeight


def test_top_level_lie_algebra_and_representation_exports() -> None:
    """Verify public Lie algebra, representation, and orbit exports."""
    expected = (
        "AlgebraMatch",
        "HighestWeight",
        "NilpotentOrbit",
        "NilpotentOrbitCatalog",
        "NilpotentOrbitList",
        "Representation",
        "RepSum",
        "RootSpace",
        "canonicalize_algebra",
        "casimir_invariant",
        "decompose_product",
        "dim_of",
        "dim_orbit",
        "dim_so",
        "dim_su",
        "dim_usp",
        "dimension_of",
        "dynkin_bourbaki_to_slansky",
        "dynkin_slansky_to_bourbaki",
        "find_highest_weights_by_dimension",
        "find_lie_algebras_by_dimension",
        "frobenius_schur_indicator",
        "get_conjugate_irrep",
        "get_conjugate_weight",
        "get_nilpotent_orbit",
        "get_slansky_permutation",
        "get_subalgebras",
        "identify_classical",
        "index_of",
        "irrep",
        "is_complex_irrep",
        "is_real_irrep",
        "lowest_orbit",
        "nilpotent_orbits",
        "orbit",
        "rank_of",
        "resolve_representation",
        "weyl_dimension",
    )
    for name in expected:
        assert hasattr(mq, name), f"Missing {name} on mqtools"
        assert name in mq.__all__, f"Missing {name} in mqtools.__all__"

    non_mod_count = len(
        [
            x
            for x in mq.liealgebras.__all__
            if not isinstance(getattr(mq.liealgebras, x), types.ModuleType)
        ]
    )
    assert non_mod_count >= 87
    assert inspect.isfunction(mq.orbit)


def test_canonicalize_algebra_dimensions_and_ranks() -> None:
    """Verify group notation, product separators, sequences, and errors."""
    assert mq.canonicalize_algebra("SU(3)") == "A2"
    assert mq.canonicalize_algebra("su(3)") == "A2"
    assert mq.canonicalize_algebra("SL(4)") == "A3"
    assert mq.canonicalize_algebra("U(1)") == "U1"
    assert mq.canonicalize_algebra("U(3)") == "A2 + U1"
    assert mq.canonicalize_algebra("SO(2)") == "U1"
    assert mq.canonicalize_algebra("SO(3)") == "A1"
    assert mq.canonicalize_algebra("SO(4)") == "D2"
    assert mq.canonicalize_algebra("D2") == "D2"
    assert mq.canonicalize_algebra("SO(5)") == "B2"
    assert mq.canonicalize_algebra("SO(6)") == "D3"
    assert mq.canonicalize_algebra("SO(10)") == "D5"
    assert mq.canonicalize_algebra("USp(4)") == "C2"
    assert mq.canonicalize_algebra("Sp(6)") == "C3"
    assert mq.canonicalize_algebra("e_6") == "E6"
    assert mq.canonicalize_algebra("SU(2) + SU(3) + U(1)") == "A1 + A2 + U1"
    assert mq.canonicalize_algebra(r"SU(2) \oplus SU(3)") == "A1 + A2"
    assert mq.canonicalize_algebra("SU(2) ⊕ SU(3)") == "A1 + A2"
    assert mq.canonicalize_algebra("SU(3)xSU(2)xU(1)") == "A2 + A1 + U1"
    assert mq.canonicalize_algebra("SU(3) x SU(2) x U(1)") == "A2 + A1 + U1"
    assert mq.canonicalize_algebra("A2 x B2") == "A2 + B2"
    assert mq.canonicalize_algebra(r"A2 \times U1") == "A2 + U1"
    assert mq.canonicalize_algebra("A2 × U1") == "A2 + U1"
    assert mq.parse_algebra("SU(3)xSU(2)xU(1)").algebra == "A2 + A1 + U1"

    assert mq.canonicalize_algebra(["SU(3)", "U(1)"]) == "A2 + U1"
    assert mq.canonicalize_algebra(("SO(4)", "A0")) == "D2"
    assert mq.canonicalize_algebra([]) == "A0"

    rs = mq.RootSpace("SU(3)")
    assert mq.canonicalize_algebra(rs) == "A2"
    assert mq.rank_of("SU(3)") == 2
    assert mq.rank_of("SO(4)") == 2
    assert mq.rank_of(["A2", "A1"]) == 3
    assert mq.rank_of(["SU(3)", "U(1)"]) == 3
    assert mq.dim_of("SU(3)") == 8
    assert mq.dim_of(["A2", "A1"]) == 11
    assert mq.dim_of(["SU(3)", "SU(2)"]) == 11
    assert mq.dimension_of("SU(3)") == 8
    assert mq.dimension_of("SO(4)") == 6
    assert mq.dimension_of("U(3)") == 9
    assert mq.dimension_of(("G2", "U1")) == 15

    for invalid in (
        "27",
        "FOOBAR",
        "E9",
        "E5",
        "E4",
        "E3",
        "G3",
        "F2",
        "F5",
        "A-1",
        "+",
    ):
        with pytest.raises(ValueError, match="Unknown Lie algebra"):
            mq.canonicalize_algebra(invalid)
        with pytest.raises(ValueError, match="Unknown Lie algebra"):
            mq.RootSpace(invalid)


def test_low_rank_trivial_a0_so3_and_so4_representations() -> None:
    """Verify `SU(1)`/`SO(1)` -> `A0` and `SO(3)`/`SO(4)` representations."""
    assert mq.canonicalize_algebra("SU(1)") == "A0"
    assert mq.canonicalize_algebra("SO(1)") == "A0"
    assert mq.canonicalize_algebra("SU(1) + SU(3)") == "A2"
    assert mq.rank_of("SU(1)") == 0
    assert mq.dim_of("SU(1)") == 0
    rs_a0 = mq.RootSpace("A0")
    assert rs_a0.rank == 0
    assert rs_a0.dimension == 0
    assert mq.irrep("SU(1)", "trivial").dim == 1
    with pytest.raises(ValueError, match="require a simple Lie algebra"):
        mq.coxeter_number("SU(1)")
    with pytest.raises(ValueError, match="require a simple Lie algebra"):
        rs_a0.affine_cartan_matrix()

    hw_so3_fund = mq.resolve_representation("SO(3)", "fundamental")
    hw_so3_spin = mq.resolve_representation("SO(3)", "spinor")
    assert tuple(hw_so3_fund) == (2,)
    assert hw_so3_fund.dim == 3
    assert tuple(hw_so3_spin) == (1,)
    assert hw_so3_spin.dim == 2
    assert mq.irrep("SO(3)", "fundamental").dim == 3
    assert mq.get_dynkin("SO(3)", "fundamental") == [2]

    hw_comp = mq.resolve_representation(
        "SO(3) + USp(2)", ("fundamental", "fundamental")
    )
    assert tuple(hw_comp) == (2, 1)
    assert hw_comp.dim == 6
    assert (
        mq.frobenius_schur_indicator(
            "SO(3) + USp(2)", ("fundamental", "fundamental")
        )
        == -1
    )

    hw_so4_fund = mq.resolve_representation("SO(4)", "fundamental")
    assert tuple(hw_so4_fund) == (1, 1)
    assert hw_so4_fund.dim == 4
    assert mq.irrep("SO(4)", "fundamental").dim == 4
    assert mq.get_dynkin("SO(4)", "fundamental") == [1, 1]

    with pytest.raises(ValueError, match="non-negative"):
        mq.resolve_representation("SU(3)", (-1, 2))


def test_so4_d2_reducible_adjoint_and_bifundamental_character() -> None:
    """Verify `SO(4)`/`D2` `get_dynkin` guard and 6D bifundamental character."""
    for alg_d2 in ("SO(4)", "D2"):
        with pytest.raises(ValueError, match="reducible"):
            mq.get_dynkin(alg_d2, irrep="adjoint")
    with pytest.raises(ValueError, match="reducible"):
        mq.get_dynkin("D", 2, irrep="adjoint")
    with pytest.raises(ValueError, match="Composite direct-sum algebra"):
        mq.get_dynkin("A2 + B2", irrep="fundamental")

    unref = mq.higgs_bifundamental_character(
        "SO(4)", "adjoint", "U(1)", 1, u_fugacities=1, v_fugacities=1
    )
    assert unref.expr == 12

    ref = mq.higgs_bifundamental_character(
        "SO(4)", "adjoint", "U(1)", 1, u_fugacities="u", v_fugacities="v"
    )
    assert ref.unrefine() == 12
    u1, u2 = sp.symbols("u_1 u_2", positive=True)
    v = sp.Symbol("v", positive=True)
    expected_so4_adj = (u1**2 + 1 + u1 ** (-2)) + (u2**2 + 1 + u2 ** (-2))
    expected_bifund = sp.expand(expected_so4_adj * (v + v ** (-1)))
    assert sp.expand(ref.expr - expected_bifund) == 0

    su2_1 = mq.higgs_bifundamental_character(
        "SU(2)", "adjoint", "U(1)", 1, u_fugacities=[u1], v_fugacities=[v]
    )
    su2_2 = mq.higgs_bifundamental_character(
        "SU(2)", "adjoint", "U(1)", 1, u_fugacities=[u2], v_fugacities=[v]
    )
    assert np.isclose(
        float(ref.expr.subs({u1: 2, u2: 3, v: 5})),
        float((su2_1.expr + su2_2.expr).subs({u1: 2, u2: 3, v: 5})),
    )


def test_distinct_low_rank_isomorphic_algebras_and_highest_weights() -> None:
    """Verify `B2` vs `C2` and `A3` vs `D3` keep distinct weight orderings."""
    assert mq.canonicalize_algebra("SO(5)") == "B2"
    assert mq.canonicalize_algebra("USp(4)") == "C2"
    assert mq.canonicalize_algebra("SO(5)") != mq.canonicalize_algebra("USp(4)")

    assert mq.canonicalize_algebra("SU(4)") == "A3"
    assert mq.canonicalize_algebra("SO(6)") == "D3"
    assert mq.canonicalize_algebra("SU(4)") != mq.canonicalize_algebra("SO(6)")

    so5_4 = mq.Representation("SO(5)", "4")
    so5_5 = mq.Representation("SO(5)", "5")
    so5_10 = mq.Representation("SO(5)", "10")
    usp4_4 = mq.Representation("USp(4)", "4")
    usp4_5 = mq.Representation("USp(4)", "5")
    usp4_10 = mq.Representation("USp(4)", "10")

    assert so5_4.highest_weight == (0, 1)
    assert usp4_4.highest_weight == (1, 0)
    assert so5_5.highest_weight == (1, 0)
    assert usp4_5.highest_weight == (0, 1)
    assert so5_10.highest_weight == (0, 2)
    assert usp4_10.highest_weight == (2, 0)

    su4_4 = mq.Representation("SU(4)", "4")
    su4_6 = mq.Representation("SU(4)", "6")
    su4_15 = mq.Representation("SU(4)", "15")
    so6_6 = mq.Representation("SO(6)", "6")
    so6_4 = mq.Representation("SO(6)", (0, 1, 0))
    so6_15 = mq.Representation("SO(6)", "15")

    assert su4_4.highest_weight == (1, 0, 0)
    assert so6_4.dim == 4 and so6_4.highest_weight == (0, 1, 0)
    assert su4_6.highest_weight == (0, 1, 0)
    assert so6_6.highest_weight == (1, 0, 0)
    assert su4_15.highest_weight == (1, 0, 1)
    assert so6_15.highest_weight == (0, 1, 1)

    br_usp4 = mq.decompose_irrep("SO(8)", "SU(2) + USp(4)", "28")
    br_so5 = mq.decompose_irrep("SO(8)", "SU(2) + SO(5)", "28")
    assert br_usp4 == {
        ((2,), (0, 0)): 1,
        ((0,), (2, 0)): 1,
        ((2,), (0, 1)): 1,
    }
    assert br_so5 == {
        ((2,), (0, 0)): 1,
        ((0,), (0, 2)): 1,
        ((2,), (1, 0)): 1,
    }

    br_su4 = mq.decompose_irrep("SO(9)", "SU(2) + SU(4)", "36")
    br_so6 = mq.decompose_irrep("SO(9)", "SU(2) + SO(6)", "36")
    assert br_su4 == {
        ((2,), (0, 0, 0)): 1,
        ((0,), (1, 0, 1)): 1,
        ((2,), (0, 1, 0)): 1,
    }
    assert br_so6 == {
        ((2,), (0, 0, 0)): 1,
        ((0,), (0, 1, 1)): 1,
        ((2,), (1, 0, 0)): 1,
    }

    exp_5 = {((1,), (1,)): 1, ((0,), (0,)): 1}
    assert dict(mq.decompose_irrep("SO(5)", "SU(2) + SU(2)", (1, 0))) == exp_5
    assert dict(mq.decompose_irrep("USp(4)", "SU(2) + SU(2)", (0, 1))) == exp_5
    exp_6 = {((2,), (0,)): 1, ((0,), (2,)): 1}
    assert (
        dict(mq.decompose_irrep("SO(6)", "SU(2) + SU(2)", (1, 0, 0))) == exp_6
    )
    assert (
        dict(mq.decompose_irrep("SU(4)", "SU(2) + SU(2)", (0, 1, 0))) == exp_6
    )

    assert [o.partition for o in mq.nilpotent_orbits("SO(3)")] == [
        [3],
        [1, 1, 1],
    ]
    assert [o.partition for o in mq.nilpotent_orbits("SU(2)")] == [[2], [1, 1]]
    assert [o.partition for o in mq.nilpotent_orbits("USp(2)")] == [[2], [1, 1]]
    assert mq.nilpotent_orbits("SO(3)").algebra == "B1"
    assert mq.nilpotent_orbits("USp(2)").algebra == "C1"
    assert mq.nilpotent_orbits("SU(2)").algebra == "A1"
    assert mq.get_nilpotent_orbit("SO(3)", [3]).dim_from_branching() == 2

    orbs_so4 = mq.nilpotent_orbits("SO(4)")
    assert orbs_so4.algebra == "D2"
    assert [o.partition for o in orbs_so4] == [
        [3, 1],
        [2, 2],
        [2, 2],
        [1, 1, 1, 1],
    ]
    assert orbs_so4.labels == [
        "[3, 1]",
        "[2, 2]^I",
        "[2, 2]^II",
        "[1, 1, 1, 1]",
    ]
    for orb in orbs_so4:
        assert orb.dim_from_branching() == orb.dim

    assert [o.partition for o in mq.nilpotent_orbits("SO(5)")] != [
        o.partition for o in mq.nilpotent_orbits("USp(4)")
    ]
    assert [o.partition for o in mq.nilpotent_orbits("SU(4)")] != [
        o.partition for o in mq.nilpotent_orbits("SO(6)")
    ]


def test_find_lie_algebras_by_dimension_excludes_d2_and_d3() -> None:
    """Verify `find_lie_algebras_by_dimension` omits `D2` and duplicate `D3`."""
    assert mq.find_lie_algebras_by_dimension(6, allow_combinations=False) == []
    assert mq.find_lie_algebras_by_dimension(6, allow_combinations=True) == [
        "A1 + A1"
    ]
    assert mq.find_lie_algebras_by_dimension(21, max_factors=2) == [
        "B3",
        "C3",
    ]
    assert mq.find_lie_algebras_by_dimension(21, max_factors=3) == [
        "B3",
        "C3",
        "A1 + A1 + A3",
        "A1 + A2 + B2",
    ]
    cands_15 = mq.find_lie_algebras_by_dimension(15)
    assert "D3" not in cands_15
    assert all("D2" not in c for c in cands_15)
    assert cands_15 == ["A3", "A1 + A1 + A1 + A1 + A1"]
    assert mq.find_lie_algebras_by_dimension(
        15, target_rank=3, include_u1=True
    ) == ["A3", "G2 + U1"]


def test_root_space_properties_orthogonal_roots_and_omega_duality() -> None:
    """Verify `RootSpace` orthogonal roots, `omega_matrix`, and sum weights."""
    rs = mq.RootSpace("SU(3)")
    assert rs.algebra == "A2"
    assert rs.rank == 2
    assert rs.dim == 8
    assert rs.dimension == 8
    assert len(rs.positive_roots) == 3
    assert len(rs.simple_roots) == 2
    assert rs.omega_matrix.shape == (2, 3)
    assert "RootSpace('A2'" in repr(rs)
    assert "$" in rs._repr_latex_()
    assert "<div" in rs._repr_html_()

    rs_d2 = mq.RootSpace("SO(4)")
    assert rs_d2.algebra == "D2"
    assert rs_d2.rank == 2
    assert rs_d2.dim == 6
    assert len(rs_d2.positive_roots) == 2

    rs_a0 = mq.RootSpace("A0")
    assert rs_a0.orthogonal_simple_roots.shape == (0, 0)
    assert rs_a0.omega_matrix.shape == (0, 0)
    assert rs_a0.orthogonal_positive_roots == []
    assert mq.irrep("SU(1)", "trivial").orthogonal_weights == {(): 1}

    rs_u1 = mq.RootSpace("U1")
    assert rs_u1.orthogonal_simple_roots == sp.Matrix([[1]])
    assert rs_u1.omega_matrix == sp.Matrix([[1]])
    assert mq.irrep("U1", 3).orthogonal_weights == {(sp.Integer(3),): 1}

    for spec in ("A2 + B2", "A2 + A1 + U1", "E6 + A1", "E8 + A1"):
        rs_sum = mq.RootSpace(spec)
        roots = rs_sum.orthogonal_simple_roots
        omega = rs_sum.omega_matrix
        assert roots.rows == rs_sum.rank
        for i in range(rs_sum.rank):
            row_i = roots.row(i)
            norm_sq_j_list = [
                sum(x**2 for x in roots.row(j)) for j in range(rs_sum.rank)
            ]
            for j in range(rs_sum.rank):
                row_j = roots.row(j)
                dot_ij = sum(row_i[k] * row_j[k] for k in range(roots.cols))
                if (
                    rs_sum.cartan_matrix[j, j] == 0
                    or rs_sum.cartan_matrix[i, i] == 0
                ):
                    expected = 0
                else:
                    expected = sp.simplify(2 * dot_ij / norm_sq_j_list[j])
                assert expected == int(rs_sum.cartan_matrix[i, j])
            for j in range(rs_sum.rank):
                om_i = omega.row(i)
                al_j = roots.row(j)
                norm_j = sum(x**2 for x in al_j)
                fac = 2 if rs_sum.cartan_matrix[j, j] != 0 else 1
                pairing = sp.simplify(
                    sum(
                        om_i[k] * fac * al_j[k] / norm_j
                        for k in range(roots.cols)
                    )
                )
                assert pairing == (1 if i == j else 0)

    sm_q = mq.irrep("SU(3) + SU(2) + U(1)", ((1, 0), (1,), (-2,)))
    ort_w = sm_q.orthogonal_weights
    assert sum(ort_w.values()) == 6
    assert all(pt[-1] == -2 for pt in ort_w)


def test_weyl_reflect_orbit_sorting_and_lowest_orbit() -> None:
    """Verify `weyl_reflect`, descending `orbit` sort, and `lowest_orbit`."""
    orb_a2 = mq.orbit("A2", (1, 0))
    assert len(orb_a2) == 3
    assert mq.orbit("SU(3)", "3") == orb_a2
    assert mq.dim_orbit("SU(3)", "8") == 6
    exp_su3_roots = [
        (2, -1),
        (1, 1),
        (1, -2),
        (-1, 2),
        (-1, -1),
        (-2, 1),
    ]
    assert (
        mq.lowest_orbit("SU(3)", "8")
        == mq.lowest_orbit("A2", [1, 1])
        == exp_su3_roots
    )

    rs_g2_b = mq.RootSpace("G2", slansky=False)
    rs_g2_s = mq.RootSpace("G2", slansky=True)
    assert rs_g2_b.weyl_reflect((0, 1), 1, slansky=True) == (1, -1)
    assert rs_g2_s.weyl_reflect((0, 1), 1) == (1, -1)
    assert rs_g2_s.weyl_reflect((1, 0), 0, slansky=False) == (-1, 1)

    rs_e6_b = mq.RootSpace("E6", slansky=False)
    rs_e6_s = mq.RootSpace("E6", slansky=True)
    for idx_s in range(6):
        assert rs_e6_b.weyl_reflect(
            (0, 0, 0, 0, 0, 1), idx_s, slansky=True
        ) == rs_e6_s.weyl_reflect((0, 0, 0, 0, 0, 1), idx_s)

    assert len(mq.lowest_orbit("B2")) == 4
    assert len(mq.lowest_orbit("B3")) == 6
    assert len(mq.lowest_orbit("B5")) == 10
    assert len(mq.lowest_orbit("D2")) == 2
    assert len(mq.lowest_orbit("D3")) == 4
    assert len(mq.lowest_orbit("D4")) == 8
    assert len(mq.lowest_orbit("D5")) == 10
    assert mq.lowest_orbit("A0") == [()]

    for comp_alg in ("E6 + A1", "E8 + A1", "A2 + B2"):
        with pytest.raises(
            ValueError, match="requires a single Lie algebra factor"
        ):
            mq.lowest_orbit(comp_alg)

    for alg, hw, (exp_b, exp_s, exp_low) in (
        ("E6", (1, 0, 0, 0, 0, 0), (27, 27, 27)),
        ("E7", (0, 0, 0, 0, 0, 0, 1), (56, 576, 56)),
        ("G2", (1, 0), (6, 6, 6)),
    ):
        rs_b = mq.RootSpace(alg, slansky=False)
        rs_s = mq.RootSpace(alg, slansky=True)
        orb_b = mq.orbit(alg, hw, slansky=False)
        orb_s = mq.orbit(alg, hw, slansky=True)
        low_b = mq.lowest_orbit(alg, slansky=False)
        low_s = mq.lowest_orbit(alg, slansky=True)
        assert len(orb_b) == exp_b
        assert len(orb_s) == exp_s
        assert len(low_b) == len(low_s) == exp_low
        assert (
            mq.orbit(rs_b, hw, slansky=True)
            == rs_b.orbit(hw, slansky=True)
            == orb_s
        )
        assert (
            mq.orbit(rs_s, hw, slansky=False)
            == rs_s.orbit(hw, slansky=False)
            == orb_b
        )
        assert rs_b.lowest_orbit(slansky=True) == low_s
        assert low_s != low_b
        for orb in (orb_b, orb_s, low_b, low_s):
            assert orb == sorted(orb, reverse=True)


def test_get_slansky_permutation_and_convention_conversions() -> None:
    """Verify `get_slansky_permutation` and Bourbaki/Slansky conversions."""
    assert mq.get_slansky_permutation("E6") == [0, 2, 3, 4, 5, 1]
    assert mq.get_slansky_permutation("E7") == [0, 2, 3, 4, 5, 6, 1]
    assert mq.get_slansky_permutation("E8") == [0, 2, 3, 4, 5, 6, 7, 1]
    assert mq.get_slansky_permutation("G2") == [1, 0]
    assert mq.get_slansky_permutation("F4") == [0, 1, 2, 3]
    assert mq.get_slansky_permutation("A3") == [0, 1, 2]
    assert mq.get_slansky_permutation("U1") == [0]
    assert mq.get_slansky_permutation("A0") == []
    assert mq.get_slansky_permutation(mq.RootSpace("E6")) == [0, 2, 3, 4, 5, 1]

    perm_comp = mq.get_slansky_permutation("E6 + G2 + U1")
    assert perm_comp == [0, 2, 3, 4, 5, 1, 7, 6, 8]
    assert mq.get_slansky_permutation(["E6", "G2", "U(1)"]) == perm_comp

    # Pullback identity: w_S[i] == w_B[P[i]]
    w_b_flat = (10, 20, 30, 40, 50, 60, 70, 80, 90)
    w_s_flat = mq.dynkin_bourbaki_to_slansky("E6 + G2 + U1", w_b_flat)
    assert w_s_flat == tuple(w_b_flat[idx] for idx in perm_comp)
    assert mq.dynkin_slansky_to_bourbaki("E6 + G2 + U1", w_s_flat) == w_b_flat

    w_comp_b = ((0, 1, 0, 0, 0, 0), (1,), (2,))
    w_comp_s = mq.dynkin_bourbaki_to_slansky("E6 + A1 + U1", w_comp_b)
    assert w_comp_s != w_comp_b
    assert w_comp_s == ((0, 0, 0, 0, 0, 1), (1,), (2,))
    assert (
        mq.dynkin_slansky_to_bourbaki("E6 + A1 + U1", w_comp_s) == w_comp_b
    )

    with pytest.raises(ValueError, match="Expected 6 Dynkin labels"):
        mq.dynkin_bourbaki_to_slansky("E6", (1, 0))
    with pytest.raises(ValueError, match="Expected 2 Dynkin labels"):
        mq.dynkin_slansky_to_bourbaki("G2", (1, 0, 0))


def test_slansky_equality_inheritance_and_explicit_overrides() -> None:
    r"""Verify `slansky` normalization, inheritance, and explicit overrides."""
    r7_b = mq.irrep("G2", (1, 0), slansky=False)
    r14_s = mq.irrep("G2", (1, 0), slansky=True)
    r7_s = mq.irrep("G2", "7", slansky=True)

    assert r7_b.dim == 7
    assert r14_s.dim == 14
    assert r7_b != r14_s
    assert r7_b == r7_s
    assert hash(r7_b) == hash(r7_s)
    assert len({r7_b, r7_s}) == 1

    e6_27bar_b = mq.irrep("E6", (0, 0, 0, 0, 0, 1), slansky=False)
    e6_78_s = mq.irrep("E6", (0, 0, 0, 0, 0, 1), slansky=True)
    e6_78_b = mq.irrep("E6", (0, 1, 0, 0, 0, 0), slansky=False)
    assert e6_27bar_b != e6_78_s
    assert e6_78_b == e6_78_s
    assert hash(e6_78_b) == hash(e6_78_s)

    rs_s = mq.RootSpace("E6", slansky=True)
    assert mq.parse_algebra(rs_s).slansky is True
    assert mq.parse_algebra(rs_s, slansky=False).slansky is False
    assert mq.RootSpace(rs_s).slansky is True
    assert mq.RootSpace(rs_s, slansky=False).slansky is False

    w78_s = (0, 0, 0, 0, 0, 1)
    w78_b = (0, 1, 0, 0, 0, 0)

    assert mq.irrep(rs_s, w78_s) == e6_78_b
    assert rs_s.weyl_reflect(w78_s, 5) == (0, 0, 1, 0, 0, -1)
    assert rs_s.weyl_reflect(w78_b, 1, slansky=False) == (0, -1, 0, 1, 0, 0)
    assert len(rs_s.dominant_weight_system(w78_s)) > 0
    alpha_s = rs_s.to_alpha_basis(w78_s)
    assert np.allclose(rs_s.to_omega_basis(alpha_s), w78_s)
    assert mq.dim_orbit(rs_s, w78_s) == 72
    assert mq.dim_orbit(rs_s, w78_s, slansky=False) == 27
    assert len(mq.orbit(rs_s, (1, 0, 0, 0, 0, 0))) == 27
    assert len(mq.lowest_orbit(rs_s)) == 27

    rep_inh = mq.Representation(rs_s, w78_s)
    assert rep_inh.slansky is True and rep_inh.dim == 78
    rep_ovr = mq.Representation(rs_s, w78_s, slansky=False)
    assert rep_ovr.slansky is False and rep_ovr.dim == 27

    hw78_s = mq.resolve_representation(rs_s, 78)
    assert tuple(hw78_s) == w78_s and hw78_s.slansky is True
    hw78_b = mq.resolve_representation(rs_s, 78, slansky=False)
    assert tuple(hw78_b) == w78_b and hw78_b.slansky is False

    assert mq.weyl_dimension(rs_s, w78_s) == 78
    assert mq.weyl_dimension(rs_s, w78_s, slansky=False) == 27
    assert (
        mq.casimir_invariant(rs_s, w78_s)
        == mq.casimir_invariant("E6", w78_b)
        == 12
    )
    assert (
        mq.casimir_invariant(rs_s, w78_s, slansky=False)
        == mq.casimir_invariant("E6", w78_s)
        == sp.Rational(26, 3)
    )
    assert mq.index_of(rs_s, w78_s) == 24
    assert mq.index_of(rs_s, w78_s, slansky=False) == 6

    assert mq.get_conjugate_weight(rs_s, w78_s) == w78_s
    assert mq.get_conjugate_weight(rs_s, w78_s, slansky=False) == (
        1,
        0,
        0,
        0,
        0,
        0,
    )
    assert tuple(mq.get_conjugate_irrep(hw78_s)) == w78_s
    assert mq.get_conjugate_irrep("E6", hw78_s, slansky=False) == w78_b

    assert mq.is_real_irrep(rs_s, w78_s) is True
    assert mq.is_real_irrep(rs_s, w78_s, slansky=False) is False
    assert mq.is_complex_irrep(rs_s, w78_s) is False
    assert mq.is_complex_irrep(rs_s, w78_s, slansky=False) is True
    assert mq.frobenius_schur_indicator(rs_s, w78_s) == 1
    assert mq.frobenius_schur_indicator(rs_s, w78_s, slansky=False) == 0

    assert mq.adjoint_highest_weight(rs_s) == w78_s
    assert mq.adjoint_highest_weight(rs_s, slansky=False) == w78_b
    assert tuple(mq.find_highest_weights_by_dimension(rs_s, 78)[0]) == w78_s
    assert (
        tuple(mq.find_highest_weights_by_dimension(rs_s, 78, slansky=False)[0])
        == w78_b
    )
    assert mq.find_name_by_highest_weights(rs_s, w78_s) == "78"
    assert (
        mq.find_name_by_highest_weights(rs_s, w78_s, slansky=False)
        == r"\overline{27}"
    )

    rep27_s = mq.irrep("E6", (1, 0, 0, 0, 0, 0), slansky=True)
    dec_inh = mq.decompose_product("E6", rep27_s, (0, 0, 0, 0, 1, 0))
    assert dec_inh.slansky is True and dec_inh.get(w78_s) == 1
    dec_ovr = mq.decompose_product(rep27_s, rep27_s, slansky=False)
    assert dec_ovr.slansky is False and dec_ovr.dim == 729


def test_resolve_representation_spinors_and_weight_validation() -> None:
    r"""Verify representation resolution, chiral spinors, and weight guards."""
    hw1 = mq.resolve_representation("E6", (1, 0, 0, 0, 0, 0))
    assert isinstance(hw1, HighestWeight)
    assert hw1.algebra == "E6"
    assert hw1.dim == 27
    assert hw1.name == "27"
    assert mq.resolve_representation("E6", "27") == hw1
    assert mq.resolve_representation("E6", 27) == hw1

    hw_bar = mq.resolve_representation("E6", "27bar")
    assert hw_bar == (0, 0, 0, 0, 0, 1)
    assert mq.resolve_representation("E6", "27*") == hw_bar
    assert mq.resolve_representation("E6", r"\overline{27}") == hw_bar

    assert mq.resolve_representation("SU(3)", "fundamental") == (1, 0)
    assert mq.resolve_representation("SU(3)", "antifundamental") == (0, 1)
    assert mq.resolve_representation("SU(3)", "adjoint") == (1, 1)
    assert mq.resolve_representation("SU(3)", "trivial") == (0, 0)
    assert mq.resolve_representation("SO(10)", "vector") == (1, 0, 0, 0, 0)

    with pytest.raises(ValueError, match="Ambiguous"):
        mq.resolve_representation("A2", 15)
    with pytest.raises(ValueError, match="Ambiguous"):
        mq.resolve_representation("D4", 8)

    hw_15 = mq.resolve_representation("A2", "15")
    hw_15p = mq.resolve_representation("A2", "15'")
    assert hw_15 != hw_15p and hw_15.dim == 15 and hw_15p.dim == 15

    # Odd-rank D_n chiral spinor vs cospinor resolution
    for s_pos in ("16", "16_s", "16_{s}", 16, "spinor"):
        r_pos = mq.irrep("SO(10)", s_pos)
        assert tuple(r_pos.highest_weight) == (0, 0, 0, 1, 0)
        assert r_pos.dim == 16

    for s_neg in ("16*", "16bar", r"\overline{16}", "16_c", "cospinor"):
        r_neg = mq.irrep("SO(10)", s_neg)
        assert tuple(r_neg.highest_weight) == (0, 0, 0, 0, 1)
        assert r_neg.dim == 16

    assert tuple(mq.irrep("SO(6)", "4").highest_weight) == (0, 1, 0)
    assert tuple(mq.irrep("SO(6)", 4).highest_weight) == (0, 1, 0)
    assert tuple(mq.irrep("SO(6)", "4*").highest_weight) == (0, 0, 1)
    assert tuple(mq.irrep("SO(6)", "4_c").highest_weight) == (0, 0, 1)
    assert tuple(mq.irrep("SO(14)", "64").highest_weight) == (
        0,
        0,
        0,
        0,
        0,
        1,
        0,
    )
    assert tuple(mq.irrep("SO(14)", "64_c").highest_weight) == (
        0,
        0,
        0,
        0,
        0,
        0,
        1,
    )

    with pytest.raises(ValueError, match="Ambiguous"):
        mq.irrep("SO(8)", 8)
    with pytest.raises(ValueError, match="could not be uniquely matched"):
        mq.irrep("SO(8)", "8")

    # find_highest_weights_by_dimension bounds and U(1) rejection
    bad_dims: tuple[tuple[Any, str], ...] = (
        (0, "target_dim must be >= 1"),
        (-3, "target_dim must be >= 1"),
        (True, "target_dim must be an integer >= 1"),
    )
    for bad_dim, pat in bad_dims:
        with pytest.raises(ValueError, match=pat):
            mq.find_highest_weights_by_dimension("A2", bad_dim)

    for u1_alg in ("U1", "U(1)", "A2 + U1", "SU(3) + U(1)"):
        with pytest.raises(ValueError, match=r"U\(1\)"):
            mq.find_highest_weights_by_dimension(u1_alg, 3)

    with pytest.raises(ValueError, match=r"U\(1\)"):
        mq.irrep("A2 + U1", 3)

    reps_e6 = mq.find_highest_weights_by_dimension("E6", 27)
    assert len(reps_e6) == 2
    assert {tuple(w) for w in reps_e6} == {
        (1, 0, 0, 0, 0, 0),
        (0, 0, 0, 0, 0, 1),
    }

    # Dominant Dynkin tuple validation through public entrypoints
    assert tuple(mq.HighestWeight([1, 0], algebra="A2")) == (1, 0)
    assert tuple(mq.HighestWeight((1, 0, -3), algebra="A2 + U1")) == (1, 0, -3)

    bad_weights: tuple[tuple[Any, str], ...] = (
        ((1,), "expected 2 Dynkin labels"),
        ((1, 0, 0), "expected 2 Dynkin labels"),
        ((-2, -2), "non-negative integers"),
        ((-1, 0), "non-negative integers"),
        ((True, 0), "must be integers"),
        ((1.5, 0), "must be integers"),
    )
    for bad_w, pat in bad_weights:
        for fn in (
            lambda w=bad_w: mq.resolve_representation("A2", w),
            lambda w=bad_w: mq.weyl_dimension("A2", w),
            lambda w=bad_w: mq.casimir_invariant("A2", w),
            lambda w=bad_w: mq.index_of("A2", w),
            lambda w=bad_w: mq.irrep("A2", w),
            lambda w=bad_w: mq.HighestWeight(w, algebra="A2"),
            lambda w=bad_w: mq.get_conjugate_weight("A2", w),
            lambda w=bad_w: mq.frobenius_schur_indicator("A2", w),
        ):
            with pytest.raises(ValueError, match=pat):
                fn()

    with pytest.raises(ValueError, match="non-negative integers"):
        mq.irrep("A2 + U1", (-1, 0, 2))
    assert mq.irrep("A2 + U1", (1, 0, -2)).dim == 3

    with pytest.raises(ValueError, match="non-negative"):
        HighestWeight((-1, 2), algebra="A2")

    hw_u1 = HighestWeight((1, 0, -2), algebra="A2 + U1")
    assert hw_u1.dim == 3 and hw_u1.name == "(3, -2)"
    assert repr(hw_u1) == "(3, -2): (1, 0, -2)"
    assert hw_u1._repr_latex_() == "$(3, -2) = (1, 0, -2)$"

    rep_adj = mq.irrep("A2", (1, 1))
    assert all(type(w) is tuple for w in rep_adj.weights)

    # Non-simple adjoint rejection
    for non_simple, res_pat in (
        ("SO(4)", "reducible or trivial on non-simple"),
        ("D2", "reducible or trivial on non-simple"),
        ("A0", "trivial rank-0 algebra"),
        ("SU(1)", "trivial rank-0 algebra"),
        ("A2 + A1", "reducible or trivial on non-simple"),
        ("A2 + U1", "reducible or trivial on non-simple"),
    ):
        with pytest.raises(
            ValueError, match="reducible or trivial on non-simple"
        ):
            mq.adjoint_highest_weight(non_simple)
        with pytest.raises(ValueError, match=res_pat):
            mq.resolve_representation(non_simple, "adjoint")
        with pytest.raises(ValueError, match=res_pat):
            mq.irrep(non_simple, "adjoint")

    assert mq.adjoint_highest_weight("U1") == (0,)
    r_u1_adj = mq.irrep("U1", "adjoint")
    assert tuple(r_u1_adj.highest_weight) == (0,)
    assert r_u1_adj.dim == 1 == mq.dim_of("U1")

    for simple_alg in ("A2", "B3", "C3", "D3", "D4", "E6", "F4", "G2"):
        r_adj = mq.irrep(simple_alg, "adjoint")
        assert r_adj.dim == mq.dim_of(simple_alg)

    assert "A1 + U1" in mq.get_subalgebras("SO(4)")
    assert mq.decompose_irrep("D2", "A1 + U1", (1, 1)).dim == 4


def test_representation_properties_dynkin_index_and_casimir() -> None:
    r"""Verify `Representation`, long-root `index_of`, and Casimir values."""
    rep = mq.Representation("SU(3)", "8")
    assert rep.algebra == "A2"
    assert rep.highest_weight == (1, 1)
    assert rep.dim == 8
    assert rep.dimension == 8
    assert rep.name == "8"
    assert rep.is_real is True
    assert rep.is_complex is False
    assert rep.casimir == 3
    assert rep.index == 6
    assert rep.conjugate == rep
    assert rep.conjugate_weight == (1, 1)
    assert rep.weight_multiplicity((0, 0)) == 2
    assert len(rep.weights) == 7
    assert len(rep.orthogonal_weights) == 7
    assert "Representation('A2'" in repr(rep)
    assert "$" in rep._repr_latex_()
    assert "<table" in rep._repr_html_()

    fund = mq.Representation("SU(3)", "3")
    antifund = fund.conjugate
    assert isinstance(antifund, mq.Representation)
    assert antifund.highest_weight == (0, 1)
    assert antifund.name == r"\overline{3}"
    assert fund.is_complex is True
    assert fund.is_real is False

    assert mq.weyl_dimension("SU(3)", "8") == 8
    assert mq.weyl_dimension("E6", 27) == 27
    assert mq.casimir_invariant("SU(3)", "8") == 3
    assert mq.index_of("SU(3)", "3") == 1
    assert mq.get_conjugate_weight("SU(3)", "3") == (0, 1)
    assert mq.get_conjugate_irrep(fund).highest_weight == (0, 1)
    assert mq.is_real_irrep("SU(3)", "8") is True
    assert mq.is_complex_irrep("SU(3)", "3") is True

    # Long-root normalization l(adj) == 2 * h^v across all Cartan series
    for alg in ("A3", "B3", "C3", "D4", "E6", "E7", "E8", "F4", "G2"):
        w_adj = mq.adjoint_highest_weight(alg)
        assert mq.index_of(alg, w_adj) == 2 * mq.dual_coxeter_number(alg)

    assert mq.index_of("G2", "7") == 2
    assert mq.index_of("C2", "4") == 1
    assert mq.index_of("B2", "5") == 2
    assert mq.index_of("B2", "4") == 1
    assert mq.index_of("F4", "26") == 6

    # Composite & reductive index_of and casimir_invariant (per_factor=True)
    assert mq.index_of("D2", (1, 0)) == 1
    assert mq.index_of("D2", (1, 0), per_factor=True) == (1, 0)
    assert mq.index_of("D2", (1, 1)) == 4
    assert mq.index_of("D2", (1, 1), per_factor=True) == (2, 2)
    assert mq.index_of("A2 + U1", (1, 0, 1)) == 1
    assert mq.index_of("A2 + U1", (1, 0, 1), per_factor=True) == (1, 0)

    assert (
        mq.casimir_invariant("C2 + B2", (1, 0, 0, 0))
        == mq.casimir_invariant("C2", (1, 0))
        == sp.Rational(5, 2)
    )

    cas_sum = mq.casimir_invariant(
        "A2 + A1 + U1", ((1, 0), (1,), (3,)), per_factor=True
    )
    assert cas_sum == (sp.Rational(4, 3), sp.Rational(3, 4), sp.Rational(0))
    assert sum(cas_sum) == mq.casimir_invariant(
        "A2 + A1 + U1", ((1, 0), (1,), (3,))
    )
    assert mq.casimir_invariant("D2", (1, 2), per_factor=True) == (
        sp.Rational(3, 4),
        sp.Rational(2),
    )
    assert mq.casimir_invariant("U1", (5,), per_factor=True) == (
        sp.Rational(0),
    )
    assert mq.casimir_invariant("A0", (), per_factor=True) == ()


def test_tensor_products_and_repsum_arithmetic_and_indexing() -> None:
    r"""Verify tensor products, `RepSum` algebra, formatting, and lookup."""
    fund = mq.Representation("SU(3)", "3")
    antifund = fund.conjugate
    prod = fund * antifund
    assert isinstance(prod, mq.RepSum)
    assert prod.total_dimension == 9
    assert prod.dim == 9
    assert prod.dimension == 9
    assert prod[(0, 0)] == 1
    assert prod[(1, 1)] == 1
    assert prod.by_name == {"1": 1, "8": 1}

    for hw in prod:
        assert isinstance(hw, HighestWeight)
        assert hw.algebra == "A2"
        assert hw.dim in (1, 8)

    assert set(str(prod).split(" + ")) == {"1*(0, 0)", "1*(1, 1)"}
    assert set(prod.format("names").split(" + ")) == {"1*1", "1*8"}
    assert set(prod.format("both").split(" + ")) == {
        "1*1 (0, 0)",
        "1*8 (1, 1)",
    }
    assert prod.format(style="dynkin") == prod.format(style="weights")
    assert r"\mathbf{1}" in prod.to_latex()
    assert "(0, 0)" in prod._repr_latex_()
    assert "<table" in prod._repr_html_()
    assert mq.decompose_product("SU(3)", "3", "3bar") == prod

    prod_cubed = fund * fund * fund
    assert "2*8" in prod_cubed.format("names")

    # Direct sums, scaling, and character variable kwargs
    dsum = fund + antifund
    assert isinstance(dsum, mq.RepSum)
    assert dsum.dim == 6
    assert dsum.by_name == {"3": 1, r"\overline{3}": 1}
    assert sum([fund, antifund]) == dsum

    scaled = 2 * fund
    assert isinstance(scaled, mq.RepSum) and scaled == fund * 2
    assert scaled.by_name == {"3": 2}
    assert len(0 * fund) == 0

    aug = prod + fund
    assert aug.dim == 12 and (aug - fund) == prod

    ch_vars = prod.character(variables=["x1", "x2"])
    ch_fugs = prod.character(fugacities=["x1", "x2"])
    assert sp.expand(ch_vars.expr - ch_fugs.expr) == 0
    assert (
        sp.expand(
            fund.character(variables=["x1", "x2"]).expr
            - fund.character(fugacities=["x1", "x2"]).expr
        )
        == 0
    )

    # Mixed-slansky RepSum alignment and 0 * repsum pruning
    sb = mq.decompose_product("G2", "7", "7", slansky=False)
    ss = mq.decompose_product("G2", "7", "7", slansky=True)
    assert sb == ss
    diff_bs = sb - ss
    assert len(diff_bs) == 0 and not bool(diff_bs) and diff_bs.by_name == {}
    assert len(ss - sb) == 0
    assert (sb + ss).by_name == {k: 2 * v for k, v in sb.by_name.items()}

    hw_7_s = mq.resolve_representation("G2", "7", slansky=True)
    assert tuple(hw_7_s) == (0, 1)
    manual = mq.RepSum("G2")
    manual[hw_7_s] = 1
    assert (1, 0) in manual and manual.by_name == {"7": 1}

    z_left = 0 * sb
    z_right = sb * 0
    assert len(z_left) == 0 and not bool(z_left) and str(z_left) == "0"
    assert len(z_right) == 0 and not bool(z_right)

    # RepSum index_of, slansky init, and safe __contains__ / get
    s_branch = mq.irrep("E6", 27).branch_to("D5 + U1")
    assert mq.index_of(s_branch) == 6 and s_branch.index == 6
    assert mq.index_of(s_branch, per_factor=True) == (6, 0)
    assert mq.index_of("D5 + U1", s_branch) == 6
    assert mq.index_of("D5 + U1", s_branch, per_factor=True) == (6, 0)
    assert prod.index == mq.index_of("A2", "adjoint") == 6
    assert mq.index_of(prod) == 6

    empty_e6 = mq.RepSum("E6")
    assert empty_e6.index == 0
    assert mq.index_of(empty_e6, per_factor=True) == (0,)
    assert mq.index_of(mq.RepSum("A2 + A1"), per_factor=True) == (0, 0)

    unbound = mq.RepSum(None, {(1, 0): 2})
    with pytest.raises(ValueError, match="root_space"):
        mq.index_of(unbound)
    assert mq.index_of("A2", unbound) == 2
    with pytest.raises(ValueError, match="does not match"):
        mq.index_of("A2", s_branch)

    rs_kw = mq.RepSum("E6", {(0, 0, 0, 0, 0, 1): 1}, slansky=True)
    assert rs_kw.slansky is True and rs_kw.root_space.slansky is True
    assert len(rs_kw) == 1 and rs_kw.dim == 78 and rs_kw.index == 24

    rs_b_conv = mq.RepSum(rs_kw, slansky=False)
    assert rs_b_conv.slansky is False
    assert (0, 1, 0, 0, 0, 0) in rs_b_conv and rs_b_conv.dim == 78

    s_a2 = mq.RepSum("A2", {(1, 0): 3})
    assert [1, 0] in s_a2 and s_a2.get([1, 0]) == 3
    assert ("a", "b") not in s_a2
    assert s_a2.get(("a", "b"), "fallback") == "fallback"
    assert ({1: 2},) not in s_a2 and s_a2.get(({1: 2},), None) is None
    assert ({1: 2},) not in unbound and unbound.get(({1: 2},), "none") == "none"

    assert tp_mod.__all__ == ["RepSum", "decompose_product"]
    empty_unb = mq.RepSum(mq.RepSum(None), slansky=True)
    assert empty_unb.root_space is None and dict(empty_unb) == {}
    pop_unb = mq.RepSum(
        mq.RepSum(None, {(1, 0): 2, (0, 1): 1}),
        slansky=True,
    )
    assert pop_unb.root_space is None
    assert dict(pop_unb) == {(1, 0): 2, (0, 1): 1}


def test_repsum_pickle_and_save_load_roundtrip(tmp_path: Path) -> None:
    """Verify `RepSum` survives `pickle` and `.save('*.pkl')` round-trips.

    Args:
        tmp_path (Path): Temporary directory fixture.
    """
    s_e6 = mq.irrep("E6", "27", slansky=True) * mq.irrep(
        "E6", "27", slansky=True
    )
    rt_mem = pickle.loads(pickle.dumps(s_e6))
    assert isinstance(rt_mem, mq.RepSum)
    assert rt_mem.root_space is not None
    assert rt_mem.root_space.algebra == "E6"
    assert rt_mem.root_space.slansky is True
    assert rt_mem == s_e6
    assert rt_mem.by_name == s_e6.by_name

    s_comp = mq.irrep("SU(3) + U(1)", ((1, 0), (2,))) * mq.irrep(
        "SU(3) + U(1)", ((0, 1), (-2,))
    )
    pkl_path = tmp_path / "repsum_test.pkl"
    saved = s_comp.save(pkl_path)
    loaded = mq.load(saved)
    assert isinstance(loaded, mq.RepSum)
    assert loaded == s_comp
    assert loaded.by_name == s_comp.by_name


def test_nilpotent_orbits_and_classical_shorthand_smoke() -> None:
    """Verify `NilpotentOrbit`, `NilpotentOrbitList`, and classical helpers."""
    orbits = mq.nilpotent_orbits("SU(3)")
    assert isinstance(orbits, mq.NilpotentOrbitList)
    assert len(orbits) == 3
    assert orbits.labels == ["[3]", "[2, 1]", "[1, 1, 1]"]
    assert orbits.partitions == [[3], [2, 1], [1, 1, 1]]
    assert "[2, 1]" in orbits.by_label
    assert "<table" in orbits._repr_html_()
    assert r"\begin{array}" in orbits._repr_latex_()

    orb = mq.get_nilpotent_orbit("SU(3)", [2, 1])
    assert isinstance(orb, mq.NilpotentOrbit)
    assert orb.dim == 4 and orb.dimension == 4
    assert orb.label == "[2, 1]" and orb.partition == [2, 1]
    assert "$" in orb._repr_latex_()
    assert "<table" in orb._repr_html_()

    matched = mq.NilpotentOrbitCatalog.identify_orbit("SU(3)", 4)
    assert isinstance(matched, mq.NilpotentOrbitList)
    assert len(matched) == 1
    assert matched[0].label == "[2, 1]" and matched[0].dim == 4

    assert mq.dim_su([2, 1]) == 4
    assert mq.dim_su(3, [2, 1]) == 4
    assert mq.dim_so([3, 1, 1]) == 6
    assert mq.dim_usp([2, 2]) == 6
    id_su = mq.identify_classical("SU", 3, 4)
    assert isinstance(id_su, mq.NilpotentOrbitList)
    assert id_su[0].label == "[2, 1]"


def test_canonicalize_algebra_edge_cases_and_invalid_ranks() -> None:
    """Verify composite sequence flattening, degenerate ranks, and errors."""
    assert mq.canonicalize_algebra(["U(3)", "SU(2)"]) == "A2 + U1 + A1"
    assert mq.canonicalize_algebra(["SU(1)", "SO(1)"]) == "A0"
    assert mq.canonicalize_algebra("SU(1) + SO(1)") == "A0"
    assert mq.canonicalize_algebra("B0") == "A0"
    assert mq.canonicalize_algebra("C0") == "A0"
    assert mq.canonicalize_algebra("D0") == "A0"
    assert mq.canonicalize_algebra("B1") == "A1"
    assert mq.canonicalize_algebra("C1") == "A1"
    assert mq.canonicalize_algebra("D1") == "U1"
    assert mq.canonicalize_algebra("U_1") == "U1"
    assert mq.canonicalize_algebra("Spin(5)") == "B2"
    assert mq.canonicalize_algebra("O(6)") == "D3"

    expected_dims_ranks = {
        "A0": (0, 0),
        "U1": (1, 1),
        "A1": (3, 1),
        "B3": (21, 3),
        "C3": (21, 3),
        "D4": (28, 4),
        "G2": (14, 2),
        "F4": (52, 4),
        "E6": (78, 6),
        "E7": (133, 7),
        "E8": (248, 8),
    }
    for alg, (exp_dim, exp_rk) in expected_dims_ranks.items():
        assert mq.dim_of(alg) == exp_dim
        assert mq.dimension_of(alg) == exp_dim
        assert mq.rank_of(alg) == exp_rk

    bad_specs: tuple[tuple[Any, str], ...] = (
        (123, "Expected algebra string"),
        ("", "Empty algebra specification"),
        ("   ", "Empty algebra specification"),
        ("A2 + ", "Unknown Lie algebra"),
        (" + A2", "Unknown Lie algebra"),
        ("SU(0)", "Invalid group rank"),
        ("SL(0)", "Invalid group rank"),
        ("U(0)", "Invalid group rank"),
        ("SO(0)", "requires dimension >= 1"),
        ("Spin(0)", "requires dimension >= 1"),
        ("USp(0)", "even dimension"),
        ("Sp(0)", "even dimension"),
        ("USp(1)", "even dimension"),
        ("USp(3)", "even dimension"),
        ("Sp(5)", "even dimension"),
        ("U2", "Unknown Lie algebra"),
        ("E0", "Unknown Lie algebra"),
        ("F0", "Unknown Lie algebra"),
        ("G0", "Unknown Lie algebra"),
    )
    for bad_spec, pat in bad_specs:
        with pytest.raises(ValueError, match=pat):
            mq.canonicalize_algebra(bad_spec)


def test_dynkin_bourbaki_slansky_list_inputs_and_composite_ranks() -> None:
    """Verify list inputs, rank-1 flat composites, and length validation."""
    roundtrip_cases = [
        ("E6", [1, 2, 3, 4, 5, 6], (1, 3, 4, 5, 6, 2)),
        ("E7", [1, 2, 3, 4, 5, 6, 7], (1, 3, 4, 5, 6, 7, 2)),
        ("E8", [1, 2, 3, 4, 5, 6, 7, 8], (1, 3, 4, 5, 6, 7, 8, 2)),
        ("G2", [1, 2], (2, 1)),
        ("F4", [1, 2, 3, 4], (1, 2, 3, 4)),
        ("B3", [1, 2, 3], (1, 2, 3)),
    ]
    for alg, w_b_list, exp_s in roundtrip_cases:
        assert mq.dynkin_bourbaki_to_slansky(alg, w_b_list) == exp_s
        assert mq.dynkin_slansky_to_bourbaki(alg, list(exp_s)) == tuple(
            w_b_list
        )

    # Flat tuple whose length equals len(comps) because each factor has rank 1
    assert mq.dynkin_bourbaki_to_slansky("A1 + U1", (2, -3)) == (2, -3)
    assert mq.dynkin_slansky_to_bourbaki("A1 + U1", (2, -3)) == (2, -3)
    assert mq.dynkin_bourbaki_to_slansky("A1 + U1", [2, -3]) == (2, -3)
    assert mq.dynkin_slansky_to_bourbaki("A1 + U1", [2, -3]) == (2, -3)

    nested_b = [[1, 2], [1, 2, 3, 4, 5, 6]]
    nested_s = ((2, 1), (1, 3, 4, 5, 6, 2))
    assert mq.dynkin_bourbaki_to_slansky("G2 + E6", nested_b) == nested_s
    assert mq.dynkin_slansky_to_bourbaki("G2 + E6", list(nested_s)) == (
        (1, 2),
        (1, 2, 3, 4, 5, 6),
    )

    assert mq.get_slansky_permutation(["E6 + G2", "U(2)"]) == [
        0,
        2,
        3,
        4,
        5,
        1,
        7,
        6,
        8,
        9,
    ]

    for bad_w in ((1, 0), ((1, 0),)):
        with pytest.raises(ValueError, match="Expected 3 Dynkin labels"):
            mq.dynkin_bourbaki_to_slansky("A2 + A1", bad_w)
        with pytest.raises(ValueError, match="Expected 3 Dynkin labels"):
            mq.dynkin_slansky_to_bourbaki("A2 + A1", bad_w)


def test_find_lie_algebras_by_dimension_bounds_parities_and_types() -> None:
    """Verify dimension search bounds, root parity, U(1) caps, and types."""
    bad_dim_vals: tuple[Any, ...] = (True, False, 3.5, "8")
    for bad_val in bad_dim_vals:
        with pytest.raises(TypeError, match="target_dim must be an integer"):
            mq.find_lie_algebras_by_dimension(bad_val)

    bad_opts: tuple[Any, ...] = (True, 1.5)
    for kw in ("target_rank", "max_rank", "max_u1", "max_factors"):
        for bad_opt in bad_opts:
            kw_args: dict[str, Any] = {kw: bad_opt}
            with pytest.raises(TypeError, match=f"{kw} must be an integer"):
                mq.find_lie_algebras_by_dimension(8, **kw_args)

    assert mq.find_lie_algebras_by_dimension(0) == []
    assert mq.find_lie_algebras_by_dimension(0, include_u1=True) == []
    assert mq.find_lie_algebras_by_dimension(-3, include_u1=True) == []
    assert mq.find_lie_algebras_by_dimension(8, target_rank=0) == []
    assert mq.find_lie_algebras_by_dimension(8, max_rank=0) == []
    assert (
        mq.find_lie_algebras_by_dimension(3, target_rank=4, include_u1=True)
        == []
    )
    assert mq.find_lie_algebras_by_dimension(
        1, target_rank=1, include_u1=True
    ) == ["U1"]
    assert mq.find_lie_algebras_by_dimension(
        2, target_rank=2, include_u1=True
    ) == ["U1 + U1"]

    # Root count dim - rank must be even (mod 2), including when dim - rank == 2
    assert mq.find_lie_algebras_by_dimension(4, include_u1=True) == [
        "A1 + U1",
        "U1 + U1 + U1 + U1",
    ]
    assert mq.find_lie_algebras_by_dimension(
        4, target_rank=2, include_u1=True
    ) == ["A1 + U1"]
    assert (
        mq.find_lie_algebras_by_dimension(4, target_rank=3, include_u1=True)
        == []
    )

    # Exact upper-bound filters on max_rank, max_u1, and max_factors
    assert mq.find_lie_algebras_by_dimension(8, max_rank=2) == ["A2"]
    assert mq.find_lie_algebras_by_dimension(8, max_rank=1) == []
    assert mq.find_lie_algebras_by_dimension(
        4, include_u1=True, max_factors=2
    ) == ["A1 + U1"]
    assert mq.find_lie_algebras_by_dimension(4, include_u1=True, max_u1=1) == [
        "A1 + U1"
    ]
    assert mq.find_lie_algebras_by_dimension(4, include_u1=True, max_u1=0) == []
    assert (
        mq.find_lie_algebras_by_dimension(4, include_u1=True, max_u1=-1) == []
    )

    # Single-algebra (allow_combinations=False) constraints and boundaries
    assert mq.find_lie_algebras_by_dimension(
        1, include_u1=True, allow_combinations=False
    ) == ["U1"]
    assert (
        mq.find_lie_algebras_by_dimension(
            1, include_u1=False, allow_combinations=False
        )
        == []
    )
    assert mq.find_lie_algebras_by_dimension(
        1, include_u1=True, allow_combinations=False, max_u1=1
    ) == ["U1"]
    assert (
        mq.find_lie_algebras_by_dimension(
            1, include_u1=True, allow_combinations=False, max_u1=0
        )
        == []
    )
    assert mq.find_lie_algebras_by_dimension(
        8, allow_combinations=False, target_rank=2, max_rank=2, max_factors=1
    ) == ["A2"]
    assert (
        mq.find_lie_algebras_by_dimension(
            8, allow_combinations=False, target_rank=3
        )
        == []
    )
    assert (
        mq.find_lie_algebras_by_dimension(
            8, allow_combinations=False, max_rank=1
        )
        == []
    )
    assert (
        mq.find_lie_algebras_by_dimension(
            8, allow_combinations=False, max_factors=0
        )
        == []
    )
    # Isomorphic C2 == B2 is deduplicated to B2; non-isomorphic B3/C3 both kept
    assert mq.find_lie_algebras_by_dimension(10, allow_combinations=False) == [
        "B2"
    ]
    assert mq.find_lie_algebras_by_dimension(21, allow_combinations=False) == [
        "B3",
        "C3",
    ]
    assert mq.find_lie_algebras_by_dimension(14, allow_combinations=False) == [
        "G2"
    ]
    assert mq.find_lie_algebras_by_dimension(28, allow_combinations=False) == [
        "D4"
    ]
    assert mq.find_lie_algebras_by_dimension(52, allow_combinations=False) == [
        "F4"
    ]
    assert mq.find_lie_algebras_by_dimension(78, allow_combinations=False) == [
        "B6",
        "C6",
        "E6",
    ]
    assert mq.find_lie_algebras_by_dimension(
        133, allow_combinations=False
    ) == ["E7"]
    assert mq.find_lie_algebras_by_dimension(
        248, allow_combinations=False
    ) == ["E8"]
    cands_28 = mq.find_lie_algebras_by_dimension(28)
    assert "D4" in cands_28 and "G2 + G2" in cands_28
    assert mq.find_lie_algebras_by_dimension(248, max_factors=1) == ["E8"]
    assert mq.find_lie_algebras_by_dimension(248, max_rank=2) == []
    assert mq.find_lie_algebras_by_dimension(133, max_rank=4) == []
    assert mq.find_lie_algebras_by_dimension(52, max_factors=2) == [
        "F4",
        "A4 + D4",
    ]
    assert mq.find_lie_algebras_by_dimension(
        53, target_rank=5, include_u1=True
    ) == ["F4 + U1"]


def test_valid_affine_twists_kac_marks_and_coxeter_numbers() -> None:
    """Verify untwisted/twisted Kac marks, twists, and Coxeter numbers."""
    expected_twists = {
        "A1": (1,),
        "A2": (1, 2),
        "A4": (1, 2),
        "B2": (1,),
        "B3": (1,),
        "C2": (1,),
        "C3": (1,),
        "D3": (1, 2),
        "D4": (1, 2, 3),
        "D5": (1, 2),
        "D4^(3)": (1, 2, 3),
        "E6": (1, 2),
        "E7": (1,),
        "E8": (1,),
        "F4": (1,),
        "G2": (1,),
    }
    for alg, exp_tw in expected_twists.items():
        assert mq.valid_affine_twists(alg) == exp_tw
    assert mq.valid_affine_twists(mq.RootSpace("SO(8)")) == (1, 2, 3)

    for non_simple in ("A0", "U1", "D2", "SO(4)", "A2 + A1", "A2 + U1"):
        with pytest.raises(ValueError, match="require a simple Lie algebra"):
            mq.valid_affine_twists(non_simple)
        with pytest.raises(ValueError, match="require a simple Lie algebra"):
            mq.kac_marks(non_simple)
        with pytest.raises(ValueError, match="require a simple Lie algebra"):
            mq.coxeter_number(non_simple)
        with pytest.raises(ValueError, match="require a simple Lie algebra"):
            mq.dual_coxeter_number(non_simple)

    # Untwisted (ell = 1) Kac marks, dual comarks, and (dual) Coxeter numbers
    untwisted_cases = [
        ("A1", (1, 1), (1, 1), 2, 2),
        ("A3", (1, 1, 1, 1), (1, 1, 1, 1), 4, 4),
        ("B2", (1, 1, 2), (1, 1, 1), 4, 3),
        ("B4", (1, 1, 2, 2, 2), (1, 1, 2, 2, 1), 8, 7),
        ("C2", (1, 2, 1), (1, 1, 1), 4, 3),
        ("C4", (1, 2, 2, 2, 1), (1, 1, 1, 1, 1), 8, 5),
        ("D3", (1, 1, 1, 1), (1, 1, 1, 1), 4, 4),
        ("D5", (1, 1, 2, 2, 1, 1), (1, 1, 2, 2, 1, 1), 8, 8),
        ("E6", (1, 1, 2, 2, 3, 2, 1), (1, 1, 2, 2, 3, 2, 1), 12, 12),
        ("E7", (1, 2, 2, 3, 4, 3, 2, 1), (1, 2, 2, 3, 4, 3, 2, 1), 18, 18),
        (
            "E8",
            (1, 2, 3, 4, 6, 5, 4, 3, 2),
            (1, 2, 3, 4, 6, 5, 4, 3, 2),
            30,
            30,
        ),
        ("F4", (1, 2, 3, 4, 2), (1, 2, 3, 2, 1), 12, 9),
        ("G2", (1, 3, 2), (1, 1, 2), 6, 4),
    ]
    for alg, exp_m, exp_dm, exp_h, exp_hv in untwisted_cases:
        assert mq.kac_marks(alg) == exp_m
        assert mq.kac_marks(alg, dual=True) == exp_dm
        assert mq.kac_marks(alg, include_affine=False) == exp_m[1:]
        assert mq.kac_marks(alg, dual=True, include_affine=False) == exp_dm[1:]
        assert mq.affine_marks(alg) == exp_m
        assert mq.affine_marks(alg, dual=True) == exp_dm
        assert mq.coxeter_number(alg) == exp_h
        assert mq.dual_coxeter_number(alg) == exp_hv

    # Slansky convention inheritance and explicit override on RootSpace
    rs_e6_s = mq.RootSpace("E6", slansky=True)
    assert mq.kac_marks(rs_e6_s, include_affine=False) == (1, 2, 3, 2, 1, 2)
    assert mq.kac_marks(rs_e6_s, slansky=False, include_affine=False) == (
        1,
        2,
        2,
        3,
        2,
        1,
    )
    assert mq.affine_marks(
        "G2", dual=True, include_affine=False, slansky=True
    ) == (2, 1)

    # Twisted (ell = 2, 3) Kac marks and dual comarks
    twisted_cases = [
        ("A2", 2, (1, 2), (2, 1)),
        ("A4", 2, (1, 2, 2), (2, 2, 1)),
        ("A3", 2, (1, 1, 1), (1, 1, 2)),
        ("A5", 2, (1, 1, 2, 1), (1, 1, 2, 2)),
        ("D3", 2, (1, 1, 1), (1, 2, 1)),
        ("D5", 2, (1, 1, 1, 1, 1), (1, 2, 2, 2, 1)),
        ("E6", 2, (1, 2, 3, 2, 1), (1, 2, 3, 4, 2)),
        ("D4", 3, (1, 2, 1), (1, 2, 3)),
    ]
    for alg, ell, exp_m, exp_dm in twisted_cases:
        aff_str = f"{alg}^({ell})"
        assert mq.kac_marks(aff_str) == exp_m
        assert mq.kac_marks(alg, twist=ell) == exp_m
        assert mq.kac_marks(aff_str, twist=ell) == exp_m
        assert mq.kac_marks(aff_str, dual=True) == exp_dm
        assert mq.kac_marks(alg, twist=ell, include_affine=False) == exp_m[1:]
        assert (
            mq.affine_marks(alg, twist=ell, dual=True, include_affine=False)
            == exp_dm[1:]
        )

    with pytest.raises(ValueError, match="Conflicting twist"):
        mq.kac_marks("E6^(2)", twist=1)
    for bad_alg, bad_tw in (
        ("A1", 2),
        ("B3", 2),
        ("E6", 3),
        ("D4", 4),
    ):
        with pytest.raises(ValueError, match="admissible twists"):
            mq.kac_marks(bad_alg, twist=bad_tw)
    bad_twist_types: tuple[Any, ...] = (True, 2.0)
    for bad_type in bad_twist_types:
        with pytest.raises(TypeError, match="twist must be an integer"):
            mq.kac_marks("E6", twist=bad_type)



def test_variadic_decompose_product_and_zero_algebra_tokens() -> None:
    """Verify variadic `decompose_product` and `'0'`/`'-'` canonicalization."""
    assert mq.canonicalize_algebra("0") == "A0"
    assert mq.canonicalize_algebra("-") == "A0"
    assert mq.rank_of("0") == 0
    assert mq.dim_of("-") == 0

    prod3 = mq.decompose_product("E6", "27", "27", "27")
    assert prod3.dimension == 27**3
    assert prod3.root_space is not None
    assert not prod3.root_space.slansky
    assert prod3[(0, 0, 0, 0, 0, 0)] == 1

    r27 = mq.irrep("E6", "27")
    prod3_bound = mq.decompose_product(r27, r27, r27)
    assert prod3_bound == prod3

    bad_slansky: Any = "invalid"
    with pytest.raises(TypeError, match="slansky must be a bool or None"):
        mq.decompose_product("A2", "3", "3", slansky=bad_slansky)
