"""Tests for compact Lie groups, Kac/Chevalley automorphisms, and anomalies."""

from __future__ import annotations

import time
import warnings
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest

import mqtools as mq
import mqtools.liealgebras.groups as groups_mod


def test_top_level_group_automorphism_exports_and_spin_canonicalization() -> (
    None
):
    """Verify public group/automorphism/anomaly exports and `Spin(M)` names."""
    expected_symbols = (
        "AffineDiagramHomomorphism",
        "GlobalLieGroup",
        "KacAutomorphism",
        "LieGroupCenter",
        "LiftingObstruction",
        "adjoint_group",
        "affine_diagram_automorphisms",
        "affine_marks",
        "canonical_automorphism_lift",
        "center_of",
        "global_forms",
        "kac_automorphism",
        "kac_automorphisms",
        "kac_marks",
        "lie_group",
        "lifting_obstruction",
        "outer_automorphism_group",
        "simply_connected_group",
        "stiefel_whitney_obstruction",
        "valid_affine_twists",
    )
    for name in expected_symbols:
        assert hasattr(mq, name), f"Missing top-level export: {name}"
        assert name in mq.__all__, f"{name} missing from mqtools.__all__"
        assert hasattr(mq.liealgebras, name)
        assert name in mq.liealgebras.__all__

    for submod in ("anomalies", "automorphisms", "groups"):
        assert hasattr(mq.liealgebras, submod)
        assert submod in mq.liealgebras.__all__

    assert mq.canonicalize_algebra("Spin(10)") == "D5"
    assert mq.canonicalize_algebra("Spin(7)") == "B3"
    assert mq.canonicalize_algebra("Spin(4)") == "D2"
    assert mq.canonicalize_algebra("Spin(3)") == "A1"
    assert mq.center_of("Spin(10)").group_name == "Z4"
    assert mq.center_of("Spin(8)").group_name == "Z2 x Z2"
    assert mq.dim_of("Spin(10)") == 45
    assert mq.rank_of("Spin(10)") == 5


@pytest.mark.parametrize(
    ("spec", "alg", "twist", "expected_marks", "expected_comarks"),
    [
        ("A2^(2)", "A2", 2, (1, 2), (2, 1)),
        ("A4^(2)", "A4", 2, (1, 2, 2), (2, 2, 1)),
        ("A6^(2)", "A6", 2, (1, 2, 2, 2), (2, 2, 2, 1)),
        ("A8^(2)", "A8", 2, (1, 2, 2, 2, 2), (2, 2, 2, 2, 1)),
        ("A3^(2)", "A3", 2, (1, 1, 1), (1, 1, 2)),
        ("A5^(2)", "A5", 2, (1, 1, 2, 1), (1, 1, 2, 2)),
        ("D4^(2)", "D4", 2, (1, 1, 1, 1), (1, 2, 2, 1)),
        ("D5^(2)", "D5", 2, (1, 1, 1, 1, 1), (1, 2, 2, 2, 1)),
        ("E6^(2)", "E6", 2, (1, 2, 3, 2, 1), (1, 2, 3, 4, 2)),
        ("D4^(3)", "D4", 3, (1, 2, 1), (1, 2, 3)),
    ],
)
def test_twisted_affine_kac_marks_comarks_and_cartan_nullspaces(
    spec: str,
    alg: str,
    twist: int,
    expected_marks: tuple[int, ...],
    expected_comarks: tuple[int, ...],
) -> None:
    """Verify twisted affine Kac marks, comarks, and Cartan matrix kernels.

    Args:
        spec (str): Twisted affine Kac--Moody specification string.
        alg (str): Underlying finite simple Lie algebra label.
        twist (int): Outer twist order `ell` in `{2, 3}`.
        expected_marks (tuple[int, ...]): Expected Kac marks `(a_0, ..., a_m)`.
        expected_comarks (tuple[int, ...]): Expected dual comarks
            `(a_0^v, ..., a_m^v)`.
    """
    assert twist in mq.valid_affine_twists(alg)
    marks_by_spec = mq.kac_marks(spec)
    marks_by_kw = mq.kac_marks(alg, twist=twist)
    comarks_by_spec = mq.kac_marks(spec, dual=True)
    comarks_by_kw = mq.kac_marks(alg, twist=twist, dual=True)
    assert marks_by_spec == expected_marks
    assert marks_by_kw == expected_marks
    assert comarks_by_spec == expected_comarks
    assert comarks_by_kw == expected_comarks
    assert marks_by_kw[0] == 1

    rs = mq.RootSpace(alg)
    tilde_a = rs.affine_cartan_matrix(twist=twist)
    a_vec = np.array(marks_by_kw, dtype=int)
    av_vec = np.array(comarks_by_kw, dtype=int)
    assert np.array_equal(a_vec @ tilde_a, np.zeros(len(a_vec), dtype=int))
    assert np.array_equal(tilde_a @ av_vec, np.zeros(len(av_vec), dtype=int))

    # For A_{2k}^(2), a_0^v == 2 and deleting node 0 yields B_k (k >= 2)
    if alg.startswith("A") and int(alg[1:]) % 2 == 0 and twist == 2:
        k = int(alg[1:]) // 2
        assert comarks_by_kw[0] == 2
        if k >= 2:
            assert np.array_equal(
                tilde_a[1:, 1:], mq.RootSpace(f"B{k}").cartan_matrix
            )


def test_invalid_twisted_affine_requests() -> None:
    """Verify `ValueError` for simple Lie algebras without outer twists."""
    assert mq.valid_affine_twists("A1") == (1,)
    assert mq.valid_affine_twists("E7") == (1,)
    assert mq.valid_affine_twists("D4") == (1, 2, 3)

    with pytest.raises(ValueError, match="admissible twists"):
        mq.kac_marks("A1", twist=2)
    with pytest.raises(ValueError, match="admissible twists"):
        mq.RootSpace("E7").affine_cartan_matrix(twist=2)


def test_lie_group_centers_coweight_lift_and_global_forms() -> None:
    """Verify centers, `> 4096` SNF coweight lifts, and global group forms."""
    expected_centers = {
        "A1": ("Z2", 2),
        "A2": ("Z3", 3),
        "A3": ("Z4", 4),
        "B3": ("Z2", 2),
        "C3": ("Z2", 2),
        "D4": ("Z2 x Z2", 4),
        "D5": ("Z4", 4),
        "E6": ("Z3", 3),
        "E7": ("Z2", 2),
        "E8": ("1", 1),
        "F4": ("1", 1),
        "G2": ("1", 1),
    }
    for alg, (gname, order) in expected_centers.items():
        cnt = mq.center_of(alg)
        assert cnt.group_name == gname and cnt.order == order

    # Above 4096 minuscule combinations (4^7 = 16384 > 4096): Smith lift
    ctr_7d4 = mq.center_of(" + ".join(["D4"] * 7))
    target_z = (1,) + (0,) * (len(ctr_7d4.identity) - 1)
    cw_lift = ctr_7d4.coweight_representative(target_z)
    assert ctr_7d4.project_coweight(cw_lift) == target_z

    d4_forms = {g.name: g for g in mq.global_forms("D4")}
    assert set(d4_forms) == {"Spin(8)", "SO(8)", "Ss(8)", "Sc(8)", "PSO(8)"}

    vec_8v = (1, 0, 0, 0)
    adj_28 = (0, 1, 0, 0)
    spin_8s = (0, 0, 1, 0)
    cospin_8c = (0, 0, 0, 1)

    assert d4_forms["Spin(8)"].allows_representation(vec_8v)
    assert d4_forms["Spin(8)"].allows_representation(spin_8s)
    assert d4_forms["Spin(8)"].allows_representation(cospin_8c)

    assert d4_forms["SO(8)"].allows_representation(vec_8v)
    assert not d4_forms["SO(8)"].allows_representation(spin_8s)
    assert not d4_forms["SO(8)"].allows_representation(cospin_8c)

    assert d4_forms["Ss(8)"].allows_representation(spin_8s)
    assert not d4_forms["Ss(8)"].allows_representation(vec_8v)
    assert not d4_forms["Ss(8)"].allows_representation(cospin_8c)

    assert d4_forms["Sc(8)"].allows_representation(cospin_8c)
    assert not d4_forms["Sc(8)"].allows_representation(vec_8v)
    assert not d4_forms["Sc(8)"].allows_representation(spin_8s)

    assert d4_forms["PSO(8)"].allows_representation(adj_28)
    assert not d4_forms["PSO(8)"].allows_representation(vec_8v)

    assert mq.GlobalLieGroup("PSU(2)") == mq.GlobalLieGroup("SO(3)")
    forms_su2_sq = mq.global_forms("SO(4)")
    names = [g.name for g in forms_su2_sq]
    assert len(forms_su2_sq) == 5
    assert "SU(2) x SU(2)" in names
    assert "PSU(2) x PSU(2)" in names
    assert "(SU(2) x SU(2))/Z2" in names

    diag_so4 = mq.GlobalLieGroup("(SU(2) x SU(2))/Z2")
    assert diag_so4 == mq.GlobalLieGroup("SO(4)")
    assert diag_so4.allows_representation((1, 1))
    assert not diag_so4.allows_representation((1, 0))
    assert not diag_so4.allows_representation((0, 1))

    g_z6 = mq.GlobalLieGroup("(SU(3) x SU(2))/Z6")
    assert g_z6.is_adjoint
    assert g_z6.fundamental_group_order == 6
    assert g_z6.center_order == 1


def test_lie_group_factory_suffixes_overrides_and_isomorphisms() -> None:
    """Verify `lie_group` suffixes, overrides, equality, and isomorphisms."""
    e6_sc = mq.lie_group("E6_sc")
    e6_adj = mq.lie_group("E6_adj")
    assert e6_sc.algebra == "E6" and e6_sc.is_simply_connected
    assert e6_adj.algebra == "E6" and e6_adj.is_adjoint
    assert e6_adj.name == "E6/Z3"

    d4_sc = mq.lie_group("D4_simply_connected")
    d4_adj = mq.lie_group("D4_adjoint")
    assert d4_sc.name == "Spin(8)" and d4_sc.is_simply_connected
    assert d4_adj.name == "PSO(8)" and d4_adj.is_adjoint

    g_su4 = mq.lie_group("SU(4)")
    g_psu4 = mq.lie_group(g_su4, quotient="adjoint")
    assert g_psu4.name == "PSU(4)" and g_psu4.is_adjoint
    g_so6 = mq.lie_group(g_su4, quotient=[(2,)])
    assert g_so6.quotient_subgroup == ((0,), (2,))
    assert not g_so6.is_simply_connected and not g_so6.is_adjoint

    g_e6_z3 = mq.lie_group("E6/Z3", slansky=False)
    g_e6_sl = mq.lie_group(g_e6_z3, slansky=True)
    assert g_e6_sl.slansky is True and g_e6_sl.is_adjoint is True

    so10 = mq.lie_group("SO(10)")
    so10_q = mq.lie_group("D5", quotient=[(2,)])
    assert so10 == so10_q and hash(so10) == hash(so10_q)
    assert len({so10, so10_q, mq.lie_group("PSO(10)")}) == 2

    assert mq.lie_group("Spin(5)").is_isomorphic_to("USp(4)")
    assert mq.lie_group("SO(5)").is_isomorphic_to("PUSp(4)")
    assert not mq.lie_group("Spin(5)").is_isomorphic_to("SO(5)")

    assert mq.lie_group("Spin(6)").is_isomorphic_to("SU(4)")
    assert mq.lie_group("SO(6)").is_isomorphic_to("SU(4)/Z2")
    assert mq.lie_group("PSO(6)").is_isomorphic_to("PSU(4)")
    assert mq.lie_group("SO(6)") != mq.lie_group("SU(4)/Z2")

    so8 = mq.lie_group("SO(8)")
    ss8 = mq.lie_group("Ss(8)")
    sc8 = mq.lie_group("Sc(8)")
    assert so8 != ss8 and ss8 != sc8
    assert so8.is_isomorphic_to(ss8) and so8.is_isomorphic_to(sc8)
    assert not so8.is_isomorphic_to("Spin(8)")
    assert not so8.is_isomorphic_to("PSO(8)")

    so12 = mq.lie_group("SO(12)")
    ss12 = mq.lie_group("Ss(12)")
    sc12 = mq.lie_group("Sc(12)")
    assert ss12.is_isomorphic_to(sc12) and not so12.is_isomorphic_to(ss12)

    c_ab = mq.center_of("SU(3) + SU(2)")
    c_ba = mq.center_of("SU(2) + SU(3)")
    g_ab = mq.lie_group(
        "SU(3) + SU(2)", quotient=[c_ab.project_coweight((0, 0, 1))]
    )
    g_ba = mq.lie_group(
        "SU(2) + SU(3)", quotient=[c_ba.project_coweight((1, 0, 0))]
    )
    assert g_ab.is_isomorphic_to(g_ba)

    assert len(mq.global_forms("D4")) == 5
    assert [
        g.name for g in mq.global_forms("D4", up_to_isomorphism=True)
    ] == ["Spin(8)", "SO(8)", "PSO(8)"]
    assert len(mq.global_forms("D6")) == 5
    assert [
        g.name for g in mq.global_forms("D6", up_to_isomorphism=True)
    ] == ["Spin(12)", "SO(12)", "Ss(12)", "PSO(12)"]


def test_admits_representation_slansky_nested_weights_and_validation() -> None:
    """Verify `admits_representation` on Slansky, nested tuples, and sums."""
    hw_78_b = mq.resolve_representation("E6", 78, slansky=False)
    hw_27_b = mq.resolve_representation("E6", 27, slansky=False)
    hw_78_s = mq.resolve_representation("E6", 78, slansky=True)
    hw_27_s = mq.resolve_representation("E6", 27, slansky=True)

    g_sl = mq.lie_group("E6/Z3", slansky=True)
    g_bo = mq.lie_group("E6/Z3", slansky=False)

    assert g_sl.universal_cover_center.character_phase(hw_78_b, (1,)) == 0
    assert g_sl.admits_representation(hw_78_b) is True
    assert g_sl.admits_representation(hw_27_b) is False
    assert g_bo.admits_representation(hw_78_s) is True
    assert g_bo.admits_representation(hw_27_s) is False

    rs_b = mq.RootSpace("E6", slansky=False)
    rep_sum_78 = mq.RepSum(rs_b, {tuple(hw_78_b): 1})
    assert g_sl.admits_representation(rep_sum_78) is True

    c_so4 = mq.center_of("SO(4)")
    assert c_so4.character_phase(((1,), (1,)), (1, 1)) == Fraction(0, 1)
    assert c_so4.character_phase(((1,), (0,)), (1, 1)) == Fraction(1, 2)

    so4 = mq.lie_group("SO(4)")
    assert so4.admits_representation(((1,), (1,))) is True
    assert so4.admits_representation(((1,), (0,))) is False

    g_prod = mq.lie_group("(SU(6) x SU(4))/Z2")
    assert g_prod.admits_representation(((1, 0, 0, 0, 0), (1, 0, 0))) is True
    assert g_prod.admits_representation(((1, 0, 0, 0, 0), (0, 0, 0))) is False

    with pytest.raises(ValueError, match="Nested composite weight"):
        c_so4.character_phase(((1,),), (1, 1))
    with pytest.raises(ValueError, match="expects 1 Dynkin"):
        c_so4.character_phase(((1, 0), (1,)), (1, 1))

    v8 = mq.irrep("D4", [1, 0, 0, 0])
    s8 = mq.irrep("D4", [0, 0, 1, 0])
    c8 = mq.irrep("D4", [0, 0, 0, 1])
    so8 = mq.lie_group("SO(8)")
    pso8 = mq.lie_group("PSO(8)")
    assert so8.admits_representation(v8) is True
    assert so8.admits_representation(s8) is False
    assert so8.admits_representation(s8 * s8) is True
    assert so8.admits_representation(s8 * c8) is True
    assert so8.admits_representation(v8 * s8) is False
    assert pso8.admits_representation(s8 * c8) is False
    assert pso8.admits_representation(s8 * s8) is True

    rep_su3 = mq.irrep("SU(3)", "3")
    hw_su3 = mq.resolve_representation("SU(3)", "3")
    sum_su3 = mq.RepSum("A2", {(1, 0): 1})
    g_so5 = mq.lie_group("SO(5)")
    cnt_d4 = mq.center_of("D4")
    for obj in (rep_su3, hw_su3, sum_su3):
        with pytest.raises(ValueError, match="does not match"):
            g_so5.admits_representation(obj)
        with pytest.raises(ValueError, match="does not match"):
            cnt_d4.character_phase(obj, (1, 0))


def test_kac_automorphisms_grading_global_conjugacy_and_validation() -> None:
    """Verify Kac classification, global-group torsion order, and int guards."""
    phi = mq.kac_automorphism("E6", (0, 1, 0, 0, 0, 0, 1), slansky=False)
    assert phi.algebra == "E6" and phi.twist == 1 and phi.order == 2
    assert phi.fixed_subalgebra == "D5 + U1"
    assert phi.active_nodes == (1, 6) and phi.zero_nodes == (0, 2, 3, 4, 5)
    assert phi.coweight == (1, 0, 0, 0, 0, 1)

    phi_sl = phi.in_slansky()
    assert phi_sl.slansky is True
    assert phi_sl.fixed_subalgebra == phi.fixed_subalgebra
    assert phi_sl.in_bourbaki() == phi

    phi_tw2 = mq.kac_automorphism("E6^(2)", (0, 1, 0, 0, 0))
    assert phi_tw2.algebra == "E6" and phi_tw2.twist == 2 and phi_tw2.order == 4
    assert phi_tw2.fixed_subalgebra == "A1 + B3"

    ka_tw2_u1 = mq.kac_automorphism("E6^(2)", (1, 0, 0, 0, 1))
    assert ka_tw2_u1.twist == 2
    assert ka_tw2_u1.fixed_subalgebra == "C3 + U1"
    assert ka_tw2_u1.fixed_u1_rank == len(ka_tw2_u1.active_nodes) - 1 == 1
    assert sum(ka_tw2_u1.grading_dimensions) == 78

    phi_tw3 = mq.kac_automorphism("D4^(3)", (0, 0, 1))
    assert phi_tw3.algebra == "D4" and phi_tw3.twist == 3 and phi_tw3.order == 3
    assert phi_tw3.fixed_subalgebra == "A2"

    cls_tw2 = mq.kac_automorphisms("E6^(2)", 2)
    assert sorted(c.fixed_subalgebra for c in cls_tw2) == ["C4", "F4"]

    with pytest.raises(ValueError, match="conflicts with explicit twist"):
        mq.kac_automorphism("E6^(2)", (0, 1, 0, 0, 0), twist=1)

    e6_inv = mq.kac_automorphisms("E6", order=2)
    assert {a.fixed_subalgebra for a in e6_inv} == {
        "A1 + A5",
        "D5 + U1",
        "F4",
        "C4",
    }
    for aut in e6_inv:
        dims = aut.grading_dimensions
        assert sum(dims) == mq.dim_of("E6") == 78
        assert dims[0] == mq.dim_of(aut.fixed_subalgebra)

    b_e6_3 = mq.kac_automorphisms("E6", order=3, twist=1, slansky=False)
    s_e6_3 = mq.kac_automorphisms("E6", order=3, twist=1, slansky=True)
    assert {a.fixed_subalgebra for a in b_e6_3} == {
        a.fixed_subalgebra for a in s_e6_3
    }

    assert (
        len(
            mq.kac_automorphisms(
                "A2", order=3, faithful_only=False, conjugacy="SU(3)"
            )
        )
        == 4
    )
    assert (
        len(
            mq.kac_automorphisms(
                "A2", order=3, faithful_only=False, conjugacy="PSU(3)"
            )
        )
        == 4
    )
    assert (
        len(
            mq.kac_automorphisms(
                "D5", order=2, faithful_only=False, conjugacy="SO(10)"
            )
        )
        == 6
    )

    # Exact torsion order N in G = G_sc / Z_quot and adjoint_faithful
    su2 = mq.lie_group("SU(2)")
    assert [x.kac_labels for x in su2.torsion_homomorphisms(2)] == [(0, 2)]
    assert su2.torsion_homomorphisms(2, adjoint_faithful=True) == []
    assert [
        x.kac_labels for x in mq.kac_automorphisms("A1", 2, conjugacy=su2)
    ] == [(0, 2)]

    su4 = mq.lie_group("SU(4)")
    labels_su4 = [x.kac_labels for x in su4.torsion_homomorphisms(4)]
    assert (0, 4, 0, 0) in labels_su4 and (0, 0, 0, 4) in labels_su4
    assert (0, 0, 4, 0) not in labels_su4

    spin8 = mq.lie_group("Spin(8)")
    so8 = mq.lie_group("SO(8)")
    pso8 = mq.lie_group("PSO(8)")
    assert len(spin8.torsion_homomorphisms(2)) == 4
    assert len(so8.torsion_homomorphisms(2)) == 4
    assert len(pso8.torsion_homomorphisms(2)) == 4
    assert len(spin8.torsion_homomorphisms(2, adjoint_faithful=True)) == 1
    assert len(so8.torsion_homomorphisms(2, adjoint_faithful=True)) == 3
    assert len(pso8.torsion_homomorphisms(2, adjoint_faithful=True)) == 4

    psu3 = mq.lie_group("PSU(3)")
    psu3_labels = {x.kac_labels for x in psu3.torsion_homomorphisms(3)}
    assert len(psu3_labels) == 3 and (1, 1, 1) in psu3_labels
    su3 = mq.lie_group("SU(3)")
    assert len(su3.torsion_homomorphisms(3)) == 3
    assert [
        x.kac_labels
        for x in su3.torsion_homomorphisms(3, adjoint_faithful=True)
    ] == [(1, 1, 1)]

    # Post-init validation and strict integer checks
    ka = mq.KacAutomorphism("SU(3)", 2, 2, 1, [1, 1, 0])
    assert ka.algebra == "A2" and ka.kac_labels == (1, 1, 0)
    assert isinstance(hash(ka), int)

    with pytest.raises(ValueError):
        mq.KacAutomorphism("A2", 5, 2, 1, (1, 1, 0))
    with pytest.raises(ValueError):
        mq.KacAutomorphism("A2", 2, 2, 1, (1, -1, 2))

    for bad_int in (True, False, 2.0):
        with pytest.raises(TypeError, match="integer"):
            mq.kac_automorphisms("A2", bad_int)  # type: ignore[arg-type]
        with pytest.raises(TypeError, match="integer"):
            mq.lie_group("SU(3)").torsion_homomorphisms(bad_int)  # type: ignore[arg-type]
        with pytest.raises(TypeError, match="integer"):
            mq.lifting_obstruction((1, 1, 1), "PSU(3)", order=bad_int)  # type: ignore[arg-type]
        with pytest.raises(TypeError, match="integer"):
            mq.find_lie_algebras_by_dimension(bad_int)  # type: ignore[arg-type]
        with pytest.raises(TypeError, match="integer"):
            mq.RootSpace("A2").weyl_reflect((1, 0), bad_int)  # type: ignore[arg-type]

    with pytest.raises(TypeError, match="integer"):
        mq.center_of("A2").project_coweight((True, 0))  # type: ignore[arg-type]


def test_chevalley_automorphism_lifts_fixed_subalgebras_and_triality() -> None:
    """Verify Chevalley matrix homomorphisms, fixed subalgebras, and SVD."""
    for alg in ("A2", "A4", "D4", "E6", "A2 + A1"):
        hom = mq.canonical_automorphism_lift(alg)
        elems = list(hom.group)
        nodes = list(hom.nodes)
        for g1 in elems[:6]:
            m1 = hom.matrix(g1)
            assert m1.dtype in (np.int64, np.int32, int)
            for g2 in elems[:6]:
                m2 = hom.matrix(g2)
                d1 = mq.SymmetryGroup([g1], nodes=nodes).to_dicts(nodes)[0]
                d2 = mq.SymmetryGroup([g2], nodes=nodes).to_dicts(nodes)[0]
                d12 = {u: d1[d2[u]] for u in hom.nodes}
                m12 = hom.matrix(d12)
                assert np.array_equal(m1 @ m2, m12)

    # Reject string, non-bijective, out-of-domain, and overlapping-cycle inputs
    hom_e6_b = mq.canonical_automorphism_lift("E6")
    hom_a2 = mq.canonical_automorphism_lift("A2")
    with pytest.raises(TypeError, match="string"):
        hom_e6_b.fixed_point_subalgebra("S3")
    with pytest.raises(TypeError, match="string"):
        hom_e6_b.matrix("(1 6)(3 5)")
    with pytest.raises(TypeError, match="string"):
        mq.lifting_obstruction("(2 1 0)", "PSU(3)")
    with pytest.raises(TypeError, match="sequence of integer"):
        hom_a2.to_kac_automorphism(["012"])  # type: ignore[list-item]
    with pytest.raises(ValueError, match="not a bijection"):
        hom_a2.to_kac_automorphism({0: 1, 1: 2, 2: 1})
    with pytest.raises(ValueError, match="outside domain"):
        hom_a2.matrix({0: 99, 1: 1, 2: 2})
    with pytest.raises(ValueError, match="pairwise disjoint"):
        hom_a2.to_kac_automorphism([(0, 1), (1, 2)])

    # Fast projected subalgebra SVD on large direct sum E6 + E7
    t0 = time.monotonic()
    hom_e6_e7 = mq.canonical_automorphism_lift("E6 + E7")
    assert hom_e6_e7.fixed_point_subalgebra([(1, 6), (3, 5)]) == "E7 + F4"
    assert time.monotonic() - t0 < 15.0

    # Wreathing fixed-point subalgebras across E_1, E_3, E_4, E_5, E_6, E_7, E_8
    hom_e1 = mq.canonical_automorphism_lift("A1")
    assert hom_e1.group.name == "Z2"
    assert hom_e1.fixed_point_subalgebra(hom_e1.group) == "U1"

    hom_e3 = mq.canonical_automorphism_lift("A2 + A1")
    assert hom_e3.group.name == "D6" and hom_e3.group.order == 12
    e3_pairs = {
        (rec["name"], rec["fixed_subalgebra"])
        for rec in hom_e3.subgroups_summary(up_to_conjugacy=True)
    }
    assert e3_pairs == {
        ("1", "A1 + A2"),
        ("Z2", "A1 + A1"),
        ("Z2", "A2 + U1"),
        ("Z2", "A1 + U1"),
        ("Z3", "A1 + U1 + U1"),
        ("Z2 x Z2", "A1 + U1"),
        ("Z6", "U1 + U1 + U1"),
        ("S3", "A1"),
        ("S3", "U1"),
        ("D6", "U1"),
    }

    hom_e4 = mq.canonical_automorphism_lift("A4")
    assert hom_e4.group.name == "D5"
    assert {
        rec["name"]: rec["fixed_subalgebra"]
        for rec in hom_e4.subgroups_summary(up_to_conjugacy=True)
    } == {
        "1": "A4",
        "Z2": "B2",
        "Z5": "U1 + U1 + U1 + U1",
        "D5": "0",
    }

    hom_e5 = mq.canonical_automorphism_lift("D5")
    assert hom_e5.group.name == "D4"
    assert {
        (rec["name"], rec["fixed_subalgebra"])
        for rec in hom_e5.subgroups_summary(up_to_conjugacy=True)
    } == {
        ("1", "D5"),
        ("Z2", "B4"),
        ("Z2", "D4 + U1"),
        ("Z2", "B2 + B2"),
        ("Z4", "A1 + A1 + A1 + A1 + U1"),
        ("Z2 x Z2", "D4"),
        ("Z2 x Z2", "A1 + A1 + A1 + A1"),
        ("D4", "A1 + A1 + A1 + A1"),
    }

    hom_e6_sl = mq.canonical_automorphism_lift("E6", slansky=True)
    assert hom_e6_sl.group.name == "S3"
    assert {
        rec["name"]: rec["fixed_subalgebra"]
        for rec in hom_e6_sl.subgroups_summary(up_to_conjugacy=True)
    } == {
        "1": "E6",
        "Z2": "F4",
        "Z3": "D4 + U1 + U1",
        "S3": "D4",
    }

    hom_e7 = mq.canonical_automorphism_lift("E7")
    assert hom_e7.group.name == "Z2" and hom_e7.is_inner(hom_e7.group)
    assert hom_e7.fixed_point_subalgebra(hom_e7.group) == "E6 + U1"

    hom_e8 = mq.canonical_automorphism_lift("E8")
    assert hom_e8.group.name == "1"
    assert hom_e8.fixed_point_subalgebra(hom_e8.group) == "E8"

    # Diagram-to-Kac conversion on D4 triality and conjugacy='inn' outer guard
    with pytest.raises(ValueError, match="outer"):
        hom_e6_b.to_kac_automorphism([(1, 6), (3, 5)], conjugacy="inn")
    assert (
        hom_e6_b.to_kac_automorphism([(1, 6), (3, 5)], conjugacy="aut").twist
        == 2
    )

    hom_d4 = mq.canonical_automorphism_lift("D4")
    with pytest.raises(ValueError, match="outer"):
        hom_d4.to_kac_automorphism([(1, 3, 4)], conjugacy="inn")
    ka_id = hom_d4.to_kac_automorphism([], conjugacy="inn")
    assert ka_id.twist == 1 and ka_id.order == 1

    inner_non_id = [cyc for cyc in hom_d4.inner_group if len(cyc) > 0]
    assert len(inner_non_id) == 3
    aut_classes = {
        hom_d4.to_kac_automorphism(cyc, conjugacy="aut").kac_labels
        for cyc in inner_non_id
    }
    inn_classes = {
        hom_d4.to_kac_automorphism(cyc, conjugacy="inn").kac_labels
        for cyc in inner_non_id
    }
    assert len(aut_classes) == 1 and len(inn_classes) == 3

    kac_tri = hom_d4.to_kac_automorphism([(1, 3, 4)])
    assert kac_tri.twist == 3 and kac_tri.fixed_subalgebra == "G2"


def test_affine_diagram_quiver_alignment_and_guards() -> None:
    """Verify affine quiver alignment, wreathed consistency, and rejections."""
    for alg in ("A3", "B3", "C3", "D5", "E6", "F4", "G2"):
        q = mq.affine_dynkin_quiver(alg)
        lift = mq.canonical_automorphism_lift(alg)
        perm_map = lift.align_quiver(q)
        assert set(perm_map.keys()) == set(range(q.n))
        assert set(perm_map.values()) == set(range(q.n))

    q_e6 = mq.affine_dynkin_quiver("E6")
    sgs_e6 = mq.find_all_subgroups(q_e6).representatives()
    lift_e6 = mq.canonical_automorphism_lift("E6")
    assert lift_e6.from_quiver_symmetry(q_e6, sgs_e6[-1]).order == 6
    for sg in sgs_e6:
        fixed_lie = lift_e6.fixed_point_subalgebra(sg, quiver=q_e6)
        cb_lie = (
            q_e6.wreathed_hs(sg, order=1, refined=True)
            .identify_algebra()
            .algebra
        )
        assert fixed_lie == cb_lie

    q_e6_k2 = mq.affine_dynkin_quiver("E6", k=2)
    assert set(lift_e6.align_quiver(q_e6_k2).values()) == set(range(7))

    # Cyclic A2^(1) decoupling at fixed node matches Chevalley fixed A1
    q_a2 = mq.affine_dynkin_quiver("A2")
    hom_a2 = mq.canonical_automorphism_lift("A2")
    sg_z2 = next(
        sg for sg in q_a2.get_subgroups().representatives() if sg.order == 2
    )
    fixed_node = sg_z2.fixed_nodes[0]
    hs_fixed = q_a2.wreathed_hs(
        sg_z2, order=1, decoupling_node=fixed_node, warn=False
    )
    assert hs_fixed.coeff(1) == mq.dim_of(
        hom_a2.fixed_point_subalgebra(sg_z2, quiver=q_a2)
    )

    q_free = mq.affine_dynkin_quiver("A2")
    q_free.free_hypers = 1
    with pytest.raises(ValueError, match="free_hypers"):
        hom_a2.align_quiver(q_free)

    q_so = mq.Quiver(
        [mq.QuiverNode.from_str("SO(4)") for _ in range(3)],
        [(0, 1, 1), (1, 2, 1), (0, 2, 1)],
    )
    with pytest.raises(ValueError, match="unitary"):
        hom_a2.align_quiver(q_so)

    q_hyp = mq.Quiver(
        [1, 1, 1], [(0, 1, 1), (1, 2, 1)], hyperedges=[(0, 1, 2)]
    )
    with pytest.raises(ValueError, match="hyperedges"):
        hom_a2.align_quiver(q_hyp)


def test_stiefel_whitney_lifting_obstructions_and_warnings() -> None:
    """Verify Stiefel--Whitney discrete 't Hooft anomalies and warnings."""
    # RootSpace resolves to simply connected cover; default on KacAutomorphism
    # resolves to G_ad
    obs_rs = mq.lifting_obstruction((0, 1, 2), mq.RootSpace("A2"))
    obs_str = mq.lifting_obstruction((0, 1, 2), "A2")
    assert obs_rs.global_group.name == "SU(3)"
    assert obs_rs.lands_in_group is False
    assert obs_rs.raw_center_element == obs_str.raw_center_element

    ka_a2 = mq.KacAutomorphism("A2", 3, 3, 1, (0, 1, 2))
    obs_none = mq.lifting_obstruction(ka_a2)
    assert obs_none.global_group.name == "PSU(3)"
    assert obs_none.lands_in_group is True

    # Multiple-order scaling on Kac tuples and cyclic diagram subgroups
    obs2 = mq.lifting_obstruction((1, 1, 0, 0, 0, 0), "Spin(10)")
    assert obs2.lands_in_group is False and obs2.raw_center_element == (2,)
    obs4 = mq.lifting_obstruction((1, 1, 0, 0, 0, 0), "Spin(10)", order=4)
    assert obs4.order == 4 and obs4.lands_in_group is True
    assert obs4.obstruction_class == () and obs4.is_anomaly_free is True

    with pytest.raises(ValueError, match="multiple"):
        mq.lifting_obstruction((1, 1, 0, 0, 0, 0), "Spin(10)", order=3)

    obs_diag4 = mq.lifting_obstruction([(0, 1, 2, 3)], "PSU(4)")
    assert obs_diag4.order == 4 and obs_diag4.obstruction_class == (2,)
    obs_diag8 = mq.lifting_obstruction([(0, 1, 2, 3)], "PSU(4)", order=8)
    assert obs_diag8.order == 8 and obs_diag8.is_anomaly_free is True
    obs_diag12 = mq.lifting_obstruction([(0, 1, 2, 3)], "PSU(4)", order=12)
    assert obs_diag12.order == 12 and obs_diag12.obstruction_class == (2,)

    with pytest.raises(ValueError):
        mq.lifting_obstruction([(0, 1, 2, 3)], "PSU(4)", order=6)
    with pytest.raises(ValueError):
        mq.lifting_obstruction([(0, 1, 2, 3)], "PSU(4)", order=-99)
    v4_d4 = mq.affine_diagram_automorphisms("D4", inner_only=True)
    with pytest.raises(ValueError, match="non-cyclic"):
        mq.lifting_obstruction(v4_d4, "PSO(8)", order=8)

    # None semantics when lands_in_group is False vs V_4 on PSO(8)
    o_nl = mq.lifting_obstruction((1, 1, 0), "SU(3)")
    assert o_nl.lands_in_group is False
    assert o_nl.is_anomalous is None
    assert o_nl.has_cohomological_obstruction is False
    assert o_nl.obstruction_order is None

    o_v4 = mq.lifting_obstruction(v4_d4, "PSO(8)", warn=False)
    assert o_v4.lands_in_group is True and o_v4.obstruction_class is None
    assert o_v4.is_anomalous is True
    assert o_v4.has_cohomological_obstruction is True
    assert o_v4.obstruction_order == 2

    # PSU(3) and E6/Z3 discrete 't Hooft obstructions
    obs_ok = mq.lifting_obstruction((1, 1, 1), "PSU(3)")
    assert obs_ok.cohomology_group_name == "Z3"
    assert obs_ok.obstruction_class == (0,)
    assert obs_ok.lifts_to_simply_connected and obs_ok.is_anomaly_free

    obs_bad_1 = mq.lifting_obstruction((2, 1, 0), "PSU(3)")
    obs_bad_2 = mq.lifting_obstruction((2, 0, 1), "PSU(3)")
    assert not obs_bad_1.is_anomaly_free and not obs_bad_2.is_anomaly_free
    assert obs_bad_1.obstruction_class != (0,)
    assert obs_bad_2.obstruction_class != (0,)
    assert obs_bad_1.obstruction_class != obs_bad_2.obstruction_class

    obs_z2_psu3 = mq.stiefel_whitney_obstruction((1, 1, 0), "PSU(3)")
    assert obs_z2_psu3.lands_in_group
    assert obs_z2_psu3.cohomology_group_name == "1"
    assert obs_z2_psu3.is_anomaly_free

    obs_e6_ok = mq.lifting_obstruction(
        (1, 1, 0, 0, 0, 1, 0), "E6/Z3", slansky=True
    )
    assert obs_e6_ok.is_anomaly_free and obs_e6_ok.obstruction_class == (0,)

    obs_e6_anom = mq.lifting_obstruction(
        (2, 1, 0, 0, 0, 0, 0), "E6/Z3", slansky=True
    )
    assert obs_e6_anom.cohomology_group_name == "Z3"
    assert not obs_e6_anom.is_anomaly_free
    assert obs_e6_anom.obstruction_class != (0,)

    s3_e6 = mq.affine_diagram_automorphisms("E6", slansky=True)
    with pytest.warns(mq.MqtoolsWarning, match="outer quotient index"):
        obs_s3 = mq.lifting_obstruction(s3_e6, "E6/Z3")
    assert obs_s3.inner_subgroup_order == 3
    assert obs_s3.outer_quotient_order == 2
    assert obs_s3.is_anomaly_free

    # Spin(10) / SO(10) / PSO(10), Ss(12) / Sc(12), and (SU(3) x SU(2))/Z6
    kac_d5 = mq.kac_automorphism("D5", (1, 1, 0, 0, 0, 0), twist=1)
    obs_spin = mq.lifting_obstruction(kac_d5, "Spin(10)")
    obs_so = mq.lifting_obstruction(kac_d5, "SO(10)")
    obs_pso = mq.lifting_obstruction(kac_d5, "PSO(10)")

    assert obs_spin.lands_in_group is False
    assert obs_spin.has_cohomological_obstruction is False
    assert obs_spin.is_anomaly_free is None and obs_spin.is_anomalous is None

    assert obs_so.lands_in_group is True
    assert obs_so.cohomology_group_name == "Z2"
    assert obs_so.obstruction_class == (1,)
    assert obs_so.has_cohomological_obstruction is True
    assert obs_so.is_anomaly_free is False

    assert obs_pso.lands_in_group is True
    assert obs_pso.has_cohomological_obstruction is False
    assert obs_pso.is_anomaly_free is True

    obs_so10_ok = mq.lifting_obstruction((0, 0, 1, 0, 0, 0), "SO(10)")
    assert obs_so10_ok.lands_in_group and obs_so10_ok.is_anomaly_free

    hom_d6 = mq.canonical_automorphism_lift("D6")
    vec_inv = [(0, 1), (5, 6)]
    obs_vec_so12 = mq.lifting_obstruction(vec_inv, "SO(12)")
    assert obs_vec_so12.lands_in_group and not obs_vec_so12.is_anomaly_free

    spin_invs = [
        cyc
        for cyc in hom_d6.inner_group
        if len(cyc) > 0 and list(cyc) != vec_inv
    ]
    assert len(spin_invs) == 2
    lands_ss = [
        mq.lifting_obstruction(cyc, "Ss(12)").lands_in_group
        for cyc in spin_invs
    ]
    assert sorted(lands_ss) == [False, True]

    obs_diag_bad = mq.lifting_obstruction(
        [(4, 2, 0), (5, 1)], "(SU(3) x SU(2))/Z6"
    )
    assert obs_diag_bad.lands_in_group
    assert obs_diag_bad.cohomology_group_name == "Z6"
    assert not obs_diag_bad.is_anomaly_free

    obs_diag_ok = mq.lifting_obstruction(
        [(2, 2, 2), (4, 2)], "(SU(3) x SU(2))/Z6"
    )
    assert obs_diag_ok.lands_in_group and obs_diag_ok.is_anomaly_free

    with pytest.warns(mq.MqtoolsWarning, match="is non-cyclic"):
        _ = hom_d6.lifting_obstruction(hom_d6.inner_group, "PSO(12)")

    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        _ = mq.lifting_obstruction(s3_e6, "E6/Z3", warn=False)
        _ = hom_d6.lifting_obstruction(
            hom_d6.inner_group, "PSO(12)", warn=False
        )

    # Equidimensional D4 nilpotent orbit warning on HasseDiagram
    hd_cb6 = mq.hasse_diagram(mq.Quiver("U(1)-U(2)-U(3)-[U(4)]"))
    with pytest.warns(mq.MqtoolsWarning, match="equidimensional"):
        orbs = hd_cb6.identify_nilpotent_orbit("D4")
        assert len(orbs) == 3
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        _ = hd_cb6.identify_nilpotent_orbit("D4", warn=False)


def test_fluent_lifting_obstructions_on_d5_quiver_symmetries() -> None:
    """Verify fluent `.lifting_obstruction` methods on `D_5^(1)` subgroups."""
    q_d5 = mq.affine_dynkin_quiver("D5")
    lift_d5 = mq.canonical_automorphism_lift("D5")
    sgs = mq.find_all_subgroups(q_d5)

    sg_d4_u1 = next(
        sg
        for sg in sgs
        if sg.order == 2
        and lift_d5.is_inner(sg, quiver=q_d5)
        and lift_d5.fixed_point_subalgebra(sg, quiver=q_d5) == "D4 + U1"
    )
    sg_z4_inn = next(
        sg for sg in sgs if sg.order == 4 and lift_d5.is_inner(sg, quiver=q_d5)
    )

    so10 = mq.lie_group("SO(10)")
    pso10 = mq.lie_group("PSO(10)")

    obs_so10 = so10.lifting_obstruction(sg_d4_u1, quiver=q_d5)
    assert obs_so10.lands_in_group is True
    assert obs_so10.is_anomalous is True and obs_so10.obstruction_order == 2

    obs_pso10 = lift_d5.lifting_obstruction(sg_d4_u1, pso10, quiver=q_d5)
    assert obs_pso10.lands_in_group is True
    assert obs_pso10.is_anomaly_free is True and obs_pso10.is_anomalous is False
    assert obs_pso10.obstruction_order == 1

    obs_z4_so10 = mq.lifting_obstruction(sg_z4_inn, so10, quiver=q_d5)
    assert obs_z4_so10.lands_in_group is True
    assert obs_z4_so10.is_anomalous is True
    assert obs_z4_so10.obstruction_order == 2

    obs_z4_pso10 = mq.stiefel_whitney_obstruction(
        sg_z4_inn, pso10, quiver=q_d5
    )
    assert obs_z4_pso10.lands_in_group is True
    assert obs_z4_pso10.is_anomalous is True
    assert obs_z4_pso10.obstruction_order == 2

    gen_z4 = max(sg_z4_inn, key=lambda cyc: len(cyc[0]) if cyc else 0)
    kac_z4 = lift_d5.to_kac_automorphism(gen_z4, quiver=q_d5)
    obs_kac = kac_z4.lifting_obstruction("PSO(10)")
    assert obs_kac.obstruction_class == (2,) and obs_kac.obstruction_order == 2


def test_persistence_slansky_toggles_and_cached_snf(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify `.save()` round-trips, convention toggles, and cached SNF.

    Args:
        tmp_path (Path): Temporary directory fixture.
        monkeypatch (pytest.MonkeyPatch): Pytest monkeypatch fixture.
    """
    ka = mq.kac_automorphism("E6", (0, 1, 0, 0, 0, 0, 1), slansky=False)
    ctr = mq.center_of("E6", slansky=False)
    hom = mq.canonical_automorphism_lift("D4")

    for ext in ("mqdb", "json", "pkl"):
        ka_rt = mq.load(ka.save(tmp_path / f"ka.{ext}"))
        ctr_rt = mq.load(ctr.save(tmp_path / f"ctr.{ext}"))
        hom_rt = mq.load(hom.save(tmp_path / f"hom.{ext}"))
        assert isinstance(ka_rt, mq.KacAutomorphism) and ka_rt == ka
        assert isinstance(ctr_rt, mq.LieGroupCenter) and ctr_rt == ctr
        assert (
            isinstance(hom_rt, mq.AffineDiagramHomomorphism)
            and hom_rt.algebra == hom.algebra
            and hom_rt.dimension == hom.dimension
        )

    ctr_sl = ctr.in_slansky()
    assert ctr_sl.slansky is True and ctr_sl.minuscule_nodes == (1, 5)
    assert ctr_sl.in_bourbaki().slansky is False
    assert ctr_sl.in_bourbaki().minuscule_nodes == (1, 6)
    assert ctr_sl == ctr

    for g_b in (
        mq.lie_group("E6/Z3", slansky=False),
        mq.lie_group("A2 + E6", [(1, 1)], slansky=False),
    ):
        g_s = g_b.in_slansky()
        assert g_s.slansky is True and g_s == g_b
        assert g_s.in_bourbaki().slansky is False
        assert g_s.in_bourbaki() == g_b

    assert hasattr(ctr, "_v")
    with monkeypatch.context() as mp:
        mp.setattr(
            groups_mod,
            "_smith_normal_form_rect",
            lambda *_a, **_kw: (_ for _ in ()).throw(
                AssertionError("SNF recomputed inside character_phase!")
            ),
        )
        assert ctr.character_phase((1, 0, 0, 0, 0, 0), (1,)) == Fraction(1, 3)


def test_root_space_delegates_and_rich_summaries() -> None:
    """Verify `RootSpace` group delegates and `.summary()` displays."""
    rs_e6 = mq.RootSpace("E6")
    cnt = rs_e6.center()
    forms = rs_e6.global_forms()
    kacs_all = rs_e6.kac_automorphisms(2)
    kacs_inn = rs_e6.kac_automorphisms(2, include_outer=False)
    lift = rs_e6.canonical_automorphism_lift()
    obs = kacs_inn[0].lifting_obstruction(forms[-1])

    assert cnt.group_name == "Z3"
    assert [g.name for g in forms] == ["E6", "E6/Z3"]
    assert len(kacs_all) == 4 and len(kacs_inn) == 2

    for obj in (cnt, forms[-1], kacs_inn[0], lift, obs):
        txt = obj.summary()
        tex = obj._repr_latex_()
        htm = obj._repr_html_()
        assert isinstance(txt, str) and len(txt) > 10
        assert tex.startswith("$") and tex.endswith("$")
        assert "<table" in htm and "</table>" in htm
