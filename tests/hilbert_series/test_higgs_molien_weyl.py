"""Tests for Higgs Molien-Weyl Hilbert series, discrete gauging, and wreathing.

Covers untwisted, discretely gauged, and wreathed Higgs branch Hilbert series
across unitary, special unitary, orthosymplectic, exceptional, and mixed
quivers, together with self-loops, non-unit charges, multi-channel edges,
hyperedges, lattice constraints, and 3d mirror cross-checks.
"""

from __future__ import annotations

import typing
from fractions import Fraction

import numpy as np
import pytest
import sympy as sp

import mqtools as mq
from mqtools import (
    Quiver,
    QuiverNode,
    SymmetryGroup,
    find_all_subgroups,
    generate_subgroup,
    hilbert_series,
    hilbert_series_coulomb_branch,
    hilbert_series_coulomb_branch_wreathed,
    hilbert_series_higgs_branch,
    hilbert_series_higgs_branch_wreathed,
    omega_z2_replace,
    pe,
    symbols,
)
from mqtools.hilbert_series.branches.coulomb.utils import (
    delta_contribution,
    local_monopole_dim_2x,
    mixing_dim_2x,
)
from mqtools.hilbert_series.branches.higgs.utils import (
    ResPoly,
    get_dynkin,
    higgs_bifundamental_character,
)
from mqtools.hilbert_series.utils.factorization import (
    decompose_branches,
    find_cut_vertices,
    group_isomorphic_branches,
)


def _truncate_poly(expr: sp.Expr, t_var: sp.Symbol, max_ord: int) -> sp.Expr:
    """Truncate an expanded polynomial expression in `t_var` to `max_ord`.

    Args:
        expr (sp.Expr): Symbolic polynomial expression in `t_var`.
        t_var (sp.Symbol): Grading symbol `t`.
        max_ord (int): Maximum exponent of `t_var` to retain.

    Returns:
        sp.Expr: Truncated symbolic polynomial up to `t_var**max_ord`.
    """
    poly = sp.Poly(sp.expand(expr), t_var)
    return sum(
        coeff * t_var ** deg[0]
        for deg, coeff in poly.terms()
        if deg[0] <= max_ord
    )


def test_higgs_bifundamental_un_explicit_charge_and_n_ality() -> None:
    """Verify explicit U(1) charges and N-ality checks in bifundamentals."""
    x1, x2, x3, y = sp.symbols("x1 x2 x3 y")
    ch = sp.expand(
        mq.higgs_bifundamental_character(
            "U(3)",
            (2, 0, 2),
            "U(1)",
            -1,
            [x1, x2, x3],
            [y],
        )
    )
    assert ch.subs({x1: 1, x2: 1, y: 1}) == 6 * x3**2 + 6 / x3**2

    ch_u1_str = sp.expand(
        mq.higgs_bifundamental_character("U(1)", "-2", "U(1)", 1, [y], [x3])
    )
    assert ch_u1_str == x3 * y**2 + 1 / (x3 * y**2)

    with pytest.raises(ValueError, match=r"charge|length|U\(1\)"):
        mq.higgs_bifundamental_character(
            "U(3)", [2, 0], "U(1)", -1, [x1, x2, x3], [y]
        )

    with pytest.raises(ValueError, match="N-ality|congruent|mod"):
        mq.higgs_bifundamental_character(
            "U(3)", (2, 0, 1), "U(1)", -1, [x1, x2, x3], [y]
        )


def test_get_dynkin_orthogonal_pin_su_and_so4_semisimple() -> None:
    """Verify get_dynkin on O/Pin/SU/SO(4) and bifundamental input guards."""
    with pytest.raises(ValueError, match="reducible"):
        get_dynkin("SO(4)", irrep="adjoint")

    val = higgs_bifundamental_character(
        "SO(4)", "adjoint", "U(1)", 1, u_fugacities=1, v_fugacities=1
    )
    assert val == 12

    assert get_dynkin("O+(3)", irrep="fundamental") == [2]
    assert get_dynkin("O-(5)", irrep="fundamental") == [1, 0]
    assert get_dynkin("Pin+(6)", irrep="adjoint") == [0, 1, 1]
    assert get_dynkin("Pin-(7)", irrep="fundamental") == [1, 0, 0]
    assert get_dynkin("Pin(5)", irrep="fundamental") == [1, 0]
    assert get_dynkin("SU", 3) == [1, 0]
    assert get_dynkin("SU", 3, irrep="adjoint") == [1, 1]

    with pytest.raises(
        ValueError, match="Unknown Lie algebra"
    ) as exc_info:
        get_dynkin("NotAnAlgebra")
    assert "invalid literal for int()" not in str(exc_info.value)

    with pytest.raises(ValueError, match="v_algebra"):
        higgs_bifundamental_character("SU(2)")
    with pytest.raises(ValueError, match="v_algebra"):
        higgs_bifundamental_character("SU(2)", [1])

    for bad_args, pat in (
        (("U(1)", True, "U(1)", 1), r"Unsupported boolean highest_weight True"),
        (
            ("U(1)", 1, "U(1)", False),
            r"Unsupported boolean highest_weight False",
        ),
        (("A", True, "U(1)", 1), r"Unsupported boolean highest_weight True"),
    ):
        with pytest.raises(ValueError, match=pat):
            mq.higgs_bifundamental_character(*bad_args)

    hints = typing.get_type_hints(mq.higgs_bifundamental_character)
    assert hints["return"] is mq.SeriesResult


def test_respoly_rational_conversion_validation_and_tolerances() -> None:
    """Verify ResPoly copying, validation, rational recovery, and tolerances."""
    z = sp.Symbol("z", positive=True)
    noisy_third = (1.0 / 3.0) + 2e-15
    rp_rat = ResPoly({(1,): noisy_third, (0,): 1 + 10**25}, [z])
    assert rp_rat.to_sympy() == sp.Integer(1 + 10**25) + sp.Rational(1, 3) * z

    z1, z2 = sp.symbols("z1 z2", positive=True)
    src = {(1, 0): 2, (0, -1): 3}
    rp = ResPoly(src, [z1, z2])
    src[(0, 0)] = 99
    assert (0, 0) not in rp.data_dict

    rp.data_dict[(0, 0)] = 7
    assert sorted(rp.vals) == [2, 3, 7]
    assert rp.actual_vars == [z1, z2]

    with pytest.raises(ValueError, match="length"):
        ResPoly({(1,): 1}, [z1, z2])
    with pytest.raises(ValueError, match="length"):
        ResPoly({(1, 0, 0): 1}, [z1, z2])
    with pytest.raises(ValueError, match="int"):
        ResPoly({(True, 0): 1}, [z1, z2])
    bad_dict: typing.Any = {"bad": 1}
    with pytest.raises(ValueError, match="tuple"):
        ResPoly(bad_dict, [z1])

    for bad_coeff in (sp.oo, -sp.oo, sp.zoo, sp.nan):
        with pytest.raises(ValueError, match="Non-finite"):
            ResPoly(bad_coeff * z, [z])

    # Public numerical pruning/rounding and multi-node gauge elimination
    # (arXiv:0807.3720, T(SU(3))-like linear chain [2]-1-1-[2])
    t = sp.Symbol("t", positive=True)
    rp_prune = ResPoly(
        {(1,): complex(5e-13, 1e-13), (0,): complex(1.0 + 1e-13, -1e-13)},
        [z],
    )
    assert rp_prune.to_sympy() == 1
    assert mq.Quiver("[2]-1-1-[2]").higgs_hs(order=2) == (
        1 + 7 * t + 8 * t ** sp.Rational(3, 2) + 26 * t**2
    )


def test_hyperedge_rank2_baryon_charges_and_abelian_kernel() -> None:
    """Verify rank-2 hyperedge charges, cc folding, and U(1) kernel checks.

    Benchmarks anchored to Molien-Weyl and monopole expansions (arXiv:0807.3720,
    arXiv:1309.2657) and disconnected charge-conjugation cosets
    (arXiv:2010.05889).
    """
    t = sp.Symbol("t", positive=True)
    q_det = mq.Quiver.from_string("(2)@det@det-[4]")
    q_he = mq.Quiver(
        ["U(2)", "[4]", "[1]"],
        [(0, 1, 1)],
        hyperedges=[
            {
                "nodes": (0, 2),
                "reps": ("antisymmetric", "fundamental"),
                "charges": (1, 1),
                "multiplicity": 2,
            }
        ],
    )
    expected_det_hb = (
        1
        + 19 * t
        + 24 * t ** sp.Rational(3, 2)
        + 173 * t**2
        + 328 * t ** sp.Rational(5, 2)
        + 1162 * t**3
    )
    expected_det_cb = 1 + t + 5 * t**2 + 8 * t**3
    assert q_he.higgs_hs(order=3) == q_det.higgs_hs(order=3) == expected_det_hb
    assert (
        q_he.coulomb_hs(order=3) == q_det.coulomb_hs(order=3) == expected_det_cb
    )

    q_sym_he = mq.Quiver(
        ["U(1)", "[2]", "[1]"],
        [(0, 1, 1)],
        hyperedges=[
            {
                "nodes": (0, 2),
                "reps": ("symmetric", "fundamental"),
                "charges": (1, 1),
            }
        ],
    )
    q_q2_he = mq.Quiver(
        ["U(1)", "[2]", "[1]"],
        [(0, 1, 1)],
        hyperedges=[
            {
                "nodes": (0, 2),
                "reps": ("fundamental", "fundamental"),
                "charges": (2, 1),
            }
        ],
    )
    expected_sym_he = (
        1
        + 4 * t
        + 6 * t ** sp.Rational(3, 2)
        + 9 * t**2
        + 16 * t ** sp.Rational(5, 2)
        + 26 * t**3
    )
    assert (
        q_sym_he.higgs_hs(order=3)
        == q_q2_he.higgs_hs(order=3)
        == expected_sym_he
    )

    q_cc_det = mq.Quiver(
        ["U(2)", "[4]", "[2]"],
        [(0, 1, 1)],
        hyperedges=[
            {
                "nodes": (0, 2),
                "reps": ("antisymmetric", "antisymmetric"),
                "charges": (1, 1),
            }
        ],
    )
    hs_cc = q_cc_det.higgs_hs(
        order=2,
        discrete_gauging={"action": "charge_conjugation", "nodes": [0]},
    )
    assert hs_cc == 1 + 6 * t + 6 * t ** sp.Rational(3, 2) + 66 * t**2

    q_framed_kernel_tri = mq.Quiver(
        ["U(1)", "U(1)", "[U(2)]"],
        [],
        hyperedges=[
            {"nodes": [0, 1, 2], "multiplicity": 2, "charges": [1, 1, -1]}
        ],
    )
    q_sqed4 = mq.Quiver.from_string("(1)-[4]")
    assert q_framed_kernel_tri.classification == "Good"
    assert mq.dim_cb(q_framed_kernel_tri) == 1
    assert mq.dim_hb(q_framed_kernel_tri) == 3
    assert (
        q_framed_kernel_tri.higgs_hs(order=3)
        == q_sqed4.higgs_hs(order=3)
        == 1 + 15 * t + 84 * t**2 + 300 * t**3
    )
    assert (
        q_framed_kernel_tri.coulomb_hs(order=3)
        == q_sqed4.coulomb_hs(order=3)
        == 1 + t + 3 * t**2 + 3 * t**3
    )

    q_bad_tri = mq.Quiver([2, 4, 4], []).add_hyperedge(
        [0, 1, 2], charges=[1, 1, 1], matter="full"
    )
    assert q_bad_tri.classification == "Bad"
    assert mq.dim_hb(q_bad_tri, warn=False) is None

    q_good_tri = mq.Quiver(
        ["U(1)", "U(1)", "[U(2)]"],
        [(0, 2, 1), (1, 2, 1)],
        hyperedges=[
            {"nodes": [0, 1, 2], "multiplicity": 1, "charges": [1, 1, -1]}
        ],
    )
    assert q_good_tri.classification == "Good"
    assert mq.dim_hb(q_good_tri) == 4


def test_exceptional_rank2_symmetric_and_su2_traceless_antisymmetric() -> None:
    """Verify Adams rank-2 characters on exceptionals and SU(2) traceless."""
    t = sp.Symbol("t", positive=True)

    q_su2 = mq.Quiver(["SU(2)", "[4]"], [(0, 1, 1)])
    q_su2.add_matter(0, "antisymmetric", traceless=True)
    q_usp2 = mq.Quiver(["USp(2)", "[SO(8)]"], [(0, 1, 1)])
    q_usp2.add_matter(0, "antisymmetric", traceless=True)
    assert q_su2.higgs_hs(order=1) == 1 + 28 * t
    assert q_su2.higgs_hs(order=1) == q_usp2.higgs_hs(order=1)

    q_g2_sym = mq.Quiver("G2-[U(1)]")
    q_g2_sym.add_matter(0, "symmetric", traceless=False)
    q_g2_sym_tr = mq.Quiver("G2-[U(1)]")
    q_g2_sym_tr.add_matter(0, "symmetric", traceless=True)
    q_g2_adj = mq.Quiver("G2-[U(1)]")
    q_g2_adj.add_matter(0, "adjoint")
    hs_sym = q_g2_sym.higgs_hs(order=2)
    hs_sym_tr = q_g2_sym_tr.higgs_hs(order=2)
    hs_adj = q_g2_adj.higgs_hs(order=2)
    assert hs_adj == 1 + 6 * t + 42 * t**2
    assert hs_sym_tr == 1 + 6 * t + 16 * t ** sp.Rational(3, 2) + 71 * t**2
    assert hs_sym == (
        1
        + 2 * t ** sp.Rational(1, 2)
        + 9 * t
        + 32 * t ** sp.Rational(3, 2)
        + 126 * t**2
    )

    # Abelian U(1) q_self charge multiplier Q_eff = 2 * |q_self| on Sym^2(C_+1)
    q_multi_loop = mq.Quiver(
        ["U(1)", "[2]"],
        [(0, 1, 1), (0, 0, ((1, 1, 1, "adjoint"), (1, 2, 2, "symmetric")))],
    )
    assert q_multi_loop.coulomb_hs(order=4) == (
        1 + t + t**2 + 3 * t**3 + 3 * t**4
    )
    assert q_multi_loop.higgs_hs(order=2).to_list()[:5] == [1, 2, 7, 12, 26]
    q_w_sym_q2 = mq.Quiver(
        ["U(1)", "U(1)", "[2]", "[2]"],
        [
            (0, 2, 1),
            (1, 3, 1),
            (0, 0, (1, 2, 2, "symmetric")),
            (1, 1, (1, 2, 2, "symmetric")),
        ],
    )
    assert q_w_sym_q2.wreathed_hs("Z2", branch="higgs", order=2) == (
        1 + 4 * t + 19 * t**2
    )


def test_higgs_lattice_constraints_snf_and_wreathing_invariance() -> None:
    """Verify determinant weighting, SNF torsion, and wreathing invariance."""
    t = sp.Symbol("t", positive=True)

    q_prod = mq.Quiver(["U(2)", "[4]", "U(1)", "[2]"], [(0, 1, 1), (2, 3, 1)])
    hs_lc = q_prod.higgs_hs(
        order=2,
        lattice_constraints=[{"nodes": [0, 2], "coefficients": [1, -1]}],
    )
    hs_sc = mq.Quiver(["SU(2)", "[4]"], [(0, 1, 1)]).higgs_hs(order=2)
    assert hs_lc == 1 + 19 * t + 24 * t ** sp.Rational(3, 2) + 173 * t**2
    assert hs_lc != hs_sc

    hs_lc_scaled = q_prod.higgs_hs(
        order=2,
        lattice_constraints=[{"nodes": [0, 2], "coefficients": [2, -2]}],
    )
    assert hs_lc_scaled == hs_lc

    hs_coprime = q_prod.higgs_hs(
        order=2,
        lattice_constraints=[{"nodes": [0, 2], "coefficients": [2, -3]}],
    )
    assert hs_coprime == 1 + 19 * t + 173 * t**2

    q_23 = mq.Quiver(["U(1)", "U(1)", "[2]", "[2]"], [(0, 2, 1), (1, 3, 1)])
    hs_23 = q_23.higgs_hs(
        order=3,
        lattice_constraints=[{"nodes": [0, 1], "coefficients": [2, -3]}],
    )
    assert hs_23 == (
        1 + 7 * t + 26 * t**2 + 24 * t ** sp.Rational(5, 2) + 70 * t**3
    )

    # Antidiagonal U(1) under Z2 wreathing matches O+(2)-[USp(4)]
    # (arXiv:2007.04667, arXiv:2010.05889)
    hs_23_z2 = q_23.wreathed_hs(
        "Z2",
        branch="higgs",
        order=4,
        lattice_constraints=[{"nodes": [0, 1], "coefficients": [1, 1]}],
    )
    assert hs_23_z2 == 1 + 10 * t + 49 * t**2 + 165 * t**3 + 440 * t**4
    assert hs_23_z2 == mq.Quiver("O+(2)-[USp(4)]").higgs_hs(order=4)

    q_su3_su2 = mq.Quiver(["[2]", "SU(3)", "SU(2)"], [(0, 1, 1), (1, 2, 1)])
    q_u3_u2 = mq.Quiver("[2]-3-2")
    assert mq.dim_hb(q_u3_u2, warn=False) is None
    hs_u_constr = q_u3_u2.higgs_hs(
        order=2,
        lattice_constraints=[
            {"nodes": [1], "coefficients": [1]},
            {"nodes": [2], "coefficients": [1]},
        ],
    )
    assert (
        hs_u_constr
        == q_su3_su2.higgs_hs(order=2)
        == 1 + 5 * t + 4 * t ** sp.Rational(3, 2) + 16 * t**2
    )

    q_s3 = mq.Quiver(
        ["U(1)", "U(1)", "U(1)", "[2]", "[2]", "[2]"],
        [(0, 3, 1), (1, 4, 1), (2, 5, 1)],
    )
    with pytest.raises(ValueError, match="lattice_constraints"):
        q_s3.wreathed_hs(
            "S3",
            branch="higgs",
            order=2,
            lattice_constraints=[{"nodes": [0], "coefficients": [1]}],
        )


def test_higgs_fixed_charge_ungauging() -> None:
    """Verify ungauge_mode='fixed-charge' on framed and unframed Higgs HS."""
    t = sp.Symbol("t", positive=True)

    q_sqed = mq.Quiver("1-[2]")
    assert q_sqed.higgs_hs(order=2, ungauge_mode="fixed-charge") == (
        1 + 3 * t + 5 * t**2
    )

    hs_fc = q_sqed.higgs_hs(
        order=2, decoupling_node=0, ungauge_mode="fixed-charge"
    )
    assert hs_fc == mq.pe(4 * t ** sp.Rational(1, 2), order=2)
    assert hs_fc == q_sqed.higgs_hs(
        order=2, decoupling_node=0, ungauge_mode="fixed_charge"
    )

    q_u2_triple = mq.Quiver(["U(2)", "U(2)"], [(0, 1, 3)])
    hs_u2_fc = q_u2_triple.higgs_hs(
        order=3, decoupling_node=0, ungauge_mode="fixed-charge"
    )
    assert hs_u2_fc == 1 + 8 * t + 63 * t**2 + 308 * t**3

    hs_u2_w_fc = q_u2_triple.wreathed_hs(
        "1",
        branch="higgs",
        order=3,
        decoupling_node=0,
        ungauge_mode="fixed-charge",
    )
    assert hs_u2_w_fc == hs_u2_fc

    q_fr2 = mq.Quiver("2-[4]")
    assert q_fr2.higgs_hs(
        order=2, decoupling_node=None, ungauge_mode="fixed-charge"
    ) == (1 + 15 * t + 104 * t**2)
    hs_fr2_fc = q_fr2.higgs_hs(
        order=2, decoupling_node=0, ungauge_mode="fixed-charge"
    )
    assert hs_fr2_fc == 1 + 28 * t + 300 * t**2
    hs_fr2_fc_ref = q_fr2.higgs_hs(
        order=1, decoupling_node=0, ungauge_mode="fixed-charge", refined=True
    )
    assert hs_fr2_fc_ref is not None
    assert hs_fr2_fc_ref.unrefine() == 1 + 28 * t
    for term in sp.Add.make_args(sp.expand(hs_fr2_fc_ref.expr)):
        coeff, _ = term.as_coeff_Mul()
        assert coeff > 0


def test_incomplete_higgsing_and_non_simply_laced_warnings() -> None:
    """Verify incomplete Higgsing and non-simply-laced non-abelian guards."""
    t = sp.Symbol("t", positive=True)
    q22 = mq.Quiver("2-[2]")
    assert q22.dim_hb == 0

    with pytest.warns(mq.MqtoolsWarning, match="incomplete Higgsing"):
        assert q22.higgs_hs(order=2) is None

    with pytest.warns(mq.MqtoolsWarning, match="incomplete Higgsing"):
        assert (
            q22.higgs_hs(
                order=2,
                discrete_gauging={"nodes": [0], "action": "charge_conjugation"},
                refined=True,
            )
            is None
        )

    q_w_inc = mq.Quiver(["[2]", "U(2)", "U(2)", "[2]"], [(0, 1, 1), (2, 3, 1)])
    with pytest.warns(mq.MqtoolsWarning, match="incomplete Higgsing"):
        assert q_w_inc.wreathed_hs("Z2", branch="higgs", order=2) is None

    assert mq.Quiver("1-[1]").higgs_hs(order=2).expr == 1
    q_fh = mq.Quiver("1-[1]", free_hypers=1)
    assert q_fh.higgs_hs(order=2) == mq.pe(2 * t ** sp.Rational(1, 2), order=2)

    q_asym_opp = mq.Quiver(["U(1)", "[2]"], [(0, 1, (1, 2, -1))])
    assert q_asym_opp.higgs_hs(order=2) == 1 + 3 * t + 5 * t**2
    assert mq.affine_dynkin_quiver("B2").higgs_hs(order=2).expr == 1
    with pytest.warns(mq.MqtoolsWarning, match="non-simply-laced"):
        assert mq.affine_dynkin_quiver("F4").higgs_hs(order=2) is None


def test_higgs_memory_caps_verbose_output_and_hs_kwargs(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Verify memory caps, verbose logs, hs_kwargs, and free_hypers on Higgs.

    Args:
        capsys (pytest.CaptureFixture[str]): Pytest stdout/stderr capture
            fixture.
    """
    q_sqed = mq.Quiver("1-[2]")
    hs = mq.hilbert_series(q_sqed, branch="higgs", order=2, max_mem_gb=64.0)
    assert hs is not None
    t_g = hs.grading_var
    assert hs.expr == 1 + 3 * t_g + 5 * t_g**2

    with pytest.raises(MemoryError, match="max_mem_gb") as exc_cap:
        mq.hilbert_series(q_sqed, branch="higgs", order=2, max_mem_gb=1e-9)
    assert "--mem_limit" not in str(exc_cap.value)

    q_sqed.higgs_hs(order=2, verbose=True)
    captured = capsys.readouterr().out
    assert "Eliminated" in captured
    assert "active monomial(s)" in captured

    q_a2 = mq.affine_dynkin_quiver("A2")
    with pytest.warns(
        mq.MqtoolsWarning,
        match=r"Defaulting to automatic cycle-level U\(1\) decoupling",
    ) as rec:
        hs_a2_z3 = q_a2.wreathed_hs(
            "Z3", branch="higgs", decoupling_node=0, order=2
        )
    assert hs_a2_z3 == 1 + t_g + 2 * t_g ** sp.Rational(3, 2) + t_g**2
    assert all("pivotal node None" not in str(w.message) for w in rec)

    q_mem = mq.Quiver("1-[2]", hs_kwargs={"max_mem_gb": 1e-9})
    with pytest.raises(MemoryError, match="max_mem_gb"):
        q_mem.higgs_hs(order=2)
    with pytest.raises(MemoryError, match="max_mem_gb"):
        q_mem.wreathed_hs("1", branch="higgs", order=2)

    q_terms = mq.Quiver("1-[2]", hs_kwargs={"max_terms": 1})
    with pytest.raises(MemoryError, match="max_terms"):
        q_terms.higgs_hs(order=2)

    q_verb = mq.Quiver("1-[2]", hs_kwargs={"verbose": True})
    q_verb.higgs_hs(order=1)
    assert "Eliminated" in capsys.readouterr().out

    q_fh = mq.Quiver("1-[2]", free_hypers=1)
    hs_fh_ref = q_fh.higgs_hs(order=1, refined=True)
    hs_base_ref = q_sqed.higgs_hs(order=1, refined=True)
    assert hs_fh_ref is not None and hs_base_ref is not None
    assert hs_fh_ref.fugacities == hs_base_ref.fugacities
    t_f = hs_fh_ref.grading_var
    free_factor = mq.SeriesResult(
        1 / (1 - t_f ** sp.Rational(1, 2)) ** 2, order=1
    )
    assert hs_fh_ref == (hs_base_ref * free_factor).expand(order=1)


def test_multi_channel_blue_edges_and_diagram_alignment() -> None:
    """Verify two-channel edges across Higgs HS, formatting, and alignment."""
    q_blue = mq.Quiver(["U(1)", "[1]"], [(0, 1, ((2, 1, 1), (2, 1, -1)))])
    q_sqed4 = mq.Quiver("U(1)-[4]")

    assert "((2, 1, 1),(2, 1, -1))" in str(q_blue)

    q_path = mq.Quiver(
        ["U(1)", "U(1)", "[2]"],
        [(0, 1, ((1, 1, 1), (1, 1, -1))), (1, 2, 1)],
    )
    assert "((1, 1, 1),(1, 1, -1))" in str(q_path)

    assert q_blue.higgs_hs(order=3, as_list=True) == q_sqed4.higgs_hs(
        order=3, as_list=True
    )
    assert q_blue.wreathed_hs(
        branch="higgs", group=[[]], order=3, as_list=True
    ) == q_sqed4.higgs_hs(order=3, as_list=True)

    hs_blue_ref = q_blue.higgs_hs(order=2, refined=True)
    assert hs_blue_ref is not None
    assert hs_blue_ref.unrefine().to_list(order=2) == [1, 15, 84]

    q_su2_hom = mq.Quiver(
        ["SU(2)", "[U(2)]"], [(0, 1, ((1, 1, 1), (1, 1, 1)))]
    )
    q_su2_std = mq.Quiver("SU(2)-[U(4)]")
    assert q_su2_hom.higgs_hs(order=2, as_list=True)[::2] == [1, 28, 300]
    assert (
        q_su2_hom.wreathed_hs(
            branch="higgs", group=[[]], order=2, as_list=True
        )[::2]
        == q_su2_std.higgs_hs(order=2, as_list=True)[::2]
    )

    q_hom_ring = mq.Quiver(
        ["U(1)", "U(1)", "U(1)"],
        [(0, 1, ((1, 1, 1), (0, 1, 1))), (1, 2, 1), (2, 0, 1)],
    )
    perm_map = mq.AffineDiagramHomomorphism("A2").align_quiver(q_hom_ring)
    assert set(perm_map.values()) == {0, 1, 2}

    q_het_ring = mq.Quiver(
        ["U(1)", "U(1)"],
        [(0, 1, ((1, 1, 1), (1, 1, -1)))],
    )
    with pytest.raises(ValueError, match="heterogeneous charge channels"):
        mq.AffineDiagramHomomorphism("A1").align_quiver(q_het_ring)


def test_su2_flavor_enhancement_restricted_to_unit_charge_unitary() -> None:
    """Verify [SO(4)] adjacent to SU(2) keeps D_2 fugacities and b0."""
    b0 = sp.Symbol("b0", positive=True)
    q_so4 = mq.Quiver("SU(2)-[SO(4)]")
    res_so4 = q_so4.higgs_hs(order=2, refined=True)
    assert res_so4 is not None
    assert len(res_so4.node_fugacities[1]) == 2
    assert res_so4.node_fugacities[0] == (b0,)
    assert len(res_so4.fugacities) == 3
    assert res_so4.unrefine().to_list(order=2) == [1, 28, 300]

    res_so4_w = q_so4.wreathed_hs(
        branch="higgs", group=[[]], order=2, refined=True
    )
    assert res_so4_w is not None
    assert len(res_so4_w.node_fugacities[1]) == 2
    assert res_so4_w.node_fugacities[0] == (b0,)
    assert len(res_so4_w.fugacities) == 3
    assert res_so4_w == res_so4
    assert res_so4_w.unrefine().to_list(order=2) == [1, 28, 300]

    q_u3 = mq.Quiver("SU(2)-[U(3)]")
    res_u3 = q_u3.higgs_hs(order=2, refined=True)
    assert res_u3 is not None
    assert 0 not in res_u3.node_fugacities
    assert len(res_u3.fugacities) == 3
    assert res_u3.unrefine().to_list(order=2) == [1, 15, 84]


def test_self_loop_coulomb_dimensions_all_algebras() -> None:
    """Verify Coulomb Delta(m) and local_monopole_dim_2x for self-loops."""
    q_u2 = Quiver.from_string("2@")
    for m in [(0, 0), (1, 0), (2, -1), (3, 1)]:
        assert delta_contribution(q_u2, {0: m}) == 0
        assert local_monopole_dim_2x(q_u2, 0, m, {}) == 0

    q_su3 = Quiver.from_string("SU(3)@")
    for m in [(0, 0, 0), (1, 0, -1), (2, -1, -1)]:
        assert delta_contribution(q_su3, {0: m}) == 0
        assert local_monopole_dim_2x(q_su3, 0, m, {}) == 0

    q_so4 = Quiver.from_string("SO(4)@")
    q_so5 = Quiver.from_string("SO(5)@")
    for m in [(0, 0), (1, 0), (2, 1), (3, -2)]:
        assert delta_contribution(q_so4, {0: m}) == 0
        assert local_monopole_dim_2x(q_so4, 0, m, {}) == 0
    for m in [(0, 0), (1, 0), (2, 1), (3, 2)]:
        assert delta_contribution(q_so5, {0: m}) == 0
        assert local_monopole_dim_2x(q_so5, 0, m, {}) == 0

    q_usp2 = Quiver.from_string("USp(2)@")
    for m1 in [0, 1, 2, 3]:
        assert delta_contribution(q_usp2, {0: (m1,)}) == -2 * abs(m1)
        assert local_monopole_dim_2x(q_usp2, 0, (m1,), {}) == -4 * abs(m1)

    q_usp4 = Quiver.from_string("USp(4)@")
    for m in [(0, 0), (1, 0), (2, 1), (3, 2)]:
        expected_delta = -2 * (abs(m[0]) + abs(m[1]))
        assert delta_contribution(q_usp4, {0: m}) == expected_delta
        assert local_monopole_dim_2x(q_usp4, 0, m, {}) == 2 * expected_delta
        m_half = (sp.Rational(2 * m[0] + 1, 2), sp.Rational(2 * m[1] + 1, 2))
        m_half_scaled = (2 * m[0] + 1, 2 * m[1] + 1)
        expected_delta_half = -(abs(m_half_scaled[0]) + abs(m_half_scaled[1]))
        assert delta_contribution(q_usp4, {0: m_half}) == expected_delta_half
        assert (
            local_monopole_dim_2x(q_usp4, 0, m_half_scaled, {}) // 2
            == 2 * expected_delta_half
        )


def test_self_loop_higgs_and_coulomb_hilbert_series() -> None:
    """Verify Higgs and Coulomb Hilbert series for quivers with @ self-loops."""
    q_adhm1 = Quiver.from_string("[1] - 1@")
    assert q_adhm1.dim_cb == 1
    assert q_adhm1.dim_hb == 1
    assert q_adhm1.coulomb_hs(order=3, max_flux=6).to_list() == [
        1,
        2,
        3,
        4,
        5,
        6,
        7,
    ]
    assert q_adhm1.higgs_hs(order=3).to_list() == [1, 2, 3, 4, 5, 6, 7]

    q_adhm1_nf2 = Quiver.from_string("[2] - 1@")
    assert q_adhm1_nf2.dim_cb == 1
    assert q_adhm1_nf2.dim_hb == 2
    assert q_adhm1_nf2.coulomb_hs(order=4).to_list() == [1, 3, 5, 7, 9]
    t = sp.Symbol("t")
    expected_hb = (
        1
        + 2 * t ** sp.Rational(1, 2)
        + 6 * t
        + 10 * t ** sp.Rational(3, 2)
        + 19 * t**2
        + 28 * t ** sp.Rational(5, 2)
        + 44 * t**3
    )
    assert sp.expand(q_adhm1_nf2.higgs_hs(order=3).expr - expected_hb) == 0

    q_adhm2 = Quiver.from_string("[1] - 2@")
    assert q_adhm2.dim_cb == 2
    assert q_adhm2.dim_hb == 2
    assert q_adhm2.higgs_hs(order=2).to_list() == [1, 2, 6, 10, 19]
    assert q_adhm2.coulomb_hs(order=2, max_flux=5).to_list() == [
        1,
        2,
        6,
        10,
        19,
    ]

    q_su2_adj = Quiver.from_string("[2] - SU(2)@")
    q_usp2_adj = Quiver.from_string("[2] - USp(2)@adj")
    q_so3_adj = Quiver.from_string("[2] - SO(3)@")
    assert Quiver.from_string("[2] - USp(2)@").dim_hb == 2
    assert q_su2_adj.dim_hb == 4
    assert q_usp2_adj.dim_hb == 4
    assert q_so3_adj.dim_hb == 6
    assert q_su2_adj.higgs_hs(order=2).to_list() == [1, 0, 9, 18, 43]
    assert q_usp2_adj.higgs_hs(order=2).to_list() == [1, 0, 9, 18, 43]
    assert q_so3_adj.higgs_hs(order=2).to_list() == [1, 0, 21, 14, 216]


def test_charge_2_qed_and_e2_benchmark() -> None:
    """Verify QED with charge-2 hypers on Higgs and Coulomb branches."""
    q_e2_lr = Quiver.from_string("1 ~2~ [2]")
    q_e2_rl = Quiver.from_string("[2] ~2~ 1")

    for q in (q_e2_lr, q_e2_rl):
        assert q.dim_cb == 1
        assert q.dim_hb == 1
        assert q.excess == {0: 2} or q.excess == {1: 2}
        assert q.is_good
        assert q.coulomb_hs(order=6).to_list() == [1, 1, 3, 3, 5, 5, 7]
        assert q.coulomb_hs(order=6, half_integer=True).to_list() == [
            1,
            3,
            5,
            7,
            9,
            11,
            13,
        ]
        assert q.higgs_hs(order=6).to_list() == [1, 3, 5, 7, 9, 11, 13]

    assert (
        q_e2_lr.higgs_hs(order=4, refined=True, fugacities=["y", "x"]).expr
        == q_e2_rl.higgs_hs(order=4, refined=True, fugacities=["y", "x"]).expr
    )

    res_ref = q_e2_lr.coulomb_hs(order=4, half_integer=True, refined=True)
    w = sp.Symbol("w", positive=True)
    t = sp.Symbol("t", positive=True)
    expr_w1 = sp.expand(res_ref.expr.subs(w, 1))
    expr_wm1 = sp.expand(res_ref.expr.subs(w, -1))
    assert expr_w1 == 1 + 3 * t + 5 * t**2 + 7 * t**3 + 9 * t**4
    expr_avg = sp.expand((expr_w1 + expr_wm1) / 2)
    assert expr_avg == 1 + t + 3 * t**2 + 3 * t**3 + 5 * t**4

    q_nf3 = Quiver.from_string("1 ~2~ [3]")
    assert q_nf3.dim_cb == 1
    assert q_nf3.dim_hb == 2
    assert q_nf3.coulomb_hs(order=6).to_list() == [1, 1, 1, 3, 3, 3, 5]
    assert q_nf3.higgs_hs(order=4).to_list() == [1, 8, 27, 64, 125]


def test_charge_q_gauge_gauge_edges_and_decoupling() -> None:
    """Verify charge-q gauge-gauge edges, decoupling rules, and DP vs DFS."""
    q_unframed = Quiver.from_string("1 ~2~ 1")
    assert q_unframed.dim_cb == 1
    assert q_unframed.dim_hb == 0

    q_inconsistent = Quiver(
        [1, 1, 1], [(0, 1, 1), (1, 2, 1), (0, 2, (2, 1))]
    )
    assert q_inconsistent.dim_cb == 3
    assert q_inconsistent.dim_hb == 0

    q_framed = Quiver.from_string("[2] - 1 ~2~ 1 - [2]")
    assert q_framed.dim_cb == 2
    assert q_framed.dim_hb == 3
    hs_dp = q_framed.coulomb_hs(order=4, force_dfs=False).to_list()
    hs_dfs = q_framed.coulomb_hs(order=4, force_dfs=True).to_list()
    hs_ref_un = q_framed.coulomb_hs(order=4, refined=True).unrefine().to_list()
    # Non-unit charge-(2,1) gauge-gauge benchmark (arXiv:2004.04082)
    assert hs_dp == hs_dfs == hs_ref_un == [1, 0, 2, 2, 5, 6, 12, 12, 21]
    t = sp.Symbol("t", positive=True)
    assert q_framed.higgs_hs(order=3) == 1 + 7 * t + 38 * t**2 + 126 * t**3

    assert mixing_dim_2x((2,), (3,), (2, 1)) == abs(2 * 2 - 1 * 3)
    assert mixing_dim_2x((2,), (3,), (3, 2, 1)) == 3 * abs(2 * 2 - 1 * 3)


def test_mixed_unitary_orthosymplectic_e4_and_e5_benchmarks() -> None:
    """Verify mixed unitary-orthosymplectic E_4 = SU(5) and E_5 = SO(10) HS."""
    t = sp.Symbol("t")

    q_e4 = Quiver(
        ["SO(2)", "USp(2)", "SO(2)", "U(1)", "[1]"],
        [(0, 1), (1, 2), (1, 3), (3, 4, (2, 1))],
    )
    assert q_e4.dim_cb == 4
    assert q_e4.dim_hb == 1
    assert q_e4.coulomb_hs(order=3).to_list() == [1, 24, 200, 1000]
    expected_e4_hb = (
        1
        + t
        + t**2
        + 2 * t ** sp.Rational(5, 2)
        + t**3
        + 2 * t ** sp.Rational(7, 2)
        + t**4
        + 2 * t ** sp.Rational(9, 2)
        + 3 * t**5
    )
    assert sp.expand(q_e4.higgs_hs(order=5).expr - expected_e4_hb) == 0

    q_e5 = Quiver(
        ["SO(2)", "USp(2)", "SO(4)", "USp(2)", "SO(2)", "U(1)"],
        [(0, 1), (1, 2), (2, 3), (3, 4), (2, 5)],
    )
    assert q_e5.dim_cb == 7
    assert q_e5.dim_hb == 1
    expected_e5_hb = (
        1 + t**2 + t**3 + 2 * t**4 + t**5 + 3 * t**6 + 2 * t**7 + 3 * t**8
    )
    assert sp.expand(q_e5.higgs_hs(order=8).expr - expected_e5_hb) == 0


def test_cut_vertex_branch_decomposition_with_flavors_and_self_loops() -> None:
    """Verify cut-vertex branch decomposition preserves flavors & self-loops."""
    q_star = Quiver(
        ["U(1)", "U(1)", "U(1)", "[1]", "[1]", "[1]"],
        [(0, 0, 1), (0, 3), (0, 1), (1, 4), (0, 2), (2, 5)],
    )
    assert find_cut_vertices(q_star) == {0}
    branches = decompose_branches(q_star, 0)
    assert len(branches) == 2
    assert {0, 1, 4} in branches
    assert {0, 2, 5} in branches

    hs_dp = q_star.coulomb_hs(order=4, force_dfs=False).to_list()
    hs_dfs = q_star.coulomb_hs(order=4, force_dfs=True).to_list()
    hs_ref = q_star.coulomb_hs(order=4, refined=True).unrefine().to_list()
    assert hs_dp == hs_dfs == hs_ref == [1, 0, 7, 8, 26, 40, 88, 120, 233]

    q_wreathed_star = Quiver(
        ["U(2)", "U(1)", "U(1)", "[1]", "[1]", "[1]"],
        [(0, 3), (0, 1), (1, 4), (0, 2), (2, 5)],
    )
    hs_w_dp = q_wreathed_star.wreathed_hs(order=3, force_dfs=False).to_list()
    hs_w_dfs = q_wreathed_star.wreathed_hs(order=3, force_dfs=True).to_list()
    # Wreathed monopole series (arXiv:2007.04667)
    assert hs_w_dp == hs_w_dfs == [1, 2, 7, 18, 44, 92, 189]

    q_so_mixed = Quiver.from_string("SO(4) - USp(2) - SO(5)")
    branches_so = decompose_branches(q_so_mixed, 1)
    grouped_so = group_isomorphic_branches(q_so_mixed, branches_so)
    assert len(grouped_so) == 2


def test_wreathed_coulomb_hs_cut_charged_edge_and_e4() -> None:
    """Verify wreathed Coulomb HS with cut `(q,q)` edges and wreathed `E_4`.

    Checks cut symmetric charge-`(q,q)` unitary edges against multiplicity-`q`
    mirrors, and verifies the `Z_2`-wreathed `E_4` orthosymplectic magnetic
    quiver `SO(2)-USp(2)(SO(2))-U(1)-(2,1)-[1]` (Bourget et al.,
    arXiv:2007.04667 Sec. 3.6, Eq. (3.7), Fig. 12 and arXiv:2107.00754 Table 2,
    Sec. 4.1) in both `w`-only (`refined="w"` / `method="monopole"`,
    `(d_+, d_-) = (10, 6)`) and continuous `(x0, w)` folded `SO(2)`
    Hall-Littlewood tail (`refined=True`) modes.
    """
    q_charge2 = Quiver(
        ["U(1)", "U(1)", "[1]", "[1]"],
        [(0, 1, (2, 2)), (0, 2), (1, 3)],
    )
    q_mult2 = Quiver(
        ["U(1)", "U(1)", "[1]", "[1]"],
        [(0, 1, 2), (0, 2), (1, 3)],
    )
    hs_charge2 = q_charge2.wreathed_hs(order=3).to_list()
    hs_mult2 = q_mult2.wreathed_hs(order=3).to_list()
    assert hs_charge2 == hs_mult2 == [1, 0, 3, 2, 6, 6, 13]

    q_charge3 = Quiver(
        ["U(1)", "U(1)", "[1]", "[1]"],
        [(0, 1, (3, 3)), (0, 2), (1, 3)],
    )
    q_mult3 = Quiver(
        ["U(1)", "U(1)", "[1]", "[1]"],
        [(0, 1, 3), (0, 2), (1, 3)],
    )
    assert (
        q_charge3.wreathed_hs(order=3).to_list()
        == q_mult3.wreathed_hs(order=3).to_list()
        == [1, 1, 8, 12]
    )

    q_u2_charge2 = Quiver(
        ["U(2)", "U(2)", "[2]", "[2]"],
        [(0, 1, (2, 2)), (0, 2), (1, 3)],
    )
    q_u2_mult2 = Quiver(
        ["U(2)", "U(2)", "[2]", "[2]"],
        [(0, 1, 2), (0, 2), (1, 3)],
    )
    assert (
        q_u2_charge2.wreathed_hs(order=2).to_list()
        == q_u2_mult2.wreathed_hs(order=2).to_list()
        == [1, 1, 7]
    )

    q_e4 = Quiver(
        ["SO(2)", "USp(2)", "SO(2)", "U(1)", "[1]"],
        [(0, 1), (1, 2), (1, 3), (3, 4, (2, 1))],
    )
    t, w, x0 = symbols("t w x0")
    expected_pl_w = (6 * w + 10) * t - (12 * w + 4) * t**2 + (8 * w - 8) * t**3

    hs_e4_w_only = q_e4.wreathed_hs(order=3, refined="w")
    pl_e4_w_only = omega_z2_replace(hs_e4_w_only.pl(order=3))
    assert sp.expand(pl_e4_w_only.expr - expected_pl_w) == 0

    hs_e4_mono = q_e4.wreathed_hs(order=3, refined=True, method="monopole")
    pl_e4_mono = omega_z2_replace(hs_e4_mono.pl(order=3))
    assert hs_e4_w_only == hs_e4_mono
    assert sp.expand(pl_e4_mono.expr - expected_pl_w) == 0

    hs_e4_hyb = q_e4.wreathed_hs(order=3, refined=True)
    pl_e4_hyb = omega_z2_replace(hs_e4_hyb.pl(order=3))
    assert pl_e4_hyb.expr.free_symbols == {t, w, x0}

    expected_pl_hyb = (
        (
            (2 * x0**2 + 2 + 2 / x0**2) * w
            + (x0**4 + 2 * x0**2 + 4 + 2 / x0**2 + 1 / x0**4)
        )
        * t
        - (
            (2 * x0**4 + 2 * x0**2 + 4 + 2 / x0**2 + 2 / x0**4) * w
            + (2 * x0**2 + 2 / x0**2)
        )
        * t**2
        + ((2 * x0**4 + 4 + 2 / x0**4) * w - (2 * x0**4 + 4 + 2 / x0**4))
        * t**3
    )
    assert sp.expand(pl_e4_hyb.expr - expected_pl_hyb) == 0

    t1_even = sp.expand(pl_e4_hyb.expr).coeff(t, 1).subs(w, 0)
    b2_adj_char = x0**4 + 2 * x0**2 + 4 + 2 / x0**2 + 1 / x0**4
    assert sp.expand(t1_even - b2_adj_char) == 0
    assert t1_even.subs(x0, 1) == 10
    assert sp.expand(pl_e4_hyb.expr.subs(x0, 1) - expected_pl_w) == 0


def test_orthosymplectic_excess_classification_and_so_odd_lattice() -> None:
    """Verify SO/USp excess classification and SO(odd) integer flux lattice."""
    q_usp_bad = Quiver.from_string("USp(2) - [SO(4)]")
    assert q_usp_bad.excess == {0: -1}
    assert q_usp_bad.classify_quiver() == "Bad"
    assert q_usp_bad.is_bad

    q_so_bad = Quiver.from_string("SO(4) - [USp(4)]")
    assert q_so_bad.excess == {0: -1}
    assert q_so_bad.classify_quiver() == "Bad"
    assert q_so_bad.is_bad

    q_usp_ugly = Quiver.from_string("USp(2) - [SO(5)]")
    assert q_usp_ugly.excess == {0: -0.5}
    assert q_usp_ugly.classify_quiver() == "Ugly"
    assert q_usp_ugly.is_ugly

    q_b_star = Quiver(
        ["USp(2)", "SO(3)", "SO(3)", "SO(2)"],
        [(0, 1), (0, 2), (0, 3)],
    )
    assert q_b_star.excess == {0: 1, 1: -1, 2: -1, 3: 0}
    assert q_b_star.classify_quiver() == "Bad"

    q_so3_good = Quiver(
        ["USp(4)", "SO(3)", "SO(3)", "[SO(6)]"],
        [(0, 1), (0, 2), (0, 3)],
    )
    assert q_so3_good.excess == {0: 1, 1: 0, 2: 0}
    assert q_so3_good.classify_quiver() == "Good"
    # Integer-lattice orthosymplectic monopole formula (arXiv:1403.0585)
    assert (
        q_so3_good.coulomb_hs(order=2).to_list()
        == q_so3_good.coulomb_hs(order=2, half_integer=False).to_list()
        == [1, 2, 12]
    )
    assert (
        q_so3_good.wreathed_hs(order=2).to_list()
        == q_so3_good.wreathed_hs(order=2, half_integer=False).to_list()
        == [1, 1, 8]
    )


def test_higgs_discrete_gauging_o1_and_orthogonal() -> None:
    """Verify O(1) parity and SO(2r) discrete_gauging on Higgs branches."""
    q_so1 = mq.Quiver("SO(1)-[USp(2)]")
    assert q_so1.higgs_hs(order=3, as_list=True) == [1, 2, 3, 4, 5, 6, 7]
    hs_o1 = q_so1.higgs_hs(
        order=3,
        discrete_gauging={"type": "O1-charge-conjugation", "node": 0},
        as_list=True,
    )
    assert hs_o1 == [1, 0, 3, 0, 5, 0, 7]

    # Disconnected O(2) Higgs branch with USp(4) flavor (arXiv:2010.05889)
    t = sp.Symbol("t", positive=True)
    expected_o2 = 1 + 10 * t + 49 * t**2 + 165 * t**3 + 440 * t**4
    q_so2 = mq.Quiver("SO(2)-[USp(4)]")
    q_o2 = mq.Quiver("O+(2)-[USp(4)]")
    assert q_so2.higgs_hs(order=4, discrete_gauging={"nodes": [0]}) == (
        expected_o2
    )
    assert q_o2.higgs_hs(order=4) == expected_o2
    hs_o2_ref = q_o2.higgs_hs(order=3, refined=True)
    assert (
        q_so2.higgs_hs(
            order=3, refined=True, discrete_gauging={"nodes": [0]}
        ).expr
        == hs_o2_ref.expr
    )
    assert hs_o2_ref.unrefine() == 1 + 10 * t + 49 * t**2 + 165 * t**3

    dg_diag = {"group": "Z2", "nodes": [0, 2]}
    q_sym = mq.Quiver(
        ["SO(2)", "USp(2)", "SO(2)", "[SO(4)]"],
        [(0, 1, 1), (1, 2, 1), (1, 3, 1)],
        hs_kwargs={"discrete_gauging": dg_diag},
    )
    assert q_sym.higgs_hs(order=3, as_list=True) == [1, 0, 6, 0, 29, 0, 89]
    assert q_sym.wreathed_hs(
        branch="higgs", group=[[], [(0, 2)]], order=3, as_list=True
    ) == [1, 0, 6, 0, 20, 0, 50]

    cb_both, hb_both = q_sym.wreathed_hs(
        branch="both", group=[[], [(0, 2)]], order=2
    )
    assert cb_both.to_list(order=2) == [1, 1, 10]
    assert hb_both.to_list(order=2) == [1, 6, 20]


def test_higgs_discrete_gauging_unitary_mirror_and_wreathed() -> None:
    """Verify U(N)/SU(N) charge conjugation, 3d mirror pairs, and wreathing."""
    t = sp.Symbol("t")

    q_sqed2 = mq.Quiver("U(1)-[2]")
    assert q_sqed2.higgs_hs(
        order=4, discrete_gauging={"nodes": [0]}, as_list=True
    )[::2] == [1, 1, 3, 3, 5]

    q_sqed3 = mq.Quiver("U(1)-[3]")
    assert q_sqed3.higgs_hs(
        order=4, discrete_gauging={"nodes": [0]}, as_list=True
    )[::2] == [1, 3, 15, 30, 65]
    hs_sqed3_ref = q_sqed3.higgs_hs(
        order=2, refined=True, discrete_gauging={"nodes": [0]}
    )
    assert hs_sqed3_ref is not None
    assert len(hs_sqed3_ref.fugacities) == 1
    y = hs_sqed3_ref.fugacities[0]
    assert sp.expand(sp.Poly(hs_sqed3_ref.expr, t).nth(1)) == sp.expand(
        y**2 + 1 + y ** (-2)
    )
    assert hs_sqed3_ref.unrefine().to_list(order=2) == [1, 3, 15]

    q_a2 = mq.Quiver(
        ["U(1)", "U(1)", "U(1)"], [(0, 1, 1), (1, 2, 1), (2, 0, 1)]
    )
    hb_a2_dg = q_a2.higgs_hs(
        order=4, discrete_gauging={"nodes": [0, 1, 2]}, as_list=True
    )
    cb_sqed3_dg = q_sqed3.coulomb_hs(
        order=4, discrete_gauging={"nodes": [0]}, as_list=True
    )
    assert hb_a2_dg == cb_sqed3_dg == [1, 0, 0, 1, 1, 1, 1, 1, 2]

    q_u2_m = mq.Quiver(
        ["U(1)", "U(2)", "U(1)", "[2]"],
        [(0, 1, 1), (1, 2, 1), (1, 3, 1)],
    )
    q_u2_e = mq.Quiver("U(2)-[4]")
    assert (
        q_u2_m.higgs_hs(
            order=4, discrete_gauging={"nodes": [0, 1, 2]}, as_list=True
        )
        == q_u2_e.coulomb_hs(
            order=4, discrete_gauging={"nodes": [0]}, as_list=True
        )
        == [1, 0, 1, 0, 6, 0, 8, 0, 20]
    )

    q_tsu3 = mq.Quiver("U(1)-U(2)-[3]")
    hb_tsu3_dg = q_tsu3.higgs_hs(
        order=4, discrete_gauging={"nodes": [0, 1]}, as_list=True
    )
    assert hb_tsu3_dg[::2] == [1, 3, 20, 52, 149]
    hb_tsu3_ref = q_tsu3.higgs_hs(
        order=2, refined=True, discrete_gauging={"nodes": [0, 1]}
    )
    assert hb_tsu3_ref is not None
    assert hb_tsu3_ref.unrefine().to_list(order=2) == [1, 3, 20]

    q_su3 = mq.Quiver("SU(3)-[6]")
    hb_su3_dg = q_su3.higgs_hs(
        order=2, discrete_gauging={"nodes": [0]}, as_list=True
    )
    assert hb_su3_dg == [1, 0, 15, 20, 330]
    hb_su3_ref = q_su3.higgs_hs(
        order=2, refined=True, discrete_gauging={"nodes": [0]}
    )
    assert hb_su3_ref is not None
    assert hb_su3_ref.unrefine().to_list(order=2) == [1, 0, 15, 20, 330]

    q_split = mq.Quiver(["U(1)", "[1]", "[1]"], [(0, 1, 1), (0, 2, 1)])
    assert q_split.wreathed_hs(
        branch="higgs",
        group=[[], [(1, 2)]],
        order=5,
        discrete_gauging={"nodes": [0]},
        as_list=True,
    )[::2] == [1, 0, 2, 1, 3, 2]

    q_a3 = mq.Quiver(
        ["U(1)", "U(1)", "U(1)", "U(1)"],
        [(0, 1, 1), (1, 2, 1), (2, 3, 1), (3, 0, 1)],
    )
    for grp in ([[], [(1, 3)]], [[], [(0, 2), (1, 3)]]):
        assert q_a3.wreathed_hs(
            branch="higgs",
            group=grp,
            order=5,
            discrete_gauging={"nodes": [0, 1, 2, 3]},
            as_list=True,
        )[::2] == [1, 0, 2, 1, 3, 2]

    with pytest.warns(mq.MqtoolsWarning, match="discrete_gauging"):
        assert q_tsu3.higgs_hs(order=2, discrete_gauging={"nodes": [1]}) is None
    assert (
        q_tsu3.higgs_hs(order=2, discrete_gauging={"nodes": [1]}, warn=False)
        is None
    )

    q_flav_dg = mq.Quiver("SO(2)-[USp(4)]")
    dg_flav = {
        "group": "Z2",
        "action": "mirror magnetic gauging",
        "flavour_node": 1,
        "half_hyper_count": 2,
    }
    with pytest.warns(mq.MqtoolsWarning, match="only defined on the Coulomb"):
        cb_f, hb_f = mq.hilbert_series(
            q_flav_dg, branch="both", order=2, discrete_gauging=dg_flav
        )
    assert cb_f == 1 + t + 3 * t**2 and hb_f is None


def test_higgs_flavor_reflection_discrete_gauging_returns_none() -> None:
    """Verify flavor_reflection discrete_gauging warns and returns None."""
    t = sp.Symbol("t", positive=True)
    q_osp = mq.Quiver("SO(2)-[USp(4)]")
    dg = {"action": "flavor_reflection", "flavor_node": 1}

    with pytest.warns(mq.MqtoolsWarning, match="only defined on the Coulomb"):
        assert q_osp.higgs_hs(order=2, discrete_gauging=dg) is None

    with pytest.warns(mq.MqtoolsWarning, match="only defined on the Coulomb"):
        assert (
            q_osp.wreathed_hs(
                generators=[[]], branch="higgs", order=2, discrete_gauging=dg
            )
            is None
        )

    cb_hs, hb_hs = mq.hilbert_series(
        q_osp, branch="both", order=2, discrete_gauging=dg, warn=False
    )
    assert cb_hs == 1 + t + 3 * t**2
    assert hb_hs is None


def test_wreathed_higgs_exports_and_dispatch_entry_points() -> None:
    """Verify public exports, branch validation, and wreathed entry points."""
    from mqtools.hilbert_series import (
        hilbert_series_higgs_branch_wreathed as hs_hb_w_mid,
    )
    from mqtools.hilbert_series.branches.higgs import (
        hilbert_series_higgs_branch_wreathed as hs_hb_w_low,
    )

    assert (
        mq.hilbert_series_higgs_branch_wreathed
        is hilbert_series_higgs_branch_wreathed
    )
    assert hs_hb_w_mid is hilbert_series_higgs_branch_wreathed
    assert hs_hb_w_low is hilbert_series_higgs_branch_wreathed

    q_sym = mq.Quiver("[2]-1-[2]")
    with pytest.raises(ValueError, match="Unknown branch"):
        q_sym.wreathed_hs("Z2", branch="invalid_branch", order=2)

    t = sp.Symbol("t", positive=True)
    cb_res, hb_res = q_sym.wreathed_hs(
        "Z2",
        branch="wreathed_both",
        order=2,
        slansky=True,
        max_terms=500_000,
        verbose=False,
    )
    assert cb_res == 1 + t + 3 * t**2
    assert hb_res == 1 + 7 * t + 44 * t**2

    q = Quiver.affine("D4")
    order = 6

    hs_direct = hilbert_series_higgs_branch_wreathed(q, order=order, group="S2")
    hs_via_hb = hilbert_series_higgs_branch(q, order=order, group="S2")
    hs_via_gen = hilbert_series_higgs_branch(
        q, order=order, generators=[[(0, 1)]]
    )
    hs_via_single_perm = hilbert_series_higgs_branch_wreathed(
        q, order=order, group=[(0, 1)]
    )
    hs_via_single_cycle = hilbert_series_higgs_branch_wreathed(
        q, order=order, group=(0, 1)
    )
    hs_via_elem_list = hilbert_series_higgs_branch_wreathed(
        q, order=order, group=[[], [(0, 1)]]
    )
    hs_via_dispatcher = hilbert_series(
        q, branch="higgs", order=order, group="S2"
    )
    hs_via_dispatcher_wreathed_bool = hilbert_series(
        q, branch="higgs", order=order, wreathed=True, group="S2"
    )
    hs_via_wreathed_hb = hilbert_series(
        q, branch="wreathed_higgs", order=order, group="S2"
    )
    hs_via_quiver_hb = q.higgs_hs(order=order, group="S2")
    hs_via_quiver_wreathed_bool = q.higgs_hs(
        order=order, wreathed=True, group="S2"
    )
    hs_via_quiver_wreathing_kw = q.higgs_hs(order=order, wreathing="S2")
    hs_via_quiver_wreathed = q.wreathed_hs(
        order=order, group="S2", branch="higgs"
    )

    assert hs_direct.branch == "wreathed_higgs"
    assert hs_via_hb == hs_direct
    assert hs_via_gen == hs_direct
    assert hs_via_single_perm == hs_direct
    assert hs_via_single_cycle == hs_direct
    assert hs_via_elem_list == hs_direct
    assert hs_via_dispatcher == hs_direct
    assert hs_via_dispatcher_wreathed_bool == hs_direct
    assert hs_via_wreathed_hb == hs_direct
    assert hs_via_quiver_hb == hs_direct
    assert hs_via_quiver_wreathed_bool == hs_direct
    assert hs_via_quiver_wreathing_kw == hs_direct
    assert hs_via_quiver_wreathed == hs_direct

    hs_full_s4 = hilbert_series_higgs_branch_wreathed(q, order=order)
    assert (
        hilbert_series(q, branch="higgs", order=order, wreathed=True)
        == hs_full_s4
    )
    assert hilbert_series(q, branch="wreathed_higgs", order=order) == hs_full_s4
    assert q.higgs_hs(order=order, wreathed=True) == hs_full_s4

    hs_cb_both, hs_hb_both = hilbert_series(
        q, branch="both", order=4, group="S2"
    )
    hs_cb_both_bool, hs_hb_both_bool = hilbert_series(
        q, branch="both", order=4, wreathed=True, group="S2"
    )
    hs_cb_wreathed_branch = hilbert_series(
        q, branch="wreathed_coulomb", order=4, group="S2"
    )
    hs_cb_q, hs_hb_q = q.wreathed_hs(order=4, group="S2", branch="both")
    assert hs_cb_both.branch == "wreathed_coulomb"
    assert hs_hb_both.branch == "wreathed_higgs"
    assert hs_cb_both == hs_cb_q == hs_cb_both_bool == hs_cb_wreathed_branch
    assert hs_cb_both == q.coulomb_hs(order=4, wreathed=True, group="S2")
    assert hs_hb_both == hs_hb_q == hs_hb_both_bool
    assert hs_hb_both == hilbert_series_higgs_branch_wreathed(
        q, order=4, group="S2"
    )

    with pytest.raises(ValueError, match="Unknown or unavailable wreathing"):
        hilbert_series_higgs_branch_wreathed(q, order=2, group="S7")

    with pytest.raises(ValueError, match="Invalid wreathing cycle"):
        hilbert_series_higgs_branch_wreathed(q, order=2, group=[(1, 2)])


def test_wreathed_flipped_orthosymplectic_and_opposite_sign_edges() -> None:
    """Verify matrix-transposition traces on flipped wreathed Higgs edges.

    Wreathed Molien-Weyl benchmarks anchored to twisted conjugacy integration
    on disconnected semidirect products (arXiv:2007.04667).
    """
    t = sp.Symbol("t", positive=True)
    q_usp = mq.Quiver(
        ["[SO(4)]", "USp(2)", "USp(2)", "[SO(4)]"],
        [(0, 1, 1), (1, 2, 2), (2, 3, 1)],
    )
    hs_usp = q_usp.wreathed_hs("Z2", branch="higgs", order=3)
    assert hs_usp == (
        1
        + 9 * t
        + 20 * t ** sp.Rational(3, 2)
        + 64 * t**2
        + 188 * t ** sp.Rational(5, 2)
        + 459 * t**3
    )

    q_so2 = mq.Quiver(
        ["[USp(2)]", "SO(2)", "SO(2)", "[USp(2)]"],
        [(0, 1, 1), (1, 2, 2), (2, 3, 1)],
    )
    hs_so2 = q_so2.wreathed_hs("Z2", branch="higgs", order=3)
    assert hs_so2 == (
        1
        + 10 * t
        + 20 * t ** sp.Rational(3, 2)
        + 86 * t**2
        + 196 * t ** sp.Rational(5, 2)
        + 605 * t**3
    )

    q_opp = mq.Quiver(
        ["[U(2)]", "U(1)", "U(1)", "[U(2)]"],
        [(0, 1, 1), (1, 2, ((1, 1, 1), (1, 1, -1))), (2, 3, 1)],
    )
    hs_opp = q_opp.wreathed_hs("Z2", branch="higgs", order=3)
    assert hs_opp == (
        1
        + 4 * t
        + 6 * t ** sp.Rational(3, 2)
        + 19 * t**2
        + 24 * t ** sp.Rational(5, 2)
        + 73 * t**3
    )


def test_wreathed_symplectic_orientation_sign_on_flipped_unitary_edges() -> (
    None
):
    """Verify symplectic orientation sign and central Z2 closure on cycles."""
    t = sp.Symbol("t", positive=True)

    q_a1 = mq.Quiver("1 == 1")
    hs_a1 = q_a1.wreathed_hs([[(0, 1)]], branch="higgs", order=4)
    assert hs_a1 == 1 + t + 3 * t**2 + 3 * t**3 + 5 * t**4

    q_a3 = mq.Quiver.affine("A3")
    dic2 = 1 + 2 * t**2 + t**3 + 3 * t**4
    assert q_a3.wreathed_hs([[(0, 1), (2, 3)]], branch="higgs", order=4) == dic2
    assert q_a3.wreathed_hs([[(1, 3)]], branch="higgs", order=4) == dic2
    assert q_a3.wreathed_hs("D4", branch="higgs", order=4) == dic2

    q_a5 = mq.Quiver.affine("A5")
    dic3 = 1 + t**2 + t**3 + 2 * t**4 + t**5 + 3 * t**6
    assert (
        q_a5.wreathed_hs([[(0, 1), (2, 5), (3, 4)]], branch="higgs", order=6)
        == dic3
    )

    q_a2 = mq.Quiver.affine("A2")
    hs_a2_z3 = q_a2.wreathed_hs("Z3", branch="higgs", order=4)
    assert hs_a2_z3 == q_a2.higgs_hs(order=4)
    assert q_a2.wreathed_hs("S3", branch="higgs", order=6) == dic3

    q_chain = mq.Quiver("[1]-1-1-[1]")
    assert q_chain.wreathed_hs("Z2", branch="higgs", order=6) == dic3

    q_u2_chain = mq.Quiver(
        ["[2]", "U(2)", "U(2)", "[2]"], [(0, 1, 1), (1, 2, 1), (2, 3, 1)]
    )
    assert q_u2_chain.wreathed_hs("Z2", branch="higgs", order=2) == (
        1 + 3 * t + 16 * t**2
    )
    hs_u2_chain_ref = q_u2_chain.wreathed_hs(
        "Z2", branch="higgs", order=1, refined=True
    )
    assert hs_u2_chain_ref is not None
    assert hs_u2_chain_ref.unrefine() == 1 + 3 * t


@pytest.mark.slow
def test_affine_d4_all_11_conjugacy_classes_and_30_subgroups() -> None:
    """Verify all 11 conjugacy classes and 30 subgroups of S4 on affine D4."""
    q = Quiver.affine("D4")
    t = sp.Symbol("t", positive=True)

    order = 10
    hs_d4 = pe(2 * t**2 + t**3 - t**6, order=order)
    hs_d6 = pe(t**2 + t**4 + t**5 - t**10, order=order)
    hs_e6 = pe(t**3 + t**4 + t**6 - t**12, order=order)
    hs_e7 = pe(t**4 + t**6 + t**9 - t**18, order=order)

    expected_by_name = {
        "1": hs_d4,
        "double_transposition": hs_d4,
        "normal_klein": hs_d4,
        "S2": hs_d6,
        "Z4": hs_d6,
        "non_normal_klein": hs_d6,
        "D4": hs_d6,
        "Z3": hs_e6,
        "A4": hs_e6,
        "S3": hs_e7,
        "S4": hs_e7,
    }

    for group_name, target_hs in expected_by_name.items():
        res = hilbert_series_higgs_branch_wreathed(
            q, order=order, group=group_name
        )
        assert res == target_hs, (
            f"Mismatch for {group_name}: got {res}, expected {target_hs}"
        )

    subgroups = q.get_subgroups()
    assert len(subgroups) == 30

    counts = {"D4": 0, "D6": 0, "E6": 0, "E7": 0}
    for sg in subgroups:
        res_sg = hilbert_series_higgs_branch_wreathed(q, order=order, group=sg)
        if res_sg == hs_d4:
            counts["D4"] += 1
        elif res_sg == hs_d6:
            counts["D6"] += 1
        elif res_sg == hs_e6:
            counts["E6"] += 1
        elif res_sg == hs_e7:
            counts["E7"] += 1
        else:
            pytest.fail(f"Unexpected series for subgroup {sg}: {res_sg}")

    assert counts == {"D4": 5, "D6": 15, "E6": 5, "E7": 5}

    hs_s4_18 = hilbert_series_higgs_branch_wreathed(q, order=18, group="S4")
    hs_e7_18 = pe(t**4 + t**6 + t**9 - t**18, order=18)
    assert hs_s4_18 == hs_e7_18


def test_affine_e6_multi_node_legs_wreathing() -> None:
    """Verify wreathed Higgs branch on affine E6 with three length-2 legs."""
    q_e6 = Quiver.affine("E6")
    t = sp.Symbol("t", positive=True)

    order = 6
    hs_e6_target = pe(t**3 + t**4 + t**6 - t**12, order=order)
    hs_e7_target = pe(t**4 + t**6 + t**9 - t**18, order=order)

    for grp in ("1", "Z3"):
        res = hilbert_series_higgs_branch_wreathed(q_e6, order=order, group=grp)
        assert res == hs_e6_target

    for grp in ("S2", "S3"):
        res = hilbert_series_higgs_branch_wreathed(q_e6, order=order, group=grp)
        assert res == hs_e7_target


def test_symmetric_product_plethystic_identities_u_su_so_usp() -> None:
    """Verify cycle-index symmetric-power identities across U, SU, SO, USp."""
    order = 6

    q_u1_single = Quiver("1 - [2]")
    sr1 = q_u1_single.higgs_hs(order=order)
    t = sr1.grading_var
    h1 = sr1.expr

    q_u1_pair = Quiver(
        [
            QuiverNode(1),
            QuiverNode(2, is_flavor=True),
            QuiverNode(1),
            QuiverNode(2, is_flavor=True),
        ],
        [(0, 1, 1), (2, 3, 1)],
    )
    hs_pair_z2 = q_u1_pair.wreathed_hs(
        order=order, group=[(0, 2), (1, 3)], branch="higgs"
    )
    expected_sym2 = _truncate_poly(
        sp.Rational(1, 2) * (h1**2 + h1.subs(t, t**2)), t, order
    )
    assert sp.expand(hs_pair_z2.expr - expected_sym2) == 0

    h1_ref_sr = q_u1_single.higgs_hs(order=order, refined=True)
    t_ref = h1_ref_sr.grading_var
    hs_pair_z2_ref = q_u1_pair.wreathed_hs(
        order=order, group=[(0, 2), (1, 3)], branch="higgs", refined=True
    )
    sub_map = dict(
        zip(h1_ref_sr.fugacities, hs_pair_z2_ref.fugacities, strict=False)
    )
    h1_f = h1_ref_sr.expr.subs(sub_map)
    sq_map = {t_ref: t_ref**2}
    for f_sym in hs_pair_z2_ref.fugacities:
        sq_map[f_sym] = f_sym**2
    expected_sym2_ref = _truncate_poly(
        sp.Rational(1, 2) * (h1_f**2 + h1_f.subs(sq_map)), t_ref, order
    )
    assert sp.expand(hs_pair_z2_ref.expr - expected_sym2_ref) == 0
    assert hs_pair_z2_ref.unrefine() == hs_pair_z2

    q_u1_triple = Quiver(
        [
            QuiverNode(1),
            QuiverNode(2, is_flavor=True),
            QuiverNode(1),
            QuiverNode(2, is_flavor=True),
            QuiverNode(1),
            QuiverNode(2, is_flavor=True),
        ],
        [(0, 1, 1), (2, 3, 1), (4, 5, 1)],
    )
    hs_triple_z3 = q_u1_triple.wreathed_hs(
        order=order, group=[(0, 2, 4), (1, 3, 5)], branch="higgs"
    )
    expected_z3 = _truncate_poly(
        sp.Rational(1, 3) * (h1**3 + 2 * h1.subs(t, t**3)), t, order
    )
    assert sp.expand(hs_triple_z3.expr - expected_z3) == 0

    hs_triple_s3 = q_u1_triple.wreathed_hs(
        order=order,
        generators=[[(0, 2, 4), (1, 3, 5)], [(0, 2), (1, 3)]],
        branch="higgs",
    )
    expected_s3 = _truncate_poly(
        sp.Rational(1, 6)
        * (h1**3 + 3 * h1 * h1.subs(t, t**2) + 2 * h1.subs(t, t**3)),
        t,
        order,
    )
    assert sp.expand(hs_triple_s3.expr - expected_s3) == 0

    non_abelian_specs = [
        ("SU", 2, "U", 3),
        ("SO", 3, "USp", 4),
        ("USp", 2, "SO", 6),
    ]
    for g_alg, g_n, f_alg, f_n in non_abelian_specs:
        q_single = Quiver(
            [
                QuiverNode(N=g_n, algebra=g_alg),
                QuiverNode(N=f_n, algebra=f_alg, is_flavor=True),
            ],
            [(0, 1, 1)],
        )
        q_pair = Quiver(
            [
                QuiverNode(N=g_n, algebra=g_alg),
                QuiverNode(N=f_n, algebra=f_alg, is_flavor=True),
                QuiverNode(N=g_n, algebra=g_alg),
                QuiverNode(N=f_n, algebra=f_alg, is_flavor=True),
            ],
            [(0, 1, 1), (2, 3, 1)],
        )
        sr_s = q_single.higgs_hs(order=4)
        t_s = sr_s.grading_var
        h_s = sr_s.expr
        hs_p = q_pair.wreathed_hs(
            order=4, group=[(0, 2), (1, 3)], branch="higgs"
        )
        exp_p = _truncate_poly(
            sp.Rational(1, 2) * (h_s**2 + h_s.subs(t_s, t_s**2)), t_s, 4
        )
        assert sp.expand(hs_p.expr - exp_p) == 0, (
            f"Failed Sym^2 for {g_alg}({g_n})"
        )


def test_wreathed_orientation_reversing_edges_self_loops_and_charges() -> None:
    """Verify orientation-reversing edges, self-loops, and charged edges.

    Closed-form Kleinian C^2 / Gamma and symmetric-product orbifold benchmarks
    for wreathed quivers (arXiv:2007.04667).
    """
    t = sp.Symbol("t", positive=True)

    q_a1 = Quiver("1 == 1")
    hs_a1_unw = q_a1.higgs_hs(order=8)
    assert hs_a1_unw == pe(3 * t - t**2, order=8)
    assert q_a1.wreathed_hs(order=8, group="1", branch="higgs") == hs_a1_unw

    hs_a1_w = q_a1.wreathed_hs(order=8, group=[(0, 1)], branch="higgs")
    assert hs_a1_w == pe(t + 2 * t**2 - t**4, order=8)

    q_a2 = Quiver.affine("A2")
    hs_a2_unw = q_a2.higgs_hs(order=8)
    assert q_a2.wreathed_hs(order=8, group="1", branch="higgs") == hs_a2_unw

    hs_a2_z3 = q_a2.wreathed_hs(order=8, group="Z3", branch="higgs")
    hs_a2_s3 = q_a2.wreathed_hs(order=8, group="S3", branch="higgs")
    assert hs_a2_z3 == pe(t + 2 * t ** sp.Rational(3, 2) - t**3, order=8)
    assert hs_a2_s3 == pe(t**2 + t**3 + t**4 - t**8, order=8)

    q_loop = Quiver(
        [QuiverNode(1), QuiverNode(1), QuiverNode(1, is_flavor=True)],
        [(0, 0, 1), (1, 1, 1), (0, 2, 1), (1, 2, 1)],
    )
    hs_loop_w = q_loop.wreathed_hs(order=4, group=[(0, 1)], branch="higgs")
    assert hs_loop_w == pe(2 * t ** sp.Rational(1, 2) + 3 * t - t**2, order=4)

    q_charged_cyc = Quiver(
        [QuiverNode(1), QuiverNode(1), QuiverNode(1)],
        [(0, 1, (2, 2)), (0, 2, (2, 2)), (1, 2, (2, 2))],
    )
    hs_charged_w = q_charged_cyc.wreathed_hs(
        order=4, group=[(1, 2)], branch="higgs"
    )
    assert hs_charged_w == pe(t**2 + t**3 + t**4 - t**8, order=4)


def test_refined_wreathed_higgs_branch_and_options() -> None:
    """Verify refined wreathed Higgs branch and optional keyword arguments."""
    q = Quiver(
        [
            QuiverNode(1),
            QuiverNode(1),
            QuiverNode(1),
            QuiverNode(2, is_flavor=True),
            QuiverNode(2, is_flavor=True),
        ],
        [(0, 1, 1), (0, 2, 1), (1, 3, 1), (2, 4, 1)],
    )
    order = 4
    grp = [(1, 2), (3, 4)]

    hs_unref = q.wreathed_hs(
        order=order, group=grp, branch="higgs", refined=False
    )
    t_var = hs_unref.grading_var
    assert hs_unref.expr == (
        1 + 3 * t_var + 19 * t_var**2 + 53 * t_var**3 + 151 * t_var**4
    )
    hs_ref = q.wreathed_hs(order=order, group=grp, branch="higgs", refined=True)

    assert hs_ref.unrefine() == hs_unref

    hs_custom = q.wreathed_hs(
        order=order,
        group=grp,
        branch="higgs",
        refined=True,
        fugacities={3: ["a"]},
    )
    assert "a" in {s.name for s in hs_custom.expr.free_symbols}
    assert hs_custom.unrefine() == hs_unref

    hs_unref_node = q.wreathed_hs(
        order=order,
        group=grp,
        branch="higgs",
        refined=True,
        unrefine_nodes=[3, 4],
    )
    assert hs_unref_node == hs_unref

    hs_list = q.wreathed_hs(
        order=order, group=grp, branch="higgs", as_list=True
    )
    assert isinstance(hs_list, list)
    assert len(hs_list) == 2 * order + 1
    assert hs_list[::2] == hs_unref.to_list()

    hs_dc = q.wreathed_hs(
        order=order, group=grp, branch="higgs", double_charge=True
    )
    t_var = hs_unref.grading_var
    assert hs_dc.double_charge is True
    assert sp.expand(hs_dc.expr - hs_unref.expr.subs(t_var, t_var**2)) == 0


def test_wreathed_hs_ergonomics_and_framed_coulomb_consistency() -> None:
    """Verify positional subgroup, subgroup= alias, closure, and framed CB."""
    q_framed = Quiver("1 - 2([2]) - 1")
    sym = q_framed.symmetries
    sgs = q_framed.subgroups
    assert sgs == q_framed.get_subgroups() == find_all_subgroups(q_framed)
    assert sym.fixed_nodes == [1, 3]
    assert "SymmetryGroup(Z2" in sym.summary()
    assert "SubgroupList (2 subgroups)" in sgs.summary()
    assert list(sgs.by_order.keys()) == [1, 2]
    assert [g.name for g in sgs.representatives()] == ["1", "Z2"]

    cb_unw = q_framed.coulomb_hs(order=3)
    cb_id = q_framed.wreathed_hs("1", branch="coulomb", order=3)
    assert cb_id.to_list() == cb_unw.to_list() == [1, 15, 104, 475]

    sg_z2 = sgs["Z2"]
    cb_pos = q_framed.wreathed_hs(sg_z2, branch="coulomb", order=3)
    cb_kw = q_framed.wreathed_hs(order=3, subgroup="Z2", branch="coulomb")
    cb_gen = q_framed.coulomb_hs(order=3, wreathed=True, subgroup=[[(0, 2)]])
    cb_dict = hilbert_series_coulomb_branch_wreathed(
        q_framed, order=3, subgroup={0: 2, 2: 0, 1: 1, 3: 3}
    )
    cb_fn = hilbert_series_coulomb_branch(
        q_framed, order=3, wreathed=True, subgroup="Z2"
    )
    assert (
        cb_pos.to_list()
        == cb_kw.to_list()
        == cb_gen.to_list()
        == cb_dict.to_list()
        == cb_fn.to_list()
        == [1, 10, 64, 270]
    )

    hb_pos = q_framed.wreathed_hs(sg_z2, branch="higgs", order=3)
    hb_kw = q_framed.higgs_hs(order=3, wreathed=True, subgroup="Z2")
    hb_dispatcher = hilbert_series(
        q_framed, branch="wreathed_higgs", subgroup="Z2", order=3
    )
    assert (
        hb_pos.to_list()
        == hb_kw.to_list()
        == hb_dispatcher.to_list()
        == [1, 3, 6, 10]
    )


def test_finite_permutation_group_identification() -> None:
    """Verify general finite permutation group recognition in SymmetryGroup."""
    assert SymmetryGroup([]).name == "∅"
    assert SymmetryGroup([[]]).name == "1"

    assert generate_subgroup([[(1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11)]]).name == (
        "Z11"
    )
    assert generate_subgroup([[(1, 2, 3), (4, 5, 6, 7, 8)]]).name == "Z15"

    assert (
        generate_subgroup([[(1, 2)], [(3, 4)], [(5, 6)], [(7, 8)]]).name
        == "Z2^4"
    )
    assert (
        generate_subgroup([[(1, 2, 3, 4)], [(5, 6, 7, 8)]]).name == "Z4 x Z4"
    )
    assert (
        generate_subgroup([[(1, 2, 3, 4)], [(5, 6, 7)], [(8, 9)]]).name
        == "Z12 x Z2"
    )
    assert (
        generate_subgroup([[(1, 2, 3)], [(4, 5, 6)], [(7, 8, 9)]]).name
        == "Z3^3"
    )

    v4_normal = generate_subgroup([[(1, 2), (3, 4)], [(1, 3), (2, 4)]])
    v4_non_normal = generate_subgroup([[(1, 2)], [(3, 4)]])
    assert v4_normal.order == 4
    assert v4_non_normal.order == 4
    assert v4_normal.name == "Z2 x Z2"
    assert v4_non_normal.name == "Z2 x Z2"

    s5 = generate_subgroup([[(1, 2, 3, 4, 5)], [(1, 2)]])
    assert s5.order == 120
    assert s5.name == "S5"

    a5 = generate_subgroup([[(1, 2, 3, 4, 5)], [(1, 2, 3)]])
    assert a5.order == 60
    assert a5.name == "A5"

    s6 = generate_subgroup([[(1, 2, 3, 4, 5, 6)], [(1, 2)]])
    assert s6.order == 720
    assert s6.name == "S6"

    a6 = generate_subgroup([[(1, 2, 3, 4, 5)], [(1, 2, 3, 4, 6)]])
    assert a6.order == 360
    assert a6.name == "A6"

    d7 = generate_subgroup([[(1, 2, 3, 4, 5, 6, 7)], [(2, 7), (3, 6), (4, 5)]])
    assert d7.order == 14
    assert d7.name == "D7"

    d8 = generate_subgroup(
        [[(1, 2, 3, 4, 5, 6, 7, 8)], [(2, 8), (3, 7), (4, 6)]]
    )
    assert d8.order == 16
    assert d8.name == "D8"

    f20 = generate_subgroup([[(1, 2, 3, 4, 5)], [(2, 3, 5, 4)]])
    assert f20.order == 20
    assert f20.name == "F20"

    f21 = generate_subgroup([[(1, 2, 3, 4, 5, 6, 7)], [(2, 3, 5), (4, 7, 6)]])
    assert f21.order == 21
    assert f21.name == "F21"

    f42 = generate_subgroup([[(1, 2, 3, 4, 5, 6, 7)], [(2, 4, 3, 7, 5, 6)]])
    assert f42.order == 42
    assert f42.name == "F42"

    s3_x_z3 = generate_subgroup([[(1, 2, 3)], [(1, 2)], [(4, 5, 6)]])
    assert s3_x_z3.order == 18
    assert s3_x_z3.name == "S3 x Z3"

    s3_x_s3 = generate_subgroup([[(1, 2, 3)], [(1, 2)], [(4, 5, 6)], [(4, 5)]])
    assert s3_x_s3.order == 36
    assert s3_x_s3.name == "S3 x S3"

    d4_x_z3 = generate_subgroup([[(1, 2, 3, 4)], [(1, 3)], [(5, 6, 7)]])
    assert d4_x_z3.order == 24
    assert d4_x_z3.name == "D4 x Z3"

    s4_x_s3 = generate_subgroup(
        [[(1, 2, 3, 4)], [(1, 2)], [(5, 6, 7)], [(5, 6)]]
    )
    assert s4_x_s3.order == 144
    assert s4_x_s3.name == "S4 x S3"


def test_fugacity_list_normalization_and_scalar_cleaning() -> None:
    """Verify ResPoly public fugacity parsing and scalar tolerance cleaning."""
    rp_none = ResPoly({(): 7}, None)
    assert rp_none.fugacities == []
    assert rp_none.get_constant_term() == 7

    rp_str = ResPoly({(1, 0, -1): complex(3.0 + 1e-13, -1e-13)}, "x, y  z")
    assert [s.name for s in rp_str.fugacities] == ["x", "y", "z"]
    assert all(s.is_positive for s in rp_str.fugacities)
    x_s, _, z_s = rp_str.fugacities
    assert rp_str.to_sympy() == 3 * x_s / z_s

    x = sp.Symbol("x", positive=True)
    assert ResPoly({(1,): sp.Integer(-4)}, x).to_sympy() == -4 * x
    assert ResPoly({(2,): 5}, 1).to_sympy() == 5
    assert ResPoly({(1,): 2}, 2.5).to_sympy() == sp.Float(5.0)

    mixed_rp = ResPoly({(1, 0, 1, 1): 1}, ["a, b", 1, x])
    assert len(mixed_rp.fugacities) == 4
    assert mixed_rp.fugacities[2] == sp.Integer(1)
    assert mixed_rp.fugacities[3] == x

    c_int = ResPoly(
        {(): complex(3.0 + 1e-13, -1e-13)}, None
    ).get_constant_term()
    assert c_int == 3 and isinstance(c_int, int)
    c_real = ResPoly({(): complex(2.5, 1e-13)}, None).get_constant_term()
    assert c_real == 2.5 and isinstance(c_real, float)
    c_imag = ResPoly({(): complex(2.0, 0.5)}, None).get_constant_term()
    assert c_imag == complex(2.0, 0.5)

    f_int = ResPoly({(): 5.0 - 1e-12}, None).get_constant_term()
    assert f_int == 5 and isinstance(f_int, int)
    f_val = ResPoly({(): sp.Float(1.25)}, None).get_constant_term()
    assert f_val == 1.25 and isinstance(f_val, float)

    exact_rat = sp.Rational(3, 2)
    assert ResPoly({(): exact_rat}, None).get_constant_term() == exact_rat


def test_get_dynkin_classical_exceptional_and_slansky_conventions() -> None:
    """Verify get_dynkin across classical, exceptional, and rank-0 algebras."""
    for triv_spec in (
        ("SU(1)", None),
        ("SO(1)", None),
        ("A0", None),
        ("U(1)", None),
        ("U(1) + U(1)", None),
        ("A", 0),
        ("U", 1),
        ("SU", 1),
        ("USp", 0),
        ("SO", 0),
        ("SU(1)", 0),
        ("U(1)", 0),
        ("U(1) + U(1)", 0),
    ):
        assert get_dynkin(*triv_spec) == []

    assert get_dynkin("SO(2)", irrep="fundamental") == [1]
    assert get_dynkin("SO(2)", irrep="adjoint") == [0]
    assert get_dynkin("O+(2)", irrep="fundamental") == [1]
    assert get_dynkin("Pin-(2)", irrep="adjoint") == [0]
    assert get_dynkin("SO(3)", 1) == [2]
    assert get_dynkin("U(3)") == [1, 0]
    assert get_dynkin("U", np.int64(3)) == [1, 0]
    assert get_dynkin("U(3)", 2) == [1, 0]
    assert get_dynkin("SU(3)", 2) == [1, 0]
    assert get_dynkin("USp", 2) == [1, 0]
    assert get_dynkin("Sp", 3) == [1, 0, 0]
    assert get_dynkin("SO", 3) == [1, 0, 0]
    assert get_dynkin("Spin", 4) == [1, 0, 0, 0]
    assert get_dynkin("O+", 2) == [1, 1]
    assert get_dynkin("Pin-", 3) == [1, 0, 0]

    assert get_dynkin("SU(4)", "antifundamental") == [0, 0, 1]
    assert get_dynkin("SU(3)", "trivial") == [0, 0]
    assert get_dynkin("E6", irrep="singlet") == [0, 0, 0, 0, 0, 0]

    exceptional_dims = {
        "E6": (27, 78),
        "E7": (56, 133),
        "E8": (248, 248),
        "F4": (26, 52),
        "G2": (7, 14),
    }
    for alg, (fund_dim, adj_dim) in exceptional_dims.items():
        for sl in (False, True):
            hw_f = get_dynkin(alg, irrep="fundamental", slansky=sl)
            hw_af = get_dynkin(alg, irrep="antifundamental", slansky=sl)
            hw_adj = get_dynkin(alg, irrep="adjoint", slansky=sl)
            assert mq.weyl_dimension(alg, hw_f, slansky=sl) == fund_dim
            assert mq.weyl_dimension(alg, hw_af, slansky=sl) == fund_dim
            assert mq.weyl_dimension(alg, hw_adj, slansky=sl) == adj_dim
            if alg == "E6":
                assert hw_af != hw_f
            else:
                assert hw_af == hw_f

    assert get_dynkin("E6", irrep="antifundamental", slansky=False) == [
        0,
        0,
        0,
        0,
        0,
        1,
    ]
    assert get_dynkin("E6", irrep="antifundamental", slansky=True) == [
        0,
        0,
        0,
        0,
        1,
        0,
    ]

    assert get_dynkin("E", 6) == [1, 0, 0, 0, 0, 0]
    assert get_dynkin("E", 7) == [0, 0, 0, 0, 0, 0, 1]
    assert get_dynkin("E", 8) == [0, 0, 0, 0, 0, 0, 0, 1]
    assert get_dynkin("F", 4) == [0, 0, 0, 1]
    assert get_dynkin("G", 2) == [1, 0]


def test_get_dynkin_invalid_algebra_rank_and_irrep_guards() -> None:
    """Verify ValueError guards in get_dynkin for invalid algebras and ranks."""
    bad_algs: tuple[typing.Any, ...] = ("", "   ", 123)
    for bad_alg in bad_algs:
        with pytest.raises(ValueError, match="Unrecognized algebra"):
            get_dynkin(bad_alg)

    for comp_args in (
        ("SU(2) + SU(3)", None),
        ("U(1) + SU(3)", None),
        ("SU(2) + SU(3)", 2),
    ):
        with pytest.raises(ValueError, match="Composite direct-sum"):
            get_dynkin(*comp_args)

    bad_ranks: tuple[typing.Any, ...] = (True, False, 2.5)
    for bad_rank in bad_ranks:
        with pytest.raises(ValueError, match="rank must be an integer"):
            get_dynkin("A", bad_rank)

    for neg_spec, pat in (
        (("U", 0), r"U\(N\) requires N >= 1"),
        (("SU", 0), r"SU\(N\) requires N >= 1"),
        (("A", -1), r"Cartan family 'A' requires rank >= 0"),
        (("USp", -1), r"USp requires rank >= 0"),
        (("SO", -1), r"SO requires rank >= 0"),
    ):
        with pytest.raises(ValueError, match=pat):
            get_dynkin(*neg_spec)

    with pytest.raises(ValueError, match="Unsupported representation"):
        get_dynkin("SU(3)", irrep="spinor")


def test_laurent_expr_to_dict_symbolic_parameters_and_cancellation() -> None:
    """Verify symbolic Laurent conversion, name matching, and cancellation."""
    z_pos = sp.Symbol("z", positive=True)
    z_plain = sp.Symbol("z")
    a, b = sp.symbols("a b")

    assert ResPoly.from_sympy(sp.Integer(0), [z_pos]).data_dict == {}

    sr = mq.SeriesResult(z_pos**2 + 3 + 2 / z_pos, fugacities=[z_pos])
    rp_sr = ResPoly.from_sympy(sr, [z_pos])
    assert rp_sr.data_dict == {(2,): 1, (0,): 3, (-1,): 2}

    rp_plain = ResPoly.from_sympy(2 * z_plain + 5 / z_plain**2, "z")
    assert rp_plain.data_dict == {(1,): 2, (-2,): 5}

    rp_cancel = ResPoly.from_sympy(z_pos - z_plain, [z_pos])
    assert rp_cancel.data_dict == {}

    rp_accum = ResPoly.from_sympy(z_pos + 2 * z_plain, [z_pos])
    assert rp_accum.data_dict == {(1,): 3}

    rp_param = ResPoly.from_sympy(a**2 * z_pos + b / z_pos + 4, [z_pos])
    assert rp_param.data_dict == {(1,): a**2, (-1,): b, (0,): 4}
    assert sp.expand(rp_param.to_sympy() - (a**2 * z_pos + b / z_pos + 4)) == 0

    rp_cplx = ResPoly.from_sympy((1 + 2 * sp.I) * z_pos, [z_pos])
    assert rp_cplx.data_dict == {(1,): complex(1.0, 2.0)}


def test_respoly_equality_constant_term_and_serialization() -> None:
    """Verify ResPoly equality, constant term, and LaTeX/Mathematica exports."""
    z = sp.Symbol("z", positive=True)
    a = sp.Symbol("a")

    rp = ResPoly.from_sympy(z + 2 + 1 / z, [z])
    rp_same = ResPoly({(1,): 1, (0,): 2, (-1,): 1}, "z")
    rp_diff = ResPoly({(1,): 1}, [z])
    assert rp == rp_same
    assert rp != rp_diff
    assert rp == z + 2 + 1 / z
    assert rp.get_constant_term() == 2
    assert rp_diff.get_constant_term() == 0

    rp_scalar = ResPoly({(): 9}, None)
    assert rp_scalar.get_constant_term() == 9

    rp_types = ResPoly(
        {
            (2,): Fraction(3, 5),
            (1,): complex(4.0, 1e-14),
            (0,): a,
            (-1,): complex(1.0, 2.0),
        },
        [z],
    )
    sym_expr = rp_types.to_sympy()
    assert sym_expr.coeff(z, 2) == sp.Rational(3, 5)
    assert sym_expr.coeff(z, 1) == 4
    assert sym_expr.subs(z, 1).has(a)

    latex_str = rp.to_latex()
    math_str = rp.to_mathematica()
    jupyter_str = rp._repr_latex_()
    assert "z" in latex_str
    assert "z" in math_str
    assert jupyter_str.startswith("$") and jupyter_str.endswith("$")
    assert "z" in str(rp)
    assert repr(rp) == str(rp)

    rp_zero = ResPoly({}, [z])
    assert rp_zero.to_sympy() == 0
    assert rp_zero.to_latex() == "0"
    assert rp_zero.to_mathematica() == "0"
    assert str(rp_zero) == "0"
    assert repr(rp_zero) == "0"
    assert rp_zero._repr_latex_() == "$0$"


def test_bifundamental_trivial_and_abelian_so2_endpoints() -> None:
    """Verify A0, U(1), and SO(2)/D1 endpoints in bifundamental characters."""
    x, y = sp.symbols("x y", positive=True)

    for triv_hw in ("fundamental", "adjoint", "trivial", "0", "1", 0, 1, ()):
        ch = higgs_bifundamental_character(
            "SU(1)", triv_hw, "U(1)", 1, u_fugacities=None, v_fugacities=[y]
        )
        assert sp.expand(ch.expr) == y + 1 / y

    ch_so1 = higgs_bifundamental_character(
        "U(1)", 1, "SO(1)", None, u_fugacities=[y], v_fugacities=None
    )
    assert sp.expand(ch_so1.expr) == y + 1 / y
    assert list(ch_so1.fugacities) == [y]

    ch_a0 = higgs_bifundamental_character(
        "A", "trivial", "U(1)", 1, u_fugacities=None, v_fugacities=[y]
    )
    assert sp.expand(ch_a0.expr) == y + 1 / y
    assert list(ch_a0.fugacities) == [y]

    for bad_a0_hw, pat in (
        ("spinor", "Unsupported representation"),
        (2, "Unsupported dimension/charge"),
        ([1], "expects 0 Dynkin labels"),
        ({"dynkin": []}, "Unsupported representation"),
    ):
        with pytest.raises(ValueError, match=pat):
            higgs_bifundamental_character("U(1)", 1, "SU(1)", bad_a0_hw)

    for bad_alg in ("", "   ", "U(1) + U(1)"):
        with pytest.raises(ValueError, match="Unrecognized algebra"):
            higgs_bifundamental_character(bad_alg, "fundamental", "U(1)", 1)

    assert (
        sp.expand(
            higgs_bifundamental_character(
                "U(1)", "fundamental", "U(1)", 1, "x", "y"
            ).expr
        )
        == x / y + y / x
    )
    assert (
        sp.expand(
            higgs_bifundamental_character(
                "U(1)", "antifundamental", "U(1)", {"q": 2}, "x", "y"
            ).expr
        )
        == y**2 * x + 1 / (y**2 * x)
    )
    assert (
        sp.expand(
            higgs_bifundamental_character(
                "U(1)", "adjoint", "U(1)", {"charge": -3}, [x], [y]
            ).expr
        )
        == y**3 + 1 / y**3
    )
    assert (
        sp.expand(
            higgs_bifundamental_character(
                "U(1)", [2], "U(1)", np.int64(1), [x], [y]
            ).expr
        )
        == x**2 / y + y / x**2
    )

    for bad_u1_hw, pat in (
        ({"dynkin": [1]}, "requires key 'q' or 'charge'"),
        ([1, 2], "must have length 1"),
        (1.5, "Unsupported highest_weight"),
    ):
        with pytest.raises(ValueError, match=pat):
            higgs_bifundamental_character(
                "U(1)", bad_u1_hw, "U(1)", 1, [x], [y]
            )

    ch_so2_fund = higgs_bifundamental_character(
        "SO(2)", {"dynkin": [2]}, "U(1)", 1, [x], [y]
    )
    assert sp.expand(ch_so2_fund.expr) == sp.expand(
        (x**2 + 1 / x**2) * (y + 1 / y)
    )
    ch_so2_adj = higgs_bifundamental_character(
        "SO(2)", "adjoint", "U(1)", 1, [x], [y]
    )
    assert sp.expand(ch_so2_adj.expr) == y + 1 / y
    ch_d1_letter = higgs_bifundamental_character(
        "D", 2, "U(1)", 1, [x], [y]
    )
    assert sp.expand(ch_d1_letter.expr) == sp.expand(ch_so2_fund.expr)

    with pytest.raises(ValueError, match="length 1"):
        higgs_bifundamental_character(
            "SO(2)", {"dynkin": [1, 2]}, "U(1)", 1, [x], [y]
        )


def test_bifundamental_unitary_un_representations_and_guards() -> None:
    """Verify U(N) string/mapping representations and Z_N congruence guards."""
    x1, x2, y = sp.symbols("x1 x2 y", positive=True)

    assert (
        higgs_bifundamental_character("U(3)", "adjoint", "U(1)", 1, 1, 1) == 18
    )
    assert (
        higgs_bifundamental_character("U(3)", "trivial", "U(1)", 1, 1, 1) == 2
    )
    assert (
        higgs_bifundamental_character(
            "U(3)", "antifundamental", "U(1)", 1, 1, 1
        )
        == 6
    )

    ch_map = higgs_bifundamental_character(
        "U(3)",
        {"dynkin": [1, 0], "q": 1},
        "U(2)",
        {"hw": [1], "charge": -1},
        u_fugacities=1,
        v_fugacities="v",
        slansky=True,
    )
    assert ch_map.unrefine() == 12
    assert {s.name for s in ch_map.fugacities} == {"v_1", "v_2"}

    ch_semi_only = higgs_bifundamental_character(
        "U(2)", "fundamental", "U(1)", 1, u_fugacities=[x1], v_fugacities=[y]
    )
    assert sp.expand(ch_semi_only.expr) == sp.expand(
        (x1 + 1 / x1) * (y + 1 / y)
    )

    for bad_un_hw, pat in (
        ("spinor", "Unsupported representation"),
        ({"dynkin": [1, 0]}, "requires both 'dynkin'"),
        ({"dynkin": [1], "q": 1}, "must have length 2"),
        ((-1, 0, -1), "non-negative"),
        (1, "Unsupported highest_weight"),
    ):
        with pytest.raises(ValueError, match=pat):
            higgs_bifundamental_character(
                "U(1)", 1, "U(3)", bad_un_hw, 1, [x1, x2, y]
            )


def test_bifundamental_semisimple_shorthands_and_exceptional_characters() -> (
    None
):
    """Verify 2/4-arg shorthands, 1-letter families, and semisimple guards."""
    ch_2arg = higgs_bifundamental_character("SU(2)", "SU(3)")
    assert ch_2arg.unrefine() == 12
    assert {s.name for s in ch_2arg.fugacities} == {"u_1", "v_1", "v_2"}

    ch_4arg = higgs_bifundamental_character("G2", "F4", 1, 1)
    assert ch_4arg == 2 * 7 * 26

    assert (
        higgs_bifundamental_character(
            "A", "fundamental", "U(1)", 1, ["x1", "x2"], 1
        ).unrefine()
        == 6
    )
    assert (
        higgs_bifundamental_character(
            "B", "fundamental", "U(1)", 1, ["x"], 1
        ).unrefine()
        == 6
    )
    assert (
        higgs_bifundamental_character(
            "B", {"hw": [2]}, "U(1)", 1, 1, 1
        )
        == 6
    )
    assert (
        higgs_bifundamental_character(
            "C", {"dynkin": [1, 0]}, "U(1)", 1, 1, 1
        )
        == 8
    )
    assert higgs_bifundamental_character("G", [1, 0], "U(1)", 1, 1, 1) == 14

    assert (
        higgs_bifundamental_character(
            "SU(3)", {"dynkin": [2, 0]}, "U(1)", 1, 1, 1
        )
        == 12
    )
    assert higgs_bifundamental_character("SU(2)", 2, "U(1)", 1, 1, 1) == 6
    assert (
        higgs_bifundamental_character(
            "E6", "fundamental", "G2", "adjoint", 1, 1, slansky=True
        )
        == 2 * 27 * 14
    )

    for bad_semi_hw, pat in (
        ({"q": 1}, "requires 'dynkin' or 'hw'"),
        (1, "got scalar integer"),
        ([1, 0, 0], "Expected 2 Dynkin labels"),
        ([1, -1], "non-negative"),
    ):
        with pytest.raises(ValueError, match=pat):
            higgs_bifundamental_character("SU(3)", bad_semi_hw, "U(1)", 1, 1, 1)


def test_laurent_expr_to_dict_rejects_non_laurent_expressions() -> None:
    """Verify ResPoly rejects fractional, symbolic, or rational functions."""
    z = sp.Symbol("z", positive=True)
    z_plain = sp.Symbol("z")
    x, y = sp.symbols("x y", positive=True)

    for bad_exp in (
        z ** sp.Rational(1, 2),
        sp.sqrt(z),
        z**0.5,
        z**2.0,
        z ** sp.Symbol("k"),
        z ** sp.Symbol("k", integer=True),
    ):
        with pytest.raises(ValueError, match="non-integer exponent"):
            ResPoly(bad_exp, [z])

    for bad_non_monom in (
        1 / (1 - z),
        1 / (1 - z_plain),
        sp.sin(z),
        sp.exp(z),
        2**z,
    ):
        with pytest.raises(ValueError, match="not a Laurent polynomial"):
            ResPoly(bad_non_monom, [z])

    with pytest.raises(ValueError, match="not a Laurent polynomial"):
        ResPoly(1 / (1 - (x + y)), [x + y])

    assert ResPoly(z * z_plain, [z]).data_dict == {(2,): 1}


def test_respoly_exact_large_integers_rationals_gaussian_and_cyclotomic() -> (
    None
):
    """Verify exact rational/integer accumulation, Gaussians, and Z7 sums."""
    z = sp.Symbol("z", positive=True)

    big_int = 10**25 + 1
    rp_big = ResPoly(big_int * z - (10**30 + 7) / z, [z])
    assert rp_big.data_dict == {(1,): big_int, (-1,): -(10**30 + 7)}
    assert rp_big.to_sympy() == big_int * z - (10**30 + 7) / z

    tiny_rat = sp.Rational(1, 10**10 + 1)
    rp_tiny = ResPoly(tiny_rat * z, [z])
    assert rp_tiny.data_dict == {(1,): tiny_rat}
    assert rp_tiny.to_sympy() == tiny_rat * z

    rp_rat_sum = ResPoly(
        sp.Rational(1, 3) * z + sp.Rational(1, 6) * z,
        [z],
    )
    assert rp_rat_sum.data_dict == {(1,): sp.Rational(1, 2)}
    assert rp_rat_sum.to_sympy() == sp.Rational(1, 2) * z

    assert ResPoly((1 + 2 * sp.I) * z, [z]).to_sympy() == (1 + 2 * sp.I) * z
    assert (
        ResPoly((big_int + 2 * sp.I) * z, [z]).to_sympy()
        == (big_int + 2 * sp.I) * z
    )
    assert ResPoly(tiny_rat * sp.I * z, [z]).to_sympy() == tiny_rat * sp.I * z
    gauss_rat = sp.Rational(1, 3) + sp.Rational(2, 7) * sp.I
    assert ResPoly(gauss_rat * z, [z]).to_sympy() == gauss_rat * z

    rp_raw_cplx = ResPoly(
        {(1,): complex(0.0, 2.0), (-1,): complex(0.25, -0.5)}, [z]
    )
    assert rp_raw_cplx.to_sympy() == (
        2 * sp.I * z + (sp.Rational(1, 4) - sp.Rational(1, 2) * sp.I) / z
    )

    z7_sum = sum(sp.exp(2 * sp.pi * sp.I * k / 7) * z for k in range(7))
    rp_z7 = ResPoly(z7_sum, [z])
    assert rp_z7.data_dict == {}
    assert rp_z7.to_sympy() == 0

    z3_prim = sum(sp.exp(2 * sp.pi * sp.I * k / 3) * z for k in (1, 2))
    assert ResPoly(z3_prim, [z]).to_sympy() == -z
    assert ResPoly(sp.sqrt(2) * z, [z]).to_sympy() == sp.sqrt(2) * z


def test_get_dynkin_cartan_domain_bounds_and_conflicting_ranks() -> None:
    """Verify Cartan rank domain validation and conflicting rank checks."""
    assert get_dynkin("A", 0) == []
    assert get_dynkin("B", 1) == [2]
    assert get_dynkin("C", 1) == [1]
    assert get_dynkin("D", 1) == [1]
    assert get_dynkin("D", 2) == [1, 1]
    assert get_dynkin("D", 3) == [1, 0, 0]
    assert get_dynkin("SO(2)", 1) == [1]
    assert get_dynkin("SO(3)", 1) == [2]
    assert get_dynkin("E", 6) == [1, 0, 0, 0, 0, 0]
    assert get_dynkin("E", 7) == [0, 0, 0, 0, 0, 0, 1]
    assert get_dynkin("E", 8) == [0, 0, 0, 0, 0, 0, 0, 1]
    assert get_dynkin("F", 4) == [0, 0, 0, 1]
    assert get_dynkin("G", 2) == [1, 0]

    for bad_spec, pat in (
        (("B", 0), "requires rank >= 1"),
        (("C", 0), "requires rank >= 1"),
        (("D", 0), "requires rank >= 1"),
        (("B0",), "requires rank >= 1"),
        (("C0",), "requires rank >= 1"),
        (("D0",), "requires rank >= 1"),
        (("E", 0), r"requires rank in \{6, 7, 8\}"),
        (("E", 5), r"requires rank in \{6, 7, 8\}"),
        (("E", 9), r"requires rank in \{6, 7, 8\}"),
        (("F", 0), "requires rank == 4"),
        (("F", 2), "requires rank == 4"),
        (("F", 5), "requires rank == 4"),
        (("G", 0), "requires rank == 2"),
        (("G", 1), "requires rank == 2"),
        (("G", 3), "requires rank == 2"),
        (("E6", 5), "Conflicting rank=5"),
        (("F4", 2), "Conflicting rank=2"),
        (("G2", 3), "Conflicting rank=3"),
        (("SU(3)", 5), "Conflicting rank=5"),
        (("SO(3)", 2), "Conflicting rank=2"),
        (("SO(2)", 2), "Conflicting rank=2"),
        (("U(3)", 5), "Conflicting rank=5"),
        (("U(1)", 2), "Conflicting rank=2"),
        (("SU(1)", 1), "Conflicting rank=1"),
    ):
        with pytest.raises(ValueError, match=pat):
            get_dynkin(*bad_spec)


def test_bifundamental_rejects_composite_and_invalid_cartan_endpoints() -> None:
    """Verify bifundamental rejects non-U(N) direct sums and invalid Cartans."""
    for bad_comp in (
        "SU(2) + SU(3)",
        "A1 + A1",
        "A1 + A2 + U1",
        "SU(2) + U(1) + U(1)",
        "U(1) + SU(2)",
        "U(1) + U(1)",
        "SO(5) + U(1)",
        "B2 + U1",
    ):
        with pytest.raises(
            ValueError, match="Unrecognized algebra specification"
        ):
            higgs_bifundamental_character(
                bad_comp, "fundamental", "U(1)", 1, 1, 1
            )
        with pytest.raises(
            ValueError, match="Unrecognized algebra specification"
        ):
            higgs_bifundamental_character(
                "U(1)", 1, bad_comp, "fundamental", 1, 1
            )

    for bad_alg, bad_hw in (
        ("B", []),
        ("B0", "fundamental"),
        ("E", [1, 0, 0, 0, 0]),
        ("E5", "fundamental"),
        ("F", [1, 0]),
        ("F2", "fundamental"),
        ("G", [1, 0, 0]),
        ("G3", "fundamental"),
    ):
        with pytest.raises(
            ValueError, match="Unrecognized algebra specification"
        ):
            higgs_bifundamental_character(bad_alg, bad_hw, "U(1)", 1, None, 1)

    assert (
        higgs_bifundamental_character("U(3)", "fundamental", "U(1)", 1, 1, 1)
        == 6
    )
    assert (
        higgs_bifundamental_character("SO(4)", "fundamental", "U(1)", 1, 1, 1)
        == 8
    )
    assert (
        higgs_bifundamental_character("A", "trivial", "U(1)", 1, None, 1) == 2
    )
    assert mq.get_dynkin("U(1) + U(1)") == []
    assert mq.get_dynkin("U(1) + U(1)", 0) == []
    with pytest.raises(ValueError, match="Conflicting rank"):
        mq.get_dynkin("U(1) + U(1)", 1)
    for bad_dynkin_comp in ("SO(5) + U(1)", "E6 + U1", "U(1) + SU(3)"):
        with pytest.raises(ValueError, match="Composite direct-sum"):
            mq.get_dynkin(bad_dynkin_comp)


def test_arxiv_2612_00127_trivial_higgs_branch_trifundamentals() -> None:
    """Verify point Higgs branch (HS == 1) on Tri222, Tri233, Tri223, OOC134."""
    import warnings

    q_tri222 = Quiver(
        [2, 2, 2, "[1]", "[1]"], [(0, 3, 1), (1, 4, 1)]
    ).add_hyperedge([0, 1, 2], charges=[1, 1, 1], matter="full")
    q_tri233 = Quiver([2, 3, 3, "[1]"], [(1, 3, 1)]).add_hyperedge(
        [0, 1, 2], charges=[1, 1, 1], matter="full"
    )
    q_tri223 = Quiver(
        [1, 2, 3, 2, 2], [(0, 1, 1), (1, 2, 1)]
    ).add_hyperedge([2, 3, 4], charges=[1, 1, 1], matter="full")

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        hs_222 = q_tri222.higgs_hs(order=2)
        hs_233 = q_tri233.higgs_hs(order=2)
        hs_233_dec2 = q_tri233.higgs_hs(order=2, decoupling_node=2)
        hs_223 = q_tri223.higgs_hs(order=2)
        hs_223_list = q_tri223.higgs_hs(order=2, decoupling_node=[0, 4])

    assert len(caught) == 0
    for hs_res in (hs_222, hs_233, hs_233_dec2, hs_223, hs_223_list):
        assert hs_res is not None
        assert hs_res.expr == 1

    for gf4 in ("SO(4)", "Spin(4)", "O+(4)", "O-(4)"):
        q_ooc = Quiver(["USp(2)", "SO(3)", gf4], []).add_hyperedge(
            [0, 1, 2], matter="half"
        )
        hs_ooc = q_ooc.higgs_hs(order=2)
        assert hs_ooc is not None and hs_ooc.expr == 1

    q_quad = Quiver(
        ["USp(2)", "USp(2)", "USp(2)", "SO(3)"], []
    ).add_hyperedge([0, 1, 2, 3], matter="half")
    hs_quad = q_quad.higgs_hs(order=2)
    assert hs_quad is not None and hs_quad.expr == 1


def test_higgs_rref_baryonic_fugacities_on_unframed_su_quivers() -> None:
    """Verify automatic RREF baryonic fugacities `b{u}` on unframed `SU` nodes.

    Cross-checks refined Higgs Hilbert series against standalone
    `mq.integrate_series` Molien--Weyl contour integrals (`arXiv:0807.3720`)
    and verifies negative controls where `U(1)` charges are covered by gauged
    `U(N)` or `[U(M)]` flavor nodes.
    """
    t = sp.Symbol("t")
    b0 = sp.Symbol("b0", positive=True)
    u1, v1, z1, z2, w1, w2 = sp.symbols("u1 v1 z1 z2 w1 w2", positive=True)

    # 1. Unframed (SU(2))=3=(SU(2)) (dim_hb = 6): single RREF baryonic b0
    q_su2_pair = Quiver("(SU(2))=3=(SU(2))")
    assert q_su2_pair.dim_hb == 6
    hs_22_ref = q_su2_pair.higgs_hs(order=2, refined=True)
    hs_22_unref = q_su2_pair.higgs_hs(order=2, refined=False)
    assert hs_22_ref is not None and hs_22_unref is not None
    assert b0 in hs_22_ref.fugacities
    assert hs_22_ref.node_fugacities == {0: (b0,)}
    assert 1 not in hs_22_ref.node_fugacities
    assert hs_22_ref.unrefine() == hs_22_unref == 1 + 21 * t + 216 * t**2

    chi_22 = 3 * (b0 + 1 / b0) * (u1 + 1 / u1) * (v1 + 1 / v1)
    mw_22 = (
        mq.pe(chi_22 * t ** sp.Rational(1, 2), order=2)
        .integrate("SU(2)", fugacities=[u1], vector_factor=True, vector_power=1)
        .integrate("SU(2)", fugacities=[v1], vector_factor=True, vector_power=1)
    )
    assert hs_22_ref == mw_22

    # 2. Unframed (SU(3))=4=(SU(3)) (dim_hb = 20): single RREF baryonic b0
    q_su3_pair = Quiver("(SU(3))=4=(SU(3))")
    assert q_su3_pair.dim_hb == 20
    hs_33_ref = q_su3_pair.higgs_hs(order=2, refined=True)
    hs_33_unref = q_su3_pair.higgs_hs(order=2, refined=False)
    assert hs_33_ref is not None and hs_33_unref is not None
    assert b0 in hs_33_ref.fugacities
    assert hs_33_ref.node_fugacities == {0: (b0,)}
    assert 1 not in hs_33_ref.node_fugacities
    assert (
        hs_33_ref.unrefine()
        == hs_33_unref
        == 1 + 16 * t + 40 * t ** sp.Rational(3, 2) + 240 * t**2
    )

    c3_z = mq.irrep_character("SU(3)", [1, 0], [z1, z2]).expr
    c3b_z = mq.irrep_character("SU(3)", [0, 1], [z1, z2]).expr
    c3_w = mq.irrep_character("SU(3)", [1, 0], [w1, w2]).expr
    c3b_w = mq.irrep_character("SU(3)", [0, 1], [w1, w2]).expr
    chi_33 = 4 * (c3_z * c3b_w / b0 + b0 * c3b_z * c3_w)
    mw_33 = (
        mq.pe(chi_33 * t ** sp.Rational(1, 2), order=2)
        .integrate(
            "SU(3)", fugacities=[z1, z2], vector_factor=True, vector_power=1
        )
        .integrate(
            "SU(3)", fugacities=[w1, w2], vector_factor=True, vector_power=1
        )
    )
    assert hs_33_ref == mw_33

    # 3. Single-node rank-2 self-loops (SU(3))@sym@asym and (SU(3))=3=(SU(2))
    q_sa = Quiver("(SU(3))@sym@asym")
    assert q_sa.dim_hb == 1
    hs_sa_ref = q_sa.higgs_hs(order=2, refined=True)
    hs_sa_unref = q_sa.higgs_hs(order=2, refined=False)
    assert hs_sa_ref is not None and hs_sa_unref is not None
    assert hs_sa_ref.node_fugacities == {0: (b0,)}
    assert (
        hs_sa_ref.unrefine()
        == hs_sa_unref
        == 1 + 2 * t + 4 * t ** sp.Rational(3, 2) + 3 * t**2
    )
    c6_z = mq.irrep_character("SU(3)", [2, 0], [z1, z2]).expr
    c6b_z = mq.irrep_character("SU(3)", [0, 2], [z1, z2]).expr
    chi_sa = (c6_z + c3b_z) / (b0**2) + (b0**2) * (c6b_z + c3_z)
    mw_sa = mq.pe(chi_sa * t ** sp.Rational(1, 2), order=2).integrate(
        "SU(3)", fugacities=[z1, z2], vector_factor=True, vector_power=1
    )
    assert hs_sa_ref == mw_sa

    q_32 = Quiver("(SU(3))=3=(SU(2))")
    assert q_32.dim_hb == 7
    hs_32_ref = q_32.higgs_hs(order=2, refined=True)
    hs_32_unref = q_32.higgs_hs(order=2, refined=False)
    assert hs_32_ref is not None and hs_32_unref is not None
    assert hs_32_ref.node_fugacities == {0: (b0,)}
    assert 1 not in hs_32_ref.node_fugacities
    assert hs_32_ref.unrefine() == hs_32_unref == 1 + 9 * t + 72 * t**2
    chi_32 = 3 * (c3_z / b0 + b0 * c3b_z) * (u1 + 1 / u1)
    mw_32 = (
        mq.pe(chi_32 * t ** sp.Rational(1, 2), order=2)
        .integrate(
            "SU(3)", fugacities=[z1, z2], vector_factor=True, vector_power=1
        )
        .integrate("SU(2)", fugacities=[u1], vector_factor=True, vector_power=1)
    )
    assert hs_32_ref == mw_32

    # 4. Multi-leg hyperedges: matter="full" receives b0, matter="half" does not
    q_he_full = Quiver(["SU(2)", "SU(2)", "[SO(4)]"], []).add_hyperedge(
        [0, 1, 2], charges=[1, 1, 1], matter="full"
    )
    hs_he_ref = q_he_full.higgs_hs(order=1, refined=True)
    hs_he_unref = q_he_full.higgs_hs(order=1, refined=False)
    assert hs_he_ref is not None and hs_he_unref is not None
    assert b0 in hs_he_ref.fugacities
    assert b0 in hs_he_ref.expr.free_symbols
    assert hs_he_ref.node_fugacities[0] == (b0,)
    assert 1 not in hs_he_ref.node_fugacities
    assert sp.expand(hs_he_unref.expr - (1 + 36 * t)) == 0
    assert hs_he_ref.unrefine() == hs_he_unref
    y_he1, y_he2 = hs_he_ref.node_fugacities[2]
    chi_so4_he = mq.irrep_character("SO(4)", [1, 1], [y_he1, y_he2]).expr
    chi_he_full = (b0 + 1 / b0) * (u1 + 1 / u1) * (v1 + 1 / v1) * chi_so4_he
    mw_he_full = (
        mq.pe(chi_he_full * t ** sp.Rational(1, 2), order=1)
        .integrate("SU(2)", fugacities=[u1], vector_factor=True, vector_power=1)
        .integrate("SU(2)", fugacities=[v1], vector_factor=True, vector_power=1)
    )
    assert hs_he_ref == mw_he_full

    q_he_half = Quiver(["SO(4)", "SO(3)", "SU(2)"], []).add_hyperedge(
        [0, 1, 2], matter="half"
    )
    hs_half_ref = q_he_half.higgs_hs(order=1, refined=True)
    assert hs_half_ref is not None
    assert hs_half_ref.fugacities == ()
    assert hs_half_ref.expr == 1

    # 5. Negative controls: [U(4)]-(SU(2)) and (SU(3))-(U(2))-[U(4)]
    for neg_spec, exp_neg_unref in (
        ("[U(4)]-(SU(2))", 1 + 28 * t),
        ("(SU(3))-(U(2))-[U(4)]", 1 + 16 * t),
    ):
        q_neg = Quiver(neg_spec)
        hs_neg = q_neg.higgs_hs(order=1, refined=True)
        assert hs_neg is not None
        assert len(hs_neg.fugacities) == 4
        assert all(not s.name.startswith("b") for s in hs_neg.fugacities)
        assert sp.expand(hs_neg.unrefine().expr - exp_neg_unref) == 0
        for u_idx in q_neg.graph.nodes():
            if not q_neg.graph.nodes[u_idx]["data"].is_flavor:
                assert u_idx not in hs_neg.node_fugacities


def test_wreathed_higgs_baryonic_orbit_rref_and_unrefinement() -> None:
    """Verify wreathed `Z_2` Higgs RREF baryonic orbit projection (`b{rep}`).

    Cross-checks cancelled orbit-sum baryonic symmetry on `(SU(2))=4=(SU(2))`,
    surviving `Z_2`-invariant orbit baryonic symmetry `b0` on unframed
    `(SU(2))=2=(SU(2))=2=(SU(2))` and relabeled `(SU(3))=3=(SU(3))=3=(SU(3))`
    isomorphs, and `[U(2)]`-covered `[U(2)]-(SU(2))=2=(SU(2))-[U(2)]` against
    independent Polya / wreathed Molien--Weyl contour integrals
    (`arXiv:2007.04667`).
    """
    t = sp.Symbol("t")
    b0 = sp.Symbol("b0", positive=True)
    u1, v1, z1, z2, w1, w2 = sp.symbols("u1 v1 z1 z2 w1 w2", positive=True)
    adj_su2_u = mq.adjoint_character("SU(2)", [u1]).expr
    vec_2cyc_u = (1 - t**2 * u1**2) * (1 - t**2) * (1 - t**2 / u1**2)

    # 1. (SU(2))=4=(SU(2)) under Z_2: Q[0] + Q[1] == 0 so b0 is projected out
    q_w4 = Quiver("(SU(2))=4=(SU(2))")
    hs_w4_ref = q_w4.wreathed_hs("Z2", branch="higgs", order=2, refined=True)
    hs_w4_unref = q_w4.wreathed_hs("Z2", branch="higgs", order=2, refined=False)
    assert hs_w4_ref is not None and hs_w4_unref is not None
    assert hs_w4_ref.fugacities == ()
    i_w4_e = (
        mq.pe(
            8 * (u1 + 1 / u1) * (v1 + 1 / v1) * t ** sp.Rational(1, 2),
            order=2,
        )
        .integrate("SU(2)", fugacities=[u1], vector_factor=True, vector_power=1)
        .integrate("SU(2)", fugacities=[v1], vector_factor=True, vector_power=1)
    )
    ser_w4_g = sp.series(
        ((1 + t * u1**2) * (1 + t) ** 2 * (1 + t / u1**2)) ** (-4) * vec_2cyc_u,
        t,
        0,
        3,
    ).removeO()
    i_w4_g = mq.SeriesResult(sp.expand(ser_w4_g), t, order=2).integrate(
        "SU(2)", fugacities=[u1], vector_factor=False
    )
    mw_w4 = (i_w4_e + i_w4_g) * sp.Rational(1, 2)
    exp_w4 = 1 + 16 * t + 350 * t**2
    assert hs_w4_ref == hs_w4_unref == mw_w4 == exp_w4

    # 2. Unframed symmetric chain (SU(2))=2=(SU(2))=2=(SU(2)) under Z_2
    q_w3 = Quiver(["SU(2)", "SU(2)", "SU(2)"], [(0, 1, 2), (1, 2, 2)])
    hs_w3_ref = q_w3.wreathed_hs("Z2", branch="higgs", order=2, refined=True)
    hs_w3_unref = q_w3.wreathed_hs("Z2", branch="higgs", order=2, refined=False)
    assert hs_w3_ref is not None and hs_w3_unref is not None
    assert hs_w3_ref.fugacities == (b0,)
    assert hs_w3_ref.node_fugacities == {0: (b0,)}
    arm_w3_e = mq.pe(
        2 * (b0 + 1 / b0) * (u1 + 1 / u1) * (v1 + 1 / v1)
        * t ** sp.Rational(1, 2),
        order=2,
    ).integrate("SU(2)", fugacities=[u1], vector_factor=True, vector_power=1)
    i_w3_e = (
        (arm_w3_e * arm_w3_e)
        .truncate(2)
        .integrate("SU(2)", fugacities=[v1], vector_factor=True, vector_power=1)
    )
    chi_w3_g = 2 * (b0**2 + 1 / b0**2) * (u1 + 1 / u1) * (v1**2 + 1 / v1**2)
    i_w3_g = (
        mq.pe(chi_w3_g * t + adj_su2_u * (t - t**2), order=2)
        .integrate("SU(2)", fugacities=[u1], vector_factor=True, vector_power=1)
        .integrate("SU(2)", fugacities=[v1], vector_factor=True, vector_power=1)
    )
    mw_w3 = (i_w3_e + i_w3_g) * sp.Rational(1, 2)
    assert hs_w3_ref == mw_w3
    assert hs_w3_ref.unrefine() == hs_w3_unref == 1 + 10 * t + 120 * t**2

    # 3. Framed [U(2)]-(SU(2))=2=(SU(2))-[U(2)] under Z_2: covered by [U(2)]
    q_wfr = Quiver("[U(2)]-(SU(2))=2=(SU(2))-[U(2)]")
    hs_wfr_ref = q_wfr.wreathed_hs("Z2", branch="higgs", order=2, refined=True)
    hs_wfr_unref = q_wfr.wreathed_hs(
        "Z2", branch="higgs", order=2, refined=False
    )
    assert hs_wfr_ref is not None and hs_wfr_unref is not None
    assert all(not s.name.startswith("b") for s in hs_wfr_ref.fugacities)
    yf_1, yf_2 = hs_wfr_ref.node_fugacities[0]
    chi_f = (yf_1 + 1 / yf_1) * (yf_2 + 1 / yf_2)
    chi_wfr_e = (
        (u1 + 1 / u1) * chi_f
        + (v1 + 1 / v1) * chi_f
        + 4 * (u1 + 1 / u1) * (v1 + 1 / v1)
    )
    i_wfr_ep = (
        mq.pe(chi_wfr_e * t ** sp.Rational(1, 2), order=2)
        .integrate("SU(2)", fugacities=[u1], vector_factor=True, vector_power=1)
        .integrate("SU(2)", fugacities=[v1], vector_factor=True, vector_power=1)
    )
    i_wfr_em = mq.SeriesResult(
        sum(
            ((-1) ** int(2 * deg)) * coeff * (t**deg)
            for deg, coeff in i_wfr_ep.items()
        ),
        t,
        order=2,
    )
    pe_wfr_arm_g = mq.pe(
        chi_f.subs({yf_1: yf_1**2, yf_2: yf_2**2}) * (u1 + 1 / u1) * t,
        order=2,
    )
    ser_wfr_mid_g = sp.series(
        ((1 + t * u1**2) * (1 + t) ** 2 * (1 + t / u1**2)) ** (-2) * vec_2cyc_u,
        t,
        0,
        3,
    ).removeO()
    i_wfr_g = (
        (pe_wfr_arm_g * mq.SeriesResult(sp.expand(ser_wfr_mid_g), t, order=2))
        .truncate(2)
        .integrate("SU(2)", fugacities=[u1], vector_factor=False)
    )
    mw_wfr = (i_wfr_ep + i_wfr_em + 2 * i_wfr_g) * sp.Rational(1, 4)
    assert hs_wfr_ref == mw_wfr
    assert hs_wfr_ref.unrefine() == hs_wfr_unref == 1 + 10 * t + 176 * t**2

    # 4. Graph-relabeling invariance: b0 on 2-cycle (0, 2) vs fixed center (0,)
    q_chain = Quiver(["SU(3)", "SU(3)", "SU(3)"], [(0, 1, 3), (1, 2, 3)])
    q_center = Quiver(["SU(3)", "SU(3)", "SU(3)"], [(0, 1, 3), (0, 2, 3)])
    hs_chain = q_chain.wreathed_hs("Z2", branch="higgs", order=2, refined=True)
    hs_center = q_center.wreathed_hs(
        "Z2", branch="higgs", order=2, refined=True
    )
    assert hs_chain is not None and hs_center is not None
    assert hs_chain.node_fugacities == {0: (b0,)}
    assert hs_center.node_fugacities == {0: (b0,)}
    c3_z = mq.irrep_character("SU(3)", [1, 0], [z1, z2]).expr
    c3b_z = mq.irrep_character("SU(3)", [0, 1], [z1, z2]).expr
    c3_w = mq.irrep_character("SU(3)", [1, 0], [w1, w2]).expr
    c3b_w = mq.irrep_character("SU(3)", [0, 1], [w1, w2]).expr
    arm_su3_e = mq.pe(
        3 * (c3_z * c3b_w / b0 + b0 * c3b_z * c3_w) * t ** sp.Rational(1, 2),
        order=2,
    ).integrate(
        "SU(3)", fugacities=[z1, z2], vector_factor=True, vector_power=1
    )
    i_su3_e = (
        (arm_su3_e * arm_su3_e)
        .truncate(2)
        .integrate(
            "SU(3)", fugacities=[w1, w2], vector_factor=True, vector_power=1
        )
    )
    adj_su3_z = mq.adjoint_character("SU(3)", [z1, z2]).expr
    chi_su3_g = 3 * (
        c3_z * c3b_w.subs({w1: w1**2, w2: w2**2}) / (b0**2)
        + (b0**2) * c3b_z * c3_w.subs({w1: w1**2, w2: w2**2})
    )
    i_su3_g = (
        mq.pe(chi_su3_g * t + adj_su3_z * (t - t**2), order=2)
        .integrate(
            "SU(3)", fugacities=[z1, z2], vector_factor=True, vector_power=1
        )
        .integrate(
            "SU(3)", fugacities=[w1, w2], vector_factor=True, vector_power=1
        )
    )
    mw_su3_w = (i_su3_e + i_su3_g) * sp.Rational(1, 2)
    assert hs_chain == hs_center == mw_su3_w
    assert (
        hs_chain.unrefine()
        == 1 + 9 * t + 20 * t ** sp.Rational(3, 2) + 162 * t**2
    )


def test_higgs_free_hypers_quotient_convolution_benchmarks() -> None:
    """Verify `free_hypers_quotient` on 0-node and interacting Higgs branches.

    Benchmarks anchored to `H^9 / Z_3` (`arXiv:2203.16550` Sec. `4.1.3`) and
    `C^8 / Z_2 == (O+(1))-[USp(8)]` (`arXiv:2105.08064` Sec. `5.3`).
    """
    t = sp.Symbol("t", positive=True)

    # 1. H^9 / Z_3 (arXiv:2203.16550 Sec. 4.1.3)
    q_h9_z3 = Quiver([], free_hypers=9, free_hypers_quotient=3)
    expected_h9_z3 = (
        1
        + 81 * t
        + 330 * t ** sp.Rational(3, 2)
        + 2025 * t**2
        + 8910 * t ** sp.Rational(5, 2)
        + 33231 * t**3
    )
    assert q_h9_z3.higgs_hs(order=3) == expected_h9_z3
    assert q_h9_z3.higgs_hs(order=3, as_list=True) == [
        1,
        0,
        81,
        330,
        2025,
        8910,
        33231,
    ]

    # 2. C^8 / Z_2 == (O+(1))-[USp(8)] (arXiv:2105.08064 Sec. 5.3)
    q_h4_z2 = Quiver([], free_hypers=4, free_hypers_quotient=2)
    hs_o1_usp8 = Quiver("(O+(1))-[USp(8)]").higgs_hs(order=3)
    expected_h4_z2 = 1 + 36 * t + 330 * t**2 + 1716 * t**3
    assert q_h4_z2.higgs_hs(order=3) == hs_o1_usp8 == expected_h4_z2

    # 3. Interacting [U(2)]-(U(1)) with free_hypers=4, free_hypers_quotient=2
    q_sqed2 = Quiver("[U(2)]-(U(1))")
    q_sqed2_quot = Quiver(
        "[U(2)]-(U(1))", free_hypers=4, free_hypers_quotient=2
    )
    hs_base = q_sqed2.higgs_hs(order=3)
    assert hs_base is not None and hs_o1_usp8 is not None
    expected_conv = 1 + 39 * t + 443 * t**2 + 2893 * t**3
    assert (hs_base * hs_o1_usp8).truncate(3) == expected_conv
    assert q_sqed2_quot.higgs_hs(order=3) == expected_conv
    assert q_sqed2_quot.higgs_hs(order=3, as_list=True) == [
        1,
        0,
        39,
        0,
        443,
        0,
        2893,
    ]
    hs_ref_quot = q_sqed2_quot.higgs_hs(order=3, refined=True)
    assert hs_ref_quot is not None
    assert hs_ref_quot.unrefine() == expected_conv
    assert q_sqed2_quot.wreathed_hs("1", branch="higgs", order=3) == (
        expected_conv
    )
    assert q_sqed2_quot.wreathed_hs(
        "1", branch="higgs", order=3, as_list=True
    ) == [1, 0, 39, 0, 443, 0, 2893]
