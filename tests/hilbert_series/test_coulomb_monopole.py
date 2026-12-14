"""Tests for the Cremonesi--Hanany--Zaffaroni Coulomb branch monopole formula.

Covers unitary, `SU(N)`, native abelian `SO(2)`, `SO`/`Spin`/`O`/`Pin`,
`USp(2r)` tensor self-loops and Dirac `Z_2` magnetic lattice cosets,
exceptional gauge groups (`G_2`, `F_4`, `E_6`, `E_7`, `E_8`, including adjoint
`E_6`/`E_7` minuscule coweight lattices), non-simply-laced quivers and
automatic long-node `U(1)` decoupling, parallel and opposite-sign edges,
rank-2 and determinant self-loops, multi-node hyperedges, fixed-charge
ungauging, linear lattice constraints, discrete outer-automorphism gauging,
`add_matter`, JSON quiver/series round-trip persistence, and diagnostic warning
controls.
"""

from __future__ import annotations

import inspect
import itertools
import json
import warnings

import matplotlib.pyplot as plt
import pytest
import sympy as sp
from matplotlib.figure import Figure

import mqtools as mq
from mqtools.hilbert_series.branches.coulomb import utils as cb_utils
from mqtools.hilbert_series.branches.coulomb.core import (
    _postprocess_coulomb_result,
)
from mqtools.hilbert_series.branches.coulomb.evaluation import (
    _warn_quiver_quality,
)
from mqtools.hilbert_series.branches.coulomb.utils import (
    _exceptional_casimir_degrees,
    _generate_weyl_chamber_fluxes,
    _resolve_half_integer_coset,
    _resolve_per_node_max_flux,
    _select_auto_decoupling_node,
    delta_contribution,
    local_monopole_dim_2x,
)


def test_disconnected_per_component_u1_decoupling() -> None:
    """Verify disconnected quivers decouple overall `U(1)` per component."""
    t = sp.Symbol("t", positive=True)
    q_two_a2 = mq.Quiver(
        [1, 1, 1, 1, 1, 1],
        [
            (0, 1, 1),
            (1, 2, 1),
            (2, 0, 1),
            (3, 4, 1),
            (4, 5, 1),
            (5, 3, 1),
        ],
    )
    assert q_two_a2.coulomb_hs(order=1).expr == 1 + 16 * t
    hs_ref = q_two_a2.coulomb_hs(order=1, refined=True)
    assert hs_ref.unrefine().expr == 1 + 16 * t

    hs_fugs = q_two_a2.coulomb_hs(
        order=1, fugacities={1: "x1", 2: "x2", 4: "y1", 5: "y2"}
    )
    assert hs_fugs.unrefine().expr == 1 + 16 * t
    free_names = {s.name for s in hs_fugs.expr.free_symbols}
    assert {"x1", "x2", "y1", "y2"}.issubset(free_names)

    hs_wreath = q_two_a2.wreathed_hs(
        generators=[[(0, 3), (1, 4), (2, 5)]], order=1
    )
    assert hs_wreath.expr == 1 + 8 * t
    hs_wreath_ref = q_two_a2.wreathed_hs(
        generators=[[(0, 3), (1, 4), (2, 5)]], order=1, refined=True
    )
    assert hs_wreath_ref.unrefine().expr == 1 + 8 * t

    q_mixed = mq.Quiver(
        [1, 1, 1, 1, "[2]"],
        [(0, 1, 1), (1, 2, 1), (2, 0, 1), (3, 4, 1)],
    )
    assert q_mixed.coulomb_hs(order=1).expr == 1 + 11 * t
    assert (
        q_mixed.coulomb_hs(order=1, refined=True).unrefine().expr == 1 + 11 * t
    )

    q_constr_mix = mq.Quiver(
        [1, 1, 1, 1, "[2]", 1, "[2]"],
        [(0, 1, 1), (1, 2, 1), (2, 0, 1), (3, 4, 1), (5, 6, 1)],
    )
    hs_cm = q_constr_mix.coulomb_hs(
        order=1,
        lattice_constraints=[{"nodes": [3, 5], "coefficients": [1, 1]}],
    )
    hs_sub = mq.Quiver([1, "[2]", 1, "[2]"], [(0, 1, 1), (2, 3, 1)]).coulomb_hs(
        order=1,
        lattice_constraints=[{"nodes": [0, 2], "coefficients": [1, 1]}],
    )
    hs_a2 = mq.affine_dynkin_quiver("A2").coulomb_hs(order=1)
    assert hs_sub.expr == 1 + t
    assert hs_a2.expr == 1 + 8 * t
    assert hs_cm.expr == 1 + 9 * t


def test_unframed_charge_conjugation_discrete_gauging() -> None:
    """Verify unframed `Z_2` charge conjugation matches framed gauging."""
    t = sp.Symbol("t", positive=True)
    q_a2 = mq.affine_dynkin_quiver("A2")
    hs_unframed = q_a2.coulomb_hs(
        order=3,
        discrete_gauging={
            "group": "Z2",
            "action": "charge_conjugation",
            "nodes": [0, 1, 2],
        },
    )
    hs_framed = q_a2.frame(0).coulomb_hs(
        order=3,
        discrete_gauging={
            "group": "Z2",
            "action": "charge_conjugation",
            "nodes": [1, 2],
        },
    )
    expected_a2 = 1 + 3 * t + 15 * t**2 + 30 * t**3
    assert hs_unframed.expr == expected_a2
    assert hs_framed.expr == expected_a2

    q_tri = mq.Quiver(
        ["U(1)", "U(2)", "U(1)"], [(0, 1, 2), (1, 2, 2), (0, 2, 1)]
    )
    hs_tri_unfr = q_tri.coulomb_hs(
        order=3,
        discrete_gauging={
            "group": "Z2",
            "action": "charge_conjugation",
            "nodes": [0, 1, 2],
        },
    )
    hs_tri_fram = q_tri.frame(0).coulomb_hs(
        order=3,
        discrete_gauging={
            "group": "Z2",
            "action": "charge_conjugation",
            "nodes": [1, 2],
        },
    )
    assert hs_tri_unfr.expr == hs_tri_fram.expr

    q_u2 = mq.Quiver(["U(2)", "U(2)"], [(0, 1, 4)])
    hs_u2_cc = q_u2.coulomb_hs(
        order=3,
        discrete_gauging={
            "group": "Z2",
            "action": "charge_conjugation",
            "nodes": [0, 1],
        },
    )
    assert hs_u2_cc.expr == 1 + 4 * t**2 + 4 * t**3


def test_half_integer_odd_flavor_and_quarter_integer_guard() -> None:
    """Verify odd `[SO(2k+1)]` flavors pin integer coset and reject forced."""
    t = sp.Symbol("t", positive=True)
    q_so7 = mq.Quiver("USp(2)-[SO(7)]")
    assert q_so7.coulomb_hs(order=2).expr == 1 + t ** sp.Rational(3, 2) + t**2
    assert (
        q_so7.coulomb_hs(order=2).expr
        == q_so7.coulomb_hs(order=2, half_integer=False).expr
    )

    q_so5 = mq.Quiver("USp(2)-[SO(5)]")
    assert (
        q_so5.coulomb_hs(order=1, warn=False).expr
        == q_so5.coulomb_hs(order=1, half_integer=False, warn=False).expr
    )

    with pytest.raises(ValueError, match="Half-integer magnetic flux coset"):
        q_so7.coulomb_hs(order=2, half_integer=True)

    with pytest.raises(ValueError, match="Half-integer magnetic flux coset"):
        mq.Quiver("1-[3]").coulomb_hs(order=2, half_integer=True)

    with pytest.raises(ValueError, match="Half-integer magnetic flux coset"):
        mq.Quiver("1-[3]").coulomb_hs(order=2, half_integer=[0])


def test_classical_tensor_self_loop_non_unit_charge() -> None:
    """Verify classical `@asym`/`@sym`/`@adj` self-loops scale by `|q|`."""
    q_asym = mq.Quiver("U(2)-[U(4)]")
    q_asym.add_matter(0, rep="antisymmetric", count=1, charge=2)
    assert mq.delta_contribution(q_asym, {0: (1, -1)}) == 2
    assert mq.local_monopole_dim_2x(q_asym, 0, (1, -1)) == 4
    assert mq.delta_contribution(q_asym, {0: (1, 0)}) == 2
    assert mq.local_monopole_dim_2x(q_asym, 0, (1, 0)) == 4

    hs_asym = q_asym.coulomb_hs(order=2, max_flux=2, warn=False)
    t = sp.Symbol("t", positive=True)
    manual = sp.Integer(0)
    for m0 in range(-2, 3):
        for m1 in range(-2, m0 + 1):
            d_val = mq.delta_contribution(q_asym, {0: (m0, m1)})
            p_dict = mq.prefactor_series_2x((m0, m1), 4, "U")
            for e2, c_val in p_dict.items():
                deg = d_val + sp.Rational(e2, 2)
                if deg <= 2:
                    manual += c_val * (t**deg)
    assert sp.expand(hs_asym.expr - manual) == 0

    q_sym = mq.Quiver("U(2)-[U(6)]")
    q_sym.add_matter(0, rep="symmetric", count=1, charge=2)
    assert sp.Rational(
        mq.local_monopole_dim_2x(q_sym, 0, (1, -1)), 2
    ) == mq.delta_contribution(q_sym, {0: (1, -1)})

    q_adj = mq.Quiver("U(2)-[U(6)]")
    q_adj.add_matter(0, rep="adjoint", count=1, charge=3)
    assert sp.Rational(
        mq.local_monopole_dim_2x(q_adj, 0, (1, 0)), 2
    ) == mq.delta_contribution(q_adj, {0: (1, 0)})


def test_auto_max_flux_hyperedge_arity_scaling() -> None:
    """Verify `max_flux=None` scales by hyperedge arity on framed quivers."""
    t = sp.Symbol("t", positive=True)
    q_quad = mq.Quiver(
        ["U(1)", "U(1)", "U(1)", "U(1)", "[U(1)]", "[U(1)]", "[U(1)]"],
        [(1, 2, 1), (2, 3, 1), (3, 1, 1), (1, 4, 1), (2, 5, 1), (3, 6, 1)],
        hyperedges=[[0, 1, 2, 3], [0, 1, 2, 3]],
    )
    assert q_quad.classify_quiver() == "Good"
    hs_auto = q_quad.coulomb_hs(order=2)
    hs_exact = q_quad.coulomb_hs(order=2, max_flux=6)
    assert hs_auto.expr == 1 + 6 * t + 8 * t ** sp.Rational(3, 2) + 26 * t**2
    assert hs_auto.expr == hs_exact.expr

    q_ugly = mq.Quiver(
        ["U(1)", "U(1)", "U(1)", "[U(1)]", "[U(1)]"],
        [(1, 3, 1), (2, 4, 1)],
        hyperedges=[[0, 1, 2], [0, 1, 2]],
    )
    hs_ugly_auto = q_ugly.coulomb_hs(order=2, warn=False)
    hs_ugly_exact = q_ugly.coulomb_hs(order=2, max_flux=6, warn=False)
    expected_ugly = (
        1 + 4 * sp.sqrt(t) + 13 * t + 32 * t ** sp.Rational(3, 2) + 70 * t**2
    )
    assert hs_ugly_auto.expr == expected_ugly
    assert hs_ugly_auto.expr == hs_ugly_exact.expr


def test_double_charge_series_result_order() -> None:
    """Verify `double_charge=True` sets `SeriesResult.order == 2 * order`."""
    q = mq.Quiver("1-[2]")
    cb = q.coulomb_hs(order=2, double_charge=True)
    hb = q.higgs_hs(order=2, double_charge=True)

    assert cb.order == 4
    assert hb.order == 4
    assert cb.pl() == hb.pl()
    assert cb.to_list() == [1, 0, 3, 0, 5]
    assert hb.to_list() == [1, 0, 3, 0, 5]

    unref_list = q.coulomb_hs(order=2, double_charge=True, as_list=True)
    ref_list = q.coulomb_hs(
        order=2, double_charge=True, refined=True, as_list=True
    )
    assert unref_list == [1, 0, 3, 0, 5]
    assert len(ref_list) == 5


def test_quiver_hs_kwargs_precedence_and_signatures() -> None:
    """Verify explicit caller arguments override `quiver.hs_kwargs`."""
    t = sp.Symbol("t", positive=True)
    q = mq.Quiver(
        "1-[3]",
        hs_kwargs={"branch": "higgs", "double_charge": True, "order": 2},
    )

    sr_def = mq.hilbert_series(q)
    t_hb = sr_def.grading_var
    assert sr_def.branch == "higgs"
    assert sr_def.double_charge is True
    assert sr_def.order == 4
    assert sr_def.expr == 1 + 8 * t_hb**2 + 27 * t_hb**4
    assert q.hilbert_series().expr == sr_def.expr

    sr_cb = mq.hilbert_series(q, branch="coulomb", double_charge=False, order=2)
    assert sr_cb.branch == "coulomb"
    assert sr_cb.double_charge is False
    assert sr_cb.order == 2
    assert sr_cb.expr == 1 + t + 2 * t ** sp.Rational(3, 2) + t**2

    sr_q_cb = q.hilbert_series(branch="coulomb", double_charge=False)
    assert sr_q_cb.branch == "coulomb"
    assert sr_q_cb.double_charge is False
    assert sr_q_cb.order == 2
    assert sr_q_cb.expr == sr_cb.expr

    sig_hs = inspect.signature(mq.hilbert_series)
    assert sig_hs.parameters["branch"].default == "coulomb"
    assert sig_hs.parameters["order"].default == 10
    assert sig_hs.parameters["double_charge"].default is False


def test_c2_affine_long_vs_short_node_decoupling() -> None:
    """Verify `C_2^(1)` ungauging at long `U(1)` vs short `U(2)` nodes."""
    t = sp.Symbol("t", positive=True)
    q_c2 = mq.affine_dynkin_quiver("C2", k=1)
    assert (
        q_c2.coulomb_hs(order=3, decoupling_node=0).expr
        == 1 + 10 * t + 35 * t**2 + 84 * t**3
    )
    assert (
        q_c2.coulomb_hs(order=3, decoupling_node=1).expr
        == 1 + 6 * t + 19 * t**2 + 44 * t**3
    )


def test_fixed_charge_ungauge_mode_dp_and_dfs_parity() -> None:
    """Verify `ungauge_mode='fixed-charge'` evaluates the `0 in m_u` slice."""
    t = sp.Symbol("t", positive=True)
    q_fr = mq.Quiver("1-[2]")
    assert (
        q_fr.coulomb_hs(order=2, ungauge_mode="fixed-charge").expr
        == 1 + 3 * t + 5 * t**2
    )
    assert (
        q_fr.coulomb_hs(order=2, ungauge_mode="fixed_charge").expr
        == 1 + 3 * t + 5 * t**2
    )

    q_fc = mq.Quiver(["U(2)", "U(2)"], [(0, 1, 3)])
    hs_std = q_fc.coulomb_hs(
        order=3, decoupling_node=0, ungauge_mode="standard", warn=False
    )
    hs_fc_dp = q_fc.coulomb_hs(
        order=3,
        decoupling_node=0,
        ungauge_mode="fixed-charge",
        force_dfs=False,
        warn=False,
    )
    hs_fc_dfs = q_fc.coulomb_hs(
        order=3,
        decoupling_node=0,
        ungauge_mode="fixed_charge",
        force_dfs=True,
        warn=False,
    )
    assert hs_std.expr == 1 + 2 * t + 11 * t**2 + 25 * t**3
    assert hs_fc_dp.expr == 1 + 3 * t + 17 * t**2 + 43 * t**3
    assert hs_fc_dfs.expr == hs_fc_dp.expr


def test_flavor_reflection_discrete_gauging() -> None:
    """Verify `Z_2` flavor reflection acting on magnetic lattice cosets."""
    t = sp.Symbol("t", positive=True)

    q_so2 = mq.Quiver("SO(2)-[USp(4)]")
    assert q_so2.coulomb_hs(order=3).expr == 1 + 3 * t + 5 * t**2 + 7 * t**3
    hs_so2_ref = q_so2.coulomb_hs(
        order=3,
        discrete_gauging={"action": "flavor_reflection", "flavor_node": 1},
    )
    assert hs_so2_ref.expr == 1 + t + 3 * t**2 + 3 * t**3

    q_tso6 = mq.Quiver("SO(2) - USp(2) - SO(4) - USp(4) - [SO(6)]")
    hs_tso6_no_dg = q_tso6.coulomb_hs(order=3, half_integer=True)
    hs_tso6_dg_dp = q_tso6.coulomb_hs(
        order=3,
        half_integer=True,
        force_dfs=False,
        discrete_gauging={
            "action": "mirror magnetic gauging",
            "flavour_node": 4,
            "half_hyper_count": 2,
        },
    )
    hs_tso6_dg_dfs = q_tso6.coulomb_hs(
        order=3,
        half_integer=None,
        force_dfs=True,
        discrete_gauging={
            "action": "mirror magnetic gauging",
            "flavour_node": 4,
            "half_hyper_count": 2,
        },
    )
    assert hs_tso6_no_dg.to_list() == [1, 0, 15, 4, 119, 56, 664]
    assert hs_tso6_dg_dp.to_list() == [1, 15, 119, 664]
    assert hs_tso6_dg_dfs.expr == hs_tso6_dg_dp.expr

    q_d4_hat = mq.Quiver("[SO(1)] - USp(2) - [SO(5)]")
    hs_z4 = q_d4_hat.coulomb_hs(order=4)
    hs_d4 = q_d4_hat.coulomb_hs(
        order=4,
        discrete_gauging={
            "action": "flavor_reflection",
            "flavor_node": 0,
            "half_hyper_count": 1,
        },
    )
    assert hs_z4.expr == 1 + t + 3 * t**2 + 3 * t**3 + 5 * t**4
    assert hs_d4.expr == 1 + 2 * t**2 + t**3 + 3 * t**4

    q_disc = mq.Quiver(
        ["SO(2)", "[USp(4)]", "U(1)", "U(1)", "U(1)"],
        [(0, 1, 1), (2, 3, 1), (3, 4, 1), (4, 2, 1)],
    )
    hs_disc = q_disc.coulomb_hs(
        order=1,
        discrete_gauging={"action": "charge_conjugation", "nodes": [2, 3, 4]},
    )
    assert hs_disc.expr == 1 + 6 * t


def test_callable_hilbert_series_subpackage_and_exports() -> None:
    """Verify `mq.hilbert_series` is callable and exposes subpackage modules."""
    t = sp.Symbol("t", positive=True)
    q = mq.Quiver("1-[2]")
    assert mq.hilbert_series(q, order=2).expr == 1 + 3 * t + 5 * t**2
    assert mq.hilbert_series.result.SeriesResult is mq.SeriesResult
    assert hasattr(mq.hilbert_series, "branches")
    assert hasattr(mq.hilbert_series, "core")
    assert hasattr(mq.hilbert_series, "utils")
    assert inspect.signature(mq.hilbert_series) == inspect.signature(
        mq.hilbert_series.core.hilbert_series
    )

    non_callable_modules = [
        n
        for n in mq.__all__
        if inspect.ismodule(getattr(mq, n)) and not callable(getattr(mq, n))
    ]
    classes = [n for n in mq.__all__ if inspect.isclass(getattr(mq, n))]
    functions = [
        n
        for n in mq.__all__
        if callable(getattr(mq, n)) and not inspect.isclass(getattr(mq, n))
    ]
    constants = [
        n
        for n in mq.__all__
        if not callable(getattr(mq, n)) and not inspect.ismodule(getattr(mq, n))
    ]
    expected_consts = 4 if "MQDB_MAGIC" in mq.__all__ else 1
    assert len(non_callable_modules) == 0
    assert len(mq.__all__) == 236 + expected_consts
    assert len(classes) == 51
    assert len(functions) == 185
    assert len(constants) == expected_consts


def test_order_and_branch_validation() -> None:
    """Verify `order` and `branch` validation across Hilbert entry points."""
    q_triv = mq.Quiver("1-[1]")
    assert mq.hilbert_series(q_triv, order=None, warn=False).order == 10
    assert q_triv.coulomb_hs(order=None, warn=False).order == 10

    for bad_bool in (True, False):
        with pytest.raises(TypeError, match="order"):
            mq.hilbert_series(q_triv, order=bad_bool)
        with pytest.raises(TypeError, match="order"):
            mq.hilbert_series_coulomb_branch(q_triv, order=bad_bool)
        with pytest.raises(TypeError, match="order"):
            mq.hilbert_series_coulomb_branch_wreathed(q_triv, order=bad_bool)
        with pytest.raises(TypeError, match="order"):
            mq.hilbert_series_higgs_branch(q_triv, order=bad_bool)

    for bad_num in (-1, float("nan"), float("inf"), float("-inf")):
        with pytest.raises(ValueError, match="order"):
            mq.hilbert_series(q_triv, order=bad_num)
        with pytest.raises(ValueError, match="order"):
            mq.hilbert_series_coulomb_branch(q_triv, order=bad_num)
        with pytest.raises(ValueError, match="order"):
            mq.hilbert_series_coulomb_branch_wreathed(q_triv, order=bad_num)
        with pytest.raises(ValueError, match="order"):
            mq.hilbert_series_higgs_branch(q_triv, order=bad_num)

    for bad_branch in (123, None, ["coulomb"]):
        with pytest.raises(TypeError, match="branch"):
            mq.hilbert_series(q_triv, branch=bad_branch)  # type: ignore[arg-type]

    assert "np.inf" not in (_postprocess_coulomb_result.__doc__ or "")


def test_flux_length_node_validation_and_flavor_only_wreathed() -> None:
    """Verify validation of flux vectors, node IDs, and flavor-only quivers."""
    q_tsu3 = mq.t_su(3)
    with pytest.raises(ValueError, match="length"):
        mq.local_monopole_dim_2x(q_tsu3, 1, (1,))
    with pytest.raises(ValueError, match="scalar"):
        mq.local_monopole_dim_2x(q_tsu3, 1, 1)
    with pytest.raises(ValueError, match="not in the quiver"):
        mq.local_monopole_dim_2x(q_tsu3, 99, (0,))
    with pytest.raises(ValueError, match="flavor"):
        mq.local_monopole_dim_2x(q_tsu3, 2, (0, 0, 0))

    with pytest.raises(ValueError, match="length"):
        mq.delta_contribution(q_tsu3, {1: (1,)})
    with pytest.raises(ValueError, match="scalar"):
        mq.delta_contribution(q_tsu3, {1: 2})

    q_u1 = mq.Quiver("1-[2]")
    with pytest.raises(ValueError, match="node"):
        q_u1.coulomb_hs(
            order=1, lattice_constraints=[{"terms": [{"coeff": 1}]}]
        )
    q_so = mq.Quiver("SO(2)-[USp(4)]")
    with pytest.raises(ValueError, match="node"):
        q_so.coulomb_hs(
            order=1, discrete_gauging={"action": "O1-charge-conjugation"}
        )

    q_flav_only = mq.Quiver(["[2]"])
    assert q_flav_only.wreathed_hs(
        generators=[[]], branch="coulomb", order=2, as_list=True
    ) == [1, 0, 0, 0, 0]
    assert (
        q_flav_only.wreathed_hs(
            generators=[[]], branch="coulomb", order=2, as_list=False
        ).expr
        == 1
    )


def test_hilbert_series_half_integer_and_kwarg_partition() -> None:
    """Verify `half_integer` in `hilbert_series` and branch kwarg routing."""
    sig = inspect.signature(mq.hilbert_series)
    assert "half_integer" in sig.parameters
    assert sig.parameters["half_integer"].default is None
    assert sig == inspect.signature(mq.hilbert_series.core.hilbert_series)

    q_osp = mq.Quiver("SO(2)-[USp(4)]")
    hs_full = mq.hilbert_series(
        q_osp, branch="coulomb", order=2, half_integer=True
    )
    hs_int = mq.hilbert_series(
        q_osp, branch="coulomb", order=2, half_integer=False
    )
    t = hs_full.grading_var
    assert hs_full.expr == 1 + 3 * t + 5 * t**2
    assert hs_int.expr == 1 + t + 3 * t**2

    cb_both, hb_both = mq.hilbert_series(
        q_osp, branch="both", order=2, parity=1, discrete_theta=0
    )
    assert cb_both.expr == hs_full.expr
    assert hb_both is not None
    assert (
        mq.hilbert_series(q_osp, branch="coulomb", order=2, parity=1).expr
        == hs_full.expr
    )

    with pytest.raises(TypeError):
        mq.hilbert_series(q_osp, branch="coulomb", order=1, unknown_kwarg=1)


def test_generate_fluxes_and_mixing_dim_2x_general_algebras() -> None:
    """Verify `generate_fluxes` and `mixing_dim_2x` across classical groups."""
    it_u2 = mq.generate_fluxes(2, 1)
    assert isinstance(it_u2, itertools.combinations_with_replacement)
    assert list(it_u2) == [(1, 1), (1, 0), (1, -1), (0, 0), (0, -1), (-1, -1)]
    assert list(mq.generate_fluxes(2, 1, algebra="USp", N=4)) == [
        (1, 1),
        (1, 0),
        (0, 0),
    ]
    assert list(mq.generate_fluxes(2, 1, algebra="SO", N=4)) == [
        (1, 1),
        (1, 0),
        (1, -1),
        (0, 0),
    ]
    assert list(mq.generate_fluxes(2, 1, algebra="Spin", N=5)) == [
        (1, 1),
        (0, 0),
    ]
    half_so4 = list(
        mq.generate_fluxes(2, 1, algebra="SO", N=4, half_integer=True)
    )
    assert (sp.Rational(1, 2), sp.Rational(1, 2)) in half_so4
    assert (sp.Rational(1, 2), sp.Rational(-1, 2)) in half_so4

    q_osp = mq.Quiver("(SO(4))-(USp(2))-[SO(6)]")
    m0, m1 = (1, 0), (1,)
    mix_q = mq.mixing_dim_2x(q_osp, 0, 1, m0, m1)
    mix_kw = mq.mixing_dim_2x(
        m0, m1, u_algebra="SO", u_N=4, v_algebra="USp", v_N=2
    )
    tot_2x = int(2 * mq.delta_contribution(q_osp, {0: m0, 1: m1}))
    loc_sum = mq.local_monopole_dim_2x(q_osp, 0, m0) + mq.local_monopole_dim_2x(
        q_osp, 1, m1
    )
    assert mix_q == mix_kw == tot_2x - loc_sum == 4

    with pytest.raises(TypeError):
        mq.mixing_dim_2x((1,), (1,), bad_kw=3)


def test_hilbert_series_docstrings_and_narrow_classify_quiver_catch() -> None:
    """Verify Hilbert docstrings and narrow `AttributeError` handling."""
    for fn in (
        mq.hilbert_series,
        mq.hilbert_series_coulomb_branch,
        mq.hilbert_series_coulomb_branch_wreathed,
    ):
        doc = fn.__doc__ or ""
        assert "refined (bool | Sequence[int] | set[int] | None" in doc

    class _BrokenQuiver:
        """Minimal broken quiver stub raising `RuntimeError`."""

        def classify_quiver(self) -> str:
            """Raise an unexpected runtime error.

            Raises:
                RuntimeError: Always raised to test narrow exception catching.
            """
            raise RuntimeError("unexpected bug inside classify_quiver")

    with pytest.raises(RuntimeError, match="unexpected bug"):
        _warn_quiver_quality(_BrokenQuiver(), warn=True)  # type: ignore[arg-type]

    u_doc = cb_utils.__doc__ or ""
    assert "prefactor" in u_doc
    assert "delta_contribution" in u_doc
    assert "local_monopole_dim_2x" in u_doc
    assert "mixing_dim_2x" in u_doc
    assert "cut-vertex detection" not in u_doc


def test_argyres_douglas_so2_charge_two_quivers_match_unitary_duals() -> None:
    """Verify literal-`SO(2)` charge-2 Argyres--Douglas quivers match duals."""
    for k in (1, 2, 3):
        q_so = mq.Quiver(
            ["SO(2)", "USp(2)", "SO(4)", "USp(4)", "SO(2)", "[SO(1)]"],
            [
                (0, 1, 1),
                (1, 2, 1),
                (2, 3, 1),
                (3, 4, 3),
                (4, 5, (k, 2, 1)),
            ],
            hs_kwargs={"decoupling_node": False, "half_integer": True},
        )
        q_u = mq.Quiver(
            ["U(1)", "U(2)", "U(3)", "U(1)", "U(1)"],
            [(0, 1, 1), (1, 2, 1), (2, 3, 1), (2, 4, 3), (3, 4, k)],
            hs_kwargs={"decoupling_node": True, "half_integer": False},
        )
        assert mq.dim_hb(q_so) == mq.dim_hb(q_u) == 5 + k
        assert mq.hilbert_series_higgs_branch(
            q_so, order=4, refined=False
        ) == mq.hilbert_series_higgs_branch(q_u, order=4, refined=False)

    for n_param in (2, 3, 4):
        q_so = mq.Quiver(
            ["SO(2)", "SO(2)", "[SO(1)]"],
            [(0, 1, 1), (0, 2, (n_param - 1, 2, 1))],
            hs_kwargs={"decoupling_node": False, "half_integer": True},
        )
        q_u_equiv = mq.Quiver(
            ["U(1)", "U(1)", f"[U({n_param - 1})]"],
            [(0, 1, ((1, 1, 1), (1, -1, 1))), (0, 2, (1, 2, 1))],
        )
        assert mq.dim_hb(q_so) == mq.dim_hb(q_u_equiv) == n_param - 1
        hs_so = mq.hilbert_series_higgs_branch(q_so, order=6, refined=False)
        hs_u = mq.hilbert_series_higgs_branch(
            q_u_equiv, order=6, refined=False
        )
        assert hs_so == hs_u
        if n_param == 3:
            hs_cb = mq.hilbert_series_coulomb_branch(
                q_so, order=6, refined=False
            )
            assert hs_so == hs_cb

    q_521 = mq.Quiver(
        ["SO(2)", "SO(2)", "[SO(1)]"],
        [(0, 1, 2), (1, 2, (6, 2, 1))],
        hs_kwargs={"decoupling_node": False, "half_integer": True},
    )
    q_522 = mq.Quiver(
        ["U(1)", "U(1)", "U(1)"],
        [(0, 1, 2), (0, 2, 6), (1, 2, 2)],
        hs_kwargs={"decoupling_node": True, "half_integer": False},
    )
    assert mq.dim_hb(q_521) == mq.dim_hb(q_522) == 8
    assert mq.hilbert_series_higgs_branch(
        q_521, order=6, refined=False
    ) == mq.hilbert_series_higgs_branch(q_522, order=6, refined=False)

    for n_e6, exp_hb in ((2, 10), (6, 34), (10, 58)):
        q_e6 = mq.Quiver(
            ["SO(2)", "SO(2)", "[SO(1)]"],
            [(0, 1, 2 * n_e6), (1, 2, (2 * n_e6, 2, 1))],
            hs_kwargs={"decoupling_node": False, "half_integer": True},
        )
        assert mq.dim_hb(q_e6) == exp_hb
        q_e6_u = mq.Quiver(
            ["U(1)", "U(1)", f"[U({2 * n_e6})]"],
            [
                (0, 1, ((2 * n_e6, 1, 1), (2 * n_e6, 1, -1))),
                (1, 2, (1, 2, 1)),
            ],
        )
        assert mq.dim_hb(q_e6_u) == exp_hb
        assert mq.hilbert_series_higgs_branch(
            q_e6, order=3, refined=False
        ) == mq.hilbert_series_higgs_branch(q_e6_u, order=3, refined=False)


def test_non_abelian_non_unit_charge_rejected_on_higgs_branch() -> None:
    """Verify non-abelian nodes with `|q| != 1` return `None` on Higgs."""
    osp_nsl_examples = (
        mq.Quiver(
            ["USp(2)", "SO(2)", "SO(2)", "SO(2)"],
            [(0, 1, (1, 2, 1)), (0, 2, 1), (0, 3, 1)],
            hs_kwargs={"decoupling_node": False, "half_integer": True},
        ),
        mq.Quiver(
            ["USp(2)", "SO(2)", "SO(2)"],
            [(0, 1, (1, 3, 1)), (0, 2, 1)],
            hs_kwargs={"decoupling_node": False, "half_integer": True},
        ),
        mq.Quiver(
            ["USp(2)", "SO(2)"],
            [(0, 1, (1, 4, 1))],
            hs_kwargs={"decoupling_node": False, "half_integer": True},
        ),
    )
    for q_bad in osp_nsl_examples:
        with pytest.warns(mq.MqtoolsWarning, match="non-abelian node"):
            assert mq.dim_hb(q_bad) is None
        assert (
            mq.hilbert_series_higgs_branch(
                q_bad, order=3, refined=False, warn=False
            )
            is None
        )

    for non_ab in ("SO(3)", "SO(4)", "O(3)", "O(4)", "USp(2)", "SU(2)"):
        q_edge = mq.Quiver([non_ab, "[USp(2)]"], [(0, 1, (2, 2, 1))])
        assert mq.dim_hb(q_edge, warn=False) is None
        assert (
            mq.hilbert_series_higgs_branch(
                q_edge, order=2, refined=False, warn=False
            )
            is None
        )


def test_so2_and_o2_global_forms_with_charge_two_matter() -> None:
    """Verify `SO(2)`, `Spin(2)`, `O(2)`, `O-(2)`, `Pin(2)` with `q = 1, 2`."""
    q_so2_mix = mq.Quiver(
        ["SO(2)", "[USp(2)]", "[USp(2)]"],
        [(0, 1, 1), (0, 2, (1, 2, 1))],
    )
    q_u1_mix = mq.Quiver(
        ["U(1)", "[U(2)]", "[U(2)]"],
        [(0, 1, 1), (0, 2, (1, 2, 1))],
    )
    q_so2_unit = mq.Quiver(
        ["SO(2)", "[USp(2)]", "[USp(2)]"],
        [(0, 1, 1), (0, 2, 1)],
    )
    hs_so2 = mq.hilbert_series_higgs_branch(q_so2_mix, order=5, refined=False)
    hs_u1 = mq.hilbert_series_higgs_branch(q_u1_mix, order=5, refined=False)
    hs_unit = mq.hilbert_series_higgs_branch(q_so2_unit, order=5, refined=False)
    assert mq.dim_hb(q_so2_mix) == 3
    assert hs_so2 == hs_u1
    assert hs_so2 != hs_unit

    q_so2_usp4 = mq.Quiver(["SO(2)", "[USp(4)]"], [(0, 1, (1, 2, 1))])
    q_u1_u4 = mq.Quiver(["U(1)", "[U(4)]"], [(0, 1, (1, 2, 1))])
    assert mq.hilbert_series_coulomb_branch(
        q_so2_usp4, order=5, refined=False, half_integer=False
    ) == mq.hilbert_series_coulomb_branch(q_u1_u4, order=5, refined=False)

    q_o2_mix = mq.Quiver(
        ["O(2)", "[USp(2)]", "[USp(2)]"],
        [(0, 1, 1), (0, 2, (1, 2, 1))],
    )
    assert mq.hilbert_series_higgs_branch(
        q_o2_mix, order=4, refined=True
    ) == mq.hilbert_series_higgs_branch(
        q_so2_mix, order=4, refined=True, discrete_gauging={"nodes": [0]}
    )

    for g_lbl in ("Spin(2)", "O+(2)", "O-(2)", "Pin+(2)", "Pin-(2)"):
        qg = mq.Quiver(
            [g_lbl, "[USp(2)]", "[USp(2)]"],
            [(0, 1, 1), (0, 2, (1, 2, 1))],
        )
        assert mq.dim_hb(qg) == 3
        assert (
            mq.hilbert_series_higgs_branch(qg, order=3, refined=False)
            is not None
        )

    q_o2_odd = mq.Quiver(["O(2)", "[SO(1)]"], [(0, 1, (1, 2, 1))])
    with pytest.warns(mq.MqtoolsWarning, match="odd half-hypermultiplet"):
        assert mq.dim_hb(q_o2_odd) is None
    q_o2_even = mq.Quiver(["O(2)", "[SO(1)]"], [(0, 1, (2, 2, 1))])
    assert mq.dim_hb(q_o2_even) == 1


def test_neutral_so2_adjoint_excess_and_uncharged_abelian_rejection() -> None:
    """Verify neutral `SO(2)@adj` excess and uncharged abelian Higgs guard."""
    for sl_spec in (1, (1, 1, "adjoint"), (1, 1, "antisymmetric")):
        q_so2_adj = mq.Quiver(["SO(2)"], [(0, 0, sl_spec)])
        assert q_so2_adj.excess == {0: -1}
        assert q_so2_adj.status == "Bad"
        with warnings.catch_warnings(record=True) as w_rec:
            warnings.simplefilter("always")
            assert mq.dim_hb(q_so2_adj) is None
            assert len(w_rec) == 1
            assert "carries no charged hypermultiplets" in str(
                w_rec[0].message
            )
        assert (
            mq.hilbert_series_higgs_branch(
                q_so2_adj, order=3, refined=False, warn=False
            )
            is None
        )

    q_u1_framed = mq.Quiver(["U(1)", "[U(1)]"], [(0, 0, 1)])
    with pytest.warns(
        mq.MqtoolsWarning, match="carries no charged hypermultiplets"
    ):
        assert mq.dim_hb(q_u1_framed) is None
    assert (
        mq.hilbert_series_higgs_branch(
            q_u1_framed, order=3, refined=False, warn=False
        )
        is None
    )

    q_u1_pure = mq.Quiver(["U(1)"], [(0, 0, 1)])
    q_free = mq.Quiver([], free_hypers=1)
    assert mq.dim_hb(q_u1_pure) == 1
    assert mq.hilbert_series_higgs_branch(
        q_u1_pure, order=3, refined=False
    ) == mq.hilbert_series_higgs_branch(q_free, order=3, refined=False)

    q_so2_ch = mq.Quiver(["SO(2)", "[USp(4)]"], [(0, 1, 1)])
    q_so2_ch_adj = mq.Quiver(["SO(2)", "[USp(4)]"], [(0, 0, 1), (0, 1, 1)])
    assert q_so2_ch_adj.excess == q_so2_ch.excess == {0: 1}
    assert mq.dim_hb(q_so2_ch_adj) == mq.dim_hb(q_so2_ch) + 1 == 4
    q_so2_ch_free = mq.Quiver(["SO(2)", "[USp(4)]"], [(0, 1, 1)], free_hypers=1)
    assert mq.hilbert_series_higgs_branch(
        q_so2_ch_adj, order=4, refined=False
    ) == mq.hilbert_series_higgs_branch(
        q_so2_ch_free, order=4, refined=False
    )


def test_wreathed_hyperedge_and_self_loop_charge_two_on_so2() -> None:
    """Verify wreathed, hyperedge, and self-loop `q = 2` channels on `SO(2)`."""
    q_wr = mq.Quiver(
        ["SO(2)", "SO(2)", "[SO(1)]", "[SO(1)]", "USp(2)"],
        [(0, 2, (2, 2, 1)), (1, 3, (2, 2, 1)), (0, 4, 1), (1, 4, 1)],
    )
    hs_unwr = mq.hilbert_series_higgs_branch(q_wr, order=3, refined=False)
    hs_wr = mq.hilbert_series_higgs_branch(
        q_wr, order=3, refined=False, wreathed=True
    )
    assert hs_unwr is not None and hs_wr is not None
    assert hs_wr != hs_unwr

    q_2node = mq.Quiver(
        ["SO(2)", "[USp(2)]", "[USp(2)]"],
        [(0, 1, 1), (0, 2, (1, 2, 1))],
    )
    q_he = mq.Quiver(
        ["SO(2)", "[USp(2)]", "[USp(2)]", "[SO(1)]"],
        [(0, 1, 1)],
        hyperedges=[
            {"nodes": [0, 2, 3], "charges": [2, 1, 1], "matter": "half"}
        ],
    )
    assert mq.dim_hb(q_he) == mq.dim_hb(q_2node) == 3
    assert mq.hilbert_series_higgs_branch(
        q_he, order=4, refined=False
    ) == mq.hilbert_series_higgs_branch(q_2node, order=4, refined=False)

    q_fl = mq.Quiver(
        ["SO(2)", "[USp(2)]", "[SO(1)]"],
        [(0, 1, 1), (0, 2, (2, 2, 1))],
    )
    for sl_w in ((1, 2, 2), (1, 2, "fundamental"), {"mult": 1, "q": 2}):
        q_sl = mq.Quiver(["SO(2)", "[USp(2)]"], [(0, 0, sl_w), (0, 1, 1)])
        assert q_sl.excess == q_fl.excess == {0: 2}
        assert mq.dim_hb(q_sl) == mq.dim_hb(q_fl) == 3
        assert mq.hilbert_series_higgs_branch(
            q_sl, order=5, refined=False
        ) == mq.hilbert_series_higgs_branch(q_fl, order=5, refined=False)
        assert mq.hilbert_series_coulomb_branch(
            q_sl, order=5, refined=False
        ) == mq.hilbert_series_coulomb_branch(q_fl, order=5, refined=False)


def test_higgs_bifundamental_character_and_get_dynkin_d1() -> None:
    """Verify `SO(2)`/`D_1` uses `x**|q| + x**(-|q|)` while `U(1)` uses 1D."""
    assert mq.get_dynkin("SO(2)", irrep="fundamental") == [1]
    assert mq.get_dynkin("SO(2)", irrep="antifundamental") == [1]
    assert mq.get_dynkin("SO(2)", irrep="adjoint") == [0]
    assert mq.get_dynkin("D1", irrep="fundamental") == [1]
    assert mq.get_dynkin("U(1)", irrep="fundamental") == []

    u, v = sp.symbols("u v", positive=True)
    for d1_lbl in ("SO(2)", "Spin(2)", "O(2)", "D1", "D_1"):
        c_d1 = mq.higgs_bifundamental_character(d1_lbl, 2, "U(1)", 1, [u], [v])
        expected_d1 = sp.expand((u**2 + u ** (-2)) * (v + v ** (-1)))
        assert sp.expand(c_d1.expr - expected_d1) == 0

    c_u1 = mq.higgs_bifundamental_character("U(1)", 2, "U(1)", 1, [u], [v])
    expected_u1 = sp.expand(u**2 * v ** (-1) + u ** (-2) * v)
    assert sp.expand(c_u1.expr - expected_u1) == 0

    c_adj = mq.higgs_bifundamental_character(
        "SO(2)", "adjoint", "U(1)", 1, [u], [v]
    )
    assert sp.expand(c_adj.expr - (v + v ** (-1))) == 0


def test_so2_unitary_mixed_edge_and_orthosymplectic_w_refinement() -> None:
    """Verify `SO(2) - U(N)` keeps `2N` hypers and Coulomb keeps `w`."""
    q_mixed = mq.Quiver(["SO(2)", "[U(2)]"], [(0, 1, 1)])
    assert mq.dim_hb(q_mixed) == 3

    q_ortho = mq.Quiver(["SO(2)", "[USp(4)]"], [(0, 1, 1)])
    hs_ref = mq.hilbert_series_coulomb_branch(q_ortho, order=2, refined=True)
    sym_names = {s.name for s in hs_ref.expr.free_symbols}
    assert any(n.startswith("w") for n in sym_names)


def test_affine_non_simply_laced_minimal_nilpotent_orbits() -> None:
    """Verify balanced non-simply-laced `AffineDynkinQuivers` minimal orbits."""
    benchmarks = [
        ("B3", 4, 3, [1, 21, 168, 825]),
        ("C2", 2, 3, [1, 10, 35, 84]),
        ("C3", 3, 3, [1, 21, 126, 462]),
        ("F4", 8, 2, [1, 52, 1053]),
        ("G2", 3, 3, [1, 14, 77, 273]),
    ]
    for alg, exp_cb, order, exp_hs in benchmarks:
        q = mq.AffineDynkinQuivers.get(alg)
        assert all(exc == 0 for exc in q.excess.values()), (
            f"{alg}^(1) has unbalanced excess {q.excess}"
        )
        assert q.classify_quiver() == "Good"
        assert q.dim_cb() == exp_cb
        hs = q.coulomb_hs(order=order).to_list()
        assert hs == exp_hs, f"{alg}^(1) HS mismatch: {hs} != {exp_hs}"


def test_per_node_max_flux_dict_and_nsl_branch_cut_vertex() -> None:
    """Verify per-node `max_flux` overrides and NSL cut-vertex branch parity."""
    q_g2 = mq.AffineDynkinQuivers.get("G2")
    auto_map = _resolve_per_node_max_flux(q_g2, order=2, max_flux=None)
    assert auto_map == {0: 2, 1: 2, 2: 6}

    hs_auto = q_g2.coulomb_hs(order=2).to_list()
    hs_dict = q_g2.coulomb_hs(
        order=2, max_flux={0: 2, 1: 2, 2: 6}
    ).to_list()
    assert hs_auto == hs_dict == [1, 14, 77]

    with pytest.raises(ValueError, match="non-negative"):
        q_g2.coulomb_hs(order=2, max_flux={0: -1})

    q_nsl_cut = mq.Quiver(
        [1, 2, 1, "[4]"],
        [
            (0, 1, (1, 1, 2)),
            (1, 2, (1, 2, 1)),
            (1, 3, 1),
        ],
    )
    hs_cut = q_nsl_cut.coulomb_hs(order=3, force_dfs=False).to_list()
    hs_dfs = q_nsl_cut.coulomb_hs(order=3, force_dfs=True).to_list()
    assert hs_cut == hs_dfs


def test_neutral_u1_loop_and_collective_ugly_monopoles() -> None:
    """Verify `U(1)@` neutral excess and collective `2*Delta == 1` detection."""
    q_u1_pure = mq.Quiver("(1)@")
    assert q_u1_pure.excess == {0: -2}
    assert q_u1_pure.classify_quiver() == "Bad"

    q_adhm1 = mq.Quiver("[1]-(1)@")
    assert q_adhm1.excess == {1: -1}
    assert q_adhm1.classify_quiver() == "Ugly"
    assert q_adhm1.coulomb_hs(order=3, warn=False).to_list() == [
        1,
        2,
        3,
        4,
        5,
        6,
        7,
    ]

    q_adhm2 = mq.Quiver("[1]-(2)@")
    assert q_adhm2.excess == {1: 1}
    assert q_adhm2.classify_quiver() == "Ugly"
    assert q_adhm2.coulomb_hs(order=2, warn=False).to_list() == [
        1,
        2,
        6,
        10,
        19,
    ]

    q_su3_inst1 = mq.Quiver(
        [1, 1, 1, "[1]"],
        [(0, 1, 1), (1, 2, 1), (2, 0, 1), (0, 3, 1)],
    )
    assert all(e >= 0 for e in q_su3_inst1.excess.values())
    assert q_su3_inst1.classify_quiver() == "Ugly"

    q_unframed_inst2 = mq.Quiver(
        [1, 2, 2, 2],
        [(0, 1, 1), (1, 2, 1), (2, 3, 1), (3, 1, 1)],
    )
    assert all(e >= 0 for e in q_unframed_inst2.excess.values())
    assert q_unframed_inst2.classify_quiver() == "Ugly"

    q_e6_k2 = mq.affine_dynkin_quiver("E6", k=2)
    assert q_e6_k2.classify_quiver() == "Good"
    assert q_e6_k2.is_scaled_affine()


def test_su_n_ge_3_asymmetric_weyl_flux_floor() -> None:
    """Verify automatic `SU(N >= 3)` flux floor captures asymmetric sectors."""
    q_su3 = mq.Quiver(
        [1, 2, "SU(3)", 2, 1, 1],
        [(0, 1, 1), (1, 2, 1), (2, 3, 1), (3, 4, 1), (2, 5, 1)],
    )
    assert q_su3.classify_quiver() == "Good"
    fmap_su3 = _resolve_per_node_max_flux(q_su3, order=3, max_flux=None)
    assert all(v == 4 for v in fmap_su3.values())

    q_su5_framed = mq.Quiver(["SU(5)", "[10]"], [(0, 1, 1)])
    fmap_su5 = _resolve_per_node_max_flux(q_su5_framed, order=3, max_flux=None)
    assert fmap_su5[0] == 5

    hs_default = q_su3.coulomb_hs(order=3).to_list()
    hs_ref5 = q_su3.coulomb_hs(order=3, max_flux=5).to_list()
    hs_naive3 = q_su3.coulomb_hs(order=3, max_flux=3).to_list()
    assert hs_default == hs_ref5
    assert hs_naive3 != hs_ref5


def test_auto_long_node_decoupling_and_refined_nsl_fugacities() -> None:
    """Verify long-node auto-decoupling and refined NSL fugacity invariance."""
    q_short0 = mq.Quiver([1, 2], [(0, 1, (1, 1, 2))])
    q_long0 = mq.Quiver([2, 1], [(0, 1, (1, 2, 1))])

    assert _select_auto_decoupling_node(q_short0) == 1
    assert _select_auto_decoupling_node(q_long0) == 0

    hs_s0_none = q_short0.coulomb_hs(order=3, decoupling_node=None).to_list()
    hs_s0_true = q_short0.coulomb_hs(order=3, decoupling_node=True).to_list()
    hs_l0_true = q_long0.coulomb_hs(order=3, decoupling_node=True).to_list()
    assert hs_s0_none == hs_s0_true == hs_l0_true

    hs_short_explicit = q_short0.coulomb_hs(
        order=3, decoupling_node=0
    ).to_list()
    assert hs_short_explicit != hs_s0_true

    q_c2 = mq.AffineDynkinQuivers.get("C2")
    res_fix0 = q_c2.coulomb_hs(order=2, refined=True, decoupling_node=0)
    res_fix2 = q_c2.coulomb_hs(order=2, refined=True, decoupling_node=2)
    z0, z1, z2 = sp.symbols("z0 z1 z2", positive=True)
    substituted = res_fix2.expr.subs(z0, 1 / (z1**2 * z2))
    assert sp.simplify(res_fix0.expr - substituted) == 0
    assert res_fix0.unrefine().to_list() == [1, 10, 35]


def test_nsl_isomorphism_wl_hash_automorphisms_and_alignment() -> None:
    """Verify NSL relabeling invariance, WL hash, symmetries, and exports."""
    q_c2 = mq.AffineDynkinQuivers.get("C2")
    q_c2_relabelled = mq.Quiver(
        [1, 1, 1],
        [(2, 1, (1, 2, 1)), (1, 0, (1, 1, 2))],
    )
    q_c2_outward = mq.Quiver(
        [1, 1, 1],
        [(0, 1, (1, 1, 2)), (1, 2, (1, 2, 1))],
    )

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        h1 = q_c2.get_wl_hash()
        h2 = q_c2_relabelled.get_wl_hash()
        h3 = q_c2_outward.get_wl_hash()

    assert h1 == h2
    assert h1 != h3
    assert q_c2.is_isomorphic(q_c2_relabelled)
    assert not q_c2.is_isomorphic(q_c2_outward)

    assert q_c2.get_symmetries().order == 2
    q_g2 = mq.AffineDynkinQuivers.get("G2")
    assert q_g2.get_symmetries().order == 1

    for alg in ("B3", "C3", "F4", "G2"):
        q_aff = mq.affine_dynkin_quiver(alg)
        lift = mq.canonical_automorphism_lift(alg)
        perm = lift.align_quiver(q_aff)
        assert sorted(perm.keys()) == list(range(q_aff.n))

    fig = mq.plot_quiver(q_g2, show=False, return_fig=True)
    assert isinstance(fig, Figure)
    plt.close(fig)

    tikz = mq.to_tikz(q_g2)
    assert "(3,1)" in tikz
    assert "=(3,1)=" in str(q_g2)
    assert "((3,1))" in q_g2._repr_html_()
    adj = q_g2.adjacency_matrix()
    assert adj.shape == (3, 3) and adj[1, 2] == 3 and adj[2, 1] == 1


def test_higgs_branch_validity_warnings_and_abelian_charge_q() -> None:
    """Verify `None` + warning on invalid Higgs vs abelian charge-`q`."""
    nsl_invalid = [
        mq.affine_dynkin_quiver("F4"),
        mq.affine_dynkin_quiver("G2"),
        mq.affine_dynkin_quiver("B3"),
        mq.dynkin_quiver("F4", affine=False),
        mq.Quiver.from_string("SO(2) - USp(2) - USp(4)@ ~2~ U(1)"),
    ]
    for q in nsl_invalid:
        with pytest.warns(UserWarning, match="Lagrangian hypermultiplet"):
            assert mq.dim_hb(q) is None
        with pytest.warns(UserWarning, match="Lagrangian hypermultiplet"):
            assert q.dim_hb is None
        with pytest.warns(UserWarning, match="Lagrangian hypermultiplet"):
            assert q.dim_hb == None  # noqa: E711
        with pytest.warns(UserWarning, match="Lagrangian hypermultiplet"):
            assert q.higgs_dim is None
        with pytest.warns(UserWarning, match="Lagrangian hypermultiplet"):
            assert q.higgs_hs(order=2) is None
        cb_res, hb_res = None, None
        with pytest.warns(UserWarning, match="Lagrangian hypermultiplet"):
            cb_res, hb_res = mq.hilbert_series(q, branch="both", order=1)
        assert cb_res is not None and hb_res is None

    q_inc = mq.Quiver("3 - [1]")
    with pytest.warns(UserWarning, match="not completely Higgsed"):
        assert mq.dim_hb(q_inc) is None
    with pytest.warns(UserWarning, match="not completely Higgsed"):
        assert q_inc.dim_hb is None
    with pytest.warns(UserWarning, match="not completely Higgsed"):
        assert q_inc.higgs_hs(order=2) is None

    q_uncharged_ab = mq.Quiver(
        ["SO(2)", "USp(2)", "SO(4)", "USp(2)", "SO(2)", "U(1)", "U(1)"],
        [(0, 1), (1, 2), (2, 3), (3, 4), (2, 5)],
    )
    with pytest.warns(UserWarning, match="carries no charged hypermultiplets"):
        assert q_uncharged_ab.dim_hb is None

    q_sub_inc = mq.Quiver(
        [
            "SO(2)",
            "USp(2)",
            "SO(4)",
            "USp(2)",
            "SO(2)",
            "U(1)",
            "SU(2)",
            "[U(1)]",
        ],
        [(0, 1), (1, 2), (2, 3), (3, 4), (2, 5), (6, 7)],
    )
    assert q_sub_inc.dim_hb() == 0
    with pytest.warns(UserWarning, match="F-term syzygy over-subtraction"):
        assert q_sub_inc.higgs_hs(order=2) is None

    with warnings.catch_warnings():
        warnings.simplefilter("error")

        q_u1_pair = mq.Quiver("1 ~2~ 1")
        assert q_u1_pair.dim_hb() == 0
        assert q_u1_pair.higgs_hs(order=3).expr == 1

        q_c2 = mq.affine_dynkin_quiver("C2")
        assert q_c2.dim_hb() == 0
        assert q_c2.higgs_hs(order=3).expr == 1
        assert q_c2.wreathed_hs(branch="higgs", order=3).expr == 1

        q_ab_flav = mq.Quiver("1 ~2~ [3]")
        assert q_ab_flav.dim_hb() == 2
        assert q_ab_flav.higgs_hs(order=3).to_list() == [1, 8, 27, 64]

        q_f4 = mq.affine_dynkin_quiver("F4")
        assert "dim_hb=None" in repr(q_f4)
        assert "dim_HB = N/A" in str(q_f4)
        assert "dim_HB = N/A" in q_f4._repr_html_()

        cat_all = mq.affine_dynkin_quivers(
            rank_limit=8, algebra=["SO", "E", "F", "G"], min_cb=8, max_cb=18
        )
        assert "F4^(1)" in cat_all.names and "B6^(1)" in cat_all.names
        assert "N/A" in cat_all.summary()
        assert "N/A" in cat_all._repr_html_()

        cat_hb = mq.affine_dynkin_quivers(
            rank_limit=8,
            algebra=["SO", "E", "F", "G"],
            min_cb=8,
            max_cb=18,
            min_hb=1,
            max_hb=2,
        )
        assert "E7^(1)" in cat_hb.names
        assert "F4^(1)" not in cat_hb.names and "B6^(1)" not in cat_hb.names


def test_warning_muting_controls(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Verify `MqtoolsWarning`, `warn=False`, `mute_warnings`, `set_warnings`.

    Args:
        capsys (pytest.CaptureFixture[str]): Pytest output capture fixture.
    """
    assert issubclass(mq.MqtoolsWarning, UserWarning)

    q_nsl = mq.affine_dynkin_quiver("F4")
    q_bad = mq.Quiver("SO(3) - USp(2)")
    q_ugly = mq.Quiver("[1] - (2)@")
    q_mixed = mq.Quiver("USp(2) - (2) - [3]")
    q_star = mq.Quiver.affine("D4")
    q_def_str = mq.Quiver("[4]-(2)-(1)")
    t = sp.Symbol("t")

    capsys.readouterr()
    with pytest.warns(mq.MqtoolsWarning, match="Lagrangian hypermultiplet"):
        assert mq.dim_hb(q_nsl) is None
    with pytest.warns(mq.MqtoolsWarning, match="Lagrangian hypermultiplet"):
        assert q_nsl.higgs_hs(order=2) is None
    with pytest.warns(mq.MqtoolsWarning, match="'Bad'"):
        _ = q_bad.coulomb_hs(order=2)
    with pytest.warns(mq.MqtoolsWarning, match="'Ugly'"):
        _ = q_ugly.coulomb_hs(order=2)
    with pytest.warns(mq.MqtoolsWarning, match="discrete Z2 fugacity 'w'"):
        _ = q_mixed.coulomb_hs(order=2, refined=True)
    with pytest.warns(mq.MqtoolsWarning, match="breaks the symmetry"):
        _ = q_star.wreathed_hs(
            branch="coulomb", group="S2", decoupling_node=1, order=1
        )
    with pytest.warns(mq.MqtoolsWarning, match="breaks the symmetry"):
        _ = q_star.wreathed_hs(
            branch="higgs", group="S2", decoupling_node=1, order=1
        )
    with pytest.warns(mq.MqtoolsWarning, match="must start with 1"):
        _ = mq.pl(2 + 2 * t, t, order=2)
    with pytest.warns(mq.MqtoolsWarning, match="Classical group string"):
        _ = mq.QuiverDeformer(q_def_str).apply_subtraction(
            "SU(2)", check_hb=False, allow_bad_leaves=True
        )
    captured = capsys.readouterr()
    assert captured.out == ""

    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        assert mq.dim_hb(q_nsl, warn=False) is None
        assert q_nsl.higgs_hs(order=2, warn=False) is None
        _, hb = mq.hilbert_series(q_nsl, branch="both", order=1, warn=False)
        assert hb is None
        _ = q_bad.coulomb_hs(order=2, warn=False)
        _ = q_ugly.coulomb_hs(order=2, warn=False)
        _ = q_mixed.coulomb_hs(order=2, refined=True, warn=False)
        _ = q_star.wreathed_hs(
            branch="coulomb",
            group="S2",
            decoupling_node=1,
            order=1,
            warn=False,
        )
        _ = q_star.wreathed_hs(
            branch="higgs",
            group="S2",
            decoupling_node=1,
            order=1,
            warn=False,
        )
        _ = mq.pl(2 + 2 * t, t, order=2, warn=False)
        _ = mq.plf(2 + 2 * t, t, order=2, warn=False)
        _ = mq.QuiverDeformer(q_def_str, warn=False).apply_subtraction(
            "SU(2)", check_hb=False, allow_bad_leaves=True
        )
    assert capsys.readouterr().out == ""

    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        with mq.mute_warnings():
            assert q_nsl.dim_hb is None
            assert q_nsl.dim_hb == None  # noqa: E711
            assert q_nsl.higgs_dim is None
            with mq.mute_warnings():
                assert q_nsl.higgs_hs(order=2) is None
            _ = q_bad.coulomb_hs(order=2)
            _ = mq.pl(2 + 2 * t, t, order=2)

    with pytest.warns(mq.MqtoolsWarning):
        assert q_nsl.higgs_dim is None

    try:
        state = mq.set_warnings(False)
        assert state is False
        with warnings.catch_warnings():
            warnings.simplefilter("error", UserWarning)
            assert q_nsl.higgs_dim is None
            _ = q_bad.coulomb_hs(order=2)
        mq.set_warnings(True)
        mq.mute_warnings(permanent=True)
        with warnings.catch_warnings():
            warnings.simplefilter("error", UserWarning)
            assert q_nsl.dim_hb is None
    finally:
        mq.set_warnings(True)

    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        warnings.filterwarnings("ignore", category=mq.MqtoolsWarning)
        assert q_nsl.dim_hb is None
        _ = q_bad.coulomb_hs(order=2)
        with pytest.raises(UserWarning, match="third-party"):
            warnings.warn("third-party", UserWarning, stacklevel=1)


def test_usp_adjoint_vs_antisymmetric_self_loops_and_parsing() -> None:
    """Verify `USp(2r)` `@adj` vs `@asym` parsing, excess, `Delta`, and HS."""
    q_adj = mq.Quiver.from_string("USp(4)@adj")
    q_asym = mq.Quiver.from_string("USp(4)@asym")
    q_bare = mq.Quiver.from_string("USp(4)@")

    assert "(USp(4))@adj" in str(q_adj)
    assert "(USp(4))@asym" in str(q_asym)
    assert mq.get_wl_hash(q_adj) != mq.get_wl_hash(q_asym)

    q_2adj = mq.Quiver.from_string("USp(4)@2adj")
    q_adj2 = mq.Quiver.from_string("USp(4)@adj2")
    q_dict = mq.Quiver(["USp(4)"], [(0, 0, {"mult": 2, "rep": "adjoint"})])
    assert q_2adj.edges == q_adj2.edges == q_dict.edges

    assert q_adj.excess == {0: 1}
    assert q_adj.classify_quiver() == "Good"
    assert q_asym.excess == {0: -3}
    assert q_asym.classify_quiver() == "Bad"
    assert q_bare.excess == {0: -3}

    assert mq.delta_contribution(q_adj, {0: (2, 1)}) == 0
    assert mq.local_monopole_dim_2x(q_adj, 0, (2, 1)) == 0
    assert mq.delta_contribution(q_asym, {0: (2, 1)}) == -6
    assert mq.local_monopole_dim_2x(q_asym, 0, (2, 1)) == -12

    q_usp2_adj = mq.Quiver.from_string("[SO(2)] - USp(2)@adj")
    assert q_usp2_adj.excess == {1: 2}
    assert q_usp2_adj.is_good
    assert q_usp2_adj.coulomb_hs(order=4, half_integer=False).to_list() == [
        1,
        1,
        3,
        3,
        5,
    ]

    q_hb_adj = mq.Quiver.from_string("[SO(4)] - USp(2)@adj")
    q_hb_asym = mq.Quiver.from_string("[SO(4)] - USp(2)@asym")
    q_hb_asym_tr = mq.Quiver(
        ["[SO(4)]", "USp(2)"],
        [
            (0, 1, 1),
            (1, 1, {"mult": 1, "rep": "antisymmetric", "traceless": True}),
        ],
    )
    assert q_hb_adj.dim_hb == 4
    assert q_hb_asym.dim_hb == 2
    assert q_hb_asym_tr.dim_hb == 1

    hs_base = (
        mq.Quiver.from_string("[SO(4)] - USp(2)").higgs_hs(order=3).to_list()
    )
    hs_tr = q_hb_asym_tr.higgs_hs(order=3).to_list()
    hs_asym = q_hb_asym.higgs_hs(order=3).to_list()
    assert hs_tr == hs_base
    assert hs_asym != q_hb_adj.higgs_hs(order=3).to_list()

    q_u1_sym = mq.Quiver.from_string("[2] - 1@sym")
    q_u1_det = mq.Quiver.from_string("[2] - 1@det")
    assert q_u1_sym.excess == {1: 2}
    assert q_u1_det.excess == {1: 1}
    assert mq.delta_contribution(q_u1_sym, {1: (1,)}) == 2
    assert float(mq.delta_contribution(q_u1_det, {1: (1,)})) == 1.5
    assert mq.local_monopole_dim_2x(q_u1_det, 1, (1,)) == 3


def test_dirac_admissible_z2_coset_and_even_nsl() -> None:
    """Verify Dirac-admissible `Z_2` cosets across even-lacing NSL edges."""
    q_ex4 = mq.Quiver(["USp(2)", "SO(2)"], [(0, 1, (1, 4, 1))])
    assert _resolve_half_integer_coset(q_ex4, True) == {0}
    assert _resolve_half_integer_coset(q_ex4, None) == {0}
    assert q_ex4.coulomb_hs(order=5).to_list() == [1, 8, 27, 64, 125, 216]

    q_ex2 = mq.Quiver(
        ["SO(2)", "USp(2)", "SO(2)", "SO(2)"],
        [(0, 1, (1, 1, 2)), (1, 2, 1), (1, 3, 1)],
    )
    assert _resolve_half_integer_coset(q_ex2, True) == {1, 2, 3}
    hs_dp = q_ex2.coulomb_hs(order=4, force_dfs=False).to_list()
    hs_dfs = q_ex2.coulomb_hs(order=4, force_dfs=True).to_list()
    assert hs_dp == hs_dfs == [1, 21, 168, 825, 3003]


def test_partial_central_quotient_subsets() -> None:
    """Verify partial `Z_2` central-quotient subsets via set, list, and dict."""
    q_c4 = mq.Quiver(
        ["U(1)", "U(2)", "SU(2)", "U(2)", "U(1)"],
        [(0, 1, 1), (1, 2, 1), (3, 2, (1, 2, 1)), (4, 1, (1, 2, 1))],
    )
    assert _resolve_half_integer_coset(q_c4, True) == {3, 4}
    assert _resolve_half_integer_coset(q_c4, [3, 4]) == {3, 4}
    assert _resolve_half_integer_coset(
        q_c4, {0: 0, 1: 0, 2: 0, 3: 1, 4: 1}
    ) == {3, 4}

    hs_int = q_c4.coulomb_hs(
        order=3, decoupling_node=False, half_integer=False
    ).to_list()
    hs_set = q_c4.coulomb_hs(
        order=3, decoupling_node=False, half_integer={3, 4}, force_dfs=False
    ).to_list()
    hs_dict = q_c4.coulomb_hs(
        order=3,
        decoupling_node=False,
        half_integer={0: 0, 1: 0, 2: 0, 3: 1, 4: 1},
        force_dfs=True,
    ).to_list()
    hs_auto = q_c4.coulomb_hs(
        order=3, decoupling_node=False, half_integer=True
    ).to_list()
    assert hs_int == [1, 12, 182, 1754]
    assert hs_set == hs_dict == hs_auto == [1, 24, 362, 3514]


def test_spin_quiver_node_and_parsing() -> None:
    """Verify `Spin(N)` node construction, string parsing, and labels."""
    n1 = mq.QuiverNode(N=7, algebra="Spin")
    assert n1.algebra == "SO"
    assert n1.global_form == "Spin"
    assert n1.N == 7
    assert n1.rank == 3
    assert n1.epsilon == 1
    assert n1.label == "Spin(7)"
    assert n1.latex == r"\mathrm{Spin}(7)"

    n2 = mq.QuiverNode.from_str("Spin(8)")
    assert n2.algebra == "SO"
    assert n2.global_form == "Spin"
    assert n2.N == 8
    assert n2.rank == 4
    assert n2.epsilon == 0
    assert n2.label == "Spin(8)"

    n_so8 = mq.QuiverNode.from_str("SO(8)")
    assert n_so8.global_form is None
    assert n2 != n_so8

    q_spin = mq.Quiver("Spin(7)-[USp(6)]")
    assert q_spin.nodes[0].global_form == "Spin"
    assert q_spin.nodes[0].label == "Spin(7)"


def test_spin3_isomorphic_to_su2_coulomb_and_higgs() -> None:
    """Verify `Spin(3)` with `[USp(6)]` matches `SU(2)` CB and `SO(3)` HB."""
    q_spin3 = mq.Quiver("Spin(3)-[USp(6)]")
    q_su2 = mq.Quiver("SU(2)-[SO(6)]")
    q_so3 = mq.Quiver("SO(3)-[USp(6)]")

    hs_cb_spin = mq.hilbert_series_coulomb_branch(q_spin3, order=6)
    hs_cb_su2 = mq.hilbert_series_coulomb_branch(q_su2, order=6)
    assert sp.expand(hs_cb_spin.expr - hs_cb_su2.expr) == 0

    hs_hb_spin = mq.hilbert_series_higgs_branch(
        q_spin3, order=4, refined=False
    )
    hs_hb_so3 = mq.hilbert_series_higgs_branch(
        q_so3, order=4, refined=False
    )
    assert sp.expand(hs_hb_spin.expr - hs_hb_so3.expr) == 0

    h_spin, _ = mq.haar_measure("Spin(3)")
    h_so, _ = mq.haar_measure("SO(3)")
    assert sp.expand(h_spin - h_so) == 0


def test_spin7_vs_so7_coulomb_and_higgs() -> None:
    """Verify `Spin(7)` restricts the Coulomb coweight lattice vs `SO(7)`."""
    q_spin7 = mq.Quiver("Spin(7)-[USp(12)]")
    q_so7 = mq.Quiver("SO(7)-[USp(12)]")

    assert not mq.are_isomorphic(q_spin7, q_so7)
    assert mq.get_wl_hash(q_spin7) != mq.get_wl_hash(q_so7)

    hs_spin7 = mq.hilbert_series_coulomb_branch(q_spin7, order=4)
    hs_so7 = mq.hilbert_series_coulomb_branch(q_so7, order=4)
    t = sp.Symbol("t")
    diff = sp.Poly(sp.expand(hs_so7.expr - hs_spin7.expr), t)
    assert all(c >= 0 for c in diff.coeffs())
    assert diff.as_expr() != 0


def test_spin_wreathed_coulomb_and_higgs() -> None:
    """Verify `Spin(N)` support in wreathed Coulomb and Higgs evaluations."""
    nodes = [
        mq.QuiverNode(N=3, algebra="Spin", is_flavor=False),
        mq.QuiverNode(N=3, algebra="Spin", is_flavor=False),
        mq.QuiverNode(rank=3, algebra="USp", is_flavor=True),
    ]
    edges = [(0, 2, 1), (1, 2, 1)]
    q = mq.Quiver(nodes, edges)

    syms = mq.get_symmetries(q)
    assert len(syms) == 2

    res_cb = mq.hilbert_series_coulomb_branch_wreathed(q, order=4, group="Z2")
    assert res_cb.expr != 0

    res_hb = mq.hilbert_series_higgs_branch_wreathed(
        q, order=2, group="Z2", refined=False
    )
    assert res_hb.expr != 0


def test_parallel_and_negative_unitary_edges() -> None:
    """Verify opposite-charge and parallel unitary bifundamental edges."""
    n_u1_a = mq.QuiverNode(N=1, algebra="U", is_flavor=False)
    n_u1_b = mq.QuiverNode(N=1, algebra="U", is_flavor=False)
    n_flav = mq.QuiverNode(N=2, algebra="U", is_flavor=True)

    q_pos = mq.Quiver(
        [n_u1_a, n_u1_b, n_flav],
        [(0, 1, (1, 1, 1)), (0, 2, 1), (1, 2, 1)],
    )
    q_neg = mq.Quiver(
        [n_u1_a, n_u1_b, n_flav],
        [(0, 1, (1, 1, -1)), (0, 2, 1), (1, 2, 1)],
    )
    hs_cb_pos = mq.hilbert_series_coulomb_branch(q_pos, order=6)
    hs_cb_neg = mq.hilbert_series_coulomb_branch(q_neg, order=6)
    assert sp.expand(hs_cb_pos.expr - hs_cb_neg.expr) == 0

    q_par = mq.Quiver(
        [
            mq.QuiverNode(N=1, algebra="U", is_flavor=False),
            mq.QuiverNode(N=1, algebra="U", is_flavor=False),
            mq.QuiverNode(N=2, algebra="U", is_flavor=True),
        ],
        [
            (0, 1, (1, 1, 1)),
            (0, 1, (1, 1, -1)),
            (0, 2, 1),
            (1, 2, 1),
        ],
    )
    q_so2 = mq.Quiver(
        [
            mq.QuiverNode(N=2, algebra="SO", is_flavor=False),
            mq.QuiverNode(N=2, algebra="SO", is_flavor=False),
            mq.QuiverNode(rank=1, algebra="USp", is_flavor=True),
        ],
        [(0, 1, 1), (0, 2, 1), (1, 2, 1)],
    )
    hs_cb_par = mq.hilbert_series_coulomb_branch(
        q_par, order=6, decoupling_node=False
    )
    hs_cb_so2 = mq.hilbert_series_coulomb_branch(
        q_so2, order=6, decoupling_node=False, half_integer=False
    )
    assert sp.expand(hs_cb_par.expr - hs_cb_so2.expr) == 0

    hs_hb_par = mq.hilbert_series_higgs_branch(
        q_par, order=2, refined=False, decoupling_node=False
    )
    hs_hb_so2 = mq.hilbert_series_higgs_branch(
        q_so2, order=2, refined=False, decoupling_node=False
    )
    assert sp.expand(hs_hb_par.expr - hs_hb_so2.expr) == 0


def test_wreathed_parallel_signed_edges() -> None:
    """Verify wreathed Coulomb and Higgs series with parallel signed edges."""
    q = mq.Quiver(
        [
            mq.QuiverNode(N=1, algebra="U", is_flavor=False),
            mq.QuiverNode(N=1, algebra="U", is_flavor=False),
            mq.QuiverNode(N=2, algebra="U", is_flavor=True),
        ],
        [
            (0, 1, (1, 1, 1)),
            (0, 1, (1, 1, -1)),
            (0, 2, 1),
            (1, 2, 1),
        ],
    )
    syms = mq.get_symmetries(q)
    assert len(syms) == 2

    res_cb = mq.hilbert_series_coulomb_branch_wreathed(
        q, order=4, group="Z2", decoupling_node=False
    )
    assert res_cb.expr != 0

    res_hb = mq.hilbert_series_higgs_branch_wreathed(
        q, order=2, group="Z2", refined=False
    )
    assert res_hb.expr != 0


def test_rank2_and_determinant_self_loops() -> None:
    """Verify `U(N)`/`SO(N)` rank-2 tensor, determinant, and multi-loops."""
    q_u2_asym = mq.Quiver(
        [
            mq.QuiverNode(N=2, algebra="U", is_flavor=False),
            mq.QuiverNode(N=4, algebra="U", is_flavor=True),
        ],
        [(0, 0, (1, 1, 1, "antisymmetric")), (0, 1, 1)],
    )
    assert q_u2_asym.nodes[0].excess_number == 1
    assert q_u2_asym.dim_hb == 5
    hs_cb_asym = mq.hilbert_series_coulomb_branch(
        q_u2_asym, order=6, decoupling_node=False
    )
    hs_hb_asym = mq.hilbert_series_higgs_branch(
        q_u2_asym, order=4, refined=False, decoupling_node=False
    )
    assert int(hs_cb_asym.expr.subs(hs_cb_asym.grading_var, 0)) == 1
    assert int(hs_hb_asym.expr.subs(hs_hb_asym.grading_var, 0)) == 1

    q_so3_sym = mq.Quiver(
        [
            mq.QuiverNode(N=3, algebra="SO", is_flavor=False),
            mq.QuiverNode(rank=2, algebra="USp", is_flavor=True),
        ],
        [(0, 0, (1, 1, 1, "symmetric")), (0, 1, 1)],
    )
    assert q_so3_sym.nodes[0].excess_number == 5
    assert q_so3_sym.dim_hb == 9
    hs_cb_so3 = mq.hilbert_series_coulomb_branch(q_so3_sym, order=4)
    hs_hb_so3 = mq.hilbert_series_higgs_branch(
        q_so3_sym, order=2, refined=False
    )
    assert int(hs_cb_so3.expr.subs(hs_cb_so3.grading_var, 0)) == 1
    assert int(hs_hb_so3.expr.subs(hs_hb_so3.grading_var, 0)) == 1

    q_u3_det = mq.Quiver(
        [
            mq.QuiverNode(N=3, algebra="U", is_flavor=False),
            mq.QuiverNode(N=6, algebra="U", is_flavor=True),
        ],
        [(0, 0, (1, 1, 1, "determinant")), (0, 1, 1)],
    )
    assert q_u3_det.dim_hb == 10
    hs_cb_det = mq.hilbert_series_coulomb_branch(
        q_u3_det, order=4, decoupling_node=False
    )
    hs_hb_det = mq.hilbert_series_higgs_branch(
        q_u3_det, order=2, refined=False, decoupling_node=False
    )
    assert int(hs_cb_det.expr.subs(hs_cb_det.grading_var, 0)) == 1
    assert int(hs_hb_det.expr.subs(hs_hb_det.grading_var, 0)) == 1

    q_multi_loop = mq.Quiver(
        [
            mq.QuiverNode(N=1, algebra="U", is_flavor=False),
            mq.QuiverNode(N=2, algebra="U", is_flavor=True),
        ],
        [
            (0, 0, (1, 1, 1, "adjoint")),
            (0, 0, (1, 2, 2, "symmetric")),
            (0, 1, 1),
        ],
    )
    hs_cb_ml = mq.hilbert_series_coulomb_branch(
        q_multi_loop, order=6, decoupling_node=False
    )
    hs_hb_ml = mq.hilbert_series_higgs_branch(
        q_multi_loop, order=4, refined=False, decoupling_node=False
    )
    assert int(hs_cb_ml.expr.subs(hs_cb_ml.grading_var, 0)) == 1
    assert int(hs_hb_ml.expr.subs(hs_hb_ml.grading_var, 0)) == 1

    tikz = mq.to_tikz(q_multi_loop)
    assert r"\begin{tikzpicture}" in tikz
    fig = mq.plot_quiver(
        q_multi_loop, label="algebra", show=False, return_fig=True
    )
    assert fig is not None
    plt.close(fig)


class TestDisconnectedOrthogonalForms:
    """Tests for `O(N)`, `O+(N)`, `O-(N)`, `Pin+(N)`, `Pin-(N)`, and `O(1)`."""

    def test_node_resolution_and_dsl_roundtrip(self) -> None:
        """Verify algebra/rank/N/global_form resolution and DSL roundtrip."""
        q = mq.Quiver.from_string(
            "[USp(4)] - (O+(4)) - (USp(2)) - (O-(3)) - (O(1))"
        )
        d0 = q.graph.nodes[0]["data"]
        d1 = q.graph.nodes[1]["data"]
        d3 = q.graph.nodes[3]["data"]
        d4 = q.graph.nodes[4]["data"]

        assert (d0.algebra, d0.rank, d0.N, d0.is_flavor) == ("USp", 2, 4, True)
        assert (
            d1.algebra,
            d1.rank,
            d1.N,
            d1.epsilon,
            d1.global_form,
            d1.discrete_theta,
        ) == ("SO", 2, 4, 0, "O+", "+")
        assert (
            d3.algebra,
            d3.rank,
            d3.N,
            d3.epsilon,
            d3.global_form,
            d3.discrete_theta,
        ) == ("SO", 1, 3, 1, "O-", "-")
        assert (
            d4.algebra,
            d4.rank,
            d4.N,
            d4.epsilon,
            d4.global_form,
            d4.discrete_theta,
        ) == ("SO", 0, 1, 1, "O", None)

        s = str(q).splitlines()[0]
        q2 = mq.Quiver.from_string(s)
        assert q2.graph.nodes[1]["data"].global_form == "O+"
        assert q2.graph.nodes[3]["data"].global_form == "O-"
        assert q2.graph.nodes[4]["data"].global_form == "O"
        assert q2.graph.nodes[4]["data"].N == 1

    def test_pin_global_forms(self) -> None:
        """Verify `Pin+(N)` and `Pin-(N)` global forms and discrete theta."""
        q_plus = mq.Quiver.from_string("[USp(6)] - (Pin+(4))")
        q_minus = mq.Quiver.from_string("[USp(6)] - (Pin-(4))")
        assert q_plus.graph.nodes[1]["data"].global_form == "Pin+"
        assert q_plus.graph.nodes[1]["data"].discrete_theta == "+"
        assert q_minus.graph.nodes[1]["data"].global_form == "Pin-"
        assert q_minus.graph.nodes[1]["data"].discrete_theta == "-"

        hs_p = q_plus.hilbert_series(branch="coulomb", order=4, as_list=True)
        hs_m = q_minus.hilbert_series(branch="coulomb", order=4, as_list=True)
        assert hs_p == [1, 0, 0, 0, 2, 0, 1, 0, 6]
        assert hs_m == [1, 0, 0, 0, 2, 0, 1, 0, 6]

        q_op4 = mq.Quiver.from_string("[USp(6)] - (O+(4))")
        q_om4 = mq.Quiver.from_string("[USp(6)] - (O-(4))")
        hs_op4 = q_op4.hilbert_series(branch="coulomb", order=4, as_list=True)
        hs_om4 = q_om4.hilbert_series(branch="coulomb", order=4, as_list=True)
        assert hs_op4 == [1, 0, 1, 0, 3, 0, 4, 0, 9]
        assert hs_om4 == [1, 0, 0, 0, 3, 0, 2, 0, 9]

    def test_standalone_oplus_vs_ominus(self) -> None:
        """Verify standalone `O+(N)` matches `SO(N)` while `O-(N)` projects."""
        q_so3 = mq.Quiver.from_string("[USp(6)] - (SO(3))")
        q_op3 = mq.Quiver.from_string("[USp(6)] - (O+(3))")
        q_om3 = mq.Quiver.from_string("[USp(6)] - (O-(3))")

        hs_so3 = q_so3.hilbert_series(branch="coulomb", order=4, as_list=True)
        hs_op3 = q_op3.hilbert_series(branch="coulomb", order=4, as_list=True)
        hs_om3 = q_om3.hilbert_series(branch="coulomb", order=4, as_list=True)
        assert hs_op3 == hs_so3
        assert hs_om3 != hs_op3
        assert hs_om3 == [1, 0, 0, 0, 1, 0, 0, 0, 2]

    def test_coupled_o2k_folded_sector(self) -> None:
        """Verify coupled `O(2k)` node averages `D_k` and folded `C_{k-1}`."""
        q = mq.Quiver.from_string("(O+(2)) - (USp(2))([SO(2)]) - (O+(2))")
        hs = q.hilbert_series(branch="coulomb", order=3, as_list=True)
        assert hs == [1, 0, 3, 0, 24, 0, 72]

    def test_o1_coulomb_and_higgs(self) -> None:
        """Verify `O(1)` gauge node acts as `Z_2` projection across branches."""
        q_plus = mq.Quiver.from_string("(O+(1)) - (USp(2)) - [SO(5)]")
        q_minus = mq.Quiver.from_string("(O-(1)) - (USp(2)) - [SO(5)]")

        hs_c_p = q_plus.hilbert_series(branch="coulomb", order=3, as_list=True)
        hs_c_m = q_minus.hilbert_series(
            branch="coulomb", order=3, as_list=True
        )
        assert hs_c_p == [1, 0, 0, 0, 2, 0, 1]
        assert hs_c_m == [1, 0, 1, 0, 3, 0, 3]

        q_h = mq.Quiver.from_string("[USp(4)] - (O(1))")
        hs_h = q_h.hilbert_series(
            branch="higgs", order=3, refined=False, as_list=True
        )
        assert hs_h == [1, 0, 10, 0, 35, 0, 84]

    def test_o2_higgs_branch(self) -> None:
        """Verify Higgs branch of `O(2)` with `N_f = 1` and `N_f = 2`."""
        q1 = mq.Quiver.from_string("[USp(2)] - (O(2))")
        hs1 = q1.hilbert_series(
            branch="higgs", order=3, refined=False, as_list=True
        )
        assert hs1 == [1, 0, 3, 0, 5, 0, 7]

        q2 = mq.Quiver.from_string("[USp(4)] - (O(2))")
        hs2 = q2.hilbert_series(
            branch="higgs", order=2, refined=False, as_list=True
        )
        assert hs2 == [1, 0, 10, 0, 49]


class TestExceptionalGaugeGroups:
    """Tests for `G2`, `F4`, `E6`, `E7`, and `E8` gauge and flavor nodes."""

    @pytest.mark.parametrize(
        ("alg", "expected_rk", "expected_n"),
        [
            ("G2", 2, 7),
            ("F4", 4, 26),
            ("E6", 6, 27),
            ("E7", 7, 56),
            ("E8", 8, 248),
        ],
    )
    def test_exceptional_node_specs_and_excess(
        self, alg: str, expected_rk: int, expected_n: int
    ) -> None:
        """Verify rank, defining dimension, and excess for `G2`..`E8`.

        Args:
            alg (str): Exceptional Lie algebra label.
            expected_rk (int): Expected Cartan rank.
            expected_n (int): Expected fundamental representation dimension.
        """
        q = mq.Quiver.from_string(f"[U(10)] - ({alg})")
        d = q.graph.nodes[1]["data"]
        assert d.algebra == alg
        assert d.rank == expected_rk
        assert expected_n == d.N
        ex = q.compute_excess()[1]
        assert isinstance(ex, int)

    def test_g2_coulomb_and_higgs_hilbert_series(self) -> None:
        """Verify Coulomb and Higgs branch Hilbert series for `G2` SQCD."""
        q = mq.Quiver.from_string("[USp(8)] - (G2)")
        assert mq.classify_quiver(q) == "Good"
        dims = (q.dim_cb(), q.dim_hb())
        assert dims == (2, 14)

        hs_c = q.hilbert_series(branch="coulomb", order=4, as_list=True)
        assert hs_c == [1, 0, 0, 0, 2, 0, 1, 0, 4]

        hs_h = q.hilbert_series(
            branch="higgs", order=2, refined=False, as_list=True
        )
        assert hs_h[:3] == [1, 0, 36]

    def test_f4_e6_e7_e8_zero_flux_and_first_monopole_dims(self) -> None:
        """Verify Casimir prefactors and Weyl chamber fluxes for `F4`..`E8`."""
        assert list(_exceptional_casimir_degrees("G2", (0, 0))) == [2, 6]
        assert list(_exceptional_casimir_degrees("F4", (0, 0, 0, 0))) == [
            2,
            6,
            8,
            12,
        ]
        assert list(_exceptional_casimir_degrees("E6", (0,) * 6)) == [
            2,
            5,
            6,
            8,
            9,
            12,
        ]
        assert list(_exceptional_casimir_degrees("E7", (0,) * 7)) == [
            2,
            6,
            8,
            10,
            12,
            14,
            18,
        ]
        assert list(_exceptional_casimir_degrees("E8", (0,) * 8)) == [
            2,
            8,
            12,
            14,
            18,
            20,
            24,
            30,
        ]

        g2_fluxes = _generate_weyl_chamber_fluxes("G2", 2, 2, False)
        assert (0, 0) in g2_fluxes
        assert (1, 0) in g2_fluxes

        f4_fluxes = _generate_weyl_chamber_fluxes("F4", 4, 1, False)
        assert (0, 0, 0, 0) in f4_fluxes
        assert (1, 1, 0, 0) in f4_fluxes

        q_f4 = mq.Quiver.from_string("[SO(18)] - (F4)")
        d2x = local_monopole_dim_2x(q_f4, 1, (1, 1, 0, 0))
        assert d2x > 0

    def test_wreathed_g2_quiver(self) -> None:
        """Verify `S_2` wreathing of a symmetric quiver with `G2` nodes."""
        q = mq.Quiver.from_string("(G2) - [USp(10)] - (G2)")
        aut = mq.get_symmetries(q)
        assert [(0, 2)] in aut
        hs_unwreathed = q.hilbert_series(
            branch="coulomb", order=4, as_list=True
        )
        hs_wreathed = q.hilbert_series(
            branch="coulomb", group=aut, order=4, as_list=True
        )
        assert hs_unwreathed == [1, 0, 0, 0, 2, 0, 0, 0, 5]
        assert hs_wreathed == [1, 0, 0, 0, 1, 0, 0, 0, 3]

    def test_f4_e6_e7_e8_coulomb_and_wreathing(self) -> None:
        """Verify Coulomb and wreathed Coulomb series for `F4`..`E8`."""
        q_f4 = mq.Quiver.from_string("[U(3)] - (F4)")
        assert q_f4.hilbert_series(branch="coulomb", order=4, as_list=True) == [
            1,
            0,
            0,
            0,
            2,
            0,
            1,
            0,
            4,
        ]

        q_e6 = mq.Quiver.from_string("[U(4)] - (E6)")
        hs_e6 = q_e6.hilbert_series(branch="coulomb", order=3, as_list=True)
        assert hs_e6 == [1, 0, 0, 0, 2, 0, 1]

        q_e7 = mq.Quiver.from_string("[SO(6)] - (E7)")
        hs_e7 = q_e7.hilbert_series(branch="coulomb", order=3, as_list=True)
        assert hs_e7 == [1, 0, 0, 0, 2, 0, 1]

        q_e8 = mq.Quiver.from_string("[U(2)] - (E8)")
        hs_e8 = q_e8.hilbert_series(branch="coulomb", order=3, as_list=True)
        assert hs_e8 == [1, 0, 0, 0, 1, 0, 0]

        q_f4_sym = mq.Quiver.from_string("(F4) - [U(4)] - (F4)")
        aut_f4 = mq.get_symmetries(q_f4_sym)
        assert q_f4_sym.hilbert_series(
            branch="coulomb", group=aut_f4, order=3, as_list=True
        ) == [1, 0, 0, 0, 1, 0, 0]

    def test_weyl_chamber_fluxes_include_minuscule_coweights_for_adjoint_form(
        self,
    ) -> None:
        """Verify `Ad(E6)` and `Ad(E7)` include minuscule coweights (`mf=1`)."""
        f_e6_sc = set(
            _generate_weyl_chamber_fluxes("E6", 6, 1, global_form="SC")
        )
        f_e6_ad = set(
            _generate_weyl_chamber_fluxes("E6", 6, 1, global_form="Ad")
        )
        assert (1, 0, 0, 0, 0, 0) not in f_e6_sc
        assert (1, 0, 0, 0, 0, 0) in f_e6_ad
        assert (0, 0, 0, 0, 0, 1) in f_e6_ad

        f_e7_sc = set(
            _generate_weyl_chamber_fluxes("E7", 7, 1, global_form="SC")
        )
        f_e7_ad = set(
            _generate_weyl_chamber_fluxes("E7", 7, 1, global_form="Ad")
        )
        assert (0, 0, 0, 0, 0, 0, 1) not in f_e7_sc
        assert (0, 0, 0, 0, 0, 0, 1) in f_e7_ad

    def test_coulomb_hs_adjoint_e6_e7_center_trivial_vs_dirac_violation(
        self,
    ) -> None:
        """Verify `Ad(E6)`/`Ad(E7)` Coulomb HS on neutral vs charged reps."""
        q_e6_sc = mq.Quiver(
            [mq.QuiverNode(rank=6, algebra="E6", global_form="SC")],
            [(0, 0, (2, 1, "adjoint"))],
        )
        q_e6_ad = mq.Quiver(
            [mq.QuiverNode(rank=6, algebra="E6", global_form="Ad")],
            [(0, 0, (2, 1, "adjoint"))],
        )
        hs_sc = q_e6_sc.coulomb_hs(order=16, as_list=True, max_flux=1)
        hs_ad = q_e6_ad.coulomb_hs(order=16, as_list=True, max_flux=1)
        assert hs_sc[0] == 1 and hs_ad[0] == 1
        assert hs_ad[32] == hs_sc[32] + 2

        q_e7_ad_asym = mq.Quiver(
            [mq.QuiverNode(rank=7, algebra="E7", global_form="Ad")],
            [(0, 0, (1, 1, "antisymmetric"))],
        )
        hs_e7 = q_e7_ad_asym.coulomb_hs(
            order=1, as_list=True, max_flux=1, warn=False
        )
        assert hs_e7[0] == 1

        q_e7_nsl = mq.Quiver(
            [
                mq.QuiverNode(rank=7, algebra="E7", global_form="Ad"),
                mq.QuiverNode(rank=1, algebra="USp"),
            ],
            [(0, 0, (2, 1, "adjoint")), (0, 1, (1, 2, 1))],
        )
        d_sym = delta_contribution(
            q_e7_nsl, {0: (0, 0, 0, 0, 0, 0, 1), 1: (0,)}
        )
        assert d_sym == sp.Integer(27 + 30)
        hs_e7_nsl = q_e7_nsl.coulomb_hs(
            order=1, as_list=True, max_flux=1, warn=False
        )
        assert hs_e7_nsl[0] == 1

        q_e6_bad_dirac = mq.Quiver(
            [
                mq.QuiverNode(rank=6, algebra="E6", global_form="Ad"),
                mq.QuiverNode(rank=12, algebra="U", is_flavor=True),
            ],
            [(0, 1, 1)],
        )
        with pytest.raises(ValueError, match="Dirac"):
            q_e6_bad_dirac.coulomb_hs(order=1)


def test_ungauge_mode_fixed_charge_coulomb_bouquet() -> None:
    """Verify fixed-charge `U(1)` ungauging on `C_2` bouquet quiver."""
    q_bouquet = mq.Quiver(
        [
            mq.QuiverNode(N=2, algebra="U", is_flavor=False),
            mq.QuiverNode(N=2, algebra="U", is_flavor=False),
            mq.QuiverNode(N=2, algebra="U", is_flavor=False),
            mq.QuiverNode(N=3, algebra="U", is_flavor=False),
        ],
        [
            (0, 1, 1),
            (0, 3, 1),
            (1, 2, (1, 1, 2)),
            (3, 3, 1),
        ],
    )
    hs_std = mq.hilbert_series_coulomb_branch(
        q_bouquet,
        order=3,
        decoupling_node=0,
        ungauge_mode="standard",
        refined=False,
        as_list=True,
    )
    assert hs_std[:7] == [1, 0, 13, 16, 117, 224, 880]

    hs_fc = mq.hilbert_series_coulomb_branch(
        q_bouquet,
        order=3,
        decoupling_node=0,
        ungauge_mode="fixed-charge",
        refined=False,
        as_list=True,
    )
    assert hs_fc[:7] == [1, 0, 13, 32, 127, 448, 1120]

    hs_fc_ref = q_bouquet.coulomb_hs(
        order=2,
        decoupling_node=0,
        ungauge_mode="fixed-charge",
        refined=True,
        double_charge=True,
    )
    assert hs_fc_ref.unrefine().to_list(order=4) == [1, 0, 13, 32, 127]

    with pytest.raises(ValueError, match="ungauge_mode"):
        q_bouquet.coulomb_hs(order=1, ungauge_mode="invalid-mode")


def test_ungauge_mode_fixed_charge_higgs_and_wreathed() -> None:
    """Verify fixed-charge ungauging on Higgs and wreathed branches."""
    q = mq.Quiver(
        [
            mq.QuiverNode(N=1, algebra="U", is_flavor=False),
            mq.QuiverNode(N=1, algebra="U", is_flavor=False),
            mq.QuiverNode(N=2, algebra="U", is_flavor=True),
        ],
        [(0, 2, 1), (1, 2, 1)],
    )
    hs_h_ref = q.higgs_hs(
        order=4,
        decoupling_node=0,
        ungauge_mode="fixed-charge",
        refined=True,
    )
    hs_h_un = q.higgs_hs(
        order=4,
        decoupling_node=0,
        ungauge_mode="fixed-charge",
        refined=False,
    )
    assert hs_h_ref.unrefine().to_list(order=4) == hs_h_un.to_list(order=4)

    hs_w_c = q.wreathed_hs(
        branch="coulomb",
        group="S2",
        order=2,
        decoupling_node=False,
        ungauge_mode="standard",
        refined=False,
    )
    assert hs_w_c is not None


def test_lattice_constraints_coulomb_higgs_and_wreathed() -> None:
    """Verify linear determinant constraints across Coulomb and Higgs."""
    q_a2 = mq.Quiver(
        [
            mq.QuiverNode(N=1, algebra="U", is_flavor=False),
            mq.QuiverNode(N=2, algebra="U", is_flavor=False),
            mq.QuiverNode(N=1, algebra="U", is_flavor=False),
            mq.QuiverNode(N=2, algebra="U", is_flavor=False),
            mq.QuiverNode(N=3, algebra="U", is_flavor=True),
            mq.QuiverNode(N=3, algebra="U", is_flavor=True),
        ],
        [(0, 1, 1), (1, 4, 1), (2, 3, 1), (3, 5, 1)],
    )
    lc_nodes = [
        {"type": "determinant", "nodes": [0, 2], "coefficients": [1, 1]},
        {"type": "determinant", "nodes": [1, 3], "coefficients": [1, 1]},
    ]
    lc_terms = [
        {"terms": [{"node": 0, "coeff": 1}, {"node": 2, "coeff": 1}]},
        {"terms": [{"node": 1, "coeff": 1}, {"node": 3, "coeff": 1}]},
    ]

    hs_c1 = mq.hilbert_series_coulomb_branch(
        q_a2,
        order=3,
        decoupling_node=False,
        lattice_constraints=lc_nodes,
        refined=False,
        as_list=True,
    )
    hs_c2 = mq.hilbert_series_coulomb_branch(
        q_a2,
        order=3,
        decoupling_node=False,
        lattice_constraints=lc_terms,
        refined=False,
        as_list=True,
    )
    assert hs_c1[:7] == [1, 0, 2, 0, 13, 0, 38]
    assert hs_c2[:7] == [1, 0, 2, 0, 13, 0, 38]

    hs_c_ref = q_a2.coulomb_hs(
        order=2,
        decoupling_node=False,
        lattice_constraints=lc_nodes,
        refined=True,
        double_charge=True,
    )
    assert hs_c_ref.unrefine().to_list(order=4) == [1, 0, 2, 0, 13]

    hs_wc = q_a2.wreathed_hs(
        branch="coulomb",
        group=[[(0, 2), (1, 3), (4, 5)]],
        order=2,
        decoupling_node=False,
        lattice_constraints=lc_nodes,
        refined=False,
    )
    assert hs_wc.to_list(order=2)[0] == 1

    q_h = mq.Quiver(
        [
            mq.QuiverNode(N=1, algebra="U", is_flavor=False),
            mq.QuiverNode(N=1, algebra="U", is_flavor=False),
            mq.QuiverNode(N=2, algebra="U", is_flavor=True),
            mq.QuiverNode(N=2, algebra="U", is_flavor=True),
        ],
        [(0, 2, 1), (1, 3, 1)],
    )
    lc_h = [{"type": "determinant", "nodes": [0, 1], "coefficients": [1, 1]}]
    hs_h_un = q_h.higgs_hs(
        order=4,
        lattice_constraints=lc_h,
        refined=False,
    )
    hs_h_ref = q_h.higgs_hs(
        order=4,
        lattice_constraints=lc_h,
        refined=True,
    )
    assert hs_h_ref.unrefine().to_list(order=4) == hs_h_un.to_list(order=4)

    hs_wh = q_h.wreathed_hs(
        branch="higgs",
        group=[[(0, 1), (2, 3)]],
        order=4,
        lattice_constraints=lc_h,
        refined=False,
    )
    assert hs_wh is not None


def test_hyperedges_coulomb_higgs_wreathed_and_excess_numbers() -> None:
    """Verify multi-leg hyperedges across branches and general Lie algebras."""
    q_u1cube = mq.Quiver(
        [
            mq.QuiverNode(N=1, algebra="U", is_flavor=False),
            mq.QuiverNode(N=1, algebra="U", is_flavor=False),
            mq.QuiverNode(N=1, algebra="U", is_flavor=False),
        ],
        [(0, 1, 1), (0, 2, 1)],
        hyperedges=[
            {
                "nodes": (0, 1, 2),
                "multiplicity": 1,
                "charges": (1, 1, 1),
                "matter": "full",
                "kind": "trifundamental",
            }
        ],
    )
    hs_u1cube = mq.hilbert_series_coulomb_branch(
        q_u1cube, order=3, decoupling_node=False, refined=False, as_list=True
    )
    assert hs_u1cube[:7] == [1, 0, 9, 20, 36, 90, 156]

    hs_u1cube_w = q_u1cube.wreathed_hs(
        branch="coulomb",
        group=[[(1, 2)]],
        order=2,
        decoupling_node=False,
        refined=False,
    )
    assert hs_u1cube_w.to_list(order=2)[0] == 1

    q_ab = mq.Quiver(
        [
            mq.QuiverNode(N=1, algebra="U", is_flavor=False),
            mq.QuiverNode(N=1, algebra="U", is_flavor=False),
            mq.QuiverNode(N=2, algebra="U", is_flavor=True),
        ],
        [(0, 2, 1), (1, 2, 1)],
        hyperedges=[
            {
                "nodes": (0, 1, 2),
                "multiplicity": 1,
                "charges": (1, 1, 1),
                "matter": "full",
                "reps": ("fundamental", "fundamental", "fundamental"),
            }
        ],
    )
    assert q_ab.is_good
    hs_ab_c_ref = q_ab.coulomb_hs(order=2, decoupling_node=False, refined=True)
    hs_ab_c_un = q_ab.coulomb_hs(order=2, decoupling_node=False, refined=False)
    assert hs_ab_c_ref.unrefine().to_list(order=2) == hs_ab_c_un.to_list(
        order=2
    )

    hs_ab_h_ref = q_ab.higgs_hs(order=4, refined=True)
    hs_ab_h_un = q_ab.higgs_hs(order=4, refined=False)
    assert hs_ab_h_ref.unrefine().to_list(order=4) == hs_ab_h_un.to_list(
        order=4
    )

    hs_ab_wh = q_ab.wreathed_hs(
        branch="higgs", group=[[(0, 1)]], order=4, refined=False
    )
    assert hs_ab_wh is not None

    q_exc = mq.Quiver(
        [
            mq.QuiverNode(rank=2, algebra="G2", is_flavor=False),
            mq.QuiverNode(N=2, algebra="SU", is_flavor=False),
            mq.QuiverNode(rank=2, algebra="USp", is_flavor=True),
        ],
        [],
        hyperedges=[
            {
                "nodes": (0, 1, 2),
                "multiplicity": 1,
                "matter": "half",
                "reps": ("fundamental", "adjoint", "fundamental"),
            }
        ],
    )
    assert isinstance(q_exc.is_good, bool)
    hs_exc = q_exc.coulomb_hs(order=2, refined=False, as_list=True, warn=False)
    assert hs_exc[0] == 1

    with pytest.raises(ValueError, match="Unsupported representation"):
        q_ab.add_hyperedge(
            (0, 1, 2),
            reps=("spinor", "fundamental", "fundamental"),
        )


def test_discrete_gauging_coulomb_and_wreathed() -> None:
    """Verify Coulomb `discrete_gauging` for diagonal CC and reflections."""
    q_diag = mq.Quiver(
        [
            mq.QuiverNode(N=2, algebra="SO", is_flavor=False),
            mq.QuiverNode(rank=1, algebra="USp", is_flavor=False),
            mq.QuiverNode(N=2, algebra="SO", is_flavor=False),
            mq.QuiverNode(N=2, algebra="SO", is_flavor=True),
        ],
        [(0, 1, 1), (1, 2, 1), (1, 3, 1)],
    )
    dg_spec = {
        "group": "Z2",
        "action": "simultaneous charge conjugation on 0 and 2",
        "nodes": [0, 2],
    }
    hs_diag = mq.hilbert_series_coulomb_branch(
        q_diag,
        order=3,
        half_integer=False,
        discrete_gauging=dg_spec,
        refined=False,
        as_list=True,
    )
    assert hs_diag[:7] == [1, 0, 7, 0, 44, 0, 148]

    hs_diag_w = q_diag.wreathed_hs(
        branch="coulomb",
        group=[[(0, 2)]],
        order=2,
        half_integer=False,
        discrete_gauging=dg_spec,
        refined=False,
    )
    assert hs_diag_w.to_list(order=2)[0] == 1

    q_tso6 = mq.Quiver(
        [
            mq.QuiverNode(N=2, algebra="SO", is_flavor=False),
            mq.QuiverNode(rank=1, algebra="USp", is_flavor=False),
            mq.QuiverNode(N=4, algebra="SO", is_flavor=False),
            mq.QuiverNode(rank=2, algebra="USp", is_flavor=False),
            mq.QuiverNode(N=6, algebra="SO", is_flavor=True),
        ],
        [(0, 1, 1), (1, 2, 1), (2, 3, 1), (3, 4, 1)],
    )
    dg_flav = {
        "group": "Z2",
        "action": "mirror magnetic gauging at k=1",
        "flavour_node": 4,
        "half_hyper_count": 2,
    }
    hs_spin = mq.hilbert_series_coulomb_branch(
        q_tso6,
        order=2,
        decoupling_node=False,
        half_integer=False,
        discrete_gauging=dg_flav,
        refined=False,
        as_list=True,
    )
    assert hs_spin[:5] == [1, 0, 15, 0, 119]

    hs_spin_ref = q_tso6.coulomb_hs(
        order=2,
        decoupling_node=False,
        half_integer=False,
        discrete_gauging=dg_flav,
        refined=True,
        double_charge=True,
    )
    assert hs_spin_ref.unrefine().to_list(order=4) == [1, 0, 15, 0, 119]
    assert isinstance(hs_spin_ref.expr, sp.Expr)


def test_add_matter_method_and_top_level_wrapper() -> None:
    """Verify `Quiver.add_matter` and `mq.add_matter` across representations."""
    q_add = mq.Quiver([mq.QuiverNode(N=2, algebra="U", is_flavor=False)], [])
    q_add.add_matter(0, rep="asym", count=1)
    mq.add_matter(q_add, 0, rep="det", count=1, charge=1)
    q_add.add_matter(0, rep="fundamental", count=4)

    q_str = mq.Quiver.from_string("(2)@asym@det-[4]")
    assert q_add.excess == q_str.excess
    assert q_add.coulomb_hs(
        order=3, decoupling_node=False, refined=False
    ).to_list(order=3) == q_str.coulomb_hs(
        order=3, decoupling_node=False, refined=False
    ).to_list(order=3)
    assert q_add.higgs_hs(order=4, refined=False).to_list(
        order=4
    ) == q_str.higgs_hs(order=4, refined=False).to_list(order=4)

    q_su2 = mq.Quiver("(SU(2))")
    q_su2.add_matter(0, rep="sym", count=1, traceless=True)
    q_su2.add_matter(0, rep="fund", count=2)
    assert q_su2.graph.edges[0, 0]["weight"] == (1, 1, "symmetric", True)

    with pytest.raises(KeyError):
        q_su2.add_matter(99, rep="adj", count=1)
    with pytest.raises(ValueError, match="positive"):
        q_su2.add_matter(0, rep="adj", count=0)


def test_json_quiver_and_series_result_roundtrip() -> None:
    """Verify JSON round-trip of `Quiver`, hyperedges, and `SeriesResult`."""
    q_orig = mq.Quiver(
        ["U(1)", "U(1)", "[U(2)]"],
        [
            (0, 2, (1, 2, 1)),
            (1, 1, (1, 1, "adjoint")),
            ((0, 1, 2), 1, (1, 1, 1), "full", ("fundamental",) * 3),
        ],
    )
    assert len(q_orig.hyperedges) == 1
    assert any(isinstance(e[0], tuple) for e in q_orig.edges)

    q_json = json.loads(json.dumps(q_orig.to_dict()))
    q_loaded = mq.Quiver(q_json["nodes"], q_json["edges"])
    q_from_dict = mq.Quiver(q_json)

    assert q_loaded.equals(q_orig, up_to_isomorphism=False)
    assert q_from_dict.equals(q_orig, up_to_isomorphism=False)

    q_inc = mq.Quiver(q_json["nodes"], [])
    for edge_spec in q_json["edges"]:
        q_inc.add_edge(edge_spec)
    assert q_inc.equals(q_orig, up_to_isomorphism=False)

    hs_list = q_loaded.coulomb_hs(order=2, decoupling_node=False, as_list=True)
    sr = mq.SeriesResult(hs_list)
    t = sp.Symbol("t", positive=True)
    assert sr.order == 2
    assert sr.expr == sum(
        c * (t ** (i // 2 if i % 2 == 0 else sp.Rational(i, 2)))
        for i, c in enumerate(hs_list)
    )
    assert mq.to_latex(hs_list) == sr.to_latex()
    assert mq.to_mathematica(hs_list) == sr.to_mathematica()


def test_u1_charge2_self_loop_and_su4_star_order1_max_flux() -> None:
    """Verify `U(1)` charge-2 self-loop storage and `SU(4)` star `max_flux`."""
    q_u1_sym1 = mq.Quiver(
        ["U(1)", "[U(4)]"],
        [(0, 0, (1, 2, 2)), (0, 1, 1)],
    )
    assert q_u1_sym1.graph.edges[0, 0]["weight"] == (1, 2, 2)
    assert q_u1_sym1.coulomb_hs(
        order=3, decoupling_node=False, as_list=True
    ) == [1, 0, 1, 0, 1, 0, 3]

    q_u1_sym3 = mq.Quiver(
        ["U(1)", "[U(2)]"],
        [(0, 0, (3, 2, 2)), (0, 1, 1)],
    )
    assert q_u1_sym3.graph.edges[0, 0]["weight"] == (3, 2, 2)
    assert q_u1_sym3.coulomb_hs(
        order=2, decoupling_node=False, as_list=True, warn=False
    ) == [1, 0, 1, 0, 1]

    q_star_z2 = mq.Quiver(
        ["U(1)", "U(2)", "SU(4)", "U(3)", "U(2)", "SU(2)", "U(1)", "SU(2)"],
        [
            (0, 1, 1),
            (1, 2, 1),
            (2, 3, 1),
            (2, 7, 1),
            (3, 4, 1),
            (4, 5, 1),
            (5, 6, 1),
        ],
    )
    hs_order1 = q_star_z2.coulomb_hs(
        order=1,
        decoupling_node=False,
        half_integer=True,
        as_list=True,
    )
    assert hs_order1 == [1, 8, 82]
