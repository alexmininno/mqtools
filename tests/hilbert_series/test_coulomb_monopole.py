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
import operator
import warnings
from typing import Any

import matplotlib.pyplot as plt
import pytest
import sympy as sp
from matplotlib.figure import Figure

import mqtools as mq
from mqtools.hilbert_series.branches.coulomb import utils as cb_utils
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
    expected_tri = (
        1
        + t
        + t ** sp.Rational(3, 2)
        + 9 * t**2
        + 7 * t ** sp.Rational(5, 2)
        + 13 * t**3
    )
    assert hs_tri_unfr.expr == hs_tri_fram.expr == expected_tri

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
    assert hs_asym.expr == 1 + t + 5 * t**2
    assert sp.expand(hs_asym.expr - manual) == 0

    q_sym = mq.Quiver("U(2)-[U(6)]")
    q_sym.add_matter(0, rep="symmetric", count=1, charge=2)
    # At m=(1,-1): fund=6, sym(q=2)=4, vec=-2 => Delta=8 (vs Delta=6 at q=1)
    assert mq.delta_contribution(q_sym, {0: (1, -1)}) == 8
    assert mq.local_monopole_dim_2x(q_sym, 0, (1, -1)) == 16

    q_adj = mq.Quiver("U(2)-[U(6)]")
    q_adj.add_matter(0, rep="adjoint", count=1, charge=3)
    # At m=(1,0): fund=3, adj(q=3)=3, vec=-1 => Delta=5 (vs Delta=3 at q=1)
    assert mq.delta_contribution(q_adj, {0: (1, 0)}) == 5
    assert mq.local_monopole_dim_2x(q_adj, 0, (1, 0)) == 10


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
    assert "free_hypers_hilbert_series" in mq.__all__
    assert len(non_callable_modules) == 0
    assert len(mq.__all__) == 289 + expected_consts
    assert len(classes) == 62
    assert len(functions) == 227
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

    bad_branches: tuple[Any, ...] = (123, None, ["coulomb"])
    for bad_branch in bad_branches:
        with pytest.raises(TypeError, match="branch"):
            mq.hilbert_series(q_triv, branch=bad_branch)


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
    assert (
        hb_both.expr
        == 1 + 15 * hb_both.grading_var + 84 * hb_both.grading_var**2
    )
    assert (
        mq.hilbert_series(q_osp, branch="coulomb", order=2, parity=1).expr
        == hs_full.expr
    )

    with pytest.raises(TypeError, match="unknown_kwarg"):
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

    with pytest.raises(TypeError, match="bad_kw"):
        mq.mixing_dim_2x((1,), (1,), bad_kw=3)


def test_hilbert_series_docstrings_and_narrow_classify_quiver_catch() -> None:
    """Verify Hilbert docstrings and narrow `AttributeError` handling."""
    for fn in (
        mq.hilbert_series,
        mq.hilbert_series_coulomb_branch,
        mq.hilbert_series_coulomb_branch_wreathed,
    ):
        doc = fn.__doc__ or ""
        assert "refined (bool | Sequence[int] | set[int] | str | None" in doc

    class _BrokenQuiver:
        """Minimal broken quiver stub raising `RuntimeError`."""

        def classify_quiver(self) -> str:
            """Raise an unexpected runtime error.

            Raises:
                RuntimeError: Always raised to test narrow exception catching.
            """
            raise RuntimeError("unexpected bug inside classify_quiver")

    broken_q: Any = _BrokenQuiver()
    with pytest.raises(RuntimeError, match="unexpected bug"):
        _warn_quiver_quality(broken_q, warn=True)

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

    t = sp.Symbol("t", positive=True)
    exp_hb_conn = (
        1
        + 7 * t
        + 12 * t ** sp.Rational(3, 2)
        + 26 * t**2
        + 56 * t ** sp.Rational(5, 2)
        + 100 * t**3
    )
    exp_hb_disc = (
        1
        + 6 * t
        + 6 * t ** sp.Rational(3, 2)
        + 20 * t**2
        + 28 * t ** sp.Rational(5, 2)
        + 65 * t**3
    )
    exp_cb_map = {
        "Spin(2)": 1 + t + t**2 + t**3,
        "O+(2)": 1 + t**2 + t**3,
        "O-(2)": 1 + t**2 + t**3,
        "Pin+(2)": 1 + t**2,
        "Pin-(2)": 1 + t**2,
    }
    for g_lbl, exp_cb in exp_cb_map.items():
        qg = mq.Quiver(
            [g_lbl, "[USp(2)]", "[USp(2)]"],
            [(0, 1, 1), (0, 2, (1, 2, 1))],
        )
        assert mq.dim_hb(qg) == 3
        hb_g = mq.hilbert_series_higgs_branch(qg, order=3, refined=False)
        cb_g = mq.hilbert_series_coulomb_branch(qg, order=3, refined=False)
        exp_hb = exp_hb_conn if g_lbl == "Spin(2)" else exp_hb_disc
        assert hb_g.expr.subs(hb_g.grading_var, t) == exp_hb
        assert cb_g.expr == exp_cb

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

    # Disconnected [U(1)] flavor does not block per-component U(1) decoupling
    # on unframed U(1)@, while a bare isolated U(1) with no matter is rejected.
    q_u1_disc_flav = mq.Quiver(["U(1)", "[U(1)]"], [(0, 0, 1)])
    assert mq.dim_hb(q_u1_disc_flav) == 1

    q_u1_bare = mq.Quiver(["U(1)", "[U(1)]"], [])
    with pytest.warns(
        mq.MqtoolsWarning, match="carries no charged hypermultiplets"
    ):
        assert mq.dim_hb(q_u1_bare) is None
    assert (
        mq.hilbert_series_higgs_branch(
            q_u1_bare, order=3, refined=False, warn=False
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
    t_u = hs_unwr.grading_var
    t_w = hs_wr.grading_var
    assert hs_unwr.expr == 1 + 8 * t_u + 33 * t_u**2 + 112 * t_u**3
    assert hs_wr.expr == 1 + 4 * t_w + 19 * t_w**2 + 58 * t_w**3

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
    t = hs_ref.grading_var
    w_syms = [s for s in hs_ref.expr.free_symbols if s.name.startswith("w")]
    assert len(w_syms) == 1
    w = w_syms[0]
    assert (
        sp.expand(hs_ref.expr - (1 + (1 + 2 * w) * t + (3 + 2 * w) * t**2))
        == 0
    )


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
    assert hs_cut == hs_dfs == [1, 7, 27, 95]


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
    assert hs_default == hs_ref5 == [1, 0, 81, 330, 2025, 8910, 33231]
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
            assert operator.eq(q.dim_hb, None)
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
            assert operator.eq(q_nsl.dim_hb, None)
            assert q_nsl.higgs_dim is None
            with mq.mute_warnings():
                assert q_nsl.higgs_hs(order=2) is None
            _ = q_bad.coulomb_hs(order=2)
            _ = mq.pl(2 + 2 * t, t, order=2)

    with pytest.warns(mq.MqtoolsWarning, match="Lagrangian hypermultiplet"):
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

    # Pure N=8 USp(4)@adj has Delta(m) == 0 for all m != 0 => "Bad"
    # (Gaiotto--Witten arXiv:0807.3720, CHZ arXiv:1305.1829).
    assert q_adj.excess == {0: 1}
    assert q_adj.classify_quiver() == "Bad"
    assert q_adj2.classify_quiver() == "Good"
    assert q_asym.excess == {0: -3}
    assert q_asym.classify_quiver() == "Bad"
    assert q_bare.excess == {0: -3}

    assert mq.delta_contribution(q_adj, {0: (2, 1)}) == 0
    assert mq.local_monopole_dim_2x(q_adj, 0, (2, 1)) == 0
    assert mq.delta_contribution(q_asym, {0: (2, 1)}) == -6
    assert mq.local_monopole_dim_2x(q_asym, 0, (2, 1)) == -12

    q_usp2_adj = mq.Quiver.from_string("[SO(2)] - USp(2)@adj")
    assert q_usp2_adj.excess == {1: 2}
    assert q_usp2_adj.classify_quiver() == "Good"
    assert q_usp2_adj.is_good
    assert q_usp2_adj.coulomb_hs(order=4, half_integer=False).to_list() == [
        1,
        1,
        3,
        3,
        5,
    ]

    q_hb_adj = mq.Quiver.from_string("[SO(4)] - USp(2)@adj")
    assert q_hb_adj.classify_quiver() == "Good"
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
    for bad_mask in ({0}, {1}, {2}, [0, 3]):
        with pytest.raises(ValueError, match="Half-integer"):
            q_c4.coulomb_hs(
                order=1, decoupling_node=False, half_integer=bad_mask
            )

    hs_int = q_c4.coulomb_hs(
        order=3, decoupling_node=False, half_integer=False
    ).to_list()
    hs_3 = q_c4.coulomb_hs(
        order=3, decoupling_node=False, half_integer={3}
    ).to_list()
    hs_4 = q_c4.coulomb_hs(
        order=3, decoupling_node=False, half_integer={4}
    ).to_list()
    hs_list = q_c4.coulomb_hs(
        order=3, decoupling_node=False, half_integer=[3, 4]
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
    assert hs_set == hs_list == hs_dict == [1, 24, 362, 3514]
    assert hs_auto == [1, 39, 680, 6872]
    assert hs_auto == [
        hs_int[i]
        + (hs_3[i] - hs_int[i])
        + (hs_4[i] - hs_int[i])
        + (hs_set[i] - hs_int[i])
        for i in range(4)
    ]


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
    """Verify `Spin(3)-[USp(6)]` matches `SU(2)@3adj`, `SU(2)`, and `SO(3)`."""
    q_spin3 = mq.Quiver("Spin(3)-[USp(6)]")
    q_su2 = mq.Quiver("SU(2)-[SO(6)]")
    q_su2_3adj = mq.Quiver.from_string("SU(2)@3adj")
    q_so3 = mq.Quiver("SO(3)-[USp(6)]")

    t = sp.Symbol("t", positive=True)
    hs_cb_spin = mq.hilbert_series_coulomb_branch(q_spin3, order=6)
    hs_cb_su2 = mq.hilbert_series_coulomb_branch(q_su2, order=6)
    hs_cb_su2_3adj = mq.hilbert_series_coulomb_branch(q_su2_3adj, order=6)
    expected_d6_hat = 1 + t**2 + 2 * t**4 + t**5 + 2 * t**6
    assert (
        hs_cb_spin.expr
        == hs_cb_su2_3adj.expr
        == hs_cb_su2.expr
        == expected_d6_hat
    )

    hs_hb_spin = mq.hilbert_series_higgs_branch(
        q_spin3, order=2, refined=False
    )
    hs_hb_su2_3adj = mq.hilbert_series_higgs_branch(
        q_su2_3adj, order=2, refined=False
    )
    hs_hb_so3 = mq.hilbert_series_higgs_branch(
        q_so3, order=2, refined=False
    )
    t_hb = hs_hb_spin.grading_var
    expected_hb = (
        1 + 21 * t_hb + 14 * t_hb ** sp.Rational(3, 2) + 216 * t_hb**2
    )
    assert (
        hs_hb_spin.expr
        == hs_hb_su2_3adj.expr
        == hs_hb_so3.expr
        == expected_hb
    )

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
    t = hs_spin7.grading_var
    assert hs_spin7.expr == 1 + 2 * t**2 + t**3 + 6 * t**4
    assert hs_so7.expr == 1 + t + 3 * t**2 + 4 * t**3 + 9 * t**4

    hb_spin7 = mq.hilbert_series_higgs_branch(q_spin7, order=2, refined=False)
    hb_so7 = mq.hilbert_series_higgs_branch(q_so7, order=2, refined=False)
    t_hb = hb_spin7.grading_var
    assert hb_spin7.expr == hb_so7.expr == 1 + 78 * t_hb + 3015 * t_hb**2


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
    t_cb = res_cb.grading_var
    assert res_cb.expr == 1 + t_cb**2 + 3 * t_cb**4

    res_hb = mq.hilbert_series_higgs_branch_wreathed(
        q, order=2, group="Z2", refined=False
    )
    t_hb = res_hb.grading_var
    assert (
        res_hb.expr
        == 1 + 21 * t_hb + 14 * t_hb ** sp.Rational(3, 2) + 447 * t_hb**2
    )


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
    t_cb = res_cb.grading_var
    assert (
        res_cb.expr
        == 1 + t_cb + 4 * t_cb**2 + 9 * t_cb**3 + 15 * t_cb**4
    )

    res_hb = mq.hilbert_series_higgs_branch_wreathed(
        q, order=2, group="Z2", refined=False
    )
    t_hb = res_hb.grading_var
    assert (
        res_hb.expr
        == 1 + 4 * t_hb + 6 * t_hb ** sp.Rational(3, 2) + 19 * t_hb**2
    )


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
    assert hs_cb_asym.to_list() == [
        1,
        0,
        1,
        2,
        3,
        4,
        6,
        8,
        11,
        14,
        19,
        22,
        29,
    ]
    assert hs_hb_asym.to_list() == [
        1,
        0,
        16,
        12,
        120,
        140,
        635,
        840,
        2644,
    ]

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
    t_so3 = hs_cb_so3.grading_var
    assert hs_cb_so3.expr == 1 + t_so3**2 + 2 * t_so3**4
    assert hs_cb_so3.to_list() == [1, 0, 1, 0, 2]
    assert hs_hb_so3.to_list() == [1, 2, 16, 58, 261]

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
    t_det = hs_hb_det.grading_var
    assert hs_cb_det.to_list() == [1, 0, 1, 2, 3, 4, 8, 10, 15]
    assert hs_hb_det.expr == 1 + 36 * t_det + 670 * t_det**2
    assert hs_hb_det.to_list() == [1, 36, 670]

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
    t_ml = hs_cb_ml.grading_var
    assert (
        hs_cb_ml.expr
        == 1
        + t_ml
        + t_ml**2
        + 3 * t_ml**3
        + 3 * t_ml**4
        + 3 * t_ml**5
        + 5 * t_ml**6
    )
    assert hs_hb_ml.to_list() == [1, 2, 7, 12, 26, 50, 90, 154, 243]

    tikz = mq.to_tikz(q_multi_loop)
    assert r"\begin{tikzpicture}" in tikz
    assert "(n0)" in tikz and "(n1)" in tikz
    assert r"\mathrm{Sym}^2(q=2)" in tikz
    assert "(n0) -- (n1)" in tikz
    fig = mq.plot_quiver(
        q_multi_loop, label="algebra", show=False, return_fig=True
    )
    assert isinstance(fig, Figure)
    assert len(fig.axes) == 1
    assert len(fig.axes[0].texts) == 3
    assert len(fig.axes[0].patches) >= 1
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
        ("alg", "expected_rk", "expected_n", "expected_ex"),
        [
            ("G2", 2, 7, 6),
            ("F4", 4, 26, 7),
            ("E6", 6, 27, 6),
            ("E7", 7, 56, 7),
            ("E8", 8, 248, 8),
        ],
    )
    def test_exceptional_node_specs_and_excess(
        self,
        alg: str,
        expected_rk: int,
        expected_n: int,
        expected_ex: int,
    ) -> None:
        """Verify rank, defining dimension, and excess for `G2`..`E8`.

        Args:
            alg (str): Exceptional Lie algebra label.
            expected_rk (int): Expected Cartan rank.
            expected_n (int): Expected fundamental representation dimension.
            expected_ex (int): Expected excess number for `[U(10)]` flavor.
        """
        q = mq.Quiver.from_string(f"[U(10)] - ({alg})")
        d = q.graph.nodes[1]["data"]
        assert d.algebra == alg
        assert d.rank == expected_rk
        assert expected_n == d.N
        assert q.compute_excess()[1] == expected_ex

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
        t = sp.Symbol("t", positive=True)
        expected_casimirs = {
            ("G2", 2): (2, 6),
            ("F4", 4): (2, 6, 8, 12),
            ("E6", 6): (2, 5, 6, 8, 9, 12),
            ("E7", 7): (2, 6, 8, 10, 12, 14, 18),
            ("E8", 8): (2, 8, 12, 14, 18, 20, 24, 30),
        }
        for (alg, rk), degs in expected_casimirs.items():
            expected_pref = sp.prod(1 / (1 - t**d) for d in degs)
            actual_pref = mq.prefactor(
                (0,) * rk, grading_var=t, algebra=alg
            ).expr
            assert sp.simplify(actual_pref - expected_pref) == 0

        g2_fluxes = list(mq.generate_fluxes(2, 2, algebra="G2"))
        assert (0, 0) in g2_fluxes
        assert (1, 0) in g2_fluxes

        f4_fluxes = list(mq.generate_fluxes(4, 1, algebra="F4"))
        assert (0, 0, 0, 0) in f4_fluxes
        assert (1, 1, 0, 0) in f4_fluxes

        # FS(26_F4) = +1: [USp(18)]-(F4) has 18 half-hypers (FS = -1,
        # 2*Delta = 76), [SO(18)]=2=(F4) has 18 full hypers (2*Delta = 184),
        # and odd [SO(18)]-(F4) warns on Frobenius--Schur indicator +1.
        assert (
            local_monopole_dim_2x(
                mq.Quiver.from_string("[USp(18)] - (F4)"), 1, (1, 1, 0, 0)
            )
            == 76
        )
        assert (
            local_monopole_dim_2x(
                mq.Quiver.from_string("[SO(18)] =2= (F4)"), 1, (1, 1, 0, 0)
            )
            == 184
        )
        with pytest.warns(mq.MqtoolsWarning, match="Frobenius--Schur"):
            _ = mq.Quiver.from_string("[SO(18)] - (F4)").coulomb_hs(order=1)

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
        assert (
            mq.local_monopole_dim_2x(q_e8, 1, (0, 0, 0, 0, 0, 0, 0, 1)) == 116
        )
        hs_e8 = q_e8.hilbert_series(branch="coulomb", order=3, as_list=True)
        assert hs_e8 == [1, 0, 0, 0, 1, 0, 0]

        # Balanced [U(3)] gives Delta(m_min) = 3*6 - 16 = 2 so non-zero F_4
        # monopoles actively enter at t^2 and t^3 under S_2 wreathing.
        q_f4_sym = mq.Quiver.from_string("(F4) - [U(3)] - (F4)")
        aut_f4 = mq.get_symmetries(q_f4_sym)
        assert q_f4_sym.coulomb_hs(order=3, as_list=True) == [
            1,
            0,
            0,
            0,
            4,
            0,
            2,
        ]
        assert q_f4_sym.hilbert_series(
            branch="coulomb", group=aut_f4, order=3, as_list=True
        ) == [1, 0, 0, 0, 2, 0, 1]

    def test_weyl_chamber_fluxes_include_minuscule_coweights_for_adjoint_form(
        self,
    ) -> None:
        """Verify `Ad(E6)` and `Ad(E7)` include minuscule coweights (`mf=1`)."""
        f_e6_sc = set(mq.generate_fluxes(6, 1, algebra="E6", global_form="SC"))
        f_e6_ad = set(mq.generate_fluxes(6, 1, algebra="E6", global_form="Ad"))
        assert f_e6_sc == {
            (0, 0, 0, 0, 0, 0),
            (0, 1, 0, 0, 0, 0),
        }
        assert f_e6_ad == {
            (0, 0, 0, 0, 0, 0),
            (0, 1, 0, 0, 0, 0),
            (1, 0, 0, 0, 0, 0),
            (0, 0, 0, 0, 0, 1),
        }
        assert set(mq.generate_fluxes(6, 1, algebra="E6_Ad")) == f_e6_ad

        f_e7_sc = set(mq.generate_fluxes(7, 1, algebra="E7", global_form="SC"))
        f_e7_ad = set(mq.generate_fluxes(7, 1, algebra="E7", global_form="Ad"))
        assert f_e7_sc == {
            (0,) * 7,
            (1, 0, 0, 0, 0, 0, 0),
        }
        assert f_e7_ad == {
            (0,) * 7,
            (1, 0, 0, 0, 0, 0, 0),
            (0, 1, 0, 0, 0, 0, 0),
            (0, 0, 0, 0, 0, 0, 1),
        }
        assert set(mq.generate_fluxes(7, 1, algebra="E7_Ad")) == f_e7_ad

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

        # Minuscule omega_7^v in P^v(E7) \ Q^v(E7) has Delta = 27 on 2 adjoints
        q_e7_sc_2adj = mq.Quiver(
            [mq.QuiverNode(rank=7, algebra="E7", global_form="SC")],
            [(0, 0, (2, 1, "adjoint"))],
        )
        q_e7_ad_2adj = mq.Quiver(
            [mq.QuiverNode(rank=7, algebra="E7", global_form="Ad")],
            [(0, 0, (2, 1, "adjoint"))],
        )
        hs_e7_sc = q_e7_sc_2adj.coulomb_hs(order=27, as_list=True, max_flux=1)
        hs_e7_ad = q_e7_ad_2adj.coulomb_hs(order=27, as_list=True, max_flux=1)
        assert hs_e7_sc[54] == 0 and hs_e7_ad[54] == 1

        q_e7_ad_asym = mq.Quiver(
            [mq.QuiverNode(rank=7, algebra="E7", global_form="Ad")],
            [(0, 0, (1, 1, "antisymmetric"))],
        )
        hs_e7 = q_e7_ad_asym.coulomb_hs(
            order=2, as_list=True, max_flux=1, warn=False
        )
        assert hs_e7 == [1, 0, 0, 0, 1]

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
            order=2, as_list=True, max_flux=1, warn=False
        )
        assert hs_e7_nsl == [1, 0, 0, 0, 2]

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
    expected_hb_fc = [1, 4, 13, 32, 70, 136, 246, 416, 671]
    assert hs_h_un.to_list(order=4) == expected_hb_fc
    assert hs_h_ref.unrefine().to_list(order=4) == expected_hb_fc

    hs_w_c = q.wreathed_hs(
        branch="coulomb",
        group="S2",
        order=2,
        decoupling_node=False,
        ungauge_mode="standard",
        refined=False,
    )
    assert hs_w_c.to_list(order=2) == [1, 3, 11]

    q_sym_u2 = mq.Quiver(
        ["U(1)", "U(2)", "U(1)", "[U(2)]"],
        [(0, 1, 1), (1, 2, 1), (1, 3, 1)],
    )
    assert q_sym_u2.wreathed_hs(
        branch="coulomb",
        generators=[[(0, 2)]],
        order=2,
        decoupling_node=1,
        ungauge_mode="standard",
    ).to_list(order=2) == [1, 6, 29]
    assert q_sym_u2.wreathed_hs(
        branch="coulomb",
        generators=[[(0, 2)]],
        order=2,
        decoupling_node=1,
        ungauge_mode="fixed-charge",
    ).to_list(order=2) == [1, 9, 46]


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
    assert hs_wc.to_list(order=2) == [1, 0, 8]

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
    assert hs_h_un.to_list(order=4) == [1, 15, 84, 300, 825]
    assert hs_h_ref.unrefine().to_list(order=4) == [1, 15, 84, 300, 825]

    hs_wh = q_h.wreathed_hs(
        branch="higgs",
        group=[[(0, 1), (2, 3)]],
        order=4,
        lattice_constraints=lc_h,
        refined=False,
    )
    # Z_2-wreathed SQED_4 ~= O^+(2)-[USp(4)] (arXiv:2007.04667)
    assert hs_wh.to_list(order=4) == [1, 10, 49, 165, 440]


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
    assert hs_u1cube_w.to_list(order=2) == [1, 0, 5, 10, 18]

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
    assert hs_ab_c_un.to_list(order=2) == [1, 2, 9]
    assert hs_ab_c_ref.unrefine().to_list(order=2) == [1, 2, 9]

    hs_ab_h_ref = q_ab.higgs_hs(order=4, refined=True)
    hs_ab_h_un = q_ab.higgs_hs(order=4, refined=False)
    expected_ab_h = [1, 0, 10, 16, 52, 112, 244, 448, 877]
    assert hs_ab_h_un.to_list(order=4) == expected_ab_h
    assert hs_ab_h_ref.unrefine().to_list(order=4) == expected_ab_h

    hs_ab_wh = q_ab.wreathed_hs(
        branch="higgs", group=[[(0, 1)]], order=4, refined=False
    )
    assert hs_ab_wh.to_list(order=4) == [1, 0, 7, 12, 32, 68, 145, 256, 491]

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
    assert q_exc.is_good is True
    assert q_exc.compute_excess() == {0: 2, 1: 53}
    hs_exc = q_exc.coulomb_hs(order=2, refined=False, as_list=True, warn=False)
    assert hs_exc == [1, 0, 0, 0, 2]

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
    assert hs_diag_w.to_list(order=2) == [1, 4, 25]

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
    assert q_add.excess == q_str.excess == {0: 2}
    assert (
        q_add.coulomb_hs(
            order=3, decoupling_node=False, refined=False
        ).to_list(order=3)
        == q_str.coulomb_hs(
            order=3, decoupling_node=False, refined=False
        ).to_list(order=3)
        == [1, 1, 5, 8]
    )
    assert (
        q_add.higgs_hs(order=4, refined=False).to_list(order=4)
        == q_str.higgs_hs(order=4, refined=False).to_list(order=4)
        == [1, 0, 19, 24, 173, 328, 1162, 2312, 6130]
    )

    q_su2 = mq.Quiver("(SU(2))")
    q_su2.add_matter(0, rep="sym", count=1, traceless=True)
    q_su2.add_matter(0, rep="fund", count=2)
    assert q_su2.graph.edges[0, 0]["weight"] == (1, 1, "symmetric", True)

    with pytest.raises(KeyError, match="99"):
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


def test_exceptional_roots_weights_and_levi_casimir_degrees() -> None:
    """Verify exceptional root, fundamental weight, and Levi degree tables."""
    assert cb_utils._exceptional_pos_roots("G2", ()) == ()
    root_counts = {"G2": 6, "F4": 24, "E6": 36, "E7": 63, "E8": 120}
    ranks = {"G2": 2, "F4": 4, "E6": 6, "E7": 7, "E8": 8}
    fund_dims = {"G2": 7, "F4": 26, "E6": 27, "E7": 56, "E8": 248}
    row_lens = {"G2": 3, "F4": 13, "E6": 27, "E7": 28, "E8": 124}

    for alg, rk in ranks.items():
        unit_m = (2,) * rk
        assert len(cb_utils._exceptional_pos_roots(alg, unit_m)) == (
            root_counts[alg]
        )
        assert len(cb_utils._exceptional_numba_flux_row(alg, ())) == (
            row_lens[alg]
        )
        full_w = cb_utils._exceptional_full_fund_weights(alg, unit_m)
        assert len(full_w) == fund_dims[alg]
        assert sum(full_w) == 0

    assert cb_utils._exceptional_numba_flux_row("U", (3, -1)) == (3, -1)
    assert cb_utils._exceptional_full_fund_weights("U", (3, -1)) == (3, -1)

    e6_min = (1, 0, 0, 0, 0, 0)
    e7_min = (0, 0, 0, 0, 0, 0, 1)
    row_e6_sc = cb_utils._exceptional_numba_flux_row("E6", e6_min, scaled=True)
    row_e6_ex = cb_utils._exceptional_flux_row_exact("E6", e6_min)
    assert all(
        sp.Rational(s, 3) == r
        for s, r in zip(row_e6_sc, row_e6_ex, strict=True)
    )
    assert any(not isinstance(r, int) for r in row_e6_ex)

    row_e7_sc = cb_utils._exceptional_numba_flux_row("E7", e7_min, scaled=True)
    row_e7_ex = cb_utils._exceptional_flux_row_exact("E7", e7_min)
    assert all(
        sp.Rational(s, 2) == r
        for s, r in zip(row_e7_sc, row_e7_ex, strict=True)
    )
    assert cb_utils._exceptional_flux_row_exact("E6", ()) == (0,) * 27
    assert cb_utils._exceptional_flux_row_exact("E7", ()) == (0,) * 28

    assert cb_utils._exceptional_full_fund_weights_scaled("E6", ()) == (
        (0,) * 27,
        3,
    )
    assert cb_utils._exceptional_full_fund_weights_scaled("E7", ()) == (
        (0,) * 56,
        2,
    )

    half = sp.Rational(1, 2)
    for alg, rk in (("G2", 2), ("F4", 4), ("E8", 8)):
        m_rat = (half,) * rk
        w_sc, den = cb_utils._exceptional_full_fund_weights_scaled(alg, m_rat)
        assert den == 1
        assert len(w_sc) == fund_dims[alg]
        assert sp.simplify(sum(w_sc)) == 0
        row_rat = cb_utils._exceptional_flux_row_exact(alg, m_rat)
        assert len(row_rat) == row_lens[alg]

    assert cb_utils._exceptional_full_fund_weights_scaled("U", (half,)) == (
        (half,),
        1,
    )
    assert cb_utils._exceptional_flux_row_exact("U", (half,)) == (half,)
    assert len(cb_utils._exceptional_flux_row_exact("E6", (half,) * 6)) == 27

    assert _exceptional_casimir_degrees("G2", (1,)) == (2, 6)
    assert _exceptional_casimir_degrees("G2", (0, 2)) == (1, 2)
    assert _exceptional_casimir_degrees("G2", (2, 2)) == (1, 2)
    assert _exceptional_casimir_degrees("G2", (2, 1)) == (1, 1)
    assert _exceptional_casimir_degrees("F4", (1, 0)) == (2, 6, 8, 12)
    assert _exceptional_casimir_degrees("F4", (2, 1, 1, 0)) == (1, 2, 2, 3)
    assert _exceptional_casimir_degrees("F4", (2, 2, 0, 0)) == (1, 2, 4, 6)
    assert _exceptional_casimir_degrees("E6", (1, 0)) == (2, 5, 6, 8, 9, 12)
    assert _exceptional_casimir_degrees("E6", (1, 0, 0, 0, 0, 1)) == (
        1,
        1,
        2,
        4,
        4,
        6,
    )
    assert _exceptional_casimir_degrees("E7", (0, 0, 0, 0, 0, 0, 1)) == (
        1,
        2,
        5,
        6,
        8,
        9,
        12,
    )
    assert _exceptional_casimir_degrees("E8", (0, 0, 0, 0, 0, 0, 0, 1)) == (
        1,
        2,
        6,
        8,
        10,
        12,
        14,
        18,
    )
    assert _exceptional_casimir_degrees("E8", (1,) * 8) == (1,) * 8

    assert cb_utils._flux_int_sum(()) == 0
    assert cb_utils._flux_int_sum((2, -1), is_doubled=False) == 1
    assert cb_utils._flux_int_sum((4, -2), is_doubled=True) == 1
    assert (
        cb_utils._flux_int_sum((3, 1), is_doubled=True, is_shifted=True) == 1
    )


def test_exceptional_ad_dirac_quantization_guards() -> None:
    """Verify `Ad(E6)` and `Ad(E7)` center-charge Dirac quantization checks."""
    cb_utils._validate_exceptional_ad_dirac_quantization(object())

    n_e6_ad = mq.QuiverNode(rank=6, algebra="E6", global_form="Ad")
    n_e7_ad = mq.QuiverNode(rank=7, algebra="E7", global_form="Ad")
    n_flav0 = mq.QuiverNode(
        rank=0, N=0, algebra="SO", global_form="O", is_flavor=True
    )
    n_u1_fl = mq.QuiverNode(N=1, algebra="U", is_flavor=True)

    q_e6_ok = mq.Quiver(
        [n_e6_ad, n_flav0, n_u1_fl],
        [
            (0, 0, (1, 1, "adjoint")),
            (0, 0, (1, 3, "fundamental")),
            (0, 1, 1),
            (0, 2, (1, 3, 1)),
        ],
        hyperedges=[
            {"nodes": (0, 2), "multiplicity": 1, "charges": (3, 1)},
            {
                "nodes": (0, 2),
                "multiplicity": 1,
                "charges": (1, 1),
                "reps": ("adjoint", "fundamental"),
            },
        ],
    )
    assert q_e6_ok.coulomb_hs(
        order=2, max_flux=1, as_list=True, warn=False
    ) == [1, 0, 0, 0, 1]
    q_e6_ok.graph.graph["hyperedges"].append(
        {"nodes": (0, 2), "multiplicity": 0, "charges": (1, 1)}
    )
    cb_utils._validate_exceptional_ad_dirac_quantization(q_e6_ok)

    for bad_rep in (
        "fundamental",
        "antifundamental",
        "symmetric",
        "antisymmetric",
    ):
        q_e6_sl = mq.Quiver([n_e6_ad], [(0, 0, (1, 1, bad_rep))])
        with pytest.raises(
            ValueError, match=r"Dirac quantization violated.*Ad\(E6\)"
        ):
            q_e6_sl.coulomb_hs(order=1)

    q_e6_he = mq.Quiver(
        [n_e6_ad, n_u1_fl],
        [],
        hyperedges=[{"nodes": (0, 1), "multiplicity": 1, "charges": (1, 1)}],
    )
    with pytest.raises(
        ValueError, match=r"Dirac quantization violated.*Ad\(E6\).*hyperedge"
    ):
        q_e6_he.coulomb_hs(order=1)

    q_e7_ok = mq.Quiver(
        [n_e7_ad, n_flav0, n_u1_fl],
        [
            (0, 0, (1, 1, "antisymmetric")),
            (0, 0, (1, 2, "fundamental")),
            (0, 1, 1),
            (0, 2, (1, 2, 1)),
        ],
        hyperedges=[
            {"nodes": (0, 2), "multiplicity": 1, "charges": (2, 1)},
        ],
    )
    assert q_e7_ok.coulomb_hs(
        order=2, max_flux=1, as_list=True, warn=False
    ) == [1, 0, 0, 0, 1]
    q_e7_ok.graph.graph["hyperedges"].append(
        {"nodes": (0, 2), "multiplicity": 0, "charges": (1, 1)}
    )
    cb_utils._validate_exceptional_ad_dirac_quantization(q_e7_ok)

    q_e7_sl = mq.Quiver([n_e7_ad], [(0, 0, (1, 1, "fundamental"))])
    with pytest.raises(
        ValueError, match=r"Dirac quantization violated.*Ad\(E7\).*self-loop"
    ):
        q_e7_sl.coulomb_hs(order=1)

    q_e7_edge = mq.Quiver([n_e7_ad, n_u1_fl], [(0, 1, 1)])
    with pytest.raises(
        ValueError, match=r"Dirac quantization violated.*Ad\(E7\).*edge"
    ):
        q_e7_edge.coulomb_hs(order=1)

    q_e7_he = mq.Quiver(
        [n_e7_ad, n_u1_fl],
        [],
        hyperedges=[{"nodes": (0, 1), "multiplicity": 1, "charges": (1, 1)}],
    )
    with pytest.raises(
        ValueError, match=r"Dirac quantization violated.*Ad\(E7\).*hyperedge"
    ):
        q_e7_he.coulomb_hs(order=1)


def test_casimir_prefactor_and_series_2x_parity() -> None:
    """Verify rational `prefactor` matches `prefactor_series_2x`."""
    cb_utils._clear_coulomb_caches()
    assert cb_utils._cached_prefactor_series_2x((2,), -1) == ()

    t = sp.Symbol("t")
    u_sym = sp.Symbol("u")
    assert cb_utils.prefactor(0).expr == 1 / (1 - t)
    assert cb_utils.prefactor(0, grading_var="u").expr == 1 / (1 - u_sym)
    assert cb_utils.prefactor(0, grading_var=u_sym).expr == 1 / (1 - u_sym)
    assert cb_utils.prefactor_series_2x(0, 4) == {0: 1, 2: 1, 4: 1}

    cases: list[
        tuple[tuple[int, ...], str, int | None, str | None, int, sp.Expr]
    ] = [
        ((0, 0), "U", None, None, 0, 1 / ((1 - t) * (1 - t**2))),
        ((1, 0), "U", None, None, 0, 1 / (1 - t) ** 2),
        ((0, 0, 0), "SU", 3, None, 0, 1 / ((1 - t**2) * (1 - t**3))),
        ((1, 0, -1), "SU", 3, None, 0, 1 / (1 - t) ** 2),
        ((0, 0), "USp", 4, None, 0, 1 / ((1 - t**2) * (1 - t**4))),
        ((1, 0), "USp", 4, None, 0, 1 / ((1 - t) * (1 - t**2))),
        ((2,), "SO", 2, None, 0, 1 / (1 - t)),
        ((1, 0), "SO", 5, None, 0, 1 / ((1 - t) * (1 - t**2))),
        ((1, 0), "SO", 4, None, 0, 1 / (1 - t) ** 2),
        ((1, 0, 0), "SO", 6, None, 0, 1 / ((1 - t) * (1 - t**2) ** 2)),
        ((1, 0), "O+", 4, None, 0, 1 / ((1 - t) * (1 - t**2))),
        ((1, 0), "O+", 4, None, 1, t / ((1 - t) * (1 - t**2))),
        ((1, 2), "SO", 4, "O-", 1, 1 / (1 - t) ** 2),
        ((1, 0), "SO", 5, "O-", 1, sp.Integer(0)),
        ((0, 0), "G2", 7, None, 0, 1 / ((1 - t**2) * (1 - t**6))),
        ((1, 0), "G2", 7, None, 0, 1 / ((1 - t) * (1 - t**2))),
    ]
    for m_vec, alg, n_val, gf, eta, exp_rat in cases:
        rat_sr = cb_utils.prefactor(
            m_vec,
            grading_var=t,
            algebra=alg,
            N=n_val,
            global_form=gf,
            parity_eta=eta,
        )
        assert sp.simplify(rat_sr.expr - exp_rat) == 0
        s2_dict = cb_utils.prefactor_series_2x(
            m_vec,
            8,
            algebra=alg,
            N=n_val,
            global_form=gf,
            parity_eta=eta,
        )
        poly_from_s2 = sum(
            (c * (t ** (e2 // 2)) for e2, c in s2_dict.items()),
            sp.Integer(0),
        )
        taylor = sp.series(rat_sr.expr, t, 0, 5).removeO()
        assert sp.expand(taylor - poly_from_s2) == 0

    assert (
        cb_utils.prefactor_series_2x(
            (1, 0), 0, algebra="O+", N=4, parity_eta=1
        )
        == {}
    )


def test_node_rep_weights_2x_and_hyperedge_d2_contributions() -> None:
    """Verify `_get_node_rep_weights_2x` and `_hyperedge_d2_contribution_2x`."""
    n_fl = mq.QuiverNode(N=3, algebra="U", is_flavor=True)
    assert cb_utils._get_node_rep_weights_2x((2, 0, -2), n_fl) == (0, 0, 0)

    n_u3 = mq.QuiverNode(N=3, algebra="U")
    n_su3 = mq.QuiverNode(N=3, algebra="SU")
    assert cb_utils._get_node_rep_weights_2x((2, 0, -2), n_u3, q=0) == (
        0,
        0,
        0,
    )
    assert cb_utils._get_node_rep_weights_2x(
        (2, 0, -2), n_u3, "fundamental", 2
    ) == (4, 0, -4)
    assert cb_utils._get_node_rep_weights_2x(
        (2, 0, -2), n_u3, "antifundamental", 2
    ) == (-4, 0, 4)
    assert cb_utils._get_node_rep_weights_2x(
        (2, 2, 0), n_u3, "determinant", 3
    ) == (12,)
    assert sorted(
        cb_utils._get_node_rep_weights_2x((2, 0, -2), n_u3, "adjoint")
    ) == [-4, -2, -2, 0, 0, 0, 2, 2, 4]
    assert sorted(
        cb_utils._get_node_rep_weights_2x((2, 0, -2), n_su3, "adjoint")
    ) == [-4, -2, -2, 0, 0, 2, 2, 4]
    assert sorted(
        cb_utils._get_node_rep_weights_2x((2, 0, -2), n_u3, "antisymmetric")
    ) == [-2, 0, 2]
    assert sorted(
        cb_utils._get_node_rep_weights_2x((2, 0, -2), n_u3, "symmetric")
    ) == [-4, -2, 0, 0, 2, 4]

    n_usp4 = mq.QuiverNode(rank=2, algebra="USp")
    assert sorted(
        cb_utils._get_node_rep_weights_2x((2, 1), n_usp4, "fundamental")
    ) == [-2, -1, 1, 2]
    assert sorted(
        cb_utils._get_node_rep_weights_2x((2, 1), n_usp4, "adjoint")
    ) == [-4, -3, -2, -1, 0, 0, 1, 2, 3, 4]
    assert sorted(
        cb_utils._get_node_rep_weights_2x((2, 1), n_usp4, "symmetric")
    ) == [-4, -3, -2, -1, 0, 0, 1, 2, 3, 4]
    assert sorted(
        cb_utils._get_node_rep_weights_2x((2, 1), n_usp4, "antisymmetric")
    ) == [-3, -1, 0, 0, 1, 3]
    assert cb_utils._get_node_rep_weights_2x(
        (2, 1), n_usp4, "determinant"
    ) == (0,)

    n_so5 = mq.QuiverNode(N=5, algebra="SO")
    n_op4 = mq.QuiverNode.from_str("O+(4)")
    assert sorted(
        cb_utils._get_node_rep_weights_2x((2, 1), n_so5, "fundamental")
    ) == [-2, -1, 0, 1, 2]
    assert sorted(
        cb_utils._get_node_rep_weights_2x((2, 1), n_so5, "adjoint")
    ) == [-3, -2, -1, -1, 0, 0, 1, 1, 2, 3]
    assert sorted(
        cb_utils._get_node_rep_weights_2x((2, 1), n_so5, "symmetric")
    ) == [-4, -3, -2, -2, -1, -1, 0, 0, 0, 1, 1, 2, 2, 3, 4]
    assert cb_utils._get_node_rep_weights_2x((2, 1), n_op4, "determinant") == (
        0,
    )

    n_g2 = mq.QuiverNode(rank=2, algebra="G2")
    assert sorted(
        cb_utils._get_node_rep_weights_2x((2, 0), n_g2, "adjoint")
    ) == [-4, -2, -2, -2, -2, 0, 0, 0, 0, 2, 2, 2, 2, 4]
    assert sorted(
        cb_utils._get_node_rep_weights_2x((2, 0), n_g2, "fundamental")
    ) == [-2, -2, 0, 0, 0, 2, 2]
    assert sorted(
        cb_utils._get_node_rep_weights_2x((2, 0), n_g2, "antifundamental")
    ) == [-2, -2, 0, 0, 0, 2, 2]
    assert sorted(
        cb_utils._get_node_rep_weights_2x((2, 0), n_g2, "antisymmetric")
    ) == [-4] + [-2] * 6 + [0] * 7 + [2] * 6 + [4]
    assert sorted(
        cb_utils._get_node_rep_weights_2x((2, 0), n_g2, "symmetric")
    ) == [-4] * 3 + [-2] * 6 + [0] * 10 + [2] * 6 + [4] * 3
    assert cb_utils._get_node_rep_weights_2x((2, 0), n_g2, "determinant") == (
        0,
    )

    n_e6_ad = mq.QuiverNode(rank=6, algebra="E6", global_form="Ad")
    w_e6_frac = cb_utils._get_node_rep_weights_2x(
        (2, 0, 0, 0, 0, 0), n_e6_ad, "fundamental", 1
    )
    assert any(isinstance(x, sp.Rational) for x in w_e6_frac)
    w_e6_int = cb_utils._get_node_rep_weights_2x(
        (2, 0, 0, 0, 0, 0), n_e6_ad, "fundamental", 3
    )
    assert all(isinstance(x, int) for x in w_e6_int)
    w_e6_sym = cb_utils._get_node_rep_weights_2x(
        (sp.Rational(1, 2),) * 6, n_e6_ad, "fundamental", 1
    )
    assert len(w_e6_sym) == 27

    q4 = mq.Quiver(["U(1)", "U(1)", "U(1)", "U(1)", "[U(2)]"], [])
    fmap = {4: True}
    assert (
        cb_utils._hyperedge_d2_contribution_2x(
            {"nodes": (0, 1), "multiplicity": 0}, {0: (2,), 1: (2,)}, q4, fmap
        )
        == 0
    )
    assert (
        cb_utils._hyperedge_d2_contribution_2x(
            {"nodes": (0, 99), "multiplicity": 1}, {0: (2,)}, q4, fmap
        )
        == 0
    )
    assert (
        cb_utils._hyperedge_d2_contribution_2x(
            {"nodes": (4,), "multiplicity": 1}, {}, q4, fmap
        )
        == 0
    )
    assert (
        cb_utils._hyperedge_d2_contribution_2x(
            {"nodes": (0, 4), "multiplicity": 1}, {0: (2,)}, q4, fmap
        )
        == 2
    )
    assert (
        cb_utils._hyperedge_d2_contribution_2x(
            {"nodes": (0, 1, 2, 3), "multiplicity": 1, "matter": "full"},
            {0: (2,), 1: (2,), 2: (0,), 3: (-2,)},
            q4,
            fmap,
        )
        == 1
    )

    q_ad = mq.Quiver([n_e6_ad, n_fl], [])
    with pytest.raises(ValueError, match="Dirac quantization violated"):
        cb_utils._hyperedge_d2_contribution_2x(
            {"nodes": (0, 1), "multiplicity": 1},
            {0: (2, 0, 0, 0, 0, 0)},
            q_ad,
            {1: True},
        )


def test_monopole_dimension_primitives_and_edge_mixing() -> None:
    """Verify `delta_contribution`, `local_monopole_dim_2x`, `mixing_dim_2x`."""
    q_u1 = mq.Quiver("1-[3]")
    assert delta_contribution(q_u1, [1]) == sp.Rational(3, 2)
    assert delta_contribution(q_u1, {0: 1.0}, as_exponent=True) == 1.5
    assert delta_contribution(q_u1, {0: 2}, as_exponent=True) == 3
    t = sp.Symbol("t", positive=True)
    assert delta_contribution(q_u1, {0: 2}, grading_var="t").expr == t**3
    assert delta_contribution(q_u1, {0: 2}, grading_var=t).expr == t**3

    with pytest.raises(TypeError, match="bool"):
        delta_contribution(q_u1, {0: True})
    with pytest.raises(TypeError, match="bool"):
        delta_contribution(q_u1, {0: (True,)})

    q_u2_zero = mq.Quiver("2-[4]")
    assert delta_contribution(q_u2_zero, {0: 0}, as_exponent=True) == 0
    assert local_monopole_dim_2x(q_u2_zero, 0, 0) == 0
    assert local_monopole_dim_2x(q_u1, 0, 2) == 6

    with pytest.raises(ValueError, match="valid node index"):
        local_monopole_dim_2x(q_u1, True, (0,))
    with pytest.raises(ValueError, match="valid node index"):
        local_monopole_dim_2x(q_u1, "0", (0,))
    with pytest.raises(TypeError, match="bool"):
        local_monopole_dim_2x(q_u1, 0, True)
    with pytest.raises(TypeError, match="bool"):
        local_monopole_dim_2x(q_u1, 0, (True,))

    expected_g2_2x = {
        "fundamental": -20,
        "antifundamental": -20,
        "symmetric": 36,
        "antisymmetric": 12,
        "adjoint": 0,
    }
    for rep, exp_2x in expected_g2_2x.items():
        q_g2_sl = mq.Quiver(["G2"], [(0, 0, (1, 1, rep))])
        assert local_monopole_dim_2x(q_g2_sl, 0, (2, 1)) == exp_2x
        assert delta_contribution(q_g2_sl, {0: (2, 1)}) == sp.Rational(
            exp_2x, 2
        )

    for alg_lbl, m_test, rep, exp_sl_2x in (
        ("U(2)", (2, -1), "fundamental", -3),
        ("SO(4)", (2, 1), "fundamental", -2),
        ("SO(4)", (2, 1), "symmetric", 12),
        ("SO(3)", (2,), "adjoint", 0),
    ):
        q_sl = mq.Quiver([alg_lbl], [(0, 0, (1, 1, rep))])
        assert local_monopole_dim_2x(q_sl, 0, m_test) == exp_sl_2x
        assert (
            int(2 * delta_contribution(q_sl, {0: m_test})) == exp_sl_2x
        )

    q_zero_ch = mq.Quiver(["U(1)", "[U(2)]"], [(0, 0, 0), (0, 1, 1)])
    assert local_monopole_dim_2x(q_zero_ch, 0, (1,)) == 2

    e6_bad_m = (1, 0, 0, 0, 0, 0)
    for rep in ("fundamental", "symmetric", "antisymmetric"):
        q_e6_rep = mq.Quiver(["E6"], [(0, 0, (1, 1, rep))])
        with pytest.raises(ValueError, match="Dirac quantization violated"):
            local_monopole_dim_2x(q_e6_rep, 0, e6_bad_m)

    q_e6_fl = mq.Quiver(["E6", "[U(2)]"], [(0, 1, 1)])
    with pytest.raises(ValueError, match="Dirac quantization violated"):
        local_monopole_dim_2x(q_e6_fl, 0, e6_bad_m)
    q_e6_fl0 = mq.Quiver(["E6", "[U(2)]"], [(0, 1, 0)])
    assert local_monopole_dim_2x(q_e6_fl0, 0, (0,) * 6) == 0

    q_e6_gg = mq.Quiver(["E6", "U(1)"], [(0, 1, 1)])
    with pytest.raises(ValueError, match="Dirac quantization violated"):
        local_monopole_dim_2x(q_e6_gg, 0, e6_bad_m)

    q_loc_he = mq.Quiver(
        ["U(2)", "[U(2)]", "[U(1)]"],
        [],
        hyperedges=[{"nodes": (0, 1, 2), "multiplicity": 1}],
    )
    q_loc_he.graph.graph["hyperedges"].extend(
        [
            {"nodes": (0, 1), "multiplicity": 0},
            {"nodes": (1, 2), "multiplicity": 1},
            {"nodes": (0, 99), "multiplicity": 1},
        ]
    )
    assert local_monopole_dim_2x(q_loc_he, 0, (2, -1)) == int(
        2 * delta_contribution(q_loc_he, {0: (2, -1)})
    )

    q_so_odd = mq.Quiver(["SO(3)", "SO(5)"], [(0, 1, 1)])
    m0_so, m1_so = (2,), (3, 1)
    tot_so = int(2 * delta_contribution(q_so_odd, {0: m0_so, 1: m1_so}))
    loc_so = local_monopole_dim_2x(q_so_odd, 0, m0_so) + local_monopole_dim_2x(
        q_so_odd, 1, m1_so
    )
    mix_so_q = mq.mixing_dim_2x(q_so_odd, 0, 1, m0_so, m1_so)
    mix_so_s = mq.mixing_dim_2x(
        2, (3.0, 1), u_algebra="SO", u_N=3, v_algebra="SO", v_N=5
    )
    assert mix_so_q == mix_so_s == tot_so - loc_so
    assert mq.mixing_dim_2x(q_so_odd, 0, 1, 0, 0.0, 2) == 0
    assert mq.mixing_dim_2x(q_so_odd, 0, 0, m0_so, m0_so) == 0

    assert mq.mixing_dim_2x(
        (1,), (0,) * 6, u_algebra="U", v_algebra="E6"
    ) == 27
    assert mq.mixing_dim_2x(
        sp.Rational(1, 2), 0, u_algebra="U", v_algebra="U"
    ) == sp.Rational(1, 2)
    assert mq.mixing_dim_2x(
        (sp.Rational(1, 2),), (0,), u_algebra="U", v_algebra="U"
    ) == sp.Rational(1, 2)

    with pytest.raises(TypeError, match="bool"):
        mq.mixing_dim_2x(True, (1,))
    with pytest.raises(TypeError, match="bool"):
        mq.mixing_dim_2x((True,), (1,))
    with pytest.raises(TypeError, match="Quiver form expects"):
        mq.mixing_dim_2x(q_so_odd, 0)
    with pytest.raises(TypeError, match="unexpected positional"):
        mq.mixing_dim_2x((1,), (1,), 1, "extra")

    for alg_lbl, alg_key, n_v, m_v, exp_vec_2x in (
        ("U(3)", "U", 3, (2, 0, -1), 12),
        ("SU(3)", "SU", 3, (1, 0, -1), 8),
        ("SO(4)", "SO", 4, (2, 1), 8),
        ("SO(5)", "SO", 5, (2, 1), 14),
        ("USp(4)", "USp", 4, (2, 1), 20),
        ("G2", "G2", 7, (2, 1), 32),
    ):
        q_pure = mq.Quiver([alg_lbl], [])
        assert cb_utils._get_vector_dim_2x(m_v, alg_key, n_v) == exp_vec_2x
        assert int(-2 * delta_contribution(q_pure, {0: m_v})) == exp_vec_2x


def test_flux_algebra_normalization_generation_and_counting() -> None:
    """Verify algebra normalization and Weyl-chamber flux generation/counts."""
    norm = cb_utils._normalize_flux_primitive_algebra
    assert norm("E6_Ad") == ("E6", None, "Ad", None)
    assert norm("E7_Ad") == ("E7", None, "Ad", None)
    assert norm("Spin", N=6) == ("SO", 6, "Spin", None)
    assert norm("O", N=4) == ("SO", 4, "O+", None)
    assert norm("Pin", N=4) == ("SO", 4, "Pin+", None)
    assert norm("O-", N=4) == ("SO", 4, "O-", None)
    assert norm("usp", rank=2) == ("USp", None, None, 2)
    assert norm("Custom") == ("Custom", None, None, None)
    assert norm("SO", N=4, global_form="O") == ("SO", 4, "O+", None)
    assert norm("SO", N=4, global_form="Pin") == ("SO", 4, "Pin+", None)

    su3_fluxes = list(mq.generate_fluxes(2, 1, algebra="SU"))
    assert (1, 0, -1) in su3_fluxes and (0, 0, 0) in su3_fluxes
    su2_half = list(mq.generate_fluxes(1, 1, algebra="SU", half_integer=True))
    assert su2_half == [(sp.Rational(1, 2), sp.Rational(-1, 2))]

    gen = _generate_weyl_chamber_fluxes
    cnt = cb_utils._count_weyl_chamber_fluxes
    assert gen("U", 0, 1, half_integer=False) == [()]
    assert gen("U", 0, 1, half_integer=True) == []
    assert gen("U", 0, 1, half_integer=True, doubled_even=True) == [()]
    assert cnt("U", 0, 1, half_integer=True) == 0
    assert cnt("U", 2, -1) == 0
    assert gen("U", 2, -1) == []
    assert gen("U", 2, -1, half_integer=True, doubled_even=True) == []
    assert gen("U", 2, 0, half_integer=True) == []
    assert gen("U", 2, 1, half_integer=True, fix_last_zero=True) == []
    assert gen("G2", 2, 1, half_integer=True) == []
    assert gen("G2", 2, -1) == []

    grid_specs = [
        ("U", 1, 2, False, None, True, False, None, False, 1),
        ("U", 3, 2, False, None, True, False, None, False, 6),
        ("U", 2, 2, False, None, False, False, None, True, 5),
        ("SU", 1, 1, False, 1, False, False, None, False, 1),
        ("SU", 3, 1, True, 3, False, False, None, False, 0),
        ("SU", 4, 2, True, 4, False, False, None, False, 5),
        ("SU", 3, 2, False, 3, True, False, None, False, 1),
        ("USp", 1, 2, False, 2, True, False, None, False, 1),
        ("USp", 2, 2, False, 4, True, False, None, False, 3),
        ("USp", 2, 2, False, 4, False, False, None, False, 6),
        ("SO", 1, 2, False, 2, False, False, None, False, 5),
        ("SO", 1, 2, False, 2, True, False, None, False, 1),
        ("SO", 2, 2, False, 4, False, False, None, False, 9),
        ("SO", 2, 2, False, 4, True, False, None, False, 3),
        ("SO", 2, 2, False, 5, False, False, None, False, 6),
        ("O+", 2, 2, False, 4, False, False, "O+", False, 6),
        ("SO", 2, 1, True, 4, False, True, "Spin", False, 3),
        ("SO", 2, 1, True, 4, False, False, "Spin", False, 1),
        ("SO", 2, 1, True, 4, False, False, "Pin+", False, 1),
        ("G2", 2, 2, False, 7, False, False, None, False, 6),
        ("G2", 2, 2, False, 7, True, False, None, False, 3),
        ("F4", 4, 1, True, 26, True, True, None, True, 2),
        ("E6", 6, 1, False, 27, True, False, "Ad", False, 3),
        ("E7", 7, 1, False, 56, True, False, "Ad", False, 3),
        ("E8", 8, 2, False, 248, True, False, None, False, 2),
        ("Custom", 2, 1, False, None, True, False, None, False, 2),
        ("Custom", 2, 1, False, None, False, False, None, False, 6),
    ]
    for alg, fl, mf, hi, nv, flz, de, gf, faz, exp_cnt in grid_specs:
        tuples = gen(
            algebra=alg,
            flux_len=fl,
            mf_u=mf,
            half_integer=hi,
            n_val=nv,
            fix_last_zero=flz,
            doubled_even=de,
            global_form=gf,
            fix_any_zero=faz,
        )
        counted = cnt(
            algebra=alg,
            flux_len=fl,
            mf_u=mf,
            half_integer=hi,
            n_val=nv,
            fix_last_zero=flz,
            doubled_even=de,
            global_form=gf,
            fix_any_zero=faz,
        )
        assert len(tuples) == counted == exp_cnt, (
            alg,
            fl,
            mf,
            hi,
            nv,
            flz,
            de,
            gf,
            faz,
        )


def test_polynomial_truncation_fast_and_expanded_paths() -> None:
    """Verify `_truncate_poly` on fast monomial and expanded expressions."""
    t = sp.Symbol("t", positive=True)
    x = sp.Symbol("x", positive=True)
    trunc = cb_utils._truncate_poly

    assert trunc(sp.Integer(0), t, 3) == 0
    assert trunc(sp.Integer(5) + x, t, -1) == 0
    assert trunc(sp.Integer(5) + x, t, 0) == 5 + x

    fast_expr = (
        2
        + 3 * x * t
        + 4 * t ** sp.Rational(3, 2)
        + 5 * t**2
        + 7 * t**3
        + t ** (-1)
    )
    assert (
        sp.expand(
            trunc(fast_expr, t, 2)
            - (2 + 3 * x * t + 4 * t ** sp.Rational(3, 2) + 5 * t**2)
        )
        == 0
    )

    prod_expr = (1 + x * t) * (1 + sp.sqrt(t) + t**3)
    expected_prod = 1 + sp.sqrt(t) + x * t + x * t ** sp.Rational(3, 2)
    assert sp.expand(trunc(prod_expr, t, 2) - expected_prod) == 0

    zero_prod = (1 + t) ** 2 - 1 - 2 * t - t**2
    assert trunc(zero_prod, t, 2) == 0
    assert trunc(t**3 * (1 + t), t, 2) == 0
    assert sp.expand(trunc((1 + t) ** 3, t, 2) - (1 + 3 * t + 3 * t**2)) == 0


def test_half_integer_coset_resolution_and_hyperedge_propagation() -> None:
    """Verify Dirac `Z_2` coset resolution across CC, loops, and hyperedges."""
    q_flav = mq.Quiver(["[U(2)]"])
    assert _resolve_half_integer_coset(q_flav, True) == set()

    q_u2 = mq.Quiver("2-[4]")
    assert _resolve_half_integer_coset(q_u2, None) == set()
    assert _resolve_half_integer_coset(q_u2, False) == set()
    assert _resolve_half_integer_coset(q_u2, []) == set()
    assert _resolve_half_integer_coset(q_u2, {0: 0}) == set()
    assert _resolve_half_integer_coset(q_u2, {0: False}) == set()
    assert _resolve_half_integer_coset(q_u2, {0: True}) == {0}

    with pytest.raises(ValueError, match="non-gauge node"):
        _resolve_half_integer_coset(q_u2, {1: 1})
    with pytest.raises(ValueError, match="non-gauge node"):
        _resolve_half_integer_coset(q_u2, [1])

    q_spin_usp = mq.Quiver("Spin(4) - USp(2) - [SO(4)]")
    assert _resolve_half_integer_coset(q_spin_usp, None) == set()
    q_so_odd = mq.Quiver("SO(3) - USp(2) - [SO(4)]")
    assert _resolve_half_integer_coset(q_so_odd, None) == set()

    q_so2_cc = mq.Quiver("SO(2) - [USp(4)]")
    assert _resolve_half_integer_coset(q_so2_cc, True, cc_nodes={0}) == set()
    assert _resolve_half_integer_coset(q_u2, True, cc_nodes={0}) == {0}

    q_u2_det = mq.Quiver(
        ["U(2)", "[U(4)]"], [(0, 0, (1, 1, "determinant")), (0, 1, 1)]
    )
    assert _resolve_half_integer_coset(q_u2_det, True) == {0}
    q_u3_det = mq.Quiver(
        ["U(3)", "[U(6)]"], [(0, 0, (1, 1, "determinant")), (0, 1, 1)]
    )
    with pytest.raises(ValueError, match="Half-integer magnetic flux coset"):
        _resolve_half_integer_coset(q_u3_det, True)

    q_u1_q3 = mq.Quiver(
        ["U(1)", "[U(1)]"], [(0, 0, (1, 3, "fundamental")), (0, 1, 1)]
    )
    with pytest.raises(ValueError, match="Half-integer magnetic flux coset"):
        _resolve_half_integer_coset(q_u1_q3, [0])

    q_he_ok = mq.Quiver(
        ["U(2)", "U(2)", "[U(2)]"],
        [(0, 2, 1), (1, 2, 1)],
        hyperedges=[{"nodes": (0, 1, 2), "multiplicity": 1}],
    )
    q_he_ok.graph.graph["hyperedges"].append(
        {"nodes": (0, 1), "multiplicity": 0}
    )
    assert _resolve_half_integer_coset(q_he_ok, True) == {0, 1}

    q_he_3g = mq.Quiver(
        ["U(2)", "U(2)", "U(2)", "[U(4)]"],
        [(0, 3, 1), (1, 3, 1), (2, 3, 1)],
        hyperedges=[{"nodes": (0, 1, 2), "multiplicity": 1}],
    )
    assert cb_utils._resolve_half_integer_cosets(q_he_3g, True) == [
        {0, 1},
        {0, 2},
        {1, 2},
    ]
    assert _resolve_half_integer_coset(q_he_3g, True) == {0, 1}
    with pytest.raises(ValueError, match="Half-integer magnetic flux coset"):
        _resolve_half_integer_coset(q_he_3g, [0, 1, 2])

    q_he_so_fl = mq.Quiver(
        ["U(2)", "U(2)", "[SO(3)]", "[U(3)]"],
        [(0, 3, 1), (1, 3, 1)],
        hyperedges=[{"nodes": (0, 1, 2), "multiplicity": 1}],
    )
    with pytest.raises(ValueError, match="Half-integer magnetic flux coset"):
        _resolve_half_integer_coset(q_he_so_fl, [0, 1])

    q_he_det_adj = mq.Quiver(
        ["U(2)", "U(2)", "[U(4)]"],
        [(0, 2, 1), (1, 2, 1)],
        hyperedges=[
            {
                "nodes": (0, 1),
                "multiplicity": 2,
                "reps": ("determinant", "adjoint"),
            }
        ],
    )
    assert _resolve_half_integer_coset(q_he_det_adj, True) == {0, 1}

    q_he_odd_d4 = mq.Quiver(
        ["U(1)", "U(1)", "[U(1)]", "[U(2)]"],
        [(0, 3, 1), (1, 3, 1)],
        hyperedges=[{"nodes": (0, 1, 2), "multiplicity": 1, "matter": "full"}],
    )
    with pytest.raises(ValueError, match="Half-integer magnetic flux coset"):
        _resolve_half_integer_coset(q_he_odd_d4, True)

    q_cascade = mq.Quiver(
        ["U(2)", "U(2)", "U(2)", "U(2)", "[U(4)]"],
        [(0, 1, 1), (0, 4, 1), (1, 4, 1), (2, 4, 1), (3, 4, 1)],
        hyperedges=[{"nodes": (1, 2, 3), "multiplicity": 1}],
    )
    assert cb_utils._resolve_half_integer_cosets(q_cascade, True) == [
        {0, 1, 2},
        {0, 1, 3},
        {2, 3},
    ]
    assert _resolve_half_integer_coset(q_cascade, True) == {0, 1, 2}
    with pytest.raises(ValueError, match="Half-integer magnetic flux coset"):
        _resolve_half_integer_coset(q_cascade, [0, 1, 2, 3])


def test_flux_bounds_auto_decoupling_and_routing_complexity() -> None:
    """Verify per-node flux cutoffs, `U(1)` selection, and DP/DFS routing."""
    q_flav = mq.Quiver(["[U(3)]"])
    assert _resolve_per_node_max_flux(q_flav, order=2, max_flux=None) == {}
    assert _select_auto_decoupling_node(q_flav) is False
    assert cb_utils.estimate_hs_complexity(q_flav) is False

    q_tsu3 = mq.t_su(3)
    with pytest.raises(ValueError, match="non-negative"):
        _resolve_per_node_max_flux(q_tsu3, order=2, max_flux=-1)
    with pytest.raises(ValueError, match="non-negative"):
        _resolve_per_node_max_flux(q_tsu3, order=2, max_flux={0: 2, 1: -1})
    with pytest.raises(ValueError, match="non-negative"):
        _resolve_per_node_max_flux(q_tsu3, order=2, max_flux={0: -1})
    assert _resolve_per_node_max_flux(q_tsu3, order=2, max_flux={0: 7}) == {
        0: 7,
        1: 2,
    }

    q_spin_bad = mq.Quiver("Spin(7) - [USp(2)]")
    assert _resolve_per_node_max_flux(q_spin_bad, order=3, max_flux=None) == {
        0: 6
    }

    q_ortho = mq.Quiver("SO(4) - USp(2) - [SO(6)]")
    assert (
        cb_utils._select_auto_decoupling_node_for_component(q_ortho, [0, 1])
        is False
    )
    assert cb_utils._select_decoupling_nodes_per_component(q_ortho) == []
    assert _select_auto_decoupling_node(q_ortho) == 0

    q_short_u = mq.Quiver(["SO(2)", "U(1)"], [(0, 1, (1, 2, 1))])
    assert (
        cb_utils._select_auto_decoupling_node_for_component(q_short_u, [0, 1])
        == 1
    )
    assert _select_auto_decoupling_node(q_short_u) == 1

    q_framed_cut = mq.Quiver(
        ["U(1)", "U(2)", "U(1)", "[U(2)]"],
        [(0, 1, 1), (1, 2, 1), (1, 3, 1)],
    )
    assert _select_auto_decoupling_node(q_framed_cut) == 1
    assert cb_utils.get_best_cut_vertex(q_framed_cut) == 1
    assert _select_auto_decoupling_node(q_tsu3) == 1
    assert cb_utils.get_best_cut_vertex(mq.Quiver("1-[2]")) is None

    q_c2 = mq.affine_dynkin_quiver("C2")
    assert cb_utils._u1_decoupling_lacing_weights(q_c2, 0) == {
        0: 1,
        1: 2,
        2: 1,
    }
    assert cb_utils._u1_decoupling_lacing_weights(q_c2, 99) == {}

    assert cb_utils.estimate_hs_complexity(q_tsu3, force_dfs=True) is True
    assert cb_utils.estimate_hs_complexity(q_tsu3, refined=True) is True
    assert cb_utils.estimate_hs_complexity(q_tsu3, refined=[0]) is True
    q_ref_kw = mq.Quiver("1-[2]", hs_kwargs={"refined": True})
    assert cb_utils.estimate_hs_complexity(q_ref_kw, refined=None) is True

    q_he = mq.Quiver(
        ["U(1)", "U(1)", "[U(2)]"],
        [(0, 2, 1), (1, 2, 1)],
        hyperedges=[{"nodes": (0, 1, 2), "multiplicity": 1}],
    )
    assert cb_utils.estimate_hs_complexity(q_he) is True
    assert (
        cb_utils.estimate_hs_complexity(
            q_tsu3, max_flux=1, order=2, decoupling_node=True
        )
        is False
    )
    assert (
        cb_utils.estimate_hs_complexity(
            q_c2, max_flux=1, order=2, dp_state_threshold=1
        )
        is True
    )


def test_flux_primitive_node_strings_cartan_labels_and_validation() -> None:
    """Verify node strings, Cartan tokens, G2 mixing, and error guards."""
    norm = cb_utils._normalize_flux_primitive_algebra
    expected_norms: list[
        tuple[str, tuple[str, int | None, str | None, int | None]]
    ] = [
        ("SO(5)", ("SO", 5, None, 2)),
        ("so(5)", ("SO", 5, None, 2)),
        ("B2", ("SO", 5, None, 2)),
        ("B_2", ("SO", 5, None, 2)),
        ("SO(4)", ("SO", 4, None, 2)),
        ("D2", ("SO", 4, None, 2)),
        ("D_2", ("SO", 4, None, 2)),
        ("SO(3)", ("SO", 3, None, 1)),
        ("B1", ("SO", 3, None, 1)),
        ("SO(2)", ("SO", 2, None, 1)),
        ("D1", ("SO", 2, None, 1)),
        ("SO(1)", ("SO", 1, None, 0)),
        ("O(1)", ("SO", 1, "O+", 0)),
        ("Spin(5)", ("SO", 5, "Spin", 2)),
        ("O+(4)", ("SO", 4, "O+", 2)),
        ("O-(4)", ("SO", 4, "O-", 2)),
        ("USp(4)", ("USp", 4, None, 2)),
        ("usp(4)", ("USp", 4, None, 2)),
        ("C2", ("USp", 4, None, 2)),
        ("C_2", ("USp", 4, None, 2)),
        ("SU(3)", ("SU", 3, None, 2)),
        ("su(3)", ("SU", 3, None, 2)),
        ("A2", ("SU", 3, None, 2)),
        ("A_2", ("SU", 3, None, 2)),
        ("A0", ("SU", 0, None, 0)),
        ("U(1)", ("U", 1, None, 1)),
        ("u(1)", ("U", 1, None, 1)),
        ("U1", ("U", 1, None, 1)),
        ("U_1", ("U", 1, None, 1)),
        ("G2", ("G2", 7, None, 2)),
        ("G_2", ("G2", 7, None, 2)),
        ("F4", ("F4", 26, None, 4)),
        ("E6", ("E6", 27, None, 6)),
        ("E7", ("E7", 56, None, 7)),
        ("E8", ("E8", 248, None, 8)),
        ("E6_Ad", ("E6", None, "Ad", None)),
        ("E7_Ad", ("E7", None, "Ad", None)),
        ("Custom", ("Custom", None, None, None)),
    ]
    for spec, exp_tuple in expected_norms:
        assert norm(spec) == exp_tuple, f"norm({spec!r}) != {exp_tuple!r}"
    assert norm("O(4)", global_form="O-") == ("SO", 4, "O-", 2)
    assert norm("Pin(4)", global_form="Pin-") == ("SO", 4, "Pin-", 2)

    assert list(mq.generate_fluxes(2, 1, algebra="SO(5)")) == [
        (1, 1),
        (1, 0),
        (0, 0),
    ]
    assert list(mq.generate_fluxes(2, 1, algebra="B2")) == list(
        mq.generate_fluxes(2, 1, algebra="SO(5)")
    )
    assert list(mq.generate_fluxes(2, 1, algebra="SO(4)")) == [
        (1, 1),
        (1, 0),
        (1, -1),
        (0, 0),
    ]
    assert list(mq.generate_fluxes(2, 1, algebra="D2")) == list(
        mq.generate_fluxes(2, 1, algebra="SO(4)")
    )
    assert list(mq.generate_fluxes(1, 1, algebra="SO(3)")) == [(1,), (0,)]
    assert list(mq.generate_fluxes(1, 1, algebra="SO(2)")) == [
        (1,),
        (0,),
        (-1,),
    ]
    assert list(mq.generate_fluxes(0, 1, algebra="SO(1)")) == [()]
    assert list(mq.generate_fluxes(0, 1, algebra="O(1)")) == [()]
    assert list(mq.generate_fluxes(2, 1, algebra="Spin(5)")) == [(1, 1), (0, 0)]
    assert list(mq.generate_fluxes(2, 1, algebra="O+(4)")) == [
        (1, 1),
        (1, 0),
        (0, 0),
    ]
    assert list(mq.generate_fluxes(2, 1, algebra="O-(4)")) == [
        (1, 1),
        (1, 0),
        (0, 0),
    ]
    assert list(mq.generate_fluxes(2, 1, algebra="USp(4)")) == [
        (1, 1),
        (1, 0),
        (0, 0),
    ]
    assert list(mq.generate_fluxes(2, 1, algebra="C2")) == list(
        mq.generate_fluxes(2, 1, algebra="USp(4)")
    )
    assert list(mq.generate_fluxes(2, 1, algebra="SU(3)")) == [
        (1, 0, -1),
        (0, 0, 0),
    ]
    assert list(mq.generate_fluxes(2, 1, algebra="A2")) == list(
        mq.generate_fluxes(2, 1, algebra="SU(3)")
    )
    assert list(mq.generate_fluxes(0, 1, algebra="A0")) == [()]
    assert list(mq.generate_fluxes(1, 1, algebra="U(1)")) == [
        (1,),
        (0,),
        (-1,),
    ]
    assert list(mq.generate_fluxes(1, 1, algebra="U1")) == [
        (1,),
        (0,),
        (-1,),
    ]

    q_so3_u1 = mq.Quiver("(SO(3))-(U(1))")
    assert (
        mq.mixing_dim_2x((1,), (1,), u_algebra="SO(3)", v_algebra="U(1)")
        == mq.mixing_dim_2x(q_so3_u1, 0, 1, (1,), (1,))
        == 3
    )
    assert (
        mq.mixing_dim_2x((1,), (1,), u_algebra="U1", v_algebra="B1")
        == mq.mixing_dim_2x(q_so3_u1, 0, 1, (1,), (1,))
        == 3
    )
    q_g2_u1 = mq.Quiver("(G2)-(U(1))")
    assert (
        mq.mixing_dim_2x((1, 0), (1,), u_algebra="G2", v_algebra="U")
        == mq.mixing_dim_2x(q_g2_u1, 0, 1, (1, 0), (1,))
        == 7
    )
    assert (
        mq.mixing_dim_2x((1,), (1, 0), u_algebra="U(1)", v_algebra="G_2")
        == mq.mixing_dim_2x(q_g2_u1, 0, 1, (1, 0), (1,))
        == 7
    )
    q_g2_so3 = mq.Quiver("(G2)-(SO(3))")
    assert (
        mq.mixing_dim_2x((1, 0), (2,), u_algebra="G2", v_algebra="SO(3)")
        == mq.mixing_dim_2x(q_g2_so3, 0, 1, (1, 0), (2,))
        == 16
    )
    q_so1_u1 = mq.Quiver("(SO(1))-(U(1))")
    assert (
        mq.mixing_dim_2x((), (1,), u_algebra="SO(1)", v_algebra="U(1)")
        == mq.mixing_dim_2x(q_so1_u1, 0, 1, (), (1,))
        == 1
    )

    t = sp.Symbol("t")
    pref_cases: list[tuple[tuple[int, ...] | int, str, int]] = [
        ((1, 0), "SO(5)", 0),
        ((1, 0), "B2", 0),
        ((1, 0), "SO(4)", 0),
        ((1, 0), "D2", 0),
        ((1,), "SO(3)", 0),
        ((2,), "SO(2)", 0),
        ((), "SO(1)", 0),
        ((), "O(1)", 0),
        ((), "O(1)", 1),
        ((1, 1), "Spin(5)", 0),
        ((1, 0), "O+(4)", 0),
        ((1, 0), "O+(4)", 1),
        ((1, 0), "O-(4)", 1),
        ((1, 0), "USp(4)", 0),
        ((1, 0), "C2", 0),
        ((1, 0, -1), "SU(3)", 0),
        ((1, 0, -1), "A2", 0),
        ((1,), "U(1)", 0),
    ]
    for m_v, alg_s, eta in pref_cases:
        sr_p = mq.prefactor(m_v, grading_var=t, algebra=alg_s, parity_eta=eta)
        s2_p = mq.prefactor_series_2x(m_v, 8, algebra=alg_s, parity_eta=eta)
        poly_s2 = sum(
            (c * (t ** (e2 // 2)) for e2, c in s2_p.items()),
            sp.Integer(0),
        )
        taylor_p = sp.series(sr_p.expr, t, 0, 5).removeO()
        assert sp.expand(taylor_p - poly_s2) == 0, (m_v, alg_s, eta)

    assert mq.prefactor((1, 0), grading_var=t, algebra="SO(5)").expr == (
        1 / ((1 - t) * (1 - t**2))
    )
    assert mq.prefactor((1, 0), grading_var=t, algebra="O+(4)").expr == (
        1 / ((1 - t) * (1 - t**2))
    )
    assert mq.prefactor(
        (1, 0), grading_var=t, algebra="O+(4)", parity_eta=1
    ).expr == (t / ((1 - t) * (1 - t**2)))
    assert (
        mq.prefactor((), grading_var=t, algebra="O(1)", parity_eta=1).expr == 0
    )

    bad_spec_patterns = (
        ("", r"must not be empty"),
        ("   ", r"must not be empty"),
        ("[SO(5)]", r"Flavor node specification"),
        ("[U(2)]", r"Flavor node specification"),
        ("[G2]", r"Flavor node specification"),
        ("Sp(2)", r"Unsupported algebra 'Sp'"),
        ("sp(2)", r"Unsupported algebra 'sp'"),
        ("Sp", r"Unsupported algebra 'Sp'"),
        ("USp(3)", r"even dimension"),
        ("SU(1)", r"requires N >= 2"),
        ("Spin(1)", r"global_form='Spin' requires N >= 2"),
        ("Pin+(1)", r"global_form='Pin\+' requires N >= 2"),
        ("E5", r"Unsupported exceptional Cartan label 'E5'"),
        ("F2", r"Unsupported exceptional Cartan label 'F2'"),
        ("G3", r"Unsupported exceptional Cartan label 'G3'"),
        ("U2", r"Unsupported Cartan label 'U2'"),
        ("E8_Ad", r"Unsupported adjoint exceptional specification 'E8_Ad'"),
    )
    for bad_spec, pat in bad_spec_patterns:
        with pytest.raises(ValueError, match=pat):
            norm(bad_spec)
        with pytest.raises(ValueError, match=pat):
            mq.prefactor(0, algebra=bad_spec)
        with pytest.raises(ValueError, match=pat):
            mq.prefactor_series_2x(0, 4, algebra=bad_spec)

    with pytest.raises(ValueError, match=r"Flavor node specification"):
        list(mq.generate_fluxes(2, 1, algebra="[SO(5)]"))
    with pytest.raises(ValueError, match=r"Unsupported algebra 'Sp'"):
        list(mq.generate_fluxes(1, 1, algebra="Sp(2)"))
    with pytest.raises(ValueError, match=r"Flavor node specification"):
        mq.mixing_dim_2x((1, 0), (1,), u_algebra="[SO(5)]", v_algebra="U(1)")
    with pytest.raises(ValueError, match=r"Unsupported algebra 'Sp'"):
        mq.mixing_dim_2x((1,), (1,), u_algebra="Sp(2)", v_algebra="U(1)")

    with pytest.raises(ValueError, match=r"conflicts with algebra 'SO\(3\)'"):
        list(mq.generate_fluxes(2, 1, algebra="SO(3)"))
    with pytest.raises(ValueError, match=r"conflicts with algebra 'B3'"):
        list(mq.generate_fluxes(2, 1, algebra="B3"))
    with pytest.raises(ValueError, match=r"conflicts with algebra 'G2'"):
        list(mq.generate_fluxes(3, 1, algebra="G2"))
    with pytest.raises(ValueError, match=r"rank must be non-negative"):
        list(mq.generate_fluxes(-1, 1))
    with pytest.raises(ValueError, match=r"conflicts with algebra 'SO\(3\)'"):
        mq.mixing_dim_2x((1,), (1,), u_algebra="SO(3)", u_N=5)
    with pytest.raises(ValueError, match=r"expects a flux vector of length 2"):
        mq.mixing_dim_2x((1,), (1,), u_algebra="SO(5)", v_algebra="U(1)")
    with pytest.raises(ValueError, match=r"expects a flux vector of length 2"):
        mq.mixing_dim_2x((1,), (1,), u_algebra="G2", v_algebra="U(1)")
    with pytest.raises(ValueError, match=r"N must be non-negative"):
        norm("SO", N=-1)
    with pytest.raises(ValueError, match=r"rank must be non-negative"):
        norm("SO", rank=-1)
    with pytest.raises(ValueError, match=r"even dimension"):
        norm("USp", N=3)
    with pytest.raises(ValueError, match=r"requires N >= 2"):
        norm("SU", N=1)
    with pytest.raises(ValueError, match=r"global_form='Spin' requires N >= 2"):
        norm("Spin", N=1)
    with pytest.raises(
        ValueError, match=r"global_form='Spin' requires rank >= 1"
    ):
        norm("Spin", rank=0)
    with pytest.raises(ValueError, match=r"Conflicting global_form='O-'"):
        norm("O+(4)", global_form="O-")
    with pytest.raises(
        ValueError, match=r"not supported for algebra='U'"
    ):
        norm("U(2)", global_form="Spin")
    with pytest.raises(ValueError, match=r"Conflicting global_form='SC'"):
        norm("E6_Ad", global_form="SC")
    with pytest.raises(ValueError, match=r"even dimension"):
        mq.prefactor_series_2x((1,), 4, algebra="USp", N=3)

    bad_alg: Any = True
    bad_gf: Any = True
    bad_n_float: Any = 2.5
    bad_hi_int: Any = 1
    with pytest.raises(TypeError, match=r"algebra must be a string"):
        norm(bad_alg)
    with pytest.raises(TypeError, match=r"N must be an integer"):
        norm("SO", N=True)
    with pytest.raises(TypeError, match=r"rank must be an integer"):
        norm("SO", rank=False)
    with pytest.raises(TypeError, match=r"global_form must be a string"):
        norm("SO", global_form=bad_gf)
    with pytest.raises(TypeError, match=r"N must be an integer"):
        norm("SO", N=bad_n_float)
    with pytest.raises(TypeError, match=r"rank must be an integer"):
        list(mq.generate_fluxes(True, 1))
    with pytest.raises(TypeError, match=r"max_flux must be an integer"):
        list(mq.generate_fluxes(1, False))
    with pytest.raises(TypeError, match=r"N must be an integer"):
        list(mq.generate_fluxes(1, 1, algebra="SO", N=True))
    with pytest.raises(TypeError, match=r"half_integer must be a bool"):
        list(mq.generate_fluxes(1, 1, half_integer=bad_hi_int))
    with pytest.raises(TypeError, match=r"m_vec must not be a bool"):
        mq.prefactor(True)
    with pytest.raises(
        TypeError, match=r"Flux sequence entries must be integers"
    ):
        mq.prefactor((True,))
    with pytest.raises(TypeError, match=r"N must be an integer"):
        mq.prefactor((1,), N=True)
    with pytest.raises(TypeError, match=r"parity_eta must be an integer"):
        mq.prefactor((1,), parity_eta=True)
    with pytest.raises(TypeError, match=r"m_vec must not be a bool"):
        mq.prefactor_series_2x(True, 4)
    with pytest.raises(
        TypeError, match=r"Flux sequence entries must be integers"
    ):
        mq.prefactor_series_2x((True,), 4)
    with pytest.raises(TypeError, match=r"order_2x must be an integer"):
        mq.prefactor_series_2x((1,), True)
    with pytest.raises(TypeError, match=r"N must be an integer"):
        mq.prefactor_series_2x((1,), 4, N=True)
    with pytest.raises(TypeError, match=r"parity_eta must be an integer"):
        mq.prefactor_series_2x((1,), 4, parity_eta=True)
    with pytest.raises(TypeError, match=r"N must be an integer"):
        mq.mixing_dim_2x((1,), (1,), u_algebra="SO", u_N=True)

    # Scalar 0 expansion under explicit (algebra, N), str/bytes/float rejection,
    # and invalid global_form="SC" on SO / U
    assert mq.prefactor(0, algebra="SO", N=5) == mq.prefactor(
        (0, 0), algebra="SO", N=5
    )
    assert mq.prefactor_series_2x(
        0, 8, algebra="SO", N=5
    ) == mq.prefactor_series_2x((0, 0), 8, algebra="SO", N=5)
    assert mq.prefactor(0, algebra="SO", N=1).expr == 1
    assert mq.prefactor_series_2x(0, 8, algebra="SO", N=1) == {0: 1}
    assert mq.prefactor(0, algebra="SU", N=3) == mq.prefactor(
        (0, 0, 0), algebra="SU", N=3
    )
    assert mq.prefactor_series_2x(
        0, 8, algebra="SU", N=3
    ) == mq.prefactor_series_2x((0, 0, 0), 8, algebra="SU", N=3)
    for bad_gf_alg, bad_gf_n, bad_m in (
        ("SO", 4, (0, 0)),
        ("U", 1, (0,)),
    ):
        with pytest.raises(
            ValueError, match=r"Unsupported global_form|not supported"
        ):
            mq.prefactor_series_2x(
                bad_m, 8, algebra=bad_gf_alg, N=bad_gf_n, global_form="SC"
            )
    bad_fluxes: tuple[Any, ...] = ("", "0", b"", (1.5,), ("a",))
    for bad_flux in bad_fluxes:
        with pytest.raises(
            TypeError,
            match=r"m_vec must not be a|Flux sequence entries must be integers",
        ):
            mq.prefactor(bad_flux, algebra="A0")
        with pytest.raises(
            TypeError,
            match=r"m_vec must not be a|Flux sequence entries must be integers",
        ):
            mq.prefactor_series_2x(bad_flux, 4)
    bad_strs: tuple[Any, ...] = ("", "0", b"")
    for bad_str in bad_strs:
        with pytest.raises(TypeError, match=r"Flux value must not be a"):
            mq.mixing_dim_2x(bad_str, 0, u_algebra="A0")


def test_arxiv_2612_00127_unitary_trifundamentals_and_b2_identification() -> (
    None
):
    """Verify out-of-the-box Tri222, Tri233 (B2 + 2 free), and Tri223-tail."""
    t = sp.Symbol("t", positive=True)

    # Tri222 (Eq. 4.3): K = {1}, H^2 x b_3
    q_tri222 = mq.Quiver(
        [2, 2, 2, "[1]", "[1]"], [(0, 3, 1), (1, 4, 1)]
    ).add_hyperedge([0, 1, 2], charges=[1, 1, 1], matter="full")
    hs_222 = q_tri222.coulomb_hs(order=3, double_charge=True)
    assert hs_222.to_list() == [1, 4, 31, 104, 413, 1148, 3324]

    # Tri233 (Eq. 4.5): K = U(1) on {0, 2}, (1 - t)^2 * H_f = 1 + 10 t^2 + ...
    q_tri233 = mq.Quiver([2, 3, 3, "[1]"], [(1, 3, 1)]).add_hyperedge(
        [0, 1, 2], charges=[1, 1, 1], matter="full"
    )
    hs_233 = q_tri233.coulomb_hs(order=3, double_charge=True)
    h_int_233 = sp.expand((1 - t) ** 2 * hs_233.expr)
    assert [int(h_int_233.coeff(t, k)) for k in range(7)] == [
        1,
        0,
        10,
        20,
        85,
        180,
        569,
    ]

    # Refined Tri233 out-of-the-box and with explicit decoupling_node=2
    hs_233_un_o2 = q_tri233.coulomb_hs(order=2, double_charge=True)
    for dec_arg in (None, 2):
        hs_233_ref = q_tri233.coulomb_hs(
            order=2,
            double_charge=True,
            refined=True,
            decoupling_node=dec_arg,
        )
        assert sp.expand(hs_233_ref.unrefine().expr - hs_233_un_o2.expr) == 0
        c1 = sp.expand(hs_233_ref.expr).coeff(t, 1)
        c1_terms = sp.Add.make_args(c1)
        assert len(c1_terms) == 2
        assert sp.simplify(c1_terms[0] * c1_terms[1]) == 1
        alg_info = hs_233_ref.identify_algebra()
        assert alg_info["algebra"] == "B2"
        assert alg_info["has_free_hypers"] is True
        assert alg_info["free_hyper_count"] == 2

    # Tri223-tail (Eq. 4.7): K = U(1)^2, b_3 x b_3
    q_tri223 = mq.Quiver(
        [1, 2, 3, 2, 2], [(0, 1, 1), (1, 2, 1)]
    ).add_hyperedge([2, 3, 4], charges=[1, 1, 1], matter="full")
    hs_223 = q_tri223.coulomb_hs(order=3, double_charge=True)
    assert hs_223.to_list() == [1, 0, 42, 0, 777, 0, 8706]

    hs_223_ref = q_tri223.coulomb_hs(order=1, double_charge=True, refined=True)
    assert len(hs_223_ref.fugacities) == 3
    assert (
        sp.expand(
            hs_223_ref.unrefine().expr
            - q_tri223.coulomb_hs(order=1, double_charge=True).expr
        )
        == 0
    )


def test_arxiv_2612_00127_orthosymplectic_z2k_cosets_and_ortho_parity() -> (
    None
):
    """Verify OOC134, Quadrifundamental, K, Q_12, S_2, and O+/O- hyperedges."""
    # OOC134 (Eq. 5.2): Z_2 coset {0, 2} with SO(3) neutral
    q_ooc = mq.Quiver(["USp(2)", "SO(3)", "SO(4)"], []).add_hyperedge(
        [0, 1, 2], matter="half"
    )
    assert q_ooc.coulomb_hs(order=3, double_charge=True).to_list() == [
        1,
        0,
        3,
        0,
        23,
        0,
        81,
    ]
    assert q_ooc.coulomb_hs(
        order=3, double_charge=True, half_integer=False
    ).to_list() == [1, 0, 1, 0, 13, 0, 39]

    q_ooc_spin = mq.Quiver(["USp(2)", "SO(3)", "Spin(4)"], []).add_hyperedge(
        [0, 1, 2], matter="half"
    )
    assert q_ooc_spin.coulomb_hs(order=3, double_charge=True).to_list() == [
        1,
        0,
        0,
        0,
        8,
        0,
        18,
    ]

    q_ooc_op4 = mq.Quiver(["USp(2)", "SO(3)", "O+(4)"], []).add_hyperedge(
        [0, 1, 2], matter="half"
    )
    q_ooc_om4 = mq.Quiver(["USp(2)", "SO(3)", "O-(4)"], []).add_hyperedge(
        [0, 1, 2], matter="half"
    )
    assert q_ooc_op4.coulomb_hs(order=3, double_charge=True).to_list() == [
        1,
        0,
        1,
        0,
        7,
        0,
        19,
    ]
    assert q_ooc_om4.coulomb_hs(order=3, double_charge=True).to_list() == [
        1,
        0,
        0,
        0,
        8,
        0,
        18,
    ]

    # Disconnected O+ parity consistency between 2-node edges and 3-leg
    # hyperedges carrying a trivial 1D flavor leg ([U(1)] or [SO(1)])
    q_q3_2e = mq.Quiver("(1)-(2)-O+(3)")
    q_q3_he = mq.Quiver(
        ["U(1)", "U(2)", "O+(3)", "[U(1)]"], [(0, 1, 1)]
    ).add_hyperedge([1, 2, 3], matter="full")
    assert (
        q_q3_he.coulomb_hs(order=3, double_charge=True).to_list()
        == q_q3_2e.coulomb_hs(order=3, double_charge=True).to_list()
        == [1, 0, 8, 0, 62, 0, 280]
    )

    for gf_o4, exp_o4 in (
        ("SO(4)", [1, 0, 0, 0, 5, 0, 6]),
        ("O+(4)", [1, 0, 0, 0, 3, 0, 1]),
        ("O-(4)", [1, 0, 0, 0, 2, 0, 2]),
    ):
        q_usp_2e = mq.Quiver(
            ["USp(2)", gf_o4, "[SO(4)]", "[USp(6)]"],
            [(0, 1, 1), (0, 2, 1), (1, 3, 1)],
        )
        q_usp_he = mq.Quiver(
            ["USp(2)", gf_o4, "[SO(4)]", "[USp(6)]"],
            [(0, 2, 1), (1, 3, 1)],
        ).add_hyperedge([0, 1], matter="half")
        assert (
            q_usp_he.coulomb_hs(order=3, double_charge=True).to_list()
            == q_usp_2e.coulomb_hs(order=3, double_charge=True).to_list()
            == exp_o4
        )

    # Quadrifundamental (Eq. 5.3): Z_2^2 (4 cosets), Z_2 (2 cosets), and G_s
    q_quad = mq.Quiver(
        ["USp(2)", "USp(2)", "USp(2)", "SO(3)"], []
    ).add_hyperedge([0, 1, 2, 3], matter="half")
    assert q_quad.coulomb_hs(order=3, double_charge=True).to_list() == [
        1,
        0,
        3,
        0,
        23,
        0,
        81,
    ]
    assert q_quad.coulomb_hs(
        order=3, double_charge=True, half_integer=[0, 1]
    ).to_list() == [1, 0, 1, 0, 13, 0, 39]
    assert q_quad.coulomb_hs(
        order=3, double_charge=True, half_integer=False
    ).to_list() == [1, 0, 0, 0, 8, 0, 18]

    # Symplectic junction K (Eq. 5.5): Z_2^2 (4 cosets) and G
    q_k = mq.Quiver(
        ["USp(2)", "USp(4)", "USp(4)", "SO(2)", "SO(4)", "USp(2)", "SO(2)"],
        [(1, 3, 1), (2, 4, 1), (4, 5, 1), (5, 6, 1)],
    ).add_hyperedge([0, 1, 2], matter="half")
    assert q_k.coulomb_hs(order=3, double_charge=True).to_list() == [
        1,
        12,
        99,
        616,
        3171,
        14028,
        54970,
    ]
    assert q_k.coulomb_hs(
        order=3, double_charge=True, half_integer=False
    ).to_list() == [1, 0, 57, 0, 1639, 0, 27758]

    # Two-junction network Q_12 (Eq. 5.8): Z_2^3 (8 cosets) and G
    q_q12 = (
        mq.Quiver(
            [
                "USp(4)",
                "USp(2)",
                "USp(2)",
                "SO(2)",
                "USp(2)",
                "USp(2)",
                "SO(2)",
                "SO(4)",
                "USp(2)",
                "SO(2)",
            ],
            [(2, 3, 1), (5, 6, 1), (0, 7, 1), (7, 8, 1), (8, 9, 1)],
        )
        .add_hyperedge([0, 1, 2], matter="half")
        .add_hyperedge([0, 4, 5], matter="half")
    )
    assert q_q12.coulomb_hs(order=3, double_charge=True).to_list() == [
        1,
        8,
        88,
        536,
        3255,
        15456,
        69160,
    ]
    assert q_q12.coulomb_hs(
        order=3, double_charge=True, half_integer=False
    ).to_list() == [1, 0, 32, 0, 899, 0, 17904]

    # Pure unitary S_2 (Eq. 2.4): half_integer=None defaults to False
    q_s2 = mq.Quiver("(1)-(2)@sym")
    assert q_s2.coulomb_hs(order=3, double_charge=True).to_list() == [
        1,
        0,
        11,
        0,
        56,
        0,
        192,
    ]
    assert q_s2.coulomb_hs(
        order=3, double_charge=True, half_integer=True
    ).to_list() == [1, 2, 11, 20, 56, 92, 192]

    # Pure continuous kernel K_0=U(1) rejects half_integer=True;
    # wreathed k=2 Tri223-tail
    q_233_chk = mq.Quiver([2, 3, 3, "[1]"], [(1, 3)]).add_hyperedge([0, 1, 2])
    with pytest.raises(ValueError, match="inadmissible"):
        q_233_chk.coulomb_hs(order=1, half_integer=True)
    q_223_w = mq.Quiver([1, 2, 3, 2, 2], [(0, 1), (1, 2)]).add_hyperedge(
        [2, 3, 4]
    )
    assert str(q_223_w.wreathed_hs("Z2", branch="higgs", order=1)) == "1"
    cb_223_w = q_223_w.wreathed_hs(
        "Z2", branch="coulomb", order=1, double_charge=True
    )
    assert cb_223_w.to_list() == [1, 0, 21]
    assert (
        q_223_w.wreathed_hs(
            "Z2", branch="coulomb", order=1, double_charge=True, refined=True
        ).unrefine()
        == cb_223_w
    )


def test_ad_a3_e6_and_a5_e8_3d_reduction_cyclic_quotients() -> None:
    """Verify `(A_3, E_6)` and `(A_5, E_8)` 3d reductions (`arXiv:2203.16550`).

    Checks Sec. `4.1.3` (`(A_3, E_6)` -> `H^9 / Z_3` for `SU(3)` vs `H^9` for
    `PSU(3)`) and Sec. `4.3.2` (`(A_5, E_8)` -> `H^20 / Z_5` for `SU(5)` with
    class-`S` center charges `1^10, 2^10` vs `H^20` for `PSU(5)`).
    """
    t = sp.Symbol("t", positive=True)
    tau = sp.Symbol("tau", positive=True)

    edges_a3e6 = [(0, 1), (1, 2), (2, 3), (3, 4), (2, 5)]
    q_a3e6_su3 = mq.Quiver(
        ["U(1)", "U(2)", "SU(3)", "U(2)", "U(1)", "U(1)"], edges_a3e6
    )
    q_a3e6_psu3 = mq.Quiver(
        ["U(1)", "U(2)", "PSU(3)", "U(2)", "U(1)", "U(1)"], edges_a3e6
    )

    exp_h9_z3 = (
        1
        + 81 * t
        + 330 * t ** sp.Rational(3, 2)
        + 2025 * t**2
        + 8910 * t ** sp.Rational(5, 2)
        + 33231 * t**3
    )
    hs_su3 = q_a3e6_su3.coulomb_hs(order=3)
    hs_free_h9_z3 = mq.free_hypers_hilbert_series(9, order=3, quotient=3)
    assert sp.expand(hs_su3.expr - exp_h9_z3) == 0
    assert sp.expand(hs_free_h9_z3.expr - exp_h9_z3) == 0

    exp_h9 = (
        1
        + 18 * t ** sp.Rational(1, 2)
        + 171 * t
        + 1140 * t ** sp.Rational(3, 2)
        + 5985 * t**2
        + 26334 * t ** sp.Rational(5, 2)
        + 100947 * t**3
    )
    closed_h9 = (
        sp.series((1 - tau) ** (-18), tau, 0, 7)
        .removeO()
        .subs(tau, t ** sp.Rational(1, 2))
    )
    assert sp.expand(closed_h9 - exp_h9) == 0

    hs_psu3_gf = q_a3e6_psu3.coulomb_hs(order=3)
    hs_psu3_cq = q_a3e6_su3.coulomb_hs(order=3, cyclic_quotient=3)
    hs_psu3_dfs = q_a3e6_su3.coulomb_hs(
        order=3, cyclic_quotient=3, force_dfs=True
    )
    assert sp.expand(hs_psu3_gf.expr - exp_h9) == 0
    assert sp.expand(hs_psu3_cq.expr - exp_h9) == 0
    assert sp.expand(hs_psu3_dfs.expr - exp_h9) == 0

    hs_psu3_ref = q_a3e6_psu3.coulomb_hs(order=1.5, refined=True)
    coeff_half = sp.expand(hs_psu3_ref.expr).coeff(t ** sp.Rational(1, 2))
    z0 = sp.Symbol("z0", positive=True)
    assert coeff_half.subs(dict.fromkeys(coeff_half.free_symbols, 1)) == 18
    assert any(
        not p.is_Integer
        for term in sp.Add.make_args(coeff_half)
        for base, p in [term.as_independent(z0)[1].as_base_exp()]
        if base == z0
    )
    exp_h9_15 = (
        1
        + 18 * t ** sp.Rational(1, 2)
        + 171 * t
        + 1140 * t ** sp.Rational(3, 2)
    )
    assert sp.expand(hs_psu3_ref.unrefine().expr - exp_h9_15) == 0

    # (A_5, E_8) 3d reduction (arXiv:2203.16550 Sec. 4.3.2): legs [1, 3],
    # [1, 2, 3, 4], [2] attached to central SU(5) vs PSU(5).
    q_a5e8_su5 = mq.Quiver(
        [
            "U(1)",
            "U(3)",
            "SU(5)",
            "U(4)",
            "U(3)",
            "U(2)",
            "U(1)",
            "U(2)",
        ],
        [(0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (5, 6), (2, 7)],
    )
    hs_a5e8_su5 = q_a5e8_su5.coulomb_hs(order=1.5)
    z5_class_s_quotient = {
        "orders": [5],
        "charges": [(1,)] * 10 + [(2,)] * 10,
    }
    hs_h20_z5 = mq.free_hypers_hilbert_series(
        20, order=1.5, quotient=z5_class_s_quotient
    )
    exp_a5e8_su5 = 1 + 200 * t + 2200 * t ** sp.Rational(3, 2)
    assert sp.expand(hs_a5e8_su5.expr - exp_a5e8_su5) == 0
    assert sp.expand(hs_h20_z5.expr - exp_a5e8_su5) == 0

    hs_a5e8_psu5 = q_a5e8_su5.coulomb_hs(order=1.5, cyclic_quotient=5)
    exp_h20 = (
        1
        + 40 * t ** sp.Rational(1, 2)
        + 820 * t
        + 11480 * t ** sp.Rational(3, 2)
    )
    assert sp.expand(hs_a5e8_psu5.expr - exp_h20) == 0
    assert (
        sp.expand(
            mq.free_hypers_hilbert_series(20, order=1.5).expr - exp_h20
        )
        == 0
    )


def test_ad_a5_e6_3d_reduction_z2_discrete_gauging() -> None:
    """Verify `(A_5, E_6)` 3d reduction `Z_2` cosets (`arXiv:2203.16550`).

    Matches Sec. `4.1.2` and Appendix B (`main.tex:L1186-1208, L1670-1765`):
    integer fluxes give `1 + 58*t + 256*t**(3/2)`, half-odd fluxes add
    `8*t**(1/2) + 24*t + 360*t**(3/2)`, and stripping `(1 - t**(1/2))**(-8)`
    yields `1 + 46*t + 128*t**(3/2)` (`dim(SU(4)^3 x U(1)) = 46`).
    """
    t = sp.Symbol("t", positive=True)
    tau = sp.Symbol("tau", positive=True)
    edges_a5e6 = [
        (0, 1),
        (1, 2),
        (2, 3),
        (2, 4),
        (4, 5),
        (5, 6),
        (6, 7),
    ]
    q_a5e6 = mq.Quiver(
        [
            "U(1)",
            "U(2)",
            "SU(4)",
            "SU(2)",
            "U(3)",
            "U(2)",
            "SU(2)",
            "U(1)",
        ],
        edges_a5e6,
    )
    q_a5e6_intrinsic = mq.Quiver(
        [
            "U(1)",
            "U(2)",
            "SU(4)/Z2",
            "PSU(2)",
            "U(3)",
            "U(2)",
            "PSU(2)",
            "U(1)",
        ],
        edges_a5e6,
    )

    hs_int = q_a5e6.coulomb_hs(order=1.5)
    exp_int = 1 + 58 * t + 256 * t ** sp.Rational(3, 2)
    assert sp.expand(hs_int.expr - exp_int) == 0

    hs_z2_cq = q_a5e6.coulomb_hs(order=1.5, cyclic_quotient=2)
    hs_z2_intr = q_a5e6_intrinsic.coulomb_hs(order=1.5)
    exp_z2 = (
        1
        + 8 * t ** sp.Rational(1, 2)
        + 82 * t
        + 616 * t ** sp.Rational(3, 2)
    )
    assert sp.expand(hs_z2_cq.expr - exp_z2) == 0
    assert sp.expand(hs_z2_intr.expr - exp_z2) == 0

    half_odd_diff = sp.expand(hs_z2_cq.expr - hs_int.expr)
    exp_half_odd = (
        8 * t ** sp.Rational(1, 2)
        + 24 * t
        + 360 * t ** sp.Rational(3, 2)
    )
    assert sp.expand(half_odd_diff - exp_half_odd) == 0

    stripped_tau = sp.series(
        hs_z2_cq.expr.subs(t, tau**2) * (1 - tau) ** 8, tau, 0, 4
    ).removeO()
    stripped = stripped_tau.subs(tau, t ** sp.Rational(1, 2))
    assert (
        sp.expand(stripped - (1 + 46 * t + 128 * t ** sp.Rational(3, 2))) == 0
    )


def test_multi_d3_su3_trinion_fractional_coset_monopole_oracle() -> None:
    """Verify 3-leg `D_3(SU(3))` trinion `Z_3` cosets (`arXiv:2303.16216`).

    Cross-checks three `U(1) - U(2)` legs glued to central `SU(3)` vs `PSU(3)`
    against an independent Cremonesi-Hanany-Zaffaroni monopole sum over the 3
    fractional cosets `r in {0, 1/3, 2/3}` and DP vs `force_dfs=True`.
    """
    t = sp.Symbol("t", positive=True)

    def _p_un(flux_vec: tuple[sp.Rational, ...]) -> sp.Expr:
        """Return classical `P_{U(N)}(m)` dressing (`arXiv:1309.2657`)."""
        out = sp.Integer(1)
        idx = 0
        n_len = len(flux_vec)
        while idx < n_len:
            nxt = idx + 1
            while nxt < n_len and flux_vec[nxt] == flux_vec[idx]:
                nxt += 1
            for deg_d in range(1, nxt - idx + 1):
                out *= 1 / (1 - t**deg_d)
            idx = nxt
        return out

    def _arm_u1_u2(
        m_su3: tuple[sp.Rational, ...], r_frac: sp.Rational
    ) -> sp.Expr:
        """Evaluate one `U(1) - U(2)` arm up to `t**2` on coset `r_frac`."""
        acc = sp.Integer(0)
        grid = [sp.Integer(k) + r_frac for k in range(-3, 4)]
        for i_a, a1 in enumerate(grid):
            for a2 in grid[: i_a + 1]:
                d_23 = sp.Rational(1, 2) * sum(
                    abs(a - b) for a in (a1, a2) for b in m_su3
                ) - abs(a1 - a2)
                if d_23 > 2:
                    continue
                p2 = _p_un((a1, a2))
                for b1 in grid:
                    deg = d_23 + sp.Rational(1, 2) * (
                        abs(b1 - a1) + abs(b1 - a2)
                    )
                    if deg <= 2:
                        acc += t**deg * p2 / (1 - t)
        return sp.series(acc, t, 0, 3).removeO()

    coset_polys: list[sp.Expr] = []
    for r_num in (0, 1, 2):
        r_f = sp.Rational(r_num, 3)
        grid = [sp.Integer(k) + r_f for k in range(-3, 4)]
        s_coset = sp.Integer(0)
        for i1, m1 in enumerate(grid):
            for i2, m2 in enumerate(grid[: i1 + 1]):
                for m3 in grid[: i2 + 1]:
                    if m1 + m2 + m3 != 0:
                        continue
                    v_su3 = abs(m1 - m2) + abs(m1 - m3) + abs(m2 - m3)
                    h_arm = _arm_u1_u2((m1, m2, m3), r_f)
                    term = (
                        t ** (-v_su3)
                        * (1 - t)
                        * _p_un((m1, m2, m3))
                        * (h_arm**3)
                    )
                    s_coset += sp.series(term, t, 0, 3).removeO()
        coset_polys.append(sp.expand(s_coset))

    assert coset_polys == [
        1 + 24 * t + 810 * t**2,
        27 * t + 810 * t**2,
        27 * t + 810 * t**2,
    ]
    oracle_psu3_o2 = sp.expand(sum(coset_polys))
    assert oracle_psu3_o2 == 1 + 78 * t + 2430 * t**2

    edges_trin = [(0, 1), (1, 6), (2, 3), (3, 6), (4, 5), (5, 6)]
    q_trin_su3 = mq.Quiver(
        ["U(1)", "U(2)", "U(1)", "U(2)", "U(1)", "U(2)", "SU(3)"], edges_trin
    )
    q_trin_psu3 = mq.Quiver(
        ["U(1)", "U(2)", "U(1)", "U(2)", "U(1)", "U(2)", "PSU(3)"], edges_trin
    )

    assert (
        sp.expand(q_trin_su3.coulomb_hs(order=2).expr - coset_polys[0]) == 0
    )
    assert (
        sp.expand(
            q_trin_su3.coulomb_hs(order=2, cyclic_quotient=3).expr
            - oracle_psu3_o2
        )
        == 0
    )
    exp_su3_o3 = 1 + 24 * t + 810 * t**2 + 14598 * t**3
    exp_psu3_o3 = 1 + 78 * t + 2430 * t**2 + 43758 * t**3
    assert sp.expand(q_trin_su3.coulomb_hs(order=3).expr - exp_su3_o3) == 0
    assert (
        sp.expand(
            q_trin_su3.coulomb_hs(order=3, force_dfs=True).expr - exp_su3_o3
        )
        == 0
    )
    assert sp.expand(q_trin_psu3.coulomb_hs(order=3).expr - exp_psu3_o3) == 0
    assert (
        sp.expand(
            q_trin_su3.coulomb_hs(
                order=3, cyclic_quotient=3, force_dfs=True
            ).expr
            - exp_psu3_o3
        )
        == 0
    )


def test_baryonic_flux_casimir_stripping_and_free_twisted_hypers() -> None:
    """Verify `baryonic_flux` Casimir stripping and `free_twisted_hypers`."""
    t = sp.Symbol("t", positive=True)
    tau = sp.Symbol("tau", positive=True)
    z0 = sp.Symbol("z0", positive=True)
    b0 = sp.Symbol("b0", positive=True)
    u_var = sp.Symbol("u_var")

    # (1 - t) * [HS_C(U(N)-[U(F)])(t, z_0)]_{z_0^{N m_B}} == HS_C(SU(N)-[U(F)])
    q_u2_4 = mq.Quiver("(2)-[4]")
    q_su2_4 = mq.Quiver("(SU(2))-[4]")
    u2_stripped = sp.expand(
        (1 - t) * q_u2_4.coulomb_hs(order=4, refined=True).expr
    )
    u2_poly = sp.Poly(sp.expand(u2_stripped.subs(z0, u_var) * u_var**20), u_var)
    exp_su2_sectors = {
        -1: t**2 + t**3 + 3 * t**4,
        0: 1 + 2 * t**2 + t**3 + 3 * t**4,
        1: t**2 + t**3 + 3 * t**4,
    }
    for mb, exp_mb in exp_su2_sectors.items():
        cas_coeff = (
            sp.series(u2_poly.coeff_monomial(u_var ** (20 + 2 * mb)), t, 0, 5)
            .removeO()
        )
        hs_mb = q_su2_4.coulomb_hs(order=4, baryonic_flux={0: mb})
        assert sp.expand(cas_coeff - exp_mb) == 0
        assert sp.expand(hs_mb.expr - exp_mb) == 0

    hs_su2_btrue = q_su2_4.coulomb_hs(order=4, baryonic_flux=True)
    hs_su2_bseq = q_su2_4.coulomb_hs(order=4, baryonic_flux=[0])
    sum_b0 = sum(
        (b0**mb) * q_su2_4.coulomb_hs(order=4, baryonic_flux={0: mb}).expr
        for mb in range(-2, 3)
    )
    assert hs_su2_btrue.fugacities == (b0,)
    assert sp.expand(hs_su2_btrue.expr - sum_b0) == 0
    assert sp.expand(hs_su2_bseq.expr - sum_b0) == 0

    q_u3_6 = mq.Quiver("(3)-[6]")
    q_su3_6 = mq.Quiver("(SU(3))-[6]")
    u3_stripped = sp.expand(
        (1 - t) * q_u3_6.coulomb_hs(order=3, refined=True).expr
    )
    u3_poly = sp.Poly(sp.expand(u3_stripped.subs(z0, u_var) * u_var**20), u_var)
    exp_su3_sectors = {
        -1: t**3,
        0: 1 + 2 * t**2 + 3 * t**3,
        1: t**3,
    }
    for mb, exp_mb in exp_su3_sectors.items():
        cas_coeff = (
            sp.series(u3_poly.coeff_monomial(u_var ** (20 + 3 * mb)), t, 0, 4)
            .removeO()
        )
        hs_mb = q_su3_6.coulomb_hs(order=3, baryonic_flux={0: mb})
        assert sp.expand(cas_coeff - exp_mb) == 0
        assert sp.expand(hs_mb.expr - exp_mb) == 0

    # Cut-vertex U(1) - SU(2)[U(2)] - U(1) with refined=True, baryonic_flux=True
    q_cv = mq.Quiver(
        ["U(1)", "SU(2)", "U(1)", "[U(2)]"], [(0, 1), (1, 2), (1, 3)]
    )
    hs_cv_dp = q_cv.coulomb_hs(order=2, refined=True, baryonic_flux=True)
    hs_cv_dfs = q_cv.coulomb_hs(
        order=2, refined=True, baryonic_flux=True, force_dfs=True
    )
    b1 = sp.Symbol("b1", positive=True)
    z2 = sp.Symbol("z2", positive=True)
    assert hs_cv_dp.fugacities == (b1, z0, z2)
    assert sp.expand(hs_cv_dp.expr - hs_cv_dfs.expr) == 0
    assert sp.expand(hs_cv_dp.unrefine().expr - (1 + 6 * t + 49 * t**2)) == 0

    # Validation errors on baryonic_flux
    with pytest.raises(TypeError, match="baryonic_flux must be a mapping"):
        q_su2_4.coulomb_hs(order=1, baryonic_flux="invalid")
    with pytest.raises(TypeError, match="node key must be an int"):
        q_su2_4.coulomb_hs(order=1, baryonic_flux={True: 0})
    with pytest.raises(TypeError, match="sector value must be an int"):
        q_su2_4.coulomb_hs(order=1, baryonic_flux={0: True})
    with pytest.raises(ValueError, match="unknown node"):
        q_su2_4.coulomb_hs(order=1, baryonic_flux={99: 0})
    with pytest.raises(ValueError, match="must be an 'SU' gauge node"):
        q_cv.coulomb_hs(order=1, baryonic_flux={0: 1})
    with pytest.raises(ValueError, match="not supported for wreathed"):
        mq.hilbert_series_coulomb_branch(
            mq.Quiver(["SU(2)", "SU(2)"], [(0, 1, 2)]),
            order=1,
            wreathed="Z2",
            baryonic_flux=True,
        )

    # free_twisted_hypers + free_twisted_hypers_quotient on 0-node & interacting
    q_0_fth = mq.Quiver(
        [], [], free_twisted_hypers=3, free_twisted_hypers_quotient=2
    )
    assert (
        sp.expand(
            q_0_fth.coulomb_hs(order=2).expr - (1 + 21 * t + 126 * t**2)
        )
        == 0
    )
    assert mq.hilbert_series_coulomb_branch(
        q_0_fth, order=2, double_charge=True, as_list=True
    ) == [1, 0, 21, 0, 126]
    assert mq.hilbert_series_coulomb_branch(
        q_0_fth, order=4, double_charge=True, as_list=True
    ) == [1, 0, 21, 0, 126, 0, 462, 0, 1287]

    q_int_fth = mq.Quiver(
        "(1)-[2]", free_twisted_hypers=2, free_twisted_hypers_quotient=3
    )
    exp_conv = (
        sp.series(
            (
                (1 + 3 * t + 5 * t**2)
                * mq.free_hypers_hilbert_series(2, order=2, quotient=3).expr
            ).subs(t, tau**2),
            tau,
            0,
            5,
        )
        .removeO()
        .subs(tau, t ** sp.Rational(1, 2))
    )
    assert (
        sp.expand(
            q_int_fth.coulomb_hs(order=2).expr
            - (1 + 7 * t + 8 * t ** sp.Rational(3, 2) + 26 * t**2)
        )
        == 0
    )
    assert sp.expand(q_int_fth.coulomb_hs(order=2).expr - exp_conv) == 0
    assert mq.hilbert_series_coulomb_branch(
        q_int_fth, order=4, double_charge=True, as_list=True
    ) == [1, 0, 7, 8, 26, 44, 84, 136, 229]
