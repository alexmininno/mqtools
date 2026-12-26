"""Tests for Coulomb branch Numba DP/DFS engines and cut-vertex factorization.

Covers Numba flat-slab DP, cycle-cutset conditioned DP, and pruned DFS parity
against reference evaluations across 1-CPU and multi-CPU execution, potential
bounds and `(U(4), U(1))` median edge-potential tightness, multi-limb and
Python big-integer overflow promotion beyond `2^63 - 1` and `2^104`, 28-bit
packed edge charges with exact arbitrary-charge Python fallback, memory caps
and soft-ceiling fallbacks, high-rank degree-1 leaf-peeling scaling, and
cut-vertex branch decomposition and isomorphism grouping.
"""

from __future__ import annotations

import inspect
import itertools
import time
from typing import Any
from unittest.mock import patch

import numba
import numpy as np
import pytest
import sympy as sp

import mqtools as mq
from mqtools.hilbert_series.branches.coulomb import evaluation as ev
from mqtools.hilbert_series.branches.coulomb.evaluation import (
    _compute_dp_bits_and_frontier,
)
from mqtools.hilbert_series.branches.coulomb.numba_compute import (
    _compute_edge_potentials_numba,
    _DPSoftMemoryLimitError,
    compute_conditioned_dp_numba,
    compute_dfs_numba,
    compute_dp_numba,
    compute_dp_numba_branch,
    mixing_dim_2x_numba,
)
from mqtools.hilbert_series.branches.coulomb.utils import (
    _cached_prefactor_series_2x,
    _count_weyl_chamber_fluxes,
    _flux_int_sum,
    _generate_weyl_chamber_fluxes,
    _order_nodes_for_dp,
    _resolve_cyclic_flux_cosets,
    generate_fluxes,
    prefactor_series_2x,
)


def _naive_weyl_fluxes(
    algebra: str,
    flux_len: int,
    mf_u: int,
    half_integer: bool = False,
    n_val: int | None = None,
    fix_last_zero: bool = False,
) -> list[tuple[int, ...]]:
    """Generate dominant Weyl-chamber fluxes by brute force for verification.

    Args:
        algebra (str): Classical Lie algebra identifier (`"U"`, `"SU"`,
            `"USp"`, or `"SO"`).
        flux_len (int): Number of flux components.
        mf_u (int): Maximum single-component flux bound.
        half_integer (bool): Whether to generate doubled odd half-integer
            components.
        n_val (int | None): Defining orthogonal dimension `N` for `"SO"`.
        fix_last_zero (bool): Whether to pin the trailing component to zero.

    Returns:
        list[tuple[int, ...]]: Dominant Weyl-chamber flux tuples.
    """
    if half_integer:
        raw = list(
            itertools.combinations_with_replacement(
                range(2 * mf_u - 1, -2 * mf_u - 1, -2), flux_len
            )
        )
    else:
        raw = list(
            itertools.combinations_with_replacement(
                range(mf_u, -mf_u - 1, -1), flux_len
            )
        )
    out = []
    for m in raw:
        if algebra == "U":
            out.append(m)
        elif algebra == "SU":
            if sum(m) == 0:
                out.append(m)
        elif algebra == "USp":
            if not m or m[-1] >= 0:
                out.append(m)
        elif algebra == "SO":
            n_eff = n_val if n_val is not None else 2 * flux_len
            if n_eff % 2 == 1:
                if not m or m[-1] >= 0:
                    out.append(m)
            elif flux_len <= 1 or m[-2] >= abs(m[-1]):
                out.append(m)
    if fix_last_zero:
        out = [m for m in out if not m or m[-1] == 0]
    return out


def test_estimate_hs_complexity_order_quality_and_hyperedges() -> None:
    """Verify `estimate_hs_complexity` uses `order`, quality, and hyperedges."""
    sig = inspect.signature(mq.estimate_hs_complexity)
    assert sig.parameters["max_flux"].default is None
    assert sig.parameters["order"].default == 10

    q_he_k4 = mq.Quiver(
        ["U(1)", "U(1)", "U(1)", "U(1)", "[2]", "[2]", "[2]", "[2]"],
        [(0, 4, 1), (1, 5, 1), (2, 6, 1), (3, 7, 1)],
        hyperedges=[[0, 1, 2, 3]],
    )
    assert (
        mq.estimate_hs_complexity(q_he_k4, max_flux=3, dp_width_threshold=1)
        is True
    )

    q_a4 = mq.affine_dynkin_quiver("A4")
    assert (
        mq.estimate_hs_complexity(
            q_a4, max_flux=None, order=0, dp_state_threshold=10
        )
        is False
    )
    assert (
        mq.estimate_hs_complexity(
            q_a4, max_flux=None, order=8, dp_state_threshold=10
        )
        is True
    )


def test_branch_evaluation_dynamic_cv_shifts_and_constants() -> None:
    """Verify high-rank negative cut-vertex shifts (> 201) and buffers."""
    # High-rank cut-vertex quiver (arXiv:1305.1829): U(1)-U(18)-U(1) with
    # mult 18 has local_monopole_dim_2x = -324 < -201, exceeding static pad.
    t = sp.Symbol("t", positive=True)
    q_cv18 = mq.Quiver([1, 18, 1], [(0, 1, 18), (1, 2, 18)])
    assert (
        mq.local_monopole_dim_2x(q_cv18, 1, (1,) * 9 + (-1,) * 9) == -324
    )
    hs_cv18 = q_cv18.coulomb_hs(
        order=1, max_flux=1, decoupling_node=0, warn=False
    )
    with patch.object(
        ev, "_get_best_cut_vertex_graph", return_value=None
    ) as mock_nocv18:
        hs_nocv18 = q_cv18.coulomb_hs(
            order=1, max_flux=1, decoupling_node=0, warn=False
        )
    assert mock_nocv18.call_count > 0
    assert hs_cv18.expr == hs_nocv18.expr == 1 + 4 * t

    q_leg = mq.Quiver("1-1")
    _, vals_cb = ev._evaluate_hs_coulomb(
        q_leg,
        max_flux=1,
        order=1,
        decoupling_node=False,
        is_branch_eval=True,
        cut_vertex=1,
        _cv_shifts=np.array([0, 450, 0], dtype=np.int64),
    )
    assert vals_cb.shape[1] >= 454 + 2 + 450
    assert [int(x) for x in vals_cb[1, 454:458]] == [1, 2, 1, 2]

    _, vals_tw = ev._evaluate_hs_twisted_element(
        q_leg,
        (),
        max_flux=1,
        order=1,
        decoupling_node=False,
        is_branch_eval=True,
        cut_cycle_nodes=(1,),
        _cv_shifts=np.array([0, 450, 0], dtype=np.int64),
    )
    assert vals_tw.shape[1] >= 454 + 2 + 450
    assert [int(x) for x in vals_tw[1, 454:458]] == [1, 2, 1, 2]


def test_dfs_bigint_promotion_above_int64_across_all_kernels() -> None:
    """Verify all Numba DFS kernels avoid `int64` wraparound above `2^63-1`."""
    n_ring = 14
    nodes = [10] * n_ring + ["[200]"] * n_ring
    edges = [(i, (i + 1) % n_ring, 1) for i in range(n_ring)] + [
        (i, n_ring + i, 1) for i in range(n_ring)
    ]
    q_ring = mq.Quiver(nodes, edges)
    expected_ring_50 = 717970642188921621738

    dp1 = q_ring.coulomb_hs(
        order=50, max_flux=0, force_dfs=False, num_cpus=1, warn=False
    )[50]
    dfs1 = q_ring.coulomb_hs(
        order=50, max_flux=0, force_dfs=True, num_cpus=1, warn=False
    )[50]
    dfs4 = q_ring.coulomb_hs(
        order=50, max_flux=0, force_dfs=True, num_cpus=4, warn=False
    )[50]
    ref1 = q_ring.coulomb_hs(
        order=50, max_flux=0, refined=True, num_cpus=1, warn=False
    ).unrefine()[50]
    ref4 = q_ring.coulomb_hs(
        order=50, max_flux=0, refined=True, num_cpus=4, warn=False
    ).unrefine()[50]

    assert dp1 == expected_ring_50
    assert dfs1 == expected_ring_50
    assert dfs4 == expected_ring_50
    assert ref1 == expected_ring_50
    assert ref4 == expected_ring_50

    q_br = mq.Quiver(
        [1, 1] + [10] * 14 + ["[4]", "[4]"] + ["[200]"] * 14,
        [(0, 1, 1), (0, 2, 1)]
        + [(2 + i, 2 + (i + 1) % 14, 1) for i in range(14)]
        + [(0, 16, 1), (1, 17, 1)]
        + [(2 + i, 18 + i, 1) for i in range(14)],
    )
    expected_br_50 = 3424941684052057882448

    br_dp1 = q_br.coulomb_hs(
        order=50, max_flux=0, force_dfs=False, num_cpus=1, warn=False
    )[50]
    br_dfs1 = q_br.coulomb_hs(
        order=50, max_flux=0, force_dfs=True, num_cpus=1, warn=False
    )[50]
    br_dfs4 = q_br.coulomb_hs(
        order=50, max_flux=0, force_dfs=True, num_cpus=4, warn=False
    )[50]
    br_ref1 = q_br.coulomb_hs(
        order=50, max_flux=0, refined=True, num_cpus=1, warn=False
    ).unrefine()[50]
    br_ref4 = q_br.coulomb_hs(
        order=50, max_flux=0, refined=True, num_cpus=4, warn=False
    ).unrefine()[50]

    assert br_dp1 == expected_br_50
    assert br_dfs1 == expected_br_50
    assert br_dfs4 == expected_br_50
    assert br_ref1 == expected_br_50
    assert br_ref4 == expected_br_50


def test_flat_slab_dp_4limb_promotion_above_2_pow_104() -> None:
    """Verify flat-slab DP promotes above `2^104` without limb truncation."""
    nodes = [1, 1, 1, 1, 10] + [10] * 10 + [10] * 10 + ["[300]"] * 21
    edges = (
        [(0, 1, 1), (0, 2, 1), (0, 3, 1), (0, 4, 1), (4, 5, 1)]
        + [(5 + i, 5 + i + 1, 1) for i in range(9)]
        + [(4, 15, 1)]
        + [(15 + i, 15 + i + 1, 1) for i in range(9)]
        + [(4, 25, 1)]
        + [(5 + i, 26 + i, 1) for i in range(20)]
    )
    q_tree2 = mq.Quiver(nodes, edges)

    dp1 = q_tree2.coulomb_hs(
        order=85, max_flux=0, force_dfs=False, num_cpus=1, warn=False
    )
    dp4 = q_tree2.coulomb_hs(
        order=85, max_flux=0, force_dfs=False, num_cpus=4, warn=False
    )

    assert dp1[79] == 23652102997077370947217756010568359
    assert dp1[85] == 848038690623839218101198317543782888
    assert dp4[79] == dp1[79]
    assert dp4[85] == dp1[85]

    q_cyc = mq.Quiver(
        [10] * 14 + ["[300]"] * 14,
        [(i, (i + 1) % 14, 1) for i in range(14)]
        + [(i, 14 + i, 1) for i in range(14)],
    )
    c_dp1 = q_cyc.coulomb_hs(
        order=110, max_flux=0, force_dfs=False, num_cpus=1, warn=False
    )
    c_dp4 = q_cyc.coulomb_hs(
        order=110, max_flux=0, force_dfs=False, num_cpus=4, warn=False
    )
    c_dfs1 = q_cyc.coulomb_hs(
        order=110, max_flux=0, force_dfs=True, num_cpus=1, warn=False
    )
    expected_cyc_110 = 4105936283140844008377485589877742
    assert c_dp1[110] > (1 << 105)
    assert c_dp1[110] == c_dfs1[110] == c_dp4[110] == expected_cyc_110


def test_wide_28bit_edge_charges_and_python_fallback() -> None:
    """Verify `edge_t` handles `|q| >= 4096` and `>= 2^28` Python fallback."""
    t = sp.Symbol("t", positive=True)
    q_4096 = mq.Quiver(
        ["U(1)", "U(1)", "[2]", "[2]"],
        [(0, 1, (1, 4096, 1)), (0, 2, 1), (1, 3, 1)],
    )
    assert mq.delta_contribution(q_4096, {0: 1, 1: 0}) == 2049
    hs_4096 = q_4096.coulomb_hs(
        order=2, max_flux=1, decoupling_node=False, warn=False
    )
    expected = 1 + 2 * t + 2 * t ** sp.Rational(3, 2) + 3 * t**2
    assert hs_4096.expr == expected

    big_q = (1 << 28) + 7
    q_huge = mq.Quiver(
        ["U(1)", "U(1)", "[2]", "[2]"],
        [(0, 1, (1, big_q, 1)), (0, 2, 1), (1, 3, 1)],
    )
    hs_huge = q_huge.coulomb_hs(
        order=2, max_flux=1, decoupling_node=False, warn=False
    )
    assert hs_huge.expr == expected


def test_asymmetric_discrete_gauging_branch_factorization() -> None:
    """Verify branch grouping distinguishes asymmetrically gauged legs."""
    t = sp.Symbol("t", positive=True)
    for q_str, mf, expected_poly in [
        (
            "(O+(3)) - (USp(4))([SO(6)]) - (O+(3))",
            None,
            1 + 2 * t + 8 * t**2 + 14 * t**3,
        ),
        (
            "(U(2))([4]) - (U(2))([2]) - (U(2))([4])",
            0,
            1 + 2 * t + 7 * t**2 + 12 * t**3,
        ),
    ]:
        q = mq.Quiver(q_str)
        dg = {"nodes": [0], "action": "charge_conjugation"}
        hs_cv = q.coulomb_hs(
            order=3, max_flux=mf, discrete_gauging=dg, warn=False
        )
        with patch.object(
            ev, "_get_best_cut_vertex_graph", return_value=None
        ) as mock_nocv:
            hs_nocv = q.coulomb_hs(
                order=3, max_flux=mf, discrete_gauging=dg, warn=False
            )
        assert mock_nocv.call_count > 0
        assert hs_cv.expr == hs_nocv.expr == expected_poly

    q_fref = mq.Quiver(
        ["[USp(4)]", "SO(2)", "USp(2)", "SO(2)", "[USp(4)]"],
        [(0, 1, 1), (1, 2, 1), (2, 3, 1), (3, 4, 1)],
    )
    assert (
        q_fref.coulomb_hs(order=2, warn=False).expr
        == 3 + 8 * t + 32 * t**2
    )
    dg_fref = {"action": "flavor_reflection", "flavor_node": 0}
    hs_f_cv = q_fref.coulomb_hs(order=2, discrete_gauging=dg_fref, warn=False)
    with patch.object(
        ev, "_get_best_cut_vertex_graph", return_value=None
    ) as mock_f_nocv:
        hs_f_nocv = q_fref.coulomb_hs(
            order=2, discrete_gauging=dg_fref, warn=False
        )
    assert mock_f_nocv.call_count > 0
    assert hs_f_cv.expr == hs_f_nocv.expr == 3 + 8 * t + 24 * t**2


def test_group_isomorphic_branches_cut_vertex_anchor() -> None:
    """Verify `group_isomorphic_branches` anchors shared cut-vertices."""
    q1 = mq.Quiver("1 - 2 - 3 - 1 - 2 - 3 - 1")
    groups_q1 = mq.group_isomorphic_branches(q1, mq.decompose_branches(q1, 3))
    assert len(groups_q1) == 2

    q2 = mq.Quiver([2, 2, 2], [(0, 1, (1, 2, 1)), (1, 2, (1, 2, 1))])
    groups_q2 = mq.group_isomorphic_branches(q2, mq.decompose_branches(q2, 1))
    assert len(groups_q2) == 2

    q_d4 = mq.affine_dynkin_quiver("D4")
    groups_d4 = mq.group_isomorphic_branches(
        q_d4, mq.decompose_branches(q_d4, 2)
    )
    assert len(groups_d4) == 1
    assert len(groups_d4[0][1]) == 4


def test_factorization_input_validation_and_disconnected_quivers() -> None:
    """Verify `Quiver` validation, disconnected graphs, and node ID checks."""
    bad_quivers: tuple[Any, ...] = (None, "1-2-1", [1, 2])
    for bad_q in bad_quivers:
        with pytest.raises(TypeError, match="Quiver"):
            mq.find_cut_vertices(bad_q)
        with pytest.raises(TypeError, match="Quiver"):
            mq.get_best_cut_vertex(bad_q)
        with pytest.raises(TypeError, match="Quiver"):
            mq.decompose_branches(bad_q, 0)
        with pytest.raises(TypeError, match="Quiver"):
            mq.group_isomorphic_branches(bad_q, [])

    q_disc = mq.Quiver([1, 1, 1, 1], [(0, 1, 1), (2, 3, 1)])
    assert mq.find_cut_vertices(q_disc) == set()
    assert mq.get_best_cut_vertex(q_disc) is None

    q_mix = mq.Quiver([1, 2, 1, 1, 1], [(0, 1, 1), (1, 2, 1), (3, 4, 1)])
    assert mq.get_best_cut_vertex(q_mix) == 1
    branches = mq.decompose_branches(q_mix, 1)
    assert sorted(sorted(b) for b in branches) == [[0, 1], [1, 2]]

    with pytest.raises(ValueError, match="not in the quiver"):
        mq.decompose_branches(q_mix, 99)
    with pytest.raises(ValueError, match="flavor"):
        mq.decompose_branches(mq.Quiver("1-[2]"), 1)

    with pytest.raises(ValueError, match="not in the quiver"):
        mq.group_isomorphic_branches(q_mix, [{0, 99}])
    with pytest.raises(ValueError, match="not in the quiver"):
        mq.group_isomorphic_branches(q_mix, [{0, 1}], cut_vertex=99)


def test_coulomb_dp_and_dfs_max_mem_gb_enforcement() -> None:
    """Verify `max_mem_gb` enforces hard `MemoryError` across DP and DFS."""
    q = mq.t_su(3)
    assert (
        q.coulomb_hs(order=2, max_flux=2, max_mem_gb=8.0, num_cpus=1)[1] == 8
    )

    for cpus in (1, 2):
        with pytest.raises(MemoryError, match=r"memory limit|Memory"):
            q.coulomb_hs(
                order=2,
                max_flux=2,
                force_dfs=False,
                num_cpus=cpus,
                max_mem_gb=1e-9,
                warn=False,
            )
        with pytest.raises(MemoryError, match=r"memory limit|Memory"):
            q.coulomb_hs(
                order=2,
                max_flux=2,
                force_dfs=True,
                num_cpus=cpus,
                max_mem_gb=1e-9,
                warn=False,
            )
        with pytest.raises(MemoryError, match=r"memory limit|Memory"):
            q.coulomb_hs(
                order=2,
                max_flux=2,
                refined=True,
                num_cpus=cpus,
                max_mem_gb=1e-9,
                warn=False,
            )


def test_num_cpus_validation_clamping_and_thread_restoration() -> None:
    """Verify `num_cpus` validation, clamping warning, and thread restore."""
    q = mq.Quiver("1-[2]")
    orig_threads = numba.get_num_threads()
    try:
        bad_types: tuple[Any, ...] = (True, False, 1.5, "2")
        for bad_type in bad_types:
            with pytest.raises(TypeError, match="num_cpus"):
                q.coulomb_hs(order=1, num_cpus=bad_type)
        for bad_val in (0, -1, -8):
            with pytest.raises(ValueError, match="num_cpus"):
                q.coulomb_hs(order=1, num_cpus=bad_val)

        oversub = int(numba.config.NUMBA_NUM_THREADS) + 4
        with pytest.warns(mq.MqtoolsWarning, match="Numba thread pool size"):
            hs = q.coulomb_hs(order=2, num_cpus=oversub)
        assert hs[1] == 3
        assert numba.get_num_threads() == orig_threads

        if int(numba.config.NUMBA_NUM_THREADS) >= 2:
            numba.set_num_threads(2)
            with pytest.raises(MemoryError, match=r"memory limit|Memory"):
                mq.t_su(3).coulomb_hs(
                    order=2,
                    max_flux=2,
                    num_cpus=1,
                    max_mem_gb=1e-9,
                    warn=False,
                )
            assert numba.get_num_threads() == 2
    finally:
        numba.set_num_threads(orig_threads)


def test_estimate_hs_complexity_refined_and_multi_gauge_hyperedges() -> None:
    """Verify `estimate_hs_complexity` handles `refined` and hyperedges."""
    q_tree = mq.t_su(3)
    assert mq.estimate_hs_complexity(q_tree, max_flux=3, refined=False) is False
    assert mq.estimate_hs_complexity(q_tree, max_flux=3, refined=None) is False
    assert mq.estimate_hs_complexity(q_tree, max_flux=3, refined=[]) is False
    assert mq.estimate_hs_complexity(q_tree, max_flux=3, refined=True) is True
    assert mq.estimate_hs_complexity(q_tree, max_flux=3, refined=[0]) is True
    assert q_tree.estimate_hs_complexity(max_flux=3, refined=True) is True

    q_he = mq.Quiver(
        ["U(1)", "U(1)", "U(1)", "[U(2)]"],
        [(0, 3, 1), (1, 3, 1), (2, 3, 1)],
        hyperedges=[{"nodes": [0, 1, 2], "multiplicity": 1}],
    )
    assert (
        mq.estimate_hs_complexity(q_he, max_flux=2, dp_width_threshold=10)
        is True
    )

    q_cyc4 = mq.Quiver(
        [2, 2, 2, 2, "[4]", "[4]", "[4]", "[4]"],
        [
            (0, 1, 1),
            (1, 2, 1),
            (2, 3, 1),
            (3, 0, 1),
            (0, 4, 1),
            (1, 5, 1),
            (2, 6, 1),
            (3, 7, 1),
        ],
    )
    nf_35 = np.array(
        [len(list(mq.generate_fluxes(2, 35)))] * 4, dtype=np.int64
    )
    actual_35 = ev._should_use_dfs_from_active(
        4,
        0,
        np.full(4, -1, dtype=np.int32),
        nf_35,
        nf_35,
        np.array([0, 1, 2, 3], dtype=np.int32),
        np.array([1, 2, 3, 0], dtype=np.int32),
        24,
        False,
        5,
        1000000,
    )
    assert mq.estimate_hs_complexity(q_cyc4, max_flux=35) is actual_35 is True
    assert mq.estimate_hs_complexity(q_cyc4, max_flux=10) is False


def test_orthogonal_global_form_branch_grouping_and_quiver_forwarders() -> None:
    """Verify canonical `'O'` vs `'O+'` branch grouping and forwarders."""
    t = sp.Symbol("t", positive=True)
    q_o_plus = mq.Quiver("(O(2))-(USp(2))([SO(4)])-(O+(2))")
    q_o_plus_exp = mq.Quiver("(O+(2))-(USp(2))([SO(4)])-(O+(2))")
    assert q_o_plus.find_cut_vertices() == {1}
    assert q_o_plus.get_best_cut_vertex() == 1
    branches = q_o_plus.decompose_branches(1)
    grouped = q_o_plus.group_isomorphic_branches(branches, cut_vertex=1)
    assert len(grouped) == 1
    assert len(grouped[0][1]) == 2

    hs_o_plus = q_o_plus.coulomb_hs(order=3)
    with patch.object(
        ev, "_get_best_cut_vertex_graph", return_value=None
    ) as mock_nocv:
        hs_o_plus_nocv = q_o_plus.coulomb_hs(order=3)
    assert mock_nocv.call_count > 0
    assert (
        hs_o_plus.expr
        == hs_o_plus_nocv.expr
        == q_o_plus_exp.coulomb_hs(order=3).expr
        == 1 + 2 * t + 9 * t**2 + 21 * t**3
    )

    q_o_minus = mq.Quiver("(O-(2))-(USp(2))([SO(4)])-(O+(2))")
    grouped_minus = q_o_minus.group_isomorphic_branches(
        q_o_minus.decompose_branches(1), cut_vertex=1
    )
    assert len(grouped_minus) == 2
    with patch.object(
        ev, "_get_best_cut_vertex_graph", return_value=None
    ) as mock_om_nocv:
        hs_om_nocv = q_o_minus.coulomb_hs(order=3)
    assert mock_om_nocv.call_count > 0
    assert (
        q_o_minus.coulomb_hs(order=3).expr
        == hs_om_nocv.expr
        == 1 + 2 * t + 9 * t**2 + 21 * t**3
    )

    # At N=4, framed "Good" O+(4) and O-(4) cut-vertex quivers have distinct
    # discrete-theta Coulomb series with exact CV == NoCV parity
    q_o4_plus = mq.Quiver(
        "(O(4))([USp(6)])-(USp(2))([SO(2)])-(O+(4))([USp(6)])"
    )
    q_o4_minus = mq.Quiver(
        "(O-(4))([USp(6)])-(USp(2))([SO(2)])-(O+(4))([USp(6)])"
    )
    assert q_o4_plus.classify_quiver() == "Good"
    assert q_o4_minus.classify_quiver() == "Good"
    assert (
        len(
            q_o4_plus.group_isomorphic_branches(
                q_o4_plus.decompose_branches(1), cut_vertex=1
            )
        )
        == 1
    )
    assert (
        len(
            q_o4_minus.group_isomorphic_branches(
                q_o4_minus.decompose_branches(1), cut_vertex=1
            )
        )
        == 2
    )
    hs_o4_plus_cv = q_o4_plus.coulomb_hs(order=2)
    with patch.object(
        ev, "_get_best_cut_vertex_graph", return_value=None
    ) as mock_o4p_nocv:
        hs_o4_plus_nocv = q_o4_plus.coulomb_hs(order=2)
    assert mock_o4p_nocv.call_count > 0
    assert hs_o4_plus_cv.expr == hs_o4_plus_nocv.expr == 1 + 5 * t**2

    hs_o4_minus_cv = q_o4_minus.coulomb_hs(order=2)
    with patch.object(
        ev, "_get_best_cut_vertex_graph", return_value=None
    ) as mock_o4m_nocv:
        hs_o4_minus_nocv = q_o4_minus.coulomb_hs(order=2)
    assert mock_o4m_nocv.call_count > 0
    assert hs_o4_minus_cv.expr == hs_o4_minus_nocv.expr == 1 + 4 * t**2


@pytest.mark.slow
def test_three_leg_refined_cut_vertex_factorization_and_kernel_invariants() -> (
    None
):
    """Verify 3-leg refined cut-vertex factorization and Numba invariants."""
    q_b3 = mq.Quiver(
        [1, 2, 1, 1, "[1]"],
        [(0, 1, 1), (2, 1, 1), (3, 1, 1), (1, 4, 1)],
    )
    t, z0, z1, z2, z3 = sp.symbols("t z0 z1 z2 z3")
    leaf_z = {0: z0, 2: z2, 3: z3}
    ord_b3 = 2
    fact_b3 = 0
    rep_b3, maps_b3 = mq.group_isomorphic_branches(
        q_b3, mq.decompose_branches(q_b3, 1)
    )[0]
    assert len(maps_b3) == 3
    assert rep_b3 == {0, 1}
    for m_c in mq.generate_fluxes(rank=2, max_flux=ord_b3):
        loc_2x = mq.local_monopole_dim_2x(q_b3, 1, m_c)
        leg_ord = ord_b3 + max(0, (-loc_2x + 1) // 2)
        p_c = mq.prefactor(m_c, grading_var=t, algebra="U").expand(order=ord_b3)
        z_leg = 0
        for m_l in mq.generate_fluxes(rank=1, max_flux=ord_b3):
            l_2x = mq.local_monopole_dim_2x(q_b3, 0, m_l) + mq.mixing_dim_2x(
                m_l, m_c, edge_weight=1
            )
            if l_2x <= 2 * ord_b3 - loc_2x:
                p_l = mq.prefactor(m_l, grading_var=t, algebra="U").expand(
                    order=leg_ord
                )
                z_leg += (t ** sp.Rational(l_2x, 2)) * (z0 ** sum(m_l)) * p_l
        if z_leg == 0:
            continue
        prod_l = 1
        for mp in maps_b3:
            lid = next(k for k, v in mp.items() if v == 0)
            prod_l = (prod_l * z_leg.subs(z0, leaf_z[lid])).expand(
                order=leg_ord
            )
        fact_b3 += (
            (t ** sp.Rational(loc_2x, 2)) * (z1 ** sum(m_c)) * p_c * prod_l
        ).expand(order=ord_b3)
    assert fact_b3.expand(order=ord_b3) == q_b3.coulomb_hs(
        order=ord_b3, refined=True
    )

    # Behavioral check that branch isomorphism respects NSL charge direction
    q_nsl_asym = mq.Quiver([2, 2, 2], [(0, 1, (1, 2, 1)), (1, 2, (1, 2, 1))])
    q_nsl_sym = mq.Quiver([2, 2, 2], [(0, 1, (1, 2, 1)), (2, 1, (1, 2, 1))])
    assert (
        len(
            mq.group_isomorphic_branches(
                q_nsl_asym, mq.decompose_branches(q_nsl_asym, 1), cut_vertex=1
            )
        )
        == 2
    )
    sym_groups = mq.group_isomorphic_branches(
        q_nsl_sym, mq.decompose_branches(q_nsl_sym, 1), cut_vertex=1
    )
    assert len(sym_groups) == 1 and len(sym_groups[0][1]) == 2
    hs_nsl_cv = q_nsl_asym.coulomb_hs(order=1, max_flux=1, warn=False)
    with patch.object(
        ev, "_get_best_cut_vertex_graph", return_value=None
    ) as mock_nsl_nocv:
        hs_nsl_nocv = q_nsl_asym.coulomb_hs(order=1, max_flux=1, warn=False)
    assert mock_nsl_nocv.call_count > 0
    t_pos = sp.Symbol("t", positive=True)
    assert hs_nsl_cv.expr == hs_nsl_nocv.expr == 4 + 21 * t_pos
    q_nsl_good_asym = mq.Quiver(
        [1, 2, 1, "[6]"],
        [(0, 1, (1, 2, 1)), (1, 2, (1, 2, 1)), (1, 3, 1)],
    )
    q_nsl_good_sym = mq.Quiver(
        [1, 2, 1, "[6]"],
        [(0, 1, (1, 2, 1)), (2, 1, (1, 2, 1)), (1, 3, 1)],
    )
    assert q_nsl_good_asym.classify_quiver() == "Good"
    assert q_nsl_good_sym.classify_quiver() == "Good"
    assert (
        len(
            mq.group_isomorphic_branches(
                q_nsl_good_asym,
                mq.decompose_branches(q_nsl_good_asym, 1),
                cut_vertex=1,
            )
        )
        == 2
    )
    assert (
        len(
            mq.group_isomorphic_branches(
                q_nsl_good_sym,
                mq.decompose_branches(q_nsl_good_sym, 1),
                cut_vertex=1,
            )
        )
        == 1
    )
    hs_nsl_ga_cv = q_nsl_good_asym.coulomb_hs(order=2)
    with patch.object(
        ev, "_get_best_cut_vertex_graph", return_value=None
    ) as mock_nsl_ga_nocv:
        hs_nsl_ga_nocv = q_nsl_good_asym.coulomb_hs(order=2)
    assert mock_nsl_ga_nocv.call_count > 0
    assert (
        hs_nsl_ga_cv.expr
        == hs_nsl_ga_nocv.expr
        == 1 + 5 * t_pos + 17 * t_pos**2
    )

    hs_nsl_gs_cv = q_nsl_good_sym.coulomb_hs(order=2)
    with patch.object(
        ev, "_get_best_cut_vertex_graph", return_value=None
    ) as mock_nsl_gs_nocv:
        hs_nsl_gs_nocv = q_nsl_good_sym.coulomb_hs(order=2)
    assert mock_nsl_gs_nocv.call_count > 0
    assert (
        hs_nsl_gs_cv.expr
        == hs_nsl_gs_nocv.expr
        == 1 + 3 * t_pos + 11 * t_pos**2
    )


def test_edge_potentials_nonnegative_residual() -> None:
    """Verify shifted edge mixing dimensions remain `>= 0` across all modes."""
    rng = np.random.default_rng(42)
    for t_mode in (0, 1, 2, 3, 4):
        for f_scale in (1, 2, 3, 5):
            for sign_bit in (0, 1):
                r_lo = int(rng.integers(1, 5))
                r_hi = int(rng.integers(1, 5))
                q_hi = int(rng.integers(1, 4))
                q_lo = int(rng.integers(1, 4))
                w = int(rng.integers(1, 4))
                packed_t = (
                    t_mode | (q_hi << 4) | (q_lo << 32) | (sign_bit << 60)
                )

                nf = 24
                max_r = max(r_lo, r_hi)
                flux_arr = np.zeros((2, nf, max_r), dtype=np.int32)
                flux_arr[0, :, :r_lo] = rng.integers(-6, 7, size=(nf, r_lo))
                flux_arr[1, :, :r_hi] = rng.integers(-6, 7, size=(nf, r_hi))
                dim2_arr = np.zeros((2, nf), dtype=np.int64)
                ranks = np.array([r_lo, r_hi], dtype=np.int32)
                num_fluxes = np.array([nf, nf], dtype=np.int32)
                edge_u = np.array([0], dtype=np.int32)
                edge_v = np.array([1], dtype=np.int32)
                edge_w = np.array([w], dtype=np.int32)
                edge_t = np.array([packed_t], dtype=np.int64)

                for skip_node in (-1, 0, 1):
                    shifted_d2, pot_hi, pot_lo = _compute_edge_potentials_numba(
                        2,
                        ranks,
                        num_fluxes,
                        flux_arr,
                        dim2_arr,
                        edge_u,
                        edge_v,
                        edge_w,
                        edge_t,
                        f_scale,
                        skip_node,
                    )
                    if skip_node == 0:
                        assert np.all(pot_lo[0] == 0)
                    if skip_node == 1:
                        assert np.all(pot_hi[0] == 0)
                    assert np.array_equal(shifted_d2[0], pot_lo[0])
                    assert np.array_equal(shifted_d2[1], pot_hi[0])

                    for f_hi in range(nf):
                        for f_lo in range(nf):
                            raw_e = (
                                int(
                                    mixing_dim_2x_numba(
                                        flux_arr[1, f_hi],
                                        flux_arr[0, f_lo],
                                        w,
                                        r_hi,
                                        r_lo,
                                        packed_t,
                                    )
                                )
                                // f_scale
                            )
                            res_e = (
                                raw_e
                                - int(pot_hi[0, f_hi])
                                - int(pot_lo[0, f_lo])
                            )
                            assert res_e >= 0, (
                                t_mode,
                                f_scale,
                                sign_bit,
                                skip_node,
                                res_e,
                            )


def test_flat_slab_dp_vs_dfs_and_parallel_parity_on_cyclic_quivers() -> None:
    """Verify DP vs DFS and 1-CPU vs 4-CPU parity across cyclic topologies."""
    t = sp.Symbol("t", positive=True)
    quivers = [
        mq.Quiver([2, 2, 2, 2], [(0, 1, 1), (1, 2, 1), (2, 3, 1), (3, 0, 1)]),
        mq.Quiver(
            [2, 3, 3, 2],
            [(0, 1, 1), (0, 2, 1), (1, 2, 1), (1, 3, 1), (2, 3, 1)],
        ),
        mq.Quiver(
            [3, 3, 4, 2],
            [(0, 1, 1), (0, 2, 1), (1, 2, 1), (2, 3, 1)],
        ),
        mq.Quiver(
            [2, 2, 2, 2],
            [
                (0, 1, 1),
                (0, 2, 1),
                (0, 3, 1),
                (1, 2, 1),
                (1, 3, 1),
                (2, 3, 1),
            ],
        ),
        mq.Quiver([1, 2, "[1]", "[3]"], [(0, 1, 1), (0, 2, 1), (1, 3, 1)]),
    ]
    expected_exprs = [
        6
        + 164 * t
        + 2017 * t**2
        + 15255 * t**3
        + 82825 * t**4
        + 352603 * t**5,
        1
        + 3 * t
        + 4 * t ** sp.Rational(3, 2)
        + 22 * t**2
        + 26 * t ** sp.Rational(5, 2)
        + 96 * t**3
        + 162 * t ** sp.Rational(7, 2)
        + 445 * t**4
        + 788 * t ** sp.Rational(9, 2)
        + 1843 * t**5,
        1
        + 15 * t
        + 14 * t ** sp.Rational(3, 2)
        + 154 * t**2
        + 238 * t ** sp.Rational(5, 2)
        + 1274 * t**3
        + 2476 * t ** sp.Rational(7, 2)
        + 9093 * t**4
        + 19278 * t ** sp.Rational(9, 2)
        + 57000 * t**5,
        1 + 3 * t + 19 * t**2 + 81 * t**3 + 322 * t**4 + 1142 * t**5,
        1
        + 4 * t
        + 4 * t ** sp.Rational(3, 2)
        + 13 * t**2
        + 16 * t ** sp.Rational(5, 2)
        + 37 * t**3
        + 48 * t ** sp.Rational(7, 2)
        + 90 * t**4
        + 116 * t ** sp.Rational(9, 2)
        + 193 * t**5,
    ]
    for q, exp_expr in zip(quivers, expected_exprs, strict=True):
        hs_dp_1 = q.coulomb_hs(
            order=5, force_dfs=False, num_cpus=1, warn=False
        )
        hs_dp_4 = q.coulomb_hs(
            order=5, force_dfs=False, num_cpus=4, warn=False
        )
        hs_dfs_1 = q.coulomb_hs(
            order=5, force_dfs=True, num_cpus=1, warn=False
        )
        hs_dfs_4 = q.coulomb_hs(
            order=5, force_dfs=True, num_cpus=4, warn=False
        )
        assert sp.expand(hs_dp_1.expr - exp_expr) == 0
        assert hs_dp_1 == hs_dp_4 == hs_dfs_1 == hs_dfs_4

        hs_ref_1 = q.coulomb_hs(
            order=3, refined=True, num_cpus=1, warn=False
        )
        hs_ref_4 = q.coulomb_hs(
            order=3, refined=True, num_cpus=4, warn=False
        )
        assert hs_ref_1 == hs_ref_4
        assert hs_ref_1.unrefine() == q.coulomb_hs(
            order=3, refined=False, num_cpus=1, warn=False
        )


def test_dp_hard_memory_error_and_soft_ceiling_fallback() -> None:
    """Verify explicit `max_mem_gb > 0` raises while soft cap signals."""
    q_k4 = mq.Quiver(
        [2, 2, 2, 2],
        [(0, 1, 1), (0, 2, 1), (0, 3, 1), (1, 2, 1), (1, 3, 1), (2, 3, 1)],
    )
    with pytest.raises(MemoryError, match=r"memory limit|Memory"):
        q_k4.coulomb_hs(order=4, max_mem_gb=1e-7, force_dfs=False, warn=False)

    ranks = np.array([1, 1, 1], dtype=np.int32)
    num_fluxes = np.array([4, 4, 4], dtype=np.int32)
    flux_arr = np.zeros((3, 4, 1), dtype=np.int32)
    for f in range(4):
        flux_arr[:, f, 0] = f
    dim2_arr = np.zeros((3, 4), dtype=np.int32)
    coeff_arr = np.ones((3, 4, 5), dtype=np.int64)
    edge_u = np.array([0, 1, 0], dtype=np.int32)
    edge_v = np.array([1, 2, 2], dtype=np.int32)
    edge_w = np.array([1, 1, 1], dtype=np.int32)
    edge_t = np.array([0, 0, 0], dtype=np.int32)
    bits_arr = np.array([3, 3, 3], dtype=np.int32)
    with pytest.raises(_DPSoftMemoryLimitError, match=r"soft|memory|limit"):
        compute_dp_numba(
            3,
            4,
            ranks,
            num_fluxes,
            flux_arr,
            dim2_arr,
            coeff_arr,
            edge_u,
            edge_v,
            edge_w,
            edge_t,
            0,
            1,
            0.0,
            bits_arr,
            num_cpus=1,
            soft_mem_gb=1e-9,
        )


@pytest.mark.slow
def test_framed_k23_bipartite_conditioned_dp_order8_parity() -> None:
    """Verify framed `K_{2,3}` bipartite quivers solve rapidly at `order=8`."""
    q_a = mq.Quiver(
        [3, 4, 4, 4, 1, "[2]"],
        [
            (0, 1, 1),
            (0, 3, 1),
            (1, 2, 1),
            (1, 4, 1),
            (2, 3, 1),
            (3, 4, 1),
            (4, 5, 1),
        ],
    )
    q_b = mq.Quiver(
        [2, 4, 4, 4, 2, "[2]"],
        [
            (0, 1, 1),
            (0, 3, 1),
            (1, 2, 1),
            (1, 4, 1),
            (2, 3, 1),
            (3, 4, 1),
            (4, 5, 1),
        ],
    )

    t_k23 = sp.Symbol("t", positive=True)
    expected_o3 = [
        (
            [1, 0, 21, 0, 280, 0, 2882],
            1 + 21 * t_k23 + 280 * t_k23**2 + 2882 * t_k23**3,
        ),
        (
            [1, 0, 17, 0, 174, 0, 1379],
            1 + 17 * t_k23 + 174 * t_k23**2 + 1379 * t_k23**3,
        ),
    ]
    for q, (exp_o3_list, exp_o3_expr) in zip(
        (q_a, q_b), expected_o3, strict=True
    ):
        hs_dp_3 = q.coulomb_hs(order=3, force_dfs=False, num_cpus=1, warn=False)
        hs_dfs_1 = q.coulomb_hs(order=3, force_dfs=True, num_cpus=1, warn=False)
        hs_dfs_4 = q.coulomb_hs(order=3, force_dfs=True, num_cpus=4, warn=False)
        hs_dp_3_list = q.coulomb_hs(
            order=3, as_list=True, force_dfs=False, num_cpus=1, warn=False
        )
        hs_ref_2 = q.coulomb_hs(
            order=2, refined=True, double_charge=True, num_cpus=1, warn=False
        )
        assert hs_dp_3_list == exp_o3_list
        assert (
            hs_dp_3.expr
            == hs_dfs_1.expr
            == hs_dfs_4.expr
            == exp_o3_expr
        )
        assert [int(hs_ref_2.unrefine()[k]) for k in range(5)] == (
            hs_dp_3_list[:5]
        )

    q_warm = mq.Quiver(
        [1, 1, 1, "[2]"],
        [(0, 1, 1), (1, 2, 1), (2, 0, 1), (0, 3, 1)],
    )
    warm_arr = compute_conditioned_dp_numba(
        3,
        2,
        np.array([1, 1, 1], dtype=np.int32),
        np.array([1, 1, 1], dtype=np.int32),
        np.zeros((3, 1, 1), dtype=np.int32),
        np.zeros((3, 1), dtype=np.int64),
        np.ones((3, 1, 3), dtype=np.int64),
        np.array([0, 1, 2], dtype=np.int32),
        np.array([1, 2, 0], dtype=np.int32),
        np.array([1, 1, 1], dtype=np.int32),
        np.array([0, 0, 0], dtype=np.int64),
        16,
        1,
        num_cpus=2,
    )
    t_warm = sp.Symbol("t", positive=True)
    assert list(warm_arr) == [1, 3, 6]
    assert (
        q_warm.coulomb_hs(order=2, warn=False).expr
        == 1 + 11 * t_warm + 56 * t_warm**2
    )

    t0 = time.perf_counter()
    hs_a_o8 = q_a.coulomb_hs(order=8, as_list=True, num_cpus=1, warn=False)
    elapsed = time.perf_counter() - t0
    assert hs_a_o8 == [
        1,
        0,
        21,
        0,
        280,
        0,
        2882,
        0,
        24991,
        0,
        189884,
        0,
        1292961,
        0,
        7999028,
        0,
        45393426,
    ]
    assert elapsed < 60.0

    hs_a_o8_p3 = q_a.coulomb_hs(order=8, as_list=True, num_cpus=3, warn=False)
    assert hs_a_o8_p3 == hs_a_o8

    hs_b_o4 = q_b.coulomb_hs(order=4, as_list=True, num_cpus=1, warn=False)
    hs_b_o8 = q_b.coulomb_hs(order=8, as_list=True, num_cpus=1, warn=False)
    assert hs_b_o4 == [1, 0, 17, 0, 174, 0, 1379, 0, 9334]
    assert hs_b_o8[:9] == hs_b_o4


@pytest.mark.slow
def test_conditioned_dp_tier_parity_across_multicut_and_branch_topologies(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify cycle-cutset conditioned DP across cyclic cores and branches.

    Args:
        monkeypatch (pytest.MonkeyPatch): Pytest monkeypatch fixture.
    """
    quivers = [
        mq.Quiver(
            [2, 3, 2, 3, 1, "[2]"],
            [
                (0, 1, 1),
                (0, 3, 1),
                (1, 2, 1),
                (1, 4, 1),
                (2, 3, 1),
                (3, 4, 1),
                (4, 5, 1),
            ],
        ),
        mq.Quiver(
            [2, 2, 2, 2, "[2]"],
            [
                (0, 1, 1),
                (0, 2, 1),
                (0, 3, 1),
                (1, 2, 1),
                (1, 3, 1),
                (2, 3, 1),
                (0, 4, 1),
            ],
        ),
        mq.Quiver(
            [2, 2, 1, 2, 2, 2, "[2]"],
            [
                (0, 3, 1),
                (0, 4, 1),
                (0, 5, 1),
                (1, 3, 1),
                (1, 4, 1),
                (1, 5, 1),
                (2, 3, 1),
                (2, 4, 1),
                (2, 5, 1),
                (2, 6, 1),
            ],
        ),
        mq.Quiver(
            [2, 2, 2, 2, 2, 2, 2, 1, "[2]"],
            [
                (0, 1, 1),
                (0, 2, 1),
                (0, 3, 1),
                (1, 2, 1),
                (1, 3, 1),
                (2, 3, 1),
                (3, 4, 1),
                (3, 5, 1),
                (3, 6, 1),
                (4, 5, 1),
                (4, 6, 1),
                (5, 6, 1),
                (6, 7, 1),
                (7, 8, 1),
            ],
        ),
        mq.Quiver(
            [1, 2, 2, "[1]", "[2]"],
            [(0, 1, 1), (1, 2, 1), (2, 0, 1), (0, 3, 1), (1, 4, 1)],
        ),
    ]

    expected_lists = [
        [1, 4, 23, 88, 345, 1180, 3879, 11856, 34602],
        [1, 4, 22, 88, 360],
        [1, 0, 8, 6, 44, 68, 229, 466, 1191],
        [1, 0, 12, 0, 93, 4, 564, 60, 2909],
        [1, 2, 8, 20, 54, 124, 275, 564, 1116],
    ]
    expected = [
        q.coulomb_hs(order=4, force_dfs=True, num_cpus=1, warn=False).to_list()
        for q in quivers
    ]
    assert expected == expected_lists

    def _raise_soft(*_args: object, **_kwargs: object) -> None:
        """Raise `_DPSoftMemoryLimitError` to trigger conditioned DP tier.

        Raises:
            _DPSoftMemoryLimitError: Always raised to force fallback.
        """
        raise _DPSoftMemoryLimitError("forced test fallback")

    orig_cond = ev.compute_conditioned_dp_numba
    orig_cond_br = ev.compute_conditioned_dp_numba_branch
    orig_dfs = ev.compute_dfs_numba
    orig_dfs_par = ev.compute_dfs_parallel_numba
    cond_calls = 0
    dfs_calls = 0

    def _spy_cond(*args: object, **kwargs: object) -> object:
        nonlocal cond_calls
        cond_calls += 1
        return orig_cond(*args, **kwargs)

    def _spy_cond_br(*args: object, **kwargs: object) -> object:
        nonlocal cond_calls
        cond_calls += 1
        return orig_cond_br(*args, **kwargs)

    def _spy_dfs(*args: object, **kwargs: object) -> object:
        nonlocal dfs_calls
        dfs_calls += 1
        return orig_dfs(*args, **kwargs)

    def _spy_dfs_par(*args: object, **kwargs: object) -> object:
        nonlocal dfs_calls
        dfs_calls += 1
        return orig_dfs_par(*args, **kwargs)

    monkeypatch.setattr(ev, "compute_dp_numba", _raise_soft)
    monkeypatch.setattr(ev, "compute_dp_numba_branch", _raise_soft)
    monkeypatch.setattr(ev, "compute_conditioned_dp_numba", _spy_cond)
    monkeypatch.setattr(
        ev, "compute_conditioned_dp_numba_branch", _spy_cond_br
    )
    monkeypatch.setattr(ev, "compute_dfs_numba", _spy_dfs)
    monkeypatch.setattr(ev, "compute_dfs_parallel_numba", _spy_dfs_par)

    for q, exp in zip(quivers, expected_lists, strict=True):
        before = cond_calls
        got_1 = q.coulomb_hs(
            order=4, force_dfs=False, num_cpus=1, warn=False
        ).to_list()
        got_4 = q.coulomb_hs(
            order=4, force_dfs=False, num_cpus=4, warn=False
        ).to_list()
        assert cond_calls >= before + 2
        assert got_1 == exp
        assert got_4 == exp
    assert dfs_calls == 0

    with pytest.raises(MemoryError, match=r"memory limit|Memory"):
        quivers[1].coulomb_hs(
            order=4, max_mem_gb=1e-7, force_dfs=False, warn=False
        )


def test_unitary_rank1_median_edge_potential_tightness() -> None:
    """Verify `(U(4), U(1))` potential uses paired extremal differences."""
    ranks = np.array([1, 4], dtype=np.int32)
    num_fluxes = np.array([3, 3], dtype=np.int32)
    flux_arr = np.zeros((2, 3, 4), dtype=np.int32)
    flux_arr[0, :, 0] = [-1, 0, 1]
    flux_arr[1, 0, :] = [1, 0, 0, 0]
    flux_arr[1, 1, :] = [1, 1, 0, 0]
    flux_arr[1, 2, :] = [2, 1, 0, -1]
    dim2_arr = np.zeros((2, 3), dtype=np.int64)
    edge_u = np.array([0], dtype=np.int32)
    edge_v = np.array([1], dtype=np.int32)
    edge_w = np.array([1], dtype=np.int32)
    edge_t = np.array([0], dtype=np.int64)

    shifted, pot_hi, pot_lo = _compute_edge_potentials_numba(
        2,
        ranks,
        num_fluxes,
        flux_arr,
        dim2_arr,
        edge_u,
        edge_v,
        edge_w,
        edge_t,
        1,
        -1,
    )
    assert np.all(pot_lo[0] == 0)
    assert list(pot_hi[0]) == [1, 2, 4]
    assert list(shifted[1]) == [1, 2, 4]
    for fh in range(3):
        for fl in range(3):
            raw_e = mixing_dim_2x_numba(
                flux_arr[1, fh], flux_arr[0, fl], 1, 4, 1, 0
            )
            assert raw_e - int(pot_hi[0, fh]) - int(pot_lo[0, fl]) >= 0

    coeff_arr = np.ones((2, 3, 5), dtype=np.int64)
    res_direct = compute_conditioned_dp_numba(
        2,
        4,
        ranks,
        num_fluxes,
        flux_arr,
        shifted,
        coeff_arr,
        edge_u,
        edge_v,
        edge_w,
        edge_t,
        64,
        1,
        pot_hi=pot_hi,
        pot_lo=pot_lo,
    )
    assert list(res_direct) == [0, 1, 4, 8, 14]


def test_direct_weyl_chamber_flux_generation_matches_reference() -> None:
    """Verify `_generate_weyl_chamber_fluxes` across classical algebras."""
    cases = [
        ("U", 3, 4, False, None, False),
        ("U", 4, 4, False, None, True),
        ("U", 3, 3, True, None, False),
        ("SU", 4, 4, False, None, False),
        ("SU", 3, 3, True, None, False),
        ("USp", 3, 4, False, None, False),
        ("USp", 2, 3, True, None, False),
        ("SO", 3, 3, False, 7, False),
        ("SO", 3, 3, False, 6, False),
        ("SO", 1, 4, False, 2, False),
        ("SO", 2, 3, True, 4, False),
    ]
    for alg, flen, mf, hi, n_val, fix0 in cases:
        fast = _generate_weyl_chamber_fluxes(
            alg, flen, mf, half_integer=hi, n_val=n_val, fix_last_zero=fix0
        )
        ref = _naive_weyl_fluxes(
            alg, flen, mf, half_integer=hi, n_val=n_val, fix_last_zero=fix0
        )
        assert fast == ref, f"Mismatch for {(alg, flen, mf, hi, n_val, fix0)}"


def test_cached_prefactor_series_2x_hits_and_accuracy() -> None:
    """Verify `_cached_prefactor_series_2x` cache reuse and Casimirs."""
    _cached_prefactor_series_2x.cache_clear()
    # Unbroken U(2) x U(1)^2 Casimir (1 - t)^(-3) (1 - t^2)^(-1) in 2*Delta
    expected_p1 = {
        0: 1,
        2: 3,
        4: 7,
        6: 13,
        8: 22,
        10: 34,
        12: 50,
        14: 70,
        16: 95,
    }
    p1 = prefactor_series_2x((3, 3, 1, -2), 16, "U")
    info1 = _cached_prefactor_series_2x.cache_info()
    p2 = prefactor_series_2x((4, 0, 0, -5), 16, "U")
    info2 = _cached_prefactor_series_2x.cache_info()
    assert p1 == expected_p1
    assert p2 == expected_p1
    assert info2.hits == info1.hits + 1


def test_order_nodes_for_dp_and_active_frontier_bits_exceeding_64() -> None:
    """Verify tree branches with `sum(bits_arr) > 64` peel to 0 core bits."""
    nodes = list(range(8))
    edges = [(i, i + 1) for i in range(7)]
    ranks = {i: i + 1 for i in nodes}
    ordered, num_peeled = _order_nodes_for_dp(
        nodes, edges, ranks, root_node=7
    )
    assert ordered[-1] == 7
    assert num_peeled == 7

    idx_map = {u: idx for idx, u in enumerate(ordered)}
    edge_u = np.array([idx_map[u] for u, _ in edges], dtype=np.int32)
    edge_v = np.array([idx_map[v] for _, v in edges], dtype=np.int32)
    num_fluxes = np.full(8, 512, dtype=np.int32)

    bits_arr, max_frontier_bits = _compute_dp_bits_and_frontier(
        8, num_fluxes, edge_u, edge_v, keep_node_flux=7, is_branch=True
    )
    assert int(np.sum(bits_arr)) == 80 > 64
    assert max_frontier_bits == 0


def test_dp_vs_dfs_agreement_on_tree_branch_and_cyclic_core() -> None:
    """Verify DP and DFS agree on `E_6^(1)` (`arXiv:1311.2945`) and cycles."""
    t = sp.Symbol("t", positive=True)
    q_tree = mq.Quiver(
        [1, 2, 3, 2, 1, 2, 1],
        [(0, 1), (1, 2), (2, 3), (3, 4), (2, 5), (5, 6)],
    )
    hs_dp = q_tree.coulomb_hs(
        order=4, max_flux=4, force_dfs=False, warn=False
    )
    hs_dfs = q_tree.coulomb_hs(
        order=4, max_flux=4, force_dfs=True, warn=False
    )
    exp_e6 = 1 + 78 * t + 2430 * t**2 + 43758 * t**3 + 537966 * t**4
    assert sp.expand(hs_dp.expr - exp_e6) == 0
    assert hs_dp == hs_dfs

    hs_ref_cv = q_tree.coulomb_hs(
        order=2, max_flux=3, refined=True, warn=False
    )
    with patch.object(
        ev, "_get_best_cut_vertex_graph", return_value=None
    ) as mock_ref_nocv:
        hs_ref_nocv = q_tree.coulomb_hs(
            order=2, max_flux=3, refined=True, warn=False
        )
    assert mock_ref_nocv.call_count > 0
    assert hs_ref_cv == hs_ref_nocv
    assert hs_ref_cv.identify_algebra(nodes=q_tree).algebra == "E6"
    assert (
        sp.expand(hs_ref_cv.unrefine().expr - (1 + 78 * t + 2430 * t**2)) == 0
    )

    q_cyc = mq.Quiver(
        [1, 2, 2, 2, "[2]", "[2]"],
        [(0, 1), (1, 2), (2, 3), (3, 1), (2, 4), (3, 5)],
    )
    hs_cyc_dp = q_cyc.coulomb_hs(
        order=3, max_flux=3, force_dfs=False, warn=False
    )
    hs_cyc_dfs = q_cyc.coulomb_hs(
        order=3, max_flux=3, force_dfs=True, warn=False
    )
    exp_cyc = (
        1
        + 6 * t
        + 4 * t ** sp.Rational(3, 2)
        + 27 * t**2
        + 36 * t ** sp.Rational(5, 2)
        + 109 * t**3
    )
    assert sp.expand(hs_cyc_dp.expr - exp_cyc) == 0
    assert hs_cyc_dp == hs_cyc_dfs


def test_wreathed_coulomb_dp_vs_dfs_agreement() -> None:
    """Verify `Z_2`-wreathed `T*Gr(2,4)` mirror (`arXiv:2007.04667`) DP/DFS."""
    t = sp.Symbol("t", positive=True)
    q = mq.Quiver(
        [1, 2, 1, "[2]"],
        [(0, 1), (1, 2), (1, 3)],
    )
    z2_gen = [[(0, 2)]]
    hs_w_dp = mq.hilbert_series_coulomb_branch_wreathed(
        q, order=3, group=z2_gen, max_flux=3, force_dfs=False
    )
    hs_w_dfs = mq.hilbert_series_coulomb_branch_wreathed(
        q, order=3, group=z2_gen, max_flux=3, force_dfs=True
    )
    assert sp.expand(hs_w_dp.expr - (1 + 10 * t + 64 * t**2 + 270 * t**3)) == 0
    assert hs_w_dp == hs_w_dfs


def test_high_rank_affine_and_framed_dynkin_dp_scaling() -> None:
    """Verify high-rank `D_6^(1)`, framed `D_6`, and `E_7^(1)` DP scaling."""
    t = sp.Symbol("t", positive=True)

    q_d6 = mq.affine_dynkin_quiver("D6")
    t0 = time.perf_counter()
    hs_d6 = q_d6.coulomb_hs(order=5, max_flux=5)
    elapsed_d6 = time.perf_counter() - t0
    expected_d6 = (
        1
        + 66 * t
        + 1638 * t**2
        + 23100 * t**3
        + 222156 * t**4
        + 1613898 * t**5
    )
    assert sp.expand(hs_d6.expr - expected_d6) == 0
    assert elapsed_d6 < 20.0

    q_framed = mq.Quiver(
        [1, 2, 3, 4, 2, 2, "[1]"],
        [(0, 1), (1, 2), (2, 3), (3, 4), (3, 5), (3, 6)],
    )
    hs_framed = q_framed.coulomb_hs(order=5, max_flux=5)
    expected_framed = (
        1
        + 66 * t
        + 2133 * t**2
        + 44121 * t**3
        + 656667 * t**4
        + 7544394 * t**5
    )
    assert sp.expand(hs_framed.expr - expected_framed) == 0
    assert q_framed.coulomb_hs(
        order=3, max_flux=3, force_dfs=False
    ) == q_framed.coulomb_hs(order=3, max_flux=3, force_dfs=True)

    q_e7 = mq.affine_dynkin_quiver("E7")
    t0 = time.perf_counter()
    hs_e7 = q_e7.coulomb_hs(order=3, max_flux=3)
    elapsed_e7 = time.perf_counter() - t0
    expected_e7 = 1 + 133 * t + 7371 * t**2 + 238602 * t**3
    assert sp.expand(hs_e7.expr - expected_e7) == 0
    assert elapsed_e7 < 20.0


def test_dp_multilimb_bigint_promotion_beyond_int64() -> None:
    """Verify 4-limb base-`2^26` DP avoids `int64` overflow above `2^63-1`."""
    num_nodes = 3
    order_2x = 2
    ranks = np.array([1, 1, 1], dtype=np.int32)
    num_fluxes = np.array([1, 1, 1], dtype=np.int32)
    flux_arr = np.zeros((3, 1, 1), dtype=np.int32)
    dim2_arr = np.zeros((3, 1), dtype=np.int32)
    coeff_arr = np.zeros((3, 1, 4), dtype=np.int64)
    c_val = 1 << 25
    coeff_arr[:, 0, 0] = c_val
    edge_u = np.array([0, 1], dtype=np.int32)
    edge_v = np.array([1, 2], dtype=np.int32)
    edge_w = np.array([1, 1], dtype=np.int32)
    edge_t = np.array([0, 0], dtype=np.int32)
    bits_arr = np.array([1, 1, 1], dtype=np.int32)

    res_full = compute_dp_numba(
        num_nodes,
        order_2x,
        ranks,
        num_fluxes,
        flux_arr,
        dim2_arr,
        coeff_arr,
        edge_u,
        edge_v,
        edge_w,
        edge_t,
        0,
        1,
        4.0,
        bits_arr,
    )
    assert res_full.dtype == object
    assert int(res_full[0]) == (1 << 75)

    _, res_br = compute_dp_numba_branch(
        num_nodes,
        order_2x,
        ranks,
        num_fluxes,
        flux_arr,
        dim2_arr,
        coeff_arr,
        edge_u,
        edge_v,
        edge_w,
        edge_t,
        0,
        1,
        4.0,
        bits_arr,
        keep_node_flux=2,
        max_cv_shift=0,
    )
    assert res_br.dtype == object
    assert int(res_br[0, 0]) == (1 << 75)


def test_factorization_type_guards_hyperedge_matching_and_flux_counts() -> None:
    """Verify factorization type guards, hyperedge matching, and tie-breaks."""
    q_chain = mq.Quiver("1 - 1 - 1 - 1")
    # Lowest-index tie-breaking when multiple cut vertices yield 2 branches
    assert mq.get_best_cut_vertex(q_chain) == 1

    # Strict bool vs non-int type validation across decompose & group APIs
    bad_cvs: tuple[Any, ...] = (True, False, "1", 1.5)
    for bad_cv in bad_cvs:
        with pytest.raises(TypeError, match="cut_vertex"):
            mq.decompose_branches(q_chain, bad_cv)
        with pytest.raises(TypeError, match="cut_vertex"):
            mq.group_isomorphic_branches(
                q_chain, [{0, 1}], cut_vertex=bad_cv
            )

    bad_branches_seq: tuple[Any, ...] = ("01", b"01", 123)
    for bad_branches in bad_branches_seq:
        with pytest.raises(TypeError, match="branches"):
            mq.group_isomorphic_branches(q_chain, bad_branches)

    bad_branch_items: tuple[Any, ...] = ("01", b"01", 123)
    for bad_branch in bad_branch_items:
        with pytest.raises(TypeError, match="branch"):
            mq.group_isomorphic_branches(q_chain, [bad_branch])

    bad_nodes: tuple[Any, ...] = (True, False, "0", 1.5)
    for bad_node in bad_nodes:
        with pytest.raises(TypeError, match="node index"):
            mq.group_isomorphic_branches(q_chain, [{bad_node, 1}])

    # Asymmetric vs symmetric per-node max_flux on a cut-vertex quiver
    t_mf = sp.Symbol("t", positive=True)
    q_sym_cv = mq.Quiver("(1) - (2)([4]) - (1)")
    assert q_sym_cv.classify_quiver() == "Good"
    hs_asym_cv = q_sym_cv.coulomb_hs(order=2, max_flux={0: 0, 1: 2, 2: 2})
    with patch.object(
        ev, "_get_best_cut_vertex_graph", return_value=None
    ) as mock_asym_nocv:
        hs_asym_nocv = q_sym_cv.coulomb_hs(order=2, max_flux={0: 0, 1: 2, 2: 2})
    assert mock_asym_nocv.call_count > 0
    assert (
        hs_asym_cv.expr
        == hs_asym_nocv.expr
        == q_sym_cv.coulomb_hs(order=2, max_flux={0: 0}).expr
        == 1 + 5 * t_mf + 19 * t_mf**2
    )

    hs_sym_cv = q_sym_cv.coulomb_hs(order=2, max_flux={0: 2, 1: 2, 2: 2})
    with patch.object(
        ev, "_get_best_cut_vertex_graph", return_value=None
    ) as mock_sym_nocv:
        hs_sym_nocv = q_sym_cv.coulomb_hs(order=2, max_flux={0: 2, 1: 2, 2: 2})
    assert mock_sym_nocv.call_count > 0
    assert (
        hs_sym_cv.expr
        == hs_sym_nocv.expr
        == 1 + 7 * t_mf + 35 * t_mf**2
    )

    # Isomorphic hyperedge branches exclude synthetic tuple keys from mappings
    q_he_iso = mq.Quiver(
        ["U(1)", "U(1)", "U(1)", "U(1)", "U(1)"],
        [],
        hyperedges=[
            {"nodes": [0, 1, 2], "multiplicity": 1},
            {"nodes": [0, 3, 4], "multiplicity": 1},
        ],
    )
    br_iso = mq.decompose_branches(q_he_iso, 0)
    grp_iso = mq.group_isomorphic_branches(q_he_iso, br_iso, cut_vertex=0)
    assert len(grp_iso) == 1
    _, maps_iso = grp_iso[0]
    assert len(maps_iso) == 2
    assert all(isinstance(k, int) for mp in maps_iso for k in mp)
    assert {frozenset(mp.keys()) for mp in maps_iso} == {
        frozenset({0, 1, 2}),
        frozenset({0, 3, 4}),
    }

    # Hyperedge K_{1,3} hub (data=None) vs ordinary K_{1,3} star center node
    q_he_vs_star = mq.Quiver(
        ["U(1)", "U(1)", "U(1)", "U(1)", "U(1)", "U(1)"],
        [(0, 3, 1), (3, 4, 1), (3, 5, 1)],
        hyperedges=[{"nodes": [0, 1, 2], "multiplicity": 1}],
    )
    br_mix = mq.decompose_branches(q_he_vs_star, 0)
    grp_mix = mq.group_isomorphic_branches(q_he_vs_star, br_mix, cut_vertex=0)
    assert len(grp_mix) == 2

    # Non-isomorphic hyperedge multiplicities (hyperedge_spec mismatch)
    q_he_mult = mq.Quiver(
        ["U(1)", "U(1)", "U(1)", "U(1)", "U(1)"],
        [],
        hyperedges=[
            {"nodes": [0, 1, 2], "multiplicity": 1},
            {"nodes": [0, 3, 4], "multiplicity": 2},
        ],
    )
    br_mult = mq.decompose_branches(q_he_mult, 0)
    assert (
        len(mq.group_isomorphic_branches(q_he_mult, br_mult, cut_vertex=0))
        == 2
    )

    # Hyperedges with flavor legs: branch-internal vs cut-localized exclusion
    q_he_flav = mq.Quiver(
        ["U(1)", "U(1)", "U(1)", "[U(1)]", "[U(1)]", "[U(1)]"],
        [(0, 1, 1), (0, 2, 1)],
        hyperedges=[
            {"nodes": [0, 1, 3], "multiplicity": 1},
            {"nodes": [0, 4], "multiplicity": 1},
            {"nodes": [0, 2, 5], "multiplicity": 1},
            {"nodes": [3, 4], "multiplicity": 1},
        ],
    )
    br_flav = mq.decompose_branches(q_he_flav, 0)
    assert sorted(sorted(b) for b in br_flav) == [[0, 1, 3], [0, 2, 5]]

    t = sp.Symbol("t", positive=True)
    hs_he_cv = q_he_flav.coulomb_hs(
        order=2, decoupling_node=False, warn=False
    )
    with patch.object(
        ev, "_get_best_cut_vertex_graph", return_value=None
    ) as mock_he_nocv:
        hs_he_nocv = q_he_flav.coulomb_hs(
            order=2, decoupling_node=False, warn=False
        )
    assert mock_he_nocv.call_count > 0
    assert hs_he_cv.expr == hs_he_nocv.expr == 1 + 7 * t + 26 * t**2


def _naive_scaled_weyl_fluxes(
    algebra: str,
    flux_len: int,
    mf_u: int,
    *,
    flux_scale: int = 1,
    flux_residue: int = 0,
    trace_target: int = 0,
    n_val: int | None = None,
    global_form: str | None = None,
    fix_last_zero: bool = False,
) -> list[tuple[int, ...]]:
    """Enumerate scaled dominant Weyl-chamber fluxes via Cartesian filtering.

    Forms the full Cartesian product `[-mf_u * k .. mf_u * k]^flux_len` over
    the residue lattice `M_a == flux_residue (mod flux_scale)` and filters by
    the defining dominant Weyl-chamber inequalities of `algebra`.
    """
    grid = [
        m
        for m in range(mf_u * flux_scale, -mf_u * flux_scale - 1, -1)
        if (m - flux_residue) % flux_scale == 0
    ]
    if algebra == "USp" and (2 * flux_residue) % flux_scale != 0:
        return []
    n_eff = n_val if n_val is not None else 2 * flux_len
    if algebra == "SO":
        if global_form in ("O", "O+", "O-") and flux_residue != 0:
            return []
        if n_eff % 2 == 1 and flux_residue != 0:
            return []
        if (
            n_eff % 2 == 0
            and flux_len >= 2
            and (2 * flux_residue) % flux_scale != 0
        ):
            return []

    out: list[tuple[int, ...]] = []
    for m in itertools.product(grid, repeat=flux_len):
        if any(m[i] < m[i + 1] for i in range(flux_len - 1)):
            continue
        if algebra == "U":
            if fix_last_zero and flux_len >= 1 and m[-1] != flux_residue:
                continue
            out.append(m)
        elif algebra == "SU":
            if sum(m) != trace_target:
                continue
            if fix_last_zero and flux_len >= 1 and m[-1] != flux_residue:
                continue
            out.append(m)
        elif algebra == "USp":
            if flux_len >= 1 and m[-1] < 0:
                continue
            if fix_last_zero and flux_len >= 1 and m[-1] != 0:
                continue
            out.append(m)
        elif algebra == "SO":
            if global_form in ("O", "O+", "O-") or n_eff % 2 == 1:
                if flux_len >= 1 and m[-1] < 0:
                    continue
            elif flux_len >= 2 and m[-2] < abs(m[-1]):
                continue
            if fix_last_zero and flux_len >= 1 and m[-1] != 0:
                continue
            out.append(m)
    return out


def test_resolve_cyclic_flux_cosets_ad_and_trinion_benchmarks() -> None:
    """Verify `Z_k` cyclic flux cosets on published AD and trinion quivers."""
    # 1. (A_3, E_6) affine-E_6 star (arXiv:2203.16550 Sec. 4.1.3):
    # Central SU(3) gives Z_3 flux_scale=3 and 3 cosets r in {0, 1, 2};
    # replacing SU(3) by U(3) quotients out Z_3 by continuous U(1)_diag kernel.
    a3e6_edges = [(0, 1, 1), (1, 2, 1), (2, 3, 1), (3, 4, 1), (2, 5, 1)]
    q_a3e6_su = mq.Quiver(
        ["U(1)", "U(2)", "SU(3)", "U(2)", "U(1)", "U(1)"],
        a3e6_edges,
    )
    exp_a3e6_su = [dict.fromkeys(range(6), r) for r in (0, 1, 2)]
    for cq_spec in (3, [2], {2: 3}):
        k_su, cosets_su = _resolve_cyclic_flux_cosets(
            q_a3e6_su, cyclic_quotient=cq_spec
        )
        assert k_su == 3
        assert cosets_su == exp_a3e6_su

    q_a3e6_u = mq.Quiver(
        ["U(1)", "U(2)", "U(3)", "U(2)", "U(1)", "U(1)"],
        a3e6_edges,
    )
    k_u, cosets_u = _resolve_cyclic_flux_cosets(q_a3e6_u, cyclic_quotient=3)
    assert k_u == 1
    assert cosets_u == [dict.fromkeys(range(6), 0)]

    # 2. (A_5, E_6) 8-gauge-node star (arXiv:2203.16550 Sec. 4.1.2 & App. B):
    # U(1)-U(2)-SU(4)(SU(2))-U(3)-U(2)-SU(2)-U(1) mod Z_2 -> 2 cosets (0, 1).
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
        [
            (0, 1, 1),
            (1, 2, 1),
            (2, 3, 1),
            (2, 4, 1),
            (4, 5, 1),
            (5, 6, 1),
            (6, 7, 1),
        ],
    )
    exp_a5e6 = [dict.fromkeys(range(8), r) for r in (0, 1)]
    for cq_a5e6 in (2, {2: 2, 3: 2, 6: 2}, 4):
        k_56, cosets_56 = _resolve_cyclic_flux_cosets(
            q_a5e6, cyclic_quotient=cq_a5e6
        )
        assert k_56 == 2
        assert cosets_56 == exp_a5e6

    # 3. (A_5, E_8) 8-gauge-node star with central SU(5) (arXiv:2203.16550
    # Sec. 4.3.2): U(1)-U(3)-SU(5)(U(2))-U(4)-U(3)-U(2)-U(1) mod Z_5 (5 cosets).
    q_a5e8 = mq.Quiver(
        [
            "U(1)",
            "U(3)",
            "SU(5)",
            "U(2)",
            "U(4)",
            "U(3)",
            "U(2)",
            "U(1)",
        ],
        [
            (0, 1, 1),
            (1, 2, 1),
            (2, 3, 1),
            (2, 4, 1),
            (4, 5, 1),
            (5, 6, 1),
            (6, 7, 1),
        ],
    )
    k_58, cosets_58 = _resolve_cyclic_flux_cosets(q_a5e8, cyclic_quotient=5)
    assert k_58 == 5
    assert cosets_58 == [dict.fromkeys(range(8), r) for r in range(5)]

    # 4. Multi-D_3(SU(3)) trinion (arXiv:2303.16216 Sec. 2):
    # Three U(1)-U(2) legs glued at central SU(3) (node 0) mod Z_3 -> 3 cosets;
    # attaching fundamental flavor [U(1)] to SU(3) screens Z_3 down to 1 coset.
    trin_edges = [
        (0, 1, 1),
        (1, 2, 1),
        (0, 3, 1),
        (3, 4, 1),
        (0, 5, 1),
        (5, 6, 1),
    ]
    q_trin = mq.Quiver(
        ["SU(3)", "U(2)", "U(1)", "U(2)", "U(1)", "U(2)", "U(1)"],
        trin_edges,
    )
    exp_trin = [dict.fromkeys(range(7), r) for r in (0, 1, 2)]
    for cq_trin in ({0: 3}, [0], 3):
        k_tr, cosets_tr = _resolve_cyclic_flux_cosets(
            q_trin, cyclic_quotient=cq_trin
        )
        assert k_tr == 3
        assert cosets_tr == exp_trin

    q_trin_screened = mq.Quiver(
        ["SU(3)", "U(2)", "U(1)", "U(2)", "U(1)", "U(2)", "U(1)", "[U(1)]"],
        [*trin_edges, (0, 7, 1)],
    )
    k_scr, cosets_scr = _resolve_cyclic_flux_cosets(
        q_trin_screened, cyclic_quotient={0: 3}
    )
    assert k_scr == 1
    assert cosets_scr == [dict.fromkeys(range(7), 0)]

    # 5. Intrinsic node global_form ("PSU(3)", "SU(4)/Z2", "U(3)/Z3") on real
    # mq.Quiver instances, plus strict type/value validation on cyclic_quotient.
    q_psu3 = mq.Quiver(
        ["U(2)", "PSU(3)", "[U(1)]"],
        [(0, 1, 1), (0, 2, (1, 3, -1))],
    )
    k_psu3, cosets_psu3 = _resolve_cyclic_flux_cosets(q_psu3)
    assert k_psu3 == 3
    assert cosets_psu3 == [{0: 0, 1: 0}, {0: 1, 1: 1}, {0: 2, 1: 2}]

    q_su4_z2 = mq.Quiver(
        ["U(2)", "SU(4)/Z2", "PSU(2)"],
        [(0, 1, 1), (1, 2, 1)],
    )
    k_su4_z2, cosets_su4_z2 = _resolve_cyclic_flux_cosets(q_su4_z2)
    assert k_su4_z2 == 2
    assert cosets_su4_z2 == [
        {0: 0, 1: 0, 2: 0},
        {0: 1, 1: 1, 2: 1},
    ]

    q_u3_z3 = mq.Quiver(["U(3)/Z3", "[U(1)]"], [(0, 1, (1, 3, -1))])
    k_u3_z3, cosets_u3_z3 = _resolve_cyclic_flux_cosets(q_u3_z3)
    assert k_u3_z3 == 3
    assert cosets_u3_z3 == [{0: 0}, {0: 1}, {0: 2}]

    q_u3_z3_scr = mq.Quiver(["U(2)", "U(3)/Z3"], [(0, 1, 1)])
    assert _resolve_cyclic_flux_cosets(q_u3_z3_scr) == (1, [{0: 0, 1: 0}])

    for bad_bool in (True, False):
        with pytest.raises(TypeError, match=r"not bool"):
            _resolve_cyclic_flux_cosets(q_trin, cyclic_quotient=bad_bool)
    with pytest.raises(ValueError, match=r">= 1"):
        _resolve_cyclic_flux_cosets(q_trin, cyclic_quotient=0)
    with pytest.raises(ValueError, match=r"divide"):
        _resolve_cyclic_flux_cosets(q_trin, cyclic_quotient={0: 2})
    with pytest.raises(ValueError, match=r"gauge node"):
        _resolve_cyclic_flux_cosets(q_trin_screened, cyclic_quotient=[7])


def test_scaled_weyl_chamber_fluxes_counts_and_flux_int_sum() -> None:
    """Verify scaled Weyl flux enumeration, counts, and `_flux_int_sum`."""
    specs: list[tuple[str, int, int, int | None, str | None]] = [
        ("U", 1, 2, None, None),
        ("U", 3, 2, None, None),
        ("SU", 3, 2, None, None),
        ("SU", 4, 2, None, None),
        ("USp", 2, 2, None, None),
        ("SO", 2, 2, 5, None),
        ("SO", 2, 2, 4, None),
        ("SO", 1, 2, 2, None),
        ("SO", 2, 2, 4, "O+"),
    ]
    for alg, flen, mf, n_val, gform in specs:
        for f_scale in (1, 2, 3, 4):
            for r_u in range(f_scale):
                t_targets = (
                    (-f_scale, 0, f_scale, 1) if alg == "SU" else (0,)
                )
                for t_tgt in t_targets:
                    for fix0 in (False, True):
                        got = _generate_weyl_chamber_fluxes(
                            alg,
                            flen,
                            mf,
                            n_val=n_val,
                            global_form=gform,
                            fix_last_zero=fix0,
                            flux_scale=f_scale,
                            flux_residue=r_u,
                            trace_target=t_tgt,
                        )
                        cnt = _count_weyl_chamber_fluxes(
                            alg,
                            flen,
                            mf,
                            n_val=n_val,
                            global_form=gform,
                            fix_last_zero=fix0,
                            flux_scale=f_scale,
                            flux_residue=r_u,
                            trace_target=t_tgt,
                        )
                        ref = _naive_scaled_weyl_fluxes(
                            alg,
                            flen,
                            mf,
                            flux_scale=f_scale,
                            flux_residue=r_u,
                            trace_target=t_tgt,
                            n_val=n_val,
                            global_form=gform,
                            fix_last_zero=fix0,
                        )
                        assert got == ref, (
                            alg,
                            flen,
                            mf,
                            n_val,
                            gform,
                            f_scale,
                            r_u,
                            t_tgt,
                            fix0,
                        )
                        assert cnt == len(ref)

    # Public generate_fluxes yields exact sp.Rational(M_a, k) tuples for k > 1
    rat_psu3 = list(
        generate_fluxes(
            2,
            1,
            algebra="SU",
            N=3,
            global_form="PSU",
            flux_scale=3,
            flux_residue=1,
            trace_target=0,
        )
    )
    assert rat_psu3 == [
        (sp.Rational(1, 3), sp.Rational(1, 3), sp.Rational(-2, 3))
    ]

    # _flux_int_sum: legacy 3-positional calls + generalized flux_scale/residue
    assert _flux_int_sum((3, 1, -1), True, True) == 0
    assert _flux_int_sum((4, 2, 0), True, False) == 3
    assert _flux_int_sum((2, -1, 0), False, False) == 1
    for f_scale in (1, 2, 3, 5):
        for r_u in range(f_scale):
            n_parts = (3, 0, -2, 1)
            scaled_m = tuple(f_scale * n_a + r_u for n_a in n_parts)
            assert (
                _flux_int_sum(
                    scaled_m, flux_scale=f_scale, flux_residue=r_u
                )
                == sum(n_parts)
            )

    # Numba Python entrypoints reject flux_scale < 1 and coerce legacy bools
    ranks_1 = np.array([1], dtype=np.int32)
    nf_1 = np.array([1], dtype=np.int32)
    farr_1 = np.zeros((1, 1, 1), dtype=np.int32)
    d2_1 = np.zeros((1, 1), dtype=np.int32)
    carr_1 = np.ones((1, 1, 3), dtype=np.int64)
    eu_0 = np.empty(0, dtype=np.int32)
    et_0 = np.empty(0, dtype=np.int64)
    bits_1 = np.array([1], dtype=np.int32)
    for bad_scale in (0, -1):
        with pytest.raises(ValueError, match=r"flux_scale must be >= 1"):
            compute_dp_numba(
                1,
                2,
                ranks_1,
                nf_1,
                farr_1,
                d2_1,
                carr_1,
                eu_0,
                eu_0,
                eu_0,
                et_0,
                0,
                bad_scale,
                0.0,
                bits_1,
            )
        with pytest.raises(ValueError, match=r"flux_scale must be >= 1"):
            compute_conditioned_dp_numba(
                1,
                2,
                ranks_1,
                nf_1,
                farr_1,
                d2_1,
                carr_1,
                eu_0,
                eu_0,
                eu_0,
                et_0,
                0,
                bad_scale,
            )
        with pytest.raises(ValueError, match=r"flux_scale must be >= 1"):
            compute_dfs_numba(
                1,
                2,
                ranks_1,
                nf_1,
                farr_1,
                d2_1,
                carr_1,
                eu_0,
                eu_0,
                eu_0,
                et_0,
                0,
                bad_scale,
            )
    # 2-node, 1-edge DFS input with scaled flux M_0 = 2, M_1 = 0 so
    # 2 * Delta_edge // flux_scale lands at degree 2 (False/1) vs 1 (True/2).
    ranks_2 = np.array([1, 1], dtype=np.int32)
    nf_2 = np.array([1, 1], dtype=np.int32)
    farr_2 = np.array([[[2]], [[0]]], dtype=np.int32)
    d2_2 = np.zeros((2, 1), dtype=np.int32)
    carr_2 = np.zeros((2, 1, 3), dtype=np.int64)
    carr_2[:, 0, 0] = 1
    eu_1 = np.array([0], dtype=np.int32)
    ev_1 = np.array([1], dtype=np.int32)
    ew_1 = np.array([1], dtype=np.int32)
    et_1 = np.array([0], dtype=np.int64)
    dfs_2 = (
        2,
        2,
        ranks_2,
        nf_2,
        farr_2,
        d2_2,
        carr_2,
        eu_1,
        ev_1,
        ew_1,
        et_1,
        0,
    )
    assert list(compute_dfs_numba(*dfs_2, False)) == [0, 0, 1]
    assert list(compute_dfs_numba(*dfs_2, 1)) == [0, 0, 1]
    assert list(compute_dfs_numba(*dfs_2, True)) == [0, 1, 0]
    assert list(compute_dfs_numba(*dfs_2, 2)) == [0, 1, 0]


def test_unitary_full_and_partial_hl_tail_collapse_and_cut_vertex() -> None:
    """Verify full/partial unitary HL tail collapse, algebra ID, and tie-breaks.

    Tests full Hall--Littlewood leg replacement on affine `E_6^(1)` (`L = 2`),
    Sicilian `T_4` (`L = 3`, `interior_rank_sum = 6`), and Sicilian `T_5`
    (`L = 4`) against `arXiv:1403.0585` Section 3 and `arXiv:1403.2384`;
    partial tail replacement on an asymmetric `U(4)` star with two
    `T_[1^4][SU(4)]` legs and one framed `U(2) - [2]` non-`T_rho` leg;
    `hilbert_series(branch="both", method="hall_littlewood")` and invalid
    `method` validation; and `get_best_cut_vertex` Hall--Littlewood tail
    tie-breaking.
    """
    t = sp.Symbol("t", positive=True)

    # 1a. Full HL replacement on E_6^(1), Sicilian T_4, and Sicilian T_5
    q_e6 = mq.Quiver.affine("E6")
    hs_e6_m = q_e6.coulomb_hs(order=2, refined=True, method="monopole")
    hs_e6_hl = q_e6.coulomb_hs(order=2, refined=True, method="hall_littlewood")
    hs_e6_dir = q_e6.hall_littlewood_hs(order=2, refined=True)
    assert hs_e6_m == hs_e6_hl
    assert hs_e6_m == hs_e6_dir
    exp_e6 = 1 + 78 * t + 2430 * t**2
    assert sp.expand(hs_e6_m.unrefine().expr - exp_e6) == 0
    assert hs_e6_m.identify_algebra().algebra == "E6"
    assert hs_e6_hl.identify_algebra().algebra == "E6"
    assert hs_e6_dir.identify_algebra().algebra == "E6"

    # Sicilian T_4: 45 = 3*15 moment maps at t^1, 128 = 2*4^3 trifundamentals
    # at t^(3/2), and 1249 = 45*46//2 + 6^3 - 2 at t^2 (arXiv:1403.2384).
    q_t4 = mq.star_quiver([[1] * 4] * 3)
    exp_t4 = 1 + 45 * t + 128 * t ** sp.Rational(3, 2) + 1249 * t**2
    for m_name in ("auto", "hall_littlewood", "monopole"):
        hs_t4 = q_t4.coulomb_hs(order=2, method=m_name)
        assert sp.expand(hs_t4.expr - exp_t4) == 0
    hs_t4_ref = q_t4.coulomb_hs(order=1, refined=True, method="auto")
    assert sp.expand(hs_t4_ref.unrefine().expr - (1 + 45 * t)) == 0
    assert hs_t4_ref.identify_algebra().algebra == "A3 + A3 + A3"

    q_t5 = mq.star_quiver([[1] * 5] * 3)
    assert sp.expand(
        q_t5.coulomb_hs(order=1, method="auto").expr - (1 + 72 * t)
    ) == 0
    assert sp.expand(
        q_t5.coulomb_hs(order=1, method="monopole").expr - (1 + 72 * t)
    ) == 0
    assert (
        q_t5.coulomb_hs(order=1, refined=True, method="auto")
        .identify_algebra()
        .algebra
        == "A4 + A4 + A4"
    )

    # 1b. Partial HL tail replacement on central U(4) with non-T_rho U(2)-[2]
    q_asym = mq.Quiver(
        [
            "U(4)",
            "U(3)",
            "U(2)",
            "U(1)",
            "U(3)",
            "U(2)",
            "U(1)",
            "U(2)",
            "[2]",
        ],
        [
            (0, 1),
            (1, 2),
            (2, 3),
            (0, 4),
            (4, 5),
            (5, 6),
            (0, 7),
            (7, 8),
        ],
    )
    exp_asym = 1 + 64 * t + 2159 * t**2
    for m_name in ("monopole", "auto", "hall_littlewood"):
        assert (
            sp.expand(q_asym.coulomb_hs(order=2, method=m_name).expr - exp_asym)
            == 0
        )
    hs_asym_m = q_asym.coulomb_hs(order=2, refined=True, method="monopole")
    hs_asym_a = q_asym.coulomb_hs(order=2, refined=True, method="auto")
    hs_asym_h = q_asym.coulomb_hs(
        order=2, refined=True, method="hall_littlewood"
    )
    assert hs_asym_m == hs_asym_a
    assert hs_asym_a == hs_asym_h
    assert sp.expand(hs_asym_a.unrefine().expr - exp_asym) == 0
    assert hs_asym_m.identify_algebra().algebra == "A7 + U1"
    assert hs_asym_a.identify_algebra().algebra == "A7 + U1"
    assert hs_asym_h.identify_algebra().algebra == "A7 + U1"

    # 1c. branch="both" with method="hall_littlewood" + invalid method guards
    q_tsu3 = mq.t_su([1, 1, 1])
    hs_c, hs_h = q_tsu3.hilbert_series(
        branch="both", order=2, refined=True, method="hall_littlewood"
    )
    exp_tsu3 = (
        sp.series((1 - t**2) * (1 - t**3) / (1 - t) ** 8, t, 0, 3).removeO()
    )
    assert sp.expand(exp_tsu3 - (1 + 8 * t + 35 * t**2)) == 0
    assert sp.expand(hs_c.unrefine().expr - exp_tsu3) == 0
    assert (
        sp.expand(
            hs_h.unrefine().expr.subs(hs_h.grading_var, t) - exp_tsu3
        )
        == 0
    )
    assert hs_c.identify_algebra().algebra == "A2"

    with pytest.raises(ValueError, match="method"):
        q_tsu3.coulomb_hs(order=1, method="invalid")
    with pytest.raises(ValueError, match="method"):
        mq.hilbert_series(
            q_tsu3, branch="higgs", order=1, method="hall_littlewood"
        )

    # 1d. get_best_cut_vertex Hall-Littlewood tail tie-breaking
    assert mq.get_best_cut_vertex(mq.Quiver("1 - 1 - 1 - 1")) == 1
    assert mq.get_best_cut_vertex(mq.Quiver("[2] - 2 - 4 - 3 - 2 - 1")) == 2
    q_bad_cv = mq.Quiver(
        ["[2]", "U(2)", "SO(5)", "USp(4)", "SO(3)", "USp(2)", "SO(1)"],
        [(0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (5, 6)],
    )
    assert mq.get_best_cut_vertex(q_bad_cv) == 2


def test_mode_b_bad_t_so_odd_and_dp_usp_flavor_bridged_mirrors() -> None:
    """Verify Mode B standalone bad `T[SO(2N+1)]` and `D_p(USp(2N))` mirrors.

    Validates Mode B Hall--Littlewood evaluation on standalone bad `T[SO(5)]`
    and `T[SO(7)]` quivers (`arXiv:2505.03875` Section 6.2) against their 3d
    mirror `T[USp(2N)]` Higgs branch Hilbert series and regular nilpotent
    cone closed forms, as well as `[SO(1)]`-flavor-bridged 3d mirrors of
    `D_1(USp(2))`, `D_2(USp(2))`, `D_3(USp(2))`, `D_5(USp(4))`
    (`arXiv:2208.11130` Section 3.2.1 Eqs. (3.31)--(3.33)), and the shortened
    `[2N-2, 2]` puncture-closure mirror (`arXiv:2208.11130` Section 3.3.2
    Eq. (3.40); `arXiv:1403.0585` Appendix C.4).
    """
    t = sp.Symbol("t", positive=True)
    tau = sp.Symbol("tau", positive=True)

    # 2a. Standalone bad T[SO(5)] (N=2) and T[SO(7)] (N=3)
    q_tso5 = mq.t_so_odd([1] * 4)
    exp_nil_b2 = (
        sp.series((1 - t**2) * (1 - t**4) / (1 - t) ** 10, t, 0, 3).removeO()
    )
    assert sp.expand(exp_nil_b2 - (1 + 10 * t + 54 * t**2)) == 0
    hs_tso5 = q_tso5.coulomb_hs(order=2)
    hs_tusp4_hb = mq.t_usp([1] * 5, [1] * 4).higgs_hs(order=2)
    assert sp.expand(hs_tso5.expr - exp_nil_b2) == 0
    assert (
        sp.expand(
            hs_tso5.expr
            - hs_tusp4_hb.expr.subs(hs_tusp4_hb.grading_var, t)
        )
        == 0
    )
    hs_tso5_ref = q_tso5.coulomb_hs(order=2, refined=True)
    assert sp.expand(hs_tso5_ref.unrefine().expr - exp_nil_b2) == 0
    assert hs_tso5_ref.identify_algebra().algebra == "B2"

    q_tso7 = mq.t_so_odd([1] * 6)
    hs_tso7_ref = q_tso7.coulomb_hs(order=1, refined=True)
    hs_tusp6_hb = mq.t_usp([1] * 7, [1] * 6).higgs_hs(order=1)
    assert sp.expand(hs_tso7_ref.unrefine().expr - (1 + 21 * t)) == 0
    assert (
        sp.expand(
            hs_tso7_ref.unrefine().expr
            - hs_tusp6_hb.expr.subs(hs_tusp6_hb.grading_var, t)
        )
        == 0
    )
    assert hs_tso7_ref.identify_algebra().algebra == "C3"

    # 2b. [SO(1)]-flavor-bridged D_p(USp(2N)) 3d mirrors (arXiv:2208.11130)
    q_d1 = mq.Quiver(
        ["SO(1)", "USp(2)", "[SO(1)]", "U(1)"],
        [(0, 1), (1, 2), (1, 3)],
    )
    exp_d1 = (
        sp.series(1 / (1 - tau) ** 4, tau, 0, 5)
        .removeO()
        .subs(tau, t ** sp.Rational(1, 2))
    )
    assert (
        sp.expand(
            exp_d1
            - (
                1
                + 4 * t ** sp.Rational(1, 2)
                + 10 * t
                + 20 * t ** sp.Rational(3, 2)
                + 35 * t**2
            )
        )
        == 0
    )
    assert sp.expand(q_d1.coulomb_hs(order=2).expr - exp_d1) == 0

    # D_2(USp(2)) == (A_1, D_4): minimal su(3) nilpotent orbit
    q_d2 = mq.Quiver(
        ["SO(1)", "USp(2)", "[SO(1)]", "U(1)", "[1]"],
        [(0, 1), (1, 2), (1, 3), (3, 4)],
    )
    hs_d2_ref = q_d2.coulomb_hs(order=2, refined=True)
    assert sp.expand(hs_d2_ref.unrefine().expr - (1 + 8 * t + 27 * t**2)) == 0
    assert hs_d2_ref.identify_algebra().algebra == "A2"

    # D_3(USp(2)) == (A_1, D_6): Eq. (3.32) vs unitary mirror Eq. (3.33)
    q_d3 = mq.Quiver(
        ["SO(1)", "USp(2)", "[SO(1)]", "U(1)", "[2]"],
        [(0, 1), (1, 2), (1, 3), (3, 4)],
    )
    q_d3_unitary_mir = mq.Quiver("[1] - 1 - 1 - [2]")
    exp_d3 = (
        1
        + 4 * t
        + 4 * t ** sp.Rational(3, 2)
        + 9 * t**2
        + 12 * t ** sp.Rational(5, 2)
        + 22 * t**3
    )
    assert sp.expand(q_d3.coulomb_hs(order=3).expr - exp_d3) == 0
    assert sp.expand(q_d3_unitary_mir.coulomb_hs(order=3).expr - exp_d3) == 0
    hs_d3_ref = q_d3.coulomb_hs(order=2, refined=True)
    assert len(hs_d3_ref.fugacities) == 2
    assert any(s.name.startswith("z") for s in hs_d3_ref.fugacities)
    assert any(s.name.startswith("x") for s in hs_d3_ref.fugacities)
    assert hs_d3_ref.identify_algebra().algebra == "A1 + U1"

    # D_5(USp(4)): Eq. (3.31) with N=2, p=5 (flavor USp(4) x U(1), dim 11).
    # At order=3, non-zero U(1) bridge flux m = +-1 at C_2 flux n = (1, 1)
    # adds 10 * t^3 on top of the m = 0 nilpotent-cone x U(1) series.
    q_d5 = mq.Quiver(
        ["SO(1)", "USp(2)", "SO(3)", "USp(4)", "[SO(1)]", "U(1)", "[2]"],
        [(0, 1), (1, 2), (2, 3), (3, 4), (3, 5, 2), (5, 6)],
    )
    exp_d5 = (
        sp.series((1 - t**2) * (1 - t**4) / (1 - t) ** 11, t, 0, 4).removeO()
        + 10 * t**3
    )
    assert sp.expand(exp_d5 - (1 + 11 * t + 65 * t**2 + 285 * t**3)) == 0
    assert sp.expand(q_d5.coulomb_hs(order=3).expr - exp_d5) == 0
    assert (
        q_d5.coulomb_hs(order=2, refined=True).identify_algebra().algebra
        == "B2 + U1"
    )

    # Shortened [2N-2, 2] puncture-closure mirror: Section 3.3.2 Eq. (3.40)
    # (and arXiv:1403.0585 Appendix C.4 for the T_[2,2][SO(5)] tail).
    q_22_so = mq.Quiver(
        ["SO(1)", "USp(2)", "[SO(1)]", "U(1)", "[1]", "U(1)", "[1]"],
        [(0, 1), (1, 2), (1, 3), (3, 4), (1, 5), (5, 6)],
    )
    q_22_o = mq.Quiver(
        ["O(1)", "USp(2)", "[SO(1)]", "U(1)", "[1]", "U(1)", "[1]"],
        [(0, 1), (1, 2), (1, 3), (3, 4), (1, 5), (5, 6)],
    )
    exp_22 = (
        1
        + 3 * t
        + 8 * t ** sp.Rational(3, 2)
        + 12 * t**2
        + 24 * t ** sp.Rational(5, 2)
        + 48 * t**3
    )
    hs_22_so_auto = q_22_so.coulomb_hs(order=3, method="auto")
    hs_22_so_mono = q_22_so.coulomb_hs(order=3, method="monopole")
    assert sp.expand(hs_22_so_auto.expr - exp_22) == 0
    assert sp.expand(hs_22_so_mono.expr - exp_22) == 0
    assert sp.expand(q_22_o.coulomb_hs(order=3).expr - exp_22) == 0
    # In method="monopole", O(1) = Z_2 projects USp(2) fluxes to even n >= 0.
    exp_22_o_mono = (
        1
        + 2 * t
        + 4 * t ** sp.Rational(3, 2)
        + 5 * t**2
        + 12 * t ** sp.Rational(5, 2)
        + 25 * t**3
    )
    assert (
        sp.expand(
            q_22_o.coulomb_hs(order=3, method="monopole").expr - exp_22_o_mono
        )
        == 0
    )
    assert (
        q_22_o.coulomb_hs(order=2, refined=True).identify_algebra().algebra
        == "U1 + U1 + U1"
    )


def test_orthosymplectic_continuous_hl_refinement_and_mixed_warnings() -> None:
    """Verify continuous orthosymplectic HL refinement and mixed warnings.

    Benchmarks partial Hall--Littlewood tail collapse on the orthosymplectic
    magnetic quiver of Theory 1 in `arXiv:2504.03830` Section 5 Eq. (5.15)
    against Eq. (5.18) `PE[(7 + 8*w)*t + (13 + 16*w)*t^2]` (`w^2 = 1`) and its
    unitary magnetic quiver dual Eq. (5.2), and checks both mixed
    orthosymplectic-unitary refinement warning messages on `Good` quivers
    against independent monopole oracles.
    """
    t = sp.Symbol("t", positive=True)
    w = sp.Symbol("w", positive=True)

    # 3a. Theory 1 of arXiv:2504.03830 Sec. 5 Eq. (5.15): partial HL collapse
    q_th1 = mq.Quiver(
        ["SO(2)", "USp(2)", "SO(6)", "USp(2)", "SO(2)", "USp(8)"],
        [
            (0, 1),
            (1, 2),
            (2, 3),
            (3, 4),
            (2, 5),
            (5, 5, (1, 1, "antisymmetric")),
        ],
    )
    # PE[(7 + 8*w)*t + (13 + 16*w)*t^2] expanded to t^2 using w^2 = 1:
    # coeff(t^2) = (13 + 16*w) + (7 + 8)/2 + (7 + 8*w)^2/2 = 77 + 72*w
    exp_th1_w = 1 + (7 + 8 * w) * t + (77 + 72 * w) * t**2
    hs_th1_mono_w = q_th1.coulomb_hs(order=2, refined="w", method="monopole")
    hs_th1_auto_w = q_th1.coulomb_hs(order=2, refined="w", method="auto")
    assert sp.expand(hs_th1_mono_w.expr - exp_th1_w) == 0
    assert sp.expand(hs_th1_auto_w.expr - exp_th1_w) == 0

    hs_th1_ref = q_th1.coulomb_hs(order=2, refined=True)
    cont_fugs = [s for s in hs_th1_ref.fugacities if s != w]
    assert w in hs_th1_ref.fugacities
    assert len(cont_fugs) == 2
    assert all(s.name.startswith("x") for s in cont_fugs)
    assert (
        sp.expand(hs_th1_ref.expr.subs(dict.fromkeys(cont_fugs, 1)) - exp_th1_w)
        == 0
    )

    q_th1_unitary = mq.Quiver(
        ["U(2)", "U(4)", "U(2)", "U(4)"],
        [(0, 1), (1, 2), (1, 3), (3, 3)],
    )
    exp_th1_unr = 1 + 15 * t + 149 * t**2
    assert sp.expand(hs_th1_ref.unrefine().expr - exp_th1_unr) == 0
    assert (
        sp.expand(q_th1_unitary.coulomb_hs(order=2).expr - exp_th1_unr) == 0
    )
    assert hs_th1_ref.identify_algebra().algebra == "A3"

    # 3b. Mixed orthosymplectic-unitary refinement warnings on Good quivers
    q_mix_no_hl = mq.Quiver("SO(2) - (2) - SO(2)")
    with pytest.warns(
        mq.MqtoolsWarning,
        match="purely via the discrete Z2 fugacity 'w'",
    ):
        hs_no_hl = q_mix_no_hl.coulomb_hs(order=1, refined=True)
    assert hs_no_hl.fugacities == (w,)
    assert sp.expand(hs_no_hl.expr - (1 + (5 + 4 * w) * t)) == 0

    q_mix_hl = mq.Quiver(
        ["SO(2)", "USp(2)", "SO(6)", "USp(2)", "SO(2)", "U(4)"],
        [(0, 1), (1, 2), (2, 3), (3, 4), (2, 5), (5, 5)],
    )
    with pytest.warns(
        mq.MqtoolsWarning,
        match="continuous Hall-Littlewood fugacities associated to recognized",
    ):
        hs_mix_hl = q_mix_hl.coulomb_hs(order=1, refined=True)
    x_fugs = [s for s in hs_mix_hl.fugacities if s != w]
    assert len(x_fugs) == 2
    assert all(s.name.startswith("x") for s in x_fugs)
    x_a, x_b = x_fugs
    exp_mix_hl = 1 + t * (3 + x_a**2 + x_a ** (-2) + x_b**2 + x_b ** (-2))
    assert sp.expand(hs_mix_hl.expr - exp_mix_hl) == 0
    with pytest.warns(
        mq.MqtoolsWarning,
        match="purely via the discrete Z2 fugacity 'w'",
    ):
        hs_mix_mo = q_mix_hl.coulomb_hs(order=1, refined="w", method="monopole")
    assert sp.expand(hs_mix_mo.expr - (1 + 7 * t)) == 0
    assert (
        sp.expand(
            hs_mix_hl.expr.subs(dict.fromkeys(x_fugs, 1)) - hs_mix_mo.expr
        )
        == 0
    )
    assert sp.expand(hs_mix_hl.unrefine().expr - (1 + 7 * t)) == 0

    q_mix_hl_w = mq.Quiver(
        ["SO(2)", "USp(2)", "SO(4)", "USp(2)", "SO(2)", "U(2)"],
        [(0, 1), (1, 2), (2, 3), (3, 4), (2, 5)],
    )
    with pytest.warns(
        mq.MqtoolsWarning,
        match="continuous Hall-Littlewood fugacities associated to recognized",
    ):
        hs_mix_hl_w = q_mix_hl_w.coulomb_hs(order=1, refined=True)
    xw_fugs = [s for s in hs_mix_hl_w.fugacities if s != w]
    assert w in hs_mix_hl_w.fugacities
    assert len(xw_fugs) == 4
    assert all(s.name.startswith("x") for s in xw_fugs)
    with pytest.warns(
        mq.MqtoolsWarning,
        match="purely via the discrete Z2 fugacity 'w'",
    ):
        hs_mix_w_mo = q_mix_hl_w.coulomb_hs(
            order=1, refined="w", method="monopole"
        )
    assert sp.expand(hs_mix_w_mo.expr - (1 + (15 + 8 * w) * t)) == 0
    assert (
        sp.expand(
            hs_mix_hl_w.expr.subs(dict.fromkeys(xw_fugs, 1))
            - hs_mix_w_mo.expr
        )
        == 0
    )
