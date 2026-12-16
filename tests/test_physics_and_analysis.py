"""Unit tests for physical invariants, anomalies, and topological analysis."""

from __future__ import annotations

import json
import warnings
from collections.abc import Callable
from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace

import pytest
import sympy as sp

import mqtools as mq
from mqtools import (
    Quiver,
    QuiverNode,
    SubgroupList,
    SymmetryGroup,
    compute_excess,
    dim_cb,
    dim_hb,
)
from mqtools.hilbert_series.branches.coulomb.core import (
    _warn_if_unexpected_c0,
)
from mqtools.physics import (
    _classify_non_alternating_os_monopole,
    _compute_abelian_matter_kernel,
    _compute_gauge_lacing_ratios,
    _compute_node_excess,
    _count_decoupled_u1,
    _diagnose_higgs_branch,
    _find_parity_anomalous_nodes,
    _has_collective_bad_monopole,
    _has_collective_ugly_monopole,
    _has_collective_zero_monopole,
    _has_decoupled_u1,
    _has_uncharged_abelian_gauge_kernel,
    _is_u1_or_trivial_node,
    _long_root_dynkin_index,
    _node_rep_dim_and_index,
    _self_dual_node_fs,
    _unpack_edge_channels,
    _unpack_self_loop_channels,
    _unpack_self_loop_weight,
    _warn_parity_anomaly,
    classify_quiver,
)


def test_self_loop_excess_and_charge_scaling() -> None:
    """Verify self-loop Dynkin indices and charge scaling in node excess."""
    assert Quiver("(SU(3))@3asym").excess == {0: -2}
    assert Quiver("(SU(3))@3asym").status == "Bad"
    assert Quiver("(SU(2))@asym").excess == {0: -3}
    assert Quiver("(SU(2))@sym").excess == {0: 1}
    assert Quiver("(SU(2))@adj").excess == {0: 1}
    assert Quiver("(SO(3))@adj").excess == {0: -1}
    assert Quiver("(SO(3))@adj").status == "Bad"
    assert Quiver("(SO(4))@adj").excess == {0: -1}
    assert Quiver("(SO(4))@adj").status == "Bad"
    assert Quiver("(SO(4))@sym-[USp(4)]").excess == {0: 5}

    q_su4 = Quiver(["SU(4)"])
    mq.add_matter(q_su4, 0, rep="antisymmetric", count=2)
    mq.add_matter(q_su4, 0, rep="fundamental", count=4)
    assert q_su4.excess == {0: 1}
    assert q_su4.status == "Good"

    q_u1_q2 = Quiver([1], [(0, 0, (1, 2, None, False))])
    assert q_u1_q2.excess == {0: 0}
    assert q_u1_q2.status == "Good"

    q_o4_det = Quiver(["O+(4)", "[USp(6)]"], [(0, 1, 1), (0, 0, (1, "det"))])
    assert q_o4_det.excess == {0: 0}


def test_su_node_excess_dimensions_and_hilbert_series() -> None:
    """Verify `SU(N)` excess, `dim_cb`, `dim_hb`, and Hilbert series."""
    q_su2 = Quiver.from_string("SU(2) - [4]")
    assert q_su2[0].rank == 1
    assert q_su2[0].N == 2
    assert compute_excess(q_su2) == {0: 1}
    assert q_su2.get_node_excess(0) == 1
    assert q_su2.get_node_excess(1) is None
    assert dim_cb(q_su2) == 1
    assert dim_hb(q_su2) == 5
    assert q_su2.coulomb_dim == 1
    assert q_su2.higgs_dim == 5

    hs_cb = q_su2.coulomb_hs(order=4)
    t = mq.var("t")
    expanded_cb = hs_cb.expand(4)
    assert expanded_cb.coeff(t, 0) == 1
    assert expanded_cb.coeff(t, 2) == 2
    assert expanded_cb.coeff(t, 3) == 1
    assert expanded_cb.coeff(t, 4) == 3

    hs_hb = q_su2.higgs_hs(order=2, refined=False)
    expanded_hb = hs_hb.expand(2)
    assert str(expanded_hb) == "1 + 28*t + 300*t**2"


def test_validate_excess_non_strict_and_strict() -> None:
    """Verify `mq.validate_excess` with `strict=False` and `strict=True`."""
    q_bal = mq.t_su(3)
    assert mq.validate_excess(q_bal, strict=False) is True
    assert mq.validate_excess(q_bal, strict=True) is True

    q_over = Quiver.from_string("(1) - [4]")
    assert mq.validate_excess(q_over, strict=False) is True
    assert mq.validate_excess(q_over, strict=True) is True

    q_ugly = Quiver.from_string("(1) - [1]")
    assert mq.validate_excess(q_ugly, strict=False) is False
    with pytest.raises(ValueError, match=r"underbalanced quiver.*\[0\]"):
        mq.validate_excess(q_ugly, strict=True)

    q_multi_ub = Quiver.from_string("(2) - (3) - [1]")
    assert mq.validate_excess(q_multi_ub, strict=False) is False
    with pytest.raises(ValueError, match=r"underbalanced quiver.*\[0, 1\]"):
        mq.validate_excess(q_multi_ub, strict=True)


def test_frobenius_schur_indicators_and_self_dual_higgs_parity() -> None:
    """Verify Frobenius-Schur indicators and unannotated self-dual edges."""
    assert mq.frobenius_schur_indicator("SO(4)", "fundamental") == 1
    assert mq.frobenius_schur_indicator("G2", "7") == 1
    assert mq.frobenius_schur_indicator("F4", "26") == 1
    assert mq.frobenius_schur_indicator("E8", "248") == 1
    assert mq.frobenius_schur_indicator("USp(2) + USp(2)", (1, 1)) == 1

    assert mq.frobenius_schur_indicator("USp(4)", "fundamental") == -1
    assert mq.frobenius_schur_indicator("E7", "56") == -1
    assert mq.frobenius_schur_indicator("Spin(5)", (0, 1)) == -1
    assert mq.frobenius_schur_indicator("SO(4) + USp(2)", (1, 1, 1)) == -1

    assert mq.frobenius_schur_indicator("SU(3)", "3") == 0
    assert mq.frobenius_schur_indicator("E6", "27") == 0
    assert mq.frobenius_schur_indicator("A2 + U1", (1, 0, 1)) == 0

    for u_spec, v_spec in (
        ("SO(4)", "SO(4)"),
        ("USp(4)", "USp(4)"),
        (QuiverNode(rank=7, algebra="E7"), "USp(2)"),
        (QuiverNode(rank=2, algebra="G2"), "SO(4)"),
    ):
        q_odd = Quiver([u_spec, v_spec], [(0, 1, 1)])
        assert mq.dim_hb(q_odd, warn=False) is None
        assert q_odd.higgs_hs(order=1, warn=False) is None

    q_even = Quiver(["USp(2)", "USp(2)"], [(0, 1, 4)])
    assert mq.dim_hb(q_even, warn=False) == 2
    assert q_even.higgs_hs(order=1, warn=False) is not None

    q_so2 = Quiver(["SO(2)", "SO(2)"], [(0, 1, 1)])
    assert mq.dim_hb(q_so2, warn=False) == 0
    assert q_so2.higgs_hs(order=1, warn=False) is not None


def test_node_rep_dim_index_and_exceptional_su_balance() -> None:
    """Verify `_node_rep_dim_and_index` and exceptional/`SU` classification."""
    so6 = QuiverNode(N=6, algebra="SO")
    with pytest.raises(ValueError, match="Unsupported"):
        _node_rep_dim_and_index(so6, "nonexistent_rep")

    assert _node_rep_dim_and_index(so6, "antisymmetric")[:2] == (15, 4.0)
    assert _node_rep_dim_and_index(so6, "symmetric")[:2] == (21, 8.0)
    u1 = QuiverNode(N=1, algebra="U")
    assert _node_rep_dim_and_index(u1, "symmetric")[:2] == (1, 2)
    e8 = QuiverNode(rank=8, algebra="E8")
    assert _node_rep_dim_and_index(e8, "adjoint")[:2] == (248, 1)

    for bad_spec in (
        "G2-[U(3)]",
        "G2-[USp(6)]",
        "F4-[U(2)]",
        "E6-[U(3)]",
        "E7-[SO(5)]",
        "E8-[U(1)]",
        "E8@adj",
    ):
        q_bad = Quiver(bad_spec)
        assert q_bad.nodes[0].excess_number < 0
        assert q_bad.classify_quiver() == "Bad"

    for good_spec in (
        "G2-[U(4)]",
        "G2-[USp(8)]",
        "F4-[U(3)]",
        "E6-[U(4)]",
        "E7-[SO(6)]",
        "E8-[U(2)]",
        "E8@2adj",
    ):
        q_good = Quiver(good_spec)
        assert q_good.nodes[0].excess_number >= 0
        assert q_good.classify_quiver() == "Good"

    assert Quiver("SU(2)-[U(2)]").classify_quiver() == "Bad"
    assert Quiver("SU(3)-[U(4)]").classify_quiver() == "Bad"
    assert Quiver("SU(2)-[U(3)]").classify_quiver() == "Good"
    q_su2_ugly = Quiver(["SU(2)", "[SO(5)]"], []).add_edge(0, 1, matter="half")
    assert q_su2_ugly.nodes[0].excess_number == -0.5
    assert q_su2_ugly.classify_quiver() == "Ugly"

    with pytest.warns(mq.MqtoolsWarning, match=r"#0 \(e=-1\)"):
        Quiver("G2-[U(3)]").coulomb_hs(order=1)
    with pytest.warns(mq.MqtoolsWarning, match=r"#0 \(e=-1\)"):
        Quiver("SU(2)-[U(2)]").coulomb_hs(order=1)


def test_dim_hb_plain_none_and_json_serializable() -> None:
    """Verify `Quiver.dim_hb` returns plain `None` and JSON-serializable int."""
    assert not hasattr(mq.quiver, "_CallableNone")
    q_f4 = mq.affine_dynkin_quiver("F4")
    with mq.mute_warnings():
        dh = q_f4.dim_hb
    assert dh is None
    assert json.dumps({"dim_hb": dh}) == '{"dim_hb": null}'

    q_sqed = Quiver("(1)-[2]")
    assert q_sqed.dim_hb == 1
    assert q_sqed.dim_hb() == 1

    q_tsu3 = Quiver("(1)-(2)-[3]")
    assert isinstance(q_tsu3.dim_cb, int)
    assert isinstance(q_tsu3.dim_hb, int)
    assert q_tsu3.dim_cb == 3
    assert q_tsu3.dim_cb() == 3
    assert q_tsu3.dim_hb == 3
    assert q_tsu3.dim_hb() == 3
    assert json.dumps({"cb": q_tsu3.dim_cb, "hb": q_tsu3.dim_hb}) == (
        '{"cb": 3, "hb": 3}'
    )
    assert "MqtoolsWarning" in (mq.dim_hb.__doc__ or "")
    assert "MqtoolsWarning" in (Quiver.higgs_dim.fget.__doc__ or "")


def test_per_component_u1_decoupling_dimensions_and_hs() -> None:
    """Verify per-component `U(1)` decoupling across disconnected quivers."""
    q_a2 = Quiver.affine("A2")
    q_2a2 = Quiver(
        [1, 1, 1, 1, 1, 1],
        [(0, 1, 1), (1, 2, 1), (2, 0, 1), (3, 4, 1), (4, 5, 1), (5, 3, 1)],
    )
    assert mq.dim_cb(q_2a2) == 4
    assert mq.dim_hb(q_2a2) == 2
    assert q_2a2.coulomb_hs(order=2).expr == (
        q_a2.coulomb_hs(order=2) * q_a2.coulomb_hs(order=2)
    ).truncate(2).expr
    assert q_2a2.higgs_hs(order=2).expr == (
        q_a2.higgs_hs(order=2) * q_a2.higgs_hs(order=2)
    ).truncate(2).expr

    q_sqed = Quiver("[2]-(1)")
    q_left = Quiver(
        ["[2]", 1, 1, 1, 1],
        [(0, 1, 1), (2, 3, 1), (3, 4, 1), (4, 2, 1)],
    )
    q_right = Quiver(
        [1, 1, 1, 1, "[2]"],
        [(0, 1, 1), (1, 2, 1), (2, 0, 1), (3, 4, 1)],
    )
    for q_comb in (q_left, q_right):
        assert mq.dim_cb(q_comb) == 3
        assert mq.dim_hb(q_comb) == 2
        assert q_comb.coulomb_hs(order=2).expr == (
            q_sqed.coulomb_hs(order=2) * q_a2.coulomb_hs(order=2)
        ).truncate(2).expr
        assert q_comb.higgs_hs(order=2).expr == (
            q_sqed.higgs_hs(order=2) * q_a2.higgs_hs(order=2)
        ).truncate(2).expr

    q_ab = Quiver([1, 1, 1, 1], [(0, 0, 1), (1, 2, 1), (2, 3, 1), (3, 1, 1)])
    assert mq.dim_hb(q_ab, warn=False) == 2

    q_os_mix = Quiver(
        ["USp(2)", "[SO(6)]", 1, 1, 1],
        [(0, 1, 1), (2, 3, 1), (3, 4, 1), (4, 2, 1)],
    )
    assert mq.dim_cb(q_os_mix) == 3
    assert mq.dim_hb(q_os_mix) == 4

    q_2a1 = Quiver([1, 1, 1, 1], [(0, 1, 2), (2, 3, 2)])
    hs_wr = q_2a1.wreathed_hs(
        generators=[[(0, 2), (1, 3)]], order=2, branch="higgs"
    )
    assert hs_wr.to_list() == [1, 3, 11]


def test_hyperedge_lacing_ratios_and_u1_decoupling() -> None:
    """Verify gauge lacing ratios and `U(1)` decoupling on hyperedges."""
    q_hyp = Quiver([1, 1], hyperedges=[([0, 1], 2, [2, -1])])
    q_edg = Quiver([1, 1], [(0, 1, (2, 2, -1))])
    assert mq.dim_cb(q_hyp) == mq.dim_cb(q_edg) == 1
    assert mq.dim_hb(q_hyp) == mq.dim_hb(q_edg) == 1
    assert q_hyp.coulomb_hs(order=2).expr == q_edg.coulomb_hs(order=2).expr

    q_same_h = Quiver([1, 1], hyperedges=[([0, 1], 2, [1, 1])])
    q_same_e = Quiver([1, 1], [(0, 1, (2, 1, 1))])
    assert mq.dim_cb(q_same_h) == mq.dim_cb(q_same_e) == 1
    assert mq.dim_hb(q_same_h) == mq.dim_hb(q_same_e) == 1
    assert q_same_h.coulomb_hs(order=2).expr == (
        q_same_e.coulomb_hs(order=2).expr
    )

    q_tri = Quiver(
        [1, 1, 1], [(0, 1, 1)], hyperedges=[([0, 1, 2], 2, [1, 1, -2])]
    )
    assert mq.dim_cb(q_tri) == 2
    assert mq.dim_hb(q_tri) == 1


def test_usp_bare_self_loop_antisymmetric_higgs_branch() -> None:
    """Verify bare `@` on `USp(2r)` is antisymmetric in `dim_hb`/`higgs_hs`."""
    q_bare = Quiver("USp(4)@-[SO(8)]")
    q_asym = Quiver("USp(4)@asym-[SO(8)]")
    q_adj = Quiver("USp(4)@adj-[SO(8)]")

    assert mq.dim_hb(q_bare) == mq.dim_hb(q_asym) == 12
    assert mq.dim_hb(q_adj) == 16
    assert q_bare.higgs_hs(order=2).to_list() == (
        q_asym.higgs_hs(order=2).to_list()
    )

    q_pair_bare = Quiver("USp(2)-[SO(4)]-USp(4)@-[SO(4)]-USp(2)")
    q_pair_asym = Quiver("USp(2)-[SO(4)]-USp(4)@asym-[SO(4)]-USp(2)")
    assert q_pair_bare.wreathed_hs("Z2", order=2, branch="higgs").to_list() == (
        q_pair_asym.wreathed_hs("Z2", order=2, branch="higgs").to_list()
    )


def test_diagnose_higgs_branch_and_unpack_self_loop_validation() -> None:
    """Verify `_diagnose_higgs_branch` and `_unpack_self_loop_weight` guards."""
    q_u1 = Quiver([1, "[2]"], [(0, 1, 1)])
    q_u1.graph.add_edge(0, 0, weight=(1, -2, "symmetric"))
    assert _diagnose_higgs_branch(q_u1) == (2, None)

    q_so2 = Quiver(["SO(2)", "[USp(4)]"], [(0, 1, 1)])
    q_so2.graph.add_edge(0, 0, weight=(1, -2, "symmetric"))
    val_so2, reason_so2 = _diagnose_higgs_branch(q_so2)
    assert reason_so2 is None and val_so2 is not None

    q_dict = Quiver([2, "[4]"], [(0, 1, 1)])
    q_dict.graph.add_edge(
        0, 0, weight={"multiplicity": 1, "charge": 2, "rep": "adjoint"}
    )
    val_d, reason_d = _diagnose_higgs_branch(q_dict)
    assert val_d is None
    assert reason_d is not None
    assert "non-abelian node 0 (U(2))" in reason_d and "q=2" in reason_d

    q_list = Quiver([2, "[4]"], [(0, 1, 1)])
    q_list.graph.add_edge(0, 0, weight=[(1, -2, "adjoint")])
    val_l, reason_l = _diagnose_higgs_branch(q_list)
    assert val_l is None
    assert reason_l is not None
    assert "non-abelian node 0 (U(2))" in reason_l and "q=-2" in reason_l

    q_zero = Quiver([1, "[2]"], [(0, 1, 1)])
    q_zero.graph.add_edge(0, 0, weight=(1, 0, "symmetric"))
    val_z, reason_z = _diagnose_higgs_branch(q_zero)
    assert val_z is None
    assert reason_z is not None
    assert "zero charge q=0" in reason_z
    assert "non-abelian" not in reason_z

    for bad_w in ((), (1,), (1, 2, 3, 4, 5, 6)):
        with pytest.raises(ValueError, match="Malformed self-loop"):
            _unpack_self_loop_weight(bad_w)


def test_witten_anomalous_half_hyper_quiver_formatting_and_error() -> None:
    """Verify anomalous half-hypermultiplet count raises in `dim_hb` cleanly."""
    q_usp_so3 = Quiver("USp(2) - [SO(3)]")
    assert "dim_CB = 1 | dim_HB = 0 | balance = Bad" in str(q_usp_so3)

    q_anom = Quiver(["USp(2)", "[SO(3)]"], [])
    q_anom.graph.graph["hyperedges"] = [
        {
            "nodes": (0, 1),
            "multiplicity": 0.5,
            "charges": (1, 1),
            "matter": "half",
            "reps": ("fundamental", "fundamental"),
        }
    ]
    with pytest.raises(ValueError, match="Anomalous theory"):
        mq.dim_hb(q_anom, warn=False)

    s_anom = str(q_anom)
    assert "dim_CB = 1" in s_anom
    assert "dim_HB = anomalous" in s_anom
    assert "balance = Bad" in s_anom

    r_anom = repr(q_anom)
    assert "dim_cb=1" in r_anom
    assert "dim_hb='anomalous'" in r_anom
    assert "balance='Bad'" in r_anom

    h_anom = q_anom._repr_html_()
    assert "dim_CB = 1" in h_anom
    assert "dim_HB = anomalous" in h_anom
    assert "Bad" in h_anom


def test_collective_ugly_monopole_and_spin2_pin2_unitarity_bound() -> None:
    """Verify collective ugly hyperedge monopoles and `Spin(2)`/`Pin(2)`."""
    q_ugly_hyp = Quiver(
        [1, 1, 1, "[1]", "[1]"],
        [(0, 1, 1), (1, 2, 1), (2, 0, 1)],
        hyperedges=[([0, 3, 4], 1, [1, 1, -1])],
    )
    assert q_ugly_hyp.coulomb_hs(order=1, warn=False).to_list()[:2] == [1, 2]
    assert mq.classify_quiver(q_ugly_hyp) == "Ugly"

    q_good_hyp = Quiver(
        ["[1]", "U(2)", "[1]", "[1]"],
        [(0, 1, 1), (1, 1, 1)],
        hyperedges=[([1, 2, 3], 2, [1, 1, -1])],
    )
    assert q_good_hyp.coulomb_hs(order=2, warn=False).to_list()[:2] == [1, 0]
    assert mq.classify_quiver(q_good_hyp) == "Good"

    q_spin2 = Quiver("Spin(2) - [SO(1)]")
    assert q_spin2.excess == {0: -0.5}
    assert q_spin2.coulomb_hs(
        order=3, half_integer=False, warn=False
    ).to_list() == [1, 3, 5, 7]
    assert mq.classify_quiver(q_spin2) == "Good"

    q_so2 = Quiver("SO(2) - [SO(1)]")
    assert q_so2.excess == {0: -0.5}
    assert mq.classify_quiver(q_so2) == "Ugly"

    q_pin2 = Quiver("Pin+(2) - [SO(1)]")
    assert q_pin2.excess == {0: -0.5}
    assert mq.classify_quiver(q_pin2) == "Good"


def _make_half_hyperedge_usp2_so3_so5() -> Quiver:
    """Build a half-hypermultiplet hyperedge quiver on `USp(2)-SO(3)-[SO(5)]`.

    Returns:
        Quiver: Quiver coupled by one `matter="half"` trifundamental hyperedge.
    """
    nodes = [
        QuiverNode("USp(2)"),
        QuiverNode("SO(3)"),
        QuiverNode("[SO(5)]"),
    ]
    edges = [
        (
            (0, 1, 2),
            1,
            (1, 1, 1),
            "half",
            ("fundamental", "fundamental", "fundamental"),
        )
    ]
    return Quiver(nodes, edges)


@pytest.mark.parametrize(
    ("builder", "expected_substr"),
    [
        (lambda: Quiver("USp(2)-[SO(7)]"), "#0 (USp(2), I_half=7)"),
        (lambda: Quiver("USp(2)-[SO(5)]"), "#0 (USp(2), I_half=5)"),
        (lambda: Quiver("O+(1)-USp(2)-[SO(6)]"), "#1 (USp(2), I_half=7)"),
        (_make_half_hyperedge_usp2_so3_so5, "#0 (USp(2), I_half=15)"),
    ],
)
def test_parity_anomaly_warning_emitted_and_suppressed(
    builder: Callable[[], Quiver], expected_substr: str
) -> None:
    """Verify parity-anomalous nodes emit one non-blocking warning per branch.

    Args:
        builder (Callable[[], Quiver]): Factory building the test quiver.
        expected_substr (str): Expected substring in the warning message.
    """
    q = builder()

    with warnings.catch_warnings():
        warnings.simplefilter("error", mq.MqtoolsWarning)
        _ = q.excess
        _ = q.status
        _ = q.dim_cb
        _ = q.dim_hb

    with warnings.catch_warnings(record=True) as rec_cb:
        warnings.simplefilter("always", mq.MqtoolsWarning)
        hs_cb = q.coulomb_hs(order=2)
    assert hs_cb is not None
    parity_cb = [
        w
        for w in rec_cb
        if issubclass(w.category, mq.MqtoolsWarning)
        and "parity anomaly" in str(w.message)
    ]
    assert len(parity_cb) == 1
    assert expected_substr in str(parity_cb[0].message)

    with warnings.catch_warnings(record=True) as rec_hb:
        warnings.simplefilter("always", mq.MqtoolsWarning)
        hs_hb = q.higgs_hs(order=2, refined=False)
    assert hs_hb is not None
    parity_hb = [
        w
        for w in rec_hb
        if issubclass(w.category, mq.MqtoolsWarning)
        and "parity anomaly" in str(w.message)
    ]
    assert len(parity_hb) == 1
    assert expected_substr in str(parity_hb[0].message)

    with warnings.catch_warnings():
        warnings.simplefilter("error", mq.MqtoolsWarning)
        assert q.coulomb_hs(order=2, warn=False) is not None
        assert q.higgs_hs(order=2, refined=False, warn=False) is not None
        with mq.mute_warnings():
            assert q.coulomb_hs(order=2) is not None
            assert q.higgs_hs(order=2, refined=False) is not None


def test_parity_anomaly_wreathed_single_warning() -> None:
    """Verify wreathed Coulomb and Higgs series emit parity warning once."""
    q = Quiver("[SO(5)]-USp(2)-SO(4)-USp(2)-[SO(5)]")
    with warnings.catch_warnings(record=True) as rec_wcb:
        warnings.simplefilter("always", mq.MqtoolsWarning)
        res_wcb = q.coulomb_hs(order=2, wreathed=True)
    assert res_wcb is not None
    parity_wcb = [w for w in rec_wcb if "parity anomaly" in str(w.message)]
    assert len(parity_wcb) == 1
    assert "#1 (USp(2), I_half=9)" in str(parity_wcb[0].message)
    assert "#3 (USp(2), I_half=9)" in str(parity_wcb[0].message)

    with warnings.catch_warnings(record=True) as rec_whb:
        warnings.simplefilter("always", mq.MqtoolsWarning)
        res_whb = q.higgs_hs(order=1, refined=False, wreathed=True)
    assert res_whb is not None
    parity_whb = [w for w in rec_whb if "parity anomaly" in str(w.message)]
    assert len(parity_whb) == 1


def test_parity_anomaly_free_quivers_emit_zero_warnings() -> None:
    """Verify anomaly-free OS, reducible `SO(2)`, and `E7` emit 0 warnings."""
    with warnings.catch_warnings():
        warnings.simplefilter("error", mq.MqtoolsWarning)

        q_op1 = Quiver("O+(1)-USp(2)-[SO(5)]")
        assert _find_parity_anomalous_nodes(q_op1) == []
        assert q_op1.coulomb_hs(order=2) is not None
        assert q_op1.higgs_hs(order=2, refined=False) is not None

        q_so2 = Quiver("SO(2)-[SO(5)]")
        assert _find_parity_anomalous_nodes(q_so2) == []
        assert q_so2.coulomb_hs(order=2) is not None
        assert q_so2.higgs_hs(order=2, refined=False) is not None

        q_e7 = Quiver("E7-[SO(6)]")
        assert _find_parity_anomalous_nodes(q_e7) == []
        assert q_e7.coulomb_hs(order=1) is not None

        q_e7_single = Quiver(
            [QuiverNode("E7"), QuiverNode("[SO(1)]")],
            [((0, 1), 1, (1, 1), "half", ("fundamental", "fundamental"))],
        )
        assert _find_parity_anomalous_nodes(q_e7_single) == []
        _warn_parity_anomaly(q_e7_single, warn=True)

        q_e7_bal = Quiver(
            [QuiverNode("E7"), QuiverNode("[SO(6)]"), QuiverNode("[SO(1)]")],
            [
                (0, 1, 1),
                ((0, 2), 1, (1, 1), "half", ("fundamental", "fundamental")),
            ],
        )
        assert _find_parity_anomalous_nodes(q_e7_bal) == []
        assert q_e7_bal.coulomb_hs(order=1) is not None

    with warnings.catch_warnings(record=True) as rec_e7_single:
        warnings.simplefilter("always", mq.MqtoolsWarning)
        _ = q_e7_single.coulomb_hs(order=1)
    assert not any("parity anomaly" in str(w.message) for w in rec_e7_single)


def test_non_alternating_os_diagonal_monopole_classification() -> None:
    """Verify non-alternating `USp`-`USp` diagonal monopole classification."""
    q_gw = Quiver("[SO(2)]-(USp(2))=2=(USp(2))-[SO(2)]")
    assert mq.compute_excess(q_gw) == {1: 0, 2: 0}
    assert q_gw.classify_quiver() == "Bad"
    assert q_gw.status == "Bad"
    with pytest.warns(mq.MqtoolsWarning, match=r"'Bad'"):
        _ = q_gw.coulomb_hs(order=2)

    with warnings.catch_warnings():
        warnings.simplefilter("error", mq.MqtoolsWarning)

        q_over = Quiver("(SO(2))-(USp(2))=4=(USp(2))-(SO(2))")
        assert q_over.classify_quiver() == "Good"
        hs_over = q_over.coulomb_hs(order=2, as_list=True)
        assert hs_over[0] == 1

        q_ab = Quiver("(SO(2))-(SO(2))")
        assert q_ab.classify_quiver() == "Good"
        hs_ab = q_ab.coulomb_hs(order=2, as_list=True)
        assert hs_ab[0] == 1

    # 7-gauge-node USp(2) chain whose 3-node sub-cluster {4, 5, 6} has 2*Delta=0
    q_subcluster = Quiver(
        [
            QuiverNode("[SO(8)]"),
            QuiverNode("USp(2)"),
            QuiverNode("[SO(4)]"),
            QuiverNode("USp(2)"),
            QuiverNode("USp(2)"),
            QuiverNode("USp(2)"),
            QuiverNode("USp(2)"),
            QuiverNode("USp(2)"),
            QuiverNode("[SO(4)]"),
            QuiverNode("USp(2)"),
            QuiverNode("[SO(8)]"),
        ],
        [
            (0, 1, 1),
            (1, 3, 1),
            (2, 3, 1),
            (3, 4, 1),
            (4, 5, 2),
            (5, 6, 2),
            (6, 7, 1),
            (7, 8, 1),
            (7, 9, 1),
            (9, 10, 1),
        ],
    )
    assert all(e >= 0 for e in mq.compute_excess(q_subcluster).values())
    assert q_subcluster.classify_quiver() == "Bad"
    with pytest.warns(mq.MqtoolsWarning, match=r"'Bad'"):
        _ = q_subcluster.coulomb_hs(order=1)


def test_post_eval_unexpected_c0_warning_and_no_double_warn() -> None:
    """Verify `c_0 > 1` post-evaluation check warns without double-warning."""
    q_good = Quiver("U(1)-[2]")
    assert q_good.classify_quiver() == "Good"

    with pytest.warns(
        mq.MqtoolsWarning,
        match=r"monopole sum has c_0 > 1",
    ):
        _warn_if_unexpected_c0(q_good, [2, 0, 3], warn=True)

    t_sym = sp.Symbol("t", positive=True)
    z_sym = sp.Symbol("z0", positive=True)
    with pytest.warns(
        mq.MqtoolsWarning,
        match=r"monopole sum has c_0 > 1",
    ):
        _warn_if_unexpected_c0(q_good, 1 + z_sym + 2 * t_sym, warn=True)

    q_u2_adj = Quiver("(2)@")
    with warnings.catch_warnings(record=True) as rec_adj:
        warnings.simplefilter("always", mq.MqtoolsWarning)
        _ = q_u2_adj.coulomb_hs(order=2)
    c0_warns = [w for w in rec_adj if "c_0 > 1" in str(w.message)]
    assert len(c0_warns) == 1


def test_wl_hash_isomorphism_and_symmetries_canonicalization() -> None:
    """Verify canonical WL hash, isomorphism, and automorphism matching."""
    q_o_p = Quiver("O+(4)-[USp(4)]")
    q_o_m = Quiver("O-(4)-[USp(4)]")
    assert mq.get_wl_hash(q_o_p) != mq.get_wl_hash(q_o_m)
    assert not mq.are_isomorphic(q_o_p, q_o_m)

    q_theta_asym = Quiver("O+(4)-[USp(4)]-O-(4)")
    assert q_theta_asym.symmetries.order == 1

    q_dt1 = Quiver([1, "[2]"], [(0, 1, 1)])
    q_dt2 = Quiver([1, "[2]"], [(0, 1, 1)])
    q_dt2[0].discrete_theta = "-"
    assert mq.get_wl_hash(q_dt1) != mq.get_wl_hash(q_dt2)
    assert not mq.are_isomorphic(q_dt1, q_dt2)

    q_reb_asym = Quiver("(1)-(2)-(1)")
    q_reb_asym[0].is_rebalancing = True
    assert q_reb_asym.symmetries.order == 1
    assert mq.get_symmetries(q_reb_asym, include_rebalancing=False).order == 2
    assert q_reb_asym.get_symmetries().order == 1
    assert q_reb_asym.get_symmetries(include_rebalancing=True).order == 1
    assert q_reb_asym.get_symmetries(include_rebalancing=False).order == 2

    q_o = Quiver("O(4)-[USp(4)]")
    q_op = Quiver("O+(4)-[USp(4)]")
    assert mq.get_wl_hash(q_o) == mq.get_wl_hash(q_op)
    assert mq.are_isomorphic(q_o, q_op)

    q_u_bare = Quiver([2, "[4]"], [(0, 1, 1), (0, 0, 1)])
    q_u_adj = Quiver([2, "[4]"], [(0, 1, 1), (0, 0, (1, "adj"))])
    assert mq.get_wl_hash(q_u_bare) == mq.get_wl_hash(q_u_adj)
    assert mq.are_isomorphic(q_u_bare, q_u_adj)

    q_nsl_a = Quiver([1, 2], [(0, 1, (2, 1))])
    q_nsl_b = Quiver([1, 2], [(0, 1, (1, 2, 1))])
    assert mq.get_wl_hash(q_nsl_a) == mq.get_wl_hash(q_nsl_b)
    assert mq.are_isomorphic(q_nsl_a, q_nsl_b)

    q_g2_sym = Quiver("G2-[USp(2)]").add_matter(
        0, rep="symmetric", count=1, traceless=False
    )
    q_g2_trsym = Quiver("G2-[USp(2)]").add_matter(
        0, rep="symmetric", count=1, traceless=True
    )
    assert mq.get_wl_hash(q_g2_sym) != mq.get_wl_hash(q_g2_trsym)
    assert not mq.are_isomorphic(q_g2_sym, q_g2_trsym)

    q_e7_asym = Quiver("E7-[SO(2)]").add_matter(
        0, rep="antisymmetric", count=1, traceless=False
    )
    q_e7_trasym = Quiver("E7-[SO(2)]").add_matter(
        0, rep="antisymmetric", count=1, traceless=True
    )
    assert mq.get_wl_hash(q_e7_asym) != mq.get_wl_hash(q_e7_trasym)
    assert not mq.are_isomorphic(q_e7_asym, q_e7_trasym)

    q0 = Quiver("(1)-[2]", free_hypers=0)
    q3 = Quiver("(1)-[2]", free_hypers=3)
    assert mq.get_quiver_id(q0) != mq.get_quiver_id(q3)
    assert mq.get_quiver_id(
        q0, include_free_hypers=False
    ) == mq.get_quiver_id(q3, include_free_hypers=False)


def test_repeated_vertex_hyperedges_in_isomorphism_and_wl_hash() -> None:
    """Verify multi-leg hyperedges on `(0, 0, 1)` preserve all leg charges."""
    q1 = Quiver(
        [1, 1],
        [],
        hyperedges=[
            {
                "nodes": (0, 0, 1),
                "charges": (1, 2, -3),
                "mult": 1,
                "matter": "full",
            }
        ],
    )
    q2 = Quiver(
        [1, 1],
        [],
        hyperedges=[
            {
                "nodes": (0, 0, 1),
                "charges": (2, 2, -4),
                "mult": 1,
                "matter": "full",
            }
        ],
    )
    q1_perm = Quiver(
        [1, 1],
        [],
        hyperedges=[
            {
                "nodes": (0, 0, 1),
                "charges": (2, 1, -3),
                "mult": 1,
                "matter": "full",
            }
        ],
    )
    assert not mq.are_isomorphic(q1, q2)
    assert mq.get_wl_hash(q1) != mq.get_wl_hash(q2)
    assert mq.are_isomorphic(q1, q1_perm)
    assert mq.get_wl_hash(q1) == mq.get_wl_hash(q1_perm)


def test_symmetries_subgroups_klein_aliases_and_wreath_products() -> None:
    """Verify `SymmetryGroup`, `SubgroupList`, Klein normality, and wreaths."""
    q_s3 = Quiver.star(center=2, legs=[[1], [1], [1]])
    syms = q_s3.get_symmetries()
    assert isinstance(syms, SymmetryGroup)
    assert syms.order == 6
    assert "S3" in repr(syms)
    assert len(syms.to_dicts()) == 6

    subs = q_s3.find_all_subgroups()
    assert isinstance(subs, SubgroupList)
    assert len(subs) == 6
    assert "<table" in subs._repr_html_()

    q_d5 = Quiver.affine("D5")
    sgs_d5 = q_d5.get_subgroups()
    assert sgs_d5["klein_double"].is_normal_in(q_d5.symmetries) is True
    assert sgs_d5["klein_fork"].is_normal_in(q_d5.symmetries) is True
    with pytest.raises(KeyError):
        _ = sgs_d5["non_normal_klein"]
    with pytest.raises(ValueError):
        mq.analysis._resolve_wreathing_group(q_d5, "non_normal_klein")
    assert list(sgs_d5["normal_klein"]) == mq.analysis._resolve_wreathing_group(
        q_d5, "normal_klein"
    )

    elems_v4 = mq.analysis._resolve_wreathing_group(
        q_d5, generators=[(0, 1), (4, 5)]
    )
    assert len(elems_v4) == 4
    elems_z2_double = mq.analysis._resolve_wreathing_group(
        q_d5, generators=[[(0, 1), (4, 5)]]
    )
    assert len(elems_z2_double) == 2

    q_d4 = Quiver.affine("D4")
    assert len(q_d4.subtract()) > 0
    assert len(q_d4.deform()) > 0
    sgs_d4 = q_d4.get_subgroups()
    assert sgs_d4["normal_klein"].is_normal_in(q_d4.symmetries) is True
    assert sgs_d4["non_normal_klein"].is_normal_in(q_d4.symmetries) is False
    assert list(sgs_d4["normal_klein"]) == mq.analysis._resolve_wreathing_group(
        q_d4, "normal_klein"
    )
    assert list(
        sgs_d4["non_normal_klein"]
    ) == mq.analysis._resolve_wreathing_group(q_d4, "non_normal_klein")

    q_empty = Quiver([])
    sgs_empty = q_empty.symmetries.subgroups()
    assert len(sgs_empty) == 1
    assert sgs_empty[0].nodes == []
    assert mq.generate_subgroup([], q_empty).nodes == []

    with pytest.raises(ValueError, match="not in nodes"):
        mq.find_all_subgroups([[(0, 5)]], nodes=[0, 1, 2])
    with pytest.raises(ValueError, match="not in nodes"):
        mq.generate_subgroup([[(0, 5)]], nodes=[0, 1, 2])
    with pytest.raises(ValueError, match="not in nodes"):
        mq.generate_subgroup([[(0, 5)]], nodes=Quiver([1, 1, 1]))

    assert (
        mq.generate_subgroup([[(0, 1, 2)], [(0, 1)], [(3, 4)]], range(5)).name
        == "D6"
    )

    b4 = mq.generate_subgroup(
        [
            [(0, 1)],
            [(0, 2), (1, 3)],
            [(2, 4), (3, 5)],
            [(4, 6), (5, 7)],
        ],
        nodes=list(range(8)),
    )
    assert b4.order == 384
    assert b4.group_name == "Z2 wr S4"

    s3_wr_z2 = mq.generate_subgroup(
        [[(0, 1)], [(0, 1, 2)], [(0, 3), (1, 4), (2, 5)]],
        nodes=list(range(6)),
    )
    assert s3_wr_z2.order == 72
    assert s3_wr_z2.group_name == "S3 wr Z2"


def test_find_center_node_get_legs_lengths_and_is_star_shaped() -> None:
    """Verify `find_center_node`, `get_legs_lengths`, and `is_star_shaped`."""
    q_star = Quiver.star(center=3, legs=[[2, 1], [2], [1]])
    assert mq.find_center_node(q_star) == 0
    assert mq.get_legs_lengths(q_star) == [1, 1, 2]
    assert mq.is_star_shaped(q_star) is True

    q_e6 = mq.affine_dynkin_quiver("E6")
    center_e6 = mq.find_center_node(q_e6)
    assert center_e6 is not None
    assert q_e6.graph.degree(center_e6) == 3
    assert mq.get_legs_lengths(q_e6) == [2, 2, 2]

    q_e7 = mq.affine_dynkin_quiver("E7")
    assert mq.get_legs_lengths(q_e7) == [1, 3, 3]

    # Multi-hub affine D5 has two degree-3 nodes -> center is None
    q_d5 = mq.affine_dynkin_quiver("D5")
    assert mq.find_center_node(q_d5) is None
    assert mq.get_legs_lengths(q_d5) == []
    assert mq.is_star_shaped(q_d5) is False

    # Linear quivers pick max-N node with degree tie-breaker
    q_lin = Quiver.from_string("(1) - (3) - (2) - (1)")
    assert mq.find_center_node(q_lin) == 1
    assert mq.get_legs_lengths(q_lin) == [1, 2]

    q_tie = Quiver.from_string("(2) - (2) - (1)")
    assert mq.find_center_node(q_tie) == 1
    assert mq.get_legs_lengths(q_tie) == [1, 1]

    assert mq.find_center_node(Quiver([])) is None
    assert mq.get_legs_lengths(Quiver([])) == []

    assert mq.is_star_shaped(Quiver.affine("D4")) is True
    assert mq.is_star_shaped(Quiver([1, 1], [(0, 1, 2)])) is False
    assert mq.is_star_shaped(Quiver([2, 2], [(0, 1, (1, 2, 1))])) is False
    assert (
        mq.is_star_shaped(Quiver("(1)-(2)-(1)", free_hypers=1)) is False
    )
    q_he = Quiver(
        ["SO(4)", "USp(2)"],
        [],
        hyperedges=[{"nodes": (0, 1), "mult": 1, "matter": "half"}],
    )
    assert mq.is_star_shaped(q_he) is False


def test_scaled_affine_e_shaped_and_generating_partitions(
    tmp_path: Path,
) -> None:
    """Verify `is_scaled_affine`, `is_e_shaped`, and partition extraction.

    Args:
        tmp_path (Path): Temporary directory fixture for JSON round-trip check.
    """
    q_e6_k1 = mq.affine_dynkin_quiver("E6", k=1)
    q_e6_k2 = mq.affine_dynkin_quiver("E6", k=2)

    assert q_e6_k1.status == "Good"
    assert not q_e6_k1.is_scaled_affine()
    with warnings.catch_warnings(record=True) as w_k1:
        warnings.simplefilter("always")
        hs_k1 = q_e6_k1.coulomb_hs(order=1).to_list()
    assert hs_k1 == [1, 78]
    assert len(w_k1) == 0

    assert q_e6_k2.status == "Good"
    assert q_e6_k2.is_scaled_affine()
    with warnings.catch_warnings(record=True) as w_k2:
        warnings.simplefilter("always")
        hs_k2 = q_e6_k2.coulomb_hs(order=1).to_list()
    assert hs_k2[0] > 1
    assert any("Delta=0" in str(item.message) for item in w_k2)

    assert not mq.is_scaled_affine(
        Quiver(
            ["SU(2)", "SU(2)", "SU(2)"], [(0, 1, 1), (1, 2, 1), (2, 0, 1)]
        )
    )
    assert not mq.is_scaled_affine(Quiver("(2)-(4)-[2]"))
    assert not mq.is_scaled_affine(Quiver("(SO(4))-[USp(4)]"))
    assert not mq.is_scaled_affine(Quiver("(2)@asym"))

    q_2e6 = Quiver.affine("E6", k=2)
    q_2e6[0].is_rebalancing = True
    assert mq.is_scaled_affine(q_2e6)
    assert q_2e6[0].N == 2

    q_ugly = Quiver("[1] - (2)@")
    assert q_ugly.excess == {1: 1}
    assert q_ugly.is_good is False
    assert "classify_quiver() == 'Good'" in (Quiver.is_good.__doc__ or "")
    assert "affine Dynkin template" in (Quiver.is_scaled_affine.__doc__ or "")
    assert "finite E_n" in (Quiver.is_e_shaped.__doc__ or "")
    assert "S3 x Z2" not in (mq.analysis._identify_finite_group.__doc__ or "")

    q_e6_fin = Quiver.from_dynkin("E6", affine=False)
    assert mq.is_e_shaped(q_e6_fin, "E6")
    assert mq.is_e_shaped(q_e6_fin, "e_6")
    assert not mq.is_e_shaped(Quiver.affine("A4"), "E6")
    assert not mq.is_e_shaped(Quiver("(1)-(2)-(3)-(2)-[1]"), "E6")

    assert mq.get_generating_partitions(Quiver.affine("A3")) == []
    assert mq.get_generating_partitions(Quiver("(1)-(2)-[3]")) == []

    q_non_mono = Quiver("(2)-(1)-(3)-(1)-(2)")
    with pytest.raises(ValueError):
        mq.get_generating_partitions(q_non_mono)
    with pytest.raises(ValueError):
        mq.get_generating_partitions(Quiver.star(3, [[1, 1], [2, 1], [2, 1]]))
    with pytest.raises(ValueError):
        mq.get_generating_partitions(Quiver.star(5, [[4, 1], [2, 1], [2, 1]]))
    with pytest.raises(ValueError):
        mq.get_generating_partitions(
            Quiver.star(
                "SO(6)",
                [
                    ["USp(4)", "SO(4)", "USp(2)"],
                    ["USp(4)", "SO(2)"],
                    ["USp(4)", "SO(2)"],
                ],
                graph_type="OS",
            )
        )

    q_u_cls = Quiver.star(4, [[3, 2, 1], [2, 1], [2]])
    assert sorted(mq.get_generating_partitions(q_u_cls)) == [
        [1, 1, 1, 1],
        [2, 1, 1],
        [2, 2],
    ]
    q_su_cls = Quiver.star("SU(3)", [[2, 1], [2, 1], [1]])
    assert sorted(mq.get_generating_partitions(q_su_cls)) == [
        [1, 1, 1],
        [1, 1, 1],
        [2, 1],
    ]

    out_path = tmp_path / "non_mono.json"
    mq.save(q_non_mono, out_path)
    q_loaded = mq.load(out_path)
    assert q_loaded.equals(q_non_mono, up_to_isomorphism=False)


def test_global_symmetry_identification_ugly_and_wreathed_quivers() -> None:
    """Verify `identify_algebra` on composite, ugly, and wreathed quivers."""
    q_comp = Quiver("1 - 2 - 3([6])")
    hs_comp = q_comp.coulomb_hs(order=2, refined=True)
    m_comp = hs_comp.identify_algebra(nodes=q_comp)
    assert m_comp.algebra == "A2 + U1"
    decomp = m_comp.decompose(hs_comp, as_list=True)
    assert decomp[1] == {((0, 0), (0,)): 1, ((1, 1), (0,)): 1}
    assert decomp[2].total_dimension == 51
    assert decomp[2][((2, 2), (0,))] == 1
    assert decomp[2][((1, 1), (0,))] == 2
    hwg = m_comp.to_hwg(hs_comp)
    assert hwg.to_hs(
        fugacities=m_comp.target_fugacities, order=2
    ) == m_comp.rewrite(hs_comp)

    q_ugly = Quiver("1 - 1 - 2([4])")
    hs_ugly_half = q_ugly.coulomb_hs(order=2, refined=True, double_charge=False)
    assert hs_ugly_half.identify_algebra(use_pl=True).algebra == "A1 + U1"
    hs_ugly_int = q_ugly.coulomb_hs(order=2, refined=True, double_charge=True)
    assert hs_ugly_int.identify_algebra(use_pl=True).algebra == "A1 + U1"

    q_d5 = Quiver.affine("D5")
    sgs = q_d5.get_subgroups()
    hs_dt = q_d5.wreathed_hs(
        sgs["double_transposition"], branch="coulomb", order=1, refined=True
    )
    assert hs_dt.identify_algebra().algebra == "D4 + U1"
    hs_stem = q_d5.wreathed_hs(
        sgs["stem_reflection"], branch="coulomb", order=1, refined=True
    )
    m_stem = hs_stem.identify_algebra()
    assert m_stem.algebra == "B2 + B2"
    assert m_stem.manifest_algebra == "B2"


def test_self_loop_and_edge_channel_unpacking_boundaries() -> None:
    """Verify boundary arities, empty sequences, and flavor normalization."""
    assert _unpack_self_loop_weight((2, 3, 99, "sym", True)) == (
        2,
        3,
        "symmetric",
        True,
    )
    with pytest.raises(ValueError, match="Malformed self-loop"):
        _unpack_self_loop_weight((1, 2, 3, "adj", False, 0))

    assert _unpack_self_loop_weight((2, 3, None, "adj")) == (
        2,
        3,
        "adjoint",
        False,
    )
    assert _unpack_self_loop_weight((2, 3, None, True)) == (
        2,
        3,
        None,
        True,
    )

    with pytest.raises(ValueError, match="Malformed self-loop"):
        _unpack_self_loop_channels(())
    with pytest.raises(ValueError, match="Malformed self-loop"):
        _unpack_self_loop_channels([])

    with pytest.raises(ValueError, match="Malformed edge weight"):
        _unpack_edge_channels((), 0, 1)
    with pytest.raises(ValueError, match="Malformed edge weight"):
        _unpack_edge_channels((5,), 0, 1)
    with pytest.raises(ValueError, match="Malformed edge weight"):
        _unpack_edge_channels((1, 2, 3, 4), 0, 1)

    assert _unpack_edge_channels((1, 0, 2), 0, 1) == [(1, 0, 2)]
    assert _unpack_edge_channels((1, 2, 0), 0, 1) == [(1, 2, 0)]

    # 2-tuple flavor charge normalization branches
    assert _unpack_edge_channels((3, 1), -1, 0, True, False) == [(1, 1, 3)]
    assert _unpack_edge_channels((3, 1), -2, -1, True, True) == [(1, 3, 1)]
    assert _unpack_edge_channels((3, 2), -1, 0, True, False) == [(1, 3, 2)]

    assert _unpack_edge_channels((3, 1), 0, -1, False, True) == [(1, 3, 1)]
    assert _unpack_edge_channels((1, 3), 0, 2, False, True) == [(1, 3, 1)]
    assert _unpack_edge_channels((1, 3), 0, 2, True, True) == [(1, 1, 3)]
    assert _unpack_edge_channels((2, 3), 0, 2, False, True) == [(1, 2, 3)]


def test_node_rep_dim_and_index_across_algebras_and_charges() -> None:
    """Verify representation dimensions, Dynkin indices, and U(1) shifts."""
    u0 = QuiverNode(algebra="U", N=0)
    assert _node_rep_dim_and_index(u0, "determinant", 2) == (0, 0, 0)
    assert _node_rep_dim_and_index(u0, "symmetric", 2) == (0, 0, 0)

    u3_g = QuiverNode(algebra="U", N=3, is_flavor=False)
    u3_f = QuiverNode(algebra="U", N=3, is_flavor=True)
    su3_g = QuiverNode(algebra="SU", N=3, is_flavor=False)
    so4_g = QuiverNode(algebra="SO", N=4, is_flavor=False)
    usp4_g = QuiverNode(algebra="USp", N=4, is_flavor=False)
    g2_g = QuiverNode(algebra="G2", N=7, is_flavor=False)

    # Fundamental & antifundamental
    assert _node_rep_dim_and_index(u3_g, "fundamental", 2) == (3, 2, 2)
    assert _node_rep_dim_and_index(u3_g, "antifundamental", 2) == (3, 2, -2)
    assert _node_rep_dim_and_index(u3_f, "fundamental", 2) == (3, 2, 0)
    assert _node_rep_dim_and_index(su3_g, "fundamental", 2) == (3, 2, 0)

    # Determinant
    assert _node_rep_dim_and_index(u3_g, "determinant", 2) == (1, 2, 6)
    assert _node_rep_dim_and_index(u3_f, "determinant", 2) == (1, 2, 0)
    assert _node_rep_dim_and_index(su3_g, "determinant", 2) == (1, 2, 0)
    assert _node_rep_dim_and_index(so4_g, "determinant", 2) == (1, 0, 0)

    # Adjoint across exceptional, U(1), U(N), SU(1), SU(N), SO(N), USp(2r)
    assert _node_rep_dim_and_index(g2_g, "adjoint", 2) == (14, 8, 0)
    u1_g = QuiverNode(algebra="U", N=1, is_flavor=False)
    assert _node_rep_dim_and_index(u1_g, "adjoint", 1) == (1, 0, 0)
    assert _node_rep_dim_and_index(u1_g, "adjoint", 2) == (1, 4, 0)
    assert _node_rep_dim_and_index(u3_g, "adjoint", 2) == (9, 12, 0)

    su1_mock = SimpleNamespace(algebra="SU", N=1, is_flavor=False)
    assert _node_rep_dim_and_index(su1_mock, "adjoint", 2) == (0, 0, 0)
    assert _node_rep_dim_and_index(su3_g, "adjoint", 2) == (8, 12, 0)
    assert _node_rep_dim_and_index(so4_g, "adjoint", 2) == (6, 4, 0)
    assert _node_rep_dim_and_index(usp4_g, "adjoint", 2) == (10, 12, 0)

    # Antisymmetric
    assert _node_rep_dim_and_index(u1_g, "antisymmetric", 2) == (0, 0, 0)
    u2_g = QuiverNode(algebra="U", N=2, is_flavor=False)
    assert _node_rep_dim_and_index(u2_g, "antisymmetric", 3) == (1, 3, 6)
    u4_g = QuiverNode(algebra="U", N=4, is_flavor=False)
    u4_f = QuiverNode(algebra="U", N=4, is_flavor=True)
    su4_g = QuiverNode(algebra="SU", N=4, is_flavor=False)
    assert _node_rep_dim_and_index(u4_g, "antisymmetric", 2) == (6, 6, 4)
    assert _node_rep_dim_and_index(u4_f, "antisymmetric", 2) == (6, 6, 0)
    assert _node_rep_dim_and_index(su4_g, "antisymmetric", 2) == (6, 4, 0)

    # Symmetric
    assert _node_rep_dim_and_index(u3_g, "symmetric", 3) == (6, 12, 6)
    assert _node_rep_dim_and_index(u3_f, "symmetric", 3) == (6, 12, 0)
    assert _node_rep_dim_and_index(su3_g, "symmetric", 3) == (6, 15, 0)


def test_compute_gauge_lacing_ratios_edges_and_hyperedges() -> None:
    """Verify BFS lacing ratios, hyperedge RREF solver, and fallbacks."""
    # Zero-mult charged self-loop ignored; active ones break consistency
    q_sl_zero = Quiver([2])
    q_sl_zero.graph.add_edge(0, 0, weight=(0, 2, "sym", False))
    assert _compute_gauge_lacing_ratios(q_sl_zero)[2] == [([0], True)]

    q_sl_q2_adj = Quiver([2], [(0, 0, (1, 2, "adj", False))])
    assert _compute_gauge_lacing_ratios(q_sl_q2_adj)[2] == [([0], False)]

    q_sl_q1_sym = Quiver([2], [(0, 0, (1, 1, "sym", False))])
    assert _compute_gauge_lacing_ratios(q_sl_q1_sym)[2] == [([0], False)]

    # Zero-multiplicity edge on graph does not merge components
    q_e_zero = Quiver([1, 1])
    q_e_zero.graph.add_edge(0, 1, weight=(0, 2, 1))
    assert _compute_gauge_lacing_ratios(q_e_zero) == (
        {0: Fraction(1, 1), 1: Fraction(1, 1)},
        {0: 1, 1: 1},
        [([0], True), ([1], True)],
    )

    # Non-integer norm_s denominator LCM scaling (2:3 charge ratio)
    q_23 = Quiver([1, 1], [(0, 1, (1, 2, 3))])
    assert _compute_gauge_lacing_ratios(q_23) == (
        {0: Fraction(3, 2), 1: Fraction(1, 1)},
        {0: 3, 1: 2},
        [([0, 1], True)],
    )

    # Zero charge on one endpoint flags inconsistency safely
    q_zero_q = Quiver([1, 1])
    q_zero_q.graph.add_edge(0, 1, weight=(1, 2, 0))
    _, _, comps_zq = _compute_gauge_lacing_ratios(q_zero_q)
    assert comps_zq == [([0, 1], False)]

    # Hyperedge with multiplicity 0 or N=0 node is skipped
    q_he_m0 = Quiver([1, 1])
    q_he_m0.graph.graph["hyperedges"] = [
        {
            "nodes": (0, 1),
            "charges": (2, 1),
            "reps": ("fundamental", "fundamental"),
            "multiplicity": 0,
            "matter": "full",
        }
    ]
    assert _compute_gauge_lacing_ratios(q_he_m0)[2] == [
        ([0], True),
        ([1], True),
    ]

    q_he_n0 = Quiver([1, 0])
    q_he_n0.graph.graph["hyperedges"] = [
        {
            "nodes": (0, 1),
            "charges": (2, 1),
            "reps": ("fundamental", "fundamental"),
            "multiplicity": 1,
            "matter": "full",
        }
    ]
    assert _compute_gauge_lacing_ratios(q_he_n0)[2] == [
        ([0], True),
        ([1], True),
    ]

    # Pure U(N) 2-node hyperedge induces exact lacing ratio 2:1
    q_he_u2 = Quiver([2, 2])
    q_he_u2.graph.graph["hyperedges"] = [
        {
            "nodes": (0, 1),
            "charges": (2, -1),
            "reps": ("fundamental", "fundamental"),
            "multiplicity": 1,
            "matter": "full",
        }
    ]
    assert _compute_gauge_lacing_ratios(q_he_u2) == (
        {0: Fraction(1, 1), 1: Fraction(2, 1)},
        {0: 1, 1: 2},
        [([0, 1], True)],
    )

    # 3-node U hyperedge with one adjoint leg (ab_s == 0) filters nz_shifts
    q_he_adj_leg = Quiver([2, 2, 2])
    q_he_adj_leg.graph.graph["hyperedges"] = [
        {
            "nodes": (0, 1, 2),
            "charges": (2, -1, 1),
            "reps": ("fundamental", "fundamental", "adjoint"),
            "multiplicity": 1,
            "matter": "full",
        }
    ]
    abs_adj, _, comps_adj = _compute_gauge_lacing_ratios(q_he_adj_leg)
    assert comps_adj == [([0, 1, 2], True)]
    assert abs_adj == {
        0: Fraction(1, 1),
        1: Fraction(2, 1),
        2: Fraction(1, 1),
    }

    # Mixed gauge+flavor hyperedge on inconsistent comp updates max_edge_q
    q_he_flav = Quiver(["U(2)", "U(2)", "[2]"], [(0, 0, (1, 1, "sym", False))])
    q_he_flav.graph.graph["hyperedges"] = [
        {
            "nodes": (0, 1, 2),
            "charges": (5, 1, 1),
            "reps": ("fundamental", "fundamental", "fundamental"),
            "multiplicity": 1,
            "matter": "full",
        }
    ]
    abs_f, _, comps_f = _compute_gauge_lacing_ratios(q_he_flav)
    assert comps_f == [([0, 1], False)]
    assert abs_f == {0: Fraction(5, 1), 1: Fraction(5, 1)}

    # 3-node U(1) hyperedge + fractional 2-node edge exercises Gaussian solver
    q_he3 = Quiver([1, 1, 1], [(0, 1, (1, 1, 2))])
    q_he3.graph.graph["hyperedges"] = [
        {
            "nodes": (0, 1, 2),
            "charges": (1, 2, -1),
            "reps": ("fundamental", "fundamental", "fundamental"),
            "multiplicity": 1,
            "matter": "full",
        }
    ]
    assert _compute_gauge_lacing_ratios(q_he3) == (
        {0: Fraction(2, 1), 1: Fraction(1, 1), 2: Fraction(4, 1)},
        {0: 2, 1: 1, 2: 4},
        [([0, 1, 2], True)],
    )

    # Single sub_tree + incompatible 3-node hyperedge -> inconsistent
    q_he_1tree = Quiver([1, 1, 1], [(0, 1, 1), (1, 2, 1)])
    q_he_1tree.graph.graph["hyperedges"] = [
        {
            "nodes": (0, 1, 2),
            "charges": (1, 1, 1),
            "reps": ("fundamental", "fundamental", "fundamental"),
            "multiplicity": 1,
            "matter": "full",
        }
    ]
    assert _compute_gauge_lacing_ratios(q_he_1tree)[2] == [([0, 1, 2], False)]

    # Overdetermined 2-hyperedge system (null_dim == 0)
    q_he_over = Quiver([1, 1, 1], [(0, 1, 1)])
    q_he_over.graph.graph["hyperedges"] = [
        {
            "nodes": (0, 1, 2),
            "charges": (1, 1, -1),
            "reps": ("fundamental", "fundamental", "fundamental"),
            "multiplicity": 1,
            "matter": "full",
        },
        {
            "nodes": (0, 1, 2),
            "charges": (1, 1, 1),
            "reps": ("fundamental", "fundamental", "fundamental"),
            "multiplicity": 1,
            "matter": "full",
        },
    ]
    assert _compute_gauge_lacing_ratios(q_he_over)[2] == [([0, 1, 2], False)]


def test_compute_gauge_lacing_ratios_pivoting_and_free_rescaling() -> None:
    """Verify row pivoting and multi-free-column zero-avoidance in RREF."""
    # 4-node single hyperedge: len(free_cols) == 3 > 1 with non-zero c_scales
    q_4_1he = Quiver([1, 1, 1, 1])
    q_4_1he.graph.graph["hyperedges"] = [
        {
            "nodes": (0, 1, 2, 3),
            "charges": (1, 1, 1, 1),
            "reps": (
                "fundamental",
                "fundamental",
                "fundamental",
                "fundamental",
            ),
            "multiplicity": 1,
            "matter": "full",
        }
    ]
    assert _compute_gauge_lacing_ratios(q_4_1he) == (
        {
            0: Fraction(3, 1),
            1: Fraction(1, 1),
            2: Fraction(1, 1),
            3: Fraction(1, 1),
        },
        {0: 3, 1: -1, 2: -1, 3: -1},
        [([0, 1, 2, 3], True)],
    )

    # 4-node 2-hyperedge system requiring row swap and base_m rescaling
    # row0: c1 + c2 - c3 = 0; row1: c0 + c2 - c3 = 0 -> c2=c3=1 gives c0=c1=0
    q_4_2he = Quiver([1, 1, 1, 1])
    q_4_2he.graph.graph["hyperedges"] = [
        {
            "nodes": (1, 2, 3),
            "charges": (1, 1, -1),
            "reps": ("fundamental", "fundamental", "fundamental"),
            "multiplicity": 1,
            "matter": "full",
        },
        {
            "nodes": (0, 2, 3),
            "charges": (1, 1, -1),
            "reps": ("fundamental", "fundamental", "fundamental"),
            "multiplicity": 1,
            "matter": "full",
        },
    ]
    assert _compute_gauge_lacing_ratios(q_4_2he) == (
        {
            0: Fraction(9, 1),
            1: Fraction(9, 1),
            2: Fraction(1, 1),
            3: Fraction(10, 1),
        },
        {0: 9, 1: 9, 2: 1, 3: 10},
        [([0, 1, 2, 3], True)],
    )

    # 3-row elimination with non-zero off-diagonal entries below pivot
    q_4_3he = Quiver([1, 1, 1, 1])
    q_4_3he.graph.graph["hyperedges"] = [
        {
            "nodes": (1, 2, 3),
            "charges": (1, 1, -2),
            "reps": ("fundamental", "fundamental", "fundamental"),
            "multiplicity": 1,
            "matter": "full",
        },
        {
            "nodes": (0, 1, 2),
            "charges": (1, 1, -2),
            "reps": ("fundamental", "fundamental", "fundamental"),
            "multiplicity": 1,
            "matter": "full",
        },
        {
            "nodes": (0, 1, 3),
            "charges": (1, -2, 1),
            "reps": ("fundamental", "fundamental", "fundamental"),
            "multiplicity": 1,
            "matter": "full",
        },
    ]
    assert _compute_gauge_lacing_ratios(q_4_3he) == (
        {
            0: Fraction(1, 1),
            1: Fraction(1, 1),
            2: Fraction(1, 1),
            3: Fraction(1, 1),
        },
        {0: 1, 1: 1, 2: 1, 3: 1},
        [([0, 1, 2, 3], True)],
    )


def test_count_and_has_decoupled_u1_edge_cases() -> None:
    """Verify decoupled U(1) counts with isolated flavors and hyperedges."""
    assert _has_decoupled_u1(Quiver("(1)-[1]")) is False
    assert _has_decoupled_u1(Quiver("(1)-(1)")) is True

    # Single gauge component with isolated N>0 flavor suppresses decoupled U(1)
    q_iso_f = Quiver(["U(1)", "U(1)", "[2]"], [(0, 1, 1)])
    q_iso_f.graph.graph["hyperedges"] = [
        {
            "nodes": (0, 1),
            "charges": (1, -1),
            "reps": ("fundamental", "fundamental"),
            "multiplicity": 1,
            "matter": "full",
        }
    ]
    assert _count_decoupled_u1(q_iso_f) == (0, [])

    # Isolated flavor with self-loop still counts as isolated from gauge nodes
    q_iso_f_sl = Quiver(["U(1)", "U(1)", "[2]"], [(0, 1, 1)])
    q_iso_f_sl.graph.add_edge(2, 2, weight=1)
    assert _count_decoupled_u1(q_iso_f_sl) == (0, [])

    # Isolated flavor node with N == 0 does NOT suppress decoupled U(1)
    q_iso_f0 = Quiver(["U(1)", "U(1)", "[0]"], [(0, 1, 1)])
    assert _count_decoupled_u1(q_iso_f0) == (1, [[0, 1]])

    # Multiple gauge components with isolated N>0 flavor keep decoupled U(1)s
    q_two_comp = Quiver(["U(1)", "U(1)", "[2]"], [])
    assert _count_decoupled_u1(q_two_comp) == (2, [[0], [1]])

    # Inactive hyperedges (mult=0 or N=0 endpoint) do not couple components
    q_he_m0 = Quiver(["U(1)", "U(1)", "[1]"], [])
    q_he_m0.graph.graph["hyperedges"] = [
        {
            "nodes": (0, 2),
            "charges": (1, -1),
            "reps": ("fundamental", "fundamental"),
            "multiplicity": 0,
            "matter": "full",
        }
    ]
    assert _count_decoupled_u1(q_he_m0) == (2, [[0], [1]])

    q_he_n0 = Quiver(["U(1)", "U(1)", "[0]"], [])
    q_he_n0.graph.graph["hyperedges"] = [
        {
            "nodes": (0, 2),
            "charges": (1, -1),
            "reps": ("fundamental", "fundamental"),
            "multiplicity": 1,
            "matter": "full",
        }
    ]
    assert _count_decoupled_u1(q_he_n0) == (2, [[0], [1]])

    # Active hyperedge on one component leaves the other component decoupled
    q_he_one = Quiver(["U(1)", "U(1)", "[2]"], [])
    q_he_one.graph.graph["hyperedges"] = [
        {
            "nodes": (1, 2),
            "charges": (1, -1),
            "reps": ("fundamental", "fundamental"),
            "multiplicity": 1,
            "matter": "full",
        }
    ]
    assert _count_decoupled_u1(q_he_one) == (1, [[0]])

    # Inconsistent component, U(0) gauge, N=0 neighbor, and zero-weight edge
    assert _count_decoupled_u1(Quiver([1], [(0, 0, (1, 1, "sym", False))])) == (
        0,
        [],
    )
    assert _count_decoupled_u1(Quiver([0])) == (0, [])
    assert _count_decoupled_u1(Quiver(["U(1)", "[0]"], [(0, 1, 1)])) == (
        1,
        [[0]],
    )
    q_ext_w0 = Quiver(["U(1)", "U(1)", "[2]"], [(1, 2, 1)])
    q_ext_w0.graph.add_edge(0, 2, weight=0)
    assert _count_decoupled_u1(q_ext_w0) == (1, [[0]])


def test_compute_node_excess_fractional_and_hyperedge_matter() -> None:
    """Verify node excess charge scaling, half-hyperedges, and half-int N_f."""
    # Non-unit charge on 2-node edge scales n_half by mult * abs(q_node)
    q_q2 = Quiver([2, 1], [(0, 1, (1, 2, 1))])
    assert _compute_node_excess(q_q2, 0) == -2

    # Half vs full hyperedge on pseudoreal USp(2) node
    q_he_half = Quiver(
        ["USp(2)", "SO(4)"],
        [],
        hyperedges=[{"nodes": (0, 1), "mult": 1, "matter": "half"}],
    )
    assert _compute_node_excess(q_he_half, 0) == -1

    q_he_full = Quiver(
        ["USp(2)", "SO(4)"],
        [],
        hyperedges=[{"nodes": (0, 1), "mult": 1, "matter": "full"}],
    )
    assert _compute_node_excess(q_he_full, 0) == 1

    # Half-hyperedge on complex U(2) node produces float contrib (1.0 -> int 1)
    q_u2_half = Quiver(["U(2)", "USp(2)"])
    q_u2_half.graph.graph["hyperedges"] = [
        {
            "nodes": (0, 1),
            "charges": (1, 1),
            "reps": ("fundamental", "fundamental"),
            "multiplicity": 1,
            "matter": "half",
        }
    ]
    ex_u2 = _compute_node_excess(q_u2_half, 0)
    assert ex_u2 == -3
    assert isinstance(ex_u2, int)

    # Odd n_half = 3 on SO(3) and exceptional G2 yields half-integer excess
    q_so3_odd = Quiver("(SO(3))-[SO(3)]")
    assert _compute_node_excess(q_so3_odd, 0) == -0.5

    q_g2_odd = Quiver("(G2)-[SO(3)]")
    assert _compute_node_excess(q_g2_odd, 0) == -2.5

    q_g2_even = Quiver("(G2)-[SO(4)]")
    ex_g2_even = _compute_node_excess(q_g2_even, 0)
    assert ex_g2_even == -2
    assert isinstance(ex_g2_even, int)


def test_trivial_nodes_fs_indicators_and_long_root_dynkin_indices() -> None:
    """Verify helper predicates and long-root Dynkin indices across groups."""
    assert _is_u1_or_trivial_node(QuiverNode(algebra="U", N=0)) is True
    assert _is_u1_or_trivial_node(QuiverNode(algebra="SU", N=0)) is True
    assert _is_u1_or_trivial_node(QuiverNode(algebra="U", N=2)) is False

    assert _self_dual_node_fs(QuiverNode(algebra="USp", N=0)) == (1, True)
    assert _self_dual_node_fs(QuiverNode(algebra="SO", N=0)) == (1, True)

    su3 = QuiverNode(algebra="SU", N=3)
    assert _long_root_dynkin_index(su3, None, 1) == 1
    assert _long_root_dynkin_index(su3, "adjoint", 1) == 6
    assert _long_root_dynkin_index(su3, "fundamental", 0) == 0
    su0 = QuiverNode(algebra="SU", N=0)
    assert _long_root_dynkin_index(su0, "fund", 1) == 0

    u1 = QuiverNode(algebra="U", N=1)
    u2 = QuiverNode(algebra="U", N=2)
    so1 = QuiverNode(algebra="SO", N=1)
    so4 = QuiverNode(algebra="SO", N=4)
    assert _long_root_dynkin_index(u1, "determinant", 3) == 9
    assert _long_root_dynkin_index(u2, "determinant", 3) == 0
    assert _long_root_dynkin_index(so1, "determinant", 3) == 0
    assert _long_root_dynkin_index(u2, "fundamental", 3) == 1
    assert _long_root_dynkin_index(u1, "fundamental", 3) == 9
    assert _long_root_dynkin_index(u2, "adjoint", 1) == 4
    assert _long_root_dynkin_index(u1, "adjoint", 1) == 0
    assert _long_root_dynkin_index(so4, "adjoint", 1) == 4

    for n_so, q_so, exp_idx in ((1, 1, 0), (2, 3, 18), (3, 1, 4), (4, 1, 2)):
        so_node = QuiverNode(algebra="SO", N=n_so)
        assert _long_root_dynkin_index(so_node, "fund", q_so) == exp_idx
    g2_node = QuiverNode(algebra="G2", N=7)
    assert _long_root_dynkin_index(g2_node, "fund", 1) == 2


def test_parity_anomaly_detection_and_warning_truncation() -> None:
    """Verify Z_2 parity anomaly filters and warning truncation boundary."""
    # Flavor nodes must not enter gauge_nodes even when their I_half is odd
    assert _find_parity_anomalous_nodes(Quiver("(USp(2))-[SO(3)]")) == [
        (0, "USp(2)", 3)
    ]
    assert _find_parity_anomalous_nodes(Quiver("(SO(3))-[USp(2)]")) == []

    # Non-positive edge mult or non-unit charge on non-abelian leg skipped
    q_neg_m = Quiver(["USp(2)", "[SO(3)]"])
    q_neg_m.graph.add_edge(0, 1, weight=(-1, 1, 1))
    assert _find_parity_anomalous_nodes(q_neg_m) == []

    q_non_lag_e = Quiver(["USp(2)", "[SO(3)]"], [(0, 1, (1, 1, 2))])
    assert _find_parity_anomalous_nodes(q_non_lag_e) == []

    # Higher charge on abelian disconnected O(2) leg contributes +2
    q_o2_v = Quiver(
        ["USp(2)", "[SO(3)]", "[O(2)]"],
        [(0, 1, 1), (0, 2, (1, 1, 2))],
    )
    assert _find_parity_anomalous_nodes(q_o2_v) == [(0, "USp(2)", 5)]

    q_o2_u = Quiver(
        ["[O(2)]", "USp(2)", "[SO(3)]"],
        [(0, 1, (1, 2, 1)), (1, 2, 1)],
    )
    assert _find_parity_anomalous_nodes(q_o2_u) == [(1, "USp(2)", 5)]

    # Raw algebra outside _REAL_OR_PSEUDOREAL_ALGEBRAS skipped on 2-edges
    q_raw_o = Quiver("(USp(2))-[O(3)]")
    q_raw_o.graph.nodes[1]["data"].algebra = "O"
    assert _find_parity_anomalous_nodes(q_raw_o) == []

    # Hyperedges: q_a=2 on USp(2) skipped; determinant rep with q_a=3 kept
    q_he_nonlag = Quiver(["USp(2)", "[SO(3)]"])
    q_he_nonlag.graph.graph["hyperedges"] = [
        {
            "nodes": (0, 1),
            "charges": (2, 1),
            "reps": ("fundamental", "fundamental"),
            "multiplicity": 1,
            "matter": "half",
        }
    ]
    assert _find_parity_anomalous_nodes(q_he_nonlag) == []

    q_he_det = Quiver(["O(3)", "USp(2)"])
    q_he_det.graph.graph["hyperedges"] = [
        {
            "nodes": (0, 1),
            "charges": (3, 1),
            "reps": ("determinant", "fundamental"),
            "multiplicity": 1,
            "matter": "half",
        }
    ]
    assert _find_parity_anomalous_nodes(q_he_det) == [(1, "USp(2)", 1)]

    # Repeated gauge node in 3-leg half-hyperedge exercises other_v_dim > 1
    q_he_multi = Quiver(["SU(2)", "SU(2)", "[SO(3)]"])
    q_he_multi.graph.graph["hyperedges"] = [
        {
            "nodes": (0, 0, 1),
            "charges": (1, 1, 1),
            "reps": ("fundamental", "fundamental", "fundamental"),
            "multiplicity": 1,
            "matter": "half",
        },
        {
            "nodes": (0, 2),
            "charges": (1, 1),
            "reps": (None, None),
            "multiplicity": 1,
            "matter": "half",
        },
    ]
    assert _find_parity_anomalous_nodes(q_he_multi) == [(0, "SU(2)", 11)]

    # _warn_parity_anomaly early return and max_report=10 boundary
    mock_bad_graph: Quiver = SimpleNamespace(graph=123)  # type: ignore[assignment]
    _warn_parity_anomaly(mock_bad_graph, warn=False)

    q_10 = Quiver(
        ["USp(2)"] * 10 + ["[SO(3)]"], [(i, 10, 1) for i in range(10)]
    )
    with warnings.catch_warnings(record=True) as rec_10:
        warnings.simplefilter("always")
        _warn_parity_anomaly(q_10, warn=True, stacklevel=1)
    assert len(rec_10) == 1
    assert ", ..." not in str(rec_10[0].message)

    q_11 = Quiver(
        ["USp(2)"] * 11 + ["[SO(3)]"], [(i, 11, 1) for i in range(11)]
    )
    with warnings.catch_warnings(record=True) as rec_11:
        warnings.simplefilter("always")
        _warn_parity_anomaly(q_11, warn=True, stacklevel=1)
    assert len(rec_11) == 1
    assert ", ..." in str(rec_11[0].message)


def test_diagnose_hb_empty_and_free_hypers() -> None:
    """Verify `free_hypers` addition on empty and non-empty quivers."""
    q_empty = Quiver([], free_hypers=3)
    assert _diagnose_higgs_branch(q_empty) == (3, None)

    q_u1 = Quiver("(1)-[2]", free_hypers=3)
    assert _diagnose_higgs_branch(q_u1) == (4, None)
    assert dim_hb(q_u1) == 4


def test_diagnose_hb_abelian_node_classification() -> None:
    """Verify abelian gauge node filtering across flavor and rank/algebra."""
    q_flavors = Quiver(
        ["SU(2)", "[4]", "[1]", "[SO(2)]"],
        [(0, 1, 1)],
    )
    assert _diagnose_higgs_branch(q_flavors) == (5, None)

    assert _diagnose_higgs_branch(Quiver("(SU(2))@adj")) == (0, None)
    assert _diagnose_higgs_branch(
        Quiver("(2)@"), decoupling_node=False
    ) == (0, None)

    q_so3_adj = Quiver(
        ["SO(3)", "SU(2)", "[4]"],
        [(0, 0, (1, "adj")), (1, 2, 1)],
    )
    assert _diagnose_higgs_branch(q_so3_adj) == (5, None)

    q_so1 = Quiver(
        ["SO(1)", "SU(2)", "[4]"],
        [(1, 2, 1)],
    )
    assert _diagnose_higgs_branch(q_so1) == (5, None)

    for ab_label in ("U(1)", "SO(2)", "O+(2)"):
        q_un = Quiver([ab_label, "SU(2)", "[4]"], [(1, 2, 1)])
        val, reason = _diagnose_higgs_branch(q_un)
        assert val is None
        assert reason is not None
        assert "carries no charged hypermultiplets" in reason


def test_diagnose_hb_self_loop_validation_and_abelian_charging() -> None:
    """Verify self-loop charge validation and abelian charging criteria."""
    q_zero_mult = Quiver(
        ["SU(2)", "[4]"],
        [(0, 1, 1), (0, 0, (0, 0, None, False))],
    )
    assert _diagnose_higgs_branch(q_zero_mult) == (5, None)

    q_self_q0 = Quiver([1], [])
    q_self_q0.graph.add_edge(0, 0, weight=(1, 0, None, False))
    val_q0, reason_q0 = _diagnose_higgs_branch(q_self_q0)
    assert val_q0 is None
    assert reason_q0 is not None
    assert ": self-loop on node 0" in reason_q0
    assert "determinant" not in reason_q0

    q_self_det0 = Quiver([1], [])
    q_self_det0.graph.add_edge(0, 0, weight=(1, 0, "determinant", False))
    val_det0, reason_det0 = _diagnose_higgs_branch(q_self_det0)
    assert val_det0 is None
    assert reason_det0 is not None
    assert "determinant self-loop on node 0" in reason_det0

    val_nonab, reason_nonab = _diagnose_higgs_branch(
        Quiver([2], [(0, 0, (1, 2, None, False))])
    )
    assert val_nonab is None
    assert reason_nonab is not None
    assert "no 3d N=4 Lagrangian" in reason_nonab

    q_u2_det_q2 = Quiver(
        ["U(2)", "[4]"],
        [(0, 1, 1), (0, 0, (1, 2, "determinant", False))],
    )
    assert _diagnose_higgs_branch(q_u2_det_q2) == (5, None)

    q_u0_self = Quiver(
        [QuiverNode(0, algebra="U"), "SU(2)", "[4]"],
        [(1, 2, 1)],
    )
    q_u0_self.graph.add_edge(0, 0, weight=(1, 0, None, False))
    assert _diagnose_higgs_branch(q_u0_self, decoupling_node=False) == (
        5,
        None,
    )

    for loop_spec in (
        (1, 1, "symmetric", False),
        (1, 1, "fundamental", False),
        (1, 2, None, False),
        (1, 1, "determinant", False),
    ):
        q_charged = Quiver(
            ["U(1)", "SU(2)", "[4]"],
            [(0, 0, loop_spec), (1, 2, 1)],
        )
        assert _diagnose_higgs_branch(
            q_charged, decoupling_node=False
        ) == (5, None)

    for neutral_spec in (
        (1, 1, None, False),
        (1, 2, "adjoint", False),
    ):
        q_neutral = Quiver(
            ["U(1)", "SU(2)", "[4]"],
            [(0, 0, neutral_spec), (1, 2, 1)],
        )
        val_n, reason_n = _diagnose_higgs_branch(
            q_neutral, decoupling_node=False
        )
        assert val_n is None
        assert reason_n is not None
        assert "carries no charged hypermultiplets" in reason_n

    q_so2_det = Quiver(
        ["SO(2)", "SU(2)", "[4]"],
        [(0, 0, (1, 1, "determinant", False)), (1, 2, 1)],
    )
    val_sd, reason_sd = _diagnose_higgs_branch(
        q_so2_det, decoupling_node=False
    )
    assert val_sd is None
    assert reason_sd is not None
    assert "carries no charged hypermultiplets" in reason_sd


def test_diagnose_hb_distinct_edges_and_trivial_endpoints() -> None:
    """Verify distinct-node edge charge checks and `N=0` endpoint skipping."""
    q_zero_ch = Quiver(
        ["SU(2)", "[4]"],
        [(0, 1, [(1, 1, -1), (0, 0, 0)])],
    )
    assert _diagnose_higgs_branch(q_zero_ch) == (5, None)

    for q_pair in ((1, 0, -1), (1, 1, 0)):
        q_bad = Quiver(["U(1)", "[2]"], [])
        q_bad.graph.add_edge(0, 1, weight=q_pair)
        val, reason = _diagnose_higgs_branch(q_bad)
        assert val is None
        assert reason is not None
        assert "zero hypermultiplet charge" in reason

    val_u, reason_u = _diagnose_higgs_branch(
        Quiver(["SU(2)", "[2]"], [(0, 1, (1, 2, -1))])
    )
    assert val_u is None
    assert reason_u is not None
    assert "non-abelian node 0" in reason_u

    val_v, reason_v = _diagnose_higgs_branch(
        Quiver(["[2]", "SU(2)"], [(0, 1, (1, 1, -2))])
    )
    assert val_v is None
    assert reason_v is not None
    assert "non-abelian node 1" in reason_v

    q_triv_u = Quiver(
        [QuiverNode(0, is_flavor=True, algebra="U"), "SU(2)", "[4]"],
        [(1, 2, 1)],
    )
    q_triv_u.graph.add_edge(0, 1, weight=(1, 0, 0))
    assert _diagnose_higgs_branch(q_triv_u) == (5, None)

    q_triv_v = Quiver(
        ["SU(2)", QuiverNode(0, is_flavor=True, algebra="U"), "[4]"],
        [(0, 2, 1)],
    )
    q_triv_v.graph.add_edge(0, 1, weight=(1, 0, 0))
    assert _diagnose_higgs_branch(q_triv_v) == (5, None)


def test_diagnose_hb_orthosymplectic_and_mixed_edges() -> None:
    """Verify mixed complex-pseudoreal and orthosymplectic FS pairing rules."""
    assert _diagnose_higgs_branch(Quiver("(1)-[USp(4)]")) == (3, None)
    assert _diagnose_higgs_branch(Quiver("[USp(4)]-(1)")) == (3, None)

    val_orth, reason_orth = _diagnose_higgs_branch(
        Quiver(["SO(3)", "[SO(4)]"], [(0, 1, 1)])
    )
    assert val_orth is None
    assert reason_orth is not None
    assert "Frobenius--Schur indicator +1" in reason_orth

    assert _diagnose_higgs_branch(
        Quiver(["[SO(4)]", "SO(2)"], [(0, 1, 1)])
    ) == (3, None)
    assert _diagnose_higgs_branch(
        Quiver(["SO(2)", "[SO(4)]"], [(0, 1, 1)])
    ) == (3, None)

    assert _diagnose_higgs_branch(
        Quiver(["USp(2)", "[SO(3)]"], [(0, 1, 1)])
    ) == (0, None)
    assert _diagnose_higgs_branch(
        Quiver(["USp(2)", "[SO(5)]"], [(0, 1, 1)])
    ) == (2, None)


def test_diagnose_hb_hyperedges_and_abelian_charging() -> None:
    """Verify hyperedge validation, half-hyper pairing, and abelian charging."""
    q_det_he = Quiver(
        ["U(2)", "[4]"],
        [(0, 1, 1)],
        hyperedges=[
            {
                "nodes": (0, 1),
                "reps": ("determinant", "fundamental"),
                "charges": (2, -1),
                "mult": 1,
            }
        ],
    )
    assert _diagnose_higgs_branch(q_det_he) == (8, None)

    q_bad_he = Quiver(
        ["U(2)", "[4]"],
        [(0, 1, 1)],
        hyperedges=[
            {
                "nodes": (0, 1),
                "reps": ("fundamental", "fundamental"),
                "charges": (2, -1),
                "mult": 1,
            }
        ],
    )
    val_bhe, reason_bhe = _diagnose_higgs_branch(q_bad_he)
    assert val_bhe is None
    assert reason_bhe is not None
    assert "attaches non-unit charge q=2" in reason_bhe

    q_triv_he = Quiver(
        [QuiverNode(0, is_flavor=True, algebra="U"), "SU(2)", "[4]"],
        [(1, 2, 1)],
    )
    q_triv_he.graph.graph["hyperedges"] = [
        {
            "nodes": (0, 2),
            "charges": (0, 1),
            "reps": ("fundamental", "fundamental"),
            "multiplicity": 1,
            "matter": "full",
        }
    ]
    assert _diagnose_higgs_branch(q_triv_he) == (5, None)

    q_mult0_he = Quiver(["U(1)", "SU(2)", "[4]"], [(1, 2, 1)])
    q_mult0_he.graph.graph["hyperedges"] = [
        {
            "nodes": (0, 2),
            "charges": (1, -1),
            "reps": ("fundamental", "fundamental"),
            "multiplicity": 0,
            "matter": "full",
        }
    ]
    val_m0, reason_m0 = _diagnose_higgs_branch(
        q_mult0_he, decoupling_node=False
    )
    assert val_m0 is None
    assert reason_m0 is not None
    assert "carries no charged hypermultiplets" in reason_m0

    q_dim0_he = Quiver(
        ["U(1)", "SU(2)", "[4]", QuiverNode(0, is_flavor=True, algebra="U")],
        [(1, 2, 1)],
        hyperedges=[
            {
                "nodes": (0, 3),
                "reps": ("fundamental", "fundamental"),
                "charges": (1, -1),
                "mult": 1,
            }
        ],
    )
    val_d0, reason_d0 = _diagnose_higgs_branch(
        q_dim0_he, decoupling_node=False
    )
    assert val_d0 is None
    assert reason_d0 is not None
    assert "carries no charged hypermultiplets" in reason_d0

    q_adj_he = Quiver(
        ["U(1)", "SU(2)", "[4]"],
        [(1, 2, 1)],
        hyperedges=[
            {
                "nodes": (0, 2),
                "reps": ("adjoint", "fundamental"),
                "charges": (1, -1),
                "mult": 1,
            }
        ],
    )
    val_adj, reason_adj = _diagnose_higgs_branch(
        q_adj_he, decoupling_node=False
    )
    assert val_adj is None
    assert reason_adj is not None
    assert "carries no charged hypermultiplets" in reason_adj

    q_u1_det_he = Quiver(
        ["U(1)", "SU(2)", "[4]"],
        [(1, 2, 1)],
        hyperedges=[
            {
                "nodes": (0, 2),
                "reps": ("determinant", "fundamental"),
                "charges": (1, -1),
                "mult": 1,
            }
        ],
    )
    assert _diagnose_higgs_branch(q_u1_det_he, decoupling_node=False) == (
        8,
        None,
    )


def test_diagnose_hb_gauge_dimensions_and_self_loop_representations() -> None:
    """Verify `dim_g` and `nh_self` across algebras, reps, and tracelessness."""
    assert _diagnose_higgs_branch(Quiver("(SO(5))-[USp(6)]")) == (5, None)

    q_su0 = Quiver(
        [QuiverNode(0, algebra="SU"), "SU(2)", "[4]"], [(1, 2, 1)]
    )
    assert _diagnose_higgs_branch(q_su0) == (5, None)

    q_u3_fund = Quiver(
        ["U(3)", "[4]"],
        [(0, 1, 1), (0, 0, (2, 1, "fundamental", False))],
    )
    assert _diagnose_higgs_branch(q_u3_fund) == (9, None)

    q_usp4_asym = Quiver(
        ["USp(4)", "[SO(4)]"],
        [(0, 1, 1), (0, 0, (2, 1, "antisymmetric", False))],
    )
    assert _diagnose_higgs_branch(q_usp4_asym) == (10, None)

    q_usp4_asym_tr = Quiver(
        ["USp(4)", "[SO(4)]"],
        [(0, 1, 1), (0, 0, (2, 1, "antisymmetric", True))],
    )
    assert _diagnose_higgs_branch(q_usp4_asym_tr) == (8, None)

    q_usp4_sym = Quiver(
        ["USp(4)", "[SO(4)]"],
        [(0, 1, 1), (0, 0, (2, 1, "symmetric", False))],
    )
    assert _diagnose_higgs_branch(q_usp4_sym) == (18, None)

    q_so4_sym = Quiver(
        ["SO(4)", "[USp(4)]"],
        [(0, 1, 1), (0, 0, (2, 1, "symmetric", False))],
    )
    assert _diagnose_higgs_branch(q_so4_sym) == (22, None)

    q_so4_sym_tr = Quiver(
        ["SO(4)", "[USp(4)]"],
        [(0, 1, 1), (0, 0, (2, 1, "symmetric", True))],
    )
    assert _diagnose_higgs_branch(q_so4_sym_tr) == (20, None)

    q_su3_asym = Quiver(
        ["SU(3)", "[3]"],
        [(0, 1, 1), (0, 0, (2, 1, "antisymmetric", False))],
    )
    assert _diagnose_higgs_branch(q_su3_asym) == (7, None)

    q_su3_sym = Quiver(
        ["SU(3)", "[3]"],
        [(0, 1, 1), (0, 0, (2, 1, "symmetric", False))],
    )
    assert _diagnose_higgs_branch(q_su3_sym) == (13, None)

    q_u3_tr_adj = Quiver(
        ["U(3)"],
        [(0, 0, (2, 1, None, True))],
    )
    assert _diagnose_higgs_branch(q_u3_tr_adj, decoupling_node=False) == (
        7,
        None,
    )

    q_su3_tr_adj = Quiver(
        ["SU(3)"],
        [(0, 0, (2, 1, None, True))],
    )
    assert _diagnose_higgs_branch(q_su3_tr_adj) == (8, None)

    q_u0_tr_adj = Quiver(
        [QuiverNode(0, algebra="U"), "SU(2)", "[4]"],
        [(0, 0, (1, 1, None, True)), (1, 2, 1)],
    )
    assert _diagnose_higgs_branch(q_u0_tr_adj, decoupling_node=False) == (
        5,
        None,
    )


def test_diagnose_hb_decoupling_lattice_constraints_and_kernels() -> None:
    """Verify `ungauge_mode`, `lattice_constraints`, and abelian kernels."""
    q_flav_u1 = Quiver("(1)-[2]")
    assert _diagnose_higgs_branch(
        q_flav_u1, ungauge_mode="fixed-charge", decoupling_node=True
    ) == (2, None)
    assert _diagnose_higgs_branch(
        q_flav_u1, ungauge_mode="fixed-charge", decoupling_node=0
    ) == (2, None)
    assert _diagnose_higgs_branch(
        q_flav_u1, ungauge_mode="fixed-charge", decoupling_node=None
    ) == (1, None)
    assert _diagnose_higgs_branch(
        q_flav_u1, ungauge_mode="fixed-charge", decoupling_node=False
    ) == (1, None)
    assert _diagnose_higgs_branch(
        q_flav_u1, ungauge_mode="", decoupling_node=True
    ) == (1, None)

    q_iso_u1 = Quiver(["U(1)", "U(2)"], [(1, 1, 2)])
    val_iso, reason_iso = _diagnose_higgs_branch(q_iso_u1)
    assert val_iso is None
    assert reason_iso is not None
    assert "carries no charged hypermultiplets" in reason_iso

    q_loop_u1 = Quiver(["U(1)", "U(2)"], [(0, 0, 1), (1, 1, 2)])
    assert _diagnose_higgs_branch(q_loop_u1) == (6, None)
    val_lf, reason_lf = _diagnose_higgs_branch(
        q_loop_u1, decoupling_node=False
    )
    assert val_lf is None
    assert reason_lf is not None
    assert "carries no charged hypermultiplets" in reason_lf

    q_z_comp = Quiver(["U(1)", "[2]", "U(2)"], [(0, 1, 1), (2, 2, 2)])
    q_z_comp.graph.add_edge(0, 2, weight=0)
    assert _diagnose_higgs_branch(q_z_comp) == (6, None)

    val_k2, reason_k2 = _diagnose_higgs_branch(
        Quiver("(1)=2=(1)"), decoupling_node=False
    )
    assert val_k2 is None
    assert reason_k2 is not None
    assert "abelian gauge subgroup is uncharged" in reason_k2

    assert _diagnose_higgs_branch(
        Quiver("(1)-[2]-(1)"),
        ungauge_mode="standard",
        decoupling_node=0,
    ) == (2, None)

    q_kern3 = Quiver(
        ["U(1)", "U(1)", "U(1)", "[2]"],
        [(0, 1, 2), (2, 3, 1)],
        hyperedges=[
            {
                "nodes": (0, 1, 2),
                "charges": (1, -1, 1),
                "mult": 1,
            }
        ],
    )
    assert _diagnose_higgs_branch(q_kern3) == (3, None)
    val_k3, reason_k3 = _diagnose_higgs_branch(q_kern3, decoupling_node=False)
    assert val_k3 is None
    assert reason_k3 is not None
    assert "abelian gauge subgroup is uncharged" in reason_k3

    assert _diagnose_higgs_branch(
        q_kern3,
        lattice_constraints=[{"nodes": [0], "coefficients": [1]}],
    ) == (3, None)

    val_k3_f, reason_k3_f = _diagnose_higgs_branch(
        q_kern3,
        decoupling_node=False,
        lattice_constraints=[{"nodes": [0], "coefficients": [1]}],
    )
    assert val_k3_f is None
    assert reason_k3_f is not None
    assert "abelian gauge subgroup is uncharged" in reason_k3_f

    q_so2_kern = Quiver(
        ["SO(2)", "U(1)", "[2]"],
        [(1, 2, 1)],
        hyperedges=[
            {
                "nodes": (0, 1),
                "reps": ("adjoint", "fundamental"),
                "charges": (1, 1),
                "mult": 1,
            }
        ],
    )
    val_sk, reason_sk = _diagnose_higgs_branch(q_so2_kern)
    assert val_sk is None
    assert reason_sk is not None
    assert "carries no charged hypermultiplets" in reason_sk


def test_collective_ugly_monopole_single_entry_and_self_loops() -> None:
    """Verify single-entry and self-loop `2*Delta == 1` unitary monopoles."""
    # Empty and flavor-only quivers have no gauge components.
    assert _has_collective_ugly_monopole(Quiver([])) is False
    assert classify_quiver(Quiver([])) == "Good"
    assert _has_collective_ugly_monopole(Quiver("[2]")) is False

    # Adjoint single-entry probe on U(3)@ (N - nu = 2) and U(2)@det-(2).
    q_u3_adj = Quiver("[1] - (3)@")
    assert _has_collective_ugly_monopole(q_u3_adj) is True
    assert classify_quiver(q_u3_adj) == "Ugly"

    q_u2_det_pair = Quiver(
        ["U(2)", "U(2)"],
        [(0, 0, (1, 1, "determinant", False)), (0, 1, 1)],
    )
    assert _has_collective_ugly_monopole(q_u2_det_pair) is True

    # Unframed U(2)@det == U(2) without flavor (and with [0] zero-rank flavor)
    # must NOT run framed collective probes.
    q_unframed_det = Quiver(
        ["U(2)", "U(2)"],
        [(0, 0, (1, 1, "determinant", False)), (0, 1, 2)],
    )
    assert _has_collective_ugly_monopole(q_unframed_det) is False

    q_zero_flv_det = Quiver(
        ["[0]", "U(2)", "U(2)"],
        [(0, 1, 1), (1, 1, (1, 1, "determinant", False)), (1, 2, 2)],
    )
    assert _has_collective_ugly_monopole(q_zero_flv_det) is False

    # Determinant self-loops (mult=3 and charge q_s=2) and charge-2 @asym.
    q_det3 = Quiver(["U(2)"], [(0, 0, (3, 1, "determinant", False))])
    assert _has_collective_ugly_monopole(q_det3) is True

    q_det_q2 = Quiver(
        ["[1]", "U(2)"],
        [(0, 1, 1), (1, 1, (1, 2, "determinant", False))],
    )
    assert _has_collective_ugly_monopole(q_det_q2) is True

    q_asym_q2 = Quiver(
        ["[1]", "U(3)"],
        [(0, 1, 1), (1, 1, (1, 2, "antisymmetric", False))],
    )
    assert _has_collective_ugly_monopole(q_asym_q2) is True

    # Charge-2 adjoint self-loops (False -> True under q_s / rep_s mutants),
    # non-simply-laced U(14) => U(4)@adj (lu(U(4))=2, nu=2, N-nu=2),
    # non-simply-laced 2*B2^(1) framed on lu=1 (Ugly) vs lu=2 (Good),
    # and multiplicity-2 adjoint self-loop on U(2)@2 - U(6).
    q_adj_q2_f1 = Quiver(
        ["[1]", "U(2)"],
        [(0, 1, 1), (1, 1, (1, 2, "adjoint", False))],
    )
    assert _has_collective_ugly_monopole(q_adj_q2_f1) is False

    q_adj_q2_f2 = Quiver(
        ["[2]", "U(2)"],
        [(0, 1, 1), (1, 1, (1, 2, "adjoint", False))],
    )
    assert _has_collective_ugly_monopole(q_adj_q2_f2) is False

    q_nsl_u14_u4 = Quiver(
        ["[1]", "U(14)", "U(4)", "[9]"],
        [(0, 1, 1), (1, 2, (1, 2, 1)), (2, 2, 1), (2, 3, 1)],
    )
    assert _has_collective_ugly_monopole(q_nsl_u14_u4) is True

    q_2b2_lu1 = Quiver(
        ["[1]", "U(2)", "U(2)", "U(2)"],
        [(0, 1, 1), (1, 2, (1, 2, 1)), (2, 3, (1, 1, 2))],
    )
    assert _has_collective_ugly_monopole(q_2b2_lu1) is True
    assert classify_quiver(q_2b2_lu1) == "Ugly"

    q_2b2_lu2 = Quiver(
        ["U(2)", "U(2)", "U(2)", "[3]"],
        [(0, 1, (1, 2, 1)), (1, 2, (1, 1, 2)), (1, 3, 1)],
    )
    assert _has_collective_ugly_monopole(q_2b2_lu2) is False
    assert classify_quiver(q_2b2_lu2) == "Good"

    q_mult2_adj = Quiver(
        ["[2]", "U(2)", "U(6)", "[3]"],
        [(0, 1, 1), (1, 1, 2), (1, 2, 1), (2, 3, 1)],
    )
    assert _has_collective_ugly_monopole(q_mult2_adj) is True


def test_collective_ugly_monopole_framed_and_leaf_subquivers() -> None:
    """Verify framed comark/uniform-1 and unframed `U(1)`-leaf ugly probes."""
    # Framed A2^(1) triangle (no self-loops) and framed 2 * D4^(1) (g_all = 2,
    # central U(4) has nu_val = 2 in nt_gcd).
    q_a2_framed = Quiver(
        ["[1]", "U(1)", "U(1)", "U(1)"],
        [(0, 1, 1), (1, 2, 1), (2, 3, 1), (3, 1, 1)],
    )
    assert _has_collective_ugly_monopole(q_a2_framed) is True
    assert classify_quiver(q_a2_framed) == "Ugly"

    q_2d4_framed = Quiver(
        ["U(4)", "U(2)", "U(2)", "U(2)", "U(2)", "[1]"],
        [(0, 1, 1), (0, 2, 1), (0, 3, 1), (0, 4, 1), (1, 5, 1)],
    )
    assert _has_collective_ugly_monopole(q_2d4_framed) is True
    assert classify_quiver(q_2d4_framed) == "Ugly"

    # Uniform-1 probe nt_one when g_all != max(N) and nt_gcd has 2*Delta == 3.
    q_nt_one = Quiver(["[1]", "U(3)", "U(2)"], [(0, 1, 1), (1, 2, 2)])
    assert _has_collective_ugly_monopole(q_nt_one) is True

    # 2-node unframed (1)-(1) hits Probe 3 (len(comp) == 2).
    assert _has_collective_ugly_monopole(Quiver("(1) - (1)")) is True

    # Unframed 1408.6835 U(1)-leaf attached to 2 * A2^(1) (both leaf orders
    # u_leaf < nb and u_leaf > nb, plus trivial @adj on the U(1) leaf).
    q_leaf_first = Quiver(
        ["U(1)", "U(2)", "U(2)", "U(2)"],
        [(0, 1, 1), (1, 2, 1), (2, 3, 1), (3, 1, 1)],
    )
    assert _has_collective_ugly_monopole(q_leaf_first) is True
    assert classify_quiver(q_leaf_first) == "Ugly"

    q_leaf_last = Quiver(
        ["U(2)", "U(2)", "U(2)", "U(1)"],
        [(0, 1, 1), (1, 2, 1), (2, 0, 1), (0, 3, 1)],
    )
    assert _has_collective_ugly_monopole(q_leaf_last) is True
    assert classify_quiver(q_leaf_last) == "Ugly"

    q_leaf_selfloop = Quiver(
        ["U(1)", "U(2)", "U(2)", "U(2)"],
        [(0, 0, 1), (0, 1, 1), (1, 2, 1), (2, 3, 1), (3, 1, 1)],
    )
    assert _has_collective_ugly_monopole(q_leaf_selfloop) is True


def test_collective_ugly_monopole_hyperedges_and_lacing() -> None:
    """Verify hyperedge convolution, half-hypers, and leaf degree probes."""
    # Consistent diamond (U(2), U(1), U(1), U(1)) has unframed nt_one == 1
    # and no U(1) leaf; [0] flavors, mult=0 hyperedges, and disjoint
    # hyperedges must NOT set comp_has_flavor = True.
    diam_nodes = ["U(2)", "U(1)", "U(1)", "U(1)"]
    diam_edges = [(0, 1, 1), (0, 2, 1), (0, 3, 1), (1, 2, 1), (1, 3, 1)]
    assert (
        _has_collective_ugly_monopole(
            Quiver([*diam_nodes, "[0]"], [*diam_edges, (0, 4, 1)])
        )
        is False
    )
    assert (
        _has_collective_ugly_monopole(
            Quiver(
                [*diam_nodes, "[0]"],
                diam_edges,
                hyperedges=[{"nodes": (0, 4), "mult": 1, "charges": (1, 1)}],
            )
        )
        is False
    )
    q_diam_hm0 = Quiver(
        [*diam_nodes, "[1]"],
        diam_edges,
        hyperedges=[{"nodes": (0, 4), "mult": 1, "charges": (1, 1)}],
    )
    q_diam_hm0.graph.graph["hyperedges"][0]["multiplicity"] = 0
    assert _has_collective_ugly_monopole(q_diam_hm0) is False
    assert (
        _has_collective_ugly_monopole(
            Quiver(
                [*diam_nodes, "[2]", "[2]"],
                diam_edges,
                hyperedges=[{"nodes": (4, 5), "mult": 1, "charges": (1, 1)}],
            )
        )
        is False
    )

    # Purely internal or disjoint hyperedges must NOT set comp_has_flavor.
    q_he_internal_unframed = Quiver(
        ["U(2)", "U(2)"],
        [(0, 0, (1, 1, "determinant", False)), (0, 1, 1)],
        hyperedges=[
            {
                "nodes": (0, 1),
                "mult": 1,
                "charges": (1, 1),
                "reps": ("fundamental", "antifundamental"),
            }
        ],
    )
    assert _has_collective_ugly_monopole(q_he_internal_unframed) is False

    q_he_disjoint = Quiver(
        ["U(1)", "[2]", "[2]"],
        [(0, 0, (1, 1, "fundamental", False))],
        hyperedges=[{"nodes": (1, 2), "mult": 1, "charges": (1, 1)}],
    )
    assert _has_collective_ugly_monopole(q_he_disjoint) is False

    # Active 3-leg hyperedge on (U(2), U(2), [2]) with (fund, afund) + [1]
    # framing: tests n_zero = N - nu, antifundamental sign, and c_acc * c_l.
    q_he_bifund = Quiver(
        ["U(2)", "U(2)", "[2]", "[1]"],
        [(0, 3, 1)],
        hyperedges=[
            {
                "nodes": (0, 1, 2),
                "mult": 1,
                "charges": (1, 1, 1),
                "reps": ("fundamental", "antifundamental", "fundamental"),
            }
        ],
    )
    assert _has_collective_ugly_monopole(q_he_bifund) is True

    # Half-hypermultiplet hyperedge: U(2)-adjoint (FS=+1) x [USp(2)]-fund
    # (FS=-1) has total FS=-1 (matter='half'), testing m_scale = 0.5.
    q_he_half = Quiver(
        ["U(2)", "[USp(2)]", "[1]"],
        [(0, 2, 1)],
        hyperedges=[
            {
                "nodes": (0, 1),
                "mult": 1,
                "charges": (1, 1),
                "reps": ("adjoint", "fundamental"),
                "matter": "half",
            }
        ],
    )
    assert _has_collective_ugly_monopole(q_he_half) is True
    assert classify_quiver(q_he_half) == "Ugly"

    # Non-simply-laced 2*B2^(1) (lu_0=1, lu_1=2) framed by [1] on node 0 (+1)
    # and hyperedge (1, 4) on node 1 (+2 via s_q * lu_s = 2 -> total 3, Good;
    # under s_q // lu_s = 0, total drops to 1, falsely Ugly).
    q_he_laced = Quiver(
        ["U(2)", "U(2)", "U(2)", "[1]", "[1]"],
        [(0, 1, (1, 2, 1)), (1, 2, (1, 1, 2)), (0, 3, 1)],
        hyperedges=[{"nodes": (1, 4), "mult": 1, "charges": (1, 1)}],
    )
    assert _has_collective_ugly_monopole(q_he_laced) is False
    assert classify_quiver(q_he_laced) == "Good"

    # Mixed (symmetric, fundamental) breaks r_key == 'fundamental' sign parity,
    # and laced U(4) (nu=2, n_zero=2, lu=2) exercises adjoint, antisymmetric,
    # and symmetric block-weight decompositions in _leg_block_weights.
    q_rkey_sym_fund = Quiver(
        ["U(1)", "U(2)", "[1]", "[1]"],
        [(0, 1, (1, 2, 1)), (0, 3, 1)],
        hyperedges=[
            {
                "nodes": (0, 1, 2),
                "mult": 1,
                "charges": (1, -1, 1),
                "reps": ("symmetric", "fundamental", "fundamental"),
            }
        ],
    )
    assert _has_collective_ugly_monopole(q_rkey_sym_fund) is True

    q_he_adj_block = Quiver(
        ["U(14)", "U(2)", "U(4)", "[1]", "[7]", "[6]"],
        [(0, 1, 1), (1, 2, (1, 2, 1)), (0, 4, 1), (1, 5, 1)],
        hyperedges=[
            {
                "nodes": (1, 2, 3),
                "mult": 1,
                "charges": (1, 1, 1),
                "reps": ("fundamental", "adjoint", "fundamental"),
            }
        ],
    )
    assert _has_collective_ugly_monopole(q_he_adj_block) is True

    q_he_asym_block = Quiver(
        ["U(10)", "U(2)", "U(4)", "[1]", "[4]", "[7]"],
        [(0, 1, 1), (1, 2, (1, 2, 1)), (0, 4, 1), (1, 5, 1)],
        hyperedges=[
            {
                "nodes": (1, 2, 3),
                "mult": 1,
                "charges": (-4, 1, 1),
                "reps": ("fundamental", "antisymmetric", "fundamental"),
            }
        ],
    )
    assert _has_collective_ugly_monopole(q_he_asym_block) is True

    q_he_sym_block = Quiver(
        ["U(10)", "U(2)", "U(4)", "[1]", "[1]", "[6]"],
        [(0, 1, 1), (1, 2, (1, 2, 1)), (0, 4, 1), (1, 5, 1)],
        hyperedges=[
            {
                "nodes": (1, 2, 3),
                "mult": 1,
                "charges": (-4, 1, 1),
                "reps": ("fundamental", "symmetric", "fundamental"),
            }
        ],
    )
    assert _has_collective_ugly_monopole(q_he_sym_block) is True

    # Probe 3 hyperedge leaf-neighbor tracking (u_leaf in he['nodes']):
    # 1) Internal hyperedge on (2, 3) NOT touching u_leaf=0 keeps len(nb)==1.
    q_leaf_he_other = Quiver(
        ["U(1)", "U(2)", "U(2)", "U(2)"],
        [(0, 1, 1), (1, 2, 1), (1, 3, 1)],
        hyperedges=[
            {
                "nodes": (2, 3),
                "mult": 1,
                "charges": (1, 1),
                "reps": ("fundamental", "antifundamental"),
            }
        ],
    )
    assert _has_collective_ugly_monopole(q_leaf_he_other) is True

    # 2) Internal hyperedge on (0, 1) (same neighbor 1) keeps nb_in_comp={1}.
    q_leaf_he_same = Quiver(
        ["U(1)", "U(2)", "U(2)", "U(2)"],
        [(0, 1, 1), (1, 2, 1), (2, 3, 1), (3, 1, 1)],
        hyperedges=[
            {
                "nodes": (0, 1),
                "mult": 1,
                "charges": (0, 0),
                "reps": ("adjoint", "adjoint"),
            }
        ],
    )
    assert _has_collective_ugly_monopole(q_leaf_he_same) is True

    # 3) Internal hyperedge on (0, 2) gives u_leaf two neighbors {1, 2}.
    q_leaf_he_two_nb = Quiver(
        ["U(1)", "U(2)", "U(2)", "U(2)"],
        [(0, 1, 1), (1, 2, 1), (2, 3, 1), (3, 1, 1)],
        hyperedges=[
            {
                "nodes": (0, 2),
                "mult": 1,
                "charges": (0, 0),
                "reps": ("adjoint", "adjoint"),
            }
        ],
    )
    assert _has_collective_ugly_monopole(q_leaf_he_two_nb) is False


def test_uncharged_abelian_gauge_kernel_edges_and_constraints() -> None:
    """Verify rank-1 abelian gauge kernel detection on edges and constraints."""
    # Non-abelian rank-2 SO(4) and rank-1 USp(2) must not enter abelian_list.
    q_so4_adj = Quiver(["SO(4)"], [(0, 0, (2, 1, "adjoint", False))])
    assert _has_uncharged_abelian_gauge_kernel(q_so4_adj) is False
    assert classify_quiver(q_so4_adj) == "Good"

    q_usp2_adj = Quiver(["USp(2)"], [(0, 0, (2, 1, "adjoint", False))])
    assert _has_uncharged_abelian_gauge_kernel(q_usp2_adj) is False
    assert classify_quiver(q_usp2_adj) == "Good"

    # Uncharged SO(2) has no decoupled overall U(1) -> Bad.
    q_so2_free = Quiver(["SO(2)"])
    assert _has_uncharged_abelian_gauge_kernel(q_so2_free) is True
    assert classify_quiver(q_so2_free) == "Bad"

    # N=0 flavor neighbors or zero-multiplicity edges do not pin SO(2).
    assert (
        _has_uncharged_abelian_gauge_kernel(
            Quiver(["SO(2)", "[0]"], [(0, 1, 1)])
        )
        is True
    )
    assert (
        _has_uncharged_abelian_gauge_kernel(
            Quiver(["[0]", "SO(2)"], [(0, 1, 1)])
        )
        is True
    )
    q_so2_w0 = Quiver(["SO(2)", "[2]"], [(0, 1, 1)])
    q_so2_w0.graph.edges[0, 1]["weight"] = 0
    assert _has_uncharged_abelian_gauge_kernel(q_so2_w0) is True

    # Bifundamental with SO(2) pins BOTH rank-1 abelian nodes (SO(2)-U(1),
    # U(1)-SO(2), SO(2)-SO(2)), whereas U(1)-U(1) leaves 1 overall U(1) nullvec.
    assert (
        _has_uncharged_abelian_gauge_kernel(
            Quiver(["SO(2)", "U(1)"], [(0, 1, 1)])
        )
        is False
    )
    assert (
        _has_uncharged_abelian_gauge_kernel(
            Quiver(["U(1)", "SO(2)"], [(0, 1, 1)])
        )
        is False
    )
    assert (
        _has_uncharged_abelian_gauge_kernel(
            Quiver(["SO(2)", "SO(2)"], [(0, 1, 1)])
        )
        is False
    )

    q_u1_pair = Quiver("(1) - (1)")
    assert (
        _has_uncharged_abelian_gauge_kernel(q_u1_pair, allow_decoupled_u1=True)
        is False
    )
    assert (
        _has_uncharged_abelian_gauge_kernel(
            q_u1_pair, allow_decoupled_u1=False
        )
        is True
    )
    assert (
        _has_uncharged_abelian_gauge_kernel(
            q_u1_pair, extra_fixed_nodes={0}
        )
        is False
    )
    assert (
        _has_uncharged_abelian_gauge_kernel(
            q_u1_pair, extra_constraints=[{0: 1, 1: 1}]
        )
        is False
    )
    assert (
        _has_uncharged_abelian_gauge_kernel(
            q_u1_pair, extra_constraints=[{0: 1, 1: -1}]
        )
        is True
    )

    # Non-abelian node in extra_fixed_nodes or with 0 coeff in
    # extra_constraints must be safely ignored.
    q_u1_u2 = Quiver(["U(1)", "U(2)"], [(0, 1, 1)])
    assert (
        _has_uncharged_abelian_gauge_kernel(q_u1_u2, extra_fixed_nodes={1})
        is False
    )
    q_u1_u1_u2 = Quiver(["U(1)", "U(1)", "U(2)"], [(0, 1, 1)])
    assert (
        _has_uncharged_abelian_gauge_kernel(
            q_u1_u1_u2, extra_constraints=[{0: 1, 1: 1, 2: 0}]
        )
        is False
    )


def test_uncharged_abelian_gauge_kernel_hyperedges_and_self_loops() -> None:
    """Verify self-loop and hyperedge charge rows in abelian kernel check."""
    # Self-loops on SO(2) and U(1).
    q_so2_sym = Quiver(["SO(2)"], [(0, 0, (1, 1, "symmetric", False))])
    assert _has_uncharged_abelian_gauge_kernel(q_so2_sym) is False

    q_so2_sym_m0 = Quiver(["SO(2)"], [(0, 0, (1, 1, "symmetric", False))])
    q_so2_sym_m0.graph.edges[0, 0]["weight"] = (0, 1, "symmetric", False)
    assert _has_uncharged_abelian_gauge_kernel(q_so2_sym_m0) is True

    q_u1_adj = Quiver(["U(1)"], [(0, 0, 1)])
    assert (
        _has_uncharged_abelian_gauge_kernel(q_u1_adj, allow_decoupled_u1=True)
        is False
    )
    assert (
        _has_uncharged_abelian_gauge_kernel(q_u1_adj, allow_decoupled_u1=False)
        is True
    )

    q_u1_adj_q2 = Quiver(["U(1)"], [(0, 0, (1, 2, "adjoint", False))])
    assert (
        _has_uncharged_abelian_gauge_kernel(
            q_u1_adj_q2, allow_decoupled_u1=False
        )
        is True
    )

    q_u1_raw_q2 = Quiver(["U(1)"], [(0, 0, (1, 2, None, False))])
    assert (
        _has_uncharged_abelian_gauge_kernel(
            q_u1_raw_q2, allow_decoupled_u1=False
        )
        is False
    )

    # Inactive hyperedges (mult=0, N=0 leg, or adjoint leg) do not pin SO(2).
    q_he_m0 = Quiver(
        ["SO(2)", "[2]"],
        [],
        hyperedges=[{"nodes": (0, 1), "mult": 1, "charges": (1, 1)}],
    )
    q_he_m0.graph.graph["hyperedges"][0]["multiplicity"] = 0
    assert _has_uncharged_abelian_gauge_kernel(q_he_m0) is True

    q_he_n0 = Quiver(
        ["SO(2)", "[0]"],
        [],
        hyperedges=[{"nodes": (0, 1), "mult": 1, "charges": (1, 1)}],
    )
    assert _has_uncharged_abelian_gauge_kernel(q_he_n0) is True

    q_he_adj = Quiver(
        ["SO(2)", "[2]"],
        [],
        hyperedges=[
            {
                "nodes": (0, 1),
                "mult": 1,
                "charges": (1, 1),
                "reps": ("adjoint", "fundamental"),
            }
        ],
    )
    assert _has_uncharged_abelian_gauge_kernel(q_he_adj) is True

    # SO(2) x SO(2) hyperedge pins both SO(2) factors (rank 2).
    q_he_so2_so2 = Quiver(
        ["SO(2)", "SO(2)"],
        [],
        hyperedges=[{"nodes": (0, 1), "mult": 2, "charges": (1, 1)}],
    )
    assert _has_uncharged_abelian_gauge_kernel(q_he_so2_so2) is False

    # Collinear edge + framed hyperedge on U(1) x U(1) leaves rank-1 kernel
    # (auto-decoupled when allow_decoupled_u1=True, flagged when False):
    # 1) (fund, afund) with charges (1, 1) aligned with edge [1, -1].
    q_collinear_afund = Quiver(
        ["U(1)", "U(1)", "[2]"],
        [(0, 1, 1)],
        hyperedges=[
            {
                "nodes": (0, 1, 2),
                "mult": 1,
                "charges": (1, 1, 1),
                "reps": ("fundamental", "antifundamental", "fundamental"),
            }
        ],
    )
    assert (
        _has_uncharged_abelian_gauge_kernel(
            q_collinear_afund, allow_decoupled_u1=True
        )
        is False
    )
    assert (
        _has_uncharged_abelian_gauge_kernel(
            q_collinear_afund, allow_decoupled_u1=False
        )
        is True
    )
    assert classify_quiver(q_collinear_afund) == "Good"

    # 2) (symmetric q=2, afund q=4) gives [4, -4], aligned with edge [4, -4].
    q_collinear_sym = Quiver(
        ["U(1)", "U(1)", "[2]"],
        [(0, 1, (1, 4, 4))],
        hyperedges=[
            {
                "nodes": (0, 1, 2),
                "mult": 1,
                "charges": (2, 4, 1),
                "reps": ("symmetric", "antifundamental", "fundamental"),
            }
        ],
    )
    assert (
        _has_uncharged_abelian_gauge_kernel(
            q_collinear_sym, allow_decoupled_u1=True
        )
        is False
    )
    assert (
        _has_uncharged_abelian_gauge_kernel(
            q_collinear_sym, allow_decoupled_u1=False
        )
        is True
    )


def test_collective_zero_monopole_scaled_components_and_framing() -> None:
    """Verify `_has_collective_zero_monopole` on scaled and framed U(N)."""
    assert _has_collective_zero_monopole(Quiver([])) is False
    assert _has_collective_zero_monopole(Quiver("(2)@")) is True
    assert _has_collective_zero_monopole(Quiver("(2)@2")) is False
    assert _has_collective_zero_monopole(Quiver.affine("A2", k=1)) is False
    assert _has_collective_zero_monopole(Quiver.affine("A2", k=2)) is True
    assert _has_collective_zero_monopole(Quiver(["SO(2)"])) is True

    # Inconsistent non-simply-laced balanced U(2) cycle is skipped.
    q_incons = Quiver(
        ["U(2)", "U(2)", "U(2)"],
        [(0, 1, 1), (1, 2, 1), (2, 0, (1, 2, 1))],
    )
    for idx in range(3):
        q_incons[idx].excess_number = 0
    assert _has_collective_zero_monopole(q_incons) is False

    # Component containing a zero-rank U(0) gauge node is skipped.
    q_with_u0 = Quiver(["U(2)", "U(0)"], [(0, 0, 1), (0, 1, 1)])
    q_with_u0[1].excess_number = 0
    assert _has_collective_zero_monopole(q_with_u0) is False

    # External framing (by >0 flavor edge or crossing hyperedge) removes the
    # collective zero monopole on balanced U(2) (e == 0, g_all == 2), whereas
    # [0] flavor, mult=0 hyperedges, internal hyperedges, and disjoint
    # hyperedges do not.
    assert _has_collective_zero_monopole(Quiver("[4] - (2)")) is False
    q_framed_he = Quiver(
        ["U(2)", "[4]"],
        [],
        hyperedges=[{"nodes": (0, 1), "mult": 1, "charges": (1, 1)}],
    )
    assert _has_collective_zero_monopole(q_framed_he) is False

    q_zero_flv = Quiver(["[0]", "U(2)"], [(0, 1, 1), (1, 1, 1)])
    assert _has_collective_zero_monopole(q_zero_flv) is True

    q_he_zero_n = Quiver(
        ["U(2)", "[0]"],
        [(0, 0, 1)],
        hyperedges=[{"nodes": (0, 1), "mult": 1, "charges": (1, 1)}],
    )
    assert _has_collective_zero_monopole(q_he_zero_n) is True

    q_he_zero_m = Quiver(
        ["U(2)", "[1]"],
        [(0, 0, 1)],
        hyperedges=[{"nodes": (0, 1), "mult": 1, "charges": (1, 1)}],
    )
    q_he_zero_m.graph.graph["hyperedges"][0]["multiplicity"] = 0
    mq.compute_excess(q_he_zero_m)
    assert _has_collective_zero_monopole(q_he_zero_m) is True

    q_he_internal = Quiver(
        ["U(2)", "U(2)"],
        [(0, 1, 1)],
        hyperedges=[
            {
                "nodes": (0, 1),
                "mult": 1,
                "charges": (1, 1),
                "reps": ("fundamental", "antifundamental"),
            }
        ],
    )
    assert _has_collective_zero_monopole(q_he_internal) is True

    q_he_external_disjoint = Quiver(
        ["U(2)", "[2]", "[2]"],
        [(0, 0, 1)],
        hyperedges=[{"nodes": (1, 2), "mult": 1, "charges": (1, 1)}],
    )
    assert _has_collective_zero_monopole(q_he_external_disjoint) is True


def test_non_alternating_os_monopole_submodular_min_cut() -> None:
    """Verify OS diagonal monopole classification and submodular `s-t` cuts."""
    # Single gauge USp(2) with [USp(2)] flavor and unitary U(3)-U(3) are Good.
    assert (
        _classify_non_alternating_os_monopole(
            Quiver(["[USp(2)]", "USp(2)"], [(0, 1, 1)])
        )
        == "Good"
    )
    assert _classify_non_alternating_os_monopole(Quiver("(3) - (3)")) == "Good"

    # Zero-multiplicity or charge-0 OS edges do not form active adjacency.
    q_usp_w0 = Quiver(["USp(2)", "USp(2)"], [(0, 1, 1)])
    q_usp_w0.graph.edges[0, 1]["weight"] = 0
    assert _classify_non_alternating_os_monopole(q_usp_w0) == "Good"
    assert (
        _classify_non_alternating_os_monopole(
            Quiver(["USp(2)", "USp(2)"], [(0, 1, (1, 1, 0))])
        )
        == "Good"
    )

    # 3-node USp(2) triangle hitting two_d_all == 1 ("Ugly") with all pairs > 1.
    q_tri_ugly = Quiver(
        ["USp(2)", "USp(2)", "USp(2)", "[SO(2)]", "[SO(2)]", "[SO(3)]"],
        [(0, 1, 1), (1, 2, 1), (2, 0, 1), (0, 3, 1), (1, 4, 1), (2, 5, 1)],
    )
    assert _classify_non_alternating_os_monopole(q_tri_ugly) == "Ugly"
    assert classify_quiver(q_tri_ugly) == "Ugly"

    # 3-node USp(2) chain where two_d_all >= 2, while edge (0, 1) hits 0 / 1.
    q_pair_bad = Quiver(
        ["USp(2)", "USp(2)", "USp(2)", "[SO(2)]", "[SO(2)]", "[SO(6)]"],
        [(0, 1, 1), (1, 2, 1), (0, 3, 1), (1, 4, 1), (2, 5, 1)],
    )
    assert _classify_non_alternating_os_monopole(q_pair_bad) == "Bad"

    q_pair_ugly = Quiver(
        ["USp(2)", "USp(2)", "USp(2)", "[SO(3)]", "[SO(2)]", "[SO(6)]"],
        [(0, 1, 1), (1, 2, 1), (0, 3, 1), (1, 4, 1), (2, 5, 1)],
    )
    assert _classify_non_alternating_os_monopole(q_pair_ugly) == "Ugly"

    # 4-node USp(2) K3 + leaf clusters where all 1-, 2-, and 4-node subsets
    # satisfy 2*Delta >= 2, and ONLY the 3-node s-t min-cut {0, 1, 2} hits 1
    # ("Ugly") or 0 ("Bad"), with both small ([SO(4)]) and large ([SO(20)]) p2.
    for f_leaf in (8, 20):
        q_cut4_ugly = Quiver(
            [
                "USp(2)",
                "USp(2)",
                "USp(2)",
                "USp(2)",
                "[SO(1)]",
                "[SO(2)]",
                "[SO(2)]",
                f"[SO({f_leaf})]",
            ],
            [
                (0, 1, 1),
                (1, 2, 1),
                (2, 0, 1),
                (0, 3, 1),
                (0, 4, 1),
                (1, 5, 1),
                (2, 6, 1),
                (3, 7, 1),
            ],
        )
        assert _classify_non_alternating_os_monopole(q_cut4_ugly) == "Ugly"
        assert classify_quiver(q_cut4_ugly) == "Ugly"

    # 5-node K4 + leaf cluster where multiple non-terminal nodes have pw < 0.
    q_k4_leaf = Quiver(
        ["USp(2)", "USp(2)", "USp(2)", "USp(2)", "USp(2)", "[SO(12)]"],
        [
            (0, 1, 1),
            (0, 2, 1),
            (0, 3, 1),
            (1, 2, 1),
            (1, 3, 1),
            (2, 3, 1),
            (0, 4, 1),
            (4, 5, 1),
        ],
    )
    assert _classify_non_alternating_os_monopole(q_k4_leaf) == "Bad"

    for f_leaf in (4, 20):
        q_cut4_bad = Quiver(
            [
                "USp(2)",
                "USp(2)",
                "USp(2)",
                "USp(2)",
                "[SO(2)]",
                "[SO(2)]",
                f"[SO({f_leaf})]",
            ],
            [
                (0, 1, 1),
                (1, 2, 1),
                (2, 0, 1),
                (0, 3, 1),
                (1, 4, 1),
                (2, 5, 1),
                (3, 6, 1),
            ],
        )
        assert _classify_non_alternating_os_monopole(q_cut4_bad) == "Bad"
        assert classify_quiver(q_cut4_bad) == "Bad"


def test_non_alternating_os_monopole_spin_and_laced_clusters() -> None:
    """Verify `SO(3)`, `Spin(3)` GNO quantization, and non-simply-laced OS."""
    # 2-node SO(3)-SO(3) clusters hitting 2*Delta == 0 ("Bad") and 1 ("Ugly").
    assert (
        _classify_non_alternating_os_monopole(
            Quiver(["SO(3)", "SO(3)"], [(0, 1, 1)])
        )
        == "Bad"
    )
    assert (
        _classify_non_alternating_os_monopole(
            Quiver(["SO(3)", "SO(3)", "[SO(1)]"], [(0, 1, 1), (0, 2, 1)])
        )
        == "Ugly"
    )

    # Spin(3)-Spin(3) is Bad at m=(2,), whereas +[SO(1)] lifts 2*Delta to 2.
    assert (
        _classify_non_alternating_os_monopole(
            Quiver(["Spin(3)", "Spin(3)"], [(0, 1, 1)])
        )
        == "Bad"
    )
    assert (
        _classify_non_alternating_os_monopole(
            Quiver(["Spin(3)", "Spin(3)", "[SO(1)]"], [(0, 1, 1), (0, 2, 1)])
        )
        == "Good"
    )

    # SO(3)-Spin(6) probes no_spin3 ((1,), (1, 1, 0)) while (2,) > 1.
    assert (
        _classify_non_alternating_os_monopole(
            Quiver(["SO(3)", "Spin(6)", "[SO(4)]"], [(0, 1, 1), (0, 2, 1)])
        )
        == "Bad"
    )
    assert (
        _classify_non_alternating_os_monopole(
            Quiver(["SO(3)", "Spin(6)", "[SO(7)]"], [(0, 1, 1), (0, 2, 1)])
        )
        == "Ugly"
    )

    # Non-simply-laced SO(4) <= SO(4) (without Spin) uses scale_s = 1 -> Ugly.
    assert (
        _classify_non_alternating_os_monopole(
            Quiver(
                ["SO(4)", "SO(4)", "[SO(1)]"],
                [(0, 1, (1, 1, 2)), (1, 2, 1)],
            )
        )
        == "Ugly"
    )

    # Mixed 4-node SO(6)-SO(6)-Spin(4)-SO(4) chain isolating non_spin=[0, 1].
    q_mixed_spin = Quiver(
        [
            "SO(6)",
            "SO(6)",
            "Spin(4)",
            "SO(4)",
            "[SO(3)]",
            "[USp(12)]",
            "[USp(8)]",
        ],
        [(0, 1, 1), (1, 2, 1), (2, 3, 1), (0, 4, 1), (2, 5, 1), (3, 6, 1)],
    )
    assert _classify_non_alternating_os_monopole(q_mixed_spin) == "Ugly"

    # Non-simply-laced USp(2) <= USp(2) where (1, 1) is Good while (2, 1) hits
    # Bad (f1=6) or Ugly (f1=9).
    q_nsl_bad = Quiver(
        ["USp(2)", "USp(2)", "[SO(6)]"],
        [(0, 1, (1, 1, 2)), (1, 2, 1)],
    )
    assert _classify_non_alternating_os_monopole(q_nsl_bad) == "Bad"

    q_nsl_ugly = Quiver(
        ["USp(2)", "USp(2)", "[SO(9)]"],
        [(0, 1, (1, 1, 2)), (1, 2, 1)],
    )
    assert _classify_non_alternating_os_monopole(q_nsl_ugly) == "Ugly"


def test_classify_quiver_spin2_and_positive_unitary_excess() -> None:
    """Verify `classify_quiver` on `Spin(2)` thresholds and `e == +1` `U(N)`."""
    # U(1)-[3] has excess +1 (must be Good, not Ugly) vs U(1)-[1] excess -1.
    assert classify_quiver(Quiver("(1) - [3]")) == "Good"
    assert classify_quiver(Quiver("(1) - [1]")) == "Ugly"

    # Spin(2) thresholds: exc == -1 is Bad, exc == -0.5 is Good.
    q_spin2_det = Quiver(
        ["Spin(2)"],
        [(0, 0, (1, 1, "determinant", False))],
    )
    assert classify_quiver(q_spin2_det) == "Bad"

    q_spin2_half = Quiver(["Spin(2)", "[SO(1)]"], [(0, 1, 1)])
    assert classify_quiver(q_spin2_half) == "Good"


def test_abelian_matter_kernel_tri233_and_appendix_f_variants() -> None:
    """Verify `_compute_abelian_matter_kernel` on `Tri233` and Appendix F."""
    # Standard unframed unitary chain and disconnected U(1)^2
    assert _compute_abelian_matter_kernel(Quiver("(1)-(2)-(3)")) == (
        [{0: 1, 1: 1, 2: 1}],
        [0],
    )
    assert _compute_abelian_matter_kernel(Quiver([1, 1])) == (
        [{0: 1}, {1: 1}],
        [0, 1],
    )

    # Non-simply-laced 1:2 edge upgrades pivot to unimodular |L[1]| == 1
    q_nsl = Quiver([1, 2], [(0, 1, (1, 1, 2))])
    assert _compute_abelian_matter_kernel(q_nsl) == ([{0: 2, 1: 1}], [1])

    # Tri233 (arXiv:2612.00127 Eq. 4.5): K = U(1), dim_cb = 7, dim_hb = 0
    tri233 = Quiver([2, 3, 3, "[1]"], [(1, 3, 1)]).add_hyperedge(
        [0, 1, 2], charges=[1, 1, 1], matter="full"
    )
    basis_233, piv_233 = _compute_abelian_matter_kernel(tri233)
    assert basis_233 == [{0: 1, 2: -1}]
    assert piv_233 == [0]
    assert _count_decoupled_u1(tri233) == (1, [[0, 2]])
    assert dim_cb(tri233) == 7
    assert dim_hb(tri233) == 0

    # Helper to construct Tri223-tail with arbitrary fundamental [1] framings
    def _tri223_variant(framed_nodes: list[int]) -> Quiver:
        nodes: list[int | str] = [1, 2, 3, 2, 2]
        edges: list[tuple[int, int, int]] = [(0, 1, 1), (1, 2, 1)]
        for g_u in framed_nodes:
            f_idx = len(nodes)
            nodes.append("[1]")
            edges.append((g_u, f_idx, 1))
        return Quiver(nodes, edges).add_hyperedge(
            [2, 3, 4], charges=[1, 1, 1], matter="full"
        )

    # Row 1: unframed Tri223-tail -> K = U(1)^2, dim_cb = 8, dim_hb = 0
    q_r1 = _tri223_variant([])
    b_r1, p_r1 = _compute_abelian_matter_kernel(q_r1)
    assert len(b_r1) == 2
    assert p_r1[0] == 0
    assert p_r1[1] in (3, 4)
    for j_idx, p_j in enumerate(p_r1):
        assert abs(b_r1[j_idx][p_j]) == 1
        for i_idx, p_i in enumerate(p_r1):
            if i_idx != j_idx:
                assert b_r1[j_idx].get(p_i, 0) == 0

    # All 7 Appendix F variants: (framed_nodes, dim_K, exp_cb, exp_hb)
    appendix_f_cases = [
        ([], 2, 8, 0),
        ([3], 1, 9, 1),
        ([3, 4], 0, 10, 2),
        ([1], 1, 9, 1),
        ([0, 1], 1, 9, 2),
        ([2], 1, 9, 2),
        ([1, 3], 0, 10, 2),
    ]
    for framed, exp_k, exp_cb, exp_hb in appendix_f_cases:
        q_v = _tri223_variant(framed)
        b_v, p_v = _compute_abelian_matter_kernel(q_v)
        assert len(b_v) == exp_k
        assert len(p_v) == exp_k
        assert dim_cb(q_v) == exp_cb
        assert dim_hb(q_v) == exp_hb

    # [1] on tail U(1) node 0 gives K = U(1), dim_cb = 9, dim_hb = 0
    q_tail_u1 = _tri223_variant([0])
    assert dim_cb(q_tail_u1) == 9
    assert dim_hb(q_tail_u1) == 0

    # Multi-U(1) trifundamental crossing U(1) and U(2) without false warning
    q_u1_u1_u2 = Quiver([1, 1, 2, "[2]"], [(2, 3, 1)]).add_hyperedge(
        [0, 1, 2], charges=[1, 1, 1], matter="full"
    )
    assert _has_uncharged_abelian_gauge_kernel(q_u1_u1_u2) is False
    assert dim_cb(q_u1_u1_u2) == 3
    assert dim_hb(q_u1_u1_u2) == 1


def test_hyperedge_charge_sign_negation_isomorphism_and_symmetries() -> None:
    """Verify `P4` hyperedge overall charge-sign invariance and symmetries."""
    q_a = Quiver(
        [2, 2, 2, "[1]", "[1]"], [(0, 3, 1), (1, 4, 1)]
    ).add_hyperedge([0, 1, 2], charges=[1, 1, -1], matter="full")
    q_b = Quiver(
        [2, 2, 2, "[1]", "[1]"], [(0, 3, 1), (1, 4, 1)]
    ).add_hyperedge([0, 1, 2], charges=[-1, -1, 1], matter="full")
    q_afund = Quiver(
        [2, 2, 2, "[1]", "[1]"], [(0, 3, 1), (1, 4, 1)]
    ).add_hyperedge(
        [0, 1, 2],
        charges=[1, 1, 1],
        reps=["fundamental", "fundamental", "antifundamental"],
        matter="full",
    )
    q_relabeled = Quiver(
        [2, 2, 2, "[1]", "[1]"], [(1, 3, 1), (2, 4, 1)]
    ).add_hyperedge([0, 1, 2], charges=[1, -1, -1], matter="full")

    assert q_a.is_isomorphic(q_b) is True
    assert q_a.get_wl_hash() == q_b.get_wl_hash()
    assert q_a.is_isomorphic(q_afund) is True
    assert q_a.get_wl_hash() == q_afund.get_wl_hash()
    assert q_a.is_isomorphic(q_relabeled) is True
    assert q_a.get_wl_hash() == q_relabeled.get_wl_hash()

    # Relative sign flip on one leg vs all three legs remains distinct
    q_all_pos = Quiver(
        [2, 2, 2, "[1]", "[1]"], [(0, 3, 1), (1, 4, 1)]
    ).add_hyperedge([0, 1, 2], charges=[1, 1, 1], matter="full")
    assert q_a.is_isomorphic(q_all_pos) is False
    assert q_a.get_wl_hash() != q_all_pos.get_wl_hash()

    # Repeated-vertex hyperedge overall sign negation
    q_rep_pos = Quiver(
        [1, 1],
        [],
        hyperedges=[{"nodes": (0, 0, 1), "charges": (1, 2, -3), "mult": 1}],
    )
    q_rep_neg = Quiver(
        [1, 1],
        [],
        hyperedges=[{"nodes": (0, 0, 1), "charges": (-1, -2, 3), "mult": 1}],
    )
    assert q_rep_pos.is_isomorphic(q_rep_neg) is True
    assert q_rep_pos.get_wl_hash() == q_rep_neg.get_wl_hash()

    # Half-hyperedge sign invariance and automorphism group orders
    ooc_pos = Quiver(["USp(2)", "SO(3)", "SO(4)"], []).add_hyperedge(
        [0, 1, 2], charges=[1, 1, 1], matter="half"
    )
    ooc_neg = Quiver(["USp(2)", "SO(3)", "SO(4)"], []).add_hyperedge(
        [0, 1, 2], charges=[-1, -1, -1], matter="half"
    )
    assert ooc_pos.is_isomorphic(ooc_neg) is True
    assert ooc_pos.get_wl_hash() == ooc_neg.get_wl_hash()

    sym_tri222 = q_all_pos.get_symmetries()
    assert sym_tri222.order == 2
    assert sym_tri222.name == "Z2"
    assert len(set(sym_tri222.cycle_strings())) == 2

    quad = Quiver(["USp(2)", "USp(2)", "USp(2)", "SO(3)"], []).add_hyperedge(
        [0, 1, 2, 3], matter="half"
    )
    sym_quad = quad.get_symmetries()
    assert sym_quad.order == 6
    assert sym_quad.name == "S3"
    assert len(set(sym_quad.cycle_strings())) == 6


def test_collective_bad_monopoles_and_good_trifundamental_survivors() -> None:
    """Verify `P6` collective bad-quiver detection vs good survivors."""
    # 5 locally-good but globally-bad counterexamples from arXiv:2612.00127
    q_su2_fork = Quiver(
        [1, 2, 3, "SU(2)", "SU(2)"],
        [(0, 1, 1), (1, 2, 1), (2, 3, 1), (2, 4, 1)],
    )
    q_fig2_chain = Quiver(["SO(4)", 3, "USp(2)"], [(0, 1, 1), (1, 2, 1)])
    q_fig3_star = Quiver(
        ["USp(4)", "SO(3)", "SO(3)", 2],
        [(0, 1, 1), (0, 2, 1), (0, 3, 1)],
    )
    q_fig4b_tri244 = Quiver([2, 4, 4], []).add_hyperedge(
        [0, 1, 2], charges=[1, 1, 1], matter="full"
    )
    q_fig6a_half = Quiver(
        ["USp(2)", "USp(4)", "USp(4)", "SO(2)", "SO(2)"],
        [(1, 3, 1), (2, 4, 1)],
    ).add_hyperedge([0, 1, 2], matter="half")

    # Additional Appendix C bad exclusions: unequal-rank (C1,C2,C3) + arm,
    # bare C1^3 x SO(2), double-@sym path, and U(4)@2asym-[2]
    q_c123_so6 = Quiver(
        [
            "USp(2)",
            "USp(4)",
            "USp(6)",
            "SO(6)",
            "USp(4)",
            "SO(4)",
            "USp(2)",
            "SO(2)",
        ],
        [(2, 3, 1), (3, 4, 1), (4, 5, 1), (5, 6, 1), (6, 7, 1)],
    ).add_hyperedge([0, 1, 2], matter="half")
    q_c123_u3 = Quiver(
        ["USp(2)", "USp(4)", "USp(6)", 3],
        [(2, 3, 1)],
    ).add_hyperedge([0, 1, 2], matter="half")
    q_c1_3_so2 = Quiver(
        ["USp(2)", "USp(2)", "USp(2)", "SO(2)"], []
    ).add_hyperedge([0, 1, 2, 3], matter="half")
    q_sym_asym_path = Quiver("(3)@sym-(2)@asym")
    q_sym_usp_path = Quiver("(3)@sym-USp(2)")
    q_u4_2asym = Quiver("(4)@2asym-[2]")

    for q_bad in (
        q_su2_fork,
        q_fig2_chain,
        q_fig3_star,
        q_fig4b_tri244,
        q_fig6a_half,
        q_c123_so6,
        q_c123_u3,
        q_c1_3_so2,
        q_sym_asym_path,
        q_sym_usp_path,
        q_u4_2asym,
    ):
        assert all(e >= 0 for e in compute_excess(q_bad).values())
        assert _has_collective_bad_monopole(q_bad) is True
        assert classify_quiver(q_bad) == "Bad"

    # Overbalanced (2)@sym-(2)@sym has 2*Delta > 0 and remains Good
    assert classify_quiver(Quiver("(2)@sym-(2)@sym")) == "Good"

    # Genuinely Good survivors across all families in arXiv:2612.00127
    good_survivors = [
        Quiver("(1)-(2)@sym"),
        Quiver("(1)-(2)-(3)@sym"),
        Quiver("(1)-(2)-(3)-(4)@sym"),
        Quiver("(1)-(2)-(3)-(4)-(5)@sym"),
        Quiver("(1)-(2)-(3)-(4)-(5)-(6)@sym"),
        Quiver("(1)-(2)-(3)@asym-(2)-(1)"),
        Quiver.star(2, [[1], [1], [1]]).add_matter(0, "antisymmetric"),
        Quiver("(1)-(2)-SO(3)"),
        Quiver("(1)-(2)-(3)-SO(4)"),
        Quiver("(1)-(2)-(3)-(4)-SO(5)"),
        Quiver("(2)-SO(4)-USp(2)-SO(2)"),
        Quiver("(3)-SO(6)-USp(4)-SO(4)-USp(2)-SO(2)"),
        Quiver("(2)-(4)-SO(6)-USp(2)"),
        Quiver.star(
            "USp(4)",
            [["SO(3)"], ["SO(3)"], ["SO(4)", "USp(2)", "SO(2)"]],
        ),
        Quiver.star(
            "USp(6)",
            [
                ["SO(4)"],
                ["SO(4)"],
                ["SO(6)", "USp(4)", "SO(4)", "USp(2)", "SO(2)"],
            ],
        ),
        Quiver(
            [
                "USp(2)",
                "SO(6)",
                "USp(8)",
                "SO(5)",
                "SO(7)",
                "USp(4)",
                "SO(3)",
            ],
            [
                (0, 1, 1),
                (1, 2, 1),
                (2, 3, 1),
                (2, 4, 1),
                (4, 5, 1),
                (5, 6, 1),
            ],
        ),
        Quiver(
            [
                "USp(4)",
                "SO(10)",
                "USp(14)",
                "SO(8)",
                "SO(12)",
                "USp(8)",
                "SO(6)",
                "USp(2)",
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
        ),
        Quiver([2, 2, 2, "[1]", "[1]"], [(0, 3, 1), (1, 4, 1)]).add_hyperedge(
            [0, 1, 2], charges=[1, 1, 1], matter="full"
        ),
        Quiver([2, 3, 3, "[1]"], [(1, 3, 1)]).add_hyperedge(
            [0, 1, 2], charges=[1, 1, 1], matter="full"
        ),
        Quiver([1, 2, 3, 2, 2], [(0, 1, 1), (1, 2, 1)]).add_hyperedge(
            [2, 3, 4], charges=[1, 1, 1], matter="full"
        ),
        Quiver(["USp(2)", "SO(3)", "SO(4)"], []).add_hyperedge(
            [0, 1, 2], matter="half"
        ),
        Quiver(["USp(2)", "USp(2)", "USp(2)", "SO(3)"], []).add_hyperedge(
            [0, 1, 2, 3], matter="half"
        ),
        Quiver(
            ["USp(2)", "USp(4)", "USp(4)", "SO(2)", "SO(4)", "USp(2)", "SO(2)"],
            [(1, 3, 1), (2, 4, 1), (4, 5, 1), (5, 6, 1)],
        ).add_hyperedge([0, 1, 2], matter="half"),
        Quiver(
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
        .add_hyperedge([0, 4, 5], matter="half"),
        Quiver(
            [
                "USp(2)",
                "USp(4)",
                "USp(4)",
                "USp(2)",
                "USp(2)",
                "USp(2)",
                "USp(2)",
                "SO(2)",
                "SO(2)",
                "SO(2)",
            ],
            [(3, 7, 1), (5, 8, 1), (6, 9, 1)],
        )
        .add_hyperedge([0, 1, 2], matter="half")
        .add_hyperedge([1, 3, 4], matter="half")
        .add_hyperedge([2, 5, 6], matter="half"),
        Quiver(
            [
                "USp(4)",
                "USp(2)",
                "USp(2)",
                "SO(2)",
                "SO(6)",
                "USp(6)",
                "USp(2)",
                "USp(2)",
                "SO(2)",
                "SO(4)",
            ],
            [(2, 3, 1), (0, 4, 1), (4, 5, 1), (5, 9, 1), (7, 8, 1)],
        )
        .add_hyperedge([0, 1, 2], matter="half")
        .add_hyperedge([5, 6, 7], matter="half"),
    ]
    for q_good in good_survivors:
        assert classify_quiver(q_good) == "Good"

    # Mixed U(1)+SO(2) hyperedge pins both abelian fluxes;
    # Ugly + collective Bad -> Bad
    q_uso = Quiver(["U(1)", "SO(2)", "[USp(4)]"], [(1, 2)]).add_hyperedge(
        [0, 1, 2]
    )
    assert classify_quiver(q_uso) == "Good"
    assert q_uso.dim_hb == 10
    q_ugly_bad = Quiver(
        ["U(1)", "[U(1)]", "SU(2)", "SU(2)", "[USp(4)]"], [(0, 1)]
    ).add_hyperedge([2, 3, 4], matter="half")
    assert classify_quiver(q_ugly_bad) == "Bad"

    # Self-conjugate SU(2) hyperedge leg & split conjugate multiplicity
    # canonicalization
    q_su2_a = Quiver(["SU(2)", "U(2)", "U(2)"], []).add_hyperedge(
        [0, 1, 2], charges=[1, 1, 1]
    )
    q_su2_b = Quiver(["SU(2)", "U(2)", "U(2)"], []).add_hyperedge(
        [0, 1, 2], charges=[-1, 1, 1]
    )
    assert q_su2_a.is_isomorphic(q_su2_b)
    assert q_su2_a.get_wl_hash() == q_su2_b.get_wl_hash()
    q_m2 = Quiver([2, 2, 2], []).add_hyperedge(
        [0, 1, 2], multiplicity=2, charges=[1, 1, 1]
    )
    q_split = (
        Quiver([2, 2, 2], [])
        .add_hyperedge([0, 1, 2], charges=[1, 1, 1])
        .add_hyperedge([0, 1, 2], charges=[-1, -1, -1])
    )
    assert q_m2.is_isomorphic(q_split)
    assert q_m2.get_wl_hash() == q_split.get_wl_hash()
