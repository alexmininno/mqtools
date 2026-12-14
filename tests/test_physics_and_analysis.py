"""Unit tests for physical invariants, anomalies, and topological analysis."""

from __future__ import annotations

import json
import warnings
from collections.abc import Callable
from pathlib import Path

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
    _diagnose_higgs_branch,
    _find_parity_anomalous_nodes,
    _node_rep_dim_and_index,
    _unpack_self_loop_weight,
    _warn_parity_anomaly,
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
