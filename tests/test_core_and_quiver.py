"""Unit tests for `QuiverNode`, `CoreQuiver`, `Quiver`, and core utilities."""

from __future__ import annotations

import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import mqtools as mq
from mqtools import EdgeList, Quiver, QuiverNode
from mqtools.deformation.subquiver import SubQuiver


def test_quiver_node_algebras_and_n_property() -> None:
    """Verify `QuiverNode` initialization, `rank` vs `N`, and parsing."""
    u3 = QuiverNode(rank=3)
    assert u3.algebra == "U"
    assert u3.rank == 3
    assert u3.N == 3
    assert u3.is_gauge is True
    assert u3.label == "U(3)"
    assert u3.latex == r"\mathrm{U}(3)"

    su3 = QuiverNode(N=3, algebra="SU")
    assert su3.rank == 2
    assert su3.N == 3
    assert su3.label == "SU(3)"
    su3.N = 4
    assert su3.rank == 3
    assert su3.N == 4

    so5 = QuiverNode(N=5, algebra="SO", is_flavor=True)
    assert so5.rank == 2
    assert so5.epsilon == 1
    assert so5.N == 5
    assert so5.is_gauge is False
    assert so5.label == "[SO(5)]"
    assert so5.latex == r"[\mathrm{SO}(5)]"

    usp4 = QuiverNode(N=4, algebra="USp")
    assert usp4.rank == 2
    assert usp4.epsilon == 0
    assert usp4.N == 4
    assert str(usp4) == "USp(4)"
    assert "QuiverNode(USp(4), gauge, rank=2, N=4" in repr(usp4)

    o4 = QuiverNode(rank=2, algebra="O")
    assert o4.algebra == "SO"
    assert o4.global_form == "O"
    assert o4.N == 4
    assert o4.label == "O(4)"

    with pytest.raises(ValueError, match="Unsupported algebra"):
        QuiverNode(rank=2, algebra="GL")
    with pytest.raises(ValueError, match="Unsupported algebra"):
        QuiverNode(rank=2, algebra="Sp")
    with pytest.raises(ValueError, match="even dimension"):
        QuiverNode(N=3, algebra="USp")
    with pytest.raises(ValueError, match="Inconsistent"):
        QuiverNode(rank=2, N=4, algebra="SU")

    assert QuiverNode.from_str("2").label == "U(2)"
    assert QuiverNode.from_str("[4]").label == "[U(4)]"
    su3_str = QuiverNode.from_str("SU(3)")
    assert su3_str.algebra == "SU" and su3_str.rank == 2 and su3_str.N == 3
    so5_flav = QuiverNode.from_str("[SO(5)]")
    assert (
        so5_flav.algebra == "SO"
        and so5_flav.N == 5
        and so5_flav.is_flavor is True
    )


def test_exceptional_adjoint_parsing_and_roundtrip(tmp_path: Path) -> None:
    """Verify `E6_Ad` and `E7_Ad` node specs parse and round-trip losslessly.

    Args:
        tmp_path (Path): Temporary directory fixture for persistence checks.
    """
    n_e6 = QuiverNode.from_str("E6_Ad")
    assert n_e6.algebra == "E6"
    assert n_e6.global_form == "Ad"
    assert n_e6.is_flavor is False
    assert n_e6.label == "E6_Ad"

    n_e7_fl = QuiverNode("[E7_Ad]")
    assert n_e7_fl.algebra == "E7"
    assert n_e7_fl.global_form == "Ad"
    assert n_e7_fl.is_flavor is True
    assert n_e7_fl.label == "[E7_Ad]"

    n_lower = QuiverNode.from_str("e6_ad")
    assert n_lower.algebra == "E6"
    assert n_lower.global_form == "Ad"

    for invalid_centerless in ("G2_Ad", "F4_Ad", "E8_Ad", "[E8_Ad]"):
        with pytest.raises(
            ValueError, match="global_form='Ad' is not supported"
        ):
            QuiverNode.from_str(invalid_centerless)

    q_orig = Quiver([QuiverNode("E6", global_form="Ad")])
    assert str(q_orig).splitlines()[0] == "(E6_Ad)"
    q_rt = Quiver(str(q_orig))
    assert q_rt[0].algebra == "E6"
    assert q_rt[0].global_form == "Ad"

    q_framed = Quiver.from_string("(E6_Ad)-[USp(8)]")
    assert q_framed[0].global_form == "Ad"
    assert q_framed[1].algebra == "USp"

    d_compact = q_framed.to_dict(compact=True)
    q_from_compact = Quiver.from_dict(d_compact)
    assert q_from_compact[0].algebra == "E6"
    assert q_from_compact[0].global_form == "Ad"

    for ext in ("mqdb", "json"):
        p_out = tmp_path / f"e6_ad_roundtrip.{ext}"
        mq.save(q_framed, p_out)
        q_loaded = mq.load(p_out)
        assert q_loaded[0].algebra == "E6"
        assert q_loaded[0].global_form == "Ad"


def test_quiver_node_string_kwarg_conflicts_and_discrete_theta() -> None:
    """Verify string-spec kwarg conflicts and orthogonal discrete theta."""
    with pytest.raises(ValueError, match="conflicts with string"):
        QuiverNode("3", algebra="SU")
    with pytest.raises(ValueError, match="conflicts with string"):
        QuiverNode("U(2)", N=5)
    with pytest.raises(ValueError, match="conflicts with string"):
        QuiverNode("SO(5)", epsilon=0)
    with pytest.raises(ValueError, match="conflicts with string"):
        QuiverNode("O+(4)", global_form="O-")

    assert QuiverNode("3", algebra="U") == QuiverNode(3)
    assert QuiverNode("U(2)", N=2) == QuiverNode(2)
    assert QuiverNode("SO(5)", epsilon=1) == QuiverNode("SO(5)")

    for non_ortho in ("U(2)", "SU(3)", "USp(4)", "G2", "E6"):
        with pytest.raises(ValueError, match="discrete_theta"):
            QuiverNode(non_ortho, discrete_theta="-")

    with pytest.raises(ValueError, match="Conflicting"):
        QuiverNode("O+(4)", discrete_theta="-")
    with pytest.raises(ValueError, match="Conflicting"):
        QuiverNode("Pin+(4)", discrete_theta="-")
    with pytest.raises(ValueError, match="Conflicting"):
        QuiverNode("O-(4)", discrete_theta="+")
    with pytest.raises(ValueError, match="Conflicting"):
        QuiverNode("Pin-(4)", discrete_theta="+")

    n_o_plus = QuiverNode("O(2)", discrete_theta="+")
    assert n_o_plus.global_form == "O+"
    assert n_o_plus.discrete_theta == "+"
    assert n_o_plus == QuiverNode("O+(2)")
    assert QuiverNode("Pin(4)", discrete_theta="-") == QuiverNode("Pin-(4)")


def test_quiver_node_instance_isolation_and_unhashable() -> None:
    """Verify `QuiverNode` instances are cloned per quiver and unhashable."""
    shared = QuiverNode(2)
    q1 = Quiver([shared])
    q2 = Quiver([shared, "[4]"], [(0, 1, 1)])
    assert q1[0] is not q2[0]
    assert q1[0].excess_number == -4
    assert q2[0].excess_number == 0

    q_lin = Quiver.linear([shared, shared])
    q_lin[0].N = 5
    assert q_lin[1].N == 2
    assert shared.N == 2

    with pytest.raises(TypeError, match="unhashable"):
        hash(shared)


def test_type_and_endpoint_validation() -> None:
    """Verify integer `rank`/`N`/`epsilon`, node-list, and endpoint guards."""
    bad_int_vals: tuple[Any, ...] = (2.5, True, False, 1 + 0j)
    for bad_val in bad_int_vals:
        with pytest.raises(TypeError, match="rank must be an integer"):
            QuiverNode(rank=bad_val)
        with pytest.raises(TypeError, match="N must be an integer"):
            QuiverNode(N=bad_val)
        with pytest.raises(TypeError, match="epsilon must be an integer"):
            QuiverNode(rank=2, algebra="SO", epsilon=bad_val)

    with pytest.raises(TypeError, match="Unsupported node specification"):
        Quiver([True, False])
    with pytest.raises(TypeError, match="Unsupported node specification"):
        Quiver.linear([True, 2])
    with pytest.raises(TypeError, match="Unsupported flavor spec"):
        Quiver.linear([1], flavors={0: True})
    bad_str_nodes: Any = "12"
    bad_bytes_nodes: Any = b"12"
    with pytest.raises(TypeError, match="must be a sequence of node specs"):
        Quiver.linear(bad_str_nodes)
    with pytest.raises(
        TypeError, match="must be a sequence of node specifications"
    ):
        mq.CoreQuiver(bad_str_nodes)
    with pytest.raises(
        TypeError, match="must be a sequence of node specifications"
    ):
        mq.CoreQuiver(bad_bytes_nodes)

    with pytest.raises(ValueError, match="edges_list"):
        Quiver("12", [(0, 1)])

    for bad_edge in ((0,), (0, 1, 1, 1), "01", 42):
        with pytest.raises(ValueError, match="2- or 3-element sequence"):
            Quiver([1, 2], [bad_edge])
    for bad_ep in ((True, 1), (0, False), (0, 1.5)):
        with pytest.raises(
            TypeError, match="Edge endpoints must be integer node indices"
        ):
            Quiver([1, 2], [bad_ep])

    with pytest.raises(KeyError, match="unknown node index 5"):
        Quiver([1, 2], [(0, 5, 1)])

    q = Quiver("(1)-[2]")
    with pytest.raises(KeyError, match="Node index 99 not found"):
        q.get_node_excess(99)


def test_core_quiver_indexing_formatters_and_multiplicity_guards() -> None:
    """Verify `CoreQuiver` indexing, `EdgeList`, formatters, and mult guards."""
    q = Quiver([1, "U(2)", "[3]"], [(0, 1), (1, 2, 2)])
    assert len(q) == 3
    assert 1 in q
    assert q[1].N == 2
    assert list(q.ranks.values()) == [1, 2, 3]
    assert list(q.N_dict.values()) == [1, 2, 3]
    assert list(q.gauge_nodes.keys()) == [0, 1]
    assert list(q.flavor_nodes.keys()) == [2]
    assert isinstance(q.edges, EdgeList)
    assert list(q.edges) == [(0, 1, 1), (1, 2, 2)]
    assert q.edges(data=False) == [(0, 1), (1, 2)]
    assert q.edges(data=True) == [
        (0, 1, {"weight": 1}),
        (1, 2, {"weight": 2}),
    ]
    adj = q.adjacency_matrix()
    assert adj.shape == (3, 3)
    assert np.isclose(adj[1, 2], 2.0)

    q_copy = q.copy()
    assert q_copy is not q
    assert q_copy.ranks == q.ranks

    cq = mq.CoreQuiver([1, "[2]"], [(0, 1, 1)], free_hypers=2)
    assert (
        repr(cq)
        == "CoreQuiver(nodes=[0:U(1), 1:[U(2)]], edges=[0-1], free_hypers=2)"
    )
    assert str(cq) == "(1) - [U(2)] + 2 free hypers"
    assert "CoreQuiver" in cq._repr_html_()

    with pytest.raises(ValueError, match="non-negative"):
        Quiver([1, 2], [(0, 1, -1)])
    with pytest.raises(ValueError, match="non-negative"):
        Quiver([1, 2], [(0, 1, (-2, 1, 1))])
    with pytest.raises(ValueError, match="non-negative"):
        Quiver([2], [(0, 0, -1)])
    with pytest.raises(ValueError, match="non-negative"):
        Quiver([1, 1, "[2]"], hyperedges=[([0, 1, 2], -1)])
    q_chk = Quiver([1, "[2]"], [(0, 1, 1)])
    with pytest.raises(ValueError, match="non-negative"):
        q_chk.add_edge(0, 1, weight=-1, charges=[1, 1])

    q_zero = Quiver([1, 2], [(0, 1, 0)], hyperedges=[([0, 1], 0)])
    assert list(q_zero.edges) == []
    assert q_zero.hyperedges == []
    q_nsl_neg = Quiver([1, 1], [(0, 1, (2, -1))])
    assert len(q_nsl_neg.edges) == 1


def test_quiver_builders_and_from_string() -> None:
    """Verify `Quiver.from_string`, `linear`, `star`, `affine`, and `t_su`."""
    q1 = Quiver.from_string("1 - 2 - [3]")
    assert q1.ranks == {0: 1, 1: 2, 2: 3}
    assert q1[2].is_flavor is True
    assert q1.dim_cb == 3
    assert q1.dim_hb == 3

    q_mult = Quiver.from_string("1 = 2 === 3 ~2~ [1]")
    assert (0, 1, 2) in q_mult.edges
    assert (1, 2, 3) in q_mult.edges
    assert (2, 3, (2, 1)) in q_mult.edges

    q_loop = Quiver.from_string("2@ - [2]")
    assert (0, 0, 1) in q_loop.edges

    q_lin = Quiver.linear([1, 2, 3], flavors={2: 4})
    assert len(q_lin.flavor_nodes) == 1
    assert q_lin.is_good is True
    assert q_lin.excess == {0: 0, 1: 0, 2: 0}
    assert q_lin.balances == {0: 0, 1: 0, 2: 0}

    q_star = Quiver.star(center=2, legs=[[1], [1], [1], [1]])
    assert q_star.is_star_shaped()
    assert q_star.excess[0] == 0

    q_aff = Quiver.affine("D", 4)
    assert q_aff.dim_cb == 5

    q_tsu = Quiver.t_su([1, 1, 1])
    assert q_tsu.dim_cb == 3
    assert q_tsu.dim_hb == 3

    q_inline = Quiver.from_string("1 - 2([1]) - 3([2])")
    assert len(q_inline.flavor_nodes) == 2

    q_adj = Quiver.from_adjacency([[0, 1], [1, 0]], [1, "[2]"])
    assert q_adj.dim_cb == 1
    q_adj_mat = Quiver.from_adjacency(q_adj.get_adj_matrix(), [1, "[2]"])
    assert q_adj_mat.equals(q_adj)

    q_adj_tuple = Quiver.from_adjacency(
        [[1, (2, 1)], [(1, 2), 0]], ["USp(4)", "U(1)"]
    )
    assert (0, 0, 1) in q_adj_tuple.edges
    assert (0, 1, (2, 1)) in q_adj_tuple.edges

    q_dyn = Quiver.from_dynkin("A3", affine=False)
    assert len(q_dyn) == 3

    q_trs = Quiver.t_rho_sigma([1, 1, 1], algebra="SU")
    assert q_trs.dim_cb == 3


def test_factory_kwargs_add_remove_node_and_from_dynkin() -> None:
    """Verify factory kwargs, `add_node`/`remove_node`, and `from_dynkin`."""
    q_fs = Quiver.from_string(
        "(1)-[2] + 1 free hyper",
        free_hypers=2,
        hs_kwargs={"refined": True},
        hyperedges=[([0, 1], 1)],
    )
    assert q_fs.free_hypers == 3
    assert q_fs.hs_kwargs == {"refined": True}
    assert len(q_fs.hyperedges) == 1

    with pytest.raises(ValueError, match="non-negative"):
        Quiver.from_string("(1)-[2] + 3 free hypers", free_hypers=-1)
    bad_fh: Any = True
    with pytest.raises(TypeError, match="free_hypers must be an integer"):
        Quiver.from_string("(1)-[2]", free_hypers=bad_fh)

    q_lin = Quiver.linear(
        [1, 2],
        flavors={1: 3},
        free_hypers=2,
        hs_kwargs={"refined": True},
        hyperedges=[([0, 1, 2], 1)],
    )
    assert q_lin.free_hypers == 2
    assert q_lin.hs_kwargs == {"refined": True}
    assert len(q_lin.hyperedges) == 1

    q_st = Quiver.star(
        2,
        [[1], [1]],
        free_hypers=1,
        hs_kwargs={"max_flux": {0: 3}},
        hyperedges=[([0, 1, 2], 1)],
    )
    assert q_st.free_hypers == 1
    assert q_st.hs_kwargs == {"max_flux": {0: 3}}
    assert len(q_st.hyperedges) == 1

    q_adj = Quiver.from_adjacency(
        [[0, 1], [1, 0]],
        [1, "[2]"],
        free_hypers=4,
        hs_kwargs={"refined": True},
        hyperedges=[([0, 1], 1)],
    )
    assert q_adj.free_hypers == 4
    assert q_adj.hs_kwargs == {"refined": True}
    assert len(q_adj.hyperedges) == 1

    q_mut = Quiver([], hs_kwargs={"refined": True})
    assert q_mut.add_node(1) == 0
    assert q_mut.add_node("[2]") == 1
    assert q_mut.add_node({"rank": 1, "algebra": "U", "is_flavor": True}) == 2
    q_mut.add_edge(0, 1)
    q_mut.add_edge(0, 2)
    q_mut.add_hyperedge([0, 1, 2], multiplicity=1)
    q_mut.hs_kwargs = {
        "refined": True,
        "max_flux": {0: 4, 2: 6},
        "unrefine_nodes": [1, 2],
        "decoupling_node": 2,
    }
    assert q_mut.excess == {0: 3}
    assert q_mut.ncc == 1

    bad_bool_node: Any = True
    with pytest.raises(TypeError, match="Unsupported node specification"):
        q_mut.add_node(bad_bool_node)
    with pytest.raises(TypeError, match="node_id must be an integer"):
        q_mut.remove_node(bad_bool_node)
    with pytest.raises(KeyError, match="Node index 99 not found"):
        q_mut.remove_node(99)

    q_reidx = q_mut.remove_node(1, reindex=True, inplace=False)
    assert q_mut.n == 3
    assert len(q_mut.hyperedges) == 1
    assert q_reidx.n == 2
    assert list(q_reidx.graph.nodes()) == [0, 1]
    assert q_reidx.hyperedges == []
    assert q_reidx.hs_kwargs == {
        "refined": True,
        "max_flux": {0: 4, 1: 6},
        "unrefine_nodes": [1],
        "decoupling_node": 1,
    }
    assert q_reidx.excess == {0: -1}
    assert q_reidx.ncc == 1

    q_gap = q_mut.remove_node(1, reindex=False, inplace=False)
    assert sorted(q_gap.graph.nodes()) == [0, 2]
    assert q_gap.hs_kwargs == {
        "refined": True,
        "max_flux": {0: 4, 2: 6},
        "unrefine_nodes": [2],
        "decoupling_node": 2,
    }
    assert q_gap.add_node("[1]") == 3

    q_he_surv = Quiver([1, 1, 1, "[2]"], hyperedges=[([1, 2, 3], 1)])
    q_he_surv.remove_node(0, reindex=True, inplace=True)
    assert q_he_surv.hyperedges[0]["nodes"] == (0, 1, 2)
    assert q_he_surv.ncc == 1

    q_e6_def = Quiver.from_dynkin("E6")
    assert q_e6_def.n == 6
    assert q_e6_def.is_isomorphic(mq.dynkin_quiver("E6"))
    assert Quiver.from_dynkin("E6", affine=True).is_isomorphic(
        Quiver.affine("E6")
    )
    assert Quiver.from_dynkin("E6^(1)").is_isomorphic(Quiver.affine("E6"))


def test_add_edge_charges_matter_reps_and_conj_aliases() -> None:
    """Verify `add_edge` charges, `matter` modes, `reps`, and `'conj'` alias."""
    q = Quiver([2, 3], [])
    q.add_edge(0, 1, charges=(2, 1))
    assert q.edges == [(0, 1, (1, 2, 1))]

    q_rev = Quiver([2, 3], [])
    q_rev.add_edge(1, 0, charges=(3, 1))
    assert q_rev.edges == [(0, 1, (1, 1, 3))]

    q_ok = Quiver(["SO(4)", "USp(2)"], [])
    q_ok.add_edge(0, 1, matter="half")
    assert len(q_ok.hyperedges) == 1
    assert q_ok.hyperedges[0]["matter"] == "half"

    q_bad = Quiver(["SO(4)", "SO(4)"], [])
    with pytest.raises(ValueError, match="Frobenius"):
        q_bad.add_edge(0, 1, matter="half")

    q_full = Quiver(["SO(4)", "SO(4)"], [])
    q_full.add_edge(0, 1, 2, matter="full")
    assert mq.dim_hb(q_full, warn=False) == 20

    q_sd = Quiver(["SO(4)", "USp(2)"], [])
    q_sd.add_edge(0, 1, matter="full")
    assert q_sd.graph.number_of_edges() == 0
    assert len(q_sd.hyperedges) == 1
    assert q_sd.hyperedges[0]["matter"] == "full"

    q_reps = Quiver([3, 2], [])
    q_reps.add_edge(0, 1, reps=("antisymmetric", "fundamental"))
    assert len(q_reps.hyperedges) == 1
    assert q_reps.hyperedges[0]["reps"] == ("antisymmetric", "fundamental")

    for alias_antifund in ("conj", "conjugate", "bar"):
        q_alias = Quiver([2, 2], [])
        q_alias.add_edge(0, 1, reps=(alias_antifund, "fund"))
        assert len(q_alias.hyperedges) == 1
        assert q_alias.hyperedges[0]["reps"] == (
            "antifundamental",
            "fundamental",
        )

    q_lam2 = Quiver([3, 2], [])
    q_lam2.add_edge(0, 1, reps=("lambda2", "fund"))
    assert q_lam2.hyperedges[0]["reps"] == ("antisymmetric", "fundamental")

    q_loop = Quiver([4], [])
    q_loop.add_edge(0, 0, reps=("antisymmetric",))
    assert q_loop.edges == [(0, 0, (1, 1, "antisymmetric"))]


def test_out_of_order_node_insertion_preserves_nsl_charges() -> None:
    """Verify out-of-order `graph.add_node` insertion preserves NSL charges."""
    q = Quiver([], [])
    q.graph.add_node(1, data=QuiverNode(rank=2))
    q.graph.add_node(0, data=QuiverNode(rank=2))
    q.graph.add_edge(1, 0, weight=(1, 2, 1))

    assert q.edges == [(0, 1, (1, 2, 1))]
    comps = q.connected_components()
    assert comps[0].edges == [(0, 1, (1, 2, 1))]
    sq = SubQuiver(q, [0, 1]).get_quiver()
    assert sq.edges == [(0, 1, (1, 2, 1))]

    q_fr = Quiver([], [])
    q_fr.graph.add_node(1, data=QuiverNode(rank=2))
    q_fr.graph.add_node(0, data=QuiverNode(rank=2))
    q_fr.graph.add_node(
        2, data=QuiverNode(rank=2, algebra="U", is_flavor=True)
    )
    q_fr.graph.add_edge(1, 0, weight=(1, 2, 1))
    q_fr.graph.add_edge(0, 2, weight=1)
    assert (0, 1, (1, 2, 1)) in q_fr.unframe().edges

    q_disc = Quiver([], [])
    q_disc.graph.add_node(2, data=QuiverNode(rank=1))
    q_disc.graph.add_node(1, data=QuiverNode(rank=2))
    q_disc.graph.add_node(0, data=QuiverNode(rank=1))
    q_disc.graph.add_edge(1, 0, weight=(1, 2, 1))
    q_disc.graph.add_node(
        3, data=QuiverNode(rank=4, algebra="U", is_flavor=True)
    )
    q_disc.graph.add_edge(1, 3, weight=1)
    q_ref = Quiver.from_dict(q_disc.to_dict(compact=True))
    assert (
        q_disc.coulomb_hs(order=2, as_list=True, warn=False)
        == q_ref.coulomb_hs(order=2, as_list=True, warn=False)
        == [1, 0, 2, 2, 6]
    )


def test_self_loop_default_rep_and_ascii_roundtrip() -> None:
    """Verify bare `@` on `USp` and multi-channel self-loop ASCII round-trip."""
    q_usp_bare = Quiver("USp(4)@-[SO(8)]")
    q_usp_asym = Quiver("USp(4)@asym-[SO(8)]")
    assert q_usp_bare.excess == q_usp_asym.excess == {0: 1}
    assert q_usp_bare.dim_hb() == q_usp_asym.dim_hb() == 12

    q_chained = Quiver("USp(4)@@asym-[SO(8)]")
    q_double = Quiver("USp(4)@2asym-[SO(8)]")
    assert q_chained.excess == q_double.excess == {0: 3}
    assert q_chained.dim_hb() == q_double.dim_hb() == 18
    assert (
        q_chained.coulomb_hs(order=2).to_list()
        == q_double.coulomb_hs(order=2).to_list()
        == [1, 0, 1]
    )

    q_usp_tr_untyped = Quiver(
        ["USp(4)", "[SO(4)]"], [(0, 1, 1), (0, 0, (1, 1, None, True))]
    )
    q_usp_tr_asym = Quiver("USp(4)@trasym-[SO(4)]")
    assert q_usp_tr_untyped.graph.edges[0, 0]["weight"] == (
        1,
        1,
        "antisymmetric",
        True,
    )
    assert q_usp_tr_untyped.excess == q_usp_tr_asym.excess == {0: -1}
    assert q_usp_tr_untyped.dim_hb() == q_usp_tr_asym.dim_hb() == 3

    q_multi = Quiver(
        ["U(3)", "[U(4)]"],
        [
            (0, 1, 1),
            (0, 0, ((1, 1, "adjoint", True), (2, 1, "antisymmetric", False))),
        ],
    )
    s_multi = str(q_multi).splitlines()[0]
    assert "@tradj@2asym" in s_multi
    q_multi_rt = Quiver(str(q_multi))
    assert q_multi_rt.equals(q_multi, up_to_isomorphism=False)

    q_qloop = Quiver([1, "[2]"], [(0, 1, 1), (0, 0, (1, 2, None, False))])
    assert "@(q=2)" in str(q_qloop)
    q_qloop_rt = Quiver(str(q_qloop))
    assert q_qloop_rt.excess == q_qloop.excess == {0: 2}
    assert q_qloop_rt.equals(q_qloop, up_to_isomorphism=False)


def test_zero_charge_rejected_in_self_loops_and_add_matter() -> None:
    """Verify `charge=0` self-loops and `add_matter(..., charge=0)` fail."""
    with pytest.raises(ValueError, match="charge cannot be 0"):
        Quiver([1], [(0, 0, (1, 0, "fundamental", False))])
    with pytest.raises(ValueError, match="charge cannot be 0"):
        Quiver([1], [(0, 0, (0, 1))])
    with pytest.raises(ValueError, match="charge cannot be 0"):
        Quiver([1], [(0, 0, (1, 0, "determinant", False))])

    q = Quiver([2])
    with pytest.raises(ValueError, match="charge cannot be 0"):
        mq.add_matter(q, 0, "fundamental", charge=0)


def test_nsl_edge_tokens_regex_and_multiline_string_roundtrip() -> None:
    """Verify NSL edge tokens, edge regex splitting, and multiline `str(q)`."""
    specs = [
        "(1)<=2=(2)-[4]",
        "(2)=2=>(1)-[2]",
        "(1)=(2,1)=(1)-[2]",
        "(1)=(2,-1)=(1)-[2]",
        "(1)=2x(2,1)=(1)-[2]",
        "(1)=2x(1,2)+1x(2,1)=(1)-[2]",
        "O-(4)-[USp(2)]",
        "Pin-(3)-[USp(2)]",
    ]
    for sp_str in specs:
        q = Quiver(sp_str)
        q_rt = Quiver(str(q))
        assert q_rt.is_isomorphic(q), f"Round-trip failed on {sp_str!r}"
        assert q_rt.dim_cb() == q.dim_cb()

    q_fh = Quiver("(1)-(2)-[3]", free_hypers=4)
    s_fh = str(q_fh)
    assert "dim_CB" in s_fh
    q_fh_rt = Quiver(s_fh)
    assert q_fh_rt.free_hypers == 4
    assert q_fh_rt.equals(q_fh, up_to_isomorphism=False)

    q_parsed = Quiver("O-(4) - USp(2) ~2~ U(1) =3= [2]")
    assert q_parsed.n == 4
    assert q_parsed[0].global_form == "O-"
    assert q_parsed[0].discrete_theta == "-"
    assert list(q_parsed.edges) == [(0, 1, 1), (1, 2, (2, 1)), (2, 3, 3)]


def test_quiver_equals_exact_attribute_matching() -> None:
    """Verify `Quiver.equals(..., up_to_isomorphism=False)` checks all attrs."""
    assert not Quiver("O+(4)-[USp(4)]").equals(
        Quiver("SO(4)-[USp(4)]"), up_to_isomorphism=False
    )
    assert Quiver("O(4)-[USp(4)]").equals(
        Quiver("O+(4)-[USp(4)]"), up_to_isomorphism=False
    )
    assert not Quiver("O+(4)-[USp(4)]").equals(
        Quiver("O-(4)-[USp(4)]"), up_to_isomorphism=False
    )
    q_th_p = Quiver(
        [QuiverNode("O(4)", discrete_theta="+"), "[USp(4)]"], [(0, 1, 1)]
    )
    q_th_m = Quiver(
        [QuiverNode("O(4)", discrete_theta="-"), "[USp(4)]"], [(0, 1, 1)]
    )
    assert not q_th_p.equals(q_th_m, up_to_isomorphism=False)

    q_reb = Quiver("(1)-[2]")
    q_plain = Quiver("(1)-[2]")
    q_reb[0].is_rebalancing = True
    assert not q_reb.equals(q_plain, up_to_isomorphism=False)

    q_2t = Quiver([1, 2], [(0, 1, (2, 1))])
    q_3t = Quiver([1, 2], [(0, 1, (1, 2, 1))])
    assert q_2t.equals(q_3t, up_to_isomorphism=False)

    q_loop_bare = Quiver([2], [(0, 0, 1)])
    q_loop_adj = Quiver([2], [(0, 0, (1, "adj"))])
    assert q_loop_bare.equals(q_loop_adj, up_to_isomorphism=False)


def test_adjacency_matrix_non_contiguous_multichannel_and_nsl() -> None:
    """Verify `adjacency_matrix`, `get_adj_matrix`, and `from_adjacency`."""
    q_gap = Quiver("(1)-(2)-(3)")
    q_gap.graph.remove_node(1)
    q_gap.graph.add_edge(0, 2, weight=2)
    mat = q_gap.adjacency_matrix(absent_value=0.0)
    assert mat.shape == (2, 2)
    assert np.array_equal(mat, np.array([[0.0, 2.0], [2.0, 0.0]]))
    assert np.array_equal(q_gap.get_adj_matrix(), np.array([[0, 2], [2, 0]]))

    q_mc = Quiver(
        [1, 1],
        [
            (0, 0, ((1, 1, "adjoint", False), (2, 1, "symmetric", False))),
            (0, 1, ((1, 1, 1), (1, 1, -1))),
        ],
    )
    mat_mc = q_mc.adjacency_matrix(absent_value=0.0)
    assert mat_mc[0, 0] == 3.0
    assert mat_mc[0, 1] == 2.0
    assert mat_mc[1, 0] == 2.0

    nsl_adj = [[0, 2], [1, 0]]
    q_from_adj = Quiver.from_adjacency(nsl_adj, [2, 1])
    assert np.array_equal(
        q_from_adj.adjacency_matrix(absent_value=0.0),
        np.array(nsl_adj, dtype=float),
    )

    with pytest.raises(ValueError, match="square matrix"):
        Quiver.from_adjacency([[0, 1, 0], [1, 0, 1]], [1, 1])


def test_frame_unframe_drop_zeros_and_hyperedge_guards() -> None:
    """Verify `frame`, `unframe` guards, `drop_zeros`, and index remapping."""
    q_unframed = Quiver.from_string("1 - 2 - 1")
    q_framed = q_unframed.frame(0)
    assert len(q_framed.flavor_nodes) == 1
    q_back = q_framed.unframe(decouple_node=0)
    assert len(q_back.flavor_nodes) == 0

    q_zeros = Quiver([0, 1, 2], [(0, 1), (1, 2)])
    q_clean = q_zeros.drop_zeros(inplace=False)
    assert len(q_zeros) == 3
    assert len(q_clean) == 2
    q_zeros.drop_zeros(inplace=True)
    assert len(q_zeros) == 2

    q_o1 = Quiver("O+(1)-USp(2)-[SO(6)]")
    q_o1.drop_zeros()
    assert q_o1.n == 3
    assert q_o1[0].rank == 0 and q_o1[0].N == 1
    assert "N == 0" in (Quiver.drop_zeros.__doc__ or "")
    assert "N == 0" in (mq.CoreQuiver.drop_zeros.__doc__ or "")

    for bad_spec, pat in (
        ("USp(2)-[SO(4)]", r"unframe\(\) without decouple_node.*unitary"),
        ("(SU(2))-[4]", r"unframe\(\) without decouple_node.*unitary"),
        ("1-2-[SO(4)]", r"unframe\(\) without decouple_node.*unitary"),
        ("2@asym-[4]", r"unframe\(\) without decouple_node.*self-loops"),
        (
            "[1]-(1)=(1,-1)=(1)",
            r"unframe\(\) without decouple_node.*opposite-charge",
        ),
    ):
        q_bad = Quiver(bad_spec)
        with pytest.raises(ValueError, match=pat):
            q_bad.unframe()

    q_he_fl = Quiver([1, 2, "[3]"], [((0, 1, 2), 1)])
    with pytest.raises(ValueError, match="decouple_node"):
        q_he_fl.unframe()
    q_he_dec = q_he_fl.unframe(decouple_node=2)
    assert q_he_dec[2].is_flavor is False
    assert len(q_he_dec.hyperedges) == 1
    assert q_he_dec.hyperedges[0]["nodes"] == (0, 1, 2)

    q_he_dict = Quiver(
        [
            QuiverNode(rank=2, algebra="U", is_flavor=False),
            QuiverNode(rank=2, algebra="U", is_flavor=False),
            QuiverNode(rank=2, algebra="U", is_flavor=True),
        ],
        [],
        hyperedges=[
            {
                "nodes": (0, 1, 2),
                "charges": (1, -1, 1),
                "mult": 1,
                "matter": "full",
            }
        ],
    )
    with pytest.raises(ValueError, match="decouple_node"):
        q_he_dict.unframe()
    q_he_dict_dec = q_he_dict.unframe(decouple_node=2)
    assert len(q_he_dict_dec.hyperedges) == 1
    assert q_he_dict_dec.hyperedges[0]["nodes"] == (0, 1, 2)

    q_gap = Quiver("[2]-(1)-(2)")
    q_gap.graph.remove_node(1)
    q_gap.graph.add_edge(0, 2, weight=1)
    q_gap_unf = q_gap.unframe()
    assert q_gap_unf.n == 2
    assert q_gap_unf.dim_cb() == 2

    q_nsl = Quiver("[4]-(1)<=2=(2)-[2]")
    q_nsl_unf = q_nsl.unframe()
    assert q_nsl_unf.dim_cb() == q_nsl.dim_cb() == 3
    assert (
        mq.dim_hb(q_nsl_unf, warn=False) is None
        and mq.dim_hb(q_nsl, warn=False) is None
    )
    assert (
        q_nsl_unf.coulomb_hs(order=3).to_list()
        == q_nsl.coulomb_hs(order=3).to_list()
        == [1, 4, 13, 35]
    )

    q_same_sign = Quiver("[1]-(1)=(1,-1)=(1)")
    assert [m.nodes for m in mq.available_deformations(q_same_sign)] == [
        [1],
        [2],
    ]

    q_framed_mid = Quiver("(1)-[2]-(1)")
    q_def_mid = q_framed_mid.deform(fi_nodes={0: 1, 2: -1})
    assert q_def_mid.n == 0
    assert q_def_mid.free_hypers == 2
    assert q_def_mid.dim_hb == 2


def test_add_hyperedge_kind_alias_and_wreathed_hs_forwarding() -> None:
    """Verify `add_hyperedge(kind=...)` and `wreathed_hs(branch='both')`."""
    q_he = Quiver(["SU(2)", "SU(2)", "[USp(4)]"]).add_hyperedge(
        [0, 1, 2], kind="half"
    )
    assert q_he.hyperedges[0]["matter"] == "half"
    assert q_he.dim_hb == 2

    q_star = Quiver.star("[U(2)]", [[1], [1], [1]])
    exp_cb, exp_hb = q_star.hilbert_series(
        "both", 2, wreathed="Z2", slansky=True
    )
    got_cb, got_hb = q_star.wreathed_hs(
        "Z2",
        2,
        branch="both",
        slansky=True,
        max_terms=50000,
        verbose=False,
        max_flux=4,
    )
    # Z2 wreathing of Sym^2(C^2/Z_2) x (C^2/Z_2) (Hanany--Kalveks / Polya):
    # (1 + 3*t + 11*t^2)*(1 + 3*t + 5*t^2) = 1 + 6*t + 25*t^2 + O(t^3)
    assert got_cb.to_list() == [1, 6, 25]
    assert got_hb.to_list() == [1, 6, 25]
    assert got_cb == exp_cb
    assert got_hb == exp_hb


def test_hs_kwargs_remapping_and_ncc_property() -> None:
    """Verify `hs_kwargs` remapping across graph ops and `Quiver.ncc`."""
    qd = Quiver(
        [1, "[2]", 1, "[2]"],
        [(0, 1), (2, 3)],
        hs_kwargs={
            "refined": True,
            "double_charge": True,
            "max_flux": {0: 3, 2: 5},
            "unrefine_nodes": [2],
            "decoupling_node": 2,
            "lattice_constraints": [{"terms": [{"node": 2, "coeff": 1}]}],
        },
    )
    c0, c1 = qd.connected_components()
    assert c0.hs_kwargs == {
        "refined": True,
        "double_charge": True,
        "max_flux": {0: 3},
    }
    assert c1.hs_kwargs == {
        "refined": True,
        "double_charge": True,
        "max_flux": {0: 5},
        "unrefine_nodes": [0],
        "decoupling_node": 0,
        "lattice_constraints": [{"terms": [{"node": 0, "coeff": 1}]}],
    }

    q_zeros = Quiver(
        [0, 1, "[2]"],
        [(1, 2)],
        hs_kwargs={"refined": True, "max_flux": {1: 4}, "decoupling_node": 1},
    )
    q_pruned = q_zeros.drop_zeros(inplace=False)
    assert q_pruned.hs_kwargs == {
        "refined": True,
        "max_flux": {0: 4},
        "decoupling_node": 0,
    }

    q_framed = Quiver(
        ["[2]", 1, 2],
        [(0, 1), (1, 2)],
        hs_kwargs={
            "refined": True,
            "max_flux": {1: 3, 2: 4},
            "decoupling_node": 2,
        },
    )
    q_unframed = q_framed.unframe()
    assert q_unframed.hs_kwargs == {
        "refined": True,
        "max_flux": {0: 3, 1: 4},
        "decoupling_node": 1,
    }

    assert isinstance(mq.CoreQuiver.ncc, property)
    assert isinstance(Quiver.ncc, property)
    assert Quiver.ncc.fget is not None
    assert Quiver.ncc.fget.__doc__ is not None

    bad_ncc: Any = True
    q_comp = Quiver([1, "[2]", 1, "[2]"], [(0, 1), (2, 3)])
    assert q_comp.ncc == 2
    with pytest.raises(ValueError, match="non-negative"):
        q_comp.ncc = -1
    with pytest.raises(TypeError, match="integer"):
        q_comp.ncc = bad_ncc

    cq_comp = mq.CoreQuiver([1, "[2]", 1, "[2]"], [(0, 1), (2, 3)])
    assert cq_comp.ncc == 2
    with pytest.raises(ValueError, match="non-negative"):
        cq_comp.ncc = -1
    with pytest.raises(TypeError, match="integer"):
        cq_comp.ncc = bad_ncc

    q_comp.add_hyperedge([0, 2], multiplicity=1)
    assert q_comp.ncc == 1
    new_nid = q_comp.add_node(1)
    assert q_comp.ncc == 2
    q_comp.add_edge(1, new_nid)
    assert q_comp.ncc == 1
    q_comp.remove_node(3)
    assert q_comp.ncc == 1
    assert q_comp.compute_connection() == 1

    # Wreathed Coulomb branch of A2^(1) (arXiv:2007.04667):
    # S3 wreathing: 1 + 6*t^2; outer Z2 folding (sl_3 -> so_3): 1 + 3*t + 15*t^2
    q_a2 = Quiver.affine("A2")
    assert (
        q_a2.wreathed_hs(2).to_list()
        == q_a2.wreathed_hs(order=2).to_list()
        == [1, 0, 6]
    )
    assert (
        q_a2.coulomb_hs(order=2, wreathing="Z2").to_list()
        == q_a2.wreathed_hs(group="Z2", order=2).to_list()
        == [1, 3, 15]
    )
    q_ckw = Quiver.from_dict(
        {
            "nodes": ["U(1)", "[U(2)]"],
            "edges": [[0, 1, 1]],
            "coulomb_hs_kwargs": {"refined": True},
        }
    )
    assert q_ckw.hs_kwargs == {"refined": True}
    with pytest.deprecated_call():
        assert mq.t_su_ranks([1, 1, 1], [1, 1, 1]) == [(1, 0), (2, 3)]


def test_quiver_cut_vertex_and_complexity_forwarding() -> None:
    """Verify `Quiver` cut-vertex decomposition and complexity forwarding."""
    q_d4 = Quiver.affine("D4")
    assert q_d4.find_cut_vertices() == mq.find_cut_vertices(q_d4) == {2}
    assert q_d4.get_best_cut_vertex() == mq.get_best_cut_vertex(q_d4) == 2
    branches = q_d4.decompose_branches(2)
    assert len(branches) == 4
    assert branches == mq.decompose_branches(q_d4, 2)
    grouped = q_d4.group_isomorphic_branches(branches, cut_vertex=2)
    assert len(grouped) == 1
    assert len(grouped[0][1]) == 4

    q_chain = Quiver("(1)-(2)-(3)-[4]")
    assert q_chain.estimate_hs_complexity(order=4) is False
    assert mq.estimate_hs_complexity(q_chain, order=4) is False
    assert q_chain.estimate_hs_complexity(force_dfs=True) is True


def test_sort_algebra_labels_ordering() -> None:
    """Verify `sort_algebra_labels` orders slices, ranks, twists, and series."""
    raw = [
        "D_4^(3)",
        "c_1",
        "A_10",
        "a_2",
        "A_2^(2)",
        "A_1",
        "D_4^(1)",
        "A_2^(1)",
        "A_2",
    ]
    ordered = mq.sort_algebra_labels(raw)
    assert ordered == [
        "A_1",
        "A_2",
        "a_2",
        "A_10",
        "A_2^(1)",
        "A_2^(2)",
        "D_4^(1)",
        "D_4^(3)",
        "c_1",
    ]

    sorted_lbls = mq.sort_algebra_labels(
        ["G2", "F4", "B3", "C2", "E6", "D4", "A2", "SU(3)"]
    )
    assert sorted_lbls == ["A2", "D4", "E6", "C2", "B3", "F4", "G2", "SU(3)"]


def test_set_warnings_mute_warnings_and_sympy_symbols() -> None:
    """Verify warning filter preservation and `symbols`/`var` assumptions."""
    q_bad_hb = Quiver("(3)-[2]")
    with warnings.catch_warnings():
        warnings.simplefilter("error", mq.MqtoolsWarning)
        snapshot = list(warnings.filters)

        mq.set_warnings(False)
        try:
            assert list(warnings.filters) == snapshot
            assert mq.dim_hb(q_bad_hb) is None
        finally:
            mq.set_warnings(True)

        assert list(warnings.filters) == snapshot

        with mq.mute_warnings():
            assert list(warnings.filters) == snapshot
            with mq.mute_warnings():
                assert list(warnings.filters) == snapshot
                assert mq.dim_hb(q_bad_hb) is None
            assert mq.dim_hb(q_bad_hb) is None

        assert list(warnings.filters) == snapshot
        with pytest.raises(mq.MqtoolsWarning, match="Higgs branch"):
            mq.dim_hb(q_bad_hb)

    t_def = mq.symbols("t_def")
    assert t_def.is_positive is True

    n_sym = mq.symbols("n_sym", nonnegative=True)
    assert n_sym.is_nonnegative is True
    assert n_sym.is_positive is None

    z_sym = mq.symbols("z_sym", complex=True)
    assert z_sym.is_complex is True
    assert z_sym.is_positive is None

    x_sym = mq.var("x_sym", real=True)
    assert x_sym.is_real is True
    assert x_sym.is_positive is None

    assert "hs_kwargs" in (Quiver.wreathed_hs.__doc__ or "")
    assert "MqtoolsWarning" in (mq.utils.__doc__ or "")
    assert "E6_Ad" in (Quiver.from_string.__doc__ or "")



def test_universal_quiver_str_round_trip_across_topologies() -> None:
    """Verify `Quiver(str(q)).equals(q, up_to_isomorphism=False)` round-trip."""
    q_perm = Quiver([1, 2, 1], [(1, 0, 1), (1, 2, 1)])
    assert Quiver(str(q_perm)).is_isomorphic(q_perm)
    q_rebal = (
        mq.star_quiver([[1, 1, 1, 1]] * 3).available_subtractions()[0].apply()
    )
    assert any(nd.is_rebalancing for nd in q_rebal.nodes)
    assert "{rebal}" not in str(q_rebal)
    assert Quiver(str(q_rebal)).is_isomorphic(
        q_rebal, include_rebalancing=False
    )
    assert Quiver(str(q_rebal)).equals(
        q_rebal.reset_rebalancing(), up_to_isomorphism=False
    )
    assert Quiver("(1){rebal}-(2)")[0].is_rebalancing is True
    q_theta = Quiver(
        [mq.QuiverNode(N=4, algebra="SO", discrete_theta="-"), "[USp(6)]"],
        [(0, 1, 1)],
        graph_type="OS",
    )
    cases = [
        mq.t_su(4),
        q_theta,
        mq.affine_dynkin_quiver("E6"),
        mq.affine_dynkin_quiver("A3"),
        mq.affine_dynkin_quiver("F4"),
        mq.affine_dynkin_quiver("G2"),
        Quiver(
            [1, 2, 1, 3],
            [(0, 1, 2), (1, 1, 1), (3, 3, 2)],
            free_hypers=3,
        ),
        mq.affine_dynkin_quiver("D4").set_decoration([1, 3], label="leg-A"),
        Quiver(
            ["[U(2)]", "U(2)", "[U(2)]"],
            hyperedges=[
                {
                    "nodes": (0, 1, 2),
                    "multiplicity": 1,
                    "charges": (1, 2, 1),
                    "matter": "full",
                    "reps": ("fundamental", "symmetric", "fundamental"),
                }
            ],
        ),
    ]
    for q in cases:
        q_rt = Quiver(str(q))
        assert q_rt.equals(q, up_to_isomorphism=False)


def test_quiver_node_cyclic_global_forms_latex_tikz_and_errors() -> None:
    """Verify `PSU`, `SU/Z{d}`, and `U/Z{k}` global forms, LaTeX, and TikZ."""
    psu3 = QuiverNode.from_str("PSU(3)")
    assert psu3.algebra == "SU"
    assert psu3.N == 3
    assert psu3.rank == 2
    assert psu3.is_flavor is False
    assert psu3.global_form == "PSU"
    assert psu3.cyclic_quotient_order == 3
    assert psu3.label == "PSU(3)"
    assert psu3.latex == r"\mathrm{PSU}(3)"
    assert QuiverNode(N=3, algebra="PSU") == psu3
    assert QuiverNode("SU(3)", global_form="PSU") == psu3

    psu3_fl = QuiverNode("[PSU(3)]")
    assert psu3_fl.algebra == "SU"
    assert psu3_fl.N == 3
    assert psu3_fl.is_flavor is True
    assert psu3_fl.global_form == "PSU"
    assert psu3_fl.cyclic_quotient_order == 3
    assert psu3_fl.label == "[PSU(3)]"
    assert psu3_fl.latex == r"[\mathrm{PSU}(3)]"

    su4_z2 = QuiverNode.from_str("SU(4)/Z2")
    assert su4_z2.algebra == "SU"
    assert su4_z2.N == 4
    assert su4_z2.rank == 3
    assert su4_z2.global_form == "SU/Z2"
    assert su4_z2.cyclic_quotient_order == 2
    assert su4_z2.label == "SU(4)/Z2"
    assert su4_z2.latex == r"\mathrm{SU}(4)/\mathbb{Z}_{2}"
    assert QuiverNode(N=4, algebra="SU/Z2") == su4_z2

    su4_z1 = QuiverNode.from_str("SU(4)/Z1")
    assert su4_z1.algebra == "SU"
    assert su4_z1.N == 4
    assert su4_z1.global_form is None
    assert su4_z1.cyclic_quotient_order == 1
    assert su4_z1.label == "SU(4)"

    su4_z4 = QuiverNode.from_str("SU(4)/Z4")
    assert su4_z4.algebra == "SU"
    assert su4_z4.N == 4
    assert su4_z4.global_form == "PSU"
    assert su4_z4.cyclic_quotient_order == 4
    assert su4_z4.label == "PSU(4)"
    assert su4_z4.latex == r"\mathrm{PSU}(4)"

    u3_z3 = QuiverNode.from_str("U(3)/Z3")
    assert u3_z3.algebra == "U"
    assert u3_z3.N == 3
    assert u3_z3.rank == 3
    assert u3_z3.global_form == "U/Z3"
    assert u3_z3.cyclic_quotient_order == 3
    assert u3_z3.label == "U(3)/Z3"
    assert u3_z3.latex == r"\mathrm{U}(3)/\mathbb{Z}_{3}"
    assert QuiverNode(N=3, algebra="U/Z3") == u3_z3

    u3_z1 = QuiverNode.from_str("U(3)/Z1")
    assert u3_z1.algebra == "U"
    assert u3_z1.N == 3
    assert u3_z1.global_form is None
    assert u3_z1.cyclic_quotient_order == 1
    assert u3_z1.label == "U(3)"

    q_tikz = Quiver("(U(3)/Z3)-(SU(4)/Z2)-(PSU(3))-[PSU(3)]")
    tikz_src = mq.to_tikz(q_tikz)
    assert len(q_tikz.nodes) == 4
    for nd in q_tikz.nodes:
        assert nd.latex.strip("[]") in tikz_src

    with pytest.raises(ValueError, match="must divide"):
        QuiverNode.from_str("SU(4)/Z3")
    with pytest.raises(ValueError, match="requires N >= 2"):
        QuiverNode.from_str("SU(1)/Z1")
    with pytest.raises(ValueError, match="must be >= 1"):
        QuiverNode.from_str("U(2)/Z0")
    with pytest.raises(ValueError, match="conflicts with string"):
        QuiverNode("SU(4)/Z2", global_form="PSU")


def test_quiver_dual_free_sectors_dimensions_dsl_hash_and_shapes() -> None:
    """Verify dual free/twisted-free dims, DSL round-trip, hash, and shapes."""
    # 1. dim_cb includes +free_twisted_hypers only; dim_hb includes +free_hypers
    q_tw_only = Quiver([], free_twisted_hypers=5)
    assert q_tw_only.dim_cb == 5
    assert mq.dim_cb(q_tw_only) == 5
    assert q_tw_only.dim_hb == 0
    assert mq.dim_hb(q_tw_only) == 0

    q_fh_only = Quiver([], free_hypers=5)
    assert q_fh_only.dim_cb == 0
    assert mq.dim_cb(q_fh_only) == 0
    assert q_fh_only.dim_hb == 5
    assert mq.dim_hb(q_fh_only) == 5

    q_mixed = Quiver(
        "(1)-(2)-[3]",
        free_hypers=4,
        free_twisted_hypers=7,
        free_hypers_quotient=2,
        free_twisted_hypers_quotient=3,
    )
    assert q_mixed.dim_cb == 3 + 7 == 10
    assert q_mixed.dim_hb == 3 + 4 == 7

    # 2. interacting_quiver() zeroes all 4 free-sector attributes on a copy
    q_int = q_mixed.interacting_quiver()
    assert q_int is not q_mixed
    assert q_int.free_hypers == 0
    assert q_int.free_twisted_hypers == 0
    assert q_int.free_hypers_quotient is None
    assert q_int.free_twisted_hypers_quotient is None
    assert q_int.dim_cb == 3
    assert q_int.dim_hb == 3
    assert q_mixed.free_hypers == 4
    assert q_mixed.free_twisted_hypers == 7
    assert q_mixed.free_hypers_quotient == 2
    assert q_mixed.free_twisted_hypers_quotient == 3

    # 3. ASCII DSL parsing and Quiver(str(q)).equals(q, up_to_isomorphism=False)
    q_psu_dual = Quiver(
        "(1)-(2)-(PSU(3))-(2)-(1) + 4 free / Z2 + 3 twisted_free / Z3"
    )
    assert q_psu_dual[2].algebra == "SU"
    assert q_psu_dual[2].global_form == "PSU"
    assert q_psu_dual.free_hypers == 4
    assert q_psu_dual.free_hypers_quotient == 2
    assert q_psu_dual.free_twisted_hypers == 3
    assert q_psu_dual.free_twisted_hypers_quotient == 3

    q_empty_h9 = Quiver("9 free / Z3")
    assert q_empty_h9.n == 0
    assert q_empty_h9.free_hypers == 9
    assert q_empty_h9.free_hypers_quotient == 3
    assert q_empty_h9.free_twisted_hypers == 0

    q_prod_quot = Quiver(
        "(1)-(U(2)/Z2)-[3]",
        free_hypers=3,
        free_hypers_quotient=(2, 2),
        free_twisted_hypers=2,
        free_twisted_hypers_quotient=(2, 3),
    )
    assert "/ (Z2 x Z2)" in str(q_prod_quot)
    assert "/ (Z2 x Z3)" in str(q_prod_quot)

    q_mat_quot = Quiver(
        "(SU(4)/Z2)-[4]",
        free_hypers=3,
        free_hypers_quotient={
            "orders": (2, 2),
            "charges": ((1, 0), (0, 1), (1, 1)),
        },
        free_twisted_hypers=2,
        free_twisted_hypers_quotient={
            "orders": (3,),
            "charges": ((1,), (0,)),
        },
    )
    assert "{quot=orders:(2,2);charges:((1,0),(0,1),(1,1))}" in str(q_mat_quot)
    assert "{quot=orders:(3);charges:((1),(0))}" in str(q_mat_quot)

    roundtrip_cases = (
        q_psu_dual,
        q_empty_h9,
        Quiver("4 twisted_free / Z2"),
        q_prod_quot,
        q_mat_quot,
    )
    for q_case in roundtrip_cases:
        q_parsed = Quiver(str(q_case))
        assert q_parsed.equals(q_case, up_to_isomorphism=False)

    # 4. equals, get_wl_hash, and is_isomorphic / are_isomorphic sensitivity
    base_spec = "(1)-(2)-[3]"
    q_ref = Quiver(
        base_spec,
        free_hypers=2,
        free_twisted_hypers=2,
        free_hypers_quotient=2,
        free_twisted_hypers_quotient=2,
    )
    assert q_ref.get_wl_hash() == mq.get_wl_hash(q_ref)

    variants = (
        Quiver(
            base_spec,
            free_hypers=3,
            free_twisted_hypers=2,
            free_hypers_quotient=2,
            free_twisted_hypers_quotient=2,
        ),
        Quiver(
            base_spec,
            free_hypers=2,
            free_twisted_hypers=3,
            free_hypers_quotient=2,
            free_twisted_hypers_quotient=2,
        ),
        Quiver(
            base_spec,
            free_hypers=2,
            free_twisted_hypers=2,
            free_hypers_quotient=3,
            free_twisted_hypers_quotient=2,
        ),
        Quiver(
            base_spec,
            free_hypers=2,
            free_twisted_hypers=2,
            free_hypers_quotient=2,
            free_twisted_hypers_quotient=3,
        ),
    )
    assert len(variants) == 4
    for q_var in variants:
        assert not q_ref.equals(q_var, up_to_isomorphism=False)
        assert not q_ref.equals(q_var, up_to_isomorphism=True)
        assert q_ref.is_isomorphic(q_var) is False
        assert mq.are_isomorphic(q_ref, q_var) is False
        assert q_ref.get_wl_hash() != q_var.get_wl_hash()
        assert mq.get_wl_hash(q_ref) != mq.get_wl_hash(q_var)

        assert q_ref.is_isomorphic(q_var, include_free_hypers=False) is True
        assert (
            mq.are_isomorphic(q_ref, q_var, include_free_hypers=False) is True
        )
        assert q_ref.get_wl_hash(
            include_free_hypers=False
        ) == q_var.get_wl_hash(include_free_hypers=False)
        assert mq.get_wl_hash(q_ref, include_free_hypers=False) == (
            mq.get_wl_hash(q_var, include_free_hypers=False)
        )

    # 5. is_star_shaped and is_scaled_affine reject free_twisted_hypers > 0
    q_star_clean = Quiver.star(center=2, legs=[[1], [1], [1]])
    assert mq.is_star_shaped(q_star_clean) is True
    q_star_tw = q_star_clean.copy()
    q_star_tw.free_twisted_hypers = 1
    assert mq.is_star_shaped(q_star_tw) is False
    assert q_star_tw.is_star_shaped() is False

    q_aff_scaled = mq.affine_dynkin_quiver("A2", k=2)
    assert mq.is_scaled_affine(q_aff_scaled) is True
    q_aff_tw = q_aff_scaled.copy()
    q_aff_tw.free_twisted_hypers = 2
    assert mq.is_scaled_affine(q_aff_tw) is False
    assert q_aff_tw.is_scaled_affine() is False
