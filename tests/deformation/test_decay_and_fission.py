"""Tests for Coulomb-branch decay and fission, ICSS stability, and bootstrap.

Covers unitary, non-simply-laced, `(p, q)`-edge, adjoint-loop, multi-node
hyperedge, and orthosymplectic decay and fission (`arXiv:2312.05304`,
`arXiv:2401.08757`, `arXiv:2412.15202`), the isolated conical symplectic
singularity (ICSS) quiver stability criterion (`arXiv:2504.05373`,
`arXiv:2608.06451`), bottom-up quiver growth and fusion (`arXiv:2411.14531`,
`arXiv:2510.14489`), and lossless `.json` / `.mqdb` persistence round-trips.
"""

from __future__ import annotations

import time
from pathlib import Path

import pytest

import mqtools as mq
from mqtools import (
    DecayAndFission,
    DecayTransition,
    ElementarySliceQuivers,
    HasseDiagram,
    MqtoolsWarning,
    OrthosymplecticSliceQuivers,
    Quiver,
)
from mqtools.deformation.base import pack_disjoint_quivers


def _build_g2quiver_fig10() -> Quiver:
    """Construct `g2quiver` from `arXiv:2401.08757` Figure 10.

    Consists of a `U(3)-U(3)-U(3)` triangle on nodes `(0, 1, 2)` attached at
    node `0` to a `U(2)-U(1)` tail on nodes `(4, 3)`.

    Returns:
        Quiver: Connected simply-laced unitary quiver with 9 Hasse leaves.
    """
    return Quiver(
        [3, 3, 3, 1, 2],
        [(0, 1, 1), (0, 2, 1), (0, 4, 1), (1, 2, 1), (3, 4, 1)],
    )


def _build_os_eq_2_3_quiver(n_tails: int = 4, n_leaves: int = 1) -> Quiver:
    """Construct the star-shaped `SO(6)` quiver of `arXiv:2412.15202` Eq. (2.3).

    Attaches `n_tails` two-node `USp(2)-SO(2)` legs and `n_leaves` stand-alone
    `USp(2)` leaves to a central `SO(6)` gauge node.

    Args:
        n_tails (int, optional): Number of `USp(2)-SO(2)` tails. Defaults to
            `4`.
        n_leaves (int, optional): Number of stand-alone `USp(2)` leaves.
            Defaults to `1`.

    Returns:
        Quiver: Unframed orthosymplectic star quiver (`graph_type="OS"`).
    """
    nodes: list[str] = ["SO(6)"]
    edges: list[tuple[int, int, int]] = []
    for _ in range(n_tails):
        usp_idx = len(nodes)
        nodes.append("USp(2)")
        so_idx = len(nodes)
        nodes.append("SO(2)")
        edges.append((0, usp_idx, 1))
        edges.append((usp_idx, so_idx, 1))
    for _ in range(n_leaves):
        leaf_idx = len(nodes)
        nodes.append("USp(2)")
        edges.append((0, leaf_idx, 1))
    return Quiver(nodes, edges, graph_type="OS")


def _extract_edge_slices(diagram: HasseDiagram) -> set[str]:
    """Collect all distinct transverse slice labels across a `HasseDiagram`.

    Args:
        diagram (HasseDiagram): Built Hasse diagram to inspect.

    Returns:
        set[str]: Set of slice identifier strings stored on transition edges.
    """
    return {
        slice_label
        for _, _, data in diagram.edges
        for slice_label in data.get("types", [])
    }


class TestUnitaryNslLoopAndHyperedgeDecayFission:
    """Test unitary, NSL, `(p, q)`, loop, and hyperedge decay and fission."""

    def test_public_exports_and_quiver_facade(self) -> None:
        """Verify top-level exports and `Quiver` facade method parity."""
        expected = {
            "DecayAndFission",
            "DecayTransition",
            "decay_and_fission",
            "available_decays",
            "available_fissions",
            "is_quiver_stable",
            "is_isolated_singularity",
            "growth_and_fusion",
        }
        assert expected.issubset(set(mq.__all__))

        q = mq.t_su(3)
        top_decays = mq.available_decays(q)
        fac_decays = q.available_decays()
        assert len(top_decays) == len(fac_decays) == 1
        assert top_decays[0].slice == fac_decays[0].slice == "a2"
        assert mq.available_fissions(q) == q.available_fissions() == []

    def test_t_su_4_framed_and_unframed_chain(self) -> None:
        """Verify `T[SU(4)]` framed and unframed 5-leaf `6->3->2->1->0`."""
        q_framed = mq.t_su(4)
        q_unframed = q_framed.unframe()

        hd_top = mq.decay_and_fission(q_unframed)
        hd_fac = q_framed.decay_and_fission()
        hd_alias = q_framed.decay_fission()
        hd_mode = q_unframed.hasse_diagram(mode="decay_fission")

        assert len(hd_top.nodes) == 5
        assert len(hd_top.edges) == 4
        assert hd_fac.is_isomorphic(hd_top)
        assert hd_alias.is_isomorphic(hd_top)
        assert hd_mode.is_isomorphic(hd_top)

        dims = sorted(
            (int(theory.dim_cb) for theory in hd_top.theories.values()),
            reverse=True,
        )
        assert dims == [6, 3, 2, 1, 0]

        ordered_edges = sorted(
            hd_top.edges,
            key=lambda item: int(hd_top.theories[item[0]].dim_cb),
            reverse=True,
        )
        slices = [data["types"][0] for _, _, data in ordered_edges]
        kinds = [data["kind"] for _, _, data in ordered_edges]
        assert slices == ["a3", "A1", "A1", "A3"]
        assert kinds == ["decay", "decay", "decay", "decay"]

    @pytest.mark.parametrize(
        ("algebra", "expected_slice"),
        [
            ("E6", "e6"),
            ("G2", "g2"),
            ("F4", "f4"),
            ("E8", "e8"),
        ],
    )
    def test_affine_icss_quivers_and_e8_runtime(
        self,
        algebra: str,
        expected_slice: str,
    ) -> None:
        """Verify single-step terminal decay on affine ICSS quivers `< 2.0s`."""
        quiver = mq.affine_dynkin_quiver(algebra)
        t_start = time.perf_counter()
        decays = mq.available_decays(quiver)
        fissions = mq.available_fissions(quiver)
        hd = quiver.decay_and_fission()
        elapsed = time.perf_counter() - t_start

        if algebra == "E8":
            assert elapsed < 2.0

        assert [tr.slice for tr in decays] == [expected_slice]
        assert fissions == []
        assert len(hd.nodes) == 2
        assert len(hd.edges) == 1
        assert decays[0].apply().n == 0

    def test_g2quiver_fig10_emergent_nsl_slices(self) -> None:
        """Verify `arXiv:2401.08757` Fig. 10 `g2quiver` 9-leaf Hasse diagram."""
        g2q = _build_g2quiver_fig10()
        assert g2q.status == "Good"

        hd = mq.decay_and_fission(g2q)
        assert len(hd.nodes) == 9
        assert len(hd.edges) == 10
        assert _extract_edge_slices(hd) == {
            "a2",
            "g2",
            "b3",
            "m",
            "A1",
            "3a2",
            "2a2",
        }
        edge_kinds = {data["kind"] for _, _, data in hd.edges}
        assert edge_kinds == {"decay", "fission"}

    def test_adjoint_loop_u4_sym4_c2(self) -> None:
        """Verify adjoint-loop `U(4)@` (`Sym^4(C^2)`) 5-leaf stratification."""
        q_loop = Quiver([4], [(0, 0, 1)])
        decays = q_loop.available_decays()
        fissions = q_loop.available_fissions()

        assert [tr.slice for tr in decays] == ["m"]
        assert [tr.slice for tr in fissions] == ["A1"]

        hd = q_loop.decay_and_fission()
        assert len(hd.nodes) == 5
        assert len(hd.edges) == 5
        assert _extract_edge_slices(hd) == {"m", "A1", "2A1"}

    def test_trifundamental_hyperedge_quiver_five_quasi_good_leaves(
        self,
    ) -> None:
        """Verify trifundamental `(1)-(2,2,2)` 5-leaf stratification.

        By `arXiv:2504.05373` Definition 1, quasi-good fission/decay factors
        cannot contain free hypermultiplets (`t^(1/2)` terms, i.e. `"Ugly"`
        subquivers such as `(1)-(2,1,2)` whose Coulomb branch has `2*t^(1/2)`).
        Excluding `(1)-(2,1,2)` leaves the exact 5-vertex conical chain
        `[1,2,2,2] --(decay A1)--> [2,2,2] --(fission slice_d2)--> 2*[1,1,1]
        --(decay 2A1)--> [1,1,1] --(decay A1)--> []`.
        """
        q_tri = Quiver(
            [1, 2, 2, 2],
            [(0, 1, 1)],
            hyperedges=[{"nodes": (1, 2, 3), "multiplicity": 2}],
        )
        assert q_tri.status == "Good"
        q_ugly_sub = Quiver(
            [1, 2, 1, 2],
            [(0, 1, 1)],
            hyperedges=[{"nodes": (1, 2, 3), "multiplicity": 2}],
        )
        assert q_ugly_sub.status == "Ugly"

        hd = mq.decay_and_fission(q_tri)
        assert len(hd.nodes) == 5
        assert len(hd.edges) == 4
        assert not any(
            th.is_isomorphic(q_ugly_sub) for th in hd.theories.values()
        )
        ordered = sorted(
            hd.edges,
            key=lambda item: int(hd.theories[item[0]].dim_cb),
            reverse=True,
        )
        assert [(d["kind"], d["types"][0]) for _, _, d in ordered] == [
            ("decay", "A1"),
            ("fission", "slice_d2"),
            ("decay", "2A1"),
            ("decay", "A1"),
        ]
        assert [
            int(hd.theories[u].dim_cb) - int(hd.theories[v].dim_cb)
            for u, v, _ in ordered
        ] == [1, 2, 1, 1]

    def test_decay_transition_properties_and_methods(self) -> None:
        """Verify `DecayTransition` fields, `.apply()`, and `.branches()`."""
        q_loop = Quiver([4], [(0, 0, 1)])
        engine = DecayAndFission(q_loop)
        tr_decay = engine.available_decays()[0]
        tr_fission = engine.available_fissions()[0]

        assert isinstance(tr_decay, DecayTransition)
        assert tr_decay.kind == "decay"
        assert tr_decay.mode == "decay"
        assert tr_decay.slice == "m"
        assert tr_decay.name == "m"
        assert tr_decay.multiplicity == 1
        assert tr_decay.parent.is_isomorphic(q_loop)
        assert len(tr_decay.children) == 1
        assert tr_decay.delta_cb == int(q_loop.dim_cb) - int(
            tr_decay.result.dim_cb
        )
        applied_decay = tr_decay.apply()
        assert applied_decay.is_isomorphic(tr_decay.result)
        decay_branches = tr_decay.branches()
        assert len(decay_branches) == 1
        assert decay_branches[0].is_isomorphic(applied_decay)

        assert tr_fission.kind == "fission"
        assert tr_fission.mode == "fission"
        assert tr_fission.slice == "A1"
        assert tr_fission.name == "A1"
        assert tr_fission.multiplicity == 1
        assert len(tr_fission.children) == 2
        assert tr_fission.delta_cb == 1
        applied_fission = tr_fission.apply()
        assert applied_fission.ncc == 2
        assert applied_fission.is_isomorphic(tr_fission.result)
        fission_branches = tr_fission.branches()
        assert len(fission_branches) == 1
        assert fission_branches[0].is_isomorphic(applied_fission)

        three_a2 = pack_disjoint_quivers(
            [mq.affine_dynkin_quiver("A2") for _ in range(3)]
        )
        mult_tr = mq.available_decays(three_a2)[0]
        assert mult_tr.slice == "3a2"
        assert mult_tr.multiplicity == 3

    def test_engine_validation_and_ugly_controls(self) -> None:
        """Verify input validation, `max_depth`, and `allow_ugly` warnings."""
        with pytest.raises(TypeError, match="Quiver instance"):
            DecayAndFission("1 - 2 - 1")  # type_check: runtime validation
        q_good = mq.t_su(3).unframe()
        with pytest.raises(TypeError, match="allow_ugly must be a bool"):
            DecayAndFission(q_good, allow_ugly=1)  # type_check: non-bool
        with pytest.raises(ValueError, match="max_depth"):
            mq.decay_and_fission(q_good, max_depth=-1)

        hd_d1 = mq.decay_and_fission(mq.t_su(4).unframe(), max_depth=1)
        assert len(hd_d1.nodes) == 2
        assert len(hd_d1.edges) == 1

        q_ugly = Quiver([1, 2], [(0, 1, 3)])
        assert q_ugly.status == "Ugly"
        assert len(mq.available_decays(q_ugly, allow_ugly=True)) == 1
        with pytest.warns(MqtoolsWarning, match="Ugly"):
            blocked = mq.available_decays(q_ugly, allow_ugly=False, warn=True)
        assert blocked == []
        with pytest.raises(ValueError, match="Ugly"):
            mq.decay_and_fission(q_ugly, allow_ugly=False)


class TestIcssQuiverStabilityCriterion:
    """Test `arXiv:2504.05373` Theorem 1 ICSS quiver stability detection."""

    @pytest.mark.parametrize(
        "quiver",
        [
            mq.affine_dynkin_quiver("E8"),
            mq.elementary_slice_quiver("gb_2"),
            mq.elementary_slice_quiver("gc_1"),
            Quiver([2, 2], [(0, 1, (1, 3, 2))]),
            mq.elementary_slice_quiver("gd_3"),
            mq.elementary_slice_quiver("Y(4)"),
            mq.elementary_slice_quiver("J_{2,3}"),
        ],
    )
    def test_stable_icss_benchmarks(self, quiver: Quiver) -> None:
        """Verify `True` stability across affine, NSL, and `(p, q)` slices."""
        assert mq.is_quiver_stable(quiver) is True
        assert mq.is_isolated_singularity(quiver) is True
        assert quiver.is_stable is True
        assert quiver.is_isolated_singularity() is True

    @pytest.mark.parametrize(
        "quiver",
        [
            mq.t_su(3).unframe(),
            mq.t_su(4).unframe(),
            mq.affine_dynkin_quiver("D4", k=2),
            Quiver([], []),
            Quiver([1, 2], [(0, 1, 3)]),
            Quiver(
                [1, 1, 1],
                [(0, 1, 1), (1, 2, 1), (0, 2, 1)],
                free_hypers=1,
            ),
        ],
    )
    def test_unstable_and_degenerate_quivers(self, quiver: Quiver) -> None:
        """Verify `False` stability on multi-leaf, empty, ugly, free hypers."""
        assert mq.is_quiver_stable(quiver) is False
        assert mq.is_isolated_singularity(quiver) is False
        assert quiver.is_stable is False
        assert quiver.is_isolated_singularity() is False

    def test_stability_type_validation(self) -> None:
        """Verify `is_quiver_stable` rejects non-`Quiver` arguments."""
        with pytest.raises(TypeError, match="Quiver"):
            mq.is_quiver_stable(["not", "a", "quiver"])  # runtime check


class TestOrthosymplecticDecayAndFission:
    """Test `arXiv:2412.15202` orthosymplectic decay, fission, collapsing."""

    def test_so6_fractional_balance_rules_1_and_2(self) -> None:
        """Verify `arXiv:2412.15202` `SO(6)` `5/4` and `5/8` balance rules."""
        q_eq23 = _build_os_eq_2_3_quiver(n_tails=4, n_leaves=1)
        assert q_eq23.excess[0] == 0
        assert [(t.kind, t.slice) for t in mq.available_decays(q_eq23)] == [
            ("decay", "A1"),
            ("decay", "A3"),
        ]

        # Decaying the stand-alone USp(2) leaf leaves 4 USp(2)-SO(2) tails:
        # naive integer excess is 4 - 5 = -1 ("Bad"), whereas Rule 1 gives
        # 4*(5/4) - 5 = 0 >= 0 so public decay, fission, and Hasse succeed.
        q_four_tails = _build_os_eq_2_3_quiver(n_tails=4, n_leaves=0)
        assert q_four_tails.excess[0] == -1
        assert [
            (t.kind, t.slice) for t in mq.available_decays(q_four_tails)
        ] == [("decay", "A1")]
        assert [
            (t.kind, t.slice) for t in mq.available_fissions(q_four_tails)
        ] == [("fission", "A1")]
        hd_four = mq.decay_and_fission(q_four_tails)
        assert len(hd_four.nodes) == 4 and len(hd_four.edges) == 3

        # 3 tails + 1 leaf gives b = 3*(5/4) + 5/8 - 5 = -5/8 in (-1, 0): Bad!
        q_frac_bad = _build_os_eq_2_3_quiver(n_tails=3, n_leaves=1)
        with pytest.raises(ValueError, match="Rule 1/2"):
            mq.decay_and_fission(q_frac_bad)

    def test_eq_2_3_uncollapsed_fig_1a_and_collapsed_fig_1b(self) -> None:
        """Reproduce `arXiv:2412.15202` Eq. (2.3) Fig. 1a and Fig. 1b."""
        q_os = _build_os_eq_2_3_quiver(n_tails=4, n_leaves=1)

        raw_engine = DecayAndFission(q_os, collapse_equivalences=False)
        raw_top = raw_engine.available_transitions()
        assert [(tr.kind, tr.slice) for tr in raw_top] == [
            ("decay", "A1"),
            ("decay", "A3"),
            ("decay", "m"),
            ("fission", "m"),
        ]

        # Verify Rule 4a recombination fission so(6) -> usp(2)_OS + u(2)_U
        recomb = [tr for tr in raw_top if tr.kind == "fission"][0]
        frag_os, frag_u = recomb.children
        assert {nd.algebra for nd in frag_os.nodes} == {"USp", "SO"}
        assert {nd.algebra for nd in frag_u.nodes} == {"U"}
        assert frag_os.n == 5
        assert frag_u.n == 6

        hd_fig1a = raw_engine.build_hasse_diagram()
        assert len(hd_fig1a.nodes) == 11

        col_engine = DecayAndFission(q_os, collapse_equivalences=True)
        col_top = col_engine.available_transitions()
        assert [(tr.kind, tr.slice) for tr in col_top] == [
            ("decay", "A1"),
            ("decay", "A3"),
            ("fission", "m"),
        ]

        hd_fig1b = mq.decay_and_fission(q_os, collapse_equivalences=True)
        assert len(hd_fig1b.nodes) == 8
        assert len(hd_fig1b.edges) == 11
        assert _extract_edge_slices(hd_fig1b) == {
            "A1",
            "A3",
            "m",
            "d4",
            "2d4",
        }
        edge_kinds = {data["kind"] for _, _, data in hd_fig1b.edges}
        assert edge_kinds == {"decay", "fission"}


class TestGrowthAndFusionAndPersistence:
    """Test `growth_and_fusion` bootstrap and `.json` / `.mqdb` persistence."""

    def test_single_quiver_upward_growth_reconstructs_t_su_4(self) -> None:
        """Reconstruct `t_su(4).unframe()` bottom-up from `A3` via `growth`."""
        target_t_su_4 = mq.t_su(4).unframe()
        a3_leaf = mq.elementary_slice_quiver("A3")

        step1 = mq.growth_and_fusion([a3_leaf], "A1", max_rank_sum=6)
        assert len(step1) >= 1
        assert all(parent.status == "Good" for parent in step1)

        step2: list[Quiver] = []
        for q1 in step1:
            step2.extend(mq.growth_and_fusion([q1], "A1", max_rank_sum=8))
        assert len(step2) >= 1

        step3: list[Quiver] = []
        for q2 in step2:
            step3.extend(mq.growth_and_fusion([q2], "a3", max_rank_sum=10))
        assert any(q3.is_isomorphic(target_t_su_4) for q3 in step3)

    def test_two_quiver_fusion_a1_and_scaled_a2(self) -> None:
        """Verify two-quiver fusion for `(A1, A1)` and `(2*A2^(1), A2^(1))`."""
        a1 = mq.elementary_slice_quiver("A1")
        expected_a1_pair = pack_disjoint_quivers([a1, a1])
        fused_a1 = mq.growth_and_fusion([a1, a1], "A1", max_rank_sum=6)
        assert len(fused_a1) == 2
        for parent in fused_a1:
            assert parent.status == "Good"
            fissions = parent.available_fissions()
            assert any(
                tr.slice == "A1" and tr.apply().is_isomorphic(expected_a1_pair)
                for tr in fissions
            )

        two_a2 = mq.affine_dynkin_quiver("A2", k=2)
        one_a2 = mq.affine_dynkin_quiver("A2", k=1)
        three_a2 = mq.affine_dynkin_quiver("A2", k=3)
        expected_a2_pair = pack_disjoint_quivers([two_a2, one_a2])

        fused_a2 = mq.growth_and_fusion([two_a2, one_a2], "m", max_rank_sum=12)
        assert any(p.is_isomorphic(three_a2) for p in fused_a2)
        for parent in fused_a2:
            assert parent.status == "Good"
            fissions = parent.available_fissions()
            assert any(
                tr.slice == "m" and tr.apply().is_isomorphic(expected_a2_pair)
                for tr in fissions
            )

    def test_growth_and_fusion_validation(self) -> None:
        """Verify `growth_and_fusion` rejects malformed and OS inputs."""
        a1 = mq.elementary_slice_quiver("A1")
        with pytest.raises(TypeError, match="Sequence of 1 or 2 Quiver"):
            mq.growth_and_fusion("A1", "A1")  # runtime check
        with pytest.raises(ValueError, match="1 quiver"):
            mq.growth_and_fusion([a1, a1, a1], "A1")
        with pytest.raises(ValueError, match="max_rank_sum"):
            mq.growth_and_fusion([a1], "A1", max_rank_sum=0)
        os_q = _build_os_eq_2_3_quiver(n_tails=4, n_leaves=1)
        with pytest.raises(ValueError, match="unitary"):
            mq.growth_and_fusion([os_q], "A1")

    @pytest.mark.parametrize("ext", ["json", "mqdb"])
    def test_save_and_load_round_trip(
        self,
        tmp_path: Path,
        ext: str,
    ) -> None:
        """Verify `.json` and `.mqdb` persistence for transitions & catalogs."""
        # 1. DecayTransition (both decay and fission)
        q_loop = Quiver([4], [(0, 0, 1)])
        tr_decay = mq.available_decays(q_loop)[0]
        tr_fission = mq.available_fissions(q_loop)[0]
        for idx, tr_orig in enumerate((tr_decay, tr_fission)):
            tr_path = tmp_path / f"transition_{idx}.{ext}"
            mq.save(tr_orig, tr_path)
            tr_loaded = mq.load(tr_path)
            assert isinstance(tr_loaded, DecayTransition)
            assert tr_loaded.kind == tr_orig.kind
            assert tr_loaded.slice == tr_orig.slice
            assert tr_loaded.delta_cb == tr_orig.delta_cb
            assert tr_loaded.parent.is_isomorphic(tr_orig.parent)
            assert tr_loaded.apply().is_isomorphic(tr_orig.apply())

        # 2. ElementarySliceQuivers
        esq = mq.elementary_slice_quivers(rank_limit=4, algebra=["A", "D"])
        esq_path = tmp_path / f"elementary_slices.{ext}"
        mq.save(esq, esq_path)
        esq_loaded = mq.load(esq_path)
        assert isinstance(esq_loaded, ElementarySliceQuivers)
        assert esq_loaded.names == esq.names
        assert len(esq.names) >= 5
        assert all(esq_loaded[n].is_isomorphic(esq[n]) for n in esq.names)

        # 3. OrthosymplecticSliceQuivers
        osq = mq.os_slice_quivers(rank_limit=4, framed=False)
        osq_path = tmp_path / f"os_slices.{ext}"
        mq.save(osq, osq_path)
        osq_loaded = mq.load(osq_path)
        assert isinstance(osq_loaded, OrthosymplecticSliceQuivers)
        assert osq_loaded.names == osq.names
        assert len(osq.names) >= 8
        assert all(
            osq_loaded[n].is_isomorphic(osq[n])
            and osq_loaded[n].graph_type == "OS"
            for n in osq.names
        )

        # 4. Decorated Quiver
        dec_q = Quiver.from_string("1 - 2 - 1").set_decoration(
            [0, 2],
            label="dec_alpha",
            color="blue",
        )
        dec_path = tmp_path / f"decorated_quiver.{ext}"
        mq.save(dec_q, dec_path)
        dec_loaded = mq.load(dec_path)
        assert isinstance(dec_loaded, Quiver)
        assert dec_loaded.is_isomorphic(dec_q)
        assert dec_loaded.decorations == dec_q.decorations
        assert dec_loaded.decoration_groups == dec_q.decoration_groups
