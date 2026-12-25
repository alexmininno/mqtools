"""Tests for nilpotent orbits, partitions, closures, and Spaltenstein duals."""

from __future__ import annotations

from typing import Any

import pytest

import mqtools as mq


def _centralizer_dim_from_label(f_label: str) -> int:
    """Compute complex Lie algebra dimension from a Bala--Carter `f` string.

    Args:
        f_label (str): Reductive centralizer Lie algebra label (e.g. `"B3+U1"`).

    Returns:
        int: Total complex dimension of the reductive centralizer algebra.
    """
    if f_label in ("-", "", "0"):
        return 0
    total = 0
    for tok in f_label.split("+"):
        t = tok.strip()
        if t == "U1":
            total += 1
        else:
            total += mq.dim_of(t)
    return total


class TestExceptionalOrbitsAndBalaCarter:
    """Verify exceptional nilpotent orbit catalogs, closures, and duals."""

    def test_exceptional_orbits_table_and_catalog_excluding_zero(self) -> None:
        """Verify `EXCEPTIONAL_ORBITS` counts and `get_exceptional_orbits`."""
        expected_totals = {"G2": 5, "F4": 16, "E6": 21, "E7": 45, "E8": 70}
        total = 0
        for alg, exp_cnt in expected_totals.items():
            table = mq.EXCEPTIONAL_ORBITS[alg]
            assert len(table) == exp_cnt
            for info in table.values():
                assert {"dim", "d", "f"} <= set(info.keys())
            total += len(table)
        assert total == 157

        exc_doc = mq.NilpotentOrbitCatalog.get_exceptional_orbits.__doc__ or ""
        assert "excluding the trivial `'0'` orbit" in " ".join(exc_doc.split())
        exc_map = mq.NilpotentOrbitCatalog.get_exceptional_orbits()
        assert "0" not in exc_map["G2"]
        assert sum(len(v) for v in exc_map.values()) == 152

    def test_e6_d5a1_and_a5_weighted_dynkin_diagrams(self) -> None:
        """Verify `D5(a1)` and `A5` in `E6` carry Bourbaki characteristics."""
        orb_d5a1 = mq.get_nilpotent_orbit("E6", "D5(a1)")
        orb_a5 = mq.get_nilpotent_orbit("E6", "A5")

        assert orb_d5a1.weighted_dynkin == [1, 2, 1, 0, 1, 1]
        assert orb_d5a1.centralizer == "U1"
        adj_d5a1 = orb_d5a1.branch_sl2_adjoint()
        assert adj_d5a1.get((0,), 0) == 1
        assert orb_d5a1.dim_from_branching() == 64

        assert orb_a5.weighted_dynkin == [2, 1, 1, 0, 1, 2]
        assert orb_a5.centralizer == "A1"
        adj_a5 = orb_a5.branch_sl2_adjoint()
        assert adj_a5.get((0,), 0) == 3
        assert adj_a5.get((10,), 0) == 1
        assert orb_a5.dim_from_branching() == 64

    def test_all_157_exceptional_reductive_centralizer_dimensions(self) -> None:
        """Verify `dim(f) == m_0` across all 157 exceptional orbits."""
        expected_labels = {
            ("F4", "~A1"): "A3",
            ("F4", "A1+~A1"): "A1+A1",
            ("F4", "B2"): "A1+A1",
            ("E6", "2A1"): "B3+U1",
            ("E6", "3A1"): "A2+A1",
            ("E6", "2A2+A1"): "A1",
            ("E6", "D5"): "U1",
        }
        for (alg, lbl), exp_f in expected_labels.items():
            assert mq.get_nilpotent_orbit(alg, lbl).centralizer == exp_f

        total_checked = 0
        for alg in ("G2", "F4", "E6", "E7", "E8"):
            for orb in mq.nilpotent_orbits(alg):
                m0 = orb.branch_sl2_adjoint().get((0,), 0)
                dim_f = _centralizer_dim_from_label(orb.centralizer)
                assert dim_f == m0, (
                    f"{alg} {orb.label}: f={orb.centralizer} "
                    f"(dim={dim_f}) != m0={m0}"
                )
                total_checked += 1
        assert total_checked == 157

    def test_lusztig_spaltenstein_special_exceptional_orbits(self) -> None:
        """Verify Lusztig--Spaltenstein special and non-special orbit sets."""
        expected_counts = {
            "G2": (3, 2, 5),
            "F4": (11, 5, 16),
            "E6": (17, 4, 21),
            "E7": (35, 10, 45),
            "E8": (46, 24, 70),
        }
        for alg, (exp_spec, exp_nonspec, exp_tot) in expected_counts.items():
            orbs = mq.nilpotent_orbits(alg)
            assert len(orbs) == exp_tot
            n_spec = sum(1 for o in orbs if o.is_special)
            n_nonspec = sum(1 for o in orbs if not o.is_special)
            assert (n_spec, n_nonspec) == (exp_spec, exp_nonspec)

        for alg, lbl in [
            ("F4", "~A1"),
            ("E7", "A2+2A1"),
            ("E7", "A3+A2"),
            ("E7", "D4(a1)+A1"),
            ("E8", "A2+2A1"),
            ("E8", "A4+A2+A1"),
            ("E8", "D4(a1)+A1"),
        ]:
            assert mq.get_nilpotent_orbit(alg, lbl).is_special is True

        for alg, lbl in [
            ("G2", "A1"),
            ("F4", "A1"),
            ("F4", "B2"),
            ("E6", "A5"),
            ("E7", "(3A1)'"),
            ("E7", "D6"),
            ("E8", "D7"),
            ("E8", "E7"),
        ]:
            assert mq.get_nilpotent_orbit(alg, lbl).is_special is False

    def test_e8_closure_hasse_diagram_and_dominance_chains(self) -> None:
        """Verify `E8` closure poset has 100 covering edges and exact chains."""
        dag_e8 = mq.NilpotentOrbitCatalog.closure_hasse_diagram("E8")
        assert dag_e8.number_of_nodes() == 70
        assert dag_e8.number_of_edges() == 100

        non_dominating_pairs = [
            ("E8", "E7(a1)", "D7"),
            ("E8", "E7(a3)", "A7"),
            ("E8", "E6(a1)", "A6+A1"),
            ("E8", "E6(a3)", "A4+A2+A1"),
            ("E8", "D5(a1)", "2A3"),
            ("E8", "D7", "E7(a2)"),
            ("E8", "E6+A1", "E7(a3)"),
            ("E8", "D6(a2)", "E6(a3)"),
            ("E8", "A5+A1", "D4+A2"),
        ]
        dags = {"E8": dag_e8}
        orbs_by_alg = {
            "E8": {o.label: o for o in mq.nilpotent_orbits("E8")},
        }
        for alg, u_lbl, v_lbl in non_dominating_pairs:
            assert not dags[alg].has_edge(u_lbl, v_lbl)
            assert (
                orbs_by_alg[alg][u_lbl].dominates(orbs_by_alg[alg][v_lbl])
                is False
            )

        e8_by_lbl = orbs_by_alg["E8"]

        valid_chains = [
            ("E7(a1)", "E8(b5)", "E7(a2)"),
            ("E7(a3)", "E6(a1)+A1", "D7(a2)"),
            ("E6(a1)", "E7(a4)", "A6"),
            ("E6(a3)", "A5", "A4+A2"),
            ("D5(a1)", "A4+A1", "D4(a1)+A2"),
        ]
        for top_l, mid_l, bot_l in valid_chains:
            assert e8_by_lbl[top_l].dominates(e8_by_lbl[mid_l]) is True
            assert e8_by_lbl[mid_l].dominates(e8_by_lbl[bot_l]) is True
            assert e8_by_lbl[top_l].dominates(e8_by_lbl[bot_l]) is True

    def test_exceptional_spaltenstein_duals_and_sl_closure_slices(self) -> None:
        """Verify exceptional `spaltenstein_dual()` and `A_r` slice labels."""
        for alg in ("G2", "F4", "E6", "E7", "E8"):
            orbs = mq.nilpotent_orbits(alg)
            for o in orbs:
                d1 = o.spaltenstein_dual()
                d2 = d1.spaltenstein_dual()
                d3 = d2.spaltenstein_dual()
                assert d1.algebra == alg
                assert d1.is_special is True
                assert d3.label == d1.label
                assert (d2.label == o.label) == o.is_special

            for o1 in orbs:
                for o2 in orbs:
                    if o1.dominates(o2):
                        assert o2.spaltenstein_dual().dominates(
                            o1.spaltenstein_dual()
                        ), (
                            f"{alg}: {o1.label} >= {o2.label} "
                            "violated order reversal"
                        )

        dag_a3 = mq.NilpotentOrbitCatalog.closure_hasse_diagram("A3")
        a3_slices = {
            (u, v): d["slice"] for u, v, d in dag_a3.edges(data=True)
        }
        assert a3_slices == {
            ("[4]", "[3, 1]"): "A3",
            ("[3, 1]", "[2, 2]"): "A1^(1)",
            ("[2, 2]", "[2, 1, 1]"): "A1^(1)",
            ("[2, 1, 1]", "[1, 1, 1, 1]"): "A3^(1)",
        }


class TestAdjointAndBranchingDimensions:
    """Verify adjoint highest weights, orbit dimensions, and sl(2) branching."""

    def test_d3_adjoint_highest_weight_and_dimension(self) -> None:
        """Ensure D3 = SO(6) adjoint weight is (0, 1, 1) of dimension 15."""
        hw_b = mq.adjoint_highest_weight("D3", slansky=False)
        hw_s = mq.adjoint_highest_weight("D3", slansky=True)
        assert hw_b == (0, 1, 1)
        assert hw_s == (0, 1, 1)
        assert mq.weyl_dimension("D3", hw_b) == 15
        assert mq.weyl_dimension("SO(6)", hw_s, slansky=True) == 15

    @pytest.mark.parametrize("algebra", ["SU(4)", "SO(6)", "SO(7)", "USp(4)"])
    def test_classical_dim_equals_dim_from_branching(
        self, algebra: str
    ) -> None:
        """Verify partition dimension matches Jacobson--Morozov branching.

        Args:
            algebra (str): Classical Lie algebra identifier under test.
        """
        orbs = mq.nilpotent_orbits(algebra)
        assert len(orbs) >= 4
        for orb in orbs:
            assert orb.dim == orb.dim_from_branching(slansky=False)
            assert orb.dim == orb.dim_from_branching(slansky=True)
            assert orb.centralizer_dim == sum(
                orb.branch_sl2_adjoint().values()
            )
            assert orb.dim % 2 == 0 and orb.quaternionic_dim == orb.dim // 2

    def test_classical_dimension_helpers_and_partition_enumeration(
        self,
    ) -> None:
        """Verify `get_classical_partitions`, `dim_su`, `dim_so`, `dim_usp`."""
        parts_4 = mq.NilpotentOrbitCatalog.get_classical_partitions(4)
        assert parts_4 == [[4], [3, 1], [2, 2], [2, 1, 1], [1, 1, 1, 1]]
        assert mq.dim_su([3, 1]) == 10
        assert mq.dim_so([3, 1, 1, 1]) == 8
        assert mq.dim_usp([2, 2]) == 6

    def test_exceptional_dim_from_branching_bourbaki_and_slansky(self) -> None:
        """Verify exceptional orbit dimensions agree with sl(2) branching."""
        for label in ("0", "A1", "2A1", "A2", "D4(a1)", "E6"):
            orb = mq.get_nilpotent_orbit("E6", label)
            assert orb.dim == orb.dim_from_branching(slansky=False)
            assert orb.dim == orb.dim_from_branching(slansky=True)

    def test_reductive_vs_full_centralizer_dimension(self) -> None:
        """Verify `.centralizer` (`f`) differs from full `.centralizer_dim`."""
        orb_sub = mq.get_nilpotent_orbit("A3", [3, 1])
        assert orb_sub.centralizer == "U1"
        assert orb_sub.branch_sl2_adjoint().get((0,), 0) == 1
        assert orb_sub.centralizer_dim == 5


class TestVeryEvenSpinorOrbitsAndD4Triality:
    """Verify very-even D_{2k} spinor orbit splitting and D4 triality."""

    def test_d2_and_d4_orbit_counts_and_spinor_labels(self) -> None:
        """Ensure SO(4) has 4 orbits and SO(8) has 12 orbits with ^I/^II."""
        orbs_d2 = mq.nilpotent_orbits("SO(4)")
        assert len(orbs_d2) == 4
        assert orbs_d2.labels == [
            "[3, 1]",
            "[2, 2]^I",
            "[2, 2]^II",
            "[1, 1, 1, 1]",
        ]

        orbs_d4 = mq.nilpotent_orbits("SO(8)")
        assert len(orbs_d4) == 12
        assert "[4, 4]^I" in orbs_d4
        assert "[4, 4]^II" in orbs_d4
        assert "[2, 2, 2, 2]^I" in orbs_d4
        assert "[2, 2, 2, 2]^II" in orbs_d4

    def test_spinor_weighted_dynkin_and_equality_semantics(self) -> None:
        """Verify spinor weighted Dynkin diagrams and equality comparisons."""
        d_i = mq.classical_partition_to_weighted_dynkin(
            "D", [4, 4], spinor="I"
        )
        d_ii = mq.classical_partition_to_weighted_dynkin(
            "D", [4, 4], spinor="II"
        )
        assert d_i == [0, 2, 2, 0]
        assert d_ii == [0, 2, 0, 2]

        with pytest.raises(ValueError, match="spinor"):
            mq.classical_partition_to_weighted_dynkin(
                "D", [4, 4], spinor="III"
            )

        orb_default = mq.get_nilpotent_orbit("SO(8)", [4, 4])
        orb_i = mq.get_nilpotent_orbit("SO(8)", "[4, 4]^I")
        orb_ii = mq.get_nilpotent_orbit("SO(8)", "[4, 4]^II")

        assert orb_default == orb_i
        assert orb_i != orb_ii
        assert orb_i.partition == [4, 4]
        assert orb_ii.partition == [4, 4]
        assert orb_i.label == "[4, 4]^I"
        assert orb_ii.label == "[4, 4]^II"
        assert orb_i.label != "[4, 4]^II"

    def test_d4_triality_permuting_vector_and_chiral_spinors(self) -> None:
        """Verify 8_v, 8_s, 8_c permute across the dim_C = 20 D4 triplet."""
        triplet = mq.identify_nilpotent_orbit("SO(8)", 20)
        assert triplet.labels == ["[5, 1, 1, 1]", "[4, 4]^I", "[4, 4]^II"]

        w_v, w_s, w_c = (1, 0, 0, 0), (0, 0, 1, 0), (0, 0, 0, 1)
        b_vec = triplet["[5, 1, 1, 1]"]
        b_sp1 = triplet["[4, 4]^I"]
        b_sp2 = triplet["[4, 4]^II"]

        assert dict(b_vec.branch_sl2_irrep(w_v)) == {(4,): 1, (0,): 3}
        assert dict(b_vec.branch_sl2_irrep(w_s)) == {(3,): 2}
        assert dict(b_vec.branch_sl2_irrep(w_c)) == {(3,): 2}

        assert dict(b_sp1.branch_sl2_irrep(w_v)) == {(3,): 2}
        assert dict(b_sp1.branch_sl2_irrep(w_s)) == {(4,): 1, (0,): 3}
        assert dict(b_sp1.branch_sl2_irrep(w_c)) == {(3,): 2}

        assert dict(b_sp2.branch_sl2_irrep(w_v)) == {(3,): 2}
        assert dict(b_sp2.branch_sl2_irrep(w_s)) == {(3,): 2}
        assert dict(b_sp2.branch_sl2_irrep(w_c)) == {(4,): 1, (0,): 3}

    def test_nilpotent_orbit_hash_strict_eq_and_very_even_lookup(self) -> None:
        """Verify hashable `NilpotentOrbit`, strict `__eq__`, D_{2k} lookup."""
        a2_orbs = mq.nilpotent_orbits("A2")
        assert len(set(a2_orbs)) == len(a2_orbs) == 3

        o_a2 = mq.get_nilpotent_orbit("A2", [2, 1])
        assert o_a2 == mq.get_nilpotent_orbit("SU(3)", "[2, 1]")
        assert (o_a2 == "[2, 1]") is False
        assert (o_a2 == [2, 1]) is False
        assert a2_orbs["[2, 1]"] == o_a2
        assert a2_orbs[[2, 1]] == o_a2
        assert "[2, 1]" in a2_orbs
        assert [2, 1] in a2_orbs

        d4_orbs = mq.nilpotent_orbits("D4")
        o1 = mq.get_nilpotent_orbit("D4", [4, 4], spinor="I")
        o2 = mq.get_nilpotent_orbit("D4", [4, 4], spinor="II")
        assert o1 != o2
        assert len({o1, o2}) == 2
        assert d4_orbs["[4, 4]^I"] == o1
        assert d4_orbs["[4, 4]^II"] == o2

        with pytest.raises(ValueError, match="spinor-split"):
            _ = d4_orbs["[4, 4]"]
        with pytest.raises(ValueError, match="spinor-split"):
            _ = d4_orbs[[4, 4]]


class TestClassicalCentralizersSpecialnessAndSpaltensteinDuality:
    """Verify classical reductive centralizers, specialness, and dual maps."""

    def test_classical_reductive_centralizers(self) -> None:
        """Verify Collingwood--McGovern reductive centralizers on A, B, C, D."""
        su4 = mq.nilpotent_orbits("SU(4)")
        assert su4["[1, 1, 1, 1]"].centralizer == "A3"
        assert su4["[2, 1, 1]"].centralizer == "A1+U1"
        assert su4["[2, 2]"].centralizer == "A1"
        assert su4["[3, 1]"].centralizer == "U1"
        assert su4["[4]"].centralizer == "-"

        so8 = mq.nilpotent_orbits("SO(8)")
        assert so8.zero.centralizer == "D4"
        assert so8.minimal.centralizer == "A1+A1+A1"
        assert so8["[3, 1, 1, 1, 1, 1]"].centralizer == "B2"
        assert so8["[2, 2, 2, 2]^I"].centralizer == "C2"
        assert so8["[2, 2, 2, 2]^II"].centralizer == "C2"
        assert so8["[4, 4]^I"].centralizer == "A1"
        assert so8["[4, 4]^II"].centralizer == "A1"
        assert so8.principal.centralizer == "-"

        usp6 = mq.nilpotent_orbits("USp(6)")
        assert usp6.zero.centralizer == "C3"
        assert usp6.minimal.centralizer == "C2"
        assert usp6["[2, 2, 1, 1]"].centralizer == "A1+U1"
        assert usp6["[2, 2, 2]"].centralizer == "A1"
        assert usp6.principal.centralizer == "-"

    def test_is_even_and_is_special_classical(self) -> None:
        """Verify evenness and specialness on classical symplectic and SO."""
        c2 = mq.nilpotent_orbits("USp(4)")
        assert [o.is_special for o in c2] == [True, True, False, True]
        assert c2["[2, 1, 1]"].is_special is False
        assert c2["[2, 1, 1]"].is_even is False
        assert c2["[2, 2]"].is_even is True

        so8 = mq.nilpotent_orbits("SO(8)")
        non_special_d4 = [o.label for o in so8 if not o.is_special]
        assert non_special_d4 == ["[3, 2, 2, 1]"]

    def test_orbit_spaltenstein_dual_and_spinor_parity(self) -> None:
        """Verify `NilpotentOrbit.spaltenstein_dual` across D_{4m}/D_{4m+2}."""
        c2_non_spec = mq.get_nilpotent_orbit("USp(4)", [2, 1, 1])
        b2_dual = c2_non_spec.spaltenstein_dual()
        assert b2_dual.algebra == "B2"
        assert b2_dual.partition == [3, 1, 1]
        assert b2_dual.spaltenstein_dual().partition == [2, 2]

        # D4 (rank 4 even) preserves I and II under Spaltenstein duality
        d4_i = mq.get_nilpotent_orbit("SO(8)", "[4, 4]^I")
        d4_ii = mq.get_nilpotent_orbit("SO(8)", "[4, 4]^II")
        assert d4_i.spaltenstein_dual().label == "[2, 2, 2, 2]^I"
        assert d4_ii.spaltenstein_dual().label == "[2, 2, 2, 2]^II"

        # D2 (rank 2 odd) swaps I <-> II under Spaltenstein duality
        d2_i = mq.get_nilpotent_orbit("SO(4)", "[2, 2]^I")
        d2_ii = mq.get_nilpotent_orbit("SO(4)", "[2, 2]^II")
        assert d2_i.spaltenstein_dual().label == "[2, 2]^II"
        assert d2_ii.spaltenstein_dual().label == "[2, 2]^I"

        assert (
            mq.get_nilpotent_orbit("E6", "A2").spaltenstein_dual().label
            == "E6(a3)"
        )

    def test_classical_spaltenstein_duality_and_usp_prime_shifted_map(
        self,
    ) -> None:
        """Verify classical `d_BV` idempotency and `USp'(2n) -> USp(2n)` map."""
        expected_dual_n = {"A": 5, "B": 6, "C": 7, "D": 8}
        for fam, dual_fam, n_val in [
            ("A", "A", 5),
            ("B", "C", 7),
            ("C", "B", 6),
            ("D", "D", 8),
        ]:
            parts = mq.get_partitions(n_val, fam)
            assert len(parts) >= 7
            for p in parts:
                d1 = mq.spaltenstein_dual(p, fam)
                assert sum(d1) == expected_dual_n[fam]
                assert mq.is_partition(d1, dual_fam)
                d2 = mq.spaltenstein_dual(d1, dual_fam)
                d3 = mq.spaltenstein_dual(d2, fam)
                assert d3 == d1

        assert mq.spaltenstein_dual([1, 1, 1, 1], "USp_prime") == [4]
        assert (
            mq.spaltenstein_dual(
                mq.collapse_partition([1, 1, 1, 1, 1], "B"), "B"
            )
            == [4]
        )
        assert mq.spaltenstein_dual((2, 1, 1), "USp_prime") == [4]
        assert mq.spaltenstein_dual((2, 2), "USp'(4)") == [2, 2]


class TestNilpotentOrbitListOrderingAndIdentification:
    """Verify `NilpotentOrbitList` ordering, accessors, and identification."""

    def test_orbit_list_indexing_contains_and_extremal_properties(self) -> None:
        """Verify string/partition indexing, membership, and zero..regular."""
        orbs = mq.nilpotent_orbits("E6")
        assert orbs.zero.label == "0"
        assert orbs.minimal.label == "A1"
        assert orbs.subregular.label == "E6(a1)"
        assert orbs.principal.label == "E6"
        assert orbs.regular == orbs.principal
        assert orbs["2A2"].dim == 48
        assert "2A2" in orbs
        assert "A9" not in orbs
        assert orbs.by_dim(60).labels == ["A4", "D4"]

        with pytest.raises(KeyError, match="NON_EXISTENT"):
            _ = orbs["NON_EXISTENT"]

        su4 = mq.nilpotent_orbits("SU(4)")
        assert su4[[2, 1, 1]].dim == 6
        assert su4[(2, 1, 1)].dim == 6
        assert [2, 1, 1] in su4
        assert (2, 1, 1) in su4
        assert [5] not in su4

    def test_orbit_ordering_classical_vs_exceptional(self) -> None:
        """Verify classical rev-lex partition and exceptional dim order."""
        g2_dims = [o.dim for o in mq.nilpotent_orbits("G2")]
        assert g2_dims == sorted(g2_dims)
        a6_parts = [o.partition for o in mq.nilpotent_orbits("A6")]
        assert a6_parts == sorted(a6_parts, reverse=True)

    def test_identify_nilpotent_orbit_and_identify_classical_aliases(
        self,
    ) -> None:
        """Verify unified orbit identification across all algebra aliases."""
        assert "identify_nilpotent_orbit" in mq.__all__
        assert mq.identify_nilpotent_orbit("E6", 0).labels == ["0"]
        assert mq.identify_nilpotent_orbit("E6", 60).labels == ["A4", "D4"]
        assert mq.identify_nilpotent_orbit("USp'(4)", 4).labels == [
            "[2, 1, 1]"
        ]
        assert mq.identify_nilpotent_orbit("O(6)", 6).labels == [
            "[2, 2, 1, 1]"
        ]
        assert mq.identify_nilpotent_orbit("SO_odd", 4, n=5).labels == [
            "[2, 2, 1]"
        ]
        assert mq.identify_classical("SO_odd", 5, 4).labels == ["[2, 2, 1]"]
        assert mq.identify_classical("SO_even", 6, 6).labels == [
            "[2, 2, 1, 1]"
        ]
        assert mq.identify_classical("USp_prime", 4, 6).labels == ["[2, 2]"]

    def test_catalog_invalid_algebra_rejection(self) -> None:
        """Verify public catalog rejects unknown Lie algebra identifiers."""
        with pytest.raises(ValueError, match="Unknown Lie algebra"):
            mq.nilpotent_orbits("Z1")
        with pytest.raises(ValueError, match="Unknown Lie algebra"):
            mq.get_nilpotent_orbit("Z1", [1, 1])


class TestPartitionsCollapseDominanceAndValidation:
    """Verify partition dominance, `get_partitions`, `collapse_partition`."""

    def test_dominates_partition_partial_order(self) -> None:
        """Verify dominance, strict dominance, and incomparable partitions."""
        assert "dominates_partition" in mq.__all__
        assert mq.dominates_partition([3, 1], [3, 1], strict=False)
        assert not mq.dominates_partition([3, 1], [3, 1], strict=True)
        assert mq.dominates_partition((4, 1, 1), (3, 2, 1), strict=True)
        assert not mq.dominates_partition([3, 2, 1], [4, 1, 1])
        assert not mq.dominates_partition([3, 3], [4, 1, 1])
        assert not mq.dominates_partition([4, 1, 1], [3, 3])
        assert not mq.dominates_partition([4], [3])

    def test_get_partitions_collapse_and_input_validation(self) -> None:
        """Verify `get_partitions`, `collapse_partition`, and type guards."""
        assert mq.get_partitions("SO(6)") == mq.get_partitions(6, "SO")
        assert mq.get_partitions("USp'(4)") == mq.get_partitions(4, "C")
        assert mq.get_partitions("B2") == mq.get_partitions(5, "B")
        assert mq.get_partitions("SU(4)") == mq.get_partitions(4, "A")
        assert mq.get_partitions("U(4)") == mq.get_partitions("SU(4)")
        assert mq.get_partitions(4, "U") == mq.get_partitions(4, "SU")

        assert mq.is_partition((2, 2, 1, 1), "O(6)")
        assert mq.collapse_partition((4, 2), "SO(6)") == [3, 3]

        for bad_str, pat in (
            ("SO(2)", "requires N >= 3"),
            ("O(2)", "requires N >= 3"),
            ("SO(1)", "requires N >= 3"),
            ("D1", "requires rank >= 2"),
            ("B0", "rank in 'B0' must be >= 1"),
            ("USp(5)", "even dimension"),
            ("SU(1)", "requires N >= 2"),
        ):
            with pytest.raises(ValueError, match=pat):
                mq.get_partitions(bad_str)

        for bad_n, bad_alg, pat in (
            (5, "SO_even", "even n >= 4"),
            (5, "USp", "even n >= 2"),
            (5, "USp_prime", "even n >= 2"),
            (2, "SO", "even n >= 4"),
            (2, "SO_even", "even n >= 4"),
            (4, "SO_odd", "odd n >= 3"),
        ):
            with pytest.raises(ValueError, match=pat):
                mq.get_partitions(bad_n, bad_alg)

        bad_part_str: Any = "31"
        with pytest.raises(TypeError, match="sequence of non-negative"):
            mq.dual_partition(bad_part_str)
        with pytest.raises(TypeError, match="elements must be integers"):
            mq.dual_partition([True, False])
        with pytest.raises(ValueError, match="non-negative"):
            mq.dual_partition([-2, -1])
        assert mq.dual_partition([3, 1, 0]) == [2, 1, 1]


class TestOrbitEdgeCasesWeightedDynkinAndClosures:
    """Verify weighted Dynkin characteristics, Hasse subgraphs, and guards."""

    def test_orbit_algebra_canonicalization_and_classical_resolution(
        self,
    ) -> None:
        """Verify `C'(2N)`/`USp'(2N)` aliases, `SO_even(4)`, and errors."""
        assert mq.nilpotent_orbits("C'(2)").algebra == "C1"
        assert mq.nilpotent_orbits("C_prime(4)").algebra == "C2"
        assert mq.identify_classical("SO_even", 4, 2).labels == [
            "[2, 2]^I",
            "[2, 2]^II",
        ]
        assert mq.identify_classical("SO_even", 4, 4).labels == ["[3, 1]"]
        assert mq.classical_partition_to_weighted_dynkin("D", [3, 1]) == [2, 2]
        assert mq.classical_partition_to_weighted_dynkin(
            mq.RootSpace("A2"), [2, 1]
        ) == [1, 1]

        for bad_spec in ("USp'(0)", "Sp_prime(0)", "USp'(3)", "Sp'(5)"):
            with pytest.raises(ValueError, match="even dimension"):
                mq.nilpotent_orbits(bad_spec)

        for bad_series, bad_n, pat in (
            ("C", 0, "positive integer"),
            ("A", 0, "positive integer"),
            ("D", 2, "even partition sum >= 4"),
            ("D", 5, "even partition sum >= 4"),
            ("B", 4, "odd partition sum >= 3"),
            ("C", 3, "even partition sum >= 2"),
            ("SO", 2, "partition sum >= 3"),
        ):
            with pytest.raises(ValueError, match=pat):
                mq.identify_classical(bad_series, bad_n, 0)

        for alg_tok in ("A", "A2"):
            with pytest.raises(
                ValueError, match="non-empty list of positive integers"
            ):
                mq.classical_partition_to_weighted_dynkin(alg_tok, [])
            bad_part_items: Any = [1, "2"]
            with pytest.raises(
                ValueError, match="all parts must be positive integers"
            ):
                mq.classical_partition_to_weighted_dynkin(
                    alg_tok, bad_part_items
                )
        with pytest.raises(ValueError, match="not a classical Lie algebra"):
            mq.classical_partition_to_weighted_dynkin("E6", [2, 1])

    def test_classical_weighted_dynkin_characteristics_and_catalog_helpers(
        self,
    ) -> None:
        """Verify classical `d_i in {0, 1, 2}` and Slansky catalog helpers."""
        assert mq.classical_partition_to_weighted_dynkin("A3", [4]) == [
            2,
            2,
            2,
        ]
        assert mq.classical_partition_to_weighted_dynkin("A3", [3, 1]) == [
            2,
            0,
            2,
        ]
        assert mq.classical_partition_to_weighted_dynkin("A3", [2, 2]) == [
            0,
            2,
            0,
        ]
        assert mq.classical_partition_to_weighted_dynkin("C3", [4, 2]) == [
            2,
            0,
            2,
        ]
        assert mq.classical_partition_to_weighted_dynkin(
            "C3", [2, 2, 1, 1]
        ) == [
            0,
            1,
            0,
        ]
        assert mq.classical_partition_to_weighted_dynkin("B3", [5, 1, 1]) == [
            2,
            2,
            0,
        ]

        for alg in ("SU(4)", "SO(5)", "SO(7)", "USp(6)", "SO(8)"):
            orbs = mq.nilpotent_orbits(alg)
            assert orbs.zero.dim == 0
            for orb in orbs:
                assert all(x in (0, 1, 2) for x in orb.weighted_dynkin)

        assert len(mq.nilpotent_orbits("SO(5)")) == 4
        assert mq.nilpotent_orbits("SO(7)").zero.partition == [1] * 7

        assert mq.NilpotentOrbitCatalog.identify_exceptional("E6", 60) == [
            "A4",
            "D4",
        ]
        assert mq.NilpotentOrbitCatalog.identify_exceptional("E6", 999) == []
        assert mq.NilpotentOrbitCatalog.weighted_dynkin_diagram(
            "E6", "A1", slansky=False
        ) == [0, 1, 0, 0, 0, 0]
        assert mq.NilpotentOrbitCatalog.weighted_dynkin_diagram(
            "E6", "A1", slansky=True
        ) == [0, 0, 0, 0, 0, 1]
        p_b = mq.NilpotentOrbitCatalog.sl2_projection_matrix(
            "E6", "A1", slansky=False
        )
        p_s = mq.NilpotentOrbitCatalog.sl2_projection_matrix(
            "E6", "A1", slansky=True
        )
        assert p_b.shape == (1, 6) and p_s.shape == (1, 6)
        assert not (p_b == p_s).all()
        br_27 = mq.NilpotentOrbitCatalog.branch_sl2_irrep(
            "E6", "A1", (1, 0, 0, 0, 0, 0), slansky=False
        )
        assert br_27.dim == 27

        orb_a1 = mq.get_nilpotent_orbit("E6", "A1")
        assert mq.NilpotentOrbitCatalog.get_orbit("E6", orb_a1) is orb_a1
        with pytest.raises(KeyError, match="NON_EXISTENT"):
            mq.NilpotentOrbitCatalog.get_orbit("E6", "NON_EXISTENT")

    def test_spinor_int_bool_validation_and_centralizer_ordering(self) -> None:
        """Verify integer/boolean spinor selectors and centralizer sorting."""
        o_1 = mq.get_nilpotent_orbit("D4", [4, 4], spinor=1)
        o_2 = mq.get_nilpotent_orbit("D4", [4, 4], spinor=2)
        assert o_1.label == "[4, 4]^I" and o_1.spinor == "I"
        assert o_2.label == "[4, 4]^II" and o_2.spinor == "II"
        assert (
            mq.get_nilpotent_orbit("D4", "[4, 4]^II", spinor="II").label
            == "[4, 4]^II"
        )
        assert (
            mq.get_nilpotent_orbit("D4", "[4, 4]_2", spinor=2).label
            == "[4, 4]^II"
        )

        assert mq.get_nilpotent_orbit("E6", "A1").spinor is None
        assert mq.get_nilpotent_orbit("D4", [5, 1, 1, 1]).spinor is None
        custom_ii = mq.NilpotentOrbit(
            "D4", "[4, 4]", 20, [0, 2, 0, 2], spinor="II"
        )
        assert custom_ii.spinor == "II"

        bad_spinors: tuple[Any, ...] = (True, False, 0, 3)
        for bad_sp in bad_spinors:
            with pytest.raises(ValueError, match="Invalid spinor orbit label"):
                mq.get_nilpotent_orbit("D4", [4, 4], spinor=bad_sp)

        with pytest.raises(ValueError, match="Conflicting spinor"):
            mq.get_nilpotent_orbit("D4", "[4, 4]^I", spinor="II")
        with pytest.raises(ValueError, match="integer partition"):
            mq.get_nilpotent_orbit("A2", "not_a_partition")
        bad_label_int: Any = 123
        with pytest.raises(ValueError, match="integer partition"):
            mq.get_nilpotent_orbit("A2", bad_label_int)

        # Non-abelian centralizer factors sorted by descending dimension
        assert (
            mq.get_nilpotent_orbit("SU(7)", [2, 2, 1, 1, 1]).centralizer
            == "A2+A1+U1"
        )
        # Symplectic parity: odd part -> sp(m), even part -> so(m)
        assert mq.get_nilpotent_orbit("USp(6)", [3, 3]).centralizer == "A1"
        assert mq.get_nilpotent_orbit("USp(8)", [4, 4]).centralizer == "U1"
        assert (
            mq.get_nilpotent_orbit("SO(9)", [3, 1, 1, 1, 1, 1, 1]).centralizer
            == "D3"
        )
        assert (
            mq.get_nilpotent_orbit("SO(8)", [3, 1, 1, 1, 1, 1]).centralizer
            == "B2"
        )

    def test_dominates_incomparable_spinors_and_orbit_list_edge_cases(
        self,
    ) -> None:
        """Verify equal-dim spinor non-dominance, list lookups, and errors."""
        o_i = mq.get_nilpotent_orbit("D4", "[4, 4]^I")
        o_ii = mq.get_nilpotent_orbit("D4", "[4, 4]^II")
        assert o_i.dominates(o_i) is True
        assert o_i.dominates(o_ii) is False
        assert o_ii.dominates(o_i) is False

        bad_dom_target: Any = "[4, 4]^I"
        with pytest.raises(TypeError, match="Expected NilpotentOrbit"):
            o_i.dominates(bad_dom_target)
        with pytest.raises(ValueError, match="different algebras"):
            o_i.dominates(mq.get_nilpotent_orbit("E6", "A1"))

        a2_custom = mq.NilpotentOrbit("A2", "custom", 0, [0, 0])
        assert mq.get_nilpotent_orbit("A2", [3]).dominates(a2_custom) is False

        e6_custom = mq.NilpotentOrbit("E6", "CUSTOM", 0, [0] * 6)
        assert mq.get_nilpotent_orbit("E6", "E6").dominates(e6_custom) is False
        with pytest.raises(ValueError, match="No tabulated Spaltenstein dual"):
            e6_custom.spaltenstein_dual()

        d4_orbs = mq.nilpotent_orbits("D4")
        assert "[4, 4]" in d4_orbs
        assert "[4, 4]^I" in d4_orbs
        assert "[4, 4]^III" not in d4_orbs
        assert "[9, 9]" not in d4_orbs
        with pytest.raises(KeyError, match=r"\[9, 9\]"):
            _ = d4_orbs["[9, 9]"]
        with pytest.raises(KeyError, match=r"\[9, 9\]"):
            _ = d4_orbs[[9, 9]]

        sub_d4 = mq.NilpotentOrbitList([o_i], algebra="D4")
        assert sub_d4["[4, 4]"] == o_i
        sliced = d4_orbs[1:3]
        assert isinstance(sliced, mq.NilpotentOrbitList)
        assert sliced.algebra == "D4" and len(sliced) == 2

        empty_list = mq.NilpotentOrbitList([], algebra="A1")
        for prop, pat in (
            ("zero", "zero-dimensional"),
            ("minimal", "positive-dimensional"),
            ("principal", "is empty"),
            ("regular", "is empty"),
            ("subregular", "is empty"),
        ):
            with pytest.raises(ValueError, match=pat):
                getattr(empty_list, prop)
        zero_only = mq.NilpotentOrbitList([d4_orbs.zero], algebra="D4")
        with pytest.raises(ValueError, match="positive-dimensional"):
            _ = zero_only.minimal
        with pytest.raises(ValueError, match="subregular"):
            _ = zero_only.subregular

        for fn in (mq.dim_su, mq.dim_so, mq.dim_usp):
            with pytest.raises(ValueError, match="partition must be provided"):
                fn(4)
        assert mq.dim_su(4, [3, 2]) == -1
        assert mq.dim_so(4, [2, 1, 1]) == -1
        assert mq.dim_usp(4, [3, 1]) == -1

    def test_closure_hasse_subgraphs_and_sl_kraft_procesi_slices(self) -> None:
        """Verify `closure_hasse_diagram` filters and `sl_N` slice edges."""
        dag_g2_full = mq.NilpotentOrbitCatalog.closure_hasse_diagram("G2")
        assert dag_g2_full.number_of_nodes() == 5
        assert dag_g2_full.number_of_edges() == 4

        dag_g2_root = mq.NilpotentOrbitCatalog.closure_hasse_diagram(
            "G2", root_orbit="~A1"
        )
        assert set(dag_g2_root.nodes()) == {"~A1", "A1", "0"}
        assert dag_g2_root.number_of_edges() == 2

        dag_g2_min = mq.NilpotentOrbitCatalog.closure_hasse_diagram(
            "G2", min_dim=6
        )
        assert set(dag_g2_min.nodes()) == {"G2", "G2(a1)", "~A1", "A1"}

        dag_g2_both = mq.NilpotentOrbitCatalog.closure_hasse_diagram(
            "G2", root_orbit="G2(a1)", min_dim=6
        )
        assert set(dag_g2_both.nodes()) == {"G2(a1)", "~A1", "A1"}

        dag_a3_sub = mq.NilpotentOrbitCatalog.closure_hasse_diagram(
            "A3", root_orbit=[3, 1], min_dim=6
        )
        assert set(dag_a3_sub.nodes()) == {"[3, 1]", "[2, 2]", "[2, 1, 1]"}
        assert dag_a3_sub.number_of_edges() == 2

        dag_a3 = mq.NilpotentOrbitCatalog.closure_hasse_diagram("A3")
        assert not dag_a3.has_edge("[4]", "[2, 1, 1]")
        assert not dag_a3.has_edge("[4]", "[2, 2]")

        dag_a5 = mq.NilpotentOrbitCatalog.closure_hasse_diagram("A5")
        a5_slices = {
            (u, v): d["slice"] for u, v, d in dag_a5.edges(data=True)
        }
        assert a5_slices[("[3, 3]", "[3, 2, 1]")] == "A2"
        assert a5_slices[("[2, 2, 1, 1]", "[2, 1, 1, 1, 1]")] == "A3^(1)"
        assert not dag_a5.has_edge("[3, 3]", "[2, 2, 2]")
        assert not dag_a5.has_edge("[4, 1, 1]", "[3, 3]")
        assert not dag_a5.has_edge("[3, 3]", "[4, 1, 1]")
