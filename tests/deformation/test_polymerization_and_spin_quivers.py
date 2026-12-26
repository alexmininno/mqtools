"""Tests for quiver polymerization, spinor quivers, implosion, and orbifolds.

Covers unitary, non-simply-laced (NSL), orthosymplectic (OS), mixed `ON^0`,
and `Spin(K)` chain and cyclic quiver polymerizations (`arXiv:2406.11561`,
`arXiv:2601.10826`, `arXiv:2608.06451`), quiver extension (`quiver_extend`),
unified hyper-Kahler quotients (`hk_quotient`), flavor fusion and node gauging
surgery, free-spinor and `Spin(N)` magnetic quivers (`arXiv:2608.11482`),
universal and parabolic hyper-Kahler implosion (`arXiv:2103.05458`,
`arXiv:2112.10825`), `U`/`SU` brane-locking multi-cone decompositions
(`arXiv:2111.04745`), and diagrammatic abelian Coulomb-branch orbifolds
(`arXiv:2311.02773`).
"""

from __future__ import annotations

from fractions import Fraction
from pathlib import Path

import pytest
import sympy as sp

import mqtools as mq
from mqtools import (
    PolymerizationLeg,
    Quiver,
    QuiverNode,
    QuiverUnion,
)


class TestUnitaryNslAndOsPolymerization:
    """Test unitary, NSL, OS, and mixed `ON^0` quiver polymerizations."""

    def test_e6_chain_polymerization_and_f4_so3_duality(self) -> None:
        """Verify `E6^(1)` chain polymerizations and `F4^(1)` duality."""
        e6 = mq.affine_dynkin_quiver("E6")
        assert e6.dim_cb == 11

        legs_fn = mq.find_maximal_legs(e6)
        legs_method = e6.maximal_legs()
        assert legs_fn == legs_method
        assert len(legs_fn) == 3
        assert all(isinstance(leg, PolymerizationLeg) for leg in legs_fn)
        assert all(leg.group == "SU(3)" for leg in legs_fn)
        assert all(leg.family == "unitary" for leg in legs_fn)

        su2_legs = e6.maximal_legs("SU(2)")
        assert len(su2_legs) == 3
        assert all(leg.ranks == (1, 2) for leg in su2_legs)

        avail = mq.available_polymerizations(e6, e6)
        assert avail == e6.available_polymerizations(e6)
        groups = {item["group"] for item in avail}
        assert groups == {"SU(2)", "SU(3)"}

        for k_val in (2, 3):
            grp = f"SU({k_val})"
            q_fn = mq.chain_polymerize(e6, e6, grp)
            q_m = e6.chain_polymerize(e6, grp)
            q_disp_fn = mq.polymerize_quivers(e6, e6, grp)
            q_disp_m = e6.polymerize(e6, grp)
            assert q_fn.is_isomorphic(q_m)
            assert q_fn.is_isomorphic(q_disp_fn)
            assert q_fn.is_isomorphic(q_disp_m)
            assert q_fn.status == "Good"
            assert q_fn.dim_cb - 2 * e6.dim_cb == -(k_val * k_val - 1)

        # U(2) and U(3) chain polymerizations reduce dim_cb by k^2.
        q_u2 = mq.chain_polymerize(e6, e6, "U(2)")
        assert q_u2.is_isomorphic(e6.chain_polymerize(e6, "U(2)", leg1=0))
        assert q_u2.dim_cb == 2 * e6.dim_cb - 4
        q_u3 = e6.chain_polymerize(e6, mode="U")
        assert q_u3.dim_cb == 2 * e6.dim_cb - 9

        # Hanany-Kalveks-Kumaran duality (arXiv:2406.11561):
        # (F4^(1) x F4^(1)) /// SU(3) == E6^(1) /// SO(3).
        t = mq.symbols("t")
        f4 = mq.affine_dynkin_quiver("F4")
        q_f4_su3 = mq.chain_polymerize(f4, f4, "SU(3)")
        q_e6_so3 = e6.quotient("SO(3)")
        assert q_f4_su3.dim_cb == 8
        assert q_e6_so3.dim_cb == 8
        hs_f4_su3 = q_f4_su3.coulomb_hs(order=2)
        hs_e6_so3 = q_e6_so3.coulomb_hs(order=2)
        assert hs_f4_su3 == 1 + 16 * t + 207 * t**2
        assert hs_f4_su3 == hs_e6_so3

    def test_cyclic_polymerization_and_quiver_extend(self) -> None:
        """Verify cyclic `U(2)` polymerization on `D5^(1)` and `D4^(1)`."""
        d5 = mq.affine_dynkin_quiver("D5")
        assert d5.dim_cb == 7
        assert d5.dim_hb == 1

        cyc_matches = mq.available_polymerizations(d5)
        assert cyc_matches == d5.available_polymerizations()
        assert any(m["group"] == "U(2)" for m in cyc_matches)

        d5_cyc_fn = mq.cyclic_polymerize(d5, "U(2)")
        d5_cyc_m = d5.cyclic_polymerize("U(2)")
        d5_disp_fn = mq.polymerize_quivers(d5, group="U(2)")
        d5_disp_m = d5.polymerize(group="U(2)")
        assert d5_cyc_fn.is_isomorphic(d5_cyc_m)
        assert d5_cyc_fn.is_isomorphic(d5_disp_fn)
        assert d5_cyc_fn.is_isomorphic(d5_disp_m)
        assert d5_cyc_fn.dim_cb == d5.dim_cb - 4
        assert d5_cyc_fn.dim_hb == d5.dim_hb + 2
        assert any(u == v for u, v, _ in d5_cyc_fn.edges)

        # D4^(1) has U(2) legs sharing the central U(2) hub (incomplete
        # Higgsing): fails with extend=False and is cured by quiver_extend.
        d4 = mq.affine_dynkin_quiver("D4")
        assert d4.dim_cb == 5
        with pytest.raises(ValueError, match="extend=True"):
            mq.cyclic_polymerize(d4, "U(2)", extend=False)

        d4_ext_fn = mq.quiver_extend(d4)
        d4_ext_m = d4.quiver_extend()
        assert d4_ext_fn.is_isomorphic(d4_ext_m)
        assert d4_ext_fn.dim_cb == d4.dim_cb + 2

        d4_cyc_ext = mq.cyclic_polymerize(d4, "U(2)", extend=True)
        d4_cyc_manual = d4_ext_fn.cyclic_polymerize("U(2)")
        assert d4_cyc_ext.is_isomorphic(d4_cyc_manual)
        assert d4_cyc_ext.dim_cb == d4_ext_fn.dim_cb - 4 == 3
        assert any(u == v for u, v, _ in d4_cyc_ext.edges)

    def test_nsl_cyclic_and_gso_icss_polymerizations(self) -> None:
        """Verify NSL cyclic lacing guards and `gSO(5)`/`gSO(6)` gluing."""
        # Symmetric NSL quiver with matching lacing_ratio == 2 on both legs.
        q_nsl_sym = Quiver(
            [1, 2, 4, 2, 1],
            [(0, 1, 1), (1, 2, (1, 1, 2)), (2, 3, (1, 2, 1)), (3, 4, 1)],
        )
        assert q_nsl_sym.status == "Good"
        sym_legs = mq.find_maximal_legs(q_nsl_sym, "U(2)")
        assert len(sym_legs) == 2
        assert sym_legs[0].lacing_ratio == Fraction(2, 1)
        assert sym_legs[1].lacing_ratio == Fraction(2, 1)

        q_nsl_cyc = mq.cyclic_polymerize(q_nsl_sym, "U(2)")
        assert q_nsl_cyc.status == "Good"
        assert q_nsl_cyc.dim_cb == q_nsl_sym.dim_cb - 4 == 5

        # F4^(1) has two U(2) legs with incompatible lacing ratios 1 and 2.
        f4 = mq.affine_dynkin_quiver("F4")
        f4_u2_legs = f4.maximal_legs("U(2)")
        assert {leg.lacing_ratio for leg in f4_u2_legs} == {
            Fraction(1, 1),
            Fraction(2, 1),
        }
        with pytest.raises(ValueError, match="No compatible disjoint"):
            mq.cyclic_polymerize(f4, "U(2)")
        with pytest.raises(ValueError, match="lacing ratios"):
            mq.cyclic_polymerize(
                f4,
                "U(2)",
                leg1=f4_u2_legs[0],
                leg2=f4_u2_legs[1],
            )

        # arXiv:2608.06451: SU(2) chain polymerization of NSL free-hyper
        # quivers yields gSO(5) and gSO(6).
        t = mq.symbols("t")
        q_h4_nsl = Quiver([2, 2, 1], [(0, 1, (1, 3, 1)), (1, 2, 1)])
        q_h3_b = Quiver([1, 2, 1], [(0, 1, 1), (1, 2, (1, 2, 1))])
        q_h4_d = Quiver([1, 2, 1, 1], [(0, 1, 1), (1, 2, 1), (1, 3, 1)])

        gso5 = mq.chain_polymerize(q_h4_nsl, q_h3_b, "SU(2)")
        assert gso5.status == "Good"
        assert gso5.dim_cb == 4
        assert gso5.is_isomorphic(mq.elementary_slice_quiver("gSO(5)"))
        assert gso5.coulomb_hs(order=2) == 1 + 10 * t + 80 * t**2

        gso6 = q_h4_nsl.chain_polymerize(q_h4_d, "SU(2)")
        assert gso6.status == "Good"
        assert gso6.dim_cb == 5
        assert gso6.is_isomorphic(mq.elementary_slice_quiver("gSO(6)"))
        assert gso6.coulomb_hs(order=2) == 1 + 15 * t + 155 * t**2

    def test_orthosymplectic_on0_and_mixed_su2_polymerization(self) -> None:
        """Verify OS `SO`/`USp`, `ON^0` flavor merging, and mixed `SU(2)`."""
        # Even D-C staircase T[SO(6)] polymerized along SO(4) and SO(5).
        t_so6 = mq.t_so_even([1, 1, 1, 1, 1, 1])
        q_so4 = mq.chain_polymerize(t_so6, t_so6, "SO(4)")
        q_so5 = t_so6.chain_polymerize(t_so6, "SO(5)")
        assert q_so4.dim_cb == 2 * t_so6.dim_cb - 6
        assert q_so5.dim_cb == 2 * t_so6.dim_cb - 10

        # Odd B-C staircase SO(1)-USp(2)-SO(3)-USp(4)-SO(5)-[USp(4)] via USp(4).
        q_odd = Quiver(
            [
                QuiverNode(N=1, algebra="SO"),
                QuiverNode(N=2, algebra="USp"),
                QuiverNode(N=3, algebra="SO"),
                QuiverNode(N=4, algebra="USp"),
                QuiverNode(N=5, algebra="SO"),
                QuiverNode(N=4, algebra="USp", is_flavor=True),
            ],
            [(0, 1, 1), (1, 2, 1), (2, 3, 1), (3, 4, 1), (4, 5, 1)],
            graph_type="OS",
        )
        odd_legs = mq.find_maximal_legs(q_odd, "USp(4)")
        assert len(odd_legs) == 1
        assert odd_legs[0].group == "USp(4)"
        q_usp4 = mq.chain_polymerize(q_odd, q_odd, "USp(4)")
        assert q_usp4.status == "Good"
        assert q_usp4.dim_cb == 2 * q_odd.dim_cb - 10 == 2

        # ON^0 framed twin-leg peak flavor consolidation (arXiv:2601.10826):
        # (1)-(2)-[1] + (1)-(2)-[1] along U(2) merges [1]+[1] -> [2].
        on0_arm = Quiver("(1)-(2)-[1]")
        on0_glued = mq.chain_polymerize(on0_arm, on0_arm, "U(2)")
        assert on0_glued.is_isomorphic(Quiver("(2)-[2]"))
        assert on0_glued.dim_cb == 2

        # Mixed unitary (1)-(2) + orthosymplectic SO(2)-USp(2) SU(2) gluing.
        d4 = mq.affine_dynkin_quiver("D4")
        q_os_leg = Quiver(
            [
                QuiverNode(N=2, algebra="SO"),
                QuiverNode(N=2, algebra="USp"),
                QuiverNode(N=4, algebra="SO", is_flavor=True),
            ],
            [(0, 1, 1), (1, 2, 1)],
            graph_type="OS",
        )
        mixed_avail = mq.available_polymerizations(d4, q_os_leg)
        assert any(
            m["group"] == "SU(2)" and m["delta_dim_cb"] == 3
            for m in mixed_avail
        )
        q_mixed = mq.chain_polymerize(d4, q_os_leg, "SU(2)")
        assert q_mixed.graph_type == "OS"
        assert q_mixed.dim_cb == d4.dim_cb + q_os_leg.dim_cb - 3 == 4
        assert any(nd.algebra == "USp" and nd.N == 2 for nd in q_mixed.nodes)

    def test_hk_quotient_surgery_and_leg_serialization(
        self, tmp_path: Path
    ) -> None:
        """Verify `hk_quotient`, `fuse_quivers`, node surgery, and leg I/O.

        Args:
            tmp_path (Path): Temporary directory fixture for `.json`/`.mqdb`.
        """
        e6 = mq.affine_dynkin_quiver("E6")
        d5 = mq.affine_dynkin_quiver("D5")

        # 1. Unified hk_quotient dispatcher (top-level and Quiver facade).
        q_single = mq.hk_quotient(e6, "SU(2)")
        assert q_single.is_isomorphic(e6.hk_quotient("SU(2)"))
        assert q_single.is_isomorphic(e6.quotient("SU(2)"))

        q_chain = mq.hk_quotient(e6, "SU(3)", other=e6)
        assert q_chain.is_isomorphic(e6.hk_quotient("SU(3)", other=e6))
        assert q_chain.is_isomorphic(mq.chain_polymerize(e6, e6, "SU(3)"))

        q_cyc = mq.hk_quotient(d5, "U(2)", mode="cyclic")
        assert q_cyc.is_isomorphic(d5.hk_quotient("U(2)", mode="cyclic"))
        assert q_cyc.is_isomorphic(d5.hk_quotient("U(2)", cyclic=True))
        assert q_cyc.is_isomorphic(mq.cyclic_polymerize(d5, "U(2)"))

        with pytest.raises(ValueError, match="requires a second"):
            mq.hk_quotient(e6, "SU(2)", mode="chain")
        with pytest.raises(ValueError, match="requires other=None"):
            mq.hk_quotient(e6, "SU(2)", other=e6, mode="cyclic")

        # 2. Flavor-node fusion and gauge_node / ungauge_node surgery.
        q_left = Quiver("(1)-[2]")
        q_right = Quiver("[2]-(3)-[4]")
        q_fused_fn = mq.fuse_quivers(q_left, q_right, 1, 0)
        q_fused_m = q_left.fuse(q_right, 1, 0)
        assert q_fused_fn.is_isomorphic(q_fused_m)
        assert q_fused_fn.is_isomorphic(Quiver("(1)-(2)-(3)-[4]"))
        assert q_fused_fn.status == "Good"
        assert q_fused_fn.dim_cb == 6

        with pytest.raises(KeyError, match="99"):
            mq.fuse_quivers(q_left, q_right, 99, 0)
        with pytest.raises(ValueError, match="must be a flavor node"):
            mq.fuse_quivers(q_left, q_right, 0, 0)
        with pytest.raises(ValueError, match="incompatible flavor nodes"):
            mq.fuse_quivers(q_left, q_right, 1, 2)

        q_gauged = q_left.gauge_node(1)
        assert all(not nd.is_flavor for nd in q_gauged.nodes)
        assert q_gauged.dim_cb == 2
        q_ungauged = q_gauged.ungauge_node(1)
        assert q_ungauged.is_isomorphic(q_left)

        # 3. PolymerizationLeg round-trip serialization in .json and .mqdb.
        f4_leg = mq.find_maximal_legs(mq.affine_dynkin_quiver("F4"))[1]
        assert f4_leg.lacing_ratio == Fraction(2, 1)

        json_path = tmp_path / "poly_leg.json"
        mqdb_path = tmp_path / "poly_leg.mqdb"
        mq.save(f4_leg, json_path)
        mq.save(f4_leg, mqdb_path)

        loaded_json = mq.load(json_path)
        loaded_mqdb = mq.load(mqdb_path)
        assert isinstance(loaded_json, PolymerizationLeg)
        assert isinstance(loaded_mqdb, PolymerizationLeg)
        assert loaded_json == f4_leg
        assert loaded_mqdb == f4_leg


class TestSpinMagneticQuiversAndImplosion:
    """Test `Spin(N)` spinor magnetic quivers and hyper-Kahler implosion."""

    @pytest.mark.parametrize("n_s", [2, 4, 8, 16])
    def test_spinor_free_quiver_flat_space_hs(self, n_s: int) -> None:
        """Verify `spinor_free_quiver` matches `H^{n_s}` up to `order=2`.

        Args:
            n_s (int): Number of free spinor hypermultiplets.
        """
        t = mq.symbols("t")
        q_free = mq.spinor_free_quiver(n_s)
        q_zero = mq.spin_magnetic_quiver(0, n_s)
        assert isinstance(q_zero, Quiver)
        assert q_free.is_isomorphic(q_zero)
        assert q_free.status == "Good"
        assert q_free.dim_cb == n_s

        expected_hs = mq.pe(2 * n_s * t ** sp.Rational(1, 2), order=2)
        assert q_free.coulomb_hs(order=2) == expected_hs

    @pytest.mark.parametrize(
        ("k_spin", "block_pair", "n_s_arg", "expected_dim", "expected_g_dim"),
        [
            (2, (2, 2), 4, 3, 15),
            (2, (2, 4), 6, 5, 35),
            (2, (4, 4), 8, 7, 63),
            (3, (2, 8), 5, 7, 45),
            (3, (4, 8), 6, 9, 66),
            (3, (8, 8), 8, 13, 120),
            (4, (4, 8), (3, 3), 6, 30),
            (4, (8, 8), (4, 4), 10, 56),
            (5, (8, 16), 6, 14, 66),
            (5, (16, 16), 8, 22, 120),
            (6, (16, 16), 8, 17, 64),
        ],
    )
    def test_spin_2_to_6_matches_spin_polymerization(
        self,
        k_spin: int,
        block_pair: tuple[int, int],
        n_s_arg: int | tuple[int, int],
        expected_dim: int,
        expected_g_dim: int,
    ) -> None:
        """Verify `Spin(2..6)` catalog quivers match `Spin(K)` gluing & HS.

        Args:
            k_spin (int): Orthogonal rank `K` in `Spin(K)`.
            block_pair (tuple[int, int]): Free spinor block sizes `(n_1, n_2)`.
            n_s_arg (int | tuple[int, int]): Catalog spinor matter argument.
            expected_dim (int): Expected Coulomb branch quaternionic dimension.
            expected_g_dim (int): Global flavor Lie-algebra dimension at O(t)
                from `arXiv:2608.11482` Tables 2--5 and Sec. 3.3--3.4.
        """
        t = mq.symbols("t")
        b1 = mq.spinor_free_quiver(block_pair[0])
        b2 = mq.spinor_free_quiver(block_pair[1])
        q_poly = mq.chain_polymerize(b1, b2, f"Spin({k_spin})")
        q_cat = mq.spin_magnetic_quiver(k_spin, n_s_arg)
        assert isinstance(q_cat, Quiver)
        assert q_cat.status == "Good"
        assert q_poly.is_isomorphic(q_cat)
        assert q_cat.dim_cb == expected_dim
        assert q_cat.coulomb_hs(order=1) == 1 + expected_g_dim * t

    def test_spin_catalog_chiral_multicone_and_infinite_coupling(self) -> None:
        """Verify `Spin(0..7)` chiral, multi-cone, and 5d IC entries."""
        t = mq.symbols("t")

        # Spin(2) odd spinor count with charged flavor edge (Table 3, CB = a_4).
        q_s2_5 = mq.spin_magnetic_quiver(2, 5)
        assert isinstance(q_s2_5, Quiver)
        assert q_s2_5.status == "Good"
        assert q_s2_5.dim_cb == 4
        assert q_s2_5.coulomb_hs(order=2) == 1 + 24 * t + 200 * t**2

        # Spin(4) asymmetric chiral pair (N_S, N_C) = (2, 3) and (3, 2).
        q_s4_23 = mq.spin_magnetic_quiver(4, (2, 3))
        q_s4_32 = mq.spin_magnetic_quiver(4, (3, 2))
        assert isinstance(q_s4_23, Quiver)
        assert isinstance(q_s4_32, Quiver)
        assert q_s4_23.status == "Good"
        assert q_s4_23.is_isomorphic(q_s4_32)
        assert q_s4_23.dim_cb == 4
        assert q_s4_23.coulomb_hs(order=1) == 1 + 18 * t

        # Spin(5) finite- and infinite-coupling 2-cone unions at n_s = 4
        # (arXiv:2608.11482 Sec. 3.3.2, USp(4) + 4F ~= Spin(5) + 4S).
        u_s5_fc = mq.spin_magnetic_quiver(5, 4, infinite_coupling=False)
        u_s5_ic = mq.spin_magnetic_quiver(5, 4, infinite_coupling=True)
        cones_s5_list = mq.spin_magnetic_quiver(5, 4, return_union=False)
        assert isinstance(u_s5_fc, QuiverUnion)
        assert isinstance(u_s5_ic, QuiverUnion)
        assert isinstance(cones_s5_list, list)
        assert u_s5_fc.status == "Good"
        assert u_s5_ic.status == "Good"
        assert len(u_s5_fc.cones) == 2
        assert len(u_s5_ic.cones) == 2
        assert len(cones_s5_list) == 2
        assert [c.dim_cb for c in u_s5_ic.cones] == [6, 7]
        assert u_s5_fc.intersections()[frozenset({0, 1})].dim_cb == 5
        assert u_s5_ic.intersections()[frozenset({0, 1})].dim_cb == 5
        assert u_s5_fc.cones[0].coulomb_hs(order=2) == 1 + 28 * t + 335 * t**2
        hb_s5_4 = Quiver("(USp(4))-[SO(8)]", graph_type="OS").higgs_hs(order=2)
        assert u_s5_fc.coulomb_hs(order=2) == 1 + 28 * t + 370 * t**2
        assert u_s5_fc.coulomb_hs(order=2) == hb_s5_4
        assert (
            u_s5_ic.coulomb_hs(order=2)
            == 1 + 29 * t + 16 * t ** sp.Rational(3, 2) + 399 * t**2
        )

        # Spin(6) 2-cone baryonic + mesonic unions at n_s = 5 and n_s = 6
        # (arXiv:2608.11482 Sec. 3.4.1, SU(4) + 5F and SU(4) + 6F).
        u_s6_5 = mq.spin_magnetic_quiver(6, 5)
        assert isinstance(u_s6_5, QuiverUnion)
        assert u_s6_5.status == "Good"
        assert len(u_s6_5.cones) == 2
        assert sorted(c.dim_cb for c in u_s6_5.cones) == [5, 6]
        assert u_s6_5.intersections()[frozenset({0, 1})].dim_cb == 4
        assert u_s6_5.coulomb_hs(order=2) == 1 + 25 * t + 310 * t**2
        assert u_s6_5.coulomb_hs(order=2) == Quiver("[5]-(SU(4))").higgs_hs(
            order=2
        )

        u_s6_6 = mq.spin_magnetic_quiver(6, 6)
        assert isinstance(u_s6_6, QuiverUnion)
        assert u_s6_6.status == "Good"
        assert len(u_s6_6.cones) == 2
        assert [c.dim_cb for c in u_s6_6.cones] == [9, 9]
        assert u_s6_6.intersections()[frozenset({0, 1})].dim_cb == 8
        assert u_s6_6.coulomb_hs(order=2) == 1 + 36 * t + 660 * t**2
        assert u_s6_6.coulomb_hs(order=2) == Quiver("[6]-(SU(4))").higgs_hs(
            order=2
        )

        # Spin(7) single-cone n_s = 3 (FC & IC) and 2-cone n_s = 4 with
        # explicit intersection quiver (arXiv:2608.11482 Sec. 3.4.2).
        q_s7_3_fc = mq.spin_magnetic_quiver(7, 3, infinite_coupling=False)
        q_s7_3_ic = mq.spin_magnetic_quiver(7, 3, infinite_coupling=True)
        assert isinstance(q_s7_3_fc, Quiver)
        assert isinstance(q_s7_3_ic, Quiver)
        assert q_s7_3_fc.status == "Good"
        assert q_s7_3_ic.status == "Good"
        assert q_s7_3_fc.dim_cb == 6
        assert q_s7_3_ic.dim_cb == 7
        assert q_s7_3_fc.coulomb_hs(order=1) == 1 + 21 * t
        assert q_s7_3_ic.coulomb_hs(order=1) == 1 + 22 * t

        u_s7_4_fc = mq.spin_magnetic_quiver(7, 4, infinite_coupling=False)
        u_s7_4_ic = mq.spin_magnetic_quiver(7, 4, infinite_coupling=True)
        assert isinstance(u_s7_4_fc, QuiverUnion)
        assert isinstance(u_s7_4_ic, QuiverUnion)
        assert u_s7_4_fc.status == "Good"
        assert u_s7_4_ic.status == "Good"
        assert len(u_s7_4_fc.cones) == 2
        assert len(u_s7_4_ic.cones) == 2
        inter_map = u_s7_4_fc.intersections()
        assert frozenset({0, 1}) in inter_map
        assert inter_map[frozenset({0, 1})].dim_cb == 10
        assert u_s7_4_ic.intersections()[frozenset({0, 1})].dim_cb == 10
        assert u_s7_4_fc.coulomb_hs(order=1) == 1 + 36 * t
        assert u_s7_4_ic.coulomb_hs(order=1) == 1 + 37 * t

        # Validation guards.
        with pytest.raises(ValueError, match="spinor_free_quiver"):
            mq.spinor_free_quiver(6)
        with pytest.raises(ValueError, match="Unsupported Spin"):
            mq.spin_magnetic_quiver(1, 2)
        with pytest.raises(ValueError, match="pure-spinor"):
            mq.spin_magnetic_quiver(3, 6, n_v=1)
        with pytest.raises(ValueError, match="infinite_coupling"):
            mq.spin_magnetic_quiver(2, 4, infinite_coupling=True)

    def test_universal_and_parabolic_leg_implosion(self) -> None:
        """Verify `implosion_quiver` on `SU(3)`, `SU(4)`, `SO(8)`, and legs."""
        q_su3 = mq.implosion_quiver("SU(3)")
        assert q_su3.status == "Good"
        assert q_su3.dim_cb == 5
        assert q_su3.is_isomorphic(mq.implosion_quiver("A2"))

        q_su4 = mq.implosion_quiver("SU(4)")
        assert q_su4.status == "Good"
        assert q_su4.dim_cb == 9

        q_so8 = mq.implosion_quiver("SO(8)")
        assert q_so8.status == "Good"
        assert q_so8.dim_cb == 16
        assert q_so8.is_isomorphic(mq.implosion_quiver("D4"))

        # Automatic maximal [1, 2, 3] leg implosion on E6^(1) and T[SU(4)].
        e6 = mq.affine_dynkin_quiver("E6")
        e6_imp = mq.implosion_quiver(e6)
        assert e6_imp.status == "Good"
        assert e6_imp.dim_cb == e6.dim_cb - 3 == 8

        tsu4 = mq.t_su([1, 1, 1, 1])
        assert mq.implosion_quiver(tsu4).is_isomorphic(q_su4)

        # Partial parabolic [1, 2, 3] leg implosion via explicit leg_nodes.
        q_parab = Quiver(
            [1, 2, 3, 3, 2, 1, "[U(1)]", "[U(1)]"],
            [
                (0, 1, 1),
                (1, 2, 1),
                (2, 3, 1),
                (3, 4, 1),
                (4, 5, 1),
                (2, 6, 1),
                (3, 7, 1),
            ],
        )
        assert q_parab.status == "Good"
        q_parab_imp = mq.implosion_quiver(q_parab, leg_nodes=[0, 1, 2])
        assert q_parab_imp.status == "Good"
        assert q_parab_imp.dim_cb == q_parab.dim_cb - 3 == 9

        with pytest.raises(ValueError, match="leg_nodes cannot be specified"):
            mq.implosion_quiver("SU(3)", leg_nodes=[0, 1, 2])


class TestBraneLockingAndCoulombOrbifolds:
    """Test `U`/`SU` brane-locking cones and Coulomb-branch `Z_q` orbifolds."""

    def test_brane_lock_cones_single_two_and_five_cone_benchmarks(
        self,
    ) -> None:
        """Verify 1-, 2-, and 5-cone `brane_lock_cones` Hilbert series."""
        t = mq.symbols("t")

        # 1. [2]-(SU(2))-[2] -> 1 cone (minimal nilpotent orbit of D_4).
        q_d4 = Quiver("[2]-(SU(2))-[2]")
        u_d4 = mq.brane_lock_cones(q_d4)
        assert len(u_d4.cones) == 1
        assert len(q_d4.brane_lock_cones().cones) == 1
        assert u_d4.cones[0].is_isomorphic(mq.affine_dynkin_quiver("D4"))
        assert u_d4.coulomb_hs(order=2) == q_d4.higgs_hs(order=2)
        assert u_d4.coulomb_hs(order=2) == 1 + 28 * t + 300 * t**2

        # 2. [2]-(SU(2)) -> 2 A_1 cones meeting at the origin.
        q_2su2 = Quiver("[2]-(SU(2))")
        u_2su2 = q_2su2.brane_lock_cones()
        assert len(u_2su2.cones) == 2
        assert [c.dim_cb for c in u_2su2.cones] == [1, 1]
        assert u_2su2.intersections()[frozenset({0, 1})].dim_cb == 0
        assert u_2su2.coulomb_hs(order=2) == q_2su2.higgs_hs(order=2)
        assert u_2su2.coulomb_hs(order=2) == 1 + 6 * t + 10 * t**2

        # 3. [4]-(SU(3)) -> 2 four-dimensional cones meeting along a_3.
        q_4su3 = Quiver("[4]-(SU(3))")
        u_4su3 = mq.brane_lock_cones(q_4su3)
        assert len(u_4su3.cones) == 2
        assert [c.dim_cb for c in u_4su3.cones] == [4, 4]
        inter_a3 = u_4su3.intersections()[frozenset({0, 1})]
        assert inter_a3.dim_cb == 3
        assert inter_a3.identify_slice() == "a3"
        assert inter_a3.is_isomorphic(
            mq.affine_dynkin_quiver("A3"), include_rebalancing=False
        )
        assert u_4su3.coulomb_hs(order=2) == q_4su3.higgs_hs(order=2)
        assert (
            u_4su3.coulomb_hs(order=2)
            == 1 + 16 * t + 8 * t ** sp.Rational(3, 2) + 120 * t**2
        )

        # 4. 5-cone mixed U/SU linear quiver (arXiv:2111.04745 Table 2 B_3=5):
        # [2]-(SU(3))-(U(2))-[1]-(SU(3))-[1] -> 5 cones matching higgs_hs!
        q_5cone = Quiver.linear(
            ["SU(3)", "U(2)", "SU(3)"],
            flavors={0: 2, 1: 1, 2: 1},
        )
        u_5cone = q_5cone.brane_lock_cones()
        assert len(u_5cone.cones) == 5
        assert sorted(c.dim_cb for c in u_5cone.cones) == [3, 3, 3, 4, 4]
        hs_5cone_cb = u_5cone.coulomb_hs(order=2)
        hs_5cone_hb = q_5cone.higgs_hs(order=2)
        assert hs_5cone_cb == hs_5cone_hb
        assert (
            hs_5cone_cb == 1 + 7 * t + 6 * t ** sp.Rational(3, 2) + 34 * t**2
        )

        # Explicit lock_sets locking NS5 branes {0, 1} collapses [2]-(SU(2))
        # to the single U(2) with 2 flavors cone (A_1).
        u_locked = q_2su2.brane_lock_cones(lock_sets=[[0, 1]])
        assert len(u_locked.cones) == 1
        assert u_locked.cones[0].is_isomorphic(Quiver("(1)=2=(1)"))

        with pytest.raises(ValueError, match="out of range"):
            q_2su2.brane_lock_cones(lock_sets=[[0, 5]])

    def test_brane_lock_cones_decoupled_higgs_to_twisted_free_hypers(
        self,
    ) -> None:
        """Verify `brane_lock_cones` maps decoupled Higgs hypers to CB twisted.

        Covers `[U(4)]-(SU(2))-(U(2))-[U(2)]` (`arXiv:2111.04745`) as well as
        electric quivers carrying decoupled `free_hypers` and abelian
        `free_hypers_quotient`, verifying `cone.free_hypers == 0`,
        `cone.free_twisted_hypers >= 2`, `cone.free_twisted_hypers_quotient ==
        2`, and exact dimension identity `cones.dim_cb == q_elec.dim_hb`.
        """
        t = mq.symbols("t")

        # 1. Mixed U/SU chain [U(4)]-(SU(2))-(U(2))-[U(2)] (dim_HB = 9)
        q_u4_base = Quiver("[U(4)]-(SU(2))-(U(2))-[U(2)]")
        u_u4_base = mq.brane_lock_cones(q_u4_base)
        assert len(u_u4_base.cones) == 1
        assert u_u4_base.cones[0].free_hypers == 0
        assert u_u4_base.dim_cb == q_u4_base.dim_hb == 9
        expected_u4_hs = (
            1
            + 32 * t
            + 32 * t ** sp.Rational(3, 2)
            + 459 * t**2
            + 768 * t ** sp.Rational(5, 2)
            + 4511 * t**3
        )
        assert u_u4_base.coulomb_hs(order=3) == expected_u4_hs
        assert q_u4_base.higgs_hs(order=3) == expected_u4_hs

        # 2. [U(4)]-(SU(2))-(U(2))-[U(2)] + 2 free / Z_2 (dim_HB = 11)
        q_u4_quot = Quiver(
            "[U(4)]-(SU(2))-(U(2))-[U(2)]",
            free_hypers=2,
            free_hypers_quotient=2,
        )
        u_u4_quot = mq.brane_lock_cones(q_u4_quot)
        assert len(u_u4_quot.cones) == 1
        for cone in u_u4_quot.cones:
            assert cone.free_hypers == 0
            assert cone.free_twisted_hypers == 2
            assert cone.free_twisted_hypers_quotient == 2
        assert u_u4_quot.dim_cb == q_u4_quot.dim_hb == 11
        expected_u4_quot = (
            1 + 42 * t + 32 * t ** sp.Rational(3, 2) + 814 * t**2
        )
        assert u_u4_quot.coulomb_hs(order=2) == expected_u4_quot
        assert u_u4_quot.coulomb_hs(order=2) == q_u4_quot.higgs_hs(order=2)

        # 3. 2-cone electric quiver [2]-(SU(2)) + 2 free / Z_2 (dim_HB = 3)
        q_2cone_quot = Quiver(
            "[2]-(SU(2))",
            free_hypers=2,
            free_hypers_quotient=2,
        )
        u_2cone_quot = mq.brane_lock_cones(q_2cone_quot)
        assert len(u_2cone_quot.cones) == 2
        for cone in u_2cone_quot.cones:
            assert cone.free_hypers == 0
            assert cone.free_twisted_hypers == 2
            assert cone.free_twisted_hypers_quotient == 2
        assert u_2cone_quot.dim_cb == q_2cone_quot.dim_hb == 3

        inter_01 = u_2cone_quot.intersections()[frozenset({0, 1})]
        assert inter_01.n == 0
        assert inter_01.free_hypers == 0
        assert inter_01.free_twisted_hypers == 2
        assert inter_01.free_twisted_hypers_quotient == 2
        assert inter_01.dim_cb == 2
        expected_2cone_quot = 1 + 16 * t + 105 * t**2
        assert u_2cone_quot.coulomb_hs(order=2) == expected_2cone_quot
        assert u_2cone_quot.coulomb_hs(order=2) == q_2cone_quot.higgs_hs(
            order=2
        )
        hs_2cone_dc = u_2cone_quot.coulomb_hs(order=2, double_charge=True)
        assert hs_2cone_dc.order == 4
        assert (
            sp.expand(hs_2cone_dc.expr - (1 + 16 * t**2 + 105 * t**4)) == 0
        )

        # 4. Trivial-gauge [1]-(1) and 0-node electric quivers with 2 free / Z_2
        for q_pure in (
            Quiver("[1]-(1)", free_hypers=2, free_hypers_quotient=2),
            Quiver([], free_hypers=2, free_hypers_quotient=2),
        ):
            u_pure = mq.brane_lock_cones(q_pure)
            assert len(u_pure.cones) == 1
            c_pure = u_pure.cones[0]
            assert c_pure.n == 0
            assert c_pure.free_hypers == 0
            assert c_pure.free_twisted_hypers == 2
            assert c_pure.free_twisted_hypers_quotient == 2
            assert u_pure.dim_cb == q_pure.dim_hb == 2
            assert u_pure.coulomb_hs(order=3) == (
                1 + 10 * t + 35 * t**2 + 84 * t**3
            )

        # 5. coulomb_orbifold_quiver preserves all 4 dual free-sector attrs
        q_orb_in = Quiver(
            "(1)=2=(1)",
            free_hypers=3,
            free_hypers_quotient=2,
            free_twisted_hypers=4,
            free_twisted_hypers_quotient=3,
        )
        q_orb_out = mq.coulomb_orbifold_quiver(q_orb_in, 3)
        assert q_orb_out.free_hypers == 3
        assert q_orb_out.free_hypers_quotient == 2
        assert q_orb_out.free_twisted_hypers == 4
        assert q_orb_out.free_twisted_hypers_quotient == 3
        assert q_orb_out.dim_cb == 1 + 4 == 5
        assert q_orb_out.interacting_quiver().is_isomorphic(
            mq.Quiver("(1)=6=(1)")
        )
        assert (
            sp.expand(
                q_orb_out.coulomb_hs(order=2).expr
                - (1 + 17 * t + 40 * t ** sp.Rational(3, 2) + 117 * t**2)
            )
            == 0
        )

    def test_coulomb_orbifold_quiver_molien_benchmarks(self) -> None:
        """Verify `coulomb_orbifold_quiver` against `integrate_series`."""
        t = mq.symbols("t")

        # 1. A_1 -> A_5 under Z_3 Coulomb-branch orbifold (arXiv:2311.02773).
        q_a1 = Quiver("(1)=2=(1)")
        q_a5_fn = mq.coulomb_orbifold_quiver(q_a1, 3)
        q_a5_m = q_a1.coulomb_orbifold(3)
        assert q_a5_fn.is_isomorphic(q_a5_m)
        assert q_a5_fn.is_isomorphic(Quiver("(1)=6=(1)"))

        hs_a1_ref = q_a1.coulomb_hs(order=2, refined=True)
        z_a1 = hs_a1_ref.fugacities[0]
        omega3 = sp.exp(2 * sp.pi * sp.I / 3)
        molien_a1_z3 = mq.integrate_series(
            hs_a1_ref,
            fugacities=[z_a1],
            conjugacy_classes=[(1, [1]), (1, [omega3]), (1, [omega3**2])],
        ).unrefine()
        assert q_a5_fn.coulomb_hs(order=2) == 1 + t + t**2
        assert q_a5_fn.coulomb_hs(order=2) == molien_a1_z3

        # 2. A_2^(1) -> a_2 / Z_2 matching exact Z_2 Molien average.
        q_a2 = mq.affine_dynkin_quiver("A2")
        q_a2_z2 = mq.coulomb_orbifold_quiver(q_a2, 2)
        assert q_a2_z2.is_isomorphic(q_a2.coulomb_orbifold(2))
        assert q_a2_z2.dim_cb == 2

        hs_a2_ref = q_a2.coulomb_hs(order=2, refined=True)
        z1, z2 = hs_a2_ref.fugacities
        molien_a2_z2 = mq.integrate_series(
            hs_a2_ref,
            fugacities=[z1, z2],
            conjugacy_classes=[(1, [1, 1]), (1, [-1, 1])],
        ).unrefine()
        hs_a2_z2 = q_a2_z2.coulomb_hs(order=2)
        assert hs_a2_z2 == 1 + 4 * t + 15 * t**2
        assert hs_a2_z2 == molien_a2_z2

        # Identity at quotient_order=1, explicit single-node cycle_nodes, and
        # validation guards.
        assert q_a2.coulomb_orbifold(1).is_isomorphic(q_a2)
        q_a1_single = q_a1.coulomb_orbifold(3, cycle_nodes=[0])
        assert q_a1_single.coulomb_hs(order=2) == q_a5_fn.coulomb_hs(order=2)

        with pytest.raises(ValueError, match="quotient_order must be >= 1"):
            mq.coulomb_orbifold_quiver(q_a1, 0)

    def test_nsl_leg_implosion_orientation_and_odd_os_staircase_legs(
        self,
    ) -> None:
        """Verify NSL implosion orientation invariance and odd OS legs."""
        q_lo = Quiver([1, 2, 1], [(0, 1, 1), (1, 2, (1, 2, 1))])
        q_hi = Quiver([1, 2, 1], [(0, 1, (1, 1, 2)), (1, 2, 1)])
        imp_lo = mq.implosion_quiver(q_lo, leg_nodes=[0, 1])
        imp_hi = mq.implosion_quiver(q_hi, leg_nodes=[2, 1])
        assert imp_lo.status == "Good"
        assert imp_hi.status == "Good"
        assert imp_lo.is_isomorphic(imp_hi)

        q_odd6 = mq.t_so_odd([1] * 6)
        legs_odd6 = q_odd6.maximal_legs()
        assert len(legs_odd6) == 1
        assert legs_odd6[0].group == "USp(4)"
        assert legs_odd6[0].family == "os"
        poly_odd6 = mq.polymerize_quivers(q_odd6, q_odd6, group="USp(4)")
        assert poly_odd6.dim_cb == 2 * q_odd6.dim_cb - 10
