"""Tests for Dynkin/quotient catalogs, T_rho^sigma[G], and star mergers."""

from __future__ import annotations

import inspect
import json
import warnings
from pathlib import Path
from typing import Any

import pytest
import sympy as sp

import mqtools as mq


def test_generation_catalog_and_t_rho_sigma_exports() -> None:
    """Verify catalog, T_rho^sigma, and star-merger symbols on top-level API."""
    expected = (
        "dynkin_quiver",
        "affine_dynkin_quiver",
        "quotient_quiver",
        "dynkin_quivers",
        "affine_dynkin_quivers",
        "quotient_quivers",
        "DynkinDiagram",
        "AffineDynkinQuivers",
        "QuotientQuivers",
        "t_rho_sigma",
        "t_su",
        "t_so_even",
        "t_so_odd",
        "t_usp",
        "t_usp_prime",
        "star_quiver",
        "TRhoSigmaMerger",
        "star_quiver_database",
        "e7_quiver_database",
        "e8_quiver_database",
        "StarQuiverDatabase",
        "E7QuiverDatabase",
        "E8QuiverDatabase",
        "SubQuiverIterator",
    )
    for name in expected:
        assert hasattr(mq, name), f"Missing top-level export: {name}"
        assert name in mq.__all__, f"{name} missing from mqtools.__all__"


class TestDynkinAndQuotientCatalogs:
    """Verify finite/affine Dynkin factories, quotient templates, & catalogs."""

    def test_finite_dynkin_get_cartan_and_physics(self) -> None:
        """Verify finite Dynkin diagrams from Cartan and group names."""
        q_a3 = mq.DynkinDiagram.get("A3")
        assert q_a3.n == 3
        assert [n.rank for n in q_a3.nodes] == [1, 1, 1]
        assert mq.DynkinDiagram.get("A", 3).is_isomorphic(q_a3)
        assert mq.DynkinDiagram.get("SU(4)").is_isomorphic(q_a3)
        assert mq.DynkinDiagram.get("SU", 4).is_isomorphic(q_a3)
        assert mq.dynkin_quiver("A3").is_isomorphic(q_a3)
        assert mq.dynkin_quiver("SU(4)").is_isomorphic(q_a3)

        q_d4 = mq.DynkinDiagram.get("D4")
        assert q_d4.n == 4
        assert mq.DynkinDiagram.get("D", 4).is_isomorphic(q_d4)
        assert mq.DynkinDiagram.get("SO(8)").is_isomorphic(q_d4)

        q_b3 = mq.DynkinDiagram.get("B3")
        assert q_b3.n == 3
        assert mq.DynkinDiagram.get("SO(7)").is_isomorphic(q_b3)

        q_c2 = mq.DynkinDiagram.get("C2")
        assert q_c2.n == 2
        assert mq.DynkinDiagram.get("USp(4)").is_isomorphic(q_c2)

        for exc in ("E6", "E7", "E8", "F4", "G2"):
            q_exc = mq.DynkinDiagram.get(exc)
            assert q_exc.n == int(exc[1:])

    def test_affine_dynkin_get_cartan_and_physics(self) -> None:
        """Verify affine Dynkin quivers from Cartan and group names."""
        q_e6 = mq.AffineDynkinQuivers.get("E6")
        assert q_e6.n == 7
        assert mq.AffineDynkinQuivers.get("E6^(1)").is_isomorphic(q_e6)
        assert mq.AffineDynkinQuivers.get("E", 6).is_isomorphic(q_e6)
        assert mq.affine_dynkin_quiver("E6").is_isomorphic(q_e6)
        assert mq.dynkin_quiver("E6", affine=True).is_isomorphic(q_e6)
        assert mq.Quiver.affine("E6").is_isomorphic(q_e6)
        assert mq.Quiver.from_dynkin("E6", affine=True).is_isomorphic(q_e6)

        q_a3_aff = mq.affine_dynkin_quiver("SU(4)")
        assert q_a3_aff.is_isomorphic(mq.AffineDynkinQuivers.get("A3"))

    def test_low_rank_classical_isomorphisms(self) -> None:
        """Verify B1 ~ C1 ~ A1, B2 ~ C2, and D3 ~ A3 routing."""
        assert mq.DynkinDiagram.get("B1").is_isomorphic(
            mq.DynkinDiagram.get("A1")
        )
        assert mq.DynkinDiagram.get("C1").is_isomorphic(
            mq.DynkinDiagram.get("A1")
        )
        assert mq.DynkinDiagram.get("B2").is_isomorphic(
            mq.DynkinDiagram.get("C2")
        )
        assert mq.DynkinDiagram.get("SO(5)").is_isomorphic(
            mq.DynkinDiagram.get("C2")
        )
        assert mq.DynkinDiagram.get("D3").is_isomorphic(
            mq.DynkinDiagram.get("A3")
        )
        assert mq.DynkinDiagram.get("SO(6)").is_isomorphic(
            mq.DynkinDiagram.get("A3")
        )

        assert mq.AffineDynkinQuivers.get("B2").is_isomorphic(
            mq.AffineDynkinQuivers.get("C2")
        )
        assert mq.AffineDynkinQuivers.get("D3").is_isomorphic(
            mq.AffineDynkinQuivers.get("A3")
        )

        with pytest.raises(ValueError, match="semisimple"):
            mq.DynkinDiagram.get("D2")
        with pytest.raises(ValueError, match="semisimple"):
            mq.AffineDynkinQuivers.get("SO(4)")

    def test_scaling_factor_k_and_catalog_persistence(
        self, tmp_path: Path
    ) -> None:
        """Verify rank scaling `k`, `.save()`, and `summary(max_rows=...)`.

        Args:
            tmp_path (Path): Temporary directory fixture.
        """
        q_scaled = mq.affine_dynkin_quiver("E6", k=2)
        q_base = mq.affine_dynkin_quiver("E6")
        assert [n.rank for n in q_scaled.nodes] == [
            2 * n.rank for n in q_base.nodes
        ]
        q_fin_scaled = mq.dynkin_quiver("A3", k=3)
        assert [n.rank for n in q_fin_scaled.nodes] == [3, 3, 3]

        dyn1 = mq.dynkin_quivers(rank_limit=2, algebra="A", k=1)
        dyn2 = mq.dynkin_quivers(rank_limit=2, algebra="A", k=2)
        aff1 = mq.affine_dynkin_quivers(rank_limit=2, algebra="A", k=1)
        aff2 = mq.affine_dynkin_quivers(rank_limit=2, algebra="A", k=2)
        quo1 = mq.quotient_quivers(rank_limit=4, algebra="D", k=1)
        quo2 = mq.quotient_quivers(rank_limit=4, algebra="D", k=2)

        assert [[nd.rank for nd in q.nodes] for q in dyn2] == [
            [2 * nd.rank for nd in q.nodes] for q in dyn1
        ]
        assert [[nd.rank for nd in q.nodes] for q in aff2] == [
            [2 * nd.rank for nd in q.nodes] for q in aff1
        ]
        assert [[nd.rank for nd in q.nodes] for q in quo2] == [
            [2 * nd.rank for nd in q.nodes] for q in quo1
        ]

        for bad_k in (0, -1):
            with pytest.raises(ValueError, match="k must be"):
                mq.dynkin_quivers(rank_limit=2, k=bad_k)
            with pytest.raises(ValueError, match="k must be"):
                mq.affine_dynkin_quivers(rank_limit=2, k=bad_k)
            with pytest.raises(ValueError, match="k must be"):
                mq.quotient_quivers(rank_limit=3, k=bad_k)
        with pytest.raises(TypeError, match="k must be"):
            mq.dynkin_quivers(rank_limit=2, k=True)

        for idx, cat in enumerate((dyn2, aff2, quo2)):
            p_mqdb = cat.save(tmp_path / f"cat_{idx}.mqdb")
            loaded = mq.load(p_mqdb)
            assert loaded.k == 2
            assert len(loaded) == len(cat)
            assert "... (" in cat.summary(max_rows=1)

            p_json = cat.save(tmp_path / f"cat_{idx}.json")
            raw_payload = json.loads(p_json.read_text(encoding="utf-8"))
            raw_payload.pop("k", None)
            p_json.write_text(json.dumps(raw_payload), encoding="utf-8")
            assert mq.load(p_json).k == 1

        star_db = mq.E7QuiverDatabase(N=6)
        p_star = star_db.save(tmp_path / "star_e7.mqdb")
        loaded_star = mq.load(p_star)
        assert len(loaded_star) == len(star_db)
        assert "... (" in star_db.summary(max_rows=1)

    def test_dynkin_and_quotient_sequence_protocols_and_tuple_specs(
        self,
    ) -> None:
        """Verify tuple specs, filters, slicing, and indexing on catalogs."""
        aff_db = mq.AffineDynkinQuivers(rank_algebra=4, algebra="A")
        assert aff_db.rank_limit == 4
        assert aff_db.rank_algebra == 4
        assert len(aff_db) == 4
        assert aff_db.count() == 4
        assert isinstance(aff_db[0], mq.Quiver)
        assert len(aff_db[:2]) == 2
        assert "AffineDynkinQuivers" in repr(aff_db)

        fin_db = mq.DynkinDiagram(rank_limit=4, algebra=["A2", "D4"])
        assert len(fin_db) == 2
        assert isinstance(fin_db[0], mq.Quiver)
        assert len(fin_db.to_list()) == 2
        assert "DynkinDiagram" in repr(fin_db)

        assert mq.dynkin_quiver(("F", 4)).is_isomorphic(mq.dynkin_quiver("F4"))
        assert mq.affine_dynkin_quiver(("D", 4), k=2).is_scaled_affine()
        assert mq.quotient_quiver(("C", 3)).is_isomorphic(
            mq.quotient_quiver("USp(6)")
        )

        tup_spec: Any = ("A", 3)
        with pytest.raises(ValueError, match="tuple specification"):
            mq.dynkin_quiver(tup_spec, 3)
        with pytest.raises(ValueError, match="tuple specification"):
            mq.quotient_quiver(tup_spec, 3)

        fin_cat = mq.dynkin_quivers(
            rank_limit=6, algebra=["SO", "E"], min_cb=4, max_cb=10
        )
        assert fin_cat.names == ["D4", "D5", "D6", "E6", "B4", "B5", "B6"]
        assert len(fin_cat) == fin_cat.count() == 7
        assert len(fin_cat[1:4]) == 3
        assert len(fin_cat.items()) == 7
        assert fin_cat["SO(10)"].is_isomorphic(mq.dynkin_quiver("D5"))
        assert "DynkinDiagram" in fin_cat.summary()
        assert "<table" in fin_cat._repr_html_()

        with pytest.raises(KeyError, match="E8"):
            _ = fin_cat["E8"]

        pos_alg: Any = "A"
        assert mq.DynkinDiagram(4, pos_alg).count() == 4
        assert mq.AffineDynkinQuivers(4, pos_alg).count() == 4
        assert len(list(mq.DynkinDiagram(4, ("A", "D")))) == 5

        aff_cat = mq.affine_dynkin_quivers(
            rank_limit=8, algebra=["Spin", "G"], min_cb=3, max_cb=6
        )
        assert "D4^(1)" in aff_cat.names
        assert "G2^(1)" in aff_cat.names
        assert aff_cat["D4"].dim_cb() == 5
        assert "<table" in aff_cat._repr_html_()

        quot_cat = mq.quotient_quivers(
            rank_limit=3, algebra=["SU", "SO"], min_cb=3, max_cb=15
        )
        assert quot_cat.names == [
            "SU(2)",
            "SU(3)",
            "SU(4)",
            "SO(4)",
            "SO(5)",
            "SO(6)",
        ]
        assert quot_cat["A3"].is_isomorphic(mq.quotient_quiver("SU(4)"))
        assert len(quot_cat[:2]) == 2
        assert "QuotientQuivers" in quot_cat.summary()
        assert "<table" in quot_cat._repr_html_()

        quot_os = mq.QuotientQuivers(orthosymplectic=True)
        assert quot_os.names == ["SU(2)", "SU(3)", "G2", "SO(7)"]
        assert quot_os["SO(7)"].graph_type == "OS"

    def test_quotient_quiver_templates_and_quiver_quotient_method(
        self,
    ) -> None:
        """Verify classical/OS quotient templates and `Quiver.quotient()`."""
        q_su3 = mq.QuotientQuivers.get("SU(3)")
        assert [n.rank for n in q_su3.nodes] == [1, 2, 3, 2, 1]
        assert mq.QuotientQuivers.get("A", 2).is_isomorphic(q_su3)
        assert mq.QuotientQuivers.get("A2").is_isomorphic(q_su3)
        assert mq.quotient_quiver("SU(3)").is_isomorphic(q_su3)

        q_usp4 = mq.QuotientQuivers.get("USp(4)")
        assert [n.rank for n in q_usp4.nodes] == [1, 2, 3, 4]
        assert mq.QuotientQuivers.get("C", 2).is_isomorphic(q_usp4)
        assert mq.QuotientQuivers.get("C2").is_isomorphic(q_usp4)

        q_so8 = mq.QuotientQuivers.get("SO(8)")
        assert [n.rank for n in q_so8.nodes] == [1, 2, 3, 4, 5, 6, 7]
        assert mq.QuotientQuivers.get("D", 4).is_isomorphic(q_so8)

        q_so7 = mq.QuotientQuivers.get("SO(7)")
        assert [n.rank for n in q_so7.nodes] == [1, 2, 3, 4, 5, 6]
        assert mq.QuotientQuivers.get("B", 3).is_isomorphic(q_so7)

        q_so2 = mq.QuotientQuivers.get("SO(2)")
        assert [n.rank for n in q_so2.nodes] == [1]
        assert mq.QuotientQuivers.get("D1").is_isomorphic(q_so2)

        assert mq.QuotientQuivers.get("SU(2)").n == 3
        assert mq.QuotientQuivers.get("USp(2)").n == 2
        assert mq.QuotientQuivers.get("SO(6)").n == 5
        assert mq.QuotientQuivers.get("SU(4)").n == 7

        q_so7_os = mq.QuotientQuivers.get("SO(7)", orthosymplectic=True)
        assert q_so7_os.graph_type == "OS"
        assert mq.QuotientQuivers.get(
            "B3", orthosymplectic=True
        ).is_isomorphic(q_so7_os)
        assert mq.QuotientQuivers.get("SO(7)_OS").is_isomorphic(q_so7_os)
        assert mq.QuotientQuivers.get("G2").graph_type == "OS"

        e8 = mq.AffineDynkinQuivers.get("E8")
        res = e8.quotient(rank_limit=3)
        assert len(res) > 0
        names = [name for name, _ in res]
        assert "SU(2)" in names

    def test_catalog_builder_validation_signatures_and_subquiver_iterator(
        self,
    ) -> None:
        """Verify catalog guards, annotations, and `SubQuiverIterator`."""
        bad_rank_str: Any = "E"
        bad_alg_int: Any = 123
        bad_alg_seq: Any = (1, 2)
        with pytest.raises(TypeError, match="rank_limit must be an integer"):
            mq.AffineDynkinQuivers(bad_rank_str)
        with pytest.raises(TypeError, match="algebra must be a str"):
            mq.AffineDynkinQuivers(algebra=bad_alg_int)
        with pytest.raises(TypeError, match="Positional algebra sequence"):
            mq.DynkinDiagram(8, bad_alg_seq)
        with pytest.raises(ValueError, match="rank_limit must be >= 1"):
            mq.QuotientQuivers(rank_limit=0)

        for fn in (
            lambda: mq.AffineDynkinQuivers.get_an(0),
            lambda: mq.DynkinDiagram.get_an(0),
            lambda: mq.QuotientQuivers.get_usp_2n(0),
            lambda: mq.QuotientQuivers.get_so_2n(0),
            lambda: mq.QuotientQuivers.get_so_2n_plus_1(0),
        ):
            with pytest.raises(ValueError, match=">= 1"):
                fn()

        annots = {
            inspect.signature(fn).parameters["min_hb"].annotation
            for fn in (
                mq.AffineDynkinQuivers,
                mq.DynkinDiagram,
                mq.QuotientQuivers,
                mq.affine_dynkin_quivers,
                mq.dynkin_quivers,
                mq.quotient_quivers,
            )
        }
        assert len(annots) == 1

        assert "admissible" in (mq.StarQuiverDatabase.__iter__.__doc__ or "")
        assert "admissible" in (mq.StarQuiverDatabase.count.__doc__ or "")
        quo_doc = " ".join(
            (
                (mq.QuotientQuivers.__doc__ or "")
                + " "
                + (mq.QuotientQuivers.__init__.__doc__ or "")
            ).split()
        )
        assert "(family, wl_hash)" in quo_doc

        for fn in (
            mq.AffineDynkinQuivers.get_bn,
            mq.AffineDynkinQuivers.get_cn,
            mq.AffineDynkinQuivers.get_dn,
            mq.DynkinDiagram.get_bn,
            mq.DynkinDiagram.get_cn,
            mq.DynkinDiagram.get_dn,
        ):
            ret_annot = str(inspect.signature(fn).return_annotation)
            assert "None" in ret_annot
            assert "Quiver | None" in (fn.__doc__ or "")

        q_d4 = mq.DynkinDiagram.get("D4")
        it = mq.SubQuiverIterator(q_d4, min_nodes=2, max_nodes=3)
        assert len(it) == it.count() == 6
        assert [q.n for q in it] == [2, 2, 2, 3, 3, 3]
        assert len(it[:2]) == 2
        assert "SubQuiverIterator" in repr(it)


class TestTRhoSigmaBuildersAndRankIntervals:
    """Verify classical T_rho^sigma[G] builders, s-rule, and mirror series."""

    def test_t_su_and_classical_flexible_signatures(self) -> None:
        """Verify 1-arg, 2-arg, and 3-arg signatures on `t_su` and OSp `t_*`."""
        q1 = mq.t_su([2, 1, 1], [1, 1, 1, 1])
        q2 = mq.t_su([2, 1, 1])
        q3 = mq.t_su(4, [2, 1, 1], [1, 1, 1, 1])
        q4 = mq.t_su(4, [2, 1, 1])
        assert q1.is_isomorphic(q2)
        assert q1.is_isomorphic(q3)
        assert q1.is_isomorphic(q4)

        q_full = mq.t_su(4)
        assert q_full.is_isomorphic(mq.t_su([1, 1, 1, 1], [1, 1, 1, 1]))

        assert mq.t_so_even(4).is_isomorphic(mq.t_so_even([1, 1, 1, 1]))
        assert mq.t_so_even(4, [2, 2]).is_isomorphic(mq.t_so_even([2, 2]))

        assert mq.t_usp(4).is_isomorphic(
            mq.t_usp([1, 1, 1, 1, 1], [1, 1, 1, 1])
        )
        assert mq.t_usp(4, [2, 2, 1]).is_isomorphic(mq.t_usp([2, 2, 1]))

        assert mq.t_so_odd(5).is_isomorphic(
            mq.t_so_odd([1, 1, 1, 1], [1, 1, 1, 1, 1])
        )
        assert mq.t_so_odd(5, [2, 2]).is_isomorphic(mq.t_so_odd([2, 2]))

        assert mq.t_usp_prime(4).is_isomorphic(mq.t_usp_prime([1, 1, 1, 1]))
        assert mq.t_usp_prime(4, [2, 2]).is_isomorphic(mq.t_usp_prime([2, 2]))

        expected_phrase = (
            "Optional third positional argument for sigma in the legacy "
            "(N, rho, sigma) calling convention when the first argument is "
            "an integer N."
        )
        for meth in (
            mq.Quiver.t_su,
            mq.Quiver.t_so_even,
            mq.Quiver.t_usp,
            mq.Quiver.t_so_odd,
            mq.Quiver.t_usp_prime,
        ):
            assert meth.__doc__ is not None
            assert expected_phrase in " ".join(meth.__doc__.split())

    def test_unified_t_rho_sigma_unframed_guard_and_rank_helpers(self) -> None:
        """Verify unified `t_rho_sigma`, unframed guard, and `r_*` helpers."""
        q_su = mq.t_rho_sigma([2, 1, 1], [1, 1, 1, 1], algebra="SU")
        assert q_su.is_isomorphic(mq.t_su([2, 1, 1]))
        assert mq.t_rho_sigma([2, 1, 1], algebra="A").is_isomorphic(q_su)
        assert mq.t_rho_sigma([2, 1, 1], algebra="SU(4)").is_isomorphic(q_su)
        assert mq.t_rho_sigma(algebra="SU(4)").is_isomorphic(mq.t_su(4))
        assert mq.t_rho_sigma(n=4, algebra="A").is_isomorphic(mq.t_su(4))

        q_unf = mq.t_rho_sigma(4, algebra="SU", framed=False)
        q_cls = mq.Quiver.t_rho_sigma(4, algebra="SU", framed=False)
        assert [nd.label for nd in q_unf.nodes] == [
            "U(1)",
            "U(2)",
            "U(3)",
            "U(1)",
        ]
        assert all(not nd.is_flavor for nd in q_unf.nodes)
        assert q_unf.dim_cb == 6
        assert q_unf.is_isomorphic(q_cls)

        q_unframed = mq.t_rho_sigma([2, 1, 1], algebra="SU", framed=False)
        assert [n.label for n in q_unframed.nodes] == ["U(1)", "U(2)", "U(1)"]
        assert q_unframed.dim_cb == 3
        assert all(not n.is_flavor for n in q_unframed.nodes)

        for fam in ("USp", "SO_even", "USp_prime"):
            with pytest.raises(ValueError, match="only supported for unitary"):
                mq.t_rho_sigma(4, algebra=fam, framed=False)
        with pytest.raises(ValueError, match="only supported for unitary"):
            mq.t_rho_sigma(5, algebra="SO_odd", framed=False)

        assert mq.t_rho_sigma([2, 2], algebra="D").is_isomorphic(
            mq.t_so_even([2, 2])
        )
        assert mq.t_rho_sigma([2, 2], algebra="SO(4)").is_isomorphic(
            mq.t_so_even([2, 2])
        )
        assert mq.t_rho_sigma([2, 2, 1], algebra="C").is_isomorphic(
            mq.t_usp([2, 2, 1])
        )
        assert mq.t_rho_sigma([2, 2, 1], algebra="USp(4)").is_isomorphic(
            mq.t_usp([2, 2, 1])
        )
        assert mq.t_rho_sigma([2, 2], algebra="B").is_isomorphic(
            mq.t_so_odd([2, 2])
        )
        assert mq.t_rho_sigma([2, 2], algebra="SO(5)").is_isomorphic(
            mq.t_so_odd([2, 2])
        )
        assert mq.t_rho_sigma([2, 2], algebra="USp_prime").is_isomorphic(
            mq.t_usp_prime([2, 2])
        )

        assert mq.Quiver.t_rho_sigma([2, 2, 1], algebra="USp").is_isomorphic(
            mq.t_usp([2, 2, 1])
        )
        assert mq.Quiver.t_rho_sigma([2, 2], algebra="SO_odd").is_isomorphic(
            mq.t_so_odd([2, 2])
        )

        bad_float_rank: Any = 2.5
        for fn in (mq.r_o_even, mq.r_o_odd, mq.r_usp):
            with pytest.raises(TypeError, match="Rank parameter"):
                fn(True)
            with pytest.raises(TypeError, match="Rank parameter"):
                fn(bad_float_rank)
            with pytest.raises(ValueError, match="Rank parameter"):
                fn(-1)

    def test_slodowy_slice_coulomb_and_higgs_dimensions(self) -> None:
        """Verify Slodowy slice Coulomb and Higgs quaternionic dimensions."""
        q = mq.t_rho_sigma([1, 1, 1, 1], [2, 1, 1], algebra="SU")
        orb_sigma_v = mq.get_nilpotent_orbit(
            "A3", mq.spaltenstein_dual([2, 1, 1], "A")
        )
        orb_rho_v = mq.get_nilpotent_orbit(
            "A3", mq.spaltenstein_dual([1, 1, 1, 1], "A")
        )
        orb_sigma = mq.get_nilpotent_orbit("A3", [2, 1, 1])
        orb_rho = mq.get_nilpotent_orbit("A3", [1, 1, 1, 1])

        assert (
            q.dim_cb
            == orb_sigma_v.quaternionic_dim - orb_rho.quaternionic_dim
            == 5
        )
        assert (
            q.dim_hb
            == orb_rho_v.quaternionic_dim - orb_sigma.quaternionic_dim
            == 3
        )

    def test_leading_zero_rank_boundary_mirror_pair(self) -> None:
        """Verify `T_[2,1,1]^[2,2][SU(4)]` retains positive tail nodes."""
        with pytest.deprecated_call():
            assert mq.t_su_ranks((2, 1, 1), (2, 2)) == [(1, 2)]
        with pytest.deprecated_call():
            assert mq.t_su_ranks((2, 2), (2, 1, 1)) == [(1, 2)]

        q_a = mq.t_su((2, 1, 1), (2, 2))
        q_b = mq.t_su((2, 2), (2, 1, 1))
        assert [nd.label for nd in q_a.nodes] == ["U(1)", "[U(2)]"]
        assert q_a.is_isomorphic(q_b)
        assert q_a.coulomb_hs(order=5) == q_b.higgs_hs(order=5)

    def test_s_rule_violation_returns_empty_without_witten_anomaly(
        self,
    ) -> None:
        """Verify non-dominant partition pairs yield empty quivers cleanly."""
        assert mq.t_su([3, 3], [3, 1, 1, 1]).n == 0
        assert mq.t_so_even([4, 4], [3, 1, 1, 1, 1, 1]).n == 0
        assert mq.t_usp([2, 2, 1], [4]).n == 0
        assert mq.t_so_odd([4], [2, 2, 1]).n == 0
        assert mq.t_usp_prime([4], [2, 2]).n == 0

    def test_interior_zero_rank_interval_preserves_disconnected_components(
        self,
    ) -> None:
        """Verify interior `N_j == 0` splits product quivers cleanly."""
        rho = [3, 3, 1, 1, 1]
        sigma = [4, 3, 1, 1]
        q_e = mq.t_su(rho, sigma)
        q_m = mq.t_su(sigma, rho)

        exp_cb = (
            mq.dim_su(mq.dual_partition(sigma)) - mq.dim_su(rho)
        ) // 2
        exp_hb = (
            mq.dim_su(mq.dual_partition(rho)) - mq.dim_su(sigma)
        ) // 2
        assert q_e.dim_cb() == q_m.dim_hb() == exp_cb == 3
        assert q_e.dim_hb() == q_m.dim_cb() == exp_hb == 2
        assert q_e.coulomb_hs(order=4) == q_m.higgs_hs(order=4)
        assert q_e.higgs_hs(order=4) == q_m.coulomb_hs(order=4)

    def test_trivial_so_even_equal_dual_partitions_strip_isolated_so1(
        self,
    ) -> None:
        """Verify `sigma^T == rho` in `SO(6)` yields an empty 0-dim quiver."""
        q_triv = mq.t_so_even([1, 1, 1, 1, 1, 1], [5, 1])
        assert len(q_triv.nodes) == 0
        assert q_triv.dim_cb() == 0
        assert q_triv.dim_hb() == 0

    def test_orthosymplectic_mirror_symmetry_and_usp_prime_projection(
        self,
    ) -> None:
        """Verify `SO(5) <-> USp(4)` 3d mirror series and `USp'(6)` parity."""
        q_so5 = mq.t_so_odd([2, 2], [1, 1, 1, 1, 1])
        q_usp4 = mq.t_usp([1, 1, 1, 1, 1], [2, 2])
        assert q_so5.coulomb_hs(order=3, half_integer=False) == q_usp4.higgs_hs(
            order=3
        )
        assert q_usp4.coulomb_hs(order=3, half_integer=False) == q_so5.higgs_hs(
            order=3
        )

        q_uspp6 = mq.t_usp_prime([4, 2], [1, 1, 1, 1, 1, 1])
        q_usp6 = mq.t_usp([3, 3, 1], [1, 1, 1, 1, 1, 1])
        hs_p = q_uspp6.higgs_hs(order=3)
        hs_c = q_usp6.higgs_hs(order=3)
        assert [hs_p[k] for k in range(4)] == [hs_c[k] for k in range(4)]
        assert hs_p[1.5] == 14


class TestOrthogonalGlobalFormsInTRhoSigma:
    """Verify `SO`/`Spin`/`O`/`Pin` global forms in `T_rho^sigma[G]`."""

    def test_default_ortho_global_form_backward_compatibility(self) -> None:
        """Default `ortho_global_form=None` keeps connected `SO(N)` nodes."""
        q_odd = mq.t_so_odd(5)
        assert [n.label for n in q_odd.nodes] == [
            "SO(1)",
            "USp(2)",
            "SO(3)",
            "USp(4)",
            "[SO(5)]",
        ]
        assert all(n.global_form is None for n in q_odd.nodes)
        assert all(n.discrete_theta is None for n in q_odd.nodes)

        q_star = mq.star_quiver(
            [[2, 2], [2, 1, 1]], central_node_type="SO_odd"
        )
        assert q_star[0].label == "SO(5)"
        assert q_star[0].global_form is None
        assert sorted(q_star.get_generating_partitions()) == [
            [2, 1, 1],
            [2, 2],
        ]

    def test_o_plus_and_so_ortho_global_form_higgs_and_mirror_symmetry(
        self,
    ) -> None:
        """Verify `O+` vs `SO` Higgs and Coulomb mirror Hilbert series."""
        t = sp.Symbol("t")

        q_b1_o = mq.t_so_odd(3, ortho_global_form="O+")
        assert [n.label for n in q_b1_o.nodes] == [
            "O+(1)",
            "USp(2)",
            "[SO(3)]",
        ]
        hs_b1 = q_b1_o.higgs_hs(order=3).expr
        assert sp.expand(hs_b1 - (1 + 3 * t + 5 * t**2 + 7 * t**3)) == 0

        q_b2_o = mq.Quiver.t_so_odd(5, ortho_global_form="O+")
        assert [n.label for n in q_b2_o.nodes] == [
            "O+(1)",
            "USp(2)",
            "O+(3)",
            "USp(4)",
            "[SO(5)]",
        ]
        res_b2_hb = mq.hilbert_series_higgs_branch(q_b2_o, order=2)
        res_c2_cb = mq.hilbert_series_coulomb_branch(
            mq.t_usp(4), order=2, half_integer=False
        )
        hs_b2_hb = res_b2_hb.expr.subs(res_b2_hb.grading_var, t)
        hs_c2_cb = res_c2_cb.expr.subs(res_c2_cb.grading_var, t)
        assert sp.expand(hs_b2_hb - (1 + 10 * t + 54 * t**2)) == 0
        assert sp.expand(hs_b2_hb - hs_c2_cb) == 0

        q_usp_p4 = mq.t_usp_prime(4, ortho_global_form="O+")
        assert q_usp_p4.status == "Bad"
        hs_usp_p4 = q_usp_p4.higgs_hs(order=2).expr
        assert sp.expand(hs_usp_p4 - (1 + 10 * t + 54 * t**2)) == 0

        # Barbasch--Vogan special-piece equality vs regular cone Pfaffians in
        # B_3 (arXiv:1711.02378, arXiv:1804.01108): d_BV([2, 1^4]) = [5, 1, 1]
        # (subregular, dim_H = 8) shares its Higgs branch with special-piece
        # partner T_[2,2,1,1][SO(7)], whereas T_[1^6][SO(7)] realizes the
        # regular nilpotent cone [7] (dim_H = 9) and differs by 7*t^3 (the
        # seven 6x6 principal Pfaffian ideal generators in the 7 of SO(7)).
        q_b3_sub = mq.t_rho_sigma(
            [2, 1, 1, 1, 1], algebra="SO(7)", ortho_global_form="O+"
        )
        q_b3_sp = mq.t_rho_sigma(
            [2, 2, 1, 1], algebra="SO(7)", ortho_global_form="O+"
        )
        hs_b3_sub3 = q_b3_sub.higgs_hs(order=3).expr
        hs_b3_sp3 = q_b3_sp.higgs_hs(order=3).expr
        hs_b3_reg3 = mq.t_so_odd(7, ortho_global_form="O+").higgs_hs(
            order=3
        ).expr
        assert (
            sp.expand(hs_b3_sub3 - (1 + 21 * t + 230 * t**2 + 1743 * t**3))
            == 0
        )
        assert sp.expand(hs_b3_sub3 - hs_b3_sp3) == 0
        assert sp.expand(hs_b3_reg3 - hs_b3_sub3 - 7 * t**3) == 0

        cb_so = mq.t_so_odd([2, 2], [1] * 5, ortho_global_form="SO").coulomb_hs(
            order=2
        )
        hb_usp = mq.t_usp([1] * 5, [2, 2], ortho_global_form="SO").higgs_hs(
            order=2
        )
        assert str(cb_so.expr) == str(hb_usp.expr) == "3*t**2 + t + 1"
        cb_op = mq.t_so_odd([2, 2], [1] * 5, ortho_global_form="O+").coulomb_hs(
            order=2
        )
        hb_op = mq.t_usp([1] * 5, [2, 2], ortho_global_form="O+").higgs_hs(
            order=2
        )
        assert str(cb_op.expr) != str(hb_op.expr)

    def test_per_slot_parity_and_eager_ortho_global_form_validation(
        self,
    ) -> None:
        """Verify per-slot/parity schedules and eager global-form validation."""
        q_mix = mq.t_so_odd(
            [2, 2, 1, 1],
            ortho_global_form=["O+", "SO"],
            flavor_global_form="O+",
        )
        assert [n.label for n in q_mix.nodes] == [
            "O+(1)",
            "USp(2)",
            "SO(3)",
            "USp(4)",
            "[O+(7)]",
        ]

        q_map = mq.t_so_odd([2, 2, 1, 1], ortho_global_form={0: "O-"})
        assert [n.label for n in q_map.nodes] == [
            "O-(1)",
            "USp(2)",
            "SO(3)",
            "USp(4)",
            "[SO(7)]",
        ]

        q_par = mq.t_so_odd(
            [1, 1, 1, 1, 1, 1],
            [3, 2, 2],
            ortho_global_form="odd_O+",
            flavor_global_form="even_O+",
        )
        ortho_gauge_labels = [
            n.label
            for n in q_par.nodes
            if not n.is_flavor and n.algebra == "SO"
        ]
        assert ortho_gauge_labels == ["O+(1)", "O+(3)", "SO(4)"]

        with pytest.raises(ValueError, match="ortho_global_form length"):
            mq.t_so_odd(5, ortho_global_form=["O+"])
        with pytest.raises(ValueError, match="out of range"):
            mq.t_so_odd(5, ortho_global_form={5: "O+"})
        with pytest.raises(
            ValueError, match="only supported for orthosymplectic"
        ):
            mq.t_rho_sigma(4, algebra="SU", ortho_global_form="O+")
        with pytest.raises(
            ValueError, match="Unsupported orthogonal global form"
        ):
            mq.t_usp(4, flavor_global_form="INVALID_FORM")
        with pytest.raises(
            ValueError, match="Unsupported orthogonal global form"
        ):
            mq.t_so_even([5, 1], [1] * 6, ortho_global_form="INVALID_FORM")

        q_empty_ok = mq.t_so_even([5, 1], [1] * 6, ortho_global_form="O+")
        assert q_empty_ok.n == 0
        q_usp_ok = mq.t_usp(
            4, ortho_global_form="Spin", flavor_global_form="O+"
        )
        assert [str(nd) for nd in q_usp_ok.nodes] == [
            "Spin(2)",
            "USp(2)",
            "Spin(4)",
            "[USp(4)]",
        ]


class TestStarQuiverMergersAndDatabases:
    """Verify `star_quiver`, `TRhoSigmaMerger`, and `Star`/`E7`/`E8` DBs."""

    def test_star_quiver_passthrough_and_all_five_hubs(self) -> None:
        """Verify `star_quiver` passthrough, trivial legs, and all 5 hubs."""
        parts = [[1, 1, 1], [1, 1, 1], [1, 1, 1]]
        q = mq.star_quiver(parts)
        assert q.is_isomorphic(mq.TRhoSigmaMerger.merge(parts))
        assert q.is_isomorphic(mq.star_quiver(parts, algebra="SU"))
        assert q.is_isomorphic(mq.Quiver.star_quiver(parts))
        assert q.generating_partitions == parts

        q_pass = mq.TRhoSigmaMerger.merge(q)
        assert q_pass.is_isomorphic(q)
        assert q_pass.generating_partitions == parts

        q_two = mq.star_quiver([[1, 1, 1], [1, 1, 1]], "U")
        q_with_triv = mq.star_quiver([[1, 1, 1], [1, 1, 1], [3]], "U")
        assert q_with_triv.is_isomorphic(q_two)

        with pytest.raises(ValueError, match="not a valid D-partition"):
            mq.star_quiver([[1, 1, 1, 1], [4]], "SO_even")
        bad_leg_list: Any = ["bad"]
        with pytest.raises(
            TypeError, match="integer partition sequence or Quiver"
        ):
            mq.star_quiver(bad_leg_list)
        with pytest.raises(TypeError, match="elements must be integers"):
            mq.star_quiver([[True, 1]])
        with pytest.raises(ValueError, match="non-negative"):
            mq.star_quiver([[-1, 2]])

        cases = [
            ("U", [[1, 1, 1]] * 3, 11, 1),
            ("USp", [[1] * 5, [1] * 5, [3, 1, 1]], 11, 1),
            ("SO_even", [[1] * 6, [1] * 6, [3, 1, 1, 1]], 17, 1),
            ("SO_even", [[1] * 8, [1] * 8, [5, 3]], 29, 1),
            ("SO_odd", [[2, 2]] * 4, 6, 2),
            ("USp_prime", [[2, 2, 2]] * 3, 12, 3),
        ]
        for hub, leg_parts, exp_cb, exp_hb in cases:
            q_hub = mq.star_quiver(leg_parts, central_node_type=hub)
            assert q_hub.is_good and q_hub.is_star_shaped()
            assert q_hub.dim_cb() == exp_cb
            assert q_hub.dim_hb() == exp_hb
            recovered = mq.get_generating_partitions(q_hub)
            assert sorted(recovered) == sorted(leg_parts)

    def test_merger_preserves_global_forms_hs_kwargs_and_flavor_warnings(
        self,
    ) -> None:
        """Verify global forms, `hs_kwargs`, and multi-flavor leg warnings."""
        q_star = mq.Quiver.star_quiver(
            [[2, 2], [2, 1, 1], [1, 1, 1, 1]],
            central_node_type="O+(5)",
            ortho_global_form="O+",
        )
        assert q_star[0].label == "O+(5)"
        assert q_star[0].global_form == "O+"
        assert q_star[0].discrete_theta == "+"

        tail_ortho = [
            n
            for idx, n in enumerate(q_star.nodes)
            if idx > 0 and n.algebra == "SO"
        ]
        assert tail_ortho
        assert all(n.global_form == "O+" for n in tail_ortho)
        assert sorted(q_star.get_generating_partitions()) == [
            [1, 1, 1, 1],
            [2, 1, 1],
            [2, 2],
        ]

        q_spin_center = mq.star_quiver(
            [[1, 1, 1, 1], [1, 1, 1, 1]],
            central_node_type="SO_even",
            ortho_global_form="O-",
            central_global_form="Spin",
        )
        assert q_spin_center[0].label == "Spin(4)"
        assert [
            n.label for n in q_spin_center.nodes[1:] if n.algebra == "SO"
        ] == ["O-(2)", "O-(2)"]

        t_leg = mq.Quiver("(1)-[2]", hs_kwargs={"double_charge": True})
        with pytest.raises(ValueError, match="orthosymplectic"):
            mq.star_quiver([t_leg, t_leg], "U", ortho_global_form="BOGUS")
        with pytest.raises(ValueError, match="orthosymplectic"):
            mq.star_quiver([t_leg, t_leg], "U", flavor_global_form="O+")

        merged_dc = mq.star_quiver([t_leg, t_leg], "U")
        assert merged_dc.hs_kwargs == {"double_charge": True}

        t_flux_a = mq.Quiver("(1)-[2]", hs_kwargs={"max_flux": {0: 2}})
        t_flux_b = mq.Quiver("(1)-[2]", hs_kwargs={"max_flux": {0: 3}})
        merged_flux = mq.star_quiver([t_flux_a, t_flux_b], "U")
        assert merged_flux.hs_kwargs == {"max_flux": {1: 2, 2: 3}}

        t_conflict = mq.Quiver("(1)-[2]", hs_kwargs={"double_charge": False})
        with pytest.raises(ValueError, match="Conflicting hs_kwargs"):
            mq.star_quiver([t_leg, t_conflict], "U")

        os_leg = mq.t_so_even([1, 1, 1, 1])
        q_os_o = mq.star_quiver(
            [os_leg, os_leg], "SO_even", ortho_global_form="O+"
        )
        assert [str(nd) for nd in q_os_o.nodes] == [
            "SO(4)",
            "O+(2)",
            "USp(2)",
            "O+(2)",
            "USp(2)",
        ]
        so_leg_22 = mq.t_so_even([2, 2])
        with pytest.raises(
            ValueError, match="Unsupported orthogonal global form"
        ):
            mq.star_quiver(
                [so_leg_22, so_leg_22],
                "SO_even",
                ortho_global_form="BOGUS",
            )

        with warnings.catch_warnings(record=True) as caught_ok:
            warnings.simplefilter("always")
            q_std = mq.star_quiver([mq.t_su(3), mq.t_su(3)], "U")
        assert q_std[0].N == 3
        assert [
            w for w in caught_ok if issubclass(w.category, mq.MqtoolsWarning)
        ] == []

        leg_multi_dim = mq.t_su([1, 1, 1, 1], [2, 1, 1])
        assert mq.star_quiver([leg_multi_dim, leg_multi_dim], "U")[0].N == 2
        assert mq.star_quiver([leg_multi_dim, leg_multi_dim], "U(1)")[0].N == 1

        leg_dup_fl = mq.Quiver("[U(2)]-U(2)-[U(2)]")
        with pytest.warns(
            mq.MqtoolsWarning, match=r"2 \[U\(2\)\] flavor nodes"
        ):
            merged_dup = mq.star_quiver([leg_dup_fl, mq.t_su(2)], "U")
        assert merged_dup[0].N == 2

    def test_merger_preserves_all_quiver_features_on_custom_tails(
        self,
    ) -> None:
        """Verify merging custom `Quiver` legs preserves nodes & hyperedges."""
        leg1_g = mq.QuiverNode(
            N=2,
            algebra="SO",
            global_form="O-",
            is_rebalancing=True,
        )
        leg1_g.custom_tag = "leg_1"
        leg1 = mq.Quiver(
            [
                leg1_g,
                mq.QuiverNode(N=4, algebra="SO", is_flavor=True),
            ],
            [(0, 1, (1, 2, 3))],
            graph_type="OS",
            free_hypers=2,
        )
        leg1.add_matter(0, "antisymmetric", count=1, charge=2, traceless=True)
        leg1.graph.edges[0, 1]["custom_tag"] = "preserved"

        leg2_g0 = mq.QuiverNode(N=2, algebra="USp")
        leg2_g0.custom_tag = "leg_2"
        leg2 = mq.Quiver(
            [
                leg2_g0,
                mq.QuiverNode(N=4, algebra="SO", global_form="Pin-"),
                mq.QuiverNode(N=4, algebra="SO", is_flavor=True),
            ],
            [(0, 1, 1), (1, 2, 1)],
            graph_type="OS",
            free_hypers=3,
        )
        leg2.add_hyperedge([0, 2], multiplicity=1, matter="half")

        with pytest.raises(ValueError, match=r"Conflicting global_form='O\+'"):
            mq.TRhoSigmaMerger.merge(
                [leg1, leg2],
                central_node_type="SO_even",
                central_global_form="O+",
                central_discrete_theta="-",
            )

        merged = mq.TRhoSigmaMerger.merge(
            [leg1, leg2],
            central_node_type="SO_even",
            central_global_form="O",
            central_discrete_theta="-",
        )

        assert merged[0].label == "O-(4)"
        assert merged[0].global_form == "O-"
        assert merged[0].discrete_theta == "-"

        assert merged[1].label == "O-(2)"
        assert merged[1].is_rebalancing is True
        assert merged[1].custom_tag == "leg_1"
        assert merged[2].label == "USp(2)"
        assert merged[2].custom_tag == "leg_2"
        assert merged[3].label == "Pin-(4)"
        assert merged[3].discrete_theta == "-"

        assert merged.graph.edges[0, 1]["weight"] == (1, 3, 2)
        assert merged.graph.edges[0, 1]["custom_tag"] == "preserved"

        assert merged.graph.has_edge(1, 1)
        assert merged.graph.edges[1, 1]["weight"] == (
            1,
            2,
            "antisymmetric",
            True,
        )

        assert len(merged.hyperedges) == 1
        he = merged.hyperedges[0]
        assert set(he["nodes"]) == {0, 2}
        assert he["matter"] == "half"
        assert he["multiplicity"] == 1
        assert merged.free_hypers == 5

    def test_star_e7_e8_databases_protocols_hub_parsing_and_deduplication(
        self, tmp_path: Path
    ) -> None:
        """Verify `StarQuiverDatabase` and `E7`/`E8` protocols and filters.

        Args:
            tmp_path (Path): Temporary directory fixture.
        """
        db = mq.StarQuiverDatabase(N=3, k=3)
        assert db.count() == len(db) == 1
        first = db[0]
        assert isinstance(first, mq.Quiver)
        assert hasattr(first, "generating_partitions")
        assert len(first.generating_partitions) == 3
        assert "StarQuiverDatabase" in repr(db)

        parts_list = db.to_partitions()
        assert len(parts_list) == len(db)
        assert isinstance(parts_list[0], list)
        assert db.generate(as_quivers=False) == parts_list

        db_raw = mq.StarQuiverDatabase(N=3, k=3, as_quivers=False)
        assert isinstance(db_raw[0], list)

        e7_db = mq.E7QuiverDatabase(N=4, max_hb=30)
        assert len(e7_db) > 0
        q7 = e7_db[0]
        assert isinstance(q7, mq.Quiver)
        assert len(q7.generating_partitions) == 3
        assert "E7QuiverDatabase" in repr(e7_db)

        e8_db = mq.E8QuiverDatabase(N=6, max_hb=40)
        assert len(e8_db) > 0
        q8 = e8_db[0]
        assert isinstance(q8, mq.Quiver)
        assert len(q8.generating_partitions) == 3
        assert "E8QuiverDatabase" in repr(e8_db)

        for bad_kwargs, exp_match in (
            (
                {"N": 5, "k": 3, "central_node_type": "SO_even"},
                "positive even N",
            ),
            ({"N": 5, "k": 3, "central_node_type": "USp"}, "positive even N"),
            (
                {"N": 5, "k": 3, "central_node_type": "USp_prime"},
                "positive even N",
            ),
            ({"N": 6, "k": 3, "central_node_type": "SO_odd"}, "odd N >= 3"),
            (
                {"N": 4, "k": 0, "central_node_type": "U"},
                "Tail count k must be >= 1",
            ),
        ):
            with pytest.raises(ValueError, match=exp_match):
                mq.star_quiver_database(**bad_kwargs)

        usp8_db = mq.star_quiver_database(
            N=8, k=3, max_hb=4, central_node_type="USp_prime"
        )
        usp8_quivers = usp8_db.to_quivers()
        assert len(usp8_quivers) > 0
        assert all(
            q.is_good and not q.is_scaled_affine() for q in usp8_quivers
        )
        wl_hashes = [mq.get_quiver_id(q) for q in usp8_quivers]
        assert len(wl_hashes) == len(set(wl_hashes))

        part_db = mq.StarQuiverDatabase(
            N=6, k=3, max_hb=2, central_node_type="SO_even", as_quivers=False
        )
        parts_iter = list(part_db)
        assert parts_iter == part_db.to_partitions()
        assert len(part_db.to_quivers()) == len(parts_iter)
        assert "StarQuiverDatabase" in part_db.summary()
        assert "<table" in part_db._repr_html_()

        e7_so6 = mq.e7_quiver_database(N=6, central_node_type="SO_even")
        e8_so8 = mq.e8_quiver_database(N=8, central_node_type="SO_even")
        assert e7_so6.count() == 1
        assert e7_so6[0].dim_cb() == 17 and e7_so6[0].dim_hb() == 1
        assert e8_so8.count() == 1
        assert e8_so8[0].dim_cb() == 29 and e8_so8[0].dim_hb() == 1

        e7_so4 = mq.E7QuiverDatabase(N=4, central_node_type="SO_even")
        e8_so4 = mq.E8QuiverDatabase(N=4, central_node_type="SO_even")
        assert e7_so4.count() == len(list(e7_so4)) == 0
        assert e8_so4.count() == len(list(e8_so4)) == 0
        e7_so6_cls = mq.E7QuiverDatabase(N=6, central_node_type="SO_even")
        e8_so8_cls = mq.E8QuiverDatabase(N=8, central_node_type="SO_even")
        assert e7_so6_cls.count() == len(list(e7_so6_cls)) == 1
        assert e8_so8_cls.count() == len(list(e8_so8_cls)) == 1

        # Hub rank conflict checks and global form forwarding
        with pytest.raises(ValueError, match="conflicts with"):
            mq.star_quiver([[2, 2], [2, 2], [2, 2]], "Spin(8)")
        with pytest.raises(ValueError, match="conflicts with"):
            mq.star_quiver([[1, 1, 1], [1, 1, 1], [1, 1, 1]], "U(5)")

        q_spin4 = mq.star_quiver([[2, 2], [2, 2], [2, 2]], "Spin(4)")
        assert str(q_spin4.nodes[0]) == "Spin(4)"
        q_o5 = mq.star_quiver([[2, 2], [2, 2], [2, 2]], "O+(5)")
        assert str(q_o5.nodes[0]) == "O+(5)"

        with pytest.raises(ValueError, match="conflicts with N=4"):
            mq.StarQuiverDatabase(N=4, k=3, central_node_type="Spin(8)")
        with pytest.raises(ValueError, match="conflicts with N=4"):
            mq.E7QuiverDatabase(N=4, central_node_type="U(6)")
        with pytest.raises(ValueError, match="conflicts with N=6"):
            mq.E8QuiverDatabase(N=6, central_node_type="U(4)")

        sdb_spin4 = mq.star_quiver_database(
            N=4,
            k=3,
            central_node_type="Spin(4)",
            ortho_global_form="O+",
        )
        assert sdb_spin4.central_node_type == "SO_even"
        assert sdb_spin4.central_global_form == "Spin"
        qs_spin4 = sdb_spin4.to_quivers()
        assert len(qs_spin4) > 0
        assert [nd.label for nd in qs_spin4[0].nodes] == [
            "Spin(4)",
            "O+(2)",
            "USp(2)",
            "O+(2)",
            "USp(2)",
            "O+(2)",
            "USp(2)",
        ]

        sdb_odd = mq.StarQuiverDatabase(
            N=5,
            k=3,
            central_node_type="Spin",
            ortho_global_form="O+",
            good_only=False,
        )
        assert sdb_odd.central_node_type == "SO_odd"
        assert sdb_odd.central_global_form == "Spin"
        assert str(sdb_odd.to_quivers()[0].nodes[0]) == "Spin(5)"

        s_odd_op = mq.star_quiver_database(
            N=5,
            k=3,
            central_node_type="O+",
            ortho_global_form="Spin",
            good_only=False,
        )
        assert s_odd_op.central_node_type == "SO_odd"
        assert s_odd_op.central_global_form == "O+"
        assert s_odd_op.to_quivers()[0].nodes[0].label == "O+(5)"

        sdb_theta = mq.StarQuiverDatabase(
            N=4,
            k=3,
            central_node_type="O(4)",
            central_discrete_theta="-",
        )
        assert str(sdb_theta.to_quivers()[0].nodes[0]) == "O-(4)"

        e7_spin = mq.e7_quiver_database(
            N=6,
            central_node_type="Spin(6)",
            ortho_global_form="O+",
            good_only=False,
        )
        assert e7_spin.central_global_form == "Spin"
        e8_pin = mq.e8_quiver_database(
            N=8,
            central_node_type="Pin+(8)",
            ortho_global_form="O+",
            good_only=False,
        )
        assert e8_pin.central_global_form == "Pin+"

        saved_mqdb = tmp_path / "sdb_spin4.mqdb"
        saved_json = tmp_path / "sdb_spin4.json"
        mq.save(sdb_spin4, saved_mqdb)
        mq.save(sdb_spin4, saved_json)
        for p in (saved_mqdb, saved_json):
            reloaded = mq.load(p)
            assert reloaded.central_global_form == "Spin"
            assert reloaded.ortho_global_form == "O+"
            assert str(reloaded.to_quivers()[0].nodes[0]) == "Spin(4)"

    def test_star_e7_e8_databases_exclude_none_dim_hb_under_hb_bounds(
        self,
    ) -> None:
        """Verify incomplete-Higgsing quivers (`dim_hb=None`) are excluded."""
        sdb = mq.StarQuiverDatabase(N=4, k=3, max_hb=5, good_only=False)
        qs = sdb.to_quivers()
        assert len(qs) > 0
        hbs = [mq.dim_hb(q, warn=False) for q in qs]
        assert None not in hbs
        assert all(0 <= h <= 5 for h in hbs if h is not None)

        e7_unfiltered = mq.E7QuiverDatabase(N=6, good_only=False).to_quivers()
        assert any(mq.dim_hb(q, warn=False) is None for q in e7_unfiltered)

        e7_db = mq.E7QuiverDatabase(N=6, max_hb=10, good_only=False)
        e7_qs = e7_db.to_quivers()
        assert len(e7_qs) == 15
        for q in e7_qs:
            hb = mq.dim_hb(q, warn=False)
            assert hb is not None and 0 <= hb <= 10

        e8_db = mq.E8QuiverDatabase(N=6, max_hb=10, good_only=False)
        e8_qs = e8_db.to_quivers()
        assert len(e8_qs) == 3
        for q in e8_qs:
            hb = mq.dim_hb(q, warn=False)
            assert hb is not None and 0 <= hb <= 10
