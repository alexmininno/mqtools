"""Unit tests for `.mqdb`, JSON, CSV, pickle I/O, and `QuiverDatabase`."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import sympy as sp

import mqtools as mq
from mqtools.io import _normalize_quiver_dict


def test_quiver_compact_dict_hs_kwargs_and_archive_roundtrips(
    tmp_path: Path,
) -> None:
    """Verify compact `Quiver` serialization across `.mqdb` and `.json(.gz)`.

    Args:
        tmp_path (Path): Temporary directory fixture for file round-trips.
    """
    q = mq.Quiver(
        [
            mq.QuiverNode(N=2, algebra="SO"),
            mq.QuiverNode(N=2, algebra="SO", is_flavor=True),
        ],
        [(0, 1, 1)],
        hs_kwargs={"decoupling_node": False, "half_integer": True},
    )
    d_compact = q.to_dict(compact=True)
    assert d_compact["nodes"] == ["SO(2)", "[SO(2)]"]
    assert d_compact["hs_kwargs"] == {
        "decoupling_node": False,
        "half_integer": True,
    }

    q2 = mq.Quiver(d_compact)
    assert q2.hs_kwargs == {"decoupling_node": False, "half_integer": True}
    hs1 = q.hilbert_series(order=3, as_list=True)
    hs2 = q2.hilbert_series(order=3, as_list=True)
    assert hs1 == hs2

    mqdb_file = tmp_path / "q.mqdb"
    json_file = tmp_path / "q.json"
    json_gz_file = tmp_path / "q.json.gz"
    pkl_file = tmp_path / "q.pkl.gz"

    q.save(mqdb_file)
    q.to_json(json_file)
    mq.save(q, json_gz_file)
    q.to_pickle(pkl_file, compress=True)

    assert mqdb_file.read_bytes().startswith(mq.MQDB_MAGIC)
    assert json_gz_file.read_bytes().startswith(b"\x1f\x8b")

    q_from_mqdb = mq.read_mqdb(mqdb_file)
    q_from_json = mq.read_json(json_file)
    q_from_json_gz = mq.load(json_gz_file)
    q_from_pkl = mq.load(pkl_file)

    for q_loaded in (q_from_mqdb, q_from_json, q_from_json_gz, q_from_pkl):
        assert isinstance(q_loaded, mq.Quiver)
        assert q_loaded.hs_kwargs == q.hs_kwargs
        assert q_loaded.hilbert_series(order=2, as_list=True) == hs1[:5]

    bad_mqdb = tmp_path / "corrupt.mqdb"
    bad_mqdb.write_bytes(mq.MQDB_MAGIC + b"not_gzip_bytes")
    with pytest.raises(ValueError, match=r"Invalid \.mqdb container"):
        mq.read_mqdb(bad_mqdb)


def test_read_pickle_and_to_pickle_plain_and_gzip(tmp_path: Path) -> None:
    """Verify `mq.to_pickle` and `mq.read_pickle` on `.pkl` and `.pkl.gz`.

    Args:
        tmp_path (Path): Temporary directory fixture for pickle files.
    """
    q = mq.t_su(3)
    plain_pkl = tmp_path / "quiver_plain.pkl"
    comp_flag_pkl = tmp_path / "quiver_compressed.pkl"
    gz_ext_pkl = tmp_path / "quiver_ext.pkl.gz"

    mq.to_pickle(q, plain_pkl, compress=False)
    mq.to_pickle(q, comp_flag_pkl, compress=True)
    mq.to_pickle(q, gz_ext_pkl)

    assert not plain_pkl.read_bytes().startswith(b"\x1f\x8b")
    assert comp_flag_pkl.read_bytes().startswith(b"\x1f\x8b")
    assert gz_ext_pkl.read_bytes().startswith(b"\x1f\x8b")

    for pkl_path in (plain_pkl, comp_flag_pkl, gz_ext_pkl):
        loaded = mq.read_pickle(pkl_path)
        assert isinstance(loaded, mq.Quiver)
        assert loaded.equals(q, up_to_isomorphism=False)


def test_series_result_serialization_roundtrip(tmp_path: Path) -> None:
    """Verify `SeriesResult` serialization to dict, `.mqdb`, `.json`, & `.pkl`.

    Args:
        tmp_path (Path): Temporary directory fixture for series files.
    """
    q = mq.Quiver(["U(1)", "[U(2)]"], [(0, 1, 1)])
    sr_unref = q.hilbert_series(order=3, refined=False)
    sr_ref = q.hilbert_series(order=2, refined=True)

    d_unref = sr_unref.to_dict()
    assert d_unref["coefficients"] == [1, 0, 3, 0, 5, 0, 7]
    sr_from_dict = mq.SeriesResult(d_unref)
    assert sp.expand(sr_from_dict.expr - sr_unref.expr) == 0

    mqdb_ref = tmp_path / "sr_ref.mqdb"
    json_ref = tmp_path / "sr_ref.json"
    json_gz_ref = tmp_path / "sr_ref.json.gz"
    pkl_ref = tmp_path / "sr_ref.pkl"
    sr_ref.save(mqdb_ref)
    sr_ref.to_json(json_ref)
    mq.save(sr_ref, json_gz_ref)
    mq.to_pickle(sr_ref, pkl_ref)

    for p_ref in (mqdb_ref, json_ref, json_gz_ref, pkl_ref):
        loaded = mq.load(p_ref)
        assert isinstance(loaded, mq.SeriesResult)
        assert sp.expand(loaded.expr - sr_ref.expr) == 0


def test_disconnected_product_quiver_and_empty_quiver_hs_kwargs() -> None:
    """Verify disconnected product factorization and 0-node evaluation."""
    q_empty = mq.Quiver([], [])
    assert q_empty.hilbert_series(order=2, as_list=True) == [1, 0, 0, 0, 0]

    q_a = mq.Quiver(
        ["U(1)", "[U(2)]"],
        [(0, 1, 1)],
        hs_kwargs={"decoupling_node": False, "half_integer": False},
    )
    q_b = mq.Quiver(
        ["SO(2)", "[SO(2)]"],
        [(0, 1, 1)],
        hs_kwargs={"decoupling_node": False, "half_integer": True},
    )
    q_prod = mq.Quiver(
        ["U(1)", "[U(2)]", "SO(2)", "[SO(2)]"],
        [(0, 1, 1), (2, 3, 1)],
        hs_kwargs={"decoupling_node": False, "half_integer": [2]},
    )

    hs_a = q_a.hilbert_series(order=2, as_list=True)
    hs_b = q_b.hilbert_series(order=2, as_list=True)
    hs_prod = q_prod.hilbert_series(order=2, as_list=True)

    expected = [0] * 5
    for i in range(5):
        for j in range(5 - i):
            expected[i + j] += int(hs_a[i]) * int(hs_b[j])
    assert [int(x) for x in hs_prod] == expected


def test_quiver_database_filtering_dedup_and_conversions(
    tmp_path: Path,
) -> None:
    """Verify `QuiverDatabase` operations and `.mqdb`/JSON/CSV/pickle I/O.

    Args:
        tmp_path (Path): Temporary directory fixture for database files.
    """
    q1 = mq.Quiver(["U(1)", "[U(2)]"], [(0, 1, 1)])
    q2 = mq.Quiver(["SO(4)", "[USp(2)]"], [(0, 1, 1)])

    db = mq.QuiverDatabase(metadata={"source_reference": "unit_test"})
    rec1 = db.add(
        q1,
        id="sqed_2",
        hilbert_series=q1.hilbert_series(order=2),
        order=2,
        arxiv="1309.2657",
        paper={
            "arxiv": "1309.2657",
            "title": "Monopole operators",
            "year": 2013,
        },
        parameters={"Nf": 2},
        category="unitary",
    )
    db.add(
        q2,
        id="so4_usp2",
        hilbert_series=q2.hilbert_series(order=2),
        order=2,
        arxiv="1403.0001",
        category="ortho",
    )

    assert len(db) == 2
    assert "sqed_2" in db
    assert db["sqed_2"] is rec1
    assert db[0].id == "sqed_2"
    assert len(db[:1]) == 1
    assert db.ids() == ["sqed_2", "so4_usp2"]
    assert len(db.quivers()) == 2
    assert len(db.hilbert_series()) == 2

    assert rec1["id"] == "sqed_2"
    assert rec1.get("arxiv") == "1309.2657"
    assert "quiver" in rec1
    assert (
        rec1.compute_hs(order=2).to_dict()["coefficients"] == rec1.coefficients
    )

    filt_ortho = db.filter(algebra="SO")
    assert len(filt_ortho) == 1
    assert filt_ortho[0].id == "so4_usp2"

    db.add(q1, id="sqed_2_dup", hilbert_series=[1, 0, 3], order=1)
    assert len(db) == 3
    dedup = db.unique(by="quiver")
    assert len(dedup) == 2
    assert dedup["sqed_2"].metadata["occurrence_count"] == 2

    assert "QuiverDatabase" in db.summary()
    assert "<table" in db._repr_html_()

    recs_list = db.to_records()
    assert len(recs_list) == 3
    assert [r["id"] for r in recs_list] == ["sqed_2", "so4_usp2", "sqed_2_dup"]

    mqdb_path = tmp_path / "test.mqdb"
    json_path = tmp_path / "test.json"
    json_gz_path = tmp_path / "test.json.gz"
    csv_path = tmp_path / "test.csv"
    pkl_path = tmp_path / "test.pkl"
    pkl_gz_path = tmp_path / "test.pkl.gz"

    db.to_mqdb(mqdb_path)
    mq.convert_database(mqdb_path, json_path)
    db.to_json(json_gz_path)
    mq.convert_database(json_path, csv_path)
    db.to_pickle(pkl_path)
    db.to_pickle(pkl_gz_path, compress=True)

    assert isinstance(mq.read_mqdb(mqdb_path), mq.QuiverDatabase)
    assert isinstance(mq.read_pickle(pkl_path), mq.QuiverDatabase)
    assert isinstance(mq.read_pickle(pkl_gz_path), mq.QuiverDatabase)

    for p in (
        mqdb_path,
        json_path,
        json_gz_path,
        csv_path,
        pkl_path,
        pkl_gz_path,
    ):
        loaded = mq.load(p)
        assert isinstance(loaded, mq.QuiverDatabase)
        assert len(loaded) == 3
        assert loaded["sqed_2"].coefficients == [1, 0, 3, 0, 5]
        assert loaded["sqed_2"].quiver.graph.number_of_nodes() == 2


def test_quiver_database_to_dataframe_and_missing_pandas_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify `QuiverDatabase.to_dataframe` and `ImportError` without pandas.

    Args:
        monkeypatch (pytest.MonkeyPatch): Pytest monkeypatch fixture.
    """
    db = mq.QuiverDatabase()
    db.add(mq.Quiver("(1)-[2]"), id="sqed_2", hilbert_series=[1, 0, 3], order=1)

    try:
        import pandas  # noqa: F401
    except ImportError:
        has_pandas = False
    else:
        has_pandas = True

    if has_pandas:
        df = db.to_dataframe()
        assert len(df) == 1
        assert list(df["id"]) == ["sqed_2"]

    monkeypatch.setitem(sys.modules, "pandas", None)
    with pytest.raises(ImportError, match="pandas is required"):
        db.to_dataframe()


def test_universal_hs_kwargs_across_all_branches(tmp_path: Path) -> None:
    """Verify `Quiver.hs_kwargs` applies to Coulomb, Higgs, wreathed, and both.

    Args:
        tmp_path (Path): Temporary directory fixture for `.mqdb` round-trip.
    """
    q_ref = mq.Quiver(
        ["U(1)", "[U(2)]"],
        [(0, 1, 1)],
        hs_kwargs={"refined": True},
    )
    cb_ref = q_ref.coulomb_hs(order=1)
    hb_ref = q_ref.higgs_hs(order=1)
    assert len(cb_ref.fugacities) > 0
    assert len(hb_ref.fugacities) > 0

    cb_both, hb_both = q_ref.hilbert_series(branch="both", order=1)
    assert sp.expand(cb_both.expr - cb_ref.expr) == 0
    assert sp.expand(hb_both.expr - hb_ref.expr) == 0

    cb_unref = q_ref.coulomb_hs(order=1, refined=False)
    hb_unref = q_ref.higgs_hs(order=1, refined=False)
    assert len(cb_unref.fugacities) == 0
    assert len(hb_unref.fugacities) == 0

    q_wr = mq.Quiver(
        [2, 1, 1],
        [(0, 1, 1), (0, 2, 1)],
        hs_kwargs={"group": "S2"},
    )
    w_cb = q_wr.wreathed_hs(branch="coulomb", order=2)
    w_cb_direct = mq.hilbert_series_coulomb_branch_wreathed(q_wr, order=2)
    assert sp.expand(w_cb.expr - w_cb_direct.expr) == 0

    q_hb_wr = mq.Quiver(
        ["U(1)", "[U(1)]", "[U(1)]"],
        [(0, 1, 1), (0, 2, 1)],
        hs_kwargs={"group": "S2"},
    )
    w_hb = q_hb_wr.wreathed_hs(branch="higgs", order=2)
    w_hb_direct = mq.hilbert_series_higgs_branch_wreathed(q_hb_wr, order=2)
    assert sp.expand(w_hb.expr - w_hb_direct.expr) == 0

    p = tmp_path / "q_wr.mqdb"
    q_wr.save(p)
    q_wr_loaded = mq.load(p)
    assert q_wr_loaded.hs_kwargs == {"group": "S2"}
    w_cb_loaded = q_wr_loaded.wreathed_hs(branch="coulomb", order=2)
    assert sp.expand(w_cb_loaded.expr - w_cb.expr) == 0


def test_universal_mqdb_and_json_all_mqtools_objects_roundtrip(
    tmp_path: Path,
) -> None:
    """Verify `.mqdb` and `.json(.gz)` round-trip across all `mqtools` types.

    Args:
        tmp_path (Path): Temporary directory fixture for bundle persistence.
    """
    q = mq.t_su(3)
    node = q.nodes[0]
    edges = q.edges
    core_q = mq.CoreQuiver([1, 2], [(0, 1, 1)], hs_kwargs={"order": 2})
    sub_qs = q.subquivers()
    sub_q = sub_qs[0]

    sr_raw = q.coulomb_hs(order=2, refined=True)
    alg_match = mq.identify_algebra(sr_raw)
    sr = sr_raw.decompose("A2", max_order=1)
    t_sym = mq.symbols("t")
    z0_sym = mq.symbols("z0")
    poly_series = mq.PolySeries(
        [{(0,): 1}, {}, {(0,): 8}],
        order=2,
        fugacities=[z0_sym],
    )
    res_poly = mq.ResPoly({(0,): 1, (1,): 2}, [z0_sym])

    hd = mq.hasse_diagram(q)
    dd = mq.deformation_diagram(mq.Quiver([1, 2], [(0, 1, 2)]), max_depth=1)
    sub_matches = q.available_subtractions(include_kleinian=True)
    sub_match = sub_matches[0]

    q_d4 = mq.affine_dynkin_quiver("D4")
    sym_grp = q_d4.get_symmetries()
    sub_grps = q_d4.get_subgroups()

    rs = mq.RootSpace("A2")
    hw = mq.resolve_representation("A2", [1, 1])
    rep = mq.Representation("A2", [1, 0])
    rep_list = mq.find_highest_weights_by_dimension("A2", 8)
    rep_sum = rep * rep
    orb = mq.get_nilpotent_orbit("A2", [2, 1])
    orbs = mq.nilpotent_orbits("A2")
    center = mq.center_of("A3")
    glg = mq.lie_group("PSU(3)")
    kac = mq.kac_automorphism("A2", [1, 1, 1])
    hom = mq.canonical_automorphism_lift("A2")
    obst = mq.lifting_obstruction(kac, glg)

    dd_cat = mq.DynkinDiagram(rank_limit=3)
    aff_cat = mq.AffineDynkinQuivers(rank_limit=3)
    quot_cat = mq.QuotientQuivers(rank_limit=3)
    star_cat = mq.StarQuiverDatabase(N=2, k=3)
    conn_cat = mq.ConnectedQuiverDatabase(
        n_nodes=4, max_rank=2, max_edges=1, with_flavors=True
    )
    e7_cat = mq.E7QuiverDatabase(N=1)
    e8_cat = mq.E8QuiverDatabase(N=1)
    db_graph = mq.DatabaseGraph()
    db_graph.add_quiver(q)

    bundle = {
        "quiver": q,
        "core_quiver": core_q,
        "node": node,
        "edges": edges,
        "subquiver": sub_q,
        "sr": sr,
        "poly_series": poly_series,
        "res_poly": res_poly,
        "alg_match": alg_match,
        "hasse": hd,
        "deformer": dd,
        "sub_match": sub_match,
        "sub_matches": sub_matches,
        "sym_grp": sym_grp,
        "sub_grps": sub_grps,
        "rs": rs,
        "hw": hw,
        "rep": rep,
        "rep_list": rep_list,
        "rep_sum": rep_sum,
        "orb": orb,
        "orbs": orbs,
        "center": center,
        "glg": glg,
        "kac": kac,
        "hom": hom,
        "obst": obst,
        "dd_cat": dd_cat,
        "aff_cat": aff_cat,
        "quot_cat": quot_cat,
        "star_cat": star_cat,
        "conn_cat": conn_cat,
        "e7_cat": e7_cat,
        "e8_cat": e8_cat,
        "db_graph": db_graph,
        "matrix": sp.Matrix([[1, 2], [3, 4]]),
        "symbol": t_sym,
        "expr": t_sym**2 + 1,
        "ndarray": np.array([[1, 2], [3, 4]]),
        "tuple": (1, "two", q),
        "set": {1, 2, 3},
        "frozenset": frozenset(["a", "b"]),
        "int_key_dict": {0: "zero", (1, 2): "pair"},
    }

    mqdb_path = tmp_path / "bundle.mqdb"
    json_path = tmp_path / "bundle.json"
    json_gz_path = tmp_path / "bundle.json.gz"
    mq.save(bundle, mqdb_path)
    mq.save(bundle, json_path)
    mq.save(bundle, json_gz_path)

    for p in (mqdb_path, json_path, json_gz_path):
        loaded = mq.load(p)
        assert isinstance(loaded["quiver"], mq.Quiver)
        assert isinstance(loaded["core_quiver"], mq.CoreQuiver)
        assert isinstance(loaded["node"], mq.QuiverNode)
        assert isinstance(loaded["edges"], mq.EdgeList)
        assert isinstance(loaded["subquiver"], mq.SubQuiver)
        assert isinstance(loaded["sr"], mq.SeriesResult)
        assert loaded["sr"].decompositions is not None
        assert loaded["sr"].algebra == "A2"
        assert isinstance(loaded["poly_series"], mq.PolySeries)
        assert isinstance(loaded["res_poly"], mq.ResPoly)
        assert isinstance(loaded["alg_match"], mq.AlgebraMatch)
        assert isinstance(loaded["hasse"], mq.HasseDiagram)
        assert isinstance(loaded["deformer"], mq.DeformerDiagram)
        assert isinstance(loaded["sub_match"], mq.SubtractionMatch)
        assert isinstance(loaded["sub_matches"], mq.SubtractionMatchList)
        assert isinstance(loaded["sym_grp"], mq.SymmetryGroup)
        assert isinstance(loaded["sub_grps"], mq.SubgroupList)
        assert isinstance(loaded["rs"], mq.RootSpace)
        assert isinstance(loaded["hw"], mq.HighestWeight)
        assert isinstance(loaded["rep"], mq.Representation)
        assert isinstance(loaded["rep_list"], mq.RepresentationList)
        assert isinstance(loaded["rep_sum"], mq.RepSum)
        assert isinstance(loaded["orb"], mq.NilpotentOrbit)
        assert isinstance(loaded["orbs"], mq.NilpotentOrbitList)
        assert isinstance(loaded["center"], mq.LieGroupCenter)
        assert isinstance(loaded["glg"], mq.GlobalLieGroup)
        assert isinstance(loaded["kac"], mq.KacAutomorphism)
        assert isinstance(loaded["hom"], mq.AffineDiagramHomomorphism)
        assert isinstance(loaded["obst"], mq.LiftingObstruction)
        assert isinstance(loaded["dd_cat"], mq.DynkinDiagram)
        assert isinstance(loaded["aff_cat"], mq.AffineDynkinQuivers)
        assert isinstance(loaded["quot_cat"], mq.QuotientQuivers)
        assert isinstance(loaded["star_cat"], mq.StarQuiverDatabase)
        assert isinstance(loaded["conn_cat"], mq.ConnectedQuiverDatabase)
        assert loaded["conn_cat"].n_nodes == 4
        assert loaded["conn_cat"].with_flavors is True
        assert loaded["conn_cat"].canonical_flavors is True
        assert isinstance(loaded["e7_cat"], mq.E7QuiverDatabase)
        assert isinstance(loaded["e8_cat"], mq.E8QuiverDatabase)
        assert isinstance(loaded["db_graph"], mq.DatabaseGraph)
        assert loaded["matrix"] == sp.Matrix([[1, 2], [3, 4]])
        assert loaded["symbol"] == t_sym
        assert sp.expand(loaded["expr"] - (t_sym**2 + 1)) == 0
        assert np.array_equal(loaded["ndarray"], np.array([[1, 2], [3, 4]]))
        assert isinstance(loaded["tuple"], tuple)
        assert loaded["set"] == {1, 2, 3}
        assert loaded["frozenset"] == frozenset(["a", "b"])
        assert loaded["int_key_dict"][0] == "zero"
        assert loaded["int_key_dict"][(1, 2)] == "pair"

    for idx, obj in enumerate(
        [
            hd,
            sym_grp,
            sub_grps,
            rep_sum,
            alg_match,
            orb,
            orbs,
            glg,
            obst,
            db_graph,
            conn_cat,
        ]
    ):
        obj_p = tmp_path / f"obj_{idx}.mqdb"
        obj.save(obj_p)
        reloaded = mq.load(obj_p)
        assert type(reloaded) is type(obj)


def test_external_schema_ingestion_and_hyperedge_theta_persistence(
    tmp_path: Path,
) -> None:
    """Verify external dict schemas, hyperedges, `discrete_theta`, `CoreQuiver`.

    Args:
        tmp_path (Path): Temporary directory fixture for JSON/MQDB files.
    """
    q = mq.t_su(3)
    cb = q.coulomb_hs(order=2)
    hb = q.higgs_hs(order=2)
    hd = mq.hasse_diagram(q)

    rec = mq.QuiverRecord(
        id="tsu3_full",
        quiver=q,
        coulomb_hs=cb,
        higgs_hs=hb,
        hasse_diagram=hd,
        algebra="A2",
        manifest_algebra="A2",
        order=2,
    )
    p_rec = tmp_path / "rec.mqdb"
    rec.save(p_rec)
    rec_loaded = mq.load(p_rec)
    assert isinstance(rec_loaded, mq.QuiverRecord)
    assert isinstance(rec_loaded.coulomb_hs, mq.SeriesResult)
    assert isinstance(rec_loaded.higgs_hs, mq.SeriesResult)
    assert isinstance(rec_loaded.hasse_diagram, mq.HasseDiagram)
    assert rec_loaded.algebra == "A2"
    hb_recomp = rec_loaded.compute_hs(order=2, branch="higgs")
    assert sp.expand(hb_recomp.expr - hb.expr) == 0

    keyed_quiver_db = {
        "T[SU(3)]": {
            "category": "T_rho_sigma",
            "quiver": q.to_dict(),
            "coulomb_dim": 3,
            "higgs_dim": 3,
            "algebra": "A2",
            "manifest_algebra": "A2",
            "hs_unrefined": str(cb.expr),
            "hs_refined": str(cb.expr),
            "pl": str(mq.pl(cb, order=2).expr),
            "hwg": "1 + mu1*mu2*t**2",
            "order": 2,
        }
    }
    db_from_keyed = mq.QuiverDatabase.from_dict(keyed_quiver_db)
    assert len(db_from_keyed) == 1
    assert db_from_keyed["T[SU(3)]"].algebra == "A2"
    assert isinstance(db_from_keyed["T[SU(3)]"].coulomb_hs, mq.SeriesResult)

    wreathed_keyed_db = {
        "star_test": {
            "category": "A_star_wreathed",
            "base_quiver": "star_A",
            "wreathing_group": "S2",
            "quiver": q.to_dict(),
            "coulomb_dim": 3,
            "hs_unrefined": str(cb.expr),
            "pl_unrefined": str(mq.pl(cb, order=2).expr),
            "order": 2,
        }
    }
    db_from_wreathed = mq.QuiverDatabase.from_dict(wreathed_keyed_db)
    assert len(db_from_wreathed) == 1
    assert db_from_wreathed["star_test"].quiver.hs_kwargs.get("group") == "S2"

    dg = mq.DatabaseGraph()
    dg.add_quiver(q)
    dg_json = tmp_path / "star_db.json"
    dg.save(str(dg_json))
    db_from_dg = mq.QuiverDatabase.load(dg_json)
    assert len(db_from_dg) == 1

    d_raw = {
        "nodes": ["SO(4)", "USp(2)"],
        "edges": [],
        "hyperedges": [{"nodes": [0, 1], "mult": 1, "matter": "half"}],
    }
    q_norm = _normalize_quiver_dict(d_raw)
    assert len(mq.Quiver.from_dict(q_norm).hyperedges) == 1

    node = mq.QuiverNode(N=4, algebra="SO", discrete_theta="-")
    node_path = tmp_path / "node.json"
    mq.save(node, node_path)
    node_loaded = mq.load(node_path)
    assert node_loaded.discrete_theta == "-"

    cq = mq.CoreQuiver(
        ["SO(4)", "USp(2)"],
        [],
        hyperedges=[{"nodes": (0, 1), "mult": 1, "matter": "half"}],
        free_hypers=3,
    )
    cq_path = tmp_path / "cq.json"
    mq.save(cq, cq_path)
    cq_loaded = mq.load(cq_path)
    assert cq_loaded.free_hypers == 3
    assert len(cq_loaded.hyperedges) == 1
