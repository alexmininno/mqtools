"""Tests for connected quiver enumeration, BFS pipelines, and database I/O."""

from __future__ import annotations

import csv
import gc
import gzip
import json
import os
import pickle
import sys
import tracemalloc
import warnings
from pathlib import Path

import networkx as nx
import numpy as np
import pytest
import sympy as sp

import mqtools as mq
from mqtools.generation.connected import (
    QuiverSpec,
    _wl1_uncolored_nb,
    make_compact_quiver_key,
)
from mqtools.generation_worker import DatabaseGraph, expand_batch
from mqtools.hilbert_series.branches.coulomb.utils import (
    _count_weyl_chamber_fluxes,
    _generate_weyl_chamber_fluxes,
)


class _UnpicklablePayload:
    """Helper object whose pickle reducer fails mid-serialization."""

    def __reduce__(self) -> tuple[type, tuple[()]]:
        """Raise an intentional `TypeError` during pickling.

        Raises:
            TypeError: Always raised to test atomic queue buffer flushes.
        """
        raise TypeError("Intentional reducer failure")


def test_connected_and_bfs_pipeline_exports() -> None:
    """Verify connected enumeration, BFS, and MQDB exports on `mqtools`."""
    expected = (
        "generate_connected_multigraphs",
        "connected_quiver_database",
        "ConnectedQuiverDatabase",
        "disk_queue",
        "DiskQueue",
        "database_graph",
        "DatabaseGraph",
        "get_quiver_id",
        "process_hb_seeds",
        "expand_batch",
        "run_bfs_pipeline",
        "save_database_graph",
        "load_database_graph",
        "load_visited_ids",
        "MQDB_MAGIC",
        "MQDB_FORMAT_VERSION",
        "MQDB_SCHEMA",
    )
    for name in expected:
        assert hasattr(mq, name), f"Missing top-level export: {name}"
        assert name in mq.__all__, f"{name} missing from mqtools.__all__"

    assert mq.MQDB_MAGIC == b"MQDB\x01\n"
    assert mq.MQDB_FORMAT_VERSION == "2.0"
    assert mq.MQDB_SCHEMA == "mqtools_database"


class TestConnectedMultigraphsAndConnectedQuiverDatabase:
    """Verify `generate_connected_multigraphs` and `ConnectedQuiverDatabase`."""

    def test_generate_connected_multigraphs_oeis_counts(self) -> None:
        """Verify exact OEIS A001349 (connected) and A000055 (tree) counts."""
        expected_simple = [1, 1, 2, 6, 21, 112, 853]
        for n, exp_count in enumerate(expected_simple, start=1):
            graphs = list(mq.generate_connected_multigraphs(n, max_edges=1))
            assert len(graphs) == exp_count

        expected_trees = [1, 1, 1, 2, 3, 6, 11, 23, 47, 106]
        for n, exp_trees in enumerate(expected_trees, start=1):
            trees = list(
                mq.generate_connected_multigraphs(n, max_edges=1, max_loops=0)
            )
            assert len(trees) == exp_trees

        mg4 = list(
            mq.generate_connected_multigraphs(
                4, max_edges=2, as_networkx=True
            )
        )
        assert len(mg4) == 53
        assert all(isinstance(g, nx.Graph) and nx.is_connected(g) for g in mg4)

        mg5 = list(mq.generate_connected_multigraphs(5, max_edges=2))
        assert len(mg5) == 712

        mg4_capped = list(
            mq.generate_connected_multigraphs(
                4, max_edges=2, max_total_edges=4
            )
        )
        assert len(mg4_capped) == 7
        assert all(3 <= int(adj.sum()) // 2 <= 4 for adj in mg4_capped)

    def test_connected_multigraphs_int32_above_255_and_wl1_64bit_packing(
        self,
    ) -> None:
        """Verify `int32` edge weights >= 256 and 64-bit 1-WL key packing."""
        g1 = mq.generate_connected_multigraphs(1)
        assert len(g1) == 1
        assert g1[0].dtype == np.int32

        gs = mq.generate_connected_multigraphs(2, max_edges=260)
        assert len(gs) == 260
        assert all(a.dtype == np.int32 for a in gs)
        weights = [int(a[0, 1]) for a in gs]
        assert weights == list(range(1, 261))
        assert not any(int(a[0, 1]) == 0 for a in gs)

        gs3 = mq.generate_connected_multigraphs(
            3, max_edges=257, max_loops=0, max_total_edges=258
        )
        max_w3 = max(int(a.max()) for a in gs3)
        assert max_w3 == 257
        assert all(int(a.sum()) // 2 >= 2 for a in gs3)

        adj_hi = np.array(
            [[0, 4097, 1], [4097, 0, 0], [1, 0, 0]], dtype=np.int32
        )
        cols_hi, n_cols = _wl1_uncolored_nb(adj_hi, 3)
        assert n_cols == 3
        assert len(set(cols_hi.tolist())) == 3

        q_w4097 = mq.Quiver([1, 1, 1], [(0, 1, 4097), (0, 2, 1)])
        q_w4097_perm = mq.Quiver([1, 1, 1], [(2, 1, 4097), (2, 0, 1)])
        q_w4098 = mq.Quiver([1, 1, 1], [(0, 1, 4098), (0, 2, 1)])
        assert q_w4097.get_wl_hash() == q_w4097_perm.get_wl_hash()
        assert q_w4097.get_wl_hash() != q_w4098.get_wl_hash()

    def test_connected_quiver_database_filters_and_beyond_n7(
        self, tmp_path: Path
    ) -> None:
        """Verify `ConnectedQuiverDatabase` counts, filters, & `n >= 8` trees.

        Args:
            tmp_path (Path): Temporary directory fixture.
        """
        assert len(mq.connected_quiver_database(3, 3, 2)) == 38
        assert (
            len(mq.connected_quiver_database(4, 3, 2, include_ugly=True))
            == 1556
        )
        default_fl = list(
            mq.connected_quiver_database(4, 2, 2, with_flavors=True)
        )
        canon_fl = list(
            mq.connected_quiver_database(
                4, 2, 2, with_flavors=True, canonical_flavors=True
            )
        )
        bridging_fl = list(
            mq.connected_quiver_database(
                4, 2, 2, with_flavors=True, canonical_flavors=False
            )
        )
        assert len(default_fl) == 406
        assert len(canon_fl) == 406
        assert len(bridging_fl) > len(canon_fl)

        def _is_canonical_framed(q: mq.Quiver) -> bool:
            seen_gauge: set[int] = set()
            for u in q.graph.nodes():
                if q.graph.nodes[u]["data"].is_flavor:
                    nbs = list(q.graph.neighbors(u))
                    if len(nbs) != 1:
                        return False
                    g = nbs[0]
                    if q.graph[u][g].get("weight", 1) != 1 or g in seen_gauge:
                        return False
                    seen_gauge.add(g)
            return True

        assert all(_is_canonical_framed(q) for q in default_fl)
        assert {q.get_wl_hash() for q in default_fl} == {
            q.get_wl_hash() for q in canon_fl
        }
        assert {q.get_wl_hash() for q in canon_fl} == {
            q.get_wl_hash() for q in bridging_fl if _is_canonical_framed(q)
        }
        assert (
            len(mq.connected_quiver_database(6, 2, 1, include_ugly=False))
            == 1110
        )

        db_n8_trees = mq.connected_quiver_database(8, 3, 1, max_loops=0)
        db_n9_trees = mq.connected_quiver_database(9, 3, 1, max_loops=0)
        assert len(db_n8_trees) == 16
        assert len(db_n9_trees) == 38
        assert isinstance(db_n8_trees[0], mq.Quiver)
        assert len(db_n8_trees[:5]) == 5

        filtered = mq.connected_quiver_database(
            4, 2, 1, min_cb=4, max_cb=5, min_hb=1, max_hb=3
        )
        assert len(filtered) == 1
        assert (filtered[0].dim_cb(), filtered[0].dim_hb()) == (5, 3)
        for q in filtered:
            assert 4 <= q.dim_cb() <= 5
            assert 1 <= q.dim_hb() <= 3
        assert "ConnectedQuiverDatabase" in repr(filtered)
        assert "n_nodes=4" in filtered.summary()
        assert "<table" in filtered._repr_html_()

        specs = mq.connected_quiver_database(
            3, 2, 2, as_quivers=False
        ).to_specs()
        assert len(specs) == len(mq.connected_quiver_database(3, 2, 2))
        assert all("adjacency_matrix" in s and "configs" in s for s in specs)

        out_mqdb = tmp_path / "conn_desc.mqdb"
        db_n8_trees.save(out_mqdb)
        reloaded = mq.load(out_mqdb)
        assert isinstance(reloaded, mq.ConnectedQuiverDatabase)
        assert reloaded.n_nodes == 8
        assert reloaded.max_loops == 0
        assert len(reloaded) == 16

    def test_framed_quiver_max_rank_one_and_leaf_flavor_unification(
        self,
    ) -> None:
        """Verify leaf-flavor unification and no flavor-flavor edges."""
        expected_counts = {
            (1, 2): (0, 0),
            (1, 3): (1, 2),
            (1, 4): (4, 9),
            (1, 5): (13, 51),
            (2, 2): (1, 1),
            (2, 3): (5, 11),
            (2, 4): (42, 136),
            (2, 5): (594, 3577),
        }
        canon_flavor_nodes = 0
        bridge_flavor_nodes = 0
        for max_edges in (1, 2):
            for n in range(2, 6):
                qs_canon = mq.connected_quiver_database(
                    n, max_rank=1, max_edges=max_edges, with_flavors=True
                ).to_quivers()
                for q in qs_canon:
                    seen_leaf_gauge: set[int] = set()
                    gauge_nodes = [
                        u
                        for u in q.graph.nodes()
                        if not q.graph.nodes[u]["data"].is_flavor
                    ]
                    assert nx.is_connected(q.graph.subgraph(gauge_nodes))
                    for u in q.graph.nodes():
                        if q.graph.nodes[u]["data"].is_flavor:
                            canon_flavor_nodes += 1
                            nbs = list(q.graph.neighbors(u))
                            assert len(nbs) == 1
                            g = nbs[0]
                            assert not q.graph.nodes[g]["data"].is_flavor
                            assert q.graph[u][g].get("weight", 1) == 1
                            assert g not in seen_leaf_gauge
                            seen_leaf_gauge.add(g)

                qs_bridge = mq.connected_quiver_database(
                    n,
                    max_rank=1,
                    max_edges=max_edges,
                    with_flavors=True,
                    canonical_flavors=False,
                ).to_quivers()
                assert (len(qs_canon), len(qs_bridge)) == expected_counts[
                    (max_edges, n)
                ]
                for q in qs_bridge:
                    seen_leaf_gauge_b: set[int] = set()
                    fl_neighborhoods: set[tuple[tuple[int, int], ...]] = set()
                    gauge_nodes_b = [
                        u
                        for u in q.graph.nodes()
                        if not q.graph.nodes[u]["data"].is_flavor
                    ]
                    assert nx.is_connected(q.graph.subgraph(gauge_nodes_b))
                    for u in q.graph.nodes():
                        if q.graph.nodes[u]["data"].is_flavor:
                            bridge_flavor_nodes += 1
                            nb_sig = tuple(
                                sorted(
                                    (v, int(q.graph[u][v].get("weight", 1)))
                                    for v in q.graph.neighbors(u)
                                )
                            )
                            assert all(
                                not q.graph.nodes[v]["data"].is_flavor
                                for v, _ in nb_sig
                            )
                            if len(nb_sig) == 1:
                                g, w = nb_sig[0]
                                assert w == 1
                                assert g not in seen_leaf_gauge_b
                                seen_leaf_gauge_b.add(g)
                            assert nb_sig not in fl_neighborhoods
                            fl_neighborhoods.add(nb_sig)

        assert canon_flavor_nodes == 32
        assert bridge_flavor_nodes == 4130

        n3_r1 = mq.connected_quiver_database(
            3, max_rank=1, max_edges=1, with_flavors=True
        ).to_quivers()
        assert len(n3_r1) == 1
        assert all(not nd.is_flavor for nd in n3_r1[0].nodes)

    def test_streaming_quiver_spec_and_constant_ram_ceiling(
        self, tmp_path: Path
    ) -> None:
        """Verify DFS multigraph iterators, `QuiverSpec`, and bounded RAM.

        Args:
            tmp_path (Path): Temporary directory fixture.
        """
        eager_mg = mq.generate_connected_multigraphs(6, max_edges=1)
        iter_mg = mq.generate_connected_multigraphs(
            6, max_edges=1, as_iterator=True
        )
        assert not isinstance(iter_mg, list)
        streamed_mg = list(iter_mg)
        assert len(streamed_mg) == len(eager_mg) == 112
        assert all(
            (a == b).all() for a, b in zip(eager_mg, streamed_mg, strict=True)
        )

        iter_nx = mq.generate_connected_multigraphs(
            4, max_edges=2, as_networkx=True, as_iterator=True
        )
        nx_list = list(iter_nx)
        assert len(nx_list) == 53
        assert all(
            isinstance(g, nx.Graph) and nx.is_connected(g) for g in nx_list
        )

        db_sorted = mq.connected_quiver_database(
            5, 3, 1, with_flavors=True, sort=True
        )
        db_stream = mq.connected_quiver_database(
            5, 3, 1, with_flavors=True, sort=False
        )
        assert "sort=False" in repr(db_stream)
        assert len(db_stream) == len(db_sorted)
        assert db_stream._specs_cache is None

        first_spec = next(db_stream.stream_specs())
        assert isinstance(first_spec, QuiverSpec)
        assert not hasattr(first_spec, "__dict__")
        assert set(first_spec.keys()) == {
            "configs",
            "edges",
            "adjacency_matrix",
            "dim_cb",
            "dim_hb",
            "classification",
        }
        assert first_spec.compact_key() == make_compact_quiver_key(
            first_spec["configs"], first_spec["adjacency_matrix"]
        )
        assert isinstance(db_stream[0], mq.Quiver)
        assert len(db_stream[:4]) == 4
        assert db_stream._specs_cache is None
        assert "sort=False" in db_stream.summary(max_rows=3)
        assert "<table" in db_stream._repr_html_()
        assert db_stream._specs_cache is None

        keys_sorted = {s.compact_key() for s in db_sorted.stream_specs()}
        keys_stream = {s.compact_key() for s in db_stream.stream_specs()}
        assert keys_sorted == keys_stream == {
            make_compact_quiver_key(d["configs"], d["adjacency_matrix"])
            for d in db_stream.iter_specs()
        }

        desc_path = tmp_path / "stream_desc.mqdb"
        db_stream.save(desc_path)
        reloaded = mq.load(desc_path)
        assert isinstance(reloaded, mq.ConnectedQuiverDatabase)
        assert reloaded.sort is False

        tracemalloc.start()
        big_stream = mq.connected_quiver_database(
            6, 4, 1, with_flavors=True, sort=False
        )
        n_streamed = sum(1 for _ in big_stream.stream_specs())
        _, peak_bytes = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        assert n_streamed == 55_730
        assert peak_bytes < 5 * 1024 * 1024

    def test_pure_abelian_and_point_identify_algebra(self) -> None:
        """Verify pure `U(1)^r` and `{pt}` moduli-space algebra detection."""
        sqed3 = mq.Quiver([1, mq.QuiverNode(3, is_flavor=True)], [(0, 1, 1)])
        for dc in (False, True):
            hs_cb = sqed3.coulomb_hs(order=4, refined=True, double_charge=dc)
            m_cb = hs_cb.identify_algebra(depth=3, nodes=sqed3, use_pl=True)
            assert isinstance(m_cb, mq.AlgebraMatch)
            assert m_cb.algebra == "U1"
            assert m_cb.manifest_algebra == "U1"
            hwg_cb = m_cb.to_hwg()
            assert hwg_cb[0] == 1

        tri2 = mq.Quiver([1, 1, 1], [(0, 1, 2), (1, 2, 2), (0, 2, 2)])
        for dc in (False, True):
            hs_tri = tri2.coulomb_hs(order=3, refined=True, double_charge=dc)
            m_tri = hs_tri.identify_algebra(depth=3, nodes=tri2, use_pl=True)
            assert isinstance(m_tri, mq.AlgebraMatch)
            assert m_tri.algebra == "U1 + U1"

        sqed1 = mq.Quiver([1, mq.QuiverNode(1, is_flavor=True)], [(0, 1, 1)])
        with mq.mute_warnings():
            hb_pt = sqed1.higgs_hs(order=3, refined=True, double_charge=True)
        assert hb_pt.expr == 1
        assert hb_pt.identify_algebra(use_pl=True, power=2) is None

    def test_weyl_chamber_flux_counting_parity(self) -> None:
        """Verify Weyl chamber flux counts match independent combinatorics."""
        expected_counts = {
            ("U", 1, 5, None, None): (11, 1),
            ("U", 3, 6, None, None): (455, 28),
            ("SU", 3, 4, None, None): (13, 1),
            ("USp", 3, 4, None, None): (35, 15),
            ("SO", 2, 4, 4, None): (25, 5),
            ("SO", 2, 4, 5, None): (15, 5),
            ("SO", 3, 3, 6, None): (30, 10),
            ("SO", 2, 3, 4, "O+"): (10, 4),
            ("SO", 2, 3, 4, "Spin"): (10, 2),
            ("G2", 2, 4, None, None): (15, 5),
            ("F4", 4, 2, None, None): (5, 5),
        }
        for cfg, (exp_false, exp_true) in expected_counts.items():
            alg, r, mf, n_val, gf = cfg
            for fix_z, exp_cnt in ((False, exp_false), (True, exp_true)):
                gen = _generate_weyl_chamber_fluxes(
                    algebra=alg,
                    flux_len=r,
                    mf_u=mf,
                    half_integer=False,
                    n_val=n_val,
                    fix_last_zero=fix_z,
                    global_form=gf,
                )
                cnt = _count_weyl_chamber_fluxes(
                    algebra=alg,
                    flux_len=r,
                    mf_u=mf,
                    half_integer=False,
                    n_val=n_val,
                    fix_last_zero=fix_z,
                    global_form=gf,
                )
                assert len(gen) == cnt == exp_cnt, (cfg, fix_z)

        assert len(list(mq.generate_fluxes(2, 4, algebra="SU", N=3))) == 13
        assert len(list(mq.generate_fluxes(4, 2, algebra="F4"))) == 5


class TestDiskQueueDatabaseGraphAndBfsPipeline:
    """Verify `DiskQueue`, `DatabaseGraph`, and parallel BFS deformation."""

    def test_disk_queue_tempdir_lifecycle_and_protocol(
        self, tmp_path: Path
    ) -> None:
        """Verify `DiskQueue` auto-tempdir batching, attributes, and cleanup.

        Args:
            tmp_path (Path): Temporary directory fixture.
        """
        q_sample = mq.affine_dynkin_quiver("E6")
        with mq.disk_queue(N=3, hb=1) as dq:
            temp_dir = dq.directory
            assert os.path.isdir(temp_dir)
            assert dq.path_for("snap.json") == os.path.join(
                temp_dir, "snap.json"
            )

            for idx in range(5):
                dq.enqueue((q_sample, 0, f"id_{idx}", ""))
            assert len(dq) == 5
            assert dq.swap_layers() is True

            b1 = dq.fetch_batch(batch_size=3)
            b2 = dq.fetch_batch(batch_size=3)
            b3 = dq.fetch_batch(batch_size=3)
            assert len(b1) == 3 and len(b2) == 2 and b3 == []
            assert dq.swap_layers() is False

        assert not os.path.exists(temp_dir)

        with mq.DiskQueue(
            directory=str(tmp_path / "explicit_dq"), n_val=6, hb=10
        ) as dq_exp:
            assert dq_exp.N == 6
            assert dq_exp.n_val == 6
            dq_exp.enqueue("item1")
            assert len(dq_exp) == 1
            assert "DiskQueue" in repr(dq_exp)

    def test_disk_queue_finalizer_atomic_flush_and_pickle(
        self, tmp_path: Path
    ) -> None:
        """Verify `DiskQueue` GC finalizer, atomic flush, and pickling.

        Args:
            tmp_path (Path): Temporary directory fixture.
        """
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            dq = mq.DiskQueue()
            temp_dir = dq.directory
            assert os.path.isdir(temp_dir)
            del dq
            gc.collect()
            assert not os.path.exists(temp_dir)
            res_warnings = [
                w for w in caught if issubclass(w.category, ResourceWarning)
            ]
            assert res_warnings == []

        with mq.DiskQueue(directory=str(tmp_path / "atomic_q")) as dq_at:
            for idx in range(512):
                dq_at.enqueue((f"valid_{idx}", idx))
            size_before = Path(dq_at.next_file_path).stat().st_size
            assert size_before > 0

            dq_at.enqueue(("valid_after", 512))
            dq_at.enqueue(_UnpicklablePayload())
            with pytest.raises(TypeError, match="Intentional reducer failure"):
                dq_at.swap_layers()
            assert Path(dq_at.next_file_path).stat().st_size == size_before

        with mq.DiskQueue(
            directory=str(tmp_path / "atomic_clean")
        ) as dq_clean:
            dq_clean.enqueue(("valid_1", 1))
            dq_clean.enqueue(("valid_2", 2))
            assert dq_clean.swap_layers() is True
            assert dq_clean.fetch_batch(10) == [("valid_1", 1), ("valid_2", 2)]

        dq_pkl = mq.DiskQueue()
        pkl_dir = dq_pkl.directory
        try:
            dq_pkl.enqueue(("item_a", 10))
            dq_pkl.enqueue(("item_b", 20))
            raw_bytes = pickle.dumps(dq_pkl)
            dq_restored = pickle.loads(raw_bytes)
            assert dq_restored.directory == pkl_dir
            assert dq_restored.swap_layers() is True
            assert dq_restored.fetch_batch(5) == [
                ("item_a", 10),
                ("item_b", 20),
            ]
        finally:
            dq_pkl.cleanup()
        assert not os.path.exists(pkl_dir)

    def test_database_graph_lossless_roundtrip_and_finite_json(
        self, tmp_path: Path
    ) -> None:
        """Verify NSL, tensor loops, hyperedges, & `free_hypers` round-trip.

        Args:
            tmp_path (Path): Temporary directory fixture.
        """
        q = mq.Quiver(
            [2, 3, "SO(4)", "USp(2)"],
            [(0, 1, (1, 2, 1)), (1, 1, (1, 2, "antisymmetric"))],
            hyperedges=[{"nodes": (2, 3), "mult": 1, "matter": "half"}],
            free_hypers=2,
        )
        db = DatabaseGraph()
        nid = db.add_quiver(q)
        json_path = tmp_path / "db_test.json"
        db.save(json_path)

        raw = json_path.read_text(encoding="utf-8")
        assert "Infinity" not in raw
        parsed = json.loads(
            raw,
            parse_constant=lambda c: (_ for _ in ()).throw(ValueError(c)),
        )
        assert isinstance(parsed, dict)

        db_loaded = mq.load_database_graph(json_path)
        q_loaded = db_loaded.to_quiver(nid)
        assert q_loaded.to_dict(compact=True) == q.to_dict(compact=True)

    def test_database_graph_parallel_transitions_and_error_guards(
        self, tmp_path: Path
    ) -> None:
        """Verify parallel transitions, `expand_batch`, and file validation.

        Args:
            tmp_path (Path): Temporary directory fixture.
        """
        g_err = mq.DatabaseGraph()
        with pytest.raises(KeyError, match="not registered"):
            g_err.add_transition("u", "v", "A1", 1)

        bad_list_json = tmp_path / "list.json"
        bad_list_json.write_text("[1, 2, 3]", encoding="utf-8")
        with pytest.raises(ValueError, match="Expected JSON object"):
            mq.load_visited_ids(str(bad_list_json))

        bad_node_json = tmp_path / "bad_nodes.json"
        bad_node_json.write_text('{"nodes": [{}]}', encoding="utf-8")
        with pytest.raises(ValueError, match="expected mapping with 'id'"):
            mq.load_visited_ids(str(bad_node_json))

        bad_mqdb = tmp_path / "bad.mqdb"
        bad_mqdb.write_bytes(b"MQDB\x01\nnot_gzip")
        with pytest.raises(ValueError, match=r"Invalid \.mqdb container"):
            mq.read_mqdb(bad_mqdb)

        g = mq.DatabaseGraph()
        q1, q2 = mq.t_su(3), mq.Quiver("(1)-[2]")
        id1 = g.add_quiver(q1)
        id2 = g.add_quiver(q2)
        g.add_transition(id1, id2, "A2", 1)
        g.add_transition(id1, id2, "A1->A1", 2)
        g.add_transition(id1, id2, "A2", 1)

        expected = [(id1, id2, "A2", 1), (id1, id2, "A1->A1", 2)]
        assert g.transitions() == expected
        assert g.edges[id1, id2]["deformation"] == "A2"
        assert g.edges[id1, id2]["multiplier"] == 1

        json_path = tmp_path / "parallel_dg.json"
        mqdb_path = tmp_path / "parallel_dg.mqdb"
        mq.save_database_graph(g, str(json_path))
        g.save(mqdb_path)

        assert mq.load_database_graph(json_path).transitions() == expected
        assert mq.load(mqdb_path).transitions() == expected

        seed_e7 = mq.e7_quiver_database(N=5, min_hb=2, max_hb=2)[0]
        batch_out = expand_batch(
            ([(seed_e7, 0, None, ""), (seed_e7, 0, None, "")], 5, 2, 0)
        )
        assert len(batch_out) == 3
        by_pair: dict[tuple[str | None, str], list[tuple[str, int]]] = {}
        for rec in batch_out:
            if rec["type"] == "star":
                by_pair.setdefault(
                    (rec["parent_id"], rec["res_id"]), []
                ).append(rec["edge_info"])
        assert len(by_pair) == 1
        only_edges = next(iter(by_pair.values()))
        assert len(set(only_edges)) == len(only_edges)
        assert sorted(only_edges) == [("A3", 4), ("A5", 2), ("A9", 1)]

    def test_process_hb_seeds_and_run_bfs_pipeline_hb_validation(
        self, tmp_path: Path
    ) -> None:
        """Verify `hb >= 0` guards and `dim_hb` seed mismatch warnings.

        Args:
            tmp_path (Path): Temporary directory fixture.
        """
        q_sqcd = mq.Quiver("(2)-[4]")
        assert q_sqcd.dim_hb == 4

        for bad_hb, exc_cls, err_pat in [
            (-1, ValueError, r"hb must be >= 0"),
            (True, TypeError, r"hb must be a non-negative integer"),
            ("4", TypeError, r"hb must be a non-negative integer"),
        ]:
            with pytest.raises(exc_cls, match=err_pat):
                mq.process_hb_seeds(bad_hb, [q_sqcd], 0, str(tmp_path))  # type: ignore[arg-type]
            with pytest.raises(exc_cls, match=err_pat):
                mq.run_bfs_pipeline([q_sqcd], hb=bad_hb, max_tunnel_depth=0)  # type: ignore[arg-type]

        with pytest.raises(ValueError, match="target_hb"):
            mq.run_bfs_pipeline(
                [mq.affine_dynkin_quiver("F4")], max_tunnel_depth=0
            )

        with pytest.warns(
            mq.MqtoolsWarning, match="differs from target hb=99"
        ):
            mq.process_hb_seeds(99, [q_sqcd], 0, str(tmp_path))
        g_99 = mq.load_database_graph(tmp_path / "dataquiver_hb99.json")
        node_attrs = next(iter(g_99.nodes(data=True)))[1]
        assert node_attrs["dimHB"] == 4

        q_hb1 = mq.Quiver("(1)-[2]")
        with pytest.warns(mq.MqtoolsWarning, match="Skipping seed quiver"):
            g_mixed = mq.run_bfs_pipeline([q_hb1, q_sqcd], max_tunnel_depth=0)
        assert g_mixed.number_of_nodes() == 1

    @pytest.mark.slow
    def test_database_graph_persistence_and_parallel_bfs_pipelines(
        self,
    ) -> None:
        """Verify `get_quiver_id`, `DatabaseGraph`, and thread/process BFS."""
        seed = mq.e7_quiver_database(N=5, min_hb=2, max_hb=2)[0]
        marked = seed.copy()
        marked[0].is_rebalancing = True
        assert mq.get_quiver_id(seed) == mq.get_quiver_id(marked)
        assert mq.get_quiver_id(seed) != mq.get_quiver_id(
            marked, include_rebalancing=True
        )

        with mq.DiskQueue(N=5, hb=2) as dq:
            msg0 = mq.process_hb_seeds(2, [seed], 0, dq)
            assert "HB=2" in msg0
            json_path = dq.path_for("dataquiver_hb2.json")
            g0 = mq.load_database_graph(json_path)
            assert g0.number_of_nodes() == 2
            assert g0.number_of_edges() == 1
            assert len(g0.transitions()) == 3
            assert len(mq.load_visited_ids(json_path)) == 2
            assert (
                str(g0)
                == repr(g0)
                == "DatabaseGraph(quivers=2, transitions=3)"
            )
            assert "DatabaseGraph" in g0.summary()
            assert "<table" in g0._repr_html_()

        g_direct = mq.run_bfs_pipeline([seed], max_tunnel_depth=0)
        g_thread = mq.run_bfs_pipeline(
            [seed],
            max_tunnel_depth=1,
            batch_size=3,
            workers=2,
            executor="thread",
        )
        g_proc = mq.run_bfs_pipeline(
            [seed],
            max_tunnel_depth=1,
            batch_size=3,
            workers=2,
            executor="process",
        )
        assert g_direct.number_of_nodes() == 2
        assert g_direct.number_of_edges() == 1
        assert g_thread.number_of_nodes() == g_proc.number_of_nodes() == 4
        assert g_thread.number_of_edges() == g_proc.number_of_edges() == 4
        assert len(g_proc.quiver_list()) == 4


class TestQuiverDatabaseSerializationAndDeduplication:
    """Verify `QuiverDatabase` and `QuiverRecord` round-trips and dedup."""

    def test_save_quiver_with_self_loop_matter_and_star_partitions(
        self, tmp_path: Path
    ) -> None:
        """Verify saving self-loop quivers skips star partition inversion.

        Args:
            tmp_path (Path): Temporary directory fixture.
        """
        q_adj = mq.Quiver(["U(2)", "[U(4)]"], [(0, 1, 1)])
        q_adj.add_matter(0, rep="adjoint", count=1)

        q_sym = mq.Quiver(["U(2)", "[U(6)]"], [(0, 1, 1)])
        q_sym.add_matter(0, rep="symmetric", count=1)

        mqdb_path = tmp_path / "loop.mqdb"
        json_path = tmp_path / "loop.json"
        mq.save(q_adj, mqdb_path)
        mq.save(q_adj, json_path)

        q_mqdb = mq.load(mqdb_path)
        q_json = mq.load(json_path)
        assert q_mqdb.is_isomorphic(q_adj)
        assert q_json.is_isomorphic(q_adj)
        assert "_generating_partitions" not in q_mqdb.__dict__

        bundle_path = tmp_path / "bundle_loops.mqdb"
        db = mq.QuiverDatabase([q_adj, q_sym])
        mq.save({"q": q_sym, "db": db}, bundle_path)
        loaded = mq.load(bundle_path)
        assert loaded["q"].is_isomorphic(q_sym)
        assert len(loaded["db"]) == 2

        q_star = mq.star_quiver([[1, 1, 1], [1, 1, 1], [1, 1, 1]])
        assert "_generating_partitions" in q_star.__dict__
        star_mqdb = tmp_path / "star.mqdb"
        star_json = tmp_path / "star.json"
        mq.save(q_star, star_mqdb)
        mq.save(q_star, star_json)
        assert mq.load(star_mqdb).__dict__["_generating_partitions"] == [
            [1, 1, 1],
            [1, 1, 1],
            [1, 1, 1],
        ]
        assert mq.load(star_json).__dict__["_generating_partitions"] == [
            [1, 1, 1],
            [1, 1, 1],
            [1, 1, 1],
        ]

    def test_integer_keyed_hs_kwargs_roundtrip(self, tmp_path: Path) -> None:
        """Verify node-indexed `hs_kwargs` restore integer keys on reload.

        Args:
            tmp_path (Path): Temporary directory fixture.
        """
        q_cb = mq.Quiver(
            ["U(1)", "[U(2)]"],
            [(0, 1, 1)],
            hs_kwargs={
                "max_flux": {0: 0},
                "fugacities": {0: "w_top"},
            },
        )
        hs_cb_before = q_cb.coulomb_hs(order=2, refined=True)
        assert str(hs_cb_before) == "1 + t + t**2"

        for ext in ("mqdb", "json", "csv"):
            p = tmp_path / f"q_cb.{ext}"
            q_cb.save(p)
            loaded_obj = mq.load(p)
            q_cb_after = (
                loaded_obj[0].quiver
                if isinstance(loaded_obj, mq.QuiverDatabase)
                else loaded_obj
            )
            assert q_cb_after.hs_kwargs == {
                "max_flux": {0: 0},
                "fugacities": {0: "w_top"},
            }
            assert list(q_cb_after.hs_kwargs["max_flux"].keys()) == [0]
            assert isinstance(next(iter(q_cb_after.hs_kwargs["max_flux"])), int)
            assert (
                sp.expand(
                    q_cb_after.coulomb_hs(order=2, refined=True).expr
                    - hs_cb_before.expr
                )
                == 0
            )

        raw_json_dict = json.loads(q_cb.to_json())
        cq_restored = mq.CoreQuiver.from_dict(raw_json_dict)
        q_restored = mq.Quiver.from_dict(raw_json_dict)
        assert cq_restored.hs_kwargs["max_flux"] == {0: 0}
        assert q_restored.hs_kwargs["fugacities"] == {0: "w_top"}

        q_hb = mq.Quiver(
            ["U(1)", "[U(2)]"],
            [(0, 1, 1)],
            hs_kwargs={
                "fugacities": {1: ["f1", "f2"]},
                "half_integer": {0: False},
                "discrete_gauging": {
                    "nodes": [0],
                    "parity": {"0": 1},
                    "flavor_reflection": {"1": 2},
                },
            },
        )
        assert q_hb.hs_kwargs["discrete_gauging"]["parity"] == {0: 1}
        assert q_hb.hs_kwargs["discrete_gauging"]["flavor_reflection"] == {
            1: 2
        }

        q_hb_pure = mq.Quiver(
            ["U(1)", "[U(2)]"],
            [(0, 1, 1)],
            hs_kwargs={"fugacities": {1: ["f1", "f2"]}},
        )
        hs_hb_before = q_hb_pure.higgs_hs(order=2, refined=True)
        assert any(s.name == "f1" for s in hs_hb_before.fugacities)

        rec_hb = mq.QuiverRecord(id="hb_kw", quiver=q_hb_pure)
        rec_path = tmp_path / "rec_hb.mqdb"
        rec_hb.save(rec_path)
        rec_hb_loaded = mq.load(rec_path)
        assert rec_hb_loaded.hs_kwargs == {"fugacities": {1: ["f1", "f2"]}}
        hs_hb_after = rec_hb_loaded.quiver.higgs_hs(order=2, refined=True)
        assert sp.expand(hs_hb_after.expr - hs_hb_before.expr) == 0

    def test_character_decomposed_series_in_quiver_record(
        self, tmp_path: Path
    ) -> None:
        """Verify character-decomposed `SeriesResult` slots round-trip.

        Args:
            tmp_path (Path): Temporary directory fixture.
        """
        q = mq.t_su(3)
        sr_dec = q.coulomb_hs(order=1, refined=True).decompose(
            "A2", max_order=1
        )
        sr_hb_dec = q.higgs_hs(order=1, refined=True).decompose(
            "A2", max_order=1
        )
        sr_pl = q.coulomb_hs(order=1, refined=True).pl(order=1)
        sr_hwg = sr_dec.to_hwg()

        rec = mq.QuiverRecord(
            id="tsu3_dec",
            quiver=q,
            hilbert_series=sr_dec,
            coulomb_hs=sr_dec,
            higgs_hs=sr_hb_dec,
            hs_refined=sr_dec,
            pl_refined=sr_pl,
            hwg=sr_hwg,
        )
        db = mq.QuiverDatabase([rec])

        for ext in ("mqdb", "json", "csv"):
            p = tmp_path / f"db_dec.{ext}"
            db.save(p)
            db_back = mq.load(p)
            r_back = db_back["tsu3_dec"]
            for slot_name in (
                "hilbert_series",
                "coulomb_hs",
                "higgs_hs",
                "hs_refined",
            ):
                sr_back = getattr(r_back, slot_name)
                assert isinstance(sr_back, mq.SeriesResult)
                assert sr_back.algebra == "A2"
                assert sr_back.decompositions is not None
                assert (1, 1) in sr_back.decompositions[1]
            assert isinstance(r_back.pl_refined, mq.SeriesResult)
            assert isinstance(r_back.hwg, mq.SeriesResult)

        db_single = mq.QuiverDatabase(
            [mq.QuiverRecord(id="tsu3_only_cb", quiver=q, coulomb_hs=sr_dec)]
        )
        p_single = tmp_path / "single_cb.mqdb"
        db_single.save(p_single)
        r_single = mq.load(p_single)[0]
        assert r_single.coulomb_hs is not None
        assert r_single.coulomb_hs.algebra == "A2"
        assert r_single.coulomb_hs.decompositions is not None

    def test_quiver_record_coulomb_higgs_wreathed_separation(
        self, tmp_path: Path
    ) -> None:
        """Verify Higgs-only & wreathed-only records keep `coulomb_hs=None`.

        Args:
            tmp_path (Path): Temporary directory fixture.
        """
        q = mq.Quiver("(2)-[4]")
        hb_sr = q.higgs_hs(order=2)

        rec1 = mq.QuiverRecord(id="sqcd_sr", quiver=q, higgs_hs=hb_sr)
        assert rec1.coulomb_hs is None
        assert rec1.higgs_hs is not None and rec1.higgs_hs.branch == "higgs"
        assert rec1.hilbert_series is not None
        assert rec1.hilbert_series.branch == "higgs"

        rec2 = mq.QuiverRecord(
            id="sqcd_list", quiver=q, higgs_hs=[1, 0, 15, 0, 104]
        )
        assert rec2.coulomb_hs is None
        assert rec2.hilbert_series is not None
        assert rec2.hilbert_series.branch == "higgs"
        assert rec2.higgs_hs is not None and rec2.higgs_hs.branch == "higgs"

        q_d4 = mq.affine_dynkin_quiver("D4")
        q_d4.hs_kwargs = {"group": "S3"}
        w_sr = q_d4.wreathed_hs(order=2)
        rec3 = mq.QuiverRecord(id="d4_wr", quiver=q_d4, wreathed_hs=w_sr)
        assert rec3.coulomb_hs is None
        assert rec3.wreathed_hs is not None

        db = mq.QuiverDatabase([rec1, rec2, rec3])
        for ext in ("mqdb", "json", "csv"):
            p = tmp_path / f"branches.{ext}"
            db.save(p)
            db_loaded = mq.load(p)
            assert db_loaded["sqcd_sr"].coulomb_hs is None
            assert db_loaded["sqcd_sr"].higgs_hs is not None
            assert db_loaded["sqcd_sr"].higgs_hs.branch == "higgs"
            assert db_loaded["sqcd_list"].coulomb_hs is None
            assert db_loaded["sqcd_list"].hilbert_series.branch == "higgs"
            assert db_loaded["d4_wr"].coulomb_hs is None
            assert db_loaded["d4_wr"].wreathed_hs is not None

    def test_csv_lossless_roundtrip_and_flat_fallback(
        self, tmp_path: Path
    ) -> None:
        """Verify CSV round-trip preserves `double_charge` and metadata.

        Args:
            tmp_path (Path): Temporary directory fixture.
        """
        q = mq.Quiver(
            ["SO(4)", "[USp(4)]"],
            [(0, 1, 1)],
            graph_type="OS",
            free_hypers=2,
            hs_kwargs={"double_charge": True},
        )
        sr_dc = mq.Quiver("(1)-[2]").coulomb_hs(order=4, double_charge=True)
        sr_ref = mq.Quiver("(1)-[2]").coulomb_hs(order=2, refined=True)
        hd = mq.hasse_diagram(mq.Quiver("(1)-[2]"))

        rec = mq.QuiverRecord(
            id="dc_os",
            quiver=q,
            hilbert_series=sr_dc,
            coulomb_hs=sr_dc,
            higgs_hs=sr_dc,
            hs_refined=sr_ref,
            hasse_diagram=hd,
            algebra="A1",
            notes=["note_a", "note_b"],
            metadata={"custom_key": 42},
        )
        db = mq.QuiverDatabase([rec], metadata={"tag": "v_csv", "version": 2})

        csv_path = tmp_path / "lossless.csv"
        db.to_csv(csv_path)
        db_back = mq.read_csv(csv_path)

        assert db_back.metadata.get("tag") == "v_csv"
        assert db_back.metadata.get("version") == 2
        r_back = db_back["dc_os"]
        assert r_back.hs is not None
        assert r_back.hs.double_charge is True
        assert sp.expand(r_back.hs.expr - sr_dc.expr) == 0
        assert r_back.quiver.free_hypers == 2
        assert r_back.quiver.graph_type == "OS"
        assert r_back.higgs_hs is not None
        assert sp.expand(r_back.higgs_hs.expr - sr_dc.expr) == 0
        assert r_back.hs_refined is not None
        assert sp.expand(r_back.hs_refined.expr - sr_ref.expr) == 0
        assert isinstance(r_back.hasse_diagram, mq.HasseDiagram)
        assert r_back.algebra == "A1"
        assert r_back.notes == ["note_a", "note_b"]
        assert r_back.metadata["custom_key"] == 42

        flat_csv = tmp_path / "external_flat.csv"
        with flat_csv.open("w", encoding="utf-8", newline="") as fh:
            writer = csv.DictWriter(
                fh,
                fieldnames=[
                    "id",
                    "label",
                    "order",
                    "graph_type",
                    "free_hypers",
                    "double_charge",
                    "nodes_json",
                    "edges_json",
                    "hs_kwargs_json",
                    "coefficients_json",
                ],
            )
            writer.writeheader()
            writer.writerow(
                {
                    "id": "ext_dc",
                    "label": "External OS",
                    "order": 8,
                    "graph_type": "OS",
                    "free_hypers": 3,
                    "double_charge": "True",
                    "nodes_json": json.dumps(["SO(4)", "[USp(4)]"]),
                    "edges_json": json.dumps([[0, 1, 1]]),
                    "hs_kwargs_json": json.dumps(
                        {"double_charge": True, "max_flux": {"0": 1}}
                    ),
                    "coefficients_json": json.dumps(
                        [1, 0, 3, 0, 5, 0, 7, 0, 9]
                    ),
                }
            )

        db_ext = mq.read_csv(flat_csv)
        r_ext = db_ext["ext_dc"]
        assert r_ext.quiver.free_hypers == 3
        assert r_ext.quiver.graph_type == "OS"
        assert r_ext.quiver.hs_kwargs["max_flux"] == {0: 1}
        assert r_ext.hs is not None
        assert r_ext.hs.double_charge is True
        assert sp.expand(r_ext.hs.expr - sr_dc.expr) == 0

    def test_quiver_record_preserves_user_labels(self, tmp_path: Path) -> None:
        """Verify `QuiverRecord` round-trip preserves `label == id` & `> 60`.

        Args:
            tmp_path (Path): Temporary directory fixture.
        """
        long_lbl = "X" * 65
        r1 = mq.QuiverRecord(id="T_SU3", label="T_SU3", quiver=mq.t_su(3))
        r2 = mq.QuiverRecord(
            id="q2", label=long_lbl, quiver=mq.Quiver("(1)-[2]")
        )

        p = tmp_path / "labels.mqdb"
        mq.QuiverDatabase([r1, r2]).save(p)
        db2 = mq.load(p)
        assert db2[0].label == "T_SU3"
        assert db2[1].label == long_lbl

        legacy_rec = mq.QuiverRecord.from_dict(
            {
                "case_id": "legacy_1",
                "database_category": "bench",
                "label": "Y" * 70,
                "quiver": {"nodes": ["U(1)", "[U(2)]"], "edges": [[0, 1, 1]]},
            }
        )
        assert legacy_rec.label == "U(1)-[U(2)]"

    def test_unique_isomorphism_occurrences_hs_alias_and_mqdb_version(
        self, tmp_path: Path
    ) -> None:
        """Verify `unique(by='quiver'|'hs')`, occurrences, & `mqtools_version`.

        Args:
            tmp_path (Path): Temporary directory fixture.
        """
        q1 = mq.Quiver(["U(1)", "[U(2)]"], [(0, 1, 1)])
        q2 = mq.Quiver(["[U(2)]", "U(1)"], [(0, 1, 1)])
        q3 = mq.Quiver(
            ["[U(2)]", "U(1)"], [(0, 1, 1)], hs_kwargs={"refined": True}
        )
        assert mq.are_isomorphic(q1, q2)

        db = mq.QuiverDatabase()
        db.add(q1, id="q1", hilbert_series=[1, 0, 3, 0, 5], order=2)
        db.add(q2, id="q2_perm", hilbert_series=[1, 0, 3], order=1)
        db.add(q3, id="q3_ref", hilbert_series=[1, 0, 3, 0, 5], order=2)

        dedup_q = db.unique(by="quiver")
        assert dedup_q.ids() == ["q1", "q3_ref"]
        assert dedup_q["q1"].metadata["occurrence_ids"] == ["q1", "q2_perm"]

        dedup_hs = db.unique(by="hs")
        dedup_coeff = db.unique(by="coefficients")
        assert dedup_hs.ids() == dedup_coeff.ids() == ["q1", "q2_perm"]
        assert dedup_hs.metadata["deduplicated_by"] == "hs"

        unwreathed_list = [{"partitions": [[1, 1, 1]] * 3, "hs": [1, 0, 78]}]
        db_star = mq.QuiverDatabase.from_dict(unwreathed_list)
        assert len(db_star) == 1
        assert db_star[0].quiver.n == 7
        assert str(db_star[0].hs) == "1 + 78*t"
        assert db_star[0].wreathed_hs is None

        star_json = tmp_path / "unwreathed_star.json"
        star_json.write_text(json.dumps(unwreathed_list), encoding="utf-8")
        db_star_json = mq.load(star_json)
        assert isinstance(db_star_json, mq.QuiverDatabase)
        assert db_star_json[0].quiver.n == 7

        p_db = tmp_path / "v_db.mqdb"
        p_obj = tmp_path / "v_q.mqdb"
        db.save(p_db)
        mq.save(q1, p_obj)
        env_db = json.loads(
            gzip.decompress(p_db.read_bytes()[6:]).decode("utf-8")
        )
        env_obj = json.loads(
            gzip.decompress(p_obj.read_bytes()[6:]).decode("utf-8")
        )
        assert env_db["mqtools_version"] == mq.__version__
        assert env_db["metadata"]["mqtools_version"] == mq.__version__
        assert env_obj["mqtools_version"] == mq.__version__

        q_a = mq.t_su(3)
        q_a_perm = mq.Quiver(
            ["[U(3)]", "U(2)", "U(1)"], [(0, 1, 1), (1, 2, 1)]
        )
        q_b = mq.Quiver("(1)-[2]")
        db_occ = mq.QuiverDatabase(
            [
                mq.QuiverRecord(
                    id="r1",
                    quiver=q_a,
                    arxiv="2001.00001",
                    paper={"eq": "1"},
                ),
                mq.QuiverRecord(
                    id="r2",
                    quiver=q_a_perm,
                    arxiv=None,
                    paper=None,
                ),
                mq.QuiverRecord(id="r3", quiver=q_b),
            ]
        )
        dedup_occ = db_occ.unique(by="quiver")
        assert len(dedup_occ) == 2
        assert dedup_occ[0].metadata["occurrence_count"] == 2
        assert dedup_occ[0].metadata["occurrence_ids"] == ["r1", "r2"]
        assert dedup_occ[0].metadata["occurrences"] == [
            {
                "id": "r1",
                "arxiv": "2001.00001",
                "paper": {"eq": "1", "arxiv": "2001.00001"},
            },
            {"id": "r2", "arxiv": "", "paper": None},
        ]
        assert "occurrences" not in dedup_occ[1].metadata

    def test_quiver_database_add_immutability_overrides_and_star_hydration(
        self,
    ) -> None:
        """Verify `db.add` clones records, applies overrides, & warns on dup."""
        db_star_hyd = mq.QuiverDatabase.from_dict(
            [
                {
                    "partitions": [[1, 1, 1], [1, 1, 1], [1, 1, 1]],
                    "dim_cb": 11,
                    "dim_hb": 1,
                }
            ]
        )
        q_star = db_star_hyd[0].quiver
        assert q_star.dim_cb == 11 and q_star.dim_hb == 1

        r = mq.QuiverRecord(
            id="orig",
            quiver=mq.Quiver("(1)-[2]"),
            status="PENDING",
        )
        db1 = mq.QuiverDatabase([r])
        db2 = mq.QuiverDatabase()
        added = db2.add(
            r,
            id="new_id",
            label="Updated SQED",
            category="abelian",
            arxiv="1309.2657",
            coulomb_hs=[1, 0, 3],
            custom_tag=99,
        )

        assert r.id == "orig"
        assert r.category == ""
        assert r.status == "PENDING"
        assert db1.ids() == ["orig"]
        assert "orig" in db1 and "new_id" not in db1

        assert added is db2["new_id"]
        assert added.label == "Updated SQED"
        assert added.category == "abelian"
        assert added.arxiv == "1309.2657"
        assert added.status == "PENDING"
        assert added.metadata["custom_tag"] == 99
        assert str(added.coulomb_hs) == "1 + 3*t"

        with pytest.warns(mq.MqtoolsWarning, match="Duplicate record id"):
            replaced = db2.add(
                {"quiver": {"nodes": ["U(1)", "[U(3)]"], "edges": [[0, 1, 1]]}},
                id="new_id",
                category="replaced_cat",
                status="OK",
            )
        assert len(db2) == 1
        assert db2.ids() == ["new_id"]
        assert db2["new_id"] is replaced
        assert db2["new_id"].category == "replaced_cat"
        assert db2["new_id"].status == "OK"

    def test_gzip_json_benchmark_stripping_dataframe_and_star_catch(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Verify `.json.gz`, `to_dataframe` `mqtools[dataframe]`, & star catch.

        Args:
            tmp_path (Path): Temporary directory fixture.
            monkeypatch (pytest.MonkeyPatch): Pytest monkeypatch fixture.
        """
        q = mq.t_su(3)
        rec = mq.QuiverRecord(
            id="bench_1",
            quiver=q,
            metadata={"elapsed_ms": 12.5, "keep_me": "yes"},
        )
        db = mq.QuiverDatabase([rec], keep_benchmark_info=True)
        gz_path = tmp_path / "archive.json.gz"
        mq.save(db, gz_path)
        assert gz_path.read_bytes()[:2] == b"\x1f\x8b"
        assert '"elapsed_ms"' in gzip.decompress(gz_path.read_bytes()).decode(
            "utf-8"
        )

        loaded_strip = mq.read_json(gz_path, keep_benchmark_info=False)
        assert "elapsed_ms" not in loaded_strip[0].metadata
        assert loaded_strip[0].metadata["keep_me"] == "yes"

        loaded_keep = mq.load(gz_path, keep_benchmark_info=True)
        assert loaded_keep[0].metadata["elapsed_ms"] == 12.5

        pd = pytest.importorskip("pandas")
        df_real = db.to_dataframe()
        assert isinstance(df_real, pd.DataFrame)
        assert df_real.shape == (1, 14)
        assert df_real.loc[0, "id"] == "bench_1"
        assert "quiver" in df_real.columns

        monkeypatch.setitem(sys.modules, "pandas", None)
        with pytest.raises(ImportError, match=r"mqtools\[dataframe\]"):
            db.to_dataframe()

        empty_db = mq.QuiverDatabase.from_dict(
            [{"partitions": [[-1, 2]], "central_node_type": "U"}]
        )
        assert empty_db[0].quiver.n == 0
        with pytest.raises(TypeError, match=r"not iterable|partition"):
            mq.QuiverDatabase.from_dict(
                [{"partitions": [123], "central_node_type": "U"}]
            )
