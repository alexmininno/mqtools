"""Multiprocessing worker routines for parallel quiver generation pipelines.

Executes distributed quiver deformations, canonical isomorphism hashing,
out-of-core BFS traversal, and atomic JSON transition-graph persistence.
"""

from __future__ import annotations

import html
import inspect
import json
import os
import sys
from collections import deque
from collections.abc import Mapping
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from typing import Any

import networkx as nx

from mqtools.deformation.deformer import QuiverDeformer
from mqtools.physics import dim_hb as _dim_hb
from mqtools.queue import DiskQueue
from mqtools.quiver import Quiver


def get_quiver_id(quiver: Quiver, *, include_rebalancing: bool = False) -> str:
    """Compute a canonical Weisfeiler--Lehman hash identifier for `quiver`.

    Ignores transient `is_rebalancing` markers by default so physically
    isomorphic magnetic quivers map to the same database node identifier.

    Args:
        quiver (Quiver): Quiver graph to hash.
        include_rebalancing (bool, optional): If `True`, distinguishes nodes
            marked with `is_rebalancing=True`. Defaults to `False`.

    Returns:
        str: Hexadecimal Weisfeiler--Lehman graph hash.
    """
    return quiver.get_wl_hash(include_rebalancing=include_rebalancing)


class DatabaseGraph(nx.DiGraph):
    """Directed transition graph storing magnetic quivers and deformations.

    Subclasses `networkx.DiGraph` so every NetworkX graph algorithm and
    node-link serializer works directly while providing quiver insertion,
    lossless `Quiver` reconstruction, atomic JSON persistence, and rich
    tabular summaries.
    """

    def add_quiver(
        self,
        quiver: Quiver,
        dim_hb: int | None = None,
        *,
        quiver_id: str | None = None,
    ) -> str:
        """Insert `quiver` into the database graph if not already present.

        Args:
            quiver (Quiver): Magnetic quiver to record.
            dim_hb (int | None, optional): Precomputed quaternionic Higgs
                branch dimension. When `None`, evaluates `quiver.dim_hb()`.
                Defaults to `None`.
            quiver_id (str | None, optional): Explicit node hash identifier.
                When `None`, evaluates `get_quiver_id(quiver)`. Defaults to
                `None`.

        Returns:
            str: Canonical node identifier of the stored quiver.
        """
        clean_q = quiver.copy()
        clean_q.reset_rebalancing()
        qid = quiver_id if quiver_id is not None else get_quiver_id(clean_q)
        if qid not in self:
            hb_val = _dim_hb(clean_q, warn=False) if dim_hb is None else dim_hb
            node_attrs: dict[str, Any] = {
                "quiver": clean_q.to_dict(compact=True),
                "adj": clean_q.adjacency_matrix(absent_value=0.0).tolist(),
                "ranks": [n.rank for n in clean_q.nodes],
                "node_labels": [str(n) for n in clean_q.nodes],
                "graph_type": clean_q.graph_type,
                "dimHB": hb_val,
                "dimCB": clean_q.dim_cb(),
            }
            if clean_q.free_hypers > 0:
                node_attrs["free_hypers"] = int(clean_q.free_hypers)
            self.add_node(qid, **node_attrs)
        return qid

    def add_transition(
        self,
        parent: str | Quiver,
        child: str | Quiver,
        deformation: str,
        multiplier: int = 1,
    ) -> None:
        """Record a directed deformation edge `parent -> child`.

        Args:
            parent (str | Quiver): Source quiver or its node identifier.
            child (str | Quiver): Target quiver or its node identifier.
            deformation (str): Deformation template label or tunnel path
                (e.g. `"E6^(1)"` or `"A3^(1)->A1^(1)"`).
            multiplier (int, optional): Subtraction multiplicity. Defaults to
                `1`.
        """
        u = self.add_quiver(parent) if isinstance(parent, Quiver) else parent
        v = self.add_quiver(child) if isinstance(child, Quiver) else child
        if u == v:
            return
        if not self.has_edge(u, v):
            self.add_edge(
                u, v, deformation=str(deformation), multiplier=int(multiplier)
            )

    def to_quiver(self, node_id: str) -> Quiver:
        """Reconstruct the `Quiver` stored under `node_id`.

        Args:
            node_id (str): Canonical quiver hash key in the graph.

        Returns:
            Quiver: Reconstructed `Quiver` instance.

        Raises:
            KeyError: If `node_id` is not present in the graph.
        """
        if node_id not in self:
            raise KeyError(
                f"Quiver ID {node_id!r} is not present in DatabaseGraph."
            )
        attrs = self.nodes[node_id]
        if "quiver" in attrs and isinstance(attrs["quiver"], Mapping):
            q_dict = dict(attrs["quiver"])
            q = Quiver.from_dict(q_dict)
            if (
                "graph_type" not in q_dict
                and "graph_type" in attrs
                and attrs["graph_type"]
            ):
                q.graph_type = attrs["graph_type"]
            if (
                "free_hypers" not in q_dict
                and "free_hypers" in attrs
                and attrs["free_hypers"]
            ):
                q.free_hypers = int(attrs["free_hypers"])
            return q  # type: ignore[return-value]
        adj = attrs["adj"]
        nodes_spec = attrs.get("node_labels") or attrs["ranks"]
        q = Quiver.from_adjacency(adj, nodes_spec)
        if "graph_type" in attrs and attrs["graph_type"]:
            q.graph_type = attrs["graph_type"]
        if "free_hypers" in attrs and attrs["free_hypers"]:
            q.free_hypers = int(attrs["free_hypers"])
        return q

    def quivers(self) -> dict[str, Quiver]:
        """Reconstruct all stored quivers ordered by decreasing `dim_cb`.

        Returns:
            dict[str, Quiver]: Mapping `{quiver_id: Quiver}` sorted from
            largest to smallest Coulomb branch dimension.
        """
        ordered_ids = sorted(
            self.nodes(),
            key=lambda qid: (
                -int(
                    self.nodes[qid].get(
                        "dimCB", sum(self.nodes[qid].get("ranks", []))
                    )
                ),
                str(qid),
            ),
        )
        return {qid: self.to_quiver(qid) for qid in ordered_ids}

    def quiver_list(self) -> list[Quiver]:
        """Return all stored quivers ordered by decreasing `dim_cb`.

        Returns:
            list[Quiver]: Ordered list of reconstructed `Quiver` objects.
        """
        return list(self.quivers().values())

    def transitions(self) -> list[tuple[str, str, str, int]]:
        """Return all recorded deformation edges as 4-tuples.

        Returns:
            list[tuple[str, str, str, int]]: List of
            `(parent_id, child_id, deformation, multiplier)` tuples.
        """
        return [
            (
                str(u),
                str(v),
                str(data.get("deformation", "")),
                int(data.get("multiplier", 1)),
            )
            for u, v, data in self.edges(data=True)
        ]

    def to_dict(self) -> dict[str, Any]:
        """Serialize this `DatabaseGraph` to a JSON-compatible node-link dict.

        Returns:
            dict[str, Any]: NetworkX node-link dictionary representation.
        """
        return dict(nx.node_link_data(self))

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> DatabaseGraph:
        """Reconstruct a `DatabaseGraph` from a node-link dictionary.

        Args:
            data (Mapping[str, Any]): NetworkX node-link dictionary (with
                `"links"` or `"edges"`).

        Returns:
            DatabaseGraph: Reconstructed directed transition graph.
        """
        raw = dict(data)
        raw.pop("__mqtools_type__", None)
        if "links" in raw and "edges" not in raw:
            nx_g = nx.node_link_graph(raw, edges="links")
        else:
            nx_g = nx.node_link_graph(raw)
        db_g = cls()
        db_g.graph.update(nx_g.graph)
        db_g.add_nodes_from(nx_g.nodes(data=True))
        db_g.add_edges_from(nx_g.edges(data=True))
        return db_g

    def save(
        self,
        filename: str | os.PathLike[str],
        format: str | None = None,
        **kwargs: Any,
    ) -> str:
        """Serialize this `DatabaseGraph` to `filename`.

        Args:
            filename (str | os.PathLike[str]): Destination path on disk.
            format (str | None, optional): Explicit serialization format
                (`"json"`, `"mqdb"`, or `"pickle"`). When `None`, inferred
                from `filename` extension (defaults to atomic JSON node-link
                format when extension is `.json`). Defaults to `None`.
            **kwargs (Any): Additional keyword arguments forwarded to
                `mqtools.io.save` for `.mqdb` or `.pkl` exports.

        Returns:
            str: Saved filesystem path `filename`.
        """
        fname_str = os.fspath(filename)
        fmt = (format or "").strip().lower()
        if fmt in ("mqdb", "pickle", "pkl") or (
            not fmt and fname_str.lower().endswith((".mqdb", ".pkl", ".pickle"))
        ):
            from mqtools.io import save as _save_mq

            return str(_save_mq(self, fname_str, format=format, **kwargs))
        return save_database_graph(self, fname_str)

    def summary(self) -> str:
        """Return a plain-text summary of stored quivers and transitions.

        Returns:
            str: Multi-line ASCII summary table.
        """
        q_map = self.quivers()
        lines = [
            f"DatabaseGraph(quivers={self.number_of_nodes()}, "
            f"transitions={self.number_of_edges()})",
            f"{'ID':<12} {'Nodes':>5} {'dim_CB':>6} "
            f"{'dim_HB':>6} {'Out':>4}  {'Gauge Nodes'}",
            "-" * 70,
        ]
        for qid, q in q_map.items():
            attrs = self.nodes[qid]
            cb = attrs.get("dimCB", q.dim_cb())
            hb = attrs.get("dimHB", _dim_hb(q, warn=False))
            hb_s = "N/A" if hb is None else str(hb)
            out_deg = self.out_degree(qid)
            nodes_str = ", ".join(str(nd) for nd in q.nodes)
            lines.append(
                f"{qid[:10]:<12} {q.n:>5} {cb:>6} "
                f"{hb_s:>6} {out_deg:>4}  [{nodes_str}]"
            )
        if self.number_of_edges() > 0:
            lines.append("-" * 70)
            for u, v, deform, mult in self.transitions():
                mult_tag = f" (x{mult})" if mult > 1 else ""
                lines.append(f"  {u[:10]} -> {v[:10]} : {deform}{mult_tag}")
        return "\n".join(lines)

    def _repr_html_(self) -> str:
        """Return an HTML diagnostic table of quivers and transitions.

        Returns:
            str: HTML table string for Jupyter display.
        """
        q_map = self.quivers()
        max_rows = 25
        rows = [
            "<div style='margin:4px 0'>",
            f"<strong>DatabaseGraph</strong> "
            f"({self.number_of_nodes()} quivers, "
            f"{self.number_of_edges()} transitions)",
            "<table style='border-collapse:collapse;margin-top:4px'>",
            "<thead><tr>"
            "<th style='padding:3px 8px;text-align:left'>ID</th>"
            "<th style='padding:3px 8px;text-align:right'>Nodes</th>"
            "<th style='padding:3px 8px;text-align:right'>dim_H(C)</th>"
            "<th style='padding:3px 8px;text-align:right'>dim_H(H)</th>"
            "<th style='padding:3px 8px;text-align:right'>Out</th>"
            "<th style='padding:3px 8px;text-align:left'>Nodes</th>"
            "</tr></thead><tbody>",
        ]
        items = list(q_map.items())
        for qid, q in items[:max_rows]:
            attrs = self.nodes[qid]
            cb = attrs.get("dimCB", q.dim_cb())
            hb = attrs.get("dimHB", _dim_hb(q, warn=False))
            hb_s = "N/A" if hb is None else str(hb)
            out_deg = self.out_degree(qid)
            nodes_str = html.escape(", ".join(str(nd) for nd in q.nodes))
            esc_id = html.escape(qid[:10])
            rows.append(
                "<tr>"
                f"<td style='padding:2px 8px'><code>{esc_id}</code></td>"
                f"<td style='padding:2px 8px;text-align:right'>{q.n}</td>"
                f"<td style='padding:2px 8px;text-align:right'>{cb}</td>"
                f"<td style='padding:2px 8px;text-align:right'>{hb_s}</td>"
                f"<td style='padding:2px 8px;text-align:right'>{out_deg}</td>"
                f"<td style='padding:2px 8px'><code>[{nodes_str}]</code></td>"
                "</tr>"
            )
        if len(items) > max_rows:
            rem = len(items) - max_rows
            rows.append(
                "<tr><td colspan='6' style='padding:3px 8px;"
                "font-style:italic'>"
                f"... {rem} more quivers omitted ...</td></tr>"
            )
        rows.append("</tbody></table>")

        edges = self.transitions()
        if edges:
            rows.append(
                "<div style='margin-top:4px'><strong>Transitions:</strong> "
            )
            edge_tags = []
            for u, v, deform, mult in edges[:20]:
                m_str = f" (x{mult})" if mult > 1 else ""
                tag = html.escape(f"{u[:8]} -> {v[:8]} [{deform}{m_str}]")
                edge_tags.append(f"<code>{tag}</code>")
            rows.append(", ".join(edge_tags))
            if len(edges) > 20:
                rows.append(f" <em>(+{len(edges) - 20} more)</em>")
            rows.append("</div>")
        rows.append("</div>")
        return "".join(rows)

    def __repr__(self) -> str:
        """Return a concise representation of `DatabaseGraph`.

        Returns:
            str: Summary string with quiver and transition counts.
        """
        return (
            f"DatabaseGraph(quivers={self.number_of_nodes()}, "
            f"transitions={self.number_of_edges()})"
        )

    def __str__(self) -> str:
        """Return a concise string representation of `DatabaseGraph`.

        Returns:
            str: Summary string matching `__repr__`.
        """
        return repr(self)


def save_database_graph(graph: nx.DiGraph, filename: str) -> str:
    """Serialize a directed transition graph to disk in JSON node-link format.

    Writes first to a process-specific temporary file before atomic `os.replace`
    to prevent corruption under concurrent worker access.

    Args:
        graph (nx.DiGraph): Directed graph representing the quiver transition
            database.
        filename (str): Target destination path for the JSON graph file.

    Returns:
        str: Saved filesystem path `filename`.
    """
    parent_dir = os.path.dirname(filename)
    if parent_dir:
        os.makedirs(parent_dir, exist_ok=True)
    data = nx.node_link_data(graph)
    payload = json.dumps(data, indent=2)
    temp_filename = f"{filename}.tmp.{os.getpid()}"
    with open(temp_filename, "w") as f:
        f.write(payload)
    os.replace(temp_filename, filename)
    return filename


def load_database_graph(
    filename: str | os.PathLike[str] | None = None,
) -> DatabaseGraph:
    """Deserialize a `DatabaseGraph` from a `.json`, `.mqdb`, or `.pkl` file.

    Args:
        filename (str | os.PathLike[str] | None, optional): Path to the graph
            file on disk. When `None` or not yet created on disk, returns an
            empty `DatabaseGraph`. Defaults to `None`.

    Returns:
        DatabaseGraph: Reconstructed directed transition graph.
    """
    if filename is not None and os.path.exists(filename):
        fname_str = os.fspath(filename)
        if fname_str.lower().endswith((".mqdb", ".pkl", ".pickle")):
            from mqtools.io import load as _load_mq

            obj = _load_mq(fname_str)
            if isinstance(obj, DatabaseGraph):
                return obj
            if isinstance(obj, Mapping):
                return DatabaseGraph.from_dict(obj)
        with open(fname_str) as f:
            raw = json.load(f)
        if isinstance(raw, Mapping) and "payload" in raw and "format" in raw:
            from mqtools.io import load as _load_mq

            obj = _load_mq(fname_str)
            if isinstance(obj, DatabaseGraph):
                return obj
        return DatabaseGraph.from_dict(raw)
    return DatabaseGraph()


def database_graph(filename: str | None = None) -> DatabaseGraph:
    """Construct an empty `DatabaseGraph` or load an existing JSON graph file.

    Args:
        filename (str | None, optional): Optional JSON node-link file path to
            load. Defaults to `None`.

    Returns:
        DatabaseGraph: Empty or deserialized `DatabaseGraph`.
    """
    return load_database_graph(filename)


def load_visited_ids(filename: str) -> set[str]:
    """Load only the visited quiver node IDs from a JSON database graph file.

    Avoids constructing the full NetworkX graph when checking membership.

    Args:
        filename (str): Path to the JSON graph file on disk.

    Returns:
        set[str]: Set of visited quiver node ID strings.
    """
    if os.path.exists(filename):
        with open(filename) as f:
            try:
                data = json.load(f)
                return {str(node["id"]) for node in data.get("nodes", [])}
            except json.JSONDecodeError:
                return set()
    return set()


def _is_valid_connected_quiver(quiver: Quiver) -> bool:
    """Check if `quiver` is non-empty and connected without decoupled hypers.

    Args:
        quiver (Quiver): Candidate deformed quiver.

    Returns:
        bool: `True` if `quiver` has at least one node, `free_hypers == 0`,
        and a connected graph.
    """
    return (
        quiver.n > 0
        and int(getattr(quiver, "free_hypers", 0)) == 0
        and nx.is_connected(quiver.graph)
    )


def process_hb_seeds(
    hb: int,
    seeds: list[Quiver],
    current_max_depth: int,
    output_dir: str | DiskQueue,
    *,
    rank_limit: int | None = None,
    algebra: str | list[str] | None = None,
    include_affine: bool = True,
    fi_only: bool = False,
) -> str:
    """Expand seed quivers at fixed Higgs branch dimension `hb` and save JSON.

    Explores all `"Good"` Higgs-branch-preserving quiver deformations starting
    from `seeds`, tunneling through up to `current_max_depth` consecutive
    non-star intermediate quivers before returning to star-shaped quivers, and
    atomically writes `dataquiver_hb{hb}.json` inside `output_dir`.

    Args:
        hb (int): Target quaternionic Higgs branch dimension.
        seeds (list[Quiver]): Seed star-shaped quivers with `dim_hb == hb`.
        current_max_depth (int): Maximum non-star tunnel depth (`0` restricts
            to direct star-to-star deformations).
        output_dir (str | DiskQueue): Target directory path (or active
            `DiskQueue` workspace) where `dataquiver_hb{hb}.json` is written.
        rank_limit (int | None, optional): Optional maximum Cartan rank for
            deformation templates. Defaults to `None`.
        algebra (str | list[str] | None, optional): Optional algebra filter for
            deformation templates. Defaults to `None`.
        include_affine (bool, optional): Whether to include affine Dynkin
            deformations alongside finite FI moves. Defaults to `True`.
        fi_only (bool, optional): If `True`, restricts to finite Dynkin FI
            deformations. Defaults to `False`.

    Returns:
        str: Status message reporting processed item count and saved JSON path.
    """
    base_dir = (
        output_dir.directory
        if isinstance(output_dir, DiskQueue)
        else output_dir
    )
    os.makedirs(base_dir, exist_ok=True)
    filename = os.path.join(base_dir, f"dataquiver_hb{hb}.json")

    db_graph = load_database_graph(filename)
    visited_stars: set[str] = set(db_graph.nodes())
    visited_tunnels: set[tuple[str, str]] = set()
    queued_stars: set[str] = set()

    queue: deque[tuple[Quiver, int, str, str]] = deque()
    for q in seeds:
        clean_seed = q.copy()
        clean_seed.reset_rebalancing()
        qid = db_graph.add_quiver(clean_seed, dim_hb=hb)
        visited_stars.add(qid)
        if qid not in queued_stars:
            queued_stars.add(qid)
            queue.append((clean_seed, 0, qid, ""))

    if not queue:
        return f"  HB={hb}: No seeds to process."

    processed_count = 0
    while queue:
        curr_q, depth, ancestor_id, path_str = queue.popleft()
        curr_id = get_quiver_id(curr_q)
        curr_is_star = curr_q.is_star_shaped()

        if not curr_is_star and depth > current_max_depth:
            continue

        deformer = QuiverDeformer(curr_q)
        for name, _, _, mult, res_q in deformer.find_subtractions(
            rank_limit=rank_limit,
            algebra=algebra,
            include_affine=include_affine,
            check_hb=True,
            fi_only=fi_only,
        ):
            if not _is_valid_connected_quiver(res_q):
                continue

            res_id = get_quiver_id(res_q)
            if res_id == curr_id:
                continue

            if (
                res_q.classify_quiver() != "Good"
                or _dim_hb(res_q, warn=False) != hb
            ):
                continue

            if res_q.is_star_shaped():
                if res_q.is_scaled_affine():
                    continue

                clean_star = res_q.copy()
                clean_star.reset_rebalancing()
                if res_id not in visited_stars:
                    db_graph.add_quiver(clean_star, dim_hb=hb, quiver_id=res_id)
                    visited_stars.add(res_id)
                    if res_id not in queued_stars:
                        queued_stars.add(res_id)
                        queue.append((clean_star, 0, res_id, ""))

                if curr_is_star:
                    db_graph.add_transition(curr_id, res_id, name, mult)
                elif ancestor_id and ancestor_id != res_id:
                    compound = f"{path_str}->{name}" if path_str else name
                    db_graph.add_transition(ancestor_id, res_id, compound, 1)
            else:
                if depth < current_max_depth:
                    new_anc = curr_id if curr_is_star else ancestor_id
                    t_key = (res_id, new_anc)
                    if t_key not in visited_tunnels:
                        visited_tunnels.add(t_key)
                        new_path = (
                            name
                            if curr_is_star
                            else (f"{path_str}->{name}" if path_str else name)
                        )
                        queue.append((res_q, depth + 1, new_anc, new_path))

        processed_count += 1

    save_database_graph(db_graph, filename)
    return f"  HB={hb}: Processed {processed_count} items. Saved to {filename}."


def expand_batch(
    batch_data: (
        tuple[list[tuple[Quiver, int, str | None, str]], int, int, int]
        | tuple[
            list[tuple[Quiver, int, str | None, str]],
            int,
            int,
            int,
            dict[str, Any],
        ]
    ),
) -> list[dict[str, Any]]:
    """Expand a batch of frontier quivers for layer-wise parallel BFS.

    Args:
        batch_data (tuple): 4-tuple `(quiver_list, n_val, hb_val, max_depth)`
            or 5-tuple `(quiver_list, n_val, hb_val, max_depth, deform_opts)`,
            where `quiver_list` contains `(quiver, depth, ancestor_id,
            path_str)` records.

    Returns:
        list[dict[str, Any]]: Discovered `"star"` and `"tunnel"` transition
        records for downstream deduplication and `DiskQueue` enqueuing.
    """
    if len(batch_data) == 5:
        quivers_with_meta, _n_val, hb_val, max_depth, deform_opts = batch_data
    else:
        quivers_with_meta, _n_val, hb_val, max_depth = batch_data
        deform_opts = {}

    results: list[dict[str, Any]] = []
    seen_records: set[tuple[str, str, str | None]] = set()

    for curr_q, depth, ancestor_id, path_str in quivers_with_meta:
        curr_id = get_quiver_id(curr_q)
        curr_is_star = curr_q.is_star_shaped()

        if not curr_is_star and depth > max_depth:
            continue

        deformer = QuiverDeformer(curr_q)
        for name, _, _, mult, res_q in deformer.find_subtractions(
            check_hb=True, **deform_opts
        ):
            if not _is_valid_connected_quiver(res_q):
                continue

            res_id = get_quiver_id(res_q)
            if res_id == curr_id:
                continue

            if (
                res_q.classify_quiver() != "Good"
                or _dim_hb(res_q, warn=False) != hb_val
            ):
                continue

            if res_q.is_star_shaped():
                if res_q.is_scaled_affine():
                    continue

                if curr_is_star:
                    edge_info = (name, mult)
                    final_parent_id: str | None = curr_id
                else:
                    compound_name = f"{path_str}->{name}" if path_str else name
                    edge_info = (compound_name, 1)
                    final_parent_id = ancestor_id

                if final_parent_id == res_id:
                    continue

                rec_key = ("star", res_id, final_parent_id)
                if rec_key in seen_records:
                    continue
                seen_records.add(rec_key)

                clean_star = res_q.copy()
                clean_star.reset_rebalancing()
                results.append(
                    {
                        "type": "star",
                        "res_q": clean_star,
                        "res_id": res_id,
                        "parent_id": final_parent_id,
                        "edge_info": edge_info,
                        "new_depth": 0,
                    }
                )
            else:
                if depth < max_depth:
                    if curr_is_star:
                        new_ancestor = curr_id
                        new_path = name
                    else:
                        new_ancestor = ancestor_id or curr_id
                        new_path = f"{path_str}->{name}" if path_str else name

                    rec_key = ("tunnel", res_id, new_ancestor)
                    if rec_key in seen_records:
                        continue
                    seen_records.add(rec_key)

                    results.append(
                        {
                            "type": "tunnel",
                            "res_q": res_q,
                            "res_id": res_id,
                            "new_depth": depth + 1,
                            "ancestor_id": new_ancestor,
                            "new_path_str": new_path,
                        }
                    )

    return results


def _can_spawn_processes_safely() -> bool:
    """Check whether `ProcessPoolExecutor` can spawn without re-running script.

    Returns:
        bool: `True` in interactive Jupyter/REPL kernels (`__main__` lacks
        `__file__`), inside `pytest` runners, or when invoked from a function;
        `False` when called directly at `<module>` scope of a standalone
        script where `spawn` would re-execute `__main__`.
    """
    main_mod = sys.modules.get("__main__")
    main_file = getattr(main_mod, "__file__", None)
    if main_file is None:
        return True
    frame = inspect.currentframe()
    caller = frame.f_back.f_back if frame and frame.f_back else None
    return not (caller is not None and caller.f_code.co_name == "<module>")


def run_bfs_pipeline(
    seeds: list[Quiver],
    *,
    hb: int | None = None,
    max_tunnel_depth: int = 1,
    batch_size: int = 32,
    workers: int = 1,
    executor: str = "auto",
    directory: str | None = None,
    output_file: str | None = None,
    rank_limit: int | None = None,
    algebra: str | list[str] | None = None,
    include_affine: bool = True,
    fi_only: bool = False,
) -> DatabaseGraph:
    """Execute an out-of-core layer-wise BFS quiver deformation pipeline.

    Coordinates `DiskQueue` frontier rotation with `expand_batch` (serially
    when `workers == 1` or across a worker pool when `workers > 1`) to discover
    all `"Good"` star-shaped magnetic quivers reachable from `seeds` via direct
    deformations and non-star tunnels up to `max_tunnel_depth`.

    Args:
        seeds (list[Quiver]): Non-empty list of seed quivers sharing a common
            Higgs branch dimension.
        hb (int | None, optional): Target Higgs branch dimension. Inferred from
            `seeds[0].dim_hb()` when `None`. Defaults to `None`.
        max_tunnel_depth (int, optional): Maximum consecutive non-star tunnel
            steps (`0` for direct star-to-star moves). Defaults to `1`.
        batch_size (int, optional): Number of frontier states dispatched per
            `expand_batch` call. Defaults to `32`.
        workers (int, optional): Number of parallel workers (`1` runs
            in-process; `> 1` dispatches across a worker pool). Defaults to
            `1`.
        executor (str, optional): Worker pool backend when `workers > 1`:
            `"auto"` (uses `ProcessPoolExecutor` in Jupyter kernels, `pytest`,
            and `main()` functions, falling back to `ThreadPoolExecutor` when
            invoked directly at top-level `<module>` scope of a `.py` script),
            `"process"`, or `"thread"`. Defaults to `"auto"`.
        directory (str | None, optional): Scratch directory for `DiskQueue`.
            Allocates and cleans up a temporary directory when `None`. Defaults
            to `None`.
        output_file (str | None, optional): Optional JSON destination path to
            persist the resulting `DatabaseGraph`. Defaults to `None`.
        rank_limit (int | None, optional): Optional maximum Cartan rank for
            deformation templates. Defaults to `None`.
        algebra (str | list[str] | None, optional): Optional algebra filter for
            deformation templates. Defaults to `None`.
        include_affine (bool, optional): Whether to include affine Dynkin
            deformations. Defaults to `True`.
        fi_only (bool, optional): If `True`, restricts to finite Dynkin FI
            deformations. Defaults to `False`.

    Returns:
        DatabaseGraph: Populated transition graph of discovered star quivers.

    Raises:
        ValueError: If `batch_size < 1`, `workers < 1`, or `executor` is not
            one of `"auto"`, `"process"`, `"thread"`.
    """
    if batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size!r}.")
    if workers < 1:
        raise ValueError(f"workers must be >= 1, got {workers!r}.")
    exec_mode = executor.strip().lower()
    if exec_mode not in ("auto", "process", "thread"):
        raise ValueError(
            f"executor must be 'auto', 'process', or 'thread', got "
            f"{executor!r}."
        )

    db_graph = load_database_graph(output_file)
    if not seeds:
        if output_file is not None:
            save_database_graph(db_graph, output_file)
        return db_graph

    target_hb = _dim_hb(seeds[0], warn=False) if hb is None else hb
    n_label = max((q.n for q in seeds), default=0)
    deform_opts: dict[str, Any] = {
        "rank_limit": rank_limit,
        "algebra": algebra,
        "include_affine": include_affine,
        "fi_only": fi_only,
    }

    visited_stars: set[str] = set(db_graph.nodes())
    visited_tunnels: set[tuple[str, str | None]] = set()
    enqueued_stars: set[str] = set()

    with DiskQueue(directory=directory, N=n_label, hb=target_hb) as dq:
        for seed in seeds:
            if _dim_hb(seed, warn=False) != target_hb:
                continue
            clean_seed = seed.copy()
            clean_seed.reset_rebalancing()
            qid = db_graph.add_quiver(clean_seed, dim_hb=target_hb)
            visited_stars.add(qid)
            if qid not in enqueued_stars:
                enqueued_stars.add(qid)
                dq.enqueue((clean_seed, 0, qid, ""))

        pool: ProcessPoolExecutor | ThreadPoolExecutor | None = None
        if workers > 1:
            use_proc = exec_mode == "process" or (
                exec_mode == "auto" and _can_spawn_processes_safely()
            )
            pool = (
                ProcessPoolExecutor(max_workers=workers)
                if use_proc
                else ThreadPoolExecutor(max_workers=workers)
            )
        try:
            while dq.swap_layers():
                batches = []
                while True:
                    chunk = dq.fetch_batch(batch_size)
                    if not chunk:
                        break
                    batches.append(
                        (
                            chunk,
                            n_label,
                            target_hb,
                            max_tunnel_depth,
                            deform_opts,
                        )
                    )

                if pool is not None and len(batches) > 0:
                    batch_outputs = list(pool.map(expand_batch, batches))
                else:
                    batch_outputs = [expand_batch(b) for b in batches]

                for records in batch_outputs:
                    for item in records:
                        res_q: Quiver = item["res_q"]
                        res_id: str = item["res_id"]
                        if item["type"] == "star":
                            if res_id not in visited_stars:
                                db_graph.add_quiver(
                                    res_q,
                                    dim_hb=target_hb,
                                    quiver_id=res_id,
                                )
                                visited_stars.add(res_id)
                                if res_id not in enqueued_stars:
                                    enqueued_stars.add(res_id)
                                    dq.enqueue((res_q, 0, res_id, ""))

                            parent_id = item.get("parent_id")
                            edge_info = item.get("edge_info")
                            if parent_id and edge_info:
                                db_graph.add_transition(
                                    parent_id,
                                    res_id,
                                    edge_info[0],
                                    edge_info[1],
                                )
                        else:
                            anc_id = item.get("ancestor_id")
                            t_key = (res_id, anc_id)
                            if t_key not in visited_tunnels:
                                visited_tunnels.add(t_key)
                                dq.enqueue(
                                    (
                                        res_q,
                                        item["new_depth"],
                                        anc_id,
                                        item["new_path_str"],
                                    )
                                )
        finally:
            if pool is not None:
                pool.shutdown(wait=True)

    if output_file is not None:
        save_database_graph(db_graph, output_file)
    return db_graph
