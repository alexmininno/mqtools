# API Reference: Catalogs, Star Mergers & Parallel Pipelines

Exact API signatures and specifications for finite/affine/quotient quiver template catalogs, star-shaped $T_\rho[\mathrm{SU}(N)]$ quiver mergers, Class $\mathcal{S}$ databases, out-of-core disk queues, and parallel BFS deformation pipelines. See [Guide 17: Catalogs, Star Mergers & Parallel Pipelines](../guides/17_catalogs_and_star_mergers.md) for usage examples.

---

## 1. Finite, Affine & Quotient Template Catalogs

<a id="mqtools.DynkinDiagram"></a>
<a id="mqtools.dynkin_quivers"></a>
<a id="mqtools.AffineDynkinQuivers"></a>
<a id="mqtools.affine_dynkin_quivers"></a>
<a id="mqtools.QuotientQuivers"></a>
<a id="mqtools.quotient_quivers"></a>
<a id="mqtools.quotient_quiver"></a>
<a id="mqtools.sort_algebra_labels"></a>

```python
class mqtools.DynkinDiagram(
    rank_limit: int | None = None,
    min_hb: int | str | list[str] | None = None,
    max_hb: int | None = None,
    min_cb: int | None = None,
    max_cb: int | None = None,
    algebra: str | list[str] | None = None,
    unique: bool = True,
    *,
    rank_algebra: int | None = None,
    unit_ranks: bool = False,
)

mqtools.dynkin_quivers(
    rank_limit: int | None = None,
    min_hb: int | None = None,
    max_hb: int | None = None,
    min_cb: int | None = None,
    max_cb: int | None = None,
    algebra: str | list[str] | None = None,
    unique: bool = True,
    *,
    rank_algebra: int | None = None,
    unit_ranks: bool = False,
) -> DynkinDiagram

class mqtools.AffineDynkinQuivers(
    rank_limit: int | None = None,
    min_hb: int | None = None,
    max_hb: int | None = None,
    min_cb: int | None = None,
    max_cb: int | None = None,
    algebra: str | list[str] | None = None,
    unique: bool = True,
    *,
    rank_algebra: int | None = None,
)

mqtools.affine_dynkin_quivers(
    rank_limit: int | None = None,
    min_hb: int | None = None,
    max_hb: int | None = None,
    min_cb: int | None = None,
    max_cb: int | None = None,
    algebra: str | list[str] | None = None,
    unique: bool = True,
    *,
    rank_algebra: int | None = None,
) -> AffineDynkinQuivers

class mqtools.QuotientQuivers(
    rank_limit: int | None = None,
    min_hb: int | str | list[str] | None = None,
    max_hb: int | None = None,
    min_cb: int | None = None,
    max_cb: int | None = None,
    algebra: str | list[str] | None = None,
    orthosymplectic: bool = False,
    unique: bool = True,
    *,
    rank_algebra: int | None = None,
)

mqtools.quotient_quivers(
    rank_limit: int | None = None,
    min_hb: int | None = None,
    max_hb: int | None = None,
    min_cb: int | None = None,
    max_cb: int | None = None,
    algebra: str | list[str] | None = None,
    orthosymplectic: bool = False,
    unique: bool = True,
    *,
    rank_algebra: int | None = None,
) -> QuotientQuivers

mqtools.quotient_quiver(
    algebra: str | tuple[str, int],
    n: int | None = None,
    *,
    orthosymplectic: bool = False,
    k: int = 1,
) -> Quiver

mqtools.sort_algebra_labels(labels: list[str]) -> list[str]
```

---

## 2. Star-Shaped Quiver Mergers & Class $\mathcal{S}$ Databases

<a id="mqtools.TRhoSigmaMerger"></a>
<a id="mqtools.StarQuiverDatabase"></a>
<a id="mqtools.star_quiver_database"></a>
<a id="mqtools.E7QuiverDatabase"></a>
<a id="mqtools.e7_quiver_database"></a>
<a id="mqtools.E8QuiverDatabase"></a>
<a id="mqtools.e8_quiver_database"></a>

```python
class mqtools.TRhoSigmaMerger()

class mqtools.StarQuiverDatabase(
    N: int,
    k: int,
    min_hb: int | None = None,
    max_hb: int | None = None,
    min_cb: int | None = None,
    max_cb: int | None = None,
    central_node_type: str = "U",
    as_quivers: bool = True,
    *,
    good_only: bool = True,
    unique: bool = True,
)

mqtools.star_quiver_database(
    N: int,
    k: int,
    min_hb: int | None = None,
    max_hb: int | None = None,
    min_cb: int | None = None,
    max_cb: int | None = None,
    central_node_type: str = "U",
    as_quivers: bool = True,
    *,
    good_only: bool = True,
    unique: bool = True,
) -> StarQuiverDatabase

class mqtools.E7QuiverDatabase(
    N: int,
    min_hb: int | None = None,
    max_hb: int | None = None,
    min_cb: int | None = None,
    max_cb: int | None = None,
    central_node_type: str = "U",
    as_quivers: bool = True,
    *,
    good_only: bool = True,
    unique: bool = True,
)

mqtools.e7_quiver_database(
    N: int,
    min_hb: int | None = None,
    max_hb: int | None = None,
    min_cb: int | None = None,
    max_cb: int | None = None,
    central_node_type: str = "U",
    as_quivers: bool = True,
    *,
    good_only: bool = True,
    unique: bool = True,
) -> E7QuiverDatabase

class mqtools.E8QuiverDatabase(
    N: int,
    min_hb: int | None = None,
    max_hb: int | None = None,
    min_cb: int | None = None,
    max_cb: int | None = None,
    central_node_type: str = "U",
    as_quivers: bool = True,
    *,
    good_only: bool = True,
    unique: bool = True,
)

mqtools.e8_quiver_database(
    N: int,
    min_hb: int | None = None,
    max_hb: int | None = None,
    min_cb: int | None = None,
    max_cb: int | None = None,
    central_node_type: str = "U",
    as_quivers: bool = True,
    *,
    good_only: bool = True,
    unique: bool = True,
) -> E8QuiverDatabase
```

---

## 3. Out-of-Core Disk Queue & Parallel BFS Deformation Pipeline

<a id="mqtools.DiskQueue"></a>
<a id="mqtools.disk_queue"></a>
<a id="mqtools.DatabaseGraph"></a>
<a id="mqtools.database_graph"></a>
<a id="mqtools.process_hb_seeds"></a>
<a id="mqtools.expand_batch"></a>
<a id="mqtools.run_bfs_pipeline"></a>
<a id="mqtools.save_database_graph"></a>
<a id="mqtools.load_database_graph"></a>
<a id="mqtools.load_visited_ids"></a>

```python
class mqtools.DiskQueue(
    directory: str | None = None,
    N: int | None = None,
    hb: int = 0,
    *,
    n_val: int | None = None,
) -> None

mqtools.disk_queue(
    directory: str | None = None,
    N: int | None = None,
    hb: int = 0,
    *,
    n_val: int | None = None,
) -> DiskQueue

class mqtools.DatabaseGraph(*args, backend=None, **kwargs)

mqtools.database_graph(filename: str | None = None) -> DatabaseGraph

mqtools.process_hb_seeds(
    hb: int,
    seeds: list[Quiver],
    current_max_depth: int,
    output_dir: str | DiskQueue,
    *,
    rank_limit: int | None = None,
    algebra: str | list[str] | None = None,
    include_affine: bool = True,
    fi_only: bool = False,
) -> str

mqtools.expand_batch(
    batch_data: tuple[list[tuple[Quiver, int, str | None, str]], int, int, int]
    | tuple[list[tuple[Quiver, int, str | None, str]], int, int, int, dict[str, Any]],
) -> list[dict[str, Any]]

mqtools.run_bfs_pipeline(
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
) -> DatabaseGraph

mqtools.save_database_graph(graph: nx.DiGraph, filename: str) -> str

mqtools.load_database_graph(filename: str | None = None) -> DatabaseGraph

mqtools.load_visited_ids(filename: str) -> set[str]
```
