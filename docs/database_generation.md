# Database Generation Guide

This guide covers two database generation scripts available in `scripts/`:

- `generate_quiver_db.py` — general-purpose database for arbitrary quivers
- `generate_star_db.py` — specialised database for star-shaped quivers connected by deformations

---

## `generate_quiver_db.py`

Generates a JSON database of all valid (Good or Ugly) connected quivers up to a specified number of nodes, optionally computing both Coulomb and Higgs Branch Hilbert Series.

### Usage

```bash
python scripts/generate_quiver_db.py \
    --max_nodes 5 \
    --max_rank 1 \
    --max_edges 1 \
    --max_order 10 \
    [--higgs] \
    [--with_flavors] \
    [--num_cpus N] \
    [--output quiver_db.json]
```

Alternatively, specify exact node counts:
```bash
python scripts/generate_quiver_db.py --nodes 2 4 6 --max_rank 2 --max_edges 1 --max_order 10
```

### Arguments

| Flag | Default | Description |
|------|---------|-------------|
| `--max_nodes N` | — | Generate quivers for 1 to N nodes (mutually exclusive with `--nodes`) |
| `--nodes N [N ...]` | — | Generate quivers for specific node counts only |
| `--max_rank R` | required | Maximum gauge node rank |
| `--max_edges E` | required | Maximum number of edges between each pair of nodes |
| `--max_order O` | 10 | Truncation order for HS and PL |
| `--higgs` | off | Compute Higgs Branch HS and PL using `hilbert_series_higgs` |
| `--with_flavors` | off | Allow nodes to be flavors (no flavor–flavor edges) |
| `--num_cpus N` | all CPUs | Number of parallel workers |
| `--strict_hs` | off | Crash on quivers whose HS does not start with 1 |
| `--force_dfs` | off | Force DFS algorithm for Coulomb Branch HS |
| `--output PATH` | `quiver_db.json` | Output file path |

### Output format

```json
[
  {
    "ranks": [[1, false], [1, false], [2, false]],
    "adjacency_matrix": [[0,1,0],[1,0,1],[0,1,0]],
    "dimCB": 3,
    "dimHB": 2,
    "HS_coulomb": [1, 0, 1, 0, 3, 0, 4, 0, 7, 0, 9, 0, 14, 0, 17, 0, 23, 0, 27, 0, 35],
    "PL_coulomb": [0, 0, 1, 0, 2, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    "HS_higgs":  [1, 0, 0, 0, 2, 0, 0, 0, 3, 0, 0, 0, 5, 0, 0, 0, 7, 0, 0, 0, 10],
    "PL_higgs":  [0, 0, 0, 0, 2, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]
  }
]
```

HS and PL lists have **$2 \cdot \text{order} + 1$** entries. Each entry `k` is the coefficient of **$t^{k/2}$**.

### Parallelization strategy

- **Simple quivers** (DP-eligible): processed in parallel across quivers using `multiprocessing.Pool`.
- **Complex quivers** (DFS-required): processed sequentially, allowing Numba to use all CPUs internally.

Complexity is estimated automatically by `estimate_hs_complexity` in `coulomb.py`.

---

## `generate_star_db.py`

Generates a database of Star-Shaped Quivers connected by Higgs branch deformations.

### Overview

1. **Seed Generation**: Generates all valid "Good" star-shaped quivers for a given central node rank $N$.
2. **BFS Expansion**: Explores the deformation graph via "Good" and "Higgs Branch Preservation" constraints.
3. **Tunneling**: Traverses through Bad/Non-Star intermediates to find connected Star components.
4. **Filtering**: Excludes scaled Affine Dynkin diagrams (GCD of ranks > 1).

### Usage

```bash
python scripts/generate_star_db.py
```

Configure constants at the top of the script:

| Constant | Description |
|----------|-------------|
| `MIN_CENTRAL_NODE_N` / `MAX_CENTRAL_NODE_N` | Range of central node ranks |
| `MAX_HB_DIM` | Maximum Higgs Branch dimension to keep (default: 30) |
| `OUTPUT_DIR` | Output directory (default: `databases/raw`) |
| `MAX_WORKERS` | Number of parallel processes |
| `BATCH_SIZE` | Quivers per batch for parallel workers |

### Output format

One JSON file per Higgs Branch dimension (e.g., `dataquiver_hb24.json`):

```json
{
  "nodes": [
    {"id": "unique_hash", "adj": [[0,1],[1,0]], "ranks": [2,3], "dimHB": 24}
  ],
  "edges": [
    {"source": "hash_a", "target": "hash_b", "deformation": "A1", "multiplier": 1},
    {"source": "hash_c", "target": "hash_d", "deformation": "D4->A1", "multiplier": 1}
  ]
}
```

Compound deformation labels (e.g., `A2->A1`) indicate a path through non-star intermediates.
