# Database Generation Guide

The `generate_star_db.py` script is a high-performance tool for generating databases of Star-Shaped Quivers connected by deformations.

## Overview

The script performs the following steps:
1.  **Seed Generation**: For a given central node rank $N$, it generates all valid "Good" star-shaped quivers formed by merging $T[SU(N)]$ tails (specifically for E8-type constraints).
2.  **BFS Expansion**: Starting from these seeds, it explores the deformation graph by satisfying the "Good" and "Higgs Branch Preservation" constraints.
3.  **Tunneling**: It can traverse through "Bad" or "Non-Star" intermediate quivers to find connected Star-Shaped components that would otherwise be isolated.
4.  **Filtering**: Quivers that are scaled multiples of Affine Dynkin diagrams (rank GCD > 1) are excluded to ensure only fundamental geometries are kept.
5.  **Ancestry Tracking**: When tunneling, it tracks the lineage so that the eventual Star descendant is correctly linked back to its Star ancestor in the database.

## Usage

Run the script from the root directory:

```bash
python generate_star_db.py
```

### Configuration

Open `generate_star_db.py` to adjust the following constants at the top of the file:

- **`MIN_CENTRAL_NODE_N`**, **`MAX_CENTRAL_NODE_N`**: Range of central node ranks to process (e.g., 6 to 30).
- **`MAX_HB_DIM`**: Maximum Higgs Branch dimension to keep in the database (default: 30).
- **`OUTPUT_DIR`**: Directory where JSON files will be saved (default: `databases/raw`).
- **`MAX_WORKERS`**: Number of parallel processes (default: all available CPUs).
- **`BATCH_SIZE`**: Number of quivers per batch for parallel workers (default: 50).

## Parallelization Strategy

The script uses a **Layer-wise Parallel BFS** approach:
1.  **Central Queue**: The main process maintains a queue of quivers to visit.
2.  **Batching**: At each BFS layer, quivers are grouped into batches.
3.  **Distribution**: Batches are sent to worker processes using `ProcessPoolExecutor`.
4.  **Expansion (`expand_batch`)**: Workers compute deformations, filter results, and handle tunneling logic in parallel.
5.  **Aggregation**: Results are sent back to the main process, which updates the graph and the queue.
6.  **checkpoint**: The database is saved to disk after every BFS layer.

## Database Format

The output is a JSON file for each Higgs Branch dimension (e.g., `dataquiver_hb24.json`).

```json
{
  "nodes": [
    {
      "id": "unique_hash",
      "adj": [[0, 1], [0, 0]],
      "ranks": [2, 3],
      "dimHB": 24
    }
  ],
  "edges": [
    {
      "source": "hash_a",
      "target": "hash_b",
      "deformation": "A1",
      "multiplier": 1
    },
    {
      "source": "hash_c",
      "target": "hash_d", 
      "deformation": "D4->A1",  // Compound path from tunneling
      "multiplier": 1
    }
  ]
}
```

### Compound Deformations
If a deformation path goes through non-star intermediates (tunneling), the edge label will represent the full path, e.g., `A2->A1`. This indicates that `Source` deformed to `Target` via a sequence of steps, but the intermediate quivers were not saved because they were not "Star-Shaped".
