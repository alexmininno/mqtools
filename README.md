# mqtools

Python toolkit for studying **3d 𝒩=4 quiver gauge theories**: building quivers, computing Hilbert series (Coulomb and Higgs branches), generating deformation diagrams, and training ML models on quiver data.

## Installation

We recommend using [`uv`](https://github.com/astral-sh/uv) for fast, reproducible Python dependency management, though standard `pip` is also supported.

### Using as a library (End Users)

You can add `mqtools` as a dependency to your own Python projects directly from this Git repository. 

If you are using `uv`:
```bash
# Add mqtools to your project's dependencies
uv add git+https://github.com/alexmininno/mqtools.git
```

Or using standard `pip`:
```bash
pip install git+https://github.com/alexmininno/mqtools.git
```

Once installed, you can write and run your own Python scripts from anywhere on your machine by importing the `mqtools` module (see **Quick start** below).

### Developing from source (Contributors)

To set up the virtual environment and install the package to modify the source code or contribute:

```bash
git clone https://github.com/alexmininno/mqtools.git
cd mqtools

# Creates the .venv and installs all dependencies (including dev tools)
uv sync
```

You can then modify the codebase and test your changes by running the repository's internal scripts within the environment:

```bash
uv run python scripts/generate_tables.py databases_unrefined
```

Alternatively, you can activate the environment and work normally:
```bash
source .venv/bin/activate
```

## Quick start

```python
from mqtools import Quiver, QuiverNode
from mqtools.hilbert_series import hilbert_series_coulomb, hilbert_series_higgs

# D4-shaped quiver: central U(2) node, four U(1) legs
nodes = [QuiverNode(rank=1)]*4 + [QuiverNode(rank=2)]
edges = [(0,4,1),(1,4,1),(2,4,1),(3,4,1)]
q = Quiver(nodes, edges)

print(q.dimCB(), q.dimHB(), q.classify_quiver())

# Coulomb Branch HS (as list of integer coefficients for t^{k/2})
hs_cb = hilbert_series_coulomb(q, order=10, as_list=True)
# returns list of length 2*order + 1 = 21
print(hs_cb)

# Higgs Branch HS (as Sympy polynomial or list for t^{k/2})
hs_hb = hilbert_series_higgs(q, order=10, as_list=True)
print(hs_hb)
```

## Package layout

```
mqtools/
├── core.py              # QuiverNode, base Quiver (networkx-backed)
├── quiver.py            # Full Quiver (physics + analysis + plotting mix-ins)
├── physics.py           # dimCB, dimHB, excess, good/bad/ugly classification
├── analysis.py          # Star-shape, leg lengths, scaling, connectivity
├── plotting.py          # plot_quiver
├── deformation/         # QuiverDeformer, QuiverSubtraction, SubQuiver
├── generation/          # TSU, TSUMerger, StarQuiverDatabase, E8/E7Database
├── generation_worker.py # Parallel BFS expansion worker
├── diagrams/            # HasseDiagram, DeformerDiagram
├── hilbert_series/
│   ├── branches/
│   │   ├── coulomb.py      # hilbert_series_coulomb, delta_contribution
│   │   └── higgs.py        # hilbert_series_higgs (DP/variable-elimination)
│   ├── algebra/
│   │   ├── general.py      # U(N) prefactors, weights, Casimir degrees
│   │   ├── group_theory.py # haar_measure
│   │   └── lieart.py       # Root systems, Weyl characters, IdentifyAndMap
│   └── utils/
│       ├── poly_series.py  # PolySeries — fast dict-based power series engine
│       └── plethystics.py  # PE, PL, PEF, PLF, plethystic_logarithm_list
├── ml/                  # ML utilities / Siamese network helpers
└── queue.py             # DiskQueue for large parallel BFS
```

## Coulomb Branch Hilbert Series

```python
hs = hilbert_series_coulomb(
    quiver,
    order=10,          # physical truncation order
    gauge_fix=True,    # remove decoupled overall U(1)
    as_list=True,      # return list of integer coefficients for t^{k/2}
)
```

The `as_list=True` argument returns a list of length **$2 \cdot \text{order} + 1$**, where the entry at index $k$ is the coefficient of $t^{k/2}$.

Implements the **monopole formula**:

$$\text{HS}(t) = \sum_{m \in \mathcal{M}} t^{\Delta(m)} \prod_i P_i(t, m_i)$$

where $\Delta(m)$ is the monopole dimension computed by `delta_contribution` and $P_i$ are Casimir prefactors. Uses a hybrid **DP / DFS** strategy (via Numba) that auto-selects the best algorithm based on quiver width and flux complexity.

### Refined Hilbert Series
```python
hs = hilbert_series_coulomb(quiver, order=5, refined=True)
```
Returns a Sympy polynomial in $t$ and node fugacities $z_i$.

## Wreathed Hilbert Series

You can compute the wreathed (discrete gauged) Coulomb Branch Hilbert Series over the quiver's structural symmetries.

```python
from mqtools import Quiver, QuiverNode
from mqtools.hilbert_series import hilbert_series_wreathed_coulomb

# Define E4 quiver (A_4 affine, cycle of 5 nodes)
nodes = [QuiverNode(rank=1)] * 5
edges = [(0, 1, 1), (1, 2, 1), (2, 3, 1), (3, 4, 1), (4, 0, 1)]
q = Quiver(nodes, edges)

# 1. Full symmetry group (E4 wr D_10)
# By default, hilbert_series_wreathed_coulomb automatically finds and gauges the full automorphism group
hs_d10 = hilbert_series_wreathed_coulomb(q, order=12, gauge_fix=True, as_list=True)
print("E4 wr D10 HS:", hs_d10)

# 2. Subgroup (E4 wr Z_2)
# You can find all possible subgroups of the quiver's symmetry group using `get_subgroups()`.
# The method `Quiver.get_symmetries()` internally returns the *entire* symmetry group, 
# and `get_subgroups()` efficiently computes the complete subgroup lattice from it.
all_subgroups = q.get_subgroups()

# The subgroups are returned as lists of disjoint cycle permutations, sorted by their order.
# For D_10 (order 10), there are 5 conjugate Z_2 subgroups (the 5 reflections).
# Since they are conjugate, wreathing over any of them yields the same physical HS. 
# We can just pick the first one we find of order 2:
z2_group = next(sg for sg in all_subgroups if len(sg) == 2)

hs_z2 = hilbert_series_wreathed_coulomb(q, group=z2_group, order=12, gauge_fix=True, as_list=True)
print("E4 wr Z2 HS:", hs_z2)

# 3. Comprehensive Example: E5 Affine Quiver (D_8 Symmetry Lattice)
# The E5 theory (affine D5 quiver) has a D_8 symmetry group with non-isomorphic subgroups.
# Let's define the quiver and isolate its Z_4 and Z_2 x Z_2 subgroups.

# Nodes: A2 (rank 2), A3 (rank 2), Al1 (rank 1), Al2 (rank 1), Ar1 (rank 1), Ar2 (rank 1)
nodes_e5 = [
    QuiverNode(rank=2), QuiverNode(rank=2), 
    QuiverNode(rank=1), QuiverNode(rank=1), 
    QuiverNode(rank=1), QuiverNode(rank=1)
]
edges_e5 = [(0, 1, 1), (2, 0, 1), (3, 0, 1), (4, 1, 1), (5, 1, 1)]
q_e5 = Quiver(nodes_e5, edges_e5)

e5_subgroups = q_e5.get_subgroups()
# >>> [
# >>>   [()], # Order 1 (Trivial)
# >>>   [(), [(2, 3), (4,5)]], # Order 2 (Z_2)
# >>>   [(), [(4, 5)]], # Order 2 (Z_2)
# >>>   [(), [(2, 3)]], # Order 2 (Z_2)
# >>>   [(), [(0, 1), (2, 4), (3, 5)]], # Order 2 (Z_2)
# >>>   [(), [(0, 1), (2, 5), (3, 4)]], # Order 2 (Z_2)
# >>>   [(), [(2, 3)], [(4, 5)], [(2, 3), (4, 5)]],  # Order 4 (Z_2 x Z_2)
# >>>   [(), [(2, 3), (4, 5)], [(0, 1), (2, 4), (3, 5)], [(0, 1), (2, 5), (3, 4)]],  # Order 4 (Z_2 x Z_2)
# >>>   [(), [(2, 3), (4, 5)], [(0, 1), (2, 4, 3, 5)], [(0, 1), (2, 5, 3, 4)]], # Order 4 (Z_4)
# >>>   [(), [(2, 3)], [(4, 5)], [(2, 3), (4, 5)], [(0, 1), (2, 4), (3, 5)], [(0, 1), (2, 5), (3, 4)], [(0, 1), (2, 4, 3, 5)], [(0, 1), (2, 5, 3, 4)]] # Order 8 (D_8)
# >>> ]

def max_cycle_len(perm):
    return max([len(cycle) for cycle in perm] + [1])

# Z_4 subgroup: Contains an element of order 4 (a 4-cycle)
z4_group = next(sg for sg in e5_subgroups if len(sg) == 4 and any(max_cycle_len(p) == 4 for p in sg))
# >>> [(), [(2, 3), (4, 5)], [(0, 1), (2, 4, 3, 5)], [(0, 1), (2, 5, 3, 4)]]

# Z_2^(1) x Z_2^(2) subgroup: Order 4, all non-trivial elements have order 2.
# This subgroup flips the left and right legs independently (no left-right A2/A3 exchange, meaning no (0, 1) cycle)
z2xz2_1 = next(
    sg for sg in e5_subgroups 
    if len(sg) == 4 and all(max_cycle_len(p) <= 2 for p in sg) and not any((0, 1) in p for p in sg)
)
# >>> [(), [(2, 3)], [(4, 5)], [(2, 3), (4, 5)]]

# Z_2^DT x Z_2^(3) subgroup: Order 4, all elements have order 2, but includes left-right exchange (0, 1 cycle)
z2xz2_2 = next(
    sg for sg in e5_subgroups 
    if len(sg) == 4 and all(max_cycle_len(p) <= 2 for p in sg) and any((0, 1) in p for p in sg)
)
# >>> [(), [(2, 3), (4, 5)], [(0, 1), (2, 4), (3, 5)], [(0, 1), (2, 5), (3, 4)]]

# You can then compute their distinct wreathed Hilbert series
hs_z4 = hilbert_series_wreathed_coulomb(q_e5, group=z4_group, order=12, gauge_fix=True, as_list=True)
```


## Higgs Branch Hilbert Series

```python
hs = hilbert_series_higgs(
    quiver,
    order=10,          # physical truncation order
    mem_limit=8,       # memory cap in GB for intermediate PolySeries
    refined=False,     # if True, keep gauge fugacities in coefficients
    as_list=True,      # return list of integer coefficients for t^{k/2}
)
```

Consistency with the Coulomb branch is maintained: `as_list=True` returns a list of length **$2 \cdot \text{order} + 1$**, indexed by $t^{k/2}$.

Uses a **Variable Elimination (Dynamic Programming)** strategy:
1. For each gauge node, builds the local character as a `PolySeries` in gauge fugacities.
2. Expands the local Plethystic Exponential truncated to `order`.
3. Integrates out one gauge variable at a time (extracts constant term in that variable).
4. Applies gauge fixing: removes the overall $U(1)$ by the $(1-t^2)$ correction.

The `as_list=False` default returns a Sympy integer polynomial `1 + 4*t + 22*t**2 + ...`.

### PolySeries utility

`PolySeries` (`utils/poly_series.py`) is the engine behind `hilbert_series_higgs`. It provides:
- Truncated multivariate polynomial multiplication (dict-based, memory-safe)
- Local Plethystic Exponential via Newton–Girard recurrence
- Variable integration (constant-term extraction)
- A configurable `max_terms` guard to prevent memory explosions

## Plethystic functions

```python
from mqtools.hilbert_series.utils.plethystics import PE, PL, PEF, PLF
from mqtools.hilbert_series.utils.plethystics import plethystic_logarithm_list

# Sympy-based PE/PL for symbolic expressions
pe = PE(f, [t], order=10)
pl = PL(g, [t], order=10)

# Fast integer PL from a coefficient list [a_0, a_1, ...] for t^{k/2}
pl_coeffs = plethystic_logarithm_list(hs_list)
```

**Truncation Consistency**: The internal summation limits for `PE`, `PL`, `PEF`, and `PLF` are unified to `2 * order`. This ensures that all contributions to the physical order (including half-integer powers) are correctly captured in the result.

## Database Generation

```bash
# All-gauge quivers, up to 5 nodes (CB + HB HS):
python scripts/generate_quiver_db.py \
    --max_nodes 5 --max_rank 1 --max_edges 1 --max_order 10 --higgs

# Specific node counts with flavor nodes (CB HS only):
python scripts/generate_quiver_db.py \
    --nodes 2 4 --max_rank 2 --max_edges 1 --max_order 5 --with_flavors
```

Output is a JSON list. Each entry contains:
- `ranks`, `adjacency_matrix` — quiver structure
- `dimCB`, `dimHB` — branch dimensions
- `HS_coulomb`, `PL_coulomb` — Coulomb Branch coefficients
- `HS_higgs`, `PL_higgs` — Higgs Branch coefficients (when `--higgs` is passed)

## Lie Algebra Identification

```python
from mqtools.hilbert_series.algebra.lieart import IdentifyAndMap

result = IdentifyAndMap(poly, vars_source, vars_target)
if isinstance(result, dict):
    print(f"Symmetry: {result['config']}")
    print(f"Mapping:  {result['mapping']}")
```

Detects $A_n, B_n, C_n, D_n, E_n, F_4, G_2$ symmetries and maps source fugacities to simple roots.

## Known limitations / changelog

### Bug fix – `hilbert_series_coulomb` (2025-03)

Two bugs in the previous tree-contraction optimisation were fixed:

1. **Wrong ½ factor** in gauge–gauge mixing: used `t^((1/2)·pair_sum)` instead of `t^(pair_sum)`, giving wrong coefficients for rank ≥ 2 nodes.
2. **Lost edges** in cyclic quivers: non-leaf node elimination silently dropped adjacency edges.

The fix replaces contraction with correct direct summation over Weyl-chamber flux configurations.

### Architecture update – `hilbert_series_higgs` (2026-03)

Replaced the global Plethystic Exponential approach with a **Variable Elimination** strategy driven by `PolySeries`. The old `higgs_numba.py` is now the canonical `higgs.py`. `plethystics.py` is retained for general-purpose symbolic PE/PL operations; the internal `PE_fast` helper (which depended on the now-removed `laurent.py`) has been removed.
