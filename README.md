# mqtools

Python toolkit for studying **3d 𝒩=4 quiver gauge theories**: building quivers, computing Hilbert series (Coulomb and Higgs branches), generating deformation diagrams, and training ML models on quiver data.

## Installation

```bash
# Activate the dedicated environment (adds mqtools to PYTHONPATH automatically)
mqtools_env

# Or install manually into any venv:
pip install -e .
```

The `mqtools_env` shell function is set up by `install.sh` and activates the pre-built virtual environment from anywhere on the system.

## Quick start

```python
from mqtools import Quiver, QuiverNode
from mqtools.hilbert_series import hilbert_series_coulomb, hilbert_series_higgs
import sympy as sp

# D4-shaped quiver: central U(2) node, four U(1) legs
nodes = [QuiverNode(rank=1)]*4 + [QuiverNode(rank=2)]
edges = [(0,4,1),(1,4,1),(2,4,1),(3,4,1)]
q = Quiver(nodes, edges)

print(q.dimCB(), q.dimHB(), q.classify_quiver())

t = sp.Symbol("t")
hs = hilbert_series_coulomb(q, max_flux=3, t=t, gauge_fix=True)
series = sp.series(sp.cancel(hs), t, 0, 8)
print([int(series.coeff(t, k)) for k in range(8)])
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
│   │   └── higgs.py        # Optimized hilbert_series_higgs
│   ├── algebra/
│   │   ├── general.py   # U(N) prefactors, weights, Casimir degrees
│   │   ├── group_theory.py
│   │   └── lieart.py    # Root systems, Weyl characters
│   └── utils/
│       └── plethystics.py  # PE, PL, PEF, PLF
├── ml/                  # ML utilities / Siamese network helpers
└── queue.py             # DiskQueue for large parallel BFS
```

## Coulomb branch Hilbert series

```python
hs = hilbert_series_coulomb(
    quiver,
    max_flux=3,       # monopole charge cutoff |m_i| <= max_flux
    t=sp.Symbol("t"),
    fugacities=None,  # list/dict of topological symmetry fugacities
    gauge_fix=True,   # remove decoupled overall U(1); multiply by (1-t)
)
```

The function implements the **monopole formula**:

$$\text{HS}(t) = \sum_{m \in \mathcal{M}} t^{\Delta(m)} \prod_i P_i(t, m_i)$$

where
- $\Delta(m) = \sum_{\text{edges }(i,j)} A_{ij}\sum_{a,b}|m_{ia}-m_{jb}| - \sum_i\sum_{a<b}|m_{ia}-m_{ib}|$ (computed by `delta_contribution`)
- $P_i(t, m_i)$ is the Casimir prefactor for gauge node $i$ (computed by `prefactor`)
- the sum runs over Weyl-ordered flux vectors for each gauge node

### Convergence note

The HS is a formal power series in $t$. Each coefficient $[\text{HS}]_k$ converges to its exact value once `max_flux` is large enough to include all monopole operators with $\Delta = k$. Increase `max_flux` for higher-order coefficients.

## Tests

```
tests/
└── quiver_db.json   # 131 quivers with reference HS_coulomb, PL_coulomb, dimCB, dimHB
```

The DB contains all-gauge quivers (no flavor nodes). HS values were computed with Mathematica. The `gauge_fix=True` flag is required when calling `hilbert_series_coulomb` to match the DB convention (overall U(1) decoupled).

## Numba-Accelerated Coulomb Branch

For large quivers or high ranks, a Numba-accelerated solver is available in `tests/new_coulomb.py`. It uses a Dynamic Programming (DP) and Depth-First Search (DFS) hybrid approach to handle complex monopole sums efficiently.

### Refined Hilbert Series
The Numba solver supports **refined Hilbert Series** (tracking all node fugacities $z_i$):

```python
from tests.new_coulomb import hs_numba
hs = hs_numba(quiver, max_flux=5, order=5, refined=True)
```

- **Automated $U(1)$ Decoupling**: If the quiver is purely gauge nodes, the solver automatically solves the constraint $\prod z_i^{r_i} = 1$ and applies the decoupling series correction $(1-t^2)$.
- **Flavor Nodes**: If flavor nodes are present, the solver automatically skips gauge fixing and computes the full series.

## Database Generation

The toolkit provides a comprehensive database generation script in `scripts/generate_quiver_db.py`. It utilizes a highly optimized `multiprocessing` architecture, grouping tasks by simple (DP) and complex (DFS) computations. It generates a JSON database containing:
- Quiver configs/ranks and adjacency matrix
- DimCB and DimHB
- Coulomb Branch HS and PL
- Higgs Branch HS and PL (when explicitly enabled)

```bash
# Generate databases for node range 1-3 with Higgs branch enabled:
python scripts/generate_quiver_db.py --max_nodes 3 --max_rank 1 --max_edges 1 --max_order 10 --higgs

# Generate quivers for specific node counts natively incorporating flavor nodes:
python scripts/generate_quiver_db.py --nodes 2 4 --max_rank 2 --max_edges 1 --max_order 5 --with_flavors
```

## Higgs Branch Hilbert Series (Optimized)

For large quivers or refined results, use the optimized Higgs Branch solver:

```python
from mqtools.hilbert_series.branches.higgs import hilbert_series_higgs
hs = hilbert_series_higgs(quiver, order=10, as_list=True)
```

- **$SU(2)$ Flavor Enhancement**: Implements the physics rule that $N_f$ flavors of $SU(2)$ gauge nodes form an $SO(2N_f)$ flavor symmetry.
- **Fast PE and Integration**: Uses `FastLaurentPolynomial` and dictionary-based constant term extraction for significant speedups.
- **Parallelization**: Supports multi-core integration via the `n_jobs` parameter.

## Lie Algebra Identification and Mapping

The toolkit can automatically identify the global symmetry algebra of a computed Hilbert Series and find the explicit mapping to its weight system.

```python
from mqtools.hilbert_series.algebra.lieart import IdentifyAndMap

# poly: a refined Hilbert Series polynomial (order 1)
# vars_source: fugacities in the polynomial
# vars_target: target variables (e.g., y1, y2, ...)
result = IdentifyAndMap(poly, vars_source, vars_target)

if isinstance(result, dict):
    print(f"Symmetry: {result['config']}")
    print(f"Mapping: {result['mapping']}")
```

- **Isomorphism Detection**: Robust identification of $A_n, B_n, C_n, D_n, E_n, F_4, G_2$ symmetries.
- **Weyl Mapping**: Uses a high-performance heuristic to find the integer mapping $M$ between source fugacities and target simple roots.
- **Character Basis**: Allows expressing the Hilbert Series in terms of adjoint characters $\chi_{Adj}$ for simplified physical interpretation.

## Known limitations / changelog

### Bug fix – `hilbert_series_coulomb` (2025-03)

The previous implementation used a tree-contraction optimisation that had two bugs:

1. **Wrong ½ factor in gauge-gauge mixing**: the mixing term used `t^((1/2)·pair_sum)` instead of `t^(pair_sum)`, inconsistent with how `delta_contribution` counts bifundamental edge weights. This caused HS coefficients to be wrong for all quivers with gauge nodes of rank ≥ 2.

2. **Lost edges in cyclic quivers**: when eliminating a non-leaf node the algorithm silently dropped its other adjacency edges, effectively computing the wrong topology.

The fix replaces the contraction with a correct direct summation over all Weyl-chamber flux configurations using `delta_contribution` as the exact dimension oracle. All 16 previously broken rank-2 entries in `quiver_db.json` now start at `HS[0] = 1`.
