# Quiver FI Walkthrough

This guide provides a step-by-step walkthrough of using the `mqtools` library to generate and analyze $T[SU(N)]$ quiver gauge theories.

## 1. Installation

First, ensure you have Python 3.8+ installed.

### Using the setup script
Run the provided setup script to create a virtual environment, install dependencies, and install the `mqtools` module:
```bash
bash install.sh
source mqtools_venv/bin/activate
```

### Manual Installation
Alternatively, set up manually:
```bash
python3 -m venv mqtools_venv
source mqtools_venv/bin/activate
pip install -e .
```

## 2. Generating a T[SU(N)] Quiver

The core building block is the $T_{\rho}[SU(N)]$ theory, defined by a partition $\rho$ of $N$.

```python
from mqtools.tsu import TSU

# Partition of N=3
rho = [2, 1]
q = TSU(rho)
q.plot()
```

## 3. Merging into Star Quivers

You can gauge multiple $T[SU(N)]$ tails together via a central gauge node.

```python
from mqtools.merging import TSUMerger

# Merge three theories into a star-shaped quiver
rho_list = [[3], [2, 1], [1, 1, 1]]
q_star = TSUMerger.merge(rho_list)
q_star.plot()
```

## 4. Using Database Iterators

### General Star Quivers
Find all good quivers formed by merging `k` tails of rank `N`.

```python
from mqtools.database import StarQuiverDatabase

# Search for N=4 with 3 tails
db = StarQuiverDatabase(N=4, k=3)

for config in db:
    print("Found valid configuration:", config)
```

### Specialized Searches (E8, E7)
Use specialized databases for specific constraints.

```python
from mqtools.database import E8QuiverDatabase

# Search for E8-type quivers (tails of length 1, 2, >=5)
e8_db = E8QuiverDatabase(N=6)

for config in e8_db:
    print("Found E8 configuration:", config)
```

### Affine Dynkin Quivers (NEW)
Iterate over all mathematical affine Dynkin series (A, B, C, D, E, F, G).

```python
from mqtools.database import AffineDynkinQuivers

# Iterate over unique E-series quivers up to rank 8
db = AffineDynkinQuivers(rank_algebra=8, algebra='E')

for q in db:
    print(f"HB={q.dimHB()}, CB={q.dimCB()}")
    q.plot()
```

### Filtering by Moduli Space Dimensions
You can filter results based on the dimension of the Higgs Branch (HB) or Coulomb Branch (CB).

```python
# Find unique affine quivers with specific CB range
db = AffineDynkinQuivers(rank_algebra=10, min_cb=10, max_cb=20)
```

## 5. Analyzing Quivers

Once you have a `Quiver` object, you can compute various properties:

```python
# Check excess numbers (balance)
# Returns "Good" if all nodes have excess >= 0
status = q.classify_quiver()

# Compute Higgs Branch Dimension
dim_hb = q.dimHB()

# Compute Coulomb Branch Dimension
dim_cb = q.dimCB()

print(f"Status: {status}, dimHB={dim_hb}, dimCB={dim_cb}")
```

## 6. Subquiver Analysis

You can extract and analyze connected sub-theories within a larger quiver.

```python
from mqtools.subquiver import SubQuiverIterator

# Find all subquivers of size 2 or more
iterator = SubQuiverIterator(q_star)

for sub in iterator:
    # Extract as a standalone theory with custom ranks
    sub_theory = sub.get_quiver(ranks=5)
    sub_theory.plot()

## 7. Quiver Subtraction (NEW)

Subtract Finite Dynkin diagrams from a theory and rebalance with $U(1)$ nodes to preserve balance.

```python
from mqtools.deformer import QuiverSubtraction

# Find Finite E8 subgraphs in an Affine E8 parent
sub_tool = QuiverSubtraction(q_affine_e8)
found = list(sub_tool.find_subtractions(algebra='E8'))

if found:
    name, sub, template = found[0]
    # Subtract and rebalance
    q_new = sub_tool.apply_subtraction(sub, template)
The toolkit supports high-performance Higgs Branch computations using an optimized algorithm based on `PolySeries`.

```python
from mqtools.hilbert_series.branches.higgs import hilbert_series_higgs

# Compute HS (all terms up to t^10 in steps of 1/2)
hs = hilbert_series_higgs(q, order=10, as_list=True)
```

### Key Features:
- **SU(2) Enhancement**: Automatically detects $SU(2)$ gauge nodes and maps $N_f$ flavors to the correct $SO(2N_f)$ symmetry variables.
- **PolySeries Logic**: Uses the `PolySeries` engine to accelerate Plethystic Exponential (PE) and residue integration.
- **Unified List Format**: Both Higgs and Coulomb branch Hilbert Series return a list of length $2 \cdot \text{order} + 1$, where index $k$ corresponds to the coefficient of $t^{k/2}$.
- **Multiprocessing**: Supports `n_jobs` for parallelized integration.

## 9. Database Generation (NEW)

You can generate comprehensive databases of quivers with their Coulomb and Higgs branch Hilbert Series and Plethystic Logarithms.

```bash
# Generate a database including CB and HB HS/PL
python scripts/generate_quiver_db_2.py --max_nodes 3 --max_rank 2 --max_edges 1 --output my_quivers.json
```

## 10. Lie Algebra Identification and Weyl Mapping

Automatically identify the global symmetry of a theory from its Hilbert Series.

```python
from mqtools.hilbert_series.algebra.lieart import IdentifyAndMap

# Identify and find the mapping to the simple roots of SO(6) (D3)
result = IdentifyAndMap(poly, vars_source, vars_target)
print(f"Identified: {result['config']}")
print(f"Mapping: {result['mapping']}")
```
