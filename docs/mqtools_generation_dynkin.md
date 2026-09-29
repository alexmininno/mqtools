# Module: `mqtools.generation.dynkin`

**Required Modules:** `mqtools.generation.dynkin`

*Note: All functions and classes include native Python docstrings accessible via the `help()` function.*

## Class `AffineDynkinQuivers`

Generates quiver objects representing affine Dynkin diagrams. In the context of 3d $\mathcal{N}=4$ gauge theories, nodes map to gauge groups and edges to bifundamental matter. The quiver topologies reflect the extended root systems of simple Lie algebras.

### `__init__`

Initializes the database of affine Dynkin quivers up to a specified algebra rank, with optional filters for Higgs and Coulomb branch dimensions, specific algebra families, and non-isomorphic topologies.

- **Arguments:**
  - `rank_algebra` (`int`): Maximum rank of the algebras to generate.
  - `min_hb` (`int`, optional): Minimum Higgs branch dimension. Defaults to `None`.
  - `max_hb` (`int`, optional): Maximum Higgs branch dimension. Defaults to `None`.
  - `min_cb` (`int`, optional): Minimum Coulomb branch dimension. Defaults to `None`.
  - `max_cb` (`int`, optional): Maximum Coulomb branch dimension. Defaults to `None`.
  - `algebra` (`Union[str, List[str]]`, optional): Specific algebra families to include. Defaults to `None`.
  - `unique` (`bool`): If `True`, filters out isomorphic quivers using Weisfeiler-Lehman hashes. Defaults to `True`.

```python
from mqtools.generation.dynkin import AffineDynkinQuivers

db = AffineDynkinQuivers(rank_algebra=2)
print("Count rank <= 2:", db.count())
```
**Output:**
```text
Count rank <= 2: 4
```

### `get_an`

Generates the affine Dynkin quiver $\widehat{A}_n$. For $n \geq 2$, the topology is a cyclic graph of $n+1$ nodes. For $n=1$, it consists of two nodes with a multiplicity-2 edge.

The node ranks $r_v$ and edges are:
$$
V = \{0, 1, \dots, n\}, \quad r_v = 1 \quad \forall v \in V
$$
$$
E = \{(i, (i+1)\text{ mod } (n+1), 1) \mid i \in V \}
$$

- **Arguments:**
  - `n` (`int`): The rank of the algebra.

```python
from mqtools.generation.dynkin import AffineDynkinQuivers

q = AffineDynkinQuivers.get_an(3)
print(q)
```
**Output:**
```text
<mqtools.quiver.Quiver object at 0x108e91fd0>
```

### `get_bn`

Generates the affine Dynkin quiver $\widehat{B}_n$ for $n \geq 3$. The topology is a central spine ending in a fork on one side and a multiplicity-2 edge on the other.

The node ranks $r_v$ are:
$$
r_v = \begin{cases} 1 & v \in \{0, 1, n\} \\ 2 & v \in \{2, \dots, n-1\} \end{cases}
$$
Edges: $(0,2,1)$, $(1,2,1)$, $(i, i+1, 1)$ for $2 \leq i < n-1$, and $(n-1, n, 2)$.

- **Arguments:**
  - `n` (`int`): The rank of the algebra.

```python
from mqtools.generation.dynkin import AffineDynkinQuivers

q = AffineDynkinQuivers.get_bn(3)
print(q)
```
**Output:**
```text
<mqtools.quiver.Quiver object at 0x108f48910>
```

### `get_cn`

Generates the affine Dynkin quiver $\widehat{C}_n$ for $n \geq 2$. The topology is a linear chain with multiplicity-2 edges at both ends.

The node ranks $r_v$ are:
$$
r_v = \begin{cases} 1 & v \in \{0, n\} \\ 2 & v \in \{1, \dots, n-1\} \end{cases}
$$
Edges: $(0,1,2)$, $(i, i+1, 1)$ for $1 \leq i < n-1$, and $(n-1, n, 2)$.

- **Arguments:**
  - `n` (`int`): The rank of the algebra.

```python
from mqtools.generation.dynkin import AffineDynkinQuivers

q = AffineDynkinQuivers.get_cn(2)
print(q)
```
**Output:**
```text
<mqtools.quiver.Quiver object at 0x108f48910>
```

### `get_dn`

Generates the affine Dynkin quiver $\widehat{D}_n$ for $n \geq 4$. The topology is a central spine with forks at both ends.

The node ranks $r_v$ are:
$$
r_v = \begin{cases} 1 & v \in \{0, 1, n-1, n\} \\ 2 & v \in \{2, \dots, n-2\} \end{cases}
$$
Edges include the spine $(i, i+1, 1)$ for $2 \leq i < n-2$, and the fork edges $(0,2,1)$, $(1,2,1)$, $(n-2, n-1, 1)$, $(n-2, n, 1)$.

- **Arguments:**
  - `n` (`int`): The rank of the algebra.

```python
from mqtools.generation.dynkin import AffineDynkinQuivers

q = AffineDynkinQuivers.get_dn(4)
print(q)
```
**Output:**
```text
<mqtools.quiver.Quiver object at 0x108e6ba80>
```

### `get_e6`

Generates the affine Dynkin quiver $\widehat{E}_6$. 

The node ranks $r_v$ are given by the array `[1, 2, 3, 2, 1, 2, 1]`.

- **Arguments:** None

```python
from mqtools.generation.dynkin import AffineDynkinQuivers

q = AffineDynkinQuivers.get_e6()
print(q)
```
**Output:**
```text
<mqtools.quiver.Quiver object at 0x108e6ba80>
```

### `get_e7`

Generates the affine Dynkin quiver $\widehat{E}_7$. 

The node ranks $r_v$ are given by the array `[1, 2, 3, 4, 3, 2, 1, 2]`.

- **Arguments:** None

```python
from mqtools.generation.dynkin import AffineDynkinQuivers

q = AffineDynkinQuivers.get_e7()
print(q)
```
**Output:**
```text
<mqtools.quiver.Quiver object at 0x108ef9eb0>
```

### `get_e8`

Generates the affine Dynkin quiver $\widehat{E}_8$. 

The node ranks $r_v$ are given by the array `[1, 2, 3, 4, 5, 6, 4, 2, 3]`.

- **Arguments:** None

```python
from mqtools.generation.dynkin import AffineDynkinQuivers

q = AffineDynkinQuivers.get_e8()
print(q)
```
**Output:**
```text
<mqtools.quiver.Quiver object at 0x108f70050>
```

### `get_f4`

Generates the affine Dynkin quiver $\widehat{F}_4$. 

The node ranks $r_v$ are given by the array `[1, 2, 3, 2, 1]` with a multiplicity-2 edge $(2, 3, 2)$.

- **Arguments:** None

```python
from mqtools.generation.dynkin import AffineDynkinQuivers

q = AffineDynkinQuivers.get_f4()
print(q)
```
**Output:**
```text
<mqtools.quiver.Quiver object at 0x108f70050>
```

### `get_g2`

Generates the affine Dynkin quiver $\widehat{G}_2$. 

The node ranks $r_v$ are given by the array `[1, 2, 1]` with a multiplicity-3 edge $(1, 2, 3)$.

- **Arguments:** None

```python
from mqtools.generation.dynkin import AffineDynkinQuivers

q = AffineDynkinQuivers.get_g2()
print(q)
```
**Output:**
```text
<mqtools.quiver.Quiver object at 0x108ef6550>
```

### `get_templates`

Generates tuples of `(name, quiver)` for the minimal affine quivers up to `rank_limit`.

- **Arguments:**
  - `rank_limit` (`int`): Maximum rank of the algebras to generate.
  - `algebra` (`Union[str, List[str]]`, optional): Specific algebra families to include. Defaults to `None`.

```python
from mqtools.generation.dynkin import AffineDynkinQuivers

templates = list(AffineDynkinQuivers.get_templates(3, algebra=["A", "C"]))
print(templates)
```
**Output:**
```text
[('A1^(1)', <mqtools.quiver.Quiver object at 0x108f34940>), ('A2^(1)', <mqtools.quiver.Quiver object at 0x108f34aa0>), ('A3^(1)', <mqtools.quiver.Quiver object at 0x108f67750>), ('C2^(1)', <mqtools.quiver.Quiver object at 0x108f67bb0>), ('C3^(1)', <mqtools.quiver.Quiver object at 0x108f307a0>)]
```

### `count`

Returns the total number of quivers generated by the database.

- **Arguments:** None

```python
from mqtools.generation.dynkin import AffineDynkinQuivers

db = AffineDynkinQuivers(rank_algebra=2)
print(db.count())
```
**Output:**
```text
4
```

### `to_list`

Returns a list of all quivers generated by the database.

- **Arguments:** None

```python
from mqtools.generation.dynkin import AffineDynkinQuivers

db = AffineDynkinQuivers(rank_algebra=2)
print(db.to_list())
```
**Output:**
```text
[<mqtools.quiver.Quiver object at 0x108f60050>, <mqtools.quiver.Quiver object at 0x108f2e340>, <mqtools.quiver.Quiver object at 0x108e82450>, <mqtools.quiver.Quiver object at 0x108e825d0>]
```

## Class `DynkinDiagram`

Generates quiver objects representing finite Dynkin diagrams. The finite topologies are derived by deleting the affine extension node (index 0) from the corresponding affine Dynkin quiver.

### `get_an`

Generates the finite Dynkin quiver $A_n$. The topology is a linear chain.
$$
V = \{0, 1, \dots, n-1\}, \quad r_v = 1 \quad \forall v \in V
$$
$$
E = \{(i, i+1, 1) \mid 0 \leq i < n-1\}
$$

- **Arguments:**
  - `n` (`int`): The rank of the algebra.

```python
from mqtools.generation.dynkin import DynkinDiagram

q = DynkinDiagram.get_an(3)
print(q)
```
**Output:**
```text
<mqtools.quiver.Quiver object at 0x108f88050>
```

### `get_bn`

Generates the finite Dynkin quiver $B_n$.

- **Arguments:**
  - `n` (`int`): The rank of the algebra.

```python
from mqtools.generation.dynkin import DynkinDiagram

q = DynkinDiagram.get_bn(3)
print(q)
```
**Output:**
```text
<mqtools.quiver.Quiver object at 0x108ea6b30>
```

### `get_cn`

Generates the finite Dynkin quiver $C_n$.

- **Arguments:**
  - `n` (`int`): The rank of the algebra.

```python
from mqtools.generation.dynkin import DynkinDiagram

q = DynkinDiagram.get_cn(2)
print(q)
```
**Output:**
```text
<mqtools.quiver.Quiver object at 0x108eb3cb0>
```

### `get_dn`

Generates the finite Dynkin quiver $D_n$.

- **Arguments:**
  - `n` (`int`): The rank of the algebra.

```python
from mqtools.generation.dynkin import DynkinDiagram

q = DynkinDiagram.get_dn(4)
print(q)
```
**Output:**
```text
<mqtools.quiver.Quiver object at 0x108f54710>
```

### `get_e6`

Generates the finite Dynkin quiver $E_6$.

- **Arguments:** None

```python
from mqtools.generation.dynkin import DynkinDiagram

q = DynkinDiagram.get_e6()
print(q)
```
**Output:**
```text
<mqtools.quiver.Quiver object at 0x108f54710>
```

### `get_e7`

Generates the finite Dynkin quiver $E_7$.

- **Arguments:** None

```python
from mqtools.generation.dynkin import DynkinDiagram

q = DynkinDiagram.get_e7()
print(q)
```
**Output:**
```text
<mqtools.quiver.Quiver object at 0x108f54710>
```

### `get_e8`

Generates the finite Dynkin quiver $E_8$.

- **Arguments:** None

```python
from mqtools.generation.dynkin import DynkinDiagram

q = DynkinDiagram.get_e8()
print(q)
```
**Output:**
```text
<mqtools.quiver.Quiver object at 0x108f54710>
```

### `get_f4`

Generates the finite Dynkin quiver $F_4$.

- **Arguments:** None

```python
from mqtools.generation.dynkin import DynkinDiagram

q = DynkinDiagram.get_f4()
print(q)
```
**Output:**
```text
<mqtools.quiver.Quiver object at 0x108f54710>
```

### `get_g2`

Generates the finite Dynkin quiver $G_2$.

- **Arguments:** None

```python
from mqtools.generation.dynkin import DynkinDiagram

q = DynkinDiagram.get_g2()
print(q)
```
**Output:**
```text
<mqtools.quiver.Quiver object at 0x108f54710>
```

### `get_templates`

Generates tuples of `(name, quiver)` for the minimal finite Dynkin quivers up to `rank_limit`.

- **Arguments:**
  - `rank_limit` (`int`): Maximum rank of the algebras to generate.
  - `algebra` (`Union[str, List[str]]`, optional): Specific algebra families to include. Defaults to `None`.

```python
from mqtools.generation.dynkin import DynkinDiagram

templates = list(DynkinDiagram.get_templates(3, algebra=["A", "C"]))
print(templates)
```
**Output:**
```text
[('A1', <mqtools.quiver.Quiver object at 0x108eb3cb0>), ('A2', <mqtools.quiver.Quiver object at 0x108f54710>), ('A3', <mqtools.quiver.Quiver object at 0x108f54650>), ('C2', <mqtools.quiver.Quiver object at 0x108f547d0>), ('C3', <mqtools.quiver.Quiver object at 0x108f54830>)]
```
