# Analysis

**Required Modules:** `mqtools.analysis`, `mqtools.core`

The `mqtools.analysis` module evaluates the structural and topological properties of a quiver $\mathcal{Q}$.

*Note: All functions and classes include native Python docstrings accessible via the `help()` function.*

### compute_connection

We isolate the disjoint components of a given quiver $\mathcal{Q}$. The topology of the quiver is described by its adjacency matrix $A_{ij}$. We assign a discrete label $c_i$ to each node $i$, representing its connected component. This is equivalent to determining the kernel of the graph Laplacian $L$, where
$$
L_{ij} = d_i \delta_{ij} - A_{ij} \, ,
$$
with $d_i = \sum_j A_{ij}$ being the node degree. Disconnected subquivers correspond to decoupled physical sectors. 

**Arguments:**
- `quiver` (`Quiver`): The quiver object.

```python
from mqtools.core import Quiver
from mqtools.analysis import compute_connection

# Define a disconnected quiver with two A_2 components
edges = [[0, 1], [2, 3]]
nodes = [1, 1, 1, 1]
q = Quiver(nodes, edges)

ncc = compute_connection(q)
print("Disconnected components:", ncc)
```
```text
Disconnected components: 2
```

### find_center_node

For star-shaped quivers, a central node $i_c$ is characterized by a degree $d_{i_c} \geq 3$. In a linear quiver, we identify the center by maximizing the gauge group rank $N_i$. If multiple branching points exist, the quiver is not a minimal star graph and we return no center. The mathematical condition for a unique branching node $i_c$ in a star quiver is
$$
d_{i_c} \geq 3 \quad \text{and} \quad d_i \leq 2 \quad \forall i \neq i_c \, .
$$

**Arguments:**
- `quiver` (`Quiver`): The quiver object.

```python
from mqtools.core import Quiver
from mqtools.analysis import find_center_node

# Define an E_6 shaped star quiver
edges = [[0, 1], [0, 2], [2, 3], [0, 4], [4, 5]]
nodes = [3, 1, 2, 1, 2, 1]
q = Quiver(nodes, edges)

center = find_center_node(q)
print("Center node index:", center)
```
```text
Center node index: 0
```

### is_star_shaped

A quiver is defined to be star-shaped if its graph is a tree (acyclic and connected), simply-laced (all edges have unit weight $A_{ij} = 1$), and contains at most one branching node $i_c$ satisfying $d_{i_c} \geq 3$. This constraint identifies quiver theories that emerge from $T[\text{SU}(N)]$ or $T_{\rho}^{\sigma}[\text{SU}(N)]$ constructions.

**Arguments:**
- `quiver` (`Quiver`): The quiver object.

```python
from mqtools.core import Quiver
from mqtools.analysis import is_star_shaped

edges = [[0, 1], [0, 2], [2, 3], [0, 4], [4, 5]]
nodes = [3, 1, 2, 1, 2, 1]
q = Quiver(nodes, edges)

print("Is star shaped:", is_star_shaped(q))
```
```text
Is star shaped: True
```

### get_legs_lengths

For a star-shaped quiver with central node $i_c$, removing $i_c$ decomposes the quiver into a set of disconnected linear subquivers, denoted as legs. The lengths $L_k$ of these legs are the number of nodes in each connected component of the reduced graph $\mathcal{Q} \setminus \{i_c\}$. These leg lengths distinguish between the various Dynkin types.

**Arguments:**
- `quiver` (`Quiver`): The star-shaped quiver object.

```python
from mqtools.core import Quiver
from mqtools.analysis import get_legs_lengths

edges = [[0, 1], [0, 2], [2, 3], [0, 4], [4, 5]]
nodes = [3, 1, 2, 1, 2, 1]
q = Quiver(nodes, edges)

print("Leg lengths:", get_legs_lengths(q))
```
```text
Leg lengths: [1, 2, 2]
```

### is_scaled_affine

We check if the quiver ranks $N_i$ are a uniform integer multiple of the Coxeter labels $a_i$ of an affine Dynkin diagram. We define the greatest common divisor
$$
k = \gcd(\{N_i\}) \, .
$$
The quiver is a non-trivially scaled affine diagram if $k > 1$ and the reduced ranks 
$$
\hat{N}_i = \frac{N_i}{k}
$$
match the Coxeter labels $a_i$ of an affine Dynkin quiver (such as $\hat{A}_n, \hat{D}_n$, or $\hat{E}_n$) with identical topology.

**Arguments:**
- `quiver` (`Quiver`): The quiver object to check.

```python
from mqtools.core import Quiver
from mqtools.analysis import is_scaled_affine

# Scaled affine A_3 with ranks k=2
edges = [[0, 1], [1, 2], [2, 3], [3, 0]]
nodes = [2, 2, 2, 2]
q = Quiver(nodes, edges)

print("Is scaled affine:", is_scaled_affine(q))
```
```text
Is scaled affine: True
```

### is_e_shaped

We match the leg lengths of a star quiver against the known structure of $E$-series Dynkin diagrams. Specifically, an $E_6$ shape requires leg lengths $\{1, 2, 2\}$, an $E_7$ shape requires $\{1, 2, 3\}$, and an $E_8$ shape requires $\{1, 2, 4\}$.

**Arguments:**
- `quiver` (`Quiver`): The star-shaped quiver.
- `algebra` (`str`): The E-series type to check against (`"E6"`, `"E7"`, or `"E8"`).

```python
from mqtools.core import Quiver
from mqtools.analysis import is_e_shaped

edges = [[0, 1], [0, 2], [2, 3], [0, 4], [4, 5]]
nodes = [3, 1, 2, 1, 2, 1]
q = Quiver(nodes, edges)

print("Is E6 shaped:", is_e_shaped(q, "E6"))
```
```text
Is E6 shaped: True
```

### Functional vs. Object-Oriented Interfaces

The algorithms in this module are implemented as decoupled, standalone functions. This isolates the mathematical machinery of the topological and symmetry analysis from the internal state of the `Quiver` object. Concurrently, these algorithms are bound as methods on the `Quiver` class in the `mqtools.quiver` module to provide a high-level physical interface. 

For instance, the method `Quiver.get_generating_partitions()` is a direct wrapper that evaluates `mqtools.analysis.get_generating_partitions(self)`. Similarly, the method `Quiver.get_subgroups()` evaluates both `get_symmetries(self)` and `find_all_subgroups()` sequentially. 

### get_generating_partitions

For a star-shaped quiver, the gauge group ranks decrease monotonically along each leg $k$ moving away from the central node $i_c$. Let the ranks along a leg be $r^{(k)}_1, r^{(k)}_2, \dots, r^{(k)}_{L_k}$, with $r^{(k)}_0 \equiv N_{i_c}$. The defining integer partition $\rho^{(k)}$ for the leg is constructed from the differences
$$
\rho^{(k)}_j = r^{(k)}_{j-1} - r^{(k)}_j \, , \quad j = 1, \dots, L_k \, ,
$$
followed by the terminal rank $\rho^{(k)}_{L_k+1} = r^{(k)}_{L_k}$. We truncate any $\rho^{(k)}_j \leq 0$. These partitions classify the nilpotent orbits associated with the superconformal field theory global symmetries. 

**Arguments:**
- `quiver` (`Quiver`): The star-shaped quiver.

```python
from mqtools.core import Quiver
from mqtools.analysis import get_generating_partitions

edges = [[0, 1], [0, 2], [2, 3], [0, 4], [4, 5]]
nodes = [3, 1, 2, 1, 2, 1]
q = Quiver(nodes, edges)

print("Generating partitions:", get_generating_partitions(q))
```
```text
Generating partitions: [[2, 1], [1, 1, 1], [1, 1, 1]]
```

### get_symmetries

An automorphism of a quiver $\mathcal{Q}$ is a permutation $\sigma \in S_n$ of the nodes that preserves the gauge ranks, the flavor nodes, and the adjacency matrix
$$
N_{\sigma(i)} = N_i \, , \quad A_{\sigma(i)\sigma(j)} = A_{ij} \, .
$$
We compute the generators of this discrete automorphism group $\text{Aut}(\mathcal{Q})$, representing them as disjoint cycles. These discrete symmetries directly correspond to outer automorphisms of the physical theory.

**Arguments:**
- `quiver` (`Quiver`): The quiver object.

```python
from mqtools.core import Quiver
from mqtools.analysis import get_symmetries

# D_4 star quiver with 3 identical legs
edges = [[0, 1], [0, 2], [0, 3]]
nodes = [1, 1, 1, 1]
qd4 = Quiver(nodes, edges)

print("Symmetries:", get_symmetries(qd4))
```
```text
Symmetries: [[], [(2, 3)], [(1, 2)], [(1, 3, 2)], [(1, 2, 3)], [(1, 3)]]
```

### generate_subgroup

Given a subset of permutation generators $\{g_a\} \subset S_n$, we construct the closed subgroup $\Gamma = \langle g_a \rangle$ by computing all possible compositions starting from the identity permutation until closure is achieved.

**Arguments:**
- `generators` (`List[List[Tuple[int, ...]]]`): A list of generators, where each is a list of disjoint cycle tuples.
- `nodes` (`List[int]`): The list of node identifiers being permuted.

```python
from mqtools.analysis import generate_subgroup

generators = [[(2, 3)]]
nodes = [0, 1, 2, 3]

print("Generated subgroup:", generate_subgroup(generators, nodes))
```
```text
Generated subgroup: [[], [(2, 3)]]
```

### find_all_subgroups

Given the full automorphism group $\text{Aut}(\mathcal{Q})$, we systematically identify every closed subgroup $\Gamma \subseteq \text{Aut}(\mathcal{Q})$. We first precompute all cyclic subgroups generated by individual elements, and then exhaustively compute their closures under composition. This classifies all valid discretely gauged theories $\widetilde{\mathcal{T}} = \mathcal{T}/\Gamma$.

**Arguments:**
- `group` (`List[List[Tuple[int, ...]]]`): The full group elements in cycle notation.
- `nodes` (`List[int]`): The list of node identifiers.

```python
from mqtools.core import Quiver
from mqtools.analysis import get_symmetries, find_all_subgroups

edges = [[0, 1], [0, 2], [0, 3]]
nodes = [1, 1, 1, 1]
qd4 = Quiver(nodes, edges)

syms = get_symmetries(qd4)
all_sg = find_all_subgroups(syms, [0, 1, 2, 3])
print("Number of subgroups:", len(all_sg))
```
```text
Number of subgroups: 6
```

### get_wl_hash

We assign a Weisfeiler--Lehman graph hash to a quiver $\mathcal{Q}$ to pre-filter candidate graphs before exact isomorphism testing. Each vertex $i$ carries a composite node attribute string encoding its rank $r_i$, flavor flag $f_i \in \{0, 1\}$, and optionally its rebalancing flag $b_i \in \{0, 1\}$, while each edge $(i, j)$ carries its multiplicity weight $w_{ij}$.

**Arguments:**
- `quiver` (`Quiver`): The quiver object to hash.
- `include_rebalancing` (`bool`, default: `True`): Whether to include `is_rebalancing` in the node label attribute.

```python
from mqtools.core import Quiver, QuiverNode
from mqtools.analysis import get_wl_hash

q1 = Quiver([QuiverNode(2), QuiverNode(1, is_flavor=True)], [(0, 1, 1)])
q2 = Quiver([QuiverNode(1, is_flavor=True), QuiverNode(2)], [(0, 1, 1)])

print("Hash match:", get_wl_hash(q1) == get_wl_hash(q2))
```
```text
Hash match: True
```

### are_isomorphic

Two quivers $\mathcal{Q}_1$ and $\mathcal{Q}_2$ are isomorphic if there exists a bijection $\pi: V(\mathcal{Q}_1) \to V(\mathcal{Q}_2)$ preserving node attributes and edge multiplicities:
$$
r_{\pi(i)}^{(2)} = r_i^{(1)} \, , \quad f_{\pi(i)}^{(2)} = f_i^{(1)} \, , \quad w_{\pi(i)\pi(j)}^{(2)} = w_{ij}^{(1)} \, .
$$
When `include_rebalancing=True`, $\pi$ must also preserve the rebalancing indicator $b_{\pi(i)}^{(2)} = b_i^{(1)}$.

**Arguments:**
- `quiver1` (`Quiver`): First quiver object.
- `quiver2` (`Quiver`): Second quiver object.
- `include_rebalancing` (`bool`, default: `True`): Whether node matching requires matching `is_rebalancing` flags.

```python
from mqtools.core import Quiver, QuiverNode
from mqtools.analysis import are_isomorphic

q1 = Quiver([QuiverNode(2), QuiverNode(1, is_flavor=True)], [(0, 1, 1)])
q2 = Quiver([QuiverNode(1, is_flavor=True), QuiverNode(2)], [(0, 1, 1)])

print("Isomorphic:", are_isomorphic(q1, q2))
```
```text
Isomorphic: True
```

