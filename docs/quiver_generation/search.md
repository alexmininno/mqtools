# `mqtools.generation.search`

## Required Modules
**Required Modules:** `mqtools.generation.search`

- `mqtools.generation.merging`
- `mqtools.generation.t_rho_sigma`
- `mqtools.quiver`

*Note: All functions and classes include native Python docstrings accessible via the `help()` function.*

### get_partitions
We generate integer partitions of $n$ subject to algebraic constraints associated with classical Lie groups. The elements are ordered in descending standard form and filtered based on `algebra`. The allowed partitions are:
- `algebra="A"`: All integer partitions of $n$ for $\text{SU}(N)$.
- `algebra="B"`: Partitions of $n = 2N+1$ where even parts occur with even multiplicity for $\text{SO}(2N+1)$.
- `algebra="C"`: Partitions of $n = 2N$ where odd parts occur with even multiplicity for $\text{USp}(2N)$.
- `algebra="D"`: Partitions of $n = 2N$ where even parts occur with even multiplicity for $\text{SO}(2N)$.

**Arguments:**
- `n` (`int`): The integer to partition.
- `algebra` (`str`, default `"A"`): A string indicating the classical algebra type.

```python
from mqtools.generation.search import get_partitions

print(get_partitions(6, "C"))
```
Output:
```text
[[1, 1, 1, 1, 1, 1], [2, 1, 1, 1, 1], [2, 2, 1, 1], [4, 1, 1], [2, 2, 2], [4, 2], [3, 3], [6]]
```

### StarQuiverDatabase
We construct databases of star-shaped quivers by generating valid combinations of $k$ tails of the form $T_\rho(G)$ attached to a central gauge node of rank $N$ and algebra `central_node_type`. The generator yields configurations satisfying strict lower and upper bounds on the Higgs and Coulomb branch dimensions. We iterate over all multisets of size $k$ drawn from the allowed partitions of $N$, evaluate the physical contributions of each tail, and discard configurations resulting in a negative anomaly excess $e < 0$ or corresponding to scaled affine quivers.

The excess $e$ is evaluated from the sum of weights $w_{0, v}$ on the edges connecting the central node $0$ to the tails $v$:
\begin{equation}
e = \left( \sum_{v \sim 0} w_{0, v} \text{rank}_v \right) + \Delta e_0
\end{equation}
where $\Delta e_0 = -2N$ for $\text{U}(N)$, $-N+1$ for $\text{SO}_{\text{even}}$, $-N-1$ for $\text{USp}$, and $-N+1$ for $\text{SO}_{\text{odd}}$.

The total Higgs branch dimension is computed explicitly depending on the presence of orthosymplectic gauge nodes. For purely unitary quivers:
\begin{equation}
\dim \mathcal{H} = \left( \sum_{u \neq v} w_{uv} \text{rank}_u \text{rank}_v \right) - \left( \sum_{i \neq 0} \text{rank}_i^2 \right) + \Delta \mathcal{H}_0
\end{equation}
where $\Delta \mathcal{H}_0 = -N^2 + 1$. For orthosymplectic quivers, the dimension is given by:
\begin{equation}
\dim \mathcal{H} = \frac{1}{2} \sum_{u \neq v} w_{uv} (2\text{rank}_u + \epsilon_u)(2\text{rank}_v + \epsilon_v) + \sum_{i \neq 0} (A_{ii} - 1)\text{rank}_i(2\text{rank}_i + s_i + 2\epsilon_i) + \Delta \mathcal{H}_0
\end{equation}
where $w_{uv}$ is the adjacency matrix entry, $\epsilon_i$ represents the flavor symmetry parameters, $s_i = 1$ for $\text{USp}$ nodes and $-1$ for $\text{SO}$ nodes, and $A_{ii}$ is the number of self-loops. The central node contribution is $\Delta \mathcal{H}_0 = - N_c(2N_c + s_0 + 2e_0)$ with $N_c = \lfloor N/2 \rfloor$.

The Coulomb branch dimension takes the form:
\begin{equation}
\dim \mathcal{C} = \sum_{i \neq 0} \text{rank}_i + \Delta \mathcal{C}_0
\end{equation}
where $\Delta \mathcal{C}_0 = N - 1$ for $\text{U}(N)$ and $\lfloor N/2 \rfloor$ for orthosymplectic groups.

**Arguments:**
- `N` (`int`): Rank of the central node.
- `k` (`int`): Number of $T_\rho(G)$ tails to attach.
- `min_hb` (`int`, default `None`): Minimum Higgs branch dimension (inclusive).
- `max_hb` (`int`, default `None`): Maximum Higgs branch dimension (inclusive).
- `min_cb` (`int`, default `None`): Minimum Coulomb branch dimension (inclusive).
- `max_cb` (`int`, default `None`): Maximum Coulomb branch dimension (inclusive).
- `central_node_type` (`str`, default `"U"`): Algebra of the central gauge node.

```python
from mqtools.generation.search import StarQuiverDatabase

sq_db = StarQuiverDatabase(
    N=4, k=3, min_hb=0, max_hb=100, min_cb=0, max_cb=100, central_node_type="U"
)
sq_list = sq_db.to_list()
print("StarQuiver count:", sq_db.count())
print("First configuration:", sq_list[0])
```
Output:
```text
StarQuiver count: 3
First configuration: [[1, 1, 1, 1], [1, 1, 1, 1], [1, 1, 1, 1]]
```

### E8QuiverDatabase
We specialize the enumeration of star-shaped quivers for $E_8$-type theories. This restricts the partitions assigned to the three tails to reflect the $E_8$ Dynkin diagram structure. Namely, $k = 3$ tails are attached with specific lengths:
- Tail 1: Partition length exactly 1.
- Tail 2: Partition length exactly 2.
- Tail 3: Partition length $\geq 5$.

The evaluations of the excess, $\dim \mathcal{H}$, and $\dim \mathcal{C}$ follow the formalism established in `StarQuiverDatabase`.

**Arguments:**
- `N` (`int`): Rank of the central node.
- `min_hb` (`int`, default `None`): Minimum Higgs branch dimension (inclusive).
- `max_hb` (`int`, default `None`): Maximum Higgs branch dimension (inclusive).
- `min_cb` (`int`, default `None`): Minimum Coulomb branch dimension (inclusive).
- `max_cb` (`int`, default `None`): Maximum Coulomb branch dimension (inclusive).
- `central_node_type` (`str`, default `"U"`): Algebra of the central gauge node.

```python
from mqtools.generation.search import E8QuiverDatabase

e8_db = E8QuiverDatabase(
    N=6, min_hb=0, max_hb=150, min_cb=0, max_cb=150, central_node_type="U"
)
e8_list = e8_db.to_list()
print("E8Quiver count:", e8_db.count())
print("First E8 configuration:", e8_list[0])
```
Output:
```text
E8Quiver count: 1
First E8 configuration: [[3, 3], [2, 2, 2], [1, 1, 1, 1, 1, 1]]
```

### E7QuiverDatabase
We specialize the enumeration for $E_7$-type star-shaped quivers. We restrict the multiset of $k=3$ partitions to satisfy the $E_7$ leg length requirements:
- Tail 1: Partition length exactly 1.
- Tail 2: Partition length $\geq 3$.
- Tail 3: Partition length $\geq 3$.

The computations of the quiver excess and branch dimensions proceed as defined in `StarQuiverDatabase`.

**Arguments:**
- `N` (`int`): Rank of the central node.
- `min_hb` (`int`, default `None`): Minimum Higgs branch dimension (inclusive).
- `max_hb` (`int`, default `None`): Maximum Higgs branch dimension (inclusive).
- `min_cb` (`int`, default `None`): Minimum Coulomb branch dimension (inclusive).
- `max_cb` (`int`, default `None`): Maximum Coulomb branch dimension (inclusive).
- `central_node_type` (`str`, default `"U"`): Algebra of the central gauge node.

```python
from mqtools.generation.search import E7QuiverDatabase

e7_db = E7QuiverDatabase(
    N=8, min_hb=0, max_hb=200, min_cb=0, max_cb=200, central_node_type="U"
)
e7_list = e7_db.to_list()
print("E7Quiver count:", e7_db.count())
print("First E7 configuration:", e7_list[0])
```
Output:
```text
E7Quiver count: 24
First E7 configuration: [[6, 2], [1, 1, 1, 1, 1, 1, 1, 1], [1, 1, 1, 1, 1, 1, 1, 1]]
```
