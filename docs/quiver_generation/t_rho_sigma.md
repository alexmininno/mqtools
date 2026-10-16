# Generation of $T_{\rho}^{\sigma}(G)$ Quivers

This module provides the core functionalities for constructing the $T_{\rho}^{\sigma}(G)$ family of linear quiver gauge theories, particularly for $G \in \{\text{SU}(N), \text{SO}(2N), \text{USp}(2N), \text{SO}(2N+1), \text{USp}'(2N)\}$. These theories are engineered via D3-branes stretching between NS5 and D5 branes, incorporating orientifold planes for the orthosymplectic groups. 

**Required Modules:** `mqtools.generation.t_rho_sigma`
- `mqtools.quiver`

*Note: All functions and classes include native Python docstrings accessible via the `help()` function.*

### `dual_partition`
Computes the dual (or conjugate) partition, equivalent to transposing the associated Young tableau.

The dual partition $\sigma^t$ of a partition $\sigma = (\sigma_1, \sigma_2, \dots, \sigma_k)$ is defined physically as the number of boxes in the $i$-th row of the transposed tableau:
$$ (\sigma^t)_i = \sum_{j=1}^k \Theta(\sigma_j - i) $$
where $\Theta(x) = 1$ for $x \geq 0$ and $0$ otherwise.

**Arguments:**
- `partition` (`List[int]`): The integer partition to dualize.

**Example Usage:**
```python
from mqtools.generation.t_rho_sigma import dual_partition

# Dual partition of [3, 1, 1]
print(dual_partition([3, 1, 1]))
```
Output:
```text
[3, 1, 1]
```

### Rank Shift Functions: `r_o_even`, `r_o_odd`, `r_usp`
These utility functions evaluate the orientifold projection rules to shift gauge ranks. The orthosymplectic projections necessitate shifts in the effective numbers of branes to satisfy anomaly cancellation and orientifold charge conservation.

The rank shifts are defined via:
$$ r_{\text{O,even}}(a) = \begin{cases} a+1 & a \text{ odd} \\ a & a \text{ even} \end{cases} $$
$$ r_{\text{O,odd}}(a) = \begin{cases} a+1 & a \text{ even} \\ a & a \text{ odd} \end{cases} $$
$$ r_{\text{USp}}(a) = \begin{cases} a-1 & a \text{ odd} \\ a & a \text{ even} \end{cases} $$

**Arguments:**
- `a` (`int`): The unshifted rank/brane number.

**Example Usage:**
```python
from mqtools.generation.t_rho_sigma import r_o_even, r_o_odd, r_usp

print(r_o_even(2), r_o_odd(2), r_usp(2))
print(r_o_even(3), r_o_odd(3), r_usp(3))
```
Output:
```text
2 3 2
4 3 2
```

### `t_su_ranks`
Computes the sequence of gauge and flavor ranks along the linear quiver for the $T_{\rho}^{\sigma}(\text{SU}(N))$ theories. 

The $j$-th gauge and flavor nodes are determined from the partitions $\rho$ and $\sigma$ of $N$. Extending $\rho$, $\sigma$, and $\sigma^t$ with trailing zeros to a common length $L$, the physical gauge ranks $N_j$ and flavor ranks $F_j$ for $1 \leq j < \ell(\rho)$ are extracted as:
$$ F_j = \sigma^t_j - \sigma^t_{j+1} $$
$$ N_j = \ell(\sigma) - \rho_1 + \sum_{i=1}^{j} (\sigma^t_i - \rho_i) $$

**Arguments:**
- `rho` (`List[int]`): The partition of $N$ specifying the right boundary condition (NS5 branes).
- `sigma` (`Optional[List[int]]`): The partition of $N$ specifying the left boundary condition (D5 branes). Defaults to `None`, interpreted as $[1, \dots, 1]$.

**Example Usage:**
```python
from mqtools.generation.t_rho_sigma import t_su_ranks

# For SU(4) with rho=[2, 1, 1] and sig=[2, 1, 1]
print(t_su_ranks([2, 1, 1], [2, 1, 1]))
```
Output:
```text
[(1, 1), (1, 2)]
```

### `t_su`
Generates the fully initialized `Quiver` object representing the $T_{\rho}^{\sigma}(\text{SU}(N))$ theory, establishing the appropriate $\text{U}(N_j)$ gauge nodes and connecting flavor nodes.

**Arguments:**
- `rho` (`List[int]`): Partition of $N$.
- `sigma` (`Optional[List[int]]`): Dual partition of $N$. Defaults to `None`, interpreted as $[1]*N$.

**Example Usage:**
```python
from mqtools.generation.t_rho_sigma import t_su

quiver = t_su([2, 1, 1], [2, 1, 1])
print([f"{n.algebra}({n.rank})" for n in quiver.nodes])
```
Output:
```text
['U(1)', 'U(1)', 'U(1)', 'U(2)']
```

### `t_so_even_ranks`
Computes the sequence of gauge and flavor ranks for the $T_{\rho}^{\sigma}(\text{SO}(2N))$ theory. 

The quiver is alternating orthogonal and symplectic. The flavor ranks $F_j$ for the SO and USp nodes are evaluated by partitioning the differences of the dual partition $\sigma^t$. The gauge ranks are computed by shifting the partial sums of $\rho$ using the orientifold projection functions $r_{\text{O,even}}$ and $r_{\text{USp}}$, minus the partial sums of $\sigma^t$.

**Arguments:**
- `rho` (`List[int]`): Partition of $2N$. Even parts must have even multiplicity.
- `sigma` (`Optional[List[int]]`): Dual partition of $2N$. Defaults to `None`, interpreted as $[1]*2N$.

**Example Usage:**
```python
from mqtools.generation.t_rho_sigma import t_so_even_ranks

print(t_so_even_ranks([3, 3], [3, 3]))
```
Output:
```text
[]
```

### `t_so_even`
Constructs the `Quiver` object for the $T_{\rho}^{\sigma}(\text{SO}(2N))$ theory by parsing the ranks from `t_so_even_ranks` and instantiating the alternating $\text{SO}$ and $\text{USp}$ gauge nodes.

**Arguments:**
- `rho` (`List[int]`): Partition of $2N$.
- `sigma` (`Optional[List[int]]`): Dual partition of $2N$. Defaults to `None`.

**Example Usage:**
```python
from mqtools.generation.t_rho_sigma import t_so_even

quiver = t_so_even([3, 3], [3, 3])
print([f"{n.algebra}({n.rank})" for n in quiver.nodes])
```
Output:
```text
[]
```

### `t_usp_ranks`
Computes the alternating gauge and flavor ranks for the $T_{\rho}^{\sigma}(\text{USp}(2N))$ theory.

Here, the roles of the orthogonal and symplectic projections are exchanged relative to the $\text{SO}(2N)$ case. The shifts applied to the partial sums are $r_{\text{O,even}}$ and $r_{\text{USp}}$ applied in the reverse alternating sequence.

**Arguments:**
- `rho` (`List[int]`): Partition of $2N$. Odd parts must have even multiplicity.
- `sigma` (`Optional[List[int]]`): Dual partition of $2N$. Defaults to `None`.

**Example Usage:**
```python
from mqtools.generation.t_rho_sigma import t_usp_ranks

print(t_usp_ranks([2, 2], [2, 2]))
```
Output:
```text
[(('USp', 0), ('SO', 2))]
```

### `t_usp`
Generates the `Quiver` object for the $T_{\rho}^{\sigma}(\text{USp}(2N))$ theory.

**Arguments:**
- `rho` (`List[int]`): Partition of $2N$.
- `sigma` (`Optional[List[int]]`): Dual partition of $2N$. Defaults to `None`.

**Example Usage:**
```python
from mqtools.generation.t_rho_sigma import t_usp

quiver = t_usp([2, 2], [2, 2])
print([f"{n.algebra}({n.rank})" for n in quiver.nodes])
```
Output:
```text
['USp(0)', 'SO(1)']
```

### `t_so_odd_ranks`
Computes the gauge and flavor ranks for the $T_{\rho}^{\sigma}(\text{SO}(2N+1))$ theory.

The right boundary partition $\rho$ represents a partition of $2N+1$, while the left boundary partition $\sigma$ is a partition of $2N$. The partial sum modifications use $r_{\text{O,odd}}$ and $r_{\text{USp}}$.

**Arguments:**
- `rho` (`List[int]`): Partition of $2N+1$. Even parts must have even multiplicity.
- `sigma` (`Optional[List[int]]`): Partition of $2N$. Defaults to `None`.

**Example Usage:**
```python
from mqtools.generation.t_rho_sigma import t_so_odd_ranks

print(t_so_odd_ranks([3, 1, 1], [2, 2]))
```
Output:
```text
[(('SO', 3), ('USp', 2))]
```

### `t_so_odd`
Constructs the `Quiver` object for the $T_{\rho}^{\sigma}(\text{SO}(2N+1))$ theory.

**Arguments:**
- `rho` (`List[int]`): Partition of $2N+1$.
- `sigma` (`Optional[List[int]]`): Partition of $2N$. Defaults to `None`.

**Example Usage:**
```python
from mqtools.generation.t_rho_sigma import t_so_odd

quiver = t_so_odd([3, 1, 1], [2, 2])
print([f"{n.algebra}({n.rank})" for n in quiver.nodes])
```
Output:
```text
['SO(1)', 'USp(1)']
```

### `t_usp_prime_ranks`
Computes the gauge and flavor ranks for the $T_{\rho}^{\sigma}(\text{USp}'(2N))$ theory, an orientifold variant of the standard USp construction.

**Arguments:**
- `rho` (`List[int]`): Partition of $2N$.
- `sigma` (`Optional[List[int]]`): Dual partition of $2N$. Defaults to `None`.

**Example Usage:**
```python
from mqtools.generation.t_rho_sigma import t_usp_prime_ranks

print(t_usp_prime_ranks([2, 2], [2, 2]))
```
Output:
```text
[(('SO', 1), ('USp', 0))]
```

### `t_usp_prime`
Generates the `Quiver` object for the $T_{\rho}^{\sigma}(\text{USp}'(2N))$ theory.

**Arguments:**
- `rho` (`List[int]`): Partition of $2N$.
- `sigma` (`Optional[List[int]]`): Dual partition of $2N$. Defaults to `None`.

**Example Usage:**
```python
from mqtools.generation.t_rho_sigma import t_usp_prime

quiver = t_usp_prime([2, 2], [2, 2])
print([f"{n.algebra}({n.rank})" for n in quiver.nodes])
```
Output:
```text
['SO(0)']
```
