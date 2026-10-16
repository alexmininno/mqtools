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
from mqtools.utils import dual_partition

# Dual partition of [3, 1, 1]
print(dual_partition([3, 1, 1]))
```
Output:
```text
[3, 1, 1]
```

### `is_partition`
Evaluates whether an integer sequence $\lambda = (\lambda_1 \ge \lambda_2 \ge \dots \ge \lambda_\ell > 0)$ satisfies the structural and multiplicity parity constraints of a classical nilpotent orbit partition (or its Young transpose when `dual=True`):
- `algebra="A"` ($\mathfrak{su}(N)$): Any non-increasing partition of $N$.
- `algebra="B"` ($\mathfrak{so}(2N+1)$): Odd total sum $2N+1$; all even parts have even multiplicity.
- `algebra="C"` ($\mathfrak{usp}(2N)$): Even total sum $2N$; all odd parts have even multiplicity.
- `algebra="D"` ($\mathfrak{so}(2N)$): Even total sum $2N$; all even parts have even multiplicity.

**Arguments:**
- `partition` (`list[int]`): Candidate integer partition.
- `algebra` (`str`, default `"A"`): Classical family (`"A"`, `"B"`, `"C"`, `"D"` or group aliases `"SU"`, `"SO_odd"`, `"USp"`, `"SO_even"`, `"USp_prime"`).
- `n` (`int | None`, default `None`): Expected total sum $\sum_i \lambda_i$.
- `dual` (`bool`, default `False`): If `True`, checks whether `dual_partition(partition)` is a valid partition of `algebra`.

**Example Usage:**
```python
import mqtools

print(mqtools.is_partition([2, 1, 1], algebra="C", n=4))
print(mqtools.is_partition([3, 1], algebra="C", n=4, dual=True))
```
Output:
```text
True
True
```

### `collapse_partition`
Computes the unique maximal B-, C-, or D-partition $\mu$ dominated by `partition` $\lambda$ in the dominance partial order $\sum_{i=1}^k \mu_i \le \sum_{i=1}^k \lambda_i$.

**Arguments:**
- `partition` (`list[int]`): Non-increasing positive integer partition.
- `algebra` (`str`, default `"A"`): Target Cartan type (`"A"`, `"B"`, `"C"`, `"D"`).

**Example Usage:**
```python
import mqtools

print(mqtools.collapse_partition([3, 1], algebra="C"))
print(mqtools.collapse_partition([4, 3], algebra="B"))
```
Output:
```text
[2, 2]
[3, 3, 1]
```

### `spaltenstein_dual`
Computes the Barbasch--Vogan / Spaltenstein dual partition $\sigma^\vee$ in the Langlands dual algebra following Section 7.1 and Appendix E.1 of arXiv:1410.1548:
- Type `"A"`: $\sigma^T$.
- Type `"B"` ($SO(2N+1) \to USp(2N)$): Transpose $\sigma$, subtract $1$ from the last entry, and C-collapse.
- Type `"C"` ($USp(2N) \to SO(2N+1)$): Append $1$ to $\sigma$, transpose, and B-collapse.
- Type `"D"` ($SO(2N) \to SO(2N)$): Transpose $\sigma$ and D-collapse.
- Type `"USp_prime"` ($USp'(2N) \to USp(2N)$): B-collapse $(\sigma, 1)$ to $\tilde{\sigma}$, then apply the Type B Spaltenstein map to $\tilde{\sigma}$.

**Arguments:**
- `partition` (`list[int]`): Admissible partition of `algebra`.
- `algebra` (`str`, default `"A"`): Classical family (`"A"`, `"B"`, `"C"`, `"D"`, `"USp_prime"`).

**Example Usage:**
```python
import mqtools

print(mqtools.spaltenstein_dual([2, 1, 1], algebra="C"))
print(mqtools.spaltenstein_dual([2, 2, 1], algebra="B"))
```
Output:
```text
[3, 1, 1]
[2, 2]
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

The $j$-th gauge and flavor nodes are determined from the A-partitions $\rho$ and $\sigma$ of $N$. Extending $\rho$, $\sigma$, and $\sigma^t$ with trailing zeros to a common length $L$, the physical gauge ranks $N_j$ and flavor ranks $F_j$ for $1 \leq j < \ell(\rho)$ are extracted as:
$$ F_j = \sigma^t_j - \sigma^t_{j+1} $$
$$ N_j = \ell(\sigma) - \rho_1 + \sum_{i=1}^{j} (\sigma^t_i - \rho_i) $$

**Arguments:**
- `rho` (`list[int]`): A-partition of $N$ specifying the NS5-brane boundary condition.
- `sigma` (`list[int] | None`): A-partition of $N$ specifying the D5-brane boundary condition. Defaults to `None` ($[1]^N$).

**Example Usage:**
```python
from mqtools.generation.t_rho_sigma import t_su_ranks

print(t_su_ranks([2, 1, 1], [2, 1, 1]))
```
Output:
```text
[(1, 1), (1, 2)]
```

### `t_su`
Generates the `Quiver` object representing the $T_{\rho}^{\sigma}(\text{SU}(N))$ theory, establishing the $\text{U}(N_j)$ gauge nodes and connecting flavor nodes.

**Arguments:**
- `rho` (`list[int]`): A-partition of $N$.
- `sigma` (`list[int] | None`): A-partition of $N$. Defaults to `None` ($[1]^N$).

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
Computes the sequence of gauge and flavor ranks for the $T_{\rho}^{\sigma}(\text{SO}(2N))$ theory (Section 2.2 of arXiv:1410.1548). Both $\rho$ and $\sigma$ are D-partitions of $2N$ (even parts occur with even multiplicity).

**Arguments:**
- `rho` (`list[int]`): D-partition of $2N$.
- `sigma` (`list[int] | None`): D-partition of $2N$. Defaults to `None` ($[1]^{2N}$).

**Example Usage:**
```python
from mqtools.generation.t_rho_sigma import t_so_even_ranks

print(t_so_even_ranks([2, 2, 1, 1], [1] * 6))
```
Output:
```text
[(('SO', 2), ('USp', 0)), (('USp', 4), ('SO', 6))]
```

### `t_so_even`
Constructs the `Quiver` object for the $T_{\rho}^{\sigma}(\text{SO}(2N))$ theory by parsing the ranks from `t_so_even_ranks` and instantiating the alternating $\text{SO}$ and $\text{USp}$ gauge nodes.

**Arguments:**
- `rho` (`list[int]`): D-partition of $2N$.
- `sigma` (`list[int] | None`): D-partition of $2N$. Defaults to `None` ($[1]^{2N}$).

**Example Usage:**
```python
from mqtools.generation.t_rho_sigma import t_so_even

quiver = t_so_even([2, 2, 1, 1], [1] * 6)
print([f"{n.algebra}({n.N})" for n in quiver.nodes])
```
Output:
```text
['SO(2)', 'USp(4)', 'SO(6)']
```

### `t_usp_ranks`
Computes the alternating gauge and flavor ranks for the $T_{\rho}^{\sigma}(\text{USp}(2N))$ theory (Section 2.4 of arXiv:1410.1548). Here $\rho$ is a B-partition of $2N+1$ (even parts have even multiplicity) and $\sigma$ is a C-partition of $2N$ (odd parts have even multiplicity).

**Arguments:**
- `rho` (`list[int]`): B-partition of $2N+1$.
- `sigma` (`list[int] | None`): C-partition of $2N$. Defaults to `None` ($[1]^{2N}$).

**Example Usage:**
```python
from mqtools.generation.t_rho_sigma import t_usp_ranks

print(t_usp_ranks([2, 2, 1], [1, 1, 1, 1]))
```
Output:
```text
[(('SO', 4), ('USp', 4))]
```

### `t_usp`
Generates the `Quiver` object for the $T_{\rho}^{\sigma}(\text{USp}(2N))$ theory.

**Arguments:**
- `rho` (`list[int]`): B-partition of $2N+1$.
- `sigma` (`list[int] | None`): C-partition of $2N$. Defaults to `None` ($[1]^{2N}$).

**Example Usage:**
```python
from mqtools.generation.t_rho_sigma import t_usp

quiver = t_usp([2, 2, 1], [1, 1, 1, 1])
print([f"{n.algebra}({n.N})" for n in quiver.nodes])
```
Output:
```text
['SO(4)', 'USp(4)']
```

### `t_so_odd_ranks`
Computes the gauge and flavor ranks for the $T_{\rho}^{\sigma}(\text{SO}(2N+1))$ theory (Section 2.3 of arXiv:1410.1548). Here $\rho$ is a C-partition of $2N$ (odd parts have even multiplicity), while $\sigma$ is a B-partition of $2N+1$ (even parts have even multiplicity).

**Arguments:**
- `rho` (`list[int]`): C-partition of $2N$.
- `sigma` (`list[int] | None`): B-partition of $2N+1$. Defaults to `None` ($[1]^{2N+1}$).

**Example Usage:**
```python
from mqtools.generation.t_rho_sigma import t_so_odd_ranks

print(t_so_odd_ranks([2, 1, 1], [1, 1, 1, 1, 1]))
```
Output:
```text
[(('SO', 3), ('USp', 0)), (('USp', 2), ('SO', 5))]
```

### `t_so_odd`
Constructs the `Quiver` object for the $T_{\rho}^{\sigma}(\text{SO}(2N+1))$ theory.

**Arguments:**
- `rho` (`list[int]`): C-partition of $2N$.
- `sigma` (`list[int] | None`): B-partition of $2N+1$. Defaults to `None` ($[1]^{2N+1}$).

**Example Usage:**
```python
from mqtools.generation.t_rho_sigma import t_so_odd

quiver = t_so_odd([2, 1, 1], [1, 1, 1, 1, 1])
print([f"{n.algebra}({n.N})" for n in quiver.nodes])
```
Output:
```text
['SO(3)', 'USp(2)', 'SO(5)']
```

### `t_usp_prime_ranks`
Computes the gauge and flavor ranks for the $T_{\rho}^{\sigma}(\text{USp}'(2N))$ theory (Section 2.5 and Appendix E of arXiv:1410.1548). Both $\rho$ and $\sigma$ are C-partitions of $2N$ (odd parts have even multiplicity).

**Arguments:**
- `rho` (`list[int]`): C-partition of $2N$.
- `sigma` (`list[int] | None`): C-partition of $2N$. Defaults to `None` ($[1]^{2N}$).

**Example Usage:**
```python
from mqtools.generation.t_rho_sigma import t_usp_prime_ranks

print(t_usp_prime_ranks([2, 1, 1], [1, 1, 1, 1]))
```
Output:
```text
[(('SO', 1), ('USp', 0)), (('USp', 2), ('SO', 0)), (('SO', 3), ('USp', 4))]
```

### `t_usp_prime`
Generates the `Quiver` object for the $T_{\rho}^{\sigma}(\text{USp}'(2N))$ theory.

**Arguments:**
- `rho` (`list[int]`): C-partition of $2N$.
- `sigma` (`list[int] | None`): C-partition of $2N$. Defaults to `None` ($[1]^{2N}$).

**Example Usage:**
```python
from mqtools.generation.t_rho_sigma import t_usp_prime

quiver = t_usp_prime([2, 1, 1], [1, 1, 1, 1])
print([f"{n.algebra}({n.N})" for n in quiver.nodes])
```
Output:
```text
['SO(1)', 'USp(2)', 'SO(3)', 'USp(4)']
```
