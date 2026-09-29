# `mqtools.nilpotent_orbits.catalog`

**Required Modules:** None

The `mqtools.nilpotent_orbits.catalog` module catalogs nilpotent orbits for classical and exceptional algebras, computes their complex dimensions, and identifies specific orbits based on their dimensions.

*Note: All functions and classes include native Python docstrings accessible via the `help()` function.*

### `dual_partition`

The `dual_partition` function computes the dual partition $\lambda^D$ for a given integer partition $\lambda$. The components of the dual partition $\lambda^D_i$ count the number of parts in $\lambda$ that are greater than or equal to $i$.

The dual partition components are
\begin{equation}
    \lambda^D_i = \sum_{j \mid \lambda_j \ge i} 1 \,.
\end{equation}

**Arguments:**
- `partition` (`List[int]`): The integer partition to process.

**Example Usage:**
```python
from mqtools.nilpotent_orbits.catalog import dual_partition

p = [3, 2, 1]
print(dual_partition(p))
```
```text
[3, 2, 1]
```

### `NilpotentOrbitCatalog.dim_su`

The `dim_su` method computes the complex dimension of a nilpotent orbit in the algebra $\mathfrak{su}(N)$ associated with a partition $\lambda$ of $N$. The function requires $\sum_{i} \lambda_i = N$, returning $-1$ otherwise.

The dimension of the nilpotent orbit $\mathcal{O}_\lambda \subset \mathfrak{su}(N)$ is
\begin{equation}
    \dim_{\mathbb{C}}(\mathcal{O}_\lambda) = N^2 - \sum_{i} (\lambda^D_i)^2 \,,
\end{equation}
where $\lambda^D$ is the dual partition of $\lambda$.

**Arguments:**
- `n` (`int`): The algebra rank parameter $N$ for $\mathfrak{su}(N)$.
- `partition` (`List[int]`): The partition of $N$.

**Example Usage:**
```python
from mqtools.nilpotent_orbits.catalog import NilpotentOrbitCatalog

n = 6
p_su = [3, 2, 1]
print(NilpotentOrbitCatalog.dim_su(n, p_su))
```
```text
22
```

### `NilpotentOrbitCatalog.dim_so`

The `dim_so` method computes the complex dimension of a nilpotent orbit in the algebra $\mathfrak{so}(N)$ associated with a partition $\lambda$ of $N$. The partition must satisfy the parity constraint that even parts appear with even multiplicity.

The dimension of the nilpotent orbit $\mathcal{O}_\lambda \subset \mathfrak{so}(N)$ is
\begin{equation}
    \dim_{\mathbb{C}}(\mathcal{O}_\lambda) = \frac{1}{2} \left( N^2 - N - \sum_{i} (\lambda^D_i)^2 + n_{\text{odd}} \right) \,,
\end{equation}
where $\lambda^D$ is the dual partition of $\lambda$ and $n_{\text{odd}} = \sum_{j \mid \lambda_j \pmod 2 \neq 0} 1$ is the number of odd parts in $\lambda$.

**Arguments:**
- `n` (`int`): The algebra rank parameter $N$ for $\mathfrak{so}(N)$.
- `partition` (`List[int]`): The partition of $N$.

**Example Usage:**
```python
from mqtools.nilpotent_orbits.catalog import NilpotentOrbitCatalog

n_so = 7
p_so = [3, 2, 2]
print(NilpotentOrbitCatalog.dim_so(n_so, p_so))
```
```text
12
```

### `NilpotentOrbitCatalog.dim_usp`

The `dim_usp` method computes the complex dimension of a nilpotent orbit in the algebra $\mathfrak{usp}(2N)$ associated with a partition $\lambda$ of $2N$. The partition must satisfy the parity constraint that odd parts appear with even multiplicity.

The dimension of the nilpotent orbit $\mathcal{O}_\lambda \subset \mathfrak{usp}(2N)$ is
\begin{equation}
    \dim_{\mathbb{C}}(\mathcal{O}_\lambda) = \frac{1}{2} \left( (2N)^2 + 2N - \sum_{i} (\lambda^D_i)^2 - n_{\text{odd}} \right) \,,
\end{equation}
where $\lambda^D$ is the dual partition of $\lambda$ and $n_{\text{odd}} = \sum_{j \mid \lambda_j \pmod 2 \neq 0} 1$ is the number of odd parts in $\lambda$.

**Arguments:**
- `n_2` (`int`): The parameter $2N$ for $\mathfrak{usp}(2N)$.
- `partition` (`List[int]`): The partition of $2N$.

**Example Usage:**
```python
from mqtools.nilpotent_orbits.catalog import NilpotentOrbitCatalog

n_usp = 6
p_usp = [2, 2, 1, 1]
print(NilpotentOrbitCatalog.dim_usp(n_usp, p_usp))
```
```text
10
```

### `NilpotentOrbitCatalog.get_classical_partitions`

The `get_classical_partitions` method generates all integer partitions $\lambda$ of an integer $N$. It constructs partitions such that $\sum_i \lambda_i = N$, ordered descendingly.

The constructed set is
\begin{equation}
    \mathcal{P}(N) = \left\{ \lambda = (\lambda_1, \dots, \lambda_k) \mid \sum_{i=1}^k \lambda_i = N, \lambda_1 \ge \lambda_2 \ge \dots \ge \lambda_k > 0 \right\} \,.
\end{equation}

**Arguments:**
- `n` (`int`): The integer to partition.

**Example Usage:**
```python
from mqtools.nilpotent_orbits.catalog import NilpotentOrbitCatalog

n_part = 4
print(NilpotentOrbitCatalog.get_classical_partitions(n_part))
```
```text
[[4], [3, 1], [2, 2], [2, 1, 1], [1, 1, 1, 1]]
```

### `NilpotentOrbitCatalog.identify_classical`

The `identify_classical` method identifies the partitions $\lambda$ corresponding to classical nilpotent orbits of a given algebra type ($A$, $B$, $C$, or $D$) and a specified target complex dimension $d_{\text{target}}$.

The method isolates the subset
\begin{equation}
    \{ \lambda \in \mathcal{P}(N) \mid \dim_{\mathbb{C}}(\mathcal{O}_\lambda) = d_{\text{target}} \text{ and } \lambda \text{ satisfies constraints} \} \,,
\end{equation}
by generating all partitions via `get_classical_partitions` and filtering them based on the algebraic dimension formulas in `dim_su`, `dim_so`, or `dim_usp`.

**Arguments:**
- `algebra_type` (`str`): The classical algebra family (`'A'`, `'B'`, `'C'`, `'D'`).
- `n` (`int`): The parameter characterizing the rank/size.
- `target_dim` (`int`): The target complex dimension of the orbit.

**Example Usage:**
```python
from mqtools.nilpotent_orbits.catalog import NilpotentOrbitCatalog

print(NilpotentOrbitCatalog.identify_classical('A', 4, 12))
```
```text
[[4]]
```

### `NilpotentOrbitCatalog.get_exceptional_orbits`

The `get_exceptional_orbits` method provides a dictionary mapping exceptional Lie algebras ($G_2$, $F_4$, $E_6$, etc.) to the Bala--Carter labels of their nilpotent orbits and the corresponding complex dimensions.

The dimension map $D_{\mathfrak{g}}$ for an exceptional algebra $\mathfrak{g}$ assigns the complex dimension to a given Bala--Carter label $\mathcal{L}$:
\begin{equation}
    D_{\mathfrak{g}}(\mathcal{L}) = \dim_{\mathbb{C}}(\mathcal{O}_{\mathcal{L}}) \,.
\end{equation}

**Example Usage:**
```python
from mqtools.nilpotent_orbits.catalog import NilpotentOrbitCatalog

orbits = NilpotentOrbitCatalog.get_exceptional_orbits()
print(orbits.get('G2'))
```
```text
{'A1': 6, '~A1': 8, 'G2(a1)': 10, 'G2': 12}
```

### `NilpotentOrbitCatalog.identify_exceptional`

The `identify_exceptional` method filters the Bala--Carter labels for an exceptional algebra to find the orbits that match a specified target dimension $d_{\text{target}}$.

The labels are selected via
\begin{equation}
    \{ \mathcal{L} \mid D_{\mathfrak{g}}(\mathcal{L}) = d_{\text{target}} \} \,,
\end{equation}
using the dictionary provided by `get_exceptional_orbits`.

**Arguments:**
- `algebra` (`str`): The exceptional algebra name.
- `target_dim` (`int`): The target complex dimension of the orbit.

**Example Usage:**
```python
from mqtools.nilpotent_orbits.catalog import NilpotentOrbitCatalog

print(NilpotentOrbitCatalog.identify_exceptional('G2', 10))
```
```text
['G2(a1)']
```

### `NilpotentOrbitCatalog.identify_orbit`

The `identify_orbit` method identifies nilpotent orbits by a target complex dimension for a generic algebra string identifier (e.g., $A_3$, $B_3$, $E_6$). It delegates the computation to `identify_classical` or `identify_exceptional` based on the algebra family.

For an algebra $\mathfrak{g}$ with rank $r$, the method returns the string representation of partitions $\lambda$ or Bala--Carter labels $\mathcal{L}$ matching the target dimension $d_{\text{target}}$:
\begin{equation}
    \text{Labels}(d_{\text{target}}) = \begin{cases}
    \{ \lambda \mid \dim_{\mathbb{C}}(\mathcal{O}_\lambda) = d_{\text{target}} \} & \mathfrak{g} \in \{A_r, B_r, C_r, D_r\} \\
    \{ \mathcal{L} \mid D_{\mathfrak{g}}(\mathcal{L}) = d_{\text{target}} \} & \mathfrak{g} \in \{E_r, F_4, G_2\}
    \end{cases} \,.
\end{equation}

**Arguments:**
- `algebra_str` (`str`): The algebra name (e.g., `'A2'`, `'B3'`, `'E6'`).
- `target_dim` (`int`): The complex dimension of the orbit closure.

**Example Usage:**
```python
from mqtools.nilpotent_orbits.catalog import NilpotentOrbitCatalog

print(NilpotentOrbitCatalog.identify_orbit('A3', 12))
print(NilpotentOrbitCatalog.identify_orbit('G2', 10))
```
```text
['[4]']
['G2(a1)']
```
