# Module: `mqtools.utils`

**Required Modules:** `mqtools.utils`

This module provides utility functions used throughout the `mqtools` package. 

*Note: All functions and classes include native Python docstrings accessible via the `help()` function.*

### `sort_algebra_labels`

The function `sort_algebra_labels` orders Lie algebra labels (e.g., A1, D4, E6^(1)) according to standard mathematical conventions. The algorithm maps each algebra family to a priority rank $p$, assigns a binary index $a$ to separate finite and affine algebras, and resolves remaining degeneracies via lexicographical string comparison.

We define a sorting function for a set of Lie algebra labels. Let $\lambda$ denote an algebra label. The algorithm evaluates a sorting tuple 
\begin{equation}
K(\lambda) = (p(\lambda), a(\lambda), \lambda),
\end{equation}
where $p(\lambda)$ assigns a priority index to the algebra family and $a(\lambda) \in \{0,1\}$ designates whether the algebra is finite or affine. The priority index is given by
\begin{equation}
p(\lambda) = \begin{cases}
1, & \text{if } \lambda \text{ is of type A,} \\
2, & \text{if } \lambda \text{ is of type D,} \\
3, & \text{if } \lambda \text{ is of type E,} \\
4, & \text{if } \lambda \text{ is of type C,} \\
5, & \text{if } \lambda \text{ is of type B,} \\
6, & \text{if } \lambda \text{ is of type F,} \\
7, & \text{if } \lambda \text{ is of type G,} \\
8, & \text{otherwise.}
\end{cases}
\end{equation}
The affine index $a(\lambda)$ is defined as
\begin{equation}
a(\lambda) = \begin{cases}
1, & \text{if } \lambda \text{ contains } \text{\textasciicircum}(1), \\
0, & \text{otherwise.}
\end{cases}
\end{equation}
The labels are ordered according to the standard lexicographical ordering of the tuple $K(\lambda)$.

**Arguments:**
- `labels` (`List[str]`): A list of algebra labels to sort.

#### Example Usage

```python
from mqtools.utils import sort_algebra_labels

labels = [
    "E6^(1)",
    "A1",
    "D4",
    "B3",
    "F4",
    "G2",
    "E8",
    "A2",
    "C3^(1)",
    "A1^(1)",
]
sorted_labels = sort_algebra_labels(labels)
print(f"Original: {labels}")
print(f"Sorted: {sorted_labels}")
```

**Output:**
```text
Original: ['E6^(1)', 'A1', 'D4', 'B3', 'F4', 'G2', 'E8', 'A2', 'C3^(1)', 'A1^(1)']
Sorted: ['A1', 'A2', 'A1^(1)', 'D4', 'E8', 'E6^(1)', 'C3^(1)', 'B3', 'F4', 'G2']
```

### `dual_partition`

Transposing the Young diagram of an integer partition $\lambda = (\lambda_1, \lambda_2, \dots, \lambda_k)$ yields its conjugate partition $\lambda^t$. The $i$-th part of $\lambda^t$ counts the parts of $\lambda$ that are at least $i$:
\begin{equation}
(\lambda^t)_i = \sum_{j=1}^k \Theta(\lambda_j - i) \, , \quad 1 \leq i \leq \max_j(\lambda_j) \, ,
\end{equation}
where $\Theta(x) = 1$ for $x \geq 0$ and $\Theta(x) = 0$ otherwise. In $T_\rho^\sigma(G)$ quiver constructions and Spaltenstein duality of nilpotent orbits, $\lambda^t$ determines the boundary brane linking numbers and flavor ranks.

**Arguments:**
- `partition` (`List[int]`): A list of integers representing a partition.

#### Example Usage

```python
from mqtools.utils import dual_partition

print(dual_partition([3, 1, 1]))
```

**Output:**
```text
[3, 1, 1]
```

