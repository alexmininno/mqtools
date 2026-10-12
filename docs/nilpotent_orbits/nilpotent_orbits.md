# `mqtools.liealgebras.nilpotent_orbits`

**Required Modules:** `mqtools.liealgebras.nilpotent_orbits` (also accessible via `mqtools`)

The `mqtools.liealgebras.nilpotent_orbits` module provides algebraic catalogs, dimension evaluation, and representation branching for nilpotent orbits across classical and exceptional Lie algebras.

*Note: All functions and classes include native Python docstrings accessible via the `help()` function.*

---

## The `NilpotentOrbit` Class

A nilpotent orbit $\mathcal{O}_e$ in a semi-simple Lie algebra $\mathfrak{g}$ is the adjoint orbit of a nilpotent element $e \in \mathfrak{g}$. By the Jacobson--Morozov theorem, any non-zero nilpotent element $e$ can be embedded into an $\mathfrak{sl}_2$-triple $(e, h, f)$ satisfying the commutation relations:
\begin{equation}
    [h, e] = 2e \,, \quad [h, f] = -2f \,, \quad [e, f] = h \,.
\end{equation}
The neutral generator $h$ lies in the Cartan subalgebra $\mathfrak{h}$. In the canonical dominant Weyl chamber, its evaluation on simple roots defines the weighted Dynkin diagram (Dynkin characteristic):
\begin{equation}
    d_i = \alpha_i(h) \in \{0, 1, 2\} \,, \quad i = 1, \dots, \text{rank}(\mathfrak{g}) \,.
\end{equation}

The complex dimension of the orbit is given by
\begin{equation}
    \dim_{\mathbb{C}}(\mathcal{O}_e) = \dim(\mathfrak{g}) - \dim \mathfrak{c}_{\mathfrak{g}}(e) \,,
\end{equation}
where $\mathfrak{c}_{\mathfrak{g}}(e) = \ker(\mathrm{ad}_e)$ is the centralizer of $e$ in $\mathfrak{g}$. Under the embedding $\mathfrak{sl}_2 \hookrightarrow \mathfrak{g}$, the adjoint representation decomposes into $\mathfrak{sl}_2$-multiplets:
\begin{equation}
    \mathrm{adj}(\mathfrak{g}) \downarrow \mathfrak{sl}_2 \cong \bigoplus_{k} m_k [k] \,,
\end{equation}
where $[k]$ denotes the spin-$k/2$ representation of dimension $k+1$. The dimension of the centralizer is equal to the total number of irreducible summands:
\begin{equation}
    \dim \mathfrak{c}_{\mathfrak{g}}(e) = \sum_{k} m_k \,.
\end{equation}

### Projection Matrix to $\mathfrak{sl}_2$

The linear projection matrix $P$ mapping weights from the Dynkin basis of $\mathfrak{g}$ to the weight lattice of $\mathfrak{sl}_2$ is given by
\begin{equation}
    P = (A^{-1} d)^T \,,
\end{equation}
where $A$ is the Cartan matrix of $\mathfrak{g}$ and $d$ is the weighted Dynkin diagram.

**Example Usage:**
```python
from mqtools import NilpotentOrbitCatalog

# Retrieve the minimal nilpotent orbit of E6
orb = NilpotentOrbitCatalog.get_orbit("E6", "A1")
print(orb)
print("Weighted Dynkin diagram:", orb.weighted_dynkin_diagram())
print("Projection matrix to sl2:", orb.sl2_projection_matrix())
print("Dimension via adjoint branching:", orb.dim_from_branching())
```
```text
NilpotentOrbit(algebra='E6', label='A1', dim=22, weighted_dynkin=[0, 1, 0, 0, 0, 0], centralizer='A5')
Weighted Dynkin diagram: [0, 1, 0, 0, 0, 0]
Projection matrix to sl2: [[1. 2. 2. 3. 2. 1.]]
Dimension via adjoint branching: 22
```

---

## Classical Partition to Weighted Dynkin Diagram

### `classical_partition_to_weighted_dynkin`

The `classical_partition_to_weighted_dynkin` function converts an integer partition $\lambda$ characterizing a nilpotent orbit in a classical Lie algebra ($A_n, B_n, C_n, D_n$) into its Bourbaki weighted Dynkin diagram $d \in \{0, 1, 2\}^r$.

For a partition $\lambda = (\lambda_1, \dots, \lambda_k)$, each block of size $p \in \lambda$ contributes the $\mathfrak{sl}_2$ weights $p-1, p-3, \dots, -(p-1)$. Sorting all weights non-increasingly yields the descending sequence $w_1 \ge w_2 \ge \dots \ge w_N$.

The Dynkin labels evaluate as:
- **Type $A_r$ ($\mathfrak{su}(r+1)$):**
  \begin{equation}
      d_i = w_i - w_{i+1} \,, \quad i = 1, \dots, r \,.
  \end{equation}
- **Type $C_r$ ($\mathfrak{sp}(2r)$):**
  \begin{equation}
      d_i = w_i - w_{i+1} \quad (1 \le i < r) \,, \quad d_r = 2 w_r \,.
  \end{equation}
- **Type $B_r$ ($\mathfrak{so}(2r+1)$):**
  \begin{equation}
      d_i = w_i - w_{i+1} \quad (1 \le i < r) \,, \quad d_r = w_r \,.
  \end{equation}
- **Type $D_r$ ($\mathfrak{so}(2r)$):**
  \begin{equation}
      d_i = w_i - w_{i+1} \quad (1 \le i < r) \,, \quad d_r = w_{r-1} + w_r \,.
  \end{equation}

**Arguments:**
- `algebra` (`str`): Classical algebra identifier (e.g., `'A3'`, `'B3'`, `'C3'`, `'D4'`).
- `partition` (`List[int]`): Integer partition specifying Jordan block sizes.
- `slansky` (`bool`, optional): If True, transforms the Dynkin labels into Slansky conventions.

**Example Usage:**
```python
from mqtools import classical_partition_to_weighted_dynkin

print("A3 [2, 1, 1]:", classical_partition_to_weighted_dynkin("A3", [2, 1, 1]))
print("C3 [4, 2]:   ", classical_partition_to_weighted_dynkin("C3", [4, 2]))
print("D4 [5, 3]:   ", classical_partition_to_weighted_dynkin("D4", [5, 3]))
```
```text
A3 [2, 1, 1]: [1, 0, 1]
C3 [4, 2]:    [2, 0, 2]
D4 [5, 3]:    [2, 0, 2, 2]
```

---

## Dimension Functions

### `NilpotentOrbitCatalog.dim_su`

Computes the complex dimension of a nilpotent orbit in $\mathfrak{su}(N)$ associated with a partition $\lambda$ of $N$:
\begin{equation}
    \dim_{\mathbb{C}}(\mathcal{O}_\lambda) = N^2 - \sum_{i} (\lambda^D_i)^2 \,,
\end{equation}
where $\lambda^D$ is the dual partition.

**Arguments:**
- `n` (`int`): Parameter $N$ for $\mathfrak{su}(N)$.
- `partition` (`List[int]`): Partition of $N$.

**Example Usage:**
```python
from mqtools import NilpotentOrbitCatalog

print(NilpotentOrbitCatalog.dim_su(6, [3, 2, 1]))
```
```text
22
```

### `NilpotentOrbitCatalog.dim_so`

Computes the complex dimension of a nilpotent orbit in $\mathfrak{so}(N)$ associated with a partition $\lambda$ of $N$:
\begin{equation}
    \dim_{\mathbb{C}}(\mathcal{O}_\lambda) = \frac{1}{2} \left( N^2 - N - \sum_{i} (\lambda^D_i)^2 + n_{\text{odd}} \right) \,,
\end{equation}
where $n_{\text{odd}}$ is the number of odd parts in $\lambda$. Even parts must appear with even multiplicity.

**Arguments:**
- `n` (`int`): Parameter $N$ for $\mathfrak{so}(N)$.
- `partition` (`List[int]`): Partition of $N$.

**Example Usage:**
```python
from mqtools import NilpotentOrbitCatalog

print(NilpotentOrbitCatalog.dim_so(7, [3, 2, 2]))
```
```text
12
```

### `NilpotentOrbitCatalog.dim_usp`

Computes the complex dimension of a nilpotent orbit in $\mathfrak{usp}(2N)$ associated with a partition $\lambda$ of $2N$:
\begin{equation}
    \dim_{\mathbb{C}}(\mathcal{O}_\lambda) = \frac{1}{2} \left( (2N)^2 + 2N - \sum_{i} (\lambda^D_i)^2 - n_{\text{odd}} \right) \,.
\end{equation}
Odd parts must appear with even multiplicity.

**Arguments:**
- `n_2` (`int`): Parameter $2N$ for $\mathfrak{usp}(2N)$.
- `partition` (`List[int]`): Partition of $2N$.

**Example Usage:**
```python
from mqtools import NilpotentOrbitCatalog

print(NilpotentOrbitCatalog.dim_usp(6, [2, 2, 1, 1]))
```
```text
10
```

---

## Identification and Query Methods

### `NilpotentOrbitCatalog.get_exceptional_orbits`

Returns a dictionary mapping exceptional Lie algebras ($G_2$, $F_4$, $E_6$, $E_7$, $E_8$) to the Bala--Carter labels of their nilpotent orbits and complex dimensions. Includes the complete 45-orbit classification of $E_7$ and the complete 70-orbit classification of $E_8$.

**Example Usage:**
```python
from mqtools import NilpotentOrbitCatalog

e7_orbits = NilpotentOrbitCatalog.get_exceptional_orbits()["E7"]
print("Total E7 orbits:", len(e7_orbits))
print("Minimal orbit A1 dimension:", e7_orbits["A1"])
print("Principal orbit E7 dimension:", e7_orbits["E7"])
```
```text
Total E7 orbits: 44
Minimal orbit A1 dimension: 34
Principal orbit E7 dimension: 126
```

### `NilpotentOrbitCatalog.identify_orbit`

Identifies matching nilpotent orbits given a target complex dimension (e.g. Coulomb or Higgs branch dimension) across classical and exceptional algebras.

**Arguments:**
- `algebra_str` (`str`): Lie algebra identifier (e.g., `'A3'`, `'C3'`, `'E6'`, `'E7'`, `'E8'`).
- `target_dim` (`int`): Target complex dimension.

**Example Usage:**
```python
from mqtools import NilpotentOrbitCatalog

print("A3 dim 10:", NilpotentOrbitCatalog.identify_orbit("A3", 10))
print("E6 dim 42:", NilpotentOrbitCatalog.identify_orbit("E6", 42))
print("E7 dim 34:", NilpotentOrbitCatalog.identify_orbit("E7", 34))
```
```text
A3 dim 10: ['[3, 1]']
E6 dim 42: ['A2']
E7 dim 34: ['A1']
```
