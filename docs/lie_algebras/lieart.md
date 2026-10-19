# `mqtools.liealgebras.lieart`

**Required Modules:** `mqtools.liealgebras.lieart`

*Note: All functions and classes include native Python docstrings accessible via the `help()` function.*

### RootSpace
The `RootSpace` class provides the algebraic structure of semi-simple Lie algebras, encapsulating their Cartan matrix, simple roots, positive roots, and Weyl reflections. 
We consider a Lie algebra $\mathfrak{g}$ of rank $r$. Its root system is specified by the Cartan matrix $A_{ij} = \frac{2 \langle \alpha_i, \alpha_j \rangle}{\langle \alpha_j, \alpha_j \rangle}$, where $\alpha_i$ are the simple roots. This class implements these objects natively, computing the positive roots both in the basis of simple roots and Dynkin labels. The positive roots $\Phi^+$ are constructed by adding simple roots to each other and verifying that the resulting element $r$ satisfies $\langle r, r \rangle \leq 2$, avoiding the explicit construction of the full root system. We construct an orthogonal basis for the roots, embedding them into $\mathbb{R}^n$, which allows for explicit representation of the simple roots, positive roots, and the associated fundamental weights (via the matrix $\Omega$).

**Arguments:**
- `algebra` (`str`): A string identifying the Lie algebra, e.g., `"A2"`, `"B3"`, `"G2"`.

**Note on Dynkin Node Ordering:**
We adopt the standard Bourbaki convention to order the Dynkin nodes, aligning with the native implementation in `sympy`. Although the module shares its name with the `LieART` package, we strictly avoid the Slansky convention used therein. For the classical algebras $A_n$, $B_n$, $C_n$, and $D_n$, the Bourbaki numbering coincides with the Slansky convention. $A_n$ nodes are numbered from $1$ to $n$ from left to right along the chain. For $B_n$ and $C_n$, the chain is numbered from $1$ to $n$, terminating at the short root for $B_n$ and at the long root for $C_n$. For $D_n$, the chain is numbered from $1$ to $n-2$, while the two spinor nodes are $n-1$ and $n$. Under this convention, the $B_n$ spinor is $[0, \dots, 0, 1]$, the vector is $[1, 0, \dots, 0]$, the rank-$2$ symmetric traceless representation is $[2, 0, \dots, 0]$, and the adjoint is $[0, 1, 0, \dots, 0]$ for $n \ge 3$, which reduces to $[0, 2]$ for $B_2$. For the exceptional $E_n$ algebras, the Bourbaki convention numbers the horizontal chain nodes $1, 3, 4, \dots, n$ from left to right, placing the vertical node $2$ attached to node $4$. This contrasts with the Slansky convention, which numbers the horizontal chain $1$ through $n-1$ and attaches the vertical node $n$ to node $3$. Consequently, the labels for the adjoint representations of the exceptional algebras shift between conventions. In Bourbaki, the adjoint representations are $[0, 1, 0, 0, 0, 0]$ for $E_6$, $[1, 0, \ldots, 0]$ for $E_7$, and $[0, \ldots, 0, 1]$ for $E_8$. The Slansky convention shifts these labels to $[0, \ldots, 0, 1]$ for $E_6$, $[1, 0, \ldots, 0]$ for $E_7$, and $[0, \ldots, 0, 1, 0]$ for $E_8$. Finally, $F_4$ nodes are numbered from $1$ to $4$ along the chain, with nodes $1$ and $2$ being long roots and nodes $3$ and $4$ being short roots; the $F_4$ adjoint is therefore $[1, 0, 0, 0]$ and the fundamental $\mathbf{26}$ is $[0, 0, 0, 1]$. For $G_2$, the short root is labeled $1$ and the long root is $2$, yielding the Dynkin label $[1, 0]$ for the fundamental $\mathbf{7}$ and $[0, 1]$ for the adjoint representation.

To provide seamless interoperability with legacy conventions, most representation theory functions (e.g. `weyl_dimension`, `casimir_invariant`, `index_of`, `orbit`, `dim_orbit`, `get_conjugate_weight`, `get_conjugate_irrep`, `is_real_irrep`, `is_complex_irrep`) now accept an optional boolean parameter `slanski=False`. When `slanski=True` is specified, the input highest weights or Dynkin labels are presumed to be formatted in the Slansky convention and are dynamically mapped to Bourbaki prior to evaluation. Furthermore, any method returning a weight or Dynkin label natively will correspondingly map the output back into the Slansky convention, ensuring end-to-end consistency for the user.

The construction of the Cartan matrix in `RootSpace` follows a specific labeling convention that can impact the location of the vector representation for $D_r$ families:
- For $D_r$ with $r \ge 4$, the nodes are labeled such that node `0` is an end node, corresponding to the vector representation (`[1, 0, ..., 0]`).
- For $D_3$ ($SO(6) \simeq SU(4)$), the nodes are labeled such that node `0` is the **central** node connecting the other two. As a result, the vector representation is actually on node `1`, corresponding to the Dynkin label `[0, 1, 0]`.
- For $D_2$ ($SO(4) \simeq SU(2) \times SU(2)$), the vector representation splits into two representations and maps to Dynkin labels `[1, 1]`.

**Example Usage:**
```python
from mqtools.liealgebras.lieart import RootSpace

rs = RootSpace("A2")
print("Simple roots:", rs.get_positive_roots_simple())
```
Output:
```
Simple roots: [(1, 0), (1, np.int64(1)), (0, 1)]
```

### `_compute_D_int`
Evaluates the diagonal scaling matrix $D$ mapping the symmetrized inner product metric $G = A^{-1} D$. Ensures exact rational arithmetic for non-simply laced root lengths.

**Arguments:**
- `self`: Reference to the `RootSpace` instance.

**Example Usage:**
```python
from mqtools.liealgebras.lieart import RootSpace

rs = RootSpace("C3")
print(repr(rs.D_int))
```
Output:
```
array([1, 1, 2])
```

### get_positive_roots_simple
Constructs the positive roots $\Phi^+$ expressed in the basis of simple roots $\alpha_i$. For each root $r = \sum_{i=1}^r c_i \alpha_i$, it performs iterative additions of the simple roots, verifying that the new root remains within the root system.

$$
r_{new, i} = r_i - \sum_{j} r_j A_{ji}
$$

**Arguments:** None

**Example Usage:**
```python
from mqtools.liealgebras.lieart import RootSpace

rs = RootSpace("A2")
print(rs.get_positive_roots_simple())
```
Output:
```
[(1, 0), (1, np.int64(1)), (0, 1)]
```

### get_positive_roots_dynkin
Constructs the positive roots $\Phi^+$ expressed in Dynkin labels. A root $r = \sum c_i \alpha_i$ in the simple basis is converted to Dynkin labels by taking the inner product with the simple coroots $\alpha_i^\vee$:

$$
\lambda_i = \langle r, \alpha_i^\vee \rangle = \sum_{j} c_j A_{ji}
$$

**Arguments:** None

**Example Usage:**
```python
from mqtools.liealgebras.lieart import RootSpace

rs = RootSpace("A2")
print(rs.get_positive_roots_dynkin())
```
Output:
```
[(np.int64(2), np.int64(-1)), (np.int64(1), np.int64(1)), (np.int64(-1), np.int64(2))]
```

### weyl_reflect
Applies the Weyl reflection $s_{\alpha_i}$ corresponding to the simple root $\alpha_i$ on a given weight $w$ represented in Dynkin labels. The reflection acts via:

$$
s_{\alpha_i}(w) = w - w_i \alpha_i
$$
where $\alpha_i$ is expressed in Dynkin labels (which is simply the $i$-th row of the Cartan matrix).

**Arguments:**
- `weight` (`tuple` or `list`): The weight vector in Dynkin labels.
- `i` (`int`): The index of the simple root used for the reflection.

**Example Usage:**
```python
from mqtools.liealgebras.lieart import RootSpace

rs = RootSpace("A2")
print(rs.weyl_reflect([1, 0], 0))
```
Output:
```
(-1, 1)
```

### dominant_weight_system
Constructs the system of dominant weights $\Lambda^+$ bounded by a highest weight $\lambda$. A dominant weight $\mu$ is iteratively generated by subtracting positive roots $\alpha \in \Phi^+$ from the current dominant weight $w$, ensuring that all Dynkin labels of the new weight remain non-negative:

$$
\mu = w - \alpha \quad \text{such that} \quad \mu_i \geq 0 \ \forall i
$$

**Arguments:**
- `highest_weight` (`tuple` or `list`): The highest weight $\lambda$ in Dynkin labels.
- `slanski` (`bool`, optional): If `True`, interprets input weights and formats output weights in the Slansky convention. Defaults to `False`.

**Example Usage:**
```python
from mqtools.liealgebras.lieart import RootSpace

rs = RootSpace("A2")
print(rs.dominant_weight_system([1, 0]))
```
Output:
```
[(1, 0)]
```

### get_orthogonal_simple_roots
Constructs an explicit matrix of simple roots embedded in an orthogonal basis in $\mathbb{R}^n$.

**Arguments:** None

**Example Usage:**
```python
from mqtools.liealgebras.lieart import RootSpace

rs = RootSpace("A2")
print(rs.get_orthogonal_simple_roots())
```
Output:
```
Matrix([[1, -1, 0], [0, 1, -1]])
```

### get_omega_matrix
Computes the $\Omega$ matrix, which maps weights from the Dynkin basis to the orthogonal basis. It is defined as the transposed pseudo-inverse of the transposed simple coroots matrix in the orthogonal basis.

**Arguments:** None

**Example Usage:**
```python
from mqtools.liealgebras.lieart import RootSpace

rs = RootSpace("A2")
print(rs.get_omega_matrix())
```
Output:
```
Matrix([[2/3, -1/3, -1/3], [1/3, 1/3, -2/3]])
```

### get_orthogonal_positive_roots
Returns the set of positive roots evaluated in the orthogonal basis.

**Arguments:** None

**Example Usage:**
```python
from mqtools.liealgebras.lieart import RootSpace

rs = RootSpace("A2")
print(rs.get_orthogonal_positive_roots())
```
Output:
```
[(1, -1, 0), (1, 0, -1), (0, 1, -1)]
```

### Representation
The `Representation` class implements the computation of weights and their multiplicities for a finite-dimensional representation of a Lie algebra, determined by its highest weight $\lambda$. 
We associate to the representation an inner product matrix $G = A^{-1} D$, where $A$ is the Cartan matrix and $D$ is the symmetrizing diagonal matrix. The multiplicities of the weights are computed using Freudenthal's multiplicity formula. 

**Arguments:**
- `root_space` (`RootSpace`): An instantiated `RootSpace` object.
- `highest_weight` (`list`): The highest weight $\lambda$ defining the representation in Dynkin labels.
- `slanski` (`bool`, optional): If `True`, interprets input weights in the Slansky convention. Defaults to `False`.

**Example Usage:**
```python
from mqtools.liealgebras.lieart import RootSpace, Representation

rep = Representation(RootSpace("A2"), [1, 0])
print("Multiplicity:", rep.weight_multiplicity_dominant((0, 0)))
```
Output:
```
Multiplicity: 0
```

### `_build_G_matrix`
Constructs the symmetric inner product metric $G$ required to evaluate scalar products $(\lambda, \mu)$ across the dominant weight lattice.

**Arguments:**
- `self`: Reference to the `Representation` instance.

**Example Usage:**
```python
from mqtools.liealgebras.lieart import RootSpace, Representation

rep = Representation(RootSpace("G2"), [1, 0])
print(repr(rep.G))
```
Output:
```
array([[2., 3.],
       [3., 6.]])
```

### inner_product
Computes the inner product $\langle w_1, w_2 \rangle$ between two weights $w_1$ and $w_2$ in the Dynkin basis using the metric $G$.

$$
\langle w_1, w_2 \rangle = w_1^T G w_2
$$

**Arguments:**
- `w1` (`tuple` or `list`): The first weight.
- `w2` (`tuple` or `list`): The second weight.

**Example Usage:**
```python
from mqtools.liealgebras.lieart import RootSpace, Representation

rep = Representation(RootSpace("A2"), [1, 0])
print(rep.inner_product([1, 0], [1, 0]))
```
Output:
```
2/3
```

### reflect_to_dominant
Given a weight $w$, it sequentially applies Weyl reflections on coordinates with negative Dynkin labels until the resulting weight lies in the dominant Weyl chamber (i.e., all labels are non-negative).

$$
w \to s_{\alpha_i}(w) \quad \text{for each} \quad w_i < 0
$$

**Arguments:**
- `w` (`tuple` or `list`): The weight vector.

**Example Usage:**
```python
from mqtools.liealgebras.lieart import RootSpace, Representation

rep = Representation(RootSpace("A2"), [1, 0])
print(rep.reflect_to_dominant([-1, 1]))
```
Output:
```
(1, 0)
```

### weight_multiplicity_dominant
Computes the multiplicity $m(\mu)$ of a dominant weight $\mu$ within a representation of highest weight $\lambda$ using Freudenthal's formula:

$$
\left( \langle \lambda + \rho, \lambda + \rho \rangle - \langle \mu + \rho, \mu + \rho \rangle \right) m(\mu) = 2 \sum_{\alpha \in \Phi^+} \sum_{k=1}^\infty m(\mu + k \alpha) \langle \mu + k \alpha, \alpha \rangle
$$
where $\rho$ is the Weyl vector. This is evaluated recursively, reflecting $\mu + k \alpha$ back to the dominant chamber to evaluate $m$.

**Arguments:**
- `dom_w` (`tuple` or `list`): The dominant weight $\mu$.

**Example Usage:**
```python
from mqtools.liealgebras.lieart import RootSpace, Representation

rep = Representation(RootSpace("A2"), [1, 0])
print(rep.weight_multiplicity_dominant((0, 0)))
```
Output:
```
0
```

### generate_full_weight_system
Generates the complete set of weights and their associated multiplicities for the representation. It computes the dominant weights and subsequently generates their full Weyl orbits.

**Arguments:** None

**Example Usage:**
```python
from mqtools.liealgebras.lieart import RootSpace, Representation

rep = Representation(RootSpace("A2"), [1, 0])
print(rep.generate_full_weight_system())
```
Output:
```
[((1, 0), 1), ((-1, 1), 1), ((0, -1), 1)]
```

### generate_orthogonal_weight_system
Maps the full weight system (weights and multiplicities) from the Dynkin basis to the orthogonal basis using the $\Omega$ matrix.

$$
w_{\text{ort}} = w^T \Omega
$$

**Arguments:** None

**Example Usage:**
```python
from mqtools.liealgebras.lieart import RootSpace, Representation

rep = Representation(RootSpace("A2"), [1, 0])
print(rep.generate_orthogonal_weight_system())
```
Output:
```
[((2/3, -1/3, -1/3), 1), ((-1/3, 2/3, -1/3), 1), ((-1/3, -1/3, 2/3), 1)]
```

### canonicalize_algebra
Normalizes isomorphic Lie algebra aliases to their canonical string representation. Automatically handles product algebras by canonicalizing each component natively.

**Arguments:**
- `algebra` (`str`): The algebra identifier to canonicalize.

**Example Usage:**
```python
from mqtools.liealgebras.lieart import canonicalize_algebra

print(canonicalize_algebra("B2 + C2 + D3"))
```
Output:
```
C2 + C2 + A3
```

### parse_algebra
Instantiates a `RootSpace` object given the standard string name of the algebra. Provides a simple handler for `U1`.

**Arguments:**
- `algebra` (`str`): The algebra identifier, e.g., `"A2"`, `"U1"`.

**Example Usage:**
```python
from mqtools.liealgebras.lieart import parse_algebra

print(type(parse_algebra("A2")).__name__)
```
Output:
```
RootSpace
```

### dim_of
Returns the dimension of the specified Lie algebra.

**Arguments:**
- `algebra` (`str`): The algebra identifier.

**Example Usage:**
```python
from mqtools.liealgebras.lieart import dim_of

print(dim_of("A2"))
```
Output:
```
8
```

### rank_of
Returns the rank of the specified Lie algebra or a direct sum of Lie algebras.

**Arguments:**
- `algebra` (`str`): The algebra identifier (e.g., `"A2"` or `"A1 + A1"`).

**Example Usage:**
```python
from mqtools.liealgebras.lieart import rank_of

print(rank_of("A2"))
```
Output:
```
2
```

### find_lie_algebras_by_dimension
Given an integer dimension $d$, this function identifies combinations of semi-simple Lie algebras (and optionally $\mathfrak{u}(1)$ factors) such that their total dimension equals $d$. An optional parameter restricts the total rank to $r$.

**Arguments:**
- `target_dim` (`int`): The target dimension.
- `target_rank` (`int`, default: `None`): The optional target rank.
- `include_u1` (`bool`, default: `False`): Flag to include $\mathfrak{u}(1)$ in the search.

**Example Usage:**
```python
from mqtools.liealgebras.lieart import find_lie_algebras_by_dimension

print(find_lie_algebras_by_dimension(8))
```
Output:
```
['A2']
```

### dynkin_bourbaki_to_slansky
Converts a tuple of Dynkin labels from the standard Bourbaki numbering convention to the Slansky numbering convention. While identical for the classical algebras (A, B, C, D) and F4, the function correctly maps the specific permutations required for the exceptional algebras $E_6$, $E_7$, $E_8$, and $G_2$.

**Arguments:**
- `algebra` (`str`): The algebra identifier (e.g., `"E6"`).
- `highest_weight` (`tuple` or `list`): The Dynkin labels in Bourbaki convention.

**Example Usage:**
```python
from mqtools.liealgebras.lieart import dynkin_bourbaki_to_slansky

print(dynkin_bourbaki_to_slansky("E6", (0, 1, 0, 0, 0, 0)))
```
Output:
```
(0, 0, 0, 0, 0, 1)
```

### dynkin_slansky_to_bourbaki
Converts a tuple of Dynkin labels from the Slansky numbering convention to the standard Bourbaki numbering convention. 

**Arguments:**
- `algebra` (`str`): The algebra identifier (e.g., `"E6"`).
- `highest_weight` (`tuple` or `list`): The Dynkin labels in Slansky convention.

**Example Usage:**
```python
from mqtools.liealgebras.lieart import dynkin_slansky_to_bourbaki

print(dynkin_slansky_to_bourbaki("E6", (0, 0, 0, 0, 0, 1)))
```
Output:
```
(0, 1, 0, 0, 0, 0)
```

### weyl_dimension
Computes the dimension of the irreducible representation specified by a highest weight $\lambda$ via the Weyl dimension formula. The implementation scales the inner products by the diagonal Cartan metric to account for non-simply laced root systems, computing the product over all positive roots natively.

**Arguments:**
- `root_space` (`RootSpace`): An instantiated `RootSpace` object.
- `highest_weight` (`tuple` or `list`): The highest weight $\lambda$ in Dynkin labels.
- `slanski` (`bool`, optional): If `True`, interprets input weights and formats output weights in the Slansky convention. Defaults to `False`.

**Example Usage:**
```python
from mqtools.liealgebras.lieart import RootSpace, weyl_dimension

rs = RootSpace("A2")
print(weyl_dimension(rs, (1, 1)))
```
Output:
```text
8
```

### HighestWeight
The `HighestWeight` class defines an immutable Dynkin weight vector subclassed from Python `tuple`. Each instance represents the highest weight $\lambda = (\lambda_1, \dots, \lambda_r)$ of an irreducible representation, enriched with its canonical LieART/Slansky dimension label and integer dimension.

**Arguments:**
- `weight` (`Sequence[int]`): The integer Dynkin coefficients $(\lambda_1, \dots, \lambda_r)$ of the highest weight vector.
- `name` (`str`, optional): The canonical Slansky nomenclature string (e.g., `"\overline{15}"`, `"16_{s}"`, `"105'"`).
- `dim` (`int`, optional): The representation dimension $\dim(V_\lambda)$.

**Example Usage:**
```python
from mqtools import HighestWeight

w = HighestWeight((2, 1), name="15", dim=15)
print(w)
print(f"Dimension: {w.dim}, Dynkin label: {tuple(w)}")
```
Output:
```text
15: (2, 1)
Dimension: 15, Dynkin label: (2, 1)
```

### RepresentationList
The `RepresentationList` class is a specialized list container housing `HighestWeight` instances returned by dimension-based lattice searches. It preserves standard sequence semantics while exposing dual lookup tables:
\begin{equation}
\text{by\_name}: \text{str} \to \text{HighestWeight}, \qquad \text{by\_weight}: \text{tuple} \to \text{str}.
\end{equation}

**Arguments:**
- `iterable` (`Iterable[HighestWeight]`, optional): An iterable collection of `HighestWeight` instances.

**Attributes:**
- `by_name` (`dict[str, HighestWeight]`): Hash map linking canonical Slansky names to their corresponding `HighestWeight` instances.
- `by_weight` (`dict[tuple[int, ...], str]`): Hash map linking highest weight tuples to their canonical Slansky names.

**Example Usage:**
```python
from mqtools import find_highest_weights_by_dimension

reps = find_highest_weights_by_dimension("A2", target_dim=15)
print(reps)
print(reps.by_name["15"])
print(reps.by_weight[(2, 1)])
```
Output:
```text
[15: (2, 1), \overline{15}: (1, 2), 15': (4, 0), \overline{15}': (0, 4)]
15: (2, 1)
15
```

### find_highest_weights_by_dimension
Finds all highest weights for a given Lie algebra that correspond to a specified representation dimension. It uses a breadth-first search across the highest weight lattice. Since the Weyl dimension formula is strictly monotonically increasing with respect to the addition of any fundamental weight, the search is mathematically guaranteed to safely terminate once the evaluated dimensions exceed `target_dim`. The returned `RepresentationList` annotates each weight vector with its canonical Slansky name via single-pass Casimir invariant ordering and outer-automorphism conjugation.

**Arguments:**
- `algebra` (`str` or `RootSpace`): The Lie algebra string identifier (e.g., `"A2"`) or an instantiated `RootSpace` object.
- `target_dim` (`int`): The target representation dimension to search for.
- `slanski` (`bool`, optional): If `True`, interprets input weights and formats output weights in the Slansky convention. Defaults to `False`.

**Returns:**
- `RepresentationList`: A sequence of `HighestWeight` instances formatted as `name: weight`, providing coordinate indexing, unpacking, and dictionary lookups via `reps.by_name` and `reps.by_weight`.

**Example Usage:**
```python
from mqtools import find_highest_weights_by_dimension

res = find_highest_weights_by_dimension("A2", target_dim=15)
print(res)
for w in res:
    print(f"Name: {w.name:<16} Weight: {tuple(w)} Dimension: {w.dim}")
```
Output:
```text
[15: (2, 1), \overline{15}: (1, 2), 15': (4, 0), \overline{15}': (0, 4)]
Name: 15               Weight: (2, 1) Dimension: 15
Name: \overline{15}    Weight: (1, 2) Dimension: 15
Name: 15'              Weight: (4, 0) Dimension: 15
Name: \overline{15}'   Weight: (0, 4) Dimension: 15
```

### find_name_by_highest_weights
Constructs the standard theoretical physics LaTeX nomenclature (e.g., $\overline{16}_s$, $105'$) for an irreducible representation given its highest weight. It enforces the LieART and Slansky conventions to definitively resolve dimensional degeneracies via complex conjugation mapping and the quadratic Casimir invariant $C_2(\lambda)$.

**Arguments:**
- `algebra` (`Union[str, RootSpace]`): The Lie algebra string (e.g., `"E6"`) or an instantiated `RootSpace`.
- `highest_weight` (`tuple`): The highest weight $\lambda$ in Bourbaki Dynkin labels.

**Returns:**
- `str`: The rigorously formatted LaTeX string specifying the representation.
- `slanski` (`bool`, optional): If `True`, interprets input weights and formats output weights in the Slansky convention. Defaults to `False`.

**Example Usage:**
```python
from mqtools.liealgebras.lieart import RootSpace, find_name_by_highest_weights

rs_d5 = RootSpace("D5")
print(find_name_by_highest_weights(rs_d5, (0, 0, 0, 1, 0)))  # Spinor
print(find_name_by_highest_weights(rs_d5, (0, 0, 0, 0, 1)))  # Conjugate spinor

rs_e6 = RootSpace("E6")
print(find_name_by_highest_weights(rs_e6, (1, 0, 0, 0, 0, 0)))  # Fundamental
print(find_name_by_highest_weights(rs_e6, (0, 0, 0, 0, 0, 1)))  # Conjugate
```
Output:
```text
16_{s}
\overline{16}_{c}
27
\overline{27}
```

### casimir_invariant
Computes the quadratic Casimir invariant $C_2(\lambda)$ for the representation with highest weight $\lambda$. We evaluate the inner product $\frac{1}{2}\langle \lambda, \lambda+2\rho\rangle$ in the Dynkin basis using the Cartan metric $G$.

**Arguments:**
- `root_space` (`RootSpace`): An instantiated `RootSpace` object.
- `highest_weight` (`tuple` or `list`): The highest weight $\lambda$ in Dynkin labels.
- `slanski` (`bool`, optional): If `True`, interprets input weights and formats output weights in the Slansky convention. Defaults to `False`.

**Example Usage:**
```python
from mqtools.liealgebras.lieart import RootSpace, casimir_invariant

rs = RootSpace("A2")
print(casimir_invariant(rs, (1, 0)))
```
Output:
```text
4/3
```

### index_of
Computes the Dynkin index of an irreducible representation, $I = \frac{\dim(\lambda)}{\dim(G)} 2 C_2(\lambda)$.

**Arguments:**
- `root_space` (`RootSpace`): An instantiated `RootSpace` object.
- `highest_weight` (`tuple` or `list`): The highest weight $\lambda$ in Dynkin labels.
- `slanski` (`bool`, optional): If `True`, interprets input weights and formats output weights in the Slansky convention. Defaults to `False`.

**Example Usage:**
```python
from mqtools.liealgebras.lieart import RootSpace, index_of

rs = RootSpace("A2")
print(index_of(rs, (1, 0)))
```
Output:
```text
1
```

### orbit
Generates the complete Weyl orbit of a weight. Iterative application of simple Weyl reflections constructs the set of weights generated by the Weyl group.

**Arguments:**
- `root_space` (`RootSpace`): An instantiated `RootSpace` object.
- `weight` (`tuple` or `list`): The weight in Dynkin labels.
- `slanski` (`bool`, optional): If `True`, interprets input weights and formats output weights in the Slansky convention. Defaults to `False`.

**Example Usage:**
```python
from mqtools.liealgebras.lieart import RootSpace, orbit

rs = RootSpace("A2")
for w in orbit(rs, (1, 0)):
    print(w)
```
Output:
```text
(1, 0)
(0, -1)
(-1, 1)
```

### dim_orbit
Returns the cardinality of the Weyl orbit for a specified weight.

**Arguments:**
- `root_space` (`RootSpace`): An instantiated `RootSpace` object.
- `weight` (`tuple` or `list`): The weight in Dynkin labels.
- `slanski` (`bool`, optional): If `True`, interprets input weights and formats output weights in the Slansky convention. Defaults to `False`.

**Example Usage:**
```python
from mqtools.liealgebras.lieart import RootSpace, dim_orbit

rs = RootSpace("A2")
print(dim_orbit(rs, (1, 0)))
```
Output:
```text
3
```

### lowest_orbit
Constructs the Weyl orbit of the highest weight defining the minimal-dimensional representation. The choice of Dynkin node strictly follows the Bourbaki convention.

**Arguments:**
- `root_space` (`RootSpace`): An instantiated `RootSpace` object.

**Example Usage:**
```python
from mqtools.liealgebras.lieart import RootSpace, lowest_orbit

rs = RootSpace("A2")
for w in lowest_orbit(rs):
    print(w)
```
Output:
```text
(1, 0)
(0, -1)
(-1, 1)
```

### RepSum
The `RepSum` class models a formal sum of irreducible representations of a semi-simple Lie algebra. It maps the highest weight of each irreducible representation to its integer multiplicity via standard dictionary methods. We support scalar multiplication and addition natively. The string formatting provides a strict LaTeX representation.

**Arguments:**
- `root_space` (`RootSpace`): An instantiated `RootSpace` object.
- `*args`, `**kwargs`: Standard dictionary initialization arguments.

**Example Usage:**
```python
from mqtools.liealgebras.lieart import RootSpace, RepSum

rs = RootSpace("A2")
rsum1 = RepSum(rs, {(1, 0): 2, (0, 1): 1})
rsum2 = RepSum(rs, {(1, 0): 1})
print(rsum1 + rsum2)
```
Output:
```text
$[0, 1] \oplus 3 \times [1, 0]$
```

### decompose_product
Computes the Clebsch--Gordan decomposition of a tensor product of two irreducible representations via Klimyk's formula. We shift the full weight system of the first representation by the Weyl vector and the highest weight of the second representation. The algorithm reflects each resulting weight into the dominant Weyl chamber, tracking the parity of the number of reflections to adjust the multiplicity.

$$
V_{\lambda_1} \otimes V_{\lambda_2} = \sum_{w \in \Phi(\lambda_1)} \epsilon(w + \lambda_2 + \rho) V_{\lfloor w + \lambda_2 + \rho \rfloor - \rho}
$$
Here, $\Phi(\lambda_1)$ is the set of weights of $V_{\lambda_1}$, $\rho$ is the Weyl vector, $\epsilon$ encodes the parity of the reflection sequence, and $\lfloor \cdot \rfloor$ denotes the reflection into the dominant chamber.

**Arguments:**
- `rep1` (`Representation`): The first representation.
- `rep2` (`Representation`): The second representation.

**Example Usage:**
```python
from mqtools.liealgebras.lieart import (
    RootSpace,
    Representation,
    decompose_product,
)

rs = RootSpace("A2")
rep1 = Representation(rs, (1, 0))
rep2 = Representation(rs, (0, 1))
print(decompose_product(rep1, rep2))
```
Output:
```text
$[1, 1] \oplus [0, 0]$
```

### decompose_irrep
Branches an irreducible representation of a Lie algebra into a regular subalgebra. We project the full weight system of the representation using the specified projection matrix. The procedure iteratively identifies the highest weight in the projected system and subtracts the full weight system of the corresponding subalgebra representation. This process terminates when the projected weight system is depleted.

**Arguments:**
- `rep` (`Representation`): The irreducible representation.
- `target_root_space` (`RootSpace`): The root space of the regular subalgebra.
- `projection_matrix` (`np.ndarray`): The matrix projecting weights to the subalgebra.

**Example Usage:**
```python
from mqtools.liealgebras.lieart import (
    RootSpace,
    Representation,
    BranchingEngine,
    decompose_irrep,
)

rs_G2 = RootSpace("G2")
rs_A2 = RootSpace("A2")
proj = next(p for a, p in BranchingEngine.get_subalgebras("G2") if a == "A2")
rep = Representation(rs_G2, (1, 0))
print(decompose_irrep(rep, rs_A2, proj))
```
Output:
```text
$[0, 1] \oplus [1, 0] \oplus [0, 0]$
```

### get_conjugate_weight
Computes the highest weight of the conjugate representation $\bar{\lambda}$ corresponding to the irreducible representation defined by the highest weight $\lambda$. The conjugation automorphism is explicitly applied onto the Dynkin labels, operating natively within the Bourbaki convention. Specifically:
- $A_n$: The Dynkin labels are reflected as $\lambda_i \leftrightarrow \lambda_{n-i+1}$.
- $D_{2k+1}$: The spinor nodes are swapped $\lambda_n \leftrightarrow \lambda_{n-1}$.
- $E_6$: The nodes are reflected across the central vertical axis, mapped as $1 \leftrightarrow 6$ and $3 \leftrightarrow 5$.
- $U(1)$: The scalar charge is inverted $\lambda \to -\lambda$.
- $B_n, C_n, D_{2k}, F_4, G_2, E_7, E_8$: The representations are inherently self-conjugate $\bar{\lambda} = \lambda$.

**Arguments:**
- `algebra` (`str`): The algebra identifier.
- `highest_weight` (`tuple`): The highest weight $\lambda$ in Dynkin labels.
- `slansky` (`bool`, optional): If `True`, interprets input weights and formats output weights in the Slansky convention. Defaults to `False`.

**Example Usage:**
```python
from mqtools.liealgebras.lieart import get_conjugate_weight

print(get_conjugate_weight("A2", (1, 0)))
```
Output:
```text
(0, 1)
```

### get_conjugate_irrep
Evaluates the conjugation transformation over a representation structure, serving as the `LieART` equivalent to `Bar` and `ConjugateIrrep`. When operating on a single highest weight tuple, it reduces to `get_conjugate_weight`. When operating on a `RepSum` dictionary, it maps the conjugation automorphism across the entire weight space, translating the keys $\lambda \to \bar{\lambda}$ while preserving the multiplicities.

**Arguments:**
- `algebra` (`str` or `RepSum`): The algebra identifier (or a `RepSum` instance when `rep` is omitted).
- `rep` (`tuple` or `RepSum`, optional): The highest weight $\lambda$ or the formal sum of irreducible representations.
- `slansky` (`bool`, optional): If `True`, interprets input weights and formats output weights in the Slansky convention. Defaults to `False`.

**Example Usage:**
```python
from mqtools.liealgebras.lieart import get_conjugate_irrep

print(get_conjugate_irrep("A2", (1, 0)))
```
Output:
```text
(0, 1)
```

### is_real_irrep
Assesses whether an irreducible representation is real (or pseudo-real) by verifying if it is invariant under the conjugation automorphism $\bar{\lambda} = \lambda$.

**Arguments:**
- `algebra` (`str`): The algebra identifier.
- `highest_weight` (`tuple`): The highest weight $\lambda$ in Dynkin labels.
- `slansky` (`bool`, optional): If `True`, interprets input weights and formats output weights in the Slansky convention. Defaults to `False`.

**Example Usage:**
```python
from mqtools.liealgebras.lieart import is_real_irrep

print(is_real_irrep("A2", (1, 1)))
```
Output:
```text
True
```

### is_complex_irrep
Assesses whether an irreducible representation is complex by verifying if it transforms under the conjugation automorphism $\bar{\lambda} \neq \lambda$.

**Arguments:**
- `algebra` (`str`): The algebra identifier.
- `highest_weight` (`tuple`): The highest weight $\lambda$ in Dynkin labels.
- `slansky` (`bool`, optional): If `True`, interprets input weights and formats output weights in the Slansky convention. Defaults to `False`.

**Example Usage:**
```python
from mqtools.liealgebras.lieart import is_complex_irrep

print(is_complex_irrep("A2", (1, 0)))
```
Output:
```text
True
```

### adjoint_highest_weight
Returns the Dynkin labels of the highest weight of the adjoint representation for a given algebra, strictly adhering to the Bourbaki convention.

**Arguments:**
- `algebra` (`str`): The algebra identifier.

**Example Usage:**
```python
from mqtools.liealgebras.lieart import adjoint_highest_weight

print(adjoint_highest_weight("F4"))
```
Output:
```text
(1, 0, 0, 0)
```

### BranchingEngine
Computes maximal regular and special subalgebras $\mathfrak{h} \subset \mathfrak{g}$ and their corresponding projection matrices.

The projection matrix $P$ maps the weight space of the origin algebra $\mathfrak{g}$ to the target subalgebra $\mathfrak{h}$. For a given representation $R_{\mathfrak{g}}$ with highest weight $\Lambda_{\mathfrak{g}}$, the branching rule decomposes $R_{\mathfrak{g}} = \bigoplus (R_{\mathfrak{h}})$, where the target highest weights $\Lambda_{\mathfrak{h}}$ are evaluated via:

$$
\Lambda_{\mathfrak{h}} = P \cdot \Lambda_{\mathfrak{g}} - \sum k_i \alpha_i^{(\mathfrak{h})}
$$

The `BranchingEngine` natively evaluates both maximal regular subalgebras (via node deletion of the extended Dynkin diagram) and special embeddings (S-subalgebras), translating generalized LieART projection formalisms into the Bourbaki convention.

**Arguments:**
- `algebra` (`str`): The Lie algebra identifier of the origin algebra $\mathfrak{g}$ (e.g., `"G2"`).

**Example Usage:**
```python
from mqtools import BranchingEngine

print(BranchingEngine.get_subalgebras("G2"))
```
Output:
```
[('A2', array([[-1, -2],
       [ 0,  1]])), ('A1 + A1', array([[-1, -2],
       [ 1,  0]])), ('A1 + U1', array([[0, 1],
       [1, 0]])), ('A1 + U1', array([[1, 0],
       [0, 1]]))]
```

### `_ParametrizedSpecialEmbeddings`
Encodes the infinite parameterized families of maximal special embeddings (S-subalgebras) for classical Lie algebras. It generates the topological mapping matrices across families such as $A_{2k} \supset B_k$ and $C_t \supset C_m \oplus D_s$.

#### `generate`
Evaluates the origin classical Lie algebra against mathematical rules for infinite parametrized families of special embeddings. Synthesizes a list of target representations and their Slansky projection matrices, computing symmetric and antisymmetric tensor product decompositions natively.

**Arguments:**
- `algebra` (`str`): The origin classical Lie algebra identifier.

**Example Usage:**
```python
from mqtools.liealgebras.lieart import _ParametrizedSpecialEmbeddings

for alg, proj in _ParametrizedSpecialEmbeddings.generate("A3"):
    print(
        f"{alg}:\
{proj}\
"
    )
```
Output:
```text
C2:
[[1 0 1]
 [0 1 0]]

A1 + A1:
[[1 0 1]
 [1 2 1]]
```

### `_get_bourbaki_to_slansky_matrix`
Constructs the block-diagonal permutation matrix mapping the simple root basis from the Bourbaki convention to the Slansky convention. Essential for recovering proper target alignments after evaluating legacy branching rules.

**Arguments:**
- `algebra` (`str`): The algebra identifier.

**Example Usage:**
```python
from mqtools.liealgebras.lieart import BranchingEngine

print(repr(BranchingEngine._get_bourbaki_to_slansky_matrix("E6")))
```
Output:
```
array([[1, 0, 0, 0, 0, 0],
       [0, 0, 1, 0, 0, 0],
       [0, 0, 0, 1, 0, 0],
       [0, 0, 0, 0, 1, 0],
       [0, 0, 0, 0, 0, 1],
       [0, 1, 0, 0, 0, 0]])
```

### `_get_standard_cartan`
Retrieves the exact integer Cartan matrix corresponding to the specified simple Lie algebra string.

**Arguments:**
- `algebra` (`str`): The simple Lie algebra identifier.

**Example Usage:**
```python
from mqtools.liealgebras.lieart import BranchingEngine

print(repr(BranchingEngine._get_standard_cartan("A2")))
```
Output:
```
array([[ 2, -1],
       [-1,  2]])
```

### `_cartan_to_digraph`
Maps a Cartan matrix to a directed graph. Simple roots map to nodes, and non-zero Cartan matrix elements dictate the integer weights of the directed edges connecting them.

**Arguments:**
- `A` (`np.ndarray`): The Cartan matrix.

**Example Usage:**
```python
from mqtools.liealgebras.lieart import BranchingEngine

G = BranchingEngine._cartan_to_digraph(
    BranchingEngine._get_standard_cartan("B2")
)
print("Nodes:", list(G.nodes))
print("Edges:", [(u, v, d["weight"]) for u, v, d in G.edges(data=True)])
```
Output:
```
Nodes: [0, 1]
Edges: [(0, 1, np.int64(-1)), (1, 0, np.int64(-2))]
```

### `_identify_component`
Topologically matches an unknown Cartan sub-matrix to a standard simple Lie algebra by performing a directed graph isomorphism search. Returns the recognized simple algebra identifier and the precise node permutation required to align their simple roots.

**Arguments:**
- `A_sub` (`np.ndarray`): The isolated Cartan sub-matrix.

**Example Usage:**
```python
import numpy as np
from mqtools.liealgebras.lieart import BranchingEngine

A_sub = np.array([[2, -1, 0], [-1, 2, -1], [0, -1, 2]])
alg_name, perm = BranchingEngine._identify_component(A_sub)
print("Algorithm:", alg_name)
print("Permutation:", perm)
```
Output:
```
Algorithm: A3
Permutation: [0, 1, 2]
```

### `_discover_special_subalgebras`
Extracts maximal special embeddings (S-subalgebras) by evaluating the origin algebra against parameterized infinite classical families and reading sporadic exceptional embeddings directly from `special_embeddings.json`. It translates all extracted Slansky projection matrices natively into the Bourbaki convention.

**Example Usage:**
```python
from mqtools.liealgebras.lieart import BranchingEngine

for alg, proj in BranchingEngine._discover_special_subalgebras("F4"):
    print(
        f"{alg}:\
{proj}\
"
    )
```
Output:
```text
B4:
[[-2 -3 -2 -1]
 [ 1  0  0  0]
 [ 0  1  0  0]
 [ 0  0  1  0]]

A1 + C3:
[[-2 -3 -2 -1]
 [ 0  0  0  1]
 [ 0  0  1  0]
 [ 0  1  0  0]]

A1:
[[22 42 30 16]]

A1 + G2:
[[4 8 6 4]
 [0 1 0 0]
 [1 0 1 0]]
```

### `_get_extended_cartan_and_projection`
Constructs the extended Cartan matrix $A^{(1)}$ for a given simple Lie algebra by adjoining the affine node associated with the adjoint representation's highest weight. It simultaneously computes the canonical projection matrix $P$ that maps the extended root system back to the finite algebra.

**Example Usage:**
```python
from mqtools.liealgebras.lieart import BranchingEngine

A_ext, M_full = BranchingEngine._get_extended_cartan_and_projection("G2")
print("Extended Cartan:\n", A_ext)
print("Projection Matrix P:\n", M_full)
```
Output:
```
Extended Cartan:
 [[ 2  0 -1]
 [ 0  2 -1]
 [-1 -3  2]]
Projection Matrix P:
 [[-1 -2]
 [ 1  0]
 [ 0  1]]
```

### `_discover_regular_subalgebras`
Extracts maximal regular subalgebras $\mathfrak{h} \subset \mathfrak{g}$ by systematically deleting nodes from the extended Dynkin diagram characterized by prime Dynkin labels. It yields the subalgebra identifier and the corresponding Bourbaki projection matrix $P$, resolving the $U(1)$ charge vectors for non-semisimple targets by enforcing Weyl group invariance.

**Example Usage:**
```python
from mqtools.liealgebras.lieart import BranchingEngine

print(BranchingEngine._discover_regular_subalgebras("G2"))
```
Output:
```
[('A2', array([[0, 1],
       [1, 1]])), ('A1 + A1', array([[1, 2],
       [1, 0]])), ('A1 + U1', array([[0, 1],
       [2, 3]]))]
```

### `special_embeddings.json`
The `special_embeddings.json` artifact caches the explicit projection matrices for sporadic special embeddings. The schema maps an origin algebra identifier to a list of target subalgebras and their associated Slansky projection matrices. Reading this dictionary isolates the static topological mappings from the active branching logic. The `_discover_special_subalgebras` parser translates these structures directly into the Bourbaki convention.

### `branching_cache.json`
The `branching_cache.json` artifact serializes the exhaustive classification of regular and special subalgebras $\mathfrak{h} \subset \mathfrak{g}$ across 119 simple Lie algebras. The schema organizes the data as a dictionary keyed by the origin algebra string (e.g., `"E6"`). Each key maps to a list of target subalgebra objects containing two strict attributes: `"target"`, which specifies the target algebra (e.g., `"A2 + G2"`), and `"projection_matrix"`, which encodes the two-dimensional integer or rational Bourbaki projection matrix $P$. This caching architecture bypasses the $O(N^3)$ computational overhead of dynamic Dynkin topology pseudo-inversion and permutation matching.

**Example Usage:**
```python
import json

with open("mqtools/algebra/branching_cache.json", "r") as f:
    cache = json.load(f)
print(f"Keys in cache: {len(cache.keys())}")
print(f"G2 cached targets: {[t['target'] for t in cache.get('G2', [])]}")
```
Output:
```
Keys in cache: 119
G2 cached targets: ['A2', 'A1 + A1', 'A1 + U1']
```

### `projection_matrix`
Computes or retrieves the linear projection matrix $P$ mapping the weight space of the origin algebra $\mathfrak{g}$ to the weight space of the target subalgebra $\mathfrak{h}$.

The returned projection matrix is strictly expressed in the Bourbaki convention. It evaluates branchings via `BranchingEngine.get_subalgebras()`, which hits a high-speed JSON cache for ranks $\le 30$. If the origin is uncached, it dynamically generates the maximal embeddings by deleting nodes from the extended Dynkin diagram (regular subalgebras) or applying parameterized matrix rules (special S-subalgebras).

The function acts invariantly under permutations of the target's direct product components. The target subalgebra may be provided either as a string sum (e.g., `"A1 + A5"`) or a list of components (e.g., `["A5", "A1"]`). The resulting matrix rows are automatically permuted to guarantee precise alignment with the user's requested component ordering.

**Arguments:**
- `source_algebra` (`str`): The origin Lie algebra $\mathfrak{g}$ (e.g., `"E6"`).
- `target_algebra` (`Union[str, list]`): The target maximal subalgebra $\mathfrak{h}$ (e.g., `"A1 + A5"` or `["A5", "A1"]`).
- `embedding_type` (`str`, optional): Selects the embedding type, taking `"R"` for regular or `"S"` for special embeddings.
- `embedding_index` (`int`, optional): Selects the specific embedding branch when multiple inequivalent mappings exist to the same target algebra. Defaults to `0`.

**Example Usage:**
```python
from mqtools import projection_matrix

print("Projection Matrix for E6 -> A1 + A5")
P1 = projection_matrix("E6", "A1 + A5")
print(P1)

print("\nProjection Matrix for E6 -> A5 + A1 (Permuted rows)")
P2 = projection_matrix("E6", ["A5", "A1"])
print(P2)
```
Output:
```text
Projection Matrix for E6 -> A1 + A5
[[1 2 2 3 2 1]
 [1 0 0 0 0 0]
 [0 0 1 0 0 0]
 [0 0 0 1 0 0]
 [0 0 0 0 1 0]
 [0 0 0 0 0 1]]

Projection Matrix for E6 -> A5 + A1 (Permuted rows)
[[1 0 0 0 0 0]
 [0 0 1 0 0 0]
 [0 0 0 1 0 0]
 [0 0 0 0 1 0]
 [0 0 0 0 0 1]
 [1 2 2 3 2 1]]
```

### decompose_representation
Computes the branching rule of an irreducible representation of a Lie algebra $\mathfrak{g}$ into representations of a regular or special maximal subalgebra $\mathfrak{h}$ via the peeling algorithm.

Given a highest weight $\Lambda_{\mathfrak{g}}$, the algorithm evaluates the full weight system of the representation by computing Weyl orbits and Freudenthal multiplicities. A projection matrix $P$ maps every origin weight $w$ to a projected weight $P w$ in the weight space of $\mathfrak{h}$. 

Isolating the direct sum components of $\mathfrak{h}$ requires iteratively identifying the highest weight in the projected pool, generating its full target weight system, and subtracting these weights with their multiplicities from the pool until exhaustion. The procedure returns a dictionary mapping the highest weights of the extracted $\mathfrak{h}$-representations to their multiplicities. For product subalgebras $\mathfrak{h}_1 \oplus \mathfrak{h}_2$, the keys are partitioned into nested tuples corresponding to each semisimple factor. Any $U(1)$ factors are explicitly separated as 1-tuples representing the $U(1)$ charge.

Setting `slanski=True` interprets the input highest weight and formats the output Dynkin labels according to the Slansky numbering convention. All internal algebraic evaluations strictly adhere to the Bourbaki convention.

**Arguments:**
- `source_algebra` (`str`): The string representation of the origin algebra $\mathfrak{g}$.
- `target_algebra` (`str`): The string representation of the target maximal subalgebra $\mathfrak{h}$.
- `dynkin_label` (`tuple`): The highest weight $\Lambda_{\mathfrak{g}}$ of the irreducible representation.
- `slanski` (`bool`, optional): If True, interprets and formats Dynkin labels in the Slansky convention. Defaults to False.
- `embedding_type` (`str`, optional): Selects the embedding type, taking `"R"` for regular or `"S"` for special embeddings.
- `embedding_index` (`int`, optional): Selects the specific embedding branch when multiple inequivalent mappings exist to the same target algebra. Defaults to `0`.

**Returns:**
- `dict`: A dictionary mapping the extracted target representations to their integer multiplicities.

**Example Usage:**
```python
from mqtools import decompose_representation

print("F4 -> A2 + A2 (Bourbaki Convention)")
print(decompose_representation("F4", "A2 + A2", (1, 0, 0, 0)))

print("\nF4 -> A2 + A2 (Slansky Convention)")
print(decompose_representation("F4", "A2 + A2", (1, 0, 0, 0), slanski=True))

print("\nE7 -> E6 + U1 (Bourbaki Convention)")
print(decompose_representation("E7", "E6 + U1", (0, 0, 0, 0, 0, 0, 1)))

print("\nE7 -> E6 + U1 (Slansky Convention)")
print(
    decompose_representation(
        "E7", "E6 + U1", (0, 0, 0, 0, 0, 1, 0), slanski=True
    )
)
```
Output:
```text
F4 -> A2 + A2 (Bourbaki Convention)
{((1, 0), (0, 2)): 1, ((0, 1), (2, 0)): 1, ((1, 1), (0, 0)): 1, ((0, 0), (1, 1)): 1}

F4 -> A2 + A2 (Slansky Convention)
{((1, 0), (0, 2)): 1, ((0, 1), (2, 0)): 1, ((1, 1), (0, 0)): 1, ((0, 0), (1, 1)): 1}

E7 -> E6 + U1 (Bourbaki Convention)
{((0, 0, 0, 0, 0, 1), (1,)): 1, ((1, 0, 0, 0, 0, 0), (-1,)): 1, ((0, 0, 0, 0, 0, 0), (3,)): 1, ((0, 0, 0, 0, 0, 0), (-3,)): 1}

E7 -> E6 + U1 (Slansky Convention)
{((0, 0, 0, 0, 1, 0), (1,)): 1, ((1, 0, 0, 0, 0, 0), (-1,)): 1, ((0, 0, 0, 0, 0, 0), (3,)): 1, ((0, 0, 0, 0, 0, 0), (-3,)): 1}
```