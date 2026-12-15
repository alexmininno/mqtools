# Reference: Lie Algebras, Representations & Global Groups

In this reference, we document 73 of the 87 public symbols in `mqtools.liealgebras`, all of which are re-exported at the top level of `mqtools`. Let us outline how these modules fit together. Sections 1 and 2 construct finite root systems and Cartan metrics together with dominant weight lattices, computing inner weight multiplicities from Freudenthal's recursion formula while decomposing Clebsch--Gordan tensor products through the Brauer--Klimyk reflection sum. In Sections 3 and 4, maximal regular and special subalgebra embeddings provide integer weight-projection matrices (chaining multi-step embeddings whenever a target subalgebra is non-maximal) that decompose Weyl characters and identify global symmetry algebras from graded Hilbert series. Discrete and global group structures follow in the second half. Sections 5 and 6 classify finite-order Kac automorphisms on twisted affine diagrams $\mathfrak{g}^{(\ell)}$ and lift untwisted diagram subgroups to Carter's Chevalley basis, while also computing Smith-normal-form universal-cover centers and degree-2 Stiefel--Whitney lifting obstructions. The remaining 14 symbols of the subpackage consist of 13 nilpotent-orbit routines in [Reference: Nilpotent Orbits](nilpotent_orbits.md) together with [`haar_measure`](hilbert_series.md#mqtools.haar_measure).

For step-by-step derivations and figures, see Guides [8](../guides/08_lie_algebras_and_reps.md)--[10](../guides/10_global_symmetries_and_hwg.md) on representations and characters together with Guides [14](../guides/14_twisted_affine_algebras.md) and [15](../guides/15_global_lie_groups.md) on affine automorphisms and global Lie groups.

---

## 1. Root Systems, Cartan Data & Weyl Orbits

<a id="mqtools.RootSpace"></a><a id="mqtools.RootSpace.affine_cartan_matrix"></a>

### 1.1 `RootSpace`

```python
class mqtools.RootSpace(
    algebra: RootSpace | str,
    slansky: bool | None = None,
)
```

`RootSpace` constructs root systems and Weyl reflections for simple or reductive complex Lie algebras $\mathfrak{g} = \bigoplus_k \mathfrak{g}_k \oplus \mathfrak{u}(1)^m$, where the Cartan matrix is defined as

$$
A_{ij} = \langle \alpha_i, \alpha_j^\vee \rangle = \frac{2(\alpha_i, \alpha_j)}{(\alpha_j, \alpha_j)} \, .
$$

Here, $\alpha_j^\vee$ denotes the $j$-th simple coroot. Weights and roots are stored in Bourbaki simple-root numbering by default (`slansky=False`), whereas setting `slansky=True` permutes Dynkin coordinates on $E_6$--$E_8$ and $G_2$ to match the physics tables of Slansky. Abelian $\mathfrak{u}(1)$ summands, on the other hand, contribute zero rows and zero columns to the Cartan matrix and leave the positive root set unchanged.

##### Parameters

- **`algebra`** (`RootSpace | str`): Cartan--Killing or physics Lie algebra string (`"A3"`, `"SO(10)"`, `"E6"`, `"A2 + A1 + U1"`) or an existing `RootSpace` object.
- **`slansky`** (`bool | None`, default `None`): Simple-root numbering choice (`Phys. Rept. 79 (1981)` vs. Bourbaki). Inherits `algebra.slansky` when `algebra` is a `RootSpace` and `slansky` is `None`, and defaults to `False` for strings.

#### 1.1.1 Key Attributes & Methods

| Attribute / Method | Type / Signature | Description |
| :--- | :--- | :--- |
| `algebra` / `algebra_id` | `str` | Standard Cartan--Killing string (`"A3"`, `"E6"`, `"A2 + A1 + U1"`) |
| `slansky` | `bool` | Active simple-root numbering convention (`False` for Bourbaki, `True` for Slansky) |
| `rank` | `int` | Total Cartan rank $r = \mathrm{rk}(\mathfrak{g})$ |
| `dim` / `dimension` | `int` | Total adjoint dimension $\dim(\mathfrak{g}) = r + \lvert \Phi \rvert$ |
| `coxeter_number` | `int` | Coxeter number $h(\mathfrak{g})$ on simple Lie algebras |
| `dual_coxeter_number` | `int` | Dual Coxeter number $h^\vee(\mathfrak{g})$ on simple Lie algebras |
| `cartan_matrix` | `numpy.ndarray` | $r \times r$ Cartan matrix $A_{ij} = \langle \alpha_i, \alpha_j^\vee \rangle$ |
| `cartan_matrix_inv` | `numpy.ndarray` | $r \times r$ floating-point inverse (or Moore--Penrose pseudoinverse) of `cartan_matrix` |
| `D_int` | `numpy.ndarray` | Integer symmetrizing diagonal scaling short roots to $(\alpha_{\text{short}}, \alpha_{\text{short}}) = 2$ |
| `omega_matrix` / `get_omega_matrix()` | `sympy.Matrix` | Fundamental-weight metric matrix $\Omega$ mapping Dynkin labels to an orthogonal basis |
| `orthogonal_simple_roots` / `get_orthogonal_simple_roots()` | `sympy.Matrix` | Matrix whose rows are the simple roots in a Euclidean orthogonal basis |
| `orthogonal_positive_roots` / `get_orthogonal_positive_roots()` | `list[tuple[sympy.Expr, ...]]` | Positive root vectors expressed in the Euclidean orthogonal basis |
| `simple_roots` | `list[tuple[int, ...]]` | Simple roots $\alpha_1, \dots, \alpha_r$ in Dynkin ($\omega$) coordinates |
| `positive_roots` / `get_positive_roots_dynkin()` | `list[tuple[int, ...]]` | Positive roots $\Phi^+$ in Dynkin ($\omega$) coordinates |
| `get_positive_roots_simple()` | `get_positive_roots_simple() -> list[tuple[int, ...]]` | Positive roots $\Phi^+$ in the simple-root ($\alpha$) basis |
| `highest_root` | `tuple[int, ...]` | Highest root $\theta$ in Dynkin coordinates (adjoint highest weight) |
| `highest_root_simple` | `tuple[int, ...]` | Highest root $\theta = \sum_{i=1}^r a_i \alpha_i$ in the simple-root ($\alpha$) basis |
| `weyl_reflect(weight, i, slansky=None)` | `weyl_reflect(...) -> tuple[int, ...]` | Apply the $i$-th simple Weyl reflection $w - w_i A_{i,:}$ (`0 <= i < rank`) |
| `dominant_weight_system(highest_weight, slansky=None)` | `dominant_weight_system(...) -> list[tuple[int, ...]]` | Dominant weights $\mu \in P^+(\Lambda)$ bounded by `highest_weight` |
| `to_alpha_basis(weight, slansky=None)` | `to_alpha_basis(...) -> tuple` | Convert a Dynkin ($\omega$-basis) weight into simple-root ($\alpha$-basis) coordinates |
| `to_omega_basis(root, slansky=None)` | `to_omega_basis(...) -> tuple` | Convert an $\alpha$-basis vector into Dynkin ($\omega$-basis) coordinates |
| `affine_cartan_matrix(twist=1)` | `affine_cartan_matrix(twist: int = 1) -> numpy.ndarray` | Generalized Cartan matrix $\widetilde{A}^{(\ell)}$ of $\mathfrak{g}^{(\ell)}$ for $\ell \in \{1, 2, 3\}$ |
| `kac_marks(*, twist=1, dual=False, include_affine=True)` | `kac_marks(...) -> tuple[int, ...]` | Coprime Kac marks $(a_0, \dots, a_m)$ or dual comarks $(a_0^\vee, \dots, a_m^\vee)$ |
| `orbit(weight, slansky=None)` | `orbit(weight, slansky=None) -> list[tuple[int, ...]]` | Complete Weyl orbit $\mathcal{W} \cdot \lambda$ in descending lexicographic order |
| `dim_orbit(weight, slansky=None)` | `dim_orbit(weight, slansky=None) -> int` | Cardinality $\lvert \mathcal{W} \cdot \lambda \rvert$ of the Weyl orbit |
| `lowest_orbit(weight=None, slansky=None)` | `lowest_orbit(weight=None, slansky=None) -> list` | Weyl orbit of the minimal representation (or `weight`) in descending lexicographic order |
| `irrep(spec, slansky=None)` / `representation(spec, slansky=None)` | `irrep(spec, slansky=None) -> Representation` | Construct an irreducible [`Representation`](#mqtools.Representation) on `self` |
| `subalgebras(include_types=None)` | `subalgebras(...) -> list[dict]` | Maximal subalgebra dictionaries of `self` |
| `projection_matrix(target_algebra, embedding_index=0, embedding_type=None, return_all=False, slansky=None)` | `projection_matrix(...) -> numpy.ndarray \| list[numpy.ndarray]` | Weight-projection matrix $P$ from `self` to `target_algebra` |
| `decompose_irrep(target_algebra, highest_weight, embedding_type=None, embedding_index=0, slansky=None)` | `decompose_irrep(...) -> RepSum` | Branch a representation of `self` into `target_algebra` |
| `center()` | `center() -> LieGroupCenter` | Universal-cover center [`LieGroupCenter`](#mqtools.LieGroupCenter) of `self` |
| `global_forms(*, up_to_isomorphism=False)` | `global_forms(...) -> list[GlobalLieGroup]` | Connected compact [`GlobalLieGroup`](#mqtools.GlobalLieGroup) forms of `self` |
| `kac_automorphisms(order, **kwargs)` | `kac_automorphisms(order, **kwargs) -> list[KacAutomorphism]` | Classify finite-order [`KacAutomorphism`](#mqtools.KacAutomorphism) classes of `self` |
| `canonical_automorphism_lift(*, allow_factor_permutations=True)` | `canonical_automorphism_lift(...) -> AffineDiagramHomomorphism` | Carter's Chevalley lift [`AffineDiagramHomomorphism`](#mqtools.AffineDiagramHomomorphism) on `self` |
| `plot_dynkin(...)` | `plot_dynkin(**kwargs) -> Figure \| None` | Plot the finite or affine Dynkin diagram of `self` |
| `plot_roots(...)` | `plot_roots(**kwargs) -> Figure \| None` | Plot the 2D Euclidean or Coxeter-plane root projection of `self` |

```python
import mqtools as mq

rs = mq.RootSpace("E6")
print(
    rs.algebra, rs.rank, rs.dimension, len(rs.positive_roots), rs.highest_root
)
print(rs.affine_cartan_matrix(twist=2).shape)
```

```text
E6 6 78 36 (0, 1, 0, 0, 0, 0)
(5, 5)
```

---

<a id="mqtools.parse_algebra"></a>

### 1.2 `parse_algebra`

```python
mqtools.parse_algebra(
    algebra: str | RootSpace,
    slansky: bool | None = None,
) -> RootSpace
```

`parse_algebra` constructs or converts a [`RootSpace`](#mqtools.RootSpace) from any Cartan--Killing label, physics Lie group name (`"SU(4)"`, `"SO(10)"`, `"USp(6)"`, `"Sp(6)"`, `"U(3)"`), or direct-sum string.

##### Parameters

- **`algebra`** (`str | RootSpace`): Lie algebra string or existing [`RootSpace`](#mqtools.RootSpace) object.
- **`slansky`** (`bool | None`, default `None`): Simple-root numbering choice (inheriting `algebra.slansky` when `algebra` is a `RootSpace` and `slansky` is `None`).

##### Returns

- **`RootSpace`**: `RootSpace` object for `algebra`.

```python
import mqtools as mq

rs = mq.parse_algebra("SO(10) + U(1)")
print(rs.algebra, rs.rank, rs.dimension)
```

```text
D5 + U1 6 46
```

---

<a id="mqtools.canonicalize_algebra"></a>

### 1.3 `canonicalize_algebra`

```python
mqtools.canonicalize_algebra(
    algebra: str | Any,
) -> str
```

`canonicalize_algebra` converts Lie algebra labels into standard Cartan--Killing strings. In particular, it expands $\mathfrak{u}(N) \cong A_{N-1} \oplus \mathfrak{u}(1)$ and normalizes low-rank coincidences such as $B_1 \cong C_1 \to A_1$ and $D_1 \to \mathrm{U}_1$, whereas `"D2"` and `"D3"` remain distinct (raising `ValueError` on unknown inputs).

##### Parameters

- **`algebra`** (`str | Any`): Lie algebra or physics group label, direct sum separated by `"+"`, `"x"`, `r"\oplus"`, or `r"\times"`, sequence of component labels, or [`RootSpace`](#mqtools.RootSpace).

##### Returns

- **`str`**: Standard Cartan--Killing string (for instance `"A3"`, `"B3"`, `"C3"`, or `"A2 + U1"`).

```python
import mqtools as mq

specs = ["SU(4)", "SO(7)", "USp(6)", "U(3)"]
print([mq.canonicalize_algebra(s) for s in specs])
```

```text
['A3', 'B3', 'C3', 'A2 + U1']
```

---

<a id="mqtools.rank_of"></a>

### 1.4 `rank_of`

```python
mqtools.rank_of(
    algebra: str | Any,
) -> int
```

`rank_of` computes the total Cartan rank $r = \mathrm{rk}(\mathfrak{g}) = \sum_a \mathrm{rk}(\mathfrak{g}_a) + m$ of a simple, semisimple, or reductive Lie algebra $\mathfrak{g} = \bigoplus_a \mathfrak{g}_a \oplus \mathfrak{u}(1)^m$.

##### Parameters

- **`algebra`** (`str | Any`): Lie algebra label, direct-sum string, sequence of component strings, or [`RootSpace`](#mqtools.RootSpace).

##### Returns

- **`int`**: Non-negative integer Cartan rank $\mathrm{rk}(\mathfrak{g})$.

```python
import mqtools as mq

print(mq.rank_of("E8"), mq.rank_of("SU(4) + USp(4) + U(1)"))
```

```text
8 6
```

---

<a id="mqtools.dim_of"></a>

### 1.5 `dim_of`

```python
mqtools.dim_of(
    algebra: str | Any,
) -> int
```

`dim_of` computes the adjoint dimension $\dim(\mathfrak{g}) = \mathrm{rk}(\mathfrak{g}) + \lvert \Phi(\mathfrak{g}) \rvert$ of a simple, semisimple, or reductive Lie algebra.

##### Parameters

- **`algebra`** (`str | Any`): Lie algebra label, direct-sum string, sequence of component strings, or [`RootSpace`](#mqtools.RootSpace).

##### Returns

- **`int`**: Total complex Lie algebra dimension $\dim(\mathfrak{g})$.

```python
import mqtools as mq

print(mq.dim_of("E6"), mq.dim_of("A2 + A1 + U1"))
```

```text
78 12
```

---

<a id="mqtools.dimension_of"></a>

### 1.6 `dimension_of`

```python
mqtools.dimension_of(
    algebra: str | Any,
) -> int
```

`dimension_of` is an alias for [`dim_of`](#mqtools.dim_of) returning the total adjoint dimension $\dim(\mathfrak{g})$ of `algebra`.

##### Parameters

- **`algebra`** (`str | Any`): Lie algebra label, direct-sum string, sequence of component strings, or [`RootSpace`](#mqtools.RootSpace).

##### Returns

- **`int`**: Total Lie algebra dimension $\dim(\mathfrak{g})$.

```python
import mqtools as mq

print(mq.dimension_of("F4"), mq.dimension_of("SO(8)"))
```

```text
52 28
```

---

<a id="mqtools.coxeter_number"></a>

### 1.7 `coxeter_number`

```python
mqtools.coxeter_number(
    algebra: str | Any,
) -> int
```

`coxeter_number` returns the Coxeter number $h(\mathfrak{g}) = \sum_{i=0}^r a_i = 1 + \sum_{i=1}^r a_i$ of a simple Lie algebra $\mathfrak{g}$, equal to the order of a regular Coxeter element in the Weyl group $\mathcal{W}(\mathfrak{g})$.

##### Parameters

- **`algebra`** (`str | Any`): Simple Lie algebra string or [`RootSpace`](#mqtools.RootSpace).

##### Returns

- **`int`**: Coxeter number $h(\mathfrak{g})$.

```python
import mqtools as mq

print([(g, mq.coxeter_number(g)) for g in ("B3", "C3", "G2", "E8")])
```

```text
[('B3', 6), ('C3', 6), ('G2', 6), ('E8', 30)]
```

---

<a id="mqtools.dual_coxeter_number"></a>

### 1.8 `dual_coxeter_number`

```python
mqtools.dual_coxeter_number(
    algebra: str | Any,
) -> int
```

`dual_coxeter_number` returns the dual Coxeter number $h^\vee(\mathfrak{g}) = \sum_{i=0}^r a_i^\vee = 1 + \sum_{i=1}^r a_i^\vee$ of a simple Lie algebra $\mathfrak{g}$, which governs one-loop beta functions and fixes the long-root-normalized adjoint Dynkin index $l(\mathrm{adj}) = 2h^\vee(\mathfrak{g})$.

##### Parameters

- **`algebra`** (`str | Any`): Simple Lie algebra string or [`RootSpace`](#mqtools.RootSpace).

##### Returns

- **`int`**: Dual Coxeter number $h^\vee(\mathfrak{g})$.

```python
import mqtools as mq

print([(g, mq.dual_coxeter_number(g)) for g in ("B3", "C3", "G2", "E8")])
```

```text
[('B3', 5), ('C3', 4), ('G2', 4), ('E8', 30)]
```

---

<a id="mqtools.kac_marks"></a>

### 1.9 `kac_marks`

```python
mqtools.kac_marks(
    algebra: str | Any,
    *,
    twist: int | None = None,
    dual: bool = False,
    include_affine: bool = True,
    slansky: bool | None = None,
) -> tuple[int, ...]
```

`kac_marks` returns the coprime positive integer Kac marks $\mathbf{a} = (a_0, \dots, a_m)$ or dual Kac comarks $\mathbf{a}^\vee = (a_0^\vee, \dots, a_m^\vee)$ spanning the nullspaces of the generalized Cartan matrix $\widetilde{A}^{(\ell)}$ of $\mathfrak{g}^{(\ell)}$, which satisfy

$$
\sum_{i=0}^m a_i \widetilde{A}_{ij}^{(\ell)} = 0 \, , \qquad \sum_{j=0}^m \widetilde{A}_{ij}^{(\ell)} a_j^\vee = 0 \, ,
$$

where node `0` is normalized so that $a_0 = 1$, and deleting node `0` from the extended diagram leaves the outer fixed-point subalgebra $\mathfrak{g}^\vartheta$. On $A_{2k}^{(2)}$ ($k \ge 1$), however, imposing $a_0 = 1$ fixes the mark and comark vectors to $\mathbf{a} = (1, 2, \dots, 2)$ and $\mathbf{a}^\vee = (2, \dots, 2, 1)$ with $\mathfrak{g}^\vartheta = B_k$, reversing nodes $0 \leftrightarrow k$ relative to Table Aff 2 of Kac.

##### Parameters

- **`algebra`** (`str | Any`): Simple Lie algebra or affine Kac--Moody string (`"E6"`, `"E6^(2)"`, `"D4^(3)"`, `"SU(6)"`) or [`RootSpace`](#mqtools.RootSpace).
- **`twist`** (`int | None`, default `None`): Kac--Moody twist order $\ell \in \{1, 2, 3\}$; inferred from `"^(ell)"` on `algebra` when `None` (defaulting to `1`).
- **`dual`** (`bool`, default `False`): When `True`, returns dual comarks $(a_0^\vee, \dots, a_m^\vee)$ instead of marks $(a_0, \dots, a_m)$.
- **`include_affine`** (`bool`, default `True`): When `True`, prepends $a_0$ (or $a_0^\vee$) at index `0`; when `False`, returns finite node labels `(a_1, ..., a_m)`.
- **`slansky`** (`bool | None`, default `None`): Orders untwisted ($\ell = 1$) finite nodes in the Slansky convention when `True`.

##### Returns

- **`tuple[int, ...]`**: Tuple of Kac marks or dual Kac comarks.

```python
import mqtools as mq

print("E6^(1) marks  :", mq.kac_marks("E6"))
print("E6^(2) marks  :", mq.kac_marks("E6", twist=2))
print("E6^(2) comarks:", mq.kac_marks("E6", twist=2, dual=True))
```

```text
E6^(1) marks  : (1, 1, 2, 2, 3, 2, 1)
E6^(2) marks  : (1, 2, 3, 2, 1)
E6^(2) comarks: (1, 2, 3, 4, 2)
```

---

<a id="mqtools.affine_marks"></a>

### 1.10 `affine_marks`

```python
mqtools.affine_marks(
    algebra: str | Any,
    *,
    twist: int | None = None,
    dual: bool = False,
    include_affine: bool = True,
    slansky: bool | None = None,
) -> tuple[int, ...]
```

`affine_marks` is an alias for [`kac_marks`](#mqtools.kac_marks) returning the Kac marks $(a_0, \dots, a_m)$ or dual comarks $(a_0^\vee, \dots, a_m^\vee)$ of the affine Kac--Moody algebra $\mathfrak{g}^{(\ell)}$.

##### Parameters

- **`algebra`** (`str | Any`): Simple Lie algebra label or [`RootSpace`](#mqtools.RootSpace).
- **`twist`** (`int | None`, default `None`): Kac--Moody twist order $\ell \in \{1, 2, 3\}$ (or `None` to infer from `algebra`).
- **`dual`** (`bool`, default `False`): Return dual Kac comarks when `True`.
- **`include_affine`** (`bool`, default `True`): Include the affine extension node `0` at index `0` when `True`.
- **`slansky`** (`bool | None`, default `None`): Use Slansky finite-node ordering for $\ell = 1$ when `True`.

##### Returns

- **`tuple[int, ...]`**: Coprime Kac marks or dual comarks.

```python
import mqtools as mq

print("F4^(1) marks  :", mq.affine_marks("F4"))
print("F4^(1) comarks:", mq.affine_marks("F4", dual=True))
```

```text
F4^(1) marks  : (1, 2, 3, 4, 2)
F4^(1) comarks: (1, 2, 3, 2, 1)
```

---

<a id="mqtools.valid_affine_twists"></a>

### 1.11 `valid_affine_twists`

```python
mqtools.valid_affine_twists(
    algebra: str | Any,
) -> tuple[int, ...]
```

`valid_affine_twists` returns the sorted tuple of admissible Kac--Moody twist orders $\ell \in \{1, 2, 3\}$ supported by a simple Lie algebra $\mathfrak{g}$, namely `(1, 2, 3)` for $D_4$, `(1, 2)` for $A_{r \ge 2}$, $D_3$, $D_{r \ge 5}$, and $E_6$, and `(1,)` for all remaining simple types.

##### Parameters

- **`algebra`** (`str | Any`): Simple Lie algebra string or [`RootSpace`](#mqtools.RootSpace).

##### Returns

- **`tuple[int, ...]`**: Admissible twist orders in `{1, 2, 3}`.

```python
import mqtools as mq

print({g: mq.valid_affine_twists(g) for g in ("A3", "B3", "D4", "E6")})
```

```text
{'A3': (1, 2), 'B3': (1,), 'D4': (1, 2, 3), 'E6': (1, 2)}
```

---

<a id="mqtools.orbit"></a>

### 1.12 `orbit`

```python
mqtools.orbit(
    root_space: RootSpace | str,
    weight: tuple | list,
    slansky: bool | None = None,
) -> list
```

`orbit` generates the full Weyl group orbit $\mathcal{W} \cdot \lambda$ of `weight` in Dynkin ($\omega$) coordinates by breadth-first application of simple Weyl reflections $s_i(\mu) = \mu - \mu_i A_{i,:}$, returning the distinct weights in descending lexicographic order.

##### Parameters

- **`root_space`** (`RootSpace | str`): Target [`RootSpace`](#mqtools.RootSpace) or Lie algebra string.
- **`weight`** (`tuple | list`): Weight vector in Dynkin coordinates (or representation label).
- **`slansky`** (`bool | None`, default `None`): Interpret `weight` and format returned tuples in Slansky ordering when `True` (inheriting `root_space.slansky` when `None`).

##### Returns

- **`list[tuple[int, ...]]`**: Weight tuples in $\mathcal{W} \cdot \lambda$ in descending lexicographic order.

```python
import mqtools as mq

print(mq.orbit("A2", (1, 0)))
```

```text
[(1, 0), (0, -1), (-1, 1)]
```

---

<a id="mqtools.dim_orbit"></a>

### 1.13 `dim_orbit`

```python
mqtools.dim_orbit(
    root_space: RootSpace | str,
    weight: tuple | list,
    slansky: bool | None = None,
) -> int
```

`dim_orbit` returns the cardinality $\lvert \mathcal{W} \cdot \lambda \rvert = \lvert \mathcal{W} \rvert / \lvert \mathrm{Stab}_{\mathcal{W}}(\lambda) \rvert$ of the Weyl orbit generated by `weight`.

##### Parameters

- **`root_space`** (`RootSpace | str`): Target [`RootSpace`](#mqtools.RootSpace) or Lie algebra string.
- **`weight`** (`tuple | list`): Weight vector in Dynkin coordinates (or representation label).
- **`slansky`** (`bool | None`, default `None`): Interpret `weight` in Slansky ordering when `True` (inheriting `root_space.slansky` when `None`).

##### Returns

- **`int`**: Number of distinct weights in $\mathcal{W} \cdot \lambda$.

```python
import mqtools as mq

print(
    mq.dim_orbit("E6", (1, 0, 0, 0, 0, 0)),
    mq.dim_orbit("E6", (0, 1, 0, 0, 0, 0)),
)
```

```text
27 72
```

---

<a id="mqtools.lowest_orbit"></a>

### 1.14 `lowest_orbit`

```python
mqtools.lowest_orbit(
    root_space: RootSpace | str,
    weight: tuple | list | str | int | None = None,
    slansky: bool | None = None,
) -> list
```

`lowest_orbit` constructs the smallest non-trivial Weyl orbit when `weight=None` ($\omega_1$ on $A_n, B_{n \ge 3}, C_n, D_{n \ge 4}, E_6, G_2, D_2$, $\omega_2$ on $B_2, D_3$, and $\omega_r$ on $E_7, E_8, F_4$ in Bourbaki numbering), or calls [`orbit`](#mqtools.orbit) when `weight` is given.

##### Parameters

- **`root_space`** (`RootSpace | str`): Target [`RootSpace`](#mqtools.RootSpace) or Lie algebra string.
- **`weight`** (`tuple | list | str | int | None`, default `None`): Weight vector or representation label, or `None` for the minimal orbit.
- **`slansky`** (`bool | None`, default `None`): Return weights in Slansky node ordering when `True` (inheriting `root_space.slansky` when `None`).

##### Returns

- **`list[tuple[int, ...]]`**: Weight tuples of the minimal Weyl orbit in descending lexicographic order.

```python
import mqtools as mq

orb = mq.lowest_orbit("G2")
print(len(orb), orb[:3])
```

```text
6 [(2, -1), (1, 0), (1, -1)]
```

---

<a id="mqtools.dynkin_bourbaki_to_slansky"></a>

### 1.15 `dynkin_bourbaki_to_slansky`

```python
mqtools.dynkin_bourbaki_to_slansky(
    algebra: str | Any,
    highest_weight: tuple | list,
) -> tuple
```

`dynkin_bourbaki_to_slansky` converts a Dynkin label tuple from Bourbaki numbering into the Slansky convention (`Phys. Rept. 79 (1981)`), applying the root-index permutations on $E_6, E_7, E_8$, and $G_2$ while leaving $A_n, B_n, C_n, D_n$, and $F_4$ unchanged.

##### Parameters

- **`algebra`** (`str | Any`): Simple or direct-sum Lie algebra label.
- **`highest_weight`** (`tuple | list`): Dynkin label tuple (flat or per-factor nested) in Bourbaki ordering.

##### Returns

- **`tuple`**: Dynkin label tuple in Slansky ordering.

```python
import mqtools as mq

print(mq.dynkin_bourbaki_to_slansky("E6", (0, 1, 0, 0, 0, 0)))
```

```text
(0, 0, 0, 0, 0, 1)
```

---

<a id="mqtools.dynkin_slansky_to_bourbaki"></a>

### 1.16 `dynkin_slansky_to_bourbaki`

```python
mqtools.dynkin_slansky_to_bourbaki(
    algebra: str | Any,
    highest_weight: tuple | list,
) -> tuple
```

`dynkin_slansky_to_bourbaki` converts a Dynkin label tuple from Slansky numbering back into Bourbaki numbering on simple or composite direct-sum Lie algebras.

##### Parameters

- **`algebra`** (`str | Any`): Simple or direct-sum Lie algebra label.
- **`highest_weight`** (`tuple | list`): Dynkin label tuple in Slansky ordering.

##### Returns

- **`tuple`**: Dynkin label tuple in Bourbaki ordering.

```python
import mqtools as mq

print(mq.dynkin_slansky_to_bourbaki("E6", (0, 0, 0, 0, 0, 1)))
```

```text
(0, 1, 0, 0, 0, 0)
```

---

<a id="mqtools.get_slansky_permutation"></a>

### 1.17 `get_slansky_permutation`

```python
mqtools.get_slansky_permutation(
    comps: list | str | Any,
) -> list
```

`get_slansky_permutation` returns the `0`-based index permutation `P` mapping Slansky nodes to Bourbaki indices (`P[i]` is the Bourbaki index of the `i`-th Slansky simple root), shifting component offsets on direct-sum algebras.

##### Parameters

- **`comps`** (`list | str | Any`): Simple or direct-sum Lie algebra string, [`RootSpace`](#mqtools.RootSpace), or list of component labels.

##### Returns

- **`list[int]`**: Zero-based permutation list from Slansky order to Bourbaki order.

```python
import mqtools as mq

print(
    "E6:",
    mq.get_slansky_permutation("E6"),
    "G2:",
    mq.get_slansky_permutation("G2"),
)
```

```text
E6: [0, 2, 3, 4, 5, 1] G2: [1, 0]
```

---

<a id="mqtools.find_lie_algebras_by_dimension"></a>

### 1.18 `find_lie_algebras_by_dimension`

```python
mqtools.find_lie_algebras_by_dimension(
    target_dim: int,
    target_rank: int | None = None,
    include_u1: bool = False,
    allow_combinations: bool = True,
    max_rank: int | None = None,
    max_u1: int | None = None,
    max_factors: int | None = None,
) -> list[str]
```

`find_lie_algebras_by_dimension` finds all simple, semisimple, or reductive Lie algebras $\mathfrak{g}$ whose total adjoint dimension equals `target_dim`, subject to any requested bounds on the rank and number of summands.

##### Parameters

- **`target_dim`** (`int`): Target total adjoint dimension $\dim(\mathfrak{g})$.
- **`target_rank`** (`int | None`, default `None`): Required Cartan rank $\mathrm{rk}(\mathfrak{g}) = \text{target\_rank}$ when given.
- **`include_u1`** (`bool`, default `False`): Admit abelian `"U1"` summands when `True`.
- **`allow_combinations`** (`bool`, default `True`): Admit multi-factor direct sums when `True`; restrict to single simple (or `"U1"`) algebras when `False`.
- **`max_rank`** (`int | None`, default `None`): Upper bound on $\mathrm{rk}(\mathfrak{g})$, or `None`.
- **`max_u1`** (`int | None`, default `None`): Upper bound on the number of `"U1"` summands when `include_u1=True`, or `None`.
- **`max_factors`** (`int | None`, default `None`): Upper bound on the total number of simple and `"U1"` summands, or `None`.

##### Returns

- **`list[str]`**: Standard Cartan--Killing strings matching the dimension and rank conditions.

```python
import mqtools as mq

print(mq.find_lie_algebras_by_dimension(14, allow_combinations=False))
print(mq.find_lie_algebras_by_dimension(15, target_rank=3, include_u1=True))
```

```text
['G2']
['A3', 'G2 + U1']
```

---

## 2. Irreducible Representations, Weights & Tensor Products

<a id="mqtools.HighestWeight"></a>

### 2.1 `HighestWeight`

```python
class mqtools.HighestWeight(
    coords: tuple | list,
    name: str = "",
    dim: int = 0,
    algebra: str = "",
    slansky: bool = False,
)
```

`HighestWeight` is an immutable `tuple` subclass storing dominant Dynkin coordinates $\Lambda = (\lambda_1, \dots, \lambda_r)$ together with the representation dimension, the standard Slansky or LaTeX label, and on-demand promotion to a [`Representation`](#mqtools.Representation).

##### Parameters

- **`coords`** (`tuple | list`): Dominant Dynkin label sequence $(\lambda_1, \dots, \lambda_r)$.
- **`name`** (`str`, default `""`): Slansky or LaTeX dimension label (`"27"`, `r"\overline{27}"`, `"16_s"`), or `""`.
- **`dim`** (`int`, default `0`): Precomputed Weyl dimension $\dim V(\Lambda)$, or `0` to compute on demand.
- **`algebra`** (`str`, default `""`): Parent Cartan--Killing Lie algebra label.
- **`slansky`** (`bool`, default `False`): Whether `coords` are expressed in Slansky node ordering.

#### 2.1.1 Key Attributes & Methods

| Attribute / Method | Type / Signature | Description |
| :--- | :--- | :--- |
| `dim` / `dimension` | `int` | Weyl dimension $\dim V(\Lambda)$ |
| `name` | `str` | Standard Slansky / LaTeX representation label |
| `algebra` / `slansky` | `str` / `bool` | Bound parent Cartan--Killing label and root-numbering convention |
| `highest_weight` | `HighestWeight` | Returns `self` for symmetry with [`Representation`](#mqtools.Representation) |
| `casimir` / `index` | `sympy.Rational` / `int` | Quadratic Casimir $C_2(\Lambda)$ and integer Dynkin index $l(\Lambda)$ |
| `frobenius_schur` | `int` | Frobenius--Schur indicator in `{-1, 0, +1}` |
| `conjugate` / `conjugate_weight` | `HighestWeight` | Charge-conjugate highest weight $\bar{\Lambda}$ |
| `is_real` / `is_complex` | `bool` | Whether $\bar{\Lambda} = \Lambda$ (`is_real`) or $\bar{\Lambda} \neq \Lambda$ (`is_complex`) |
| `dominant_weights` | `list[tuple[int, ...]]` | Dominant weights $\mu \in P^+(\Lambda)$ ordered by root depth |
| `weights` | `dict[tuple[int, ...], int]` | Full weight system $\Omega(\Lambda)$ in Dynkin coordinates |
| `orthogonal_weights` | `dict[tuple, int]` | Full weight system mapped to the Euclidean orthogonal basis |
| `weight_multiplicity(weight, slansky=None)` | `weight_multiplicity(...) -> int` | Multiplicity $m_\Lambda(\mu)$ of `weight` in $V(\Lambda)$ |
| `to_representation()` / `irrep()` | `to_representation() -> Representation` | Promote `self` into a full Freudenthal [`Representation`](#mqtools.Representation) |
| `character(fugacities=None, *, variables=None)` | `character(...) -> SeriesResult` | Compute the Weyl character [`SeriesResult`](series_result.md#mqtools.SeriesResult) |
| `branch_to(target_algebra, ...)` | `branch_to(...) -> RepSum` | Decompose $V(\Lambda)$ into irreps ([`RepSum`](#mqtools.RepSum)) of `target_algebra` |
| `plot_dynkin(...)` / `plot_weights(...)` / `plot_branching(...)` | `Figure \| None` | Plot the decorated Dynkin diagram, 2D weight diagram, or branching tree |
| `hw * other` | `tuple` \| `RepSum` | Repeats tuple for `int` `other`, or computes the Clebsch--Gordan tensor product with a representation |

```python
import mqtools as mq

hw = mq.HighestWeight((1, 0, 0, 0, 0, 0), algebra="E6")
print(tuple(hw), hw.dim, hw.name, hw.index, hw.conjugate)
```

```text
(1, 0, 0, 0, 0, 0) 27 27 6 \overline{27}: (0, 0, 0, 0, 0, 1)
```

---

<a id="mqtools.RepresentationList"></a>

### 2.2 `RepresentationList`

```python
class mqtools.RepresentationList(
    weights: list[HighestWeight] | None = None,
    algebra: str = "",
    target_dim: int = 0,
)
```

`RepresentationList` is a `list` subclass of [`HighestWeight`](#mqtools.HighestWeight) objects returned by [`find_highest_weights_by_dimension`](#mqtools.find_highest_weights_by_dimension), preserving list indexing and tuple comparisons while adding name-based dictionary access.

##### Parameters

- **`weights`** (`list[HighestWeight] | None`, default `None`): Sequence of [`HighestWeight`](#mqtools.HighestWeight) objects.
- **`algebra`** (`str`, default `""`): Standard Cartan--Killing label of the parent Lie algebra.
- **`target_dim`** (`int`, default `0`): Common Weyl dimension shared by the listed representations.

#### 2.2.1 Key Attributes & Properties

- **`.names`** (`list[str]`): Standard Slansky representation names in list order.
- **`.by_name`** (`dict[str, HighestWeight]`): Dictionary mapping each representation name (`"8_{v}"`, `"8_{s}"`, `"8_{c}"`) to its [`HighestWeight`](#mqtools.HighestWeight) object.
- **`.by_weight`** (`dict[tuple[int, ...], str]`): Dictionary mapping each Dynkin coordinate tuple to its representation name.

```python
import mqtools as mq

reps = mq.find_highest_weights_by_dimension("D4", 8)
print(type(reps).__name__, reps.names, reps.by_name)
```

```text
RepresentationList ['8_{v}', '8_{s}', '8_{c}'] {'8_{v}': 8_{v}: (1, 0, 0, 0), '8_{s}': 8_{s}: (0, 0, 1, 0), '8_{c}': 8_{c}: (0, 0, 0, 1)}
```

---

<a id="mqtools.Representation"></a><a id="mqtools.Representation.branch_to"></a><a id="mqtools.Representation.character"></a>

### 2.3 `Representation`

```python
class mqtools.Representation(
    root_space: RootSpace | str,
    highest_weight: list | tuple | str | int | HighestWeight | Any,
    slansky: bool | None = None,
)
```

We model each finite-dimensional irreducible representation $V(\Lambda)$ of a simple or reductive Lie algebra with `Representation`, resolving Dynkin tuples as well as standard Slansky labels. Starting from $m_\Lambda(\Lambda) = 1$ on the dominant weight lattice $P^+(\Lambda)$, inner weight multiplicities $m_\Lambda(\mu)$ follow from Freudenthal's recursion formula

$$
\bigl((\Lambda + \rho, \Lambda + \rho) - (\mu + \rho, \mu + \rho)\bigr)\, m_\Lambda(\mu) = 2 \sum_{\alpha \in \Phi^+} \sum_{k \ge 1} (\mu + k\alpha, \alpha)\, m_\Lambda(\mu + k\alpha) \, ,
$$

where $\rho$ denotes the Weyl vector and $\Phi^+$ is the set of positive roots. On semisimple and reductive direct sums, the weight system and quadratic Casimir invariant factorize over the individual simple and abelian ideals.

##### Parameters

- **`root_space`** (`RootSpace | str`): Parent [`RootSpace`](#mqtools.RootSpace) or Lie algebra label string.
- **`highest_weight`** (`list | tuple | str | int | HighestWeight | Any`): Dominant Dynkin tuple, Slansky name (`"27"`, `"8_s"`), symbolic alias (`"fundamental"`, `"adjoint"`, `"spinor"`), or unambiguous integer dimension.
- **`slansky`** (`bool | None`, default `None`): Root-numbering choice; inherits from bound `root_space` or `highest_weight` when `None` (defaulting to `False` for plain strings).

#### 2.3.1 Key Attributes & Methods

| Attribute / Method | Type / Signature | Description |
| :--- | :--- | :--- |
| `root_space` / `algebra` / `slansky` | `RootSpace` / `str` / `bool` | Bound [`RootSpace`](#mqtools.RootSpace), standard Cartan--Killing label, and root-numbering convention |
| `highest_weight` | `HighestWeight` | Dominant highest weight $\Lambda = (\lambda_1, \dots, \lambda_r)$ |
| `dim` / `dimension` | `int` | Weyl dimension $\dim V(\Lambda)$ |
| `name` | `str` | Standard Slansky / LaTeX representation name |
| `index` | `int` | Long-root-normalized integer Dynkin index $l(\Lambda) = 2T(\Lambda)$ |
| `casimir` | `sympy.Rational` | Quadratic Casimir eigenvalue $C_2(\Lambda) = \frac{1}{2}(\Lambda, \Lambda + 2\rho)$ |
| `frobenius_schur` | `int` | Frobenius--Schur indicator (`+1` real, `-1` pseudoreal, `0` complex) |
| `is_real` / `is_complex` | `bool` | Whether $\bar{\Lambda} = \Lambda$ (`is_real`) or $\bar{\Lambda} \neq \Lambda$ (`is_complex`) |
| `conjugate` / `conjugate_weight` | `Representation` / `HighestWeight` | Contragredient irreducible representation $V(\bar{\Lambda})$ and its highest weight $\bar{\Lambda}$ |
| `dominant_weights` | `list[tuple[int, ...]]` | Dominant weights $\mu \in P^+(\Lambda)$ ordered by root depth |
| `weights` | `dict[tuple[int, ...], int]` | Complete weight system $\Omega(\Lambda)$ over all Weyl chambers |
| `orthogonal_weights` | `dict[tuple, int]` | Complete weight system mapped into the Euclidean orthogonal basis |
| `inner_product(weight1, weight2, slansky=None)` | `inner_product(...) -> float` | Floating-point Cartan-metric inner product $(\mu_1, \mu_2)$ |
| `exact_inner_product(weight1, weight2, slansky=None)` | `exact_inner_product(...) -> sympy.Rational` | Rational Cartan-metric inner product $(\mu_1, \mu_2)$ |
| `reflect_to_dominant(weight, slansky=None)` | `reflect_to_dominant(...) -> tuple[int, ...]` | Dominant Weyl-chamber representative of `weight` |
| `weight_multiplicity(weight, slansky=None)` | `weight_multiplicity(...) -> int` | Multiplicity $m_\Lambda(\mu)$ of any dominant or non-dominant weight |
| `weight_multiplicity_dominant(dominant_weight, slansky=None)` | `weight_multiplicity_dominant(...) -> int \| sympy.Rational` | Freudenthal multiplicity $m_\Lambda(\mu)$ of a dominant weight |
| `generate_full_weight_system(slansky=None)` | `generate_full_weight_system(...) -> list[tuple[tuple[int, ...], int \| sympy.Rational]]` | Sequence of `(weight, multiplicity)` pairs over all Weyl orbits |
| `generate_orthogonal_weight_system()` | `generate_orthogonal_weight_system() -> list[tuple[tuple[Any, ...], int \| sympy.Rational]]` | Sequence of `(orthogonal_weight, multiplicity)` pairs |
| `character(fugacities=None, *, variables=None)` | `character(...) -> SeriesResult` | Weyl character $\chi_\Lambda(\mathbf{z})$ wrapped in [`SeriesResult`](series_result.md#mqtools.SeriesResult) |
| `branch_to(target_algebra, ...)` | `branch_to(...) -> RepSum` | Branch $V(\Lambda)$ into irreducible summands ([`RepSum`](#mqtools.RepSum)) of `target_algebra` |
| `plot_dynkin(...)` / `plot_weights(...)` / `plot_branching(...)` | `Figure \| None` | Plot the decorated Dynkin diagram, Freudenthal weight rings, or branching tree |
| `r1 * r2` / `k * r1` / `r1 + r2` / `r1 - r2` | `RepSum` | Tensor product $V(\Lambda_1) \otimes V(\Lambda_2)$, integer scaling, and formal direct sum/difference |

```python
import mqtools as mq

rep = mq.Representation("G2", (0, 1))
print(
    rep.name, rep.dim, rep.index, rep.casimir, rep.weight_multiplicity((0, 0))
)
```

```text
14 14 8 12 2
```

---

<a id="mqtools.RepSum"></a><a id="mqtools.RepSum.branch_to"></a>

### 2.4 `RepSum`

```python
class mqtools.RepSum(
    root_space: Any = None,
    *args: Any,
    slansky: bool | None = None,
    **kwargs: Any,
)
```

`RepSum` is a dictionary subclass representing a formal direct sum $\bigoplus_a c_a V(\Lambda_a)$ of irreducible representations over a shared [`RootSpace`](#mqtools.RootSpace), as returned by `r1 * r2`, [`decompose_product`](#mqtools.decompose_product), [`decompose_irrep`](#mqtools.decompose_irrep), [`character_decomposition`](#mqtools.character_decomposition), and [`decompose_series_characters`](hilbert_series.md#mqtools.decompose_series_characters).

##### Parameters

- **`root_space`** (`RootSpace | str | dict | None`, default `None`): Underlying [`RootSpace`](#mqtools.RootSpace), Lie algebra string, or `{weight: mult}` mapping.
- **`*args, **kwargs`** (`Any`): Mapping or iterable of `(HighestWeight, multiplicity)` pairs passed to `dict`.
- **`slansky`** (`bool | None`, default `None`): Keyword-only root-numbering choice when setting up `root_space`.

#### 2.4.1 Key Attributes & Methods

- **`.root_space`** (`RootSpace | None`) and **`.slansky`** (`bool`): Bound root space and active root-numbering convention.
- **`.dim`** / **`.dimension`** / **`.total_dimension`** (`int`) and **`.index`** (`int`): Total dimension $\sum_a c_a \dim V(\Lambda_a)$ and total long-root-normalized Dynkin index $\sum_a c_a l(\Lambda_a)$.
- **`.by_name`** (`dict[str, int]`), **`.names`** (`list[str]`), and **`.get(key, default=None)`**: Multiplicities indexed by standard Slansky representation names or Dynkin tuples.
- **`.conjugate`** (`RepSum`): Charge-conjugate direct sum $\bigoplus_a c_a V(\bar{\Lambda}_a)$.
- **`.branch_to(target_algebra, rule_index=0, slansky=None, *, embedding_type=None, embedding_index=None)`** $\to$ `RepSum`: Branch every summand into `target_algebra` by linearity over multiplicities.
- **`.character(fugacities=None, *, variables=None)`** $\to$ [`SeriesResult`](series_result.md#mqtools.SeriesResult): Compute $\sum_a c_a \chi_{\Lambda_a}(\mathbf{z})$.
- **`.plot_weights(...)`** and **`.plot_branching(target_or_chain, ...)`** $\to$ `Figure | None`: Plot the combined 2D weight diagram or symmetry-breaking tree of `self`.
- **`s1 + s2`**, **`s1 - s2`**, **`-s1`**, **`k * s1`**, and **`s1 * s2`** $\to$ `RepSum`: Formal direct sum, difference, negation, integer scaling, and distributive Clebsch--Gordan tensor product.
- **`.format(style="both")`** (`"both" | "weights" | "dynkin" | "names"`), **`.to_latex()`**, **`.to_mathematica()`**, and **`.save(path, format=None, **kwargs)`**: Formatting and file-saving methods.

```python
import mqtools as mq

r27 = mq.irrep("E6", 27)
dec = r27 * r27.conjugate
print(dec.dim, dec.by_name, dec.to_latex())
```

```text
729 {'1': 1, '650': 1, '78': 1} \mathbf{650}\,(1, 0, 0, 0, 0, 1) \oplus \mathbf{78}\,(0, 1, 0, 0, 0, 0) \oplus \mathbf{1}\,(0, 0, 0, 0, 0, 0)
```

---

<a id="mqtools.irrep"></a>

### 2.5 `irrep`

```python
mqtools.irrep(
    algebra: str | RootSpace,
    spec: Any,
    slansky: bool | None = None,
) -> Representation
```

`irrep` constructs an irreducible [`Representation`](#mqtools.Representation) of `algebra` from a Dynkin tuple, Slansky dimensional label (`"27"`, `"27*"`, `"16_s"`), symbolic name (`"fundamental"`, `"adjoint"`, `"spinor"`), or unambiguous integer dimension.

##### Parameters

- **`algebra`** (`str | RootSpace`): Lie algebra label or [`RootSpace`](#mqtools.RootSpace).
- **`spec`** (`Any`): Representation input (Dynkin labels, string name, or integer dimension).
- **`slansky`** (`bool | None`, default `None`): Interpret `spec` in Slansky root ordering when `True` (inheriting from bound `algebra` or `spec` when `None`).

##### Returns

- **`Representation`**: Irreducible representation $V(\Lambda)$.

```python
import mqtools as mq

spin = mq.irrep("SO(10)", "spinor")
print(tuple(spin.highest_weight), spin.dim, spin.name, spin.is_complex)
```

```text
(0, 0, 0, 1, 0) 16 16_{s} True
```

---

<a id="mqtools.resolve_representation"></a>

### 2.6 `resolve_representation`

```python
mqtools.resolve_representation(
    algebra: str | RootSpace,
    spec: Any,
    slansky: bool | None = None,
) -> HighestWeight
```

`resolve_representation` converts any representation input (Dynkin tuple, Slansky string, symbolic alias, per-factor tuple on composite algebras, or unambiguous integer dimension) into a bound [`HighestWeight`](#mqtools.HighestWeight) without building the full weight system.

##### Parameters

- **`algebra`** (`str | RootSpace`): Simple, semisimple, or reductive Lie algebra label or [`RootSpace`](#mqtools.RootSpace).
- **`spec`** (`Any`): Representation input (`"56"`, `"adjoint"`, `(0, 0, 0, 0, 0, 0, 1)`, etc.).
- **`slansky`** (`bool | None`, default `None`): Interpret and return Dynkin coordinates in Slansky numbering when `True` (inheriting `algebra.slansky` when `None`).

##### Returns

- **`HighestWeight`**: Dominant weight carrying `.dim`, `.name`, and `.algebra` attributes.

```python
import mqtools as mq

hw = mq.resolve_representation("E7", 56)
print(tuple(hw), hw.dim, hw.name, hw.frobenius_schur)
```

```text
(0, 0, 0, 0, 0, 0, 1) 56 56 -1
```

---

<a id="mqtools.weyl_dimension"></a>

### 2.7 `weyl_dimension`

```python
mqtools.weyl_dimension(
    root_space: RootSpace | str | Representation | HighestWeight,
    highest_weight: tuple | list | str | int | None = None,
    slansky: bool | None = None,
) -> int
```

`weyl_dimension` computes the dimension of an irreducible representation $V(\Lambda)$ from the Weyl dimension product over the positive roots $\Phi^+$, given by

$$
\dim V(\Lambda) = \prod_{\alpha \in \Phi^+} \frac{(\Lambda + \rho, \alpha)}{(\rho, \alpha)} \, ,
$$

where $\rho = \sum_{i=1}^r \omega_i$ denotes the Weyl vector.

##### Parameters

- **`root_space`** (`RootSpace | str | Representation | HighestWeight`): Lie algebra label, [`RootSpace`](#mqtools.RootSpace), [`Representation`](#mqtools.Representation), or bound [`HighestWeight`](#mqtools.HighestWeight).
- **`highest_weight`** (`tuple | list | str | int | None`, default `None`): Highest-weight Dynkin tuple or representation input (optional when `root_space` is a `Representation` or bound `HighestWeight`).
- **`slansky`** (`bool | None`, default `None`): Interpret Dynkin coordinates in Slansky ordering when `True` (inheriting from bound `root_space` / `highest_weight` when `None`).

##### Returns

- **`int`**: Positive integer Weyl dimension $\dim V(\Lambda)$.

```python
import mqtools as mq

print(mq.weyl_dimension("E8", (0, 0, 0, 0, 0, 0, 0, 1)))
print(mq.weyl_dimension("E6", (1, 0, 0, 0, 0, 1)))
```

```text
248
650
```

---

<a id="mqtools.index_of"></a>

### 2.8 `index_of`

```python
mqtools.index_of(
    root_space: RootSpace | str | Representation | HighestWeight | Any,
    highest_weight: tuple | list | str | int | None = None,
    slansky: bool | None = None,
    *,
    per_factor: bool = False,
) -> int | tuple[int, ...]
```

`index_of` computes the integer Dynkin index $l(\Lambda) = 2T(\Lambda)$ in long-root normalization $(\alpha_{\mathrm{long}}, \alpha_{\mathrm{long}}) = 2$, so that $l(\mathrm{adj}) = 2h^\vee(\mathfrak{g})$ holds for every simple Lie algebra. On a [`RepSum`](#mqtools.RepSum), on the other hand, it sums the Dynkin indices weighted by the multiplicity of each irreducible summand.

##### Parameters

- **`root_space`** (`RootSpace | str | Representation | HighestWeight | RepSum`): Lie algebra label, [`RootSpace`](#mqtools.RootSpace), [`Representation`](#mqtools.Representation), bound [`HighestWeight`](#mqtools.HighestWeight), or [`RepSum`](#mqtools.RepSum).
- **`highest_weight`** (`tuple | list | str | int | None`, default `None`): Highest weight or representation input.
- **`slansky`** (`bool | None`, default `None`): Interpret Dynkin coordinates in Slansky numbering when `True` (inheriting from bound objects when `None`).
- **`per_factor`** (`bool`, default `False`): When `True`, returns the tuple of per-ideal Dynkin indices rather than their scalar sum.

##### Returns

- **`int | tuple[int, ...]`**: Integer Dynkin index $l(\Lambda)$, or per-factor tuple when `per_factor=True`.

```python
import mqtools as mq

print(mq.index_of("E6", 27), mq.index_of("E6", "adjoint"))
print(mq.index_of("A2 + A1", ((1, 0), (1,)), per_factor=True))
```

```text
6 24
(2, 3)
```

---

<a id="mqtools.casimir_invariant"></a>

### 2.9 `casimir_invariant`

```python
mqtools.casimir_invariant(
    root_space: RootSpace | str | Representation | HighestWeight,
    highest_weight: tuple | list | str | int | None = None,
    slansky: bool | None = None,
    *,
    per_factor: bool = False,
) -> sympy.Rational | tuple[sympy.Rational, ...]
```

`casimir_invariant` computes the quadratic Casimir invariant $C_2(\Lambda) = \frac{1}{2}(\Lambda, \Lambda + 2\rho)$ as a `sympy.Rational` using the symmetrized Cartan metric $G = A^{-1} D_{\text{int}}$ in short-root normalization $(\alpha_{\text{short}}, \alpha_{\text{short}}) = 2$ (with abelian `"U1"` factors contributing `0`).

##### Parameters

- **`root_space`** (`RootSpace | str | Representation | HighestWeight`): Lie algebra label, [`RootSpace`](#mqtools.RootSpace), [`Representation`](#mqtools.Representation), or bound [`HighestWeight`](#mqtools.HighestWeight).
- **`highest_weight`** (`tuple | list | str | int | None`, default `None`): Highest weight or representation input.
- **`slansky`** (`bool | None`, default `None`): Interpret Dynkin coordinates in Slansky numbering when `True` (inheriting from bound objects when `None`).
- **`per_factor`** (`bool`, default `False`): When `True`, returns the tuple of per-ideal `sympy.Rational` Casimir eigenvalues (splitting `"D2"` into `("A1", "A1")`) rather than their scalar sum.

##### Returns

- **`sympy.Rational | tuple[sympy.Rational, ...]`**: Quadratic Casimir eigenvalue $C_2(\Lambda)$, or per-ideal tuple when `per_factor=True`.

```python
import mqtools as mq

print(mq.casimir_invariant("A2", (1, 0)), mq.casimir_invariant("A2", (1, 1)))
```

```text
4/3 3
```

---

<a id="mqtools.adjoint_highest_weight"></a>

### 2.10 `adjoint_highest_weight`

```python
mqtools.adjoint_highest_weight(
    algebra: str | RootSpace,
    slansky: bool | None = None,
) -> tuple
```

`adjoint_highest_weight` returns the Dynkin label tuple of the highest root $\theta$ defining the adjoint representation of a simple Lie algebra `algebra` (or `(0,)` for `"U1"`), raising `ValueError` on non-simple `"D2"` / `"SO(4)"`, `"A0"`, and direct-sum algebras `"g1 + g2"`.

##### Parameters

- **`algebra`** (`str | RootSpace`): Simple Lie algebra (or `"U1"`) string or [`RootSpace`](#mqtools.RootSpace).
- **`slansky`** (`bool | None`, default `None`): Return the adjoint Dynkin labels in Slansky node ordering when `True` (inheriting `algebra.slansky` when `None`).

##### Returns

- **`tuple[int, ...]`**: Adjoint highest-weight Dynkin coordinates.

```python
import mqtools as mq

print("Bourbaki:", mq.adjoint_highest_weight("E6"))
print("Slansky :", mq.adjoint_highest_weight("E6", slansky=True))
```

```text
Bourbaki: (0, 1, 0, 0, 0, 0)
Slansky : (0, 0, 0, 0, 0, 1)
```

---

<a id="mqtools.find_highest_weights_by_dimension"></a>

### 2.11 `find_highest_weights_by_dimension`

```python
mqtools.find_highest_weights_by_dimension(
    algebra: str | RootSpace,
    target_dim: int,
    slansky: bool | None = None,
) -> RepresentationList
```

`find_highest_weights_by_dimension` performs a terminating breadth-first search on the dominant weight lattice $P^+$ (using the monotonicity of the Weyl dimension formula along fundamental weights) to find all irreducible representations of `algebra` with dimension `target_dim`.

##### Parameters

- **`algebra`** (`str | RootSpace`): Lie algebra label or [`RootSpace`](#mqtools.RootSpace).
- **`target_dim`** (`int`): Target Weyl dimension $\dim V(\Lambda) \ge 1$.
- **`slansky`** (`bool | None`, default `None`): Return [`HighestWeight`](#mqtools.HighestWeight) coordinates in Slansky ordering when `True`; inherits `.slansky` from `algebra` when `None` (defaulting to `False` for plain strings).

##### Returns

- **`RepresentationList`**: Sequence of matching [`HighestWeight`](#mqtools.HighestWeight) instances.

```python
import mqtools as mq

reps = mq.find_highest_weights_by_dimension("E6", 27)
print([(tuple(w), w.name) for w in reps])
```

```text
[((1, 0, 0, 0, 0, 0), '27'), ((0, 0, 0, 0, 0, 1), '\\overline{27}')]
```

---

<a id="mqtools.find_name_by_highest_weights"></a>

### 2.12 `find_name_by_highest_weights`

```python
mqtools.find_name_by_highest_weights(
    algebra: str | RootSpace,
    highest_weight: tuple,
    slansky: bool | None = None,
) -> str
```

`find_name_by_highest_weights` formats the standard Slansky / LieART representation string (`"27"`, `r"\overline{27}"`, `"16_{s}"`, `"8_{v}"`, `"(3, 2)"`) for a dominant Dynkin tuple `highest_weight` on simple, semisimple, or reductive Lie algebras.

##### Parameters

- **`algebra`** (`str | RootSpace`): Lie algebra label or [`RootSpace`](#mqtools.RootSpace).
- **`highest_weight`** (`tuple`): Dominant Dynkin coordinate tuple.
- **`slansky`** (`bool | None`, default `None`): Interpret `highest_weight` in Slansky numbering when `True`; inherits `.slansky` from bound inputs when `None`.

##### Returns

- **`str`**: Standard dimensional representation label.

```python
import mqtools as mq

print(mq.find_name_by_highest_weights("D5", (0, 0, 0, 0, 1)))
print(mq.find_name_by_highest_weights("D5", (0, 0, 0, 1, 0)))
```

```text
\overline{16}_{c}
16_{s}
```

---

<a id="mqtools.get_conjugate_irrep"></a>

### 2.13 `get_conjugate_irrep`

```python
mqtools.get_conjugate_irrep(
    algebra: str | object,
    irrep: tuple | object | None = None,
    slansky: bool | None = None,
) -> tuple | object
```

`get_conjugate_irrep` applies the charge-conjugation involution $\Lambda \mapsto \bar{\Lambda} = -w_0(\Lambda)$ to a Dynkin tuple, [`Representation`](#mqtools.Representation), bound [`HighestWeight`](#mqtools.HighestWeight), or [`RepSum`](#mqtools.RepSum), preserving summand multiplicities.

##### Parameters

- **`algebra`** (`str | object`): Lie algebra string, [`Representation`](#mqtools.Representation), bound [`HighestWeight`](#mqtools.HighestWeight), or [`RepSum`](#mqtools.RepSum).
- **`irrep`** (`tuple | object | None`, default `None`): Dynkin tuple or `RepSum` when `algebra` is passed as a string.
- **`slansky`** (`bool | None`, default `None`): Interpret and return Dynkin coordinates in Slansky numbering when `True`; inherits `.slansky` from bound inputs when `None`.

##### Returns

- **`tuple | object`**: Conjugated Dynkin tuple, `Representation`, `HighestWeight`, or `RepSum`.

```python
import mqtools as mq

print(mq.get_conjugate_irrep("E6", (1, 0, 0, 0, 0, 0)))
```

```text
(0, 0, 0, 0, 0, 1)
```

---

<a id="mqtools.get_conjugate_weight"></a>

### 2.14 `get_conjugate_weight`

```python
mqtools.get_conjugate_weight(
    algebra: str | RootSpace,
    highest_weight: Any,
    slansky: bool | None = None,
) -> tuple
```

`get_conjugate_weight` computes the highest-weight Dynkin coordinate tuple $\bar{\Lambda} = -w_0(\Lambda)$ of the contragredient representation $V(\Lambda)^*$ on simple or direct-sum Lie algebras.

##### Parameters

- **`algebra`** (`str | RootSpace`): Lie algebra label or [`RootSpace`](#mqtools.RootSpace).
- **`highest_weight`** (`Any`): Highest-weight Dynkin tuple or representation input.
- **`slansky`** (`bool | None`, default `None`): Interpret and return coordinates in Slansky numbering when `True`; inherits `.slansky` from bound inputs when `None`.

##### Returns

- **`tuple[int, ...]`**: Conjugated highest-weight Dynkin tuple $\bar{\Lambda}$.

```python
import mqtools as mq

print(
    mq.get_conjugate_weight("A3", (1, 0, 0)),
    mq.get_conjugate_weight("D5", (0, 0, 0, 1, 0)),
)
```

```text
(0, 0, 1) (0, 0, 0, 0, 1)
```

---

<a id="mqtools.is_real_irrep"></a>

### 2.15 `is_real_irrep`

```python
mqtools.is_real_irrep(
    algebra: str | RootSpace | Representation | HighestWeight,
    highest_weight: Any = None,
    slansky: bool | None = None,
) -> bool
```

`is_real_irrep` tests whether an irreducible representation $V(\Lambda)$ is self-conjugate ($\bar{\Lambda} = \Lambda$), returning `True` for both orthogonal ($\mathrm{FS} = +1$) and symplectic ($\mathrm{FS} = -1$) representations.

##### Parameters

- **`algebra`** (`str | RootSpace | Representation | HighestWeight`): Lie algebra label, [`RootSpace`](#mqtools.RootSpace), [`Representation`](#mqtools.Representation), or bound [`HighestWeight`](#mqtools.HighestWeight).
- **`highest_weight`** (`Any`, default `None`): Highest weight or representation input when `algebra` is a string or `RootSpace`.
- **`slansky`** (`bool | None`, default `None`): Interpret Dynkin coordinates in Slansky numbering when `True`; inherits `.slansky` from bound inputs when `None`.

##### Returns

- **`bool`**: `True` if $\bar{\Lambda} = \Lambda$, `False` otherwise.

```python
import mqtools as mq

print(mq.is_real_irrep("C2", (1, 0)), mq.is_real_irrep("A2", (1, 0)))
```

```text
True False
```

---

<a id="mqtools.is_complex_irrep"></a>

### 2.16 `is_complex_irrep`

```python
mqtools.is_complex_irrep(
    algebra: str | RootSpace | Representation | HighestWeight,
    highest_weight: Any = None,
    slansky: bool | None = None,
) -> bool
```

`is_complex_irrep` tests whether an irreducible representation $V(\Lambda)$ is complex ($\bar{\Lambda} \neq \Lambda$), including chiral spinors of $D_{2k+1}$, fundamental representations of $A_{r \ge 2}$ and $E_6$, and representations carrying a non-zero $\mathfrak{u}(1)$ charge.

##### Parameters

- **`algebra`** (`str | RootSpace | Representation | HighestWeight`): Lie algebra label, [`RootSpace`](#mqtools.RootSpace), [`Representation`](#mqtools.Representation), or bound [`HighestWeight`](#mqtools.HighestWeight).
- **`highest_weight`** (`Any`, default `None`): Highest weight or representation input when `algebra` is a string or `RootSpace`.
- **`slansky`** (`bool | None`, default `None`): Interpret Dynkin coordinates in Slansky numbering when `True`; inherits `.slansky` from bound inputs when `None`.

##### Returns

- **`bool`**: `True` if $\bar{\Lambda} \neq \Lambda$, `False` otherwise.

```python
import mqtools as mq

print(
    mq.is_complex_irrep("D5", (0, 0, 0, 0, 1)),
    mq.is_complex_irrep("D6", (0, 0, 0, 0, 0, 1)),
)
```

```text
True False
```

---

<a id="mqtools.frobenius_schur_indicator"></a>

### 2.17 `frobenius_schur_indicator`

```python
mqtools.frobenius_schur_indicator(
    algebra: str | RootSpace | Representation | HighestWeight,
    highest_weight: Any = None,
    slansky: bool | None = None,
) -> int
```

`frobenius_schur_indicator` computes the Frobenius--Schur indicator $\mathrm{FS}(\Lambda) \in \{+1, 0, -1\}$, which distinguishes orthogonal (`+1`), complex (`0`), and symplectic or pseudoreal (`-1`) irreducible representations according to

$$
\mathrm{FS}(\Lambda) = \begin{cases} 0 & \text{if } \bar{\Lambda} \neq \Lambda \, , \\ (-1)^{\langle \Lambda, 2\rho^\vee \rangle} & \text{if } \bar{\Lambda} = \Lambda \, , \end{cases}
$$

and multiplies the factor indicators over tensor products on semisimple Lie algebras.

##### Parameters

- **`algebra`** (`str | RootSpace | Representation | HighestWeight`): Lie algebra label, [`RootSpace`](#mqtools.RootSpace), [`Representation`](#mqtools.Representation), or bound [`HighestWeight`](#mqtools.HighestWeight).
- **`highest_weight`** (`Any`, default `None`): Highest weight or representation input when `algebra` is a string or `RootSpace`.
- **`slansky`** (`bool | None`, default `None`): Interpret Dynkin coordinates in Slansky numbering when `True`; inherits `.slansky` from bound inputs when `None`.

##### Returns

- **`int`**: `+1` (orthogonal/real), `-1` (symplectic/pseudoreal), or `0` (complex).

```python
import mqtools as mq

print(
    mq.frobenius_schur_indicator("B3", "spinor"),
    mq.frobenius_schur_indicator("C3", "fundamental"),
    mq.frobenius_schur_indicator("D5", "spinor"),
)
```

```text
1 -1 0
```

---

<a id="mqtools.decompose_product"></a>

### 2.18 `decompose_product`

```python
mqtools.decompose_product(
    algebra_or_irrep1: Any,
    irrep2_or_spec1: Any,
    spec2_or_slansky: Any = None,
    slansky: bool | None = None,
) -> RepSum
```

`decompose_product` computes the Clebsch--Gordan tensor product decomposition $V(\Lambda_1) \otimes V(\Lambda_2) = \bigoplus_\mu N_{\Lambda_1 \Lambda_2}^\mu V(\mu)$ using the Brauer--Klimyk formula, reflecting $\Omega(\Lambda_1) + \Lambda_2 + \rho$ into the dominant Weyl chamber with signed reflection parities.

##### Parameters

- **`algebra_or_irrep1`** (`Any`): First [`Representation`](#mqtools.Representation) or [`RepSum`](#mqtools.RepSum) (in two-argument calls), or Lie algebra label / [`RootSpace`](#mqtools.RootSpace) (in three-argument calls).
- **`irrep2_or_spec1`** (`Any`): Second representation or sum (in two-argument calls), or first representation input (in three-argument calls).
- **`spec2_or_slansky`** (`Any`, default `None`): Second representation input (in three-argument calls), or boolean `slansky` flag (in two-argument calls).
- **`slansky`** (`bool | None`, default `None`): Format returned [`RepSum`](#mqtools.RepSum) keys in Slansky ordering when `True`; inherits `.slansky` from bound operands when `None`.

##### Returns

- **`RepSum`**: Formal direct sum of irreducible tensor-product summands.

```python
import mqtools as mq

dec = mq.decompose_product("E6", 27, 27)
print(dec.dim, dec.by_name)
```

```text
729 {"351'": 1, '\\overline{27}': 1, '351': 1}
```

---

## 3. Subalgebras & Branching Rules

<a id="mqtools.BranchingEngine"></a>

### 3.1 `BranchingEngine`

```python
class mqtools.BranchingEngine()
```

`BranchingEngine` tabulates maximal regular Borel--de Siebenthal subalgebras (constructed from extended Dynkin node deletion and diagram folding) together with maximal Dynkin special ($S$) subalgebras on classical and exceptional Lie algebras, chaining multi-step paths whenever an embedding is non-maximal. We also build their integer weight-projection matrices here.

#### 3.1.1 Key Static & Class Methods

- **`BranchingEngine.get_subalgebras(algebra: str | RootSpace, include_types: Sequence[str] | set[str] | str | None = None) -> list[tuple[str, numpy.ndarray, str]]`**: Return `(target, projection_matrix, embedding_type)` triples for maximal subalgebras of `algebra`, optionally filtered by `include_types`.
- **`BranchingEngine.get_subalgebras_composite(algebra: str) -> list[tuple[str, numpy.ndarray, str]]`**: Enumerate single-step maximal regular, special, and diagonal $\mathfrak{g} \oplus \mathfrak{g} \to \mathfrak{g}_{\mathrm{diag}}$ embedding triples for a composite Lie algebra.

```python
import mqtools as mq

subs = mq.BranchingEngine.get_subalgebras("G2")
print([(target, kind) for target, _, kind in subs])
```

```text
[('A2', 'R'), ('A1 + A1', 'R'), ('A1 + U1', 'R'), ('A1 + U1', 'R'), ('A1', 'S')]
```

---

<a id="mqtools.get_subalgebras"></a>

### 3.2 `get_subalgebras`

```python
mqtools.get_subalgebras(
    algebra: str | RootSpace,
    include_details: bool = False,
    include_types: list[str] | tuple[str, ...] | set[str] | str | None = None,
) -> list
```

`get_subalgebras` returns all maximal subalgebras $\mathfrak{h} \subset \mathfrak{g}$ of a simple or composite Lie algebra `algebra`, restricted to the requested embedding classes when `include_types` is given.

##### Parameters

- **`algebra`** (`str | RootSpace`): Parent Lie algebra string or [`RootSpace`](#mqtools.RootSpace).
- **`include_details`** (`bool`, default `False`): Return unique target algebra strings when `False`, or full metadata dictionaries containing `"target"`, `"type"`, and `"projection_matrix"` when `True`.
- **`include_types`** (`Sequence[str] | set[str] | str | None`, default `None`): Optional filter selecting `"R"` (`"regular"`), `"S"` (`"special"`), `"D"` (`"diagonal"`), or `"non-semisimple"`.

##### Returns

- **`list[str] | list[dict]`**: Sorted maximal subalgebra names or embedding dictionaries.

```python
import mqtools as mq

print("All maximal:", mq.get_subalgebras("E6"))
print("Special (S):", mq.get_subalgebras("E6", include_types="S"))
```

```text
All maximal: ['A1 + A2 + A2 + U1', 'A1 + A4 + U1', 'A1 + A5', 'A2', 'A2 + A2 + A2', 'A2 + G2', 'A5 + U1', 'C4', 'D5 + U1', 'F4', 'G2']
Special (S): ['A2', 'A2 + G2', 'C4', 'F4', 'G2']
```

---

<a id="mqtools.projection_matrix"></a>

### 3.3 `projection_matrix`

```python
mqtools.projection_matrix(
    source_algebra: str | RootSpace,
    target_algebra: str | list | RootSpace,
    embedding_type: str | None = None,
    embedding_index: int = 0,
    slansky: bool | None = None,
    return_all: bool = False,
) -> numpy.ndarray | list[numpy.ndarray]
```

`projection_matrix` computes the $r_{\mathfrak{h}} \times r_{\mathfrak{g}}$ integer weight-projection matrix $P : P(\mathfrak{g}) \to P(\mathfrak{h})$ mapping Dynkin weights as $\mu_{\mathfrak{h}} = P \mu_{\mathfrak{g}}$, chaining multi-step embeddings by breadth-first search whenever $\mathfrak{h} \subset \mathfrak{g}$ is not maximal.

##### Parameters

- **`source_algebra`** (`str | RootSpace`): Origin Lie algebra $\mathfrak{g}$.
- **`target_algebra`** (`str | list | RootSpace`): Target subalgebra $\mathfrak{h}$ (for example `"D5 + U1"` or `["A5", "A1"]`).
- **`embedding_type`** (`str | None`, default `None`): Optional filter (`"R"`, `"S"`, `"D"`, `"non-semisimple"`).
- **`embedding_index`** (`int`, default `0`): Zero-based index selecting among inequivalent embeddings $\mathfrak{h} \hookrightarrow \mathfrak{g}$.
- **`slansky`** (`bool | None`, default `None`): Express $P$ in Slansky Dynkin coordinates when `True` (inheriting from `RootSpace` inputs when `None`).
- **`return_all`** (`bool`, default `False`): Return all inequivalent projection matrices reaching `target_algebra` when `True`.

##### Returns

- **`numpy.ndarray | list[numpy.ndarray]`**: Integer projection matrix $P$ (or list of matrices when `return_all=True`).

```python
import mqtools as mq

P = mq.projection_matrix("E6", "D5 + U1")
print(P.shape, P.tolist())
```

```text
(6, 6) [[0, 0, 0, 0, 0, 1], [0, 0, 0, 0, 1, 0], [0, 0, 0, 1, 0, 0], [0, 1, 0, 0, 0, 0], [0, 0, 1, 0, 0, 0], [4, 3, 5, 6, 4, 2]]
```

---

<a id="mqtools.decompose_irrep"></a>

### 3.4 `decompose_irrep`

```python
mqtools.decompose_irrep(
    source_algebra: str | RootSpace | Representation | RepSum,
    target_algebra: str | RootSpace,
    highest_weight: tuple | list | str | int | RepSum | None = None,
    slansky: bool | None = None,
    embedding_type: str | None = None,
    embedding_index: int = 0,
    rule_index: int | None = None,
) -> RepSum
```

`decompose_irrep` computes the branching rule $\left. V(\Lambda) \right|_{\mathfrak{h}} = \bigoplus_{\mu} b_{\Lambda}^{\mu} V_{\mathfrak{h}}(\mu)$ of an irreducible representation or [`RepSum`](#mqtools.RepSum) of `source_algebra` into `target_algebra` by projecting the weight system with $P$ and subtracting dominant subalgebra characters.

##### Parameters

- **`source_algebra`** (`str | RootSpace | Representation | RepSum`): Parent Lie algebra, [`RootSpace`](#mqtools.RootSpace), [`Representation`](#mqtools.Representation), bound [`HighestWeight`](#mqtools.HighestWeight), or [`RepSum`](#mqtools.RepSum).
- **`target_algebra`** (`str | RootSpace`): Target subalgebra $\mathfrak{h}$ or `RootSpace`.
- **`highest_weight`** (`tuple | list | str | int | RepSum | None`, default `None`): Parent representation input (optional when `source_algebra` already carries a representation).
- **`slansky`** (`bool | None`, default `None`): Interpret input and format output Dynkin labels in Slansky ordering when `True` (inheriting from bound inputs when `None`).
- **`embedding_type`** (`str | None`, default `None`): Embedding class restriction (`"R"`, `"S"`, `"D"`), or `None`.
- **`embedding_index`** (`int`, default `0`): Zero-based index among distinct embeddings $\mathfrak{h} \hookrightarrow \mathfrak{g}$.
- **`rule_index`** (`int | None`, default `None`): Alias replacing `embedding_index` when given.

##### Returns

- **`RepSum`**: Direct sum of irreducible representations of `target_algebra`.

```python
import mqtools as mq

dec = mq.decompose_irrep("E6", "D5 + U1", 27)
print(dec.dim, dec.by_name)
```

```text
27 {'(\\overline{16}_{c}, 1)': 1, '(10_{v}, -2)': 1, '(1, 4)': 1}
```

---

<a id="mqtools.decompose_irrep_by_projection"></a>

### 3.5 `decompose_irrep_by_projection`

```python
mqtools.decompose_irrep_by_projection(
    irrep: Representation,
    target_root_space: RootSpace,
    projection_matrix: numpy.ndarray,
    slansky: bool | None = None,
) -> RepSum
```

`decompose_irrep_by_projection` branches an irreducible [`Representation`](#mqtools.Representation) onto `target_root_space` using a given $r_{\mathfrak{h}} \times r_{\mathfrak{g}}$ integer weight-projection matrix `projection_matrix`.

##### Parameters

- **`irrep`** (`Representation`): Parent irreducible [`Representation`](#mqtools.Representation) $V(\Lambda)$.
- **`target_root_space`** (`RootSpace`): Target subalgebra [`RootSpace`](#mqtools.RootSpace) $\mathfrak{h}$.
- **`projection_matrix`** (`numpy.ndarray`): Integer matrix $P$ of shape `(target_root_space.rank, irrep.root_space.rank)`.
- **`slansky`** (`bool | None`, default `None`): Compute and format Dynkin coordinates in Slansky ordering when `True` (inheriting from `irrep` or `target_root_space` when `None`).

##### Returns

- **`RepSum`**: Branched direct sum on `target_root_space`.

```python
import mqtools as mq
import numpy as np

rep = mq.irrep("A2", (1, 1))
P = np.array([[1, 1]])
dec = mq.decompose_irrep_by_projection(rep, mq.RootSpace("A1"), P)
print(dec.dim, dec.by_name)
```

```text
8 {'3': 1, '2': 2, '1': 1}
```

---

## 4. Weyl Characters & Global Symmetry Identification

<a id="mqtools.AlgebraMatch"></a>

### 4.1 `AlgebraMatch`

```python
class mqtools.AlgebraMatch(
    data: dict,
    source_fugacities: list | None = None,
    target_fugacities: list | None = None,
    series: object = None,
)
```

`AlgebraMatch` stores a symmetry result from [`identify_algebra`](#mqtools.identify_algebra). Each match dictionary records the identified global Lie algebra together with its monomial fugacity substitution and bound [`SeriesResult`](series_result.md#mqtools.SeriesResult), allowing us to compute character decompositions into irreducible representations as well as Highest Weight Generating functions without repeating the subalgebra search.

##### Parameters

- **`data`** (`dict`): Match dictionary containing `"algebra"`, `"mapping"`, `"depth"`, and any branching or $\mathbb{Z}_2$-involution entries.
- **`source_fugacities`** (`list | None`, default `None`): Original quiver or flavor fugacity symbols.
- **`target_fugacities`** (`list | None`, default `None`): Target fundamental-weight fugacity symbols.
- **`series`** (`SeriesResult | None`, default `None`): Bound parent [`SeriesResult`](series_result.md#mqtools.SeriesResult) used by `.rewrite()`, `.decompose()`, and `.to_hwg()`.

#### 4.1.1 Key Attributes & Methods

- **`.algebra`** (`str`), **`.manifest_algebra`** (`str`), **`.subalgebra`** (`str | None`), **`.depth`** (`int`): Parent global Lie algebra $\mathfrak{g}$, manifest refined subalgebra carried by the active fugacities (differing from `.algebra` on Depth `3`/`4` branchings and $\mathbb{Z}_2$-graded matches), branched subalgebra, and search depth (`1` to `4`).
- **`.source_fugacities`** (`list`), **`.target_fugacities`** (`list`): Ordered source and target fugacity symbols.
- **`.mapping`** / **`.forward_map`** (`dict`), **`.inverse_map`** (`dict`), and **`.specialization_map`** (`dict`): Forward substitution map from source fugacities to fundamental-weight fugacities (empty on non-invertible partial unrefinements and $\mathbb{Z}_2$-graded orthosymplectic matches) and its target-to-source inverse or specialization map.
- **`.rewrite(series=None, *, slansky=False)`** (aliases **`.rewrite_series`**, **`.rewrite_in_fugacities`**) $\to$ [`SeriesResult`](series_result.md#mqtools.SeriesResult): Substitute `.mapping` into `series` (or the bound parent series), permuting target fugacities into Slansky ordering when `slansky=True` and raising `ValueError` on non-invertible partial specializations or $\mathbb{Z}_2$-graded matches.
- **`.decompose(series=None, **kwargs)`** $\to$ [`SeriesResult`](series_result.md#mqtools.SeriesResult): Rewrite and decompose each $t^k$ coefficient into [`RepSum`](#mqtools.RepSum) characters of `.manifest_algebra` (forwarding `slansky=True` when requested).
- **`.to_hwg(series=None, **kwargs)`** $\to$ [`SeriesResult`](series_result.md#mqtools.SeriesResult): Compute the Highest Weight Generating function in `.manifest_algebra` (forwarding `slansky=True` when requested).

```python
import mqtools as mq

q = mq.Quiver.from_string("1-2-[3]")
hs = q.coulomb_hs(order=2, refined=True)
match = hs.identify_algebra()
print(type(match).__name__, match.algebra, match.depth, match.to_hwg())
```

```text
AlgebraMatch A2 1 1 + m1_1*m1_2*t + (m1_1**2*m1_2**2 + m1_1*m1_2)*t**2
```

---

<a id="mqtools.identify_algebra"></a>

### 4.2 `identify_algebra`

```python
mqtools.identify_algebra(
    expr: Any,
    source_fugacities: Any = None,
    target_fugacities: Any = None,
    depth: int = 3,
    nodes: Any = None,
    allow_inverses: bool = False,
    return_all: bool = False,
    verbose: bool = False,
    power: int | float | None = None,
    use_pl: bool = False,
    orthosymplectic: bool = False,
    _full_series: tuple | None = None,
    warn: bool = True,
) -> AlgebraMatch | list[AlgebraMatch] | None
```

`identify_algebra` determines the global symmetry Lie algebra $\mathfrak{g}$ from a spin-1 moment-map character $\chi(\mathbf{z})$ or a refined [`SeriesResult`](series_result.md#mqtools.SeriesResult) over four progressive search depths. Depths 1 and 2 check unbranched adjoint characters. When `orthosymplectic=True`, the search also matches $\mathbb{Z}_2$-graded decompositions $\mathfrak{g} = \mathfrak{g}_+ \oplus \mathfrak{g}_-$ induced by inner or outer involutions, while leaving `nodes=None` bounds candidate parent ranks by $\max(k + 4, 8)$ with at most four $\mathfrak{u}(1)$ summands. Let us summarize the branched subalgebra search next. At Depth 3, composite parents with pairwise distinct semisimple factors are skipped, and a breadth-first search explores up to $64$ subalgebra states (of path length at most $5$) subject to the term bound $n_{\text{terms}}(\chi_{\text{in}}) \le n_{\text{terms}}(\chi_{\mathfrak{h}})$. Regular ($R$) and special ($S$) branchings are permitted only during the first two steps on states with at most two semisimple factors, whereas steps $3$ and $4$ apply diagonal ($D$) contractions on repeated simple factors. Finally, Depth 4 tests unrefined fugacity specializations, i.e., monomial identifications reducing the active Cartan rank. We restrict these Depth 4 checks to candidate parents and Depth 3 states within two branching steps whose active specialization pool satisfies $\lvert \text{pool} \rvert^{r_{\text{active}}} \le 2 \times 10^6$.

##### Parameters

- **`expr`** (`sympy.Expr | SeriesResult`): Spin-1 character Laurent polynomial or graded [`SeriesResult`](series_result.md#mqtools.SeriesResult).
- **`source_fugacities`** (`Sequence | str | None`, default `None`): Source fugacity symbols (detected from `expr` when `None`).
- **`target_fugacities`** (`Sequence | str | None`, default `None`): Target fugacity symbols or string prefix (`y_1, ..., y_k` when `None`).
- **`depth`** (`int`, default `3`): Maximum search depth in `{1, 2, 3, 4}`.
- **`nodes`** (`int | Quiver | None`, default `None`): Node count or [`Quiver`](quiver.md#mqtools.Quiver) bounding maximal rank and $\mathfrak{u}(1)$ factors, or `None`.
- **`allow_inverses`** (`bool`, default `False`): Include inverse monomials $z_i^{-1}$ in Depth `4` unrefinement pools when `True`.
- **`return_all`** (`bool`, default `False`): Return all matching [`AlgebraMatch`](#mqtools.AlgebraMatch) candidates when `True`.
- **`verbose`** (`bool`, default `False`): Print search progress at each depth when `True`.
- **`power`** (`int | float | None`, default `None`): $t$-exponent from which to extract the spin-1 character when `expr` is a graded series, or `None`.
- **`use_pl`** (`bool`, default `False`): Extract the spin-1 generator character from $\mathrm{PL}[\mathrm{HS}]$ to remove lower-spin free hypermultiplets when `True`.
- **`orthosymplectic`** (`bool`, default `False`): Match $\mathbb{Z}_2$-graded characters $d_+ + d_- \omega$ ($\omega^2 = 1$) over inner and outer involutions of reductive Lie algebras.
- **`_full_series`** (`tuple | None`, default `None`): Optional `(series_expr, grading_var, adj_deg)` tuple used to orthogonalize $\mathfrak{u}(1)$ charges at higher order.
- **`warn`** (`bool`, default `True`): Issue `MqtoolsWarning` on Depth `4` specialization matches that have not been checked at higher order when `True`.

##### Returns

- **`AlgebraMatch | list[AlgebraMatch] | None`**: Best [`AlgebraMatch`](#mqtools.AlgebraMatch) (or list when `return_all=True`, or `None` if unmatched).

```python
import mqtools as mq

q = mq.dynkin_quiver("A2", affine=True)
hs = q.coulomb_hs(order=2, refined=True, decoupling_node=0)
m = mq.identify_algebra(hs)
print(m.algebra, m.mapping)
```

```text
A2 {z1: 1/(y1*y2), z2: y2**2/y1}
```

---

<a id="mqtools.find_fugacity_mapping"></a>

### 4.3 `find_fugacity_mapping`

```python
mqtools.find_fugacity_mapping(
    source_expr: Any,
    source_fugacities: Any,
    target_expr: Any,
    target_fugacities: Any,
) -> dict | None
```

`find_fugacity_mapping` determines the Laurent monomial substitution $z_i \mapsto \prod_j y_j^{M_{ij}}$ mapping a character polynomial `source_expr` in `source_fugacities` onto `target_expr` in `target_fugacities` by matching simple-root exponent bases.

##### Parameters

- **`source_expr`** (`sympy.Expr | SeriesResult`): Source character polynomial.
- **`source_fugacities`** (`Sequence`): Ordered source fugacity variables.
- **`target_expr`** (`sympy.Expr | SeriesResult`): Target character polynomial.
- **`target_fugacities`** (`Sequence`): Ordered target fugacity variables.

##### Returns

- **`dict | None`**: Dictionary mapping each symbol in `source_fugacities` to a monomial in `target_fugacities`, or `None` if no isomorphism exists.

```python
import mqtools as mq

z1, z2 = mq.symbols("z1 z2")
y1, y2 = mq.symbols("y1 y2")
src = 2 + z1 + 1 / z1 + z2 + 1 / z2 + z1 * z2 + 1 / (z1 * z2)
tgt = mq.adjoint_character("A2", [y1, y2])
print(mq.find_fugacity_mapping(src, [z1, z2], tgt, [y1, y2]))
```

```text
{z1: 1/(y1*y2), z2: y2**2/y1}
```

---

<a id="mqtools.irrep_character"></a>

### 4.4 `irrep_character`

```python
mqtools.irrep_character(
    algebra: Any,
    highest_weight: Any,
    fugacities: Any = None,
    slansky: bool = False,
) -> SeriesResult
```

`irrep_character` computes the Weyl character polynomial of an irreducible representation $V(\Lambda)$ in fundamental-weight fugacities $\mathbf{z} = (z_1, \dots, z_r)$, defined by

$$
\chi_\Lambda^{\mathfrak{g}}(\mathbf{z}) = \sum_{\mu \in \Omega(\Lambda)} m_\Lambda(\mu) \prod_{i=1}^r z_i^{\mu_i} \, ,
$$

and returns it wrapped in a [`SeriesResult`](series_result.md#mqtools.SeriesResult).

##### Parameters

- **`algebra`** (`str | RootSpace`): Lie algebra label or [`RootSpace`](#mqtools.RootSpace).
- **`highest_weight`** (`Sequence[int] | str | int`): Highest-weight Dynkin labels or representation input.
- **`fugacities`** (`Sequence | str | None`, default `None`): Fugacity variables or prefix string (defaults to `z1, ..., zr`).
- **`slansky`** (`bool`, default `False`): Interpret Dynkin coordinates in Slansky numbering when `True`.

##### Returns

- **`SeriesResult`**: Weyl character Laurent polynomial $\chi_\Lambda^{\mathfrak{g}}(\mathbf{z})$.

```python
import mqtools as mq

chi = mq.irrep_character("A2", (1, 0), "x")
print(chi, "| dim:", chi.subs(x1=1, x2=1))
```

```text
x1 + 1/x2 + x2/x1 | dim: 3
```

---

<a id="mqtools.adjoint_character"></a>

### 4.5 `adjoint_character`

```python
mqtools.adjoint_character(
    algebra: Any,
    fugacities: Any = None,
    slansky: bool = False,
) -> SeriesResult
```

`adjoint_character` computes the adjoint representation character $\chi_{\mathrm{adj}}^{\mathfrak{g}}(\mathbf{z}) = \mathrm{rk}(\mathfrak{g}) + \sum_{\alpha \in \Phi(\mathfrak{g})} \mathbf{z}^\alpha$ for a simple, semisimple, or reductive Lie algebra `algebra`, splitting `fugacities` over direct-sum factors.

##### Parameters

- **`algebra`** (`str | RootSpace`): Simple, semisimple, or reductive Lie algebra string (such as `"A2"`, `"E6"`, or `"A1 + U1"`) or [`RootSpace`](#mqtools.RootSpace).
- **`fugacities`** (`Sequence | str | None`, default `None`): Fugacity variables of length $\mathrm{rk}(\mathfrak{g})$ or string prefix.
- **`slansky`** (`bool`, default `False`): Compute in Slansky Dynkin coordinates when `True`.

##### Returns

- **`SeriesResult`**: Adjoint character polynomial wrapped in [`SeriesResult`](series_result.md#mqtools.SeriesResult).

```python
import mqtools as mq

chi = mq.adjoint_character("A1 + U1", "x")
print(chi)
```

```text
x1**2 + 2 + x1**(-2)
```

---

<a id="mqtools.make_character"></a>

### 4.6 `make_character`

```python
mqtools.make_character(
    configs: Any,
    fugacities: Any = None,
    third_arg: Any = None,
    slansky: bool = False,
) -> list[SeriesResult] | SeriesResult
```

`make_character` constructs either a list of adjoint characters for a sequence of algebra strings `configs` or a linear combination $\sum_\Lambda c_\Lambda \chi_\Lambda(\mathbf{z})$ from a highest-weight multiplicity dictionary on a single Lie algebra.

##### Parameters

- **`configs`** (`Sequence[str] | str`): Sequence of Lie algebra strings (for batch adjoint characters) or a single Lie algebra string (when `fugacities` is a weight-multiplicity mapping).
- **`fugacities`** (`Any`, default `None`): Fugacity variables in batch mode, or `{highest_weight: multiplicity}` dictionary in single-algebra mode.
- **`third_arg`** (`Any`, default `None`): Fugacity variables when `fugacities` holds a weight-multiplicity dictionary.
- **`slansky`** (`bool`, default `False`): Use Slansky root numbering when `True`.

##### Returns

- **`list[SeriesResult] | SeriesResult`**: Computed character polynomial(s).

```python
import mqtools as mq

chi = mq.make_character("A1", {(2,): 1, (0,): 1}, "x")
print(chi)
```

```text
x1**2 + 2 + x1**(-2)
```

---

<a id="mqtools.character_decomposition"></a>

### 4.7 `character_decomposition`

```python
mqtools.character_decomposition(
    expr: Any,
    fugacities: Any = None,
    algebra: Any = "A",
    max_iter: int | None = None,
    slansky: bool = False,
) -> RepSum
```

`character_decomposition` decomposes a Weyl-invariant Laurent polynomial `expr` into a [`RepSum`](#mqtools.RepSum) $\bigoplus_\Lambda c_\Lambda V(\Lambda)$ of `algebra` by subtracting dominant highest-weight characters until the remainder vanishes.

##### Parameters

- **`expr`** (`sympy.Expr | SeriesResult`): Character polynomial expanded in fundamental-weight fugacities.
- **`fugacities`** (`Sequence | str | None`, default `None`): Fugacity variables (detected from `expr` when `None`).
- **`algebra`** (`str | RootSpace`, default `"A"`): Target Lie algebra label or [`RootSpace`](#mqtools.RootSpace).
- **`max_iter`** (`int | None`, default `None`): Upper bound on the number of highest-weight subtraction steps, or `None`.
- **`slansky`** (`bool`, default `False`): Return [`RepSum`](#mqtools.RepSum) keys in Slansky numbering when `True`.

##### Returns

- **`RepSum`**: Irreducible character decomposition of `expr`.

```python
import mqtools as mq

chi_3 = mq.irrep_character("A2", (1, 0), "x")
dec = mq.character_decomposition(chi_3.expr**2, "x", algebra="A2")
print(dec.dim, dec.by_name)
```

```text
9 {'6': 1, '\\overline{3}': 1}
```

---

<a id="mqtools.highest_weights_from"></a>

### 4.8 `highest_weights_from`

```python
mqtools.highest_weights_from(
    expr: Any,
    fugacities: Any = None,
    algebra: Any = "A",
    slansky: bool = False,
) -> list[HighestWeight]
```

`highest_weights_from` decomposes `expr` into irreducible characters of `algebra` using [`character_decomposition`](#mqtools.character_decomposition) and returns the distinct dominant [`HighestWeight`](#mqtools.HighestWeight) tuples of all irreducible summands.

##### Parameters

- **`expr`** (`sympy.Expr | SeriesResult`): Character Laurent polynomial in `fugacities`.
- **`fugacities`** (`Sequence | str | None`, default `None`): Fugacity symbols or prefix string.
- **`algebra`** (`str | RootSpace`, default `"A"`): Target Lie algebra label or [`RootSpace`](#mqtools.RootSpace).
- **`slansky`** (`bool`, default `False`): Interpret and return Dynkin tuples in Slansky ordering when `True`.

##### Returns

- **`list[HighestWeight]`**: Dominant highest-weight tuples of all irreducible constituents in `expr`.

```python
import mqtools as mq

chi = mq.adjoint_character("B2", "x")
print(mq.highest_weights_from(chi, "x", algebra="B2"))
```

```text
[10: (0, 2)]
```

---

<a id="mqtools.monomial_coefficient"></a>

### 4.9 `monomial_coefficient`

```python
mqtools.monomial_coefficient(
    expr: Any,
    fugacities: Any,
    exponents: Any = None,
) -> sp.Expr
```

`monomial_coefficient` extracts the coefficient of the target Laurent monomial $\prod_{i=1}^r z_i^{e_i}$ from a multivariate polynomial or [`SeriesResult`](series_result.md#mqtools.SeriesResult) `expr`.

##### Parameters

- **`expr`** (`sympy.Expr | SeriesResult`): Multivariate Laurent polynomial.
- **`fugacities`** (`Sequence | dict`): Ordered fugacity symbols, or a `{var: exponent}` mapping when `exponents=None`.
- **`exponents`** (`Sequence[int] | int | None`, default `None`): Target integer exponent tuple matching `fugacities`.

##### Returns

- **`sympy.Expr`**: Coefficient multiplying $\prod_i z_i^{e_i}$ in `expr`.

```python
import mqtools as mq

chi = mq.adjoint_character("A2", ["x1", "x2"])
print(mq.monomial_coefficient(chi, ["x1", "x2"], (0, 0)))
```

```text
2
```

---

<a id="mqtools.star_product"></a>

### 4.10 `star_product`

```python
mqtools.star_product(
    matrix: Any,
    fugacities: Any = None,
) -> list[sp.Expr]
```

`star_product` computes the row-wise Laurent monomials $\prod_{j=1}^r z_j^{M_{ij}}$ mapping an iterable of lattice weight or root vectors `matrix` to symbolic monomials in `fugacities`.

##### Parameters

- **`matrix`** (`Iterable[Sequence[int | float]]`): Sequence or 2D array of weight/root coordinate vectors.
- **`fugacities`** (`Sequence | sympy.Expr | str | None`, default `None`): Fugacity symbols or prefix string (defaults to `z1, ..., zr`).

##### Returns

- **`list[sympy.Expr]`**: Symbolic Laurent monomials corresponding to the rows of `matrix`.

```python
import mqtools as mq

rs = mq.RootSpace("A2")
print(mq.star_product(rs.positive_roots, ["x1", "x2"]))
```

```text
[x1**2/x2, x1*x2, x2**2/x1]
```

---

## 5. Diagram Automorphisms, Kac Classification & Chevalley Lifts

<a id="mqtools.KacAutomorphism"></a>

### 5.1 `KacAutomorphism`

```python
class mqtools.KacAutomorphism(
    algebra: str,
    order: int,
    effective_order: int,
    twist: int,
    kac_labels: tuple[int, ...],
    slansky: bool = False,
)
```

`KacAutomorphism` describes a finite-order automorphism $\sigma : \mathbb{Z}_N \to \mathrm{Aut}(\mathfrak{g})$ parametrized by non-negative integer Kac coordinates $\mathbf{s} = (s_0, s_1, \dots, s_m)$ on the affine Kac--Moody diagram $\mathfrak{g}^{(\ell)}$, whose cyclic period satisfies

$$
N = \ell \sum_{i=0}^m a_i s_i \, ,
$$

with $\ell \in \{1, 2, 3\}$ and adjoint effective order $N / \gcd(s_0, \dots, s_m)$. Here, zero-label nodes determine the reductive fixed-point subalgebra $\mathfrak{g}^\sigma$.

##### Parameters

- **`algebra`** (`str`): Standard simple Cartan--Killing label (`"A2"`, `"D4"`, `"E6"`).
- **`order`** (`int`): Cyclic period $N = \ell \sum_{i=0}^m a_i s_i$.
- **`effective_order`** (`int`): Order of the image automorphism in $\mathrm{Aut}(\mathfrak{g})$.
- **`twist`** (`int`): Diagram twist order $\ell \in \{1, 2, 3\}$ (`1` for inner automorphisms, `2` or `3` for outer automorphisms).
- **`kac_labels`** (`tuple[int, ...]`): Non-negative Kac integers $(s_0, \dots, s_m)$ with $s_0$ on the affine node `0`.
- **`slansky`** (`bool`, default `False`): Whether untwisted finite nodes follow Slansky numbering.

#### 5.1.1 Key Attributes & Methods

| Attribute / Method | Type / Signature | Description |
| :--- | :--- | :--- |
| `algebra` / `slansky` | `str` / `bool` | Standard simple Cartan--Killing label and finite-node numbering convention |
| `order` / `effective_order` / `twist` | `int` | Cyclic period $N = \ell \sum_{i=0}^m a_i s_i$, adjoint order $N / \gcd(\mathbf{s})$, and twist $\ell \in \{1, 2, 3\}$ |
| `kac_labels` | `tuple[int, ...]` | Non-negative Kac integers $(s_0, s_1, \dots, s_m)$ with $s_0$ on node `0` |
| `active_nodes` / `zero_nodes` | `tuple[int, ...]` | Sorted extended node indices with $s_i > 0$ (`active_nodes`) and $s_i = 0$ (`zero_nodes`) |
| `is_inner` / `is_outer` / `is_faithful` | `bool` | Inner ($\ell = 1$), outer ($\ell > 1$), and injectivity ($\gcd(\mathbf{s}) = 1$) predicates |
| `fixed_subalgebra` / `fixed_semisimple_part` / `fixed_u1_rank` | `str` / `str` / `int` | Reductive fixed-point subalgebra $\mathfrak{g}^\sigma = [\mathfrak{g}^\sigma, \mathfrak{g}^\sigma] \oplus \mathfrak{u}(1)^z$ from zero-label nodes |
| `grading_dimensions` | `tuple[int, ...]` | Eigenspace dimensions $(\dim \mathfrak{g}_0, \dots, \dim \mathfrak{g}_{N-1})$ summing to $\dim(\mathfrak{g})$ |
| `coweight` | `tuple[int, ...] \| None` | Finite fundamental coweight $(s_1, \dots, s_r)$ when $\ell = 1$, or `None` when $\ell > 1$ |
| `in_bourbaki()` / `in_slansky()` | `() -> KacAutomorphism` | Equivalent `KacAutomorphism` converted to Bourbaki (`slansky=False`) or Slansky (`slansky=True`) ordering |
| `lifting_obstruction(global_group=None, *, order=None, warn=True)` | `lifting_obstruction(...) -> LiftingObstruction` | Degree-2 Stiefel--Whitney lifting obstruction on `global_group` |
| `plot_dynkin(**kwargs)` | `plot_dynkin(**kwargs) -> Figure \| None` | Plot the Kac-labeled affine Dynkin diagram |
| `summary()` / `save(path, format=None, **kwargs)` | `str` / `Path` | Multi-line text summary and `.mqdb` / `.json` / `.pkl` file storage |

```python
import mqtools as mq

ka = mq.KacAutomorphism("E6", 2, 2, 1, (0, 0, 1, 0, 0, 0, 0))
print(ka.is_inner, ka.fixed_subalgebra, ka.grading_dimensions)
```

```text
True A1 + A5 (38, 40)
```

---

<a id="mqtools.kac_automorphism"></a>

### 5.2 `kac_automorphism`

```python
mqtools.kac_automorphism(
    algebra: str | RootSpace,
    kac_labels: Sequence[int],
    *,
    twist: int | None = None,
    slansky: bool | None = None,
) -> KacAutomorphism
```

`kac_automorphism` constructs and checks a [`KacAutomorphism`](#mqtools.KacAutomorphism) from its Kac label tuple `kac_labels`, computing $N = \ell \sum_{i=0}^m a_i s_i$ and the adjoint effective order from the Kac marks of $\mathfrak{g}^{(\ell)}$.

##### Parameters

- **`algebra`** (`str | RootSpace`): Simple Lie algebra or twisted affine string (`"E6"`, `"E6^(2)"`, `"D4^(3)"`) or [`RootSpace`](#mqtools.RootSpace).
- **`kac_labels`** (`Sequence[int]`): Non-negative Kac integers $(s_0, \dots, s_m)$ not all zero.
- **`twist`** (`int | None`, default `None`): Outer diagram twist $\ell \in \{1, 2, 3\}$ (inferred from `algebra` when `None`, else `1`).
- **`slansky`** (`bool | None`, default `None`): Slansky numbering flag for untwisted $\ell = 1$ finite nodes.

##### Returns

- **`KacAutomorphism`**: Finite-order Kac automorphism object.

```python
import mqtools as mq

ka = mq.kac_automorphism("E6", (0, 1, 0, 0, 0), twist=2)
print(ka.order, ka.twist, ka.fixed_subalgebra, ka.grading_dimensions)
```

```text
4 2 A1 + B3 (24, 16, 22, 16)
```

---

<a id="mqtools.kac_automorphisms"></a>

### 5.3 `kac_automorphisms`

```python
mqtools.kac_automorphisms(
    algebra: str | RootSpace,
    order: int,
    *,
    twist: int | None = None,
    faithful_only: bool = True,
    adjoint_faithful: bool = False,
    include_outer: bool = True,
    conjugacy: str | GlobalLieGroup = "aut",
    slansky: bool | None = None,
) -> list[KacAutomorphism]
```

`kac_automorphisms` classifies finite-order automorphisms of a simple Lie algebra `algebra` of period `order` by enumerating Kac label tuples $\mathbf{s}$ on $\mathfrak{g}^{(\ell)}$ and taking equivalence classes under $\mathrm{Aut}(\mathfrak{g})$, $\mathrm{Inn}(\mathfrak{g})$, or $\mathrm{Ad}_G$-conjugacy.

##### Parameters

- **`algebra`** (`str | RootSpace`): Simple Lie algebra or twisted affine string or [`RootSpace`](#mqtools.RootSpace).
- **`order`** (`int`): Positive cyclic period $N \ge 1$.
- **`twist`** (`int | None`, default `None`): Restrict to a single twist $\ell \in \{1, 2, 3\}$ when given.
- **`faithful_only`** (`bool`, default `True`): Keep only actions whose image has order equal to `order` in $\mathrm{Aut}(\mathfrak{g})$ ($\gcd(s_0, \dots, s_m) = 1$) for `"aut"`/`"inn"`/`"none"`, or order equal to `order` in $G = \widetilde{G}/Z_{\mathrm{quot}}$ when `conjugacy` is a [`GlobalLieGroup`](#mqtools.GlobalLieGroup).
- **`adjoint_faithful`** (`bool`, default `False`): Require $\gcd(s_0, \dots, s_m) = 1$ (so that the image has order equal to `order` in $G_{\mathrm{ad}}$) even when `conjugacy` is a [`GlobalLieGroup`](#mqtools.GlobalLieGroup).
- **`include_outer`** (`bool`, default `True`): Include outer twists $\ell \in \{2, 3\}$ dividing `order` when `twist=None`.
- **`conjugacy`** (`str | GlobalLieGroup`, default `"aut"`): Equivalence relation (`"aut"`, `"inn"`, `"none"`, or a [`GlobalLieGroup`](#mqtools.GlobalLieGroup) / global group string for $G$-conjugacy of $\mathbb{Z}_N \to G$; for $\ell > 1$ on $D_4$, `"inn"` classifies classes within the standard pinned outer coset $D_4^{(2)}$).
- **`slansky`** (`bool | None`, default `None`): Slansky numbering convention for untwisted finite nodes.

##### Returns

- **`list[KacAutomorphism]`**: Representative [`KacAutomorphism`](#mqtools.KacAutomorphism) objects.

```python
import mqtools as mq

auts = mq.kac_automorphisms("E6", 2)
print([(a.twist, a.kac_labels, a.fixed_subalgebra) for a in auts])
```

```text
[(1, (1, 1, 0, 0, 0, 0, 0), 'D5 + U1'), (1, (0, 0, 1, 0, 0, 0, 0), 'A1 + A5'), (2, (1, 0, 0, 0, 0), 'F4'), (2, (0, 0, 0, 0, 1), 'C4')]
```

---

<a id="mqtools.outer_automorphism_group"></a>

### 5.4 `outer_automorphism_group`

```python
mqtools.outer_automorphism_group(
    algebra: str | RootSpace,
    *,
    allow_factor_permutations: bool = True,
    slansky: bool | None = None,
) -> SymmetryGroup
```

`outer_automorphism_group` returns the finite Dynkin diagram symmetry group $\mathrm{Out}(\mathfrak{g}) \cong \mathrm{Aut}(\mathfrak{g}) / \mathrm{Inn}(\mathfrak{g})$ as a [`SymmetryGroup`](core.md#mqtools.SymmetryGroup) acting on `1`-based finite simple-root indices `[1, ..., r]`.

##### Parameters

- **`algebra`** (`str | RootSpace`): Simple or semisimple Lie algebra label or [`RootSpace`](#mqtools.RootSpace).
- **`allow_factor_permutations`** (`bool`, default `True`): Include permutations exchanging isomorphic simple ideals on semisimple algebras when `True`.
- **`slansky`** (`bool | None`, default `None`): Express node permutations in Slansky numbering when `True`.

##### Returns

- **`SymmetryGroup`**: Finite outer automorphism group in disjoint cycle notation.

```python
import mqtools as mq

out = mq.outer_automorphism_group("D4")
print(out.name, out.order, out.cycle_strings())
```

```text
S3 6 ['id', '(1 3)', '(1 3 4)', '(1 4)', '(1 4 3)', '(3 4)']
```

---

<a id="mqtools.affine_diagram_automorphisms"></a>

### 5.5 `affine_diagram_automorphisms`

```python
mqtools.affine_diagram_automorphisms(
    algebra: str | RootSpace,
    *,
    twist: int | None = None,
    inner_only: bool = False,
    allow_factor_permutations: bool = True,
    slansky: bool | None = None,
) -> SymmetryGroup
```

`affine_diagram_automorphisms` returns the full automorphism group $\mathrm{Aut}(\widetilde{D}(\mathfrak{g}^{(\ell)}))$ of an untwisted or twisted affine Dynkin diagram (or its normal inner subgroup $\Omega(\mathfrak{g}) \cong Z(\widetilde{G})$ when `inner_only=True`) as a [`SymmetryGroup`](core.md#mqtools.SymmetryGroup) on `0`-based extended node indices.

##### Parameters

- **`algebra`** (`str | RootSpace`): Simple or semisimple Lie algebra label (with optional `"^(ell)"` suffix) or [`RootSpace`](#mqtools.RootSpace).
- **`twist`** (`int | None`, default `None`): Diagram twist $\ell \in \{1, 2, 3\}$ (defaults to `1` or inline suffix).
- **`inner_only`** (`bool`, default `False`): Restrict to the inner diagram subgroup $\Omega(\mathfrak{g}) \cong Z(\widetilde{G})$ when `True` (requires $\ell = 1$).
- **`allow_factor_permutations`** (`bool`, default `True`): Allow factor-exchange permutations on semisimple algebras when `True`.
- **`slansky`** (`bool | None`, default `None`): Use Slansky finite-node numbering when `True`.

##### Returns

- **`SymmetryGroup`**: Affine diagram automorphism group in disjoint cycle notation.

```python
import mqtools as mq

full = mq.affine_diagram_automorphisms("D4")
inn = mq.affine_diagram_automorphisms("D4", inner_only=True)
print((full.name, full.order), (inn.name, inn.order))
```

```text
('S4', 24) ('Z2 x Z2', 4)
```

---

<a id="mqtools.AffineDiagramHomomorphism"></a><a id="mqtools.AffineDiagramHomomorphism.fixed_point_subalgebra"></a><a id="mqtools.AffineDiagramHomomorphism.subgroups_summary"></a>

### 5.6 `AffineDiagramHomomorphism`

```python
class mqtools.AffineDiagramHomomorphism(
    algebra: str | RootSpace,
    *,
    allow_factor_permutations: bool = True,
    slansky: bool | None = None,
)
```

`AffineDiagramHomomorphism` constructs Carter's Chevalley-basis homomorphism $\hat{\rho} : \mathrm{Aut}(\widetilde{D}(\mathfrak{g})) \to \mathrm{Aut}(\mathfrak{g}) \subset \mathrm{GL}(\mathfrak{g})$, lifting untwisted affine diagram symmetries to integer matrices on the $\dim(\mathfrak{g})$-dimensional Chevalley basis. Given any cyclic or non-abelian diagram subgroup $H \le \mathrm{Aut}(\widetilde{D}(\mathfrak{g}))$, we obtain the fixed-point subalgebra $\mathfrak{g}^{\hat{\rho}(H)} = \mathrm{Im}(P_H)$ from the idempotent Reynolds projector

$$
P_H = \frac{1}{\lvert H \rvert} \sum_{h \in H} \hat{\rho}(h) \, ,
$$

which averages the lifted matrices over all elements of $H$. This projection handles non-abelian wreathing symmetries (such as $S_3$ or $S_4$ on $D_4$) without restricting to single cyclic generators.

##### Parameters

- **`algebra`** (`str | RootSpace`): Simple or semisimple Lie algebra string (`"D4"`, `"E6"`, `"A2 + A2"`) or [`RootSpace`](#mqtools.RootSpace).
- **`allow_factor_permutations`** (`bool`, default `True`): Include symmetries permuting isomorphic simple factors when `True`.
- **`slansky`** (`bool | None`, default `None`): Use Slansky node numbering when `True`.

#### 5.6.1 Key Attributes & Methods

| Attribute / Method | Type / Signature | Description |
| :--- | :--- | :--- |
| `algebra` / `components` / `slansky` | `str` / `tuple[str, ...]` / `bool` | Standard Lie algebra string, simple factor labels, and node-numbering convention |
| `dimension` | `int` | Total Chevalley basis dimension $\dim(\mathfrak{g})$ |
| `nodes` / `component_node_ranges` | `tuple[int, ...]` / `tuple[tuple[int, ...], ...]` | Global `0`-based extended node domain and per-component node slices |
| `group` / `inner_group` / `outer_group` | `SymmetryGroup` | Full affine diagram group $\mathrm{Aut}(\widetilde{D}(\mathfrak{g}))$, normal inner subgroup $\Omega(\mathfrak{g})$, and outer subgroup |
| `align_quiver(quiver)` | `align_quiver(quiver) -> dict[int, int]` | Node bijection `{quiver_node: cartan_node}` from an unframed affine [`Quiver`](quiver.md#mqtools.Quiver) |
| `from_quiver_symmetry(quiver, subgroup)` | `from_quiver_symmetry(...) -> SymmetryGroup` | Translate a quiver-indexed symmetry element or subgroup onto `self.nodes` |
| `is_inner(elem_or_subgroup, *, quiver=None)` | `is_inner(...) -> bool` | Test whether an element or subgroup lifts into $\mathrm{Inn}(\mathfrak{g})$ ($\Omega(\mathfrak{g})$) |
| `outer_order(elem, *, quiver=None)` | `outer_order(...) -> int` | Order of $[\hat{\rho}(\text{elem})]$ in $\mathrm{Out}(\mathfrak{g}) = \mathrm{Aut}(\mathfrak{g}) / \mathrm{Inn}(\mathfrak{g})$ |
| `matrix(elem, *, quiver=None)` | `matrix(...) -> numpy.ndarray` | Integer $\dim(\mathfrak{g}) \times \dim(\mathfrak{g})$ Chevalley matrix $\hat{\rho}(\text{elem})$ |
| `projector(subgroup, *, quiver=None)` | `projector(...) -> numpy.ndarray` | Idempotent Reynolds projector $P_H$ onto $\mathfrak{g}^{\hat{\rho}(H)}$ |
| `fixed_point_subalgebra(subgroup, *, quiver=None)` | `fixed_point_subalgebra(...) -> str` | Standard Cartan--Killing string of the reductive fixed-point subalgebra $\mathfrak{g}^{\hat{\rho}(H)}$ |
| `conjugacy_classes_of_subgroups()` | `() -> list[SymmetryGroup]` | Representatives of all $\mathrm{Aut}(\widetilde{D}(\mathfrak{g}))$-conjugacy classes of subgroups |
| `subgroups_summary(*, up_to_conjugacy=True)` | `subgroups_summary(...) -> list[dict[str, Any]]` | Tabulate fixed-point subalgebras over subgroup conjugacy classes (or all subgroups) |
| `to_kac_automorphism(elem, *, conjugacy="aut", quiver=None)` | `to_kac_automorphism(...) -> KacAutomorphism` | Convert a simple diagram element into [`KacAutomorphism`](#mqtools.KacAutomorphism) coordinates |
| `lifting_obstruction(subgroup, global_group=None, *, order=None, quiver=None, warn=True)` | `lifting_obstruction(...) -> LiftingObstruction` | Compute the Stiefel--Whitney [`LiftingObstruction`](#mqtools.LiftingObstruction) of `subgroup` |
| `summary()` / `save(path, format=None, **kwargs)` | `str` / `Path` | Multi-line text summary and `.mqdb` / `.json` / `.pkl` file storage |

```python
import mqtools as mq

hom = mq.AffineDiagramHomomorphism("D4")
print(hom.dimension, hom.group.name, len(hom.subgroups_summary()))
print("Full S4 fixed subalgebra:", hom.fixed_point_subalgebra(hom.group))
```

```text
28 S4 11
Full S4 fixed subalgebra: A2
```

---

<a id="mqtools.canonical_automorphism_lift"></a>

### 5.7 `canonical_automorphism_lift`

```python
mqtools.canonical_automorphism_lift(
    algebra: str | RootSpace,
    *,
    allow_factor_permutations: bool = True,
    slansky: bool | None = None,
) -> AffineDiagramHomomorphism
```

`canonical_automorphism_lift` constructs Carter's Chevalley-basis lift [`AffineDiagramHomomorphism`](#mqtools.AffineDiagramHomomorphism) $\hat{\rho} : \mathrm{Aut}(\widetilde{D}(\mathfrak{g})) \to \mathrm{Aut}(\mathfrak{g})$ for a simple or semisimple Lie algebra `algebra`.

##### Parameters

- **`algebra`** (`str | RootSpace`): Simple or semisimple Lie algebra label or [`RootSpace`](#mqtools.RootSpace).
- **`allow_factor_permutations`** (`bool`, default `True`): Include factor-exchange diagram symmetries on semisimple algebras when `True`.
- **`slansky`** (`bool | None`, default `None`): Use Slansky finite-node numbering when `True`.

##### Returns

- **`AffineDiagramHomomorphism`**: Chevalley lift object for `algebra`.

```python
import mqtools as mq

lift = mq.canonical_automorphism_lift("E6")
print(
    lift.group.name, lift.group.order, lift.fixed_point_subalgebra(lift.group)
)
```

```text
S3 6 D4
```

---

## 6. Global Compact Lie Groups, Centers & Discrete Anomalies

<a id="mqtools.LieGroupCenter"></a><a id="mqtools.LieGroupCenter.coweight_representative"></a><a id="mqtools.LieGroupCenter.character_phase"></a>

### 6.1 `LieGroupCenter`

```python
class mqtools.LieGroupCenter(
    algebra: str | RootSpace,
    *,
    slansky: bool | None = None,
)
```

`LieGroupCenter` represents the finite abelian center of the compact simply connected universal cover $\widetilde{G}$ of a simple or semisimple Lie algebra $\mathfrak{g}$, computed from the integer Smith normal form $U A V = \mathrm{diag}(d_1, \dots, d_r)$ of the Cartan matrix $A$ according to

$$
Z(\widetilde{G}) \cong P^\vee / Q^\vee \cong \mathbb{Z}_{d_1} \times \cdots \times \mathbb{Z}_{d_k} \, .
$$

##### Parameters

- **`algebra`** (`str | RootSpace`): Simple or semisimple Lie algebra string (`"A3"`, `"D4"`, `"E6"`, `"A2 + A1"`) or [`RootSpace`](#mqtools.RootSpace).
- **`slansky`** (`bool | None`, default `None`): Fundamental coweight numbering convention.

#### 6.1.1 Key Attributes & Methods

| Attribute / Method | Type / Signature | Description |
| :--- | :--- | :--- |
| `algebra` / `components` / `rank` / `slansky` | `str` / `tuple[str, ...]` / `int` / `bool` | Standard semisimple algebra label, simple factor tuple, total rank, and coweight convention |
| `root_space` | `RootSpace` | Bound [`RootSpace`](#mqtools.RootSpace) object in `self.slansky` ordering |
| `group_name` / `order` / `invariant_factors` | `str` / `int` / `tuple[int, ...]` | Isomorphism label (`"Z4"`, `"Z2 x Z2"`), group order $\lvert Z(\widetilde{G}) \rvert = \det(A)$, and Smith factors $> 1$ |
| `elements` / `identity` / `minuscule_nodes` | `tuple[tuple[int, ...], ...]` / `tuple[int, ...]` / `tuple[int, ...]` | Elements of $Z(\widetilde{G})$, neutral element, and `1`-based minuscule coweight indices |
| `add(z1, z2)` / `scale(scalar, z)` / `element_order(z)` | `tuple[int, ...]` / `tuple[int, ...]` / `int` | Group addition, scalar multiplication $k \cdot z$, and element order in $Z(\widetilde{G})$ |
| `project_coweight(coweight)` / `coweight_representative(element)` | `tuple[int, ...]` | Project a coweight vector onto $P^\vee / Q^\vee$ or lift a central element to a minimal coweight |
| `character_phase(weight, element, *, slansky=None)` | `character_phase(...) -> fractions.Fraction` | Fractional central character phase $\langle \Lambda, z \rangle \bmod 1 \in [0, 1)$ |
| `generate_subgroup(generators)` / `subgroups()` | `tuple[tuple[int, ...], ...]` / `tuple[tuple[tuple[int, ...], ...], ...]` | Subgroup generated by `generators` and complete lattice of closed subgroups $Z_{\mathrm{quot}} \subseteq Z(\widetilde{G})$ |
| `in_bourbaki()` / `in_slansky()` | `() -> LieGroupCenter` | Equivalent `LieGroupCenter` converted to Bourbaki (`slansky=False`) or Slansky (`slansky=True`) ordering |
| `summary()` / `save(path, format=None, **kwargs)` | `str` / `Path` | Multi-line text summary and `.mqdb` / `.json` / `.pkl` file storage |

```python
import mqtools as mq

ctr = mq.LieGroupCenter("D4")
print(ctr.group_name, ctr.order, ctr.elements)
```

```text
Z2 x Z2 4 ((0, 0), (0, 1), (1, 0), (1, 1))
```

---

<a id="mqtools.center_of"></a>

### 6.2 `center_of`

```python
mqtools.center_of(
    algebra: str | RootSpace,
    *,
    slansky: bool | None = None,
) -> LieGroupCenter
```

`center_of` constructs and returns the universal-cover center [`LieGroupCenter`](#mqtools.LieGroupCenter) $Z(\widetilde{G}) \cong P^\vee / Q^\vee$ of a simple or semisimple Lie algebra `algebra`.

##### Parameters

- **`algebra`** (`str | RootSpace`): Simple or semisimple Lie algebra label or [`RootSpace`](#mqtools.RootSpace).
- **`slansky`** (`bool | None`, default `None`): Fundamental coweight numbering convention.

##### Returns

- **`LieGroupCenter`**: Smith-normal-form center lattice object.

```python
import mqtools as mq

ctr = mq.center_of("E6")
print(
    ctr.group_name,
    ctr.minuscule_nodes,
    ctr.character_phase((1, 0, 0, 0, 0, 0), (1,)),
)
```

```text
Z3 (1, 6) 1/3
```

---

<a id="mqtools.GlobalLieGroup"></a><a id="mqtools.GlobalLieGroup.admits_representation"></a><a id="mqtools.GlobalLieGroup.torsion_homomorphisms"></a>

### 6.3 `GlobalLieGroup`

```python
class mqtools.GlobalLieGroup(
    algebra_or_name: str | RootSpace | GlobalLieGroup,
    quotient: Iterable[Sequence[int]] | str | None = None,
    *,
    name: str | None = None,
    slansky: bool | None = None,
)
```

We represent a compact connected semisimple group $G = \widetilde{G} / Z_{\mathrm{quot}}$ with `GlobalLieGroup`. Since $\pi_1(G) \cong Z_{\mathrm{quot}} \subseteq Z(\widetilde{G})$ and $Z(G) \cong Z(\widetilde{G}) / Z_{\mathrm{quot}}$, an irreducible representation $V(\Lambda)$ of $\mathfrak{g}$ descends to a single-valued representation of $G$ if and only if

$$
\langle \Lambda, z \rangle \equiv 0 \pmod{1} \qquad \forall\, z \in Z_{\mathrm{quot}} \, .
$$

##### Parameters

- **`algebra_or_name`** (`str | RootSpace | GlobalLieGroup`): Physics global group name (`"SO(8)"`, `"Ss(8)"`, `"PSU(3)"`, `"E6/Z3"`, `"(SU(6) x SU(4))/Z2"`), Cartan algebra string, [`RootSpace`](#mqtools.RootSpace), or `GlobalLieGroup`.
- **`quotient`** (`Iterable[Sequence[int]] | str | None`, default `None`): Central subgroup generators in $Z(\widetilde{G})$ or mode string (`"simply_connected"`, `"adjoint"`).
- **`name`** (`str | None`, default `None`): Display label string, or `None` for the standard group name.
- **`slansky`** (`bool | None`, default `None`): Fundamental coweight numbering convention.

#### 6.3.1 Key Attributes & Methods

| Attribute / Method | Type / Signature | Description |
| :--- | :--- | :--- |
| `standard_name` / `name` | `str` | Standard physics Lie group label (`"Spin(8)"`, `"SO(8)"`, `"Ss(8)"`, `"PSO(8)"`) |
| `algebra` / `components` / `rank` / `slansky` | `str` / `tuple[str, ...]` / `int` / `bool` | Standard Lie algebra string, simple factor labels, Cartan rank, and coweight convention |
| `universal_cover_center` / `quotient_subgroup` | `LieGroupCenter` / `tuple[tuple[int, ...], ...]` | Universal-cover center [`LieGroupCenter`](#mqtools.LieGroupCenter) $Z(\widetilde{G})$ and central quotient $Z_{\mathrm{quot}} \subseteq Z(\widetilde{G})$ |
| `fundamental_group` / `fundamental_group_name` / `fundamental_group_order` | `tuple[int, ...]` / `str` / `int` | Smith invariant factors, label, and order of $\pi_1(G) \cong Z_{\mathrm{quot}}$ |
| `center_invariant_factors` / `center_name` / `center_order` | `tuple[int, ...]` / `str` / `int` | Smith invariant factors, label, and order of $Z(G) \cong Z(\widetilde{G}) / Z_{\mathrm{quot}}$ |
| `is_simply_connected` / `is_adjoint` | `bool` | Whether $\pi_1(G) = 1$ (`is_simply_connected`) or $Z(G) = 1$ (`is_adjoint`) |
| `is_isomorphic_to(other)` | `is_isomorphic_to(other) -> bool` | Abstract compact Lie-group isomorphism test modulo $\mathrm{Out}(\mathfrak{g})$ and low-rank coincidences |
| `admits_representation(rep, *, slansky=None)` / `allows_representation(rep, *, slansky=None)` | `admits_representation(...) -> bool` | Test whether `rep` (`Representation`, `HighestWeight`, `RepSum`, or label) is trivial on $Z_{\mathrm{quot}}$ |
| `torsion_homomorphisms(order, *, faithful_only=True, adjoint_faithful=False, slansky=None)` | `torsion_homomorphisms(...) -> list[KacAutomorphism]` | Classify $G$-conjugacy classes of inner homomorphisms $\mathbb{Z}_{\text{order}} \to G$ |
| `lifting_obstruction(morphism, *, order=None, slansky=None, quiver=None, warn=True)` | `lifting_obstruction(...) -> LiftingObstruction` | Compute the degree-2 Stiefel--Whitney [`LiftingObstruction`](#mqtools.LiftingObstruction) into `self` |
| `in_bourbaki()` / `in_slansky()` | `() -> GlobalLieGroup` | Equivalent `GlobalLieGroup` converted to Bourbaki (`slansky=False`) or Slansky (`slansky=True`) ordering |
| `summary()` / `save(path, format=None, **kwargs)` | `str` / `Path` | Multi-line text summary and `.mqdb` / `.json` / `.pkl` file storage |

```python
import mqtools as mq

g = mq.GlobalLieGroup("SO(8)")
flags = [g.admits_representation(r) for r in ("8_v", "8_s", "8_c")]
print(g.standard_name, g.fundamental_group_name, g.center_name, flags)
```

```text
SO(8) Z2 Z2 [True, False, False]
```

---

<a id="mqtools.lie_group"></a>

### 6.4 `lie_group`

```python
mqtools.lie_group(
    algebra_or_name: str | RootSpace | GlobalLieGroup,
    quotient: Iterable[Sequence[int]] | str | None = None,
    *,
    name: str | None = None,
    slansky: bool | None = None,
) -> GlobalLieGroup
```

`lie_group` constructs a compact connected [`GlobalLieGroup`](#mqtools.GlobalLieGroup) $G = \widetilde{G} / Z_{\mathrm{quot}}$ from standard physics group notation (including diagonal semisimple quotients) or an `(algebra, quotient)` pair.

##### Parameters

- **`algebra_or_name`** (`str | RootSpace | GlobalLieGroup`): Global group label, Lie algebra label, [`RootSpace`](#mqtools.RootSpace), or `GlobalLieGroup`.
- **`quotient`** (`Iterable[Sequence[int]] | str | None`, default `None`): Central quotient generators or `"simply_connected"` / `"adjoint"`.
- **`name`** (`str | None`, default `None`): Display label for the group, or `None`.
- **`slansky`** (`bool | None`, default `None`): Fundamental coweight numbering convention.

##### Returns

- **`GlobalLieGroup`**: Compact connected Lie group object.

```python
import mqtools as mq

g = mq.lie_group("(SU(4) x SU(2))/Z2")
print(
    g.standard_name, "pi_1:", g.fundamental_group_name, "Z(G):", g.center_name
)
```

```text
(SU(4) x SU(2))/Z2 pi_1: Z2 Z(G): Z4
```

---

<a id="mqtools.global_forms"></a>

### 6.5 `global_forms`

```python
mqtools.global_forms(
    algebra: str | RootSpace,
    *,
    up_to_isomorphism: bool = False,
    slansky: bool | None = None,
) -> list[GlobalLieGroup]
```

`global_forms` enumerates all connected compact global Lie groups $G = \widetilde{G} / Z_{\mathrm{quot}}$ sharing Lie algebra `algebra`, ordered from simply connected ($Z_{\mathrm{quot}} = 1$) to adjoint ($Z_{\mathrm{quot}} = Z(\widetilde{G})$).

##### Parameters

- **`algebra`** (`str | RootSpace`): Simple or semisimple Lie algebra label or [`RootSpace`](#mqtools.RootSpace).
- **`up_to_isomorphism`** (`bool`, default `False`): When `True`, keeps one representative per abstract compact Lie-group isomorphism class under $\mathrm{Out}(\mathfrak{g})$ (collapsing $\mathrm{SO}(8)$, $\mathrm{Ss}(8)$, and $\mathrm{Sc}(8)$ under $S_3$ triality).
- **`slansky`** (`bool | None`, default `None`): Fundamental coweight numbering convention.

##### Returns

- **`list[GlobalLieGroup]`**: Global compact Lie group forms of `algebra`.

```python
import mqtools as mq

print("All D4 :", [g.standard_name for g in mq.global_forms("D4")])
print(
    "Unique :",
    [g.standard_name for g in mq.global_forms("D4", up_to_isomorphism=True)],
)
```

```text
All D4 : ['Spin(8)', 'Sc(8)', 'SO(8)', 'Ss(8)', 'PSO(8)']
Unique : ['Spin(8)', 'SO(8)', 'PSO(8)']
```

---

<a id="mqtools.simply_connected_group"></a>

### 6.6 `simply_connected_group`

```python
mqtools.simply_connected_group(
    algebra: str | RootSpace,
    *,
    slansky: bool | None = None,
) -> GlobalLieGroup
```

`simply_connected_group` returns the compact simply connected universal cover $\widetilde{G}$ ($\pi_1(\widetilde{G}) = 1$) associated with a simple or semisimple Lie algebra `algebra`.

##### Parameters

- **`algebra`** (`str | RootSpace`): Simple or semisimple Lie algebra label or [`RootSpace`](#mqtools.RootSpace).
- **`slansky`** (`bool | None`, default `None`): Fundamental coweight numbering convention.

##### Returns

- **`GlobalLieGroup`**: Simply connected compact Lie group $\widetilde{G}$.

```python
import mqtools as mq

g = mq.simply_connected_group("D5")
print(g.standard_name, g.is_simply_connected, g.center_name)
```

```text
Spin(10) True Z4
```

---

<a id="mqtools.adjoint_group"></a>

### 6.7 `adjoint_group`

```python
mqtools.adjoint_group(
    algebra: str | RootSpace,
    *,
    slansky: bool | None = None,
) -> GlobalLieGroup
```

`adjoint_group` returns the centerless adjoint Lie group $G_{\mathrm{ad}} = \widetilde{G} / Z(\widetilde{G})$ ($Z(G_{\mathrm{ad}}) = 1$, $\pi_1(G_{\mathrm{ad}}) \cong Z(\widetilde{G})$) associated with `algebra`.

##### Parameters

- **`algebra`** (`str | RootSpace`): Simple or semisimple Lie algebra label or [`RootSpace`](#mqtools.RootSpace).
- **`slansky`** (`bool | None`, default `None`): Fundamental coweight numbering convention.

##### Returns

- **`GlobalLieGroup`**: Centerless adjoint compact Lie group $G_{\mathrm{ad}}$.

```python
import mqtools as mq

g = mq.adjoint_group("A3")
print(g.standard_name, g.is_adjoint, g.fundamental_group_name)
```

```text
PSU(4) True Z4
```

---

<a id="mqtools.LiftingObstruction"></a>

### 6.8 `LiftingObstruction`

```python
class mqtools.LiftingObstruction(
    global_group: GlobalLieGroup,
    order: int,
    raw_center_element: tuple[int, ...] | None,
    lands_in_group: bool,
    cohomology_group_factors: tuple[int, ...],
    cohomology_group_name: str,
    obstruction_class: tuple[int, ...] | None,
    lifts_to_simply_connected: bool,
    is_anomaly_free: bool | None,
    inner_subgroup_order: int = 1,
    outer_quotient_order: int = 1,
    cyclic_obstructions: tuple[LiftingObstruction, ...] = (),
)
```

`LiftingObstruction` records the cohomological data returned by [`lifting_obstruction`](#mqtools.lifting_obstruction) when checking whether a discrete symmetry action is free of global anomalies. Given a morphism $\varphi : H \to G = \widetilde{G} / Z_{\mathrm{quot}}$, lifting $\varphi$ to the universal cover $\widetilde{G}$ on a cyclic subgroup $\mathbb{Z}_N \le H$ is controlled by the second Stiefel--Whitney pullback

$$
[\varphi^* \widetilde{w}_2] \in H^2(B\mathbb{Z}_N, Z_{\mathrm{quot}}) \cong Z_{\mathrm{quot}} / N\, Z_{\mathrm{quot}} \, .
$$

##### Parameters

- **`global_group`** (`GlobalLieGroup`): Target compact Lie group $G = \widetilde{G} / Z_{\mathrm{quot}}$.
- **`order`** (`int`): Cyclic period $N$ (or $\lvert H_{\mathrm{inn}} \rvert$ on diagram subgroups).
- **`raw_center_element`** (`tuple[int, ...] | None`): Universal-cover defect $[c] \in Z(\widetilde{G})$ on cyclic morphisms.
- **`lands_in_group`** (`bool`): `True` if $[c] \in Z_{\mathrm{quot}}$ so that $\varphi$ closes to the identity inside $G$.
- **`cohomology_group_factors`** (`tuple[int, ...]`) and **`cohomology_group_name`** (`str`): Smith invariant factors and group label of $H^2(B\mathbb{Z}_N, Z_{\mathrm{quot}})$.
- **`obstruction_class`** (`tuple[int, ...] | None`): Cohomology class $[\varphi^* \widetilde{w}_2] \in \prod_q \mathbb{Z}_{f_q}$ on cyclic morphisms with `lands_in_group=True`, or `None` when `lands_in_group=False` or $H_{\mathrm{inn}}$ is non-cyclic (in which case element-wise cyclic pullbacks are recorded in `cyclic_obstructions`).
- **`lifts_to_simply_connected`** (`bool`) and **`is_anomaly_free`** (`bool | None`): `True` when `lands_in_group=True` and every cyclic pullback vanishes, `False` when non-zero, or `None` for `is_anomaly_free` when `lands_in_group=False`.
- **`inner_subgroup_order`** (`int`, default `1`), **`outer_quotient_order`** (`int`, default `1`), **`cyclic_obstructions`** (`tuple[LiftingObstruction, ...]`, default `()`): Subgroup decomposition data on affine diagram symmetries.

#### 6.8.1 Key Properties & Methods

- **`.has_cohomological_obstruction`** (`bool`): `True` if `lands_in_group=True` and `lifts_to_simply_connected=False`, otherwise `False`.
- **`.is_anomalous`** (`bool | None`): `not is_anomaly_free` (`bool`) when `lands_in_group=True`, or `None` when `lands_in_group=False`.
- **`.obstruction_order`** (`int | None`): `1` when `lifts_to_simply_connected=True`, cohomological order $\ge 2$ when `lands_in_group=True` and anomalous, or `None` when `lands_in_group=False`.
- **`.summary()`** $\to$ `str` and **`.save(path, format=None, **kwargs)`** $\to$ `Path`: Multi-line text summary and `.mqdb` / `.json` / `.pkl` file storage.

```python
import mqtools as mq

aut = mq.kac_automorphism("A2", (1, 1, 1))
obs = aut.lifting_obstruction("PSU(3)")
print(
    type(obs).__name__,
    obs.cohomology_group_name,
    obs.obstruction_class,
    obs.is_anomalous,
)
```

```text
LiftingObstruction Z3 (0,) False
```

---

<a id="mqtools.lifting_obstruction"></a>

### 6.9 `lifting_obstruction`

```python
mqtools.lifting_obstruction(
    morphism: KacAutomorphism | SymmetryGroup | Sequence[Any],
    global_group: GlobalLieGroup | str | RootSpace | None = None,
    *,
    order: int | None = None,
    slansky: bool | None = None,
    quiver: Any | None = None,
    warn: bool = True,
) -> LiftingObstruction
```

`lifting_obstruction` computes the degree-2 Stiefel--Whitney (Brauer) lifting obstruction $[\varphi^* \widetilde{w}_2] \in H^2(BH, \pi_1(G))$, which tests whether a discrete symmetry morphism $\varphi : H \to G = \widetilde{G} / Z_{\mathrm{quot}}$ lifts to the simply connected cover $\widetilde{G}$ (see `arXiv:2305.08185` and `arXiv:2609.20917`).

##### Parameters

- **`morphism`** (`KacAutomorphism | SymmetryGroup | Sequence[Any]`): Inner [`KacAutomorphism`](#mqtools.KacAutomorphism) (or per-factor sequence), raw untwisted Kac tuple, or affine diagram [`SymmetryGroup`](core.md#mqtools.SymmetryGroup).
- **`global_group`** (`GlobalLieGroup | str | RootSpace | None`, default `None`): Target global Lie group $G$ (mapping a `RootSpace` to its simply connected cover $\widetilde{G}$ and choosing `adjoint_group(algebra)` only when `None`).
- **`order`** (`int | None`, default `None`): Cyclic period $N$ when scaling raw Kac tuples or cyclic diagram subgroups, or `None`.
- **`slansky`** (`bool | None`, default `None`): Slansky numbering convention for raw Kac tuples.
- **`quiver`** (`Quiver | None`, default `None`): Unframed affine Dynkin [`Quiver`](quiver.md#mqtools.Quiver) mapping quiver node IDs to extended Cartan indices, or `None`.
- **`warn`** (`bool`, default `True`): Issue `MqtoolsWarning` when outer diagram symmetries are quotiented out or $H_{\mathrm{inn}}$ is non-cyclic.

##### Returns

- **`LiftingObstruction`**: Cohomological lifting-obstruction record.

```python
import mqtools as mq

o1 = mq.lifting_obstruction((1, 0, 1, 0, 0, 0, 0), "E6/Z3")
o2 = mq.lifting_obstruction((1, 1, 0, 0, 0, 1, 0), "E6/Z3")
print(
    "Order 3:",
    o1.obstruction_class,
    o1.is_anomaly_free,
    "|",
    o2.obstruction_class,
    o2.is_anomaly_free,
)
```

```text
Order 3: (0,) True | () True
```

---

<a id="mqtools.stiefel_whitney_obstruction"></a>

### 6.10 `stiefel_whitney_obstruction`

```python
mqtools.stiefel_whitney_obstruction(
    morphism: KacAutomorphism | SymmetryGroup | Sequence[Any],
    global_group: GlobalLieGroup | str | RootSpace | None = None,
    *,
    order: int | None = None,
    slansky: bool | None = None,
    quiver: Any | None = None,
    warn: bool = True,
) -> LiftingObstruction
```

`stiefel_whitney_obstruction` is an alias for [`lifting_obstruction`](#mqtools.lifting_obstruction) computing the degree-2 Stiefel--Whitney pullback $[\varphi^* \widetilde{w}_2] \in H^2(BH, \pi_1(G))$.

##### Parameters

- **`morphism`** (`KacAutomorphism | SymmetryGroup | Sequence[Any]`): Inner [`KacAutomorphism`](#mqtools.KacAutomorphism), raw Kac tuple, or affine diagram [`SymmetryGroup`](core.md#mqtools.SymmetryGroup).
- **`global_group`** (`GlobalLieGroup | str | RootSpace | None`, default `None`): Target compact global Lie group $G$.
- **`order`** (`int | None`, default `None`): Cyclic period $N$, or `None`.
- **`slansky`** (`bool | None`, default `None`): Slansky numbering convention for raw Kac tuples.
- **`quiver`** (`Quiver | None`, default `None`): Unframed affine Dynkin [`Quiver`](quiver.md#mqtools.Quiver), or `None`.
- **`warn`** (`bool`, default `True`): Issue `MqtoolsWarning` on outer or non-cyclic diagram subgroups.

##### Returns

- **`LiftingObstruction`**: Degree-2 cohomological obstruction record.

```python
import mqtools as mq

so6 = mq.stiefel_whitney_obstruction((1, 0, 1, 0), "SO(6)")
pso6 = mq.stiefel_whitney_obstruction((1, 0, 1, 0), "PSO(6)")
print(
    "SO(6):",
    so6.obstruction_class,
    so6.is_anomaly_free,
    "| PSO(6):",
    pso6.obstruction_class,
    pso6.is_anomaly_free,
)
```

```text
SO(6): None None | PSO(6): (1,) False
```

---

## 7. Visualization Functions for Lie Algebras

<a id="mqtools.plot_dynkin"></a>

### 7.1 `plot_dynkin`

```python
mqtools.plot_dynkin(
    algebra: Any,
    ax: Any = None,
    *,
    affine: bool = False,
    twist: int | None = None,
    slansky: bool | None = None,
    show_indices: bool = False,
    marks: bool | str = False,
    show_marks: bool = False,
    comarks: bool = False,
    weights: Sequence[int] | None = None,
    removed_nodes: int | Sequence[int] | None = None,
    highlight_nonzero: bool = False,
    show_legend: bool | None = None,
    title: str | None = None,
    figsize: tuple[float, float] | None = None,
    filename: str | None = None,
    save_to: str | None = None,
    dpi: int = 300,
    show: bool = True,
    return_fig: bool = False,
    node_size: int | float = 620,
    font_size: int = 10,
    edge_color: Any = "black",
    edge_width: float = 1.6,
    node_color: Any = None,
    affine_color: Any = "#f4a582",
    nonzero_color: Any = "#b8e186",
    node_alpha: float | None = None,
) -> Figure | None
```

`plot_dynkin` plots a finite, untwisted affine $\mathfrak{g}^{(1)}$, or twisted affine $\mathfrak{g}^{(\ell)}$ ($\ell \in \{2, 3\}$) Dynkin diagram with bond multiplicities $m_{ij} = \max(\lvert A_{ij} \rvert, \lvert A_{ji} \rvert)$ and long-to-short root chevrons determined from the Cartan matrix.

##### Parameters

- **`algebra`** (`Any`): Lie algebra string (`"E6"`, `"E6^(2)"`, `"D4^(3)"`), [`RootSpace`](#mqtools.RootSpace), [`Representation`](#mqtools.Representation), [`HighestWeight`](#mqtools.HighestWeight), `NilpotentOrbit`, or [`KacAutomorphism`](#mqtools.KacAutomorphism).
- **`ax`** (`Axes | None`, default `None`): Target Matplotlib `Axes` (creates a new figure when `None`).
- **`affine`** (`bool`, default `False`) and **`twist`** (`int | None`, default `None`): Draw the affine extension $\mathfrak{g}^{(\ell)}$ with affine node `0` highlighted in `affine_color`.
- **`slansky`** (`bool | None`, default `None`) and **`show_indices`** (`bool`, default `False`): Select Slansky vs. Bourbaki root numbering and toggle `1`-based textbook node indices (`0` on $\alpha_0$) inside circles.
- **`marks`** (`bool | str`, default `False`), **`show_marks`** (`bool`, default `False`), **`comarks`** (`bool`, default `False`): Display Kac marks $a_i$ (`marks=True`) or dual comarks $a_i^\vee$ (`marks="comarks"` / `comarks=True`) outside nodes.
- **`weights`** (`Sequence[int] | None`, default `None`), **`removed_nodes`** (`int | Sequence[int] | None`, default `None`), **`highlight_nonzero`** (`bool`, default `False`): Overlay external Dynkin/Kac labels, cross out Borel--de Siebenthal deleted nodes, or color non-zero weight nodes.
- **`show_legend`**, **`title`**, **`figsize`**, **`filename`** / **`save_to`**, **`dpi`**, **`show`**, **`return_fig`**: Figure legend, title, size, file export, interactive display, and `Figure` return controls.
- **`node_size`**, **`font_size`**, **`edge_color`**, **`edge_width`**, **`node_color`**, **`affine_color`**, **`nonzero_color`**, **`node_alpha`**: Marker and stroke styling parameters.

##### Returns

- **`matplotlib.figure.Figure | None`**: Constructed `Figure` when `return_fig=True`, otherwise `None`.

```python
import mqtools as mq
import matplotlib.pyplot as plt

fig = mq.plot_dynkin("E6^(2)", marks=True, show=False, return_fig=True)
print(type(fig).__name__, len(fig.axes))
plt.close(fig)
```

```text
Figure 1
```

---

<a id="mqtools.plot_dynkins"></a>

### 7.2 `plot_dynkins`

```python
mqtools.plot_dynkins(
    algebras: Iterable[Any] | Mapping[str, Any],
    *,
    titles: Sequence[str | None] | None = None,
    cols: int | None = None,
    affine: bool | Sequence[bool] = False,
    twist: int | None | Sequence[int | None] = None,
    slansky: bool | None | Sequence[bool | None] = None,
    show_indices: bool | Sequence[bool] = False,
    marks: bool | str | Sequence[bool | str] = False,
    show_marks: bool = False,
    comarks: bool = False,
    weights: Sequence[Sequence[int] | None] | None = None,
    removed_nodes: Sequence[int | Sequence[int] | None] | None = None,
    highlight_nonzero: bool = False,
    show_legend: bool | None = None,
    title: str | None = None,
    figsize: tuple[float, float] | None = None,
    filename: str | None = None,
    save_to: str | None = None,
    dpi: int = 300,
    show: bool = True,
    return_fig: bool = False,
    node_size: int | float = 420,
    font_size: int = 9,
    edge_color: Any = "black",
    edge_width: float = 1.5,
    node_color: Any = None,
    affine_color: Any = "#f4a582",
    nonzero_color: Any = "#b8e186",
    node_alpha: float | None = None,
) -> Figure | None
```

`plot_dynkins` plots a multi-panel subplot grid of finite, untwisted affine, or twisted affine Dynkin diagrams from an iterable or `{panel_title: spec}` mapping, accepting scalar or per-panel `affine`, `twist`, `slansky`, `marks`, `weights`, and `removed_nodes` options.

##### Parameters

- **`algebras`** (`Iterable[Any] | Mapping[str, Any]`): Collection of Dynkin diagram targets or `{title: target}` dictionary.
- **`titles`** (`Sequence[str | None] | None`, default `None`) and **`cols`** (`int | None`, default `None`): Explicit subplot titles and column count.
- **`affine`**, **`twist`**, **`slansky`**, **`show_indices`**, **`marks`**, **`show_marks`**, **`comarks`**, **`weights`**, **`removed_nodes`**, **`highlight_nonzero`**: Scalar or per-panel diagram configuration options forwarded to [`plot_dynkin`](#mqtools.plot_dynkin).
- **`show_legend`**, **`title`**, **`figsize`**, **`filename`** / **`save_to`**, **`dpi`**, **`show`**, **`return_fig`**, **`node_size`**, **`font_size`**, **`edge_color`**, **`edge_width`**, **`node_color`**, **`affine_color`**, **`nonzero_color`**, **`node_alpha`**: Grid layout, export, and styling controls.

##### Returns

- **`matplotlib.figure.Figure | None`**: Constructed multi-panel `Figure` when `return_fig=True`, otherwise `None`.

```python
import mqtools as mq
import matplotlib.pyplot as plt

fig = mq.plot_dynkins(
    ["D4^(1)", "D4^(2)", "D4^(3)"], marks=True, show=False, return_fig=True
)
print(type(fig).__name__, len(fig.axes))
plt.close(fig)
```

```text
Figure 3
```

---

<a id="mqtools.plot_roots"></a>

### 7.3 `plot_roots`

```python
mqtools.plot_roots(
    algebra: str | RootSpace,
    ax: Any = None,
    *,
    slansky: bool | None = None,
    show_simple: bool = True,
    show_highest: bool = True,
    show_fundamental_weights: bool = False,
    show_chamber: bool | None = None,
    show_shells: bool = True,
    title: str | None = None,
    figsize: tuple[float, float] | None = None,
    filename: str | None = None,
    save_to: str | None = None,
    dpi: int = 300,
    show: bool = True,
    return_fig: bool = False,
    node_size: int | float = 95,
    font_size: int = 10,
) -> Figure | None
```

`plot_roots` plots the root system $\Phi = \Phi^+ \cup \Phi^-$ of `algebra` in 2D Euclidean Cartan--Killing coordinates for rank $r \le 2$ (with optional fundamental weights and shaded dominant Weyl chamber), or projects it onto Steinberg's 2D bipartite Coxeter eigenplane with $h$-fold rotational symmetry for rank $r \ge 3$.

##### Parameters

- **`algebra`** (`str | RootSpace`): Non-abelian Lie algebra string (`"A2"`, `"G2"`, `"F4"`, `"E8"`) or [`RootSpace`](#mqtools.RootSpace).
- **`ax`** (`Axes | None`, default `None`): Optional target Matplotlib `Axes`.
- **`slansky`** (`bool | None`, default `None`): Simple-root numbering convention.
- **`show_simple`** (`bool`, default `True`), **`show_highest`** (`bool`, default `True`), **`show_fundamental_weights`** (`bool`, default `False`), **`show_chamber`** (`bool | None`, default `None`), **`show_shells`** (`bool`, default `True`): Toggle simple roots $\alpha_i$, highest root $\theta$, fundamental weights $\omega_i$, dominant Weyl chamber shading, and concentric Coxeter shells.
- **`title`**, **`figsize`**, **`filename`** / **`save_to`**, **`dpi`**, **`show`**, **`return_fig`**, **`node_size`**, **`font_size`**: Figure export, display, and marker styling parameters.

##### Returns

- **`matplotlib.figure.Figure | None`**: Constructed `Figure` when `return_fig=True`, otherwise `None`.

```python
import mqtools as mq
import matplotlib.pyplot as plt

fig = mq.plot_roots(
    "G2", show_fundamental_weights=True, show=False, return_fig=True
)
print(type(fig).__name__, len(fig.axes))
plt.close(fig)
```

```text
Figure 1
```

---

<a id="mqtools.plot_weights"></a>

### 7.4 `plot_weights`

```python
mqtools.plot_weights(
    rep_or_algebra: Any,
    highest_weight: Any = None,
    ax: Any = None,
    *,
    algebra: Any = None,
    slansky: bool | None = None,
    show_shells: bool = True,
    show_labels: bool | str = "auto",
    show_chamber: bool = False,
    title: str | None = None,
    figsize: tuple[float, float] | None = None,
    filename: str | None = None,
    save_to: str | None = None,
    dpi: int = 300,
    show: bool = True,
    return_fig: bool = False,
    node_size: int | float = 130,
    font_size: int = 9,
    node_color: Any = None,
    highest_color: Any = "#f4a582",
) -> Figure | None
```

`plot_weights` plots the 2D Euclidean or Coxeter-plane weight diagram $\Omega(\Lambda)$ of a [`Representation`](#mqtools.Representation), [`HighestWeight`](#mqtools.HighestWeight), or [`RepSum`](#mqtools.RepSum), drawing concentric rings around weights of Freudenthal multiplicity $m_\Lambda(\mu) > 1$.

##### Parameters

- **`rep_or_algebra`** (`Any`): [`Representation`](#mqtools.Representation), [`HighestWeight`](#mqtools.HighestWeight), [`RepSum`](#mqtools.RepSum), or Lie algebra string / [`RootSpace`](#mqtools.RootSpace) paired with `highest_weight`.
- **`highest_weight`** (`Any`, default `None`): Highest-weight Dynkin tuple or representation input when `rep_or_algebra` is an algebra.
- **`ax`** (`Axes | None`, default `None`) and **`algebra`** (`Any`, default `None`): Optional target `Axes` and explicit algebra when `rep_or_algebra` is a raw tuple.
- **`slansky`** (`bool | None`, default `None`), **`show_shells`** (`bool`, default `True`), **`show_labels`** (`bool | str`, default `"auto"`), **`show_chamber`** (`bool`, default `False`): Control Dynkin label convention, Weyl-orbit shell polygons, weight coordinate labels, and dominant chamber shading.
- **`title`**, **`figsize`**, **`filename`** / **`save_to`**, **`dpi`**, **`show`**, **`return_fig`**, **`node_size`**, **`font_size`**, **`node_color`**, **`highest_color`**: Figure export, display, and color controls.

##### Returns

- **`matplotlib.figure.Figure | None`**: Constructed `Figure` when `return_fig=True`, otherwise `None`.

```python
import mqtools as mq
import matplotlib.pyplot as plt

fig = mq.plot_weights(
    "A2", (1, 1), show_chamber=True, show=False, return_fig=True
)
print(type(fig).__name__, len(fig.axes))
plt.close(fig)
```

```text
Figure 1
```

---

<a id="mqtools.plot_branching"></a>

### 7.5 `plot_branching`

```python
mqtools.plot_branching(
    algebra_or_rep: Any,
    target_or_chain: Any,
    irrep: Any = None,
    ax: Any = None,
    *,
    embedding_type: str | Sequence[str | None] | None = None,
    embedding_index: int | Sequence[int] = 0,
    slansky: bool | None = None,
    orientation: str = "horizontal",
    show_dims: bool = False,
    show_weights: bool = False,
    title: str | None = None,
    figsize: tuple[float, float] | None = None,
    filename: str | None = None,
    save_to: str | None = None,
    dpi: int = 300,
    show: bool = True,
    return_fig: bool = False,
    font_size: int = 9,
    root_color: Any = "#f4a582",
    branch_color: Any = "#a5dff3",
    edge_color: Any = "#475569",
) -> Figure | None
```

`plot_branching` plots a layered directed symmetry-breaking tree along a single-step or multi-step subalgebra chain $\mathfrak{g} \to \mathfrak{h}_1 \to \cdots \to \mathfrak{h}_k$, connecting each irreducible summand at level $\ell$ to the branched summands it produces at level $\ell + 1$.

##### Parameters

- **`algebra_or_rep`** (`Any`): Source [`Representation`](#mqtools.Representation), [`HighestWeight`](#mqtools.HighestWeight), [`RepSum`](#mqtools.RepSum), [`RootSpace`](#mqtools.RootSpace), or Lie algebra string.
- **`target_or_chain`** (`Any`): Target subalgebra or sequence `["D5 + U1", "A4 + U1 + U1"]` of chain subalgebras (or representation input in `(algebra, rep_spec, chain)` calls).
- **`irrep`** (`Any`, default `None`) and **`ax`** (`Axes | None`, default `None`): Representation input (or chain in three-argument calls) and target `Axes`, if any.
- **`embedding_type`** (`str | Sequence[str | None] | None`, default `None`) and **`embedding_index`** (`int | Sequence[int]`, default `0`): Uniform or per-step embedding type (`"R"`, `"S"`, `"D"`) and index.
- **`slansky`** (`bool | None`, default `None`), **`orientation`** (`str`, default `"horizontal"`), **`show_dims`** (`bool`, default `False`), **`show_weights`** (`bool`, default `False`): Root-numbering convention, `"horizontal"` vs. `"vertical"` tree layout, and dimension/Dynkin-weight node badges.
- **`title`**, **`figsize`**, **`filename`** / **`save_to`**, **`dpi`**, **`show`**, **`return_fig`**, **`font_size`**, **`root_color`**, **`branch_color`**, **`edge_color`**: Figure export, display, and box/arrow styling controls.

##### Returns

- **`matplotlib.figure.Figure | None`**: Constructed branching-tree `Figure` when `return_fig=True`, otherwise `None`.

```python
import mqtools as mq
import matplotlib.pyplot as plt

r27 = mq.irrep("E6", 27)
fig = mq.plot_branching(
    r27, ["D5 + U1", "A4 + U1 + U1"], show=False, return_fig=True
)
print(type(fig).__name__, len(fig.axes))
plt.close(fig)
```

```text
Figure 1
```
