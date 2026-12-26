# Reference: Lie Algebras, Representations & Global Groups

In this reference, we document 73 of the 88 public symbols in `mqtools.liealgebras`, all of which are re-exported at the top level of `mqtools`. Sections 1 and 2 build root systems and Cartan matrices together with dominant weight lattices. Weight-space multiplicities follow from Freudenthal's recursion, whereas tensor products decompose into irreducible summands by means of the Brauer--Klimyk character formula. In Sections 3 and 4, embeddings of regular and special subalgebras provide integer weight-restriction matrices (chained through maximal steps whenever a subalgebra is non-maximal) to branch representations and identify flavor symmetries from refined Hilbert series. Sections 5 and 6 turn to finite-order Kac automorphisms on affine diagrams $\mathfrak{g}^{(\ell)}$ and construct the Chevalley lift of diagram subgroups. We also compute centers of simply connected covers $\widetilde{G}$ and Stiefel--Whitney lifting obstructions in $H^2(B\mathbb{Z}_m, \pi_1(G))$ there, before Section 7 covers Dynkin and root-system plots. The remaining 15 symbols of the subpackage comprise 14 nilpotent-orbit classes, functions, and constants in [Reference: Nilpotent Orbits](nilpotent_orbits.md) (including [`OrbitHasseDiagram`](nilpotent_orbits.md#mqtools.OrbitHasseDiagram) and [`nilpotent_orbit_hasse_diagram`](nilpotent_orbits.md#mqtools.nilpotent_orbit_hasse_diagram)) together with [`haar_measure`](hilbert_series.md#mqtools.haar_measure).

Worked examples and physical applications appear in Guides [8](../guides/08_lie_algebras_and_reps.md)--[10](../guides/10_global_symmetries_and_hwg.md) for representations and character expansions, and in Guides [14](../guides/14_twisted_affine_algebras.md)--[15](../guides/15_global_lie_groups.md) for affine automorphisms and global Lie groups.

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

We construct the root system and Weyl reflections of a semisimple or reductive complex Lie algebra $\mathfrak{g} = \bigoplus_k \mathfrak{g}_k \oplus \mathfrak{u}(1)^m$ of rank $r$ with `RootSpace`. Its simple roots $\{\alpha_1, \dots, \alpha_r\}$ and coroots $\alpha_j^\vee$, dual to the fundamental weights $\omega_i$, satisfy

$$
A_{ij} = \frac{2(\alpha_i, \alpha_j)}{(\alpha_j, \alpha_j)} \, , \qquad \alpha_j^\vee = \frac{2\alpha_j}{(\alpha_j, \alpha_j)} \, , \qquad \langle \omega_i, \alpha_j^\vee \rangle = \delta_{ij} \, ,
$$

so that $\alpha_i = \sum_{j=1}^r A_{ij}\omega_j$. Simple roots follow Bourbaki numbering unless `slansky=True` is passed, which permutes the Dynkin indices on $E_{6,7,8}$ and $G_2$ to match Slansky's tables. Abelian $\mathfrak{u}(1)$ summands contribute zero rows and columns to $A$.

##### Parameters

- **`algebra`** (`RootSpace | str`): Cartan--Killing or group string (`"A3"`, `"SO(10)"`, `"E6"`, `"A2 + A1 + U1"`) or a `RootSpace` object.
- **`slansky`** (`bool | None`, default `None`): Simple-root numbering (`Phys. Rept. 79 (1981)` vs. Bourbaki). Inherits `algebra.slansky` when `algebra` is a `RootSpace` and `slansky` is `None`, and defaults to `False` for strings.

#### 1.1.1 Key Attributes & Methods

| Attribute / Method | Type / Signature | Description |
| :--- | :--- | :--- |
| `algebra` / `algebra_id` | `str` | Standard Cartan--Killing string (`"A3"`, `"E6"`, `"A2 + A1 + U1"`) |
| `slansky` | `bool` | Simple-root numbering (`False` for Bourbaki, `True` for Slansky) |
| `rank` | `int` | Cartan rank $r = \mathrm{rk}(\mathfrak{g})$ |
| `dim` / `dimension` | `int` | Adjoint dimension $\dim(\mathfrak{g}) = r + \lvert \Phi \rvert$ |
| `coxeter_number` | `int` | Coxeter number $h(\mathfrak{g})$ on simple Lie algebras |
| `dual_coxeter_number` | `int` | Dual Coxeter number $h^\vee(\mathfrak{g})$ on simple Lie algebras |
| `cartan_matrix` | `numpy.ndarray` | $r \times r$ Cartan matrix $A_{ij} = \langle \alpha_i, \alpha_j^\vee \rangle$ |
| `cartan_matrix_inv` | `numpy.ndarray` | $r \times r$ inverse (or Moore--Penrose pseudoinverse) of `cartan_matrix` |
| `D_int` | `numpy.ndarray` | Integer symmetrizing diagonal normalized so that $(\alpha_{\text{short}}, \alpha_{\text{short}}) = 2$ |
| `omega_matrix` / `get_omega_matrix()` | `sympy.Matrix` | Matrix $\Omega$ mapping Dynkin labels to an orthogonal basis |
| `orthogonal_simple_roots` / `get_orthogonal_simple_roots()` | `sympy.Matrix` | Matrix of simple roots in a Euclidean orthogonal basis |
| `orthogonal_positive_roots` / `get_orthogonal_positive_roots()` | `list[tuple[sympy.Expr, ...]]` | Positive roots in the Euclidean orthogonal basis |
| `simple_roots` | `list[tuple[int, ...]]` | Simple roots $\alpha_1, \dots, \alpha_r$ in Dynkin ($\omega$) coordinates |
| `positive_roots` / `get_positive_roots_dynkin()` | `list[tuple[int, ...]]` | Positive roots $\Phi^+$ in Dynkin ($\omega$) coordinates |
| `get_positive_roots_simple()` | `get_positive_roots_simple() -> list[tuple[int, ...]]` | Positive roots $\Phi^+$ in the simple-root ($\alpha$) basis |
| `highest_root` | `tuple[int, ...]` | Highest root $\theta$ in Dynkin coordinates (adjoint highest weight) |
| `highest_root_simple` | `tuple[int, ...]` | Highest root $\theta = \sum_{i=1}^r a_i \alpha_i$ in the simple-root ($\alpha$) basis |
| `weyl_reflect(weight, i, slansky=None)` | `weyl_reflect(...) -> tuple[int, ...]` | Apply the $i$-th simple Weyl reflection $w - w_i A_{i,:}$ (`0 <= i < rank`) |
| `dominant_weight_system(highest_weight, slansky=None)` | `dominant_weight_system(...) -> list[tuple[int, ...]]` | Dominant weights $\mu \in P^+(\Lambda)$ below `highest_weight` |
| `to_alpha_basis(weight, slansky=None)` | `to_alpha_basis(...) -> tuple` | Convert a weight from Dynkin ($\omega$) coordinates to the simple-root ($\alpha$) basis |
| `to_omega_basis(root, slansky=None)` | `to_omega_basis(...) -> tuple` | Convert an $\alpha$-basis vector into Dynkin ($\omega$-basis) coordinates |
| `affine_cartan_matrix(twist=1)` | `affine_cartan_matrix(twist: int = 1) -> numpy.ndarray` | Generalized Cartan matrix $\widetilde{A}^{(\ell)}$ of $\mathfrak{g}^{(\ell)}$ for $\ell \in \{1, 2, 3\}$ |
| `kac_marks(*, twist=1, dual=False, include_affine=True)` | `kac_marks(...) -> tuple[int, ...]` | Coprime Kac marks $(a_0, \dots, a_m)$ or dual comarks $(a_0^\vee, \dots, a_m^\vee)$ |
| `orbit(weight, slansky=None)` | `orbit(weight, slansky=None) -> list[tuple[int, ...]]` | Weyl orbit $\mathcal{W} \cdot \lambda$ in descending lexicographic order |
| `dim_orbit(weight, slansky=None)` | `dim_orbit(weight, slansky=None) -> int` | Cardinality $\lvert \mathcal{W} \cdot \lambda \rvert$ of the Weyl orbit |
| `lowest_orbit(weight=None, slansky=None)` | `lowest_orbit(weight=None, slansky=None) -> list` | Smallest non-trivial Weyl orbit (or orbit of `weight`) in descending lexicographic order |
| `irrep(spec, slansky=None)` / `representation(spec, slansky=None)` | `irrep(spec, slansky=None) -> Representation` | Construct an irreducible [`Representation`](#mqtools.Representation) of `self` |
| `subalgebras(include_types=None)` | `subalgebras(...) -> list[dict]` | Maximal regular and special subalgebras of `self` |
| `projection_matrix(target_algebra, embedding_index=0, embedding_type=None, return_all=False, slansky=None)` | `projection_matrix(...) -> numpy.ndarray \| list[numpy.ndarray]` | Weight-restriction matrix $P$ from `self` to `target_algebra` |
| `decompose_irrep(target_algebra, highest_weight, embedding_type=None, embedding_index=0, slansky=None)` | `decompose_irrep(...) -> RepSum` | Branch a representation of `self` into `target_algebra` |
| `center()` | `center() -> LieGroupCenter` | Center [`LieGroupCenter`](#mqtools.LieGroupCenter) of the simply connected group $\widetilde{G}$ |
| `global_forms(*, up_to_isomorphism=False)` | `global_forms(...) -> list[GlobalLieGroup]` | Connected compact [`GlobalLieGroup`](#mqtools.GlobalLieGroup) quotients of $\widetilde{G}$ |
| `kac_automorphisms(order, **kwargs)` | `kac_automorphisms(order, **kwargs) -> list[KacAutomorphism]` | Conjugacy classes of [`KacAutomorphism`](#mqtools.KacAutomorphism) elements of order `order` |
| `canonical_automorphism_lift(*, allow_factor_permutations=True)` | `canonical_automorphism_lift(...) -> AffineDiagramHomomorphism` | Chevalley lift [`AffineDiagramHomomorphism`](#mqtools.AffineDiagramHomomorphism) of diagram automorphisms |
| `plot_dynkin(...)` | `plot_dynkin(**kwargs) -> Figure \| None` | Plot the finite or affine Dynkin diagram of `self` |
| `plot_roots(...)` | `plot_roots(**kwargs) -> Figure \| None` | Plot a 2D Euclidean or Coxeter-plane projection of the root system |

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

`parse_algebra` builds a [`RootSpace`](#mqtools.RootSpace) from a Cartan--Killing label or group name (such as `"SU(4)"`, `"SO(10)"`, or `"USp(6)"`), including direct sums.

##### Parameters

- **`algebra`** (`str | RootSpace`): Lie algebra string or [`RootSpace`](#mqtools.RootSpace).
- **`slansky`** (`bool | None`, default `None`): Simple-root numbering (`True` for Slansky, `False` for Bourbaki; inherits `algebra.slansky` when `algebra` is a `RootSpace` and `slansky` is `None`).

##### Returns

- **`RootSpace`**: Root system for `algebra`.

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

We use `canonicalize_algebra` to map Lie algebra or group labels to standard Cartan--Killing strings. Unitary factors expand as $\mathfrak{u}(N) \cong A_{N-1} \oplus \mathfrak{u}(1)$ and low-rank coincidences normalize $B_1 \cong C_1 \to A_1$ and $D_1 \to \mathrm{U}_1$, whereas `"D2"` and `"D3"` are kept distinct. Unknown labels raise `ValueError`.

##### Parameters

- **`algebra`** (`str | Any`): Lie algebra or group label, direct sum separated by `"+"`, `"x"`, `r"\oplus"`, or `r"\times"`, sequence of component labels, or [`RootSpace`](#mqtools.RootSpace).

##### Returns

- **`str`**: Standard Cartan--Killing string (for example `"A3"`, `"B3"`, `"C3"`, or `"A2 + U1"`).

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

`rank_of` returns the Cartan rank $r = \mathrm{rk}(\mathfrak{g}) = \sum_a \mathrm{rk}(\mathfrak{g}_a) + m$ of a semisimple or reductive Lie algebra $\mathfrak{g} = \bigoplus_a \mathfrak{g}_a \oplus \mathfrak{u}(1)^m$.

##### Parameters

- **`algebra`** (`str | Any`): Lie algebra label, direct-sum string, sequence of component strings, or [`RootSpace`](#mqtools.RootSpace).

##### Returns

- **`int`**: Cartan rank $\mathrm{rk}(\mathfrak{g}) \ge 0$.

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

`dim_of` computes the complex dimension $\dim(\mathfrak{g}) = \mathrm{rk}(\mathfrak{g}) + \lvert \Phi(\mathfrak{g}) \rvert$ of a simple, semisimple, or reductive Lie algebra $\mathfrak{g}$.

##### Parameters

- **`algebra`** (`str | Any`): Lie algebra label, direct-sum string, sequence of component strings, or [`RootSpace`](#mqtools.RootSpace).

##### Returns

- **`int`**: Dimension $\dim(\mathfrak{g})$ of the Lie algebra.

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

`dimension_of` is an alias for [`dim_of`](#mqtools.dim_of).

##### Parameters

- **`algebra`** (`str | Any`): Lie algebra label, direct-sum string, sequence of component strings, or [`RootSpace`](#mqtools.RootSpace).

##### Returns

- **`int`**: Dimension $\dim(\mathfrak{g})$ of the Lie algebra.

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

On a simple Lie algebra $\mathfrak{g}$ of rank $r$, `coxeter_number` returns the Coxeter number $h(\mathfrak{g}) = 1 + \sum_{i=1}^r a_i$, equal to the order of a Coxeter element in the Weyl group $\mathcal{W}(\mathfrak{g})$.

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

`dual_coxeter_number` returns the dual Coxeter number $h^\vee(\mathfrak{g}) = 1 + \sum_{i=1}^r a_i^\vee$ of a simple Lie algebra $\mathfrak{g}$. Notice that the adjoint Dynkin index satisfies $l(\mathrm{adj}) = 2h^\vee(\mathfrak{g})$.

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

For an untwisted or twisted affine Kac--Moody algebra $\mathfrak{g}^{(\ell)}$ ($\ell \in \{1, 2, 3\}$) with generalized Cartan matrix $\widetilde{A}^{(\ell)}$, `kac_marks` computes the coprime Kac marks $\mathbf{a} = (a_0, \dots, a_m)$ or, when `dual=True`, the dual comarks $\mathbf{a}^\vee = (a_0^\vee, \dots, a_m^\vee)$. These left and right null vectors satisfy

$$
\sum_{i=0}^m a_i \widetilde{A}_{ij}^{(\ell)} = 0 \, , \qquad \sum_{j=0}^m \widetilde{A}_{ij}^{(\ell)} a_j^\vee = 0 \, ,
$$

with node `0` normalized by $a_0 = 1$ so that deleting node `0` recovers the fixed subalgebra $\mathfrak{g}^\vartheta$. On $A_{2k}^{(2)}$ ($k \ge 1$), setting $a_0 = 1$ gives $\mathbf{a} = (1, 2, \dots, 2)$ and $\mathbf{a}^\vee = (2, \dots, 2, 1)$ with $\mathfrak{g}^\vartheta = \mathfrak{so}(2k+1)$, reversing nodes $0 \leftrightarrow k$ relative to Table Aff 2 of Kac.

##### Parameters

- **`algebra`** (`str | Any`): Simple Lie algebra or affine Kac--Moody string (`"E6"`, `"E6^(2)"`, `"D4^(3)"`, `"SU(6)"`) or [`RootSpace`](#mqtools.RootSpace).
- **`twist`** (`int | None`, default `None`): Twist order $\ell \in \{1, 2, 3\}$; inferred from `"^(ell)"` on `algebra` when `None` (defaulting to `1`).
- **`dual`** (`bool`, default `False`): Return dual comarks $(a_0^\vee, \dots, a_m^\vee)$ instead of marks $(a_0, \dots, a_m)$ when `True`.
- **`include_affine`** (`bool`, default `True`): Prepend $a_0$ (or $a_0^\vee$) at index `0` when `True`; return `(a_1, ..., a_m)` when `False`.
- **`slansky`** (`bool | None`, default `None`): Order untwisted ($\ell = 1$) finite nodes in the Slansky convention when `True`.

##### Returns

- **`tuple[int, ...]`**: Tuple of Kac marks or dual comarks.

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

`affine_marks` is an alias for [`kac_marks`](#mqtools.kac_marks).

##### Parameters

- **`algebra`** (`str | Any`): Simple Lie algebra label or [`RootSpace`](#mqtools.RootSpace).
- **`twist`** (`int | None`, default `None`): Twist order $\ell \in \{1, 2, 3\}$ (or `None` to infer from `algebra`).
- **`dual`** (`bool`, default `False`): Return dual comarks when `True`.
- **`include_affine`** (`bool`, default `True`): Include the affine node `0` at index `0` when `True`.
- **`slansky`** (`bool | None`, default `None`): Use Slansky numbering on finite nodes for $\ell = 1$ when `True`.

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

`valid_affine_twists` returns the admissible diagram-twist orders $\ell \in \{1, 2, 3\}$ of a simple Lie algebra $\mathfrak{g}$, namely `(1, 2, 3)` for $D_4$, `(1, 2)` for $A_{r \ge 2}$, $D_3$, $D_{r \ge 5}$, and $E_6$, and `(1,)` for all remaining simple types.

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

Starting from a weight $\lambda$ in Dynkin ($\omega$) coordinates, `orbit` applies the simple Weyl reflections $s_i(\mu) = \mu - \mu_i A_{i,:}$ to generate the Weyl orbit $\mathcal{W} \cdot \lambda$ in descending lexicographic order.

##### Parameters

- **`root_space`** (`RootSpace | str`): [`RootSpace`](#mqtools.RootSpace) or Lie algebra string.
- **`weight`** (`tuple | list`): Weight vector in Dynkin coordinates (or representation label).
- **`slansky`** (`bool | None`, default `None`): Read `weight` and return tuples in Slansky numbering when `True` (inheriting `root_space.slansky` when `None`).

##### Returns

- **`list[tuple[int, ...]]`**: Distinct weights in $\mathcal{W} \cdot \lambda$, sorted in descending lexicographic order.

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

`dim_orbit` computes the size $\lvert \mathcal{W} \cdot \lambda \rvert = \lvert \mathcal{W} \rvert / \lvert \mathrm{Stab}_{\mathcal{W}}(\lambda) \rvert$ of the Weyl orbit generated by `weight`.

##### Parameters

- **`root_space`** (`RootSpace | str`): [`RootSpace`](#mqtools.RootSpace) or Lie algebra string.
- **`weight`** (`tuple | list`): Weight vector in Dynkin coordinates (or representation label).
- **`slansky`** (`bool | None`, default `None`): Read `weight` in Slansky numbering when `True` (inheriting `root_space.slansky` when `None`).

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

`lowest_orbit` constructs the Weyl orbit of smallest non-trivial size when no weight is specified, generated in Bourbaki numbering by $\omega_1$ on $A_n$, $B_{n \ge 3}$, $C_n$, $D_{n \ge 4}$, $D_2$, $E_6$, and $G_2$, by $\omega_2$ on $B_2$ and $D_3$, and by $\omega_r$ on $E_7$, $E_8$, and $F_4$. Otherwise, it calls [`orbit`](#mqtools.orbit) on `weight`.

##### Parameters

- **`root_space`** (`RootSpace | str`): [`RootSpace`](#mqtools.RootSpace) or Lie algebra string.
- **`weight`** (`tuple | list | str | int | None`, default `None`): Weight vector or representation label, or `None` for the minimal orbit.
- **`slansky`** (`bool | None`, default `None`): Return weights in Slansky numbering when `True` (inheriting `root_space.slansky` when `None`).

##### Returns

- **`list[tuple[int, ...]]`**: Weights of the minimal Weyl orbit in descending lexicographic order.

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

We convert any vector of Dynkin labels $\lambda^{\text{B}}$ from Bourbaki numbering to Slansky numbering (`Phys. Rept. 79 (1981)`) with `dynkin_bourbaki_to_slansky` according to

$$
\lambda^{\text{S}} = \begin{cases}
(\lambda_1^{\text{B}}, \lambda_3^{\text{B}}, \lambda_4^{\text{B}}, \dots, \lambda_r^{\text{B}}, \lambda_2^{\text{B}}) & \text{for } \mathfrak{g} = E_r \ (r = 6, 7, 8) \, , \\
(\lambda_2^{\text{B}}, \lambda_1^{\text{B}}) & \text{for } \mathfrak{g} = G_2 \, , \\
\lambda^{\text{B}} & \text{otherwise} \, .
\end{cases}
$$

On direct-sum algebras, this permutation acts factor by factor.

##### Parameters

- **`algebra`** (`str | Any`): Simple or direct-sum Lie algebra label.
- **`highest_weight`** (`tuple | list`): Tuple of Dynkin labels (flat or nested by factor) in Bourbaki numbering.

##### Returns

- **`tuple`**: Tuple of Dynkin labels in Slansky numbering.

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

`dynkin_slansky_to_bourbaki` applies the inverse of [`dynkin_bourbaki_to_slansky`](#mqtools.dynkin_bourbaki_to_slansky), mapping Dynkin labels from Slansky numbering back to Bourbaki numbering on simple or direct-sum Lie algebras.

##### Parameters

- **`algebra`** (`str | Any`): Simple or direct-sum Lie algebra label.
- **`highest_weight`** (`tuple | list`): Tuple of Dynkin labels in Slansky numbering.

##### Returns

- **`tuple`**: Tuple of Dynkin labels in Bourbaki numbering.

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

`get_slansky_permutation` returns the zero-based permutation `P` from Slansky order to Bourbaki order, so that `P[i]` gives the Bourbaki index of simple root `i` in Slansky numbering (with component offsets shifted on direct sums).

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

We list all semisimple or reductive Lie algebras $\mathfrak{g}$ of adjoint dimension `target_dim` with `find_lie_algebras_by_dimension`, subject to any bounds on $\mathrm{rk}(\mathfrak{g})$ and on the number of summands.

##### Parameters

- **`target_dim`** (`int`): Adjoint dimension $\dim(\mathfrak{g})$.
- **`target_rank`** (`int | None`, default `None`): Required Cartan rank $\mathrm{rk}(\mathfrak{g}) = \text{target\_rank}$ when given.
- **`include_u1`** (`bool`, default `False`): Admit abelian `"U1"` summands when `True`.
- **`allow_combinations`** (`bool`, default `True`): Admit multi-factor direct sums when `True`; restrict to single simple (or `"U1"`) algebras when `False`.
- **`max_rank`** (`int | None`, default `None`): Upper bound on $\mathrm{rk}(\mathfrak{g})$, or `None`.
- **`max_u1`** (`int | None`, default `None`): Upper bound on the number of `"U1"` summands when `include_u1=True`, or `None`.
- **`max_factors`** (`int | None`, default `None`): Upper bound on the number of simple and `"U1"` summands, or `None`.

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

`HighestWeight` stores the dominant Dynkin labels $\Lambda = (\lambda_1, \dots, \lambda_r)$ of an irreducible representation $V(\Lambda)$ as a `tuple`, recording its Weyl dimension and Casimir invariants together with its Slansky or LaTeX label without expanding the full weight system until requested.

##### Parameters

- **`coords`** (`tuple | list`): Dominant Dynkin labels $(\lambda_1, \dots, \lambda_r)$.
- **`name`** (`str`, default `""`): Dimension label in Slansky or LaTeX notation (`"27"`, `r"\overline{27}"`, `"16_s"`), or `""`.
- **`dim`** (`int`, default `0`): Weyl dimension $\dim V(\Lambda)$, or `0` to compute from the positive roots.
- **`algebra`** (`str`, default `""`): Cartan--Killing label of the Lie algebra.
- **`slansky`** (`bool`, default `False`): Whether `coords` follow Slansky numbering.

#### 2.1.1 Key Attributes & Methods

| Attribute / Method | Type / Signature | Description |
| :--- | :--- | :--- |
| `dim` / `dimension` | `int` | Weyl dimension $\dim V(\Lambda)$ |
| `name` | `str` | Representation label in Slansky or LaTeX notation |
| `algebra` / `slansky` | `str` / `bool` | Cartan--Killing label of $\mathfrak{g}$ and root-numbering convention |
| `highest_weight` | `HighestWeight` | Returns `self` for compatibility with [`Representation`](#mqtools.Representation) |
| `casimir` / `index` | `sympy.Rational` / `int` | Quadratic Casimir $C_2(\Lambda)$ and integer Dynkin index $l(\Lambda)$ |
| `frobenius_schur` | `int` | Frobenius--Schur indicator in `{-1, 0, +1}` |
| `conjugate` / `conjugate_weight` | `HighestWeight` | Charge-conjugate highest weight $\bar{\Lambda}$ |
| `is_real` / `is_complex` | `bool` | Whether $\bar{\Lambda} = \Lambda$ (`is_real`) or $\bar{\Lambda} \neq \Lambda$ (`is_complex`) |
| `dominant_weights` | `list[tuple[int, ...]]` | Dominant weights $\mu \in P^+(\Lambda)$ ordered by root depth |
| `weights` | `dict[tuple[int, ...], int]` | Full weight system $\Omega(\Lambda)$ in Dynkin coordinates |
| `orthogonal_weights` | `dict[tuple, int]` | Full weight system in the Euclidean orthogonal basis |
| `weight_multiplicity(weight, slansky=None)` | `weight_multiplicity(...) -> int` | Multiplicity $m_\Lambda(\mu)$ of `weight` in $V(\Lambda)$ |
| `to_representation()` / `irrep()` | `to_representation() -> Representation` | Build the [`Representation`](#mqtools.Representation) with Freudenthal weight multiplicities |
| `character(fugacities=None, *, variables=None)` | `character(...) -> SeriesResult` | Compute the Weyl character [`SeriesResult`](series_result.md#mqtools.SeriesResult) |
| `branch_to(target_algebra, ...)` | `branch_to(...) -> RepSum` | Decompose $V(\Lambda)$ into irreducible summands ([`RepSum`](#mqtools.RepSum)) of `target_algebra` |
| `plot_dynkin(...)` / `plot_weights(...)` / `plot_branching(...)` | `Figure \| None` | Plot the decorated Dynkin diagram, 2D weight diagram, or branching tree |
| `hw * other` | `tuple` \| `RepSum` | Repeat tuple for `int` `other`, or decompose the tensor product with another representation |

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

Returned by [`find_highest_weights_by_dimension`](#mqtools.find_highest_weights_by_dimension), `RepresentationList` collects all [`HighestWeight`](#mqtools.HighestWeight) objects of a fixed Weyl dimension on $\mathfrak{g}$ as a `list`, indexing them by both position and representation name.

##### Parameters

- **`weights`** (`list[HighestWeight] | None`, default `None`): Sequence of [`HighestWeight`](#mqtools.HighestWeight) objects.
- **`algebra`** (`str`, default `""`): Cartan--Killing label of the Lie algebra.
- **`target_dim`** (`int`, default `0`): Common Weyl dimension of the listed representations.

#### 2.2.1 Key Attributes & Properties

- **`.names`** (`list[str]`): Representation names in list order.
- **`.by_name`** (`dict[str, HighestWeight]`): Dictionary mapping each representation name (`"8_{v}"`, `"8_{s}"`, `"8_{c}"`) to its [`HighestWeight`](#mqtools.HighestWeight).
- **`.by_weight`** (`dict[tuple[int, ...], str]`): Dictionary mapping each tuple of Dynkin labels to its representation name.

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

An irreducible representation $V(\Lambda)$ of highest weight $\Lambda = \sum_{i=1}^r \lambda_i \omega_i$ ($\lambda_i \in \mathbb{Z}_{\ge 0}$) is constructed with `Representation` from Dynkin labels or names such as `"adjoint"` and `"27*"`. Starting from $m_\Lambda(\Lambda) = 1$ on the dominant weight lattice $P^+(\Lambda)$, weight-space multiplicities $m_\Lambda(\mu)$ are determined from Freudenthal's recursion

$$
\bigl((\Lambda + \rho, \Lambda + \rho) - (\mu + \rho, \mu + \rho)\bigr)\, m_\Lambda(\mu) = 2 \sum_{\alpha \in \Phi^+} \sum_{k \ge 1} (\mu + k\alpha, \alpha)\, m_\Lambda(\mu + k\alpha) \, ,
$$

where $\Phi^+$ is the positive-root system and $\rho = \sum_{i=1}^r \omega_i$ denotes the Weyl vector. On direct-sum algebras, weights and quadratic Casimir invariants factorize over the simple and $\mathfrak{u}(1)$ summands.

##### Parameters

- **`root_space`** (`RootSpace | str`): [`RootSpace`](#mqtools.RootSpace) or Lie algebra label.
- **`highest_weight`** (`list | tuple | str | int | HighestWeight | Any`): Tuple of dominant Dynkin labels, dimension label (`"27"`, `"8_s"`), name (`"fundamental"`, `"adjoint"`, `"spinor"`), or unambiguous integer dimension.
- **`slansky`** (`bool | None`, default `None`): Simple-root numbering; inherits `.slansky` from `root_space` or `highest_weight` when `None` (defaulting to `False` for strings).

#### 2.3.1 Key Attributes & Methods

| Attribute / Method | Type / Signature | Description |
| :--- | :--- | :--- |
| `root_space` / `algebra` / `slansky` | `RootSpace` / `str` / `bool` | [`RootSpace`](#mqtools.RootSpace), Cartan--Killing label, and root-numbering convention |
| `highest_weight` | `HighestWeight` | Dominant highest weight $\Lambda = (\lambda_1, \dots, \lambda_r)$ |
| `dim` / `dimension` | `int` | Weyl dimension $\dim V(\Lambda)$ |
| `name` | `str` | Representation label in Slansky or LaTeX notation |
| `index` | `int` | Integer Dynkin index $l(\Lambda) = 2T(\Lambda)$, normalized so that $l(\mathrm{adj}) = 2h^\vee(\mathfrak{g})$ |
| `casimir` | `sympy.Rational` | Quadratic Casimir eigenvalue $C_2(\Lambda) = \frac{1}{2}(\Lambda, \Lambda + 2\rho)$ |
| `frobenius_schur` | `int` | Frobenius--Schur indicator (`+1` real, `-1` pseudoreal, `0` complex) |
| `is_real` / `is_complex` | `bool` | Whether $\bar{\Lambda} = \Lambda$ (`is_real`) or $\bar{\Lambda} \neq \Lambda$ (`is_complex`) |
| `conjugate` / `conjugate_weight` | `Representation` / `HighestWeight` | Contragredient representation $V(\bar{\Lambda})$ and its highest weight $\bar{\Lambda}$ |
| `dominant_weights` | `list[tuple[int, ...]]` | Dominant weights $\mu \in P^+(\Lambda)$ ordered by root depth |
| `weights` | `dict[tuple[int, ...], int]` | Weight system $\Omega(\Lambda)$ over all Weyl chambers |
| `orthogonal_weights` | `dict[tuple, int]` | Weight system in the Euclidean orthogonal basis |
| `inner_product(weight1, weight2, slansky=None)` | `inner_product(...) -> float` | Floating-point weight inner product $(\mu_1, \mu_2)$ |
| `exact_inner_product(weight1, weight2, slansky=None)` | `exact_inner_product(...) -> sympy.Rational` | Rational weight inner product $(\mu_1, \mu_2)$ |
| `reflect_to_dominant(weight, slansky=None)` | `reflect_to_dominant(...) -> tuple[int, ...]` | Dominant representative of `weight` in the Weyl chamber |
| `weight_multiplicity(weight, slansky=None)` | `weight_multiplicity(...) -> int` | Multiplicity $m_\Lambda(\mu)$ of any dominant or non-dominant weight |
| `weight_multiplicity_dominant(dominant_weight, slansky=None)` | `weight_multiplicity_dominant(...) -> int \| sympy.Rational` | Freudenthal multiplicity $m_\Lambda(\mu)$ of a dominant weight |
| `generate_full_weight_system(slansky=None)` | `generate_full_weight_system(...) -> list[tuple[tuple[int, ...], int \| sympy.Rational]]` | Sequence of `(weight, multiplicity)` pairs over all Weyl orbits |
| `generate_orthogonal_weight_system()` | `generate_orthogonal_weight_system() -> list[tuple[tuple[Any, ...], int \| sympy.Rational]]` | Sequence of `(orthogonal_weight, multiplicity)` pairs |
| `character(fugacities=None, *, variables=None)` | `character(...) -> SeriesResult` | Weyl character $\chi_\Lambda(\mathbf{z})$ wrapped in [`SeriesResult`](series_result.md#mqtools.SeriesResult) |
| `branch_to(target_algebra, ...)` | `branch_to(...) -> RepSum` | Branch $V(\Lambda)$ into irreducible summands ([`RepSum`](#mqtools.RepSum)) of `target_algebra` |
| `plot_dynkin(...)` / `plot_weights(...)` / `plot_branching(...)` | `Figure \| None` | Plot the labeled Dynkin diagram, weight diagram, or branching tree |
| `r1 * r2` / `k * r1` / `r1 + r2` / `r1 - r2` | `RepSum` | Tensor product $V(\Lambda_1) \otimes V(\Lambda_2)$, integer scaling, and direct sum or difference |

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

`RepSum` represents a direct sum $\bigoplus_a c_a V(\Lambda_a)$ of irreducible representations over a shared [`RootSpace`](#mqtools.RootSpace), mapping each dominant highest weight to its integer multiplicity. Both tensor products (`r1 * r2`) and branching or character decompositions ([`decompose_irrep`](#mqtools.decompose_irrep) and [`character_decomposition`](#mqtools.character_decomposition)) return this object.

##### Parameters

- **`root_space`** (`RootSpace | str | dict | None`, default `None`): [`RootSpace`](#mqtools.RootSpace), Lie algebra string, or `{weight: mult}` mapping.
- **`*args, **kwargs`** (`Any`): Mapping or iterable of `(HighestWeight, multiplicity)` pairs passed to `dict`.
- **`slansky`** (`bool | None`, default `None`): Keyword-only root-numbering option when setting up `root_space`.

#### 2.4.1 Key Attributes & Methods

- **`.root_space`** (`RootSpace | None`) and **`.slansky`** (`bool`): Associated root space and simple-root numbering.
- **`.dim`** / **`.dimension`** / **`.total_dimension`** (`int`) and **`.index`** (`int`): Total dimension $\sum_a c_a \dim V(\Lambda_a)$ and Dynkin index $\sum_a c_a l(\Lambda_a)$.
- **`.by_name`** (`dict[str, int]`), **`.names`** (`list[str]`), and **`.get(key, default=None)`**: Multiplicities indexed by representation names or tuples of Dynkin labels.
- **`.conjugate`** (`RepSum`): Charge-conjugate direct sum $\bigoplus_a c_a V(\bar{\Lambda}_a)$.
- **`.branch_to(target_algebra, rule_index=0, slansky=None, *, embedding_type=None, embedding_index=None)`** $\to$ `RepSum`: Branch every summand into `target_algebra` by linearity over multiplicities.
- **`.character(fugacities=None, *, variables=None)`** $\to$ [`SeriesResult`](series_result.md#mqtools.SeriesResult): Compute $\sum_a c_a \chi_{\Lambda_a}(\mathbf{z})$.
- **`.plot_weights(...)`** and **`.plot_branching(target_or_chain, ...)`** $\to$ `Figure | None`: Plot the 2D weight diagram or branching tree of `self`.
- **`s1 + s2`**, **`s1 - s2`**, **`-s1`**, **`k * s1`**, and **`s1 * s2`** $\to$ `RepSum`: Direct sum, difference, negation, integer scaling, and distributive tensor product.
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

We construct an irreducible [`Representation`](#mqtools.Representation) $V(\Lambda)$ of `algebra` with `irrep`, which accepts a tuple of Dynkin labels, a name such as `"fundamental"`, `"adjoint"`, or `"spinor"`, a dimension string carrying conjugation or triality markers (`"27*"`, `"351'"`, `"16_s"`), or an unambiguous integer dimension.

##### Parameters

- **`algebra`** (`str | RootSpace`): Lie algebra label or [`RootSpace`](#mqtools.RootSpace).
- **`spec`** (`Any`): Representation label (Dynkin tuple, string name, or integer dimension).
- **`slansky`** (`bool | None`, default `None`): Read `spec` in Slansky numbering when `True` (inheriting `.slansky` from `algebra` or `spec` when `None`).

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

When only highest-weight invariants are needed without expanding the full weight system, `resolve_representation` maps any representation label (Dynkin tuple, dimension string, name, per-factor tuple on direct sums, or unambiguous integer dimension) to a [`HighestWeight`](#mqtools.HighestWeight).

##### Parameters

- **`algebra`** (`str | RootSpace`): Simple, semisimple, or reductive Lie algebra label or [`RootSpace`](#mqtools.RootSpace).
- **`spec`** (`Any`): Representation label (`"56"`, `"adjoint"`, `(0, 0, 0, 0, 0, 0, 1)`, etc.).
- **`slansky`** (`bool | None`, default `None`): Read and return Dynkin labels in Slansky numbering when `True` (inheriting `algebra.slansky` when `None`).

##### Returns

- **`HighestWeight`**: Dominant highest weight carrying `.dim`, `.name`, and `.algebra`.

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

For an irreducible representation $V(\Lambda)$ of highest weight $\Lambda$, `weyl_dimension` computes the Weyl dimension formula over the positive roots $\Phi^+$, namely

$$
\dim V(\Lambda) = \prod_{\alpha \in \Phi^+} \frac{(\Lambda + \rho, \alpha)}{(\rho, \alpha)} \, ,
$$

where $\rho = \sum_{i=1}^r \omega_i$ denotes the Weyl vector.

##### Parameters

- **`root_space`** (`RootSpace | str | Representation | HighestWeight`): Lie algebra label, [`RootSpace`](#mqtools.RootSpace), [`Representation`](#mqtools.Representation), or [`HighestWeight`](#mqtools.HighestWeight).
- **`highest_weight`** (`tuple | list | str | int | None`, default `None`): Tuple of Dynkin labels or representation label (optional when `root_space` is a `Representation` or `HighestWeight` carrying `.algebra`).
- **`slansky`** (`bool | None`, default `None`): Read Dynkin labels in Slansky numbering when `True` (inheriting `.slansky` from `root_space` or `highest_weight` when `None`).

##### Returns

- **`int`**: Weyl dimension $\dim V(\Lambda) \ge 1$.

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

`index_of` computes the integer Dynkin index $l(\Lambda) = 2T(\Lambda)$ of $V(\Lambda)$, normalized by the lacing ratio $r_{\mathfrak{g}} = (\alpha_{\text{long}}, \alpha_{\text{long}}) / (\alpha_{\text{short}}, \alpha_{\text{short}}) \in \{1, 2, 3\}$ as

$$
l(\Lambda) = \frac{2\dim V(\Lambda)}{r_{\mathfrak{g}}\, \dim \mathfrak{g}}\, C_2(\Lambda) \, ,
$$

so that $l(\mathrm{adj}) = 2h^\vee(\mathfrak{g})$ holds for every simple Lie algebra $\mathfrak{g}$. On a [`RepSum`](#mqtools.RepSum), it sums $l(\Lambda_a)$ weighted by the summand multiplicities.

##### Parameters

- **`root_space`** (`RootSpace | str | Representation | HighestWeight | RepSum`): Lie algebra label, [`RootSpace`](#mqtools.RootSpace), [`Representation`](#mqtools.Representation), [`HighestWeight`](#mqtools.HighestWeight), or [`RepSum`](#mqtools.RepSum).
- **`highest_weight`** (`tuple | list | str | int | None`, default `None`): Highest weight or representation label.
- **`slansky`** (`bool | None`, default `None`): Read Dynkin labels in Slansky numbering when `True` (inheriting `.slansky` from inputs when `None`).
- **`per_factor`** (`bool`, default `False`): Return the tuple of Dynkin indices per simple factor rather than their sum when `True`.

##### Returns

- **`int | tuple[int, ...]`**: Integer Dynkin index $l(\Lambda)$, or tuple over simple factors when `per_factor=True`.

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

Using the short-root normalization $(\alpha_{\text{short}}, \alpha_{\text{short}}) = 2$, `casimir_invariant` computes the quadratic Casimir eigenvalue

$$
C_2(\Lambda) = \frac{1}{2}(\Lambda, \Lambda + 2\rho) \, ,
$$

returned as a `sympy.Rational` (with abelian `"U1"` factors contributing `0`).

##### Parameters

- **`root_space`** (`RootSpace | str | Representation | HighestWeight`): Lie algebra label, [`RootSpace`](#mqtools.RootSpace), [`Representation`](#mqtools.Representation), or [`HighestWeight`](#mqtools.HighestWeight).
- **`highest_weight`** (`tuple | list | str | int | None`, default `None`): Highest weight or representation label.
- **`slansky`** (`bool | None`, default `None`): Read Dynkin labels in Slansky numbering when `True` (inheriting `.slansky` from inputs when `None`).
- **`per_factor`** (`bool`, default `False`): Return the tuple of `sympy.Rational` Casimir eigenvalues per simple factor (splitting `"D2"` into `("A1", "A1")`) rather than their sum when `True`.

##### Returns

- **`sympy.Rational | tuple[sympy.Rational, ...]`**: Quadratic Casimir eigenvalue $C_2(\Lambda)$, or tuple over simple factors when `per_factor=True`.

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

`adjoint_highest_weight` returns the Dynkin labels of the highest root $\theta$ of a simple Lie algebra $\mathfrak{g}$ (or `(0,)` for $\mathfrak{u}(1)$). Non-simple inputs such as $\mathfrak{d}_2 \cong \mathfrak{so}(4)$, `"A0"`, or direct sums raise `ValueError`.

##### Parameters

- **`algebra`** (`str | RootSpace`): Simple Lie algebra (or `"U1"`) string or [`RootSpace`](#mqtools.RootSpace).
- **`slansky`** (`bool | None`, default `None`): Return the Dynkin labels in Slansky numbering when `True` (inheriting `algebra.slansky` when `None`).

##### Returns

- **`tuple[int, ...]`**: Dynkin labels of the adjoint highest weight.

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

Exploiting the monotonicity of $\dim V(\Lambda)$ along fundamental weights, `find_highest_weights_by_dimension` searches the dominant weight lattice $P^+$ to find every irreducible representation of `algebra` with Weyl dimension `target_dim`.

##### Parameters

- **`algebra`** (`str | RootSpace`): Lie algebra label or [`RootSpace`](#mqtools.RootSpace).
- **`target_dim`** (`int`): Weyl dimension $\dim V(\Lambda) \ge 1$.
- **`slansky`** (`bool | None`, default `None`): Return [`HighestWeight`](#mqtools.HighestWeight) coordinates in Slansky numbering when `True` (inheriting `.slansky` from `algebra` when `None` and defaulting to `False` for strings).

##### Returns

- **`RepresentationList`**: Matching [`HighestWeight`](#mqtools.HighestWeight) objects.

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

`find_name_by_highest_weights` returns the representation label in Slansky / `LieART` notation (`"27"`, `r"\overline{27}"`, `"16_{s}"`, `"8_{v}"`, `"(3, 2)"`) for a dominant weight `highest_weight` on a simple, semisimple, or reductive Lie algebra.

##### Parameters

- **`algebra`** (`str | RootSpace`): Lie algebra label or [`RootSpace`](#mqtools.RootSpace).
- **`highest_weight`** (`tuple`): Tuple of dominant Dynkin labels.
- **`slansky`** (`bool | None`, default `None`): Read `highest_weight` in Slansky numbering when `True` (inheriting `.slansky` from inputs when `None`).

##### Returns

- **`str`**: Dimension label of the representation.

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

Under charge conjugation $\Lambda \mapsto \bar{\Lambda} = -w_0(\Lambda)$ induced by the longest Weyl element $w_0$, `get_conjugate_irrep` maps a tuple of Dynkin labels, [`Representation`](#mqtools.Representation), [`HighestWeight`](#mqtools.HighestWeight), or [`RepSum`](#mqtools.RepSum) to its contragredient partner while preserving summand multiplicities.

##### Parameters

- **`algebra`** (`str | object`): Lie algebra string, [`Representation`](#mqtools.Representation), [`HighestWeight`](#mqtools.HighestWeight), or [`RepSum`](#mqtools.RepSum).
- **`irrep`** (`tuple | object | None`, default `None`): Tuple of Dynkin labels or `RepSum` when `algebra` is passed as a string.
- **`slansky`** (`bool | None`, default `None`): Read and return Dynkin labels in Slansky numbering when `True` (inheriting `.slansky` from inputs when `None`).

##### Returns

- **`tuple | object`**: Conjugated tuple, `Representation`, `HighestWeight`, or `RepSum`.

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

`get_conjugate_weight` returns the Dynkin labels $\bar{\Lambda} = -w_0(\Lambda)$ of the contragredient representation $V(\Lambda)^*$ as a `tuple` on simple or direct-sum Lie algebras.

##### Parameters

- **`algebra`** (`str | RootSpace`): Lie algebra label or [`RootSpace`](#mqtools.RootSpace).
- **`highest_weight`** (`Any`): Tuple of Dynkin labels or representation label.
- **`slansky`** (`bool | None`, default `None`): Read and return coordinates in Slansky numbering when `True` (inheriting `.slansky` from inputs when `None`).

##### Returns

- **`tuple[int, ...]`**: Dynkin labels $\bar{\Lambda}$ of the conjugate highest weight.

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

`is_real_irrep` checks whether an irreducible representation $V(\Lambda)$ is self-conjugate ($\bar{\Lambda} = \Lambda$). Both orthogonal ($\mathrm{FS} = +1$) and symplectic ($\mathrm{FS} = -1$) representations return `True`.

##### Parameters

- **`algebra`** (`str | RootSpace | Representation | HighestWeight`): Lie algebra label, [`RootSpace`](#mqtools.RootSpace), [`Representation`](#mqtools.Representation), or [`HighestWeight`](#mqtools.HighestWeight).
- **`highest_weight`** (`Any`, default `None`): Highest weight or representation label when `algebra` is a string or `RootSpace`.
- **`slansky`** (`bool | None`, default `None`): Read Dynkin labels in Slansky numbering when `True` (inheriting `.slansky` from inputs when `None`).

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

`is_complex_irrep` checks whether $V(\Lambda)$ is complex ($\bar{\Lambda} \neq \Lambda$), as holds for chiral spinors of $D_{2k+1}$, fundamental representations of $A_{r \ge 2}$ and $E_6$, or states carrying a non-zero $\mathfrak{u}(1)$ charge.

##### Parameters

- **`algebra`** (`str | RootSpace | Representation | HighestWeight`): Lie algebra label, [`RootSpace`](#mqtools.RootSpace), [`Representation`](#mqtools.Representation), or [`HighestWeight`](#mqtools.HighestWeight).
- **`highest_weight`** (`Any`, default `None`): Highest weight or representation label when `algebra` is a string or `RootSpace`.
- **`slansky`** (`bool | None`, default `None`): Read Dynkin labels in Slansky numbering when `True` (inheriting `.slansky` from inputs when `None`).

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

To distinguish orthogonal (`+1`), complex (`0`), and symplectic or pseudoreal (`-1`) irreducible representations, `frobenius_schur_indicator` computes

$$
\mathrm{FS}(\Lambda) = \begin{cases} 0 & \text{if } \bar{\Lambda} \neq \Lambda \, , \\ (-1)^{\langle \Lambda, 2\rho^\vee \rangle} & \text{if } \bar{\Lambda} = \Lambda \, , \end{cases}
$$

and multiplies the indicators over simple factors on semisimple Lie algebras.

##### Parameters

- **`algebra`** (`str | RootSpace | Representation | HighestWeight`): Lie algebra label, [`RootSpace`](#mqtools.RootSpace), [`Representation`](#mqtools.Representation), or [`HighestWeight`](#mqtools.HighestWeight).
- **`highest_weight`** (`Any`, default `None`): Highest weight or representation label when `algebra` is a string or `RootSpace`.
- **`slansky`** (`bool | None`, default `None`): Read Dynkin labels in Slansky numbering when `True` (inheriting `.slansky` from inputs when `None`).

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
    *reps: Any,
    slansky: bool | None = None,
) -> RepSum
```

We decompose the tensor product $V(\Lambda_1) \otimes V(\Lambda_2) = \bigoplus_\mu N_{\Lambda_1 \Lambda_2}^\mu V(\mu)$ into irreducible summands with `decompose_product`, which applies the Brauer--Klimyk character formula by reflecting $\Omega(\Lambda_1) + \Lambda_2 + \rho$ into the dominant Weyl chamber weighted by reflection parities.

##### Parameters

- **`algebra_or_irrep1`** (`Any`): First [`Representation`](#mqtools.Representation) or [`RepSum`](#mqtools.RepSum) (in two-argument calls), or Lie algebra label / [`RootSpace`](#mqtools.RootSpace) (in three-argument calls).
- **`irrep2_or_spec1`** (`Any`): Second representation or sum (in two-argument calls), or first representation label (in three-argument calls).
- **`spec2_or_slansky`** (`Any`, default `None`): Second representation label (in three-argument calls), or `slansky` option (in two-argument calls).
- **`slansky`** (`bool | None`, default `None`): Format returned [`RepSum`](#mqtools.RepSum) keys in Slansky numbering when `True` (inheriting `.slansky` from operands when `None`).

##### Returns

- **`RepSum`**: Direct sum of irreducible summands.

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

Following Dynkin's classification of regular (Borel--de Siebenthal) and special ($S$) subalgebras, `BranchingEngine` tabulates maximal embeddings $\mathfrak{h} \subset \mathfrak{g}$ and their integer weight-restriction matrices $P : P(\mathfrak{g}) \to P(\mathfrak{h})$ on classical and exceptional Lie algebras. Non-maximal embeddings are constructed by composing maximal steps.

#### 3.1.1 Key Static & Class Methods

- **`BranchingEngine.get_subalgebras(algebra: str | RootSpace, include_types: Sequence[str] | set[str] | str | None = None) -> list[tuple[str, numpy.ndarray, str]]`**: Return `(target, projection_matrix, embedding_type)` triples for the maximal subalgebras of `algebra`, filtered by `include_types` when given.
- **`BranchingEngine.get_subalgebras_composite(algebra: str) -> list[tuple[str, numpy.ndarray, str]]`**: Enumerate single-step regular, special, and diagonal $\mathfrak{g} \oplus \mathfrak{g} \to \mathfrak{g}_{\mathrm{diag}}$ embeddings of a direct-sum Lie algebra.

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
    slansky: bool | None = None,
) -> list
```

`get_subalgebras` lists all maximal subalgebras $\mathfrak{h} \subset \mathfrak{g}$ of a simple or direct-sum Lie algebra `algebra`, restricted to the classes in `include_types` when specified.

##### Parameters

- **`algebra`** (`str | RootSpace`): Ambient Lie algebra string or [`RootSpace`](#mqtools.RootSpace).
- **`include_details`** (`bool`, default `False`): Return distinct subalgebra strings when `False`, or dictionaries containing `"target"`, `"type"`, and `"projection_matrix"` when `True`.
- **`include_types`** (`Sequence[str] | set[str] | str | None`, default `None`): Filter selecting `"R"` (`"regular"`), `"S"` (`"special"`), `"D"` (`"diagonal"`), or `"non-semisimple"`.

##### Returns

- **`list[str] | list[dict]`**: Sorted names of maximal subalgebras, or embedding dictionaries when `include_details=True`.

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

For an embedding $\mathfrak{h} \subset \mathfrak{g}$, `projection_matrix` builds the $r_{\mathfrak{h}} \times r_{\mathfrak{g}}$ integer matrix $P$ defining the weight-restriction map $\mu_{\mathfrak{h}} = P \mu_{\mathfrak{g}}$ in Dynkin coordinates. When $\mathfrak{h}$ is not maximal in $\mathfrak{g}$, intermediate maximal embeddings are chained by breadth-first search, and `embedding_index` selects among inequivalent embeddings for the same pair $(\mathfrak{g}, \mathfrak{h})$.

##### Parameters

- **`source_algebra`** (`str | RootSpace`): Ambient Lie algebra $\mathfrak{g}$.
- **`target_algebra`** (`str | list | RootSpace`): Subalgebra $\mathfrak{h}$ (for example `"D5 + U1"` or `["A5", "A1"]`).
- **`embedding_type`** (`str | None`, default `None`): Embedding class (`"R"`, `"S"`, `"D"`, or `"non-semisimple"`), or `None`.
- **`embedding_index`** (`int`, default `0`): Zero-based index selecting among inequivalent embeddings $\mathfrak{h} \hookrightarrow \mathfrak{g}$.
- **`slansky`** (`bool | None`, default `None`): Write $P$ in Slansky coordinates when `True` (inheriting `.slansky` from `RootSpace` inputs when `None`).
- **`return_all`** (`bool`, default `False`): Return all inequivalent restriction matrices reaching `target_algebra` when `True`.

##### Returns

- **`numpy.ndarray | list[numpy.ndarray]`**: Integer matrix $P$ (or list of matrices when `return_all=True`).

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
    target_algebra: str | RootSpace | Sequence[str | RootSpace],
    highest_weight: tuple | list | str | int | RepSum | None = None,
    slansky: bool | None = None,
    embedding_type: str | Sequence[str | None] | None = None,
    embedding_index: int | Sequence[int] = 0,
    rule_index: int | Sequence[int] | None = None,
    *,
    chain: bool | None = None,
    factor: int | None = None,
) -> RepSum
```

We decompose an irreducible representation $V(\Lambda)$ (or a [`RepSum`](#mqtools.RepSum)) of `source_algebra` into $\mathfrak{h}$-multiplets on `target_algebra` with `decompose_irrep`, computing

$$
\left. V(\Lambda) \right|_{\mathfrak{h}} = \bigoplus_{\mu} b_{\Lambda}^{\mu}\, V_{\mathfrak{h}}(\mu) \, ,
$$

by restricting the weight system through $P$ and subtracting dominant characters of $\mathfrak{h}$.

##### Parameters

- **`source_algebra`** (`str | RootSpace | Representation | RepSum`): Ambient Lie algebra, [`RootSpace`](#mqtools.RootSpace), [`Representation`](#mqtools.Representation), [`HighestWeight`](#mqtools.HighestWeight), or [`RepSum`](#mqtools.RepSum).
- **`target_algebra`** (`str | RootSpace`): Subalgebra $\mathfrak{h}$ or `RootSpace`.
- **`highest_weight`** (`tuple | list | str | int | RepSum | None`, default `None`): Representation of $\mathfrak{g}$ (optional when `source_algebra` already carries a representation).
- **`slansky`** (`bool | None`, default `None`): Read input and format output Dynkin labels in Slansky numbering when `True` (inheriting `.slansky` from inputs when `None`).
- **`embedding_type`** (`str | None`, default `None`): Embedding class (`"R"`, `"S"`, or `"D"`), or `None`.
- **`embedding_index`** (`int`, default `0`): Zero-based index among inequivalent embeddings $\mathfrak{h} \hookrightarrow \mathfrak{g}$.
- **`rule_index`** (`int | None`, default `None`): Alias overriding `embedding_index` when given.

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

Given a custom $r_{\mathfrak{h}} \times r_{\mathfrak{g}}$ integer matrix `projection_matrix`, `decompose_irrep_by_projection` branches an irreducible [`Representation`](#mqtools.Representation) onto `target_root_space` without searching the subalgebra tables.

##### Parameters

- **`irrep`** (`Representation`): Irreducible [`Representation`](#mqtools.Representation) $V(\Lambda)$ of $\mathfrak{g}$.
- **`target_root_space`** (`RootSpace`): [`RootSpace`](#mqtools.RootSpace) of the subalgebra $\mathfrak{h}$.
- **`projection_matrix`** (`numpy.ndarray`): Integer matrix $P$ of shape `(target_root_space.rank, irrep.root_space.rank)`.
- **`slansky`** (`bool | None`, default `None`): Compute and format Dynkin labels in Slansky numbering when `True` (inheriting `.slansky` from `irrep` or `target_root_space` when `None`).

##### Returns

- **`RepSum`**: Direct sum of $\mathfrak{h}$-multiplets on `target_root_space`.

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

We store the result of [`identify_algebra`](#mqtools.identify_algebra) in an `AlgebraMatch`, which records the flavor algebra $\mathfrak{g}_F$ and manifest subalgebra $\mathfrak{h}_{\text{manifest}} \subseteq \mathfrak{g}_F$ together with the monomial maps between $\mathbf{x}$ and $\mathbf{y}$. Once attached to a [`SeriesResult`](series_result.md#mqtools.SeriesResult), `.rewrite()` and `.to_hwg()` (as well as character decomposition) act on the series without repeating the search.

##### Parameters

- **`data`** (`dict`): Match dictionary containing `"algebra"`, `"mapping"`, `"depth"`, and any branching or $\mathbb{Z}_2$-involution entries.
- **`source_fugacities`** (`list | None`, default `None`): Quiver or flavor fugacity symbols $\mathbf{x}$.
- **`target_fugacities`** (`list | None`, default `None`): Fundamental-weight fugacity symbols $\mathbf{y}$.
- **`series`** (`SeriesResult | None`, default `None`): [`SeriesResult`](series_result.md#mqtools.SeriesResult) used by `.rewrite()`, `.decompose()`, and `.to_hwg()` when no `series` argument is given.

#### 4.1.1 Key Attributes & Methods

- **`.algebra`** (`str`), **`.manifest_algebra`** (`str`), **`.subalgebra`** (`str | None`), **`.depth`** (`int`): Identified flavor algebra $\mathfrak{g}_F$, manifest subalgebra $\mathfrak{h}_{\text{manifest}}$ carried by the fugacities (differing from `.algebra` on Depth `3`/`4` branchings and $\mathbb{Z}_2$-graded matches), branched subalgebra, and search depth (`1` to `4`).
- **`.source_fugacities`** (`list`), **`.target_fugacities`** (`list`): Ordered fugacity symbols $\mathbf{x}$ and $\mathbf{y}$.
- **`.mapping`** / **`.forward_map`** (`dict`), **`.inverse_map`** (`dict`), and **`.specialization_map`** (`dict`): Monomial map $\mathbf{x}(\mathbf{y})$ from source fugacities to fundamental-weight fugacities (empty on non-invertible specializations and $\mathbb{Z}_2$-graded orthosymplectic matches), together with its inverse $\mathbf{y}(\mathbf{x})$ or specialization map.
- **`.rewrite(series=None, *, slansky=False)`** (aliases **`.rewrite_series`**, **`.rewrite_in_fugacities`**) $\to$ [`SeriesResult`](series_result.md#mqtools.SeriesResult): Substitute `.mapping` into `series` (or the stored series), permuting $\mathbf{y}$ into Slansky numbering when `slansky=True` and raising `ValueError` on non-invertible specializations or $\mathbb{Z}_2$-graded matches.
- **`.decompose(series=None, **kwargs)`** $\to$ [`SeriesResult`](series_result.md#mqtools.SeriesResult): Rewrite and decompose each $t^k$ coefficient into [`RepSum`](#mqtools.RepSum) characters of `.manifest_algebra` (forwarding `slansky=True` when requested).
- **`.to_hwg(series=None, **kwargs)`** $\to$ [`SeriesResult`](series_result.md#mqtools.SeriesResult): Compute the highest weight generating function in `.manifest_algebra` (forwarding `slansky=True` when requested).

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

We determine the flavor symmetry algebra $\mathfrak{g}_F$ from a spin-$1$ character or refined [`SeriesResult`](series_result.md#mqtools.SeriesResult) in $k$ fugacities $\mathbf{x} = (x_1, \dots, x_k)$ with `identify_algebra`, solving

$$
[t^{p_1}]\, \mathrm{HS}(t, \mathbf{x}) = \chi_{\mathrm{adj}}^{\mathfrak{g}_F}\!\big(\mathbf{y}(\mathbf{x})\big) \, , \qquad x_a = \prod_{j=1}^k y_j^{M_{aj}} \, ,
$$

over up to four search levels (1 through 4). Depths 1 and 2 match full-rank simple or reductive adjoint characters and orthogonalize any $\mathfrak{u}(1)$ charges at higher order in $t$. When `nodes` is omitted, candidate ranks are bounded by $\max(k + 4, 8)$ with at most four $\mathfrak{u}(1)$ factors. Passing `orthosymplectic=True` instead matches $\mathbb{Z}_2$-graded spin-$1$ coefficients $d_+ + d_- w$ ($w^2 = 1$) against involutions $\mathfrak{g}_F = \mathfrak{g}_+ \oplus \mathfrak{g}_-$. Moreover, when an orthosymplectic Coulomb series carries Cartan fugacities $\mathbf{x}$ on Hall--Littlewood tails together with the discrete $\mathbb{Z}_2$ parity fugacity $w$ ($w^2 = 1$), we decompose the spin-$1$ character as

$$
\chi(\mathbf{x}, w) = \chi_+(\mathbf{x}) + w\,\chi_-(\mathbf{x}) \, ,
$$

where $\chi_+(\mathbf{x})$ determines the manifest $w$-even subalgebra $\mathfrak{g}_+$ (`manifest_algebra`) while $\chi_-(\mathbf{x})$ fixes the odd coset $\mathfrak{g}_-$ inside $\mathfrak{g}_F$ (`algebra`). Here, the continuous weights in $\mathbf{x}$ resolve dimension coincidences left open by $w$-only grading.

Let us next consider $k < \mathrm{rk}(\mathfrak{g}_F)$ at Depth 3. Direct sums without repeated simple factors are skipped here, and a breadth-first search explores up to $64$ subalgebra states (of path length at most $5$) satisfying $n_{\text{terms}}(\chi_{\text{in}}) \le n_{\text{terms}}(\chi_{\mathfrak{h}})$. Regular ($R$) and special ($S$) branchings apply during the first two steps on states with at most two semisimple factors, whereas steps $3$ and $4$ take diagonal ($D$) contractions of repeated factors. At Depth 4, the search finally tests rank-reducing monomial specializations on candidate algebras and Depth-3 states within two branching steps whenever $\lvert \text{pool} \rvert^{r} \le 2 \times 10^6$.

##### Parameters

- **`expr`** (`sympy.Expr | SeriesResult`): Spin-$1$ character polynomial or graded [`SeriesResult`](series_result.md#mqtools.SeriesResult).
- **`source_fugacities`** (`Sequence | str | None`, default `None`): Source fugacity symbols (detected from `expr` when `None`).
- **`target_fugacities`** (`Sequence | str | None`, default `None`): Fundamental-weight fugacity symbols or string prefix (`y_1, ..., y_k` when `None`).
- **`depth`** (`int`, default `3`): Maximum search depth in `{1, 2, 3, 4}`.
- **`nodes`** (`int | Quiver | None`, default `None`): Node count or [`Quiver`](quiver.md#mqtools.Quiver) bounding the rank and $\mathfrak{u}(1)$ factors, or `None`.
- **`allow_inverses`** (`bool`, default `False`): Include inverse monomials $z_i^{-1}$ in Depth `4` specialization pools when `True`.
- **`return_all`** (`bool`, default `False`): Return all matching [`AlgebraMatch`](#mqtools.AlgebraMatch) candidates when `True`.
- **`verbose`** (`bool`, default `False`): Print search progress at each depth when `True`.
- **`power`** (`int | float | None`, default `None`): $t$-exponent of the spin-$1$ character when `expr` is a graded series, or `None`.
- **`use_pl`** (`bool`, default `False`): Extract the spin-$1$ character from $\mathrm{PL}[\mathrm{HS}]$ to strip free hypermultiplets when `True`.
- **`orthosymplectic`** (`bool`, default `False`): Match $\mathbb{Z}_2$-graded characters $d_+ + d_- w$ (or hybrid $\chi_+(\mathbf{x}) + w\,\chi_-(\mathbf{x})$ with $w^2 = 1$) over inner and outer involutions of reductive Lie algebras.
- **`_full_series`** (`tuple | None`, default `None`): Tuple `(series_expr, grading_var, adj_deg)` used to orthogonalize $\mathfrak{u}(1)$ charges at higher order, or `None`.
- **`warn`** (`bool`, default `True`): Issue `MqtoolsWarning` on Depth `4` specialization matches that cannot be checked at higher order when `True`.

##### Returns

- **`AlgebraMatch | list[AlgebraMatch] | None`**: Best [`AlgebraMatch`](#mqtools.AlgebraMatch) (or list when `return_all=True`, or `None` if unmatched).

```python
import mqtools as mq

q = mq.dynkin_quiver("A2", affine=True)
hs = q.coulomb_hs(order=2, refined=True, decoupling_node=0)
m = mq.identify_algebra(hs)
print(m.algebra, m.mapping)

q_osp = mq.Quiver(
    ["SO(2)", "USp(2)", "SO(6)", "USp(2)", "SO(2)", "USp(8)"],
    [
        (0, 1),
        (1, 2),
        (2, 3),
        (3, 4),
        (2, 5),
        (5, 5, (1, 1, "antisymmetric")),
    ],
)
m_osp = mq.identify_algebra(q_osp.coulomb_hs(order=1, refined=True))
print(m_osp.algebra, "| manifest:", m_osp.manifest_algebra)
```

```text
A2 {z1: 1/(y1*y2), z2: y2**2/y1}
A3 | manifest: A1 + A1 + U1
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

`find_fugacity_mapping` solves for an invertible monomial substitution $z_i \mapsto \prod_j y_j^{M_{ij}}$ mapping `source_expr` in `source_fugacities` onto `target_expr` in `target_fugacities` by matching simple-root exponent bases.

##### Parameters

- **`source_expr`** (`sympy.Expr | SeriesResult`): Character polynomial in `source_fugacities`.
- **`source_fugacities`** (`Sequence`): Ordered fugacity symbols $\mathbf{z}$.
- **`target_expr`** (`sympy.Expr | SeriesResult`): Character polynomial in `target_fugacities`.
- **`target_fugacities`** (`Sequence`): Ordered fugacity symbols $\mathbf{y}$.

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

`irrep_character` computes the Weyl character of an irreducible representation $V(\Lambda)$ in fundamental-weight fugacities $\mathbf{z} = (z_1, \dots, z_r)$, defined by

$$
\chi_\Lambda^{\mathfrak{g}}(\mathbf{z}) = \sum_{\mu \in \Omega(\Lambda)} m_\Lambda(\mu) \prod_{i=1}^r z_i^{\mu_i} \, ,
$$

and returns a [`SeriesResult`](series_result.md#mqtools.SeriesResult).

##### Parameters

- **`algebra`** (`str | RootSpace`): Lie algebra label or [`RootSpace`](#mqtools.RootSpace).
- **`highest_weight`** (`Sequence[int] | str | int`): Dynkin labels or representation label.
- **`fugacities`** (`Sequence | str | None`, default `None`): Fugacity variables or prefix string (defaults to `z1, ..., zr`).
- **`slansky`** (`bool`, default `False`): Read Dynkin labels in Slansky numbering when `True`.

##### Returns

- **`SeriesResult`**: Weyl character $\chi_\Lambda^{\mathfrak{g}}(\mathbf{z})$.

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

For a simple, semisimple, or reductive Lie algebra $\mathfrak{g}$, `adjoint_character` computes $\chi_{\mathrm{adj}}^{\mathfrak{g}}(\mathbf{z}) = \mathrm{rk}(\mathfrak{g}) + \sum_{\alpha \in \Phi(\mathfrak{g})} \mathbf{z}^\alpha$, splitting `fugacities` over direct-sum factors.

##### Parameters

- **`algebra`** (`str | RootSpace`): Simple, semisimple, or reductive Lie algebra string (such as `"A2"`, `"E6"`, or `"A1 + U1"`) or [`RootSpace`](#mqtools.RootSpace).
- **`fugacities`** (`Sequence | str | None`, default `None`): Fugacity variables of length $\mathrm{rk}(\mathfrak{g})$ or string prefix.
- **`slansky`** (`bool`, default `False`): Compute in Slansky coordinates when `True`.

##### Returns

- **`SeriesResult`**: Adjoint character $\chi_{\mathrm{adj}}^{\mathfrak{g}}(\mathbf{z})$ as a [`SeriesResult`](series_result.md#mqtools.SeriesResult).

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

`make_character` builds either a list of adjoint characters for a sequence of Lie algebra labels `configs`, or a linear combination $\sum_\Lambda c_\Lambda \chi_\Lambda(\mathbf{z})$ when `configs` is a single algebra and `fugacities` is a `{highest_weight: multiplicity}` dictionary.

##### Parameters

- **`configs`** (`Sequence[str] | str`): Sequence of Lie algebra strings (for adjoint characters) or a single Lie algebra string (when `fugacities` maps highest weights to multiplicities).
- **`fugacities`** (`Any`, default `None`): Fugacity variables when `configs` is a sequence, or `{highest_weight: multiplicity}` dictionary for a single algebra.
- **`third_arg`** (`Any`, default `None`): Fugacity variables when `fugacities` is a `{highest_weight: multiplicity}` dictionary.
- **`slansky`** (`bool`, default `False`): Use Slansky numbering when `True`.

##### Returns

- **`list[SeriesResult] | SeriesResult`**: Character polynomial(s) wrapped in [`SeriesResult`](series_result.md#mqtools.SeriesResult).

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

Starting from a Weyl-invariant Laurent polynomial `expr` in fundamental-weight fugacities, `character_decomposition` subtracts dominant Weyl characters of `algebra` until the remainder vanishes, returning the [`RepSum`](#mqtools.RepSum) $\bigoplus_\Lambda c_\Lambda V(\Lambda)$.

##### Parameters

- **`expr`** (`sympy.Expr | SeriesResult`): Character polynomial in fundamental-weight fugacities.
- **`fugacities`** (`Sequence | str | None`, default `None`): Fugacity variables (detected from `expr` when `None`).
- **`algebra`** (`str | RootSpace`, default `"A"`): Lie algebra label or [`RootSpace`](#mqtools.RootSpace).
- **`max_iter`** (`int | None`, default `None`): Upper bound on the number of subtraction steps, or `None`.
- **`slansky`** (`bool`, default `False`): Return [`RepSum`](#mqtools.RepSum) keys in Slansky numbering when `True`.

##### Returns

- **`RepSum`**: Decomposition of `expr` into irreducible representations.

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

`highest_weights_from` decomposes `expr` on `algebra` with [`character_decomposition`](#mqtools.character_decomposition) and returns the list of distinct [`HighestWeight`](#mqtools.HighestWeight) summands.

##### Parameters

- **`expr`** (`sympy.Expr | SeriesResult`): Character polynomial in `fugacities`.
- **`fugacities`** (`Sequence | str | None`, default `None`): Fugacity symbols or prefix string.
- **`algebra`** (`str | RootSpace`, default `"A"`): Lie algebra label or [`RootSpace`](#mqtools.RootSpace).
- **`slansky`** (`bool`, default `False`): Read and return Dynkin labels in Slansky numbering when `True`.

##### Returns

- **`list[HighestWeight]`**: Dominant [`HighestWeight`](#mqtools.HighestWeight) tuples occurring in `expr`.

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

`monomial_coefficient` extracts the coefficient of $\prod_{i=1}^r z_i^{e_i}$ from a Laurent polynomial or [`SeriesResult`](series_result.md#mqtools.SeriesResult) `expr`.

##### Parameters

- **`expr`** (`sympy.Expr | SeriesResult`): Multivariate Laurent polynomial.
- **`fugacities`** (`Sequence | dict`): Ordered fugacity symbols, or a `{var: exponent}` mapping when `exponents=None`.
- **`exponents`** (`Sequence[int] | int | None`, default `None`): Integer exponent tuple matching `fugacities`.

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

We form the Laurent monomials $\prod_{j=1}^r z_j^{M_{ij}}$ in `fugacities` from the rows of a weight or root matrix $M_{ij}$ using `star_product`.

##### Parameters

- **`matrix`** (`Iterable[Sequence[int | float]]`): Sequence or 2D array of weight or root vectors.
- **`fugacities`** (`Sequence | sympy.Expr | str | None`, default `None`): Fugacity symbols or prefix string (defaults to `z1, ..., zr`).

##### Returns

- **`list[sympy.Expr]`**: Laurent monomials formed from the rows of `matrix`.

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

By Kac's theorem, `KacAutomorphism` parameterizes a finite-order homomorphism $\sigma : \mathbb{Z}_N \to \mathrm{Aut}(\mathfrak{g})$ on the Dynkin diagram of $\mathfrak{g}^{(\ell)}$ ($\ell \in \{1, 2, 3\}$) by non-negative integers $\mathbf{s} = (s_0, s_1, \dots, s_m)$ with period

$$
N = \ell \sum_{i=0}^m a_i s_i \, ,
$$

and effective order $N / \gcd(s_0, \dots, s_m)$ in $\mathrm{Aut}(\mathfrak{g})$. Deleting nodes with $s_i > 0$ isolates the fixed subalgebra $\mathfrak{g}^\sigma$: the subdiagram $\{i \mid s_i = 0\}$ generates $[\mathfrak{g}^\sigma, \mathfrak{g}^\sigma]$, accompanied by $\mathfrak{u}(1)^k$ of rank $k = \lvert \{i \mid s_i > 0\} \rvert - 1$.

##### Parameters

- **`algebra`** (`str`): Cartan--Killing label of a simple Lie algebra (`"A2"`, `"D4"`, `"E6"`).
- **`order`** (`int`): Cyclic period $N = \ell \sum_{i=0}^m a_i s_i$.
- **`effective_order`** (`int`): Order of the image automorphism in $\mathrm{Aut}(\mathfrak{g})$.
- **`twist`** (`int`): Diagram twist $\ell \in \{1, 2, 3\}$ (`1` for inner automorphisms, `2` or `3` for outer automorphisms).
- **`kac_labels`** (`tuple[int, ...]`): Non-negative Kac integers $(s_0, \dots, s_m)$ with $s_0$ on the affine node `0`.
- **`slansky`** (`bool`, default `False`): Whether untwisted finite nodes follow Slansky numbering.

#### 5.1.1 Key Attributes & Methods

| Attribute / Method | Type / Signature | Description |
| :--- | :--- | :--- |
| `algebra` / `slansky` | `str` / `bool` | Cartan--Killing label of $\mathfrak{g}$ and numbering on finite nodes |
| `order` / `effective_order` / `twist` | `int` | Cyclic period $N = \ell \sum_{i=0}^m a_i s_i$, adjoint order $N / \gcd(\mathbf{s})$, and twist $\ell \in \{1, 2, 3\}$ |
| `kac_labels` | `tuple[int, ...]` | Non-negative Kac integers $(s_0, s_1, \dots, s_m)$ with $s_0$ on node `0` |
| `active_nodes` / `zero_nodes` | `tuple[int, ...]` | Sorted node indices on $\mathfrak{g}^{(\ell)}$ with $s_i > 0$ (`active_nodes`) and $s_i = 0$ (`zero_nodes`) |
| `is_inner` / `is_outer` / `is_faithful` | `bool` | Checks for inner ($\ell = 1$), outer ($\ell > 1$), and faithful ($\gcd(\mathbf{s}) = 1$) actions |
| `fixed_subalgebra` / `fixed_semisimple_part` / `fixed_u1_rank` | `str` / `str` / `int` | Fixed subalgebra $\mathfrak{g}^\sigma = [\mathfrak{g}^\sigma, \mathfrak{g}^\sigma] \oplus \mathfrak{u}(1)^k$, its semisimple part, and abelian rank $k$ |
| `grading_dimensions` | `tuple[int, ...]` | Eigenspace dimensions $(\dim \mathfrak{g}_0, \dots, \dim \mathfrak{g}_{N-1})$ summing to $\dim(\mathfrak{g})$ |
| `coweight` | `tuple[int, ...] \| None` | Fundamental coweight coefficients $(s_1, \dots, s_r)$ when $\ell = 1$, or `None` when $\ell > 1$ |
| `in_bourbaki()` / `in_slansky()` | `() -> KacAutomorphism` | Copy converted to Bourbaki (`slansky=False`) or Slansky (`slansky=True`) numbering |
| `lifting_obstruction(global_group=None, *, order=None, warn=True)` | `lifting_obstruction(...) -> LiftingObstruction` | Stiefel--Whitney lifting obstruction in $H^2(B\mathbb{Z}_N, \pi_1(G))$ on `global_group` |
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

`kac_automorphism` builds a [`KacAutomorphism`](#mqtools.KacAutomorphism) from the Kac labels `kac_labels` on $\mathfrak{g}^{(\ell)}$, computing the period $N = \ell \sum_{i=0}^m a_i s_i$ and the effective order $N / \gcd(\mathbf{s})$ from [`kac_marks`](#mqtools.kac_marks).

##### Parameters

- **`algebra`** (`str | RootSpace`): Simple Lie algebra or twisted affine string (`"E6"`, `"E6^(2)"`, `"D4^(3)"`) or [`RootSpace`](#mqtools.RootSpace).
- **`kac_labels`** (`Sequence[int]`): Non-negative Kac integers $(s_0, \dots, s_m)$ not all zero.
- **`twist`** (`int | None`, default `None`): Diagram twist $\ell \in \{1, 2, 3\}$ (inferred from `algebra` when `None`, else `1`).
- **`slansky`** (`bool | None`, default `None`): Use Slansky numbering on finite nodes for $\ell = 1$ when `True`.

##### Returns

- **`KacAutomorphism`**: [`KacAutomorphism`](#mqtools.KacAutomorphism) defined by `kac_labels`.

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

For a simple Lie algebra `algebra` and positive integer `order`, `kac_automorphisms` enumerates Kac label tuples $\mathbf{s}$ on $\mathfrak{g}^{(\ell)}$ with period $N = \text{order}$ and selects one representative per equivalence class under $\mathrm{Aut}(\mathfrak{g})$, $\mathrm{Inn}(\mathfrak{g})$, or $\mathrm{Ad}_G$-conjugacy.

##### Parameters

- **`algebra`** (`str | RootSpace`): Simple Lie algebra or twisted affine string or [`RootSpace`](#mqtools.RootSpace).
- **`order`** (`int`): Positive cyclic period $N \ge 1$.
- **`twist`** (`int | None`, default `None`): Restrict to a single twist $\ell \in \{1, 2, 3\}$ when given.
- **`faithful_only`** (`bool`, default `True`): Keep only actions whose image has order equal to `order` in $\mathrm{Aut}(\mathfrak{g})$ ($\gcd(s_0, \dots, s_m) = 1$) for `"aut"`, `"inn"`, or `"none"`, or order equal to `order` in $G = \widetilde{G}/Z_{\mathrm{quot}}$ when `conjugacy` is a [`GlobalLieGroup`](#mqtools.GlobalLieGroup).
- **`adjoint_faithful`** (`bool`, default `False`): Require $\gcd(s_0, \dots, s_m) = 1$ (so that the image has order equal to `order` in $G_{\mathrm{ad}}$) even when `conjugacy` is a [`GlobalLieGroup`](#mqtools.GlobalLieGroup).
- **`include_outer`** (`bool`, default `True`): Include outer twists $\ell \in \{2, 3\}$ dividing `order` when `twist=None`.
- **`conjugacy`** (`str | GlobalLieGroup`, default `"aut"`): Equivalence relation (`"aut"`, `"inn"`, `"none"`, or a [`GlobalLieGroup`](#mqtools.GlobalLieGroup) / group string for $G$-conjugacy of $\mathbb{Z}_N \to G$; for $\ell > 1$ on $D_4$, `"inn"` classifies classes inside the pinned outer coset $D_4^{(2)}$).
- **`slansky`** (`bool | None`, default `None`): Use Slansky numbering on finite nodes for $\ell = 1$ when `True`.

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

`outer_automorphism_group` returns the diagram symmetry group $\mathrm{Out}(\mathfrak{g}) \cong \mathrm{Aut}(\mathfrak{g}) / \mathrm{Inn}(\mathfrak{g})$ as a [`SymmetryGroup`](core.md#mqtools.SymmetryGroup) acting on `1`-based simple-root indices `[1, ..., r]`.

##### Parameters

- **`algebra`** (`str | RootSpace`): Simple or semisimple Lie algebra label or [`RootSpace`](#mqtools.RootSpace).
- **`allow_factor_permutations`** (`bool`, default `True`): Include permutations exchanging isomorphic simple factors on semisimple algebras when `True`.
- **`slansky`** (`bool | None`, default `None`): Express node permutations in Slansky numbering when `True`.

##### Returns

- **`SymmetryGroup`**: Outer automorphism group in disjoint cycle notation.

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

On an untwisted or twisted affine Dynkin diagram $\widetilde{D}(\mathfrak{g}^{(\ell)})$, `affine_diagram_automorphisms` returns $\mathrm{Aut}(\widetilde{D}(\mathfrak{g}^{(\ell)}))$ (or its normal inner subgroup $\Omega(\mathfrak{g}) \cong Z(\widetilde{G})$ when `inner_only=True`) as a [`SymmetryGroup`](core.md#mqtools.SymmetryGroup) acting on `0`-based extended node indices.

##### Parameters

- **`algebra`** (`str | RootSpace`): Simple or semisimple Lie algebra label (with optional `"^(ell)"` suffix) or [`RootSpace`](#mqtools.RootSpace).
- **`twist`** (`int | None`, default `None`): Diagram twist $\ell \in \{1, 2, 3\}$ (defaults to `1` or inline suffix).
- **`inner_only`** (`bool`, default `False`): Restrict to the inner subgroup $\Omega(\mathfrak{g}) \cong Z(\widetilde{G})$ when `True` (requires $\ell = 1$).
- **`allow_factor_permutations`** (`bool`, default `True`): Include permutations exchanging isomorphic simple factors on semisimple algebras when `True`.
- **`slansky`** (`bool | None`, default `None`): Use Slansky numbering on finite nodes when `True`.

##### Returns

- **`SymmetryGroup`**: Automorphism group of the affine diagram in disjoint cycle notation.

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

We implement the Chevalley lift $\widehat{\rho} : \mathrm{Aut}(\widetilde{D}(\mathfrak{g})) \to \mathrm{Aut}(\mathfrak{g}) \subset \mathrm{GL}(\mathfrak{g})$ in `AffineDiagramHomomorphism`. Each symmetry of the untwisted affine Dynkin diagram is mapped to an integer matrix of size $\dim(\mathfrak{g}) \times \dim(\mathfrak{g})$ on a Chevalley basis of $\mathfrak{g}$. Both cyclic and non-abelian diagram subgroups $H \le \mathrm{Aut}(\widetilde{D}(\mathfrak{g}))$ are supported. Averaging $\widehat{\rho}(\gamma)$ over $H$ defines the Reynolds projector

$$
P_H = \frac{1}{\lvert H \rvert} \sum_{\gamma \in H} \widehat{\rho}(\gamma) \, , \qquad \mathfrak{g}^{\widehat{\rho}(H)} = \mathrm{Im}(P_H) \, ,
$$

whose image gives the fixed subalgebra $\mathfrak{g}^{\widehat{\rho}(H)}$. Under quiver wreathing of $\mathfrak{g}^{(1)}$ by $H$, this subalgebra determines the spin-$1$ flavor symmetry preserved on the Coulomb branch, including non-abelian cases such as $S_3$ on $E_6^{(1)}$ or $S_4$ on $D_4^{(1)}$.

##### Parameters

- **`algebra`** (`str | RootSpace`): Simple or semisimple Lie algebra string (`"D4"`, `"E6"`, `"A2 + A2"`) or [`RootSpace`](#mqtools.RootSpace).
- **`allow_factor_permutations`** (`bool`, default `True`): Include symmetries permuting isomorphic simple factors when `True`.
- **`slansky`** (`bool | None`, default `None`): Use Slansky numbering on finite nodes when `True`.

#### 5.6.1 Key Attributes & Methods

| Attribute / Method | Type / Signature | Description |
| :--- | :--- | :--- |
| `algebra` / `components` / `slansky` | `str` / `tuple[str, ...]` / `bool` | Cartan--Killing string, simple factor labels, and root-numbering convention |
| `dimension` | `int` | Dimension $\dim(\mathfrak{g})$ of the Chevalley basis |
| `nodes` / `component_node_ranges` | `tuple[int, ...]` / `tuple[tuple[int, ...], ...]` | Zero-based node indices on $\widetilde{D}(\mathfrak{g})$ and node ranges per simple factor |
| `group` / `inner_group` / `outer_group` | `SymmetryGroup` | Full diagram group $\mathrm{Aut}(\widetilde{D}(\mathfrak{g}))$, inner subgroup $\Omega(\mathfrak{g})$, and outer subgroup |
| `align_quiver(quiver)` | `align_quiver(quiver) -> dict[int, int]` | Node bijection `{quiver_node: cartan_node}` from an unframed affine [`Quiver`](quiver.md#mqtools.Quiver) |
| `from_quiver_symmetry(quiver, subgroup)` | `from_quiver_symmetry(...) -> SymmetryGroup` | Map a symmetry element or subgroup from quiver vertex indices onto `self.nodes` |
| `is_inner(elem_or_subgroup, *, quiver=None)` | `is_inner(...) -> bool` | Test whether an element or subgroup lifts into $\mathrm{Inn}(\mathfrak{g})$ ($\Omega(\mathfrak{g})$) |
| `outer_order(elem, *, quiver=None)` | `outer_order(...) -> int` | Order of $[\widehat{\rho}(\text{elem})]$ in $\mathrm{Out}(\mathfrak{g}) = \mathrm{Aut}(\mathfrak{g}) / \mathrm{Inn}(\mathfrak{g})$ |
| `matrix(elem, *, quiver=None)` | `matrix(...) -> numpy.ndarray` | Integer $\dim(\mathfrak{g}) \times \dim(\mathfrak{g})$ Chevalley matrix $\widehat{\rho}(\text{elem})$ |
| `projector(subgroup, *, quiver=None)` | `projector(...) -> numpy.ndarray` | Idempotent Reynolds projector $P_H$ onto $\mathfrak{g}^{\widehat{\rho}(H)}$ |
| `fixed_point_subalgebra(subgroup, *, quiver=None)` | `fixed_point_subalgebra(...) -> str` | Cartan--Killing string of the fixed subalgebra $\mathfrak{g}^{\widehat{\rho}(H)}$ |
| `conjugacy_classes_of_subgroups()` | `() -> list[SymmetryGroup]` | Representatives of all $\mathrm{Aut}(\widetilde{D}(\mathfrak{g}))$-conjugacy classes of subgroups |
| `subgroups_summary(*, up_to_conjugacy=True)` | `subgroups_summary(...) -> list[dict[str, Any]]` | Tabulate fixed subalgebras over conjugacy classes of subgroups (or over all subgroups) |
| `to_kac_automorphism(elem, *, conjugacy="aut", quiver=None)` | `to_kac_automorphism(...) -> KacAutomorphism` | Express a diagram element on a simple algebra as a [`KacAutomorphism`](#mqtools.KacAutomorphism) |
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

We construct the Chevalley lift [`AffineDiagramHomomorphism`](#mqtools.AffineDiagramHomomorphism) $\widehat{\rho} : \mathrm{Aut}(\widetilde{D}(\mathfrak{g})) \to \mathrm{Aut}(\mathfrak{g})$ of a simple or semisimple Lie algebra `algebra` with `canonical_automorphism_lift`.

##### Parameters

- **`algebra`** (`str | RootSpace`): Simple or semisimple Lie algebra label or [`RootSpace`](#mqtools.RootSpace).
- **`allow_factor_permutations`** (`bool`, default `True`): Include symmetries exchanging isomorphic simple factors on semisimple algebras when `True`.
- **`slansky`** (`bool | None`, default `None`): Use Slansky numbering on finite nodes when `True`.

##### Returns

- **`AffineDiagramHomomorphism`**: Chevalley lift for `algebra`.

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

For the compact, simply connected group $\widetilde{G}$ of a semisimple Lie algebra $\mathfrak{g}$ of rank $r$, `LieGroupCenter` computes the finite abelian center from the integer Smith normal form $U A V = \mathrm{diag}(d_1, \dots, d_r)$ of the Cartan matrix $A$,

$$
Z(\widetilde{G}) \cong P^\vee / Q^\vee \cong \mathbb{Z}^r / A\mathbb{Z}^r \cong \mathbb{Z}_{d_1} \times \cdots \times \mathbb{Z}_{d_k} \, .
$$

Here, $P^\vee$ and $Q^\vee$ denote the coweight and coroot lattices of $\mathfrak{g}$.

##### Parameters

- **`algebra`** (`str | RootSpace`): Simple or semisimple Lie algebra string (`"A3"`, `"D4"`, `"E6"`, `"A2 + A1"`) or [`RootSpace`](#mqtools.RootSpace).
- **`slansky`** (`bool | None`, default `None`): Numbering convention on fundamental coweights.

#### 6.1.1 Key Attributes & Methods

| Attribute / Method | Type / Signature | Description |
| :--- | :--- | :--- |
| `algebra` / `components` / `rank` / `slansky` | `str` / `tuple[str, ...]` / `int` / `bool` | Cartan--Killing label, simple factor tuple, rank $r$, and coweight numbering |
| `root_space` | `RootSpace` | [`RootSpace`](#mqtools.RootSpace) in `self.slansky` numbering |
| `group_name` / `order` / `invariant_factors` | `str` / `int` / `tuple[int, ...]` | Isomorphism label (`"Z4"`, `"Z2 x Z2"`), group order $\lvert Z(\widetilde{G}) \rvert = \det(A)$, and Smith factors $> 1$ |
| `elements` / `identity` / `minuscule_nodes` | `tuple[tuple[int, ...], ...]` / `tuple[int, ...]` / `tuple[int, ...]` | Elements of $Z(\widetilde{G})$, identity element, and `1`-based indices of minuscule coweights |
| `add(z1, z2)` / `scale(scalar, z)` / `element_order(z)` | `tuple[int, ...]` / `tuple[int, ...]` / `int` | Group addition, scalar multiplication $k \cdot z$, and element order in $Z(\widetilde{G})$ |
| `project_coweight(coweight)` / `coweight_representative(element)` | `tuple[int, ...]` | Project a coweight vector onto $P^\vee / Q^\vee$ or lift a central element to a minimal coweight |
| `character_phase(weight, element, *, slansky=None)` | `character_phase(...) -> fractions.Fraction` | Central character phase $\langle \Lambda, z \rangle \bmod 1 \in [0, 1)$ |
| `generate_subgroup(generators)` / `subgroups()` | `tuple[tuple[int, ...], ...]` / `tuple[tuple[tuple[int, ...], ...], ...]` | Subgroup generated by `generators` and lattice of subgroups $Z_{\mathrm{quot}} \subseteq Z(\widetilde{G})$ |
| `in_bourbaki()` / `in_slansky()` | `() -> LieGroupCenter` | Copy converted to Bourbaki (`slansky=False`) or Slansky (`slansky=True`) numbering |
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

`center_of` determines the center [`LieGroupCenter`](#mqtools.LieGroupCenter) $Z(\widetilde{G}) \cong P^\vee / Q^\vee \cong \mathbb{Z}^r / A\mathbb{Z}^r$ of the compact, simply connected semisimple group $\widetilde{G}$ with Lie algebra `algebra`.

##### Parameters

- **`algebra`** (`str | RootSpace`): Simple or semisimple Lie algebra label or [`RootSpace`](#mqtools.RootSpace).
- **`slansky`** (`bool | None`, default `None`): Numbering convention on fundamental coweights.

##### Returns

- **`LieGroupCenter`**: Center $Z(\widetilde{G})$ in Smith normal form.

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

We represent a compact connected group $G = \widetilde{G} / Z_{\mathrm{quot}}$ for a semisimple Lie algebra $\mathfrak{g}$ as a quotient of its universal cover $\widetilde{G}$ by a central subgroup $Z_{\mathrm{quot}} \cong \pi_1(G) \subseteq Z(\widetilde{G})$ using `GlobalLieGroup`. Its center is $Z(G) \cong Z(\widetilde{G}) / Z_{\mathrm{quot}}$, and an irreducible representation $V(\Lambda)$ of $\mathfrak{g}$ descends to $G$ if and only if

$$
\langle \Lambda, z \rangle \in \mathbb{Z} \qquad \forall\, z \in Z_{\mathrm{quot}} \, ;
$$

otherwise $Z_{\mathrm{quot}}$ acts projectively on $V(\Lambda)$.

##### Parameters

- **`algebra_or_name`** (`str | RootSpace | GlobalLieGroup`): Group name (`"SO(8)"`, `"Ss(8)"`, `"PSU(3)"`, `"USp(6)"`, `"E6/Z3"`, `"(SU(6) x SU(4))/Z2"`), Cartan--Killing string, [`RootSpace`](#mqtools.RootSpace), or `GlobalLieGroup`.
- **`quotient`** (`Iterable[Sequence[int]] | str | None`, default `None`): Generators of $Z_{\mathrm{quot}} \subseteq Z(\widetilde{G})$, or `"simply_connected"` / `"adjoint"`.
- **`name`** (`str | None`, default `None`): Custom display label, or `None` for the standard group name.
- **`slansky`** (`bool | None`, default `None`): Numbering convention on fundamental coweights.

#### 6.3.1 Key Attributes & Methods

| Attribute / Method | Type / Signature | Description |
| :--- | :--- | :--- |
| `standard_name` / `name` | `str` | Group label (`"Spin(8)"`, `"SO(8)"`, `"Ss(8)"`, `"PSO(8)"`) |
| `algebra` / `components` / `rank` / `slansky` | `str` / `tuple[str, ...]` / `int` / `bool` | Cartan--Killing string, simple factor labels, Cartan rank, and coweight numbering |
| `universal_cover_center` / `quotient_subgroup` | `LieGroupCenter` / `tuple[tuple[int, ...], ...]` | Center [`LieGroupCenter`](#mqtools.LieGroupCenter) $Z(\widetilde{G})$ of $\widetilde{G}$ and quotient subgroup $Z_{\mathrm{quot}} \subseteq Z(\widetilde{G})$ |
| `fundamental_group` / `fundamental_group_name` / `fundamental_group_order` | `tuple[int, ...]` / `str` / `int` | Smith invariant factors, label, and order of $\pi_1(G) \cong Z_{\mathrm{quot}}$ |
| `center_invariant_factors` / `center_name` / `center_order` | `tuple[int, ...]` / `str` / `int` | Smith invariant factors, label, and order of $Z(G) \cong Z(\widetilde{G}) / Z_{\mathrm{quot}}$ |
| `is_simply_connected` / `is_adjoint` | `bool` | Whether $\pi_1(G) = 1$ (`is_simply_connected`) or $Z(G) = 1$ (`is_adjoint`) |
| `is_isomorphic_to(other)` | `is_isomorphic_to(other) -> bool` | Test Lie-group isomorphism modulo $\mathrm{Out}(\mathfrak{g})$ and low-rank coincidences |
| `admits_representation(rep, *, slansky=None)` / `allows_representation(rep, *, slansky=None)` | `admits_representation(...) -> bool` | Test whether `rep` (`Representation`, `HighestWeight`, `RepSum`, or label) is trivial on $Z_{\mathrm{quot}}$ |
| `torsion_homomorphisms(order, *, faithful_only=True, adjoint_faithful=False, slansky=None)` | `torsion_homomorphisms(...) -> list[KacAutomorphism]` | Classify $G$-conjugacy classes of inner homomorphisms $\mathbb{Z}_{\text{order}} \to G$ |
| `lifting_obstruction(morphism, *, order=None, slansky=None, quiver=None, warn=True)` | `lifting_obstruction(...) -> LiftingObstruction` | Compute the Stiefel--Whitney [`LiftingObstruction`](#mqtools.LiftingObstruction) into `self` |
| `in_bourbaki()` / `in_slansky()` | `() -> GlobalLieGroup` | Copy converted to Bourbaki (`slansky=False`) or Slansky (`slansky=True`) numbering |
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

`lie_group` builds a connected compact [`GlobalLieGroup`](#mqtools.GlobalLieGroup) $G = \widetilde{G} / Z_{\mathrm{quot}}$ from a group label (including diagonal central quotients on semisimple products) or an `(algebra, quotient)` pair.

##### Parameters

- **`algebra_or_name`** (`str | RootSpace | GlobalLieGroup`): Group label, Lie algebra label, [`RootSpace`](#mqtools.RootSpace), or `GlobalLieGroup`.
- **`quotient`** (`Iterable[Sequence[int]] | str | None`, default `None`): Generators of $Z_{\mathrm{quot}}$ or `"simply_connected"` / `"adjoint"`.
- **`name`** (`str | None`, default `None`): Display label for the group, or `None`.
- **`slansky`** (`bool | None`, default `None`): Numbering convention on fundamental coweights.

##### Returns

- **`GlobalLieGroup`**: Connected compact Lie group $G$.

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

`global_forms` lists all connected compact quotients $G = \widetilde{G} / Z_{\mathrm{quot}}$ with Lie algebra `algebra`, ordered from the simply connected cover ($Z_{\mathrm{quot}} = 1$) to the adjoint group ($Z_{\mathrm{quot}} = Z(\widetilde{G})$).

##### Parameters

- **`algebra`** (`str | RootSpace`): Simple or semisimple Lie algebra label or [`RootSpace`](#mqtools.RootSpace).
- **`up_to_isomorphism`** (`bool`, default `False`): Keep one representative per Lie-group isomorphism class under $\mathrm{Out}(\mathfrak{g})$ when `True` (collapsing $\mathrm{SO}(8)$, $\mathrm{Ss}(8)$, and $\mathrm{Sc}(8)$ under $D_4$ triality).
- **`slansky`** (`bool | None`, default `None`): Numbering convention on fundamental coweights.

##### Returns

- **`list[GlobalLieGroup]`**: Connected compact [`GlobalLieGroup`](#mqtools.GlobalLieGroup) quotients for `algebra`.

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

`simply_connected_group` returns the compact, simply connected universal cover $\widetilde{G}$ ($\pi_1(\widetilde{G}) = 1$) with Lie algebra `algebra`.

##### Parameters

- **`algebra`** (`str | RootSpace`): Simple or semisimple Lie algebra label or [`RootSpace`](#mqtools.RootSpace).
- **`slansky`** (`bool | None`, default `None`): Numbering convention on fundamental coweights.

##### Returns

- **`GlobalLieGroup`**: Simply connected compact group $\widetilde{G}$.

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

`adjoint_group` returns the centerless adjoint group $G_{\mathrm{ad}} = \widetilde{G} / Z(\widetilde{G})$ ($Z(G_{\mathrm{ad}}) = 1$ and $\pi_1(G_{\mathrm{ad}}) \cong Z(\widetilde{G})$) associated with `algebra`.

##### Parameters

- **`algebra`** (`str | RootSpace`): Simple or semisimple Lie algebra label or [`RootSpace`](#mqtools.RootSpace).
- **`slansky`** (`bool | None`, default `None`): Numbering convention on fundamental coweights.

##### Returns

- **`GlobalLieGroup`**: Adjoint group $G_{\mathrm{ad}}$.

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

`LiftingObstruction` stores the cohomology data computed by [`lifting_obstruction`](#mqtools.lifting_obstruction) for a discrete homomorphism $\varphi : H \to G = \widetilde{G} / Z_{\mathrm{quot}}$. Consider first a cyclic subgroup $\mathbb{Z}_N \le H$ generated by an inner automorphism of rational coweight $\mu_\sigma^\vee$. Raising this generator to the $N$-th power inside $\widetilde{G}$ defines a central element $z_{\mathrm{obs}} = \exp(2\pi i N \mu_\sigma^\vee) \in Z(\widetilde{G})$. If $z_{\mathrm{obs}} \notin Z_{\mathrm{quot}}$, the action fails to close at order $N$ in $G$. Whenever $z_{\mathrm{obs}} \in Z_{\mathrm{quot}}$, on the other hand, lifting the principal bundle $\mathbb{Z}_N \to G$ to the universal cover $\widetilde{G}$ is controlled by the second Stiefel--Whitney class

$$
[\varphi^* \widetilde{w}_2] = [z_{\mathrm{obs}}] \in H^2(B\mathbb{Z}_N, \pi_1(G)) \cong Z_{\mathrm{quot}} / N\, Z_{\mathrm{quot}} \, .
$$

A vanishing class guarantees that the principal bundle lifts to $\widetilde{G}$. On non-cyclic diagram subgroups, we restrict to the inner diagram subgroup $H_{\mathrm{inn}} = H \cap \Omega(\mathfrak{g})$ (with $\Omega(\mathfrak{g}) \cong Z(\widetilde{G})$) and check cyclic pullbacks element by element.

##### Parameters

- **`global_group`** (`GlobalLieGroup`): Compact Lie group $G = \widetilde{G} / Z_{\mathrm{quot}}$.
- **`order`** (`int`): Cyclic period $N$ (or $\lvert H_{\mathrm{inn}} \rvert$ on diagram subgroups).
- **`raw_center_element`** (`tuple[int, ...] | None`): Central element $z_{\mathrm{obs}} \in Z(\widetilde{G})$ on cyclic morphisms.
- **`lands_in_group`** (`bool`): `True` if $z_{\mathrm{obs}} \in Z_{\mathrm{quot}}$ so that $\varphi$ closes at order $N$ inside $G$.
- **`cohomology_group_factors`** (`tuple[int, ...]`) and **`cohomology_group_name`** (`str`): Smith invariant factors and group label of $H^2(B\mathbb{Z}_N, Z_{\mathrm{quot}})$.
- **`obstruction_class`** (`tuple[int, ...] | None`): Cohomology class $[\varphi^* \widetilde{w}_2] \in \prod_q \mathbb{Z}_{f_q}$ on cyclic morphisms with `lands_in_group=True`, or `None` when `lands_in_group=False` or $H_{\mathrm{inn}}$ is non-cyclic (in which case cyclic pullbacks are recorded element by element in `cyclic_obstructions`).
- **`lifts_to_simply_connected`** (`bool`) and **`is_anomaly_free`** (`bool | None`): `True` when `lands_in_group=True` and every cyclic pullback vanishes, `False` when non-zero, or `None` for `is_anomaly_free` when `lands_in_group=False`.
- **`inner_subgroup_order`** (`int`, default `1`), **`outer_quotient_order`** (`int`, default `1`), **`cyclic_obstructions`** (`tuple[LiftingObstruction, ...]`, default `()`): Subgroup orders and cyclic restrictions on affine diagram symmetries.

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

Given an inner Kac automorphism or an affine diagram subgroup $H$, `lifting_obstruction` computes the Stiefel--Whitney class $[\varphi^* \widetilde{w}_2] \in H^2(BH, \pi_1(G))$ obstructing the lift of $\varphi : H \to G = \widetilde{G} / Z_{\mathrm{quot}}$ to the universal cover $\widetilde{G}$ (see `arXiv:2305.08185` and `arXiv:2609.20917`). Note that this check tests $[\varphi^* \widetilde{w}_2] = 0$ rather than spin-bordism anomalies.

##### Parameters

- **`morphism`** (`KacAutomorphism | SymmetryGroup | Sequence[Any]`): Inner [`KacAutomorphism`](#mqtools.KacAutomorphism) (or sequence per factor), untwisted Kac tuple, or affine diagram [`SymmetryGroup`](core.md#mqtools.SymmetryGroup).
- **`global_group`** (`GlobalLieGroup | str | RootSpace | None`, default `None`): Compact Lie group $G$ (mapping a `RootSpace` to its simply connected cover $\widetilde{G}$ and defaulting to `adjoint_group(algebra)` when `None`).
- **`order`** (`int | None`, default `None`): Cyclic period $N$ when scaling Kac tuples or cyclic diagram subgroups, or `None`.
- **`slansky`** (`bool | None`, default `None`): Use Slansky numbering on finite nodes for Kac tuples when `True`.
- **`quiver`** (`Quiver | None`, default `None`): Unframed affine Dynkin [`Quiver`](quiver.md#mqtools.Quiver) aligning quiver vertices with extended Cartan nodes, or `None`.
- **`warn`** (`bool`, default `True`): Issue `MqtoolsWarning` when outer diagram symmetries are quotiented out or $H_{\mathrm{inn}}$ is non-cyclic.

##### Returns

- **`LiftingObstruction`**: Stiefel--Whitney lifting obstruction data.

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

`stiefel_whitney_obstruction` is an alias for [`lifting_obstruction`](#mqtools.lifting_obstruction).

##### Parameters

- **`morphism`** (`KacAutomorphism | SymmetryGroup | Sequence[Any]`): Inner [`KacAutomorphism`](#mqtools.KacAutomorphism), Kac tuple, or affine diagram [`SymmetryGroup`](core.md#mqtools.SymmetryGroup).
- **`global_group`** (`GlobalLieGroup | str | RootSpace | None`, default `None`): Compact Lie group $G$.
- **`order`** (`int | None`, default `None`): Cyclic period $N$, or `None`.
- **`slansky`** (`bool | None`, default `None`): Use Slansky numbering on finite nodes for Kac tuples when `True`.
- **`quiver`** (`Quiver | None`, default `None`): Unframed affine Dynkin [`Quiver`](quiver.md#mqtools.Quiver), or `None`.
- **`warn`** (`bool`, default `True`): Issue `MqtoolsWarning` on outer or non-cyclic diagram subgroups.

##### Returns

- **`LiftingObstruction`**: Stiefel--Whitney lifting obstruction data.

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

For a finite Lie algebra $\mathfrak{g}$ or an affine Kac--Moody algebra $\mathfrak{g}^{(\ell)}$ ($\ell \in \{1, 2, 3\}$), `plot_dynkin` draws the Dynkin diagram with bond multiplicities $m_{ij} = \max(\lvert A_{ij} \rvert, \lvert A_{ji} \rvert)$ and arrows pointing from long to short roots.

##### Parameters

- **`algebra`** (`Any`): Lie algebra string (`"E6"`, `"E6^(2)"`, `"D4^(3)"`), [`RootSpace`](#mqtools.RootSpace), [`Representation`](#mqtools.Representation), [`HighestWeight`](#mqtools.HighestWeight), `NilpotentOrbit`, or [`KacAutomorphism`](#mqtools.KacAutomorphism).
- **`ax`** (`Axes | None`, default `None`): Matplotlib `Axes` on which to draw (creates a new figure when `None`).
- **`affine`** (`bool`, default `False`) and **`twist`** (`int | None`, default `None`): Draw the affine diagram $\mathfrak{g}^{(\ell)}$ with node `0` highlighted in `affine_color`.
- **`slansky`** (`bool | None`, default `None`) and **`show_indices`** (`bool`, default `False`): Select Slansky or Bourbaki numbering and display `1`-based node indices (`0` on $\alpha_0$) inside the vertices.
- **`marks`** (`bool | str`, default `False`), **`show_marks`** (`bool`, default `False`), **`comarks`** (`bool`, default `False`): Display Kac marks $a_i$ (`marks=True`) or dual comarks $a_i^\vee$ (`marks="comarks"` / `comarks=True`) next to the vertices.
- **`weights`** (`Sequence[int] | None`, default `None`), **`removed_nodes`** (`int | Sequence[int] | None`, default `None`), **`highlight_nonzero`** (`bool`, default `False`): Display Dynkin or Kac labels outside the vertices, cross out deleted Borel--de Siebenthal nodes, or color vertices with non-zero labels.
- **`show_legend`**, **`title`**, **`figsize`**, **`filename`** / **`save_to`**, **`dpi`**, **`show`**, **`return_fig`**: Legend, title, figure size, file output, display, and `Figure` return options.
- **`node_size`**, **`font_size`**, **`edge_color`**, **`edge_width`**, **`node_color`**, **`affine_color`**, **`nonzero_color`**, **`node_alpha`**: Vertex and edge styling options.

##### Returns

- **`matplotlib.figure.Figure | None`**: Matplotlib `Figure` when `return_fig=True`, otherwise `None`.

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

Given a sequence or `{title: spec}` mapping of algebras, representations, or Kac automorphisms, `plot_dynkins` arranges their finite or affine Dynkin diagrams in a multi-panel grid. Diagram options (`affine`, `twist`, `marks`, etc.) can be passed either once for the whole grid or as a sequence matching each panel.

##### Parameters

- **`algebras`** (`Iterable[Any] | Mapping[str, Any]`): Sequence of diagram inputs or `{title: input}` dictionary.
- **`titles`** (`Sequence[str | None] | None`, default `None`) and **`cols`** (`int | None`, default `None`): Panel titles and number of columns in the grid.
- **`affine`**, **`twist`**, **`slansky`**, **`show_indices`**, **`marks`**, **`show_marks`**, **`comarks`**, **`weights`**, **`removed_nodes`**, **`highlight_nonzero`**: Scalar or per-panel diagram options forwarded to [`plot_dynkin`](#mqtools.plot_dynkin).
- **`show_legend`**, **`title`**, **`figsize`**, **`filename`** / **`save_to`**, **`dpi`**, **`show`**, **`return_fig`**, **`node_size`**, **`font_size`**, **`edge_color`**, **`edge_width`**, **`node_color`**, **`affine_color`**, **`nonzero_color`**, **`node_alpha`**: Layout, file output, and styling options.

##### Returns

- **`matplotlib.figure.Figure | None`**: Multi-panel `Figure` when `return_fig=True`, otherwise `None`.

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

On an algebra of rank $r \le 2$, `plot_roots` draws the root system $\Phi = \Phi^+ \cup \Phi^-$ in Euclidean coordinates on $\mathbb{R}^2$ (together with fundamental weights and the dominant Weyl chamber when requested). For $r \ge 3$, it projects $\Phi$ onto the Coxeter plane with $h$-fold rotational symmetry.

##### Parameters

- **`algebra`** (`str | RootSpace`): Non-abelian Lie algebra string (`"A2"`, `"G2"`, `"F4"`, `"E8"`) or [`RootSpace`](#mqtools.RootSpace).
- **`ax`** (`Axes | None`, default `None`): Matplotlib `Axes` on which to draw, or `None`.
- **`slansky`** (`bool | None`, default `None`): Simple-root numbering.
- **`show_simple`** (`bool`, default `True`), **`show_highest`** (`bool`, default `True`), **`show_fundamental_weights`** (`bool`, default `False`), **`show_chamber`** (`bool | None`, default `None`), **`show_shells`** (`bool`, default `True`): Display simple roots $\alpha_i$, highest root $\theta$, fundamental weights $\omega_i$, shaded dominant Weyl chamber, and concentric Coxeter shells.
- **`title`**, **`figsize`**, **`filename`** / **`save_to`**, **`dpi`**, **`show`**, **`return_fig`**, **`node_size`**, **`font_size`**: File output, display, and marker styling options.

##### Returns

- **`matplotlib.figure.Figure | None`**: Matplotlib `Figure` when `return_fig=True`, otherwise `None`.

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

`plot_weights` draws the weight diagram $\Omega(\Lambda)$ of a [`Representation`](#mqtools.Representation), [`HighestWeight`](#mqtools.HighestWeight), or [`RepSum`](#mqtools.RepSum) in $\mathbb{R}^2$ (for $r \le 2$) or on the Coxeter plane (for $r \ge 3$), marking weights of multiplicity $m_\Lambda(\mu) > 1$ with concentric rings.

##### Parameters

- **`rep_or_algebra`** (`Any`): [`Representation`](#mqtools.Representation), [`HighestWeight`](#mqtools.HighestWeight), [`RepSum`](#mqtools.RepSum), or Lie algebra string / [`RootSpace`](#mqtools.RootSpace) paired with `highest_weight`.
- **`highest_weight`** (`Any`, default `None`): Tuple of Dynkin labels or representation label when `rep_or_algebra` is an algebra.
- **`ax`** (`Axes | None`, default `None`) and **`algebra`** (`Any`, default `None`): Matplotlib `Axes` and Lie algebra label when `rep_or_algebra` is a plain tuple.
- **`slansky`** (`bool | None`, default `None`), **`show_shells`** (`bool`, default `True`), **`show_labels`** (`bool | str`, default `"auto"`), **`show_chamber`** (`bool`, default `False`): Control root numbering, Weyl-orbit shells, weight labels, and shading of the dominant chamber.
- **`title`**, **`figsize`**, **`filename`** / **`save_to`**, **`dpi`**, **`show`**, **`return_fig`**, **`node_size`**, **`font_size`**, **`node_color`**, **`highest_color`**: File output, display, and color options.

##### Returns

- **`matplotlib.figure.Figure | None`**: Matplotlib `Figure` when `return_fig=True`, otherwise `None`.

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

Along a single embedding or a chain $\mathfrak{g} \to \mathfrak{h}_1 \to \cdots \to \mathfrak{h}_k$, `plot_branching` draws a layered tree connecting each irreducible summand at step $\ell$ to its $\mathfrak{h}_{\ell+1}$-multiplets at step $\ell + 1$.

##### Parameters

- **`algebra_or_rep`** (`Any`): [`Representation`](#mqtools.Representation), [`HighestWeight`](#mqtools.HighestWeight), [`RepSum`](#mqtools.RepSum), [`RootSpace`](#mqtools.RootSpace), or Lie algebra string.
- **`target_or_chain`** (`Any`): Subalgebra $\mathfrak{h}$ or sequence `["D5 + U1", "A4 + U1 + U1"]` of subalgebras (or representation label in `(algebra, rep_spec, chain)` calls).
- **`irrep`** (`Any`, default `None`) and **`ax`** (`Axes | None`, default `None`): Representation label (or subalgebra chain in three-argument calls) and Matplotlib `Axes`, if any.
- **`embedding_type`** (`str | Sequence[str | None] | None`, default `None`) and **`embedding_index`** (`int | Sequence[int]`, default `0`): Single or per-step embedding class (`"R"`, `"S"`, or `"D"`) and index.
- **`slansky`** (`bool | None`, default `None`), **`orientation`** (`str`, default `"horizontal"`), **`show_dims`** (`bool`, default `False`), **`show_weights`** (`bool`, default `False`): Simple-root numbering, `"horizontal"` or `"vertical"` layout, and node labels for dimensions or Dynkin weights.
- **`title`**, **`figsize`**, **`filename`** / **`save_to`**, **`dpi`**, **`show`**, **`return_fig`**, **`font_size`**, **`root_color`**, **`branch_color`**, **`edge_color`**: File output, display, and node or arrow styling options.

##### Returns

- **`matplotlib.figure.Figure | None`**: Branching-tree `Figure` when `return_fig=True`, otherwise `None`.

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
