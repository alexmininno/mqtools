# Lie Algebras, Representations, Branching & Global Groups Reference

This reference page documents all public classes and functions in `mqtools.liealgebras` (all hoisted to the top-level `mqtools` namespace) covering root systems, Weyl orbits, irreducible representations, Freudenthal weight systems, Brauer--Klimyk tensor products, branching rules, character decompositions, twisted affine Kac--Moody algebras, Kac automorphisms, Carter's Chevalley lift, universal-cover centers, global compact Lie groups, and Stiefel--Whitney discrete anomaly obstructions.

For conceptual workflows and multi-panel figures, see:
- [Guide 8: Lie Algebras, Root Systems & Representations](../guides/08_lie_algebras_and_reps.md)
- [Guide 9: Subalgebras, Branching Rules & Weyl Characters](../guides/09_branching_rules.md)
- [Guide 10: Global Symmetry Identification & HWGs](../guides/10_global_symmetries_and_hwg.md)
- [Guide 14: Twisted Affine Algebras & Kac Automorphisms](../guides/14_twisted_affine_algebras.md)
- [Guide 15: Global Lie Groups, Centers & Discrete Anomalies](../guides/15_global_lie_groups.md)

---

## 1. Root Systems, Cartan Data & Weyl Orbits

### `RootSpace` {: #mqtools.RootSpace }

<a id="mqtools.RootSpace.affine_cartan_matrix"></a>

```python
class mqtools.RootSpace(
    algebra: RootSpace | str,
    slansky: bool = False,
)
```

Exact root system, Cartan matrix, quadratic form, and Weyl group engine for simple and semisimple complex Lie algebras $\mathfrak{g} = \bigoplus_k \mathfrak{g}_k \oplus \mathfrak{u}(1)^m$.

#### Key Attributes & Methods

| Attribute / Method | Type / Signature | Description |
| :--- | :--- | :--- |
| `algebra` | `str` | Canonical Cartan--Killing string (`"A3"`, `"E6"`, `"A2 + A1 + U1"`, etc.) |
| `rank` | `int` | Total Cartan rank $r = \mathrm{rk}(\mathfrak{g})$ |
| `dimension` | `int` | Total Lie algebra dimension $\dim(\mathfrak{g})$ |
| `coxeter_number` | `int` | Coxeter number $h(\mathfrak{g})$ |
| `dual_coxeter_number` | `int` | Dual Coxeter number $h^\vee(\mathfrak{g})$ |
| `cartan_matrix` | `numpy.ndarray` | $r \times r$ Cartan matrix $A_{ij} = \langle \alpha_i, \alpha_j^\vee \rangle$ |
| `quadratic_form` | `sympy.Matrix` | Inverse metric matrix $G_{ij} = (\omega_i, \omega_j)$ in the fundamental weight basis |
| `positive_roots` | `list[tuple[int, ...]]` | Positive roots $\Phi^+$ in the simple-root basis |
| `positive_roots_omega` | `list[tuple[int, ...]]` | Positive roots $\Phi^+$ in the fundamental-weight ($\omega$) basis |
| `highest_root` | `tuple[int, ...]` | Highest root $\theta$ in the $\omega$-basis (adjoint highest weight) |
| `affine_cartan_matrix(twist=1)` | `affine_cartan_matrix(twist: int = 1) -> numpy.ndarray` | Untwisted ($\ell=1$) or twisted ($\ell \in \{2, 3\}$) affine Cartan matrix of $\mathfrak{g}^{(\ell)}$ |
| `kac_marks(twist=1, dual=False, include_affine=True)` | `kac_marks(...) -> tuple[int, ...]` | Kac labels $(a_0, \dots, a_r)$ or dual Kac comarks $(a_0^\vee, \dots, a_r^\vee)$ |
| `orbit(weight)` | `orbit(weight: Sequence[int]) -> list[tuple[int, ...]]` | Full Weyl group orbit $\mathcal{W} \cdot \lambda$ in the $\omega$-basis |
| `dim_orbit(weight)` | `dim_orbit(weight: Sequence[int]) -> int` | Cardinality $|\mathcal{W} \cdot \lambda|$ of the Weyl orbit |
| `lowest_orbit(weight=None)` | `lowest_orbit(weight: Any = None) -> list[tuple[int, ...]]` | Dominant weight shells in the root/weight lattice |
| `plot_dynkin(...)` | `plot_dynkin(**kwargs) -> Figure \| None` | Render the finite or affine Dynkin diagram of `self` |
| `plot_roots(...)` | `plot_roots(**kwargs) -> Figure \| None` | Render the 2D root projection of `self` |

---

### `parse_algebra` {: #mqtools.parse_algebra }

```python
mqtools.parse_algebra(
    algebra: str | RootSpace,
    slansky: bool = False,
) -> RootSpace
```

Parses any Cartan--Killing or physics Lie algebra specification (`"SU(4)"`, `"SO(10)"`, `"USp(6)"`, `"Sp(6)"`, `"E6"`, `"SU(3) x SU(2) x U(1)"`) and returns a [`RootSpace`](#mqtools.RootSpace) instance.

---

### `canonicalize_algebra` {: #mqtools.canonicalize_algebra }

```python
mqtools.canonicalize_algebra(algebra: str | Any) -> str
```

Converts a physics or Cartan--Killing string into canonical Cartan--Killing form (e.g., `"SU(4)" -> "A3"`, `"SO(7)" -> "B3"`, `"USp(6)" -> "C3"`, `"SO(8)" -> "D4"`).

---

### `rank_of`, `dim_of` & `dimension_of` {: #mqtools.rank_of }

```python
mqtools.rank_of(algebra: str | Any) -> int

mqtools.dim_of(algebra: str | Any) -> int

mqtools.dimension_of(algebra: str | Any) -> int
```

Returns the Cartan rank $\mathrm{rk}(\mathfrak{g})$ (`rank_of`) or total Lie algebra dimension $\dim(\mathfrak{g})$ (`dim_of` / `dimension_of`).

---

### `coxeter_number` & `dual_coxeter_number` {: #mqtools.coxeter_number }

```python
mqtools.coxeter_number(algebra: str | Any) -> int

mqtools.dual_coxeter_number(algebra: str | Any) -> int
```

Returns the Coxeter number $h(\mathfrak{g}) = 1 + \sum_{i=1}^r a_i$ or dual Coxeter number $h^\vee(\mathfrak{g}) = 1 + \sum_{i=1}^r a_i^\vee$ of a simple Lie algebra.

---

### `kac_marks`, `affine_marks` & `valid_affine_twists` {: #mqtools.kac_marks }

<a id="mqtools.affine_marks"></a><a id="mqtools.valid_affine_twists"></a>

```python
mqtools.kac_marks(
    algebra: str | Any,
    *,
    twist: int | None = None,
    dual: bool = False,
    include_affine: bool = True,
    slansky: bool | None = None,
) -> tuple[int, ...]

mqtools.affine_marks(
    algebra: str | Any,
    *,
    twist: int | None = None,
    dual: bool = False,
    include_affine: bool = True,
    slansky: bool | None = None,
) -> tuple[int, ...]

mqtools.valid_affine_twists(algebra: str | Any) -> tuple[int, ...]
```

Returns the tuple of Kac labels $(a_0, a_1, \dots, a_p)$ (or dual comarks $(a_0^\vee, \dots, a_p^\vee)$ when `dual=True`) for the untwisted ($\ell=1$) or twisted ($\ell \in \{2, 3\}$) affine Kac--Moody algebra $\mathfrak{g}^{(\ell)}$, and `valid_affine_twists` returns the tuple of admissible twist orders (`(1, 2)` for $A_{n \ge 2}, D_{n \ge 5}, E_6$; `(1, 2, 3)` for $D_4$; `(1,)` otherwise).

---

### `orbit`, `dim_orbit` & `lowest_orbit` {: #mqtools.orbit }

```python
mqtools.orbit(
    root_space: RootSpace | str,
    weight: tuple | list,
    slansky: bool = False,
) -> list

mqtools.dim_orbit(
    root_space: RootSpace | str,
    weight: tuple | list,
    slansky: bool = False,
) -> int

mqtools.lowest_orbit(
    root_space: RootSpace | str,
    weight: tuple | list | str | int | None = None,
    slansky: bool = False,
) -> list
```

Functional interfaces to [`RootSpace.orbit`](#mqtools.RootSpace), [`RootSpace.dim_orbit`](#mqtools.RootSpace), and [`RootSpace.lowest_orbit`](#mqtools.RootSpace).

---

### `dynkin_bourbaki_to_slansky`, `dynkin_slansky_to_bourbaki` & `get_slansky_permutation` {: #mqtools.dynkin_bourbaki_to_slansky }

```python
mqtools.dynkin_bourbaki_to_slansky(
    algebra: str | Any,
    highest_weight: tuple | list,
) -> tuple

mqtools.dynkin_slansky_to_bourbaki(
    algebra: str | Any,
    highest_weight: tuple | list,
) -> tuple

mqtools.get_slansky_permutation(comps: list | str | Any) -> list
```

Translates Dynkin label tuples between the Bourbaki and Slansky (`Phys. Rept. 79 (1981)`) node orderings for $E_6, E_7, E_8$, and $F_4$.

---

### `find_lie_algebras_by_dimension` {: #mqtools.find_lie_algebras_by_dimension }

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

Enumerates all simple or semisimple Lie algebras $\mathfrak{g}$ matching `target_dim` (and optionally `target_rank`).

---

## 2. Irreducible Representations, Weights & Tensor Products

### `HighestWeight` {: #mqtools.HighestWeight }

```python
class mqtools.HighestWeight(
    coords: tuple | list,
    name: str = "",
    dim: int = 0,
    algebra: str = "",
    slansky: bool = False,
)
```

Lightweight tuple-like container representing a dominant highest weight $\Lambda = (\lambda_1, \dots, \lambda_r)$ together with its dimension, physics name (`"27"`, `"27*"`, `"78"`, etc.), and parent algebra.

---

### `RepresentationList` {: #mqtools.RepresentationList }

```python
class mqtools.RepresentationList(
    weights: list[HighestWeight] | None = None,
    algebra: str = "",
    target_dim: int = 0,
)
```

Sequence container of [`HighestWeight`](#mqtools.HighestWeight) objects returned by [`find_highest_weights_by_dimension`](#mqtools.find_highest_weights_by_dimension).

---

### `Representation` {: #mqtools.Representation }

<a id="mqtools.Representation.branch_to"></a><a id="mqtools.Representation.character"></a>

```python
class mqtools.Representation(
    root_space: RootSpace | str,
    highest_weight: list | tuple | str | int | HighestWeight | Any,
    slansky: bool = False,
)
```

Full irreducible representation $V(\Lambda)$ of a simple or semisimple Lie algebra, computing the complete weight system $\Omega(\Lambda)$ and inner weight multiplicities $m_\Lambda(\mu)$ via **Freudenthal's recursion formula**.

#### Key Attributes & Methods

- **`highest_weight`** (`tuple[int, ...]`) / **`hw`**: Dominant Dynkin labels $(\lambda_1, \dots, \lambda_r)$.
- **`dimension`** / **`dim`** (`int`): Weyl dimension $\dim V(\Lambda)$.
- **`name`** (`str`): Physics dimension label (`"27"`, `"27*"`, `"78"`, `"8_v"`, `"8_s"`, `"8_c"`).
- **`index`** (`int`): Long-root-normalized Dynkin index $l(\Lambda) = 2T(\Lambda)$.
- **`casimir`** (`sympy.Rational`): Quadratic Casimir eigenvalue $C_2(\Lambda)$ in short-root normalization.
- **`reality`** (`str`): `"real"`, `"pseudoreal"`, or `"complex"`.
- **`frobenius_schur`** (`int`): Frobenius--Schur indicator in `{-1, 0, +1}`.
- **`dominant_weights`** (`dict[tuple[int, ...], int]`): Dominant weights $\mu \in P^+$ and their Freudenthal multiplicities $m_\Lambda(\mu)$.
- **`weights`** (`dict[tuple[int, ...], int]`): Full weight system $\Omega(\Lambda)$ with multiplicities across all Weyl chambers.
- **`conjugate()`** $\to$ `Representation`: Conjugate irreducible representation $V(\Lambda)^*$.
- **`character(fugacities=None)`** $\to$ `sympy.Expr`: Weyl character $\chi_\Lambda(\mathbf{z})$ as a Laurent polynomial.
- **`branch(target_algebra, embedding_type=None, embedding_index=0)`** $\to$ [`RepSum`](#mqtools.RepSum): Decompose $V(\Lambda)$ into irreducible representations of `target_algebra`.
- **`r1 * r2`** $\to$ [`RepSum`](#mqtools.RepSum): Tensor product $V(\Lambda_1) \otimes V(\Lambda_2)$ via the Brauer--Klimyk formula.
- **`r1 + r2`** $\to$ [`RepSum`](#mqtools.RepSum): Direct sum $V(\Lambda_1) \oplus V(\Lambda_2)$.

---

### `RepSum` {: #mqtools.RepSum }

<a id="mqtools.RepSum.branch_to"></a>

```python
class mqtools.RepSum(
    root_space: Any = None,
    *args: Any,
    **kwargs: Any,
)
```

Formal direct sum $\bigoplus_a c_a V(\Lambda_a)$ of irreducible representations over a common [`RootSpace`](#mqtools.RootSpace). Returned by tensor products (`r1 * r2`), [`decompose_product`](#mqtools.decompose_product), [`decompose_irrep`](#mqtools.decompose_irrep), and [`decompose_series_characters`](hilbert_series.md#mqtools.decompose_series_characters).

- **Properties & Methods**: `.dimension` / `.dim`, `.terms` (`dict[tuple, int]`), `.format(style="dynkin" | "names" | "dims")`, `.to_latex(style="dynkin")`, `.to_mathematica()`, `.character(fugacities=None)`, `.branch(target_algebra, ...)`.

---

### `irrep` & `resolve_representation` {: #mqtools.irrep }

```python
mqtools.irrep(
    algebra: str | RootSpace,
    spec: Any,
    slansky: bool = False,
) -> Representation

mqtools.resolve_representation(
    algebra: str | RootSpace,
    spec: Any,
    slansky: bool = False,
) -> HighestWeight
```

Constructs a [`Representation`](#mqtools.Representation) (`irrep`) or resolves a specification (`resolve_representation`) from Dynkin labels `(1, 0, ...)`, dimension integers `27`, or physics strings (`"27*"`, `"adj"`, `"fund"`, `"spinor"`, `"8_s"`).

---

### `weyl_dimension`, `index_of` & `casimir_invariant` {: #mqtools.weyl_dimension }

<a id="mqtools.index_of"></a><a id="mqtools.casimir_invariant"></a>

```python
mqtools.weyl_dimension(
    root_space: RootSpace | str | Representation | HighestWeight,
    highest_weight: tuple | list | str | int | None = None,
    slansky: bool = False,
) -> int

mqtools.index_of(
    root_space: RootSpace | str | Representation | HighestWeight,
    highest_weight: tuple | list | str | int | None = None,
    slansky: bool = False,
    *,
    per_factor: bool = False,
) -> int | tuple[int, ...]

mqtools.casimir_invariant(
    root_space: RootSpace | str | Representation | HighestWeight,
    highest_weight: tuple | list | str | int | None = None,
    slansky: bool = False,
) -> sympy.Rational
```

Computes the exact Weyl dimension $\dim V(\Lambda)$, the long-root-normalized integer Dynkin index $l(\Lambda) = 2T(\Lambda)$ satisfying $l(\text{adj}) = 2h^\vee(\mathfrak{g})$ (returning the per-ideal tuple on composite algebras when `per_factor=True`), or the short-root-normalized quadratic Casimir invariant $C_2(\Lambda) = \frac{1}{2}(\Lambda, \Lambda + 2\rho)$.

---

### `adjoint_highest_weight`, `find_highest_weights_by_dimension` & `find_name_by_highest_weights` {: #mqtools.adjoint_highest_weight }

<a id="mqtools.find_highest_weights_by_dimension"></a><a id="mqtools.find_name_by_highest_weights"></a>

```python
mqtools.adjoint_highest_weight(
    algebra: str | RootSpace,
    slansky: bool = False,
) -> tuple

mqtools.find_highest_weights_by_dimension(
    algebra: str | RootSpace,
    target_dim: int,
    slansky: bool = False,
) -> RepresentationList

mqtools.find_name_by_highest_weights(
    algebra: str | RootSpace,
    highest_weight: tuple,
    slansky: bool = False,
) -> str
```

Lookup utilities for the adjoint highest weight, all dominant highest weights of a given dimension `target_dim`, and the standard physics dimension string (`"27*"`, `"8_s"`, etc.) of a highest weight.

---

### `get_conjugate_irrep`, `get_conjugate_weight`, `is_real_irrep`, `is_complex_irrep` & `frobenius_schur_indicator` {: #mqtools.get_conjugate_irrep }

<a id="mqtools.get_conjugate_weight"></a><a id="mqtools.is_real_irrep"></a><a id="mqtools.is_complex_irrep"></a><a id="mqtools.frobenius_schur_indicator"></a>

```python
mqtools.get_conjugate_irrep(
    algebra: str | object,
    irrep: tuple | object | None = None,
    slansky: bool = False,
) -> tuple | object

mqtools.get_conjugate_weight(
    algebra: str | RootSpace,
    highest_weight: Any,
    slansky: bool = False,
) -> tuple

mqtools.is_real_irrep(
    algebra: str | RootSpace | Representation | HighestWeight,
    highest_weight: Any = None,
    slansky: bool = False,
) -> bool

mqtools.is_complex_irrep(
    algebra: str | RootSpace | Representation | HighestWeight,
    highest_weight: Any = None,
    slansky: bool = False,
) -> bool

mqtools.frobenius_schur_indicator(
    algebra: str | RootSpace | Representation | HighestWeight,
    highest_weight: Any = None,
    slansky: bool = False,
) -> int
```

Evaluates charge conjugation $\Lambda \mapsto \Lambda^* = -w_0(\Lambda)$, tests whether $V(\Lambda)$ is self-conjugate (`is_real_irrep`, covering orthogonal and symplectic representations) or complex (`is_complex_irrep`, where $\Lambda^* \neq \Lambda$), and computes the Frobenius--Schur indicator $\mathrm{FS}(\Lambda) \in \{-1, 0, +1\}$ via $(-1)^{\langle \Lambda, 2\rho^\vee \rangle}$ when $\Lambda^* = \Lambda$.

---

### `decompose_product` {: #mqtools.decompose_product }

```python
mqtools.decompose_product(
    algebra_or_irrep1: Any,
    irrep2_or_spec1: Any,
    spec2_or_slansky: Any = None,
    slansky: bool = False,
) -> RepSum
```

Decomposes the tensor product $V(\Lambda_1) \otimes V(\Lambda_2) = \bigoplus_\mu N_{\Lambda_1 \Lambda_2}^\mu V(\mu)$ via the **Brauer--Klimyk formula**. Can be called either as `decompose_product(r1, r2)` on two [`Representation`](#mqtools.Representation) objects or as `decompose_product("E6", (1, 0, 0, 0, 0, 0), (0, 0, 0, 0, 0, 1))`.

---

## 3. Subalgebras & Branching Rules

### `BranchingEngine` {: #mqtools.BranchingEngine }

```python
class mqtools.BranchingEngine()
```

Stateful branching and weight-projection engine managing regular Borel--de Siebenthal (BDS) subalgebras, Levi subalgebras, Dynkin special embeddings, and diagonal $\mathfrak{g} \oplus \mathfrak{g} \to \mathfrak{g}_{\text{diag}}$ projections.

---

### `get_subalgebras` {: #mqtools.get_subalgebras }

```python
mqtools.get_subalgebras(
    algebra: str | RootSpace,
    include_details: bool = False,
    include_types: list[str] | tuple[str, ...] | set[str] | str | None = None,
) -> list
```

Returns all cataloged maximal and regular subalgebras $\mathfrak{h} \subset \mathfrak{g}$ (as algebra strings when `include_details=False`, or as metadata dictionaries `{"target": ..., "type": ..., "index": ...}` when `include_details=True`).

---

### `projection_matrix` {: #mqtools.projection_matrix }

```python
mqtools.projection_matrix(
    source_algebra: str | RootSpace,
    target_algebra: str | list | RootSpace,
    embedding_type: str | None = None,
    embedding_index: int = 0,
    slansky: bool = False,
    return_all: bool = False,
) -> numpy.ndarray | list[numpy.ndarray]
```

Returns the $r_{\mathfrak{h}} \times r_{\mathfrak{g}}$ integer weight-projection matrix $P : P(\mathfrak{g}) \to P(\mathfrak{h})$ for the embedding $\mathfrak{h} \hookrightarrow \mathfrak{g}$.

---

### `decompose_irrep` & `decompose_irrep_by_projection` {: #mqtools.decompose_irrep }

```python
mqtools.decompose_irrep(
    source_algebra: str | RootSpace | Representation | RepSum,
    target_algebra: str | RootSpace,
    highest_weight: tuple | list | str | int | RepSum | None = None,
    slansky: bool = False,
    embedding_type: str | None = None,
    embedding_index: int = 0,
    rule_index: int | None = None,
) -> RepSum

mqtools.decompose_irrep_by_projection(
    irrep: Representation,
    target_root_space: RootSpace,
    projection_matrix: numpy.ndarray,
    slansky: bool = False,
) -> RepSum
```

Decomposes an irreducible representation (or [`RepSum`](#mqtools.RepSum)) of `source_algebra` into a direct sum of irreducible representations ([`RepSum`](#mqtools.RepSum)) of `target_algebra`, either by automatic embedding lookup (`decompose_irrep`) or via an explicit weight projection matrix $P$ (`decompose_irrep_by_projection`).

---

## 4. Weyl Characters & Global Symmetry Identification

### `AlgebraMatch` {: #mqtools.AlgebraMatch }

```python
class mqtools.AlgebraMatch(
    data: dict,
    source_fugacities: list | None = None,
    target_fugacities: list | None = None,
    series: object = None,
)
```

Dictionary-like result object returned by [`identify_algebra`](#mqtools.identify_algebra) and [`SeriesResult.identify_algebra`](hilbert_series.md#mqtools.SeriesResult). Supports both attribute access (`match.algebra`, `match.fugacity_map`) and key access (`match["algebra"]`), and binds downstream character workflows to the parent series:

- **`match.algebra`** (`str`): Identified global symmetry Lie algebra (e.g., `"A2"`, `"A2 + A2 + U1"`).
- **`match.fugacity_map`** (`dict[sp.Symbol, sp.Expr]`): Monomial mapping from quiver fugacities $z_i$ to fundamental weight fugacities $x_j$.
- **`match.rewrite(series=None)`** $\to$ [`SeriesResult`](hilbert_series.md#mqtools.SeriesResult): Substitute `match.fugacity_map` into the parent refined Hilbert series.
- **`match.decompose(series=None, **kwargs)`** $\to$ [`SeriesResult`](hilbert_series.md#mqtools.SeriesResult): Rewrite and decompose each $t^k$ coefficient into irreducible representations of `match.algebra`.
- **`match.to_hwg(hw_fugacities="m", series=None, **kwargs)`** $\to$ [`SeriesResult`](hilbert_series.md#mqtools.SeriesResult): Compute the Highest Weight Generating Function in `match.algebra`.

---

### `identify_algebra` & `find_fugacity_mapping` {: #mqtools.identify_algebra }

<a id="mqtools.find_fugacity_mapping"></a>

```python
mqtools.identify_algebra(
    expr: Any,
    source_fugacities: Any = None,
    target_fugacities: Any = None,
    depth: int = 2,
    nodes: Any = None,
    allow_inverses: bool = False,
    return_all: bool = False,
    verbose: bool = False,
    power: int | float | None = None,
    use_pl: bool = False,
    orthosymplectic: bool = False,
    _full_series: tuple | None = None,
    warn: bool = True,
) -> AlgebraMatch | list[AlgebraMatch]

mqtools.find_fugacity_mapping(
    source_expr: Any,
    source_fugacities: Any,
    target_expr: Any,
    target_fugacities: Any,
) -> dict | None
```

Identifies the global symmetry Lie algebra $\mathfrak{g}$ and constructs the monomial fugacity map $z_i \mapsto \prod_j x_j^{M_{ij}}$ matching the $\mathcal{O}(t)$ (or $\mathcal{O}(t^{\text{power}})$) character to the adjoint character $\chi_{\text{adj}}^{\mathfrak{g}}(\mathbf{x})$.

---

### `irrep_character`, `adjoint_character` & `make_character` {: #mqtools.irrep_character }

<a id="mqtools.adjoint_character"></a><a id="mqtools.make_character"></a>

```python
mqtools.irrep_character(
    algebra: Any,
    highest_weight: Any,
    fugacities: Any = None,
    slansky: bool = False,
) -> sp.Expr

mqtools.adjoint_character(
    algebra: Any,
    fugacities: Any = None,
    slansky: bool = False,
) -> sp.Expr

mqtools.make_character(
    configs: Any,
    fugacities: Any = None,
    third_arg: Any = None,
    slansky: bool = False,
) -> sp.Expr
```

Constructs the symbolic Weyl character $\chi_\Lambda^{\mathfrak{g}}(\mathbf{x})$ as a SymPy Laurent polynomial in fundamental weight fugacities $x_1, \dots, x_r$.

---

### `character_decomposition`, `highest_weights_from`, `monomial_coefficient` & `star_product` {: #mqtools.character_decomposition }

<a id="mqtools.highest_weights_from"></a><a id="mqtools.monomial_coefficient"></a><a id="mqtools.star_product"></a>

```python
mqtools.character_decomposition(
    expr: Any,
    fugacities: Any = None,
    algebra: Any = "A",
    max_iter: int | None = None,
    slansky: bool = False,
) -> RepSum

mqtools.highest_weights_from(
    expr: Any,
    fugacities: Any = None,
    algebra: Any = "A",
    slansky: bool = False,
) -> dict[tuple[int, ...], int]

mqtools.monomial_coefficient(
    expr: Any,
    fugacities: Any,
    exponents: Any = None,
) -> Any

mqtools.star_product(
    matrix: Any,
    fugacities: Any = None,
) -> list
```

Decomposes a single Laurent polynomial character `expr` into a [`RepSum`](#mqtools.RepSum) (`character_decomposition`) or dictionary `{highest_weight: multiplicity}` (`highest_weights_from`) by iterative dominant highest-weight stripping.

---

## 5. Diagram Automorphisms, Kac Classification & Chevalley Lifts

### `KacAutomorphism` {: #mqtools.KacAutomorphism }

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

Represents a conjugacy class of finite-order automorphisms $\sigma \in \mathrm{Aut}(\mathfrak{g})$ of order $m = \ell \sum_{i=0}^p a_i s_i$ on the twisted affine diagram $\mathfrak{g}^{(\ell)}$.

- **Attributes & Methods**: `.algebra`, `.order`, `.effective_order`, `.twist` ($\ell \in \{1, 2, 3\}$), `.kac_labels` ($\mathbf{s} = (s_0, \dots, s_p)$), `.is_inner` ($\ell == 1$), `.fixed_subalgebra` (`str`, e.g. `"D5 + U1"`), `.grading_dimensions` (`tuple[int, ...]`, dimensions $(\dim \mathfrak{g}_0, \dots, \dim \mathfrak{g}_{m-1})$), `.lifting_obstruction(global_group)` $\to$ [`LiftingObstruction`](#mqtools.LiftingObstruction), `. plot_dynkin(**kwargs)`.

---

### `kac_automorphism` & `kac_automorphisms` {: #mqtools.kac_automorphism }

<a id="mqtools.kac_automorphisms"></a>

```python
mqtools.kac_automorphism(
    algebra: str | RootSpace,
    kac_labels: Sequence[int],
    *,
    twist: int | None = None,
    slansky: bool | None = None,
) -> KacAutomorphism

mqtools.kac_automorphisms(
    algebra: str | RootSpace,
    order: int,
    *,
    twist: int | None = None,
    faithful_only: bool = True,
    include_outer: bool = True,
    conjugacy: str | GlobalLieGroup = "aut",
    slansky: bool | None = None,
) -> list[KacAutomorphism]
```

Constructs a single [`KacAutomorphism`](#mqtools.KacAutomorphism) from its Kac label tuple `kac_labels` (`kac_automorphism`), or enumerates all conjugacy classes of order `order` up to $\mathrm{Aut}(\mathfrak{g})$ (`conjugacy="aut"`), $\mathrm{Inn}(\mathfrak{g})$ (`conjugacy="inn"`), or $\mathrm{Ad}_G$ for a specific [`GlobalLieGroup`](#mqtools.GlobalLieGroup) (`kac_automorphisms`).

---

### `outer_automorphism_group` & `affine_diagram_automorphisms` {: #mqtools.outer_automorphism_group }

<a id="mqtools.affine_diagram_automorphisms"></a>

```python
mqtools.outer_automorphism_group(
    algebra: str | RootSpace,
    *,
    allow_factor_permutations: bool = True,
    slansky: bool | None = None,
) -> SymmetryGroup

mqtools.affine_diagram_automorphisms(
    algebra: str | RootSpace,
    *,
    twist: int | None = None,
    inner_only: bool = False,
    allow_factor_permutations: bool = True,
    slansky: bool | None = None,
) -> SymmetryGroup
```

Returns the finite Dynkin diagram symmetry group $\mathrm{Out}(\mathfrak{g})$ (`outer_automorphism_group`) or the full affine Dynkin diagram symmetry group $\mathrm{Aut}(\mathfrak{g}^{(\ell)})$ (`affine_diagram_automorphisms`) as a [`SymmetryGroup`](core.md#symmetrygroup).

---

### `AffineDiagramHomomorphism` & `canonical_automorphism_lift` {: #mqtools.AffineDiagramHomomorphism }

<a id="mqtools.canonical_automorphism_lift"></a><a id="mqtools.AffineDiagramHomomorphism.fixed_point_subalgebra"></a>

```python
class mqtools.AffineDiagramHomomorphism(
    algebra: str | RootSpace,
    *,
    allow_factor_permutations: bool = True,
    slansky: bool | None = None,
)

mqtools.canonical_automorphism_lift(
    algebra: str | RootSpace,
    *,
    allow_factor_permutations: bool = True,
    slansky: bool | None = None,
) -> AffineDiagramHomomorphism
```

Implements Carter's canonical Chevalley-basis lift $\rho : \mathrm{Aut}(\mathfrak{g}^{(1)}) \to \mathrm{GL}(\mathfrak{g})$ mapping permutations of the untwisted affine Dynkin diagram to exact linear operators on the $\dim(\mathfrak{g})$-dimensional Chevalley basis $\{H_i, E_\alpha\}$.

- **Key Methods**: `.matrix(perm)` $\to$ `numpy.ndarray`, `.projector(subgroup)` $\to$ `numpy.ndarray`, `.fixed_point_subalgebra(subgroup, *, quiver=None)` $\to$ `dict[str, Any]`, `.subgroups_summary(quiver=None)` $\to$ `list[dict[str, Any]]`, `.to_kac_automorphism(perm)` $\to$ [`KacAutomorphism`](#mqtools.KacAutomorphism).

---

## 6. Global Compact Lie Groups, Centers & Discrete Anomalies

### `LieGroupCenter` & `center_of` {: #mqtools.LieGroupCenter }

<a id="mqtools.center_of"></a>

```python
class mqtools.LieGroupCenter(
    algebra: str | RootSpace,
    *,
    slansky: bool | None = None,
)

mqtools.center_of(
    algebra: str | RootSpace,
    *,
    slansky: bool | None = None,
) -> LieGroupCenter
```

Computes the center $Z(\widetilde{G}) \cong P^\vee / Q^\vee \cong \mathbb{Z}_{d_1} \times \cdots \times \mathbb{Z}_{d_k}$ of the simply-connected universal cover $\widetilde{G}$ via the Smith normal form of $A^T$.

- **Key Properties & Methods**: `.order` (`int`), `.invariant_factors` (`tuple[int, ...]`), `.group_name` (`str`, e.g. `"Z4"`, `"Z2 x Z2"`), `.elements` (`tuple[tuple[int, ...], ...]`), `.minuscule_nodes` (`tuple[int, ...]`), `.subgroups()` $\to$ `list[tuple[tuple[int, ...], ...]]`, `.character_phase(highest_weight, element)` $\to$ ` fractions.Fraction`.

---

### `GlobalLieGroup`, `lie_group`, `global_forms`, `simply_connected_group` & `adjoint_group` {: #mqtools.GlobalLieGroup }

<a id="mqtools.lie_group"></a><a id="mqtools.global_forms"></a><a id="mqtools.simply_connected_group"></a><a id="mqtools.adjoint_group"></a><a id="mqtools.GlobalLieGroup.admits_representation"></a>

```python
class mqtools.GlobalLieGroup(
    algebra_or_name: str | RootSpace | GlobalLieGroup,
    quotient: Iterable[Sequence[int]] | str | None = None,
    *,
    name: str | None = None,
    slansky: bool | None = None,
)

mqtools.lie_group(
    algebra_or_name: str | RootSpace | GlobalLieGroup,
    quotient: Iterable[Sequence[int]] | str | None = None,
    *,
    name: str | None = None,
    slansky: bool | None = None,
) -> GlobalLieGroup

mqtools.global_forms(
    algebra: str | RootSpace,
    *,
    up_to_isomorphism: bool = False,
    slansky: bool | None = None,
) -> list[GlobalLieGroup]

mqtools.simply_connected_group(
    algebra: str | RootSpace,
    *,
    slansky: bool | None = None,
) -> GlobalLieGroup

mqtools.adjoint_group(
    algebra: str | RootSpace,
    *,
    slansky: bool | None = None,
) -> GlobalLieGroup
```

Represents a connected compact global Lie group $G = \widetilde{G} / Z_{\text{quot}}$ with fundamental group $\pi_1(G) \cong Z_{\text{quot}} \subset Z(\widetilde{G})$ and center $Z(G) = Z(\widetilde{G}) / Z_{\text{quot}}$.

- **Key Properties & Methods**: `.standard_name` (`"Spin(8)"`, `"SO(8)"`, `"Ss(8)"`, `"Sc(8)"`, `"PSO(8)"`, `"(SU(6) x SU(4))/Z2"`, etc.), `.fundamental_group_name`, `.center_name`, `.quotient_subgroup`, `.is_simply_connected`, `.is_adjoint`, `.admits_representation(rep_or_hw)` (alias `.allows_representation`), `.filter_representations(reps)`, `.torsion_homomorphisms(order)`, `.lifting_obstruction(morphism, ...)`.

---

### `LiftingObstruction`, `lifting_obstruction` & `stiefel_whitney_obstruction` {: #mqtools.LiftingObstruction }

<a id="mqtools.lifting_obstruction"></a><a id="mqtools.stiefel_whitney_obstruction"></a>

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
    is_anomaly_free: bool,
    inner_subgroup_order: int = 1,
    outer_quotient_order: int = 1,
    cyclic_obstructions: tuple[LiftingObstruction, ...] = (),
)

mqtools.lifting_obstruction(
    morphism: KacAutomorphism | SymmetryGroup | Sequence[Any],
    global_group: GlobalLieGroup | str | RootSpace | None = None,
    *,
    order: int | None = None,
    slansky: bool | None = None,
    quiver: Any | None = None,
    warn: bool = True,
) -> LiftingObstruction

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

Evaluates the degree-2 Stiefel--Whitney / Brauer lifting obstruction $[\varphi^* \widetilde{w}_2] \in H^2(B\mathbb{Z}_m, \pi_1(G)) \cong \pi_1(G) / m\,\pi_1(G)$ for a finite-order automorphism or diagram symmetry subgroup acting on a global Lie group $G = \widetilde{G}/Z_{\text{quot}}$ (see [Guide 15](../guides/15_global_lie_groups.md)).

---

## 7. Visualization Functions for Lie Algebras

### `plot_dynkin` & `plot_dynkins` {: #mqtools.plot_dynkin }

<a id="mqtools.plot_dynkins"></a>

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
    font_size: int | float = 10,
    edge_color: Any = "black",
    edge_width: float = 1.6,
    node_color: Any = None,
    affine_color: Any = "#f4a582",
    nonzero_color: Any = "#b8e186",
    node_alpha: float | None = None,
) -> Figure | None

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
    font_size: int | float = 9,
    edge_color: Any = "black",
    edge_width: float = 1.5,
    node_color: Any = None,
    affine_color: Any = "#f4a582",
    nonzero_color: Any = "#b8e186",
    node_alpha: float | None = None,
) -> Figure | None
```

Renders a single finite, untwisted affine, or twisted affine Dynkin diagram (`plot_dynkin`) or a multi-panel grid (`plot_dynkins`), supporting Kac mark/comark annotations, highest-weight/Kac-label overlays (`weights`), and Borel--de Siebenthal node deletions (`removed_nodes`).

---

### `plot_roots`, `plot_weights` & `plot_branching` {: #mqtools.plot_roots }

<a id="mqtools.plot_weights"></a><a id="mqtools.plot_branching"></a>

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
    font_size: int | float = 10,
) -> Figure | None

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
    font_size: int | float = 9,
    node_color: Any = None,
    highest_color: Any = "#f4a582",
) -> Figure | None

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
    font_size: int | float = 9,
    root_color: Any = "#f4a582",
    branch_color: Any = "#a5dff3",
    edge_color: Any = "#475569",
) -> Figure | None
```

Renders 2D Coxeter-plane / Cartan projections of root systems (`plot_roots`), Freudenthal weight systems with inner multiplicity rings (`plot_weights`), and single- or multi-stage subalgebra branching trees (`plot_branching`).
