# 10. Global Symmetries, Characters & Highest Weight Generating Functions

This guide covers Weyl character polynomials, global symmetry discovery from Coulomb and Higgs branch Hilbert series, character decompositions, and Highest Weight Generating Functions (HWGs) in `mqtools`, corresponding to [`tutorials/10_global_symmetry_identification_and_characters.py`](https://github.com/alexmininno/mqtools/blob/main/tutorials/10_global_symmetry_identification_and_characters.py).

---

## 1. Weyl Character Polynomials & the Star Product

Given an irreducible representation $V(\Lambda)$ of a Lie algebra $\mathfrak{g}$ of rank $r$ with fundamental weight fugacities $\mathbf{x} = (x_1, \dots, x_r)$, its formal character is the Laurent polynomial summing over all weights $\mu \in \Pi(\Lambda)$:

$$
\chi_\Lambda(\mathbf{x}) = \sum_{\mu \in \Pi(\Lambda)} m_\Lambda(\mu) \prod_{i=1}^r x_i^{\mu_i}.
$$

In `mqtools`, [`irrep_character`](../reference/lie_algebras.md#mqtools.irrep_character) (or [`Representation.character`](../reference/lie_algebras.md#mqtools.Representation.character)) constructs $\chi_\Lambda(\mathbf{x})$, while [`adjoint_character`](../reference/lie_algebras.md#mqtools.adjoint_character) builds the character of the adjoint representation $\mathfrak{g}$:

```python
import sympy as sp
import mqtools as mq

x1, x2 = sp.symbols("x1 x2")
chi_3 = mq.irrep_character("A2", [1, 0], [x1, x2])
chi_8 = mq.adjoint_character("A2", [x1, x2])

print("chi_[1,0]^A2 =", chi_3)
print("chi_[1,1]^A2 =", chi_8)
```

```text
chi_[1,0]^A2 = x1 + 1/x2 + x2/x1
chi_[1,1]^A2 = x1**2/x2 + x1*x2 + x1/x2**2 + 2 + x2**2/x1 + 1/(x1*x2) + x2/x1**2
```

Besides top-down weight peeling ([`character_decomposition`](../reference/lie_algebras.md#mqtools.character_decomposition)), `mqtools` provides two helper tools for character polynomials:

- **Dominant Weight Filter** ([`highest_weights_from`](../reference/lie_algebras.md#mqtools.highest_weights_from)): Identifies the highest weights of a character polynomial for a target Lie algebra.
- **Monomial Matrix Product** ([`star_product`](../reference/lie_algebras.md#mqtools.star_product)): Evaluates the sum of monomials $\sum_{\text{rows } w} \prod_i z_i^{w_i}$ along the rows of a weight matrix.

---

## 2. The Four-Depth Global Symmetry Identification Pipeline

For a 3d $\mathcal{N}=4$ theory, the global symmetry algebra $\mathfrak{g}_{\text{global}}$ of the Coulomb or Higgs branch is encoded in the spin-1 ($\mathcal{O}(t^1)$ or $\mathcal{O}(t^2)$ when `double_charge=True`) coefficient of its Hilbert series, which transforms in the adjoint representation $\chi_{\text{adj}}(\mathfrak{g}_{\text{global}})$.

When `mqtools` computes a refined Hilbert series, [`identify_algebra`](../reference/lie_algebras.md#mqtools.identify_algebra) (or `hs.identify_algebra(depth=..., nodes=q)`) solves the unimodular lattice change of variables $\mathbf{z} \mapsto \mathbf{y}$ via [`find_fugacity_mapping`](../reference/lie_algebras.md#mqtools.find_fugacity_mapping) across four progressive search depths:

| Depth | Candidate Search Strategy | Rigor & Scope |
| :--- | :--- | :--- |
| **`depth=1`** | Tests single simple Lie algebras $\mathfrak{g}$ matching the spin-1 dimension $d_1$ and Cartan rank. | **Exact**: Solves unimodular root bijection at $t^1$ and validates non-negative Weyl character decompositions at all higher orders $t^k$. |
| **`depth=2`** | Tests direct sums of balanced quiver subgraphs plus remaining $\mathfrak{u}(1)$ factors (such as $A_2 + U_1$). | **Exact**: Solves root bijection at $t^1$ and validates higher-order $t^k$ character decompositions. |
| **`depth=3`** | Searches maximal regular and special subalgebra branching chains of candidate parent algebras. | **Bounded BFS**: Traverses up to $45$ subalgebra nodes (branching depth $\le 5$) and validates higher-order $t^k$ characters on the manifest subalgebra. |
| **`depth=4`** | Performs a blind partition search across semisimple + $\mathfrak{u}(1)^k$ combinations and partial fugacity unrefinements without requiring quiver topology (`nodes=None`). | **Heuristic on partial unrefinements**: When matching a higher-rank algebra via fugacity specialization (`unrefinement=True`), candidates are pre-filtered numerically at prime evaluations and checked at $t^1$ without higher-order $t^k$ character validation (emitting an `MqtoolsWarning`). |

![Global Symmetry Identification Benchmark Quivers](../assets/images/global_symmetry_depth_quivers.png)

Let us run `hs.identify_algebra()` on the balanced $T[\mathrm{SU}(3)]$ linear quiver `(1)-(2)-[3]` and a composite quiver `1 - 2 - 3([6])`:

```python
q_tsu3 = mq.Quiver("(1)-(2)-[3]")
hs_tsu3 = q_tsu3.coulomb_hs(order=2, refined=True)
match = hs_tsu3.identify_algebra(nodes=q_tsu3)

print("T[SU(3)] algebra:", match.algebra, "| depth:", match.depth)
print("Forward map z->y:", match.forward_map)
print("Inverse map y->z:", match.inverse_map)
```

```text
T[SU(3)] algebra: A2 | depth: 1
Forward map z->y: {z0: 1/(y1*y2), z1: y2**2/y1}
Inverse map y->z: {y1: 1/(z0**(2/3)*z1**(1/3)), y2: z1**(1/3)/z0**(1/3)}
```

### Automatic Free-Hypermultiplet Stripping on "Ugly" Quivers

In the Gaiotto--Witten classification, an **ugly** quiver contains monopole operators of conformal dimension $\Delta = 1/2$, which generate decoupled free hypermultiplets $\mathbb{H}_{\text{free}}$ with $\mathrm{HS}_{\text{free}}(t) = \mathrm{PE}[\chi_{\text{free}}\, t^{1/2}]$. Calling `hs.identify_algebra()` on the full [`SeriesResult`](../reference/hilbert_series.md#mqtools.SeriesResult) automatically strips out the free-hypermultiplet PE factor before identifying the interacting $t^1$ adjoint character:

```python
q_ugly = mq.Quiver("1 - 1 - 2([4])")
hs_ugly = q_ugly.coulomb_hs(order=2, refined=True, warn=False)
match_ugly = hs_ugly.identify_algebra()

print("Ugly quiver status:   ", q_ugly.status, "| excesses:", q_ugly.excess)
print("Free half-hypers:     ", match_ugly["free_hyper_count"])
print("Interacting algebra:  ", match_ugly.algebra)
print("PL of Ugly HWG:       ", match_ugly.to_hwg().pl())
```

```text
Ugly quiver status:    Ugly | excesses: {0: -1, 1: 1, 2: 1}
Free half-hypers:      2
Interacting algebra:   A1 + U1
PL of Ugly HWG:        2*t**(1/2) + (m1_1**2 + 1)*t + (m1_1**2 + 1)*t**(3/2) + t**2
```

---

## 3. Fugacity Rewriting, Character Decomposition & HWGs

Once [`AlgebraMatch`](../reference/lie_algebras.md#mqtools.AlgebraMatch) has solved for the topological fugacity substitution $\mathbf{z} \mapsto \mathbf{y}$, you can rewrite the Hilbert series in fundamental-weight fugacities via `match.rewrite()`, decompose every $t^k$ coefficient into irreducible representations via `match.decompose()`, and construct the **Highest Weight Generating Function (HWG)** via `match.to_hwg()`:

```python
# 1. Rewrite topological fugacities (z0, z1) into A2 fundamental weight fugacities (y1_1, y1_2)
hs_y = match.rewrite()

# 2. Decompose each t^k coefficient into A2 irreps (symbolic SeriesResult or list of RepSums)
dec_sym = match.decompose()
dec_list = match.decompose(as_list=True)
print("Symbolic character series:", dec_sym)
print("Order-by-order RepSums:   ", dec_list)

# 3. Extract the Highest Weight Generating Function (HWG) and its Plethystic Logarithm
hwg = match.to_hwg()
print("HWG(t, m) =               ", hwg)
print("PL[HWG]   =               ", hwg.pl())
```

```text
Symbolic character series: 1 + chi(A2,[1,1])*t + (chi(A2,[1,1]) + chi(A2,[2,2]))*t**2
Order-by-order RepSums:    [1, 1*(1, 1), 1*(2, 2) + 1*(1, 1)]
HWG(t, m) =                1 + m1_1*m1_2*t + (m1_1**2*m1_2**2 + m1_1*m1_2)*t**2
PL[HWG]   =                m1_1*m1_2*t + m1_1*m1_2*t**2
```

Conversely, [`hwg_to_hs`](../reference/hilbert_series.md#mqtools.hwg_to_hs) (or `hwg.to_hs(...)`) expands any HWG back into a refined character Hilbert series:

```python
hs_reconstructed = hwg.to_hs(fugacities=hs_y.fugacities, order=2)
print("Round-trip HWG -> HS exact match:", hs_reconstructed == hs_y)
```

```text
Round-trip HWG -> HS exact match: True
```

---

## 4. Symmetry Reduction Under Wreathing & Orthosymplectic Enhancement

Combining `wreathed_hs` or orthosymplectic `coulomb_hs` with `identify_algebra` exposes non-trivial global symmetry phenomena:

1. **Symmetry Folding on Wreathed Quivers**: Wreathing the three symmetric legs of the affine $\hat{E}_6^{(1)}$ quiver under $\mathbb{Z}_2$ (`"S2"`) folds the Coulomb global symmetry from $E_6 \to F_4$:

```python
q_e6 = mq.affine_dynkin_quiver("E6", k=1)

hs_e6 = q_e6.coulomb_hs(order=1, refined=True)
hs_e6_s2 = q_e6.wreathed_hs("S2", branch="coulomb", order=1, refined=True)

print("Untwisted E6^(1) ->", hs_e6.identify_algebra().algebra, "(dim =", hs_e6.unrefine()[1], ")")
print("S2-wreathed E6^(1) ->", hs_e6_s2.identify_algebra().algebra, "(dim =", hs_e6_s2.unrefine()[1], ")")
```

```text
Untwisted E6^(1) -> E6 (dim = 78 )
S2-wreathed E6^(1) -> F4 (dim = 52 )
```

2. **Orthosymplectic Discrete $\mathbb{Z}_2$ Fugacity Enhancement**: On an orthosymplectic quiver where a gauge $\mathrm{SO}(2n)$ node carries a discrete magnetic $\mathbb{Z}_2$ fugacity $w$ ($w^2 = 1$), `identify_algebra(..., orthosymplectic=True)` decomposes the $\mathbb{Z}_2$-graded spin-1 character $d_+ + d_- w$ via $\mathbb{Z}_2$ root-system involutions to identify both the enhanced parent algebra $\mathfrak{g}$ and the manifest even subalgebra $\mathfrak{h}_{\text{manifest}}$.
