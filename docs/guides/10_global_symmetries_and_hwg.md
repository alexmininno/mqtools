# 10. Global Symmetries, Characters & Highest Weight Generating Functions

This guide covers Weyl character polynomials, global symmetry discovery from [`Quiver`](../reference/quiver.md#mqtools.Quiver) Coulomb and Higgs branch [`SeriesResult`](../reference/series_result.md#mqtools.SeriesResult) expansions, character decompositions, and Highest Weight Generating Functions (HWGs) in `mqtools`, corresponding to [`tutorials/10_global_symmetry_identification_and_characters.py`](https://github.com/alexmininno/mqtools/blob/main/tutorials/10_global_symmetry_identification_and_characters.py).

---

## 1. Weyl Character Polynomials & the Star Product

Given an irreducible representation $V(\Lambda)$ of a Lie algebra $\mathfrak{g}$ of rank $r$ with fundamental-weight fugacities $\mathbf{x} = (x_1, \dots, x_r)$, its formal character is the Laurent polynomial summing over all weights $\mu \in \Pi(\Lambda)$ according to

$$
\chi_\Lambda(\mathbf{x}) = \sum_{\mu \in \Pi(\Lambda)} m_\Lambda(\mu) \prod_{i=1}^r x_i^{\mu_i} \, . \tag{1}
$$

### 1.1 Irreducible & Adjoint Weyl Characters (`irrep_character` & `adjoint_character`)

[`irrep_character`](../reference/lie_algebras.md#mqtools.irrep_character) (or `Representation.character`) evaluates $\chi_\Lambda(\mathbf{x})$ in `(1)`, whereas [`adjoint_character`](../reference/lie_algebras.md#mqtools.adjoint_character) constructs the character of the adjoint representation of $\mathfrak{g}$.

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

### 1.2 Torus Monomial Maps (`star_product`) & Highest-Weight Extraction

For a matrix of integer weight or root vectors $M = \{\mathbf{m}^{(a)}\}_{a=1}^d \subset \mathbb{Z}^r$, [`star_product`](../reference/lie_algebras.md#mqtools.star_product) maps each row to its torus Laurent monomial

$$
(M \star \mathbf{y})_a = \prod_{i=1}^r y_i^{m_i^{(a)}} \, , \qquad a = 1, \dots, d \, , \tag{2}
$$

while [`highest_weights_from`](../reference/lie_algebras.md#mqtools.highest_weights_from) and [`character_decomposition`](../reference/lie_algebras.md#mqtools.character_decomposition) peel dominant highest weights and multiplicities from composite character polynomials.

```python
import mqtools as mq

pos_roots = mq.parse_algebra("A2").get_positive_roots_dynkin()
monomials = mq.star_product(pos_roots, "y")
poly_e6 = mq.irrep_character("E6", "78", "y") + 2 * mq.irrep_character(
    "E6", "27", "y"
)
print("A2 positive-root monomials:  ", monomials)
print(
    "Extracted E6 highest weights:", mq.highest_weights_from(poly_e6, "y", "E6")
)
print(
    "Character decomposition:     ",
    mq.character_decomposition(poly_e6, "y", "E6"),
)
```

```text
A2 positive-root monomials:   [y1**2/y2, y1*y2, y2**2/y1]
Extracted E6 highest weights: [78: (0, 1, 0, 0, 0, 0), 27: (1, 0, 0, 0, 0, 0)]
Character decomposition:      1*(0, 1, 0, 0, 0, 0) + 2*(1, 0, 0, 0, 0, 0)
```

---

## 2. The Four-Depth Global Symmetry Identification Pipeline

In a $3\mathrm{d}\ \mathcal{N}=4$ theory, the global symmetry algebra $\mathfrak{g}_{\text{global}}$ of the Coulomb or Higgs branch is encoded in the spin-$1$ coefficient ($\mathcal{O}(t^1)$, or $\mathcal{O}(t^2)$ when `double_charge=True`), where [`identify_algebra`](../reference/lie_algebras.md#mqtools.identify_algebra) and [`find_fugacity_mapping`](../reference/lie_algebras.md#mqtools.find_fugacity_mapping) solve the monomial basis transformation

$$
\left.\mathrm{HS}(t; \mathbf{z})\right|_{\text{spin } 1} = \chi_{\text{adj}}^{\mathfrak{g}_{\text{global}}}\!\big(\mathbf{y}(\mathbf{z})\big) \, , \qquad y_i(\mathbf{z}) = \prod_{j=1}^r z_j^{M_{ij}} \, , \qquad M \in \mathrm{GL}(r, \mathbb{Q}) \, , \tag{3}
$$

across four progressive search depths:

| Depth | Candidate Search Strategy | Rigor & Scope |
| :--- | :--- | :--- |
| **`depth=1`** | Tests single simple Lie algebras $\mathfrak{g}$ matching the spin-$1$ dimension $d_1$ and source Cartan rank $k$. | **Exact**: Solves unimodular root bijection at $t^1$ and validates non-negative Weyl character decompositions at all higher orders $t^k$. |
| **`depth=2`** | Tests semisimple and reductive direct sums $\bigoplus_a \mathfrak{g}_a \oplus \mathfrak{u}(1)^m$ matching dimension $d_1$ and rank $k$ (arising from disconnected balanced subgraphs plus overbalanced $\mathfrak{u}(1)$ nodes, with `nodes` supplying topological rank bounds). | **Exact**: Solves root bijection at $t^1$ and validates higher-order $t^k$ character decompositions. |
| **`depth=3`** | Searches maximal regular (`"R"`), special (`"S"`), and diagonal (`"D"`) subalgebra branching chains of candidate parent algebras (using `max_rank = max(k + 4, 8)` and `max_u1 = 4` when `nodes=None`, and skipping composite parents whose semisimple factors are pairwise distinct). | **Bounded BFS**: Traverses up to $64$ subalgebra states (`len(path) <= 5`), allowing non-diagonal (`"R"`/`"S"`) steps only on the first $2$ steps when the node has $\le 2$ semisimple factors whereas steps $3$--$4$ (or nodes with $> 2$ semisimple factors) apply only diagonal `"D"` contractions on repeated simple factors; pre-filters by $n_{\text{terms}}(\chi_{\text{in}}) \le n_{\text{terms}}(\chi_{\mathfrak{h}})$ and validates higher-order $t^k$ characters on the manifest subalgebra. |
| **`depth=4`** | Evaluates partial fugacity specializations (`unrefinement=True`) mapping candidate parent characters and Depth-$3$ nodes within $2$ branching steps onto $k < \mathrm{rk}(\mathfrak{g})$ active fugacities whenever $\lvert \text{pool} \rvert^{r_{\text{active}}} \le 2 \times 10^6$ (or enumerating dimension-$d_1$ reductive candidates when $k = 0$). | **Heuristic on partial unrefinements**: Pre-filters specializations at prime evaluations and checks $t^1$ without higher-order $t^k$ character validation, emitting an `MqtoolsWarning`. |

![Global Symmetry Identification Benchmark Quivers](../assets/images/global_symmetry_depth_quivers.png)

### 2.1 Depth 1 & Depth 2 Identification on Balanced and Composite Quivers

On the balanced $T[\mathrm{SU}(3)]$ quiver `(1)-(2)-[3]`, `hs.identify_algebra(nodes=q)` identifies $\mathfrak{a}_2$ at `depth=1` and returns the forward and inverse fugacity maps, whereas on `1 - 2 - 3([6])` (a balanced $A_2$ tail joined to an overbalanced $\mathfrak{u}(3)$ node) it identifies $A_2 + U_1$ at `depth=2`.

```python
import mqtools as mq

q_tsu3 = mq.Quiver("(1)-(2)-[3]")
m_tsu3 = q_tsu3.coulomb_hs(order=2, refined=True).identify_algebra(nodes=q_tsu3)
q_comp = mq.Quiver("1 - 2 - 3([6])")
m_comp = q_comp.coulomb_hs(order=2, refined=True).identify_algebra(nodes=q_comp)
print(
    "T[SU(3)] algebra:",
    m_tsu3.algebra,
    "| depth:",
    m_tsu3.depth,
    "| z->y:",
    m_tsu3.forward_map,
)
print("1-2-3([6]) alg:  ", m_comp.algebra, "| depth:", m_comp.depth)
```

```text
T[SU(3)] algebra: A2 | depth: 1 | z->y: {z0: 1/(y1*y2), z1: y2**2/y1}
1-2-3([6]) alg:   A2 + U1 | depth: 2
```

### 2.2 Free-Hypermultiplet Factorization on Ugly Quivers

In the Gaiotto--Witten classification, an ugly [`Quiver`](../reference/quiver.md#mqtools.Quiver) carries monopole operators of conformal dimension $\Delta = 1/2$ that decouple as free hypermultiplets, factoring the Coulomb [`SeriesResult`](../reference/series_result.md#mqtools.SeriesResult) as

$$
\mathrm{HS}_{\text{ugly}}(t; \mathbf{z}) = \mathrm{PE}\!\left[\chi_{\text{free}}(\mathbf{z})\, t^{1/2}\right] \cdot \mathrm{HS}_{\text{int}}(t; \mathbf{z}) \, , \qquad \mathrm{HWG}_{\text{ugly}}(t; \mathbf{m}) = \mathrm{PE}\!\left[N_{\text{free}}\, t^{1/2}\right] \cdot \mathrm{HWG}_{\text{int}}(t; \mathbf{m}) \, . \tag{4}
$$

Calling `hs.identify_algebra()` on the full `SeriesResult` strips out $\mathrm{PE}[\chi_{\text{free}}\, t^{1/2}]$ before solving `(3)` on $\mathrm{HS}_{\text{int}}$ and restores the $N_{\text{free}}$ decoupled half-hypermultiplets in `to_hwg()`.

```python
import mqtools as mq

q_ugly = mq.Quiver("1 - 1 - 2([4])")
hs_ugly = q_ugly.coulomb_hs(order=2, refined=True, warn=False)
match_ugly = hs_ugly.identify_algebra()
print("Ugly quiver status:", q_ugly.status, "| excesses:", q_ugly.excess)
print(
    "Free half-hypers:  ",
    match_ugly["free_hyper_count"],
    "| interacting:",
    match_ugly.algebra,
)
print("PL of Ugly HWG:    ", match_ugly.to_hwg().pl())
```

```text
Ugly quiver status: Ugly | excesses: {0: -1, 1: 1, 2: 1}
Free half-hypers:   2 | interacting: A1 + U1
PL of Ugly HWG:     2*t**(1/2) + (m1_1**2 + 1)*t + (m1_1**2 + 1)*t**(3/2) + t**2
```

---

## 3. Fugacity Rewriting, Character Decomposition & HWGs

Once [`AlgebraMatch`](../reference/lie_algebras.md#mqtools.AlgebraMatch) solves $\mathbf{z} \mapsto \mathbf{y}$, each $t^k$ coefficient expands into irreducible characters $\chi_\Lambda(\mathbf{y})$, which repackage into a Highest Weight Generating Function over Dynkin-label fugacities $\mathbf{m} = (m_1, \dots, m_r)$ via

$$
\mathrm{HS}(t; \mathbf{y}) = \sum_{k \ge 0} \left(\sum_{\Lambda} c_{k,\Lambda}\, \chi_\Lambda(\mathbf{y})\right) t^k \quad \Longleftrightarrow \quad \mathrm{HWG}(t; \mathbf{m}) = \sum_{k \ge 0} \left(\sum_{\Lambda} c_{k,\Lambda} \prod_{i=1}^r m_i^{\lambda_i}\right) t^k \, . \tag{5}
$$

### 3.1 Fugacity Rewriting, Character Series & HWG Extraction (`AlgebraMatch`)

On [`AlgebraMatch`](../reference/lie_algebras.md#mqtools.AlgebraMatch), `match.rewrite()` substitutes $\mathbf{z} \mapsto \mathbf{y}$, `match.decompose()` returns either a symbolic character `SeriesResult` or an order-by-order list of `RepSum` instances (`as_list=True`), and `match.to_hwg()` builds the HWG in `(5)`.

```python
import mqtools as mq

q_tsu3 = mq.Quiver("(1)-(2)-[3]")
match = q_tsu3.coulomb_hs(order=2, refined=True).identify_algebra(nodes=q_tsu3)
hwg = match.to_hwg()
print("Symbolic character series:", match.decompose())
print("Order-by-order RepSums:   ", match.decompose(as_list=True))
print("HWG(t, m) =               ", hwg)
print("PL[HWG]   =               ", hwg.pl())
```

```text
Symbolic character series: 1 + chi(A2,[1,1])*t + (chi(A2,[1,1]) + chi(A2,[2,2]))*t**2
Order-by-order RepSums:    [1, 1*(1, 1), 1*(2, 2) + 1*(1, 1)]
HWG(t, m) =                1 + m1_1*m1_2*t + (m1_1**2*m1_2**2 + m1_1*m1_2)*t**2
PL[HWG]   =                m1_1*m1_2*t + m1_1*m1_2*t**2
```

### 3.2 Inverting HWGs Back to Refined Hilbert Series (`SeriesResult.to_hs` & `hwg_to_hs`)

[`hwg_to_hs`](../reference/hilbert_series.md#mqtools.hwg_to_hs) and [`SeriesResult`](../reference/series_result.md#mqtools.SeriesResult) method `hwg.to_hs(...)` invert `(5)` by replacing each highest-weight monomial $\prod_i m_i^{\lambda_i}$ with its Weyl character $\chi_\Lambda(\mathbf{y})$: for $\overline{\mathcal{O}}_{\text{min}}(D_4)$, expanding the closed rational function $(1 - m_{1,2} t)^{-1}$ reproduces the refined $D_4$ Hilbert series.

```python
import mqtools as mq

q_d4 = mq.affine_dynkin_quiver("D4", k=1)
match_d4 = q_d4.coulomb_hs(order=2, refined=True).identify_algebra(nodes=q_d4)
hs_y = match_d4.rewrite()
hwg_d4 = match_d4.to_hwg()
hs_from_closed = mq.hwg_to_hs(
    "1 / (1 - m1_2*t)",
    "D4",
    hw_fugacities="m",
    fugacities=hs_y.fugacities,
    order=2,
)
print("D4 minimal orbit HWG:       ", hwg_d4)
print(
    "hwg.to_hs() == hs_y:        ",
    hwg_d4.to_hs(fugacities=hs_y.fugacities, order=2) == hs_y,
)
print("Closed 1/(1-m1_2*t) == hs_y:", hs_from_closed == hs_y)
```

```text
D4 minimal orbit HWG:        1 + m1_2*t + m1_2**2*t**2
hwg.to_hs() == hs_y:         True
Closed 1/(1-m1_2*t) == hs_y: True
```

---

## 4. Symmetry Reduction Under Wreathing & Orthosymplectic Enhancement

### 4.1 Symmetry Folding & Manifest Subalgebras on Wreathed $\hat{E}_6$

When wreathing folds the balanced gauge nodes of $Q$ into $k < \mathrm{rk}(\mathfrak{g}^\Gamma)$ orbits, `identify_algebra(depth=3)` recovers both the full invariant algebra `m.algebra` ($\mathfrak{g}^\Gamma$) and the rank-$k$ manifest subalgebra `m.manifest_algebra`: on $\hat{E}_6$, `"S2"` folds $E_6 \to F_4$ ($\dim = 52$), whereas `"S3"` reduces the symmetry to $D_4$ ($\dim = 28$) refined by its rank-$2$ manifest subalgebra $A_2$.

```python
import mqtools as mq

q_e6 = mq.affine_dynkin_quiver("E6", k=1)
for grp in ["1", "S2", "S3"]:
    hs_w = q_e6.wreathed_hs(grp, branch="coulomb", order=1, refined=True)
    m_w = hs_w.identify_algebra(depth=3)
    print(
        f"E6^(1) / {grp:2s} -> algebra = {m_w.algebra:2s} "
        f"(manifest = {m_w.manifest_algebra:2s}, dim = {hs_w.unrefine()[1]:2d})"
    )
```

```text
E6^(1) / 1  -> algebra = E6 (manifest = E6, dim = 78)
E6^(1) / S2 -> algebra = F4 (manifest = F4, dim = 52)
E6^(1) / S3 -> algebra = D4 (manifest = A2, dim = 28)
```

### 4.2 Orthosymplectic Discrete $\mathbb{Z}_2$ Fugacity Enhancement

On an orthosymplectic quiver refined by a discrete magnetic $\mathbb{Z}_2$ fugacity $w$ ($w^2 = 1$), the spin-$1$ coefficient splits under a $\mathbb{Z}_2$ root-system involution $\theta \in \mathrm{Aut}(\mathfrak{g}_{\text{global}})$ according to

$$
\mathfrak{g}_{\text{global}} = \mathfrak{g}_+ \oplus \mathfrak{g}_- \, , \qquad \left.\mathrm{HS}(t; w)\right|_{\text{spin } 1} = d_+ + d_-\, w \, , \tag{6}
$$

where $d_+ = \dim \mathfrak{g}_+$ and $d_- = \dim \mathfrak{g}_-$. On the $11$-node orthosymplectic star quiver for $\overline{\mathcal{O}}_{\text{min}}(E_7)$, `identify_algebra(orthosymplectic=True)` matches $69 + 64 w$ to $\mathfrak{e}_7$ ($\mathbf{133} \to (\mathbf{3}, \mathbf{1})_+ \oplus (\mathbf{1}, \mathbf{66})_+ \oplus (\mathbf{2}, \overline{\mathbf{32}})_-$) with $\mathbb{Z}_2$-even subalgebra $A_1 + D_6$.

```python
import mqtools as mq

q_e7_os = mq.Quiver.star(
    "SO(6)",
    [
        ["USp(4)", "SO(4)", "USp(2)", "SO(2)"],
        ["USp(4)", "SO(4)", "USp(2)", "SO(2)"],
        ["USp(2)", "SO(2)"],
    ],
)
hs_os = q_e7_os.coulomb_hs(order=2, refined=True, double_charge=True)
m_os = hs_os.identify_algebra(orthosymplectic=True)
print("Spin-1 Z2 character HS[t^2]:", hs_os[2])
print(
    "Enhanced algebra:           ",
    m_os.algebra,
    "| manifest Z2-even:",
    m_os.manifest_algebra,
)
```

```text
Spin-1 Z2 character HS[t^2]: 64*w + 69
Enhanced algebra:            E7 | manifest Z2-even: A1 + D6
```
