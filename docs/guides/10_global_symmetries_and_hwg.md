# 10. Global Symmetries, Characters & Highest Weight Generating Functions

The UV Lagrangian of a $3\mathrm{d}\ \mathcal{N}=4$ quiver of unitary nodes makes only the topological torus $\mathrm{U}(1)^r$ manifest on the Coulomb branch, whereas monopole operators of conformal dimension $\Delta = 1$ often enhance this symmetry to a non-abelian flavor algebra $\mathfrak{g}_F$ at strong coupling. We follow [`tutorials/10_global_symmetry_identification_and_characters.py`](https://github.com/alexmininno/mqtools/blob/main/tutorials/10_global_symmetry_identification_and_characters.py) to match the spin-$1$ current multiplet on Coulomb- and Higgs-branch [`SeriesResult`](../reference/series_result.md#mqtools.SeriesResult) expansions of a [`Quiver`](../reference/quiver.md#mqtools.Quiver), rewrite topological or flavor fugacities into fundamental-weight variables, and resum Weyl characters into highest weight generating functions (HWGs).

---

## 1. Weyl Characters & Character Decomposition

An irreducible representation $V(\Lambda)$ of a rank-$r$ Lie algebra $\mathfrak{g}$ has Weyl character

$$
\chi_\Lambda(\mathbf{x}) = \sum_{\mu \in \Pi(\Lambda)} m_\Lambda(\mu) \prod_{i=1}^r x_i^{\mu_i} \, , \tag{1}
$$

where $\mathbf{x} = (x_1, \dots, x_r)$ are fugacities on the maximal torus in the fundamental-weight basis.

### 1.1 Irreducible and Adjoint Weyl Characters (`irrep_character` & `adjoint_character`)

[`irrep_character`](../reference/lie_algebras.md#mqtools.irrep_character) computes $\chi_\Lambda(\mathbf{x})$ from (1), while [`adjoint_character`](../reference/lie_algebras.md#mqtools.adjoint_character) sums the root monomials of $\mathfrak{g}$ together with $r$ unit terms from the Cartan subalgebra.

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

### 1.2 Highest-Weight Extraction & Character Decomposition

Conversely, any reducible Weyl character polynomial $\chi(\mathbf{y})$ in fundamental-weight fugacities decomposes into irreducible summands as

$$
\chi(\mathbf{y}) = \sum_{\Lambda} c_\Lambda\, \chi_\Lambda(\mathbf{y}) \, , \qquad c_\Lambda \in \mathbb{Z}_{\ge 0} \, . \tag{2}
$$

Starting from $\chi(\mathbf{y})$, [`highest_weights_from`](../reference/lie_algebras.md#mqtools.highest_weights_from) strips dominant highest weights in descending partial order, while [`character_decomposition`](../reference/lie_algebras.md#mqtools.character_decomposition) collects those summands with their multiplicities $c_\Lambda$ into a [`RepSum`](../reference/lie_algebras.md#mqtools.RepSum), as we check on $\mathbf{78} \oplus 2\,\mathbf{27}$ of $\mathfrak{e}_6$ below.

```python
import mqtools as mq

poly_e6 = mq.irrep_character("E6", "78", "y") + 2 * mq.irrep_character(
    "E6", "27", "y"
)
print(
    "Extracted E6 highest weights:", mq.highest_weights_from(poly_e6, "y", "E6")
)
print(
    "Character decomposition:     ",
    mq.character_decomposition(poly_e6, "y", "E6"),
)
```

```text
Extracted E6 highest weights: [78: (0, 1, 0, 0, 0, 0), 27: (1, 0, 0, 0, 0, 0)]
Character decomposition:      1*(0, 1, 0, 0, 0, 0) + 2*(1, 0, 0, 0, 0, 0)
```

---

## 2. Identifying Flavor Symmetries

The $\Delta = 1$ moment-map operators of a $3\mathrm{d}\ \mathcal{N}=4$ SCFT without free fields sit in the spin-$1$ coefficient of the Hilbert series (at $t^1$, or at $t^2$ when `double_charge=True`) and transform in the adjoint representation of $\mathfrak{g}_{\text{global}}$. For a refined series in fugacities $\mathbf{z}$, [`identify_algebra`](../reference/lie_algebras.md#mqtools.identify_algebra) and [`find_fugacity_mapping`](../reference/lie_algebras.md#mqtools.find_fugacity_mapping) solve

$$
\left.\mathrm{HS}(t; \mathbf{z})\right|_{\text{spin } 1} = \chi_{\text{adj}}^{\mathfrak{g}_{\text{global}}}\!\big(\mathbf{y}(\mathbf{z})\big) \, , \qquad y_i(\mathbf{z}) = \prod_{j=1}^r z_j^{M_{ij}} \, , \qquad M \in \mathrm{GL}(r, \mathbb{Q}) \, , \tag{3}
$$

through four levels selected by `depth` ($3$ by default):

| Level | Regime & Algebra Class | Checks Performed |
| :--- | :--- | :--- |
| **`depth=1`** | Full-rank simple algebras ($k = \mathrm{rank}(\mathfrak{g}_{\text{global}})$) matching the spin-$1$ dimension $d_1$. | Solves (3) for $M$ at spin $1$ and checks non-negative Weyl character multiplicities at all higher orders. |
| **`depth=2`** | Full-rank semisimple and reductive sums $\bigoplus_a \mathfrak{g}_a \oplus \mathfrak{u}(1)^m$ of dimension $d_1$ (bounded in rank by `nodes` when given). | Solves (3) at spin $1$, orthogonalizes $\mathfrak{u}(1)$ fugacities against charged states, and checks higher-order characters. |
| **`depth=3`** | Reduced rank $k < \mathrm{rank}(\mathfrak{g}_{\text{global}})$, where the $k$ fugacities span a subalgebra $\mathfrak{h}_{\text{manifest}} \subset \mathfrak{g}_{\text{global}}$ along regular, special, or diagonal embeddings. | Matches the restricted adjoint character on $\mathfrak{h}_{\text{manifest}}$ at spin $1$ and checks non-negative character decompositions at higher orders. |
| **`depth=4`** | Unrefined series ($k = 0$) or partial specializations (e.g., via `unrefine_nodes`) below $\mathrm{rank}(\mathfrak{h}_{\text{manifest}})$. | Tests spin-$1$ specializations or dimension-$d_1$ algebras and issues an `MqtoolsWarning` since $\mathbf{y} \mapsto \mathbf{z}$ is not invertible. |

![Global Symmetry Identification Benchmark Quivers](../assets/images/global_symmetry_depth_quivers.png)

### 2.1 Depth 1 and Depth 2 Matching on Unitary Chains

Connected subgraphs of balanced nodes ($e_i = 0$) in a quiver of unitary nodes generate the non-abelian factors of the Coulomb-branch flavor symmetry. Both gauge nodes of $T[\mathrm{SU}(3)]$, `(1)-(2)-[3]`, are balanced. Monopoles of charge $\pm 1$ therefore combine with the two Cartan currents into the eight generators of $\mathfrak{a}_2 = \mathfrak{su}(3)$, which `.identify_algebra(nodes=q_tsu3)` matches at `depth=1` together with $\mathbf{z}(\mathbf{y})$ and $\mathbf{y}(\mathbf{z})$. We next attach an overbalanced node in the chain `1 - 2 - 3([6])`. Its balanced subchain $\mathrm{U}(1) - \mathrm{U}(2)$ couples to a $\mathrm{U}(3)$ node of excess $e_2 = 8 - 6 = 2$, which contributes a topological $\mathfrak{u}(1)$ factor without extra $\Delta = 1$ monopoles, so `depth=2` identifies $\mathfrak{a}_2 \oplus \mathfrak{u}(1)$.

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

### 2.2 Stripping Free Hypermultiplets on Ugly Quivers

On an `Ugly` [`Quiver`](../reference/quiver.md#mqtools.Quiver), monopole operators of conformal dimension $\Delta = 1/2$ saturate the $3\mathrm{d}$ unitarity bound and decouple as $N_{\text{free}}$ free half-hypermultiplets ($N_{\text{free}}/2$ free hypermultiplets), whose symmetric bilinears contaminate the spin-$1$ character unless factored out as

$$
\mathrm{HS}_{\text{ugly}}(t; \mathbf{z}) = \mathrm{PE}\!\left[\chi_{\text{free}}(\mathbf{z})\, t^{1/2}\right] \cdot \mathrm{HS}_{\text{int}}(t; \mathbf{z}) \, , \qquad \mathrm{HWG}_{\text{ugly}}(t; \mathbf{m}) = \mathrm{PE}\!\left[N_{\text{free}}\, t^{1/2}\right] \cdot \mathrm{HWG}_{\text{int}}(t; \mathbf{m}) \, . \tag{4}
$$

We strip $\mathrm{PE}[\chi_{\text{free}}(\mathbf{z})\, t^{1/2}]$ automatically in `.identify_algebra()` before matching (3) on $\mathrm{HS}_{\text{int}}$, and `.to_hwg()` restores the $N_{\text{free}}$ decoupled $t^{1/2}$ generators afterward.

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

## 3. Weyl Character Expansions & Highest Weight Generating Functions

Once [`AlgebraMatch`](../reference/lie_algebras.md#mqtools.AlgebraMatch) fixes an invertible map $\mathbf{z} \mapsto \mathbf{y}$, each $t^k$ coefficient decomposes into Weyl characters $\chi_\Lambda(\mathbf{y})$ with non-negative multiplicities $c_{k,\Lambda}$. Introducing Dynkin-label fugacities $\mathbf{m} = (m_1, \dots, m_r)$ for $\Lambda = (\lambda_1, \dots, \lambda_r)$ collects these multiplicities into an HWG according to

$$
\mathrm{HS}(t; \mathbf{y}) = \sum_{k \ge 0} \left(\sum_{\Lambda} c_{k,\Lambda}\, \chi_\Lambda(\mathbf{y})\right) t^k \quad \Longleftrightarrow \quad \mathrm{HWG}(t; \mathbf{m}) = \sum_{k \ge 0} \left(\sum_{\Lambda} c_{k,\Lambda} \prod_{i=1}^r m_i^{\lambda_i}\right) t^k \, . \tag{5}
$$

### 3.1 Fugacity Rewriting, Character Series & HWG Extraction (`AlgebraMatch`)

The method `.rewrite()` on [`AlgebraMatch`](../reference/lie_algebras.md#mqtools.AlgebraMatch) substitutes $\mathbf{z}(\mathbf{y})$ into the series, while `.decompose()` expands each order into symbolic Weyl characters or a list of [`RepSum`](../reference/lie_algebras.md#mqtools.RepSum) objects. In turn, `.to_hwg()` builds (5). Taking its plethystic logarithm on $T[\mathrm{SU}(3)]$ up to $t^2$ isolates the spin-$1$ and spin-$2$ adjoint generators $m_{1,1} m_{1,2} t + m_{1,1} m_{1,2} t^2$ of $\overline{\mathcal{O}}_{[3]}(\mathfrak{sl}_3)$.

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

### 3.2 Expanding HWGs Back into Refined Hilbert Series (`SeriesResult.to_hs` & `hwg_to_hs`)

We invert (5) with [`hwg_to_hs`](../reference/hilbert_series.md#mqtools.hwg_to_hs) or `hwg.to_hs(...)`, which replace each monomial $\prod_i m_i^{\lambda_i}$ by $\chi_\Lambda(\mathbf{y})$ up to the requested order in $t$. On the minimal nilpotent orbit closure $\overline{\mathcal{O}}_{\text{min}}(D_4)$, realized as the Coulomb branch of $D_4^{(1)}$ from [`affine_dynkin_quiver`](../reference/core.md#mqtools.affine_dynkin_quiver), expanding $(1 - m_{1,2} t)^{-1} = \mathrm{PE}[m_{1,2} t]$ reproduces the refined series term by term.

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

## 4. Quiver Wreathing & Orthosymplectic Flavor Enhancement

### 4.1 Symmetry Folding on Wreathed $E_6^{(1)}$

Wreathing a quiver $Q$ by a diagram subgroup $\Gamma \subseteq \mathrm{Aut}(Q)$ folds the gauge nodes into $k$ orbits, often leaving fewer fugacities than the rank of the preserved symmetry $\mathfrak{g}^\Gamma$. Depth 3 resolves this rank reduction. By restricting candidate adjoint characters along subalgebra embeddings, `.identify_algebra(depth=3)` determines both the full symmetry `m.algebra` and the rank-$k$ subalgebra `m.manifest_algebra` refined by the orbit fugacities. Let us check $E_6^{(1)}$, whose three legs of length two carry $\mathrm{Aut}(E_6^{(1)}) \cong S_3$. At $\Gamma = 1$, all $k = 6$ fugacities refine $\mathfrak{e}_6$ ($\dim = 78$), while folding two legs by $S_2$ gives $\mathfrak{f}_4$ ($\dim = 52$) at full rank $k = 4$; permuting all three legs by $S_3$, however, leaves only $k = 2$ orbit fugacities spanning $\mathfrak{h}_{\text{manifest}} = \mathfrak{a}_2$ inside $\mathfrak{d}_4$ ($\dim = 28$).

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

### 4.2 Discrete $\mathbb{Z}_2$ Grading on Orthosymplectic Quivers

Orthosymplectic quivers without unitary nodes or framing lack continuous topological fugacities, yet gauging the diagonal one-form symmetry $\mathbb{Z}_2^{\text{diag}}$ introduces a discrete fugacity $w$ with $w^2 = 1$. This fugacity induces an involution $\theta \in \mathrm{Aut}(\mathfrak{g}_{\text{global}})$ that splits the flavor algebra into $\mathbb{Z}_2$-even and $\mathbb{Z}_2$-odd subspaces as

$$
\mathfrak{g}_{\text{global}} = \mathfrak{g}_+ \oplus \mathfrak{g}_- \, , \qquad \left.\mathrm{HS}(t; w)\right|_{\text{spin } 1} = d_+ + d_-\, w \, , \tag{6}
$$

where $d_\pm = \dim \mathfrak{g}_\pm$. We test (6) on the orthosymplectic star quiver for $\overline{\mathcal{O}}_{\text{min}}(E_7)$, where a central $\mathrm{SO}(6)$ node couples to two $T_{[1^6]}[\mathrm{SO}(6)]$ legs and one $T_{[3,1^3]}[\mathrm{SO}(6)]$ leg. Passing `orthosymplectic=True` matches the spin-$1$ coefficient $69 + 64 w$ against $\mathbf{133} \to (\mathbf{3}, \mathbf{1})_+ \oplus (\mathbf{1}, \mathbf{66})_+ \oplus (\mathbf{2}, \overline{\mathbf{32}})_-$ to identify $\mathfrak{e}_7$ over its $\mathbb{Z}_2$-even subalgebra $\mathfrak{g}_+ = \mathfrak{a}_1 \oplus \mathfrak{d}_6$.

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
hs_os = q_e7_os.coulomb_hs(order=2, refined="w", double_charge=True)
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

### 4.3 Hybrid $(\mathbf{x}, w)$ Symmetry Disambiguation on Hall--Littlewood-Refined Quivers

From (6), the discrete $\mathbb{Z}_2$ fugacity $w$ leaves two algebras of equal dimension undecided whenever both admit an involution with the same $(d_+, d_-)$ split. Let us inspect Theory 4 ($A_2^{\mathfrak{so}(8)}([3^2, 1^2], [3^2, 1^2])$) of [arXiv:2504.03830](https://arxiv.org/abs/2504.03830) (Section 6 Eq. `(6.2)`). Under $\mathbb{Z}_2$ wreathing, its $w$-graded spin-$1$ character is $5 + 6w$ ($\dim = 11$), which fits both $\mathfrak{su}(2) \oplus \mathfrak{su}(3)$ (`"A1 + A2"`) and $\mathfrak{usp}(4) \oplus \mathfrak{u}(1)$ (`"B2 + U1"`) with $(d_+, d_-) = (5, 6)$.

When `refined=True` keeps the continuous Cartan fugacities $\mathbf{x}$ of recognized $T_\rho[G]$ tails together with $w$ (see [Hall--Littlewood Gluing and Slodowy Slices](21_hall_littlewood_and_slodowy_slices.md)), `.identify_algebra()` matches the joint $(\mathbf{x}, w)$ character in both sectors at once. On $\mathbb{Z}_2$-wreathed Theory 4, the $\mathcal{O}(t)$ coefficient reads

$$
\left.\mathrm{HS}_{\wr\,\mathbb{Z}_2}(t; \mathbf{x}, w)\right|_{\mathcal{O}(t)} = (1 + 2w) + \left(2 + x_{1,1}^2 x_{1,2}^2 + \frac{1}{x_{1,1}^2 x_{1,2}^2} + w\left(x_{1,1}^2 + x_{1,2}^2 + \frac{1}{x_{1,1}^2} + \frac{1}{x_{1,2}^2}\right)\right) \, , \tag{7}
$$

where $(x_{1,1}, x_{1,2})$ refine the folded $T_{[3^2, 1^2]}[\mathrm{SO}(8)]$ legs, $1 + 2w$ forms the $\mathbb{Z}_2$-graded $\mathfrak{su}(2)$ adjoint, and the remaining $4 + 4w$ weights fill out $\mathfrak{su}(3)$ over $\mathfrak{su}(2) \oplus \mathfrak{u}(1)$. From (7), `.identify_algebra(return_all=True)` rules out `"B2 + U1"` and selects `"A1 + A2"` (while the unwreathed quiver gives `"A2 + A2"` over `"A1 + A1 + U1 + U1"`).

```python
import mqtools as mq

q_th4 = mq.Quiver(
    ["SO(2)", "USp(4)", "SO(8)", "USp(4)", "SO(2)", "USp(6)"],
    [(0, 1), (1, 2), (2, 3), (3, 4), (2, 5), (5, 5, (1, 1, "antisymmetric"))],
)
m_unw = q_th4.coulomb_hs(order=2, refined=True).identify_algebra()
hs_wr_w = q_th4.wreathed_hs("Z2", order=2, refined="w")
cands_w = sorted(
    {m.algebra for m in hs_wr_w.identify_algebra(return_all=True)}
    & {"A1 + A2", "B2 + U1"}
)
hs_wr_xw = q_th4.wreathed_hs("Z2", order=2, refined=True)
cands_xw = [m.algebra for m in hs_wr_xw.identify_algebra(return_all=True)]
print("Unwreathed Theory 4 :", m_unw.algebra, "| manifest:", m_unw.manifest_algebra)
print("Z2 w-only candidates:", hs_wr_w[1], "->", cands_w)
print("Z2 (x, w) resolved  :", cands_xw)
```

```text
Unwreathed Theory 4 : A2 + A2 | manifest: A1 + A1 + U1 + U1
Z2 w-only candidates: 6*w + 5 -> ['A1 + A2', 'B2 + U1']
Z2 (x, w) resolved  : ['A1 + A2']
```
