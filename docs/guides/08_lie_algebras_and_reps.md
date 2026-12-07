# 08. Lie Algebras, Root Systems & Representations

In this guide, we introduce the Lie algebra and representation-theory routines in `mqtools`, following [`tutorials/08_lie_algebras_root_systems_and_representations.py`](https://github.com/alexmininno/mqtools/blob/main/tutorials/08_lie_algebras_root_systems_and_representations.py) from finite and affine root systems up to tensor-product decompositions. We begin with Cartan--Killing labels and Dynkin node conventions. Later sections compute Weyl dimensions and quadratic Casimir invariants on irreducible modules, followed by recursive Freudenthal weight multiplicities and Brauer--Klimyk tensor products on [`RepSum`](../reference/lie_algebras.md#mqtools.RepSum) formal combinations.

---

## 1. Cartan--Killing Classification & Physics Aliases

### 1.1 Canonicalizing Physics Group & Algebra Identifiers

Every finite-dimensional simple complex Lie algebra $\mathfrak{g}$ belongs either to one of the four classical infinite series ($A_r$ through $D_r$) or to the five exceptional algebras ($E_6, E_7, E_8, F_4, G_2$). In the gauge-theory literature, authors often label algebras by compact Lie group names instead. [`canonicalize_algebra`](../reference/lie_algebras.md#mqtools.canonicalize_algebra) translates unitary $\mathrm{SU}(N)$ and orthosymplectic $\mathrm{SO}(N)$ or $\mathrm{USp}(2N)/\mathrm{Sp}(2N)$ strings into standard Cartan--Killing symbols, while also parsing semisimple direct sums of simple factors joined by `"+"` or `"x"` separators. At low rank, accidental isomorphisms require a fixed convention. We normalize $B_1 \cong C_1$ to $A_1$ and map the abelian generator $\mathfrak{so}(2) \cong D_1$ onto $\mathrm{U}_1$, whereas trivial rank-zero factors ($\mathrm{SU}(1)$ or $\mathrm{SO}(1)$) reduce to $A_0$ so that direct-sum decompositions stay unambiguous. Distinct classical algebras above rank one remain unmerged. Thus $C_2$ is kept separate from $B_2$ for convention tracking, while $D_2 \cong \mathfrak{so}(4)$ and $D_3 \cong \mathfrak{so}(6)$ keep their orthogonal $D$-series labels.

```python
import mqtools as mq

for alias in [
    "SU(5)",
    "SO(7)",
    "USp(6)",
    "Sp(6)",
    "SO(10)",
    "SO(4)",
    "E6",
    "G2",
]:
    canon = mq.canonicalize_algebra(alias)
    print(
        f"{alias:6s} -> {canon:3s} | rank = {mq.rank_of(canon)}, dim = {mq.dim_of(canon):2d}"
    )
```

```text
SU(5)  -> A4  | rank = 4, dim = 24
SO(7)  -> B3  | rank = 3, dim = 21
USp(6) -> C3  | rank = 3, dim = 21
Sp(6)  -> C3  | rank = 3, dim = 21
SO(10) -> D5  | rank = 5, dim = 45
SO(4)  -> D2  | rank = 2, dim =  6
E6     -> E6  | rank = 6, dim = 78
G2     -> G2  | rank = 2, dim = 14
```

### 1.2 Inverting Adjoint Dimensions (`find_lie_algebras_by_dimension`)

We can also invert the spin-one adjoint dimension read off from an unrefined [`SeriesResult`](../reference/series_result.md#mqtools.SeriesResult) using [`find_lie_algebras_by_dimension`](../reference/lie_algebras.md#mqtools.find_lie_algebras_by_dimension), which lists matching simple Lie algebras when `max_factors=1` and includes semisimple direct sums whenever `max_factors >= 2`.

```python
import mqtools as mq

print(
    "Simple candidates for dim = 78:    ",
    mq.find_lie_algebras_by_dimension(78, max_factors=1),
)
print(
    "Semisimple candidates for dim = 21:",
    mq.find_lie_algebras_by_dimension(21, max_factors=3),
)
```

```text
Simple candidates for dim = 78:     ['B6', 'C6', 'E6']
Semisimple candidates for dim = 21: ['B3', 'C3', 'A1 + A1 + A3', 'A1 + A2 + B2']
```

---

## 2. Root Systems, Cartan Matrices & Dynkin Conventions

[`RootSpace`](../reference/lie_algebras.md#mqtools.RootSpace) stores the Cartan matrix $A_{ij} = \langle \alpha_i, \alpha_j^\vee \rangle$ together with its inverse `cartan_matrix_inv` and the positive root set $\Phi^+$, while recording the integer symmetrizing diagonal `D_int` that defines the rational inner-product matrix $G = A^{-1} D_{\text{int}}$ on [`Representation`](../reference/lie_algebras.md#mqtools.Representation).

### 2.1 `RootSpace` Cartan Data & Bourbaki vs. Slansky Numbering

By default, `mqtools` numbers simple roots according to the Bourbaki ordering (`slansky=False`). When comparing representation tables against particle-physics conventions (*Physics Reports* **79**, 1981), one can either pass `slansky=True` at construction time or permute Dynkin weight tuples on $G_2$ and $E_6, E_7, E_8$ through [`dynkin_bourbaki_to_slansky`](../reference/lie_algebras.md#mqtools.dynkin_bourbaki_to_slansky). [`dynkin_slansky_to_bourbaki`](../reference/lie_algebras.md#mqtools.dynkin_slansky_to_bourbaki) performs the inverse node permutation back to Bourbaki coordinates.

```python
import mqtools as mq

rs_e6 = mq.RootSpace("E6")
w_bourbaki = rs_e6.highest_root
w_slansky = mq.dynkin_bourbaki_to_slansky("E6", w_bourbaki)
print(
    "E6 positive roots:",
    len(rs_e6.positive_roots),
    "| Bourbaki adj:",
    w_bourbaki,
)
print(
    "E6 Slansky adj:   ",
    w_slansky,
    "| round-trip:",
    mq.dynkin_slansky_to_bourbaki("E6", w_slansky),
)
```

```text
E6 positive roots: 36 | Bourbaki adj: (0, 1, 0, 0, 0, 0)
E6 Slansky adj:    (0, 0, 0, 0, 0, 1) | round-trip: (0, 1, 0, 0, 0, 0)
```

### 2.2 Affine Kac Marks, Dual Comarks & Coxeter Numbers

Affine Kac--Moody algebras $\mathfrak{g}^{(\ell)}$ are characterized by null-vector labels. [`kac_marks`](../reference/lie_algebras.md#mqtools.kac_marks) computes $(a_0, \dots, a_r)$ satisfying $\sum_{i=0}^r a_i A_{ij}^{(\ell)} = 0$ (or the dual comarks $(a_0^\vee, \dots, a_r^\vee)$ when `dual=True`), giving the Coxeter and dual Coxeter numbers

$$
h = \sum_{i=0}^r a_i \, , \qquad h^\vee = \sum_{i=0}^r a_i^\vee \, . \tag{1}
$$

```python
import mqtools as mq

for alg in ["E6", "F4", "G2"]:
    marks = mq.kac_marks(alg)
    comarks = mq.kac_marks(alg, dual=True)
    print(
        f"{alg}^(1): h = {mq.coxeter_number(alg):2d}, "
        f"h^v = {mq.dual_coxeter_number(alg):2d} | marks = {marks}, comarks = {comarks}"
    )
```

```text
E6^(1): h = 12, h^v = 12 | marks = (1, 1, 2, 2, 3, 2, 1), comarks = (1, 1, 2, 2, 3, 2, 1)
F4^(1): h = 12, h^v =  9 | marks = (1, 2, 3, 4, 2), comarks = (1, 2, 3, 2, 1)
G2^(1): h =  6, h^v =  4 | marks = (1, 3, 2), comarks = (1, 1, 2)
```

We draw finite and affine Dynkin diagrams with [`plot_dynkin`](../reference/lie_algebras.md#mqtools.plot_dynkin) and [`plot_dynkins`](../reference/lie_algebras.md#mqtools.plot_dynkins), choosing between node index labels (in Bourbaki or Slansky numbering) and highest-weight or Kac-mark annotations above every vertex.

![Finite and Affine Dynkin Diagrams](../assets/images/finite_and_affine_dynkin_diagrams.png)

---

## 3. Irreducible Representations & Algebraic Invariants

An irreducible representation $V(\Lambda)$ of highest weight $\Lambda = \sum_{i=1}^r \lambda_i \omega_i$ ($\lambda_i \in \mathbb{Z}_{\ge 0}$) is constructed through [`Representation`](../reference/lie_algebras.md#mqtools.Representation) or [`irrep`](../reference/lie_algebras.md#mqtools.irrep) either from an integer tuple of Dynkin labels or from a physics dimension string such as `"27"` or `"27*"`.

### 3.1 Weyl Dimension & Quadratic Casimir Invariants

Let us recall the two basic representation invariants. On any [`Representation`](../reference/lie_algebras.md#mqtools.Representation) or [`HighestWeight`](../reference/lie_algebras.md#mqtools.HighestWeight), [`weyl_dimension`](../reference/lie_algebras.md#mqtools.weyl_dimension) and [`casimir_invariant`](../reference/lie_algebras.md#mqtools.casimir_invariant) compute the dimension and quadratic Casimir eigenvalue

$$
\dim V(\Lambda) = \prod_{\alpha \in \Phi^+} \frac{(\Lambda + \rho, \alpha)}{(\rho, \alpha)} \, , \qquad C_2(\Lambda) = \frac{1}{2}(\Lambda, \Lambda + 2\rho) \, , \qquad \rho = \frac{1}{2} \sum_{\alpha \in \Phi^+} \alpha = (1, 1, \dots, 1) \, , \tag{2}
$$

where the Cartan metric $G = A^{-1} D_{\text{int}}$ is normalized so that short roots satisfy $(\alpha_{\text{short}}, \alpha_{\text{short}}) = 2$.

```python
import mqtools as mq

for spec in ["27", "27*", "78"]:
    r = mq.irrep("E6", spec)
    print(
        f"name={r.name:13s} | hw={tuple(r.highest_weight)} | dim={r.dim:2d} | "
        f"C2={str(r.casimir):4s} | index={r.index:2d}"
    )
```

```text
name=27            | hw=(1, 0, 0, 0, 0, 0) | dim=27 | C2=26/3 | index= 6
name=\overline{27} | hw=(0, 0, 0, 0, 0, 1) | dim=27 | C2=26/3 | index= 6
name=78            | hw=(0, 1, 0, 0, 0, 0) | dim=78 | C2=12   | index=24
```

### 3.2 Dynkin Indices & Frobenius--Schur Reality Indicators

[`index_of`](../reference/lie_algebras.md#mqtools.index_of) normalizes the integer Dynkin index so that $(\alpha_{\text{long}}, \alpha_{\text{long}}) = 2$, which fixes $l(\text{adj}) = 2h^\vee(\mathfrak{g})$ on the adjoint representation. Paired with [`frobenius_schur_indicator`](../reference/lie_algebras.md#mqtools.frobenius_schur_indicator), which separates self-conjugate orthogonal ($\mathrm{FS} = +1$) or pseudoreal ($\mathrm{FS} = -1$) modules from complex ones ($\mathrm{FS} = 0$), the two invariants read

$$
l(\Lambda) = 2T(\Lambda) = \frac{2\dim V(\Lambda)}{r_{\mathfrak{g}}\,\dim \mathfrak{g}} C_2(\Lambda) \in \mathbb{Z}_{\ge 0} \, , \qquad \mathrm{FS}(\Lambda) = \begin{cases} 0, & \overline{\Lambda} \neq \Lambda, \\ (-1)^{\langle \Lambda, 2\rho^\vee \rangle}, & \overline{\Lambda} = \Lambda \end{cases} \, , \tag{3}
$$

where $r_{\mathfrak{g}} = \max_i (D_{\text{int}})_i \in \{1, 2, 3\}$ denotes the lacing ratio of $\mathfrak{g}$ and $2\rho^\vee = A^{-1}\mathbf{2}$ in Bourbaki coordinates. Semisimple direct sums $\mathfrak{g} = \bigoplus_a \mathfrak{g}_a$ combine indices over simple ideals. By default, `index_of` returns the total embedding sum $\sum_a l_{\mathfrak{g}_a}(V_a)\prod_{b \neq a}\dim V_b$ weighted by spectator factor dimensions, whereas passing `per_factor=True` returns the separate tuple of Dynkin indices for each simple ideal.

```python
import mqtools as mq

for alg, spec in [("E6", "78"), ("E7", "56"), ("E6", "27")]:
    r = mq.irrep(alg, spec)
    fs = mq.frobenius_schur_indicator(r)
    print(
        f"{alg}({r.name:2s}) | dim={r.dim:2d} | 2*h^v={2 * mq.dual_coxeter_number(alg):2d} | "
        f"index={mq.index_of(r):2d} | FS={fs:+d} | real={r.is_real}"
    )
```

```text
E6(78) | dim=78 | 2*h^v=24 | index=24 | FS=+1 | real=True
E7(56) | dim=56 | 2*h^v=36 | index=12 | FS=-1 | real=True
E6(27) | dim=27 | 2*h^v=24 | index= 6 | FS=+0 | real=False
```

---

## 4. Weyl Orbits & Freudenthal Weight Multiplicities

The weight system $\Pi(\Lambda)$ of $V(\Lambda)$ decomposes into disjoint Weyl orbits of dominant weights $\mu \preceq \Lambda$, whose multiplicities $m_\Lambda(\mu) = \dim V(\Lambda)_\mu$ are determined recursively by Freudenthal's formula

$$
\bigl((\Lambda + \rho, \Lambda + \rho) - (\mu + \rho, \mu + \rho)\bigr) m_\Lambda(\mu) = 2 \sum_{\alpha \in \Phi^+} \sum_{k \ge 1} (\mu + k\alpha, \alpha)\, m_\Lambda(\mu + k\alpha) \, . \tag{4}
$$

### 4.1 Dominant Weight Multiplicities & Orbit Sizes

Let us check (4) on the fourteen-dimensional adjoint representation of $G_2$. Weighting each Weyl orbit size in the chamber by its Freudenthal multiplicity gives $6 \times 1 + 6 \times 1 + 1 \times 2 = 14$, accounting for the six long and six short roots together with the two Cartan generators of $\mathfrak{g}_2$.

```python
import mqtools as mq

rep_g2_14 = mq.irrep("G2", "14")
for mu in rep_g2_14.dominant_weights:
    mult = rep_g2_14.weights[tuple(mu)]
    orb_sz = rep_g2_14.root_space.dim_orbit(mu)
    print(f"mu = {tuple(mu)} | mult = {mult} | orbit size = {orb_sz}")
```

```text
mu = (0, 1) | mult = 1 | orbit size = 6
mu = (1, 0) | mult = 1 | orbit size = 6
mu = (0, 0) | mult = 2 | orbit size = 1
```

### 4.2 Full Weyl Orbits & Dominant Chamber Reflection

We generate the complete Weyl orbit $\mathcal{W} \cdot \mu$ of any weight vector $\mu$ with [`orbit`](../reference/lie_algebras.md#mqtools.orbit), starting from an arbitrary point in the weight lattice. Non-trivial stabilizers along chamber walls shorten the orbit. On $G_2$, for instance, the short-root highest weight $(1, 0)$ of the seven-dimensional fundamental module forms a hexagonal Weyl orbit of six non-zero weights surrounding the zero weight $(0, 0)$ at the origin of the Cartan plane. Conversely, `rep.reflect_to_dominant` reflects any weight vector back into the fundamental chamber $\lambda_i \ge 0$ by elementary simple-root reflections. In order to inspect every state of $V(\Lambda)$ together with its weight-space degeneracy, `rep.generate_full_weight_system()` expands all chamber orbits into a flat list of `(weight, multiplicity)` pairs. Here, the expansion recovers all seven states of the fundamental module. Interior highest weights with positive Dynkin labels produce full orbits of size $\lvert \mathcal{W} \rvert$ instead.

```python
import mqtools as mq

rep_g2_7 = mq.irrep("G2", "7")
orb_10 = mq.orbit("G2", (1, 0))
dom = rep_g2_7.reflect_to_dominant((-2, 1))
print("G2 (1, 0) Weyl orbit:", orb_10)
print(
    "Reflect (-2, 1) to dominant:",
    dom,
    "| full weights count:",
    len(rep_g2_7.generate_full_weight_system()),
)
```

```text
G2 (1, 0) Weyl orbit: [(2, -1), (1, 0), (1, -1), (-1, 1), (-1, 0), (-2, 1)]
Reflect (-2, 1) to dominant: (1, 0) | full weights count: 7
```

[`plot_roots`](../reference/lie_algebras.md#mqtools.plot_roots) and [`plot_weights`](../reference/lie_algebras.md#mqtools.plot_weights) project root systems and Freudenthal weight diagrams onto two-dimensional Euclidean coordinate planes or onto the symmetric Steinberg Coxeter plane for higher-rank exceptional algebras.

![G2 and E8 Root and Weight Systems](../assets/images/g2_e8_root_and_weight_systems.png)

---

## 5. Tensor Products & `RepSum` Algebra

### 5.1 Brauer--Klimyk Tensor Products (`*` & `decompose_product`)

Tensor products of irreducible representations decompose into irreducible summands as

$$
V(\Lambda_1) \otimes V(\Lambda_2) = \bigoplus_\mu N_{\Lambda_1 \Lambda_2}^\mu V(\mu) \, , \tag{5}
$$

where $N_{\Lambda_1 \Lambda_2}^\mu \in \mathbb{Z}_{\ge 0}$ denote the Clebsch--Gordan multiplicities. Both [`decompose_product`](../reference/lie_algebras.md#mqtools.decompose_product) and the `*` operator on [`Representation`](../reference/lie_algebras.md#mqtools.Representation) or [`RepSum`](../reference/lie_algebras.md#mqtools.RepSum) compute $N_{\Lambda_1 \Lambda_2}^\mu$ from the Brauer--Klimyk character identity, giving $\mathbf{27} \otimes \mathbf{27} = \mathbf{351}' \oplus \mathbf{351} \oplus \overline{\mathbf{27}}$ ($\dim = 729$) in $E_6$.

```python
import mqtools as mq

rep_27 = mq.irrep("E6", "27")
rep_27_bar = mq.irrep("E6", "27*")
prod_1 = rep_27 * rep_27
prod_2 = rep_27 * rep_27_bar
print("27 x 27 (Dynkin):", prod_1)
print("27 x 27 (names): ", prod_1.by_name, "| dim =", prod_1.dim)
print("27 x 27* (names):", prod_2.by_name, "| dim =", prod_2.dim)
```

```text
27 x 27 (Dynkin): 1*(2, 0, 0, 0, 0, 0) + 1*(0, 0, 1, 0, 0, 0) + 1*(0, 0, 0, 0, 0, 1)
27 x 27 (names):  {"351'": 1, '\\overline{27}': 1, '351': 1} | dim = 729
27 x 27* (names): {'1': 1, '650': 1, '78': 1} | dim = 729
```

### 5.2 Direct Sums, Conjugation & Character Export on `RepSum`

[`RepSum`](../reference/lie_algebras.md#mqtools.RepSum) represents formal integer linear combinations of highest-weight modules closed under direct-sum addition and virtual subtraction as well as iterated Brauer--Klimyk tensor products. We can inspect its export helpers on $\mathfrak{su}(3)$. On any combination, `.conjugate` applies charge conjugation to every irreducible summand in the dictionary, whereas `.to_latex()` formats the direct sum in LaTeX notation with bold dimension labels and Dynkin weight tuples. Meanwhile, `.character()` computes the multi-fugacity Weyl character as a [`SeriesResult`](../reference/series_result.md#mqtools.SeriesResult) Laurent polynomial.

```python
import mqtools as mq

r_3 = mq.irrep("A2", [1, 0])
prod_33 = r_3 * r_3
sym_plus_conj = prod_33 + prod_33.conjugate
diff_anti = prod_33 - mq.RepSum("A2", {(2, 0): 1})
print(
    "(3 x 3) + conj (names):",
    sym_plus_conj.by_name,
    "| LaTeX:",
    prod_33.to_latex(),
)
print(
    "(3 x 3) - 6    (names):",
    diff_anti.by_name,
    "| char(1) =",
    diff_anti.character().unrefine(),
)
```

```text
(3 x 3) + conj (names): {'6': 1, '\\overline{3}': 1, '\\overline{6}': 1, '3': 1} | LaTeX: \mathbf{6}\,(2, 0) \oplus \mathbf{\overline{3}}\,(0, 1)
(3 x 3) - 6    (names): {'\\overline{3}': 1} | char(1) = 3
```
