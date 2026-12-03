# 08. Lie Algebras, Root Systems & Representations

In this guide, we introduce the Lie algebra and representation routines in `mqtools`, following [`tutorials/08_lie_algebras_root_systems_and_representations.py`](https://github.com/alexmininno/mqtools/blob/main/tutorials/08_lie_algebras_root_systems_and_representations.py). In particular, we review the Cartan--Killing classification, Bourbaki and Slansky node conventions, root and weight lattices, and the Weyl dimension and Casimir formulas. We then compute Freudenthal weight multiplicities and decompose tensor products using the Brauer--Klimyk formula.

---

## 1. Cartan--Killing Classification & Physics Aliases

### 1.1 Canonicalizing Physics Group & Algebra Identifiers

Every finite-dimensional simple complex Lie algebra $\mathfrak{g}$ belongs either to one of the four classical families ($A_r, B_r, C_r, D_r$) or to one of the five exceptional algebras ($E_6, E_7, E_8, F_4, G_2$). The function [`canonicalize_algebra`](../reference/lie_algebras.md#mqtools.canonicalize_algebra) maps physics group names for $\mathrm{SU}(N)$, $\mathrm{SO}(N)$, $\mathrm{USp}(2N)$, and $\mathrm{Sp}(2N)$, as well as direct sums joined by `"+"` or `"x"`, to standard Cartan--Killing labels. At low rank, it normalizes the coincidences $B_1 \cong C_1 \cong A_1$, $D_1 \cong \mathfrak{so}(2) \to \mathrm{U}_1$, and $\mathrm{SU}(1), \mathrm{SO}(1) \to A_0$, while preserving $C_2$, $D_2 \cong \mathfrak{so}(4)$, and $D_3 \cong \mathfrak{so}(6)$.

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

Let us now consider the inverse problem of reading off candidate global symmetries $\mathfrak{g}_{\text{global}}$ from the spin-$1$ coefficient of an unrefined [`SeriesResult`](../reference/series_result.md#mqtools.SeriesResult). Given a target dimension, [`find_lie_algebras_by_dimension`](../reference/lie_algebras.md#mqtools.find_lie_algebras_by_dimension) lists all matching simple algebras when `max_factors=1` and includes semisimple direct sums for `max_factors >= 2`.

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

For any simple or semisimple Lie algebra, [`RootSpace`](../reference/lie_algebras.md#mqtools.RootSpace) stores the Cartan matrix $A_{ij} = \langle \alpha_i, \alpha_j^\vee \rangle$, its floating-point inverse `cartan_matrix_inv`, and the set of positive roots $\Phi^+$. It also records the integer symmetrizing diagonal `D_int`, which defines the rational quadratic form $G = A^{-1} D_{\text{int}}$ used on [`Representation`](../reference/lie_algebras.md#mqtools.Representation).

### 2.1 `RootSpace` Cartan Data & Bourbaki vs. Slansky Numbering

By default, `mqtools` orders simple roots according to the Bourbaki convention (`slansky=False`). When comparing with particle-physics tables (*Physics Reports* **79**, 1981), one can either pass `slansky=True` or convert Dynkin labels on $E_6$, $E_7$, $E_8$, and $G_2$ using [`dynkin_bourbaki_to_slansky`](../reference/lie_algebras.md#mqtools.dynkin_bourbaki_to_slansky) and [`dynkin_slansky_to_bourbaki`](../reference/lie_algebras.md#mqtools.dynkin_slansky_to_bourbaki).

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

For an untwisted or twisted affine Kac--Moody algebra $\mathfrak{g}^{(\ell)}$, [`kac_marks`](../reference/lie_algebras.md#mqtools.kac_marks) returns the Kac labels $(a_0, a_1, \dots, a_r)$ satisfying $\sum_{i=0}^r a_i A_{ij}^{(\ell)} = 0$. Passing `dual=True` instead gives the dual Kac comarks $(a_0^\vee, a_1^\vee, \dots, a_r^\vee)$, so that the Coxeter and dual Coxeter numbers read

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

Finite and affine Dynkin diagrams can be drawn with [`plot_dynkin`](../reference/lie_algebras.md#mqtools.plot_dynkin) and [`plot_dynkins`](../reference/lie_algebras.md#mqtools.plot_dynkins), which display Bourbaki or Slansky node indices, highest-weight labels, or Kac marks.

![Finite and Affine Dynkin Diagrams](../assets/images/finite_and_affine_dynkin_diagrams.png)

---

## 3. Irreducible Representations & Algebraic Invariants

Let us consider an irreducible representation $V(\Lambda)$ labeled by a highest weight $\Lambda = \sum_{i=1}^r \lambda_i \omega_i$ with $\lambda_i \in \mathbb{Z}_{\ge 0}$. In `mqtools`, we construct $V(\Lambda)$ through [`Representation`](../reference/lie_algebras.md#mqtools.Representation) or [`irrep`](../reference/lie_algebras.md#mqtools.irrep) from a tuple of Dynkin labels, an integer dimension, or a physics string such as `"27"` or `"27*"`.

### 3.1 Weyl Dimension & Quadratic Casimir Invariants

Given an instance of [`Representation`](../reference/lie_algebras.md#mqtools.Representation) or [`HighestWeight`](../reference/lie_algebras.md#mqtools.HighestWeight), [`weyl_dimension`](../reference/lie_algebras.md#mqtools.weyl_dimension) and [`casimir_invariant`](../reference/lie_algebras.md#mqtools.casimir_invariant) compute the dimension and quadratic Casimir invariant, which are given by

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

The function [`index_of`](../reference/lie_algebras.md#mqtools.index_of) computes the integer Dynkin index normalized so that $(\alpha_{\text{long}}, \alpha_{\text{long}}) = 2$ and $l(\text{adj}) = 2h^\vee(\mathfrak{g})$. Together with [`frobenius_schur_indicator`](../reference/lie_algebras.md#mqtools.frobenius_schur_indicator), which distinguishes orthogonal ($\mathrm{FS} = +1$), pseudoreal ($\mathrm{FS} = -1$), and complex ($\mathrm{FS} = 0$) representations, these invariants take the form

$$
l(\Lambda) = 2T(\Lambda) = \frac{2\dim V(\Lambda)}{r_{\mathfrak{g}}\,\dim \mathfrak{g}} C_2(\Lambda) \in \mathbb{Z}_{\ge 0} \, , \qquad \mathrm{FS}(\Lambda) = \begin{cases} 0, & \overline{\Lambda} \neq \Lambda, \\ (-1)^{\langle \Lambda, 2\rho^\vee \rangle}, & \overline{\Lambda} = \Lambda \end{cases} \, , \tag{3}
$$

where $r_{\mathfrak{g}} = \max_i (D_{\text{int}})_i \in \{1, 2, 3\}$ is the lacing ratio of $\mathfrak{g}$ and $2\rho^\vee = A^{-1}\mathbf{2}$ in Bourbaki coordinates. On a semisimple algebra $\mathfrak{g} = \bigoplus_a \mathfrak{g}_a$, `index_of` sums $l_{\mathfrak{g}_a}(V_a)\prod_{b \neq a}\dim V_b$, whereas setting `per_factor=True` returns the tuple of indices for each simple ideal.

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

For an irreducible representation $V(\Lambda)$ of highest weight $\Lambda$, the weight system $\Pi(\Lambda)$ splits into disjoint Weyl orbits generated from weights $\mu \preceq \Lambda$ in the fundamental chamber. Their multiplicities $m_\Lambda(\mu) = \dim V(\Lambda)_\mu$ satisfy Freudenthal's recursion formula

$$
\bigl((\Lambda + \rho, \Lambda + \rho) - (\mu + \rho, \mu + \rho)\bigr) m_\Lambda(\mu) = 2 \sum_{\alpha \in \Phi^+} \sum_{k \ge 1} (\mu + k\alpha, \alpha)\, m_\Lambda(\mu + k\alpha) \, . \tag{4}
$$

### 4.1 Dominant Weight Multiplicities & Orbit Sizes

Let us check this decomposition on the $14$-dimensional adjoint representation of $G_2$. Summing the Weyl orbit sizes weighted by the Freudenthal multiplicities gives $6 \times 1 + 6 \times 1 + 1 \times 2 = 14$, which accounts for the $6$ long roots, $6$ short roots, and $r = 2$ Cartan generators of $\mathfrak{g}_2$.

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

To inspect individual orbits, [`orbit`](../reference/lie_algebras.md#mqtools.orbit) generates the full Weyl orbit $\mathcal{W} \cdot \mu$ of any weight vector. In addition, `rep.reflect_to_dominant` maps an arbitrary weight back into the chamber $\lambda_i \ge 0$, while `rep.generate_full_weight_system()` lists all `(weight, multiplicity)` pairs of $V(\Lambda)$.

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

One can visualize root systems and Freudenthal weight diagrams in 2D Euclidean coordinates or in the Steinberg Coxeter plane using [`plot_roots`](../reference/lie_algebras.md#mqtools.plot_roots) and [`plot_weights`](../reference/lie_algebras.md#mqtools.plot_weights).

![G2 and E8 Root and Weight Systems](../assets/images/g2_e8_root_and_weight_systems.png)

---

## 5. Tensor Products & `RepSum` Algebra

### 5.1 Brauer--Klimyk Tensor Products (`*` & `decompose_product`)

Tensor products of irreducible representations decompose into irreducible summands as

$$
V(\Lambda_1) \otimes V(\Lambda_2) = \bigoplus_\mu N_{\Lambda_1 \Lambda_2}^\mu V(\mu) \, , \tag{5}
$$

where $N_{\Lambda_1 \Lambda_2}^\mu$ denote the tensor-product multiplicities. Both [`decompose_product`](../reference/lie_algebras.md#mqtools.decompose_product) and the `*` operator on [`Representation`](../reference/lie_algebras.md#mqtools.Representation) and [`RepSum`](../reference/lie_algebras.md#mqtools.RepSum) compute these multiplicities from the Brauer--Klimyk formula; for instance, in $E_6$ we obtain $\mathbf{27} \otimes \mathbf{27} = \mathbf{351}' \oplus \mathbf{351} \oplus \overline{\mathbf{27}}$ of total dimension $729$.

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

The class [`RepSum`](../reference/lie_algebras.md#mqtools.RepSum) represents formal integer linear combinations of representations under direct-sum addition, virtual subtraction, and iterated tensor products. On any combination, `.conjugate` takes the dual representation, `.to_latex()` formats the Dynkin sum in LaTeX, and `.character()` returns the Weyl character as a [`SeriesResult`](../reference/series_result.md#mqtools.SeriesResult).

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
