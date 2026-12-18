# 08. Lie Algebras, Root Systems & Representations

Analyzing the chiral ring of a $3\mathrm{d}\ \mathcal{N}=4$ quiver requires root and weight lattices for Weyl-character decompositions, together with Dynkin marks and tensor-product rules that do not force a fixed root numbering. In this guide, we introduce these routines in `mqtools` following [`tutorials/08_lie_algebras_root_systems_and_representations.py`](https://github.com/alexmininno/mqtools/blob/main/tutorials/08_lie_algebras_root_systems_and_representations.py).

---

## 1. Cartan--Killing Labels & Adjoint Dimensions

### 1.1 Standardizing Group and Algebra Labels

[`canonicalize_algebra`](../reference/lie_algebras.md#mqtools.canonicalize_algebra) translates group labels for $\mathrm{SU}(N)$, $\mathrm{SO}(N)$, and $\mathrm{USp}(2r) \equiv \mathrm{Sp}(r)$ (including `"Sp(2r)"` notation) into Cartan--Killing symbols, while splitting direct sums joined by `+` or $\times$ separators. Low-rank isomorphisms require a fixed convention. We map $B_1 \cong C_1$ to $A_1$ and $\mathfrak{so}(2) \cong D_1$ to $\mathrm{U}_1$, whereas trivial factors such as $\mathrm{SU}(1)$ or $\mathrm{SO}(1)$ reduce to $A_0$ so that direct-sum decompositions stay unambiguous. $B_2$ and $C_2$, by contrast, remain separate above rank one, while $D_2 \cong \mathfrak{so}(4)$ and $D_3 \cong \mathfrak{so}(6)$ keep their $D$-series labels, and [`rank_of`](../reference/lie_algebras.md#mqtools.rank_of) together with [`dim_of`](../reference/lie_algebras.md#mqtools.dim_of) then gives the rank and dimension of any simple or semisimple label.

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

### 1.2 Finding Lie Algebras by Dimension (`find_lie_algebras_by_dimension`)

Conversely, [`find_lie_algebras_by_dimension`](../reference/lie_algebras.md#mqtools.find_lie_algebras_by_dimension) lists all simple Lie algebras of a given dimension when `max_factors=1` and includes semisimple direct sums when `max_factors >= 2`, which allows us to match the spin-$1$ coefficient of an unrefined [`SeriesResult`](../reference/series_result.md#mqtools.SeriesResult).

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

[`RootSpace`](../reference/lie_algebras.md#mqtools.RootSpace) builds the Cartan matrix $A_{ij} = \langle \alpha_i, \alpha_j^\vee \rangle$ of a semisimple or reductive Lie algebra $\mathfrak{g}$ of rank $r$, together with its inverse `cartan_matrix_inv`, the positive roots $\Phi^+$, and the symmetrizing diagonal `D_int` that fixes the weight-space metric $G = A^{-1} D_{\text{int}}$.

### 2.1 Bourbaki and Slansky Node Orderings

`mqtools` orders simple roots according to Bourbaki unless `slansky=True` is passed. Both conventions agree on every classical series and on $F_4$. On $G_2$, however, Slansky swaps the short and long roots, while on $E_r$ ($r \in \{6, 7, 8\}$) Bourbaki labels the main chain $(1, 3, 4, \dots, r)$ with node $2$ attached to node $4$, whereas Slansky numbers the chain $(1, 2, \dots, r-1)$ and attaches node $r$ to node $3$. We convert Dynkin-label vectors between the two orderings with [`dynkin_bourbaki_to_slansky`](../reference/lie_algebras.md#mqtools.dynkin_bourbaki_to_slansky) and its inverse [`dynkin_slansky_to_bourbaki`](../reference/lie_algebras.md#mqtools.dynkin_slansky_to_bourbaki).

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

### 2.2 Affine Kac Marks, Comarks & Coxeter Numbers

[`kac_marks`](../reference/lie_algebras.md#mqtools.kac_marks) computes the null vector $(a_0, \dots, a_r)$ of an affine Kac--Moody algebra $\mathfrak{g}^{(\ell)}$ satisfying $\sum_{i=0}^r a_i A_{ij}^{(\ell)} = 0$ (or the dual comarks $(a_0^\vee, \dots, a_r^\vee)$ when `dual=True`), so that [`coxeter_number`](../reference/lie_algebras.md#mqtools.coxeter_number) and [`dual_coxeter_number`](../reference/lie_algebras.md#mqtools.dual_coxeter_number) give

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

[`plot_dynkin`](../reference/lie_algebras.md#mqtools.plot_dynkin) and [`plot_dynkins`](../reference/lie_algebras.md#mqtools.plot_dynkins) draw both finite and affine diagrams, showing either node indices or highest-weight and Kac-mark labels above each vertex.

![Finite and Affine Dynkin Diagrams](../assets/images/finite_and_affine_dynkin_diagrams.png)

---

## 3. Irreducible Representations & Casimir Invariants

An irreducible representation $V(\Lambda)$ of highest weight $\Lambda = \sum_{i=1}^r \lambda_i \omega_i$ ($\lambda_i \in \mathbb{Z}_{\ge 0}$) is constructed with [`Representation`](../reference/lie_algebras.md#mqtools.Representation) or [`irrep`](../reference/lie_algebras.md#mqtools.irrep), which accept vectors of Dynkin labels, names such as `"adjoint"`, or dimension labels such as `"27"` and `"27*"`.

### 3.1 Weyl Dimension & Quadratic Casimir

For $V(\Lambda)$, [`weyl_dimension`](../reference/lie_algebras.md#mqtools.weyl_dimension) and [`casimir_invariant`](../reference/lie_algebras.md#mqtools.casimir_invariant) compute the dimension and quadratic Casimir eigenvalue

$$
\dim V(\Lambda) = \prod_{\alpha \in \Phi^+} \frac{(\Lambda + \rho, \alpha)}{(\rho, \alpha)} \, , \qquad C_2(\Lambda) = \frac{1}{2}(\Lambda, \Lambda + 2\rho) \, , \qquad \rho = \frac{1}{2} \sum_{\alpha \in \Phi^+} \alpha = (1, 1, \dots, 1) \, , \tag{2}
$$

where the weight-space metric $G = A^{-1} D_{\text{int}}$ is normalized so that short roots satisfy $(\alpha_{\text{short}}, \alpha_{\text{short}}) = 2$. Both quantities are recorded on each representation as `.dim` and `.casimir`, together with `.index`.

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

### 3.2 Dynkin Index & Frobenius--Schur Indicator

[`index_of`](../reference/lie_algebras.md#mqtools.index_of) normalizes the integer Dynkin index so that $(\alpha_{\text{long}}, \alpha_{\text{long}}) = 2$ and $l(\text{adj}) = 2h^\vee(\mathfrak{g})$, while [`frobenius_schur_indicator`](../reference/lie_algebras.md#mqtools.frobenius_schur_indicator) distinguishes orthogonal ($\mathrm{FS} = +1$) and pseudoreal ($\mathrm{FS} = -1$) self-conjugate representations from complex ones ($\mathrm{FS} = 0$). In terms of $C_2(\Lambda)$ and the dual Weyl vector $2\rho^\vee = A^{-1}\mathbf{2}$, these invariants take the form

$$
l(\Lambda) = 2T(\Lambda) = \frac{2\dim V(\Lambda)}{r_{\mathfrak{g}}\,\dim \mathfrak{g}} C_2(\Lambda) \in \mathbb{Z}_{\ge 0} \, , \qquad \mathrm{FS}(\Lambda) = \begin{cases} 0, & \overline{\Lambda} \neq \Lambda, \\ (-1)^{\langle \Lambda, 2\rho^\vee \rangle}, & \overline{\Lambda} = \Lambda \end{cases} \, , \tag{3}
$$

where $r_{\mathfrak{g}} = \max_i (D_{\text{int}})_i \in \{1, 2, 3\}$ is the lacing ratio of $\mathfrak{g}$. Here, `.is_real` holds whenever $\mathrm{FS}(\Lambda) \neq 0$. On a semisimple sum $\bigoplus_a \mathfrak{g}_a$, `index_of` returns $\sum_a l_{\mathfrak{g}_a}(V_a)\prod_{b \neq a}\dim V_b$ unless `per_factor=True` is set, in which case it returns the tuple of indices on each simple factor.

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

## 4. Weyl Orbits & Weight Multiplicities

The weight system $\Pi(\Lambda)$ of $V(\Lambda)$ partitions into Weyl-group orbits generated from dominant weights $\mu \preceq \Lambda$, whose multiplicities $m_\Lambda(\mu) = \dim V(\Lambda)_\mu$ satisfy Freudenthal's recursion

$$
\bigl((\Lambda + \rho, \Lambda + \rho) - (\mu + \rho, \mu + \rho)\bigr) m_\Lambda(\mu) = 2 \sum_{\alpha \in \Phi^+} \sum_{k \ge 1} (\mu + k\alpha, \alpha)\, m_\Lambda(\mu + k\alpha) \, . \tag{4}
$$

### 4.1 Dominant Weights & Orbit Sizes

Let us check (4) on the adjoint representation $\mathbf{14}$ of $G_2$. Multiplying each orbit size by its multiplicity gives $6 \times 1 + 6 \times 1 + 1 \times 2 = 14$, accounting for the six long and six short roots together with the two Cartan generators of $\mathfrak{g}_2$.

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

### 4.2 Full Weyl Orbits & Reflection to the Dominant Chamber

[`orbit`](../reference/lie_algebras.md#mqtools.orbit) generates the Weyl orbit $\mathcal{W} \cdot \mu$ of any weight $\mu$. Non-trivial stabilizers along chamber walls shorten this orbit. For the fundamental representation $\mathbf{7}$ of $G_2$, in particular, the short-root highest weight $(1, 0)$ forms a hexagon of six non-zero weights around $(0, 0)$, rather than a generic orbit of size $\lvert \mathcal{W}(G_2) \rvert = 12$. Conversely, `.reflect_to_dominant` maps an arbitrary weight back into the fundamental chamber $\lambda_i \ge 0$ by simple-root reflections, while `.generate_full_weight_system()` expands all chamber orbits of $V(\Lambda)$ with their multiplicities.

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

To visualize root lattices and weight multiplicities, [`plot_roots`](../reference/lie_algebras.md#mqtools.plot_roots) and [`plot_weights`](../reference/lie_algebras.md#mqtools.plot_weights) project low-rank systems onto Euclidean planes and higher-rank exceptional systems onto the Coxeter plane.

![G2 and E8 Root and Weight Systems](../assets/images/g2_e8_root_and_weight_systems.png)

---

## 5. Tensor Products & `RepSum` Combinations

### 5.1 Brauer--Klimyk Tensor Products

Tensor products of irreducible representations decompose into irreducible summands as

$$
V(\Lambda_1) \otimes V(\Lambda_2) = \bigoplus_\mu N_{\Lambda_1 \Lambda_2}^\mu V(\mu) \, , \tag{5}
$$

where $N_{\Lambda_1 \Lambda_2}^\mu \in \mathbb{Z}_{\ge 0}$ are the Clebsch--Gordan multiplicities. Using the Brauer--Klimyk character formula, both `r1 * r2` and [`decompose_product`](../reference/lie_algebras.md#mqtools.decompose_product) return this decomposition as a [`RepSum`](../reference/lie_algebras.md#mqtools.RepSum), giving $\mathbf{27} \otimes \mathbf{27} = \mathbf{351}' \oplus \mathbf{351} \oplus \overline{\mathbf{27}}$ and $\mathbf{27} \otimes \overline{\mathbf{27}} = \mathbf{650} \oplus \mathbf{78} \oplus \mathbf{1}$ ($\dim = 729$) in $E_6$.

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

### 5.2 Direct Sums, Conjugation & Weyl Characters on `RepSum`

[`RepSum`](../reference/lie_algebras.md#mqtools.RepSum) represents integer linear combinations of irreducible representations under direct sums and virtual subtractions as well as tensor products. Here, `.conjugate` applies charge conjugation to each summand. We can also format any decomposition in LaTeX with `.to_latex()` or compute its Weyl character as a [`SeriesResult`](../reference/series_result.md#mqtools.SeriesResult) Laurent polynomial with `.character()`, as shown for $\mathbf{3} \otimes \mathbf{3} = \mathbf{6} \oplus \overline{\mathbf{3}}$ in $\mathfrak{su}(3)$ below.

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
