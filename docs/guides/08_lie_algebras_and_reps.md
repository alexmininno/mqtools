# 08. Lie Algebras, Root Systems & Representations

This guide covers the symbolic Lie algebra and representation engine in `mqtools`, corresponding to [`tutorials/08_lie_algebras_root_systems_and_representations.py`](https://github.com/alexmininno/mqtools/blob/main/tutorials/08_lie_algebras_root_systems_and_representations.py). It details Cartan--Killing classification, Bourbaki versus Slansky node-ordering conventions, root and weight spaces, Weyl dimension and Casimir formulas, Freudenthal weight multiplicities, and Klimyk tensor-product decompositions.

---

## 1. Cartan--Killing Classification & Physics Aliases

Every finite-dimensional simple complex Lie algebra $\mathfrak{g}$ belongs to one of the four classical infinite families ($A_r, B_r, C_r, D_r$) or five exceptional series ($E_6, E_7, E_8, F_4, G_2$). The parser [`canonicalize_algebra`](../reference/lie_algebras.md#mqtools.canonicalize_algebra) maps standard physics names (`"SU(N)"`, `"SO(N)"`, `"USp(2N)"`, `"Sp(2N)"`) to their canonical Cartan--Killing identifier, enforcing low-rank coincidences ($B_1 \cong C_1 \cong A_1$, $D_2 \cong A_1 \oplus A_1$, $C_2 \cong B_2$, $D_3 \cong A_3$):

```python
import mqtools as mq

for alias in ["SU(5)", "SO(7)", "USp(6)", "Sp(6)", "SO(10)", "SO(4)", "E6", "G2"]:
    canon = mq.canonicalize_algebra(alias)
    r = mq.rank_of(canon)
    d = mq.dim_of(canon)
    print(f"{alias:8s} -> {canon:6s} | rank = {r}, dim = {d:3d}")
```

```text
SU(5)    -> A4     | rank = 4, dim =  24
SO(7)    -> B3     | rank = 3, dim =  21
USp(6)   -> C3     | rank = 3, dim =  21
Sp(6)    -> C3     | rank = 3, dim =  21
SO(10)   -> D5     | rank = 5, dim =  45
SO(4)    -> D2     | rank = 2, dim =   6
E6       -> E6     | rank = 6, dim =  78
G2       -> G2     | rank = 2, dim =  14
```

To invert this lookup when analyzing the $t^1$ coefficient of an unrefined Hilbert series (which equals $\dim \mathfrak{g}_{\text{global}}$), [`find_lie_algebras_by_dimension`](../reference/lie_algebras.md#mqtools.find_lie_algebras_by_dimension) enumerates all simple or semisimple candidates of a given total dimension:

```python
print("Simple candidates for dim = 78:    ", mq.find_lie_algebras_by_dimension(78, max_factors=1))
print("Semisimple candidates for dim = 21:", mq.find_lie_algebras_by_dimension(21, max_factors=2))
```

```text
Simple candidates for dim = 78:     ['B6', 'C6', 'E6']
Semisimple candidates for dim = 21: ['B3', 'C3', 'A3 + D2', 'D2 + D3']
```

---

## 2. Root Systems, Cartan Matrices & Dynkin Conventions

The [`RootSpace`](../reference/lie_algebras.md#mqtools.RootSpace) class encapsulates the Cartan matrix $A_{ij} = \langle \alpha_i, \alpha_j^\vee \rangle$, inverse Cartan matrix $A^{-1}$ (exact `sympy.Rational`), positive roots $\Phi^+$, and Euclidean root coordinates.

By default, `mqtools` uses the **Bourbaki** node-numbering convention (`slansky=False`). Setting `slansky=True` permutes exceptional and orthogonal Dynkin labels to match Slansky (*Physics Reports* **79**, 1981), which places the branching node of $E_6, E_7, E_8$ and $G_2$'s long root according to high-energy model-building tables:

```python
w_adj_bourbaki = mq.adjoint_highest_weight("E6", slansky=False)
w_adj_slansky = mq.dynkin_bourbaki_to_slansky("E6", w_adj_bourbaki)

print("E6 adjoint in Bourbaki:", w_adj_bourbaki)
print("E6 adjoint in Slansky: ", w_adj_slansky)
print("Round-trip check:      ", mq.dynkin_slansky_to_bourbaki("E6", w_adj_slansky))
```

```text
E6 adjoint in Bourbaki: (0, 1, 0, 0, 0, 0)
E6 adjoint in Slansky:  (0, 0, 0, 0, 0, 1)
Round-trip check:       (0, 1, 0, 0, 0, 0)
```

### Affine Kac Marks & Dynkin Diagrams

For an untwisted or twisted affine Kac--Moody algebra $\mathfrak{g}^{(\ell)}$, [`kac_marks`](../reference/lie_algebras.md#mqtools.kac_marks) returns the Kac labels $(a_0, a_1, \dots, a_r)$ satisfying $\sum_{i=0}^r a_i A_{ij}^{(\ell)} = 0$, while `dual=True` returns the dual Kac marks $(a_0^\vee, a_1^\vee, \dots, a_r^\vee)$, with Coxeter and dual Coxeter numbers given by

$$
h = \sum_{i=0}^r a_i, \qquad h^\vee = \sum_{i=0}^r a_i^\vee.
$$

[`plot_dynkin`](../reference/lie_algebras.md#mqtools.plot_dynkin) and [`plot_dynkins`](../reference/lie_algebras.md#mqtools.plot_dynkins) render finite and affine Dynkin diagrams annotated with Bourbaki/Slansky indices, Highest Weight Dynkin labels, or Kac marks:

![Finite and Affine Dynkin Diagrams](../assets/images/finite_and_affine_dynkin_diagrams.png)

---

## 3. Irreducible Representations & Algebraic Invariants

An irreducible representation $V(\Lambda)$ with dominant highest weight $\Lambda = \sum_{i=1}^r \lambda_i \omega_i$ ($\lambda_i \in \mathbb{Z}_{\ge 0}$) is constructed via [`Representation`](../reference/lie_algebras.md#mqtools.Representation) or the factory [`irrep`](../reference/lie_algebras.md#mqtools.irrep). You can specify the representation by its Dynkin tuple, physics dimension string (`"27"`, `"27*"`, `"78"`), or integer dimension:

```python
rep_27 = mq.irrep("E6", "27")
rep_27_bar = mq.irrep("E6", "27*")
rep_78 = mq.irrep("E6", "78")

for r in [rep_27, rep_27_bar, rep_78]:
    print(
        f"name={r.name:13s} | hw={tuple(r.highest_weight)} | dim={r.dim:2d} | "
        f"C2={str(r.casimir):5s} | index={r.index:2d} | real={r.is_real}"
    )
```

```text
name=27            | hw=(1, 0, 0, 0, 0, 0) | dim=27 | C2=26/3  | index= 6 | real=False
name=\overline{27} | hw=(0, 0, 0, 0, 0, 1) | dim=27 | C2=26/3  | index= 6 | real=False
name=78            | hw=(0, 1, 0, 0, 0, 0) | dim=78 | C2=12    | index=24 | real=True
```

The invariant properties computed on [`Representation`](../reference/lie_algebras.md#mqtools.Representation) and [`HighestWeight`](../reference/lie_algebras.md#mqtools.HighestWeight) are:

- **Weyl Dimension Formula** ([`weyl_dimension`](../reference/lie_algebras.md#mqtools.weyl_dimension)):

$$
\dim V(\Lambda) = \prod_{\alpha \in \Phi^+} \frac{(\Lambda + \rho, \alpha)}{(\rho, \alpha)}, \qquad \rho = \frac{1}{2} \sum_{\alpha \in \Phi^+} \alpha = (1, 1, \dots, 1).
$$

- **Quadratic Casimir Invariant** ([`casimir_invariant`](../reference/lie_algebras.md#mqtools.casimir_invariant)):

$$
C_2(\Lambda) = \frac{1}{2}(\Lambda, \Lambda + 2\rho),
$$

where the Cartan metric $G = A^{-1} D_{\text{int}}$ is normalized so that short roots satisfy $(\alpha_{\text{short}}, \alpha_{\text{short}}) = 2$.
- **Dynkin Index** ([`index_of`](../reference/lie_algebras.md#mqtools.index_of)) in the standard long-root normalization $(\alpha_{\text{long}}, \alpha_{\text{long}}) = 2$, which satisfies $l(\text{adj}) = 2h^\vee(\mathfrak{g})$ across all nine Cartan series and is given by

$$
l(\Lambda) = 2T(\Lambda) = \frac{2\dim V(\Lambda)}{r_{\mathfrak{g}}\,\dim \mathfrak{g}} C_2(\Lambda) \in \mathbb{Z}_{\ge 0},
$$

where $r_{\mathfrak{g}} = \max_i (D_{\text{int}})_i \in \{1, 2, 3\}$ is the lacing ratio of $\mathfrak{g}$ (and on composite or reductive algebras $\mathfrak{g} = \bigoplus_a \mathfrak{g}_a$, `index_of` sums $l_{\mathfrak{g}_a}(V_a)\prod_{b \neq a}\dim V_b$ across simple ideals, or returns the per-ideal tuple when `per_factor=True`).
- **Frobenius--Schur Indicator** ([`frobenius_schur_indicator`](../reference/lie_algebras.md#mqtools.frobenius_schur_indicator)), which distinguishes orthogonal ($\mathrm{FS} = +1$), symplectic ($\mathrm{FS} = -1$), and complex ($\mathrm{FS} = 0$) representations via

$$
\mathrm{FS}(\Lambda) = \begin{cases} 0, & \overline{\Lambda} \neq \Lambda, \\ (-1)^{\langle \Lambda, 2\rho^\vee \rangle}, & \overline{\Lambda} = \Lambda, \end{cases},
$$

with $2\rho^\vee = A^{-1}\mathbf{2}$ in Bourbaki coordinates.

---

## 4. Weyl Orbits & Freudenthal Weight Multiplicities

Given a dominant highest weight $\Lambda$, the full weight system $\Pi(\Lambda)$ decomposes into disjoint Weyl orbits of dominant weights $\mu \preceq \Lambda$. The multiplicity $m_\Lambda(\mu) = \dim V(\Lambda)_\mu$ of each dominant weight is evaluated via **Freudenthal's multiplicity formula**,

$$
\bigl((\Lambda + \rho, \Lambda + \rho) - (\mu + \rho, \mu + \rho)\bigr) m_\Lambda(\mu) = 2 \sum_{\alpha \in \Phi^+} \sum_{k \ge 1} (\mu + k\alpha, \alpha)\, m_\Lambda(\mu + k\alpha).
$$

```python
rep_g2_14 = mq.irrep("G2", "14")
print("Dominant weights {mu: multiplicity} of G2(14):")
for mu in rep_g2_14.dominant_weights:
    mult = rep_g2_14.weights[tuple(mu)]
    print(f"  mu = {tuple(mu)}, mult = {mult}, orbit size = {rep_g2_14.root_space.dim_orbit(mu)}")
```

```text
Dominant weights {mu: multiplicity} of G2(14):
  mu = (0, 1), mult = 1, orbit size = 6
  mu = (1, 0), mult = 1, orbit size = 6
  mu = (0, 0), mult = 2, orbit size = 1
```

Notice that $6 \times 1 + 6 \times 1 + 1 \times 2 = 14$, matching the 6 long roots, 6 short roots, and $r=2$ Cartan generators of $\mathfrak{g}_2$. You can visualize root systems and weight diagrams in 2D/3D using [`plot_roots`](../reference/lie_algebras.md#mqtools.plot_roots) and [`plot_weights`](../reference/lie_algebras.md#mqtools.plot_weights):

![G2 and E8 Root and Weight Systems](../assets/images/g2_e8_root_and_weight_systems.png)

---

## 5. Tensor Products & `RepSum` Algebra

Tensor products $V(\Lambda_1) \otimes V(\Lambda_2) = \bigoplus_\mu N_{\Lambda_1 \Lambda_2}^\mu V(\mu)$ are evaluated via **Klimyk's formula** using [`decompose_product`](../reference/lie_algebras.md#mqtools.decompose_product) or the `*` operator on [`Representation`](../reference/lie_algebras.md#mqtools.Representation) and [`RepSum`](../reference/lie_algebras.md#mqtools.RepSum) objects:

```python
rep_27 = mq.irrep("E6", "27")
rep_27_bar = mq.irrep("E6", "27*")

prod_1 = rep_27 * rep_27
prod_2 = rep_27 * rep_27_bar

print("27 x 27 (Dynkin):", prod_1)
print("27 x 27 (names): ", prod_1.by_name)
print("27 x 27* (names):", prod_2.by_name)
print("Total dim =      ", prod_1.dim, "==", 27 * 27)
```

```text
27 x 27 (Dynkin): 1*(2, 0, 0, 0, 0, 0) + 1*(0, 0, 1, 0, 0, 0) + 1*(0, 0, 0, 0, 0, 1)
27 x 27 (names):  {"351'": 1, '\\overline{27}': 1, '351': 1}
27 x 27* (names): {'1': 1, '650': 1, '78': 1}
Total dim =       729 == 729
```

[`RepSum`](../reference/lie_algebras.md#mqtools.RepSum) supports formal direct-sum addition (`+`), virtual representation subtraction (`-`), iterated tensor multiplication (`*`), conjugation (`.conjugate`), and character generation (`.character()`).
