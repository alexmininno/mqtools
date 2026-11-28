# 06. Gauging, Haar Measures & Weyl Integration

Gauging a continuous or discrete symmetry projects a refined Hilbert series onto its gauge-invariant subsector or onto a chosen non-trivial representation isotypic component. Operating on [`Quiver`](../reference/quiver.md#mqtools.Quiver) and [`SeriesResult`](../reference/series_result.md#mqtools.SeriesResult) objects, `mqtools` implements continuous Molien--Weyl contour integration across all classical and exceptional Lie groups together with discrete Molien averaging over finite subgroups of $\mathrm{SU}(2)$ and permutation groups.

---

## 1. Reduced Weyl Haar Measures

For a compact reductive Lie group $G$ of rank $r$, the Weyl integration formula reduces integration over the group manifold $G$ to a multi-contour integral over the maximal torus $T = \mathrm{U}(1)^r$. Exploiting the Weyl invariance of class functions, `mqtools` evaluates the reduced positive-root Haar measure

$$
\oint_{T} \prod_{i=1}^{r} \frac{\mathrm{d}z_i}{2\pi \mathrm{i} z_i} \, \Delta_+(z)\, f(z) = \mathrm{CT}_{\mathbf{z}}\!\Big[ \Delta_+(z)\, f(z) \Big] \, , \qquad \Delta_+(z) = \prod_{\alpha \in \Phi^+(G)} \left(1 - z^{\alpha}\right) \, , \tag{1}
$$

where $\mathrm{CT}_{\mathbf{z}}[\,\cdot\,]$ extracts the constant term $z_1^0 \cdots z_r^0$ along the torus fugacities.

### 1.1 Classical Unitary, Symplectic & Orthogonal Haar Measures

[`haar_measure`](../reference/hilbert_series.md#mqtools.haar_measure) returns the pair `(measure_series, variables_list)` in fundamental-weight (Dynkin) coordinates for abelian, special unitary, unitary symplectic, and orthogonal gauge groups, where $\Delta_+(z) = 1$ on $\mathrm{U}(1)$ and $\Delta_+(z)$ factors over the $|\Phi^+(G)|$ positive roots on non-abelian groups.

```python
import mqtools as mq

for grp in ["U(1)", "SU(2)", "SU(3)", "USp(4)", "SO(4)"]:
    mu, z = mq.haar_measure(grp)
    print(f"{grp:6s} | fugacities = {str(z):10s} | Delta_+(z) = {mu}")
```

```text
U(1)   | fugacities = [z_1]      | Delta_+(z) = 1
SU(2)  | fugacities = [z_1]      | Delta_+(z) = 1 - z_1**2
SU(3)  | fugacities = [z_1, z_2] | Delta_+(z) = (1 - z_2**2/z_1)*(-z_1*z_2 + 1)*(-z_1**2/z_2 + 1)
USp(4) | fugacities = [z_1, z_2] | Delta_+(z) = (1 - z_1**2)*(1 - z_2)*(1 - z_2**2/z_1**2)*(-z_1**2/z_2 + 1)
SO(4)  | fugacities = [z_1, z_2] | Delta_+(z) = (1 - z_1**2)*(1 - z_2**2)
```

### 1.2 Exceptional Haar Measures & Slansky Root Conventions

Passing exceptional Cartan labels (`"G2"`, `"F4"`, `"E6"`, `"E7"`, `"E8"`) constructs the positive-root Vandermonde factor `(1)` in Bourbaki node numbering by default, while `slansky=True` permutes the Cartan fugacities into Slansky ordering (swapping the short and long simple roots on $G_2$).

```python
import mqtools as mq

mu_g2_b, z_b = mq.haar_measure("G2", slansky=False)
mu_g2_s, z_s = mq.haar_measure("G2", slansky=True)
mu_f4, z_f4 = mq.haar_measure("F4", fugacity_prefix="y")
print("G2 (Bourbaki):", z_b, "->", mu_g2_b)
print("G2 (Slansky) :", z_s, "->", mu_g2_s)
print(
    "F4 rank & roots:",
    len(z_f4),
    "Cartan vars, Delta_+(1) =",
    mu_f4.subs(dict.fromkeys(z_f4, 1)),
)
```

```text
G2 (Bourbaki): [z_1, z_2] -> (1 - z_1)*(1 - z_2)*(1 - z_2**2/z_1**3)*(1 - z_2/z_1)*(-z_1**2/z_2 + 1)*(-z_1**3/z_2 + 1)
G2 (Slansky) : [z_1, z_2] -> (1 - z_1)*(1 - z_2)*(1 - z_2**2/z_1)*(1 - z_2**3/z_1)*(-z_1/z_2 + 1)*(-z_1**2/z_2**3 + 1)
F4 rank & roots: 4 Cartan vars, Delta_+(1) = 0
```

---

## 2. Highest-Weight Lookups, Bifundamental Characters & Schur Orthogonality

Matter and vector-multiplet integrands are assembled from [`get_dynkin`](../reference/hilbert_series.md#mqtools.get_dynkin), [`irrep_character`](../reference/lie_algebras.md#mqtools.irrep_character), and [`higgs_bifundamental_character`](../reference/hilbert_series.md#mqtools.higgs_bifundamental_character), and integrated over $G$ via [`integrate_series`](../reference/hilbert_series.md#mqtools.integrate_series).

### 2.1 Highest-Weight Lookups & Schur Character Orthogonality

Irreducible characters of a compact Lie group $G$ satisfy the Schur orthogonality relation

$$
\langle \chi_\lambda, \overline{\chi_\mu} \rangle_G = \oint_T \prod_{i=1}^{r} \frac{\mathrm{d}y_i}{2\pi \mathrm{i} y_i} \, \Delta_+(y)\, \chi_\lambda(y)\, \chi_{\bar{\mu}}(y) = \delta_{\lambda\mu} \, , \tag{2}
$$

which [`get_dynkin`](../reference/hilbert_series.md#mqtools.get_dynkin) and [`integrate_series`](../reference/hilbert_series.md#mqtools.integrate_series) verify on the fundamental $\mathbf{3} = [1, 0]$, antifundamental $\overline{\mathbf{3}} = [0, 1]$, and self-conjugate adjoint $\mathbf{8} = [1, 1]$ representations of $\mathrm{SU}(3)$.

```python
import mqtools as mq

_, y = mq.haar_measure("SU(3)", fugacity_prefix="y")
hw_fund = mq.get_dynkin("SU(3)", irrep="fundamental")
hw_anti = mq.get_dynkin("SU(3)", irrep="antifundamental")
hw_adj = mq.get_dynkin("SU(3)", irrep="adjoint")
chi_3 = mq.irrep_character("SU(3)", hw_fund, y)
chi_3b = mq.irrep_character("SU(3)", hw_anti, y)
chi_8 = mq.irrep_character("SU(3)", hw_adj, y)
print("SU(3) Dynkin labels (fund, anti, adj):", hw_fund, hw_anti, hw_adj)
print(
    "<chi_8 * chi_8>_{SU(3)}    =",
    mq.integrate_series(chi_8 * chi_8, "SU(3)", fugacities=y),
)
print(
    "<chi_3 * chi_3bar>_{SU(3)} =",
    mq.integrate_series(chi_3 * chi_3b, "SU(3)", fugacities=y),
)
print(
    "<chi_3 * chi_8>_{SU(3)}    =",
    mq.integrate_series(chi_3 * chi_8, "SU(3)", fugacities=y),
)
```

```text
SU(3) Dynkin labels (fund, anti, adj): [1, 0] [0, 1] [1, 1]
<chi_8 * chi_8>_{SU(3)}    = 1
<chi_3 * chi_3bar>_{SU(3)} = 1
<chi_3 * chi_8>_{SU(3)}    = 0
```

### 2.2 Hypermultiplet Bifundamental Characters

[`higgs_bifundamental_character`](../reference/hilbert_series.md#mqtools.higgs_bifundamental_character) evaluates the full hypermultiplet character $(Q, \tilde{Q}) \in (R_U \otimes \bar{R}_V) \oplus (\bar{R}_U \otimes R_V)$, accepting both the 4-argument shorthand `(u_alg, v_alg, u_fugs, v_fugs)` and the 6-argument explicit highest-weight signature; specializing all fugacities to $1$ recovers $2 \dim R_U \dim R_V = 12$ half-hypermultiplets for $\mathrm{SU}(2) \times \mathrm{SU}(3)$.

```python
import mqtools as mq

_, z_su2 = mq.haar_measure("SU(2)", fugacity_prefix="z")
_, x_su3 = mq.haar_measure("SU(3)", fugacity_prefix="x")
chi_shorthand = mq.higgs_bifundamental_character("SU(2)", "SU(3)", z_su2, x_su3)
chi_explicit = mq.higgs_bifundamental_character(
    "SU(2)", "fundamental", "SU(3)", [1, 0], z_su2, x_su3
)
print("Half-hyper dim at z=x=1:", chi_shorthand.unrefine(), "== 2 * 2 * 3")
print("Shorthand == explicit:  ", chi_shorthand == chi_explicit)
```

```text
Half-hyper dim at z=x=1: 12 == 2 * 2 * 3
Shorthand == explicit:   True
```

---

## 3. Manual Assembly of the Higgs Branch Molien--Weyl Integral

In a $3\mathrm{d}\ \mathcal{N}=4$ gauge theory with gauge group $G$, hypermultiplet representation $\mathcal{R}_H$, and complexified moment-map ($F$-term) relations valued in $\mathfrak{g}_{\mathbb{C}}$, the Higgs branch Hilbert series in half-hypermultiplet grading (`double_charge=True`) takes the form

$$
\mathrm{HS}_{\mathcal{H}}(t, \mathbf{x}) = \oint_{T_G} \mathrm{d}\mu_G(\mathbf{z}) \, \mathrm{PE}\!\Big[\chi_{\mathcal{R}_H}(\mathbf{z}, \mathbf{x})\, t - \chi_{\mathrm{adj}(G)}(\mathbf{z})\, t^2\Big] \, . \tag{3}
$$

### 3.1 Unrefined Molien--Weyl Integration with F-Term Subtraction

When `vector_power=None` (default), [`SeriesResult.integrate`](../reference/series_result.md#mqtools.SeriesResult) with `vector_factor=True` auto-detects the $F$-term exponent from `series.double_charge` (`1` when `double_charge=False`, `2` when `double_charge=True`). Because standalone `chi_hyp.pe(order=6)` constructs a series with `double_charge=False` in which half-hypermultiplets sit at $t^1$, passing an explicit `vector_power=2` inserts $\mathrm{PE}[-\chi_{\mathrm{adj}(G)}(\mathbf{z})\, t^2]$ and matches `Quiver.higgs_hs(order=3, double_charge=True)` on $\mathrm{SU}(2) - [4]$ ($\overline{\mathcal{O}}_{\text{min}}(\mathfrak{so}_8)$).

```python
import mqtools as mq

_, z_vars = mq.haar_measure("SU(2)", fugacity_prefix="z")
chi_hyp = mq.higgs_bifundamental_character("SU(2)", "SU(4)", z_vars, 1)
hs_manual = chi_hyp.pe(order=6).integrate(
    "SU(2)", fugacities=z_vars, vector_factor=True, vector_power=2
)
hs_builtin = mq.Quiver("SU(2) - [4]").higgs_hs(order=3, double_charge=True)
print("Manual Molien-Weyl HS:", hs_manual)
print("Built-in q.higgs_hs():", hs_builtin)
print("Exact agreement:      ", hs_manual == hs_builtin)
```

```text
Manual Molien-Weyl HS: 1 + 28*t**2 + 300*t**4 + 1925*t**6
Built-in q.higgs_hs(): 1 + 28*t**2 + 300*t**4 + 1925*t**6
Exact agreement:       True
```

### 3.2 Flavor-Refined Molien--Weyl Integration

Keeping the flavor torus variables $\mathbf{x}$ active inside `higgs_bifundamental_character` preserves the full flavor character structure in `(3)`: on $3\mathrm{d}\ \mathcal{N}=4$ $\mathrm{U}(1) - [3]$ ($\overline{\mathcal{O}}_{\text{min}}(\mathfrak{sl}_3)$), integrating over $z_1 \in \mathrm{U}(1)$ produces the $8$-dimensional $\mathfrak{su}(3)$ adjoint character at $\mathcal{O}(t^2)$ and $\dim \mathrm{Sym}^2_{\text{irr}}(\mathbf{8}) = 27$ at $\mathcal{O}(t^4)$.

```python
import mqtools as mq

_, z_u1 = mq.haar_measure("U(1)", fugacity_prefix="z")
_, x_su3 = mq.haar_measure("SU(3)", fugacity_prefix="x")
chi_sqed = mq.higgs_bifundamental_character("U(1)", "SU(3)", z_u1, x_su3)
hs_sqed = chi_sqed.pe(order=4).integrate(
    "U(1)", fugacities=z_u1, vector_factor=True, vector_power=2
)
print("Refined U(1)-[3] O(t^2) coeff:", hs_sqed[2])
print("Unrefined U(1)-[3] Higgs HS:  ", hs_sqed.unrefine())
```

```text
Refined U(1)-[3] O(t^2) coeff: x_1**2/x_2 + x_1*x_2 + x_1/x_2**2 + 2 + x_2**2/x_1 + 1/(x_1*x_2) + x_2/x_1**2
Unrefined U(1)-[3] Higgs HS:   1 + 8*t**2 + 27*t**4
```

---

## 4. Gauging Flavor Nodes on the Coulomb & Higgs Branches

![Gauging and Unframing Quivers](../assets/images/gauging_unframing_quivers.png)

### 4.1 Coulomb Branch Unframing (`Quiver.unframe`)

On the Coulomb branch, converting a flavor node $[N]$ into a unitary gauge node $\mathfrak{u}(N)$ via [`Quiver`](../reference/quiver.md#mqtools.Quiver) method `q.unframe(decouple_node=node_id)` promotes background flavor mass parameters into dynamical magnetic fluxes, transforming `[1]-2-[3]` into $T[\mathrm{SU}(3)] = (1)-(2)-[3]$ with $8$ spin-$1$ generators.

```python
import mqtools as mq

q_framed = mq.Quiver("[1]-2-[3]")
q_unframed = q_framed.unframe(decouple_node=0)
print("Unframed quiver:             ", q_unframed)
print("Framed [1]-2-[3] Coulomb HS: ", q_framed.coulomb_hs(order=3))
print("Unframed 1-2-[3] Coulomb HS: ", q_unframed.coulomb_hs(order=3))
```

```text
Unframed quiver:              (1) - (2) - [U(3)]
dim_CB = 3 | dim_HB = 3 | balance = Good (excess: {0:0, 1:0})
Framed [1]-2-[3] Coulomb HS:  1 + 3*t + 9*t**2 + 18*t**3
Unframed 1-2-[3] Coulomb HS:  1 + 8*t + 35*t**2 + 111*t**3
```

### 4.2 Higgs Branch Flavor Gauging via `SeriesResult.integrate`

On the Higgs branch, gauging a flavor node $[N]$ into a dynamical $\mathrm{U}(N)$ or $\mathrm{SU}(N)$ gauge node is carried out on the refined [`SeriesResult`](../reference/series_result.md#mqtools.SeriesResult) by calling `hs.integrate(..., vector_factor=True)` over the node index or its non-abelian fugacity subset.

```python
import mqtools as mq

q_flav = mq.Quiver("[2]-2-[4]")
hs_h_ref = q_flav.higgs_hs(order=3, refined=[0])
yf0_1, xf0_u2 = hs_h_ref.node_fugacities[0]
hs_gauged_u2 = hs_h_ref.integrate("U(2)", fugacities=0, vector_factor=True)
hs_gauged_su2 = hs_h_ref.subs({xf0_u2: 1}).integrate(
    "SU(2)", fugacities=[yf0_1], vector_factor=True
)
q_u2 = q_flav.unframe(decouple_node=0)
q_su2 = mq.Quiver("SU(2)-2-[4]")
print(
    "Integrated U(2) == q_u2.higgs_hs():  ",
    hs_gauged_u2 == q_u2.higgs_hs(order=3),
)
print(
    "Integrated SU(2) == q_su2.higgs_hs():",
    hs_gauged_su2 == q_su2.higgs_hs(order=3),
)
```

```text
Integrated U(2) == q_u2.higgs_hs():   True
Integrated SU(2) == q_su2.higgs_hs(): True
```

---

## 5. Discrete Gauging & McKay ADE Kleinian Singularities $\mathbb{C}^2/\Gamma$

Given a finite group $\Gamma$ acting on a polynomial ring via matrices $\{g(\gamma)\}_{\gamma \in \Gamma}$, the Molien formula computes the $\rho$-isotypic Hilbert series by averaging over the conjugacy classes $C \subset \Gamma$ according to

$$
\mathrm{HS}^{\Gamma}_{\rho}(t) = \frac{1}{\lvert \Gamma \rvert} \sum_{C \subset \Gamma} \lvert C \rvert\, \overline{\chi_{\rho}(C)}\, \mathrm{HS}\big(g(C)\cdot \mathbf{z};\, t\big) \, . \tag{4}
$$

[`integrate_series`](../reference/hilbert_series.md#mqtools.integrate_series) provides built-in conjugacy-class tables for all McKay ADE finite subgroups $\Gamma \subset \mathrm{SU}(2)$:

| `group` string | Finite Subgroup $\Gamma \subset \mathrm{SU}(2)$ | Order $\lvert \Gamma \rvert$ | McKay Singularity $\mathbb{C}^2/\Gamma$ |
| :--- | :--- | :---: | :---: |
| `"Zn"` (e.g., `"Z3"`) | Cyclic $\mathbb{Z}_n$ ($z_1 \mapsto \omega^k$ on $z_1 + z_1^{-1}$) | $n$ | $A_{n-1}$ |
| `"BDn"` (e.g., `"BD2"`) | Binary dihedral $\mathrm{BD}_n = \mathrm{Dic}_n$ | $4n$ | $D_{n+2}$ |
| `"BT"` | Binary tetrahedral $2T$ | $24$ | $E_6$ |
| `"BO"` | Binary octahedral $2O$ | $48$ | $E_7$ |
| `"BI"` | Binary icosahedral $2I$ | $120$ | $E_8$ |

For non-abelian binary polyhedral groups (`"BDn"`, `"BT"`, `"BO"`, `"BI"`) acting on a single $\mathrm{SU}(2)$ fugacity $z_1$, `representation="fundamental"` sets $z_1 = \lambda_1$ so the doublet character $z_1 + z_1^{-1} = \lambda_1 + \lambda_2$ evaluates $\operatorname{tr}_{\mathbf{2}}(g)$, whereas `representation="torus"` sets $z_1 = \lambda_1 / \lambda_2 = \lambda_1^2$ for center-invariant adjoint/root characters such as $z_1 + 1 + z_1^{-1}$ (factoring through $\Gamma / \{\pm I\} \subset \mathrm{SO}(3)$). On abelian `"Zn"` and `"Z2 x Z2"`, `representation` has no effect because $z_1$ maps to the cyclic eigenvalue $\omega^k$.

### 5.1 Cyclic & Binary Dihedral Quotients ($A_{n-1}$ and $D_{n+2}$)

Averaging $\mathbb{C}^2$ over $\mathbb{Z}_3$ on $z_1 + z_1^{-1}$ and over $\mathrm{BD}_2 = Q_8$ (`representation="fundamental"`) produces the Kleinian complete intersections $A_2$ ($uv = w^3$, with generators at $t^2, t^3, t^3$ and relation at $t^6$) and $D_4$ ($x^2 + y^2 z + z^3 = 0$, with generators at $t^4, t^4, t^6$ and relation at $t^{12}$).

```python
import mqtools as mq

c2_cartan = mq.pe("(z_1 + 1/z_1) * t", order=12)
c2_fund = mq.pe("(z_1 + z_2) * t", order=12)
hs_a2 = c2_cartan.integrate("Z3", fugacities="z_1")
hs_d4 = c2_fund.integrate(
    "BD2", fugacities="z_1, z_2", representation="fundamental"
)
print("C^2 / Z3  (A2): PL =", hs_a2.pl())
print("C^2 / BD2 (D4): PL =", hs_d4.pl())
```

```text
C^2 / Z3  (A2): PL = t**2 + 2*t**3 - t**6
C^2 / BD2 (D4): PL = 2*t**4 + t**6 - t**12
```

### 5.2 Exceptional Binary Polyhedral Quotients ($E_6$ and $E_7$)

On the binary tetrahedral group $\mathrm{BT}$ ($\lvert \mathrm{BT} \rvert = 24$) and binary octahedral group $\mathrm{BO}$ ($\lvert \mathrm{BO} \rvert = 48$), Molien averaging up to $t^{12}$ isolates the Klein invariant generators of $\mathbb{C}^2/\mathrm{BT}$ at degrees $(6, 8, 12)$ and the leading generators of $\mathbb{C}^2/\mathrm{BO}$ at degrees $(8, 12)$.

```python
import mqtools as mq

c2_fund = mq.pe("(z_1 + z_2) * t", order=12)
hs_e6 = c2_fund.integrate(
    "BT", fugacities="z_1, z_2", representation="fundamental"
)
hs_e7 = c2_fund.integrate(
    "BO", fugacities="z_1, z_2", representation="fundamental"
)
print("C^2 / BT (E6) HS:", hs_e6, "| PL:", hs_e6.pl())
print("C^2 / BO (E7) HS:", hs_e7, "| PL:", hs_e7.pl())
```

```text
C^2 / BT (E6) HS: 1 + t**6 + t**8 + 2*t**12 | PL: t**6 + t**8 + t**12
C^2 / BO (E7) HS: 1 + t**8 + t**12 | PL: t**8 + t**12
```

---

## 6. Permutation Symmetries & Isotypic Projections

When a series depends on $n$ interchangeable fugacities $z_1, \dots, z_n$ or carries a user-defined finite group action, [`integrate_series`](../reference/hilbert_series.md#mqtools.integrate_series) supports symmetric groups `"Sn"`, alternating groups `"Altn"`, non-trivial character projections `irrep_chi`, and custom conjugacy-class eigenvalues.

### 6.1 Symmetric, Alternating & Sign-Isotypic Projections

Restricting $S_3$ to its index-$2$ alternating subgroup $\mathrm{Alt}_3 \cong \mathbb{Z}_3$ splits the $\mathrm{Alt}_3$-invariant ring into the direct sum of the $S_3$ trivial singlet (`[1, 1, 1]`) and the $S_3$ sign representation (`irrep_chi=[1, -1, 1]`, generated by the Vandermonde determinant at $t^3$).

```python
import mqtools as mq

poly3 = mq.pe("(z_1 + z_2 + z_3) * t", order=4)
hs_s3_triv = poly3.integrate("S3", fugacities="z_1, z_2, z_3")
hs_s3_sign = poly3.integrate(
    "S3", fugacities="z_1, z_2, z_3", irrep_chi=[1, -1, 1]
)
hs_alt3 = poly3.integrate("Alt3", fugacities="z_1, z_2, z_3")
print("S3 singlet (trivial):     ", hs_s3_triv)
print("S3 sign isotypic:         ", hs_s3_sign)
print("Alt3 == S3_triv + S3_sign:", hs_alt3 == hs_s3_triv + hs_s3_sign)
```

```text
S3 singlet (trivial):      1 + t + 2*t**2 + 3*t**3 + 4*t**4
S3 sign isotypic:          t**3 + t**4
Alt3 == S3_triv + S3_sign: True
```

### 6.2 Custom Finite Matrix Groups (`conjugacy_classes`)

Arbitrary abelian or non-abelian diagonalizable actions are specified through `conjugacy_classes=[(class_size, [lambda_1, ..., lambda_k]), ...]`: passing the four $\mathbb{Z}_4 \subset \mathrm{SU}(2)$ eigenvalue pairs $\{(1, 1), (-1, -1), (\mathrm{i}, -\mathrm{i}), (-\mathrm{i}, \mathrm{i})\}$ on $\mathbb{C}^2$ recovers the $A_3$ Kleinian hypersurface $\mathrm{PL} = t^2 + 2t^4 - t^8$.

```python
import sympy as sp
import mqtools as mq

c2_fund = mq.pe("(z_1 + z_2) * t", order=8)
z4_classes = [
    (1, [1, 1]),
    (1, [-1, -1]),
    (1, [sp.I, -sp.I]),
    (1, [-sp.I, sp.I]),
]
hs_custom_z4 = mq.integrate_series(
    c2_fund, fugacities="z_1, z_2", conjugacy_classes=z4_classes
)
print("Custom Z4 on C^2 (A3): HS =", hs_custom_z4)
print("Custom Z4 on C^2 (A3): PL =", hs_custom_z4.pl())
```

```text
Custom Z4 on C^2 (A3): HS = 1 + t**2 + 3*t**4 + 3*t**6 + 5*t**8
Custom Z4 on C^2 (A3): PL = t**2 + 2*t**4 - t**8
```
