# 14. Twisted Affine Algebras, Kac Automorphisms & Chevalley Lifts

This guide covers twisted affine Kac--Moody algebras $\mathfrak{g}^{(\ell)}$, Kac's classification of finite-order automorphisms of simple Lie algebras, and Carter's canonical Chevalley lift of diagram automorphisms in `mqtools`, corresponding to [`tutorials/14_twisted_affine_algebras_kac_automorphisms_and_chevalley_lifts.py`](https://github.com/alexmininno/mqtools/blob/main/tutorials/14_twisted_affine_algebras_kac_automorphisms_and_chevalley_lifts.py).

---

## 1. Twisted Affine Kac--Moody Algebras $\mathfrak{g}^{(\ell)}$

Given a simple complex Lie algebra $\mathfrak{g}$ and a diagram automorphism $\vartheta \in \mathrm{Out}(\mathfrak{g})$ of order $\ell \in \{1, 2, 3\}$, the $\vartheta$-twisted loop algebra constructs the affine Kac--Moody algebra $\mathfrak{g}^{(\ell)}$. Only simply-laced algebras ($A_n, D_n, E_6$) admit $\ell > 1$:

- **$\ell = 1$ (Untwisted)**: $A_n^{(1)}, B_n^{(1)}, C_n^{(1)}, D_n^{(1)}, E_{6,7,8}^{(1)}, F_4^{(1)}, G_2^{(1)}$.
- **$\ell = 2$ ($\mathbb{Z}_2$-Twisted)**: $A_{2n}^{(2)}, A_{2n-1}^{(2)}, D_{n+1}^{(2)}, E_6^{(2)}$.
- **$\ell = 3$ ($\mathbb{Z}_3$-Twisted Triality)**: $D_4^{(3)}$.

Use [`valid_affine_twists`](../reference/lie_algebras.md#mqtools.valid_affine_twists), [`RootSpace.affine_cartan_matrix`](../reference/lie_algebras.md#mqtools.RootSpace.affine_cartan_matrix), and [`kac_marks`](../reference/lie_algebras.md#mqtools.kac_marks) to inspect twisted affine Cartan matrices and Kac labels:

```python
import mqtools as mq

for alg in ["A4", "A5", "D4", "E6"]:
    twists = mq.valid_affine_twists(alg)
    for ell in twists:
        marks = mq.kac_marks(alg, twist=ell)
        print(f"{alg}^({ell}) | Kac marks a = {marks} | sum = {sum(marks)}")
```

```text
A4^(1) | Kac marks a = (1, 1, 1, 1, 1) | sum = 5
A4^(2) | Kac marks a = (1, 2, 2) | sum = 5
A5^(1) | Kac marks a = (1, 1, 1, 1, 1, 1) | sum = 6
A5^(2) | Kac marks a = (1, 1, 2, 1) | sum = 5
D4^(1) | Kac marks a = (1, 1, 2, 1, 1) | sum = 6
D4^(2) | Kac marks a = (1, 1, 1, 1) | sum = 4
D4^(3) | Kac marks a = (1, 2, 1) | sum = 4
E6^(1) | Kac marks a = (1, 1, 2, 2, 3, 2, 1) | sum = 12
E6^(2) | Kac marks a = (1, 2, 3, 2, 1) | sum = 9
```

---

## 2. Finite vs. Affine Diagram Automorphisms

For a simple or semisimple Lie algebra $\mathfrak{g}$, `mqtools` distinguishes two diagram symmetry groups:

- [`outer_automorphism_group`](../reference/lie_algebras.md#mqtools.outer_automorphism_group): Returns the symmetries of the **finite** Dynkin diagram $\mathrm{Out}(\mathfrak{g}) = \mathrm{Aut}(\mathfrak{g}) / \mathrm{Inn}(\mathfrak{g})$ ($\mathbb{Z}_2$ for $A_{n \ge 2}, D_{n \ge 5}, E_6$; $S_3$ for $D_4$; trivial for $A_1, B_n, C_n, E_7, E_8, F_4, G_2$).
- [`affine_diagram_automorphisms`](../reference/lie_algebras.md#mqtools.affine_diagram_automorphisms): Returns the full automorphism group $\mathrm{Aut}(\hat{\Gamma})$ of the untwisted **affine** Dynkin diagram $\mathfrak{g}^{(1)}$, which is a semidirect product of the inner minuscule center translations $Z(\widetilde{G})$ and $\mathrm{Out}(\mathfrak{g})$:

```python
for alg in ["A3", "D4", "E6", "E7", "E8"]:
    out_g = mq.outer_automorphism_group(alg)
    aff_g = mq.affine_diagram_automorphisms(alg)
    print(f"{alg:3s} | |Out(g)| = {len(out_g):2d} | |Aut(g^(1))| = {len(aff_g):2d}")
```

```text
A3  | |Out(g)| =  2 | |Aut(g^(1))| =  8
D4  | |Out(g)| =  6 | |Aut(g^(1))| = 24
E6  | |Out(g)| =  2 | |Aut(g^(1))| =  6
E7  | |Out(g)| =  1 | |Aut(g^(1))| =  2
E8  | |Out(g)| =  1 | |Aut(g^(1))| =  1
```

---

## 3. Kac Classification of Finite-Order Automorphisms

By **Kac's Theorem** (Helgason Ch. X, Kac Ch. 8), every conjugacy class of finite-order automorphisms $\sigma \in \mathrm{Aut}(\mathfrak{g})$ of order $m$ is uniquely parameterized by:

1. A twist order $\ell \in \{1, 2, 3\}$ corresponding to the outer projection of $\sigma$, and
2. A tuple of non-negative coprime integers $\mathbf{s} = (s_0, s_1, \dots, s_p)$ on the nodes of the twisted affine diagram $\mathfrak{g}^{(\ell)}$ such that:

$$
m = \ell \sum_{i=0}^p a_i s_i, \qquad \gcd(s_0, s_1, \dots, s_p) = 1.
$$

The fixed-point subalgebra $\mathfrak{g}^\sigma = \{x \in \mathfrak{g} \mid \sigma(x) = x\}$ is read directly from the **zero nodes** $\{i \mid s_i = 0\}$: its semisimple part $\mathfrak{g}_{\text{ss}}^\sigma$ has the Dynkin diagram formed by all nodes with $s_i = 0$, while its central $\mathfrak{u}(1)^k$ factor has rank $k = |\{i \mid s_i > 0\}| - 1$. Furthermore, the eigenspace decomposition $\mathfrak{g} = \bigoplus_{k=0}^{m-1} \mathfrak{g}_k$ ($\sigma|_{\mathfrak{g}_k} = e^{2\pi i k / m}$) has dimensions `.grading_dimensions`.

Use [`kac_automorphisms`](../reference/lie_algebras.md#mqtools.kac_automorphisms) to enumerate all conjugacy classes of order $m$, or [`kac_automorphism`](../reference/lie_algebras.md#mqtools.kac_automorphism) to construct a specific class:

```python
for auto in mq.kac_automorphisms("E6", order=2):
    print(
        f"twist={auto.twist}, s={auto.kac_labels} | "
        f"fixed={auto.fixed_subalgebra:6s} | grading={auto.grading_dimensions}"
    )
```

```text
twist=1, s=(1, 1, 0, 0, 0, 0, 0) | fixed=D5 + U1 | grading=(46, 32)
twist=1, s=(0, 0, 1, 0, 0, 0, 0) | fixed=A1 + A5 | grading=(38, 40)
twist=2, s=(1, 0, 0, 0, 0) | fixed=F4     | grading=(52, 26)
twist=2, s=(0, 0, 0, 0, 1) | fixed=C4     | grading=(36, 42)
```

Here we immediately recover the four classic involutions of $\mathfrak{e}_6$: the two inner involutions ($\ell=1$) fixing $\mathfrak{so}(10) \oplus \mathfrak{u}(1)$ ($\dim = 46$) and $\mathfrak{su}(6) \oplus \mathfrak{su}(2)$ ($\dim = 38$), and the two outer involutions ($\ell=2$) fixing $\mathfrak{usp}(8)$ ($\dim = 36$) and $\mathfrak{f}_4$ ($\dim = 52$).

![Twisted Affine and Kac Automorphism Diagrams](../assets/images/twisted_affine_and_kac_diagrams.png)

> [!NOTE] $\mathrm{Aut}(\mathfrak{g})$ vs. $\mathrm{Inn}(\mathfrak{g})$ Conjugacy
> By default, `kac_automorphisms(..., conjugacy="aut")` folds Kac label tuples by symmetries of the twisted affine diagram $\mathrm{Aut}(\mathfrak{g}^{(\ell)})$, classifying automorphisms up to conjugation in $\mathrm{Aut}(\mathfrak{g})$. Passing `conjugacy="inn"` folds only by inner minuscule symmetries, distinguishing automorphisms that are outer-conjugate (such as spinor vs. cospinor involutions in $D_{2n}$).

---

## 4. Carter's Canonical Chevalley Lift & Wreathed Coulomb Branches

How does a physical permutation of nodes on an untwisted affine Dynkin quiver $\mathfrak{g}^{(1)}$ act on the Lie algebra $\mathfrak{g}$? Given a subgroup $\Gamma \subset \mathrm{Aut}(\mathfrak{g}^{(1)})$, **Carter's canonical Chevalley lift** ([`canonical_automorphism_lift`](../reference/lie_algebras.md#mqtools.canonical_automorphism_lift) / [`AffineDiagramHomomorphism`](../reference/lie_algebras.md#mqtools.AffineDiagramHomomorphism)) constructs an explicit representation $\rho : \mathrm{Aut}(\mathfrak{g}^{(1)}) \to \mathrm{GL}(\mathfrak{g})$ on the Chevalley basis $\{H_i, E_\alpha\}$ of $\mathfrak{g}$.

For any subgroup $\Gamma \subset \mathrm{Aut}(\mathfrak{g}^{(1)})$, the projector

$$
P_\Gamma = \frac{1}{|\Gamma|} \sum_{\gamma \in \Gamma} \rho(\gamma)
$$

projects $\mathfrak{g}$ onto the fixed-point subalgebra $\mathfrak{g}^\Gamma = \mathrm{im}\, P_\Gamma$. Physically, when an affine Dynkin quiver $\mathfrak{g}^{(1)}$ is wreathed by a subgroup $\Gamma$ of quiver automorphisms, the $\mathcal{O}(t^1)$ Coulomb branch global symmetry currents match $\mathfrak{g}^\Gamma$ (further adjusted if repeated legs carry non-trivial rank weights $k_i$):

```python
hom_d4 = mq.canonical_automorphism_lift("D4")
for row in hom_d4.subgroups_summary():
    print(
        f"order={row['order']:2d} | is_inner={str(row['is_inner']):5s} | "
        f"fixed_dim={row['fixed_dimension']:2d} | fixed_alg={row['fixed_subalgebra']}"
    )
```

```text
order= 1 | is_inner=True  | fixed_dim=28 | fixed_alg=D4
order= 2 | is_inner=False | fixed_dim=21 | fixed_alg=B3
order= 2 | is_inner=True  | fixed_dim=16 | fixed_alg=A3 + U1
order= 3 | is_inner=False | fixed_dim=14 | fixed_alg=G2
order= 4 | is_inner=False | fixed_dim=15 | fixed_alg=A3
order= 4 | is_inner=True  | fixed_dim=10 | fixed_alg=A2 + U1 + U1
order= 4 | is_inner=False | fixed_dim= 9 | fixed_alg=A2 + U1
order= 6 | is_inner=False | fixed_dim=14 | fixed_alg=G2
order= 8 | is_inner=False | fixed_dim= 9 | fixed_alg=A2 + U1
order=12 | is_inner=False | fixed_dim= 8 | fixed_alg=A2
order=24 | is_inner=False | fixed_dim= 8 | fixed_alg=A2
```

Passing `quiver=q` to [`hom.fixed_point_subalgebra(subgroup, quiver=q)`](../reference/lie_algebras.md#mqtools.AffineDiagramHomomorphism.fixed_point_subalgebra) automatically aligns the quiver node indices with the affine diagram and accounts for rank-$k$ symmetric product modes on permuted legs.
