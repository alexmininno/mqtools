# 14. Twisted Affine Algebras, Kac Automorphisms & Chevalley Lifts

In this guide, we study twisted affine Kac--Moody algebras $\mathfrak{g}^{(\ell)}$, Kac's classification of finite-order Lie algebra automorphisms, and Carter's Chevalley lift in `mqtools`. Together, these constructions relate Dynkin diagram symmetries to the global symmetry folding seen in the Coulomb branch [`SeriesResult`](../reference/series_result.md#mqtools.SeriesResult) of a wreathed [`Quiver`](../reference/quiver.md#mqtools.Quiver).

---

## 1. Twisted Affine Kac--Moody Algebras $\mathfrak{g}^{(\ell)}$

Given a simple complex Lie algebra $\mathfrak{g}$ and a diagram automorphism $\vartheta \in \mathrm{Out}(\mathfrak{g})$ of order $\ell \in \{1, 2, 3\}$, the $\vartheta$-twisted loop algebra defines the affine Kac--Moody algebra $\mathfrak{g}^{(\ell)}$. Only simply-laced algebras ($A_n, D_n, E_6$) admit $\ell > 1$:

- **$\ell = 1$ (Untwisted)**: $A_n^{(1)}, B_n^{(1)}, C_n^{(1)}, D_n^{(1)}, E_{6,7,8}^{(1)}, F_4^{(1)}, G_2^{(1)}$.
- **$\ell = 2$ ($\mathbb{Z}_2$-Twisted)**: $A_{2n}^{(2)}, A_{2n-1}^{(2)}, D_{n+1}^{(2)}, E_6^{(2)}$.
- **$\ell = 3$ ($\mathbb{Z}_3$-Twisted Triality)**: $D_4^{(3)}$.

The generalized $(p + 1) \times (p + 1)$ affine Cartan matrix $A^{(\ell)}$ has a one-dimensional integer left kernel spanned by the coprime Kac marks $a = (a_0, \dots, a_p)$. Its right kernel is spanned by the dual Kac comarks $a^\vee = (a_0^\vee, \dots, a_p^\vee)$, so that

$$
\sum_{i=0}^{p} a_i\, A_{ij}^{(\ell)} = 0 \, , \qquad \sum_{j=0}^{p} A_{ij}^{(\ell)}\, a_j^\vee = 0 \, . \tag{1}
$$

### 1.1 Admissible Twist Orders, Kac Marks & Dual Comarks

Let us first inspect the admissible twist orders $\ell$ of a simple Lie algebra using [`mq.valid_affine_twists`](../reference/lie_algebras.md#mqtools.valid_affine_twists). For each twist, [`mq.kac_marks`](../reference/lie_algebras.md#mqtools.kac_marks) (or [`mq.affine_marks`](../reference/lie_algebras.md#mqtools.affine_marks)) computes the Kac marks when `dual=False` and the dual Kac comarks when `dual=True`.

```python
import mqtools as mq

for alg in ["A4", "D4", "E6"]:
    for ell in mq.valid_affine_twists(alg):
        a = mq.kac_marks(alg, twist=ell)
        av = mq.kac_marks(alg, twist=ell, dual=True)
        if ell > 1 or alg == "D4":
            print(f"{alg}^({ell}) | marks a={a} | comarks a^v={av}")
```

```text
A4^(2) | marks a=(1, 2, 2) | comarks a^v=(2, 2, 1)
D4^(1) | marks a=(1, 1, 2, 1, 1) | comarks a^v=(1, 1, 2, 1, 1)
D4^(2) | marks a=(1, 1, 1, 1) | comarks a^v=(1, 2, 2, 1)
D4^(3) | marks a=(1, 2, 1) | comarks a^v=(1, 2, 3)
E6^(2) | marks a=(1, 2, 3, 2, 1) | comarks a^v=(1, 2, 3, 4, 2)
```

Throughout `mqtools`, node $0$ of $\mathfrak{g}^{(\ell)}$ is normalized with $a_0 = 1$, so deleting node $0$ gives the fixed-point subalgebra $\mathfrak{g}^\vartheta$. In the case of $A_{2k}^{(2)}$ ($k \ge 1$), this convention sets $a = (1, 2, \dots, 2)$ and $a^\vee = (2, \dots, 2, 1)$ with $\mathfrak{g}^\vartheta = B_k$ (Kac 1990, Chapter 8, Theorem 8.6). Note that this reverses nodes $0 \leftrightarrow k$ compared with the alternative labeling where $a_0 = 2$, $a_0^\vee = 1$, and deleting node $0$ gives $C_k$ (Kac 1990, Chapter 4, Table Aff 2).

### 1.2 Generalized Twisted Affine Cartan Matrices

The method [`RootSpace.affine_cartan_matrix`](../reference/lie_algebras.md#mqtools.RootSpace.affine_cartan_matrix) constructs $A^{(\ell)}$ for any admissible twist $\ell$. Using $E_6^{(2)}$ as an example, we can check both the left null-root and right dual-comark relations in `(1)`.

```python
import mqtools as mq

rs_e6 = mq.RootSpace("E6")
A_tw = rs_e6.affine_cartan_matrix(twist=2)
a = mq.kac_marks("E6", twist=2)
av = mq.kac_marks("E6", twist=2, dual=True)
print(
    "E6^(2) Cartan shape:",
    A_tw.shape,
    "| diag:",
    tuple(int(x) for x in A_tw.diagonal()),
)
print("Left null a @ A^(2)  :", tuple(int(x) for x in (a @ A_tw)))
print("Right null A^(2) @ a^v:", tuple(int(x) for x in (A_tw @ av)))
```

```text
E6^(2) Cartan shape: (5, 5) | diag: (2, 2, 2, 2, 2)
Left null a @ A^(2)  : (0, 0, 0, 0, 0)
Right null A^(2) @ a^v: (0, 0, 0, 0, 0)
```

---

## 2. Finite vs. Affine Diagram Automorphisms

For a simple Lie algebra $\mathfrak{g}$ with universal cover $\widetilde{G}$, the automorphism group $\mathrm{Aut}(\widetilde{D}(\mathfrak{g}))$ of the untwisted affine Dynkin diagram $\widetilde{D}(\mathfrak{g})$ decomposes as the semidirect product

$$
\mathrm{Aut}\bigl(\widetilde{D}(\mathfrak{g})\bigr) \cong \Omega(\mathfrak{g}) \rtimes \mathrm{Out}(\mathfrak{g}) \, , \qquad \Omega(\mathfrak{g}) \cong Z(\widetilde{G}) \, , \tag{2}
$$

where $\mathrm{Out}(\mathfrak{g}) = \mathrm{Aut}(\mathfrak{g}) / \mathrm{Inn}(\mathfrak{g})$ fixes the affine node $0$ and $\Omega(\mathfrak{g})$ acts transitively on the minuscule nodes ($a_i = 1$).

### 2.1 Outer Automorphisms vs. Full Affine Diagram Symmetries

The function [`mq.outer_automorphism_group`](../reference/lie_algebras.md#mqtools.outer_automorphism_group) returns the finite diagram symmetry group $\mathrm{Out}(\mathfrak{g})$, which is $\mathbb{Z}_2$ for $A_{n \ge 2}$, $D_{n \ge 5}$, and $E_6$, $S_3$ for $D_4$, and trivial otherwise. By contrast, [`mq.affine_diagram_automorphisms`](../reference/lie_algebras.md#mqtools.affine_diagram_automorphisms) returns the full [`SymmetryGroup`](../reference/core.md#mqtools.SymmetryGroup) $\mathrm{Aut}(\mathfrak{g}^{(1)})$ of order $\lvert Z(\widetilde{G}) \rvert \cdot \lvert \mathrm{Out}(\mathfrak{g}) \rvert$.

```python
import mqtools as mq

for alg in ["A3", "D4", "E6", "E7", "E8"]:
    out_g = mq.outer_automorphism_group(alg)
    aff_g = mq.affine_diagram_automorphisms(alg)
    print(
        f"{alg:3s} | Out(g) = {out_g.name:4s} (order {out_g.order:2d}) | "
        f"Aut(g^(1)) = {aff_g.name:7s} (order {aff_g.order:2d})"
    )
```

```text
A3  | Out(g) = Z2   (order  2) | Aut(g^(1)) = D4      (order  8)
D4  | Out(g) = S3   (order  6) | Aut(g^(1)) = S4      (order 24)
E6  | Out(g) = Z2   (order  2) | Aut(g^(1)) = S3      (order  6)
E7  | Out(g) = 1    (order  1) | Aut(g^(1)) = Z2      (order  2)
E8  | Out(g) = 1    (order  1) | Aut(g^(1)) = 1       (order  1)
```

### 2.2 Inner Minuscule Center Translations (`inner_only=True`)

Passing `inner_only=True` to [`mq.affine_diagram_automorphisms`](../reference/lie_algebras.md#mqtools.affine_diagram_automorphisms) isolates the normal abelian subgroup $\Omega(\mathfrak{g}) \cong Z(\widetilde{G})$ of affine diagram permutations that lift to inner automorphisms of $\mathfrak{g}$.

```python
import mqtools as mq

for alg in ["A3", "D4", "E6"]:
    inn_g = mq.affine_diagram_automorphisms(alg, inner_only=True)
    print(
        f"{alg} inner shifts Omega(g): {inn_g.name:7s} (order {inn_g.order}) | "
        f"cycles={inn_g.cycle_strings()}"
    )
```

```text
A3 inner shifts Omega(g): Z4      (order 4) | cycles=['id', '(0 1 2 3)', '(0 3 2 1)', '(0 2)(1 3)']
D4 inner shifts Omega(g): Z2 x Z2 (order 4) | cycles=['id', '(0 1)(3 4)', '(0 3)(1 4)', '(0 4)(1 3)']
E6 inner shifts Omega(g): Z3      (order 3) | cycles=['id', '(0 1 6)(2 3 5)', '(0 6 1)(2 5 3)']
```

---

## 3. Kac Classification of Finite-Order Automorphisms

By **Kac's Theorem** (Helgason 1978, Chapter X; Kac 1990, Chapter 8), every conjugacy class of finite-order automorphisms $\sigma \in \mathrm{Aut}(\mathfrak{g})$ of order $m$ is parametrized up to conjugation by a twist order $\ell \in \{1, 2, 3\}$ and coprime non-negative integers $\mathbf{s} = (s_0, s_1, \dots, s_p)$ on the nodes of $\mathfrak{g}^{(\ell)}$ satisfying

$$
m = \ell \sum_{i=0}^{p} a_i s_i \, , \qquad \gcd(s_0, s_1, \dots, s_p) = 1 \, . \tag{3}
$$

From the **zero nodes** $\{i \mid s_i = 0\}$, we read off the fixed-point subalgebra $\mathfrak{g}^\sigma = \{x \in \mathfrak{g} \mid \sigma(x) = x\}$: its semisimple part $\mathfrak{g}_{\text{ss}}^\sigma$ has the Dynkin diagram formed by all nodes with $s_i = 0$, while its central $\mathfrak{u}(1)^k$ factor has rank $k = \lvert \{i \mid s_i > 0\} \rvert - 1$. In addition, `.grading_dimensions` records the dimensions of the eigenspaces in $\mathfrak{g} = \bigoplus_{k=0}^{m-1} \mathfrak{g}_k$, where $\sigma\rvert_{\mathfrak{g}_k} = e^{2\pi i k / m}$.

### 3.1 Enumerating Finite-Order Conjugacy Classes (`kac_automorphisms`)

We can list all order-$m$ [`KacAutomorphism`](../reference/lie_algebras.md#mqtools.KacAutomorphism) classes with [`mq.kac_automorphisms`](../reference/lie_algebras.md#mqtools.kac_automorphisms). Setting $m = 2$ on $\mathfrak{e}_6$ reproduces the four standard involutions: two inner involutions ($\ell = 1$) fixing $\mathfrak{so}(10) \oplus \mathfrak{u}(1)$ ($\dim = 46$) and $\mathfrak{su}(2) \oplus \mathfrak{su}(6)$ ($\dim = 38$), and two outer involutions ($\ell = 2$) fixing $\mathfrak{f}_4$ ($\dim = 52$) and $\mathfrak{usp}(8)$ ($\dim = 36$).

```python
import mqtools as mq

for auto in mq.kac_automorphisms("E6", order=2):
    print(
        f"twist={auto.twist}, s={auto.kac_labels} | "
        f"fixed={auto.fixed_subalgebra:7s} | grading={auto.grading_dimensions}"
    )
```

```text
twist=1, s=(1, 1, 0, 0, 0, 0, 0) | fixed=D5 + U1 | grading=(46, 32)
twist=1, s=(0, 0, 1, 0, 0, 0, 0) | fixed=A1 + A5 | grading=(38, 40)
twist=2, s=(1, 0, 0, 0, 0) | fixed=F4      | grading=(52, 26)
twist=2, s=(0, 0, 0, 0, 1) | fixed=C4      | grading=(36, 42)
```

![Twisted Affine and Kac Automorphism Diagrams](../assets/images/twisted_affine_and_kac_diagrams.png)

### 3.2 Direct Kac Coordinates & $\mathrm{Aut}(\mathfrak{g})$ vs. $\mathrm{Inn}(\mathfrak{g})$ Conjugacy

To inspect a single class, [`mq.kac_automorphism`](../reference/lie_algebras.md#mqtools.kac_automorphism) builds a [`KacAutomorphism`](../reference/lie_algebras.md#mqtools.KacAutomorphism) from its Kac label tuple. In `kac_automorphisms`, the default `conjugacy="aut"` identifies Kac tuples under the full group $\mathrm{Aut}(\mathfrak{g}^{(\ell)})$. Setting `conjugacy="inn"` instead folds untwisted ($\ell = 1$) tuples only by the inner minuscule shifts $\Omega(\mathfrak{g})$, separating all four inner order-$2$ classes of $D_4$ (while for $\ell > 1$ it classifies classes within the pinned outer coset $D_4^{(2)}$ rather than listing all three involution cosets of $\mathrm{Out}(D_4) \cong S_3$).

```python
import mqtools as mq

ka = mq.kac_automorphism("E6", (0, 0, 1, 0, 0, 0, 0), twist=1)
aut_d4 = mq.kac_automorphisms("D4", order=2, conjugacy="aut")
inn_d4 = mq.kac_automorphisms("D4", order=2, conjugacy="inn")
print(
    f"E6 s={ka.kac_labels}: inner={ka.is_inner}, "
    f"semisimple={ka.fixed_semisimple_part}, u(1)_rk={ka.fixed_u1_rank}"
)
print(
    f"D4 order-2 classes: conjugacy='aut' -> {len(aut_d4)}, "
    f"conjugacy='inn' -> {len(inn_d4)}"
)
print("D4 inner-conjugacy labels:", [x.kac_labels for x in inn_d4])
```

```text
E6 s=(0, 0, 1, 0, 0, 0, 0): inner=True, semisimple=A1 + A5, u(1)_rk=0
D4 order-2 classes: conjugacy='aut' -> 4, conjugacy='inn' -> 6
D4 inner-conjugacy labels: [(1, 1, 0, 0, 0), (1, 0, 0, 1, 0), (1, 0, 0, 0, 1), (0, 0, 1, 0, 0), (1, 0, 0, 0), (0, 1, 0, 0)]
```

---

## 4. Carter's Chevalley Lift & Wreathed Coulomb Branches

**Carter's Chevalley lift** ([`mq.canonical_automorphism_lift`](../reference/lie_algebras.md#mqtools.canonical_automorphism_lift) / [`AffineDiagramHomomorphism`](../reference/lie_algebras.md#mqtools.AffineDiagramHomomorphism)) constructs an integer matrix representation $\rho : \mathrm{Aut}(\mathfrak{g}^{(1)}) \to \mathrm{GL}(\mathfrak{g})$ on the Chevalley basis $\{H_i, E_\alpha\}$ of $\mathfrak{g}$. For any diagram symmetry subgroup $\Gamma \subset \mathrm{Aut}(\mathfrak{g}^{(1)})$, the Reynolds operator

$$
P_\Gamma = \frac{1}{\lvert \Gamma \rvert} \sum_{\gamma \in \Gamma} \rho(\gamma) \, , \tag{4}
$$

projects $\mathfrak{g}$ onto the fixed-point subalgebra $\mathfrak{g}^\Gamma = \operatorname{im} P_\Gamma$.

### 4.1 Chevalley Representation Matrices & Subgroup Fixed Algebras

On any lift object, [`AffineDiagramHomomorphism.subgroups_summary`](../reference/lie_algebras.md#mqtools.AffineDiagramHomomorphism.subgroups_summary) classifies all conjugacy classes of subgroups $\Gamma \subseteq \mathrm{Aut}(\mathfrak{g}^{(1)})$. For each class, it checks whether $\Gamma$ lifts into $\mathrm{Inn}(\mathfrak{g})$ and computes both the dimension and the Cartan label of $\mathfrak{g}^\Gamma$.

```python
import mqtools as mq

hom_d4 = mq.canonical_automorphism_lift("D4")
rows = hom_d4.subgroups_summary()
for row in [rows[0], rows[1], rows[2], rows[3], rows[-1]]:
    print(
        f"order={row['order']:2d} | inner={str(row['is_inner']):5s} | "
        f"fixed_dim={row['fixed_dimension']:2d} | fixed_alg={row['fixed_subalgebra']}"
    )
```

```text
order= 1 | inner=True  | fixed_dim=28 | fixed_alg=D4
order= 2 | inner=False | fixed_dim=21 | fixed_alg=B3
order= 2 | inner=True  | fixed_dim=16 | fixed_alg=A3 + U1
order= 3 | inner=False | fixed_dim=14 | fixed_alg=G2
order=24 | inner=False | fixed_dim= 8 | fixed_alg=A2
```

### 4.2 Matching Wreathed Coulomb Branch Currents to $\mathfrak{g}^\Gamma$

Passing `quiver=q` to [`hom.fixed_point_subalgebra(subgroup, quiver=q)`](../reference/lie_algebras.md#mqtools.AffineDiagramHomomorphism.fixed_point_subalgebra) aligns the quiver node indices with the affine diagram. As a result, the projection `(4)` reproduces the $\mathcal{O}(t^1)$ spin-$1$ current count of unframed minimal ($k = 1$) ADE affine Dynkin quivers $\mathfrak{g}^{(1)} \rtimes \Gamma$ along the folding sequence $D_4 \to B_3 \to G_2 \to A_2$. On tree-shaped $D_n^{(1)}$ and $E_{6,7,8}^{(1)}$ quivers, a central $\Gamma$-invariant node is always available for overall $\mathrm{U}(1)$ decoupling; on unframed $A_n^{(1)}$ cycles, matching `wreathed_hs` to $\mathfrak{g}^{\hat{\rho}(H)}$ requires decoupling the overall $\mathrm{U}(1)$ at an $H$-invariant node (`decoupling_node in sg.fixed_nodes`).

```python
import mqtools as mq

q_d4 = mq.affine_dynkin_quiver("D4")
hom_d4 = mq.canonical_automorphism_lift("D4")
reps = {sg.name: sg for sg in q_d4.get_subgroups().representatives()}
for label in ["1", "Z2", "Z3", "S4"]:
    sg = reps[label]
    fa = hom_d4.fixed_point_subalgebra(sg, quiver=q_d4)
    hs_1 = q_d4.wreathed_hs(sg, order=1, refined=False).coeff(1)
    print(
        f"Gamma={sg.name:2s} (order {sg.order:2d}) -> "
        f"g^Gamma={fa:2s} | HS O(t^1)={hs_1}"
    )
```

```text
Gamma=1  (order  1) -> g^Gamma=D4 | HS O(t^1)=28
Gamma=Z2 (order  2) -> g^Gamma=B3 | HS O(t^1)=21
Gamma=Z3 (order  3) -> g^Gamma=G2 | HS O(t^1)=14
Gamma=S4 (order 24) -> g^Gamma=A2 | HS O(t^1)=8
```
