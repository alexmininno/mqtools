# 14. Twisted Affine Algebras, Kac Automorphisms & Chevalley Lifts

In this guide, we study the Kac--Moody algebras $\mathfrak{g}^{(\ell)}$ in `mqtools`, together with Kac's classification of automorphisms of finite order and the Chevalley lift on diagram symmetries. We use these routines to determine the subalgebra preserved by the spin-$1$ flavor currents on the Coulomb branch ([`SeriesResult`](../reference/series_result.md#mqtools.SeriesResult)) of a wreathed [`Quiver`](../reference/quiver.md#mqtools.Quiver).

---

## 1. Twisted Affine Kac--Moody Algebras $\mathfrak{g}^{(\ell)}$

A simple Lie algebra $\mathfrak{g}$ over $\mathbb{C}$ equipped with a diagram automorphism $\vartheta \in \mathrm{Out}(\mathfrak{g})$ of order $\ell \in \{1, 2, 3\}$ defines the Kac--Moody algebra $\mathfrak{g}^{(\ell)}$, which is untwisted for $\ell = 1$ and twisted for $\ell > 1$. Only simply-laced algebras admit $\ell > 1$. Whereas $\ell = 1$ gives the untwisted series ($A_n^{(1)}$--$D_n^{(1)}$, $E_{6,7,8}^{(1)}$, $F_4^{(1)}$, $G_2^{(1)}$), $\mathbb{Z}_2$ folding at $\ell = 2$ produces $A_{2n}^{(2)}$ and $A_{2n-1}^{(2)}$ together with $D_{n+1}^{(2)}$ and $E_6^{(2)}$, while triality at $\ell = 3$ gives $D_4^{(3)}$. The generalized Cartan matrix $A^{(\ell)}$ of size $(p + 1) \times (p + 1)$ has rank $p$, so that its left and right kernels over $\mathbb{Z}$ define the coprime Kac marks $a = (a_0, \dots, a_p)$ and comarks $a^\vee = (a_0^\vee, \dots, a_p^\vee)$ satisfying

$$
\sum_{i=0}^{p} a_i\, A_{ij}^{(\ell)} = 0 \, , \qquad \sum_{j=0}^{p} A_{ij}^{(\ell)}\, a_j^\vee = 0 \, . \tag{1}
$$

### 1.1 Admissible Twist Orders, Kac Marks & Dual Comarks

[`mq.valid_affine_twists`](../reference/lie_algebras.md#mqtools.valid_affine_twists) lists the admissible orders $\ell$ for $\mathfrak{g}$, while [`mq.kac_marks`](../reference/lie_algebras.md#mqtools.kac_marks) (or [`mq.affine_marks`](../reference/lie_algebras.md#mqtools.affine_marks)) computes the Kac marks for `dual=False` and the comarks for `dual=True`.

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

Node $0$ of $\mathfrak{g}^{(\ell)}$ is normalized in `mqtools` to $a_0 = 1$ so that deleting node $0$ recovers $\mathfrak{g}^\vartheta$. This normalization reverses nodes $0 \leftrightarrow k$ on $A_{2k}^{(2)}$ ($k \ge 1$). Setting $a_0 = 1$ gives $a = (1, 2, \dots, 2)$ and $a^\vee = (2, \dots, 2, 1)$ with $\mathfrak{g}^\vartheta = \mathfrak{so}(2k+1)$ ($B_k$) [Kac 1990, Theorem 8.6], whereas choosing $a_0 = 2$ and $a_0^\vee = 1$ as in [Kac 1990, Table Aff 2] leaves $\mathfrak{usp}(2k)$ ($C_k$) when node $0$ is removed.

### 1.2 Generalized Twisted Affine Cartan Matrices

We construct $A^{(\ell)}$ for any admissible twist $\ell$ with [`RootSpace.affine_cartan_matrix`](../reference/lie_algebras.md#mqtools.RootSpace.affine_cartan_matrix), allowing us to check both kernel relations in (1) on $E_6^{(2)}$.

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

For a simple Lie algebra $\mathfrak{g}$ with simply connected group $\widetilde{G}$, the automorphism group $\mathrm{Aut}(\widetilde{D}(\mathfrak{g}))$ of the affine Dynkin diagram $\widetilde{D}(\mathfrak{g})$ of $\mathfrak{g}^{(1)}$ decomposes as the semidirect product

$$
\mathrm{Aut}\bigl(\widetilde{D}(\mathfrak{g})\bigr) \cong \Omega(\mathfrak{g}) \rtimes \mathrm{Out}(\mathfrak{g}) \, , \qquad \Omega(\mathfrak{g}) \cong Z(\widetilde{G}) \, , \tag{2}
$$

where $\mathrm{Out}(\mathfrak{g}) = \mathrm{Aut}(\mathfrak{g}) / \mathrm{Inn}(\mathfrak{g})$ fixes node $0$ and $\Omega(\mathfrak{g})$ acts transitively on the minuscule nodes ($a_i = 1$).

### 2.1 Outer Automorphisms vs. Full Affine Diagram Symmetries

[`mq.outer_automorphism_group`](../reference/lie_algebras.md#mqtools.outer_automorphism_group) returns the group $\mathrm{Out}(\mathfrak{g})$ of symmetries of the finite Dynkin diagram, which equals $\mathbb{Z}_2$ on $A_{n \ge 2}$ and $D_{n \ge 5}$ as well as $E_6$, and enhances to $S_3$ on $D_4$ by triality. Here, every other simple Lie algebra has trivial $\mathrm{Out}(\mathfrak{g})$. [`mq.affine_diagram_automorphisms`](../reference/lie_algebras.md#mqtools.affine_diagram_automorphisms), on the other hand, constructs the [`SymmetryGroup`](../reference/core.md#mqtools.SymmetryGroup) $\mathrm{Aut}(\widetilde{D}(\mathfrak{g}))$ of order $\lvert Z(\widetilde{G}) \rvert \cdot \lvert \mathrm{Out}(\mathfrak{g}) \rvert$.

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

We isolate the normal subgroup $\Omega(\mathfrak{g}) \cong Z(\widetilde{G})$ of permutations of $\widetilde{D}(\mathfrak{g})$ that lift to $\mathrm{Inn}(\mathfrak{g})$ by passing `inner_only=True` to [`mq.affine_diagram_automorphisms`](../reference/lie_algebras.md#mqtools.affine_diagram_automorphisms).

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

By Kac's theorem [Helgason 1978, Chapter X; Kac 1990, Chapter 8], every conjugacy class of automorphisms $\sigma \in \mathrm{Aut}(\mathfrak{g})$ of finite order $m$ is parametrized on the Dynkin diagram of $\mathfrak{g}^{(\ell)}$ by a twist $\ell \in \{1, 2, 3\}$ and coprime integers $\mathbf{s} = (s_0, s_1, \dots, s_p)$ satisfying

$$
m = \ell \sum_{i=0}^{p} a_i s_i \, , \qquad \gcd(s_0, s_1, \dots, s_p) = 1 \, . \tag{3}
$$

Deleting positive labels isolates $\mathfrak{g}^\sigma$. More precisely, the subdiagram $\{i \mid s_i = 0\}$ generates the semisimple part of $\mathfrak{g}^\sigma = \{x \in \mathfrak{g} \mid \sigma(x) = x\}$, accompanied by $\mathfrak{u}(1)^k$ of rank $k = \lvert \{i \mid s_i > 0\} \rvert - 1$. Note that `.grading_dimensions` records the eigenspace dimensions in $\mathfrak{g} = \bigoplus_{q=0}^{m-1} \mathfrak{g}_q$, where $\sigma$ acts on $\mathfrak{g}_q$ with eigenvalue $e^{2\pi i q / m}$.

### 3.1 Enumerating Finite-Order Conjugacy Classes (`kac_automorphisms`)

We list all [`KacAutomorphism`](../reference/lie_algebras.md#mqtools.KacAutomorphism) classes of order $m$ using [`mq.kac_automorphisms`](../reference/lie_algebras.md#mqtools.kac_automorphisms). For $m = 2$ on $\mathfrak{e}_6$, this gives two inner involutions ($\ell = 1$) fixing $\mathfrak{so}(10) \oplus \mathfrak{u}(1)$ ($\dim = 46$) and $\mathfrak{su}(2) \oplus \mathfrak{su}(6)$ ($\dim = 38$), together with two outer involutions ($\ell = 2$) fixing $\mathfrak{f}_4$ ($\dim = 52$) and $\mathfrak{usp}(8)$ ($\dim = 36$).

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

### 3.2 Kac Label Tuples & $\mathrm{Aut}(\mathfrak{g})$ vs. $\mathrm{Inn}(\mathfrak{g})$ Conjugacy

[`mq.kac_automorphism`](../reference/lie_algebras.md#mqtools.kac_automorphism) constructs a single [`KacAutomorphism`](../reference/lie_algebras.md#mqtools.KacAutomorphism) from its Kac labels $\mathbf{s}$, whereas `kac_automorphisms` defaults to `conjugacy="aut"` and identifies label tuples up to the action of $\mathrm{Aut}(\mathfrak{g}^{(\ell)})$ on the affine diagram. When `conjugacy="inn"` is selected, untwisted ($\ell = 1$) tuples fold only under $\Omega(\mathfrak{g})$, separating all four inner involutions of $D_4$ rather than identifying spinor nodes related by triality. For $\ell \ge 2$, inner conjugacy classifies orbits inside the outer coset $D_4^{(2)}$ rather than over all three involution cosets of $\mathrm{Out}(D_4) \cong S_3$.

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

## 4. Chevalley Lift & Wreathed Coulomb Branches

The Chevalley lift ([`mq.canonical_automorphism_lift`](../reference/lie_algebras.md#mqtools.canonical_automorphism_lift), returning an [`AffineDiagramHomomorphism`](../reference/lie_algebras.md#mqtools.AffineDiagramHomomorphism)) constructs an integer representation $\rho : \mathrm{Aut}(\mathfrak{g}^{(1)}) \to \mathrm{GL}(\mathfrak{g})$ on the Chevalley basis $\{H_i, E_\alpha\}$ of $\mathfrak{g}$ [Carter 2005; Reeder 2012]. For any diagram subgroup $\Gamma \subseteq \mathrm{Aut}(\mathfrak{g}^{(1)})$, the Reynolds projector reads

$$
P_\Gamma = \frac{1}{\lvert \Gamma \rvert} \sum_{\gamma \in \Gamma} \rho(\gamma) \, , \tag{4}
$$

and its image $\mathfrak{g}^\Gamma = \operatorname{im} P_\Gamma$ identifies the subalgebra preserved by $\Gamma$.

### 4.1 Chevalley Representation Matrices & Subgroup Fixed Algebras

[`AffineDiagramHomomorphism.subgroups_summary`](../reference/lie_algebras.md#mqtools.AffineDiagramHomomorphism.subgroups_summary) classifies all conjugacy classes of subgroups $\Gamma \subseteq \mathrm{Aut}(\mathfrak{g}^{(1)})$, recording whether each subgroup lifts into $\mathrm{Inn}(\mathfrak{g})$ together with the dimension and Cartan label of $\mathfrak{g}^\Gamma$.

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

[`hom.fixed_point_subalgebra(subgroup, quiver=q)`](../reference/lie_algebras.md#mqtools.AffineDiagramHomomorphism.fixed_point_subalgebra) accepts `quiver=q` so that the vertices of $Q$ are aligned with the numbering of $\widetilde{D}(\mathfrak{g})$ before applying (4). For unframed ADE quivers $\mathfrak{g}^{(1)} \rtimes \Gamma$ of unitary nodes at minimal rank ($k = 1$), $\dim \mathfrak{g}^\Gamma$ reproduces the $\mathcal{O}(t)$ spin-$1$ current count of the wreathed Coulomb branch along $D_4 \to B_3 \to G_2 \to A_2$. On tree-shaped $D_n^{(1)}$ ($n \ge 4$) and $E_{6,7,8}^{(1)}$ quivers, every diagram automorphism fixes the high-comark branching hub, where `wreathed_hs` decouples $\mathrm{U}(1)_{\text{diag}}$ by default. On unframed $A_n^{(1)}$ cycles, any explicit `decoupling_node` must lie in `sg.fixed_nodes` whenever $H$ fixes at least one vertex, whereas freely acting cyclic shifts have no fixed vertex and factor $(1 - t)$ outside the cycle product—still reproducing $\dim \mathfrak{g}^{\rho(H)}$ at $\mathcal{O}(t)$, though transitive shifts fold all vertices into a single orbit ($k = 0$) with no manifest Cartan fugacities.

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
