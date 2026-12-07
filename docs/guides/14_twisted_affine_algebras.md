# 14. Twisted Affine Algebras, Kac Automorphisms & Chevalley Lifts

In this guide, we study twisted affine Kac--Moody algebras $\mathfrak{g}^{(\ell)}$ in `mqtools`. Together with Kac's classification of finite-order automorphisms and Carter's Chevalley lift, these constructions determine how Dynkin diagram symmetries fold global flavor currents on the Coulomb branch [`SeriesResult`](../reference/series_result.md#mqtools.SeriesResult) of a wreathed [`Quiver`](../reference/quiver.md#mqtools.Quiver).

---

## 1. Twisted Affine Kac--Moody Algebras $\mathfrak{g}^{(\ell)}$

A simple complex Lie algebra $\mathfrak{g}$ equipped with a diagram automorphism $\vartheta \in \mathrm{Out}(\mathfrak{g})$ of order $\ell \in \{1, 2, 3\}$ defines the twisted affine Kac--Moody algebra $\mathfrak{g}^{(\ell)}$ as a central extension of its $\vartheta$-twisted loop algebra. Nontrivial twists $\ell \ge 2$ exist only for simply-laced algebras. For $\ell = 1$, we recover the untwisted classical series ($A_n^{(1)}$, $B_n^{(1)}$, $C_n^{(1)}$, $D_n^{(1)}$) together with the exceptional affinizations ($E_{6,7,8}^{(1)}$, $F_4^{(1)}$, $G_2^{(1)}$), where the loop boundary conditions remain periodic around the circle. Triality at $\ell = 3$ produces $D_4^{(3)}$ alone. When $\ell = 2$, by contrast, $\mathbb{Z}_2$ diagram folding gives the four twisted families $A_{2n}^{(2)}$ and $A_{2n-1}^{(2)}$ together with $D_{n+1}^{(2)}$ and $E_6^{(2)}$, which exhaust all order-two outer loop algebras. Each generalized $(p + 1) \times (p + 1)$ affine Cartan matrix $A^{(\ell)}$ has rank $p$. We span its one-dimensional integer left kernel by the coprime Kac marks $a = (a_0, \dots, a_p)$ and its right kernel by the dual Kac comarks $a^\vee = (a_0^\vee, \dots, a_p^\vee)$, so that

$$
\sum_{i=0}^{p} a_i\, A_{ij}^{(\ell)} = 0 \, , \qquad \sum_{j=0}^{p} A_{ij}^{(\ell)}\, a_j^\vee = 0 \, . \tag{1}
$$

### 1.1 Admissible Twist Orders, Kac Marks & Dual Comarks

Let us inspect the admissible twist orders $\ell$ first. [`mq.valid_affine_twists`](../reference/lie_algebras.md#mqtools.valid_affine_twists) lists every valid $\ell$, while [`mq.kac_marks`](../reference/lie_algebras.md#mqtools.kac_marks) (or [`mq.affine_marks`](../reference/lie_algebras.md#mqtools.affine_marks)) computes the Kac marks for `dual=False` and the dual Kac comarks for `dual=True`.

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

Node $0$ of $\mathfrak{g}^{(\ell)}$ always satisfies $a_0 = 1$ in `mqtools`. In the case of $A_{2k}^{(2)}$ (with $k \ge 1$), deleting node $0$ from the twisted diagram therefore leaves the fixed-point subalgebra $\mathfrak{g}^\vartheta = B_k$ with marks $a = (1, 2, \dots, 2)$ and dual comarks $a^\vee = (2, \dots, 2, 1)$ (Kac 1990, Chapter 8, Theorem 8.6). Here, our indexing reverses nodes $0 \leftrightarrow k$ relative to Table Aff 2. Under that alternative Kac convention (Kac 1990, Chapter 4), one chooses $a_0 = 2$ and $a_0^\vee = 1$ at the zeroth node, so that removing node $0$ leaves the symplectic subalgebra $C_k$ instead of $B_k$.

### 1.2 Generalized Twisted Affine Cartan Matrices

We construct $A^{(\ell)}$ for any admissible twist $\ell$ with [`RootSpace.affine_cartan_matrix`](../reference/lie_algebras.md#mqtools.RootSpace.affine_cartan_matrix), which allows us to check both the left null-root relation and the right comark kernel in `(1)` on $E_6^{(2)}$.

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

[`mq.outer_automorphism_group`](../reference/lie_algebras.md#mqtools.outer_automorphism_group) returns the finite diagram symmetry group $\mathrm{Out}(\mathfrak{g})$. This group equals $\mathbb{Z}_2$ for $A_{n \ge 2}$ as well as for $D_{n \ge 5}$ and $E_6$, whereas $D_4$ enhances to the symmetric group $S_3$ by triality and all remaining simple Lie algebras have trivial outer automorphisms. [`mq.affine_diagram_automorphisms`](../reference/lie_algebras.md#mqtools.affine_diagram_automorphisms), on the other hand, constructs the full [`SymmetryGroup`](../reference/core.md#mqtools.SymmetryGroup) $\mathrm{Aut}(\mathfrak{g}^{(1)})$ of order $\lvert Z(\widetilde{G}) \rvert \cdot \lvert \mathrm{Out}(\mathfrak{g}) \rvert$.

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

We isolate the normal abelian subgroup $\Omega(\mathfrak{g}) \cong Z(\widetilde{G})$ of affine diagram permutations by passing `inner_only=True` to [`mq.affine_diagram_automorphisms`](../reference/lie_algebras.md#mqtools.affine_diagram_automorphisms). Every permutation in $\Omega(\mathfrak{g})$ lifts to $\mathrm{Inn}(\mathfrak{g})$.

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

Here, the zero nodes $\{i \mid s_i = 0\}$ determine $\mathfrak{g}^\sigma$. More precisely, the fixed-point subalgebra $\mathfrak{g}^\sigma = \{x \in \mathfrak{g} \mid \sigma(x) = x\}$ has a semisimple part $\mathfrak{g}_{\text{ss}}^\sigma$ whose Dynkin diagram consists of all nodes with $s_i = 0$. The remaining nonzero labels fix the abelian rank $k = \lvert \{i \mid s_i \ge 1\} \rvert - 1$ of its central $\mathfrak{u}(1)^k$ factor. The attribute `.grading_dimensions` records the eigenspace dimensions in the cyclic decomposition $\mathfrak{g} = \bigoplus_{k=0}^{m-1} \mathfrak{g}_k$, on which $\sigma$ acts with eigenvalue $e^{2\pi i k / m}$.

### 3.1 Enumerating Finite-Order Conjugacy Classes (`kac_automorphisms`)

We can enumerate all order-$m$ [`KacAutomorphism`](../reference/lie_algebras.md#mqtools.KacAutomorphism) classes using [`mq.kac_automorphisms`](../reference/lie_algebras.md#mqtools.kac_automorphisms). For $m = 2$ on $\mathfrak{e}_6$, this gives two inner involutions ($\ell = 1$) fixing $\mathfrak{so}(10) \oplus \mathfrak{u}(1)$ of dimension $46$ and $\mathfrak{su}(2) \oplus \mathfrak{su}(6)$ of dimension $38$, together with two outer involutions ($\ell = 2$). Those two outer classes fix $\mathfrak{f}_4$ ($\dim = 52$) and $\mathfrak{usp}(8)$ ($\dim = 36$).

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

Let us compare outer and inner equivalence next. [`mq.kac_automorphism`](../reference/lie_algebras.md#mqtools.kac_automorphism) constructs a single [`KacAutomorphism`](../reference/lie_algebras.md#mqtools.KacAutomorphism) from its integer Kac label tuple, whereas `kac_automorphisms` defaults to `conjugacy="aut"` and identifies label tuples up to the action of the full affine diagram group $\mathrm{Aut}(\mathfrak{g}^{(\ell)})$. With `conjugacy="inn"`, untwisted ($\ell = 1$) tuples fold only under $\Omega(\mathfrak{g})$. It separates all four inner order-$2$ classes of $D_4$ (instead of identifying triality-related spinor nodes), while for $\ell \ge 2$ it classifies orbits inside the pinned outer coset $D_4^{(2)}$ rather than over all three involution cosets of $\mathrm{Out}(D_4) \cong S_3$.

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

[`AffineDiagramHomomorphism.subgroups_summary`](../reference/lie_algebras.md#mqtools.AffineDiagramHomomorphism.subgroups_summary) classifies all conjugacy classes of subgroups $\Gamma \subseteq \mathrm{Aut}(\mathfrak{g}^{(1)})$. It checks whether each class lifts into $\mathrm{Inn}(\mathfrak{g})$ and computes both the dimension and the Cartan label of $\mathfrak{g}^\Gamma$.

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

We now match $\mathfrak{g}^\Gamma$ to wreathed Coulomb-branch currents. In [`hom.fixed_point_subalgebra(subgroup, quiver=q)`](../reference/lie_algebras.md#mqtools.AffineDiagramHomomorphism.fixed_point_subalgebra), passing the optional keyword argument `quiver=q` aligns the quiver node indices with the affine Dynkin numbering before applying the Reynolds projection in `(4)`. This reproduces the $\mathcal{O}(t^1)$ spin-$1$ current count under folding. For unframed minimal ($k = 1$) ADE affine Dynkin quivers $\mathfrak{g}^{(1)} \rtimes \Gamma$, the resulting invariant subalgebra dimensions match the magnetic monopole series term by term along the folding sequence $D_4 \to B_3 \to G_2 \to A_2$. Overall $\mathrm{U}(1)$ decoupling requires one invariant gauge node. On tree-shaped $D_n^{(1)}$ and $E_{6,7,8}^{(1)}$ quivers, the trivalent branch node is fixed by every diagram symmetry in $\mathrm{Aut}(\mathfrak{g}^{(1)})$ and therefore provides a natural decoupling point for any subgroup $\Gamma$. Unframed $A_n^{(1)}$ cycles, however, can admit freely-acting cyclic shifts. Whenever a diagram subgroup $H$ permutes the cycle nodes of $A_n^{(1)}$, matching the wreathed Hilbert series from `wreathed_hs` to the fixed subalgebra $\mathfrak{g}^{\hat{\rho}(H)}$ requires placing the decoupled overall $\mathrm{U}(1)$ at an $H$-invariant node satisfying `decoupling_node in sg.fixed_nodes`.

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
