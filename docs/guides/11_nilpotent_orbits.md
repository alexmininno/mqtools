# 11. Nilpotent Orbits & $T_\rho^\sigma[G]$ Theories

Nilpotent orbits $\mathcal{O} \subset \mathfrak{g}$ of semisimple Lie algebras enter $3\text{d}\ \mathcal{N}=4$ gauge theory in two ways: their Zariski closures $\overline{\mathcal{O}}$ arise as Coulomb and Higgs branches of magnetic quivers, while pairs of orbits fix the boundary data of Gaiotto--Witten quivers $T_\rho^\sigma[G]$. By the Jacobson--Morozov theorem, each nilpotent element $E \in \mathcal{O}$ embeds up to conjugacy into an $\mathfrak{sl}(2)$-triple $(E, H, F) \subset \mathfrak{g}$. Under $\operatorname{ad}_H$, $\mathfrak{g}$ decomposes into integer eigenspaces $\mathfrak{g} = \bigoplus_{k \in \mathbb{Z}} \mathfrak{g}_k$, so that the complex and quaternionic dimensions of $\mathcal{O}$ are given by

$$
\dim_{\mathbb{C}} \mathcal{O} = \dim \mathfrak{g} - \dim \mathfrak{g}_0 - \dim \mathfrak{g}_1 \, , \qquad \dim_{\mathbb{H}} \overline{\mathcal{O}} = \frac{1}{2} \dim_{\mathbb{C}} \mathcal{O} \, . \tag{1}
$$

In this guide, we inspect classical partitions and Bala--Carter labels together with orbit-closure Hasse diagrams, examine Spaltenstein duality and Lusztig's special pieces, and construct [`Quiver`](../reference/quiver.md#mqtools.Quiver) realizations of $T_\rho^\sigma[G]$ and Slodowy intersections to test 3d mirror symmetry on their Hilbert series ([`SeriesResult`](../reference/series_result.md#mqtools.SeriesResult)).

---

## 1. Classical & Exceptional Nilpotent Orbit Catalogs

### 1.1 Orbit Catalogs & Extremal Nilpotent Orbits

[`mq.nilpotent_orbits`](../reference/nilpotent_orbits.md#mqtools.nilpotent_orbits) returns a [`NilpotentOrbitList`](../reference/nilpotent_orbits.md#mqtools.NilpotentOrbitList) containing every [`NilpotentOrbit`](../reference/nilpotent_orbits.md#mqtools.NilpotentOrbit) of a simple Lie algebra $\mathfrak{g}$. Classical orbits are ordered from $[N]$ down to $[1, \dots, 1]$, whereas exceptional orbits follow ascending dimension and store both their Bala--Carter label and the weights $d_i \in \{0, 1, 2\}$ of their Dynkin diagram. At the ends of the closure order, the list provides attributes for the zero and minimal orbits at the bottom together with the subregular and principal orbits at the top.

```python
import mqtools as mq

orbs_a3 = mq.nilpotent_orbits("A3")
print("A3 labels:", orbs_a3.labels)
for role in ("zero", "minimal", "subregular", "principal"):
    o = getattr(orbs_a3, role)
    print(
        f"{role:10s}: {o.label:12s} dim_C={o.dim:2d} "
        f"dim_H={o.quaternionic_dim} dynkin={o.weighted_dynkin}"
    )
```

```text
A3 labels: ['[4]', '[3, 1]', '[2, 2]', '[2, 1, 1]', '[1, 1, 1, 1]']
zero      : [1, 1, 1, 1] dim_C= 0 dim_H=0 dynkin=[0, 0, 0]
minimal   : [2, 1, 1]    dim_C= 6 dim_H=3 dynkin=[1, 0, 1]
subregular: [3, 1]       dim_C=10 dim_H=5 dynkin=[2, 0, 2]
principal : [4]          dim_C=12 dim_H=6 dynkin=[2, 2, 2]
```

### 1.2 Bala--Carter Lookup, Dimension Filtering & Closure Order

We retrieve an orbit from its partition or Bala--Carter label with [`mq.get_nilpotent_orbit`](../reference/nilpotent_orbits.md#mqtools.get_nilpotent_orbit) (reading exceptional tables from [`mq.EXCEPTIONAL_ORBITS`](../reference/nilpotent_orbits.md#mqtools.EXCEPTIONAL_ORBITS)), whereas [`mq.identify_nilpotent_orbit`](../reference/nilpotent_orbits.md#mqtools.identify_nilpotent_orbit) selects all orbits of dimension $\dim_{\mathbb{C}} \mathcal{O}$. For any representative $e \in \mathcal{O}$, the centralizer $\mathfrak{g}^e = \ker(\operatorname{ad}_e)$ splits into a reductive subalgebra $\mathfrak{f} \subseteq \mathfrak{g}^e$, which generates the flavor symmetry on the Slodowy slice $\mathcal{S}_e$, and a nilpotent radical $\mathfrak{u}_e$ satisfying $\dim \mathfrak{g}^e = \dim \mathfrak{g} - \dim_{\mathbb{C}} \mathcal{O} = \dim \mathfrak{f} + \dim \mathfrak{u}_e$. An orbit is even whenever $d_i \in \{0, 2\}$ for all $i$. Every [`NilpotentOrbit`](../reference/nilpotent_orbits.md#mqtools.NilpotentOrbit) stores $\mathfrak{f}$ together with checks for evenness and Lusztig specialness, while `.dominates` tests whether $\overline{\mathcal{O}}_1 \supseteq \mathcal{O}_2$.

Let us check $[3, 1]$ of $A_3$ and $2A_2$ of $E_6$. Both orbits are even, and $2A_2$ dominates the minimal orbit $A_1$.

```python
import mqtools as mq

orb_sub = mq.get_nilpotent_orbit("A3", [3, 1])
e6_48 = mq.identify_nilpotent_orbit("E6", 48)
orb_2a2 = mq.get_nilpotent_orbit("E6", "2A2")
orb_min = mq.nilpotent_orbits("E6").minimal
print(
    f"A3 [3, 1]: reductive_f={orb_sub.centralizer}, "
    f"dim(g^e)={orb_sub.centralizer_dim}, even={orb_sub.is_even}"
)
print("E6 dim_C=48 orbits:", e6_48.labels)
print(
    f"E6 2A2: special={orb_2a2.is_special}, dominates A1={orb_2a2.dominates(orb_min)}"
)
```

```text
A3 [3, 1]: reductive_f=U1, dim(g^e)=5, even=True
E6 dim_C=48 orbits: ['2A2']
E6 2A2: special=True, dominates A1=True
```

### 1.3 Slice-Labeled Orbit-Closure Hasse Diagrams

The Zariski closure order $\mathcal{O}_2 \subset \overline{\mathcal{O}}_1$ organizes all nilpotent orbits of $\mathfrak{g}$ into a graded Hasse diagram whose covering edges $\mathcal{O}_2 \lessdot \mathcal{O}_1$ carry transverse degenerations. For classical Lie algebras, these covering transitions follow the Kraft--Procesi rules ([arXiv:1711.02378](https://arxiv.org/abs/1711.02378)). The minimal degenerations of $G_2$ and $F_4$ together with $E_{6,7,8}$ ([arXiv:1502.05770](https://arxiv.org/abs/1502.05770)) introduce three additional slice labels beyond ADE Kleinian surfaces and lowercase minimal-orbit closures $a_k, \dots, g_2$. Uppercase non-simply-laced symbols such as $G_2$ denote Kleinian surface singularities of dimension two folded by outer-automorphism monodromy along $\mathcal{O}_2$, whereas integer prefixes $nX$ such as $4G_2$ record $n$ isomorphic branches of $X$ meeting at the lower orbit. In addition, $m$ denotes the non-normal complex surface whose normalization is $\mathbb{C}^2$. We build the closure diagram [`OrbitHasseDiagram`](../reference/nilpotent_orbits.md#mqtools.OrbitHasseDiagram) of $\mathfrak{g}$ with [`mq.nilpotent_orbit_hasse_diagram`](../reference/nilpotent_orbits.md#mqtools.nilpotent_orbit_hasse_diagram), while `.hasse_diagram(...)` on a single orbit restricts the diagram to $\overline{\mathcal{O}}$.

Consider $F_4$ at $\dim_{\mathbb{C}} \mathcal{O} = 42$, where the equidimensional orbits $B_3$ and $C_3$ both cover $F_4(a_3)$ with slices $G_2$ and $4G_2$.

```python
import mqtools as mq

ohd_f4 = mq.nilpotent_orbit_hasse_diagram("F4")
f4_slices = {(u, v): s for u, v, s in ohd_f4.edges if v == "F4(a3)"}
sub_g2 = mq.get_nilpotent_orbit("G2", "G2(a1)").hasse_diagram(min_dim=6)
print(
    f"F4 closure diagram: {len(ohd_f4.nodes)} orbits, "
    f"{len(ohd_f4.edges)} covering slices"
)
print("Slices into F4(a3):", f4_slices)
print("G2(a1) subdiagram (dim_C>=6):", sub_g2.edges)
```

```text
F4 closure diagram: 16 orbits, 18 covering slices
Slices into F4(a3): {('B3', 'F4(a3)'): 'G2', ('C3', 'F4(a3)'): '4G2'}
G2(a1) subdiagram (dim_C>=6): [('G2(a1)', '~A1', 'A1'), ('~A1', 'A1', 'm')]
```

![Orbit Closure Hasse Diagrams with Transverse Slices](../assets/images/fjls_orbit_slice_hasse.png)

---

## 2. Very-Even Spinor Splitting & $\mathfrak{sl}(2)$-Triple Branching

### 2.1 Very-Even Spinor Orbits in $\mathfrak{so}(4n)$

Any **very-even** partition of $4n$ (one whose parts are all even with even multiplicity) splits under $\mathrm{SO}(4n)$ into two disjoint spinor orbits $\mathcal{O}^{\mathrm{I}}$ and $\mathcal{O}^{\mathrm{II}}$ exchanged by the $\mathbb{Z}_2$ outer automorphism inside $\mathrm{O}(4n)$. We select the spinor branch with `spinor="I"` or `spinor="II"` in [`mq.get_nilpotent_orbit`](../reference/nilpotent_orbits.md#mqtools.get_nilpotent_orbit) and [`mq.classical_partition_to_weighted_dynkin`](../reference/nilpotent_orbits.md#mqtools.classical_partition_to_weighted_dynkin).

```python
import mqtools as mq

spin_i = mq.get_nilpotent_orbit("D4", [2, 2, 2, 2], spinor="I")
spin_ii = mq.get_nilpotent_orbit("D4", [2, 2, 2, 2], spinor="II")
print(f"Spinor I : label={spin_i.label}, dynkin={spin_i.weighted_dynkin}")
print(f"Spinor II: label={spin_ii.label}, dynkin={spin_ii.weighted_dynkin}")
```

```text
Spinor I : label=[2, 2, 2, 2]^I, dynkin=[0, 0, 2, 0]
Spinor II: label=[2, 2, 2, 2]^II, dynkin=[0, 0, 0, 2]
```

### 2.2 Jacobson--Morozov $\mathfrak{sl}(2)$ Projection & Adjoint Grading

Let us verify (1) from the $\mathfrak{sl}(2)$ grading of an orbit. Its `.sl2_projection_matrix()` method builds the $1 \times r$ restriction matrix onto the Jacobson--Morozov subalgebra $\mathfrak{sl}(2) \subset \mathfrak{g}$ from the Dynkin weights $d_i$, while `.branch_sl2_adjoint()` decomposes $\mathfrak{g}$ into $\mathfrak{sl}(2)$ multiplets $[s]$. Each spin-$s$ multiplet contributes one state to $\mathfrak{g}_0$ for even $s$ and one state to $\mathfrak{g}_1$ for odd $s$. The adjoint decomposition $\mathbf{78} \to 8 \cdot [4] \oplus 8 \cdot [2] \oplus 14 \cdot [0]$ for $2A_2 \subset \mathfrak{e}_6$ contains no odd-spin summands, giving $\dim \mathfrak{g}_0 = 30$ and $\dim \mathfrak{g}_1 = 0$, so `.dim_from_branching()` recovers $\dim_{\mathbb{C}} \mathcal{O}_{2A_2} = 78 - 30 = 48$.

```python
import mqtools as mq

orb_e6 = mq.get_nilpotent_orbit("E6", "2A2")
print(
    f"E6 2A2: dim_C={orb_e6.dim}, dim_H={orb_e6.quaternionic_dim}, "
    f"centralizer={orb_e6.centralizer}"
)
print("sl(2) adjoint branching:", orb_e6.branch_sl2_adjoint())
print("Dimension from sl(2) grading:", orb_e6.dim_from_branching())
```

```text
E6 2A2: dim_C=48, dim_H=24, centralizer=G2
sl(2) adjoint branching: 8*(4,) + 8*(2,) + 14*(0,)
Dimension from sl(2) grading: 48
```

---

## 3. Classical Partitions, Collapse & Spaltenstein Duality

Nilpotent orbits of $\mathfrak{sl}(N)$ correspond to all partitions $\lambda \vdash N$, whereas Jordan blocks in $\mathfrak{so}(N)$ and $\mathfrak{usp}(2n)$ are constrained by the invariant bilinear form:

- **Type $B_n$ / $D_n$ ($\mathfrak{so}(N)$)**: Even parts must occur with even multiplicity.
- **Type $C_n$ ($\mathfrak{usp}(2n)$)**: Odd parts must occur with even multiplicity.

### 3.1 Admissible $B/C/D$ Partitions, Dominance & Orbit Dimensions

[`mq.get_partitions`](../reference/nilpotent_orbits.md#mqtools.get_partitions) lists all admissible partitions of $N$ for a classical algebra, while [`mq.is_partition`](../reference/nilpotent_orbits.md#mqtools.is_partition) checks the parity rules of types $B$, $C$, and $D$, and [`mq.dominates_partition`](../reference/nilpotent_orbits.md#mqtools.dominates_partition) tests $\lambda \ge \mu$.

Closed-form formulas for the orbit dimension take $\lambda^T$ as input: [`mq.dim_su`](../reference/nilpotent_orbits.md#mqtools.dim_su) handles type $A$, whereas [`mq.dim_so`](../reference/nilpotent_orbits.md#mqtools.dim_so) and [`mq.dim_usp`](../reference/nilpotent_orbits.md#mqtools.dim_usp) include the parity shifts in types $B$, $C$, and $D$.

```python
import mqtools as mq

p_b3 = mq.get_partitions(7, algebra="B")
dom = mq.dominates_partition([3, 2, 2], [3, 1, 1, 1, 1])
print("Valid B3 partitions of 7:", p_b3)
print("[3, 2, 2] >= [3, 1, 1, 1, 1]:", dom)
print(
    f"dim_su={mq.dim_su([3, 1])}, dim_so={mq.dim_so([3, 2, 2])}, "
    f"dim_usp={mq.dim_usp([4, 2])}"
)
```

```text
Valid B3 partitions of 7: [[1, 1, 1, 1, 1, 1, 1], [3, 1, 1, 1, 1], [2, 2, 1, 1, 1], [5, 1, 1], [3, 3, 1], [3, 2, 2], [7]]
[3, 2, 2] >= [3, 1, 1, 1, 1]: True
dim_su=10, dim_so=12, dim_usp=16
```

### 3.2 Partition Collapse & Spaltenstein Duality

Transposing a partition of $N$ can violate the parity rules of types $B$, $C$, and $D$. Whenever this happens, [`mq.collapse_partition`](../reference/nilpotent_orbits.md#mqtools.collapse_partition) projects $\lambda$ onto the largest admissible partition $(\lambda)_{B,C,D}$ that it dominates. In turn, [`mq.spaltenstein_dual`](../reference/nilpotent_orbits.md#mqtools.spaltenstein_dual) maps an admissible partition $\sigma$ of $\mathfrak{g}$ to its Spaltenstein dual $\sigma^\vee$ in the Langlands dual algebra $\mathfrak{g}^\vee$ (exchanging $B_n \leftrightarrow C_n$ while keeping $A_n$ and $D_n$ self-dual), and `.spaltenstein_dual()` on [`NilpotentOrbit`](../reference/nilpotent_orbits.md#mqtools.NilpotentOrbit) returns the dual orbit in $\mathfrak{g}^\vee$. Starting from $[4, 2, 1]$ in $B_3$, $B$-collapse lowers the forbidden even parts to $\sigma = [3, 3, 1]$; subtracting one box from $\sigma^T = [3, 2, 2]$ gives $[3, 2, 1]$, whose $C_3$-collapse produces $\sigma^\vee = [2, 2, 2]$ of quaternionic dimension six.

```python
import mqtools as mq

raw_p = [4, 2, 1]
collapsed_b = mq.collapse_partition(raw_p, algebra="B")
dual_c = mq.spaltenstein_dual(collapsed_b, algebra="B")
orb_dual = mq.get_nilpotent_orbit("B3", collapsed_b).spaltenstein_dual()
print(f"B-collapse of {raw_p}: {collapsed_b}")
print(
    f"Spaltenstein dual in C3: {dual_c} "
    f"({orb_dual.algebra} {orb_dual.label}, dim_H={orb_dual.quaternionic_dim})"
)
```

```text
B-collapse of [4, 2, 1]: [3, 3, 1]
Spaltenstein dual in C3: [2, 2, 2] (C3 [2, 2, 2], dim_H=6)
```

### 3.3 Special Pieces, Closure Normality & Special Duality

We denote by $\mathcal{N}(\mathfrak{g}) \subset \mathfrak{g}$ the nilpotent cone of $\mathfrak{g}$ and by $A(\mathcal{O}) = G^E / (G^E)^\circ$ the component group of the centralizer of $E \in \mathcal{O}$ inside the adjoint group $G$. The Lusztig--Spaltenstein map $d_{\text{LS}}: \mathcal{N}(\mathfrak{g}) \to \mathcal{N}_{\text{sp}}(\mathfrak{g}^\vee)$ satisfies $d_{\text{LS}}^3 = d_{\text{LS}}$ and lands only on special orbits, so the fibers of $d_{\text{LS}}^2$ partition $\mathcal{N}(\mathfrak{g})$ into disjoint special pieces $\mathcal{P}(\mathcal{O}_{\text{sp}})$, each headed by a unique special parent $\mathcal{O}_{\text{sp}}$. Lusztig's quotient $\bar{A}(\mathcal{O}_{\text{sp}})$ is isomorphic to $(S_2)^k$ ($k \ge 0$) in classical Lie algebras and belongs to $\{1, S_2, S_3, S_4, S_5\}$ in exceptional Lie algebras. Inside $\mathcal{P}(\mathcal{O}_{\text{sp}})$, `.component_group` records the subgroup pair $(A_{\text{piece}}(\mathcal{O}), C(\mathcal{O}))$ of $\bar{A}(\mathcal{O}_{\text{sp}})$ ([arXiv:2603.22433](https://arxiv.org/abs/2603.22433), Table 1), where $C(\mathcal{O}) \subseteq \bar{A}(\mathcal{O}_{\text{sp}})$ is the Sommers--Lusztig conjugacy subgroup indexing the stratum, whereas `.is_normal` tests independently whether $\overline{\mathcal{O}}$ is a normal variety. Whenever $\mathcal{O}_{\text{sp}}$ and $\sigma^\vee = d_{\text{LS}}(\mathcal{O}_{\text{sp}}) \subset \mathfrak{g}^\vee$ have special pieces of equal cardinality, $\lvert \mathcal{P}(\mathcal{O}_{\text{sp}}) \rvert = \lvert \mathcal{P}(\sigma^\vee) \rvert$, `.special_dual()` computes the order-reversing involution $d_{\text{SD}}$ ([arXiv:2603.22433](https://arxiv.org/abs/2603.22433)) satisfying $d_{\text{SD}}^2 = \mathrm{id}$; it returns `None` when the dual piece has fewer strata. In $E_6$, `.special_piece()` resolves the $S_3$ piece of $D_4(a_1)$ (whose middle stratum $A_3 + A_1$ is non-normal) and pairs $3A_1$ with $A_5$, while $A_1 \subset \mathcal{P}(\tilde{A}_1)$ in $F_4$ returns `None` since its dual parent $F_4(a_1)$ is a singleton piece.

```python
import mqtools as mq

parent = mq.get_nilpotent_orbit("E6", "D4(a1)")
b4_sp = mq.get_nilpotent_orbit("B4", [5, 3, 1])
orb_3a1 = mq.get_nilpotent_orbit("E6", "3A1")
f4_a1 = mq.get_nilpotent_orbit("F4", "A1")
print(
    f"Lusztig quotients: E6 D4(a1)={parent.lusztig_quotient}, "
    f"B4 [5, 3, 1]={b4_sp.lusztig_quotient}"
)
for orb in parent.special_piece():
    print(
        f"  {orb.label:8s}: comp={orb.component_group:8s} "
        f"normal={orb.is_normal}"
    )
print(
    f"Special dual of E6 3A1: {orb_3a1.special_dual().label} "
    f"(involution={orb_3a1.special_dual().special_dual().label}) | "
    f"F4 A1: {f4_a1.special_dual()}"
)
```

```text
Lusztig quotients: E6 D4(a1)=S3, B4 [5, 3, 1]=S2
  D4(a1)  : comp=(S3, 1)  normal=True
  A3+A1   : comp=(1, S2)  normal=False
  2A2+A1  : comp=(1, S3)  normal=True
Special dual of E6 3A1: A5 (involution=3A1) | F4 A1: None
```

---

## 4. Gaiotto--Witten $T_\rho^\sigma[G]$ Linear Quivers & 3d Mirror Symmetry

Consider a classical Lie group $G$ and its Langlands dual $G^\vee$. Given an admissible partition $\rho$ of $G^\vee$ and an admissible partition $\sigma$ of $G$ satisfying $\sigma^T > \rho$, the Gaiotto--Witten boundary construction (`arXiv:0807.3720`) defines a $3\text{d}\ \mathcal{N}=4$ linear quiver $T_\rho^\sigma[G]$ whose Coulomb and Higgs branches are transverse intersections of Slodowy slices with nilpotent orbit closures, namely

$$
\mathcal{M}_C\!\left(T_\rho^\sigma[G]\right) = \mathcal{S}_\rho \cap \overline{\mathcal{O}}_{\sigma^\vee} \subset \mathfrak{g}^\vee \, , \qquad \mathcal{M}_H\!\left(T_\rho^\sigma[G]\right) = \mathcal{S}_\sigma \cap \overline{\mathcal{O}}_{\rho^\vee} \subset \mathfrak{g} \, . \tag{2}
$$

3d mirror symmetry exchanges $T_\rho^\sigma[G] \leftrightarrow T_\sigma^\rho[G^\vee]$ together with $(\dim_{\mathbb{H}} \mathcal{M}_C, \dim_{\mathbb{H}} \mathcal{M}_H)$.

### 4.1 Unitary $T_\rho^\sigma[\mathrm{SU}(N)]$ Mirror Pairs

Let us check (2) on a unitary mirror pair built with [`mq.t_su`](../reference/nilpotent_orbits.md#mqtools.t_su). Taking $G = \mathrm{SU}(4)$ with $\rho = [1^4]$ (so $\mathcal{S}_{[1^4]} = \mathfrak{sl}_4$) and $\sigma = [2, 2]$, tail differences between $\rho$ and $\sigma^T = [2, 2]$ assign gauge ranks $(N_1, N_2, N_3) = (1, 2, 1)$ and flavor ranks $(M_1, M_2, M_3) = (0, 2, 0)$, giving `(1) - (2)([U(2)]) - (1)`. Since $A_3$ is self-dual, $\sigma^\vee = [2, 2]$ fixes $\mathcal{M}_C = \overline{\mathcal{O}}_{[2, 2]} \subset \mathfrak{sl}_4$ of quaternionic dimension four, whereas $\dim_{\mathbb{H}} \mathcal{M}_H = \dim_{\mathbb{H}}(\mathcal{S}_{[2, 2]} \cap \overline{\mathcal{O}}_{[4]}) = 6 - 4 = 2$. Its 3d mirror $T_{[2, 2]}^{[1^4]}[\mathrm{SU}(4)]$ reduces to $\mathrm{U}(2)$ SQCD with four flavors, `(2) - [U(4)]`. Both quivers are good in the Gaiotto--Witten sense. Computing the unrefined Hilbert series ([`SeriesResult`](../reference/series_result.md#mqtools.SeriesResult)) on the Coulomb branch of $T_{[1^4]}^{[2, 2]}[\mathrm{SU}(4)]$ and on the Higgs branch of $T_{[2, 2]}^{[1^4]}[\mathrm{SU}(4)]$ up to order $t^2$, we find $1 + 15 t + 104 t^2$ on both sides, where $15 = \dim \mathfrak{su}(4)$ matches the flavor symmetry of $\overline{\mathcal{O}}_{[2, 2]}$.

```python
import mqtools as mq

q_orig = mq.t_su(rho=[1, 1, 1, 1], sigma=[2, 2])
q_mirr = mq.t_su(rho=[2, 2], sigma=[1, 1, 1, 1])
hs_cb = q_orig.coulomb_hs(order=2)
hs_hb = q_mirr.higgs_hs(order=2)
print(
    "Original:",
    str(q_orig).splitlines()[0],
    f"(dim_CB={q_orig.dim_cb}, dim_HB={q_orig.dim_hb})",
)
print(
    "Mirror  :",
    str(q_mirr).splitlines()[0],
    f"(dim_CB={q_mirr.dim_cb}, dim_HB={q_mirr.dim_hb})",
)
print("3d mirror HS match:", hs_cb == hs_hb, "| HS:", hs_cb)
```

```text
Original: (1) - (2)([U(2)]) - (1) (dim_CB=4, dim_HB=2)
Mirror  : (2) - [U(4)] (dim_CB=2, dim_HB=4)
3d mirror HS match: True | HS: 1 + 15*t + 104*t**2
```

![3d Mirror Pair of T_rho^sigma(SU(4)) Quivers](../assets/images/t_rho_sigma_mirror_quivers.png)

### 4.2 Orthosymplectic $T_\rho^\sigma[G]$ Quiver Builders

Orthosymplectic chains $T_\rho^\sigma[G]$ arise from Hanany--Witten setups of D3-, D5-, and NS5-branes on O3-planes (`arXiv:0807.3720`, `arXiv:1410.1548`) and alternate $\mathrm{SO}$ and $\mathrm{USp}$ nodes, which [`mq.t_rho_sigma`](../reference/nilpotent_orbits.md#mqtools.t_rho_sigma) constructs for any classical group.

We can also call [`mq.t_so_even`](../reference/nilpotent_orbits.md#mqtools.t_so_even) and [`mq.t_so_odd`](../reference/nilpotent_orbits.md#mqtools.t_so_odd) in types $D_n$ and $B_n$, or [`mq.t_usp`](../reference/nilpotent_orbits.md#mqtools.t_usp) and [`mq.t_usp_prime`](../reference/nilpotent_orbits.md#mqtools.t_usp_prime) in type $C_n$.

Along each chain, the rounded node dimensions follow from [`mq.r_o_even`](../reference/nilpotent_orbits.md#mqtools.r_o_even) and [`mq.r_o_odd`](../reference/nilpotent_orbits.md#mqtools.r_o_odd) or [`mq.r_usp`](../reference/nilpotent_orbits.md#mqtools.r_usp).

```python
import mqtools as mq

q_b3 = mq.t_so_odd(rho=[1, 1, 1, 1, 1, 1], sigma=[3, 2, 2])
q_c2 = mq.t_rho_sigma(rho=[1, 1, 1, 1, 1], sigma=[2, 2], algebra="USp")
print(
    "T_rho^sigma[SO(7)] :",
    str(q_b3).splitlines()[0],
    f"(dim_CB={q_b3.dim_cb}, dim_HB={q_b3.dim_hb})",
)
print(
    "T_rho^sigma[USp(4)]:",
    str(q_c2).splitlines()[0],
    f"(dim_CB={q_c2.dim_cb}, dim_HB={q_c2.dim_hb})",
)
```

```text
T_rho^sigma[SO(7)] : (SO(1)) - (USp(2)) - (SO(3)) - (USp(4))([SO(1)]) - (SO(4))([USp(2)]) - (USp(2)) (dim_CB=7, dim_HB=3)
T_rho^sigma[USp(4)]: (SO(2)) - (USp(2))([SO(2)]) - (SO(2)) (dim_CB=3, dim_HB=1)
```

### 4.3 Orthogonal Global Forms: Variant (I) $\mathrm{O}^+$ vs. Variant (II) $\mathrm{SO}$

On an orthosymplectic quiver, choosing $\mathrm{SO}(N)$ versus $\mathrm{O}^+(N)$ on orthogonal gauge nodes changes the Coulomb-branch chiral ring (`arXiv:1410.1548`). Every $T_\rho^\sigma[G]$ builder accepts `ortho_global_form` and `flavor_global_form` to set these global groups:

- **Variant (II) (`ortho_global_form="SO"` or `None`, default)**: Connected $\mathrm{SO}(N)$ gauge groups keep odd-degree Pfaffian invariants and monopole sectors of odd magnetic sum.
- **Variant (I) (`ortho_global_form="O+"`)**: Disconnected $\mathrm{O}^+(N) = \mathrm{SO}(N) \rtimes \mathbb{Z}_2^{\mathcal{C}}$ gauge groups gauge charge conjugation, projecting out odd-degree Casimirs of $\mathrm{SO}(N)$ together with odd monopole sectors. On $T_{[1^7]}^{[2, 2, 2]}[\mathrm{USp}(6)]$, Variant (II) enhances the $\mathcal{O}(t)$ symmetry on the Coulomb branch to $\dim \mathfrak{so}(7) = 21$, whereas Variant (I) leaves only the $\dim \mathfrak{so}(3) = 3$ flavor currents.
- **Dimension-parity & per-node choices**: Passing `"odd_O+"` or `"even_O+"` (or their `O-` counterparts) assigns $\mathrm{O}^\pm(N)$ only to odd-$N$ or even-$N$ orthogonal gauge nodes while keeping the remaining orthogonal nodes connected $\mathrm{SO}(N)$; a list or dictionary of node indices fixes orthogonal nodes one by one.

```python
import mqtools as mq

q_var2 = mq.t_usp([1] * 7, [2, 2, 2], ortho_global_form="SO")
q_var1 = mq.t_usp([1] * 7, [2, 2, 2], ortho_global_form="O+")
q_sched = mq.t_usp(
    [1] * 7,
    [2, 2, 2],
    ortho_global_form="odd_O+",
    flavor_global_form="O+",
)
print("Variant (II) SO:", str(q_var2).splitlines()[0])
print("  CB HS:", q_var2.coulomb_hs(order=2))
print("Variant (I)  O+:", str(q_var1).splitlines()[0])
print("  CB HS:", q_var1.coulomb_hs(order=2))
print("Parity odd_O+  :", str(q_sched).splitlines()[0])
```

```text
Variant (II) SO: (SO(2)) - (USp(2)) - (SO(4)) - (USp(4))([SO(3)]) - (SO(3))
  CB HS: 1 + 21*t + 230*t**2
Variant (I)  O+: (O+(2)) - (USp(2)) - (O+(4)) - (USp(4))([SO(3)]) - (O+(3))
  CB HS: 1 + 3*t + 44*t**2
Parity odd_O+  : (SO(2)) - (USp(2)) - (SO(4)) - (USp(4))([O+(3)]) - (O+(3))
```

### 4.4 Magnetic Quivers of Orbit Closures & Slodowy Intersections

We can also build a $3\text{d}\ \mathcal{N}=4$ quiver for an orbit closure $\overline{\mathcal{O}}_{\text{top}}$ or a Slodowy intersection $\mathcal{S}_{\text{top}, \text{bottom}} = \mathcal{S}_{e_{\text{bottom}}} \cap \overline{\mathcal{O}}_{\text{top}}$ ($\mathcal{O}_{\text{top}} \ge \mathcal{O}_{\text{bottom}}$) from orbit labels with [`mq.slodowy_quiver`](../reference/nilpotent_orbits.md#mqtools.slodowy_quiver). Every dominating pair in type $A_r$ is realized by $T_\rho^\sigma[\mathrm{SU}(r + 1)]$, whereas in types $B_r$ and $C_r$ (as well as $D_r$) single-cone magnetic quivers exist for special $\mathcal{O}_{\text{top}}$ ([arXiv:1807.02521](https://arxiv.org/abs/1807.02521)) together with non-special minimal orbits and single-cone covering slices. In exceptional Lie algebras, `slodowy_quiver` covers minimal orbits and all orbits of $G_2$ ([arXiv:2603.22433](https://arxiv.org/abs/2603.22433)), together with $\tilde{A}_1$ in $F_4$, the height-$2$ orbits $2A_1$ and $E_7:(3A_1)''$ ([arXiv:1709.05818](https://arxiv.org/abs/1709.05818)), and single-cone covering transitions; when $\overline{\mathcal{O}}_{\text{top}}$ is non-normal (such as $\tilde{A}_1 \subset \mathfrak{g}_2$), $\mathcal{M}_C(Q)$ realizes its normalization. Setting `quiver_type="electric"` instead builds an electric quiver whose Higgs branch realizes $\mathcal{S}_{\text{top}, \text{bottom}}$ for arbitrary pairs in $A_r$ and special $\mathcal{O}_{\text{top}}$ in $B_r, C_r, D_r$, as well as for the principal-to-subregular slices of $E_{6,7,8}$.

On a [`NilpotentOrbit`](../reference/nilpotent_orbits.md#mqtools.NilpotentOrbit), `.magnetic_quiver()` sets $\mathcal{O}_{\text{bottom}} = \{0\}$, giving `(1) - (2) - (3)@` for $G_2(a_1)$ where `@` denotes an adjoint loop on $\mathrm{U}(3)$.

```python
import mqtools as mq

q_g2 = mq.get_nilpotent_orbit("G2", "G2(a1)").magnetic_quiver()
q_sl_mag = mq.slodowy_quiver("A3", [4], [2, 2])
q_sl_el = mq.slodowy_quiver("A3", [4], [2, 2], quiver_type="electric")
print("G2(a1) magnetic:", str(q_g2).splitlines()[0], f"(dim_CB={q_g2.dim_cb})")
print(
    "A3 S_{[4],[2,2]} magnetic:",
    str(q_sl_mag).splitlines()[0],
    f"(dim_CB={q_sl_mag.dim_cb})",
)
print(
    "A3 S_{[4],[2,2]} electric:",
    str(q_sl_el).splitlines()[0],
    f"(dim_HB={q_sl_el.dim_hb})",
)
```

```text
G2(a1) magnetic: (1) - (2) - (3)@ (dim_CB=5)
A3 S_{[4],[2,2]} magnetic: (2) - [U(4)] (dim_CB=2)
A3 S_{[4],[2,2]} electric: (1) - (2)([U(2)]) - (1) (dim_HB=2)
```

### 4.5 Hall--Littlewood Series of Nilpotent Slodowy Slices & $T_\rho^\sigma[G]$

Rather than summing over every gauge vertex of an electric or magnetic quiver, we can compute the Coulomb-branch Hilbert series of $T_\rho^\sigma[G^\vee]$ on the dual root lattice with [`mq.t_rho_sigma_coulomb_hs`](../reference/hilbert_series.md#mqtools.t_rho_sigma_coulomb_hs) ([arXiv:1403.0585](https://arxiv.org/abs/1403.0585); see [Hall--Littlewood Gluing and Slodowy Slices](21_hall_littlewood_and_slodowy_slices.md)), where at background magnetic flux $\mathbf{n}$ the series is given by

$$
\mathrm{HS}_C\!\left(T_\rho^\sigma[G^\vee];\, \mathbf{y}, t; \mathbf{n}\right) = t^{\frac{1}{2} p_\sigma(\mathbf{n})}\, (1 - t)^r\, K_\rho^G(\mathbf{y}; t)\, \widehat{Q}_{\sigma, G}^{\mathbf{n}}\!\left(\mathbf{a}_\rho(t^{1/2}, \mathbf{y});\, t\right) \, , \tag{3}
$$

with $r = \mathrm{rk}(G)$, $K_\rho^G(\mathbf{y}; t)$ the plethystic factor of $\rho \subset \mathcal{N}_G$, and $\widehat{Q}_{\sigma, G}^{\mathbf{n}}$ the Levi-modified dual Hall--Littlewood polynomial specified by $\sigma \subset \mathcal{N}_{G^\vee}$. Even when the electric quiver of $T_\rho^\sigma[G^\vee]$ is bad, (3) remains finite on the dual root lattice.

When $\sigma$ is trivial, (3) reduces to the nilpotent Slodowy slice $\mathcal{S}_{\mathcal{N}, \rho}^G = \mathcal{S}_\rho \cap \mathcal{N}_G$ computed by [`mq.slodowy_slice_hs`](../reference/hilbert_series.md#mqtools.slodowy_slice_hs). In exceptional algebras ([arXiv:1709.05818](https://arxiv.org/abs/1709.05818)), `slodowy_slice_hs` reproduces both the subregular Kleinian surface $\mathcal{S}_{\mathcal{N}, G_2(a_1)}^{G_2} \cong \mathbb{C}^2 / \widehat{D}_2$ and the commutant $\mathfrak{su}(2)$ symmetry of the minimal slice $\mathcal{S}_{\mathcal{N}, A_1}^{G_2}$ (while `spinor="I"` or `"II"` selects between very-even $D_{2m}$ branches). Let us also check orthosymplectic $T_\rho^\sigma$ blocks from [arXiv:1410.1548](https://arxiv.org/abs/1410.1548). Passing `ortho_global_form="O+"` or `"SO"` switches between Variants (I) and (II) in Section 4.3, while a non-zero `background_flux` grades half-integer monopole sectors for gluing along flavor nodes.

```python
import sympy as sp
import mqtools as mq

s_g2_sub = mq.slodowy_slice_hs("G2", "G2(a1)", order=6, refined=False)
s_g2_min = mq.slodowy_slice_hs("G2", "A1", order=2, refined=True)
hs_so5_o = mq.t_rho_sigma_coulomb_hs(
    "SO(5)", [1] * 5, [2, 2, 1], ortho_global_form="O+", order=3, refined=False
)
hs_usp6_m1 = mq.t_rho_sigma_coulomb_hs(
    "USp(6)",
    [1] * 7,
    [4, 1, 1],
    background_flux=[1, 0, 0],
    order=sp.Rational(5, 2),
    refined=False,
)
print("G2(a1) Slodowy slice   :", s_g2_sub)
print("G2 minimal commutant   :", s_g2_min.identify_algebra().algebra)
print("T_[1^5]^[2,2,1][O+(5)] :", hs_so5_o)
print("T_[1^7]^[4,1,1] flux m1:", hs_usp6_m1)
```

```text
G2(a1) Slodowy slice   : 1 + 2*t**2 + t**3 + 3*t**4 + 2*t**5 + 4*t**6
G2 minimal commutant   : A1
T_[1^5]^[2,2,1][O+(5)] : 1 + 10*t + 49*t**2 + 165*t**3
T_[1^7]^[4,1,1] flux m1: 7*t**(3/2) + 105*t**(5/2)
```
