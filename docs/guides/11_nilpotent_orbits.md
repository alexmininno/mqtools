# 11. Nilpotent Orbits & $T_\rho^\sigma[G]$ Theories

Nilpotent orbits $\mathcal{O} \subset \mathfrak{g}$ of complex semisimple Lie algebras govern two related families of $3\text{d}\ \mathcal{N}=4$ symplectic singularities: their Zariski closures $\overline{\mathcal{O}}$ arise as Coulomb and Higgs branches of magnetic quivers, while pairs of orbits label the boundary conditions of Gaiotto--Witten $T_\rho^\sigma[G]$ linear quivers. By the Jacobson--Morozov theorem, each nilpotent element $E \in \mathcal{O}$ embeds up to conjugacy into an $\mathfrak{sl}(2)$-triple $(E, H, F) \subset \mathfrak{g}$. Under $\operatorname{ad}_H$, the algebra decomposes into integer eigenspaces $\mathfrak{g} = \bigoplus_{k \in \mathbb{Z}} \mathfrak{g}_k$, and the complex and quaternionic dimensions of the orbit read

$$
\dim_{\mathbb{C}} \mathcal{O} = \dim \mathfrak{g} - \dim \mathfrak{g}_0 - \dim \mathfrak{g}_1 \, , \qquad \dim_{\mathbb{H}} \overline{\mathcal{O}} = \frac{1}{2} \dim_{\mathbb{C}} \mathcal{O} \, . \tag{1}
$$

We first present the catalogs of classical partitions and Bala--Carter labels for exceptional orbits in `mqtools`, together with Barbasch--Vogan--Spaltenstein duality, before constructing unitary and orthosymplectic $T_\rho^\sigma[G]$ [`Quiver`](../reference/quiver.md#mqtools.Quiver) theories to test 3d mirror symmetry on their [`SeriesResult`](../reference/series_result.md#mqtools.SeriesResult) expansions.

---

## 1. Classical & Exceptional Nilpotent Orbit Catalogs

### 1.1 Orbit Catalogs & Extremal Nilpotent Orbits

The function [`mq.nilpotent_orbits`](../reference/nilpotent_orbits.md#mqtools.nilpotent_orbits) returns a [`NilpotentOrbitList`](../reference/nilpotent_orbits.md#mqtools.NilpotentOrbitList) containing every [`NilpotentOrbit`](../reference/nilpotent_orbits.md#mqtools.NilpotentOrbit) of a simple classical or exceptional Lie algebra. Classical orbits are ordered reverse-lexicographically from $[N]$ down to $[1, \dots, 1]$, whereas exceptional orbits follow ascending complex dimension up to the principal Bala--Carter orbit and store the integers $d_i \in \{0, 1, 2\}$ of their weighted Dynkin diagram.

Extremal elements sit at the boundaries of the poset. Named properties give the zero and minimal orbits at the bottom together with the subregular and principal orbits at the top.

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

We fetch an orbit from a classical partition or a Bala--Carter label with [`mq.get_nilpotent_orbit`](../reference/nilpotent_orbits.md#mqtools.get_nilpotent_orbit), which reads exceptional tables from [`mq.EXCEPTIONAL_ORBITS`](../reference/nilpotent_orbits.md#mqtools.EXCEPTIONAL_ORBITS). When only the complex dimension $\dim_{\mathbb{C}} \mathcal{O}$ is known, [`mq.identify_nilpotent_orbit`](../reference/nilpotent_orbits.md#mqtools.identify_nilpotent_orbit) filters the catalog down to all matching candidates. Let us check the stabilizer invariants attached to a [`NilpotentOrbit`](../reference/nilpotent_orbits.md#mqtools.NilpotentOrbit) instance. For a representative $e \in \mathcal{O}$, the centralizer $\mathfrak{g}^e = \ker(\operatorname{ad}_e)$ in $\mathfrak{g}$ splits into a maximal reductive subalgebra $\mathfrak{f} \subseteq \mathfrak{g}^e$ (representing the residual flavor symmetry of the Slodowy slice $\mathcal{S}_e$) and a nilpotent radical $\mathfrak{u}_e$, so that its dimension satisfies $\dim \mathfrak{g}^e = \dim \mathfrak{g} - \dim_{\mathbb{C}} \mathcal{O} = \dim \mathfrak{f} + \dim \mathfrak{u}_e$. Here, an orbit is even whenever every Dynkin weight $d_i$ lies in $\{0, 2\}$. Each orbit object also records both evenness and Lusztig specialness as boolean flags, while `.dominates` tests whether one orbit closure contains another in the Zariski topology.

Let us inspect these invariants now. We test the subregular orbit $[3, 1]$ of $\mathfrak{a}_3$ and $2A_2$ of $\mathfrak{e}_6$.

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

---

## 2. Very-Even Spinor Splitting & $\mathfrak{sl}(2)$-Triple Branching

### 2.1 Very-Even Spinor Orbits in $\mathfrak{so}(4n)$

Any **very-even** partition of $4n$ (one whose parts are all even with even multiplicity) splits under $\mathrm{SO}(4n)$ into two disjoint orbits $\mathcal{O}^I$ and $\mathcal{O}^{II}$ exchanged by the $\mathbb{Z}_2$ outer automorphism inside $\mathrm{O}(4n)$. We select the spinor chirality with `spinor="I"` or `spinor="II"` in [`mq.get_nilpotent_orbit`](../reference/nilpotent_orbits.md#mqtools.get_nilpotent_orbit) or [`mq.classical_partition_to_weighted_dynkin`](../reference/nilpotent_orbits.md#mqtools.classical_partition_to_weighted_dynkin).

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

Let us check `(1)` from the $\mathfrak{sl}(2)$ weight grading of a [`NilpotentOrbit`](../reference/nilpotent_orbits.md#mqtools.NilpotentOrbit). Its `.sl2_projection_matrix()` method builds the $1 \times r$ restriction matrix onto the Jacobson--Morozov subalgebra $\mathfrak{sl}(2) \subset \mathfrak{g}$ from the Dynkin weights $d_i$, while `.branch_sl2_adjoint()` decomposes $\mathfrak{g}$ into $\mathfrak{sl}(2)$ highest-weight multiplets $[s]$ (with general representations restricted along the same $\mathfrak{sl}(2)$ embedding). Each spin-$s$ multiplet contributes one state to $\mathfrak{g}_0$ when $s$ is even and one state to $\mathfrak{g}_1$ when $s$ is odd. The $2A_2$ orbit of $\mathfrak{e}_6$ decomposes as $\mathbf{78} \to 8 \cdot [4] \oplus 8 \cdot [2] \oplus 14 \cdot [0]$ without odd-spin summands, so $\dim \mathfrak{g}_0 = 8 + 8 + 14 = 30$ and $\dim \mathfrak{g}_1 = 0$. Therefore, `.dim_from_branching()` recovers $\dim_{\mathbb{C}} \mathcal{O}_{2A_2} = 78 - 30 = 48$.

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

Nilpotent orbits of $\mathfrak{sl}(N)$ correspond to all integer partitions $\lambda \vdash N$, whereas orthogonal and symplectic Jordan blocks are constrained by the invariant bilinear form:

- **Type $B_n$ / $D_n$ ($\mathfrak{so}(N)$)**: Even parts must occur with even multiplicity.
- **Type $C_n$ ($\mathfrak{usp}(2n)$)**: Odd parts must occur with even multiplicity.

### 3.1 Admissible $B/C/D$ Partitions, Dominance & Orbit Dimensions

The helper [`mq.get_partitions`](../reference/nilpotent_orbits.md#mqtools.get_partitions) enumerates all admissible partitions of $N$ for a classical family, while [`mq.is_partition`](../reference/nilpotent_orbits.md#mqtools.is_partition) checks the $B/C/D$ parity rules and [`mq.dominates_partition`](../reference/nilpotent_orbits.md#mqtools.dominates_partition) tests the dominance order $\lambda \ge \mu$.

Closed-form routines for orbit dimensions take the transpose partition $\lambda^T$ as input. Type-$A$ dimensions follow from [`mq.dim_su`](../reference/nilpotent_orbits.md#mqtools.dim_su), whereas [`mq.dim_so`](../reference/nilpotent_orbits.md#mqtools.dim_so) and [`mq.dim_usp`](../reference/nilpotent_orbits.md#mqtools.dim_usp) include the parity shifts for orthogonal and symplectic orbits.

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

### 3.2 Partition Collapse & Barbasch--Vogan--Spaltenstein Duality

Arbitrary partitions of $N$ often violate the $B/C/D$ parity conditions after transposition. Whenever that happens, [`mq.collapse_partition`](../reference/nilpotent_orbits.md#mqtools.collapse_partition) lowers $\lambda$ by single-box drops to the unique maximum among admissible partitions dominated by $\lambda$. The function [`mq.spaltenstein_dual`](../reference/nilpotent_orbits.md#mqtools.spaltenstein_dual) then maps an admissible partition $\sigma$ of $\mathfrak{g}$ onto its Barbasch--Vogan--Spaltenstein dual $\sigma^\vee$ in the Langlands dual $\mathfrak{g}^\vee$ (exchanging $B_n \leftrightarrow C_n$ while keeping $A_n$ and $D_n$ self-dual), and `.spaltenstein_dual()` on [`NilpotentOrbit`](../reference/nilpotent_orbits.md#mqtools.NilpotentOrbit) returns the dual orbit in $\mathfrak{g}^\vee$.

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

---

## 4. Gaiotto--Witten $T_\rho^\sigma[G]$ Linear Quivers & 3d Mirror Symmetry

Consider a classical Lie group $G$ and its Langlands dual $G^\vee$. Given an admissible partition $\rho$ of $G^\vee$ and an admissible partition $\sigma$ of $G$ satisfying $\sigma^T > \rho$, the Gaiotto--Witten boundary construction (`arXiv:0807.3720`) defines a $3\text{d}\ \mathcal{N}=4$ linear quiver theory $T_\rho^\sigma[G]$ whose Coulomb and Higgs branches are transverse intersections of Slodowy slices with orbit closures, namely

$$
\mathcal{M}_C\!\left(T_\rho^\sigma[G]\right) = \mathcal{S}_\rho \cap \overline{\mathcal{O}}_{\sigma^\vee} \subset \mathfrak{g}^\vee \, , \qquad \mathcal{M}_H\!\left(T_\rho^\sigma[G]\right) = \mathcal{S}_\sigma \cap \overline{\mathcal{O}}_{\rho^\vee} \subset \mathfrak{g} \, . \tag{2}
$$

Swapping $(\rho, \sigma) \leftrightarrow (\sigma, \rho)$ between $G$ and $G^\vee$ exchanges the two moduli spaces under 3d mirror symmetry.

### 4.1 Unitary $T_\rho^\sigma[\mathrm{SU}(N)]$ Mirror Pairs

Let us verify `(2)` on a unitary mirror pair constructed with [`mq.t_su`](../reference/nilpotent_orbits.md#mqtools.t_su). For $G = \mathrm{SU}(4)$, we pick $\rho = [1^4]$ (so $\mathcal{S}_{[1^4]} = \mathfrak{sl}_4$) and $\sigma = [2, 2]$. Since type $A_3$ is self-dual, the dual partition $\sigma^\vee = \sigma^T = [2, 2]$ defines the nilpotent orbit closure $\overline{\mathcal{O}}_{[2, 2]} \subset \mathfrak{sl}_4$ of quaternionic dimension four on the Coulomb branch, while the Higgs branch has $\dim_{\mathbb{H}} \mathcal{M}_H = \dim_{\mathbb{H}}(\mathcal{S}_{[2, 2]} \cap \overline{\mathcal{O}}_{[4]}) = 6 - 4 = 2$. Its 3d mirror $T_{[2, 2]}^{[1^4]}[\mathrm{SU}(4)]$ reduces to $\mathrm{U}(2)$ SQCD with four fundamental flavors `(2) - [U(4)]`. Both theories are good in the Gaiotto--Witten sense. We compute the unrefined Coulomb branch [`SeriesResult`](../reference/series_result.md#mqtools.SeriesResult) of $T_{[1^4]}^{[2, 2]}[\mathrm{SU}(4)]$ and the Higgs branch Hilbert series of $T_{[2, 2]}^{[1^4]}[\mathrm{SU}(4)]$ up to order $t^2$, obtaining $1 + 15 t + 104 t^2$ on both sides, where the coefficient $15 = \dim \mathfrak{su}(4)$ matches the flavor symmetry of $\overline{\mathcal{O}}_{[2, 2]}$.

Let us compare the two mirror quivers next. Both series match at every order.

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

Orthogonal and symplectic $T_\rho^\sigma[G]$ theories follow from Hanany--Witten setups of D3, D5, and NS5 branes in the presence of orientifold planes (`arXiv:0807.3720`, `arXiv:1410.1548`), producing alternating $\mathrm{SO}/\mathrm{USp}$ linear quivers through [`mq.t_so_even`](../reference/nilpotent_orbits.md#mqtools.t_so_even) and [`mq.t_so_odd`](../reference/nilpotent_orbits.md#mqtools.t_so_odd) in types $D_n$ and $B_n$, or [`mq.t_usp`](../reference/nilpotent_orbits.md#mqtools.t_usp) and [`mq.t_usp_prime`](../reference/nilpotent_orbits.md#mqtools.t_usp_prime) in type $C_n$.

One can also call [`mq.t_rho_sigma`](../reference/nilpotent_orbits.md#mqtools.t_rho_sigma) with an explicit `algebra` label, which computes the node ranks through the parity-shifted helpers [`mq.r_o_even`](../reference/nilpotent_orbits.md#mqtools.r_o_even) and [`mq.r_o_odd`](../reference/nilpotent_orbits.md#mqtools.r_o_odd) together with [`mq.r_usp`](../reference/nilpotent_orbits.md#mqtools.r_usp).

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

### 4.3 Variant (I) $\mathrm{O}^+$ vs. Variant (II) $\mathrm{SO}$ & Parity-Scheduled Orthogonal Forms

On an orthosymplectic quiver, the global form $\mathrm{SO}(N)$ versus $\mathrm{O}^+(N)$ on orthogonal gauge nodes alters the Coulomb branch chiral ring (`arXiv:1410.1548`), and every $T_\rho^\sigma[G]$ builder accepts `ortho_global_form` and `flavor_global_form` to select these group assignments:

- **Variant (II) (`ortho_global_form="SO"` or `None`, default)**: Connected $\mathrm{SO}(N)$ gauge groups keep odd-degree Pfaffian Casimir invariants and odd-sum magnetic monopole sectors.
- **Variant (I) (`ortho_global_form="O+"`)**: Disconnected $\mathrm{O}^+(N) = \mathrm{SO}(N) \rtimes \mathbb{Z}_2^{\mathcal{C}}$ gauge groups gauge charge conjugation, projecting out odd-degree orthogonal Casimirs together with odd topological monopole sectors. On $T_{[1^7]}^{[2, 2, 2]}[\mathrm{USp}(6)]$, Variant (II) enhances the $\mathcal{O}(t^1)$ Coulomb symmetry to $\dim \mathfrak{so}(7) = 21$, whereas Variant (I) leaves only the $\dim \mathfrak{so}(3) = 3$ flavor currents.
- **Parity-conditional & per-node choices**: Mixed global forms often appear along a single alternating quiver. Passing `"odd_O+"` or `"even_O+"` (or their `O-` counterparts) assigns $\mathrm{O}^\pm$ only to odd-$N$ or even-$N$ orthogonal slots while keeping all remaining orthogonal nodes connected $\mathrm{SO}$, whereas lists or index dictionaries fix individual nodes.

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
