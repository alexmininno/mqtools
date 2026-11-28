# 11. Nilpotent Orbits & $T_\rho^\sigma[G]$ Theories

Nilpotent orbits $\mathcal{O} \subset \mathfrak{g}$ of complex semisimple Lie algebras govern both the geometry of $3\text{d}\ \mathcal{N}=4$ Coulomb and Higgs branch closures $\overline{\mathcal{O}}$ and the punctuation data of Gaiotto--Witten $T_\rho^\sigma[G]$ linear quiver gauge theories. By the Jacobson--Morozov theorem, every nilpotent orbit corresponds up to conjugacy to an $\mathfrak{sl}(2)$-triple $(E, H, F) \subset \mathfrak{g}$, grading the Lie algebra into eigenspaces $\mathfrak{g} = \bigoplus_{k \in \mathbb{Z}} \mathfrak{g}_k$ of $\operatorname{ad}_H$ with complex and quaternionic orbit dimensions given by

$$
\dim_{\mathbb{C}} \mathcal{O} = \dim \mathfrak{g} - \dim \mathfrak{g}_0 - \dim \mathfrak{g}_1 \, , \qquad \dim_{\mathbb{H}} \overline{\mathcal{O}} = \frac{1}{2} \dim_{\mathbb{C}} \mathcal{O} \, . \tag{1}
$$

`mqtools` provides complete catalogs of classical and Bala--Carter exceptional nilpotent orbits, partition collapse and Barbasch--Vogan--Spaltenstein duality engines, and builders returning [`Quiver`](../reference/quiver.md#mqtools.Quiver) instances whose Hilbert series return [`SeriesResult`](../reference/series_result.md#mqtools.SeriesResult) objects for unitary and orthosymplectic $T_\rho^\sigma[G]$ families.

---

## 1. Classical & Exceptional Nilpotent Orbit Catalogs

### 1.1 Orbit Catalogs & Extremal Nilpotent Orbits

[`mq.nilpotent_orbits`](../reference/nilpotent_orbits.md#mqtools.nilpotent_orbits) returns a [`NilpotentOrbitList`](../reference/nilpotent_orbits.md#mqtools.NilpotentOrbitList) containing every [`NilpotentOrbit`](../reference/nilpotent_orbits.md#mqtools.NilpotentOrbit) of a classical or exceptional Lie algebra, ordered in reverse-lexicographic partition order (from $[N]$ down to $[1, \dots, 1]$) on classical families and by ascending complex dimension (from `"0"` up to the principal Bala--Carter orbit) on exceptional families. Extremal orbits are exposed via `.zero`, `.minimal`, `.subregular`, and `.principal` (`.regular`), together with their weighted Dynkin labels $d_i \in \{0, 1, 2\}$.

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

Individual orbits are retrieved by classical partition or Bala--Carter string via [`mq.get_nilpotent_orbit`](../reference/nilpotent_orbits.md#mqtools.get_nilpotent_orbit) (backed by [`mq.EXCEPTIONAL_ORBITS`](../reference/nilpotent_orbits.md#mqtools.EXCEPTIONAL_ORBITS)), whereas [`mq.identify_nilpotent_orbit`](../reference/nilpotent_orbits.md#mqtools.identify_nilpotent_orbit) filters orbits matching a target complex dimension $\dim_{\mathbb{C}} \mathcal{O}$. Each [`NilpotentOrbit`](../reference/nilpotent_orbits.md#mqtools.NilpotentOrbit) records the maximal reductive subalgebra `.centralizer` ($\mathfrak{f} \subseteq \mathfrak{g}^e$) together with the full Lie centralizer dimension `.centralizer_dim` ($\dim \mathfrak{g}^e = \dim \mathfrak{g} - \dim_{\mathbb{C}} \mathcal{O} = \dim \mathfrak{f} + \dim \mathfrak{u}_e$), evenness `.is_even` ($d_i \in \{0, 2\}$), Lusztig specialness `.is_special`, and Zariski closure containment `.dominates(other)`.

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

In $D_{2n} = \mathfrak{so}(4n)$, any **very-even** partition (containing only even parts, each with even multiplicity) splits into two distinct $\mathrm{SO}(4n)$ nilpotent orbits $\mathcal{O}^I$ and $\mathcal{O}^{II}$ exchanged by the $\mathbb{Z}_2$ outer automorphism of $\mathrm{O}(4n)$. Passing `spinor="I"` or `spinor="II"` to [`mq.get_nilpotent_orbit`](../reference/nilpotent_orbits.md#mqtools.get_nilpotent_orbit) (or [`mq.classical_partition_to_weighted_dynkin`](../reference/nilpotent_orbits.md#mqtools.classical_partition_to_weighted_dynkin)) selects the corresponding spinor chirality on the $D_{2n}$ fork nodes.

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

Every [`NilpotentOrbit`](../reference/nilpotent_orbits.md#mqtools.NilpotentOrbit) constructs the weight projection matrix `.sl2_projection_matrix()` of its Jacobson--Morozov $\mathfrak{sl}(2) \subset \mathfrak{g}$ subalgebra, decomposes the adjoint representation into $\mathfrak{sl}(2)$ spin multiplets via `.branch_sl2_adjoint()` (or any representation via `.branch_sl2_irrep(...)`), and cross-checks `(1)` via `.dim_from_branching()`. For the $2A_2$ orbit of $\mathfrak{e}_6$, $\mathbf{78} \to 8 \cdot [4] \oplus 8 \cdot [2] \oplus 14 \cdot [0]$ gives $\dim \mathfrak{g}_0 = 8 + 8 + 14 = 30$, $\dim \mathfrak{g}_1 = 0$, and $\dim_{\mathbb{C}} \mathcal{O}_{2A_2} = 78 - 30 = 48$.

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

Classical nilpotent orbits of $\mathfrak{sl}(N)$, $\mathfrak{so}(N)$, and $\mathfrak{usp}(2n)$ are classified by integer partitions $\lambda \vdash N$ subject to parity multiplicity rules:

- **Type $B_n$ / $D_n$ ($\mathfrak{so}(N)$)**: Even parts must occur with even multiplicity.
- **Type $C_n$ ($\mathfrak{usp}(2n)$)**: Odd parts must occur with even multiplicity.

### 3.1 Admissible $B/C/D$ Partitions, Dominance & Orbit Dimensions

[`mq.get_partitions`](../reference/nilpotent_orbits.md#mqtools.get_partitions) enumerates all admissible partitions of $N$ for a given Cartan series, [`mq.is_partition`](../reference/nilpotent_orbits.md#mqtools.is_partition) validates parity rules, [`mq.dominates_partition`](../reference/nilpotent_orbits.md#mqtools.dominates_partition) tests the dominance partial order $\lambda \ge \mu$, and [`mq.dim_su`](../reference/nilpotent_orbits.md#mqtools.dim_su), [`mq.dim_so`](../reference/nilpotent_orbits.md#mqtools.dim_so), and [`mq.dim_usp`](../reference/nilpotent_orbits.md#mqtools.dim_usp) evaluate the closed-form complex orbit dimensions from transpose partition parts.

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

[`mq.collapse_partition`](../reference/nilpotent_orbits.md#mqtools.collapse_partition) projects an arbitrary integer partition onto the largest dominated $B/C/D$-partition, while [`mq.spaltenstein_dual`](../reference/nilpotent_orbits.md#mqtools.spaltenstein_dual) maps an admissible partition $\sigma$ of $\mathfrak{g}$ to its Barbasch--Vogan--Spaltenstein dual partition $\sigma^\vee$ in the Langlands dual algebra $\mathfrak{g}^\vee$ ($A_n \leftrightarrow A_n$, $B_n \leftrightarrow C_n$, $D_n \leftrightarrow D_n$). Calling `.spaltenstein_dual()` on a [`NilpotentOrbit`](../reference/nilpotent_orbits.md#mqtools.NilpotentOrbit) returns the dual `NilpotentOrbit` instance in $\mathfrak{g}^\vee$.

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

For a classical group $G$ with Langlands dual $G^\vee$, a pair of partitions $(\rho, \sigma)$---where $\rho$ is a partition of $G^\vee$ and $\sigma$ is a partition of $G$ satisfying $\sigma^T > \rho$---defines the $3\text{d}\ \mathcal{N}=4$ linear quiver theory $T_\rho^\sigma[G]$. Under 3d mirror symmetry, swapping $(\rho, \sigma) \leftrightarrow (\sigma, \rho)$ exchanges the Coulomb and Higgs branches as Slodowy slice intersections

$$
\mathcal{M}_C\!\left(T_\rho^\sigma[G]\right) = \mathcal{S}_\rho \cap \overline{\mathcal{O}}_{\sigma^\vee} \subset \mathfrak{g}^\vee \, , \qquad \mathcal{M}_H\!\left(T_\rho^\sigma[G]\right) = \mathcal{S}_\sigma \cap \overline{\mathcal{O}}_{\rho^\vee} \subset \mathfrak{g} \, . \tag{2}
$$

### 4.1 Unitary $T_\rho^\sigma[\mathrm{SU}(N)]$ Mirror Pairs

[`mq.t_su`](../reference/nilpotent_orbits.md#mqtools.t_su) constructs unitary $T_\rho^\sigma[\mathrm{SU}(N)]$ [`Quiver`](../reference/quiver.md#mqtools.Quiver) instances displaying positive-rank gauge and flavor nodes. For $\rho = [1^4]$ and $\sigma = [2, 2]$ in $\mathrm{SU}(4)$, $\sigma^\vee = \sigma^T = [2, 2]$ has $\dim_{\mathbb{H}} \overline{\mathcal{O}}_{[2, 2]} = 4$, and the Coulomb branch [`SeriesResult`](../reference/series_result.md#mqtools.SeriesResult) of $T_{[1^4]}^{[2, 2]}[\mathrm{SU}(4)]$ matches the Higgs branch Hilbert series of its mirror $T_{[2, 2]}^{[1^4]}[\mathrm{SU}(4)]$.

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

![3d Mirror Pair of T_rho^sigma[SU(4)] Quivers](../assets/images/t_rho_sigma_mirror_quivers.png)

### 4.2 Orthosymplectic $T_\rho^\sigma[G]$ Builders & Unified Dispatcher

[`mq.t_so_even`](../reference/nilpotent_orbits.md#mqtools.t_so_even), [`mq.t_so_odd`](../reference/nilpotent_orbits.md#mqtools.t_so_odd), [`mq.t_usp`](../reference/nilpotent_orbits.md#mqtools.t_usp), [`mq.t_usp_prime`](../reference/nilpotent_orbits.md#mqtools.t_usp_prime), and the unified dispatcher [`mq.t_rho_sigma`](../reference/nilpotent_orbits.md#mqtools.t_rho_sigma) implement the Hanany--Witten orientifold brane-interval rules (`arXiv:1410.1548`) for alternating $\mathrm{SO}/\mathrm{USp}$ linear quivers, enforcing the parity shifts [`mq.r_o_even`](../reference/nilpotent_orbits.md#mqtools.r_o_even), [`mq.r_o_odd`](../reference/nilpotent_orbits.md#mqtools.r_o_odd), and [`mq.r_usp`](../reference/nilpotent_orbits.md#mqtools.r_usp).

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

Every orthosymplectic $T_\rho^\sigma[G]$ builder accepts `ortho_global_form` and `flavor_global_form` to select global group forms on orthogonal gauge and flavor nodes (`arXiv:1410.1548`):

- **Variant (II) (`ortho_global_form="SO"` or `None`, default)**: Assigns connected $\mathrm{SO}(N)$ gauge groups, retaining odd-degree Pfaffian Casimirs and odd-sum magnetic flux sectors.
- **Variant (I) (`ortho_global_form="O+"`)**: Assigns $\mathrm{O}^+(N) = \mathrm{SO}(N) \rtimes \mathbb{Z}_2^{\mathcal{C}}$ gauge groups, projecting out odd-degree orthogonal Casimirs and odd topological monopole sectors. On $T_{[1^7]}^{[2, 2, 2]}[\mathrm{USp}(6)]$, Variant (II) enhances the $\mathcal{O}(t^1)$ Coulomb global symmetry to $\dim \mathfrak{so}(7) = 21$, whereas Variant (I) leaves only the $\dim \mathfrak{so}(3) = 3$ currents of the flavor node.
- **Parity-conditional & per-node schedules (`"odd_O+"`, `"odd_O-"`, `"even_O+"`, `"even_O-"`, sequences, or mappings)**: Both `ortho_global_form` and `flavor_global_form` accept parity-conditional shorthands (applying $\mathrm{O}^\pm$ only to odd-$N$ or even-$N$ orthogonal slots while keeping remaining slots connected $\mathrm{SO}$) as well as per-node lists or index mappings.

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
