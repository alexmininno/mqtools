# 11. Nilpotent Orbits & $T_\rho^\sigma[G]$ Theories

Nilpotent orbits $\mathcal{O} \subset \mathfrak{g}$ of complex semisimple Lie algebras govern both the geometry of $3\text{d}\ \mathcal{N}=4$ Coulomb/Higgs branch closures $\overline{\mathcal{O}}$ and the punctuation data of Gaiotto--Witten $T_\rho^\sigma[G]$ linear quiver gauge theories. By the Jacobson--Morozov theorem, every nilpotent orbit corresponds up to conjugacy to an $\mathfrak{sl}(2)$-triple $(E, H, F) \subset \mathfrak{g}$, grading the Lie algebra into eigenspaces $\mathfrak{g} = \bigoplus_{k \in \mathbb{Z}} \mathfrak{g}_k$ of $\operatorname{ad}_H$ with complex orbit dimension

$$
\dim_{\mathbb{C}} \mathcal{O} = \dim \mathfrak{g} - \dim \mathfrak{g}_0 - \dim \mathfrak{g}_1, \qquad \dim_{\mathbb{H}} \overline{\mathcal{O}} = \frac{1}{2} \dim_{\mathbb{C}} \mathcal{O}.
$$

`mqtools` provides complete catalogs of classical and Bala--Carter exceptional nilpotent orbits, partition collapse and Spaltenstein duality engines, and builders for unitary and orthosymplectic $T_\rho^\sigma[G]$ magnetic quivers.

---

## 1. Classical & Exceptional Nilpotent Orbit Catalogs

[`mqtools.nilpotent_orbits`](../reference/nilpotent_orbits.md#mqtools.nilpotent_orbits) returns a [`NilpotentOrbitList`](../reference/nilpotent_orbits.md#mqtools.NilpotentOrbitList) containing every [`NilpotentOrbit`](../reference/nilpotent_orbits.md#mqtools.NilpotentOrbit) of a classical or exceptional Lie algebra, ordered from the principal (regular) orbit down to the zero orbit. Orbits can be retrieved by partition, Bala--Carter label, or extremal property (`.zero`, `.minimal`, `.subregular`, `.principal`), or via [`mqtools.get_nilpotent_orbit`](../reference/nilpotent_orbits.md#mqtools.get_nilpotent_orbit).

```python
import mqtools

orbs_a3 = mqtools.nilpotent_orbits("A3")
print(f"A3 orbit labels: {orbs_a3.labels}")
for name in ("zero", "minimal", "subregular", "principal"):
    o = getattr(orbs_a3, name)
    print(f"{name:10s}: label={o.label:12s} dim_C={o.dim:2d} dim_H={o.quaternionic_dim} dynkin={o.weighted_dynkin}")
orb_sub = mqtools.get_nilpotent_orbit("A3", [3, 1])
print(f"Subregular [3, 1] centralizer: {orb_sub.centralizer} (dim={orb_sub.centralizer_dim})")
```

```text
A3 orbit labels: ['[4]', '[3, 1]', '[2, 2]', '[2, 1, 1]', '[1, 1, 1, 1]']
zero      : label=[1, 1, 1, 1] dim_C= 0 dim_H=0 dynkin=[0, 0, 0]
minimal   : label=[2, 1, 1]    dim_C= 6 dim_H=3 dynkin=[1, 0, 1]
subregular: label=[3, 1]       dim_C=10 dim_H=5 dynkin=[2, 0, 2]
principal : label=[4]          dim_C=12 dim_H=6 dynkin=[2, 2, 2]
Subregular [3, 1] centralizer: U1 (dim=5)
```

---

## 2. Very-Even Spinor Splitting & $\mathfrak{sl}(2)$-Triple Branching

In $D_{2n} = \mathfrak{so}(4n)$, any **very-even** partition (containing only even parts, each with even multiplicity) splits into two distinct $\mathrm{SO}(4n)$ nilpotent orbits $\mathcal{O}^I$ and $\mathcal{O}^{II}$ exchanged by the $\mathbb{Z}_2$ outer automorphism of $\mathrm{O}(4n)$, selected via `spinor="I"` or `spinor="II"`. Every [`NilpotentOrbit`](../reference/nilpotent_orbits.md#mqtools.NilpotentOrbit) also constructs the projection matrix of its Jacobson--Morozov $\mathfrak{sl}(2)$ subalgebra and branches the adjoint representation via `.branch_sl2_adjoint()`:

```python
spin_i = mqtools.get_nilpotent_orbit("D4", [2, 2, 2, 2], spinor="I")
spin_ii = mqtools.get_nilpotent_orbit("D4", [2, 2, 2, 2], spinor="II")
print(f"D4 [2,2,2,2]^I : label={spin_i.label}, dynkin={spin_i.weighted_dynkin}")
print(f"D4 [2,2,2,2]^II: label={spin_ii.label}, dynkin={spin_ii.weighted_dynkin}")

orb_e6 = mqtools.get_nilpotent_orbit("E6", "2A2")
print(f"E6 2A2: dim_C={orb_e6.dim}, dim_H={orb_e6.quaternionic_dim}, centralizer={orb_e6.centralizer}")
print(f"Adjoint branching to sl(2) x f:\n  {orb_e6.branch_sl2_adjoint()}")
print(f"Dimension from sl(2) grading: {orb_e6.dim_from_branching()}")
```

```text
D4 [2,2,2,2]^I : label=[2, 2, 2, 2]^I, dynkin=[0, 0, 2, 0]
D4 [2,2,2,2]^II: label=[2, 2, 2, 2]^II, dynkin=[0, 0, 0, 2]
E6 2A2: dim_C=48, dim_H=24, centralizer=G2
Adjoint branching to sl(2) x f:
  8*(4,) + 8*(2,) + 14*(0,)
Dimension from sl(2) grading: 48
```

---

## 3. Classical Partitions, Collapse & Spaltenstein Duality

Classical nilpotent orbits of $\mathfrak{sl}(N)$, $\mathfrak{so}(N)$, and $\mathfrak{usp}(2n)$ are classified by integer partitions $\lambda \vdash N$ subject to parity multiplicity rules:

- **Type $B_n$ / $D_n$ ($\mathfrak{so}(N)$)**: Even parts must occur with even multiplicity.
- **Type $C_n$ ($\mathfrak{usp}(2n)$)**: Odd parts must occur with even multiplicity.

[`mqtools.get_partitions`](../reference/nilpotent_orbits.md#mqtools.get_partitions) enumerates admissible partitions, [`mqtools.collapse_partition`](../reference/nilpotent_orbits.md#mqtools.collapse_partition) projects an arbitrary integer partition onto the largest dominated $B/C/D$-partition `list[int]`, [`mqtools.dominates_partition`](../reference/nilpotent_orbits.md#mqtools.dominates_partition) tests the dominance partial order $\lambda \ge \mu$ (`bool`), and [`mqtools.spaltenstein_dual`](../reference/nilpotent_orbits.md#mqtools.spaltenstein_dual) maps an admissible partition `sigma` of $\mathfrak{g}$ to its Barbasch--Vogan--Spaltenstein dual partition `list[int]` in the Langlands dual algebra $\mathfrak{g}^\vee$ ($A_n \leftrightarrow A_n$, $B_n \leftrightarrow C_n$, $D_n \leftrightarrow D_n$). Calling `.spaltenstein_dual()` on a [`NilpotentOrbit`](../reference/nilpotent_orbits.md#mqtools.NilpotentOrbit) instance returns the dual `NilpotentOrbit` object in $\mathfrak{g}^\vee$.

```python
p_b3 = mqtools.get_partitions(7, algebra="B")
print(f"Valid B3 partitions of 7: {p_b3}")
raw_p = [4, 2, 1]
collapsed_b = mqtools.collapse_partition(raw_p, algebra="B")
dual_b = mqtools.spaltenstein_dual(collapsed_b, algebra="B")
orb_dual = mqtools.get_nilpotent_orbit("B3", collapsed_b).spaltenstein_dual()
print(f"B-collapse of {raw_p}: {collapsed_b}, Spaltenstein dual in C3: {dual_b} ({orb_dual.algebra} {orb_dual.label})")
print(f"[3, 2, 2] dominates [3, 1, 1, 1, 1]? {mqtools.dominates_partition([3, 2, 2], [3, 1, 1, 1, 1])}")
print(f"dim_su([3, 1]) = {mqtools.dim_su([3, 1])}, dim_so([3, 2, 2]) = {mqtools.dim_so([3, 2, 2])}, dim_usp([4, 2]) = {mqtools.dim_usp([4, 2])}")
```

```text
Valid B3 partitions of 7: [[1, 1, 1, 1, 1, 1, 1], [3, 1, 1, 1, 1], [2, 2, 1, 1, 1], [5, 1, 1], [3, 3, 1], [3, 2, 2], [7]]
B-collapse of [4, 2, 1]: [3, 3, 1], Spaltenstein dual in C3: [2, 2, 2] (C3 [2, 2, 2])
[3, 2, 2] dominates [3, 1, 1, 1, 1]? True
dim_su([3, 1]) = 10, dim_so([3, 2, 2]) = 12, dim_usp([4, 2]) = 16
```

---

## 4. Gaiotto--Witten $T_\rho^\sigma[G]$ Linear Quivers & 3d Mirror Symmetry

For a classical group $G$ with Langlands dual $G^\vee$, a pair of partitions $(\rho, \sigma)$---where $\rho$ is a partition of $G^\vee$ and $\sigma$ is a partition of $G$ satisfying $\sigma^T > \rho$---defines the $3\text{d}\ \mathcal{N}=4$ linear quiver theory $T_\rho^\sigma[G]$. Under 3d mirror symmetry, swapping $(\rho, \sigma) \leftrightarrow (\sigma, \rho)$ exchanges the Coulomb and Higgs branches according to

$$
\mathcal{M}_C\!\left(T_\rho^\sigma[G]\right) = \mathcal{S}_\rho \cap \overline{\mathcal{O}}_{\sigma^\vee} \subset \mathfrak{g}^\vee, \qquad \mathcal{M}_H\!\left(T_\rho^\sigma[G]\right) = \mathcal{S}_\sigma \cap \overline{\mathcal{O}}_{\rho^\vee} \subset \mathfrak{g}.
$$

[`mqtools.t_su`](../reference/nilpotent_orbits.md#mqtools.t_su), [`mqtools.t_so_even`](../reference/nilpotent_orbits.md#mqtools.t_so_even), [`mqtools.t_so_odd`](../reference/nilpotent_orbits.md#mqtools.t_so_odd), [`mqtools.t_usp`](../reference/nilpotent_orbits.md#mqtools.t_usp), [`mqtools.t_usp_prime`](../reference/nilpotent_orbits.md#mqtools.t_usp_prime), and the unified dispatcher [`mqtools.t_rho_sigma`](../reference/nilpotent_orbits.md#mqtools.t_rho_sigma) build these quivers in compact inline chain notation (displaying only positive-rank gauge and flavor nodes):

```python
q_orig = mqtools.t_su(rho=[1, 1, 1, 1], sigma=[2, 2])
q_mirr = mqtools.t_su(rho=[2, 2], sigma=[1, 1, 1, 1])
print("=== T_rho^sigma[SU(4)] ===")
print(q_orig)
print("---")
print(q_mirr)

q_b3 = mqtools.t_so_odd(rho=[1, 1, 1, 1, 1, 1], sigma=[3, 2, 2])
print("--- T_rho^sigma[SO(7)] ---")
print(q_b3)
```

```text
=== T_rho^sigma[SU(4)] ===
(1) - (2)([U(2)]) - (1)
dim_CB = 4 | dim_HB = 2 | balance = Good (excess: {0:0, 1:0, 3:0})
---
(2) - [U(4)]
dim_CB = 2 | dim_HB = 4 | balance = Good (excess: {0:0})
--- T_rho^sigma[SO(7)] ---
(SO(1)) - (USp(2)) - (SO(3)) - (USp(4))([SO(1)]) - (SO(4))([USp(2)]) - (USp(2))
dim_CB = 7 | dim_HB = 3 | balance = Bad (excess: {0:1, 1:-1, 2:1, 3:-1, 5:1, 7:-1})
```

![3d Mirror Pair of T_rho^sigma[SU(4)] Quivers](../assets/images/t_rho_sigma_mirror_quivers.png)
