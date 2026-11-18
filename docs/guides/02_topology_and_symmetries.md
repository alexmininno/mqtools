# 2. Quiver Topology, Balance Diagnostics & Automorphisms

Before evaluating a Hilbert series or constructing a Hasse diagram, a magnetic quiver $Q$ can be characterized by rapid graph-theoretic and physical invariants: its per-node excess vector $\vec{e}$, its Gaiotto--Witten balance class (`'Good'`, `'Ugly'`, or `'Bad'`), its quaternionic Coulomb and Higgs branch dimensions $\dim_{\mathbb{H}}\mathcal{M}_C(Q)$ and $\dim_{\mathbb{H}}\mathcal{M}_H(Q)$, its star-leg partition structure, its Weisfeiler--Lehman isomorphism hash, and its discrete automorphism group $\mathrm{Aut}(Q)$.

---

## 1. Node Excess & Balance Across Gauge Algebras

For each gauge node $v \in V_{\text{gauge}}(Q)$, `compute_excess(q)` (also accessible via the `q.excess` and `q.balances` properties) evaluates the excess number $e_v$ by summing the effective fundamental hypermultiplet index contributed by all incident bifundamental edges, self-loops `@`, and multi-node hyperedges according to

$$
e_v = \begin{cases}
N_{f,v}^{\text{eff}} - 2N_v & \text{if } \mathfrak{g}_v = \mathfrak{u}(N_v), \\
N_{f,v}^{\text{eff}} - 2N_v + 1 & \text{if } \mathfrak{g}_v = \mathfrak{su}(N_v), \\
N_{f,v}^{\text{eff}} - N_v + 1 & \text{if } \mathfrak{g}_v = \mathfrak{so}(N_v), \\
N_{f,v}^{\text{eff}} - 2r_v - 1 & \text{if } \mathfrak{g}_v = \mathfrak{usp}(2r_v), \\
N_{f,v}^{\text{eff}} - s(\mathfrak{g}_v) & \text{if } \mathfrak{g}_v \in \{\mathfrak{g}_2, \mathfrak{f}_4, \mathfrak{e}_6, \mathfrak{e}_7, \mathfrak{e}_8\},
\end{cases} \tag{1}
$$

where $s(\mathfrak{g}_2) = 4$, $s(\mathfrak{f}_4) = 3$, $s(\mathfrak{e}_6) = 4$, $s(\mathfrak{e}_7) = 3$, and $s(\mathfrak{e}_8) = 2$, and where $N_{f,v}^{\text{eff}} = \frac{1}{2}N_{\text{half},v}^{\text{eff}}$ for self-conjugate fundamentals ($\mathfrak{so}, \mathfrak{usp}, \mathfrak{g}_2, \mathfrak{f}_4, \mathfrak{e}_7, \mathfrak{e}_8$). Higher-rank self-loops on a unitary node $\mathfrak{u}(N)$ contribute $2N$ (adjoint), $N - 1$ (antisymmetric $\Lambda^2$), $N + 1$ (symmetric $\mathrm{Sym}^2$), or $1$ (determinant) to $N_{f,v}^{\text{eff}}$, except for a neutral adjoint self-loop on $\mathfrak{u}(1)$, which contributes $0$.

![Node Excess and Balance](../assets/images/node_excess_balance.png)

```python
import mqtools as mq

for label, spec in [
    ("T[SU(4)]", "(1)-(2)-(3)-[4]"),
    ("SU(3) N_f=5", "(SU(3))-[5]"),
    ("OS balanced", "(SO(4))-(USp(4))-[SO(6)]"),
    ("U(2)@ - [2]", "(2)@-[2]"),
]:
    q = mq.Quiver(spec)
    print(f"{label:<14} -> excess = {q.excess}, status = {q.status!r}")
```

```text
T[SU(4)]       -> excess = {0: 0, 1: 0, 2: 0}, status = 'Good'
SU(3) N_f=5    -> excess = {0: 0}, status = 'Good'
OS balanced    -> excess = {0: -1, 1: 0}, status = 'Bad'
U(2)@ - [2]    -> excess = {0: 2}, status = 'Good'
```

---

## 2. Good, Ugly & Bad Classification (`classify_quiver`)

`classify_quiver(q)` (exposed on `Quiver` as `q.status`, `q.classification`, `q.is_good`, `q.is_ugly`, and `q.is_bad`) combines local node excess checks with a collective block-monopole probe:

- **`'Good'`**: Every gauge node satisfies $e_v \ge 0$, and no collective center-of-mass or adjoint-unitary block monopole has $2\Delta(\vec{m}) = 1$.
- **`'Ugly'`**: No gauge node is bad, and either (i) at least one $\mathfrak{u}(N)$ node has $e_v = -1$ (or an $\mathfrak{su}(N)$, $\mathfrak{so}(N)$, or $\mathfrak{usp}(2r)$ node has $-1 < e_v < 0$, such as $e_v = -1/2$), or (ii) all local excesses satisfy $e_v \ge 0$ but a collective block monopole (such as the $k$-instanton center-of-mass mode on an unframed $\mathfrak{u}(1)$-leaf affine Dynkin quiver) sits at $2\Delta = 1$ ($\Delta = 1/2$).
- **`'Bad'`**: At least one $\mathfrak{u}(N)$ node has $e_v < -1$, at least one $\mathfrak{su}(N)$, $\mathfrak{so}(N)$, or $\mathfrak{usp}(2r)$ node has $e_v \le -1$, or at least one exceptional node ($\mathfrak{g}_2, \mathfrak{f}_4, \mathfrak{e}_6, \mathfrak{e}_7, \mathfrak{e}_8$) has $e_v < 0$.

![Good, Ugly, and Bad Transitions](../assets/images/good_ugly_bad_transition.png)

```python
import mqtools as mq

# Unframed rank-2 E_6 instanton quiver: all local e_i >= 0, but collective Delta = 1/2
q_inst = mq.Quiver(
    [mq.QuiverNode(r) for r in (1, 2, 4, 6, 4, 2, 4, 2)],
    [(0, 1, 1), (1, 2, 1), (2, 3, 1), (3, 4, 1), (4, 5, 1), (3, 6, 1), (6, 7, 1)],
)

for name, q in [
    ("U(2)-[4]", mq.Quiver("(2)-[4]")),
    ("U(2)-[3]", mq.Quiver("(2)-[3]")),
    ("U(2)-[2]", mq.Quiver("(2)-[2]")),
    ("k=2 E6 inst", q_inst),
]:
    with mq.mute_warnings():
        print(
            f"{name:<12}: excess={q.excess}, status={q.status!r}, "
            f"dim_cb={q.dim_cb()}, dim_hb={q.higgs_dim}"
        )
```

```text
U(2)-[4]    : excess={0: 0}, status='Good', dim_cb=2, dim_hb=4
U(2)-[3]    : excess={0: -1}, status='Ugly', dim_cb=2, dim_hb=2
U(2)-[2]    : excess={0: -2}, status='Bad', dim_cb=2, dim_hb=0
k=2 E6 inst : excess={0: 0, 1: 1, 2: 0, 3: 0, 4: 0, 5: 0, 6: 0, 7: 0}, status='Ugly', dim_cb=24, dim_hb=2
```

To enforce non-negative node excesses as a hard invariant (raising a `ValueError` on any underbalanced node with $e_v < 0$), call `mq.validate_excess(q, strict=True)` or construct the quiver with `Quiver(..., strict=True)`.

---

## 3. Quaternionic Moduli Space Dimensions (`dim_cb` and `dim_hb`)

### Coulomb Branch Dimension
`mq.dim_cb(q)` (and `q.coulomb_dim` / `q.dim_cb()`) evaluates the quaternionic dimension of the Coulomb branch via

$$
\dim_{\mathbb{H}}\mathcal{M}_C(Q) = \sum_{v \in V_{\text{gauge}}} \mathrm{rk}(\mathfrak{g}_v) - \delta_{\text{decouple}}, \tag{2}
$$

where $\delta_{\text{decouple}} = 1$ if and only if $Q$ is unframed, every gauge node has unitary algebra $\mathfrak{u}(N_v)$, and at least one connected gauge component has cycle-consistent gauge--gauge charge ratios $r_v / r_u = q_u / q_v$ with no charged self-loop, so that a $1\text{d}$ abelian subgroup $\mathrm{U}(1)_{\text{diag}}$ acts trivially on all hypermultiplets.

### Higgs Branch Dimension
`mq.dim_hb(q, warn=True)` (and `q.higgs_dim` / `q.dim_hb()`) evaluates the quaternionic dimension of the Higgs branch under full Higgsing according to

$$
\dim_{\mathbb{H}}\mathcal{M}_H(Q) = n_H - n_V + \delta_{\text{decouple}} + h_{\text{free}} = \sum_{e \in E} n_{H}(e) + \sum_{h \in H} n_{H}(h) + \sum_{v \in V_{\text{gauge}}} \left(n_{H,\text{self}}(v) - \dim \mathfrak{g}_v\right) + \delta_{\text{decouple}} + h_{\text{free}}. \tag{3}
$$

If $Q$ contains a non-Lagrangian bond (attaching non-unit hypermultiplet charge $|q| \neq 1$ to a non-abelian node) or fails the full-Higgsing bound ($n_H - n_V + \delta_{\text{decouple}} < 0$), `dim_hb` emits an `MqtoolsWarning` (unless `warn=False` or `mute_warnings()` is active) and returns `None`.

---

## 4. Star Topologies & Generating Partitions

Many 3d mirror duals of $4\text{d}\ \mathcal{N}=2$ Class $\mathcal{S}$ fixtures and $5\text{d}$ SCFTs are **star-shaped quivers** consisting of linear $T_\rho[G]$ tails glued at a central node $v_c$. `mqtools` provides topological predicates and an inverse partition solver for star quivers:

- `is_star_shaped(q)`: Returns `True` if $Q$ is a tree (connected and acyclic) with at most one branching node of degree $\ge 3$.
- `find_center_node(q)`: Returns the index of the unique branching node of degree $\ge 3$ (or the highest-rank node on a linear chain), or `None` if multiple branching vertices exist.
- `get_legs_lengths(q)`: Removes the central node and returns the sorted list of node counts in the radiating legs.
- `is_e_shaped(q, algebra)`: Checks whether `get_legs_lengths(q)` matches the finite $E_6$ (`[1, 2, 2]`), $E_7$ (`[1, 2, 3]`), or $E_8$ (`[1, 2, 4]`) leg lengths.
- `is_scaled_affine(q)`: Checks whether $Q$ is isomorphic to a $k$-fold rank-scaled affine Dynkin quiver $k \cdot \mathfrak{g}^{(1)}$ with $k = \gcd(N_v) > 1$.
- `get_generating_partitions(q)` (and `q.generating_partitions`): Inverts each leg outward from the central node to recover the generating partitions $\rho^{(a)}$ of $T_{\rho^{(a)}}[G]$.

![Star and Cyclic Topologies](../assets/images/star_and_cyclic_topologies.png)

```python
import mqtools as mq

q_e6_fin = mq.dynkin_quiver("E6")
q_e6_aff = mq.affine_dynkin_quiver("E6")
q_scaled = mq.affine_dynkin_quiver("E6", k=3)

print("Finite E_6 legs:", q_e6_fin.get_legs_lengths(), "is_e_shaped('E6'):", q_e6_fin.is_e_shaped("E6"))
print("Affine E_6^(1) center:", q_e6_aff.find_center_node(), "legs:", q_e6_aff.get_legs_lengths())
print("Affine E_6^(1) generating partitions:", q_e6_aff.get_generating_partitions())
print("3 * E_6^(1) is_scaled_affine:", q_scaled.is_scaled_affine())
```

```text
Finite E_6 legs: [1, 2, 2] is_e_shaped('E6'): True
Affine E_6^(1) center: 2 legs: [2, 2, 2]
Affine E_6^(1) generating partitions: [[1, 1, 1], [1, 1, 1], [1, 1, 1]]
3 * E_6^(1) is_scaled_affine: True
```

---

## 5. Isomorphism Testing & Weisfeiler--Lehman Hashing

Physical observables of a quiver $Q$ depend only on its unlabeled isomorphism class. To compare quivers regardless of how their vertices were numbered:

- `get_wl_hash(q, include_rebalancing=True)` computes a hexadecimal Weisfeiler--Lehman graph hash encoding node algebras, global forms, dimensions $N_v$, ranks $r_v$, flavor flags, rebalancing flags, and directed edge charges.
- `get_quiver_id(q, include_rebalancing=False)` computes the canonical database hash identifier (ignoring transient `is_rebalancing` markers by default).
- `are_isomorphic(q1, q2, include_rebalancing=True)` (and `q1.is_isomorphic(q2)` / `q1.equals(q2, up_to_isomorphism=True)`) runs an exact VF2 graph isomorphism check on the charge-oriented directed representation of both quivers.

```python
import mqtools as mq

# Same quiver with permuted vertex numbering
q1 = mq.Quiver("(1)-(2)-(3)-[4]")
q2 = mq.Quiver(
    [mq.QuiverNode.from_str("[4]"), 3, 2, 1],
    [(0, 1, 1), (1, 2, 1), (2, 3, 1)],
)

print("WL hash match: ", mq.get_wl_hash(q1) == mq.get_wl_hash(q2))
print("VF2 isomorphic:", mq.are_isomorphic(q1, q2))
print("Exact equality:", q1.equals(q2, up_to_isomorphism=False))
```

```text
WL hash match:  True
VF2 isomorphic: True
Exact equality: False
```

---

## 6. Graph Automorphisms & Subgroup Lattices

The structural automorphism group $\mathrm{Aut}(Q)$ consists of all permutations $\sigma$ of $V(Q)$ that preserve node types $(G_v, N_v, r_v, \text{is\_flavor})$ and edge weights $w_{uv}$. In `mqtools`:

- `get_symmetries(q)` (and `q.symmetries`) computes the full automorphism group as a `SymmetryGroup` instance, identifying its finite group isomorphism class (`"1"`, `"Z2"`, `"Z3"`, `"Z4"`, `"Z2 x Z2"`, `"S3"`, `"D4"`, `"A4"`, `"S4"`, etc.) and listing elements in disjoint cycle notation.
- `find_all_subgroups(q)` (and `q.subgroups`) enumerates all closed subgroups $H \subseteq \mathrm{Aut}(Q)$ in a `SubgroupList` sorted by subgroup order $|H|$.
- `SubgroupList` supports dictionary grouping via `.by_order` and `.by_name`, isomorphism class deduplication via `.representatives()`, and direct indexing by wreathing alias (`"Z2"`, `"S2"`, `"double_transposition"`, `"normal_klein"`, `"non_normal_klein"`, `"S3"`, `"D4"`, `"A4"`, `"S4"`, `"full"`).
- `generate_subgroup(generators, nodes=q)` computes the subgroup closure $\langle g_1, \dots, g_k \rangle \subseteq \mathrm{Aut}(Q)$ from explicit cycle tuples or permutation dictionaries.

![Automorphism Benchmarks](../assets/images/automorphism_benchmarks.png)

```python
import mqtools as mq

q_d4_aff = mq.affine_dynkin_quiver("D4")
sym = q_d4_aff.get_symmetries()
print("Full automorphism group:")
print(" ", sym)

subgroups = q_d4_aff.find_all_subgroups()
print("\nTotal closed subgroups:", len(subgroups))
print("Isomorphism class representatives:")
for rep_sg in subgroups.representatives():
    print(f"  {rep_sg.name:<8} (order {rep_sg.order:>2}): {rep_sg.cycle_strings()[:4]}")

# Select specific subgroups by wreathing alias or explicit cycle generator
klein_normal = subgroups["normal_klein"]
custom_z2 = mq.generate_subgroup([[(0, 1), (3, 4)]], nodes=q_d4_aff)
print("\nNormal Klein V_4:", klein_normal)
print("Generated Z_2:   ", custom_z2)
```

```text
Full automorphism group:
  SymmetryGroup(S4, order=24: [id, (0 1), (0 1 3), (0 1 3 4), (0 1 4), (0 1 4 3), (0 3), (0 3 1), (0 3 1 4), (0 3 4), (0 3 4 1), (0 4), (0 4 1), (0 4 1 3), (0 4 3), (0 4 3 1), (1 3), (1 3 4), (1 4), (1 4 3), (3 4), (0 1)(3 4), (0 3)(1 4), (0 4)(1 3)])

Total closed subgroups: 30
Isomorphism class representatives:
  1        (order  1): ['id']
  Z2       (order  2): ['id', '(0 1)']
  Z3       (order  3): ['id', '(0 1 3)', '(0 3 1)']
  Z4       (order  4): ['id', '(0 1 3 4)', '(0 4 3 1)', '(0 3)(1 4)']
  Z2 x Z2  (order  4): ['id', '(0 1)', '(3 4)', '(0 1)(3 4)']
  S3       (order  6): ['id', '(0 1)', '(0 1 3)', '(0 3)']
  D4       (order  8): ['id', '(0 1 3 4)', '(0 3)', '(0 4 3 1)']
  A4       (order 12): ['id', '(0 1 3)', '(0 1 4)', '(0 3 1)']
  S4       (order 24): ['id', '(0 1)', '(0 1 3)', '(0 1 3 4)']

Normal Klein V_4: SymmetryGroup(Z2 x Z2, order=4: [id, (0 1)(3 4), (0 3)(1 4), (0 4)(1 3)])
Generated Z_2:    SymmetryGroup(Z2, order=2: [id, (0 1)(3 4)])
```

Every `SymmetryGroup` returned by `get_symmetries`, `find_all_subgroups`, or `generate_subgroup` can be passed as the `group=` argument to `hilbert_series_coulomb_branch_wreathed`, `hilbert_series_higgs_branch_wreathed`, or `q.wreathed_hs(group=...)`.
