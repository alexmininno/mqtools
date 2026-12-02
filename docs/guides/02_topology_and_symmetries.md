# 2. Quiver Topology, Balance Diagnostics & Automorphisms

Before evaluating a Hilbert series or constructing a Hasse diagram, a magnetic [`Quiver`](../reference/quiver.md#mqtools.Quiver) $Q$ can be characterized by graph-theoretic and physical invariants: its per-node excess vector $\vec{e}$, its Gaiotto--Witten balance class (`'Good'`, `'Ugly'`, or `'Bad'`), its quaternionic Coulomb and Higgs branch dimensions $\dim_{\mathbb{H}}\mathcal{M}_C(Q)$ and $\dim_{\mathbb{H}}\mathcal{M}_H(Q)$, its star-leg partition structure, its Weisfeiler--Lehman isomorphism hash, and its discrete automorphism group $\mathrm{Aut}(Q)$.

---

## 1. Node Excess & Balance Across Gauge Algebras

For each gauge node $v \in V_{\text{gauge}}(Q)$, `compute_excess(q)` (accessible through the `q.excess` and `q.balances` properties) evaluates the excess number $e_v$ by summing the effective fundamental hypermultiplet index contributed by all incident bifundamental edges, self-loops `@`, and multi-node hyperedges according to

$$
e_v = \begin{cases}
N_{f,v}^{\text{eff}} - 2N_v & \text{if } \mathfrak{g}_v = \mathfrak{u}(N_v), \\
N_{f,v}^{\text{eff}} - 2N_v + 1 & \text{if } \mathfrak{g}_v = \mathfrak{su}(N_v), \\
N_{f,v}^{\text{eff}} - N_v + 1 & \text{if } \mathfrak{g}_v = \mathfrak{so}(N_v), \\
N_{f,v}^{\text{eff}} - 2r_v - 1 & \text{if } \mathfrak{g}_v = \mathfrak{usp}(2r_v), \\
N_{f,v}^{\text{eff}} - s(\mathfrak{g}_v) & \text{if } \mathfrak{g}_v \in \{\mathfrak{g}_2, \mathfrak{f}_4, \mathfrak{e}_6, \mathfrak{e}_7, \mathfrak{e}_8\} \, ,
\end{cases} \tag{1}
$$

where $s(\mathfrak{g}_2) = 4$, $s(\mathfrak{f}_4) = 3$, $s(\mathfrak{e}_6) = 4$, $s(\mathfrak{e}_7) = 3$, and $s(\mathfrak{e}_8) = 2$, and where $N_{f,v}^{\text{eff}} = \frac{1}{2}N_{\text{half},v}^{\text{eff}}$ for self-conjugate fundamentals ($\mathfrak{so}, \mathfrak{usp}, \mathfrak{g}_2, \mathfrak{f}_4, \mathfrak{e}_7, \mathfrak{e}_8$). Higher-rank self-loops on a unitary node $\mathfrak{u}(N)$ contribute $2N$ (adjoint), $N - 1$ (antisymmetric $\Lambda^2$), $N + 1$ (symmetric $\mathrm{Sym}^2$), or $1$ (determinant) to $N_{f,v}^{\text{eff}}$, except for a neutral adjoint self-loop on $\mathfrak{u}(1)$, which contributes $0$.

![Node Excess and Balance](../assets/images/node_excess_balance.png)

### 1.1 Unitary and Special Unitary Node Excess

On unitary and special unitary nodes, $e_v = 0$ marks a balanced node ($N_f = 2N$ for $\mathfrak{u}(N)$ and $N_f = 2N - 1$ for $\mathfrak{su}(N)$), whereas attaching an adjoint hypermultiplet to $\mathfrak{u}(2)$ with two fundamentals raises the excess to $e_0 = 2(2) + 2 - 4 = 2$.

```python
import mqtools as mq

for label, spec in [
    ("T[SU(4)]", "(1)-(2)-(3)-[4]"),
    ("SU(3) N_f=5", "(SU(3))-[5]"),
    ("U(2)@ - [2]", "(2)@-[2]"),
]:
    q = mq.Quiver(spec)
    print(f"{label:<12} -> excess = {q.excess}, status = {q.status!r}")
```

```text
T[SU(4)]     -> excess = {0: 0, 1: 0, 2: 0}, status = 'Good'
SU(3) N_f=5  -> excess = {0: 0}, status = 'Good'
U(2)@ - [2]  -> excess = {0: 2}, status = 'Good'
```

### 1.2 Orthosymplectic and Exceptional Node Excess

On orthosymplectic and exceptional nodes, bifundamental half-hypermultiplets contribute $\frac{1}{2}$ per flavor index: $\mathfrak{so}(4)$ coupled to $[\mathfrak{usp}(6)]$ has $e_0 = 3 - 4 + 1 = 0$, and $\mathfrak{g}_2$ coupled to $4$ full fundamentals has $e_0 = 4 - s(\mathfrak{g}_2) = 0$.

```python
import mqtools as mq

for label, spec in [
    ("SO(4)-USp(4)-[SO(6)]", "(SO(4))-(USp(4))-[SO(6)]"),
    ("SO(4)-[USp(6)]", "(SO(4))-[USp(6)]"),
    ("G2-[4]", "(G2)-[4]"),
]:
    q = mq.Quiver(spec)
    print(f"{label:<22} -> excess = {q.excess}, status = {q.status!r}")
```

```text
SO(4)-USp(4)-[SO(6)]   -> excess = {0: -1, 1: 0}, status = 'Bad'
SO(4)-[USp(6)]         -> excess = {0: 0}, status = 'Good'
G2-[4]                 -> excess = {0: 0}, status = 'Good'
```

---

## 2. Good, Ugly & Bad Classification (`classify_quiver`)

`classify_quiver(q)` (exposed on [`Quiver`](../reference/quiver.md#mqtools.Quiver) as `q.status`, `q.classification`, `q.is_good`, `q.is_ugly`, and `q.is_bad`) combines local node excess checks from `(1)` with collective unitary block-monopole and non-alternating orthosymplectic diagonal-monopole probes:

- **`'Good'`**: Every gauge node satisfies $e_v \ge 0$ (or $e_v \ge -1/2$ on $\mathrm{Spin}(2)$ and $\mathrm{Pin}^{\pm}(2)$), and no collective unitary block monopole or non-alternating orthosymplectic diagonal monopole has $2\Delta(\vec{m}) \le 1$.
- **`'Ugly'`**: No gauge node or diagonal monopole is bad, and either (i) at least one $\mathfrak{u}(N)$ node has $e_v = -1$ (or an $\mathfrak{su}(N)$, $\mathfrak{so}(N)$, or $\mathfrak{usp}(2r)$ node has $-1 < e_v < 0$, such as $e_v = -1/2$), or (ii) all local excesses satisfy $e_v \ge 0$ while a collective unitary block monopole or non-alternating orthosymplectic diagonal monopole sits at $2\Delta(\vec{m}) = 1$ ($\Delta = 1/2$).
- **`'Bad'`**: At least one $\mathfrak{u}(N)$ node has $e_v < -1$, at least one $\mathfrak{su}(N)$, $\mathfrak{so}(N)$, or $\mathfrak{usp}(2r)$ node has $e_v \le -1$, at least one exceptional node ($\mathfrak{g}_2, \mathfrak{f}_4, \mathfrak{e}_6, \mathfrak{e}_7, \mathfrak{e}_8$) has $e_v < 0$, a non-decoupled abelian gauge subgroup is uncharged, or a non-alternating orthosymplectic diagonal monopole has $2\Delta(\vec{m}) \le 0$.

![Good, Ugly, and Bad Transitions](../assets/images/good_ugly_bad_transition.png)

### 2.1 Local Node-Balance Transitions

Decreasing the flavor rank on $\mathrm{U}(2) - [N_f]$ from $N_f = 4$ through $N_f = 3$ to $N_f = 2$ steps $e_0$ through $0$, $-1$, and $-2$, transitioning the quiver from `'Good'` to `'Ugly'` (with decoupled free twisted hypermultiplets) and `'Bad'`.

```python
import mqtools as mq

for spec in ["(2)-[4]", "(2)-[3]", "(2)-[2]"]:
    q = mq.Quiver(spec)
    with mq.mute_warnings():
        print(
            f"{spec:<8} -> excess={q.excess}, status={q.status!r}, "
            f"(good, ugly, bad)={(q.is_good, q.is_ugly, q.is_bad)}"
        )
```

```text
(2)-[4]  -> excess={0: 0}, status='Good', (good, ugly, bad)=(True, False, False)
(2)-[3]  -> excess={0: -1}, status='Ugly', (good, ugly, bad)=(False, True, False)
(2)-[2]  -> excess={0: -2}, status='Bad', (good, ugly, bad)=(False, False, True)
```

### 2.2 Collective $\Delta = 1/2$ Block Monopoles on Instanton Quivers

On the unframed $k = 2$ $E_6$ ADHM instanton quiver, every individual gauge node has $e_v \ge 0$, yet the collective $2$-instanton center-of-mass monopole carries conformal dimension $\Delta = 1/2$ ($2\Delta = 1$), so `classify_quiver` identifies the theory as `'Ugly'`.

```python
import mqtools as mq

q_inst = mq.Quiver(
    [1, 2, 4, 6, 4, 2, 4, 2],
    [
        (0, 1, 1),
        (1, 2, 1),
        (2, 3, 1),
        (3, 4, 1),
        (4, 5, 1),
        (3, 6, 1),
        (6, 7, 1),
    ],
)
print("Local excesses:", q_inst.excess)
print(
    "Classification:",
    q_inst.status,
    "| dim_cb =",
    q_inst.coulomb_dim,
    "| dim_hb =",
    q_inst.higgs_dim,
)
```

```text
Local excesses: {0: 0, 1: 1, 2: 0, 3: 0, 4: 0, 5: 0, 6: 0, 7: 0}
Classification: Ugly | dim_cb = 24 | dim_hb = 2
```

### 2.3 Non-Alternating Orthosymplectic Diagonal Monopoles

When non-abelian $\mathrm{USp}(2r)$ or $\mathrm{SO}(N \ge 3)$ gauge nodes are adjacent without orthosymplectic alternation, $e_v \ge 0$ on individual vertices does not prevent unitarity-violating diagonal monopoles (`arXiv:0807.3720`, Section 5.2). On Gaiotto--Witten's balanced chain `[SO(2)]-(USp(2))=2=(USp(2))-[SO(2)]`, both $\mathrm{USp}(2)$ nodes have $e_v = 0$, yet the diagonal flux $\vec{m} = (1, 1)$ gives $\Delta(1, 1) = 0$ (`'Bad'`), whereas increasing the central multiplicity in `(SO(2))-(USp(2))=4=(USp(2))-(SO(2))` or taking abelian `(SO(2))-(SO(2))` keeps $\Delta(\vec{m}) > 1/2$ (`'Good'`).

```python
import mqtools as mq

for label, spec in [
    ("Balanced USp(2)=2=USp(2)", "[SO(2)]-(USp(2))=2=(USp(2))-[SO(2)]"),
    ("Overbalanced =4= chain", "(SO(2))-(USp(2))=4=(USp(2))-(SO(2))"),
    ("Abelian SO(2)-SO(2)", "(SO(2))-(SO(2))"),
]:
    q = mq.Quiver(spec)
    print(f"{label:<24} -> excess = {q.excess}, status = {q.status!r}")
```

```text
Balanced USp(2)=2=USp(2) -> excess = {1: 0, 2: 0}, status = 'Bad'
Overbalanced =4= chain   -> excess = {0: 0, 1: 2, 2: 2, 3: 0}, status = 'Good'
Abelian SO(2)-SO(2)      -> excess = {0: 0, 1: 0}, status = 'Good'
```

### 2.4 Enforcing Non-Negative Excess (`validate_excess` and `strict=True`)

Calling `mq.validate_excess(q, strict=True)` (or constructing the quiver with `Quiver(..., strict=True)`) enforces $e_v \ge 0$ on every gauge node and raises a `ValueError` if any underbalanced node is present.

```python
import mqtools as mq

q_good = mq.Quiver("(2)-[4]")
q_bad = mq.Quiver("(2)-[2]")
print("Balanced valid:", mq.validate_excess(q_good, strict=True))
try:
    mq.validate_excess(q_bad, strict=True)
except ValueError as err:
    print("Caught strict check:", type(err).__name__)
```

```text
Balanced valid: True
Caught strict check: ValueError
```

---

## 3. Quaternionic Moduli Space Dimensions (`dim_cb` and `dim_hb`)

### 3.1 Coulomb Branch Dimension and $\mathrm{U}(1)$ Decoupling (`dim_cb`)

`mq.dim_cb(q)` (and `q.coulomb_dim`) evaluates the quaternionic dimension of the Coulomb branch via

$$
\dim_{\mathbb{H}}\mathcal{M}_C(Q) = \sum_{v \in V_{\text{gauge}}} \mathrm{rk}(\mathfrak{g}_v) - n_{\text{decouple}} \, , \tag{2}
$$

where $n_{\text{decouple}}$ counts connected gauge components of $Q$ that are unframed, have unitary algebra $\mathfrak{u}(N_v)$ on every gauge node, and admit cycle-consistent gauge--gauge charge ratios $r_v / r_u = q_u / q_v$ with no charged self-loop, so that one $1\text{d}$ abelian subgroup $\mathrm{U}(1)_{\text{diag}}$ decouples per eligible component.

```python
import mqtools as mq

q_framed = mq.Quiver("(1)-(2)-[3]")
q_aff = mq.affine_dynkin_quiver("A2", k=2)
print("Framed T[SU(3)] dim_cb :", mq.dim_cb(q_framed))
print(
    "Unframed 2*A_2^(1)     : sum(ranks) =",
    sum(q_aff.ranks.values()),
    "-> dim_cb =",
    mq.dim_cb(q_aff),
)
```

```text
Framed T[SU(3)] dim_cb : 3
Unframed 2*A_2^(1)     : sum(ranks) = 6 -> dim_cb = 5
```

### 3.2 Higgs Branch Dimension and Incomplete-Higgsing Guards (`dim_hb`)

`mq.dim_hb(q, warn=True)` (and `q.higgs_dim`) evaluates the quaternionic dimension of the Higgs branch under complete Higgsing according to

$$
\dim_{\mathbb{H}}\mathcal{M}_H(Q) = \sum_{e \in E} n_{H}(e) + \sum_{h \in H} n_{H}(h) + \sum_{v \in V_{\text{gauge}}} \left(n_{H,\text{self}}(v) - \dim \mathfrak{g}_v\right) + n_{\text{decouple}} + h_{\text{free}} \, . \tag{3}
$$

If $Q$ contains a non-Lagrangian bond (attaching non-unit hypermultiplet charge $\lvert q \rvert \neq 1$ to a non-abelian node) or violates the full-Higgsing bound ($n_H - n_V + n_{\text{decouple}} < 0$), `dim_hb` emits an `MqtoolsWarning` (unless `warn=False` or `mute_warnings()` is active) and returns `None`.

```python
import mqtools as mq

q_tsu4 = mq.Quiver("(1)-(2)-(3)-[4]")
q_free = mq.Quiver("(1)-[2]", free_hypers=2)
q_unhiggsed = mq.Quiver("(3)-[2]")
print("T[SU(4)] dim_hb         :", mq.dim_hb(q_tsu4))
print("SQED(2) + 2 free hypers :", mq.dim_hb(q_free))
print("Incomplete Higgsing     :", mq.dim_hb(q_unhiggsed, warn=False))
```

```text
T[SU(4)] dim_hb         : 6
SQED(2) + 2 free hypers : 3
Incomplete Higgsing     : None
```

---

## 4. Star Topologies & Generating Partitions

Many 3d mirror duals of $4\text{d}\ \mathcal{N}=2$ Class $\mathcal{S}$ fixtures and $5\text{d}$ SCFTs are star-shaped quivers consisting of linear $T_\rho[G]$ tails glued at a central node $v_c$.

![Star and Cyclic Topologies](../assets/images/star_and_cyclic_topologies.png)

### 4.1 Star Detection, Hub Identification, and $E$-Series Leg Lengths

`is_star_shaped(q)` checks that $Q$ is a connected tree with at most one branching vertex of degree $\ge 3$, `find_center_node(q)` locates that hub vertex, `get_legs_lengths(q)` returns the sorted leg node counts, and `is_e_shaped(q, algebra)` tests against finite $E_6$ (`[1, 2, 2]`), $E_7$ (`[1, 2, 3]`), or $E_8$ (`[1, 2, 4]`) leg profiles.

```python
import mqtools as mq

q_e6_fin = mq.dynkin_quiver("E6")
q_e6_aff = mq.affine_dynkin_quiver("E6")
print(
    "Finite E_6 : star =",
    q_e6_fin.is_star_shaped(),
    "| legs =",
    q_e6_fin.get_legs_lengths(),
    "| E6 =",
    q_e6_fin.is_e_shaped("E6"),
)
print(
    "Affine E_6 : center =",
    q_e6_aff.find_center_node(),
    "| legs =",
    q_e6_aff.get_legs_lengths(),
)
```

```text
Finite E_6 : star = True | legs = [1, 2, 2] | E6 = True
Affine E_6 : center = 2 | legs = [2, 2, 2]
```

### 4.2 Recovering Generating Partitions and Scaled Affine Detection

`get_generating_partitions(q)` (and `q.generating_partitions`) inverts each leg outward from the central hub to recover the partitions $\rho^{(a)}$ of $T_{\rho^{(a)}}[G]$, while `is_scaled_affine(q)` detects $k$-fold rank-scaled affine Dynkin quivers $k \cdot \mathfrak{g}^{(1)}$ with $k = \gcd(N_v) > 1$.

```python
import mqtools as mq

q_e6_aff = mq.affine_dynkin_quiver("E6")
q_scaled = mq.affine_dynkin_quiver("E6", k=3)
print("Affine E_6^(1) partitions:", q_e6_aff.get_generating_partitions())
print("3 * E_6^(1) scaled affine:", q_scaled.is_scaled_affine())
```

```text
Affine E_6^(1) partitions: [[1, 1, 1], [1, 1, 1], [1, 1, 1]]
3 * E_6^(1) scaled affine: True
```

---

## 5. Isomorphism Testing & Weisfeiler--Lehman Hashing

Physical observables of a quiver $Q$ depend only on its unlabeled isomorphism class.

### 5.1 Vertex-Relabeling Invariance (`get_wl_hash` and `are_isomorphic`)

`get_wl_hash(q)` computes a hexadecimal Weisfeiler--Lehman graph hash encoding node algebras, global forms, dimensions $N_v$, ranks $r_v$, flavor flags, and directed edge charges, while `are_isomorphic(q1, q2)` (and `q1.is_isomorphic(q2)`) performs an exact VF2 graph isomorphism check.

```python
import mqtools as mq

q1 = mq.Quiver("(1)-(2)-(3)-[4]")
q2 = mq.Quiver(["[4]", 3, 2, 1], [(0, 1, 1), (1, 2, 1), (2, 3, 1)])
print("WL hash match :", mq.get_wl_hash(q1) == mq.get_wl_hash(q2))
print("VF2 isomorphic:", mq.are_isomorphic(q1, q2))
print("Exact equality:", q1.equals(q2, up_to_isomorphism=False))
```

```text
WL hash match : True
VF2 isomorphic: True
Exact equality: False
```

### 5.2 Database Identifiers Ignoring Rebalancing Flags (`get_quiver_id`)

During Fayet--Iliopoulos or Kraft--Procesi subtractions, newly inserted $\mathfrak{u}(m)$ nodes carry `is_rebalancing=True`. `get_wl_hash(q, include_rebalancing=True)` distinguishes rebalancing markers, whereas `get_quiver_id(q)` omits transient rebalancing flags by default to produce a canonical catalog key.

```python
import mqtools as mq

q_plain = mq.Quiver(
    [mq.QuiverNode(1, is_rebalancing=False), "[2]"], [(0, 1, 1)]
)
q_rebal = mq.Quiver([mq.QuiverNode(1, is_rebalancing=True), "[2]"], [(0, 1, 1)])
print(
    "WL hash (include_rebalancing=True):",
    mq.get_wl_hash(q_plain) == mq.get_wl_hash(q_rebal),
)
print(
    "Database ID (get_quiver_id)       :",
    mq.get_quiver_id(q_plain) == mq.get_quiver_id(q_rebal),
)
```

```text
WL hash (include_rebalancing=True): False
Database ID (get_quiver_id)       : True
```

---

## 6. Graph Automorphisms & Subgroup Lattices

The structural automorphism group $\mathrm{Aut}(Q)$ consists of all vertex permutations $\sigma$ of $V(Q)$ that preserve node types $(G_v, N_v, r_v, \text{is\_flavor})$ and edge weights $w_{uv}$. Every `SymmetryGroup` returned by `get_symmetries`, `find_all_subgroups`, or `generate_subgroup` can be passed as `group=` to `hilbert_series_coulomb_branch_wreathed`, `hilbert_series_higgs_branch_wreathed`, or `q.wreathed_hs(group=...)` (see [Guide 7](07_wreathing.md)).

![Automorphism Benchmarks](../assets/images/automorphism_benchmarks.png)

### 6.1 Full Structural Automorphism Group (`get_symmetries`)

`get_symmetries(q)` (and `q.symmetries`) computes the full automorphism group as a `SymmetryGroup`, identifying its finite group isomorphism class (`"1"`, `"Z2"`, `"Z3"`, `"Z4"`, `"Z2 x Z2"`, `"S3"`, `"D4"`, `"A4"`, `"S4"`, etc.), fixed vertices, and permuted leg orbits.

```python
import mqtools as mq

q_d4_aff = mq.affine_dynkin_quiver("D4")
sym = q_d4_aff.get_symmetries()
print("Group :", sym.name, "| order =", sym.order)
print("Fixed :", sym.fixed_nodes, "| permuted legs =", sym.legs)
```

```text
Group : S4 | order = 24
Fixed : [2] | permuted legs = [(0, 1, 3, 4)]
```

### 6.2 Enumerating Closed Subgroup Lattices (`find_all_subgroups` and `SubgroupList`)

`find_all_subgroups(q)` (and `q.subgroups`) enumerates all closed subgroups $H \subseteq \mathrm{Aut}(Q)$ inside a [`SubgroupList`](../reference/core.md#mqtools.SubgroupList) sorted by subgroup order $\lvert H \rvert$. A `SubgroupList` behaves as a standard Python `list` of [`SymmetryGroup`](../reference/core.md#mqtools.SymmetryGroup) objects while adding `.names` (ordered isomorphism labels), `.by_order` (`{order: [H, ...]}`), `.by_name` (`{label: [H, ...]}`), `.summary()`, and isomorphism-class deduplication via `.representatives()`.

```python
import mqtools as mq

q_d4_aff = mq.affine_dynkin_quiver("D4")
subgroups = q_d4_aff.find_all_subgroups()
print("Total closed subgroups:", len(subgroups))
for rep_sg in subgroups.representatives():
    print(
        f"  {rep_sg.name:<7} (order {rep_sg.order:>2}): {rep_sg.cycle_strings()[:3]}"
    )
```

```text
Total closed subgroups: 30
  1       (order  1): ['id']
  Z2      (order  2): ['id', '(0 1)']
  Z3      (order  3): ['id', '(0 1 3)', '(0 3 1)']
  Z4      (order  4): ['id', '(0 1 3 4)', '(0 4 3 1)']
  Z2 x Z2 (order  4): ['id', '(0 1)', '(3 4)']
  S3      (order  6): ['id', '(0 1)', '(0 1 3)']
  D4      (order  8): ['id', '(0 1 3 4)', '(0 3)']
  A4      (order 12): ['id', '(0 1 3)', '(0 1 4)']
  S4      (order 24): ['id', '(0 1)', '(0 1 3)']
```

### 6.3 Subgroup Normality (`is_normal_in`), Wreathing Aliases, and Generator Closure

`SubgroupList` supports string lookup by wreathing alias (`"Z2"`, `"S2"`, `"double_transposition"`, `"normal_klein"`, `"non_normal_klein"`, `"S3"`, `"D4"`, `"A4"`, `"S4"`, `"full"`), `SymmetryGroup.is_normal_in(ambient)` checks conjugation invariance $g H g^{-1} = H$ inside an ambient group (separating the unique normal Klein four-group $V_4 \trianglelefteq S_4$ of double transpositions on $D_4^{(1)}$ from the three non-normal $V_4$ subgroups generated by single leg swaps), and `generate_subgroup(generators, nodes=q)` closes an explicit list of disjoint cycle tuples into a `SymmetryGroup`.

```python
import mqtools as mq

q_d4_aff = mq.affine_dynkin_quiver("D4")
sym = q_d4_aff.symmetries
subs = q_d4_aff.subgroups
klein_normal = subs["normal_klein"]
klein_non_normal = subs["non_normal_klein"]
custom_z2 = mq.generate_subgroup([[(0, 1), (3, 4)]], nodes=q_d4_aff)
print(
    "Normal V_4   :",
    klein_normal,
    "| normal =",
    klein_normal.is_normal_in(sym),
)
print(
    "Non-normal V_4:",
    klein_non_normal.is_normal_in(sym),
    "| Generated Z_2:",
    custom_z2,
)
```

```text
Normal V_4   : SymmetryGroup(Z2 x Z2, order=4: [id, (0 1)(3 4), (0 3)(1 4), (0 4)(1 3)]) | normal = True
Non-normal V_4: False | Generated Z_2: SymmetryGroup(Z2, order=2: [id, (0 1)(3 4)])
```
