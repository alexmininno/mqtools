# 18. Parallel Hilbert Series Computation & Consistency Checks

In this guide, we show how [`hilbert_series`](../reference/hilbert_series.md#mqtools.hilbert_series) and the branch methods on [`Quiver`](../reference/quiver.md#mqtools.Quiver) parallelize Coulomb-branch [`SeriesResult`](../reference/series_result.md#mqtools.SeriesResult) computations over multiple CPU cores through an in-process Numba pool (see [Tutorial 18](https://github.com/alexmininno/mqtools/blob/main/tutorials/18_parallel_hilbert_series_verification.py)). We enable parallel execution by passing `num_cpus > 1`. The same pool accelerates Dynamic Programming (DP) and Depth-First Search (DFS) sums, including cut-vertex factorizations as well as refined or wreathed quivers.

---

## 1. Multi-Threaded Monopole Computation (`num_cpus > 1`)

Let us recall the refined monopole sum on the Coulomb branch first. For a $3\text{d}\ \mathcal{N}=4$ gauge theory associated with a [`Quiver`](../reference/quiver.md#mqtools.Quiver) $Q$, summing over dominant fluxes $\mathbf{m}$ in the Weyl chamber $\Gamma_{G^\vee} / \mathcal{W}_G$ gives the expansion

$$
\mathrm{HS}_{\mathcal{C}}(Q; t, \mathbf{z}) = \sum_{\mathbf{m} \in \Gamma_{G^\vee} / \mathcal{W}_G} t^{\Delta(\mathbf{m})}\, P_G(t; \mathbf{m})\, \mathbf{z}^{\mathbf{J}(\mathbf{m})} \, . \tag{1}
$$

Two distinct engines distribute `(1)` over multiple cores when `num_cpus > 1`. In DP mode, eliminating leaves of degree $1$ splits the flux lattice $\Gamma_v$ of each parent node over `numba.prange` loops, whereas frontier transitions $\lvert \mathcal{S}_{i-1} \rvert \times \lvert \Gamma_i \rvert$ accumulate in contiguous buffers on each core before carry summation in base $2^{26}$. Integer carry propagation in base $2^{26}$ then merges those partial tables. DFS instead splits the recursion tree by prefixes of the flux vector. Whenever the first two gauge nodes provide fewer than $\max(16, 8 N_{\text{cpu}})$ pairs (for instance, when node $0$ is gauge-fixed to $\lvert \Gamma_0 \rvert = 1$), the prefix expansion descends to three levels $(f_0, f_1, f_2)$. This distributes the tasks over up to $4 N_{\text{cpu}}$ buckets. We therefore obtain the same coefficients at every power of $t$, regardless of how many workers run concurrently. Let us also note how `mqtools` treats overall $\mathfrak{u}(1)$ decoupling.

On cut-vertex quivers, each biconnected block accumulates integer $2\Delta$ keys without shifting fugacities inside the branches and applies the lacing-weight substitution

$$
z_{\text{dec}} \longmapsto \prod_{u \neq \text{dec}} z_u^{-r_u / r_{\text{dec}}} \, , \tag{2}
$$

where $r_u = N_u \ell_u$ denotes the product of the unitary rank $N_u$ and the cleared-denominator integer lacing weight $\ell_u$, once at the root. This keeps fractional powers of fugacities out of integer tables on each worker.

### 1.1 Solver Selection & Thread Count (`estimate_hs_complexity` & `num_cpus`)

[`estimate_hs_complexity`](../reference/hilbert_series.md#mqtools.estimate_hs_complexity) selects DFS (`True`) whenever `force_dfs=True`, or when the quiver carries either topological fugacities for refinement or multi-gauge hyperedges that couple more than two gauge nodes at once. Otherwise, it measures the elimination width after leaf stripping. After [`decompose_branches`](../reference/hilbert_series.md#mqtools.decompose_branches) splits the gauge subgraph at articulation vertices, the estimator checks whether both the Weyl-chamber state count and its 62-bit keys fit within the cutwidth bound for DP. Memory bounds also control fallback from DP tables to DFS. Whereas a positive cap on memory raises an exception once the projected state table exceeds that threshold, a non-positive bound switches over to DFS above $3.5\ \text{GB}$ without interrupting execution. Molien--Weyl contour integration on the Higgs branch, however, runs on a single core even when a larger worker count is requested. Here, only monopole sums on the Coulomb branch use the Numba pool.

We check solver selection on a linear tail and a complete $K_4$ graph below. On $T[\mathrm{SU}(3)]$, setting `num_cpus=4` reproduces `num_cpus=1` at every degree.

```python
import mqtools as mq

q_tree = mq.t_su(3)
q_k4 = mq.Quiver(
    [2, 2, 2, 2],
    [(0, 1, 1), (1, 2, 1), (2, 3, 1), (3, 0, 1), (0, 2, 1), (1, 3, 1)],
)
print(
    "DFS preferred (tree vs K4):",
    mq.estimate_hs_complexity(q_tree),
    mq.estimate_hs_complexity(q_k4, dp_width_threshold=2),
)
hs_1 = mq.hilbert_series(q_tree, branch="coulomb", order=6, num_cpus=1)
hs_4 = mq.hilbert_series(q_tree, branch="coulomb", order=6, num_cpus=4)
print("T[SU(3)] CB (num_cpus=4):", hs_4, "| match:", hs_1 == hs_4)
```

```text
DFS preferred (tree vs K4): False True
T[SU(3)] CB (num_cpus=4): 1 + 8*t + 35*t**2 + 111*t**3 + 286*t**4 + 637*t**5 + 1274*t**6 | match: True
```

### 1.2 Root-Level $\mathfrak{u}(1)$ Decoupling Under Topological Refinement

Since the fugacity substitution `(2)` acts only at the root after multiplying all branch factors at cut vertices, refined multi-core runs agree with single-core runs for every choice of `decoupling_node`. Let us verify this on cyclic and star-shaped graphs. The snippet below checks all three nodes of $A_2^{(1)}$ and compares central $\mathrm{U}(2)$ hub decoupling (node $0$) against outer $\mathrm{U}(1)$ leaf decoupling on $D_4^{(1)}$.

```python
import mqtools as mq

q_a2 = mq.Quiver([1, 1, 1], [(0, 1, 1), (1, 2, 1), (2, 0, 1)])
q_d4 = mq.Quiver([2, 1, 1, 1, 1], [(0, 1, 1), (0, 2, 1), (0, 3, 1), (0, 4, 1)])
kw3 = {"order": 3, "refined": True}
kw2 = {"order": 2, "refined": True}
a2_ok = all(
    q_a2.coulomb_hs(**kw3, decoupling_node=d, num_cpus=1)
    == q_a2.coulomb_hs(**kw3, decoupling_node=d, num_cpus=4)
    for d in (0, 1, 2)
)
hub_ok = q_d4.coulomb_hs(
    **kw2, decoupling_node=0, num_cpus=1
) == q_d4.coulomb_hs(**kw2, decoupling_node=0, num_cpus=4)
leaf_ok = q_d4.coulomb_hs(
    **kw2, decoupling_node=1, num_cpus=1
) == q_d4.coulomb_hs(**kw2, decoupling_node=1, num_cpus=4)
print("A2^(1) all decoupling nodes match:", a2_ok)
print("D4^(1) hub & leaf decoupling match:", hub_ok, leaf_ok)
```

```text
A2^(1) all decoupling nodes match: True
D4^(1) hub & leaf decoupling match: True True
```

---

## 2. Parallel DP vs. Parallel DFS on Cut-Vertex & Non-Simply-Laced Quivers

Consider next a gauge subgraph containing an articulation vertex $v_0$, where fixing the cut-vertex flux $m_{v_0}$ factorizes the monopole sum into independent partition functions $\mathcal{Z}_b(t; m_{v_0})$ on the branches as

$$
\mathrm{HS}_{\mathcal{C}}(Q; t) = \sum_{m_{v_0} \in \Gamma_{v_0} / \mathcal{W}_{v_0}} t^{\Delta_{\text{loc}}(v_0; m_{v_0})}\, P_{G_{v_0}}(t; m_{v_0}) \prod_{b=1}^{B} \mathcal{Z}_b(t; m_{v_0}) \, , \tag{3}
$$

where $\Delta_{\text{loc}}(v_0; m_{v_0})$ collects the root contribution of the vector multiplet at $v_0$ together with any fundamental flavor or tensor self-loop matter attached to that node. Each branch factor $\mathcal{Z}_b(t; m_{v_0})$ can then be summed independently.

### 2.1 Cut-Vertex Agreement Between Parallel DP & Parallel DFS (`force_dfs`)

Let us compare both parallel engines on the star $D_4^{(1)}$ and on $D_6^{(1)}$ with two trivalent junctions. For `num_cpus=4`, branch DP at cut vertices (`force_dfs=False`) and prefix DFS (`force_dfs=True`) sum the dominant fluxes in `(3)` in different orders of traversal while returning the same integer coefficients. This gives an internal cross-check between the two algorithms.

```python
import mqtools as mq

q_d4 = mq.Quiver([2, 1, 1, 1, 1], [(0, 1, 1), (0, 2, 1), (0, 3, 1), (0, 4, 1)])
q_d6 = mq.affine_dynkin_quiver("D6")
hs_dp_1 = q_d4.coulomb_hs(order=4, force_dfs=False, num_cpus=1)
hs_dp_4 = q_d4.coulomb_hs(order=4, force_dfs=False, num_cpus=4)
hs_dfs_4 = q_d4.coulomb_hs(order=4, force_dfs=True, num_cpus=4)
d6_dp = q_d6.coulomb_hs(order=5, max_flux=5, force_dfs=False, num_cpus=4)
d6_dfs = q_d6.coulomb_hs(order=5, max_flux=5, force_dfs=True, num_cpus=4)
print("Unrefined D4^(1):", hs_dp_4)
print(
    "D4^(1) DP_1==DP_4==DFS_4:",
    hs_dp_1 == hs_dp_4 == hs_dfs_4,
    "| D6^(1):",
    d6_dp == d6_dfs,
)
```

```text
Unrefined D4^(1): 1 + 28*t + 300*t**2 + 1925*t**3 + 8918*t**4
D4^(1) DP_1==DP_4==DFS_4: True | D6^(1): True
```

### 2.2 Non-Simply-Laced Affine & Half-Integer Orthosymplectic Series

Ratios of root lengths in non-simply-laced algebras also remain intact under parallel summation. Parallel runs on $F_4^{(1)}$, in particular, preserve the lengths of short and long roots, while setting `half_integer=True` on the orthosymplectic quiver `SO(2) - [USp(4)]` with refinement sums both integer and half-integer sectors of spinor fluxes.

```python
import mqtools as mq

q_f4 = mq.affine_dynkin_quiver("F4")
q_os = mq.Quiver("SO(2) - [USp(4)]")
hs_f4_1, hs_f4_4 = (
    q_f4.coulomb_hs(2, num_cpus=1),
    q_f4.coulomb_hs(2, num_cpus=4),
)
os_1 = q_os.coulomb_hs(3, half_integer=True, refined=True, num_cpus=1)
os_4 = q_os.coulomb_hs(3, half_integer=True, refined=True, num_cpus=4)
print("F4^(1) parallel match:", hs_f4_1 == hs_f4_4, "| HS =", hs_f4_4)
print(
    "SO(2)-[USp(4)] spinor match:",
    os_1 == os_4,
    "| unrefined =",
    os_4.unrefine(),
)
```

```text
F4^(1) parallel match: True | HS = 1 + 52*t + 1053*t**2
SO(2)-[USp(4)] spinor match: True | unrefined = 1 + 3*t + 5*t**2 + 7*t**3
```

---

## 3. Parallel Wreathed & Exotic Quiver Computations

Given a finite subgroup $\Gamma \subseteq \mathrm{Aut}(Q)$ of diagram automorphisms, [`hilbert_series_coulomb_branch_wreathed`](../reference/hilbert_series.md#mqtools.hilbert_series_coulomb_branch_wreathed) and [`Quiver.wreathed_hs`](../reference/quiver.md#mqtools.Quiver.wreathed_hs) parallelize each $\gamma$-fixed monopole sector in an orbit average of the following form:

$$
\mathrm{HS}_{\mathcal{C}}(Q \rtimes \Gamma; t, \mathbf{z}) = \frac{1}{\lvert \Gamma \rvert} \sum_{\gamma \in \Gamma} \mathrm{HS}_{\mathcal{C}}^{(\gamma)}(Q; t, \mathbf{z}) \, . \tag{4}
$$

Here, $\mathrm{HS}_{\mathcal{C}}^{(\gamma)}(Q; t, \mathbf{z})$ denotes the monopole sum restricted to magnetic fluxes left invariant by $\gamma \in \Gamma$. All fluxes outside the fixed locus drop out of that sector.

### 3.1 Parallel Wreathing Over Automorphism Subgroups ($\Gamma \subseteq \mathrm{Aut}(Q)$)

Computing `(4)` on $D_4^{(1)}$ for $\Gamma \in \{1, \mathbb{Z}_2, S_3, S_4\}$ on four cores reproduces the single-core series at every order. Folding the four outer $\mathrm{U}(1)$ legs, in particular, preserves the adjoint characters of $\mathfrak{so}(8)$ and its folded subalgebras $\mathfrak{so}(7)$ and $\mathfrak{g}_2$, together with all higher-order Casimir invariants. We print the unrefined reductions for each subgroup below.

```python
import mqtools as mq

q_d4 = mq.affine_dynkin_quiver("D4")
for grp in ("1", "Z2", "S3", "S4"):
    hs_w1 = q_d4.wreathed_hs(
        grp, branch="coulomb", order=2, refined=True, num_cpus=1
    )
    hs_w4 = q_d4.wreathed_hs(
        grp, branch="coulomb", order=2, refined=True, num_cpus=4
    )
    print(
        f"D4^(1) wreathed by {grp:<2s}: unrefined={hs_w4.unrefine()} | match={hs_w1 == hs_w4}"
    )
```

```text
D4^(1) wreathed by 1 : unrefined=1 + 28*t + 300*t**2 | match=True
D4^(1) wreathed by Z2: unrefined=1 + 21*t + 195*t**2 | match=True
D4^(1) wreathed by S3: unrefined=1 + 14*t + 104*t**2 | match=True
D4^(1) wreathed by S4: unrefined=1 + 8*t + 48*t**2 | match=True
```

### 3.2 Exceptional, Spin & Discretely Gauged Quivers in Parallel

The same pool of workers handles simply connected `Spin(N)` gauge groups and exceptional gauge algebras from $G_2$ to $E_8$, as well as Coulomb-branch `discrete_gauging` projections, matching `num_cpus=1` in every sector. All three families are checked against single-core runs below.

```python
import mqtools as mq

cases = [
    ("Spin(3)-[USp(6)]", mq.Quiver("Spin(3)-[USp(6)]"), {"order": 6}),
    ("E6-[U(4)]", mq.Quiver("E6-[U(4)]"), {"order": 4}),
    (
        "SO(2)-USp(2)-SO(2) dg",
        mq.Quiver("(SO(2))-(USp(2))([SO(2)])-(SO(2))"),
        {"order": 3, "discrete_gauging": [0, 2], "warn": False},
    ),
]
for label, q, kw in cases:
    s1, s4 = q.coulomb_hs(**kw, num_cpus=1), q.coulomb_hs(**kw, num_cpus=4)
    print(f"{label:<22}: {s4} | match={s1 == s4}")
```

```text
Spin(3)-[USp(6)]      : 1 + t**2 + 2*t**4 + t**5 + 2*t**6 | match=True
E6-[U(4)]             : 1 + 2*t**2 + t**3 + 4*t**4 | match=True
SO(2)-USp(2)-SO(2) dg : 1 + 7*t + 44*t**2 + 148*t**3 | match=True
```
