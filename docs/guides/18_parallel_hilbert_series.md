# 18. Parallel Hilbert Series Computation & Consistency Checks

In this guide, we show how passing `num_cpus > 1` to [`hilbert_series`](../reference/hilbert_series.md#mqtools.hilbert_series), [`Quiver.coulomb_hs`](../reference/quiver.md#mqtools.Quiver.coulomb_hs), or [`Quiver.wreathed_hs`](../reference/quiver.md#mqtools.Quiver.wreathed_hs) parallelizes Coulomb-branch [`SeriesResult`](../reference/series_result.md#mqtools.SeriesResult) computations over an in-process Numba thread pool (see [`tutorials/18_parallel_hilbert_series_verification.py`](https://github.com/alexmininno/mqtools/blob/main/tutorials/18_parallel_hilbert_series_verification.py)). Multi-threaded execution covers Dynamic Programming (DP), Depth-First Search (DFS), cut-vertex branch factorization, topological refinement, and discrete wreathing.

---

## 1. Multi-Threaded Monopole Computation (`num_cpus > 1`)

For a $3\text{d}\ \mathcal{N}=4$ gauge theory associated with a [`Quiver`](../reference/quiver.md#mqtools.Quiver) $Q$, the refined Coulomb-branch monopole formula sums over dominant magnetic fluxes $\mathbf{m}$ in the Weyl chamber $\Gamma_{G^\vee} / \mathcal{W}_G$ and is given by

$$
\mathrm{HS}_{\mathcal{C}}(Q; t, \mathbf{z}) = \sum_{\mathbf{m} \in \Gamma_{G^\vee} / \mathcal{W}_G} t^{\Delta(\mathbf{m})}\, P_G(t; \mathbf{m})\, \mathbf{z}^{\mathbf{J}(\mathbf{m})} \, . \tag{1}
$$

When `num_cpus > 1`, `mqtools` parallelizes `(1)` while preserving three algebraic invariants:

- **Parallel Dynamic Programming**: First, each parent flux lattice $\Gamma_v$ is partitioned over `numba.prange` threads when eliminating degree-$1$ leaves. Next, active-frontier transitions $\lvert \mathcal{S}_{i-1} \rvert \times \lvert \Gamma_i \rvert$ are split into thread-local contiguous arrays and combined by base-$2^{26}$ integer carry propagation.
- **Parallel Depth-First Search**: Whenever the first two gauge nodes provide fewer than $\max(16, 8 \times \texttt{num\_cpus})$ flux pairs, the search tree expands to three flux levels $(f_0, f_1, f_2)$. This occurs, for instance, when node $0$ is gauge-fixed to $\lvert \Gamma_0 \rvert = 1$, and distributes the tasks over $\min(N_{\text{tasks}}, 4 \times \texttt{num\_cpus})$ worker buckets.
- **Root-Level $\mathfrak{u}(1)$ Decoupling**: Cut-vertex subtrees accumulate integer $2\Delta$ degree keys without local fugacity shifts and apply the global lacing-weight substitution

$$
z_{\text{dec}} \longmapsto \prod_{u \neq \text{dec}} z_u^{-r_u / r_{\text{dec}}} \, , \tag{2}
$$

once at the root after all branches recombine, where $r_u = N_u \ell_u$ is the product of the unitary rank $N_u$ and the cleared-denominator integer lacing weight $\ell_u$.

### 1.1 Solver Selection & Thread Count (`estimate_hs_complexity` & `num_cpus`)

[`estimate_hs_complexity`](../reference/hilbert_series.md#mqtools.estimate_hs_complexity) selects DFS (`True`) whenever `force_dfs=True`, topological refinement is enabled, or multi-gauge hyperedges are present. Otherwise, it checks the elimination cutwidth, Weyl-chamber state count, and 62-bit packed key width after stripping degree-$1$ leaves, while `coulomb_hs` first splits cut-vertex quivers into biconnected components using [`decompose_branches`](../reference/hilbert_series.md#mqtools.decompose_branches).

Setting `max_mem_gb > 0` imposes a strict `MemoryError` bound, whereas the default `max_mem_gb <= 0` switches from DP tables to DFS above `3.5 GB` without raising an exception. Note that `num_cpus > 1` accelerates Coulomb-branch monopole sums (while Higgs-branch Molien--Weyl contour integration runs on a single thread) and reproduces the `num_cpus=1` series term by term.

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

Since the fugacity substitution `(2)` is applied only at the root after recombining all cut-vertex branches, multi-threaded refined computations match `num_cpus=1` for every choice of `decoupling_node`. We can verify this agreement both on cyclic quivers such as $A_2^{(1)}$ and on star quivers such as $D_4^{(1)}$ when decoupling either the central $\mathrm{U}(2)$ hub or an outer $\mathrm{U}(1)$ leaf.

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

Let us consider a gauge subgraph containing an articulation vertex $v_0$. At fixed cut-vertex flux $m_{v_0}$, `mqtools` decomposes the monopole sum into independent branch partition functions $\mathcal{Z}_b(t; m_{v_0})$ according to

$$
\mathrm{HS}_{\mathcal{C}}(Q; t) = \sum_{m_{v_0} \in \Gamma_{v_0} / \mathcal{W}_{v_0}} t^{\Delta_{\text{loc}}(v_0; m_{v_0})}\, P_{G_{v_0}}(t; m_{v_0}) \prod_{b=1}^{B} \mathcal{Z}_b(t; m_{v_0}) \, , \tag{3}
$$

where $\Delta_{\text{loc}}(v_0; m_{v_0})$ collects the vector-multiplet root contribution together with any fundamental flavor or tensor self-loop matter localized at $v_0$.

### 2.1 Cut-Vertex Agreement Between Parallel DP & Parallel DFS (`force_dfs`)

Let us compare the two parallel solvers on the star-shaped quiver $D_4^{(1)}$ and the two-junction quiver $D_6^{(1)}$. With `num_cpus > 1`, cut-vertex branch DP (`force_dfs=False`) and three-level branch DFS (`force_dfs=True`) both run in parallel and return identical Hilbert series coefficients.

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

Multi-threaded execution preserves non-simply-laced root-length ratios on affine quivers such as $F_4^{(1)}$ and $G_2^{(1)}$. On refined orthosymplectic quivers such as `SO(2) - [USp(4)]`, it also includes both integer and half-integer (`half_integer=True`) spinor flux sectors.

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

Given a finite diagram automorphism subgroup $\Gamma \subseteq \mathrm{Aut}(Q)$, [`hilbert_series_coulomb_branch_wreathed`](../reference/hilbert_series.md#mqtools.hilbert_series_coulomb_branch_wreathed) and `Quiver.wreathed_hs` parallelize each $\gamma$-fixed monopole sector in an orbit average of the following form:

$$
\mathrm{HS}_{\mathcal{C}}(Q \rtimes \Gamma; t, \mathbf{z}) = \frac{1}{\lvert \Gamma \rvert} \sum_{\gamma \in \Gamma} \mathrm{HS}_{\mathcal{C}}^{(\gamma)}(Q; t, \mathbf{z}) \, . \tag{4}
$$

### 3.1 Parallel Wreathing Over Automorphism Subgroups ($\Gamma \subseteq \mathrm{Aut}(Q)$)

Computing `(4)` on $D_4^{(1)}$ with `num_cpus=4` for $\Gamma \in \{1, \mathbb{Z}_2, S_3, S_4\}$ reproduces the single-threaded series at each order. In particular, it preserves the folded representation characters of $\mathfrak{so}(8)$, $\mathfrak{so}(7)$, and $\mathfrak{g}_2$ together with their higher-order Casimir invariants.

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

The same `num_cpus` thread pool applies to simply connected `Spin(N)` gauge groups, exceptional gauge algebras ($G_2$ through $E_8$), and Coulomb-branch `discrete_gauging` projections, matching `num_cpus=1` in every sector.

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
