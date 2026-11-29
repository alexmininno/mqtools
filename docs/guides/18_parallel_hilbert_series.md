# 18. Parallel Hilbert Series Evaluation & Verification

Passing `num_cpus > 1` to [`hilbert_series`](../reference/hilbert_series.md#mqtools.hilbert_series), [`hilbert_series_coulomb_branch`](../reference/hilbert_series.md#mqtools.hilbert_series_coulomb_branch), [`hilbert_series_coulomb_branch_wreathed`](../reference/hilbert_series.md#mqtools.hilbert_series_coulomb_branch_wreathed), or the [`Quiver`](../reference/quiver.md#mqtools.Quiver) methods `coulomb_hs`, `wreathed_hs`, and `hilbert_series` configures the in-process Numba thread pool (`numba.set_num_threads(num_cpus)`) and parallelizes Coulomb-branch [`SeriesResult`](../reference/series_result.md#mqtools.SeriesResult) evaluation across Dynamic Programming (DP), Depth-First Search (DFS), cut-vertex branch factorization, topological refinement, and discrete wreathing (see [`tutorials/18_parallel_hilbert_series_verification.py`](https://github.com/alexmininno/mqtools/blob/main/tutorials/18_parallel_hilbert_series_verification.py)).

---

## 1. Multi-Threaded Monopole Evaluation Architecture (`num_cpus > 1`)

For a $3\text{d}\ \mathcal{N}=4$ gauge theory on [`Quiver`](../reference/quiver.md#mqtools.Quiver) $Q$, the refined Coulomb-branch monopole formula sums over dominant magnetic fluxes $\mathbf{m}$ in the Weyl chamber $\Gamma_{G^\vee} / \mathcal{W}_G$:

$$
\mathrm{HS}_{\mathcal{C}}(Q; t, \mathbf{z}) = \sum_{\mathbf{m} \in \Gamma_{G^\vee} / \mathcal{W}_G} t^{\Delta(\mathbf{m})}\, P_G(t; \mathbf{m})\, \mathbf{z}^{\mathbf{J}(\mathbf{m})} \, . \tag{1}
$$

When `num_cpus > 1`, `mqtools` parallelizes `(1)` through three coordinated invariants:

- **Parallel Dynamic Programming (`_dp_core_engine_parallel_numba`)**: Phase 1 partitions each parent flux lattice $\Gamma_v$ over `numba.prange` threads during degree-$1$ leaf peeling, while Phase 2 partitions active-frontier transitions $\lvert \mathcal{S}_{i-1} \rvert \times \lvert \Gamma_i \rvert$ into thread-local contiguous flat slabs reduced via exact $1$-limb or $4$-limb base-$2^{26}$ carry propagation.
- **Parallel Depth-First Search (`compute_dfs_parallel_*`)**: When the top two gauge nodes provide fewer than $\max(16, 8 \times \texttt{num\_cpus})$ flux pairs (such as when node $0$ is gauge-fixed to $\lvert \Gamma_0 \rvert = 1$), tasks decompose over three flux levels $(f_0, f_1, f_2)$ into $\min(N_{\text{tasks}}, 4 \times \texttt{num\_cpus})$ pre-allocated worker buckets.
- **Root-Level $\mathfrak{u}(1)$ Decoupling Invariant**: Cut-vertex subtrees (`is_branch_eval=True`) accumulate integer $2\Delta$ degree keys without local fugacity shifts, applying the global lacing-weight substitution

$$
z_{\text{dec}} \longmapsto \prod_{u \neq \text{dec}} z_u^{-r_u / r_{\text{dec}}} \, , \tag{2}
$$

once at the root after all branches recombine, where $r_u = N_u \ell_u$ is the product of the unitary rank $N_u$ and the cleared-denominator integer lacing weight $\ell_u$.

### 1.1 Solver Routing & Thread-Pool Dispatch (`estimate_hs_complexity` & `num_cpus`)

[`estimate_hs_complexity`](../reference/hilbert_series.md#mqtools.estimate_hs_complexity) returns `True` (DFS) when `force_dfs=True`, when topological refinement is active (`refined=True` or a node subset), or when multi-gauge hyperedges are present, and otherwise inspects elimination cutwidth (`dp_width_threshold`), Weyl-box state cardinality (`dp_state_threshold`), and 62-bit packed key width on the leaf-peeled core (whereas `coulomb_hs` first decomposes cut-vertex quivers via [`decompose_branches`](../reference/hilbert_series.md#mqtools.decompose_branches) before routing each biconnected branch). Passing `max_mem_gb > 0` enforces a hard `MemoryError` ceiling, while default `max_mem_gb <= 0` disables hard memory exceptions and retains an internal `3.5 GB` soft DP-to-DFS fallback ceiling on flat-slab DP tables; `num_cpus > 1` applies only to Coulomb-branch evaluations (Higgs-branch Molien--Weyl residue elimination runs single-threaded) and reproduces `num_cpus=1` term for term.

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

### 1.2 Root-Level $\mathfrak{u}(1)$ Decoupling Invariant Across Topological Refinements

Because `(2)` is deferred to the root level after branch recombination, multi-threaded refined evaluations agree with `num_cpus=1` for every choice of `decoupling_node` on cyclic quivers ($A_2^{(1)}$) and star quivers ($D_4^{(1)}$ hub node `0` vs. leaf node `1`).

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

When a gauge graph contains an articulation vertex $v_0$, `mqtools` decomposes the monopole sum over the cut-vertex flux $m_{v_0}$ into independent branch partition functions $\mathcal{Z}_b(t; m_{v_0})$ according to

$$
\mathrm{HS}_{\mathcal{C}}(Q; t) = \sum_{m_{v_0} \in \Gamma_{v_0} / \mathcal{W}_{v_0}} t^{\Delta_{\text{loc}}(v_0; m_{v_0})}\, P_{G_{v_0}}(t; m_{v_0}) \prod_{b=1}^{B} \mathcal{Z}_b(t; m_{v_0}) \, , \tag{3}
$$

where $\Delta_{\text{loc}}(v_0; m_{v_0})$ collects the vector-multiplet root contribution together with any fundamental flavor or tensor self-loop matter localized at $v_0$.

### 2.1 Cut-Vertex Parity Between Parallel DP & Parallel DFS (`force_dfs`)

On star-shaped and multi-junction affine Dynkin quivers ($D_4^{(1)}$ and $D_6^{(1)}$), `num_cpus > 1` accelerates both cut-vertex branch DP (`force_dfs=False`) and $3$-level task-decomposed branch DFS (`force_dfs=True`), producing identical series coefficients.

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

Parallel execution also preserves non-simply-laced root-length ratios on $F_4^{(1)}$ and $G_2^{(1)}$ as well as integer plus half-integer (`half_integer=True`) spinor flux sectors on refined orthosymplectic quivers.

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

## 3. Parallel Wreathed & Exotic Quiver Evaluations

For a finite automorphism subgroup $\Gamma \subseteq \mathrm{Aut}(Q)$, [`hilbert_series_coulomb_branch_wreathed`](../reference/hilbert_series.md#mqtools.hilbert_series_coulomb_branch_wreathed) and `Quiver.wreathed_hs` parallelize each $\gamma$-fixed monopole sector in the Burnside--Pólya average

$$
\mathrm{HS}_{\mathcal{C}}(Q \rtimes \Gamma; t, \mathbf{z}) = \frac{1}{\lvert \Gamma \rvert} \sum_{\gamma \in \Gamma} \mathrm{HS}_{\mathcal{C}}^{(\gamma)}(Q; t, \mathbf{z}) \, . \tag{4}
$$

### 3.1 Parallel Wreathing Across Automorphism Subgroups ($\Gamma \subseteq \mathrm{Aut}(Q)$)

Evaluating `(4)` on $D_4^{(1)}$ with `num_cpus=4` over $\Gamma \in \{1, \mathbb{Z}_2, S_3, S_4\}$ preserves the folded representation characters of $\mathfrak{so}(8)$, $\mathfrak{so}(7)$, $\mathfrak{g}_2$, and their higher-order Casimir invariants.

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

### 3.2 Parallel Evaluation on Exceptional, Spin & Discretely Gauged Quivers

Multi-threaded execution applies without modification to simply connected `Spin(N)` global forms, exceptional gauge groups ($G_2 \dots E_8$), and Coulomb-branch `discrete_gauging` projections.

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
