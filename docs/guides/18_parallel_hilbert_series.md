# 18. Parallel Hilbert Series Evaluation & Verification

This guide covers multi-threaded Coulomb-branch Hilbert series evaluation (`num_cpus > 1`) across Dynamic Programming (DP), Depth-First Search (DFS), cut-vertex branch factorization, topological refinement, and discrete wreathing in `mqtools`, corresponding to [`tutorials/18_parallel_hilbert_series_verification.py`](https://github.com/alexmininno/mqtools/blob/main/tutorials/18_parallel_hilbert_series_verification.py).

---

## 1. Multi-Threaded Monopole Evaluation Architecture (`num_cpus > 1`)

When `num_cpus > 1` is passed to [`hilbert_series`](../reference/hilbert_series.md#mqtools.hilbert_series), [`hilbert_series_coulomb_branch`](../reference/hilbert_series.md#mqtools.hilbert_series_coulomb_branch), [`hilbert_series_coulomb_branch_wreathed`](../reference/hilbert_series.md#mqtools.hilbert_series_coulomb_branch_wreathed), `Quiver.coulomb_hs`, `Quiver.wreathed_hs`, or `Quiver.hilbert_series`, `mqtools` configures the in-process Numba thread pool (`numba.set_num_threads(num_cpus)`) and parallelizes every stage of the $3\mathrm{d}\ \mathcal{N}=4$ Coulomb-branch monopole formula:

1. **Parallel Dynamic Programming (`_dp_core_engine_parallel_numba`)**:
   - **Phase 1 (Leaf-Peeling Transfer Matrices)**: For each degree-$1$ leaf node $u$ peeled into its parent $v$, the parent magnetic flux lattice $\Gamma_v$ is partitioned cyclically across `numba.prange` worker threads using thread-local accumulation buffers.
   - **Phase 2 (Active-Frontier State Elimination)**: For cyclic cores and multi-branch hubs, the state transition space $|\mathcal{S}_{i-1}| \times |\Gamma_i|$ is partitioned across worker threads, each accumulating into a thread-local contiguous flat slab before exact 1-limb or 4-limb base-$2^{26}$ carry-propagated reduction.
   - Applies to both **full-quiver DP** (`compute_dp_numba`) and **cut-vertex branch DP** (`compute_dp_numba_branch`).
2. **Parallel Depth-First Search (`compute_dfs_parallel_*`)**:
   - **3-Level Flux Task Decomposition**: When the top two nodes have fewer than $\max(16, 8 \times \text{num\_cpus})$ flux pairs (such as when node $0$ is gauge-fixed to a single zero-flux state $|\Gamma_0| = 1$), tasks decompose across three levels $(f_0, f_1, f_2)$ so all worker threads remain saturated.
   - **Worker-Bucketed Reduction**: Threads accumulate into $\min(N_{\text{tasks}}, 4 \times \text{num\_cpus})$ pre-allocated thread buckets with reusable per-worker `depth_series` buffers across `compute_dfs_parallel_numba`, `compute_dfs_parallel_numba_branch`, `compute_dfs_parallel_refined_numba`, and `compute_dfs_parallel_refined_numba_branch`.
3. **Global Root-Level $\mathfrak{u}(1)$ Decoupling Invariant**:
   - Cut-vertex branches (`is_branch_eval=True`) never decouple or shift topological fugacities on individual branches; intermediate branch dictionaries operate on integer $2\Delta$ degree keys, and the single global `decoupling_node` lacing-weight substitution $z_{\text{dec}} \mapsto \prod_{u \neq \text{dec}} z_u^{-r_u / r_{\text{dec}}}$ is applied once at the root level after all branches are recombined.

---

## 2. Parallel DP vs. Parallel DFS on Cut-Vertex & Star Quivers

On star-shaped and affine Dynkin quivers with cut vertices (such as $D_4^{(1)}$), `num_cpus > 1` accelerates both the default cut-vertex DP solver (`force_dfs=False`) and the cut-vertex DFS solver (`force_dfs=True`), yielding identical results for any choice of `decoupling_node`:

```python
import mqtools as mq

q_star_d4 = mq.Quiver(
    [2, 1, 1, 1, 1],
    [(0, 1, 1), (0, 2, 1), (0, 3, 1), (0, 4, 1)],
)

# 1. Unrefined parallel DP vs. parallel DFS
hs_dp_1 = q_star_d4.coulomb_hs(order=4, force_dfs=False, num_cpus=1)
hs_dp_4 = q_star_d4.coulomb_hs(order=4, force_dfs=False, num_cpus=4)
hs_dfs_4 = q_star_d4.coulomb_hs(order=4, force_dfs=True, num_cpus=4)

# 2. Refined parallel evaluation with hub (0) vs. leaf (1) decoupling
hs_ref_hub_1 = q_star_d4.coulomb_hs(order=2, refined=True, decoupling_node=0, num_cpus=1)
hs_ref_hub_4 = q_star_d4.coulomb_hs(order=2, refined=True, decoupling_node=0, num_cpus=4)
hs_ref_leaf_1 = q_star_d4.coulomb_hs(order=2, refined=True, decoupling_node=1, num_cpus=1)
hs_ref_leaf_4 = q_star_d4.coulomb_hs(order=2, refined=True, decoupling_node=1, num_cpus=4)

print("Unrefined D4^(1):", hs_dp_4)
print("DP == DFS (num_cpus=4):", hs_dp_1 == hs_dp_4 == hs_dfs_4)
print("Refined hub match:     ", hs_ref_hub_1 == hs_ref_hub_4)
print("Refined leaf match:    ", hs_ref_leaf_1 == hs_ref_leaf_4)
```

```text
Unrefined D4^(1): 1 + 28*t + 300*t**2 + 1925*t**3 + 8918*t**4
DP == DFS (num_cpus=4): True
Refined hub match:      True
Refined leaf match:     True
```

---

## 3. Parallel Wreathed & Exotic Quiver Evaluations

Parallel execution (`num_cpus > 1`) also applies to wreathed Coulomb-branch Hilbert series $\mathrm{HS}_{\mathcal{C}}(Q \rtimes \Gamma; t, \mathbf{z})$ and orthosymplectic/exceptional gauge groups, preserving exact representation characters across all automorphism subgroups $\Gamma \subseteq \mathrm{Aut}(Q)$:

```python
q_d4 = mq.affine_dynkin_quiver("D4")

for grp in ("1", "Z2", "S3", "S4"):
    hs_w1 = q_d4.wreathed_hs(grp, branch="coulomb", order=2, refined=True, num_cpus=1)
    hs_w4 = q_d4.wreathed_hs(grp, branch="coulomb", order=2, refined=True, num_cpus=4)
    print(f"D4^(1) wreathed by {grp:<2s}: unrefined={hs_w4.unrefine()} | match={hs_w1 == hs_w4}")
```

```text
D4^(1) wreathed by 1 : unrefined=1 + 28*t + 300*t**2 | match=True
D4^(1) wreathed by Z2: unrefined=1 + 21*t + 195*t**2 | match=True
D4^(1) wreathed by S3: unrefined=1 + 14*t + 104*t**2 | match=True
D4^(1) wreathed by S4: unrefined=1 + 8*t + 48*t**2 | match=True
```
