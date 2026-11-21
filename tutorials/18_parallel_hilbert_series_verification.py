"""Tutorial 18: Multi-Core Parallel Hilbert Series Verification."""

# %% [markdown]
# # Tutorial 18: Multi-Core Parallel Hilbert Series Verification
#
# > **Execution Setup (`uv` Virtual Environment)**: To run this notebook in
# > JupyterLab, classic Jupyter Notebook, or an IDE (VS Code, Cursor,
# > Antigravity, PyCharm), select the **"Python 3 (mqtools)"** kernel or point
# > the notebook interpreter to `./.venv/bin/python` (register the kernel once
# > via `uv run python -m ipykernel install --user --name mqtools`, or launch
# > `uv run --with jupyterlab jupyter lab`; see `00_configure_mqtools.ipynb`).
# > To execute the companion script from the terminal, run:
# > ```bash
# > uv run python \
# >   tutorials/18_parallel_hilbert_series_verification.py
# > ```
#
# ## 1. Multi-Threaded Monopole Evaluation Architecture (`num_cpus > 1`)
#
# When `num_cpus > 1` is passed to `mqtools.hilbert_series`,
# `mqtools.hilbert_series_coulomb_branch`,
# `mqtools.hilbert_series_coulomb_branch_wreathed`, `Quiver.coulomb_hs`,
# `Quiver.wreathed_hs`, or `Quiver.hilbert_series`, `mqtools` configures the
# in-process Numba thread pool (`numba.set_num_threads(num_cpus)`) and
# parallelizes every stage of the $3\text{d}\ \mathcal{N}=4$ Coulomb-branch
# monopole evaluation across `num_cpus` worker threads:
#
# 1. **Parallel Dynamic Programming (`_dp_core_engine_parallel_numba`)**:
#    - **Phase 1 (Leaf-Peeling Transfer Matrices)**: For each peeled degree-$1$
#      leaf node $u$ attached to parent $v$, the parent magnetic flux lattice
#      $\Gamma_v$ is partitioned across `prange` worker threads with
#      thread-local accumulation buffers `m_buf_2d` and `new_su_2d`.
#    - **Phase 2 (Active-Frontier State Elimination)**: For cyclic cores and
#      multi-branch hubs, the transition space
#      $|\mathcal{S}_{i-1}| \times |\Gamma_i|$ is partitioned across worker
#      threads, each accumulating into a thread-local contiguous flat slab
#      before deterministic 1-limb or 4-limb base-$2^{26}$ carry-propagated
#      reduction.
#    - Applies both to **full-quiver DP** (`compute_dp_numba`) and **cut-vertex
#      branch DP** (`compute_dp_numba_branch`).
# 2. **Parallel Depth-First Search (`compute_dfs_parallel_*`)**:
#    - **3-Level Flux Task Decomposition**: When the top two nodes have fewer
#      than $\max(16, 8 \times \text{num\_cpus})$ flux pairs (common when node
#      $0$ is gauge-fixed to a single zero-flux state $|\Gamma_0| = 1$), tasks
#      decompose across three levels $(f_0, f_1, f_2)$ so all worker threads
#      remain saturated.
#    - **Worker-Bucketed Reduction**: Threads accumulate into at most
#      $\min(N_{\text{tasks}}, 4 \times \text{num\_cpus})$ pre-allocated thread
#      buckets with reusable per-worker `depth_series` buffers, covering
#      unrefined and refined evaluations on both full quivers and cut-vertex
#      branches (`compute_dfs_parallel_numba`,
#      `compute_dfs_parallel_numba_branch`,
#      `compute_dfs_parallel_refined_numba`, and
#      `compute_dfs_parallel_refined_numba_branch`).
# 3. **Global Root-Level $\mathrm{U}(1)$ Decoupling Invariant**:
#    - Cut-vertex branches (`is_branch_eval=True`) never decouple or shift
#      topological fugacities on individual subtrees; intermediate branch
#      dictionaries operate on integer $2\Delta$ degree keys, and the single
#      global `decoupling_node` lacing-weight substitution
#      $z_{\text{dec}} \mapsto \prod_{u \neq \text{dec}}
#      z_u^{-r_u / r_{\text{dec}}}$
#      is applied once at the root level after all branches are recombined.
#
# In this tutorial, we re-evaluate **every** Hilbert series from Tutorials `00`
# through `17` with `num_cpus=1` and `num_cpus=4` (including both DP and
# `force_dfs=True` routing) and verify that all evaluations coincide.

# %%
import matplotlib.pyplot as plt
import sympy as sp

import mqtools as mq


NUM_CPUS = 4
section_counts: dict[str, int] = {}


def verify_hs_pair(
    label: str,
    hs_seq,
    hs_par,
    *,
    section: str,
) -> None:
    """Assert exact equality between single-CPU and multi-CPU Hilbert series."""
    if isinstance(hs_seq, tuple) and isinstance(hs_par, tuple):
        assert len(hs_seq) == len(hs_par)
        for s1, s2 in zip(hs_seq, hs_par, strict=True):
            verify_hs_pair(label, s1, s2, section=section)
        return
    if isinstance(hs_seq, list) and isinstance(hs_par, list):
        assert hs_seq == hs_par, f"Mismatch in {label}: {hs_seq} != {hs_par}"
    elif hasattr(hs_seq, "expr") and hasattr(hs_par, "expr"):
        diff = sp.expand(hs_seq.expr - hs_par.expr)
        assert diff == 0, f"Mismatch in {label}: diff={diff}"
        assert hs_seq.order == hs_par.order
        assert hs_seq.double_charge == hs_par.double_charge
    else:
        assert hs_seq == hs_par, f"Mismatch in {label}: {hs_seq} != {hs_par}"
    section_counts[section] = section_counts.get(section, 0) + 1


# %% [markdown]
# ---
# ## 2. Tutorials 00 & 03: Core Coulomb/Higgs Dispatchers, Refinement & Grading
#
# We first verify all Hilbert series evaluations from
# `00_configure_mqtools.py` and
# `03_hilbert_series_and_series_result_workflows.py`:
# - Unified dispatchers (`hilbert_series`, `hilbert_series_coulomb_branch`,
#   `q.coulomb_hs`, `q.hilbert_series`) across `branch="coulomb"`, `"cb"`,
#   `"higgs"`, `"hb"`, `"both"`, and `"all"`.
# - Dense coefficient lists (`as_list=True`), full/partial topological
#   refinement (`refined=True`, `refined=[0]`, `unrefine_nodes=[1]`, custom
#   `fugacities`), and `decoupling_node` choices on $A_2^{(1)}$ and $C_2^{(1)}$.
# - Half-integer monopole sectors (`double_charge`, `half_integer`),
#   orthosymplectic $\mathrm{SO}/\mathrm{USp}$ quivers, non-simply-laced
#   $G_2^{(1)}$ and $F_4^{(1)}$ quivers, per-node `max_flux`, and disjoint
#   quivers.

# %%
sec_00_03 = "Tutorials 00 & 03"

# --- Tutorial 00 ---
q_tsu3 = mq.Quiver("1 - 2 - [3]")
q_bad_os = mq.Quiver("SO(4) - USp(2) - [SO(2)]")
q_f4_aff = mq.affine_dynkin_quiver("F4")

for lbl, kwargs in [
    ("T(SU(3)) order=1 refined", {"order": 1, "refined": True}),
    ("T(SU(3)) order=3 unrefined", {"order": 3, "refined": False}),
]:
    verify_hs_pair(
        lbl,
        q_tsu3.coulomb_hs(**kwargs, num_cpus=1),
        q_tsu3.coulomb_hs(**kwargs, num_cpus=NUM_CPUS),
        section=sec_00_03,
    )

verify_hs_pair(
    "Bad OS quiver order=2",
    q_bad_os.coulomb_hs(order=2, warn=False, num_cpus=1),
    q_bad_os.coulomb_hs(order=2, warn=False, num_cpus=NUM_CPUS),
    section=sec_00_03,
)
verify_hs_pair(
    "F4^(1) order=2",
    q_f4_aff.coulomb_hs(order=2, num_cpus=1),
    q_f4_aff.coulomb_hs(order=2, num_cpus=NUM_CPUS),
    section=sec_00_03,
)

# --- Tutorial 03: Dispatchers & as_list ---
for br in ("coulomb", "cb", "higgs", "hb", "both", "all"):
    verify_hs_pair(
        f"hilbert_series(T(SU(3)), branch={br})",
        mq.hilbert_series(q_tsu3, branch=br, order=6, num_cpus=1),
        mq.hilbert_series(q_tsu3, branch=br, order=6, num_cpus=NUM_CPUS),
        section=sec_00_03,
    )

verify_hs_pair(
    "hilbert_series_coulomb_branch(T(SU(3)), order=6)",
    mq.hilbert_series_coulomb_branch(q_tsu3, order=6, num_cpus=1),
    mq.hilbert_series_coulomb_branch(q_tsu3, order=6, num_cpus=NUM_CPUS),
    section=sec_00_03,
)
verify_hs_pair(
    "q_tsu3.coulomb_hs(order=6)",
    q_tsu3.coulomb_hs(order=6, num_cpus=1),
    q_tsu3.coulomb_hs(order=6, num_cpus=NUM_CPUS),
    section=sec_00_03,
)
verify_hs_pair(
    "q_tsu3.hilbert_series(branch='both', order=6)",
    q_tsu3.hilbert_series(branch="both", order=6, num_cpus=1),
    q_tsu3.hilbert_series(branch="both", order=6, num_cpus=NUM_CPUS),
    section=sec_00_03,
)
verify_hs_pair(
    "q_tsu3.coulomb_hs(order=6, as_list=True)",
    q_tsu3.coulomb_hs(order=6, as_list=True, num_cpus=1),
    q_tsu3.coulomb_hs(order=6, as_list=True, num_cpus=NUM_CPUS),
    section=sec_00_03,
)

# --- Tutorial 03: Ugly quiver, non-simply-laced F4, and refinement variants ---
q_ugly_inst = mq.Quiver("[1] - (2)@")
q_f4_nsl = mq.affine_dynkin_quiver("F4")
verify_hs_pair(
    "q_ugly_inst order=2",
    q_ugly_inst.coulomb_hs(order=2, warn=False, num_cpus=1),
    q_ugly_inst.coulomb_hs(order=2, warn=False, num_cpus=NUM_CPUS),
    section=sec_00_03,
)
with mq.mute_warnings():
    verify_hs_pair(
        "q_f4_nsl branch='both' order=1",
        mq.hilbert_series(q_f4_nsl, branch="both", order=1, num_cpus=1),
        mq.hilbert_series(q_f4_nsl, branch="both", order=1, num_cpus=NUM_CPUS),
        section=sec_00_03,
    )

u1, u2 = mq.symbols("u1 u2")
for ref_lbl, ref_kw in [
    ("refined=False", {"order": 2, "refined": False}),
    ("refined=True", {"order": 2, "refined": True}),
    ("refined=[0]", {"order": 2, "refined": [0]}),
    (
        "unrefine_nodes=[1]",
        {"order": 2, "refined": True, "unrefine_nodes": [1]},
    ),
    (
        "fugacities=[u1, u2]",
        {"order": 2, "refined": True, "fugacities": [u1, u2]},
    ),
    (
        "fugacities='u1, u2'",
        {"order": 2, "refined": True, "fugacities": "u1, u2"},
    ),
    (
        "fugacities={0:'q1',1:'q2'}",
        {"order": 2, "fugacities": {0: "q1", 1: "q2"}},
    ),
    ("fugacities={0:u1,1:1}", {"order": 2, "fugacities": {0: u1, 1: 1}}),
    ("order=3 refined=True", {"order": 3, "refined": True}),
]:
    verify_hs_pair(
        f"T(SU(3)) {ref_lbl}",
        q_tsu3.coulomb_hs(**ref_kw, num_cpus=1),
        q_tsu3.coulomb_hs(**ref_kw, num_cpus=NUM_CPUS),
        section=sec_00_03,
    )

# --- Tutorial 03: Decoupling node choices on A2^(1) and C2^(1) ---
q_a2_aff = mq.Quiver([1, 1, 1], [(0, 1, 1), (1, 2, 1), (2, 0, 1)])
for dec in (None, 0, 1, 2):
    verify_hs_pair(
        f"A2^(1) refined decoupling_node={dec}",
        q_a2_aff.coulomb_hs(
            order=3, refined=True, decoupling_node=dec, num_cpus=1
        ),
        q_a2_aff.coulomb_hs(
            order=3, refined=True, decoupling_node=dec, num_cpus=NUM_CPUS
        ),
        section=sec_00_03,
    )

q_c2_aff = mq.Quiver([1, 2, 1], [(0, 1, (1, 2, 1)), (1, 2, (1, 1, 2))])
for dec in (True, 2, 1):
    verify_hs_pair(
        f"C2^(1) decoupling_node={dec}",
        q_c2_aff.coulomb_hs(order=3, decoupling_node=dec, num_cpus=1),
        q_c2_aff.coulomb_hs(order=3, decoupling_node=dec, num_cpus=NUM_CPUS),
        section=sec_00_03,
    )

# --- Tutorial 03: Half-integer charges, OS, G2^(1), star, disjoint ---
q_u1_nf3 = mq.Quiver("1 - [3]")
for dbl in (False, True):
    verify_hs_pair(
        f"SQED(3) double_charge={dbl}",
        q_u1_nf3.coulomb_hs(order=3, double_charge=dbl, num_cpus=1),
        q_u1_nf3.coulomb_hs(order=3, double_charge=dbl, num_cpus=NUM_CPUS),
        section=sec_00_03,
    )

q_os = mq.Quiver("SO(2) - [USp(4)]")
for hi_kw in [
    {"half_integer": False},
    {"half_integer": True, "refined": False},
    {"half_integer": True, "refined": True},
]:
    verify_hs_pair(
        f"SO(2)-[USp(4)] {hi_kw}",
        q_os.coulomb_hs(order=3, **hi_kw, num_cpus=1),
        q_os.coulomb_hs(order=3, **hi_kw, num_cpus=NUM_CPUS),
        section=sec_00_03,
    )

q_osp_nsl4 = mq.Quiver(["USp(2)", "SO(2)"], [(0, 1, (1, 4, 1))])
verify_hs_pair(
    "USp(2)==4==>SO(2) order=4",
    q_osp_nsl4.coulomb_hs(order=4, num_cpus=1),
    q_osp_nsl4.coulomb_hs(order=4, num_cpus=NUM_CPUS),
    section=sec_00_03,
)

q_g2_aff = mq.affine_dynkin_quiver("G2")
for mf in (None, {2: 6}):
    verify_hs_pair(
        f"G2^(1) max_flux={mf}",
        q_g2_aff.coulomb_hs(order=2, max_flux=mf, num_cpus=1),
        q_g2_aff.coulomb_hs(order=2, max_flux=mf, num_cpus=NUM_CPUS),
        section=sec_00_03,
    )

q_su3_star = mq.Quiver(
    ["SU(3)", "U(1)", "U(1)", "U(1)"],
    [(0, 1, 1), (0, 2, 1), (0, 3, 1)],
)
for mf in (None, 5):
    verify_hs_pair(
        f"SU(3) star max_flux={mf}",
        q_su3_star.coulomb_hs(order=3, max_flux=mf, warn=False, num_cpus=1),
        q_su3_star.coulomb_hs(
            order=3, max_flux=mf, warn=False, num_cpus=NUM_CPUS
        ),
        section=sec_00_03,
    )

q_a1 = mq.Quiver("1 - [2]")
q_disj = mq.Quiver([1, "[2]", 1, "[2]"], [(0, 1, 1), (2, 3, 1)])
verify_hs_pair(
    "SQED(2) order=4",
    q_a1.coulomb_hs(order=4, num_cpus=1),
    q_a1.coulomb_hs(order=4, num_cpus=NUM_CPUS),
    section=sec_00_03,
)
verify_hs_pair(
    "Disjoint SQED(2)xSQED(2) order=4",
    q_disj.coulomb_hs(order=4, num_cpus=1),
    q_disj.coulomb_hs(order=4, num_cpus=NUM_CPUS),
    section=sec_00_03,
)

print(
    f"[{sec_00_03}] Verified {section_counts[sec_00_03]} parallel evaluations "
    f"(num_cpus=1 == num_cpus={NUM_CPUS})."
)

# %% [markdown]
# ---
# ## 3. Tutorials 04, 05 & 06: Plethystics, Cut-Vertex (DP & DFS) & Gauging
#
# Next we verify all Hilbert series evaluations from:
# - `04_plethystic_calculus_and_rational_resummation.py` (including the rational
#   resummation benchmark family $\mathrm{SQED}(2)$, $\mathrm{SQED}(3)$,
#   $A_2^{(1)}$, $T(\mathrm{SU}(3))$, and $D_4^{(1)}$).
# - `05_monopole_building_blocks_and_cut_vertex_decomposition.py`,
#   testing both **parallel DP** (`force_dfs=False`) and **parallel DFS**
#   (`force_dfs=True`) on the $D_4^{(1)}$ star quiver (both unrefined and
#   refined across different `decoupling_node` positions) and $D_6^{(1)}$.
# - `06_gauging_haar_measures_and_weyl_integration.py` via the unified
#   dispatcher `mq.hilbert_series(..., branch="higgs", num_cpus=4)`.

# %%
sec_04_06 = "Tutorials 04, 05 & 06"

# --- Tutorial 04 ---
q_d4_aff = mq.affine_dynkin_quiver("D4")
for lbl, q_b, ord_k, dbl, ref in [
    ("T(SU(3)) order=2 refined", q_tsu3, 2, False, True),
    ("SQED(3) order=4 double_charge", q_u1_nf3, 4, True, False),
    ("T(SU(3)) order=6", q_tsu3, 6, False, False),
    ("A2^(1) order=6", q_a2_aff, 6, False, False),
    ("T(SU(3)) order=8", q_tsu3, 8, False, False),
    ("SQED(2) order=8", q_a1, 8, False, False),
    ("SQED(3) order=6 double_charge", q_u1_nf3, 6, True, False),
    ("D4^(1) order=6", q_d4_aff, 6, False, False),
]:
    verify_hs_pair(
        lbl,
        q_b.coulomb_hs(order=ord_k, double_charge=dbl, refined=ref, num_cpus=1),
        q_b.coulomb_hs(
            order=ord_k, double_charge=dbl, refined=ref, num_cpus=NUM_CPUS
        ),
        section=sec_04_06,
    )

# --- Tutorial 05: Cut-Vertex Decomposition under both DP and DFS ---
q_star_d4 = mq.Quiver(
    [2, 1, 1, 1, 1],
    [(0, 1, 1), (0, 2, 1), (0, 3, 1), (0, 4, 1)],
)
q_d6_aff = mq.affine_dynkin_quiver("D6")

for f_dfs in (False, True):
    for dec_node in (0, 1):
        verify_hs_pair(
            f"D4^(1) star refined (dec={dec_node}, force_dfs={f_dfs})",
            q_star_d4.coulomb_hs(
                order=2,
                refined=True,
                decoupling_node=dec_node,
                force_dfs=f_dfs,
                num_cpus=1,
            ),
            q_star_d4.coulomb_hs(
                order=2,
                refined=True,
                decoupling_node=dec_node,
                force_dfs=f_dfs,
                num_cpus=NUM_CPUS,
            ),
            section=sec_04_06,
        )
        verify_hs_pair(
            f"D4^(1) star unrefined (dec={dec_node}, force_dfs={f_dfs})",
            q_star_d4.coulomb_hs(
                order=4,
                refined=False,
                decoupling_node=dec_node,
                force_dfs=f_dfs,
                num_cpus=1,
            ),
            q_star_d4.coulomb_hs(
                order=4,
                refined=False,
                decoupling_node=dec_node,
                force_dfs=f_dfs,
                num_cpus=NUM_CPUS,
            ),
            section=sec_04_06,
        )

    verify_hs_pair(
        f"D6^(1) order=5 max_flux=5 (force_dfs={f_dfs})",
        q_d6_aff.coulomb_hs(order=5, max_flux=5, force_dfs=f_dfs, num_cpus=1),
        q_d6_aff.coulomb_hs(
            order=5, max_flux=5, force_dfs=f_dfs, num_cpus=NUM_CPUS
        ),
        section=sec_04_06,
    )

# --- Tutorial 06: Higgs branch evaluations via unified hilbert_series ---
for q_hb in (
    mq.Quiver("1 - [3]"),
    mq.Quiver("[2] - 1 - [2]"),
    mq.Quiver("2 - [4]"),
):
    verify_hs_pair(
        f"Higgs {q_hb} refined",
        mq.hilbert_series(
            q_hb, branch="higgs", order=3, refined=True, num_cpus=1
        ),
        mq.hilbert_series(
            q_hb, branch="higgs", order=3, refined=True, num_cpus=NUM_CPUS
        ),
        section=sec_04_06,
    )

print(
    f"[{sec_04_06}] Verified {section_counts[sec_04_06]} parallel evaluations "
    f"(num_cpus=1 == num_cpus={NUM_CPUS})."
)

# %% [markdown]
# ---
# ## 4. Tutorials 07 & 14: Discrete Wreathing & Kac Twisted Affine Folding
#
# Next we verify all wreathed Coulomb and Higgs branch evaluations from
# `07_wreathing_and_discrete_quotients.py` and
# `14_twisted_affine_algebras_kac_automorphisms_and_chevalley_lifts.py`,
# confirming that `num_cpus > 1` preserves the exact global $\mathrm{U}(1)$
# decoupling convention and representation characters across all wreathing
# subgroups $\Gamma \subseteq \mathrm{Aut}(Q)$.

# %%
sec_07_14 = "Tutorials 07 & 14"

# --- Tutorial 07: A3, framed A3, E6^(1), D4^(1), and orthosymplectic E6 ---
q_a3 = mq.Quiver("1 - 2([2]) - 1")
sg_z2 = q_a3.get_subgroups()["Z2"]

for lbl, fn_call_1, fn_call_p in [
    (
        "A3 wreathed_hs(sg_z2)",
        q_a3.wreathed_hs(sg_z2, branch="coulomb", order=4, num_cpus=1),
        q_a3.wreathed_hs(sg_z2, branch="coulomb", order=4, num_cpus=NUM_CPUS),
    ),
    (
        "A3 wreathed_hs(subgroup='Z2')",
        q_a3.wreathed_hs(order=4, subgroup="Z2", branch="coulomb", num_cpus=1),
        q_a3.wreathed_hs(
            order=4, subgroup="Z2", branch="coulomb", num_cpus=NUM_CPUS
        ),
    ),
    (
        "A3 coulomb_hs(wreathed=True, [[(0,2)]])",
        q_a3.coulomb_hs(
            order=4, wreathed=True, subgroup=[[(0, 2)]], num_cpus=1
        ),
        q_a3.coulomb_hs(
            order=4, wreathed=True, subgroup=[[(0, 2)]], num_cpus=NUM_CPUS
        ),
    ),
    (
        "A3 coulomb_hs(dict subgroup)",
        q_a3.coulomb_hs(order=4, subgroup={0: 2, 2: 0, 1: 1, 3: 3}, num_cpus=1),
        q_a3.coulomb_hs(
            order=4, subgroup={0: 2, 2: 0, 1: 1, 3: 3}, num_cpus=NUM_CPUS
        ),
    ),
    (
        "hilbert_series(A3, wreathed_coulomb)",
        mq.hilbert_series(
            q_a3, branch="wreathed_coulomb", subgroup="Z2", order=4, num_cpus=1
        ),
        mq.hilbert_series(
            q_a3,
            branch="wreathed_coulomb",
            subgroup="Z2",
            order=4,
            num_cpus=NUM_CPUS,
        ),
    ),
    (
        "hilbert_series_coulomb_branch_wreathed(A3, Z2)",
        mq.hilbert_series_coulomb_branch_wreathed(
            q_a3, subgroup="Z2", order=4, num_cpus=1
        ),
        mq.hilbert_series_coulomb_branch_wreathed(
            q_a3, subgroup="Z2", order=4, num_cpus=NUM_CPUS
        ),
    ),
    (
        "A3 wreathed_hs(branch='both')",
        q_a3.wreathed_hs(sg_z2, branch="both", order=4, num_cpus=1),
        q_a3.wreathed_hs(sg_z2, branch="both", order=4, num_cpus=NUM_CPUS),
    ),
]:
    verify_hs_pair(lbl, fn_call_1, fn_call_p, section=sec_07_14)

q_framed_a3 = mq.Quiver("1 - 2([2]) - 1")
for grp_name in ("1", "Z2"):
    verify_hs_pair(
        f"Framed A3 wreathed {grp_name} refined",
        q_framed_a3.wreathed_hs(
            grp_name, branch="coulomb", order=3, refined=True, num_cpus=1
        ),
        q_framed_a3.wreathed_hs(
            grp_name,
            branch="coulomb",
            order=3,
            refined=True,
            num_cpus=NUM_CPUS,
        ),
        section=sec_07_14,
    )

q_e6 = mq.affine_dynkin_quiver("E6")
for grp_name in ("1", "Z2", "S3"):
    verify_hs_pair(
        f"E6^(1) wreathed {grp_name} order=3",
        q_e6.wreathed_hs(grp_name, branch="coulomb", order=3, num_cpus=1),
        q_e6.wreathed_hs(
            grp_name, branch="coulomb", order=3, num_cpus=NUM_CPUS
        ),
        section=sec_07_14,
    )

for grp_name in ("1", "Z2", "S3", "S4"):
    verify_hs_pair(
        f"D4^(1) wreathed {grp_name} unrefined",
        q_d4_aff.wreathed_hs(grp_name, branch="coulomb", order=3, num_cpus=1),
        q_d4_aff.wreathed_hs(
            grp_name, branch="coulomb", order=3, num_cpus=NUM_CPUS
        ),
        section=sec_07_14,
    )
    verify_hs_pair(
        f"D4^(1) wreathed {grp_name} refined",
        q_d4_aff.wreathed_hs(
            grp_name, branch="coulomb", order=2, refined=True, num_cpus=1
        ),
        q_d4_aff.wreathed_hs(
            grp_name,
            branch="coulomb",
            order=2,
            refined=True,
            num_cpus=NUM_CPUS,
        ),
        section=sec_07_14,
    )

q_e6_os = mq.Quiver.star(
    center="USp(4)",
    legs=[
        ["SO(4)", "USp(2)", "SO(2)"],
        ["SO(4)", "USp(2)", "SO(2)"],
        ["SO(2)"],
    ],
)
for grp_name in ("1", "Z2"):
    verify_hs_pair(
        f"Orthosymplectic E6 wreathed {grp_name}",
        q_e6_os.wreathed_hs(grp_name, branch="coulomb", order=2, num_cpus=1),
        q_e6_os.wreathed_hs(
            grp_name, branch="coulomb", order=2, num_cpus=NUM_CPUS
        ),
        section=sec_07_14,
    )

# --- Tutorial 14: Kac diagram automorphisms & wreathed affine quivers ---
for alg_name in ("A3", "D4", "E6"):
    q_aff = mq.affine_dynkin_quiver(alg_name)
    for sg_quiv in q_aff.get_subgroups():
        if len(sg_quiv) in (1, 2, 3):
            verify_hs_pair(
                f"Twisted {alg_name}^(1) subgroup {sg_quiv.name} refined",
                q_aff.wreathed_hs(
                    sg_quiv, order=1, refined=True, warn=False, num_cpus=1
                ),
                q_aff.wreathed_hs(
                    sg_quiv,
                    order=1,
                    refined=True,
                    warn=False,
                    num_cpus=NUM_CPUS,
                ),
                section=sec_07_14,
            )

print(
    f"[{sec_07_14}] Verified {section_counts[sec_07_14]} parallel evaluations "
    f"(num_cpus=1 == num_cpus={NUM_CPUS})."
)

# %% [markdown]
# ---
# ## 5. Tutorials 10 & 11: Global Symmetries, HWGs & $T_\rho^\sigma[G]$ Orbits
#
# Next we verify all refined and unrefined Hilbert series from:
# - `10_global_symmetry_identification_and_characters.py`: $D_4^{(1)}$,
#   composite/`"Ugly"` quivers, multi-$\mathfrak{u}(1)$ flavor quivers,
#   wreathed $E_6^{(1)}$, $D_5^{(1)}$, and orthosymplectic $E_7$ star quivers.
# - `11_nilpotent_orbits_and_t_rho_sigma_theories.py`: $T_\rho^\sigma[G]$
#   linear quivers across $\mathrm{SU}(N)$, $\mathrm{SO}(6)$, $\mathrm{SO}(5)$,
#   and $\mathrm{USp}(4)$ nilpotent orbits and Slodowy slices.

# %%
sec_10_11 = "Tutorials 10 & 11"

# --- Tutorial 10 ---
q_comp = mq.Quiver("1 - 2 - 3([6])")
q_ugly = mq.Quiver("1 - 1 - 2([4])")
q_multi_u1 = mq.Quiver("[1] - 1 - 2 - [3]")
q_star_ugly = mq.star_quiver(
    [[1, 1, 1], [2, 1], [2, 1], [2, 1]], central_node_type="U"
)
q_d5 = mq.affine_dynkin_quiver("D5")
q_e7_os = mq.Quiver.star(
    "SO(6)",
    [
        ["USp(4)", "SO(4)", "USp(2)", "SO(2)"],
        ["USp(4)", "SO(4)", "USp(2)", "SO(2)"],
        ["USp(2)", "SO(2)"],
    ],
)

for lbl, q_obj, kw in [
    ("D4^(1) refined order=2", q_d4_aff, {"order": 2, "refined": True}),
    ("1-2-3([6]) refined order=2", q_comp, {"order": 2, "refined": True}),
    (
        "Ugly 1-1-2([4]) refined order=2",
        q_ugly,
        {"order": 2, "refined": True, "double_charge": False, "warn": False},
    ),
    ("[1]-1-2-[3] refined order=2", q_multi_u1, {"order": 2, "refined": True}),
]:
    verify_hs_pair(
        lbl,
        q_obj.coulomb_hs(**kw, num_cpus=1),
        q_obj.coulomb_hs(**kw, num_cpus=NUM_CPUS),
        section=sec_10_11,
    )

verify_hs_pair(
    "Ugly star wreathed refined double_charge",
    q_star_ugly.wreathed_hs(
        order=2,
        group=[[()]],
        refined=True,
        double_charge=True,
        warn=False,
        num_cpus=1,
    ),
    q_star_ugly.wreathed_hs(
        order=2,
        group=[[()]],
        refined=True,
        double_charge=True,
        warn=False,
        num_cpus=NUM_CPUS,
    ),
    section=sec_10_11,
)

for grp_name in ("1", "Z2", "Z3", "S3"):
    verify_hs_pair(
        f"E6^(1) wreathed {grp_name} refined order=1",
        q_e6.wreathed_hs(
            grp_name, branch="coulomb", order=1, refined=True, num_cpus=1
        ),
        q_e6.wreathed_hs(
            grp_name,
            branch="coulomb",
            order=1,
            refined=True,
            num_cpus=NUM_CPUS,
        ),
        section=sec_10_11,
    )

d5_subgroups = q_d5.get_subgroups()
for sg_idx in (0, 1, 2, 3, 6, 7, 8, 9):
    sg_d5 = d5_subgroups[sg_idx]
    verify_hs_pair(
        f"D5^(1) wreathed {sg_d5.name} refined order=1",
        q_d5.wreathed_hs(
            sg_d5, branch="coulomb", order=1, refined=True, num_cpus=1
        ),
        q_d5.wreathed_hs(
            sg_d5,
            branch="coulomb",
            order=1,
            refined=True,
            num_cpus=NUM_CPUS,
        ),
        section=sec_10_11,
    )

for grp_name in ("1", "Z2"):
    verify_hs_pair(
        f"OS E7 wreathed {grp_name} refined order=2",
        q_e7_os.wreathed_hs(
            grp_name,
            branch="coulomb",
            order=2,
            refined=True,
            double_charge=True,
            num_cpus=1,
        ),
        q_e7_os.wreathed_hs(
            grp_name,
            branch="coulomb",
            order=2,
            refined=True,
            double_charge=True,
            num_cpus=NUM_CPUS,
        ),
        section=sec_10_11,
    )

# --- Tutorial 11: T_rho^sigma[G] theories ---
q_sqed_a = mq.t_su([2, 1, 1], [2, 2])
q_su_e = mq.t_su([2, 1, 1], [1, 1, 1, 1])
q_su_m = mq.Quiver.t_rho_sigma([1, 1, 1, 1], [2, 1, 1], algebra="SU(4)")
q_so6_e = mq.t_so_even([1, 1, 1, 1, 1, 1], [3, 1, 1, 1])
q_so5_slice = mq.t_so_odd([2, 2], [1, 1, 1, 1, 1])
q_usp4_slice = mq.t_usp([1, 1, 1, 1, 1], [2, 2])
q_t_usp4 = mq.t_usp(4)

for lbl, q_t, kw in [
    ("T_[1,1]^[2](SU(2)) order=6", q_sqed_a, {"order": 6}),
    (
        "T_rho^sigma(SU(4)) electric refined",
        q_su_e,
        {"order": 4, "refined": True},
    ),
    ("T_rho^sigma(SU(4)) magnetic", q_su_m, {"order": 4}),
    (
        "T_rho^sigma(SO(6)) half_integer=False",
        q_so6_e,
        {"order": 4, "half_integer": False},
    ),
    (
        "T_rho^sigma(SO(6)) half_integer=True",
        q_so6_e,
        {"order": 4, "half_integer": True},
    ),
    (
        "T_rho^sigma(SO(5)) slice",
        q_so5_slice,
        {"order": 4, "half_integer": False},
    ),
    (
        "T_rho^sigma(USp(4)) slice",
        q_usp4_slice,
        {"order": 4, "half_integer": False},
    ),
    ("T[USp(4)]", q_t_usp4, {"order": 4, "half_integer": False}),
]:
    verify_hs_pair(
        lbl,
        q_t.coulomb_hs(**kw, num_cpus=1),
        q_t.coulomb_hs(**kw, num_cpus=NUM_CPUS),
        section=sec_10_11,
    )

print(
    f"[{sec_10_11}] Verified {section_counts[sec_10_11]} parallel evaluations "
    f"(num_cpus=1 == num_cpus={NUM_CPUS})."
)

# %% [markdown]
# ---
# ## 6. Tutorials 15, 16 & 17: Global Forms, Exotic Matter & Star Mergers
#
# We conclude by verifying all Hilbert series evaluations from:
# - `15_global_lie_groups_centers_and_discrete_anomalies.py`: $C_4$ Coulomb
#   quivers with integer vs. per-node half-integer magnetic coset shifts.
# - `16_exotic_gauge_groups_global_forms_and_generalized_matter.py`:
#   $\mathrm{Spin}(3)$, $\mathrm{SO}(N)$, $\mathrm{O}^\pm(N)$,
#   $\mathrm{Pin}^\pm(N)$, exceptional $G_2 / F_4$, `@adj/@asym/@sym/@det`
#   hypermultiplets, parallel signed edges, `ungauge_mode="fixed-charge"`,
#   `lattice_constraints`, `discrete_gauging`, and wreathed hyperedges.
# - `17_quiver_catalogs_star_mergers_and_parallel_pipelines.py`: Affine Dynkin
#   catalogs ($D_4^{(1)}, E_6^{(1)}, B_3^{(1)}, C_3^{(1)}, F_4^{(1)},
#   G_2^{(1)}$) and unitary/orthosymplectic $E_6, E_7, E_8$ star mergers.

# %%
sec_15_17 = "Tutorials 15, 16 & 17"

# --- Tutorial 15 ---
q_c4_cq = mq.Quiver(
    ["U(1)", "U(2)", "SU(2)", "U(2)", "U(1)"],
    [(0, 1, 1), (1, 2, 1), (3, 2, (1, 2, 1)), (4, 1, (1, 2, 1))],
)
for hi_val in (False, {0: 0, 1: 0, 2: 0, 3: 1, 4: 1}):
    verify_hs_pair(
        f"C4 coset half_integer={hi_val}",
        q_c4_cq.coulomb_hs(
            order=2, decoupling_node=False, half_integer=hi_val, num_cpus=1
        ),
        q_c4_cq.coulomb_hs(
            order=2,
            decoupling_node=False,
            half_integer=hi_val,
            num_cpus=NUM_CPUS,
        ),
        section=sec_15_17,
    )

# --- Tutorial 16 ---
q_matter_str = mq.Quiver("U(2)@asym1@sym1 - [1]")
q_spin3 = mq.Quiver("Spin(3) - [USp(4)]")
q_su2_so6 = mq.Quiver("SU(2) - [SO(6)]")
q_par_signed = mq.Quiver([1, 1], [(0, 1, (1, 1, -1)), (0, 1, (1, 1, 1))])
q_so2_pair = mq.Quiver("SO(2) - SO(2)")
q_fc = mq.Quiver(["U(2)", "U(2)"], [(0, 1, 3)])
q_lc = mq.Quiver(["U(1)", "U(1)", "[2]", "[2]"], [(0, 2, 1), (1, 3, 1)])
constraints = [{"nodes": [0, 1], "coefficients": [1, -1]}]
q_g2_sym = mq.Quiver("G2 - [USp(10)] - G2")
q_o2p_sym = mq.Quiver("(O+(2)) - (USp(2))([SO(2)]) - (O+(2))")
q_diag_c = mq.Quiver("(SO(2)) - (USp(2))([SO(2)]) - (SO(2))")
q_tso6 = mq.Quiver("SO(2) - USp(2) - SO(4) - USp(4) - [SO(6)]")
q_tri_sym = mq.Quiver(
    ["U(1)", "U(1)", "[1]"],
    [],
    hyperedges=[{"nodes": [0, 1, 2], "multiplicity": 2, "charges": [1, 1, -1]}],
)

for lbl, q_ex, kw in [
    (
        "U(2)@asym1@sym1-[1] unframed",
        q_matter_str,
        {"order": 3, "decoupling_node": False},
    ),
    ("U(2)@asym1@sym1-[1] framed", q_matter_str, {"order": 3}),
    ("Spin(3)-[USp(4)]", q_spin3, {"order": 6}),
    ("SU(2)-[SO(6)]", q_su2_so6, {"order": 6}),
    (
        "Parallel signed U(1)-U(1)",
        q_par_signed,
        {"order": 6, "decoupling_node": False},
    ),
    (
        "SO(2)-SO(2)",
        q_so2_pair,
        {"order": 6, "decoupling_node": False, "half_integer": False},
    ),
    ("O+(1)-USp(2)-[SO(6)]", mq.Quiver("O+(1)-USp(2)-[SO(6)]"), {"order": 4}),
    ("O-(1)-USp(2)-[SO(6)]", mq.Quiver("O-(1)-USp(2)-[SO(6)]"), {"order": 4}),
    (
        "Fixed-charge U(2)-U(2)",
        q_fc,
        {
            "order": 3,
            "decoupling_node": 0,
            "ungauge_mode": "fixed-charge",
            "warn": False,
        },
    ),
    (
        "Lattice constraints U(1)xU(1)",
        q_lc,
        {
            "order": 3,
            "decoupling_node": False,
            "lattice_constraints": constraints,
            "warn": False,
        },
    ),
    (
        "Diagonal discrete_gauging",
        q_diag_c,
        {"order": 3, "discrete_gauging": [0, 2], "warn": False},
    ),
    (
        "T(SO(6)) mirror magnetic gauging",
        q_tso6,
        {
            "order": 3,
            "half_integer": True,
            "discrete_gauging": {
                "action": "mirror magnetic gauging",
                "nodes": [0, 2],
            },
        },
    ),
]:
    verify_hs_pair(
        lbl,
        q_ex.coulomb_hs(**kw, num_cpus=1),
        q_ex.coulomb_hs(**kw, num_cpus=NUM_CPUS),
        section=sec_15_17,
    )

for gf in ("SO(2)", "O+(2)", "O-(2)", "Spin(2)", "Pin+(2)", "Pin-(2)"):
    q_gf = mq.Quiver(f"{gf}-[USp(6)]")
    verify_hs_pair(
        f"{gf}-[USp(6)] order=6",
        q_gf.coulomb_hs(order=6, num_cpus=1),
        q_gf.coulomb_hs(order=6, num_cpus=NUM_CPUS),
        section=sec_15_17,
    )

for q_str, ord_k in [
    ("G2 - [USp(8)]", 4),
    ("F4 - [USp(6)]", 2),
]:
    q_exc = mq.Quiver(q_str)
    verify_hs_pair(
        f"{q_str} order={ord_k}",
        q_exc.coulomb_hs(order=ord_k, num_cpus=1),
        q_exc.coulomb_hs(order=ord_k, num_cpus=NUM_CPUS),
        section=sec_15_17,
    )

for lbl, q_w, ord_w, extra_kw in [
    ("G2-[USp(10)]-G2 Z2", q_g2_sym, 4, {}),
    ("O+(2)-USp(2)-O+(2) Z2", q_o2p_sym, 3, {}),
    (
        "Trifundamental Z2",
        q_tri_sym,
        3,
        {"decoupling_node": False, "warn": False},
    ),
]:
    verify_hs_pair(
        lbl,
        q_w.wreathed_hs(
            "Z2", branch="coulomb", order=ord_w, **extra_kw, num_cpus=1
        ),
        q_w.wreathed_hs(
            "Z2", branch="coulomb", order=ord_w, **extra_kw, num_cpus=NUM_CPUS
        ),
        section=sec_15_17,
    )

# --- Tutorial 17: Affine Dynkin catalogs & Star Mergers ---
for alg_label in ("D4", "E6", "B3", "C3", "F4", "G2"):
    q_aff = mq.affine_dynkin_quiver(alg_label)
    ord_eval = 2 if alg_label in ("F4", "G2") else 1
    verify_hs_pair(
        f"Catalog {alg_label}^(1) order={ord_eval}",
        q_aff.coulomb_hs(order=ord_eval, refined=False, num_cpus=1),
        q_aff.coulomb_hs(order=ord_eval, refined=False, num_cpus=NUM_CPUS),
        section=sec_15_17,
    )

star_u_e6 = mq.star_quiver([[1, 1, 1], [1, 1, 1], [1, 1, 1]], "U")
star_usp_e6 = mq.TRhoSigmaMerger.merge(
    [[1, 1, 1, 1, 1], [1, 1, 1, 1, 1], [3, 1, 1]], central_node_type="USp"
)
star_so_even_e7 = mq.star_quiver(
    [[1] * 6, [1] * 6, [3, 1, 1, 1]], central_node_type="SO_even"
)
star_so_even_e8 = mq.star_quiver(
    [[1] * 8, [1] * 8, [5, 3]], central_node_type="SO_even"
)

for lbl, q_star_m in [
    ("Unitary E6 star merger", star_u_e6),
    ("Orthosymplectic USp E6 star merger", star_usp_e6),
    ("Orthosymplectic SO_even E7 star merger", star_so_even_e7),
    ("Orthosymplectic SO_even E8 star merger", star_so_even_e8),
]:
    verify_hs_pair(
        lbl,
        q_star_m.coulomb_hs(order=1, refined=False, num_cpus=1),
        q_star_m.coulomb_hs(order=1, refined=False, num_cpus=NUM_CPUS),
        section=sec_15_17,
    )

print(
    f"[{sec_15_17}] Verified {section_counts[sec_15_17]} parallel evaluations "
    f"(num_cpus=1 == num_cpus={NUM_CPUS})."
)

# %% [markdown]
# ---
# ## 7. Summary of Verified Parallel Evaluations Across Tutorials 00--17

# %%
total_verified = sum(section_counts.values())
print("=" * 68)
for sec_name, cnt in section_counts.items():
    print(f"  {sec_name:<26s}: {cnt:3d} Hilbert series coincided (100%)")
print("-" * 68)
print(
    f"  TOTAL VERIFIED            : {total_verified:3d} Hilbert series "
    f"(num_cpus=1 == num_cpus={NUM_CPUS})"
)
print("=" * 68)

fig, ax = plt.subplots(figsize=(8.5, 4.0))
labels = list(section_counts.keys())
counts = list(section_counts.values())
bars = ax.barh(
    labels, counts, color="#3b5bdb", edgecolor="#1c2d5a", height=0.55
)
ax.invert_yaxis()
ax.set_xlabel("Verified Hilbert Series Evaluations (num_cpus=1 == num_cpus=4)")
ax.set_title(
    f"Tutorial 18: {total_verified} Parallel Hilbert Series "
    "Coincidence Checks Across Tutorials 00--17"
)
ax.set_xlim(0, max(counts) * 1.18)
for bar, cnt in zip(bars, counts, strict=True):
    ax.text(
        bar.get_width() + 0.8,
        bar.get_y() + bar.get_height() / 2,
        f"{cnt} passed",
        va="center",
        fontsize=9,
        fontweight="bold",
    )
fig.tight_layout()
plt.show()
