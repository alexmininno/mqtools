"""Tutorial 09: Subalgebra embeddings and branching rules."""

# %% [markdown]
# # Tutorial 09: Subalgebra Embeddings and Branching Rules
#
# In this tutorial, we study subalgebra embeddings
# $\mathfrak{h} \subset \mathfrak{g}$ and representation branching rules in
# `mqtools`. When a Higgs vacuum expectation value breaks a gauge symmetry or a
# quiver folding reduces a flavor algebra, each representation of
# $\mathfrak{g}$ decomposes into irreducible multiplets of $\mathfrak{h}$.
# Every restriction (whether maximal or composed along a chain) acts on the
# weight lattice through an integer projection matrix.
#
# ## 1. Dynkin's Classification of Maximal Subalgebras
#
# Dynkin's classification divides maximal subalgebras
# $\mathfrak{h} \subset \mathfrak{g}$ into two classes. Regular subalgebras
# correspond to closed root subsystems of $\mathfrak{g}$, obtained either by
# Borel--de Siebenthal deletion of a node with prime Kac mark from
# $\mathfrak{g}^{(1)}$ or by removing a simple root while keeping its
# orthogonal $\mathfrak{u}(1)$ generator in the Cartan subalgebra. Special
# subalgebras, on the other hand, have simple roots formed from linear
# combinations in $\mathfrak{g}$ that do not close into a root subsystem. For
# both regular (`"R"`) and special (`"S"`) embeddings, an
# $r_{\mathfrak{h}} \times r_{\mathfrak{g}}$ integer matrix $P$ restricts
# weights $\mu_{\mathfrak{g}}$ of $\mathfrak{g}$ to $\mathfrak{h}$ according to
# $$
# \mu_{\mathfrak{h}} = P\,\mu_{\mathfrak{g}} \, , \qquad
# \left. R_\Lambda \right|_{\mathfrak{h}} = \bigoplus_{\lambda}
# c_{\Lambda}^{\lambda}\, R_{\lambda}^{(\mathfrak{h})} \, .
# \tag{1}
# $$
# Here, $c_\Lambda^\lambda \in \mathbb{Z}_{\ge 0}$ denotes the multiplicity of
# $R_\lambda^{(\mathfrak{h})}$ in $R_\Lambda$.
#
# Let us list the maximal subalgebras of $\mathfrak{e}_6$ with
# `get_subalgebras`, separating regular and special semisimple subalgebras from
# Levi subalgebras containing $\mathfrak{u}(1)$ summands.

# %%
import mqtools


rep_27 = mqtools.irrep("E6", "27")
print("All maximal subalgebras of E6 :", mqtools.get_subalgebras("E6"))
print(
    "Regular maximal (type='R')    :",
    mqtools.get_subalgebras("E6", include_types="R"),
)
print(
    "Special maximal (type='S')    :",
    mqtools.get_subalgebras("E6", include_types="S"),
)
print(
    "Non-semisimple Levi           :",
    mqtools.get_subalgebras("E6", include_types="non-semisimple"),
)
rep_27  # noqa: B018

# %% [markdown]
# ## 2. Borel--de Siebenthal Regular vs. Special Embeddings in $\mathfrak{e}_6$
#
# Deleting the central node $\alpha_4$ (with prime Kac mark $a_4 = 3$) from
# $\mathfrak{e}_6^{(1)}$ leaves the regular trinification subalgebra
# $\mathfrak{a}_2 \oplus \mathfrak{a}_2 \oplus \mathfrak{a}_2$ of rank $6$. By
# contrast, root combinations outside closed subsystems define the special
# embeddings $\mathfrak{a}_2 \oplus \mathfrak{g}_2 \subset \mathfrak{e}_6$ and
# $\mathfrak{f}_4 \subset \mathfrak{e}_6$, under which the fundamental
# representation $\mathbf{27}$ branches as
# $$
# \begin{aligned}
# \mathbf{27}\big|_{\mathfrak{a}_2^{\oplus 3}} &=
# (\mathbf{1}, \overline{\mathbf{3}}, \overline{\mathbf{3}}) \oplus
# (\overline{\mathbf{3}}, \mathbf{3}, \mathbf{1}) \oplus
# (\mathbf{3}, \mathbf{1}, \mathbf{3}) \, , \\
# \mathbf{27}\big|_{\mathfrak{a}_2 \oplus \mathfrak{g}_2} &=
# (\mathbf{3}, \mathbf{7}) \oplus (\overline{\mathbf{6}}, \mathbf{1}) \, ,
# \quad \mathbf{27}\big|_{\mathfrak{f}_4} = \mathbf{26} \oplus \mathbf{1} \, .
# \end{aligned}
# \tag{2}
# $$
# We compute these weight maps with `projection_matrix`, verify `(2)` using
# `.branch_to`, and plot the Borel--de Siebenthal node deletion on
# $\mathfrak{e}_6^{(1)}$ with `plot_dynkin`.

# %%
p_e6_trin_reg = mqtools.projection_matrix(
    "E6", "A2 + A2 + A2", embedding_type="R"
)
p_e6_a2g2_spec = mqtools.projection_matrix("E6", "A2 + G2", embedding_type="S")
b_trin = rep_27.branch_to("A2 + A2 + A2", embedding_type="R")
b_a2g2 = rep_27.branch_to("A2 + G2", embedding_type="S")
b_f4 = rep_27.branch_to("F4", embedding_type="S")

print("P(E6 -> A2^3, R) shape:", p_e6_trin_reg.shape, "| 27 ->", b_trin.names)
print("P(E6 -> A2+G2, S):\n", p_e6_a2g2_spec)
print("27 under E6 -> A2 + G2 (S):", b_a2g2.names)
print("27 under E6 -> F4 (S)     :", b_f4.names)

mqtools.plot_dynkin(
    "E6",
    affine=True,
    show_indices=True,
    marks=True,
    removed_nodes=4,
    title="Borel-de Siebenthal Deletion: E6^(1) \\ {alpha_4} -> A2 + A2 + A2",
)
b_trin  # noqa: B018

# %% [markdown]
# ## 3. Triality Embeddings of $\mathfrak{b}_3 \subset \mathfrak{d}_4$
#
# Whenever $\operatorname{Out}(\mathfrak{g})$ is non-trivial, the same pair
# $(\mathfrak{g}, \mathfrak{h})$ can admit several embeddings that are not
# conjugate under inner automorphisms. This occurs first for
# $\mathfrak{d}_4 = \mathfrak{so}(8)$, where
# $\operatorname{Out}(\mathfrak{d}_4) \cong S_3$. Triality permutes the vector
# $\mathbf{8}_v = (1, 0, 0, 0)$ with the chiral spinors
# $\mathbf{8}_s = (0, 0, 1, 0)$ and $\mathbf{8}_c = (0, 0, 0, 1)$, generating
# three inequivalent embeddings of $\mathfrak{b}_3 = \mathfrak{so}(7)$. Passing
# `return_all=True` to `projection_matrix` returns all three weight maps, while
# `embedding_index` in `{0, 1, 2}` selects which member of the $\mathfrak{d}_4$
# triplet remains irreducible as the $\mathfrak{so}(7)$ spinor $\mathbf{8}$
# rather than splitting into $\mathbf{7} \oplus \mathbf{1}$.

# %%
d4_all_b3 = mqtools.projection_matrix("D4", "B3", return_all=True)
print(f"Found {len(d4_all_b3)} inequivalent D4 -> B3 projection matrices.")

d4_triplet = [
    mqtools.irrep("D4", (1, 0, 0, 0)),
    mqtools.irrep("D4", (0, 0, 1, 0)),
    mqtools.irrep("D4", (0, 0, 0, 1)),
]
for idx in range(3):
    row_branch = [
        f"{r.name} -> "
        f"{' + '.join(r.branch_to('B3', embedding_index=idx).names)}"
        for r in d4_triplet
    ]
    print(f"embedding_index={idx}: " + " | ".join(row_branch))

b_d4_spinor = d4_triplet[0].branch_to("B3", embedding_index=0)
b_d4_spinor  # noqa: B018

# %% [markdown]
# ## 4. Sporadic $\mathfrak{a}_1$ Embeddings and Dynkin Embedding Indices
#
# Inequivalent embeddings $\mathfrak{h} \hookrightarrow \mathfrak{g}$ are also
# distinguished by their Dynkin embedding index
# $$
# I_{\mathfrak{h} \hookrightarrow \mathfrak{g}}
# = \frac{\sum_\lambda c_\Lambda^\lambda\, l_{\mathfrak{h}}(\lambda)}
# {l_{\mathfrak{g}}(\Lambda)} \, ,
# \tag{3}
# $$
# where $l_{\mathfrak{g}}(\Lambda)$ is the Dynkin index of any non-trivial
# representation $R_\Lambda$. For $\mathfrak{su}(2) \subset \mathfrak{su}(3)$,
# the regular root embedding (`"R"`) has $I = 1$ with
# $\mathbf{3} \to \mathbf{2} \oplus \mathbf{1}$, whereas the principal
# embedding (`"S"`) carries $I = 4$ and sends $\mathbf{3} \to \mathbf{3}$ and
# $\mathbf{8} \to \mathbf{3} \oplus \mathbf{5}$. Sporadic special embeddings
# reach much larger indices. In $\mathfrak{e}_7$, for instance, the two maximal
# special $\mathfrak{a}_1$ subalgebras tested on $\mathbf{56}$ below have
# $I = 231$ and $I = 399$.

# %%
e7_56 = mqtools.irrep("E7", "56")
for idx in range(2):
    b_su2 = e7_56.branch_to("A1", embedding_type="S", embedding_index=idx)
    idx_ratio = int(
        sum(mult * mqtools.index_of("A1", hw) for hw, mult in b_su2.items())
        // e7_56.index
    )
    print(
        f"E7 56 -> A1 (S, index={idx}, I={idx_ratio:3d}): "
        f"{b_su2.names} (dim={b_su2.dimension})"
    )

su3_fund = mqtools.irrep("A2", (1, 0))
su3_adj = mqtools.irrep("A2", (1, 1))
for mode in ("R", "S"):
    bf = su3_fund.branch_to("A1", embedding_type=mode)
    ba = su3_adj.branch_to("A1", embedding_type=mode)
    i_emb = int(sum(m * mqtools.index_of("A1", w) for w, m in bf.items()))
    print(
        f"SU(3) -> SU(2) ({mode}, I={i_emb}): 3 -> {bf.names}, 8 -> {ba.names}"
    )
ba  # noqa: B018

# %% [markdown]
# ## 5. Tensor-Product Embeddings in Classical Algebras
#
# Classical Lie algebras admit infinite series of maximal special subalgebras
# induced by tensor-product factorizations
# $\mathbb{C}^{mn} \cong \mathbb{C}^m \otimes \mathbb{C}^n$ of the fundamental
# representation. Under
# $\mathfrak{su}(mn) \supset \mathfrak{su}(m) \oplus \mathfrak{su}(n)$, the
# fundamental and adjoint representations decompose according to
# $$
# (\mathbf{mn})\big|_{\mathfrak{su}(m) \oplus \mathfrak{su}(n)}
# = (\mathbf{m}, \mathbf{n}) \, , \qquad
# \operatorname{adj}(\mathfrak{su}_{mn}) =
# (\operatorname{adj}_{\mathfrak{su}_m}, \mathbf{1}) \oplus
# (\mathbf{1}, \operatorname{adj}_{\mathfrak{su}_n}) \oplus
# (\operatorname{adj}_{\mathfrak{su}_m},
#  \operatorname{adj}_{\mathfrak{su}_n}) \, .
# \tag{4}
# $$
# Note that the mixed summand has dimension $(m^2 - 1)(n^2 - 1)$.
#
# Let us check `(4)` for
# $\mathfrak{su}(15) \supset \mathfrak{su}(5) \oplus \mathfrak{su}(3)$ on both
# $\mathbf{15}$ and $\mathbf{224}$.

# %%
su15_fund = mqtools.irrep("A14", (1,) + (0,) * 13)
su15_adj = mqtools.irrep("A14", mqtools.adjoint_highest_weight("A14"))
b_15_fund = su15_fund.branch_to("A4 + A2", embedding_type="S")
b_15_adj = su15_adj.branch_to("A4 + A2", embedding_type="S")

print(
    f"SU(15) 15  -> SU(5) + SU(3) (dim {b_15_fund.dimension:3d}): "
    f"{b_15_fund.names}"
)
print(
    f"SU(15) 224 -> SU(5) + SU(3) (dim {b_15_adj.dimension:3d}): "
    f"{b_15_adj.names}"
)
b_15_adj  # noqa: B018

# %% [markdown]
# ## 6. High-Rank Classical Embeddings
#
# Since classical tensor-product and bilinear-form embeddings follow closed
# algebraic rules on the weight lattice, `projection_matrix` constructs their
# restriction maps at arbitrary rank without relying on fixed-rank tables. Let
# us test $\mathfrak{a}_{34} = \mathfrak{su}(35)$ at rank $34$. For
# $\mathfrak{su}(35) \supset \mathfrak{su}(7) \oplus \mathfrak{su}(5)$,
# `projection_matrix` builds the $10 \times 34$ integer weight map, while
# `.branch_to` decomposes the antisymmetric square
# $\Lambda^2(\mathbf{35}) = \mathbf{595}$ into
# $(\mathbf{21}, \mathbf{15}) \oplus (\mathbf{28}, \mathbf{10})$ of dimensions
# $315$ and $280$.

# %%
p_a34 = mqtools.projection_matrix("A34", "A6 + A4", embedding_type="S")
a34_fund = mqtools.irrep("A34", (1,) + (0,) * 33)
a34_antisym = mqtools.irrep("A34", (0, 1) + (0,) * 32)
b_a34 = a34_fund.branch_to("A6 + A4", embedding_type="S")
b_a34_asym = a34_antisym.branch_to("A6 + A4", embedding_type="S")

print("Projection A34 -> A6 + A4 shape:", p_a34.shape)
print(f"SU(35) 35  -> SU(7)+SU(5) (dim {b_a34.dimension}): {b_a34.names}")
print(
    f"SU(35) 595 -> SU(7)+SU(5) (dim {b_a34_asym.dimension}): "
    f"{b_a34_asym.names}"
)
b_a34_asym  # noqa: B018

# %% [markdown]
# ## 7. Multi-Step Branching Along Levi Chains
#
# We now turn to multi-stage symmetry breaking along a subalgebra sequence
# $\mathfrak{g} \to \mathfrak{h}_1 \to \dots \to \mathfrak{h}_k$. Successive
# restrictions compose the projection matrices in reverse order as
# $$
# P_{\mathfrak{g} \to \mathfrak{h}_k} =
# P_{\mathfrak{h}_{k-1} \to \mathfrak{h}_k} \cdots
# P_{\mathfrak{h}_1 \to \mathfrak{h}_2}\,
# P_{\mathfrak{g} \to \mathfrak{h}_1} \, ,
# \tag{5}
# $$
# where each matrix maps integer Dynkin labels from one stage to the next.
# Applying `.branch_to` repeatedly carries out `(5)` step by step. Along the
# Levi chain from $\mathfrak{e}_6$ through
# $\mathfrak{so}(10) \oplus \mathfrak{u}(1)$ and
# $\mathfrak{su}(5) \oplus \mathfrak{u}(1)^2$ down to
# $\mathfrak{su}(3) \oplus \mathfrak{su}(2) \oplus \mathfrak{u}(1)^3$, the
# Cartan rank remains $6$ throughout, so every multiplet inside $\mathbf{27}$
# preserves its three orthogonal $\mathfrak{u}(1)$ charges.

# %%
chain_step1 = rep_27.branch_to("D5 + U1")
chain_step2 = chain_step1.branch_to("A4 + U1 + U1")
chain_step3 = chain_step2.branch_to("A2 + A1 + U1 + U1 + U1")

print("Step 1 E6 -> SO(10) + U(1)       :", chain_step1.names)
print("Step 2    -> SU(5) + U(1)^2      :", chain_step2.names)
print(
    f"Step 3    -> SU(3)+SU(2)+U(1)^3  : {len(chain_step3)} multiplets, "
    f"total dim = {chain_step3.dimension}"
)
chain_step3  # noqa: B018

# %% [markdown]
# ## 8. Non-Maximal Subalgebras and Path Dependence
#
# When $\mathfrak{h} \subset \mathfrak{g}$ is not maximal, `.branch_to` finds a
# shortest chain of maximal embeddings and projects out any omitted
# $\mathfrak{u}(1)$ factors, allowing direct reductions such as
# $\mathfrak{e}_6 \to \mathfrak{so}(10)$ or
# $\mathfrak{e}_6 \to \mathfrak{su}(5)$. Distinct chains, however, can connect
# the same endpoints through inequivalent embeddings. On
# $\mathfrak{e}_6 \to \mathfrak{su}(3) \oplus \mathfrak{su}(2)$, a direct call
# passes through $\mathfrak{su}(6) \oplus \mathfrak{su}(2)$ and produces
# $(\mathbf{6}, \mathbf{2})$ doublets, whereas restricting first to
# $\mathfrak{su}(5)$ along the Georgi--Glashow chain recovers the Standard
# Model multiplets $(\mathbf{3}, \mathbf{2})$ and
# $(\overline{\mathbf{3}}, \mathbf{1})$.

# %%
e6_to_so10 = rep_27.branch_to("SO(10)")
e6_to_su5 = rep_27.branch_to("SU(5)")
e6_to_su3_su2_short = rep_27.branch_to("SU(3) + SU(2)")
e6_to_su3_su2_gg = e6_to_su5.branch_to("SU(3) + SU(2)")

print("Direct E6 27 -> SO(10)                  :", e6_to_so10.names)
print("Direct E6 27 -> SU(5)                   :", e6_to_su5.names)
print("Shortest BFS E6 -> SU(6)+SU(2) -> SM    :", e6_to_su3_su2_short.names)
print("Georgi-Glashow E6 -> SU(5) -> SU(3)+SU(2):", e6_to_su3_su2_gg.names)
e6_to_su5  # noqa: B018

# %% [markdown]
# ## 9. Plotting Branching Trees
#
# Passing an ordered list of intermediate subalgebras to `.plot_branching` (or
# `mqtools.plot_branching`) fixes the reduction path and draws how each
# multiplet splits from one stage to the next. Let us plot the Georgi--Glashow
# branching tree of $\mathbf{27}$ along
# $\mathfrak{e}_6 \to \mathfrak{so}(10) \to \mathfrak{su}(5) \to
# \mathfrak{su}(3) \oplus \mathfrak{su}(2)$.

# %%
gut_chain = ["SO(10)", "SU(5)", "SU(3) + SU(2)"]
print(
    "Genealogy dims along chain:",
    [rep_27.branch_to(stage).dimension for stage in gut_chain],
)
rep_27.plot_branching(
    gut_chain,
    show_dims=True,
    title="Grand Unified Tree: E6 (27) -> SO(10) -> SU(5) -> SU(3) + SU(2)",
)
e6_to_so10  # noqa: B018

# %% [markdown]
# ## 10. Diagonal Subalgebras
#
# Finally, gauging a common subgroup shared by $k$ identical factors embeds the
# diagonal subalgebra
# $\mathfrak{h}_{\text{diag}} \hookrightarrow \mathfrak{h}^{\oplus k}$
# (`embedding_type="D"`). Since the diagonal map adds the weights of the
# contracted summands, restricting an external product representation onto
# $\mathfrak{h}_{\text{diag}}$ reduces to a tensor product in $\mathfrak{h}$,
# namely
# $$
# \mu_{\mathfrak{h}_{\text{diag}}} = \mu^{(a)} + \mu^{(b)} \, , \qquad
# (\mathbf{2}, \mathbf{2}, \mathbf{2})\big|_{\mathfrak{su}(2)_{\text{diag}}}
# \cong \mathbf{2} \otimes \mathbf{2} \otimes \mathbf{2}
# = \mathbf{4} \oplus \mathbf{2} \oplus \mathbf{2} \, .
# \tag{6}
# $$
# Let us list the three rank-$2$ projection matrices for pairwise contractions
# $\mathfrak{a}_1^{\oplus 3} \to \mathfrak{a}_1^{\oplus 2}$ before restricting
# the trifundamental $(\mathbf{2}, \mathbf{2}, \mathbf{2})$ to
# $\mathfrak{su}(2)_{\text{diag}}$.

# %%
su2_triple = "A1 + A1 + A1"
trifund = mqtools.irrep(su2_triple, ((1,), (1,), (1,)))
diag_pairs = mqtools.projection_matrix(
    su2_triple, "A1 + A1", embedding_type="D", return_all=True
)

print(f"Pairwise contractions A1^3 -> A1^2 ({len(diag_pairs)} ways):")
for idx, mat in enumerate(diag_pairs):
    print(f"  Way {idx}: rows = {mat.tolist()}")

full_diag = trifund.branch_to("A1")
print(
    f"Trifundamental (2,2,2) -> SU(2)_diag (dim {full_diag.dimension}): "
    f"{full_diag.names}"
)
full_diag  # noqa: B018
