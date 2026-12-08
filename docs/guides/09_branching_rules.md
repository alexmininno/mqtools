# 09. Subalgebra Embeddings & Branching Rules

We study Lie subalgebra embeddings and representation branching rules in `mqtools`, following [`tutorials/09_subalgebra_embeddings_and_branching_rules.py`](https://github.com/alexmininno/mqtools/blob/main/tutorials/09_subalgebra_embeddings_and_branching_rules.py). Every restriction $\mathfrak{h} \subset \mathfrak{g}$ of a simple or semisimple Lie algebra is encoded by an integer or rational weight-space projection matrix (including any abelian $\mathfrak{u}(1)$ charges), which allows us to decompose irreducible highest-weight modules along single embeddings as well as multi-step symmetry-breaking chains.

---

## 1. Maximal Regular (`"R"`) vs. Special (`"S"`) Subalgebras

Maximal subalgebras $\mathfrak{h} \subset \mathfrak{g}$ of a complex simple Lie algebra divide into two disjoint classes in Dynkin's classification:

1. **Regular Subalgebras (`type="R"`)**: Here, the root system $\Phi(\mathfrak{h})$ forms a closed subset of $\Phi(\mathfrak{g})$ with respect to root addition. Regular embeddings come from two diagram operations:
    - **Semisimple Borel--de Siebenthal subalgebras** are obtained by extending the Dynkin diagram of $\mathfrak{g}$ to its untwisted affine diagram $\mathfrak{g}^{(1)}$ and deleting a single node $i$ whose Kac mark $a_i$ is prime.
    - **Corank-$1$ Levi subalgebras** carrying an abelian $\mathfrak{u}(1)$ factor arise when we delete one finite node $i \in \{1, \dots, r\}$ from the ordinary Dynkin diagram of $\mathfrak{g}$. Such a Levi subalgebra is maximal in $\mathfrak{g}$ when $a_i = 1$; for convenience, `mqtools` stores all corank-$1$ Levi deletions $i \in \{1, \dots, r\}$ under `type="R"`, even though for $a_i \ge 2$ the resulting Levi factor embeds inside a semisimple Borel--de Siebenthal subalgebra.
2. **Special Subalgebras (`type="S"`)**: A non-regular embedding is one in which $\Phi(\mathfrak{h})$ cannot be realized as a subset of $\Phi(\mathfrak{g})$ under any choice of Cartan subalgebras. Classical examples include symmetric and tensor-product embeddings (together with alternating power embeddings), while exceptional examples include $\mathfrak{g}_2 \subset \mathfrak{b}_3$ and the maximal pairs $\mathfrak{f}_4 \subset \mathfrak{e}_6$ and $\mathfrak{a}_2 \oplus \mathfrak{g}_2 \subset \mathfrak{e}_6$.

### 1.1 Enumerating Maximal Regular & Special Subalgebras (`get_subalgebras`)

Let us inspect the maximal subalgebras of $\mathfrak{e}_6$ with [`get_subalgebras`](../reference/lie_algebras.md#mqtools.get_subalgebras). Setting `include_details=True` returns each target subalgebra together with its `"R"` or `"S"` class.

```python
import mqtools as mq

seen = set()
for entry in mq.get_subalgebras("E6", include_details=True):
    key = (entry["target"], entry["type"])
    if key not in seen:
        seen.add(key)
        print(f"E6 -> {entry['target']:17s} | type = {entry['type']}")
```

```text
E6 -> A1 + A2 + A2 + U1 | type = R
E6 -> A1 + A4 + U1      | type = R
E6 -> A1 + A5           | type = R
E6 -> A2                | type = S
E6 -> A2 + A2 + A2      | type = R
E6 -> A2 + G2           | type = S
E6 -> A5 + U1           | type = R
E6 -> C4                | type = S
E6 -> D5 + U1           | type = R
E6 -> F4                | type = S
E6 -> G2                | type = S
```

### 1.2 Comparing Regular vs. Special Branching Rules

Distinct embeddings between the same pair of algebras induce different representation decompositions. Whenever $(\mathfrak{g}, \mathfrak{h})$ admits both regular and special embeddings, the keyword `embedding_type` selects which subalgebra $\mathfrak{h} \subset \mathfrak{g}$ is used during restriction (defaulting to the regular subalgebra when both exist). Consider the two $\mathfrak{a}_1$ subalgebras of $\mathfrak{a}_2 = \mathfrak{su}(3)$. The regular root subalgebra $\mathfrak{su}(2) \subset \mathfrak{su}(3)$ decomposes the eight-dimensional adjoint module as $\mathbf{8} \to \mathbf{3} \oplus \mathbf{2} \oplus \mathbf{2} \oplus \mathbf{1}$, whereas the principal $\mathfrak{so}(3) \subset \mathfrak{su}(3)$ embedding gives $\mathbf{8} \to \mathbf{5} \oplus \mathbf{3}$ without any invariant singlet. A similar contrast appears for the fundamental representation $\mathbf{27}$ of $\mathfrak{e}_6$, where the Borel--de Siebenthal trinification subalgebra $\mathfrak{a}_2^{\oplus 3}$ separates three nine-dimensional bifundamental summands while the special $\mathfrak{f}_4$ subalgebra isolates a single $\mathbf{26}$ plus an invariant singlet. Both restrictions nevertheless preserve the parent dimension $\dim V(\Lambda) = 27$, providing an immediate consistency check on every branching rule.

Let us run both pairs of restrictions on $\mathfrak{a}_2$ and $\mathfrak{e}_6$ now. The listing below prints the resulting irreducible summands together with their multiplicities for each `"R"` and `"S"` choice.

```python
import mqtools as mq

su3_8 = mq.irrep("A2", [1, 1])
e6_27 = mq.irrep("E6", "27")
print(
    "A2(8) -> A1 (Regular):", su3_8.branch_to("A1", embedding_type="R").by_name
)
print(
    "A2(8) -> A1 (Special):", su3_8.branch_to("A1", embedding_type="S").by_name
)
print(
    "E6(27) -> A2^3 (R):   ",
    e6_27.branch_to("A2 + A2 + A2", embedding_type="R").names,
)
print(
    "E6(27) -> F4   (S):   ", e6_27.branch_to("F4", embedding_type="S").by_name
)
```

```text
A2(8) -> A1 (Regular): {'3': 1, '2': 2, '1': 1}
A2(8) -> A1 (Special): {'5': 1, '3': 1}
E6(27) -> A2^3 (R):    ['(1, \\overline{3}, \\overline{3})', '(\\overline{3}, 3, 1)', '(3, 1, 3)']
E6(27) -> F4   (S):    {'26': 1, '1': 1}
```

![E6 Branching and Borel--de Siebenthal Node Deletion](../assets/images/e6_branching_and_bds_deletion.png)

---

## 2. Weight Projection Matrices & $\mathfrak{d}_4$ Triality

Every Lie algebra embedding $\iota : \mathfrak{h} \hookrightarrow \mathfrak{g}$ restricts weights linearly. On the dual Cartan subalgebras, the restriction map $P : \mathfrak{t}_{\mathfrak{g}}^* \to \mathfrak{t}_{\mathfrak{h}}^*$ sends each weight $w \in \mathbb{Z}^r$ of $\mathfrak{g}$ to a weight of $\mathfrak{h}$ according to

$$
w_{\mathfrak{h}} = P\, w \, , \qquad \left. V(\Lambda) \right|_{\mathfrak{h}} = \bigoplus_{\mu} c_{\Lambda}^{\mu}\, V_{\mathfrak{h}}(\mu) \, . \tag{1}
$$

Here, $w_{\mathfrak{h}}$ keeps any abelian $\mathfrak{u}(1)$ charges of $\mathfrak{h}$, and $c_{\Lambda}^{\mu} \in \mathbb{Z}_{\ge 0}$ counts the multiplicity of $V_{\mathfrak{h}}(\mu)$.

### 2.1 Explicit Weight Projection Matrices (`projection_matrix` & `decompose_irrep_by_projection`)

The function [`projection_matrix`](../reference/lie_algebras.md#mqtools.projection_matrix) returns the integer or rational matrix $P$ appearing in `(1)` for a specified pair of algebras. Once $P$ is fixed, [`decompose_irrep_by_projection`](../reference/lie_algebras.md#mqtools.decompose_irrep_by_projection) projects every weight in the Weyl-orbit system of $V(\Lambda)$ onto $\mathfrak{t}_{\mathfrak{h}}^*$ (preserving weight multiplicities) and subtracts highest-weight characters of $\mathfrak{h}$ in descending order until all projected weights are accounted for. This determines the multiplicities $c_{\Lambda}^{\mu}$ from linear algebra alone.

```python
import mqtools as mq

p_trin = mq.projection_matrix("E6", "A2 + A2 + A2", embedding_type="R")
rep_27 = mq.irrep("E6", "27")
branched = mq.decompose_irrep_by_projection(
    rep_27, mq.RootSpace("A2 + A2 + A2"), p_trin
)
print("Projection matrix shape:", p_trin.shape)
print("First two rows of P:    ", p_trin[:2].tolist())
print("Branched E6(27) -> A2^3:", branched.names, "| dim =", branched.dim)
```

```text
Projection matrix shape: (6, 6)
First two rows of P:     [[0, 1, 0, 0, 0, 0], [1, 1, 2, 3, 2, 1]]
Branched E6(27) -> A2^3: ['(1, \\overline{3}, \\overline{3})', '(\\overline{3}, 3, 1)', '(3, 1, 3)'] | dim = 27
```

### 2.2 Inequivalent Embeddings & $\mathfrak{so}(8)$ Outer Triality

A fixed pair $(\mathfrak{g}, \mathfrak{h})$ can admit several embeddings that are not conjugate in $\mathrm{Int}(\mathfrak{g})$. For $\mathfrak{b}_3 \subset \mathfrak{d}_4$, in particular, the $S_3$ outer automorphism group of $\mathfrak{so}(8)$ permutes the three external legs of the $D_4$ Dynkin diagram, producing three inequivalent $\mathfrak{so}(7)$ subalgebras that we retrieve at once by setting `return_all=True`. Each choice of `rule_index` $k \in \{0, 1, 2\}$ selects one of the three eight-dimensional representations ($\mathbf{8}_v$ or one of the chiral spinors $\mathbf{8}_{s,c}$) to branch as $\mathbf{7}_v \oplus \mathbf{1}$, while the other two restrict to the $\mathfrak{so}(7)$ spinor $\mathbf{8}_s$. This cyclic permutation reflects $\mathfrak{so}(8)$ outer triality. We verify all three `rule_index` values on the vector weight $(1,0,0,0)$ and the two spinor weights below.

```python
import mqtools as mq

p_matrices = mq.projection_matrix("D4", "B3", return_all=True)
print("Inequivalent D4 -> B3 embeddings:", len(p_matrices))
for w_8 in [(1, 0, 0, 0), (0, 0, 1, 0), (0, 0, 0, 1)]:
    rep_8 = mq.irrep("D4", w_8)
    branches = [
        rep_8.branch_to("B3", rule_index=k).by_name
        for k in range(len(p_matrices))
    ]
    print(f"D4({rep_8.name:5s}) hw={w_8} -> {branches}")
```

```text
Inequivalent D4 -> B3 embeddings: 3
D4(8_{v}) hw=(1, 0, 0, 0) -> [{'7_{v}': 1, '1': 1}, {'8_{s}': 1}, {'8_{s}': 1}]
D4(8_{s}) hw=(0, 0, 1, 0) -> [{'8_{s}': 1}, {'7_{v}': 1, '1': 1}, {'8_{s}': 1}]
D4(8_{c}) hw=(0, 0, 0, 1) -> [{'8_{s}': 1}, {'8_{s}': 1}, {'7_{v}': 1, '1': 1}]
```

---

## 3. Single-Step & Multi-Step Branching Chains

Along a multi-step symmetry-breaking chain $\mathfrak{g} \to \mathfrak{h}_1 \to \dots \to \mathfrak{h}_k$, the individual weight-space restriction maps compose by matrix multiplication as

$$
P_{\mathfrak{g} \to \mathfrak{h}_k} = P_{\mathfrak{h}_{k-1} \to \mathfrak{h}_k} \cdots P_{\mathfrak{h}_1 \to \mathfrak{h}_2}\, P_{\mathfrak{g} \to \mathfrak{h}_1} \, . \tag{2}
$$

### 3.1 Grand Unified Symmetry-Breaking Cascade

Since `.branch_to()` on [`Representation`](../reference/lie_algebras.md#mqtools.Representation) (like [`decompose_irrep`](../reference/lie_algebras.md#mqtools.decompose_irrep)) returns a [`RepSum`](../reference/lie_algebras.md#mqtools.RepSum) instance that implements `.branch_to()` itself, one can apply restrictions sequentially along an entire chain of subalgebras. Let us trace the standard $\mathfrak{e}_6$ grand unified cascade, in which $\mathbf{27}$ of $\mathfrak{e}_6$ restricts first to $\mathfrak{so}(10) \oplus \mathfrak{u}(1)$ and then through $\mathfrak{su}(5) \oplus \mathfrak{u}(1)^{\oplus 2}$ down to $\mathfrak{su}(3)_C \oplus \mathfrak{su}(2)_L \oplus \mathfrak{u}(1)^{\oplus 3}$. Each step preserves the total dimension $27$.

Let us inspect the intermediate multiplets next. We also print the final Standard Model summand count.

```python
import mqtools as mq

rep_27 = mq.irrep("E6", "27")
step_so10 = rep_27.branch_to("D5+U1")
step_su5 = step_so10.branch_to("A4+U1+U1")
step_sm = step_su5.branch_to("A2+A1+U1+U1+U1")
print("E6(27) -> D5+U1:  ", step_so10.names)
print("D5+U1  -> A4+U1^2:", step_su5.names)
print("SM summands & dim:", len(step_sm), "irreps, total dim =", step_sm.dim)
```

```text
E6(27) -> D5+U1:   ['(\\overline{16}_{c}, 1)', '(10_{v}, -2)', '(1, 4)']
D5+U1  -> A4+U1^2: ['(10, -1, 1)', '(\\overline{5}, 3, 1)', '(5, 2, -2)', '(\\overline{5}, -2, -2)', '(1, 0, 4)', '(1, -5, 1)']
SM summands & dim: 11 irreps, total dim = 27
```

### 3.2 Direct Non-Maximal Jumps & Branching Tree Plots

When `target_algebra` is non-maximal in $\mathfrak{g}$ or omits abelian $\mathfrak{u}(1)$ factors, `.branch_to()` searches the subalgebra graph and multiplies the intermediate matrices in `(2)` in a single step, so that intermediate subalgebras need not be listed by hand. To visualize the full hierarchy, [`plot_branching`](../reference/lie_algebras.md#mqtools.plot_branching) (or `rep.plot_branching([...])`) draws the resulting decomposition tree over all requested stages.

```python
import mqtools as mq

rep_27 = mq.irrep("E6", "27")
to_so10 = rep_27.branch_to("SO(10)")
to_su5 = rep_27.branch_to("SU(5)")
fig = rep_27.plot_branching(["SO(10)", "SU(5)"], show=False, return_fig=True)
print("Direct E6(27) -> SO(10):", to_so10.names)
print("Direct E6(27) -> SU(5): ", to_su5.names, "| plot axes =", len(fig.axes))
```

```text
Direct E6(27) -> SO(10): ['\\overline{16}_{c}', '10_{v}', '1']
Direct E6(27) -> SU(5):  ['10', '\\overline{5}', '5', '1'] | plot axes = 1
```

---

## 4. Diagonal Contractions & Parametrized High-Rank Embeddings

### 4.1 Diagonal Subalgebra Contractions (`embedding_type="D"`)

Semisimple algebras with repeated simple factors $\mathfrak{h} \oplus \mathfrak{h}$ admit a diagonal contraction $\mathfrak{h}_{\text{diag}} \hookrightarrow \mathfrak{h} \oplus \mathfrak{h}$ selected by `embedding_type="D"`. Its projection matrix sums the Dynkin labels of the two factors and gives $(\mathbf{3}, \mathbf{3}) \to \mathbf{6} \oplus \overline{\mathbf{3}}$ in $\mathfrak{su}(3)_{\text{diag}}$.

```python
import mqtools as mq

rep_prod = mq.irrep("A2+A2", [1, 0, 1, 0])
diag_branch = rep_prod.branch_to("A2", embedding_type="D")
print("(3, 3) -> SU(3)_diag (Dynkin):", diag_branch)
print("(3, 3) -> SU(3)_diag (names): ", diag_branch.by_name)
```

```text
(3, 3) -> SU(3)_diag (Dynkin): 1*(2, 0) + 1*(0, 1)
(3, 3) -> SU(3)_diag (names):  {'6': 1, '\\overline{3}': 1}
```

### 4.2 Parametrized Tensor Embeddings at High Rank (`BranchingEngine`)

The class [`BranchingEngine`](../reference/lie_algebras.md#mqtools.BranchingEngine) extends these computations beyond fixed low-rank tables. It builds Borel--de Siebenthal reductions at arbitrary rank from the affine Cartan matrix, while also generating projection matrices for parametrized classical special (`"S"`) families. Let us consider tensor-product embeddings $\mathfrak{su}(m) \oplus \mathfrak{su}(n) \subset \mathfrak{su}(mn)$. For $(m, n) = (5, 3)$ inside $\mathfrak{a}_{14} = \mathfrak{su}(15)$, the fundamental representation $\mathbf{15}$ maps to the bifundamental $(\mathbf{5}, \mathbf{3})$, so that the tensor product $\mathbf{15} \otimes \overline{\mathbf{15}} = \mathbf{224} \oplus \mathbf{1}$ fixes the restriction of the adjoint algebra. Subtracting the overall trace singlet, however, leaves $(\mathbf{24}, \mathbf{8}) \oplus (\mathbf{24}, \mathbf{1}) \oplus (\mathbf{1}, \mathbf{8})$ for $\mathbf{224}$ and accounts for all $192 + 24 + 8 = 224$ generators. We check both the fundamental and adjoint restrictions of $\mathfrak{su}(15)$ at rank $14$ below.

```python
import mqtools as mq

su15_fund = mq.irrep("A14", (1,) + (0,) * 13)
su15_adj = mq.irrep("A14", mq.adjoint_highest_weight("A14"))
b_fund = su15_fund.branch_to("A4 + A2", embedding_type="S")
b_adj = su15_adj.branch_to("A4 + A2", embedding_type="S")
print("SU(15) 15  -> SU(5) + SU(3):", b_fund.names, "| dim =", b_fund.dim)
print("SU(15) 224 -> SU(5) + SU(3):", b_adj.names, "| dim =", b_adj.dim)
```

```text
SU(15) 15  -> SU(5) + SU(3): ['(5, 3)'] | dim = 15
SU(15) 224 -> SU(5) + SU(3): ['(24, 8)', '(24, 1)', '(1, 8)'] | dim = 224
```
