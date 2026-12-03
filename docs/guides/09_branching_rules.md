# 09. Subalgebra Embeddings & Branching Rules

In this guide, we discuss the classification of Lie subalgebras, weight-space projection matrices, and representation branching rules in `mqtools`, following [`tutorials/09_subalgebra_embeddings_and_branching_rules.py`](https://github.com/alexmininno/mqtools/blob/main/tutorials/09_subalgebra_embeddings_and_branching_rules.py).

---

## 1. Maximal Regular (`"R"`) vs. Special (`"S"`) Subalgebras

Following Dynkin's classification of subalgebras of simple Lie algebras, maximal subalgebras $\mathfrak{h} \subset \mathfrak{g}$ fall into two distinct classes:

1. **Regular Subalgebras (`type="R"`)**: The root system $\Phi(\mathfrak{h})$ is a closed subset of $\Phi(\mathfrak{g})$. Regular embeddings arise from the Borel--de Siebenthal construction and finite node deletions:
   - **Semisimple maximal regular subalgebras** arise by extending the Dynkin diagram of $\mathfrak{g}$ to its untwisted affine diagram $\mathfrak{g}^{(1)}$ and deleting a single node $i$ whose Kac mark $a_i$ is prime.
   - **Corank-$1$ Levi subalgebras** with a $\mathfrak{u}(1)$ factor arise by deleting a single finite node $i \in \{1, \dots, r\}$ from the ordinary Dynkin diagram of $\mathfrak{g}$. In Dynkin's classification, such a Levi subalgebra is maximal in $\mathfrak{g}$ when $a_i = 1$. In `mqtools`, all corank-$1$ Levi deletions $i \in \{1, \dots, r\}$ are included under `type="R"`; for $a_i \ge 2$, the resulting Levi subalgebra lies inside a semisimple Borel--de Siebenthal subalgebra.
2. **Special Subalgebras (`type="S"`)**: These are non-regular embeddings in which $\Phi(\mathfrak{h})$ is not a subset of $\Phi(\mathfrak{g})$. They include classical symmetric, antisymmetric, and tensor embeddings, together with exceptional cases such as $\mathfrak{g}_2 \subset \mathfrak{b}_3$, $\mathfrak{f}_4 \subset \mathfrak{e}_6$, and $\mathfrak{a}_2 \oplus \mathfrak{g}_2 \subset \mathfrak{e}_6$.

### 1.1 Enumerating Maximal Regular & Special Subalgebras (`get_subalgebras`)

Let us first inspect the subalgebra catalog of a simple algebra $\mathfrak{g}$ using [`get_subalgebras`](../reference/lie_algebras.md#mqtools.get_subalgebras). Passing `include_details=True` returns the list of maximal regular (`"R"`) and special (`"S"`) embeddings together with their labels.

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

When both `"R"` and `"S"` embeddings exist between two algebras, the argument `embedding_type` selects the desired subalgebra. For instance, in $\mathfrak{a}_2 \to \mathfrak{a}_1$, the regular $\mathfrak{su}(2)$ subalgebra decomposes $\mathbf{8} \to \mathbf{3} \oplus \mathbf{2} \oplus \mathbf{2} \oplus \mathbf{1}$, whereas the principal special $\mathfrak{so}(3) \subset \mathfrak{su}(3)$ embedding gives $\mathbf{8} \to \mathbf{5} \oplus \mathbf{3}$.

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

Any Lie algebra embedding $\iota : \mathfrak{h} \hookrightarrow \mathfrak{g}$ induces a linear restriction map $P : \mathfrak{t}_{\mathfrak{g}}^* \to \mathfrak{t}_{\mathfrak{h}}^*$ between the weight spaces. Every weight $w \in \mathbb{Z}^r$ of $\mathfrak{g}$ is mapped to a weight of $\mathfrak{h}$ (including any $\mathfrak{u}(1)$ charges) according to

$$
w_{\mathfrak{h}} = P\, w \, , \qquad \left. V(\Lambda) \right|_{\mathfrak{h}} = \bigoplus_{\mu} c_{\Lambda}^{\mu}\, V_{\mathfrak{h}}(\mu) \, . \tag{1}
$$

### 2.1 Explicit Weight Projection Matrices (`projection_matrix` & `decompose_irrep_by_projection`)

The function [`projection_matrix`](../reference/lie_algebras.md#mqtools.projection_matrix) returns the integer or rational matrix $P$ appearing in `(1)`. Given $P$, [`decompose_irrep_by_projection`](../reference/lie_algebras.md#mqtools.decompose_irrep_by_projection) projects the weight system of $V(\Lambda)$ onto $\mathfrak{t}_{\mathfrak{h}}^*$ and strips highest weights of $\mathfrak{h}$ in descending order to determine the multiplicities $c_{\Lambda}^{\mu}$.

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

Multiple inequivalent embeddings can occur for the same pair $(\mathfrak{g}, \mathfrak{h})$, as in the three $\mathfrak{b}_3 \subset \mathfrak{d}_4$ embeddings related by $\mathfrak{so}(8)$ outer triality. Passing `return_all=True` returns all distinct projection matrices; under each choice of `rule_index`, one of $(\mathbf{8}_v, \mathbf{8}_s, \mathbf{8}_c)$ branches as $\mathbf{7}_v \oplus \mathbf{1}$, while the other two restrict to the spinor $\mathbf{8}_s$.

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

Along a multi-step symmetry-breaking chain $\mathfrak{g} \to \mathfrak{h}_1 \to \dots \to \mathfrak{h}_k$, the individual weight projections compose by matrix multiplication as

$$
P_{\mathfrak{g} \to \mathfrak{h}_k} = P_{\mathfrak{h}_{k-1} \to \mathfrak{h}_k} \cdots P_{\mathfrak{h}_1 \to \mathfrak{h}_2}\, P_{\mathfrak{g} \to \mathfrak{h}_1} \, . \tag{2}
$$

### 3.1 Grand Unified Symmetry-Breaking Cascade

Since `branch_to` on [`Representation`](../reference/lie_algebras.md#mqtools.Representation) (as well as [`decompose_irrep`](../reference/lie_algebras.md#mqtools.decompose_irrep)) returns a [`RepSum`](../reference/lie_algebras.md#mqtools.RepSum) object, we can apply `.branch_to()` repeatedly along a sequence of subalgebras. Let us illustrate this on the grand unified chain $\mathfrak{e}_6 \to \mathfrak{so}(10) \oplus \mathfrak{u}(1) \to \mathfrak{su}(5) \oplus \mathfrak{u}(1)^{\oplus 2} \to \mathfrak{su}(3)_C \oplus \mathfrak{su}(2)_L \oplus \mathfrak{u}(1)^{\oplus 3}$, which preserves the total dimension $27$ at each step.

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

When `target_algebra` is non-maximal or omits $\mathfrak{u}(1)$ factors, `branch_to` searches the subalgebra lattice and composes the intermediate projections `(2)` in a single step. Furthermore, [`plot_branching`](../reference/lie_algebras.md#mqtools.plot_branching) (or `rep.plot_branching([...])`) draws the resulting decomposition tree over multiple stages.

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

We now turn to semisimple algebras that contain repeated identical simple factors $\mathfrak{h} \oplus \mathfrak{h}$. Passing `embedding_type="D"` selects the diagonal subalgebra $\mathfrak{h}_{\text{diag}} \hookrightarrow \mathfrak{h} \oplus \mathfrak{h}$, whose projection matrix sums the Dynkin coordinates of the two factors and gives $(\mathbf{3}, \mathbf{3}) \to \mathbf{6} \oplus \overline{\mathbf{3}}$ for $\mathfrak{su}(3)_{\text{diag}}$.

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

Beyond fixed low-rank tables, [`BranchingEngine`](../reference/lie_algebras.md#mqtools.BranchingEngine) computes Borel--de Siebenthal reductions at arbitrary rank together with parametrized special (`"S"`) classical families. In particular, for tensor-product embeddings $\mathfrak{su}(m) \oplus \mathfrak{su}(n) \subset \mathfrak{su}(mn)$ such as $\mathfrak{su}(5) \oplus \mathfrak{su}(3) \subset \mathfrak{su}(15)$, the adjoint representation branches as $\mathbf{224} \to (\mathbf{24}, \mathbf{8}) \oplus (\mathbf{24}, \mathbf{1}) \oplus (\mathbf{1}, \mathbf{8})$.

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
