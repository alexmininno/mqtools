# Lie Algebra, Dynkin Ordering & Grading Conventions

Computational reproducibility across representation theory, nilpotent orbit geometry, and Hilbert series evaluation requires fixing unambiguous conventions for Cartan matrices, simple-root numbering, Kac marks, and conformal-dimension gradings. This page records the conventions enforced throughout `mqtools`.

---

## 1. Cartan Matrix Normalization

For a simple Lie algebra $\mathfrak{g}$ of rank $r$ with simple roots $\Delta = \{\alpha_1, \dots, \alpha_r\}$ and bilinear form $(\cdot, \cdot)$ normalized so that long roots satisfy $(\alpha_{\text{long}}, \alpha_{\text{long}}) = 2$, the Cartan matrix $A = (A_{ij})_{1 \le i,j \le r}$ is defined in `mqtools` by

$$
A_{ij} = \langle \alpha_i, \alpha_j^\vee \rangle = \frac{2(\alpha_i, \alpha_j)}{(\alpha_j, \alpha_j)}, \qquad \alpha_j^\vee = \frac{2\alpha_j}{(\alpha_j, \alpha_j)}. \tag{1}
$$

Under equation $(1)$, row $i$ of $A$ encodes the expansion of simple root $\alpha_i$ in the basis of fundamental weights $\varpi_1, \dots, \varpi_r$:

$$
\alpha_i = \sum_{j=1}^r A_{ij}\,\varpi_j, \qquad \langle \lambda, \alpha_j^\vee \rangle = \lambda_j \quad \text{for } \lambda = \sum_{j=1}^r \lambda_j\,\varpi_j. \tag{2}
$$

For non-simply-laced algebras ($B_n, C_n, F_4, G_2$), the off-diagonal entry $A_{ij} = -m$ ($m \in \{2, 3\}$) appears in the row of the **long** root $\alpha_i$ and the column of the **short** root $\alpha_j$, because $\|\alpha_i\|^2 / \|\alpha_j\|^2 = m$:

- In $B_n = \mathfrak{so}_{2n+1}$ ($n \ge 3$), $\alpha_{n-1}$ is long and $\alpha_n$ is short, so $A_{n-1,n} = -2$ and $A_{n,n-1} = -1$.
- In $C_n = \mathfrak{usp}_{2n}$ ($n \ge 2$), $\alpha_{n-1}$ is short and $\alpha_n$ is long, so $A_{n-1,n} = -1$ and $A_{n,n-1} = -2$.
- In $G_2$ (Bourbaki convention), $\alpha_1$ is short and $\alpha_2$ is long, so $A = \begin{pmatrix} 2 & -1 \\ -3 & 2 \end{pmatrix}$.

---

## 2. Bourbaki vs. Slansky Dynkin Node Ordering

In high-energy physics literature (following Slansky, *Phys. Rept.* **79**, 1981), the simple-root numbering for the exceptional series $E_6, E_7, E_8$ and the orientation of $G_2$ differ by a permutation of Dynkin nodes from the mathematical convention of Bourbaki (*Groupes et algèbres de Lie*, Ch. IV--VI).

`mqtools` supports both conventions via `convention="bourbaki"` (the default across `RootSpace`, `Representation`, `cartan_matrix`, and `NilpotentOrbit`) and `convention="slansky"`:

| Series | Bourbaki Convention (`convention="bourbaki"`) | Slansky Convention (`convention="slansky"`) | Permutation $\pi: \text{Bourbaki} \mapsto \text{Slansky}$ |
| :--- | :--- | :--- | :--- |
| $A_n, B_n, C_n, D_n, F_4$ | Standard linear / bifurcated chain | Identical to Bourbaki | Identity |
| $G_2$ | $\alpha_1$ short, $\alpha_2$ long ($A_{12} = -1, A_{21} = -3$) | $\alpha_1$ long, $\alpha_2$ short ($A_{12} = -3, A_{21} = -1$) | $(1\ 2)$ |
| $E_6$ | Backbone $(1, 3, 4, 5, 6)$ with trivalent node $4$ and spinor branch node $2$ | Backbone $(1, 2, 3, 4, 5)$ with trivalent node $3$ and adjoint branch node $6$ | $[0, 5, 1, 2, 3, 4]$ (0-indexed) |
| $E_7$ | Backbone $(1, 3, 4, 5, 6, 7)$ with trivalent node $4$ and branch node $2$ | Backbone $(1, 2, 3, 4, 5, 6)$ with trivalent node $4$ and branch node $7$ | $[5, 6, 4, 3, 2, 1, 0]$ (0-indexed) |
| $E_8$ | Backbone $(1, 3, 4, 5, 6, 7, 8)$ with trivalent node $4$ and branch node $2$ | Backbone $(1, 2, 3, 4, 5, 6, 7)$ with trivalent node $5$ and branch node $8$ | $[6, 7, 5, 4, 3, 2, 1, 0]$ (0-indexed) |

You can convert Dynkin weight vectors $\lambda = [a_1, \dots, a_r]$ between the two conventions at any time via `Representation.to_convention("slansky")` or `RootSpace(algebra, convention="slansky")`.

---

## 3. Defining Dimension $N$ vs. Cartan Rank $r$ on `QuiverNode`

A quiver node $v \in V(Q)$ carries both a **Cartan rank** (`node.rank`, denoted $r_v$) and a **defining representation dimension** (`node.N`, denoted $N_v$). Their relationship depends on the Lie algebra family:

| Algebra Token | Lie Algebra $\mathfrak{g}$ | Defining Dimension $N$ | Cartan Rank $r$ | Adjoint Dimension $\dim(\mathfrak{g})$ |
| :--- | :--- | :--- | :--- | :--- |
| `"U"` | $\mathfrak{u}(N)$ | $N$ | $N$ | $N^2$ |
| `"SU"` | $\mathfrak{su}(N)$ | $N$ | $N - 1$ | $N^2 - 1$ |
| `"SO"` ($\epsilon = 0$) | $\mathfrak{so}(2r) = D_r$ | $2r$ | $r$ | $r(2r - 1)$ |
| `"SO"` ($\epsilon = 1$) | $\mathfrak{so}(2r+1) = B_r$ | $2r + 1$ | $r$ | $r(2r + 1)$ |
| `"USp"` | $\mathfrak{usp}(2r) = C_r$ | $2r$ | $r$ | $r(2r + 1)$ |
| `"G2"` | $\mathfrak{g}_2$ | $7$ | $2$ | $14$ |
| `"F4"` | $\mathfrak{f}_4$ | $26$ | $4$ | $52$ |
| `"E6"` | $\mathfrak{e}_6$ | $27$ | $6$ | $78$ |
| `"E7"` | $\mathfrak{e}_7$ | $56$ | $7$ | $133$ |
| `"E8"` | $\mathfrak{e}_8$ | $248$ | $8$ | $248$ |

When constructing nodes via string labels such as `"SO(8)"`, `"SO(7)"`, or `"USp(4)"`, the integer inside parentheses is always the defining dimension $N$ (`node.N = 8, 7, 4`), from which `QuiverNode.from_str` automatically sets `node.rank = 4, 3, 2` and `node.epsilon = 0, 1, 0`. Conversely, when using Cartan tokens `"D4"`, `"B3"`, or `"C2"`, the trailing integer is the Cartan rank $r$.

---

## 4. Kac Marks $a_i$ vs. Dual Kac Comarks $a_i^\vee$ in Affine Quivers

For an untwisted affine Lie algebra $\mathfrak{g}^{(1)}$ with extended Cartan matrix $\tilde{A}_{ij}$ ($i, j \in \{0, 1, \dots, r\}$), the **Kac marks** $a_i$ and **dual Kac comarks** (dual Coxeter labels) $a_i^\vee$ are the coprime positive integer null vectors satisfying

$$
\sum_{j=0}^r \tilde{A}_{ij}\,a_j^\vee = 0, \qquad \sum_{i=0}^r a_i\,\tilde{A}_{ij} = 0, \qquad a_0 = a_0^\vee = 1, \tag{3}
$$

with Coxeter number $h = \sum_{i=0}^r a_i$ and dual Coxeter number $h^\vee = \sum_{i=0}^r a_i^\vee$.

In $3\text{d}\ \mathcal{N}=4$ magnetic quivers, the balance condition on a unitary gauge node $\mathrm{U}(k_i)$ connected by directed non-simply-laced charges $(q_{ij}, q_{ji}) = (|\tilde{A}_{ij}|, |\tilde{A}_{ji}|)$ is

$$
e_i = \sum_{j \neq i} |\tilde{A}_{ij}|\,k_j - 2k_i = -\sum_{j=0}^r \tilde{A}_{ij}\,k_j = 0. \tag{4}
$$

Comparing equations $(3)$ and $(4)$ shows that the gauge ranks $k_i$ of a balanced untwisted affine Dynkin quiver $\mathfrak{g}^{(1)}$ whose Coulomb branch is the minimal nilpotent orbit closure $\overline{\mathcal{O}}_{\min}(\mathfrak{g})$ are given by the **dual Kac comarks** $k_i = a_i^\vee$ (so $\dim_{\mathbb{H}}\mathcal{M}_C(\mathfrak{g}^{(1)}) = \sum_{i=0}^r a_i^\vee - 1 = h^\vee - 1$). Accordingly, `AffineDynkinQuivers` and `affine_dynkin_quiver` assign `node.rank = a_i^\vee`:

- For simply-laced $\mathfrak{g} \in \{A_n, D_n, E_6, E_7, E_8\}$, $a_i = a_i^\vee$.
- For $B_n^{(1)}$, the dual comarks are $[1, 1, 2, \dots, 2, 1]$ with $\sum a_i^\vee = 2n - 1 = h^\vee(\mathfrak{so}_{2n+1})$.
- For $C_n^{(1)}$, the dual comarks are $[1, 1, \dots, 1]$ with $\sum a_i^\vee = n + 1 = h^\vee(\mathfrak{usp}_{2n})$.
- For $F_4^{(1)}$, the dual comarks are $[1, 2, 3, 2, 1]$ with $\sum a_i^\vee = 9 = h^\vee(\mathfrak{f}_4)$.
- For $G_2^{(1)}$, the dual comarks are $[1, 2, 1]$ with $\sum a_i^\vee = 4 = h^\vee(\mathfrak{g}_2)$.

---

## 5. Hilbert Series Grading Conventions (`double_charge`)

In a $3\text{d}\ \mathcal{N}=4$ superconformal field theory, the $\mathrm{SU}(2)_C \times \mathrm{SU}(2)_H$ R-symmetry assigns spin $J_C \in \frac{1}{2}\mathbb{Z}_{\ge 0}$ to Coulomb branch operators (with conformal dimension $\Delta = J_C$) and spin $J_H \in \frac{1}{2}\mathbb{Z}_{\ge 0}$ to Higgs branch operators (with $\Delta = J_H$).

Two grading conventions are common in the literature:

1. **Integer-step conformal dimension grading (`double_charge=False`, default)**:
   The fugacity $t$ grades the conformal dimension $\Delta$ directly:

   $$
   \mathrm{HS}(t) = \sum_{\Delta \in \frac{1}{2}\mathbb{Z}_{\ge 0}} \dim(\mathcal{H}_\Delta)\,t^\Delta. \tag{5}
   $$

   In this default grading, a free hypermultiplet has $\Delta = 1/2$ ($\mathrm{PE}[2t^{1/2}] = (1 - t^{1/2})^{-2}$), while $\mathfrak{g}_F$ moment-map generators (spin-1 currents on $\mathcal{M}_C$ or meson bilinears $Q\tilde{Q}$ on $\mathcal{M}_H$) appear at linear order $t^1$.
2. **Half-spin / R-charge doubling (`double_charge=True`)**:
   Replacing $t \mapsto t^2$ grades operators by $2\Delta = 2J_{C/H} \in \mathbb{Z}_{\ge 0}$:

   $$
   \mathrm{HS}_{\text{doubled}}(t) = \sum_{\Delta \in \frac{1}{2}\mathbb{Z}_{\ge 0}} \dim(\mathcal{H}_\Delta)\,t^{2\Delta}, \tag{6}
   $$

   so that half-hypermultiplets sit at $t^1$ and moment maps sit at $t^2$. Every Hilbert series evaluator in `mqtools` accepts `double_charge=True` to switch from equation $(5)$ to equation $(6)$.
