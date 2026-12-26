# Lie Algebra, Dynkin Ordering & Grading Conventions

We first summarize the Lie-algebraic and $3\text{d}\ \mathcal{N}=4$ grading conventions used in `mqtools`. Comparing Weyl characters, branching decompositions, or monopole Hilbert series against tables in the literature and Mathematica packages such as `LieART` (arXiv:1206.6379, arXiv:1912.10969) or `GroupMath` (arXiv:2011.01764) requires a consistent choice of root normalizations, Dynkin node orderings, and R-charge fugacities.

---

## 1. Cartan Matrix Normalization

Let us consider a simple Lie algebra $\mathfrak{g}$ of rank $r$ with simple roots $\Delta = \{\alpha_1, \dots, \alpha_r\}$ and Cartan matrix

$$
A_{ij} = \langle \alpha_i, \alpha_j^\vee \rangle = \frac{2(\alpha_i, \alpha_j)}{(\alpha_j, \alpha_j)}, \qquad \alpha_j^\vee = \frac{2\alpha_j}{(\alpha_j, \alpha_j)}. \tag{1}
$$

Two normalizations of the inner product $(\cdot, \cdot)$ enter our root-system routines. Under the short-root convention $(\alpha_{\text{short}}, \alpha_{\text{short}}) = 2$, `RootSpace.D_int` and `casimir_invariant` form the symmetrized weight metric $G = A^{-1} D_{\text{int}}$ so that inner products on the weight lattice remain rational with minimal denominators. We adopt the long-root normalization $(\alpha_{\text{long}}, \alpha_{\text{long}}) = 2$ for embedding indices and Coxeter-plane projections. Rescaling by the lacing ratio $r_{\mathfrak{g}} = (\alpha_{\text{long}}, \alpha_{\text{long}})/(\alpha_{\text{short}}, \alpha_{\text{short}}) \in \{1, 2, 3\}$ to $(\alpha_{\text{long}}, \alpha_{\text{long}}) = 2$ fixes the integer Dynkin index of the adjoint representation to $l(\text{adj}) = 2h^\vee(\mathfrak{g})$ for every simple Lie algebra, which is the normalization used by `index_of`. Planar projections in `plot_roots` and `plot_weights` normalize long roots to squared length $2$ on the Coxeter plane in the same way. Both normalizations coincide when $\mathfrak{g}$ is simply laced.

From $(1)$, row $i$ expands $\alpha_i$ in the fundamental weights $\varpi_1, \dots, \varpi_r$ as

$$
\alpha_i = \sum_{j=1}^r A_{ij}\,\varpi_j, \qquad \langle \lambda, \alpha_j^\vee \rangle = \lambda_j \quad \text{for } \lambda = \sum_{j=1}^r \lambda_j\,\varpi_j. \tag{2}
$$

The off-diagonal entry $A_{ij} = -m$ of a non-simply-laced Cartan matrix ($m \in \{2, 3\}$) sits in the row of the long root $\alpha_i$ and the column of the short root $\alpha_j$, since $(1)$ implies $\|\alpha_i\|^2 / \|\alpha_j\|^2 = m$ whenever $\langle \alpha_j, \alpha_i^\vee \rangle = -1$. The orthogonal algebra $B_n = \mathfrak{so}(2n+1)$ ($n \ge 3$) has a long root $\alpha_{n-1}$ adjacent to a short terminal root $\alpha_n$, fixing $A_{n-1,n} = -2$ and $A_{n,n-1} = -1$ in the lower-right block. Those root lengths reverse in $C_n = \mathfrak{usp}(2n)$. For all $n \ge 2$, $\alpha_{n-1}$ is short while $\alpha_n$ is long, so that $A_{n-1,n} = -1$ and $A_{n,n-1} = -2$. We follow the Bourbaki orientation on $G_2$ and $F_4$. In particular, $G_2$ takes $\alpha_1$ short and $\alpha_2$ long with $A = \begin{pmatrix} 2 & -1 \\ -3 & 2 \end{pmatrix}$, whereas $F_4$ places its two long roots at nodes $1, 2$ and its two short roots at nodes $3, 4$.

---

## 2. Bourbaki vs. Slansky Dynkin Node Ordering

`mqtools` orders simple roots according to Bourbaki (*Groupes et algèbres de Lie*, Chapters IV--VI) in `RootSpace` and `Representation`, as well as in all branching and nilpotent-orbit routines, unless `slansky=True` is passed. Particle-physics tables (*Phys. Rept.* **79**, 1981) and `LieART` instead use the Slansky convention, which agrees with Bourbaki on all classical series and on $F_4$. On $G_2$, however, they swap root lengths. For $E_r$ ($r \in \{6, 7, 8\}$), Bourbaki numbers the horizontal chain as $(1, 3, 4, \dots, r)$ with node $2$ attached to node $4$, whereas Slansky numbers the main chain $(1, 2, \dots, r-1)$ and attaches node $r$ to node $3$:

| Series | Bourbaki Convention (`slansky=False`) | Slansky Convention (`slansky=True`) | Index Pullback $P$ ($w_i^{\text{S}} = w_{P[i]}^{\text{B}}$) |
| :--- | :--- | :--- | :--- |
| $A_n, B_n, C_n, D_n, F_4$ | Standard linear / bifurcated chain | Same as Bourbaki | Identity |
| $G_2$ | $\alpha_1$ short, $\alpha_2$ long ($A_{12} = -1, A_{21} = -3$) | $\alpha_1$ long, $\alpha_2$ short ($A_{12} = -3, A_{21} = -1$) | $[1, 0]$ (0-indexed) |
| $E_6$ | Backbone $(1, 3, 4, 5, 6)$ with trivalent node $4$ and branch node $2$ | Backbone $(1, 2, 3, 4, 5)$ with trivalent node $3$ and branch node $6$ | $[0, 2, 3, 4, 5, 1]$ (0-indexed) |
| $E_7$ | Backbone $(1, 3, 4, 5, 6, 7)$ with trivalent node $4$ and branch node $2$ | Backbone $(1, 2, 3, 4, 5, 6)$ with trivalent node $3$ and branch node $7$ | $[0, 2, 3, 4, 5, 6, 1]$ (0-indexed) |
| $E_8$ | Backbone $(1, 3, 4, 5, 6, 7, 8)$ with trivalent node $4$ and branch node $2$ | Backbone $(1, 2, 3, 4, 5, 6, 7)$ with trivalent node $3$ and branch node $8$ | $[0, 2, 3, 4, 5, 6, 7, 1]$ (0-indexed) |

Whenever a highest-weight vector $\lambda = (\lambda_1, \dots, \lambda_r)$ is given in one ordering, `dynkin_bourbaki_to_slansky` and `dynkin_slansky_to_bourbaki` convert its Dynkin labels to the other basis through the pullback $P$. One can also pass `slansky=True` to `irrep` when building representations.

---

## 3. Defining Dimension $N$ vs. Cartan Rank $r$ on `QuiverNode`

Here, $r = \mathrm{rk}(\mathfrak{g})$ denotes the Cartan rank. Each `QuiverNode` records both $r$ (`node.rank`) and the dimension $N$ of its defining representation (`node.N`), as summarized below:

| Algebra Label | Lie Algebra $\mathfrak{g}$ | Defining Dimension $N$ | Cartan Rank $r$ | Adjoint Dimension $\dim(\mathfrak{g})$ |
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

Parenthesized labels in `QuiverNode.from_str` such as `"SO(8)"` or `"USp(2r)"` (with $\mathrm{USp}(2r) \equiv \mathrm{Sp}(r)$) specify the defining dimension $N_v$, fixing both $r_v$ and the parity $\epsilon \in \{0, 1\}$ (where $\mathrm{SO}(1)$ and $\mathrm{SO}(2)$ carry $(r_v, N_v) = (0, 1)$ and $(1, 2)$). Cartan labels such as `"D4"` or `"C2"` instead pass the rank $r_v$ in their trailing integer.

---

## 4. Kac Marks $a_i$ vs. Dual Kac Comarks $a_i^\vee$ in Affine Quivers

For an untwisted affine Lie algebra $\mathfrak{g}^{(1)}$ with generalized Cartan matrix $\tilde{A}_{ij}$ ($i, j \in \{0, 1, \dots, r\}$), the Kac marks $a_i$ and dual comarks $a_i^\vee$ are the coprime null vectors in $\mathbb{Z}_{>0}^{r+1}$ satisfying

$$
\sum_{j=0}^r \tilde{A}_{ij}\,a_j^\vee = 0, \qquad \sum_{i=0}^r a_i\,\tilde{A}_{ij} = 0, \qquad a_0 = a_0^\vee = 1, \tag{3}
$$

where $h = \sum_{i=0}^r a_i$ and $h^\vee = \sum_{i=0}^r a_i^\vee$ denote the Coxeter and dual Coxeter numbers. The balance condition at node $i$ of a $3\text{d}\ \mathcal{N}=4$ quiver of unitary gauge nodes $\mathfrak{u}(k_i)$ coupled with directed charges $(q_{ij}, q_{ji}) = (|\tilde{A}_{ij}|, |\tilde{A}_{ji}|)$ reads

$$
e_i = \sum_{j \neq i} |\tilde{A}_{ij}|\,k_j - 2k_i = -\sum_{j=0}^r \tilde{A}_{ij}\,k_j = 0. \tag{4}
$$

Comparing $(3)$ and $(4)$, we see that an unframed quiver on $\mathfrak{g}^{(1)}$ of unitary nodes with $\gcd_i k_i = 1$ is balanced if and only if its gauge ranks match the dual comarks $k_i = a_i^\vee$. Its Coulomb branch then reproduces the minimal nilpotent orbit closure $\overline{\mathcal{O}}_{\min}(\mathfrak{g})$ of quaternionic dimension $\dim_{\mathbb{H}}\mathcal{M}_C(\mathfrak{g}^{(1)}) = \sum_{i=0}^r a_i^\vee - 1 = h^\vee - 1$ after decoupling the overall $\mathrm{U}(1)$. Both `affine_dynkin_quiver` and `AffineDynkinQuivers` therefore assign `node.rank` equal to $a_i^\vee$ rather than $a_i$. Marks and dual comarks coincide ($a_i = a_i^\vee$) whenever $\mathfrak{g}$ is simply laced. In the non-simply-laced classical series, $B_n^{(1)}$ has dual comarks $[1, 1, 2, \dots, 2, 1]$ summing to $2n - 1 = h^\vee(\mathfrak{so}(2n+1))$, while $C_n^{(1)}$ carries unit comarks $[1, 1, \dots, 1]$ summing to $n + 1 = h^\vee(\mathfrak{usp}(2n))$. The quiver $F_4^{(1)}$ carries dual comarks $[1, 2, 3, 2, 1]$ summing to $9 = h^\vee(\mathfrak{f}_4)$ rather than $h = 12$. Finally, `kac_marks("G2", dual=True)` returns $(1, 1, 2)$ in the Bourbaki ordering $(0, 1, 2)$ ($\alpha_1$ short and $\alpha_2$ long), which appears as $[1, 2, 1]$ along the chain $0 - 2 \Rightarrow 1$ with $\sum_{i=0}^2 a_i^\vee = 4 = h^\vee(\mathfrak{g}_2)$.

---

## 5. Hilbert Series Grading, Fractional Flux Cosets, Baryonic Sectors & Dual Free Sectors

Chiral primary operators on the Coulomb and Higgs branches of a $3\text{d}\ \mathcal{N}=4$ SCFT carry spins $J_C, J_H \in \frac{1}{2}\mathbb{Z}_{\ge 0}$ under $\mathrm{SU}(2)_C \times \mathrm{SU}(2)_H$, with superconformal scaling dimension $\Delta = J_{C/H}$. A bare monopole operator of magnetic flux $\mathbf{m}$ on the Coulomb branch has conformal dimension

$$
\Delta(\mathbf{m}) = -\sum_{\alpha \in \Phi^+(G)} |\alpha(\mathbf{m})| + \frac{1}{2}\sum_{i}\sum_{w \in \mathcal{R}_i} |w(\mathbf{m})|. \tag{5}
$$

Since the root sum from the vector multiplets in $(5)$ is always an integer whereas hypermultiplet weights enter with a prefactor of $\frac{1}{2}$, we have $\Delta(\mathbf{m}) \in \mathbb{Z}_{\ge 0}$ whenever $\sum_{i,w} |w(\mathbf{m})|$ is even. This parity condition holds in balanced ADE quivers and $T_\rho^\sigma[G]$ theories. Half-integer dimensions $\Delta(\mathbf{m}) \in \mathbb{Z} + \frac{1}{2}$ appear instead when matter carries odd charges, as in $\mathrm{SQED}(N_f)$ at odd $N_f$ or ugly quivers with decoupled twisted hypermultiplets at $\Delta = 1/2$.

We weight operators by their conformal dimension $\Delta = J_{C/H}$ under the default setting `double_charge=False`, where the series reads

$$
\mathrm{HS}(t) = \sum_{\Delta \ge 0} \dim(\mathcal{H}_\Delta)\,t^\Delta. \tag{6}
$$

Here, $\mathfrak{g}_F$ moment-map generators (spin-$1$ currents on $\mathcal{M}_C$ or meson bilinears $Q\tilde{Q}$ on $\mathcal{M}_H$) sit at $t^1$, whereas half-hypermultiplets and odd-flux monopoles with half-integer $\Delta$ enter with fractional powers $t^{1/2}, t^{3/2}, \dots$. Setting `double_charge=True` substitutes $t \mapsto t^2$ to weight the chiral ring by integer spin $2\Delta = 2J_{C/H} \in \mathbb{Z}_{\ge 0}$, giving

$$
\mathrm{HS}_{\text{doubled}}(t) = \sum_{\Delta \ge 0} \dim(\mathcal{H}_\Delta)\,t^{2\Delta}, \tag{7}
$$

so that half-hypermultiplets sit at $t^1$ and moment-map operators at $t^2$, keeping every exponent integral even when $\Delta \in \mathbb{Z} + \frac{1}{2}$. Notice that the truncation bound `order=k` always refers to $\Delta \le k$ and therefore expands $(7)$ up to $t^{2k}$.

The option `half_integer` in `coulomb_hs` instead modifies the magnetic lattice without rescaling $t$. Whenever the diagonal center $\mathbb{Z}_2^{\text{diag}}$ of an orthosymplectic quiver acts as the identity on all matter fields, keeping `half_integer=True` implements the quotient $G/\mathbb{Z}_2^{\text{diag}}$ by summing over both the integer coweight lattice $\mathbf{m} \in \Lambda_w^\vee$ and the shifted half-integer cosets $\mathbf{m} \in (\mathbb{Z} + \frac{1}{2})^r$ (together with $\mathrm{SO}/\mathrm{USp}$ mixed-parity sectors when adjacent gauge nodes carry congruent parities; arXiv:2007.04667). We set `half_integer=False` to restrict the monopole sum to integer fluxes $\mathbf{m} \in \mathbb{Z}^r$.

For general cyclic quotients of the center $Z_{\text{quot}} \cong \mathbb{Z}_k$ ($k \ge 2$), `coulomb_hs` extends this coset sum through `cyclic_quotient` and through the node `global_form` labels `"PSU"`, `"SU/Z{d}"` ($d \mid N$), and `"U/Z{k}"` (recorded in `node.cyclic_quotient_order`; arXiv:2203.16550). Solving the Dirac-quantization congruences modulo $k$ on all edges and multi-leg hyperedges (including self-loops) while modding out the $(\bmod\,k)$ image of any decoupled $\mathrm{U}(1)$ kernel determines the admissible fractional cosets $m_{u,a} \in \mathbb{Z} + r_u/k$ (subject to $\sum_{a=1}^{N_u} m_{u,a} = 0$ on $\mathfrak{su}(N_u)$ nodes) that preserve $2\Delta(\mathbf{m}) \in \mathbb{Z}$. One can either declare the global form on each `QuiverNode` or pass `cyclic_quotient` to `coulomb_hs` as an integer $k \ge 2$, a collection of gauge node indices, or a `{u: d_u}` divisor map.

Special-unitary gauge nodes also admit baryonic $\mathrm{U}(1)_B$ grading on both branches. On $\mathcal{M}_C$, passing `baryonic_flux={u: m_B}` to `coulomb_hs` shifts the magnetic sum on an $\mathrm{SU}(N_u)$ node $u$ to the fixed trace sector $\sum_{a=1}^{N_u} m_{u,a} = N_u m_B$ ($m_B \in \mathbb{Z}$), which matches the $z_u^{N_u m_B}$ topological sector of the parent $\mathrm{U}(N_u)$ quiver after stripping the overall $\mathrm{U}(1)$ Casimir factor $(1 - t)$. Passing `baryonic_flux=True` (or a list of $\mathrm{SU}$ node indices) instead sums over all $m_B \in \mathbb{Z}$ weighted by $b_u^{m_B}$. On $\mathcal{M}_H$, `higgs_hs(refined=True)` builds the rational charge space spanned by gauged $\mathrm{U}(N)$ factors and $[\mathrm{U}(M)]$ flavor nodes, and uses reduced row-echelon selection (RREF) to assign a baryonic fugacity `b{u}` to each $\mathrm{SU}(N_u)$ node (or permutation orbit) whose $\mathrm{U}(1)_B$ row increases the rank (in particular on unframed $\mathrm{SU}(N)$ quivers where no flavor box supplies the abelian charge).

Under $3\text{d}$ mirror symmetry, the two decoupled free sectors attached to a `Quiver` swap roles, so that each sector enters only its own branch dimension and Hilbert series. On the one hand, `free_hypers` ($H_{\text{free}}$) and `free_hypers_quotient` parametrize the hypermultiplet cone $\mathbb{C}^{2 H_{\text{free}}} / \Gamma$ of $\mathrm{SU}(2)_H$ doublets on $\mathcal{M}_H$; on the other hand, `free_twisted_hypers` ($H_{\text{twisted}}$) and `free_twisted_hypers_quotient` parametrize the twisted-hypermultiplet cone $\mathbb{C}^{2 H_{\text{twisted}}} / \Gamma'$ of $\mathrm{SU}(2)_C$ doublets on $\mathcal{M}_C$, where $\Gamma$ and $\Gamma'$ are finite abelian subgroups of $\mathrm{USp}(2H)$.
