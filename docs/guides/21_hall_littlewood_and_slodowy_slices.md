# 21. Hall--Littlewood Gluing & Slodowy Slices

Six calculations in the Hall--Littlewood basis are treated in this guide. Rather than summing monopoles node by node along linear legs, we sum over the Weyl chamber of a single group to obtain Coulomb branch Hilbert series and four-dimensional superconformal indices. In Section 1, we define normalized and dual Hall--Littlewood polynomials for $\mathrm{U}(N)$ and $A_r$--$E_8$ ([arXiv:1403.0585](https://arxiv.org/abs/1403.0585)). From these polynomials, we compute Hilbert series of Slodowy slices $\mathcal{S}_{\rho, [\mathbf{n}]}^G$ in Section 2 ([arXiv:1601.04020](https://arxiv.org/abs/1601.04020); [arXiv:2007.04667](https://arxiv.org/abs/2007.04667)) and of $T_\rho^\sigma[G]$ Coulomb branches in Section 3 ([arXiv:1410.1548](https://arxiv.org/abs/1410.1548)), before gluing untwisted and twisted punctures on star quivers and Class $\mathcal{S}$ fixtures in Section 4 ([arXiv:1403.2384](https://arxiv.org/abs/1403.2384); [arXiv:1501.00357](https://arxiv.org/abs/1501.00357); [arXiv:2207.05764](https://arxiv.org/abs/2207.05764)). Let us also consider general quivers. Section 5 collapses $T_\rho[G]$ tails at cut-vertices and glues $[\mathrm{SO}(2N+1)]$ bridges in $D_p(\mathrm{USp}(2N))$ mirrors ([arXiv:2208.11130](https://arxiv.org/abs/2208.11130)), whereas Section 6 refines orthosymplectic and $\mathbb{Z}_2$-wreathed quivers by Cartan fugacities to determine their flavor algebras ([arXiv:2504.03830](https://arxiv.org/abs/2504.03830)).

---

## 1. Hall--Littlewood and Dual Hall--Littlewood Polynomials

Let $G$ be either $\mathrm{U}(N)$ or a simple Lie group of rank $r$ with Weyl group $W_G$ and positive roots $\Delta_+(G)$ together with Cartan fugacities $\mathbf{x} = (x_1, \dots, x_r)$. Here, $[\mathbf{n}]$ denotes a dominant weight of $G$. Following ([arXiv:1403.0585](https://arxiv.org/abs/1403.0585), Section 2 and Appendix A), the dual Hall--Littlewood polynomial $\Psi_G^{[\mathbf{n}]}(\mathbf{x}; t)$ and its normalized counterpart $P_{[\mathbf{n}]}^G(\mathbf{x}; t)$ are defined as

$$
\Psi_G^{[\mathbf{n}]}(\mathbf{x}; t) = \sum_{w \in W_G} \mathbf{x}^{w([\mathbf{n}])} \prod_{\alpha \in \Delta_+(G)} \frac{1 - t\, \mathbf{x}^{-w(\alpha)}}{1 - \mathbf{x}^{-w(\alpha)}} \, , \qquad P_{[\mathbf{n}]}^G(\mathbf{x}; t) = \frac{1}{W_{[\mathbf{n}]}(t)}\, \Psi_G^{[\mathbf{n}]}(\mathbf{x}; t) \, , \tag{1}
$$

where $W_{[\mathbf{n}]}(t) = \sum_{w \in W_{[\mathbf{n}]}} t^{\ell(w)} = \prod_i \frac{1 - t^{d_i(W_{[\mathbf{n}]})}}{1 - t}$ is the Poincaré polynomial of the Weyl stabilizer $W_{[\mathbf{n}]} \subseteq W_G$ with invariant degrees $d_i(W_{[\mathbf{n}]})$.

At $[\mathbf{n}] = [\mathbf{0}]$, the stabilizer coincides with $W_G$ itself, whereas setting $t = 0$ at any weight $[\mathbf{n}]$ recovers the Weyl character $\chi_{[\mathbf{n}]}^G(\mathbf{x})$, so that

$$
\Psi_G^{[\mathbf{0}]}(\mathbf{x}; t) = W_G(t) = \prod_{i=1}^r \frac{1 - t^{d_i(G)}}{1 - t} \, , \qquad P_{[\mathbf{0}]}^G(\mathbf{x}; t) = 1 \, , \qquad P_{[\mathbf{n}]}^G(\mathbf{x}; 0) = \chi_{[\mathbf{n}]}^G(\mathbf{x}) \, . \tag{2}
$$

Summing the Weyl terms in (1) term by term produces $0/0$ removable poles whenever Cartan fugacities collide or specialize to powers of $t^{1/2}$. To eliminate rational denominators, [`mq.hall_littlewood_polynomial`](../reference/hilbert_series.md#mqtools.hall_littlewood_polynomial) and [`mq.dual_hall_littlewood_polynomial`](../reference/hilbert_series.md#mqtools.dual_hall_littlewood_polynomial) factor out the Weyl denominator and straighten the Kostant numerator $\prod_{\alpha \in \Delta_+(G)} (1 - t\, \mathbf{x}^{-\alpha})$ into a linear combination of characters $\chi_{[\boldsymbol{\mu}]}^G(\mathbf{x})$ for every simple algebra $A_r$--$E_8$, while using Macdonald Gelfand--Tsetlin dynamic programming on unitary algebras. When a nilpotent datum $\sigma$ specifies a Levi subgroup $L(\sigma) \subseteq G$ with positive roots $\Delta_+(L(\sigma))$ ([arXiv:1410.1548](https://arxiv.org/abs/1410.1548), Section 2), [`mq.dual_hall_littlewood_polynomial`](../reference/hilbert_series.md#mqtools.dual_hall_littlewood_polynomial) omits the $(1 - t\, \mathbf{x}^{-\alpha})$ factors inside $\Delta_+(L(\sigma))$ to compute the polynomial

$$
\widehat{Q}_{\sigma, G}^{[\mathbf{n}]}(\mathbf{x}; t) = \sum_{w \in W_G / W_{L(\sigma)}} \mathbf{x}^{w([\mathbf{n}])} \left(\prod_{\alpha \in \Delta_+(L(\sigma))} \frac{1}{1 - \mathbf{x}^{-w(\alpha)}}\right) \left(\prod_{\alpha \in \Delta_+(G) \setminus \Delta_+(L(\sigma))} \frac{1 - t\, \mathbf{x}^{-w(\alpha)}}{1 - \mathbf{x}^{-w(\alpha)}}\right) \, , \tag{3}
$$

which reduces to $\Psi_G^{[\mathbf{n}]}(\mathbf{x}; t)$ when $\sigma$ is trivial. Both functions accept `basis="orthogonal"` (including half-integer spinor weights on $B_r$ and $D_r$) or `basis="dynkin"` (with `slansky=False` for Bourbaki numbering and `slansky=True` for Slansky numbering). Let us check these identities on $\mathrm{U}(2)$, $G_2$, $\mathrm{SU}(3)$, and $D_4$.

!!! note "Conformal-Dimension Grading (`double_charge`)"
    By default (`double_charge=False`), `mqtools` grades Coulomb branch operators of conformal dimension $\Delta$ as $t^\Delta$, so the Hall--Littlewood parameter $t_{\mathrm{HL}} = \tau^2$ equals $t$ (with $\tau = t^{1/2}$). Passing `double_charge=True` rescales $\tau \mapsto t$ and maps $t_{\mathrm{HL}} \mapsto t^2$.

```python
import sympy as sp
import mqtools as mq

x1, x2 = sp.symbols("x1 x2", positive=True)
p_u2 = mq.hall_littlewood_polynomial(
    "U(2)", [2, 0], fugacities=[x1, x2], order=2
)
psi_g2 = mq.dual_hall_littlewood_polynomial(
    "G2", [0, 0], basis="dynkin", order=6
)
p_g2_0 = mq.hall_littlewood_polynomial(
    "G2", [1, 0], basis="dynkin", order=0, refined=False
)
p_su3 = mq.hall_littlewood_polynomial(
    "SU(3)", [1, 1], basis="dynkin", order=3, refined=False
)
p_su3_dc = mq.hall_littlewood_polynomial(
    "SU(3)",
    [1, 1],
    basis="dynkin",
    order=6,
    double_charge=True,
    refined=False,
)
half = sp.Rational(1, 2)
p_d4_orth = mq.hall_littlewood_polynomial(
    "D4", [half, half, half, half], basis="orthogonal", order=2, refined=False
)
p_d4_dyn = mq.hall_littlewood_polynomial(
    "D4", [0, 0, 0, 1], basis="dynkin", order=2, refined=False
)
print("P_[2,0]^U(2):", p_u2)
print("Psi_[0,0]^G2:", psi_g2, "| P_[1,0]^G2(t=0):", p_g2_0)
print("P_[1,1]^SU(3):", p_su3, "| double_charge:", p_su3_dc)
print("D4 spinor orth vs dynkin:", p_d4_orth, "==", p_d4_dyn)
```

```text
P_[2,0]^U(2): x1**2 + x1*x2 + x2**2 - x1*x2*t
Psi_[0,0]^G2: 1 + 2*t + 2*t**2 + 2*t**3 + 2*t**4 + 2*t**5 + t**6 | P_[1,0]^G2(t=0): 7
P_[1,1]^SU(3): 8 - t - t**2 | double_charge: 8 - t**2 - t**4
D4 spinor orth vs dynkin: 8 == 8
```

---

## 2. Transverse and Resolved Slodowy Slices

Consider now a nilpotent orbit $\mathcal{O}_\rho \subset \mathfrak{g}$ specified by a partition or Bala--Carter label $\rho$, with weighted Dynkin vector $\mathbf{d}_\rho \in \{0, 1, 2\}^r$ and Jacobson--Morozov $\mathfrak{sl}_2$-triple $(E, H, F)$. Inside the nilpotent cone $\mathcal{N}_G \subset \mathfrak{g}$, the Slodowy slice $\mathcal{S}_{\mathcal{N}, \rho}^G = (E + \ker\mathrm{ad}_F) \cap \mathcal{N}_G$ meets $\mathcal{O}_\rho$ transversely and carries an action of the commutant $G_\rho \subset G$ of the $\mathfrak{sl}_2$-triple. Under $\mathfrak{su}(2) \oplus \mathfrak{g}_\rho \subset \mathfrak{g}$, the adjoint representation branches with fugacity map $\mathbf{x} \mapsto \mathbf{a}_\rho(t^{1/2}, \mathbf{y})$ as

$$
\chi_{\mathrm{adj}}^G(\mathbf{x}) = \sum_{n \ge 0,\, \mathbf{m}} a_{n, \mathbf{m}}\, \chi_{[n]}^{\mathrm{SU}(2)}(t^{1/2})\, \chi_{\mathbf{m}}^{G_\rho}(\mathbf{y}) \, , \tag{4}
$$

where $\mathbf{y} = (y_1, \dots, y_{\mathrm{rk}(G_\rho)})$ are Cartan fugacities of $G_\rho$ and $a_{n, \mathbf{m}} \in \mathbb{Z}_{\ge 0}$ are the branching multiplicities ([arXiv:1601.04020](https://arxiv.org/abs/1601.04020), Section 2; [arXiv:2007.04667](https://arxiv.org/abs/2007.04667), Appendix A).

Replacing each $\mathrm{SU}(2)$ spin-$n/2$ multiplet by its generator at conformal dimension $1 + n/2$ and quotienting by the $r$ Casimir invariants of $G$ gives the Hilbert series

$$
\mathrm{HS}\!\left[\mathcal{S}_{\mathcal{N}, \rho}^G\right](\mathbf{y}; t) = \left(\prod_{i=1}^r \bigl(1 - t^{d_i(G)}\bigr)\right) K_\rho^G(\mathbf{y}; t) \, , \qquad K_\rho^G(\mathbf{y}; t) = \mathrm{PE}\!\left[\sum_{n \ge 0,\, \mathbf{m}} a_{n, \mathbf{m}}\, \chi_{\mathbf{m}}^{G_\rho}(\mathbf{y})\, t^{1 + n/2}\right] \, . \tag{5}
$$

Rather than relying on branching tables, [`mq.slodowy_slice_hs`](../reference/hilbert_series.md#mqtools.slodowy_slice_hs) constructs the exponent $[(t - 1)\chi_{\mathrm{adj}}^G(\mathbf{a}_\rho(t^{1/2}, \mathbf{y}))]_{t > 0} + r\, t$ in $O(\lvert\Delta_+(G)\rvert)$ steps by pairing the grading $\langle \alpha, \mathbf{d}_\rho \rangle$ of each root $\alpha \in \Delta_+(G)$ with a Bala--Carter projection onto the Cartan subalgebra of $G_\rho$. No $0/0$ cancellations arise. In particular, exceptional slices such as $G_2(a_1) \cong \mathbb{C}^2 / S_3$ with rational form $(1 - t^6)/((1 - t^2)^2(1 - t^3))$ and the Kleinian surface $E_6(a_1) \cong \mathbb{C}^2 / \widehat{E}_6$ are handled on the same footing as classical orbits ([arXiv:1601.04020](https://arxiv.org/abs/1601.04020)). On $\mathfrak{so}(4m)$ ($D_{2m}$), very-even partitions split into two orbits distinguished by `spinor="I"` or `spinor="II"`, which on $D_4$ agree with $[3, 1^5]$ by triality ([arXiv:1807.02521](https://arxiv.org/abs/1807.02521)).

Turning on a magnetic flux $[\mathbf{n}]$ (in `basis="dynkin"` by default, or `basis="orthogonal"`) produces the resolved slice $\mathcal{S}_{\rho, [\mathbf{n}]}^G$, whose Hilbert series matches the Coulomb branch of the Langlands-dual theory $T_\rho[G^\vee]$ at flux $[\mathbf{n}]$ ([arXiv:2007.04667](https://arxiv.org/abs/2007.04667), Appendix A) through

$$
\mathrm{HS}\!\left[\mathcal{S}_{\rho, [\mathbf{n}]}^G\right](\mathbf{y}; t) = t^{\frac{1}{2}\delta([\mathbf{n}])}\, (1 - t)^r\, K_\rho^G(\mathbf{y}; t)\, \Psi_G^{[\mathbf{n}]}\!\bigl(\mathbf{a}_\rho(t^{1/2}, \mathbf{y}); t\bigr) = \mathrm{HS}\!\left[T_\rho[G^\vee] \;\middle|\; [\mathbf{n}]\right](\mathbf{y}; t) \, , \tag{6}
$$

with Cartan matrix $A_G$ and degree shift $\delta([\mathbf{n}]) = 2\, [\mathbf{n}] \cdot A_G^{-1} \mathbf{1}$.

```python
import mqtools as mq

s_g2_a1 = mq.slodowy_slice_hs("G2", "G2(a1)", order=6, refined=False)
s_g2_min = mq.slodowy_slice_hs("G2", "A1", order=3, refined=True)
s_d4_i = mq.slodowy_slice_hs(
    "D4", [2, 2, 2, 2], spinor="I", order=2, refined=True
)
s_d4_vec = mq.slodowy_slice_hs("D4", [3, 1, 1, 1, 1, 1], order=2, refined=True)
s_b2_flux = mq.slodowy_slice_hs(
    "B2",
    [3, 1, 1],
    background_flux=[1, 0],
    basis="orthogonal",
    order=3,
    refined=False,
)
t_usp4_flux = mq.t_rho_sigma_coulomb_hs(
    "USp(4)",
    [3, 1, 1],
    [1, 1, 1, 1],
    background_flux=[1, 0],
    basis="orthogonal",
    order=3,
    refined=False,
)
print("G2(a1) slice:", s_g2_a1)
print(
    "G2 minimal A1:",
    s_g2_min.unrefine(),
    "| commutant:",
    s_g2_min.identify_algebra().algebra,
)
print(
    "D4 [2^4]^I:",
    s_d4_i.unrefine(),
    "| sym:",
    s_d4_i.identify_algebra().algebra,
    "| triality match:",
    s_d4_i.unrefine() == s_d4_vec.unrefine(),
)
print(
    "Resolved B2 [3,1^2] flux [1,0]:",
    s_b2_flux,
    "| T_[3,1^2][USp(4)] match:",
    s_b2_flux.expr == t_usp4_flux.expr,
)
```

```text
G2(a1) slice: 1 + 2*t**2 + t**3 + 3*t**4 + 2*t**5 + 4*t**6
G2 minimal A1: 1 + 3*t + 4*t**(3/2) + 6*t**2 + 12*t**(5/2) + 20*t**3 | commutant: A1
D4 [2^4]^I: 1 + 10*t + 60*t**2 | sym: B2 | triality match: True
Resolved B2 [3,1^2] flux [1,0]: t + 3*t**2 + 3*t**3 | T_[3,1^2][USp(4)] match: True
```

---

## 3. Generalized $T_\rho^\sigma[G]$ Coulomb Branches

Let us turn to quiver theories $T_\rho^\sigma[G^\vee]$ labeled by a flavor group $G_{\text{label}} = G^\vee$, a nilpotent orbit $\rho$ of $G = G_{\text{label}}^\vee$, and a partition $\sigma$ of $G^\vee$ satisfying $\rho < \sigma^\vee$ ([arXiv:1403.0585](https://arxiv.org/abs/1403.0585), Section 4; [arXiv:1410.1548](https://arxiv.org/abs/1410.1548), Sections 2--3). Geometrically, $\mathcal{M}_C(T_\rho^\sigma[G^\vee]) = \mathcal{S}_\rho \cap \overline{\mathcal{O}}_{\sigma^\vee} \subset \mathfrak{g}$. Whenever $\overline{\mathcal{O}}_{\sigma^\vee}$ is the degree-$1$ image of Hesselink--Namikawa induction from a Levi subgroup $L(\sigma) \subseteq G$, [`mq.t_rho_sigma_coulomb_hs`](../reference/hilbert_series.md#mqtools.t_rho_sigma_coulomb_hs) computes the Coulomb branch Hilbert series at a magnetic flux $\mathbf{n}$ invariant under $W_{L(\sigma)}$ as

$$
\mathrm{HS}\!\left[\mathcal{M}_C\bigl(T_\rho^\sigma[G^\vee]\bigr) \;\middle|\; \mathbf{n}\right](\mathbf{y}; t) = t^{\frac{1}{2}p_\sigma(\mathbf{n})}\, (1 - t)^r\, K_\rho^G(\mathbf{y}; t)\, \widehat{Q}_{\sigma, G}^{[\mathbf{n}]}\!\bigl(\mathbf{a}_\rho(t^{1/2}, \mathbf{y}); t\bigr) \, , \tag{7}
$$

where $\widehat{Q}_{\sigma, G}^{[\mathbf{n}]}$ is the polynomial (3) and $p_\sigma(\mathbf{n})$ is the degree shift.

For unitary families (`"U(N)"` and `"SU(N)"`) with fluxes $(n_1, \dots, n_\ell)$ constant on the parts $(\sigma_1, \dots, \sigma_\ell)$, this shift equals $p_\sigma(\mathbf{n}) = \sum_{a < b} \sigma_b (n_a - n_b)$. On orthosymplectic families (`"SO(2N+1)"`, `"USp(2N)"`, and `"SO(2N)"`), `t_rho_sigma_coulomb_hs` pairs equal parts of $\sigma$ into signed blocks $(\pm m_a, k_a)$ and sums $\sum_a c_{\text{diag}}(k_a)\lvert m_a\rvert + \frac{1}{2}\sum_{a < b}\min(k_a, k_b)\lvert \nu_a + \nu_b\rvert$ (with $c_{\text{diag}}(k) = \lfloor (k + 1)/2\rfloor$ for $C_r$ and $\lfloor k/2\rfloor$ for $B_r, D_r$), matching and correcting the flux sectors of ([arXiv:1410.1548](https://arxiv.org/abs/1410.1548), Tables 11 and 13).

Not every orthosymplectic $T_\rho^\sigma[G^\vee]$ Coulomb branch is given by a single polynomial $\widehat{Q}_{\sigma, G}$. Five regimes fall outside (7). First, twisted `"USp'(2N)"` heads and orbits whose Hesselink--Namikawa cover has degree above one (or no Richardson Levi, as for $\sigma = [5, 3]$ in $\mathrm{SO}(8)$) lack a single Levi factor. Second, Variant I (`ortho_global_form="O+"`) includes non-normal closures such as $\sigma = [3, 2, 2, 1]$ in $\mathrm{SO}(8)$ and symplectic quivers with an empty first node such as $\sigma = [3, 3]$ in $\mathrm{USp}(6)$, while `"O+"` and `"SO"` also separate on $\sigma = [5, 1, 1]$ in $\mathrm{SO}(7)$. At zero `background_flux`, `t_rho_sigma_coulomb_hs` handles all five cases by computing the Higgs branch series of the mirror quiver $T_\sigma^\rho[G]$ through [`mq.hilbert_series_higgs_branch`](../reference/hilbert_series.md#mqtools.hilbert_series_higgs_branch). Requesting a non-zero `background_flux` in these regimes raises a `ValueError`. We compare both paths below.

```python
import sympy as sp
import mqtools as mq

tsu4 = mq.t_rho_sigma_coulomb_hs(
    "SU(4)", [1, 1, 1, 1], [2, 2], order=3, refined=False
)
usp6_m1 = mq.t_rho_sigma_coulomb_hs(
    "USp(6)",
    [1] * 7,
    [4, 1, 1],
    background_flux=[1, 0, 0],
    order=sp.Rational(5, 2),
    refined=False,
)
so8_nr = mq.t_rho_sigma_coulomb_hs(
    "SO(8)", [1] * 8, [5, 3], order=2, refined=False, warn=False
)
uspp4 = mq.t_rho_sigma_coulomb_hs(
    "USp'(4)", [1] * 4, [1] * 4, order=2, refined=False, warn=False
)
so7_v1 = mq.t_rho_sigma_coulomb_hs(
    "SO(7)",
    [1] * 6,
    [5, 1, 1],
    ortho_global_form="O+",
    order=2,
    refined=False,
    warn=False,
)
so7_v2 = mq.t_rho_sigma_coulomb_hs(
    "SO(7)",
    [1] * 7,
    [5, 1, 1],
    ortho_global_form="SO",
    order=2,
    refined=False,
    warn=False,
)
print("T^[2,2][SU(4)]:", tsu4)
print("T^[4,1^2][USp(6)] flux [1,0,0]:", usp6_m1)
print("SO(8) [5,3] mirror:", so8_nr, "| USp'(4):", uspp4)
print("SO(7) [5,1^2] O+ vs SO:", so7_v1, "|", so7_v2)
```

```text
T^[2,2][SU(4)]: 1 + 15*t + 104*t**2 + 475*t**3
T^[4,1^2][USp(6)] flux [1,0,0]: 7*t**(3/2) + 105*t**(5/2)
SO(8) [5,3] mirror: 1 + 28*t + 300*t**2 | USp'(4): 1 + 10*t + 54*t**2
SO(7) [5,1^2] O+ vs SO: 1 + 21*t + 216*t**2 | 1 + 35*t + 405*t**2
```

---

## 4. Star-Quiver Gluing and Four-Dimensional Class $\mathcal{S}$ Hall--Littlewood Indices

When $k$ legs $T_{\rho_i}[G_i^\vee]$ are gauged together onto a central group $J$ of genus $g$ (having $g$ adjoint hypermultiplets on $J$), the Coulomb branch Hilbert series of the star quiver $\mathsf{Q}$ sums resolved Slodowy slices over the weight lattice of the Langlands dual $G = J^\vee$ ([arXiv:1403.0585](https://arxiv.org/abs/1403.0585), Section 5; [arXiv:2007.04667](https://arxiv.org/abs/2007.04667), Appendix A). Each leg $i$ carries a folding matrix $T_i : \Lambda_w^+(G) \to \Lambda_w^+(G_i)$ ($T_i = I$ on untwisted legs), so that [`mq.hilbert_series_star_quiver`](../reference/hilbert_series.md#mqtools.hilbert_series_star_quiver) computes

$$
\mathrm{HS}\!\left[\mathcal{M}_C(\mathsf{Q})\right](\mathbf{y}; t) = \sum_{[\mathbf{n}] \in \Gamma_G^+} P_J(t; [\mathbf{n}])\, t^{(1 - g)\delta_G([\mathbf{n}]) + \Delta_{\text{extra}}([\mathbf{n}])} \prod_{i=1}^k t^{-\frac{1}{2}\delta_{G_i}(T_i[\mathbf{n}])}\, \mathrm{HS}\!\left[\mathcal{S}_{\rho_i, T_i[\mathbf{n}]}^{G_i}\right](\mathbf{y}_i; t) \, , \tag{8}
$$

where $\Gamma_G^+ \subseteq \Lambda_w^+(G)$ is the sublattice selected by `central_global_form` and `central_quotient` (or `baryonic_flux`), while $\Delta_{\text{extra}}([\mathbf{n}])$ accounts for `extra_fundamentals` and `central_antisymmetrics` together with `free_twisted_hypers` ([arXiv:2207.05764](https://arxiv.org/abs/2207.05764)).

On a Class $\mathcal{S}$ theory of simply-laced type $J \in \{A_r, D_r, E_6, E_7, E_8\}$ on a genus-$g$ Riemann surface with $k$ punctures (including an even number $n_{\text{tw}}$ of twisted punctures with dual group $G = (J^o)^\vee$ and folding $T_J : \Lambda_w^+(G) \to \Lambda_w^+(J)$), [`mq.class_s_hl_index`](../reference/hilbert_series.md#mqtools.class_s_hl_index) computes the Hall--Littlewood index in two-dimensional TQFT ([arXiv:1403.2384](https://arxiv.org/abs/1403.2384); [arXiv:1501.00357](https://arxiv.org/abs/1501.00357)). Both sums (8) and `class_s_hl_index` converge if and only if every component of the selection vector $\omega(\mathsf{Q})$ is positive, namely

$$
\omega(\mathsf{Q}) = (2g - 2)\, T_J^{\mathsf{T}}\boldsymbol{\omega}_{\mathrm{reg}}^J + \sum_{i=1}^k T_i^{\mathsf{T}}\!\left(\boldsymbol{\omega}_{\mathrm{reg}}^{G_i} - \boldsymbol{\omega}_{\rho_i}\right) > \mathbf{0} \, , \tag{9}
$$

where $T_J = I$ on star quivers in three dimensions ($J \leftrightarrow G$) and $\boldsymbol{\omega}_\rho = A_{G_i}^{-1}\mathbf{d}_\rho$. Because $[\mathbf{n}] \cdot \omega(\mathsf{Q}) > 0$ for every non-zero $[\mathbf{n}]$, (9) truncates the sum at conformal dimension `order` to a finite simplex; whenever $\min\omega(\mathsf{Q}) \le 0$, both routines raise a `ValueError` rejecting the bad quiver or divergent surface.

Outer-automorphism twists fold Bourbaki Dynkin labels according to root-length duality on $G = (J^o)^\vee$:

| Parent $J$ & 3d Central Node | HL Dual $G$ | Bourbaki Dynkin Folding $T_i : [\mathbf{n}]_G \mapsto [\mathbf{n}']_J$ |
| :--- | :---: | :--- |
| Twisted $A_{2r-1}$, central $\mathrm{USp}(2r)$ | $B_r$ | $[n_1, \dots, n_r] \mapsto [n_1, \dots, n_{r-1}, n_r, n_{r-1}, \dots, n_1]$ |
| Twisted $D_N$, central $\mathrm{SO}(2N-1)$ | $C_{N-1}$ | $[n_1, \dots, n_{N-1}] \mapsto [n_1, \dots, n_{N-2}, n_{N-1}, n_{N-1}]$ |
| Twisted $A_{2n}$, central $\mathrm{USp}(2n)$ | $C_n$ | $[n_1, \dots, n_n] \mapsto [n_1, \dots, n_n, n_n, \dots, n_1]$ |
| Twisted $E_6$, central $F_4$ | $F_4$ | $[f_1, f_2, f_3, f_4] \mapsto [f_1, f_4, f_2, f_3, f_2, f_1]$ |
| Triality-twisted $D_4$, central $G_2$ | $G_2$ | $[g_1, g_2] \mapsto [g_2, g_1, g_2, g_2]$ |

Let us check untwisted $E_6$ star and Class $\mathcal{S}$ fixtures, the four-way equivalence between twisted $A_3 \to B_2$ and twisted $D_4 \to C_3$ ([arXiv:1403.2384](https://arxiv.org/abs/1403.2384), Section 3.1), twisted $E_6 \to F_4$ Fixture `#99` ([arXiv:1501.00357](https://arxiv.org/abs/1501.00357), Section 4.2), triality-twisted $D_4 \to G_2$, and central matter dressings on a twisted $A_4$ mirror ([arXiv:2207.05764](https://arxiv.org/abs/2207.05764)).

```python
import mqtools as mq

e6_star = mq.hilbert_series_star_quiver(
    "SU(3)", [[1, 1, 1]] * 3, order=2, refined=True
)
e6_cs = mq.class_s_hl_index(
    "E6", ["0", "A2+A1", "E6(a1)"], order=1, refined=False
)
a3_3d = mq.hilbert_series_star_quiver(
    "USp(4)",
    [("B2", [1] * 5), ("B2", [1] * 5), ("A3", [2, 2])],
    order=3,
    refined=False,
)
d4_4d = mq.class_s_hl_index(
    "D4",
    [("C3", [2, 2, 2]), ("C3", [2, 2, 2]), ("D4", [3, 3, 1, 1])],
    order=3,
    refined=False,
)
f4_99 = mq.class_s_hl_index(
    "E6", ["F4(a3)_t", "0_t", "E6(a1)"], order=2, refined=False
)
g2_3d = mq.hilbert_series_star_quiver(
    "G2",
    [("G2", "0"), ("G2", "G2(a1)"), ("D4", [3, 3, 1, 1])],
    order=2,
    refined=False,
)
a4_dr = mq.hilbert_series_star_quiver(
    "USp(4)",
    [("USp'(4)", [1] * 4), ("USp'(4)", [1] * 4), ("A4", [3, 2])],
    extra_fundamentals=1,
    central_antisymmetrics=1,
    order=2,
    refined=False,
)
print(
    "E6 star:",
    e6_star.unrefine(),
    "| sym:",
    e6_star.identify_algebra().algebra,
)
print("Untwisted E6 Class S:", e6_cs)
print(
    "Twisted A3->B2 vs D4->C3:",
    a3_3d,
    "| match:",
    a3_3d.expr == d4_4d.expr,
)
print("Twisted E6->F4 #99:", f4_99, "| D4->G2:", g2_3d)
print("Twisted A4 dressed USp(4):", a4_dr)
```

```text
E6 star: 1 + 78*t + 2430*t**2 | sym: E6
Untwisted E6 Class S: 1 + 54*t**(1/2) + 1733*t
Twisted A3->B2 vs D4->C3: 1 + 39*t + 878*t**2 + 13396*t**3 | match: True
Twisted E6->F4 #99: 1 + 234*t + 25542*t**2 | D4->G2: 1 + 16*t + 158*t**2
Twisted A4 dressed USp(4): 1 + 21*t + 2*t**(3/2) + 231*t**2
```

---

## 5. Automatic $T_\rho[G]$ Tail Collapse and $[\mathrm{SO}(2N+1)]$-Bridge Gluing

On any [`Quiver`](../reference/quiver.md#mqtools.Quiver), [`Quiver.coulomb_hs`](../reference/quiver.md#mqtools.Quiver.coulomb_hs) (together with [`Quiver.wreathed_hs`](../reference/quiver.md#mqtools.Quiver.wreathed_hs)) accepts `method="auto"` or `"monopole"` as well as `"hall_littlewood"`, while [`Quiver.hall_littlewood_hs`](../reference/quiver.md#mqtools.Quiver.hall_littlewood_hs) selects `method="hall_littlewood"`. In Mode A, `mqtools` chooses a cut-vertex $v_{\text{cv}}$ (with [`mq.get_best_cut_vertex`](../reference/hilbert_series.md#mqtools.get_best_cut_vertex) breaking ties toward hubs carrying collapsible legs) and inspects every branch attached to $v_{\text{cv}}$. Any branch isomorphic to a $T_\rho[G]$ tail is replaced by its table $\mathrm{HS}[T_\rho[G] \mid \mathbf{n}](\mathbf{y}; t)$ indexed by the flux $\mathbf{n}$ of $v_{\text{cv}}$, whether all branches collapse (as on $E_6^{(1)}$ and Sicilian $T_N$ stars) or only a subset of legs are $T_\rho[G]$ tails while remaining branches such as `(2) - [2]` are summed by the monopole engine. Under diagram wreathing by $\Gamma \subseteq \mathrm{Aut}(Q)$, Pólya cycle folding computes one table of resolved slices per $\Gamma$-orbit of $T_\rho[G]$ legs at rescaled variables $(\mathbf{y}^\ell, t^\ell)$ for each cycle length $\ell$.

Here, `method="monopole"` forces lattice summation on all gauge nodes. By contrast, `method="hall_littlewood"` collapses every recognized $T_\rho[G]$ branch, while `method="auto"` (the default) activates collapse whenever a tail is bad or carries orthosymplectic refinement, or whenever interior ranks are large enough to shrink the lattice sum.

Mode B handles bad $T_\rho[\mathrm{SO}(2N+1)]$ tails whose $\mathrm{USp}$ nodes have negative excess, causing the monopole formula to diverge. Standalone chains such as $T[\mathrm{SO}(5)]$ and $T[\mathrm{SO}(7)]$ are routed to the dual $C_N$ slice (5). In the mirrors of $D_p(\mathrm{USp}(2N))$ Argyres--Douglas theories ([arXiv:2208.11130](https://arxiv.org/abs/2208.11130), Section 3.2.1, Equations (3.31)--(3.33)) and their partially closed $[2N - 2, 2]$ punctures ([arXiv:2208.11130](https://arxiv.org/abs/2208.11130), Section 3.3.2, Equation (3.40)), a bad $T_\rho[\mathrm{SO}(2N+1)]$ tail ends on a $\mathrm{USp}(2N)$ node coupled both to a flavor bridge $[\mathrm{SO}(2M+1)]$ (such as $[\mathrm{SO}(1)]$) and to a unitary subgraph $Q_{\text{ext}}$. Treating the coupled unitary nodes and the bridge as a flux $(\mathbf{m}_{\text{ext}}, \mathbf{0})$ for the $\mathrm{SO}(2N+1)$ flavor group of $T_\rho[\mathrm{SO}(2N+1)]$, the Coulomb branch Hilbert series reads

$$
\mathrm{HS}\!\left[\mathcal{M}_C(Q_{\text{bridge}})\right](\mathbf{z}, \mathbf{x}; t) = \sum_{\mathbf{m}_{\text{ext}} \in \Gamma_{\text{ext}}^+} P_{\text{ext}}(t; \mathbf{m}_{\text{ext}})\, \mathbf{z}^{\mathbf{m}_{\text{ext}}}\, t^{\Delta_{\text{ext}}(\mathbf{m}_{\text{ext}})}\, \mathrm{HS}\!\left[T_\rho[\mathrm{SO}(2N+1)] \;\middle|\; (\mathbf{m}_{\text{ext}}, \mathbf{0})\right](\mathbf{x}; t) \, , \tag{10}
$$

where $\mathbf{z}$ are the topological fugacities of $Q_{\text{ext}}$ and $\mathbf{x}$ are the $C_N$ commutant fugacities of the tail. Let us verify Mode A and Mode B below.

```python
import mqtools as mq

q_t4 = mq.star_quiver([[1] * 4] * 3)
hs_t4 = q_t4.hall_littlewood_hs(order=2, refined=True)
q_asym = mq.Quiver(
    [
        "U(4)",
        "U(3)",
        "U(2)",
        "U(1)",
        "U(3)",
        "U(2)",
        "U(1)",
        "U(2)",
        "[2]",
    ],
    [(0, 1), (1, 2), (2, 3), (0, 4), (4, 5), (5, 6), (0, 7), (7, 8)],
)
hs_asym = q_asym.coulomb_hs(order=2, refined=True, method="auto")
hs_asym_wr = q_asym.wreathed_hs("Z2", order=2, refined=True, method="auto")
q_tso5 = mq.t_so_odd([1] * 4)
hs_tso5 = q_tso5.coulomb_hs(order=2, refined=True)
q_d3 = mq.Quiver(
    ["SO(1)", "USp(2)", "[SO(1)]", "U(1)", "[2]"],
    [(0, 1), (1, 2), (1, 3), (3, 4)],
)
hs_d3 = q_d3.coulomb_hs(order=3, refined=True)
q_d5 = mq.Quiver(
    ["SO(1)", "USp(2)", "SO(3)", "USp(4)", "[SO(1)]", "U(1)", "[2]"],
    [(0, 1), (1, 2), (2, 3), (3, 4), (3, 5, 2), (5, 6)],
)
hs_d5 = q_d5.coulomb_hs(order=3, refined=True)
print(
    "Sicilian T4:",
    hs_t4.unrefine(),
    "| sym:",
    hs_t4.identify_algebra().algebra,
)
print(
    "Partial HL U(4) star:",
    hs_asym.unrefine(),
    "| sym:",
    hs_asym.identify_algebra().algebra,
    "| Z2:",
    hs_asym_wr.identify_algebra().algebra,
)
print(
    "Bad T[SO(5)]:",
    hs_tso5.unrefine(),
    "| sym:",
    hs_tso5.identify_algebra().algebra,
)
print(
    "D3(USp(2)) mirror:",
    hs_d3.unrefine(),
    "| sym:",
    hs_d3.identify_algebra().algebra,
)
print(
    "D5(USp(4)) mirror:",
    hs_d5.unrefine(),
    "| sym:",
    hs_d5.identify_algebra().algebra,
)
```

```text
Sicilian T4: 1 + 45*t + 128*t**(3/2) + 1249*t**2 | sym: A3 + A3 + A3
Partial HL U(4) star: 1 + 64*t + 2159*t**2 | sym: A7 + U1 | Z2: C4 + U1
Bad T[SO(5)]: 1 + 10*t + 54*t**2 | sym: B2
D3(USp(2)) mirror: 1 + 4*t + 4*t**(3/2) + 9*t**2 + 12*t**(5/2) + 22*t**3 | sym: A1 + U1
D5(USp(4)) mirror: 1 + 11*t + 65*t**2 + 285*t**3 | sym: B2 + U1
```

---

## 6. Continuous Hall--Littlewood Refinement and Global Symmetries of Orthosymplectic Quivers

In the monopole formula (`method="monopole"`), unframed orthosymplectic quivers lack topological $\mathrm{U}(1)_J$ fugacities and carry only the $\mathbb{Z}_2$ parity fugacity $w$ ($w^2 = 1$). Passing `refined="w"` preserves this $w$-only grading under all methods, whereas passing `refined=True` (with `method="auto"` or `"hall_littlewood"`) injects Cartan fugacities `x{head}` (or `x{head}_1, ..., x{head}_r`, labeled by the head node of each collapsed leg adjacent to the cut-vertex) on every recognized orthosymplectic $T_\rho[G]$ tail together with $w$. At $t^1$, the hybrid $(\mathbf{x}, w)$ coefficient splits into $w$-even and $w$-odd characters according to

$$
\left.\mathrm{HS}\!\left[\mathcal{M}_C(Q)\right](\mathbf{x}, w; t)\right|_{t^1} = \chi_+(\mathbf{x}) + w\, \chi_-(\mathbf{x}) \, , \qquad w^2 = 1 \, , \tag{11}
$$

where $\chi_+(\mathbf{x})$ is the adjoint character of the manifest subalgebra $\mathfrak{g}_+ \subseteq \mathfrak{g}_F$ and $\chi_-(\mathbf{x})$ transforms as a representation of $\mathfrak{g}_+$ inside $\mathfrak{g}_F / \mathfrak{g}_+$.

!!! tip "Mixed Orthosymplectic--Unitary Refinement Warnings"
    On a mixed orthosymplectic--unitary quiver with `refined=True`, [`MqtoolsWarning`](../reference/core.md#mqtools.MqtoolsWarning) distinguishes two cases: if no orthosymplectic $T_\rho[G]$ leg collapses (as on `SO(2) - (2) - SO(2)`), it warns that orthosymplectic nodes are refined through the $\mathbb{Z}_2$ fugacity `w` alone; when at least one orthosymplectic $T_\rho[G]$ leg collapses, it reports that continuous Hall--Littlewood fugacities are retained on those collapsed legs while remaining orthosymplectic nodes carry `w`.

From (11), [`SeriesResult.identify_algebra`](../reference/series_result.md#mqtools.SeriesResult.identify_algebra) (and [`mq.identify_algebra`](../reference/lie_algebras.md#mqtools.identify_algebra)) combines the $\mathbb{Z}_2$-graded constraints at $t^2$ with the $\mathfrak{g}_+$-branching of $\chi_-(\mathbf{x})$ to resolve symmetry enhancements on magnetic quivers of conformal matter in six dimensions and their $\mathbb{Z}_2$ wreathings ([arXiv:2504.03830](https://arxiv.org/abs/2504.03830)). Let us examine two benchmarks. On Theory 1 ($A_3^{\mathfrak{so}(6)}([3, 1^3], [3, 1^3])$, [arXiv:2504.03830](https://arxiv.org/abs/2504.03830), Section 5, Equations (5.15), (5.18), and (5.21)), a central $\mathrm{SO}(6)$ node couples to two $T_{[3, 1^3]}[\mathrm{SO}(6)]$ tails $(\mathrm{SO}(2)) - (\mathrm{USp}(2))$ and a $\mathrm{USp}(8)$ node with an antisymmetric loop: unwreathed, $(7 + 8w)t$ enhances $\mathfrak{su}(2) \oplus \mathfrak{su}(2) \oplus \mathfrak{u}(1) \to \mathfrak{su}(4)$ (`"A3"`), whereas $\mathbb{Z}_2$ wreathing folds the two tails into `(w, x1)` with $(4 + 6w)t$ and gives $\mathfrak{usp}(4)$ (`"B2"`). On Theory 4 ($A_2^{\mathfrak{so}(8)}([3^2, 1^2], [3^2, 1^2])$, [arXiv:2504.03830](https://arxiv.org/abs/2504.03830), Section 6, Equations (6.1)--(6.2)), a central $\mathrm{SO}(8)$ node couples to two $T_{[3^2, 1^2]}[\mathrm{SO}(8)]$ legs $(\mathrm{SO}(2)) - (\mathrm{USp}(4))$ and a $\mathrm{USp}(6)$ node with an antisymmetric loop, enhancing unwreathed $(8 + 8w)t$ to $\mathfrak{su}(3) \oplus \mathfrak{su}(3)$ (`"A2 + A2"`). After $\mathbb{Z}_2$ wreathing, the `w`-only series `1 + (5 + 6*w)*t + (65 + 56*w)*t**2` leaves $\mathfrak{su}(2) \oplus \mathfrak{su}(3)$ (`"A1 + A2"`) and $\mathfrak{usp}(4) \oplus \mathfrak{u}(1)$ (`"B2 + U1"`) tied at dimension $11$. Continuous Hall--Littlewood refinement breaks that tie. Because $\chi_-(x_{1,1}, x_{1,2})$ decomposes into two doublets and two singlets of the manifest $\mathfrak{su}(2)$ (rather than two triplets as required by $\mathfrak{usp}(4) \oplus \mathfrak{u}(1)$), `identify_algebra` singles out `"A1 + A2"`, i.e., $\mathfrak{su}(2) \oplus \mathfrak{su}(3)$. We compute both examples below.

```python
import mqtools as mq

q_th1 = mq.Quiver(
    ["SO(2)", "USp(2)", "SO(6)", "USp(2)", "SO(2)", "USp(8)"],
    [
        (0, 1),
        (1, 2),
        (2, 3),
        (3, 4),
        (2, 5),
        (5, 5, (1, 1, "antisymmetric")),
    ],
)
hs_th1_w = q_th1.coulomb_hs(order=2, refined="w")
hs_th1 = q_th1.coulomb_hs(order=2, refined=True)
hs_th1_wr = q_th1.wreathed_hs("Z2", order=2, refined=True)

q_th4 = mq.Quiver(
    ["SO(2)", "USp(4)", "SO(8)", "USp(4)", "SO(2)", "USp(6)"],
    [
        (0, 1),
        (1, 2),
        (2, 3),
        (3, 4),
        (2, 5),
        (5, 5, (1, 1, "antisymmetric")),
    ],
)
hs_th4_wr_w = q_th4.wreathed_hs("Z2", order=2, refined="w")
hs_th4_wr = q_th4.wreathed_hs("Z2", order=2, refined=True)

print(
    "Theory 1 w-only:",
    hs_th1_w,
    "| full sym:",
    hs_th1.identify_algebra().algebra,
)
print(
    "Theory 1 Z2-wreathed fugs:",
    hs_th1_wr.fugacities,
    "| sym:",
    hs_th1_wr.identify_algebra().algebra,
)
print(
    "Theory 4 Z2 w-only candidates:",
    [m.algebra for m in hs_th4_wr_w.identify_algebra(return_all=True)],
)
print("Theory 4 Z2 HL-refined t^1:", hs_th4_wr[1])
print(
    "Theory 4 Z2 resolved sym:",
    [m.algebra for m in hs_th4_wr.identify_algebra(return_all=True)],
)
```

```text
Theory 1 w-only: 1 + (8*w + 7)*t + (72*w + 77)*t**2 | full sym: A3
Theory 1 Z2-wreathed fugs: (w, x1) | sym: B2
Theory 4 Z2 w-only candidates: ['A1 + A2', 'B2 + U1', 'A1 + A1 + A1 + U1 + U1']
Theory 4 Z2 HL-refined t^1: w*x1_1**2 + w*x1_2**2 + 2*w + w/x1_2**2 + w/x1_1**2 + x1_1**2*x1_2**2 + 3 + 1/(x1_1**2*x1_2**2)
Theory 4 Z2 resolved sym: ['A1 + A2']
```
