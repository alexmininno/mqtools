# 04. Plethystic Calculus & Rational Resummation

Plethystic operators bridge the **single-trace generators and syzygies** of a chiral ring with the **full multi-trace Hilbert series** of the moduli space. `mqtools` implements the bosonic and fermionic Plethystic Exponential (`pe`, `pef`), their Möbius-inverted logarithms (`pl`, `plf`), and a palindromic rational resummation engine (`resum_hilbert_series` / `SeriesResult.resum`) that reconstructs exact closed-form rational generating functions from truncated Taylor expansions.

---

## 1. Bosonic & Fermionic Plethystic Operators

Let $f(t, z_1, \dots, z_r) = \sum_{n=1}^\infty \sum_{\mathbf{m} \in \mathbb{Z}^r} a_{n,\mathbf{m}}\, t^n \mathbf{z}^{\mathbf{m}}$ be a formal series with zero constant term ($f(0, \mathbf{z}) = 0$).

### Bosonic Plethystic Exponential (`pe`) & Logarithm (`pl`)

The **bosonic Plethystic Exponential** generates all symmetric tensor powers $\bigoplus_{k=0}^\infty \mathrm{Sym}^k(V)$:

$$
\mathrm{PE}\big[f(t, \mathbf{z})\big] = \exp\!\left( \sum_{k=1}^{\infty} \frac{f(t^k, \mathbf{z}^k)}{k} \right) = \prod_{n=1}^{\infty} \prod_{\mathbf{m} \in \mathbb{Z}^r} \frac{1}{\left(1 - t^n \mathbf{z}^{\mathbf{m}}\right)^{a_{n,\mathbf{m}}}}.
$$

Its inverse, the **bosonic Plethystic Logarithm**, uses the number-theoretic Möbius function $\mu(k)$ to isolate single-trace generators ($+a_{n,\mathbf{m}}$), first-order relations ($-b_{n,\mathbf{m}}$), and higher syzygies:

$$
\mathrm{PL}\big[g(t, \mathbf{z})\big] = \sum_{k=1}^{\infty} \frac{\mu(k)}{k} \log g(t^k, \mathbf{z}^k).
$$

### Fermionic Plethystic Exponential (`pef`) & Logarithm (`plf`)

The **fermionic Plethystic Exponential** generates all exterior powers $\bigoplus_{k=0}^\infty \Lambda^k(V)$:

$$
\mathrm{PEF}\big[f(t, \mathbf{z})\big] = \exp\!\left( \sum_{k=1}^{\infty} \frac{(-1)^{k-1}\, f(t^k, \mathbf{z}^k)}{k} \right) = \prod_{n=1}^{\infty} \prod_{\mathbf{m} \in \mathbb{Z}^r} \left(1 + t^n \mathbf{z}^{\mathbf{m}}\right)^{a_{n,\mathbf{m}}},
$$

and its inverse $\mathrm{PLF}$ satisfies $\mathrm{PLF}[\mathrm{PEF}[f]] = f$ via the signed Möbius kernel:

$$
\mathrm{PLF}\big[g(t, \mathbf{z})\big] = \sum_{k=1}^{\infty} \frac{(-1)^{k-1}\mu(k)}{k} \log g(t^k, \mathbf{z}^k).
$$

```python
import sympy as sp
import mqtools as mq

t = sp.Symbol("t")
f = 3 * t + 2 * t**2

# Bosonic round-trip: PE then PL recovers f(t)
hs_bos = mq.pe(f, order=6)
pl_bos = mq.pl(hs_bos, order=6)

# Fermionic round-trip: PEF then PLF recovers f(t)
hs_ferm = mq.pef(f, order=6)
pl_ferm = mq.plf(hs_ferm, order=6)

print("Bosonic PE[3t + 2t^2]:  ", hs_bos)
print("Bosonic PL[PE[f]]:      ", pl_bos)
print("Fermionic PEF[3t + 2t^2]:", hs_ferm)
print("Fermionic PLF[PEF[f]]:  ", pl_ferm)
```

```text
Bosonic PE[3t + 2t^2]:   1 + 3*t + 8*t**2 + 16*t**3 + 30*t**4 + 50*t**5 + 80*t**6
Bosonic PL[PE[f]]:       3*t + 2*t**2
Fermionic PEF[3t + 2t^2]: 1 + 3*t + 5*t**2 + 7*t**3 + 7*t**4 + 5*t**5 + 3*t**6
Fermionic PLF[PEF[f]]:   3*t + 2*t**2
```

---

## 2. Chiral Ring Diagnostics via the Plethystic Logarithm

The behavior of $\mathrm{PL}[\mathrm{HS}(t)]$ classifies the algebraic geometry of the vacuum moduli space $\mathcal{M}$:

1. **Free Space ($\mathbb{C}^{2n}$)**: $\mathrm{PL}[\mathrm{HS}(t)]$ consists solely of positive terms (generators with no relations).
2. **Complete Intersection**: $\mathrm{PL}[\mathrm{HS}(t)]$ is a **finite polynomial** — positive coefficients count generators and negative coefficients count independent defining equations, with no higher syzygies.
3. **Non-Complete Intersection**: $\mathrm{PL}[\mathrm{HS}(t)]$ is an **infinite alternating series**, reflecting an infinite Koszul/syzygy resolution among the relations.

```python
# 1. Kleinian singularity C^2 / Z_3 = Coulomb branch of U(1) - [3] (Complete Intersection)
q_a2 = mq.Quiver("1-[3]")
hs_a2 = q_a2.coulomb_hs(order=10, double_charge=True)
pl_a2 = hs_a2.pl()

# 2. Maximal nilpotent orbit of sl_3 = T(SU(3)): 1 - 2 - [3] (Complete Intersection)
q_tsu3 = mq.Quiver("1-2-[3]")
hs_tsu3 = q_tsu3.coulomb_hs(order=6)
pl_tsu3 = hs_tsu3.pl()

# 3. Minimal nilpotent orbit of sl_3 = Affine A2^(1) necklace (Non-Complete Intersection)
q_min_a2 = mq.affine_dynkin_quiver("A2", k=1)
hs_min_a2 = q_min_a2.coulomb_hs(order=6)
pl_min_a2 = hs_min_a2.pl()

print("PL[C^2 / Z_3] (2Delta):    ", pl_a2)
print("PL[T(SU(3))] (maximal A2): ", pl_tsu3)
print("PL[Affine A2^(1)] (min A2):", pl_min_a2)
```

```text
PL[C^2 / Z_3] (2Delta):     t**2 + 2*t**3 - t**6
PL[T(SU(3))] (maximal A2):  8*t - t**2 - t**3
PL[Affine A2^(1)] (min A2): 8*t - 9*t**2 + 16*t**3 - 45*t**4 + 144*t**5 - 456*t**6
```

- For $\mathbb{C}^2/\mathbb{Z}_3$, $\mathrm{PL} = t^2 + 2t^3 - t^6$: three generators ($u$ at $2\Delta=2$, $v_+, v_-$ at $2\Delta=3$) subject to one hypersurface relation $v_+ v_- = u^3$ at $2\Delta=6$.
- For $T(\mathrm{SU}(3))$, $\mathrm{PL} = 8t - t^2 - t^3$: the $8$ generators of $\mathfrak{sl}_3$ subject to the two trace Casimir equations $\mathrm{Tr}(X^2) = 0$ and $\mathrm{Tr}(X^3) = 0$.
- For the minimal nilpotent orbit $\overline{\mathcal{O}}_{\text{min}}(\mathfrak{sl}_3)$, the $8$ generators at $\mathcal{O}(t)$ satisfy $10$ relations ($\mathbf{1} \oplus \mathbf{8} \oplus \mathbf{1}$) at $\mathcal{O}(t^2)$ with an infinite tower of higher syzygies ($+16t^3 - 35t^4 + \dots$).

---

## 3. Multi-Fugacity Plethystics

Both [`pe`](../reference/hilbert_series.md#mqtools.pe) / [`pl`](../reference/hilbert_series.md#mqtools.pl) and the `SeriesResult` methods `hs.pe()` / `hs.pl()` automatically apply the Adams operations $z_i \mapsto z_i^k$ to all Laurent fugacities:

```python
hs_tsu3_ref = q_tsu3.coulomb_hs(order=4, refined=True)
pl_tsu3_ref = hs_tsu3_ref.pl()

print("Refined PL at O(t^1) [SU(3) adjoint]:", pl_tsu3_ref[1])
print("Refined PL at O(t^2) [Casimir C_2]:  ", pl_tsu3_ref[2])
print("Refined PL at O(t^3) [Casimir C_3]:  ", pl_tsu3_ref[3])
```

```text
Refined PL at O(t^1) [SU(3) adjoint]: z0*z1 + z0 + z1 + 2 + 1/z1 + 1/z0 + 1/(z0*z1)
Refined PL at O(t^2) [Casimir C_2]:   -1
Refined PL at O(t^3) [Casimir C_3]:   -1
```

This immediately reveals that the two relations at $\mathcal{O}(t^2)$ and $\mathcal{O}(t^3)$ are $\mathrm{SU}(3)$ singlets ($-1$), confirming that $\overline{\mathcal{O}}_{[3]}$ is defined by setting the quadratic and cubic Casimir invariants to zero.

> [!TIP]
> When evaluating `pe()` on a multi-fugacity Laurent polynomial that lacks an explicit grading variable $t$ (purely flavor fugacities), pass `degree=k` to truncate by total Laurent degree, or pass `as_list=True` on univariate series to get dense integer coefficients directly.

---

## 4. Palindromic Rational Resummation

Because $3\mathrm{d}\ \mathcal{N}=4$ Coulomb and Higgs branches are symplectic singularities (and therefore Gorenstein and Calabi--Yau), their unrefined Hilbert series satisfy the **Stanley palindromic theorem**:

$$
\mathrm{HS}(t) = \frac{P(t)}{\prod_{a} (1 - t^{d_a})}, \qquad t^{\deg P} P(t^{-1}) = P(t),
$$

where the pole orders at $t = 1$ equal the complex dimension $\dim_{\mathbb{C}} \mathcal{M} = 2\dim_{\mathbb{H}} \mathcal{M}$, and the degree shift $\sum_a d_a - \deg P$ matches $\dim_{\mathbb{C}} \mathcal{M}$.

Calling `hs.resum()` (or [`resum_hilbert_series(hs)`](../reference/hilbert_series.md#mqtools.resum_hilbert_series)) extracts candidate denominator factors $(1 - t^d)$ from the positive generator weights in $\mathrm{PL}[\mathrm{HS}(t)]$ and solves for the minimal palindromic numerator $P(t)$:

```python
# 1. Resumming T(SU(3)) from order 6
rat_tsu3 = hs_tsu3.resum()

# 2. Resumming Affine A2^(1) (minimal nilpotent orbit of sl_3) from order 6
rat_min_a2 = hs_min_a2.resum()

# 3. Extrapolating Taylor coefficients to higher order (order=10) from the exact rational form!
extrapolated_min_a2 = rat_min_a2.expand(order=10)

print("T(SU(3)) Exact Rational HS:   ", rat_tsu3)
print("Affine A2^(1) Rational HS:    ", rat_min_a2)
print("Extrapolated to O(t^10):      ", extrapolated_min_a2.to_list())
```

```text
T(SU(3)) Exact Rational HS:    (1 + 2*t + 2*t**2 + t**3)/(1 - t)**6
Affine A2^(1) Rational HS:     (1 + 4*t + t**2)/(1 - t)**4
Extrapolated to O(t^10):       [1, 8, 27, 64, 125, 216, 343, 512, 729, 1000, 1331]
```

Notice the utility of this workflow: from a low-order monopole evaluation of $\hat{A}_2$ up to $t^6$, `hs_min_a2.resum()` reconstructs the exact closed-form rational function

$$
\mathrm{HS}_{\overline{\mathcal{O}}_{\text{min}}(\mathfrak{sl}_3)}(t) = \frac{1 + 4t + t^2}{(1 - t)^4} = \sum_{k=0}^{\infty} (k + 1)^3\, t^k,
$$

allowing instantaneous expansion to arbitrary order (`rat_min_a2.expand(order=10)`) without summing higher-flux monopole shells.
