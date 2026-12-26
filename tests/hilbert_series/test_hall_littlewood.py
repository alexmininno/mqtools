"""Literature-grounded tests for the Hall--Littlewood Coulomb branch engine.

Covers normalized and modified dual Hall--Littlewood polynomials across
classical and exceptional root systems (`Cremonesi:2014kwa`, `arXiv:1403.0585`;
Macdonald Ch. III.2), pole-free nilpotent and resolved Slodowy slices
(`Hanany:2016gbz`, `arXiv:1601.04020`; `Hanany:2017ooe`, `arXiv:1709.05818`;
`Cabrera:2018ldc`, `arXiv:1807.02521`; `Bourget:2020xdz`, `arXiv:2007.04667`
App. A), unitary and orthosymplectic `T_rho^sigma(G)` Coulomb branch Hilbert
series including all five mirror-Higgs fallback regimes (`Cremonesi:2014uva`,
`arXiv:1410.1548` Tables 11 and 13), and untwisted and outer-automorphism-
twisted 3d star-shaped quivers and 4d Class S Hall--Littlewood superconformal
indices (`Cremonesi:2014vla`, `arXiv:1403.2384`; `Chacaltana:2014jba`,
`arXiv:1403.4604`; `Chacaltana:2014nya`, `arXiv:1412.8129`;
`Chacaltana:2015bna`, `arXiv:1501.00357`; `Chacaltana:2016shw`,
`arXiv:1601.02077`; `Beratto:2020wmn`, `arXiv:2007.05019`; `Kang:2022zsl`,
`arXiv:2207.05764`).
"""

from __future__ import annotations

import pytest
import sympy as sp

import mqtools as mq


def _casimir_poincare_truncated(
    degrees: tuple[int, ...], order: int, t_sym: sp.Symbol
) -> sp.Expr:
    """Expand `prod_i (1 - t**(d_i)) / (1 - t)` truncated to `t**order`.

    Args:
        degrees (tuple[int, ...]): Independent Chevalley--Casimir degrees `d_i`.
        order (int): Maximum `t`-degree retained in the expansion.
        t_sym (sp.Symbol): Grading variable symbol `t`.

    Returns:
        sp.Expr: Expanded truncated Poincare polynomial in `t_sym`.
    """
    poly = sp.Integer(1)
    for deg in degrees:
        factor = sum(t_sym**k for k in range(deg))
        poly = sp.expand(poly * factor)
    return sp.Add(
        *[
            coeff * (t_sym**k)
            for k in range(order + 1)
            if (coeff := sp.Poly(poly, t_sym).nth(k)) != 0
        ]
    )


@pytest.mark.parametrize(
    ("algebra", "rank", "casimir_degrees"),
    [
        ("A2", 2, (2, 3)),
        ("B2", 2, (2, 4)),
        ("C2", 2, (2, 4)),
        ("D4", 4, (2, 4, 4, 6)),
        ("G2", 2, (2, 6)),
        ("F4", 4, (2, 6, 8, 12)),
        ("E6", 6, (2, 5, 6, 8, 9, 12)),
        ("E7", 7, (2, 6, 8, 10, 12, 14, 18)),
        ("E8", 8, (2, 8, 12, 14, 18, 20, 24, 30)),
    ],
)
def test_hl_zero_weight_poincare_identities(
    algebra: str, rank: int, casimir_degrees: tuple[int, ...]
) -> None:
    """Verify Macdonald zero-weight Poincare identities across `A_2`--`E_8`.

    Per `arXiv:1403.0585` Sec. 2 and App. A (Macdonald Ch. III.2), at zero
    dominant weight `P_0^G(x; t) = 1` identically in the Cartan fugacities `x`,
    whereas the unnormalized dual polynomial `Psi_G^[0](x; t)` is `x`-invariant
    and equals `W_G(t) = prod_{i=1}^r (1 - t**(d_i(G))) / (1 - t)`.
    """
    t = sp.Symbol("t", positive=True)
    zero_wt = [0] * rank

    p_zero = mq.hall_littlewood_polynomial(
        algebra, zero_wt, basis="dynkin", order=4, refined=True
    )
    assert sp.expand(p_zero.expr - 1) == 0

    psi_zero = mq.dual_hall_littlewood_polynomial(
        algebra, zero_wt, basis="dynkin", order=8, refined=True
    )
    expected_poincare = _casimir_poincare_truncated(casimir_degrees, 8, t)
    assert sp.expand(psi_zero.expr - expected_poincare) == 0


def test_hl_zero_weight_g2_and_e8_explicit_coefficients() -> None:
    """Check explicit zero-weight dual HL polynomials on `G_2` and `E_8`.

    Verifies the explicit truncated expansions for `G_2` (Casimir degrees
    `(2, 6)`) and `E_8` (Casimir degrees `(2, 8, 12, 14, 18, 20, 24, 30)`).
    """
    t = sp.Symbol("t", positive=True)
    g2_res = mq.dual_hall_littlewood_polynomial(
        "G2", [0, 0], basis="dynkin", order=8, refined=True
    )
    assert (
        sp.expand(
            g2_res.expr
            - (1 + 2 * t + 2 * t**2 + 2 * t**3 + 2 * t**4 + 2 * t**5 + t**6)
        )
        == 0
    )

    e8_res = mq.dual_hall_littlewood_polynomial(
        "E8", [0] * 8, basis="dynkin", order=8, refined=True
    )
    expected_e8 = (
        1
        + 8 * t
        + 35 * t**2
        + 112 * t**3
        + 294 * t**4
        + 672 * t**5
        + 1386 * t**6
        + 2640 * t**7
        + 4718 * t**8
    )
    assert sp.expand(e8_res.expr - expected_e8) == 0


def test_hl_weyl_character_limit_on_g2() -> None:
    """Verify the `t -> 0` (`order=0`) Weyl character limit on `G_2`.

    At `t = 0` (`order=0`), `P_lambda^G(z; 0)` reduces to the irreducible Weyl
    character `chi_lambda^G(z)` (`arXiv:1403.0585` Eq. (2.8)). Checks the
    7-dimensional fundamental `[1, 0]` and 14-dimensional adjoint `[0, 1]`.
    """
    z1, z2 = sp.symbols("z1 z2", positive=True)

    hl_7 = mq.hall_littlewood_polynomial(
        "G2", [1, 0], basis="dynkin", fugacities=[z1, z2], order=0, refined=True
    )
    chi_7 = mq.irrep_character("G2", (1, 0), fugacities=[z1, z2])
    assert hl_7.unrefine() == 7
    assert sp.expand(hl_7.expr - chi_7.expr) == 0

    hl_14 = mq.hall_littlewood_polynomial(
        "G2", [0, 1], basis="dynkin", fugacities=[z1, z2], order=0, refined=True
    )
    chi_14 = mq.irrep_character("G2", (0, 1), fugacities=[z1, z2])
    assert hl_14.unrefine() == 14
    assert sp.expand(hl_14.expr - chi_14.expr) == 0


def test_hl_macdonald_gt_bases_spinors_and_slansky() -> None:
    """Verify Macdonald GT fast path, spinor bases, `double_charge`, & Slansky.

    Checks closed-form Macdonald Ch. III.2 polynomials on `U(2)`, parity
    between `U(3)` and `SU(3)`, the `N >= 5` Gelfand--Tsetlin horizontal-strip
    DP fast path on `SU(5)` (`dim = 24`), `double_charge=True` (`t -> t**2`),
    half-integer orthogonal spinor weights on `B_2` and `D_4`, and Slansky vs.
    Bourbaki Dynkin numbering on `E_6` and `G_2`.
    """
    t = sp.Symbol("t", positive=True)
    x1, x2 = sp.symbols("x1 x2", positive=True)

    p_u2_20 = mq.hall_littlewood_polynomial(
        "U(2)", [2, 0], fugacities=[x1, x2], order=2, refined=True
    )
    assert sp.expand(p_u2_20.expr - (x1**2 + (1 - t) * x1 * x2 + x2**2)) == 0

    p_u2_11 = mq.hall_littlewood_polynomial(
        "U(2)", [1, 1], fugacities=[x1, x2], order=2, refined=True
    )
    assert sp.expand(p_u2_11.expr - x1 * x2) == 0

    p_u3 = mq.hall_littlewood_polynomial(
        "U(3)", [2, 1, 0], basis="orthogonal", order=3, refined=False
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
    assert sp.expand(p_u3.expr - (8 - t - t**2)) == 0
    assert sp.expand(p_su3.expr - (8 - t - t**2)) == 0
    assert sp.expand(p_su3_dc.expr - (8 - t**2 - t**4)) == 0

    p_su5 = mq.hall_littlewood_polynomial(
        "SU(5)", [1, 0, 0, 1], basis="dynkin", order=2, refined=False
    )
    assert sp.expand(p_su5.expr - (24 - t - t**2)) == 0

    half = sp.Rational(1, 2)
    b2_orth = mq.hall_littlewood_polynomial(
        "B2", [half, half], basis="orthogonal", order=2, refined=False
    )
    b2_dyn = mq.hall_littlewood_polynomial(
        "B2", [0, 1], basis="dynkin", order=2, refined=False
    )
    assert sp.expand(b2_orth.expr - 4) == 0
    assert sp.expand(b2_dyn.expr - 4) == 0

    d4_sp1_orth = mq.hall_littlewood_polynomial(
        "D4",
        [half, half, half, -half],
        basis="orthogonal",
        order=2,
        refined=False,
    )
    d4_sp1_dyn = mq.hall_littlewood_polynomial(
        "D4", [0, 0, 1, 0], basis="dynkin", order=2, refined=False
    )
    d4_sp2_orth = mq.hall_littlewood_polynomial(
        "D4",
        [half, half, half, half],
        basis="orthogonal",
        order=2,
        refined=False,
    )
    d4_sp2_dyn = mq.hall_littlewood_polynomial(
        "D4", [0, 0, 0, 1], basis="dynkin", order=2, refined=False
    )
    assert sp.expand(d4_sp1_orth.expr - 8) == 0
    assert sp.expand(d4_sp1_dyn.expr - 8) == 0
    assert sp.expand(d4_sp2_orth.expr - 8) == 0
    assert sp.expand(d4_sp2_dyn.expr - 8) == 0

    e6_adj_b = mq.hall_littlewood_polynomial(
        "E6",
        [0, 1, 0, 0, 0, 0],
        basis="dynkin",
        slansky=False,
        order=1,
        refined=False,
    )
    e6_adj_s = mq.hall_littlewood_polynomial(
        "E6",
        [0, 0, 0, 0, 0, 1],
        basis="dynkin",
        slansky=True,
        order=1,
        refined=False,
    )
    assert sp.expand(e6_adj_b.expr - (78 - t)) == 0
    assert sp.expand(e6_adj_s.expr - (78 - t)) == 0

    g2_7_b = mq.hall_littlewood_polynomial(
        "G2", [1, 0], basis="dynkin", slansky=False, order=1, refined=False
    )
    g2_7_s = mq.hall_littlewood_polynomial(
        "G2", [0, 1], basis="dynkin", slansky=True, order=1, refined=False
    )
    assert sp.expand(g2_7_b.expr - 7) == 0
    assert sp.expand(g2_7_s.expr - 7) == 0


def test_hl_polynomial_input_validation() -> None:
    """Verify input validation errors on `hall_littlewood_polynomial`."""
    with pytest.raises(ValueError, match="basis must be 'orthogonal'"):
        mq.hall_littlewood_polynomial("A2", [0, 0], basis="invalid")

    with pytest.raises(ValueError, match="order must be finite and >= 0"):
        mq.hall_littlewood_polynomial("A2", [0, 0], order=-1)

    with pytest.raises(ValueError, match="A2 Dynkin weight requires length 2"):
        mq.hall_littlewood_polynomial("A2", [0, 0, 0], basis="dynkin")

    with pytest.raises(
        ValueError, match="Dominant Dynkin weight requires non-negative"
    ):
        mq.hall_littlewood_polynomial("A2", [1, -1], basis="dynkin")


def test_slodowy_slice_all_five_g2_orbits() -> None:
    """Verify `slodowy_slice_hs` across all five nilpotent orbits of `G_2`.

    Benchmarks all five `G_2` Slodowy slices (`"G2"`, `"G2(a1)"`, `"~A1"`,
    `"A1"`, `"0"`) against the published Hasse-diagram series of
    `arXiv:1601.04020` and `arXiv:1709.05818`:
    - Regular `"G2"`: 0-dimensional point (`1`).
    - Subregular `"G2(a1)"`: inhomogeneous Kleinian surface `C^2 / D_2_hat`
      with `(1 - t**6) / ((1 - t**2)**2 * (1 - t**3))` (`1 + 2*t**2 + t**3 +
      3*t**4 + 2*t**5 + 4*t**6`), pole-free without `0 / 0` failure.
    - Short-root `"~A1"`: `1 + 3*t + 6*t**2 + 2*t**(5/2) + 10*t**3`.
    - Minimal `"A1"`: `1 + 3*t + 4*t**(3/2) + 6*t**2 + 12*t**(5/2) + 20*t**3`
      with refined `su(2)` (`A1`) commutant symmetry.
    - Zero `"0"` (nilcone `N_{G2}`): `(1 - t**2)*(1 - t**6) / (1 - t)**14`
      (`1 + 14*t + 104*t**2 + 546*t**3`) with refined `G2` symmetry.
    """
    t = sp.Symbol("t", positive=True)

    s_reg = mq.slodowy_slice_hs("G2", "G2", order=3, refined=False)
    assert sp.expand(s_reg.expr - 1) == 0

    s_subreg = mq.slodowy_slice_hs("G2", "G2(a1)", order=6, refined=False)
    expected_subreg = (
        1 + 2 * t**2 + t**3 + 3 * t**4 + 2 * t**5 + 4 * t**6
    )
    assert sp.expand(s_subreg.expr - expected_subreg) == 0

    s_tilde = mq.slodowy_slice_hs("G2", "~A1", order=3, refined=False)
    expected_tilde = (
        1 + 3 * t + 6 * t**2 + 2 * t ** sp.Rational(5, 2) + 10 * t**3
    )
    assert sp.expand(s_tilde.expr - expected_tilde) == 0

    s_min_ref = mq.slodowy_slice_hs("G2", "A1", order=2, refined=True)
    assert s_min_ref.identify_algebra().algebra == "A1"
    s_min = mq.slodowy_slice_hs("G2", "A1", order=3, refined=False)
    expected_min = (
        1
        + 3 * t
        + 4 * t ** sp.Rational(3, 2)
        + 6 * t**2
        + 12 * t ** sp.Rational(5, 2)
        + 20 * t**3
    )
    assert sp.expand(s_min.expr - expected_min) == 0

    s_zero_ref = mq.slodowy_slice_hs("G2", "0", order=2, refined=True)
    assert s_zero_ref.identify_algebra().algebra == "G2"
    s_zero = mq.slodowy_slice_hs("G2", "0", order=3, refined=False)
    assert sp.expand(s_zero.expr - (1 + 14 * t + 104 * t**2 + 546 * t**3)) == 0


def test_slodowy_slice_e6_kleinian_and_d4_very_even_spinors() -> None:
    """Check subregular `E_6(a_1)` Kleinian slice and `D_4` triality spinors.

    Verifies that `S_{E6(a1)}^{E6}` reproduces the Kleinian `C^2 / E_6_hat`
    singularity `PE[t**3 + t**4 + t**6 - t**12]` (`Hanany:2017ooe`,
    `arXiv:1709.05818`), and that both spinor branches `"I"` and `"II"` of
    very-even `[2, 2, 2, 2]` in `D_4` agree by `D_4` triality with
    `[3, 1, 1, 1, 1, 1]` (`USp(4) ~ B_2` flavor, `1 + 10*t + 60*t**2`,
    `Cabrera:2018ldc`, `arXiv:1807.02521`) while invalid `spinor` selectors
    raise `ValueError`.
    """
    t = sp.Symbol("t", positive=True)

    e6_sub = mq.slodowy_slice_hs("E6", "E6(a1)", order=6, refined=False)
    assert sp.expand(e6_sub.expr - (1 + t**3 + t**4 + 2 * t**6)) == 0

    d4_vec = mq.slodowy_slice_hs(
        "D4", [3, 1, 1, 1, 1, 1], order=2, refined=True
    )
    d4_i = mq.slodowy_slice_hs(
        "D4", [2, 2, 2, 2], spinor="I", order=2, refined=True
    )
    d4_ii = mq.slodowy_slice_hs(
        "D4", [2, 2, 2, 2], spinor="II", order=2, refined=True
    )
    assert d4_vec.identify_algebra().algebra == "B2"
    assert d4_i.identify_algebra().algebra == "B2"
    assert d4_ii.identify_algebra().algebra == "B2"
    assert sp.expand(d4_vec.unrefine() - (1 + 10 * t + 60 * t**2)) == 0
    assert sp.expand(d4_i.unrefine() - (1 + 10 * t + 60 * t**2)) == 0
    assert sp.expand(d4_ii.unrefine() - (1 + 10 * t + 60 * t**2)) == 0

    with pytest.raises(ValueError, match="spinor must be 'I' or 'II'"):
        mq.slodowy_slice_hs("D4", [2, 2, 2, 2], spinor="III", order=1)

    with pytest.raises(ValueError, match="Integer spinor must be 1 or 2"):
        mq.slodowy_slice_hs("D4", [2, 2, 2, 2], spinor=3, order=1)


def test_resolved_slodowy_slice_langlands_dual_identity() -> None:
    """Verify resolved Slodowy slice Langlands-dual identity.

    Tests `H[S_{rho, [n]}^G] == H[T_rho(G^v) | n]` (`Bourget:2020xdz`,
    `arXiv:2007.04667` Eqs. (A.3) and (A.5)) at non-zero background
    magnetic flux across self-dual `SU(3)`, Langlands-dual `B_2` vs.
    `USp(4)`, and exceptional `G_2`.
    """
    t = sp.Symbol("t", positive=True)

    su3_sl = mq.slodowy_slice_hs(
        "SU(3)",
        [2, 1],
        background_flux=[1, 0, -1],
        basis="orthogonal",
        order=3,
        refined=False,
    )
    su3_tr = mq.t_rho_sigma_coulomb_hs(
        "SU(3)",
        [2, 1],
        [1, 1, 1],
        background_flux=[1, 0, -1],
        basis="orthogonal",
        order=3,
        refined=False,
    )
    expected_su3 = (
        t
        + 2 * t ** sp.Rational(3, 2)
        + t**2
        + 2 * t ** sp.Rational(5, 2)
        + 3 * t**3
    )
    assert sp.expand(su3_sl.expr - expected_su3) == 0
    assert sp.expand(su3_tr.expr - expected_su3) == 0

    b2_sl = mq.slodowy_slice_hs(
        "B2",
        [3, 1, 1],
        background_flux=[1, 0],
        basis="orthogonal",
        order=3,
        refined=False,
    )
    usp4_tr = mq.t_rho_sigma_coulomb_hs(
        "USp(4)",
        [3, 1, 1],
        [1, 1, 1, 1],
        background_flux=[1, 0],
        basis="orthogonal",
        order=3,
        refined=False,
    )
    assert sp.expand(b2_sl.expr - (t + 3 * t**2 + 3 * t**3)) == 0
    assert sp.expand(usp4_tr.expr - (t + 3 * t**2 + 3 * t**3)) == 0

    g2_sl = mq.slodowy_slice_hs(
        "G2",
        "A1",
        background_flux=[1, 0],
        basis="dynkin",
        order=4,
        refined=False,
    )
    g2_tr = mq.t_rho_sigma_coulomb_hs(
        "G2",
        "A1",
        None,
        background_flux=[1, 0],
        basis="dynkin",
        order=4,
        refined=False,
    )
    expected_g2 = (
        2 * t ** sp.Rational(5, 2)
        + 3 * t**3
        + 6 * t ** sp.Rational(7, 2)
        + 14 * t**4
    )
    assert sp.expand(g2_sl.expr - expected_g2) == 0
    assert sp.expand(g2_tr.expr - expected_g2) == 0


def test_t_rho_sigma_unitary_and_orthosymplectic_hl_benchmarks() -> None:
    """Verify `t_rho_sigma_coulomb_hs` across unitary and orthosymplectic cases.

    Benchmarks `T[SU(3)]` and 3d mirror `T^[2, 2][SU(4)]` (`arXiv:1403.0585`
    Sec. 4), together with the orthosymplectic Hall--Littlewood benchmarks and
    corrected background-flux sectors of `arXiv:1410.1548` Tables 11 and 13.
    """
    t = sp.Symbol("t", positive=True)

    tsu3_hl = mq.t_rho_sigma_coulomb_hs(
        "SU(3)", [1, 1, 1], [1, 1, 1], order=2, refined=True
    )
    tsu3_q = mq.t_su([1, 1, 1]).coulomb_hs(order=2, refined=True)
    assert tsu3_hl.identify_algebra().algebra == "A2"
    assert sp.expand(tsu3_hl.unrefine() - (1 + 8 * t + 35 * t**2)) == 0
    assert sp.expand(tsu3_q.unrefine() - (1 + 8 * t + 35 * t**2)) == 0

    tsu4_hl = mq.t_rho_sigma_coulomb_hs(
        "SU(4)", [1, 1, 1, 1], [2, 2], order=3, refined=False
    )
    tsu4_mirror = mq.t_su([2, 2], [1, 1, 1, 1]).higgs_hs(
        order=3, refined=False
    )
    expected_su4 = 1 + 15 * t + 104 * t**2 + 475 * t**3
    t_higgs = sp.Symbol("t")
    expected_su4_higgs = (
        1 + 15 * t_higgs + 104 * t_higgs**2 + 475 * t_higgs**3
    )
    assert sp.expand(tsu4_hl.expr - expected_su4) == 0
    assert sp.expand(tsu4_mirror.expr - expected_su4_higgs) == 0

    so5_var1 = mq.t_rho_sigma_coulomb_hs(
        "SO(5)",
        [1] * 5,
        [2, 2, 1],
        ortho_global_form="O+",
        order=3,
        refined=False,
    )
    assert (
        sp.expand(so5_var1.expr - (1 + 10 * t + 49 * t**2 + 165 * t**3)) == 0
    )

    so5_var2 = mq.t_rho_sigma_coulomb_hs(
        "SO(5)",
        [1] * 4,
        [3, 1, 1],
        ortho_global_form="SO",
        order=2,
        refined=False,
    )
    assert sp.expand(so5_var2.expr - (1 + 15 * t + 84 * t**2)) == 0

    usp6_m0 = mq.t_rho_sigma_coulomb_hs(
        "USp(6)",
        [1] * 7,
        [4, 1, 1],
        background_flux=[0, 0, 0],
        order=2,
        refined=False,
    )
    assert sp.expand(usp6_m0.expr - (1 + 21 * t + 195 * t**2)) == 0

    usp6_m1 = mq.t_rho_sigma_coulomb_hs(
        "USp(6)",
        [1] * 7,
        [4, 1, 1],
        background_flux=[1, 0, 0],
        order=sp.Rational(5, 2),
        refined=False,
    )
    expected_m1 = 7 * t ** sp.Rational(3, 2) + 105 * t ** sp.Rational(5, 2)
    assert sp.expand(usp6_m1.expr - expected_m1) == 0

    usp6_m2 = mq.t_rho_sigma_coulomb_hs(
        "USp(6)",
        [1] * 7,
        [4, 1, 1],
        background_flux=[2, 0, 0],
        order=4,
        refined=False,
    )
    assert sp.expand(usp6_m2.expr - (27 * t**3 + 330 * t**4)) == 0

    usp6_s2 = mq.t_rho_sigma_coulomb_hs(
        "USp(6)",
        [1] * 7,
        [2, 1, 1, 1, 1],
        background_flux=[1, 0, 0],
        order=sp.Rational(7, 2),
        refined=False,
    )
    expected_s2 = 7 * t ** sp.Rational(5, 2) + 140 * t ** sp.Rational(7, 2)
    assert sp.expand(usp6_s2.expr - expected_s2) == 0


def test_t_rho_sigma_all_five_mirror_fallbacks_and_nonzero_flux_error() -> None:
    """Verify all 5 zero-flux mirror fallbacks and non-zero flux `ValueError`.

    Tests all five non-HL-representable orthosymplectic regimes
    (`arXiv:1410.1548` Sec. 3--4): `USp'(4)`, non-Richardson `SO(8)`
    (`sigma=[5, 3]`), Variant I non-normal `SO(8)` (`sigma=[3, 2, 2, 1]`),
    Variant I empty-`L_1` `USp(6)` (`sigma=[3, 3]`), and `SO(7)` `[5, 1, 1]`
    Variant I vs. Variant II, plus `ValueError` rejection when non-zero
    `background_flux` is requested.
    """
    t = sp.Symbol("t", positive=True)

    fb1 = mq.t_rho_sigma_coulomb_hs(
        "USp'(4)", [1] * 4, [1] * 4, order=2, refined=False, warn=False
    )
    assert sp.expand(fb1.expr - (1 + 10 * t + 54 * t**2)) == 0

    fb2 = mq.t_rho_sigma_coulomb_hs(
        "SO(8)", [1] * 8, [5, 3], order=2, refined=False, warn=False
    )
    assert sp.expand(fb2.expr - (1 + 28 * t + 300 * t**2)) == 0

    fb3 = mq.t_rho_sigma_coulomb_hs(
        "SO(8)",
        [1] * 8,
        [3, 2, 2, 1],
        ortho_global_form="O+",
        order=3,
        refined=False,
        warn=False,
    )
    assert (
        sp.expand(fb3.expr - (1 + 28 * t + 405 * t**2 + 3976 * t**3)) == 0
    )

    fb4 = mq.t_rho_sigma_coulomb_hs(
        "USp(6)",
        [1] * 7,
        [3, 3],
        ortho_global_form="O+",
        order=3,
        refined=False,
        warn=False,
    )
    assert (
        sp.expand(fb4.expr - (1 + 21 * t + 230 * t**2 + 1722 * t**3)) == 0
    )

    fb5_v1 = mq.t_rho_sigma_coulomb_hs(
        "SO(7)",
        [1] * 6,
        [5, 1, 1],
        ortho_global_form="O+",
        order=2,
        refined=False,
        warn=False,
    )
    fb5_v2 = mq.t_rho_sigma_coulomb_hs(
        "SO(7)",
        [1] * 7,
        [5, 1, 1],
        ortho_global_form="SO",
        order=2,
        refined=False,
        warn=False,
    )
    assert sp.expand(fb5_v1.expr - (1 + 21 * t + 216 * t**2)) == 0
    assert sp.expand(fb5_v2.expr - (1 + 35 * t + 405 * t**2)) == 0

    with pytest.raises(ValueError, match="not HL-representable"):
        mq.t_rho_sigma_coulomb_hs(
            "USp'(4)",
            [1] * 4,
            [2, 2],
            background_flux=[1, 0],
            order=2,
            refined=False,
            warn=False,
        )

    with pytest.raises(ValueError, match="not HL-representable"):
        mq.t_rho_sigma_coulomb_hs(
            "SO(8)",
            [1] * 8,
            [5, 3],
            background_flux=[1, 0, 0, 0],
            order=2,
            refined=False,
            warn=False,
        )


def test_star_quiver_and_untwisted_class_s_exceptional_benchmarks() -> None:
    """Verify 1-instanton `E_6`, `E_8`, and untwisted `E_6` Class S indices.

    Benchmarks `E_6` (`1 + 78*t + 2430*t**2 + 43758*t**3`) and `E_8`
    (`1 + 248*t`) star-shaped magnetic quivers (`arXiv:1403.0585` Sec. 5) and
    the untwisted `E_6` Class S fixture `["0", "A2+A1", "E6(a1)"]` realizing
    27 free hypermultiplets coupled to the minimal `E_8` nilpotent orbit
    (`binom(55, 2) + 248 = 1733`, `arXiv:1403.4604` Sec. 3.2;
    `arXiv:1709.05818`).
    """
    t = sp.Symbol("t", positive=True)

    e6_ref = mq.hilbert_series_star_quiver(
        "SU(3)", [[1, 1, 1]] * 3, order=1, refined=True
    )
    assert e6_ref.identify_algebra().algebra == "E6"

    e6_star = mq.hilbert_series_star_quiver(
        "SU(3)", [[1, 1, 1]] * 3, order=3, refined=False
    )
    expected_e6 = 1 + 78 * t + 2430 * t**2 + 43758 * t**3
    assert sp.expand(e6_star.expr - expected_e6) == 0

    e8_star = mq.hilbert_series_star_quiver(
        "SU(6)", [[2, 2, 2], [3, 3], [1] * 6], order=1, refined=False
    )
    assert sp.expand(e8_star.expr - (1 + 248 * t)) == 0

    e6_cs = mq.class_s_hl_index(
        "E6", ["0", "A2+A1", "E6(a1)"], order=1, refined=False
    )
    assert sp.expand(e6_cs.expr - (1 + 54 * sp.sqrt(t) + 1733 * t)) == 0


def test_twisted_class_s_and_star_quiver_folding_benchmarks() -> None:
    """Verify twisted `A_3`, `D_4`, `E_6 -> F_4`, `D_4 -> G_2`, and `A_{2n}`.

    Checks:
    - 4-way equality of twisted `A_3 -> B_2` and twisted `D_4 -> C_3` across
      4d Class S and 3d star mirrors (`1 + 39*t + 878*t**2 + 13396*t**3`,
      `arXiv:1403.2384` Sec. 3.1; `arXiv:2007.04667`).
    - Twisted `E_6 -> F_4` Fixture `#99` (`[(E_6)_6]^3`: `1 + 234*t +
      25542*t**2`) and Fixture `#14` (`(E_8)_12 x (E_6)_6`: `1 + 326*t`) from
      `arXiv:1501.00357` Sec. 4.2.
    - Twisted `D_4 -> G_2` 4d/3d parity (`1 + 16*t + 158*t**2`,
      `Chacaltana:2016shw`, `arXiv:1601.02077`; `Cremonesi:2014vla`,
      `arXiv:1403.2384` Sec. 4).
    - Twisted `A_2` 4-punctured 4d/3d parity (`1 + 22*t + 250*t**2`,
      `Chacaltana:2014nya`, `arXiv:1412.8129`) and twisted `A_4` central
      `USp(4)` matter dressings (`Beratto:2020wmn`, `arXiv:2007.05019`;
      `Kang:2022zsl`, `arXiv:2207.05764`).
    """
    t = sp.Symbol("t", positive=True)
    expected_39 = 1 + 39 * t + 878 * t**2 + 13396 * t**3

    a3_4d = mq.class_s_hl_index(
        "A3",
        [("B2", [1] * 5), ("B2", [1] * 5), ("A3", [2, 2])],
        order=3,
        refined=False,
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
    d4_3d = mq.hilbert_series_star_quiver(
        "SO(7)",
        [("C3", [2, 2, 2]), ("C3", [2, 2, 2]), ("D4", [3, 3, 1, 1])],
        order=3,
        refined=False,
    )
    assert sp.expand(a3_4d.expr - expected_39) == 0
    assert sp.expand(a3_3d.expr - expected_39) == 0
    assert sp.expand(d4_4d.expr - expected_39) == 0
    assert sp.expand(d4_3d.expr - expected_39) == 0

    fix_99 = mq.class_s_hl_index(
        "E6", ["F4(a3)_t", "0_t", "E6(a1)"], order=2, refined=False
    )
    assert sp.expand(fix_99.expr - (1 + 234 * t + 25542 * t**2)) == 0

    fix_14 = mq.class_s_hl_index(
        "E6", ["F4_t", "0_t", "2A2"], order=1, refined=False
    )
    assert sp.expand(fix_14.expr - (1 + 326 * t)) == 0

    g2_4d = mq.class_s_hl_index(
        "D4",
        [("G2", "0"), ("G2", "G2(a1)"), ("D4", [3, 3, 1, 1])],
        order=2,
        refined=False,
    )
    g2_3d = mq.hilbert_series_star_quiver(
        "G2",
        [("G2", "0"), ("G2", "G2(a1)"), ("D4", [3, 3, 1, 1])],
        order=2,
        refined=False,
    )
    assert sp.expand(g2_4d.expr - (1 + 16 * t + 158 * t**2)) == 0
    assert sp.expand(g2_3d.expr - (1 + 16 * t + 158 * t**2)) == 0

    a2_4d = mq.class_s_hl_index(
        "A2",
        [
            ("USp(2)", [1, 1]),
            ("USp(2)", [1, 1]),
            ("A2", [1, 1, 1]),
            ("A2", [1, 1, 1]),
        ],
        order=2,
        refined=False,
    )
    a2_3d = mq.hilbert_series_star_quiver(
        "USp(2)",
        [
            ("USp'(2)", [1, 1]),
            ("USp'(2)", [1, 1]),
            ("A2", [1, 1, 1]),
            ("A2", [1, 1, 1]),
        ],
        order=2,
        refined=False,
    )
    assert sp.expand(a2_4d.expr - (1 + 22 * t + 250 * t**2)) == 0
    assert sp.expand(a2_3d.expr - (1 + 22 * t + 250 * t**2)) == 0


def test_twisted_a2n_central_matter_and_bad_quiver_rejection() -> None:
    """Verify twisted `A_4` central matter dressings and `Bad` rejections.

    Tests `extra_fundamentals` and `central_antisymmetrics` on a twisted `A_4`
    3d mirror with central `USp(4)` gauge node (`Beratto:2020wmn`,
    `arXiv:2007.05019`; `Kang:2022zsl`, `arXiv:2207.05764`), as well as
    `ValueError` rejections on `Bad` star-shaped quivers (`min(omega) <= 0`),
    non-simply-laced Class S parents, and odd twisted-puncture counts.
    """
    t = sp.Symbol("t", positive=True)
    a4_legs = [("USp'(4)", [1] * 4), ("USp'(4)", [1] * 4), ("A4", [3, 2])]

    a4_bare = mq.hilbert_series_star_quiver(
        "USp(4)", a4_legs, order=2, refined=False
    )
    a4_dressed = mq.hilbert_series_star_quiver(
        "USp(4)",
        a4_legs,
        extra_fundamentals=1,
        central_antisymmetrics=1,
        order=2,
        refined=False,
    )
    assert (
        sp.expand(
            a4_bare.expr
            - (1 + 21 * t + 2 * t ** sp.Rational(3, 2) + 247 * t**2)
        )
        == 0
    )
    assert (
        sp.expand(
            a4_dressed.expr
            - (1 + 21 * t + 2 * t ** sp.Rational(3, 2) + 231 * t**2)
        )
        == 0
    )

    with pytest.raises(ValueError, match="non-positive selection vector"):
        mq.hilbert_series_star_quiver(
            "SU(3)", [[1, 1, 1], [1, 1, 1]], order=1, refined=False
        )

    with pytest.raises(ValueError, match="non-positive TQFT selection vector"):
        mq.class_s_hl_index(
            "E6", ["F4(a2)_t", "A1_t", "E6(a1)"], order=1, refined=False
        )

    with pytest.raises(ValueError, match="simply-laced"):
        mq.class_s_hl_index("G2", ["0", "0", "A1"], order=1, refined=False)

    with pytest.raises(
        ValueError, match="even number of twisted punctures"
    ):
        mq.class_s_hl_index(
            "E6", ["0_t", "E6(a3)", "E6(a1)"], order=1, refined=False
        )


def test_star_quiver_central_quotient_global_form_and_baryonic_flux() -> None:
    """Verify `central_global_form`, `central_quotient`, and `baryonic_flux`.

    Checks `E_6^(1)` (`SU(3)` central node with three `T[SU(3)]` legs) against
    the direct monopole-sum engine `Quiver.coulomb_hs`:
    - `central_global_form="SU"` restricts to the `SU(3)` coroot lattice
      (`1 + 24*t + 810*t**2`, `SU(3)^3` flavor).
    - `central_quotient=3` restores the `PSU(3)` coweight lattice
      (`1 + 78*t + 2430*t**2`), matching `Quiver.affine("E6").coulomb_hs` with
      `cyclic_quotient={2: 3}`.
    - `baryonic_flux=1` selects the 1-ality sector (`27*t + 810*t**2`), while
      `baryonic_flux=True` grades all 3-ality sectors by `b` and unrefines to
      `1 + 78*t + 2430*t**2`.
    """
    t = sp.Symbol("t", positive=True)
    b = sp.Symbol("b", positive=True)
    legs = [[1, 1, 1]] * 3

    nodes_su = [
        mq.QuiverNode(rank=2, algebra="SU"),
        mq.QuiverNode(rank=2, algebra="U"),
        mq.QuiverNode(rank=1, algebra="U"),
        mq.QuiverNode(rank=2, algebra="U"),
        mq.QuiverNode(rank=1, algebra="U"),
        mq.QuiverNode(rank=2, algebra="U"),
        mq.QuiverNode(rank=1, algebra="U"),
    ]
    edges_su = [
        (0, 1, 1),
        (1, 2, 1),
        (0, 3, 1),
        (3, 4, 1),
        (0, 5, 1),
        (5, 6, 1),
    ]
    q_su_e6 = mq.Quiver(
        nodes_su, edges_su, hs_kwargs={"decoupling_node": False}
    )

    star_su = mq.hilbert_series_star_quiver(
        "SU(3)", legs, central_global_form="SU", order=2, refined=False
    )
    mon_su = q_su_e6.coulomb_hs(order=2, refined=False)
    assert sp.expand(star_su.expr - (1 + 24 * t + 810 * t**2)) == 0
    assert sp.expand(mon_su.expr - (1 + 24 * t + 810 * t**2)) == 0

    star_q3 = mq.hilbert_series_star_quiver(
        "SU(3)",
        legs,
        central_global_form="SU",
        central_quotient=3,
        order=2,
        refined=False,
    )
    aff_q3 = mq.Quiver.affine("E6").coulomb_hs(
        order=2, cyclic_quotient={2: 3}, refined=False
    )
    assert sp.expand(star_q3.expr - (1 + 78 * t + 2430 * t**2)) == 0
    assert sp.expand(aff_q3.expr - (1 + 78 * t + 2430 * t**2)) == 0

    star_b1 = mq.hilbert_series_star_quiver(
        "SU(3)",
        legs,
        central_global_form="SU",
        baryonic_flux=1,
        order=2,
        refined=False,
    )
    assert sp.expand(star_b1.expr - (27 * t + 810 * t**2)) == 0

    star_bf = mq.hilbert_series_star_quiver(
        "SU(3)",
        legs,
        central_global_form="SU",
        baryonic_flux=True,
        order=2,
        refined=True,
    )
    b_only = sp.expand(
        star_bf.expr.subs(
            {
                sym: 1
                for sym in star_bf.expr.free_symbols
                if sym.name not in ("t", "b")
            }
        )
    )
    expected_b = (
        1
        + 24 * t
        + 298 * t**2
        + (27 * t + 594 * t**2) * b
        + (27 * t + 810 * t**2) * b**2
        + 512 * b**3 * t**2
        + 216 * b**4 * t**2
    )
    assert sp.expand(b_only - expected_b) == 0

    aff_bf = mq.Quiver.affine("E6").coulomb_hs(
        order=2, baryonic_flux=True, refined=False
    )
    assert sp.expand(star_bf.unrefine() - (1 + 78 * t + 2430 * t**2)) == 0
    assert sp.expand(aff_bf.expr - (1 + 78 * t + 2430 * t**2)) == 0


def test_kato_levi_truncation_dynkin_flux_and_type_a_extra_matter() -> None:
    """Verify Kato--Levi degree shift, Dynkin flux, & Type A central flavors.

    Covers three literature-grounded regression benchmarks:
    - Non-trivial `(rho, sigma) = ([2, 1, 1], [2, 2])` on `SU(4)` up to
      `order=3` (`1 + 3*t + 5*t**2 + 7*t**3`, matching 3d mirror
      `T_[2, 2]^[2, 1, 1][SU(4)]` Higgs branch, `Cremonesi:2014uva`,
      `arXiv:1410.1548` Sec. 4 and Sec. 5.2.2).
    - Classical `basis="dynkin"` background flux `[1, 0, 0]` on `USp(6)`
      `T^[4, 1, 1](USp(6))` (`7*t**(3/2) + 105*t**(5/2)`, `Cremonesi:2014uva`,
      `arXiv:1410.1548` Sec. 6.2 and Table 11).
    - Central Type A `extra_fundamentals=3` on `SU(3)` glued to two `T[SU(3)]`
      legs (`1 + 16*t + 135*t**2`, matching the direct `(1)-(2)-(SU(3))([3])`
      `-(2)-(1)` monopole sum).
    """
    t = sp.Symbol("t", positive=True)
    t_higgs = sp.Symbol("t")

    su4_unref = mq.t_rho_sigma_coulomb_hs(
        "SU(4)", [2, 1, 1], [2, 2], order=3, refined=False
    )
    su4_ref = mq.t_rho_sigma_coulomb_hs(
        "SU(4)", [2, 1, 1], [2, 2], order=3, refined=True
    )
    su4_mir = mq.t_su([2, 2], [2, 1, 1]).higgs_hs(order=3, refined=False)
    expected_su4 = 1 + 3 * t + 5 * t**2 + 7 * t**3
    expected_su4_h = 1 + 3 * t_higgs + 5 * t_higgs**2 + 7 * t_higgs**3
    assert sp.expand(su4_unref.expr - expected_su4) == 0
    assert sp.expand(su4_ref.unrefine() - expected_su4) == 0
    assert sp.expand(su4_mir.expr - expected_su4_h) == 0

    usp6_dyn = mq.t_rho_sigma_coulomb_hs(
        "USp(6)",
        [1] * 7,
        [4, 1, 1],
        background_flux=[1, 0, 0],
        basis="dynkin",
        order=2.5,
        refined=False,
    )
    expected_usp6 = (
        7 * t ** sp.Rational(3, 2) + 105 * t ** sp.Rational(5, 2)
    )
    assert sp.expand(usp6_dyn.expr - expected_usp6) == 0

    star_su3_flav = mq.hilbert_series_star_quiver(
        "SU(3)",
        [[1, 1, 1], [1, 1, 1]],
        central_global_form="SU",
        extra_fundamentals=3,
        order=2,
        refined=False,
    )
    mon_su3_flav = mq.Quiver(
        "(1)-(2)-(SU(3))([3])-(2)-(1)"
    ).coulomb_hs(order=2, refined=False)
    assert sp.expand(star_su3_flav.expr - (1 + 16 * t + 135 * t**2)) == 0
    assert sp.expand(mon_su3_flav.expr - (1 + 16 * t + 135 * t**2)) == 0


def test_dual_hl_nonzero_weight_refined_class_s_and_exceptional_sigma() -> None:
    """Verify non-zero dual HL weights, refined Class S, & exceptional `sigma`.

    Covers three literature-grounded benchmarks:
    - Non-zero dominant weights on `dual_hall_littlewood_polynomial`:
      `Psi_{A_1}^{[2]}(z_1; t) = z_1**2 + 1 + z_1**(-2) - t` (`basis="dynkin"`
      and `basis="orthogonal"` `[1, -1]`) and `Psi_{U(2)}^{[1, 0]}(x; t) =
      x_1 + x_2`, `Psi_{U(2)}^{[2, 0]}(x; t) = x_1**2 + (1 - t)*x_1*x_2 +
      x_2**2` (`Cremonesi:2014kwa`, `arXiv:1403.0585` Sec. 3.1.2; Macdonald
      Ch. III.2).
    - Refined `class_s_hl_index` on the 3-punctured `A_2` (`T_3`) sphere:
      unrefines to `1 + 78*t` and `identify_algebra()` detects enhanced `"E6"`
      global symmetry (`Gadde:2011uv`, `arXiv:1110.3740`;
      `Cremonesi:2014vla`, `arXiv:1403.2384` Sec. 3.2).
    - Non-trivial exceptional `sigma="A1"` in `t_rho_sigma_coulomb_hs` on
      `G_2`: reproduces the 10-dimensional subregular Richardson / Spaltenstein
      dual orbit closure `G_2(a_1)` (`[2, 0]`, `(1 + t)*(1 + 3*t + 6*t**2 +
      3*t**3 + t**4) / (1 - t)**10 = 1 + 14*t + 104*t**2 + 539*t**3 + O(t**4)`,
      `Hanany:2017ooe`, `arXiv:1709.05818` Sec. 3.5.1 and Table 3) with `"G2"`
      global symmetry, and rejects non-zero `background_flux` with
      `ValueError`.
    """
    t = sp.Symbol("t", positive=True)
    z1 = sp.Symbol("z1", positive=True)
    x1, x2 = sp.symbols("x1 x2", positive=True)

    a1_dyn = mq.dual_hall_littlewood_polynomial(
        "A1", [2], basis="dynkin", order=2, refined=True
    )
    a1_orth = mq.dual_hall_littlewood_polynomial(
        "A1", [1, -1], order=2, refined=True
    )
    assert sp.expand(a1_dyn.expr - (z1**2 + 1 + z1 ** (-2) - t)) == 0
    assert sp.expand(a1_orth.expr - (x1**2 + 1 + x1 ** (-2) - t)) == 0

    u2_10 = mq.dual_hall_littlewood_polynomial(
        "U(2)", [1, 0], order=2, refined=True
    )
    u2_20 = mq.dual_hall_littlewood_polynomial(
        "U(2)", [2, 0], order=2, refined=True
    )
    assert sp.expand(u2_10.expr - (x1 + x2)) == 0
    assert sp.expand(u2_20.expr - (x1**2 + (1 - t) * x1 * x2 + x2**2)) == 0

    t3_ref = mq.class_s_hl_index("A2", [[1, 1, 1]] * 3, order=1, refined=True)
    assert sp.expand(t3_ref.unrefine() - (1 + 78 * t)) == 0
    assert t3_ref.identify_algebra().algebra == "E6"

    g2_sig_unref = mq.t_rho_sigma_coulomb_hs(
        "G2", "0", "A1", order=3, refined=False
    )
    g2_sig_ref = mq.t_rho_sigma_coulomb_hs(
        "G2", "0", "A1", order=1, refined=True
    )
    expected_g2_a1 = 1 + 14 * t + 104 * t**2 + 539 * t**3
    assert sp.expand(g2_sig_unref.expr - expected_g2_a1) == 0
    assert sp.expand(g2_sig_ref.unrefine() - (1 + 14 * t)) == 0
    assert g2_sig_ref.identify_algebra().algebra == "G2"

    with pytest.raises(
        ValueError,
        match="Non-zero background_flux with non-trivial exceptional sigma",
    ):
        mq.t_rho_sigma_coulomb_hs(
            "G2",
            "0",
            "A1",
            background_flux=[1, 0],
            basis="dynkin",
            order=1,
            refined=False,
        )
