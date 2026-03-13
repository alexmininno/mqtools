import sympy as sp
import numpy as np
import pytest
from mqtools.hilbert_series.algebra.characters import (
    monomial_coefficient,
    char,
    highest_weights_from,
    character_decomposition,
)

def test_monomial_coefficient():
    x, y = sp.symbols('x y')
    expr = 3*x**2*y + 5*x*y**2 + 2
    assert monomial_coefficient(expr, [x, y], [2, 1]) == 3
    assert monomial_coefficient(expr, [x, y], [1, 2]) == 5
    assert monomial_coefficient(expr, [x, y], [0, 0]) == 2
    assert monomial_coefficient(expr, [x, y], [1, 1]) == 0

def test_highest_weights_from_a1():
    # A1 adjoint representation: z^2 + 1 + z^-2
    # But wait, HighestWeightsFrom in Mathematica takes the highest exponents that are non-negative.
    # z^2 + 1 + z^-2 expanded around fugacities.
    z = sp.Symbol('z')
    # Adjoint of A1 is [2] in Dynkin labels. Character is z^2 + 1 + 1/z^2
    expr = z**2 + 1 + z**(-2)
    hw = highest_weights_from(expr, [z], "A1")
    # Exponents are (2,), (0,), (-2,). Only (2,) and (0,) are non-negative.
    # (2,) is higher than (0,) since (2-0)*inv_cartan([2]) = 2 * (1/2) = 1 >= 0.
    assert hw == [(2,)]

def test_character_decomposition_a1():
    z = sp.Symbol('z')
    # Character of [1] is z + 1/z
    # Character of [0] is 1
    # [1] * [1] = [2] + [0]
    # (z + 1/z)^2 = z^2 + 2 + 1/z^2 = (z^2 + 1 + 1/z^2) + 1 = Char([2]) + Char([0])
    expr = sp.expand((z + 1/z)**2)
    decomp = character_decomposition(expr, [z], "A1")
    assert decomp == {(2,): 1, (0,): 1}

def test_character_decomposition_a2():
    z1, z2 = sp.symbols('z1 z2')
    # Fundamental [1, 0] of A2
    char_10 = char("A2", [1, 0], [z1, z2])
    # Adjoint [1, 1] of A2
    char_11 = char("A2", [1, 1], [z1, z2])
    
    expr = sp.expand(2 * char_10 + 3 * char_11)
    decomp = character_decomposition(expr, [z1, z2], "A2")
    assert decomp == {(1, 0): 2, (1, 1): 3}

if __name__ == "__main__":
    pytest.main([__file__])
