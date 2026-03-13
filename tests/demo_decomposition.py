import sympy as sp
from mqtools.hilbert_series.algebra.characters import (
    monomial_coefficient,
    char,
    highest_weights_from,
    character_decomposition,
)

def demo():
    print("--- Monomial Coefficient Demo ---")
    x, y = sp.symbols('x y')
    expr = 3*x**2*y + 5*x*y**2 + 2
    print(f"Expression: {expr}")
    print(f"Coefficient of x^2*y^1: {monomial_coefficient(expr, [x, y], [2, 1])}")
    print(f"Coefficient of x^1*y^2: {monomial_coefficient(expr, [x, y], [1, 2])}")
    print()

    print("--- Highest Weights Identification (A1/SU2) ---")
    z = sp.Symbol('z')
    # Adjoint of A1: [2] -> z^2 + 1 + 1/z^2
    expr_a1 = z**2 + 1 + z**(-2)
    print(f"A1 Adjoint Character: {expr_a1}")
    hw = highest_weights_from(expr_a1, [z], "A1")
    print(f"Highest weights found: {hw}")
    print()

    print("--- Character Decomposition (A1/SU2) ---")
    # (z + 1/z)^2 = z^2 + 2 + 1/z^2 = Char([2]) + Char([0])
    expr_prod = sp.expand((z + 1/z)**2)
    print(f"Target Expression: (z + 1/z)^2 = {expr_prod}")
    decomp = character_decomposition(expr_prod, [z], "A1")
    print(f"Decomposition result: {decomp}")
    print()

    print("--- Character Decomposition (A2/SU3) ---")
    z1, z2 = sp.symbols('z1 z2')
    # Let's decompose 2*[1,0] + 3*[1,1]
    c10 = char("A2", [1, 0], [z1, z2])
    c11 = char("A2", [1, 1], [z1, z2])
    expr_a2 = sp.expand(2*c10 + 3*c11)
    print(f"Target Expression: 2*Char([1,0]) + 3*Char([1,1])")
    print(f"Polynomial order: {sp.total_degree(expr_a2)}")
    decomp_a2 = character_decomposition(expr_a2, [z1, z2], "A2")
    print(f"Decomposition result: {decomp_a2}")

if __name__ == "__main__":
    demo()
