import sympy as sp

z0, z2 = sp.symbols('z0 z2')
expr = (z0**2 * z2**2)**sp.Rational(1, 2)

expr4, reps = sp.posify(expr)
expr4 = expr4.subs(reps)
print("posify and replace:", expr4)
