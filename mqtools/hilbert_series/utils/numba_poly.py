import numpy as np
import numba as nb
from numba.typed import Dict
from numba import types
import sympy as sp
from collections import defaultdict

@nb.njit
def _mul_core(keys1, vals1, keys2, vals2, out_dict):
    """
    Inner Numba loop for multiplying two sparse polynomials.
    keys: (N, M) array of exponents
    vals: (N,) array of coefficients
    """
    n1 = len(keys1)
    n2 = len(keys2)
    m = keys1.shape[1]
    
    for i in range(n1):
        k1 = keys1[i]
        v1 = vals1[i]
        for j in range(n2):
            k2 = keys2[j]
            v2 = vals2[j]
            
            # Key addition
            new_key = k1 + k2
            
            # Convert to tuple for Dict key (requires constant length in Numba)
            # This is a bit tricky for arbitrary M. 
            # We'll use a fixed-size buffer or just return a flat array and combine in Python.
            pass

@nb.njit(parallel=True)
def multiply_flat_arrays(keys1, vals1, keys2, vals2):
    """
    Returns (result_keys, result_vals) as flat arrays.
    Size is N1 * N2 initially.
    """
    n1 = len(keys1)
    n2 = len(keys2)
    m = keys1.shape[1]
    
    out_keys = np.zeros((n1 * n2, m), dtype=np.int64)
    out_vals = np.zeros(n1 * n2, dtype=np.complex128) # Use complex128 for safety
    
    for i in nb.prange(n1):
        k1 = keys1[i]
        v1 = vals1[i]
        for j in range(n2):
            idx = i * n2 + j
            out_keys[idx] = k1 + keys2[j]
            out_vals[idx] = v1 * vals2[j]
            
    return out_keys, out_vals

@nb.njit
def pack_keys(keys, offset, base):
    n, dim = keys.shape
    packed = np.zeros(n, dtype=np.uint64)
    b = np.uint64(base)
    o = np.int64(offset)
    for i in range(n):
        val = np.uint64(0)
        curr_b = np.uint64(1)
        for j in range(dim):
            val += np.uint64(keys[i, j] + o) * curr_b
            curr_b *= b
        packed[i] = val
    return packed

@nb.njit
def combine_packed(packed, vals, dim, offset, base, eps=1e-12):
    if len(packed) == 0:
        return np.zeros((0, dim), dtype=np.int64), np.zeros(0, dtype=np.complex128)
    
    idx = np.argsort(packed)
    packed_s = packed[idx]
    vals_s = vals[idx]
    
    # First pass: sum values and count unique with non-zero sum
    curr_p = packed_s[0]
    curr_v = vals_s[0]
    unique_count = 0
    
    # We'll use a temporary array to store summed values to avoid re-summing
    summed_vals = np.zeros(len(packed_s), dtype=np.complex128)
    summed_packed = np.zeros(len(packed_s), dtype=np.uint64)
    
    write_idx = 0
    for i in range(1, len(packed_s)):
        if packed_s[i] == curr_p:
            curr_v += vals_s[i]
        else:
            if np.abs(curr_v) > eps:
                summed_vals[write_idx] = curr_v
                summed_packed[write_idx] = curr_p
                write_idx += 1
            curr_p = packed_s[i]
            curr_v = vals_s[i]
            
    # Last one
    if np.abs(curr_v) > eps:
        summed_vals[write_idx] = curr_v
        summed_packed[write_idx] = curr_p
        write_idx += 1
        
    res_keys = np.zeros((write_idx, dim), dtype=np.int64)
    res_vals = np.zeros(write_idx, dtype=np.complex128)
    
    b = np.uint64(base)
    o = np.int64(offset)
    
    for i in range(write_idx):
        tmp_p = summed_packed[i]
        for j in range(dim):
            res_keys[i, j] = np.int64(tmp_p % b) - o
            tmp_p //= b
        res_vals[i] = summed_vals[i]
        
    return res_keys, res_vals

def combine_monomials(keys, vals, eps=1e-12):
    """
    Combines terms with identical exponents by summing their coefficients.
    Uses packing and sorting in Numba for speed. Prunes terms with abs(coeff) < eps.
    """
    n, dim = keys.shape
    if n == 0: return keys, vals
    
    base = 256
    offset = 128
    
    if dim <= 8:
        packed = pack_keys(keys, offset, base)
        return combine_packed(packed, vals, dim, offset, base, eps)
    
    # Fallback to slow method for very high dimensions
    res = defaultdict(complex)
    for k, v in zip(keys, vals):
        res[tuple(k)] += v
    
    new_keys = []
    new_vals = []
    for k, v in res.items():
        if abs(v) > eps:
            new_keys.append(k)
            new_vals.append(v)
            
    if not new_keys:
        return np.zeros((0, dim), dtype=np.int64), np.zeros(0, dtype=np.complex128)
        
    return np.array(new_keys, dtype=np.int64), np.array(new_vals, dtype=np.complex128)

# Polynomial class for Numba-accelerated Higgs HS
class NumbaLaurentPoly:
    def __init__(self, keys, vals, vars):
        # keys: (N, M) int64 array
        # vals: (N,) complex128 array
        # vars: list of Sympy symbols
        self.keys = keys
        self.vals = vals.astype(np.complex128)
        self.vars = vars
        self.var_to_idx = {v: i for i, v in enumerate(vars)}

    @classmethod
    def from_dict(cls, d, vars):
        if not d:
            return cls(np.zeros((0, len(vars)), dtype=np.int64), np.array([], dtype=np.complex128), vars)
        keys = []
        vals = []
        for k, v in d.items():
            keys.append(k)
            vals.append(complex(v))
        return cls(np.array(keys, dtype=np.int64), np.array(vals, dtype=np.complex128), vars)

    @classmethod
    def from_sympy(cls, expr, vars):
        # Convert sympy expression to sparse arrays
        expanded = sp.expand(expr)
        terms = sp.Add.make_args(expanded)
        
        data = defaultdict(complex)
        var_to_idx = {v: i for i, v in enumerate(vars)}
        
        for term in terms:
            coeff, mono = term.as_coeff_Mul()
            # extract exponents
            exponents = [0] * len(vars)
            factors = sp.Mul.make_args(mono)
            for factor in factors:
                if isinstance(factor, sp.Pow):
                    base, exp = factor.as_base_exp()
                    if base in var_to_idx:
                        exponents[var_to_idx[base]] = int(exp)
                elif factor in var_to_idx:
                    exponents[var_to_idx[factor]] = 1
            
            data[tuple(exponents)] += complex(coeff)
            
        return cls.from_dict(data, vars)

    def __mul__(self, other):
        if not isinstance(other, NumbaLaurentPoly):
            # Scalar
            return NumbaLaurentPoly(self.keys, self.vals * complex(other), self.vars)
        
        if self.vars != other.vars:
            raise ValueError("Variables must match for multiplication.")
            
        if len(self.vals) == 0 or len(other.vals) == 0:
            return NumbaLaurentPoly(np.zeros((0, len(self.vars)), dtype=np.int64), np.array([], dtype=np.complex128), self.vars)

        k_out, v_out = multiply_flat_arrays(self.keys, self.vals, other.keys, other.vals)
        k_final, v_final = combine_monomials(k_out, v_out)
        return NumbaLaurentPoly(k_final, v_final, self.vars)

    def __add__(self, other):
        if not isinstance(other, NumbaLaurentPoly):
            # Scalar
            res_keys = list(self.keys)
            res_vals = list(self.vals)
            zero_key = tuple([0] * len(self.vars))
            found = False
            for i, k in enumerate(res_keys):
                if tuple(k) == zero_key:
                    res_vals[i] += float(other)
                    found = True
                    break
            if not found:
                res_keys.append(np.array(zero_key))
                res_vals.append(float(other))
            return NumbaLaurentPoly(np.array(res_keys), np.array(res_vals), self.vars)

        k_out = np.vstack([self.keys, other.keys])
        v_out = np.concatenate([self.vals, other.vals])
        k_final, v_final = combine_monomials(k_out, v_out)
        return NumbaLaurentPoly(k_final, v_final, self.vars)

    def subst_vars_k(self, k):
        return NumbaLaurentPoly(self.keys * k, self.vals, self.vars)

    def get_constant_term(self):
        """Returns the constant term of the polynomial."""
        for i, k in enumerate(self.keys):
            if np.all(k == 0):
                return self.vals[i]
        return 0.0

    def partial_substitute(self, sub_map):
        """
        Substitutes specific variables with values (typically 1.0 for unrefined HS).
        Returns a new NumbaLaurentPoly with fewer variables.
        sub_map: dict {symbol: value}
        """
        sub_indices = {self.var_to_idx[v]: val for v, val in sub_map.items() if v in self.var_to_idx}
        if not sub_indices:
            return self

        remaining_indices = [i for i in range(len(self.vars)) if i not in sub_indices]
        remaining_vars = [self.vars[i] for i in remaining_indices]
        
        new_keys = self.keys[:, remaining_indices]
        new_vals = self.vals.copy()
        
        # Adjust coefficients for variables substituted with values != 1
        for idx, val in sub_indices.items():
            if val == 1.0:
                continue
            # coeff * val^exponent
            exponents = self.keys[:, idx]
            new_vals *= (val ** exponents)
            
        k_final, v_final = combine_monomials(new_keys, new_vals)
        return NumbaLaurentPoly(k_final, v_final, remaining_vars)

    def partial_constant_term(self, integrate_vars):
        """
        Integrates out the specified variables by keeping only terms where their exponents are zero.
        Returns a new NumbaLaurentPoly with fewer variables.
        """
        integrate_indices = [self.var_to_idx[v] for v in integrate_vars if v in self.var_to_idx]
        if not integrate_indices:
            return self

        all_indices = set(range(len(self.vars)))
        integrated_indices = set(integrate_indices)
        remaining_indices = sorted(list(all_indices - integrated_indices))
        
        remaining_vars = [self.vars[i] for i in remaining_indices]
        
        # New keys will have fewer dimensions
        res_data = defaultdict(complex)
        for k, v in zip(self.keys, self.vals):
            if all(k[i] == 0 for i in integrate_indices):
                new_k = tuple(k[i] for i in remaining_indices)
                res_data[new_k] += v
        
        return NumbaLaurentPoly.from_dict(res_data, remaining_vars)

    def to_sympy(self):
        expr = 0
        for k, v in zip(self.keys, self.vals):
            term = float(v)
            for i, var in enumerate(self.vars):
                if k[i] != 0:
                    term *= (var**int(k[i]))
            expr += term
        return expr
