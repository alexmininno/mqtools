"""Centers, fundamental groups, and global forms of compact Lie groups.

Constructs the center lattice `Z(G_sc) ~= P^v / Q^v` of any compact
simply-connected semisimple Lie group `G_sc` via the integer Smith Normal Form
of its Cartan matrix, enumerates all global Lie group forms `G = G_sc / Z_quot`
(including diagonal central quotients of semisimple direct products), and
evaluates representation center charges and admissibility.
"""

from __future__ import annotations

import itertools
import math
import numbers
import re
from collections.abc import Iterable, Sequence
from fractions import Fraction
from typing import TYPE_CHECKING, Any

import numpy as np

from .properties import (
    canonicalize_algebra,
    dynkin_bourbaki_to_slansky,
    dynkin_slansky_to_bourbaki,
    kac_marks,
    rank_of,
)
from .representations import HighestWeight, Representation
from .root_space import RootSpace


if TYPE_CHECKING:
    from pathlib import Path

    from .anomalies import LiftingObstruction
    from .automorphisms import KacAutomorphism

__all__ = [
    "GlobalLieGroup",
    "LieGroupCenter",
    "adjoint_group",
    "center_of",
    "global_forms",
    "lie_group",
    "simply_connected_group",
]


def _format_abelian_factors(factors: Sequence[int]) -> str:
    """Format abelian invariant factors into a `mqtools` finite-group label.

    Args:
        factors (Sequence[int]): Positive integer invariant factors `> 1`.

    Returns:
        str: `"1"` when `factors` is empty, else `" x ".join(f"Z{f}" ...)`.
    """
    clean = [int(f) for f in factors if int(f) > 1]
    if not clean:
        return "1"
    return " x ".join(f"Z{f}" for f in clean)


def _smith_normal_form_rect(
    mat: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute the exact integer Smith Normal Form `U @ mat @ V = S`.

    Args:
        mat (np.ndarray): Integer `m x n` matrix.

    Returns:
        tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]: Unimodular left
        multiplier `U` (`m x m`), exact integer inverse `U_inv` (`m x m`),
        diagonal Smith matrix `S` (`m x n` with non-negative diagonal entries
        `d_1 | d_2 | ...`), and unimodular right multiplier `V` (`n x n`).
    """
    s_mat = np.array(mat, dtype=object)
    m, n = s_mat.shape
    u_mat = np.eye(m, dtype=object)
    u_inv = np.eye(m, dtype=object)
    v_mat = np.eye(n, dtype=object)

    def _swap_rows(r1: int, r2: int) -> None:
        """Swap rows `r1` and `r2` across `s_mat`, `u_mat`, and `u_inv`.

        Args:
            r1 (int): First row index.
            r2 (int): Second row index.
        """
        if r1 == r2:
            return
        s_mat[[r1, r2], :] = s_mat[[r2, r1], :]
        u_mat[[r1, r2], :] = u_mat[[r2, r1], :]
        u_inv[:, [r1, r2]] = u_inv[:, [r2, r1]]

    def _swap_cols(c1: int, c2: int) -> None:
        """Swap columns `c1` and `c2` across `s_mat` and `v_mat`.

        Args:
            c1 (int): First column index.
            c2 (int): Second column index.
        """
        if c1 == c2:
            return
        s_mat[:, [c1, c2]] = s_mat[:, [c2, c1]]
        v_mat[:, [c1, c2]] = v_mat[:, [c2, c1]]

    def _neg_row(r_idx: int) -> None:
        """Negate row `r_idx` in `s_mat`/`u_mat` and column `r_idx` of `u_inv`.

        Args:
            r_idx (int): Target row index.
        """
        s_mat[r_idx, :] = -s_mat[r_idx, :]
        u_mat[r_idx, :] = -u_mat[r_idx, :]
        u_inv[:, r_idx] = -u_inv[:, r_idx]

    def _add_row(dst: int, src: int, mult: int) -> None:
        """Add `mult` times row `src` to row `dst` across `s_mat` and `u_mat`.

        Args:
            dst (int): Destination row index.
            src (int): Source row index.
            mult (int): Integer multiple.
        """
        if mult == 0:
            return
        s_mat[dst, :] = s_mat[dst, :] + mult * s_mat[src, :]
        u_mat[dst, :] = u_mat[dst, :] + mult * u_mat[src, :]
        u_inv[:, src] = u_inv[:, src] - mult * u_inv[:, dst]

    def _add_col(dst: int, src: int, mult: int) -> None:
        """Add `mult` times column `src` to column `dst` while updating `v_mat`.

        Args:
            dst (int): Destination column index.
            src (int): Source column index.
            mult (int): Integer multiple.
        """
        if mult == 0:
            return
        s_mat[:, dst] = s_mat[:, dst] + mult * s_mat[:, src]
        v_mat[:, dst] = v_mat[:, dst] + mult * v_mat[:, src]

    limit = min(m, n)
    p = 0
    while p < limit:
        best_pos: tuple[int, int] | None = None
        best_abs: int | None = None
        for i in range(p, m):
            for j in range(p, n):
                val = abs(int(s_mat[i, j]))
                if val > 0 and (best_abs is None or val < best_abs):
                    best_abs = val
                    best_pos = (i, j)
        if best_pos is None:
            break

        _swap_rows(p, best_pos[0])
        _swap_cols(p, best_pos[1])
        if int(s_mat[p, p]) < 0:
            _neg_row(p)

        changed = True
        while changed:
            changed = False
            piv = int(s_mat[p, p])
            for i in range(p + 1, m):
                if int(s_mat[i, p]) != 0:
                    q = int(s_mat[i, p]) // piv
                    _add_row(i, p, -q)
                    if int(s_mat[i, p]) != 0:
                        _swap_rows(p, i)
                        if int(s_mat[p, p]) < 0:
                            _neg_row(p)
                        piv = int(s_mat[p, p])
                        changed = True
            for j in range(p + 1, n):
                if int(s_mat[p, j]) != 0:
                    q = int(s_mat[p, j]) // piv
                    _add_col(j, p, -q)
                    if int(s_mat[p, j]) != 0:
                        _swap_cols(p, j)
                        if int(s_mat[p, p]) < 0:
                            _neg_row(p)
                        piv = int(s_mat[p, p])
                        changed = True
            if changed:
                continue

            piv = int(s_mat[p, p])
            bad_row: int | None = None
            for i in range(p + 1, m):
                for j in range(p + 1, n):
                    if int(s_mat[i, j]) % piv != 0:
                        bad_row = i
                        break
                if bad_row is not None:
                    break
            if bad_row is not None:
                _add_row(p, bad_row, 1)
                changed = True

        p += 1

    return (
        u_mat.astype(int),
        u_inv.astype(int),
        s_mat.astype(int),
        v_mat.astype(int),
    )


def _abelian_subquotient_snf(
    ambient_factors: tuple[int, ...],
    top_elements: Sequence[tuple[int, ...]],
    bottom_elements: Sequence[tuple[int, ...]],
) -> tuple[tuple[int, ...], Any]:
    """Compute invariant factors and projection map for `H_top / H_bottom`.

    Both `H_top` and `H_bottom` (`H_bottom subset H_top`) are subgroups of
    `Z_{f_1} x ... x Z_{f_s}` where `ambient_factors = (f_1, ..., f_s)`.

    Args:
        ambient_factors (tuple[int, ...]): Moduli `(f_1, ..., f_s)` of the
            ambient finite abelian group.
        top_elements (Sequence[tuple[int, ...]]): Elements generating `H_top`.
        bottom_elements (Sequence[tuple[int, ...]]): Elements generating
            `H_bottom subset H_top`.

    Returns:
        tuple[tuple[int, ...], Any]: Tuple `(factors, projector)` where
        `factors` are the Smith invariant factors `> 1` of `H_top / H_bottom`,
        and `projector(z)` maps any `z in H_top` to its canonical tuple in
        `prod_q Z_{factors[q]}`.
    """
    s = len(ambient_factors)
    if s == 0:
        return (), lambda _z: ()

    diag_f = np.diag([int(f) for f in ambient_factors])
    top_cols = [np.array(z, dtype=int) for z in top_elements if any(z)]
    mat_top = (
        np.column_stack([*top_cols, diag_f]) if top_cols else diag_f.copy()
    )
    u_top, _, s_top, _ = _smith_normal_form_rect(mat_top)
    d_top = np.array([int(s_top[i, i]) for i in range(s)], dtype=int)

    def _to_top_coords(vec: np.ndarray) -> np.ndarray:
        """Express an integer lift `vec` in the Smith basis of `H_top`.

        Args:
            vec (np.ndarray): Integer lift vector in `Z^s`.

        Returns:
            np.ndarray: Integer coordinate vector in the `H_top` lattice basis.
        """
        num = u_top @ vec
        return np.array([int(num[i]) // int(d_top[i]) for i in range(s)])

    bot_cols = [np.array(z, dtype=int) for z in bottom_elements if any(z)]
    mat_bot_raw = (
        np.column_stack([*bot_cols, diag_f]) if bot_cols else diag_f.copy()
    )
    mat_rel = np.column_stack(
        [_to_top_coords(mat_bot_raw[:, j]) for j in range(mat_bot_raw.shape[1])]
    )
    u_rel, _, s_rel, _ = _smith_normal_form_rect(mat_rel)
    active = [(i, int(s_rel[i, i])) for i in range(s) if int(s_rel[i, i]) > 1]
    out_factors = tuple(mod_i for _, mod_i in active)

    def _project(z: Sequence[int]) -> tuple[int, ...]:
        """Project an element `z in H_top` onto `H_top / H_bottom`.

        Args:
            z (Sequence[int]): Element tuple in `H_top`.

        Returns:
            tuple[int, ...]: Canonical residue tuple modulo `out_factors`.
        """
        coords = u_rel @ _to_top_coords(np.array(z, dtype=int))
        return tuple(int(coords[idx]) % mod_i for idx, mod_i in active)

    return out_factors, _project


def _normalize_semisimple_components(
    algebra: str | Any,
    slansky: bool | None = None,
) -> tuple[str, list[str], bool]:
    """Normalize a simple or semisimple Lie algebra into simple Cartan factors.

    Expands `"D2"` / `"SO(4)"` into `["A1", "A1"]` so group centers and outer
    automorphisms operate on explicit simple `SU(2)` factors.

    Args:
        algebra (str | Any): Simple or semisimple Lie algebra identifier or
            `RootSpace`.
        slansky (bool | None, optional): Slansky numbering flag, or `None` to
            inherit `algebra.slansky` when available. Defaults to None.

    Returns:
        tuple[str, list[str], bool]: Canonical semisimple string, list of
        simple component labels, and resolved `use_slansky` boolean.

    Raises:
        ValueError: If `algebra` contains abelian `"U1"` or zero-rank `"A0"`
            factors.
    """
    use_slansky = (
        bool(getattr(algebra, "slansky", False))
        if slansky is None
        else bool(slansky)
    )
    raw = (
        re.sub(r"\^\(\s*1\s*\)\s*$", "", algebra.strip())
        if isinstance(algebra, str)
        else algebra
    )
    canon = canonicalize_algebra(raw)
    raw_comps = [c.strip() for c in canon.split("+") if c.strip()]
    comps: list[str] = []
    for c in raw_comps:
        if c == "U1":
            raise ValueError(
                "Compact semisimple group centers and global forms do not "
                f"accept abelian u(1) factors (got {canon!r})."
            )
        if c == "A0":
            raise ValueError(
                "Compact semisimple group centers and global forms require "
                f"positive rank (got {algebra!r})."
            )
        if c == "D2":
            comps.extend(["A1", "A1"])
        else:
            rank_of(c)
            comps.append(c)
    if not comps:
        raise ValueError(f"Empty Lie algebra specification: {algebra!r}.")
    return " + ".join(comps), comps, use_slansky


class LieGroupCenter:
    """Center `Z(G_sc) ~= P^v / Q^v` of a compact simply-connected Lie group.

    Encapsulates the coweight-modulo-coroot quotient of a simple or semisimple
    Lie algebra `g` via the integer Smith Normal Form `U A V = diag(d_1, ...,
    d_R)` of its Cartan matrix `A[i, j] = <alpha_i, alpha_j^v>`.
    """

    def __init__(
        self,
        algebra: str | RootSpace,
        *,
        slansky: bool | None = None,
    ) -> None:
        """Initialize the center lattice `P^v / Q^v` for `algebra`.

        Args:
            algebra (str | RootSpace): Simple or semisimple Lie algebra
                specification (`"A2"`, `"D4"`, `"E6"`, `"A2 + A1"`).
            slansky (bool | None, optional): If True, order fundamental
                coweights and weights in the Slansky convention. When `None`,
                inherits `algebra.slansky` if `algebra` is a `RootSpace`, else
                defaults to False. Defaults to None.
        """
        canon, comps, use_slansky = _normalize_semisimple_components(
            algebra, slansky=slansky
        )
        self.algebra: str = canon
        self.components: tuple[str, ...] = tuple(comps)
        self.slansky: bool = use_slansky
        self.root_space: RootSpace = RootSpace(canon, slansky=use_slansky)
        self.rank: int = self.root_space.rank
        self._cartan: np.ndarray = self.root_space.cartan_matrix.copy()

        u_mat, u_inv, s_mat, v_mat = _smith_normal_form_rect(self._cartan)
        self._u: np.ndarray = u_mat
        self._u_inv: np.ndarray = u_inv
        self._v: np.ndarray = v_mat
        self._diag: tuple[int, ...] = tuple(
            int(s_mat[i, i]) for i in range(self.rank)
        )
        self._active_rows: tuple[int, ...] = tuple(
            i for i, d in enumerate(self._diag) if d > 1
        )
        self.invariant_factors: tuple[int, ...] = tuple(
            self._diag[i] for i in self._active_rows
        )
        self.order: int = math.prod(self.invariant_factors)
        self.group_name: str = _format_abelian_factors(self.invariant_factors)

        # Minuscule fundamental coweight indices (1-based across 1..rank)
        min_nodes: list[int] = []
        offset = 0
        for comp in self.components:
            marks = kac_marks(
                comp,
                twist=1,
                dual=False,
                include_affine=True,
                slansky=self.slansky,
            )
            r_c = rank_of(comp)
            for idx_1b in range(1, r_c + 1):
                if marks[idx_1b] == 1:
                    min_nodes.append(offset + idx_1b)
            offset += r_c
        self.minuscule_nodes: tuple[int, ...] = tuple(min_nodes)

    @property
    def identity(self) -> tuple[int, ...]:
        """Return the identity element `0` of `Z(G_sc)`.

        Returns:
            tuple[int, ...]: Zero tuple aligned with `self.invariant_factors`.
        """
        return (0,) * len(self.invariant_factors)

    @property
    def elements(self) -> tuple[tuple[int, ...], ...]:
        """Return all elements of `Z(G_sc)` in lexicographic order.

        Returns:
            tuple[tuple[int, ...], ...]: Tuple of element coordinate tuples in
            `prod_p Z_{invariant_factors[p]}`.
        """
        if not self.invariant_factors:
            return ((),)
        ranges = [range(f) for f in self.invariant_factors]
        return tuple(
            tuple(int(x) for x in el) for el in itertools.product(*ranges)
        )

    def add(self, z1: Sequence[int], z2: Sequence[int]) -> tuple[int, ...]:
        """Multiply two central elements (written additively in `P^v / Q^v`).

        Args:
            z1 (Sequence[int]): First element in `self.elements`.
            z2 (Sequence[int]): Second element in `self.elements`.

        Returns:
            tuple[int, ...]: Sum `(z1 + z2) mod invariant_factors`.
        """
        v1 = self._validate_element(z1)
        v2 = self._validate_element(z2)
        return tuple(
            (a + b) % f
            for a, b, f in zip(v1, v2, self.invariant_factors, strict=True)
        )

    def scale(self, scalar: int, z: Sequence[int]) -> tuple[int, ...]:
        """Compute `scalar * z` in the additive group `Z(G_sc)`.

        Args:
            scalar (int): Integer multiplier `k` (corresponding to `z^k`).
            z (Sequence[int]): Center element in `self.elements`.

        Returns:
            tuple[int, ...]: Scaled element `(scalar * z)` modulo
            `self.invariant_factors`.

        Raises:
            TypeError: If `scalar` or an entry of `z` is a `bool` or `float`.
        """
        vz = self._validate_element(z)
        if isinstance(scalar, bool) or not isinstance(scalar, numbers.Integral):
            raise TypeError(
                f"scalar must be an integer, got {type(scalar).__name__}: "
                f"{scalar!r}."
            )
        k = int(scalar)
        return tuple(
            (k * a) % f for a, f in zip(vz, self.invariant_factors, strict=True)
        )

    def element_order(self, z: Sequence[int]) -> int:
        """Return the multiplicative order of `z` in `Z(G_sc)`.

        Args:
            z (Sequence[int]): Center element in `self.elements`.

        Returns:
            int: Positive integer order dividing `self.order`.
        """
        vz = self._validate_element(z)
        if not vz:
            return 1
        ords = [
            f // math.gcd(a, f) if a != 0 else 1
            for a, f in zip(vz, self.invariant_factors, strict=True)
        ]
        return math.lcm(*ords)

    def _validate_element(self, z: Sequence[int]) -> tuple[int, ...]:
        """Validate and reduce a coordinate tuple into `self.elements`.

        Args:
            z (Sequence[int]): Candidate coordinate sequence.

        Returns:
            tuple[int, ...]: Reduced canonical center element tuple.

        Raises:
            TypeError: If an entry of `z` is a `bool` or non-integral value.
            ValueError: If `len(z)` mismatches `len(self.invariant_factors)`.
        """
        if isinstance(z, (str, bytes)) or not isinstance(z, Sequence):
            raise TypeError(
                f"Center element must be a sequence of integers, got {z!r}."
            )
        for x in z:
            if isinstance(x, bool) or not isinstance(x, numbers.Integral):
                raise TypeError(
                    f"Center element coordinates must be integers, got "
                    f"{type(x).__name__}: {x!r}."
                )
        tup = tuple(int(x) for x in z)
        if len(tup) != len(self.invariant_factors):
            raise ValueError(
                f"Center element {tup!r} length must match invariant_factors "
                f"{self.invariant_factors!r}."
            )
        return tuple(
            a % f for a, f in zip(tup, self.invariant_factors, strict=True)
        )

    def project_coweight(self, coweight: Sequence[int]) -> tuple[int, ...]:
        """Project a fundamental-coweight vector `c in P^v` onto `P^v / Q^v`.

        Args:
            coweight (Sequence[int]): Integer coefficients `(c_1, ..., c_R)` of
                `sum_{i=1..R} c_i omega_i^v`.

        Returns:
            tuple[int, ...]: Canonical image `[c]` in `self.elements`.

        Raises:
            TypeError: If an entry of `coweight` is a `bool` or `float`.
            ValueError: If `len(coweight)` does not equal `self.rank`.
        """
        if isinstance(coweight, (str, bytes)) or not isinstance(
            coweight, Sequence
        ):
            raise TypeError(
                f"Coweight must be a sequence of integers, got {coweight!r}."
            )
        for x in coweight:
            if isinstance(x, bool) or not isinstance(x, numbers.Integral):
                raise TypeError(
                    f"Coweight entries must be integers, got "
                    f"{type(x).__name__}: {x!r}."
                )
        c_vec = np.array([int(x) for x in coweight], dtype=int)
        if c_vec.shape != (self.rank,):
            raise ValueError(
                f"Coweight length ({c_vec.size}) must equal algebra rank "
                f"({self.rank})."
            )
        uc = self._u @ c_vec
        return tuple(
            int(uc[row]) % int(self._diag[row]) for row in self._active_rows
        )

    def coweight_representative(
        self, element: Sequence[int]
    ) -> tuple[int, ...]:
        """Return a minimal coweight `(c_1, ..., c_R)` representing `element`.

        Prefers single minuscule fundamental coweights `omega_i^v` (or direct
        sums of minuscule coweights across simple factors) whenever possible,
        falling back to the exact integer Smith lift `U^-1 z`.

        Args:
            element (Sequence[int]): Target center element in `self.elements`.

        Returns:
            tuple[int, ...]: Integer coweight vector `(c_1, ..., c_R)` whose
            projection under `project_coweight` equals `element`.
        """
        target = self._validate_element(element)
        if target == self.identity:
            return (0,) * self.rank

        # Factor-wise minuscule search guarantees minimal non-negative support
        factor_choices: list[list[tuple[int, ...]]] = []
        offset = 0
        for comp in self.components:
            r_c = rank_of(comp)
            zero_c = (0,) * r_c
            opts = [zero_c]
            marks = kac_marks(
                comp,
                twist=1,
                dual=False,
                include_affine=True,
                slansky=self.slansky,
            )
            for idx_1b in range(1, r_c + 1):
                if marks[idx_1b] == 1:
                    vec = tuple(1 if j == idx_1b - 1 else 0 for j in range(r_c))
                    opts.append(vec)
            factor_choices.append(opts)
            offset += r_c

        # Cap the multi-factor Cartesian search over minuscule coweight choices
        # at 4096 tuples so high-component semisimple direct sums stay
        # sub-millisecond before falling back to the O(R^2) Smith lift U^-1 z.
        if math.prod(len(ch) for ch in factor_choices) <= 4096:
            for combo in itertools.product(*factor_choices):
                flat = tuple(x for part in combo for x in part)
                if self.project_coweight(flat) == target:
                    return flat

        full_u_vec = np.zeros(self.rank, dtype=int)
        for pos, row in enumerate(self._active_rows):
            full_u_vec[row] = target[pos]
        c_lift = self._u_inv @ full_u_vec
        return tuple(int(x) for x in c_lift.tolist())

    def character_phase(
        self,
        weight: Representation | HighestWeight | Sequence[int],
        element: Sequence[int],
        *,
        slansky: bool | None = None,
    ) -> Fraction:
        """Compute the central character phase `<lambda, z> mod 1` in `[0, 1)`.

        A central element `z = exp(2 pi i c_z) in Z(G_sc)` acts on the
        irreducible representation of highest weight `lambda` by the scalar
        `exp(2 pi i * phase)`, where `phase = lambda^T A^-1 c_z mod 1`.

        Args:
            weight (Representation | HighestWeight | Sequence[int]): Highest
                weight specification (or `Representation` instance).
            element (Sequence[int]): Center element in `self.elements`.
            slansky (bool | None, optional): Numbering convention of `weight`
                when supplied as a raw sequence. When `None`, inherits from
                `weight` if bound, else uses `self.slansky`. Defaults to None.

        Returns:
            Fraction: Exact rational phase in `[0, 1)` such that `0` denotes
            trivial central action.

        Raises:
            TypeError: If weight coordinates contain booleans or floats.
            ValueError: If `weight` has a mismatched bound algebra or length
                differing from `self.rank`.
        """
        target = self._validate_element(element)
        if isinstance(weight, Representation):
            w_alg, _, _ = _normalize_semisimple_components(weight.algebra)
            if w_alg != self.algebra:
                raise ValueError(
                    f"Representation algebra {weight.algebra!r} does not "
                    f"match LieGroupCenter algebra {self.algebra!r}."
                )
            w_sl = weight.root_space.slansky
            w_tup = tuple(int(x) for x in weight.highest_weight)
        elif isinstance(weight, HighestWeight):
            if weight.algebra:
                w_alg, _, _ = _normalize_semisimple_components(weight.algebra)
                if w_alg != self.algebra:
                    raise ValueError(
                        f"HighestWeight algebra {weight.algebra!r} does not "
                        f"match LieGroupCenter algebra {self.algebra!r}."
                    )
                w_sl = bool(
                    getattr(
                        weight,
                        "slansky",
                        getattr(weight, "_slansky", self.slansky),
                    )
                )
            else:
                w_sl = self.slansky if slansky is None else bool(slansky)
            w_tup = tuple(int(x) for x in weight)
        elif getattr(weight, "root_space", None) is not None:
            w_alg, _, _ = _normalize_semisimple_components(
                weight.root_space.algebra
            )
            if w_alg != self.algebra:
                raise ValueError(
                    f"RepSum algebra {weight.root_space.algebra!r} does not "
                    f"match LieGroupCenter algebra {self.algebra!r}."
                )
            raise TypeError(
                "character_phase expects a single irreducible representation "
                "or weight tuple, not a RepSum."
            )
        else:
            w_sl = self.slansky if slansky is None else bool(slansky)
            raw_seq = list(weight)
            if (
                len(raw_seq) > 0
                and isinstance(raw_seq[0], Sequence)
                and not isinstance(raw_seq[0], (str, bytes))
            ):
                if len(raw_seq) != len(self.components):
                    raise ValueError(
                        f"Nested composite weight has {len(raw_seq)} "
                        f"factor(s), expected {len(self.components)} for "
                        f"{self.algebra!r}."
                    )
                flat_w: list[int] = []
                for idx, (seg_raw, comp) in enumerate(
                    zip(raw_seq, self.components, strict=True)
                ):
                    if not isinstance(seg_raw, Sequence) or isinstance(
                        seg_raw, (str, bytes)
                    ):
                        raise ValueError(
                            f"Factor {idx} of composite weight must be a "
                            f"sequence of Dynkin integers, got {seg_raw!r}."
                        )
                    r_c = rank_of(comp)
                    for x in seg_raw:
                        if isinstance(x, bool) or not isinstance(
                            x, numbers.Integral
                        ):
                            raise TypeError(
                                f"Weight coordinates must be integers, got "
                                f"{type(x).__name__}: {x!r}."
                            )
                    seg_ints = [int(x) for x in seg_raw]
                    if len(seg_ints) != r_c:
                        raise ValueError(
                            f"Factor {idx} ({comp!r}) expects {r_c} Dynkin "
                            f"label(s), got {len(seg_ints)}."
                        )
                    flat_w.extend(seg_ints)
                w_tup = tuple(flat_w)
            else:
                for x in raw_seq:
                    if isinstance(x, bool) or not isinstance(
                        x, numbers.Integral
                    ):
                        raise TypeError(
                            f"Weight coordinates must be integers, got "
                            f"{type(x).__name__}: {x!r}."
                        )
                w_tup = tuple(int(x) for x in raw_seq)

        if len(w_tup) != self.rank:
            raise ValueError(
                f"Weight length ({len(w_tup)}) must match algebra rank "
                f"({self.rank})."
            )

        if w_sl != self.slansky:
            converted: list[int] = []
            offset = 0
            for comp in self.components:
                r_c = rank_of(comp)
                seg = w_tup[offset : offset + r_c]
                seg_conv = (
                    dynkin_bourbaki_to_slansky(comp, seg)
                    if self.slansky
                    else dynkin_slansky_to_bourbaki(comp, seg)
                )
                converted.extend(int(x) for x in seg_conv)
                offset += r_c
            w_tup = tuple(converted)

        c_rep = np.array(self.coweight_representative(target), dtype=int)
        # Solve A @ m_rat = c_rep via cached Smith form A = U^-1 S V^-1:
        # w^T A^-1 c_rep = (w^T V) S^-1 (U c_rep).
        w_v = np.array(w_tup, dtype=int) @ self._v
        u_c = self._u @ c_rep
        total = Fraction(0, 1)
        for i in range(self.rank):
            total += Fraction(int(w_v[i]) * int(u_c[i]), self._diag[i])
        return total - math.floor(total)

    def generate_subgroup(
        self, generators: Iterable[Sequence[int]]
    ) -> tuple[tuple[int, ...], ...]:
        """Return the closed subgroup of `Z(G_sc)` generated by `generators`.

        Args:
            generators (Iterable[Sequence[int]]): Generating center elements.

        Returns:
            tuple[tuple[int, ...], ...]: Sorted tuple of elements forming the
            closed subgroup.
        """
        gens = [self._validate_element(g) for g in generators]
        sub: set[tuple[int, ...]] = {self.identity}
        queue = [self.identity]
        while queue:
            cur = queue.pop()
            for g in gens:
                nxt = self.add(cur, g)
                if nxt not in sub:
                    sub.add(nxt)
                    queue.append(nxt)
        return tuple(sorted(sub))

    def subgroups(self) -> tuple[tuple[tuple[int, ...], ...], ...]:
        """Enumerate all closed subgroups `Z_quot subset Z(G_sc)`.

        Returns:
            tuple[tuple[tuple[int, ...], ...], ...]: Subgroups ordered by
            cardinality and lexicographic element list.
        """
        if len(self.invariant_factors) == 0:
            return (((),),)
        if len(self.invariant_factors) == 1:
            n = self.invariant_factors[0]
            divs = [d for d in range(1, n + 1) if n % d == 0]
            res: list[tuple[tuple[int, ...], ...]] = []
            for d in sorted(divs):
                step = n // d
                sub = tuple((k * step,) for k in range(d))
                res.append(sub)
            return tuple(res)

        all_elems = self.elements
        found: set[tuple[tuple[int, ...], ...]] = {(self.identity,)}
        frontier = [(self.identity,)]
        while frontier:
            cur_sub = frontier.pop()
            cur_set = set(cur_sub)
            for g in all_elems:
                if g in cur_set:
                    continue
                merged = self.generate_subgroup([*cur_sub, g])
                if merged not in found:
                    found.add(merged)
                    frontier.append(merged)
        return tuple(sorted(found, key=lambda sg: (len(sg), sg)))

    def summary(self) -> str:
        """Return a multi-line text summary of `LieGroupCenter`.

        Returns:
            str: Formatted ASCII summary of algebra, group structure, order,
            and minuscule nodes.
        """
        lines = [
            f"LieGroupCenter({self.algebra})",
            f"  Center group      : {self.group_name} (order {self.order})",
            f"  Invariant factors : {self.invariant_factors}",
            f"  Minuscule nodes   : {self.minuscule_nodes}",
            f"  Elements          : {self.elements}",
        ]
        return "\n".join(lines)

    def _repr_latex_(self) -> str:
        """Return inline LaTeX summary of `LieGroupCenter` for Jupyter.

        Returns:
            str: LaTeX math string summarizing `Z(G_sc)`.
        """
        grp_tex = (
            "1"
            if self.group_name == "1"
            else r" \times ".join(
                rf"\mathbb{{Z}}_{{{f}}}" for f in self.invariant_factors
            )
        )
        return (
            rf"$Z(\widetilde{{G}}({self.algebra})) \cong {grp_tex} "
            rf"\quad (|Z| = {self.order})$"
        )

    def _repr_html_(self) -> str:
        """Return HTML diagnostic table of `LieGroupCenter` for Jupyter.

        Returns:
            str: HTML table string.
        """
        return (
            "<div style='margin:4px 0'>"
            f"<strong>LieGroupCenter({self.algebra})</strong>"
            "<table style='border-collapse:collapse;margin-top:4px'>"
            "<tr><td style='padding:2px 8px'><strong>Center</strong></td>"
            f"<td style='padding:2px 8px'>{self.group_name} "
            f"(order {self.order})</td></tr>"
            "<tr><td style='padding:2px 8px'><strong>Minuscule nodes"
            "</strong></td>"
            f"<td style='padding:2px 8px'>{self.minuscule_nodes}</td></tr>"
            "<tr><td style='padding:2px 8px'><strong>Elements</strong></td>"
            f"<td style='padding:2px 8px'>{self.elements}</td></tr>"
            "</table></div>"
        )

    def in_bourbaki(self) -> LieGroupCenter:
        """Return an equivalent `LieGroupCenter` in Bourbaki coweight order.

        Returns:
            LieGroupCenter: Instance with `slansky=False`.
        """
        if not self.slansky:
            return self
        return LieGroupCenter(self.algebra, slansky=False)

    def in_slansky(self) -> LieGroupCenter:
        """Return an equivalent `LieGroupCenter` in Slansky coweight order.

        Returns:
            LieGroupCenter: Instance with `slansky=True`.
        """
        if self.slansky:
            return self
        return LieGroupCenter(self.algebra, slansky=True)

    def __eq__(self, other: object) -> bool:
        """Compare two `LieGroupCenter` instances by canonical algebra.

        Args:
            other (object): Object to compare against.

        Returns:
            bool: True if both describe the center of the same Lie algebra.
        """
        if not isinstance(other, LieGroupCenter):
            return False
        return self.algebra == other.algebra

    def __hash__(self) -> int:
        """Return hash consistent with `__eq__`.

        Returns:
            int: Hash of `self.algebra`.
        """
        return hash(self.algebra)

    def save(
        self,
        path: str | Path,
        format: str | None = None,
        **kwargs: Any,
    ) -> Path:
        """Save this `LieGroupCenter` to disk in `.mqdb`, `.json`, or `.pkl`.

        Args:
            path (str | Path): Destination filesystem path.
            format (str | None, optional): Explicit format override (`"mqdb"`,
                `"json"`, or `"pickle"`). Defaults to `None`.
            **kwargs (Any): Additional keyword arguments forwarded to
                `mqtools.io.save`.

        Returns:
            Path: Resolved output filesystem path.
        """
        from mqtools.io import save as _save_mqtools

        return _save_mqtools(self, path, format=format, **kwargs)

    def __repr__(self) -> str:
        """Return string representation of `LieGroupCenter`.

        Returns:
            str: Concise summary of algebra, group name, and order.
        """
        return (
            f"LieGroupCenter(algebra={self.algebra!r}, "
            f"group={self.group_name!r}, order={self.order})"
        )


def center_of(
    algebra: str | RootSpace, *, slansky: bool | None = None
) -> LieGroupCenter:
    """Return the center `Z(G_sc) ~= P^v / Q^v` for `algebra`.

    Args:
        algebra (str | RootSpace): Simple or semisimple Lie algebra
            specification (`"A2"`, `"SO(10)"`, `"E6"`, `"A2 + A1"`).
        slansky (bool | None, optional): Fundamental coweight numbering
            convention. Defaults to None.

    Returns:
        LieGroupCenter: Exact Smith-normal-form center lattice object.
    """
    return LieGroupCenter(algebra, slansky=slansky)


def _infer_simple_group_name(
    alg: str,
    center: LieGroupCenter,
    quotient: tuple[tuple[int, ...], ...],
) -> str:
    """Infer the standard physics name for a global form of a simple algebra.

    Args:
        alg (str): Canonical simple Cartan label (`"A2"`, `"D4"`, `"E6"`).
        center (LieGroupCenter): Universal cover center `Z(G_sc)`.
        quotient (tuple[tuple[int, ...], ...]): Quotient subgroup `Z_quot`.

    Returns:
        str: Standard compact Lie group name (e.g. `"SU(3)"`, `"PSU(3)"`,
        `"Spin(8)"`, `"SO(8)"`, `"Ss(8)"`, `"PSO(8)"`, `"E6/Z3"`).
    """
    q_ord = len(quotient)
    fam = alg[0]
    rk = rank_of(alg)

    if fam == "A":
        n = rk + 1
        if q_ord == 1:
            return f"SU({n})"
        if q_ord == n:
            return f"PSU({n})"
        return f"SU({n})/Z{q_ord}"

    if fam == "B":
        m = 2 * rk + 1
        return f"Spin({m})" if q_ord == 1 else f"SO({m})"

    if fam == "C":
        m = 2 * rk
        return f"USp({m})" if q_ord == 1 else f"PUSp({m})"

    if fam == "D":
        m = 2 * rk
        if q_ord == 1:
            return f"Spin({m})"
        if q_ord == 4:
            return f"PSO({m})"
        # Order 2 subgroup: distinguish SO(2r) from semi-spin Ss(4k) / Sc(4k)
        vec_hw = (1,) + (0,) * (rk - 1)
        if all(
            center.character_phase(vec_hw, z, slansky=False) == 0
            for z in quotient
        ):
            return f"SO({m})"
        spin_s = (0,) * (rk - 2) + (1, 0)
        if all(
            center.character_phase(spin_s, z, slansky=False) == 0
            for z in quotient
        ):
            return f"Ss({m})"
        return f"Sc({m})"

    if q_ord == 1:
        return alg
    return f"{alg}/Z{q_ord}"


def _project_semisimple_quotient_factors(
    center: LieGroupCenter,
    quotient: tuple[tuple[int, ...], ...],
) -> tuple[bool, list[tuple[LieGroupCenter, tuple[tuple[int, ...], ...]]]]:
    """Decompose a central subgroup across simple factors of `center`.

    Args:
        center (LieGroupCenter): Semisimple universal-cover center.
        quotient (tuple[tuple[int, ...], ...]): Central subgroup `Z_quot`.

    Returns:
        tuple[bool, list[tuple[LieGroupCenter, tuple[tuple[int, ...], ...]]]]:
        `(is_split, factor_pairs)` where `is_split` is True iff `Z_quot` equals
        the direct product `pi_1(Z_quot) x ... x pi_K(Z_quot)`.
    """
    coweights = [center.coweight_representative(z) for z in quotient]
    factor_pairs: list[tuple[LieGroupCenter, tuple[tuple[int, ...], ...]]] = []
    offset = 0
    for comp in center.components:
        cnt_c = LieGroupCenter(comp, slansky=center.slansky)
        r_c = cnt_c.rank
        proj_gens = [
            cnt_c.project_coweight(cw[offset : offset + r_c])
            for cw in coweights
        ]
        quot_c = cnt_c.generate_subgroup(proj_gens)
        factor_pairs.append((cnt_c, quot_c))
        offset += r_c
    prod_order = math.prod(len(q_c) for _, q_c in factor_pairs)
    return (len(quotient) == prod_order), factor_pairs


def _check_balanced_parens(s: str) -> list[int]:
    """Validate balanced parentheses and record depth before each character.

    Args:
        s (str): Input group specification string.

    Returns:
        list[int]: Parenthesis nesting depth immediately before each index.

    Raises:
        ValueError: If parentheses in `s` are unbalanced.
    """
    depths: list[int] = []
    depth = 0
    for ch in s:
        depths.append(depth)
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
            if depth < 0:
                raise ValueError(
                    f"Unbalanced parentheses in group specification: {s!r}."
                )
    if depth != 0:
        raise ValueError(
            f"Unbalanced parentheses in group specification: {s!r}."
        )
    return depths


def _has_balanced_outer_parens(s: str) -> bool:
    """Check whether `s` is enclosed in a single matching outer `(...)` pair.

    Args:
        s (str): Stripped specification string.

    Returns:
        bool: True if `s` starts with `"("`, ends with `")"`, has balanced
        parentheses throughout, and its opening `"("` closes only at the final
        character of `s`.
    """
    if len(s) < 2 or s[0] != "(" or s[-1] != ")":
        return False
    depth = 0
    for idx, ch in enumerate(s):
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
            if depth < 0:
                return False
            if depth == 0 and idx < len(s) - 1:
                return False
    return depth == 0


def _split_top_level_product(s: str) -> list[str]:
    """Split direct-product factors separated by `x` or `*` at depth 0.

    Args:
        s (str): Balanced group specification string.

    Returns:
        list[str]: Top-level direct-product factor substrings.

    Raises:
        ValueError: If parentheses in `s` are unbalanced or a top-level
            product separator has an empty operand.
    """
    depths = _check_balanced_parens(s)
    sep_re = re.compile(r"\s+[xX]\s+|\s*(?:\*|\u00d7)\s*")
    spans = [m.span() for m in sep_re.finditer(s) if depths[m.start()] == 0]
    if not spans:
        return [s]
    parts: list[str] = []
    prev = 0
    for start, end in spans:
        part = s[prev:start].strip()
        if not part:
            raise ValueError(f"Malformed direct product specification: {s!r}.")
        parts.append(part)
        prev = end
    tail = s[prev:].strip()
    if not tail:
        raise ValueError(f"Malformed direct product specification: {s!r}.")
    parts.append(tail)
    return parts


def _split_top_level_quotient(s: str) -> tuple[str, str] | None:
    """Split `<base>/<quotient>` at a single `/` at parenthesis depth 0.

    Args:
        s (str): Balanced group specification string.

    Returns:
        tuple[str, str] | None: `(base_str, quot_str)` if a top-level `/` is
        present, else `None`.

    Raises:
        ValueError: If parentheses in `s` are unbalanced, multiple top-level
            `/` operators appear, or either side of `/` is empty.
    """
    depths = _check_balanced_parens(s)
    slashes = [
        idx for idx, ch in enumerate(s) if ch == "/" and depths[idx] == 0
    ]
    if not slashes:
        return None
    if len(slashes) > 1:
        raise ValueError(
            f"Multiple top-level quotients in group specification: {s!r}."
        )
    pos = slashes[0]
    base_str = s[:pos].strip()
    quot_str = s[pos + 1 :].strip()
    if not base_str or not quot_str:
        raise ValueError(f"Malformed quotient in group specification: {s!r}.")
    return base_str, quot_str


def _parse_global_group_string(
    spec: str, slansky: bool | None = None
) -> tuple[LieGroupCenter, tuple[tuple[int, ...], ...], str | None]:
    """Parse a physics global Lie group string into `(center, quotient, name)`.

    Supports `"SU(N)"`, `"PSU(N)"`, `"SU(N)/Zk"`, `"Spin(M)"`, `"SO(M)"`,
    `"PSO(M)"`, `"Ss(4k)"`, `"Sc(4k)"`, `"USp(2N)"`, `"PUSp(2N)"`, `"E6"`,
    `"E6/Z3"`, `"PE6"`, `"E7/Z2"`, `"PE7"`, general central quotients
    `"<base>/Zk"` and `"<base>/(Zk_1 x ... x Zk_m)"` (such as
    `"Spin(8)/(Z2 x Z2)"`, `"Spin(10)/Z2"`, `"USp(4)/Z2"`), direct products
    separated by `" x "` or `" * "`, and parenthesized diagonal quotients such
    as `"(SU(2) x SU(2))/Z2"` or `"(SU(3) x SU(2))/Z6"`.

    Args:
        spec (str): Global group specification string.
        slansky (bool | None, optional): Optional Slansky flag for the
            underlying `LieGroupCenter`. Defaults to None.

    Returns:
        tuple[LieGroupCenter, tuple[tuple[int, ...], ...], str | None]:
        Universal cover center, quotient subgroup, and optional explicit label.

    Raises:
        ValueError: If `spec` cannot be resolved uniquely to a global Lie group.
    """
    s = spec.strip()
    _check_balanced_parens(s)
    while _has_balanced_outer_parens(s):
        s = s[1:-1].strip()
    if not s:
        raise ValueError(f"Empty Lie group specification: {spec!r}.")

    parts = _split_top_level_product(s)
    if len(parts) > 1:
        sub_groups = [GlobalLieGroup(p, slansky=slansky) for p in parts]
        full_alg = " + ".join(g.algebra for g in sub_groups)
        cnt = LieGroupCenter(full_alg, slansky=slansky)
        # Lift each factor's quotient coweights into the combined lattice
        coweight_gens: list[tuple[int, ...]] = []
        offset = 0
        total_rk = cnt.rank
        for g in sub_groups:
            r_g = g.universal_cover_center.rank
            for z_g in g.quotient_subgroup:
                cw_g = g.universal_cover_center.coweight_representative(z_g)
                if any(cw_g):
                    full_cw = (
                        (0,) * offset + cw_g + (0,) * (total_rk - offset - r_g)
                    )
                    coweight_gens.append(cnt.project_coweight(full_cw))
            offset += r_g
        quot = cnt.generate_subgroup(coweight_gens)
        return cnt, quot, " x ".join(g.name for g in sub_groups)

    # Single-factor physics group names
    m_su_q = re.match(
        r"^SU\s*\(\s*(\d+)\s*\)\s*/\s*Z_?(\d+)$", s, re.IGNORECASE
    )
    if m_su_q:
        n, k = int(m_su_q.group(1)), int(m_su_q.group(2))
        if n < 2 or k < 1 or n % k != 0:
            raise ValueError(f"Invalid SU({n})/Z{k} quotient specification.")
        cnt = LieGroupCenter(f"A{n - 1}", slansky=slansky)
        matches = [sg for sg in cnt.subgroups() if len(sg) == k]
        return cnt, matches[0], None

    q_split = _split_top_level_quotient(s)
    if q_split is not None:
        base_str, quot_str = q_split
        m_single_z = re.match(r"^Z_?(\d+)$", quot_str, re.IGNORECASE)
        if m_single_z:
            k_factors = [int(m_single_z.group(1))]
        elif _has_balanced_outer_parens(quot_str):
            inner_q = quot_str
            while _has_balanced_outer_parens(inner_q):
                inner_q = inner_q[1:-1].strip()
            if not inner_q:
                raise ValueError(
                    f"Empty central quotient in specification: {spec!r}."
                )
            q_tokens = _split_top_level_product(inner_q)
            k_factors = []
            for tok in q_tokens:
                tok_clean = tok
                while _has_balanced_outer_parens(tok_clean):
                    tok_clean = tok_clean[1:-1].strip()
                m_tok = re.match(r"^Z_?(\d+)$", tok_clean, re.IGNORECASE)
                if not m_tok:
                    raise ValueError(
                        f"Invalid central quotient factor {tok!r} in {spec!r}."
                    )
                k_factors.append(int(m_tok.group(1)))
        else:
            raise ValueError(
                f"Invalid central quotient {quot_str!r} in {spec!r}."
            )

        if any(k < 1 for k in k_factors):
            raise ValueError(
                f"Central quotient orders must be >= 1 in {spec!r}, got "
                f"{k_factors!r}."
            )

        base_has_outer_parens = _has_balanced_outer_parens(base_str)
        base_group = GlobalLieGroup(base_str, slansky=slansky)
        if not base_group.is_simply_connected:
            raise ValueError(
                f"Central quotient base {base_str!r} must be simply "
                f"connected (got {base_group.name!r})."
            )

        non_triv_k = [k for k in k_factors if k > 1]
        if not non_triv_k:
            target_inv: tuple[int, ...] = ()
        elif len(non_triv_k) == 1:
            target_inv = (non_triv_k[0],)
        else:
            _, _, s_k, _ = _smith_normal_form_rect(np.diag(non_triv_k))
            target_inv = tuple(
                int(s_k[i, i])
                for i in range(len(non_triv_k))
                if int(s_k[i, i]) > 1
            )

        q_order = math.prod(k_factors)
        cnt = base_group.universal_cover_center
        matches = [
            sg
            for sg in cnt.subgroups()
            if len(sg) == q_order
            and _abelian_subquotient_snf(
                cnt.invariant_factors, sg, [cnt.identity]
            )[0]
            == target_inv
        ]
        if (
            len(matches) > 1
            and len(cnt.components) > 1
            and base_has_outer_parens
        ):
            diag_only = [
                sg
                for sg in matches
                if not _project_semisimple_quotient_factors(cnt, sg)[0]
            ]
            if len(diag_only) == 1:
                matches = diag_only
        if len(matches) != 1:
            raise ValueError(
                f"Quotient {quot_str!r} does not determine a unique central "
                f"subgroup of {base_str!r} (found {len(matches)} subgroups)."
            )
        return cnt, matches[0], None

    m_psu = re.match(r"^PSU\s*\(\s*(\d+)\s*\)$", s, re.IGNORECASE)
    if m_psu:
        n = int(m_psu.group(1))
        if n < 2:
            raise ValueError(f"PSU(N) requires N >= 2, got {n}.")
        cnt = LieGroupCenter(f"A{n - 1}", slansky=slansky)
        return cnt, cnt.elements, None

    m_su = re.match(r"^SU\s*\(\s*(\d+)\s*\)$", s, re.IGNORECASE)
    if m_su:
        n = int(m_su.group(1))
        if n < 2:
            raise ValueError(f"SU(N) requires N >= 2, got {n}.")
        cnt = LieGroupCenter(f"A{n - 1}", slansky=slansky)
        return cnt, (cnt.identity,), None

    m_spin = re.match(r"^Spin\s*\(\s*(\d+)\s*\)$", s, re.IGNORECASE)
    if m_spin:
        m = int(m_spin.group(1))
        if m < 3:
            raise ValueError(f"Spin(M) requires M >= 3, got {m}.")
        alg = "A1" if m == 3 else ("A1 + A1" if m == 4 else f"SO({m})")
        cnt = LieGroupCenter(alg, slansky=slansky)
        return cnt, (cnt.identity,), f"Spin({m})"

    m_pso = re.match(r"^PSO\s*\(\s*(\d+)\s*\)$", s, re.IGNORECASE)
    if m_pso:
        m = int(m_pso.group(1))
        if m < 3:
            raise ValueError(f"PSO(M) requires M >= 3, got {m}.")
        alg = "A1" if m == 3 else ("A1 + A1" if m == 4 else f"SO({m})")
        cnt = LieGroupCenter(alg, slansky=slansky)
        return cnt, cnt.elements, f"PSO({m})"

    m_so = re.match(r"^SO\s*\(\s*(\d+)\s*\)$", s, re.IGNORECASE)
    if m_so:
        m = int(m_so.group(1))
        if m < 3:
            raise ValueError(f"Semisimple SO(M) requires M >= 3, got {m}.")
        if m == 3:
            cnt = LieGroupCenter("A1", slansky=slansky)
            return cnt, cnt.elements, "SO(3)"
        if m == 4:
            cnt = LieGroupCenter("A1 + A1", slansky=slansky)
            vec_4 = (1, 1)
            quot = tuple(
                z
                for z in cnt.elements
                if cnt.character_phase(vec_4, z, slansky=False) == 0
            )
            return cnt, quot, "SO(4)"
        cnt = LieGroupCenter(f"SO({m})", slansky=slansky)
        if m % 2 == 1:
            return cnt, cnt.elements, f"SO({m})"
        rk = m // 2
        vec_hw = (1,) + (0,) * (rk - 1)
        quot = tuple(
            z
            for z in cnt.elements
            if cnt.character_phase(vec_hw, z, slansky=False) == 0
        )
        return cnt, quot, f"SO({m})"

    m_ss = re.match(r"^(?:Ss|SemiSpin)\s*\(\s*(\d+)\s*\)$", s, re.IGNORECASE)
    if m_ss:
        m = int(m_ss.group(1))
        if m < 8 or m % 4 != 0:
            raise ValueError(
                f"Semi-spin group Ss(4k) requires 4 | M and M >= 8, got {m}."
            )
        rk = m // 2
        cnt = LieGroupCenter(f"D{rk}", slansky=slansky)
        spin_s = (0,) * (rk - 2) + (1, 0)
        quot = tuple(
            z
            for z in cnt.elements
            if cnt.character_phase(spin_s, z, slansky=False) == 0
        )
        return cnt, quot, f"Ss({m})"

    m_sc = re.match(r"^Sc\s*\(\s*(\d+)\s*\)$", s, re.IGNORECASE)
    if m_sc:
        m = int(m_sc.group(1))
        if m < 8 or m % 4 != 0:
            raise ValueError(
                f"Semi-spin group Sc(4k) requires 4 | M and M >= 8, got {m}."
            )
        rk = m // 2
        cnt = LieGroupCenter(f"D{rk}", slansky=slansky)
        spin_c = (0,) * (rk - 2) + (0, 1)
        quot = tuple(
            z
            for z in cnt.elements
            if cnt.character_phase(spin_c, z, slansky=False) == 0
        )
        return cnt, quot, f"Sc({m})"

    m_pusp = re.match(r"^P(?:USp|Sp)\s*\(\s*(\d+)\s*\)$", s, re.IGNORECASE)
    if m_pusp:
        m = int(m_pusp.group(1))
        cnt = LieGroupCenter(f"USp({m})", slansky=slansky)
        return cnt, cnt.elements, None

    m_usp = re.match(r"^(?:USp|Sp)\s*\(\s*(\d+)\s*\)$", s, re.IGNORECASE)
    if m_usp:
        m = int(m_usp.group(1))
        cnt = LieGroupCenter(f"USp({m})", slansky=slansky)
        return cnt, (cnt.identity,), None

    m_pe = re.match(r"^P(E_?[678]|F_?4|G_?2)$", s, re.IGNORECASE)
    if m_pe:
        alg_part = canonicalize_algebra(m_pe.group(1))
        cnt = LieGroupCenter(alg_part, slansky=slansky)
        return cnt, cnt.elements, None

    m_suffix = re.match(
        r"^(.+?)_(sc|simply_connected|ad|adj|adjoint)$", s, re.IGNORECASE
    )
    if m_suffix:
        alg_part = m_suffix.group(1).strip()
        mode_part = m_suffix.group(2).lower()
        cnt = LieGroupCenter(alg_part, slansky=slansky)
        if mode_part in ("sc", "simply_connected"):
            return cnt, (cnt.identity,), None
        return cnt, cnt.elements, None

    # Fallback: canonical Cartan string -> simply-connected cover G_sc
    cnt = LieGroupCenter(s, slansky=slansky)
    return cnt, (cnt.identity,), None


class GlobalLieGroup:
    """Compact connected semisimple Lie group `G = G_sc / Z_quot`.

    Models any global Lie group sharing a semisimple Lie algebra `g`, tracking
    its central quotient subgroup `Z_quot subset Z(G_sc)`, fundamental group
    `pi_1(G) ~= Z_quot`, center `Z(G) ~= Z(G_sc) / Z_quot`, and representation
    admissibility.
    """

    def __init__(
        self,
        algebra_or_name: str | RootSpace | GlobalLieGroup,
        quotient: Iterable[Sequence[int]] | str | None = None,
        *,
        name: str | None = None,
        slansky: bool | None = None,
    ) -> None:
        """Initialize a `GlobalLieGroup` from a physics name or quotient data.

        Args:
            algebra_or_name (str | RootSpace | GlobalLieGroup): Global group
                name (`"PSU(3)"`, `"SO(10)"`, `"Spin(8)"`, `"Ss(8)"`,
                `"E6/Z3"`, `"(SU(3) x SU(2))/Z6"`), Cartan algebra label,
                `RootSpace`, or existing `GlobalLieGroup`.
            quotient (Iterable[Sequence[int]] | str | None, optional): Central
                subgroup generators in `Z(G_sc)` (or `"trivial"` /
                `"simply_connected"` / `"adjoint"` / `"full"`). When `None`,
                inferred from `algebra_or_name` (defaulting to simply connected
                for bare Cartan labels such as `"A2"` or `"E6"`). Defaults to
                None.
            name (str | None, optional): Optional custom display label override.
                Defaults to None.
            slansky (bool | None, optional): Fundamental coweight convention.
                Defaults to None.

        Raises:
            ValueError: If `quotient` is invalid for `algebra_or_name`.
        """
        if isinstance(algebra_or_name, GlobalLieGroup):
            target_sl = (
                algebra_or_name.slansky if slansky is None else bool(slansky)
            )
            if quotient is not None:
                cnt = LieGroupCenter(algebra_or_name.algebra, slansky=target_sl)
                self.universal_cover_center = cnt
                if isinstance(quotient, str):
                    q_key = quotient.strip().lower().replace("-", "_")
                    if q_key in ("1", "trivial", "sc", "simply_connected"):
                        self.quotient_subgroup = (cnt.identity,)
                    elif q_key in ("ad", "adj", "adjoint", "full", "center"):
                        self.quotient_subgroup = cnt.elements
                    else:
                        raise ValueError(
                            f"Unrecognized quotient mode {quotient!r}; "
                            "expected 'simply_connected', 'adjoint', or "
                            "center generators."
                        )
                else:
                    self.quotient_subgroup = cnt.generate_subgroup(quotient)
                inferred_name = None
            elif target_sl != algebra_or_name.slansky:
                cnt = LieGroupCenter(algebra_or_name.algebra, slansky=target_sl)
                self.universal_cover_center = cnt
                src_cnt = algebra_or_name.universal_cover_center
                conv_gens = [
                    cnt.project_coweight(
                        algebra_or_name._convert_coweight_slansky(
                            src_cnt.coweight_representative(z_el),
                            from_slansky=algebra_or_name.slansky,
                            to_slansky=target_sl,
                        )
                    )
                    for z_el in algebra_or_name.quotient_subgroup
                ]
                self.quotient_subgroup = cnt.generate_subgroup(conv_gens)
                inferred_name = algebra_or_name.name
            else:
                self.universal_cover_center = (
                    algebra_or_name.universal_cover_center
                )
                self.quotient_subgroup = algebra_or_name.quotient_subgroup
                inferred_name = algebra_or_name.name
        elif quotient is None and isinstance(algebra_or_name, str):
            cnt, quot, parsed_name = _parse_global_group_string(
                algebra_or_name, slansky=slansky
            )
            self.universal_cover_center = cnt
            self.quotient_subgroup = quot
            inferred_name = parsed_name
        else:
            cnt = LieGroupCenter(algebra_or_name, slansky=slansky)
            self.universal_cover_center = cnt
            if quotient is None:
                self.quotient_subgroup = (cnt.identity,)
            elif isinstance(quotient, str):
                q_key = quotient.strip().lower().replace("-", "_")
                if q_key in ("1", "trivial", "sc", "simply_connected"):
                    self.quotient_subgroup = (cnt.identity,)
                elif q_key in ("ad", "adj", "adjoint", "full", "center"):
                    self.quotient_subgroup = cnt.elements
                else:
                    raise ValueError(
                        f"Unrecognized quotient mode {quotient!r}; expected "
                        "'simply_connected', 'adjoint', or center generators."
                    )
            else:
                self.quotient_subgroup = cnt.generate_subgroup(quotient)
            inferred_name = None

        self.algebra: str = self.universal_cover_center.algebra
        self.components: tuple[str, ...] = (
            self.universal_cover_center.components
        )
        self.rank: int = self.universal_cover_center.rank
        self.slansky: bool = self.universal_cover_center.slansky

        pi1_factors, _ = _abelian_subquotient_snf(
            self.universal_cover_center.invariant_factors,
            self.quotient_subgroup,
            [self.universal_cover_center.identity],
        )
        self.fundamental_group: tuple[int, ...] = pi1_factors
        self.fundamental_group_name: str = _format_abelian_factors(pi1_factors)
        self.fundamental_group_order: int = len(self.quotient_subgroup)

        zg_factors, _ = _abelian_subquotient_snf(
            self.universal_cover_center.invariant_factors,
            self.universal_cover_center.elements,
            self.quotient_subgroup,
        )
        self.center_invariant_factors: tuple[int, ...] = zg_factors
        self.center_name: str = _format_abelian_factors(zg_factors)
        self.center_order: int = self.universal_cover_center.order // len(
            self.quotient_subgroup
        )

        if name is not None:
            self.name: str = name
        elif inferred_name is not None:
            self.name = inferred_name
        elif len(self.components) == 1:
            self.name = _infer_simple_group_name(
                self.algebra,
                self.universal_cover_center,
                self.quotient_subgroup,
            )
        else:
            is_split, f_pairs = _project_semisimple_quotient_factors(
                self.universal_cover_center, self.quotient_subgroup
            )
            if is_split:
                self.name = " x ".join(
                    _infer_simple_group_name(cnt_c.algebra, cnt_c, quot_c)
                    for cnt_c, quot_c in f_pairs
                )
            else:
                sc_names = [
                    _infer_simple_group_name(
                        cnt_c.algebra, cnt_c, (cnt_c.identity,)
                    )
                    for cnt_c, _ in f_pairs
                ]
                prod_str = " x ".join(sc_names)
                if len(self.fundamental_group) <= 1:
                    self.name = f"({prod_str})/{self.fundamental_group_name}"
                else:
                    self.name = f"({prod_str})/({self.fundamental_group_name})"

    @property
    def standard_name(self) -> str:
        """Return the standard physics group label (alias for `self.name`).

        Returns:
            str: Standard Lie group name.
        """
        return self.name

    @property
    def is_simply_connected(self) -> bool:
        """Return True if `pi_1(G)` is trivial (`G == G_sc`).

        Returns:
            bool: True when `len(self.quotient_subgroup) == 1`.
        """
        return len(self.quotient_subgroup) == 1

    @property
    def is_adjoint(self) -> bool:
        """Return True if `Z(G)` is trivial (`G == G_sc / Z(G_sc)`).

        Returns:
            bool: True when `self.quotient_subgroup` equals `Z(G_sc)`.
        """
        return len(self.quotient_subgroup) == self.universal_cover_center.order

    def admits_representation(
        self,
        rep: Representation | HighestWeight | Sequence[Any] | Any,
        *,
        slansky: bool | None = None,
    ) -> bool:
        """Check whether a representation of `g` descends to `G`.

        An irreducible `g`-module `V(lambda)` (or direct sum `RepSum` of
        modules) integrates to a single-valued representation of
        `G = G_sc / Z_quot` if and only if every `z in Z_quot` acts trivially
        on every constituent with non-zero multiplicity.

        Args:
            rep (Representation | HighestWeight | Sequence[Any] | Any):
                `Representation`, `RepSum`, `HighestWeight`, flat or nested
                highest-weight Dynkin tuple, or unambiguous Slansky
                dimension/name specification.
            slansky (bool | None, optional): Numbering convention when `rep` is
                a raw weight tuple or string. Defaults to None.

        Returns:
            bool: True if `Z_quot` lies in the kernel of `rep`, else False.

        Raises:
            TypeError: If `rep` is a boolean or contains non-integer weight
                entries.
            ValueError: If `rep` carries a bound Lie algebra differing from
                `self.algebra`.
        """
        from .tensor_products import RepSum

        if isinstance(rep, bool):
            raise TypeError(f"rep cannot be a boolean, got {rep!r}.")
        if isinstance(rep, RepSum):
            active_items = [(hw, mult) for hw, mult in rep.items() if mult != 0]
            if active_items and rep.root_space is not None:
                rs_alg, _, _ = _normalize_semisimple_components(
                    rep.root_space.algebra
                )
                if rs_alg != self.algebra:
                    raise ValueError(
                        f"RepSum algebra {rep.root_space.algebra!r} does not "
                        f"match GlobalLieGroup algebra {self.algebra!r}."
                    )
            rs_sl = (
                getattr(rep.root_space, "slansky", None)
                if slansky is None
                else bool(slansky)
            )
            return all(
                self.admits_representation(hw, slansky=rs_sl)
                for hw, _ in active_items
            )
        if isinstance(rep, (str, int)) and not isinstance(rep, bool):
            use_sl = self.slansky if slansky is None else bool(slansky)
            target_w: Any = Representation(self.algebra, rep, slansky=use_sl)
            phase_sl: bool | None = None
        else:
            target_w = rep
            phase_sl = slansky
        return all(
            self.universal_cover_center.character_phase(
                target_w, z, slansky=phase_sl
            )
            == 0
            for z in self.quotient_subgroup
        )

    def allows_representation(
        self,
        rep: Representation | HighestWeight | Sequence[Any] | Any,
        *,
        slansky: bool | None = None,
    ) -> bool:
        """Check whether a representation of `g` descends to `G`.

        Alias for `admits_representation`.

        Args:
            rep (Representation | HighestWeight | Sequence[Any] | Any):
                `Representation`, `RepSum`, `HighestWeight`, flat or nested
                highest-weight Dynkin tuple, or unambiguous Slansky
                dimension/name specification.
            slansky (bool | None, optional): Numbering convention when `rep` is
                a raw weight tuple or string. Defaults to None.

        Returns:
            bool: True if `Z_quot` lies in the kernel of `rep`, else False.

        Raises:
            TypeError: If `rep` is a boolean or contains non-integer weight
                entries.
            ValueError: If `rep` carries a bound Lie algebra differing from
                `self.algebra`.
        """
        return self.admits_representation(rep, slansky=slansky)

    def lifting_obstruction(
        self,
        morphism: Any,
        *,
        order: int | None = None,
        slansky: bool | None = None,
        quiver: Any | None = None,
        warn: bool = True,
    ) -> LiftingObstruction:
        """Evaluate the Stiefel--Whitney lifting obstruction into `self`.

        Args:
            morphism (Any): `KacAutomorphism`, sequence of `KacAutomorphism`
                objects, raw Kac tuple(s), or affine diagram `SymmetryGroup`.
            order (int | None, optional): Explicit cyclic period `N`. Defaults
                to None.
            slansky (bool | None, optional): Slansky convention for raw Kac
                tuples. Defaults to None (`self.slansky`).
            quiver (Any | None, optional): Optional affine Dynkin `Quiver`
                used to align quiver vertex indices when `morphism` is a quiver
                `SymmetryGroup`. Defaults to None.
            warn (bool, optional): Emit `MqtoolsWarning` when outer diagram
                automorphisms are ignored or `H_inn` is non-cyclic. Defaults to
                `True`.

        Returns:
            LiftingObstruction: Cohomological obstruction in
            `H^2(BH, pi_1(self))`.
        """
        from .anomalies import lifting_obstruction

        use_sl = self.slansky if slansky is None else bool(slansky)
        return lifting_obstruction(
            morphism,
            global_group=self,
            order=order,
            slansky=use_sl,
            quiver=quiver,
            warn=warn,
        )

    def torsion_homomorphisms(
        self,
        order: int,
        *,
        faithful_only: bool = True,
        adjoint_faithful: bool = False,
        slansky: bool | None = None,
    ) -> list[KacAutomorphism]:
        """Classify `G`-conjugacy classes of homomorphisms `Z_N -> G`.

        Requires `self.algebra` to be simple. Filters untwisted Kac labelings
        `s = (s_0, ..., s_r)` of order `N` to those satisfying `[sum_{i=1..r}
        s_i omega_i^v] in Z_quot` and deduplicates modulo the action of
        `Z_quot subset Omega(g)` on the affine alcove.

        Args:
            order (int): Cyclic group order `N >= 1`.
            faithful_only (bool, optional): If True, retain only homomorphisms
                whose image in `G = G_sc / Z_quot` has exact order `N`
                (including central and non-adjoint elements of order `N` in
                `G`). Defaults to True.
            adjoint_faithful (bool, optional): If True, require exact order `N`
                in the adjoint quotient `G_ad = Aut^0(g)` (`gcd(s) == 1`),
                excluding elements whose `G_ad` projection has order `< N`.
                Defaults to False.
            slansky (bool | None, optional): Node convention for returned Kac
                labels. Defaults to None (`self.slansky`).

        Returns:
            list[KacAutomorphism]: Distinct `G`-conjugacy classes of inner
            homomorphisms `Z_N -> G`.

        Raises:
            TypeError: If `order` is a boolean or non-integral value.
            ValueError: If `self.algebra` is not a simple Lie algebra or
                `order < 1`.
        """
        from .automorphisms import kac_automorphisms

        if isinstance(order, bool) or not isinstance(order, numbers.Integral):
            raise TypeError(
                f"order must be an integer, got {type(order).__name__}: "
                f"{order!r}."
            )
        if len(self.universal_cover_center.components) != 1:
            raise ValueError(
                "GlobalLieGroup.torsion_homomorphisms currently requires a "
                f"simple Lie algebra, got {self.algebra!r}."
            )
        use_sl = self.slansky if slansky is None else bool(slansky)
        return kac_automorphisms(
            self.algebra,
            int(order),
            twist=1,
            faithful_only=faithful_only,
            adjoint_faithful=adjoint_faithful,
            include_outer=False,
            conjugacy=self,
            slansky=use_sl,
        )

    def in_bourbaki(self) -> GlobalLieGroup:
        """Return an equivalent `GlobalLieGroup` in Bourbaki coweight order.

        Returns:
            GlobalLieGroup: Instance with `slansky=False`.
        """
        if not self.slansky:
            return self
        return GlobalLieGroup(self, slansky=False)

    def in_slansky(self) -> GlobalLieGroup:
        """Return an equivalent `GlobalLieGroup` in Slansky coweight order.

        Returns:
            GlobalLieGroup: Instance with `slansky=True`.
        """
        if self.slansky:
            return self
        return GlobalLieGroup(self, slansky=True)

    def _to_bourbaki(self) -> GlobalLieGroup:
        """Return an equivalent `GlobalLieGroup` in Bourbaki coweight order.

        Returns:
            GlobalLieGroup: Instance with `slansky=False`.
        """
        return self.in_bourbaki()

    def __eq__(self, other: object) -> bool:
        """Compare two `GlobalLieGroup` instances by algebra and quotient.

        Equality checks whether both instances describe the exact same global
        quotient `G_sc / Z_quot` over the same canonical root-system coordinate
        basis (normalizing Bourbaki vs. Slansky root ordering). To compare
        abstract Lie-group isomorphism across low-rank coincidences (`SO(6)`
        vs. `SU(4)/Z2`, `Spin(5)` vs. `USp(4)`), outer automorphisms (`SO(8)`
        vs. `Ss(8)`), or factor permutations, call `is_isomorphic_to`.

        Args:
            other (object): Object to compare against.

        Returns:
            bool: True if both share the same canonical algebra and central
            quotient subgroup (compared in Bourbaki coweights).
        """
        if not isinstance(other, GlobalLieGroup):
            return False
        if self.algebra != other.algebra:
            return False
        if self.slansky == other.slansky:
            return self.quotient_subgroup == other.quotient_subgroup
        return (
            self._to_bourbaki().quotient_subgroup
            == other._to_bourbaki().quotient_subgroup
        )

    def __hash__(self) -> int:
        """Return hash consistent with `__eq__`.

        Returns:
            int: Hash of `(self.algebra, bourbaki_quotient_subgroup)`.
        """
        return hash((self.algebra, self._to_bourbaki().quotient_subgroup))

    def _normalized_product_quotient(
        self,
    ) -> tuple[tuple[str, ...], frozenset[tuple[tuple[int, ...], ...]]]:
        """Decompose `quotient_subgroup` into normalized per-factor centers.

        Normalizes low-rank root systems (`B2 -> C2`, `D3 -> A3`) in Bourbaki
        ordering so each quotient element is represented in
        `Z(G_1) x ... x Z(G_k)`.

        Returns:
            tuple[tuple[str, ...], frozenset[tuple[tuple[int, ...], ...]]]:
            Normalized simple component labels and per-component center tuples.
        """
        gb = self._to_bourbaki()
        norm_comps: list[str] = []
        comp_centers: list[LieGroupCenter] = []
        comp_ranks: list[int] = []
        for comp in gb.components:
            comp_ranks.append(rank_of(comp))
            nc = "C2" if comp == "B2" else ("A3" if comp == "D3" else comp)
            norm_comps.append(nc)
            comp_centers.append(LieGroupCenter(nc, slansky=False))

        prod_elems: set[tuple[tuple[int, ...], ...]] = set()
        for z in gb.quotient_subgroup:
            cw = gb.universal_cover_center.coweight_representative(z)
            per_comp: list[tuple[int, ...]] = []
            off = 0
            for comp, r_c, cnt_c in zip(
                gb.components, comp_ranks, comp_centers, strict=True
            ):
                seg = tuple(int(x) for x in cw[off : off + r_c])
                if comp == "B2":
                    seg = (seg[1], seg[0])
                elif comp == "D3":
                    seg = (seg[1], seg[0], seg[2])
                per_comp.append(cnt_c.project_coweight(seg))
                off += r_c
            prod_elems.add(tuple(per_comp))
        return tuple(norm_comps), frozenset(prod_elems)

    def is_isomorphic_to(self, other: GlobalLieGroup | str) -> bool:
        """Test whether `self` and `other` are isomorphic compact Lie groups.

        Accounts for Bourbaki vs. Slansky conventions, low-rank classical
        Cartan isomorphisms (`Spin(5) ~= USp(4)`, `SO(5) ~= PUSp(4)`,
        `Spin(6) ~= SU(4)`, `SO(6) ~= SU(4)/Z2`, `PSO(6) ~= PSU(4)`), outer
        automorphisms acting on `Z(G_sc)` (`SO(8) ~= Ss(8) ~= Sc(8)` under
        `S_3` triality, `Ss(4m) ~= Sc(4m)` under `Z_2` chirality), and
        permutations of isomorphic simple factors in semisimple groups.

        Args:
            other (GlobalLieGroup | str): Target global Lie group or physics
                group string.

        Returns:
            bool: True if `self` and `other` are isomorphic as compact Lie
            groups, else False.
        """
        from .automorphisms import affine_diagram_automorphisms

        other_grp = (
            other
            if isinstance(other, GlobalLieGroup)
            else GlobalLieGroup(other)
        )
        if (
            self.rank != other_grp.rank
            or self.fundamental_group != other_grp.fundamental_group
            or self.center_invariant_factors
            != other_grp.center_invariant_factors
        ):
            return False

        comps_a, sub_a = self._normalized_product_quotient()
        comps_b, sub_b = other_grp._normalized_product_quotient()
        if sorted(comps_a) != sorted(comps_b):
            return False

        # Build induced Out(comp) bijections on LieGroupCenter(comp)
        outer_maps_cache: dict[
            str, list[dict[tuple[int, ...], tuple[int, ...]]]
        ] = {}
        for nc in set(comps_a):
            r_nc = rank_of(nc)
            cnt_nc = LieGroupCenter(nc, slansky=False)
            aff_nodes = list(range(r_nc + 1))
            diag_dicts = affine_diagram_automorphisms(
                nc, slansky=False
            ).to_dicts(aff_nodes)
            seen_maps: list[dict[tuple[int, ...], tuple[int, ...]]] = []
            for d in diag_dicts:
                if d[0] != 0:
                    continue
                b_map: dict[tuple[int, ...], tuple[int, ...]] = {}
                for z_el in cnt_nc.elements:
                    cw_z = cnt_nc.coweight_representative(z_el)
                    mapped_cw = [0] * r_nc
                    for idx_node in range(1, r_nc + 1):
                        mapped_cw[d[idx_node] - 1] = cw_z[idx_node - 1]
                    b_map[z_el] = cnt_nc.project_coweight(mapped_cw)
                if b_map not in seen_maps:
                    seen_maps.append(b_map)
            outer_maps_cache[nc] = seen_maps

        distinct_types = sorted(set(comps_a))
        idx_a_by_type = [
            [i for i, c in enumerate(comps_a) if c == t] for t in distinct_types
        ]
        idx_b_by_type = [
            [i for i, c in enumerate(comps_b) if c == t] for t in distinct_types
        ]
        perm_blocks = [list(itertools.permutations(ib)) for ib in idx_b_by_type]
        k_factors = len(comps_a)
        outer_choices = [outer_maps_cache[c] for c in comps_a]

        for block_choice in itertools.product(*perm_blocks):
            target_pos = [0] * k_factors
            for src_indices, dst_indices in zip(
                idx_a_by_type, block_choice, strict=True
            ):
                for s_i, d_i in zip(src_indices, dst_indices, strict=True):
                    target_pos[s_i] = d_i
            for aut_tuple in itertools.product(*outer_choices):
                transformed: set[tuple[tuple[int, ...], ...]] = set()
                for elem in sub_a:
                    out_elem: list[tuple[int, ...]] = [()] * k_factors
                    for s_i in range(k_factors):
                        out_elem[target_pos[s_i]] = aut_tuple[s_i][elem[s_i]]
                    transformed.add(tuple(out_elem))
                if transformed == sub_b:
                    return True
        return False

    def _convert_coweight_slansky(
        self,
        cw: Sequence[int],
        *,
        from_slansky: bool,
        to_slansky: bool,
    ) -> tuple[int, ...]:
        """Convert a coweight vector between Bourbaki and Slansky orderings.

        Args:
            cw (Sequence[int]): Coweight vector of length `self.rank`.
            from_slansky (bool): Source numbering convention.
            to_slansky (bool): Target numbering convention.

        Returns:
            tuple[int, ...]: Permuted coweight vector.
        """
        if from_slansky == to_slansky:
            return tuple(int(x) for x in cw)
        out: list[int] = []
        offset = 0
        for comp in self.universal_cover_center.components:
            r_c = rank_of(comp)
            seg = tuple(int(x) for x in cw[offset : offset + r_c])
            conv = (
                dynkin_bourbaki_to_slansky(comp, seg)
                if to_slansky
                else dynkin_slansky_to_bourbaki(comp, seg)
            )
            out.extend(int(x) for x in conv)
            offset += r_c
        return tuple(out)

    def summary(self) -> str:
        """Return a multi-line text summary of `GlobalLieGroup`.

        Returns:
            str: Formatted ASCII summary of global group topology.
        """
        lines = [
            f"GlobalLieGroup({self.name})",
            f"  Standard name     : {self.standard_name}",
            f"  Lie algebra       : {self.algebra} (rank {self.rank})",
            f"  Fundamental group : {self.fundamental_group_name} "
            f"(order {self.fundamental_group_order})",
            f"  Center Z(G)       : {self.center_name} "
            f"(order {self.center_order})",
            f"  Quotient subgroup : {self.quotient_subgroup}",
        ]
        return "\n".join(lines)

    def _repr_latex_(self) -> str:
        """Return inline LaTeX summary of `GlobalLieGroup` for Jupyter.

        Returns:
            str: LaTeX math string summarizing `G`, `pi_1(G)`, and `Z(G)`.
        """
        pi1_tex = (
            "1"
            if not self.fundamental_group
            else r" \times ".join(
                rf"\mathbb{{Z}}_{{{f}}}" for f in self.fundamental_group
            )
        )
        zg_tex = (
            "1"
            if not self.center_invariant_factors
            else r" \times ".join(
                rf"\mathbb{{Z}}_{{{f}}}" for f in self.center_invariant_factors
            )
        )
        return (
            rf"$\text{{{self.name}}} \quad (\mathfrak{{g}} = "
            rf"\text{{{self.algebra}}},\ \pi_1 \cong {pi1_tex},\ "
            rf"Z(G) \cong {zg_tex})$"
        )

    def _repr_html_(self) -> str:
        """Return HTML diagnostic table of `GlobalLieGroup` for Jupyter.

        Returns:
            str: HTML table string.
        """
        return (
            "<div style='margin:4px 0'>"
            f"<strong>GlobalLieGroup({self.name})</strong>"
            "<table style='border-collapse:collapse;margin-top:4px'>"
            "<tr><td style='padding:2px 8px'><strong>Lie algebra</strong></td>"
            f"<td style='padding:2px 8px'>{self.algebra} "
            f"(rank {self.rank})</td></tr>"
            "<tr><td style='padding:2px 8px'><strong>Fundamental group "
            "pi_1(G)</strong></td>"
            f"<td style='padding:2px 8px'>{self.fundamental_group_name} "
            f"(order {self.fundamental_group_order})</td></tr>"
            "<tr><td style='padding:2px 8px'><strong>Center Z(G)</strong></td>"
            f"<td style='padding:2px 8px'>{self.center_name} "
            f"(order {self.center_order})</td></tr>"
            "</table></div>"
        )

    def __repr__(self) -> str:
        """Return string representation of `GlobalLieGroup`.

        Returns:
            str: Concise summary of group name, algebra, `pi_1`, and `Z(G)`.
        """
        return (
            f"GlobalLieGroup(name={self.name!r}, algebra={self.algebra!r}, "
            f"pi1={self.fundamental_group_name!r}, center={self.center_name!r})"
        )

    def save(
        self,
        path: str | Path,
        format: str | None = None,
        **kwargs: Any,
    ) -> Path:
        """Save this `GlobalLieGroup` to disk in `.mqdb`, `.json`, or `.pkl`.

        Args:
            path (str | Path): Destination filesystem path.
            format (str | None, optional): Explicit format override (`"mqdb"`,
                `"json"`, or `"pickle"`). Defaults to `None`.
            **kwargs (Any): Additional keyword arguments forwarded to
                `mqtools.io.save`.

        Returns:
            Path: Resolved output filesystem path.
        """
        from mqtools.io import save as _save_mqtools

        return _save_mqtools(self, path, format=format, **kwargs)


def lie_group(
    algebra_or_name: str | RootSpace | GlobalLieGroup,
    quotient: Iterable[Sequence[int]] | str | None = None,
    *,
    name: str | None = None,
    slansky: bool | None = None,
) -> GlobalLieGroup:
    """Construct a compact connected global Lie group `G = G_sc / Z_quot`.

    Top-level factory returning a `GlobalLieGroup` from physics notation
    (`"PSU(3)"`, `"SO(10)"`, `"Spin(8)"`, `"Ss(8)"`, `"E6/Z3"`,
    `"(SU(6) x SU(4))/Z2"`) or an explicit `(algebra, quotient)` pair without
    requiring container-class imports.

    Args:
        algebra_or_name (str | RootSpace | GlobalLieGroup): Global group name,
            Cartan algebra label, `RootSpace`, or existing `GlobalLieGroup`.
        quotient (Iterable[Sequence[int]] | str | None, optional): Central
            subgroup generators in `Z(G_sc)` or mode string
            (`"simply_connected"`, `"adjoint"`). Defaults to None.
        name (str | None, optional): Optional custom display label override.
            Defaults to None.
        slansky (bool | None, optional): Fundamental coweight convention.
            Defaults to None.

    Returns:
        GlobalLieGroup: Configured global compact Lie group instance.
    """
    return GlobalLieGroup(
        algebra_or_name,
        quotient=quotient,
        name=name,
        slansky=slansky,
    )


def simply_connected_group(
    algebra: str | RootSpace, *, slansky: bool | None = None
) -> GlobalLieGroup:
    """Return the simply-connected compact Lie group `G_sc` for `algebra`.

    Args:
        algebra (str | RootSpace): Simple or semisimple Lie algebra
            specification.
        slansky (bool | None, optional): Coweight numbering convention.
            Defaults to None.

    Returns:
        GlobalLieGroup: Universal compact cover `G_sc` (`pi_1(G_sc) = 1`).
    """
    cnt = LieGroupCenter(algebra, slansky=slansky)
    return GlobalLieGroup(cnt.algebra, (cnt.identity,), slansky=cnt.slansky)


def adjoint_group(
    algebra: str | RootSpace, *, slansky: bool | None = None
) -> GlobalLieGroup:
    """Return the centerless adjoint Lie group `G_ad = G_sc / Z(G_sc)`.

    Args:
        algebra (str | RootSpace): Simple or semisimple Lie algebra
            specification.
        slansky (bool | None, optional): Coweight numbering convention.
            Defaults to None.

    Returns:
        GlobalLieGroup: Adjoint compact Lie group `G_ad` (`Z(G_ad) = 1`).
    """
    cnt = LieGroupCenter(algebra, slansky=slansky)
    return GlobalLieGroup(cnt.algebra, cnt.elements, slansky=cnt.slansky)


def global_forms(
    algebra: str | RootSpace,
    *,
    up_to_isomorphism: bool = False,
    slansky: bool | None = None,
) -> list[GlobalLieGroup]:
    """Enumerate connected global Lie group forms `G_sc / Z_quot` of `g`.

    Includes every central subgroup `Z_quot subset Z(G_sc)` (including diagonal
    quotients when `algebra` is semisimple), ordered from simply connected
    (`Z_quot = 1`) to adjoint (`Z_quot = Z(G_sc)`). When
    `up_to_isomorphism=True`, deduplicates forms that are isomorphic as
    abstract compact Lie groups under outer automorphisms or factor
    permutations (for example, collapsing `SO(8)`, `Ss(8)`, and `Sc(8)` under
    `S_3` triality).

    Args:
        algebra (str | RootSpace): Simple or semisimple Lie algebra
            specification (`"A3"`, `"D4"`, `"A2 + A1"`, `"SO(4)"`).
        up_to_isomorphism (bool, optional): If True, retain one representative
            per abstract Lie-group isomorphism class. Defaults to False.
        slansky (bool | None, optional): Coweight numbering convention.
            Defaults to None.

    Returns:
        list[GlobalLieGroup]: Global Lie group forms of `algebra`.
    """
    cnt = LieGroupCenter(algebra, slansky=slansky)
    forms = [
        GlobalLieGroup(cnt.algebra, sub, slansky=cnt.slansky)
        for sub in cnt.subgroups()
    ]
    if not up_to_isomorphism:
        return forms

    def _iso_rep_priority(grp: GlobalLieGroup) -> int:
        """Rank standard orthogonal over semispinor labels in an iso class.

        Args:
            grp (GlobalLieGroup): Candidate global Lie group form.

        Returns:
            int: Priority score (`0` for `SO`, `1` default/`Ss`, `2` for `Sc`).
        """
        nm = grp.standard_name
        if nm.startswith("SO("):
            return 0
        if nm.startswith("Ss("):
            return 1
        if nm.startswith("Sc("):
            return 2
        return 1

    ordered = sorted(
        forms,
        key=lambda g: (g.fundamental_group_order, _iso_rep_priority(g)),
    )
    reps: list[GlobalLieGroup] = []
    for cand in ordered:
        if not any(cand.is_isomorphic_to(existing) for existing in reps):
            reps.append(cand)
    return reps
