"""Core data structures representing quiver nodes, edges, and topologies.

Defines the foundational QuiverNode and CoreQuiver container classes that encode
gauge algebra assignments, flavor flags, and adjacency data for moduli spaces.
"""

from __future__ import annotations

import copy
import re
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Self

import networkx as nx
import numpy as np


_ALLOWED_ALGEBRAS = (
    "U",
    "SU",
    "PSU",
    "SO",
    "Spin",
    "O",
    "O+",
    "O-",
    "Pin",
    "Pin+",
    "Pin-",
    "USp",
    "G2",
    "F4",
    "E6",
    "E7",
    "E8",
)
_EXCEPTIONAL_SPECS: dict[str, tuple[int, int, int]] = {
    "G2": (2, 7, 1),
    "F4": (4, 26, 2),
    "E6": (6, 27, 0),
    "E7": (7, 56, 0),
    "E8": (8, 248, 8),
}
_DISCONNECTED_ORTHO_FORMS = ("O", "O+", "O-", "Pin+", "Pin-")
_ALL_ORTHO_GLOBAL_FORMS = ("SO", "Spin", "O", "O+", "O-", "Pin", "Pin+", "Pin-")
_NODE_SPEC_RE = re.compile(
    r"^\s*(?P<flavor>\[)?\s*"
    r"(?:"
    r"(?P<alg>[A-Za-z_]+\d*[+-]?)\s*\(\s*(?P<N>\d+)\s*\)"
    r"(?:\s*/\s*(?P<quot>[Zz]_?[+-]?\d+))?"
    r"|(?P<exc>(?:[Gg]_?2|[Ff]_?4|[Ee]_?[678]))(?:_(?P<exc_gf>[Aa][Dd]))?"
    r"|(?P<bare_N>\d+)"
    r")"
    r"\s*(?P<flavor_close>\])?\s*$"
)
_ALGEBRA_QUOT_RE = re.compile(
    r"^\s*(?P<base>[Ss][Uu]|[Uu])\s*/\s*(?P<quot>[Zz]_?[+-]?\d+)\s*$"
)
_CYCLIC_GF_RE = re.compile(
    r"^(?:(?P<pref>[Ss][Uu]|[Uu])\s*/\s*)?[Zz]_?(?P<ord>[+-]?\d+)$"
)
_NODE_DEC_SUFFIX_RE = re.compile(
    r"\s*\{\s*dec\s*=\s*(?P<dec>[^{}]*?)\s*\}\s*(?P<close>\])?\s*$",
    re.IGNORECASE,
)


def _normalize_decoration(decoration: str | int | None) -> str | None:
    """Normalize an optional node or subgraph decoration tag to `str` or `None`.

    Args:
        decoration (str | int | None): Raw decoration identifier (`None`,
            empty string `""`, non-boolean integer, or non-empty tag string).

    Returns:
        str | None: Canonical stripped string tag (e.g. `"1"`, `"A"`), or
        `None` when undecorated.

    Raises:
        TypeError: If `decoration` is a boolean or unsupported type.
    """
    if decoration is None:
        return None
    if isinstance(decoration, bool):
        raise TypeError(
            f"decoration must be a str, int, or None, got bool: {decoration!r}"
        )
    if isinstance(decoration, (int, np.integer)):
        return str(int(decoration))
    if isinstance(decoration, str):
        clean = decoration.strip()
        return clean if clean else None
    raise TypeError(
        f"decoration must be a str, int, or None, got "
        f"{type(decoration).__name__}: {decoration!r}"
    )


def _extract_node_decoration_suffix(spec: str) -> tuple[str, str | None]:
    """Strip an optional `{dec=<tag>}` suffix from a node specification string.

    Args:
        spec (str): Raw node specification string.

    Returns:
        tuple[str, str | None]: Pair `(base_spec, normalized_decoration)`.

    Raises:
        ValueError: If `{dec=...}` is present with an empty tag.
    """
    match = _NODE_DEC_SUFFIX_RE.search(spec)
    if match is None:
        return spec, None
    raw_dec = match.group("dec").strip()
    if not raw_dec:
        raise ValueError(
            f"Empty decoration tag in QuiverNode specification {spec!r}."
        )
    close_br = match.group("close") or ""
    base_spec = spec[: match.start()] + close_br
    return base_spec, raw_dec


class _CallableInt(int):
    """Integer value that can also be called as a zero-argument method."""

    def __call__(self) -> int:
        """Return the integer value when called as a method.

        Returns:
            int: Evaluated integer value.
        """
        return int(self)


def _normalize_discrete_theta(
    discrete_theta: str | int | bool | None,
) -> str | None:
    """Normalize a discrete theta angle parameter to `'+'`, `'-'`, or `None`.

    Args:
        discrete_theta (str | int | bool | None): Raw discrete theta selector
            (`None`, `'+'`, `'-'`, `'0'`, `'1'`, `0`, `1`).

    Returns:
        str | None: Canonical `'+'`, `'-'`, or `None`.

    Raises:
        ValueError: If `discrete_theta` is not a recognized indicator.
    """
    if discrete_theta is None:
        return None
    if isinstance(discrete_theta, bool):
        return "-" if discrete_theta else "+"
    if isinstance(discrete_theta, (int, np.integer)):
        if int(discrete_theta) == 0:
            return "+"
        if int(discrete_theta) == 1:
            return "-"
        raise ValueError(
            f"Unsupported integer discrete_theta={discrete_theta!r}; "
            "expected 0 ('+') or 1 ('-')."
        )
    if isinstance(discrete_theta, str):
        s = discrete_theta.strip().lower()
        if s in ("+", "0", "plus", "even", "false", "none", ""):
            return "+" if s != "" else None
        if s in ("-", "1", "minus", "odd", "true"):
            return "-"
    raise ValueError(
        f"Unsupported discrete_theta={discrete_theta!r}. Allowed values are "
        "'+', '-', 0, 1, or None."
    )


def _split_algebra_quotient_token(algebra: str) -> tuple[str, str | None]:
    """Split an optional `/Z{k}` suffix from a `"U"` or `"SU"` algebra token.

    Args:
        algebra (str): Raw algebra identifier string.

    Returns:
        tuple[str, str | None]: Pair `(base_algebra, cyclic_quotient_token)`.
    """
    m_q = _ALGEBRA_QUOT_RE.match(algebra)
    if m_q is None:
        return algebra, None
    return m_q.group("base").upper(), m_q.group("quot")


def _canonicalize_algebra_token(
    algebra: str,
    rank: int | None,
    N: int | None,
) -> str:
    """Canonicalize exceptional, unitary, and orthogonal algebra shorthands.

    Args:
        algebra (str): Raw algebra identifier string.
        rank (int | None): Optional Cartan rank parameter.
        N (int | None): Optional fundamental representation dimension.

    Returns:
        str: Canonicalized algebra token.
    """
    s = algebra.strip()
    su = s.upper().replace("_", "")
    if su in ("U", "SU", "PSU", "SO"):
        return su
    if su == "USP":
        return "USp"
    if su in ("G2", "F4", "E6", "E7", "E8"):
        return su
    if su == "G" and (rank in (2, 7, None) and N in (2, 7, None)):
        return "G2"
    if su == "F" and (rank in (4, 26, None) and N in (4, 26, None)):
        return "F4"
    if su == "E":
        if rank in (6, 7, 8):
            return f"E{rank}"
        if N in (6, 7, 8):
            return f"E{N}"
        if N == 27 or rank == 27:
            return "E6"
        if N == 56 or rank == 56:
            return "E7"
        if N == 248 or rank == 248:
            return "E8"
    if su in ("O", "O+", "O-"):
        return su
    if su in ("PIN", "PIN+", "PIN-"):
        return "Pin" + su[3:]
    if su == "SPIN":
        return "Spin"
    return s


def _require_int_not_bool(value: Any, name: str) -> int:
    """Validate that `value` is an integer and not a boolean.

    Args:
        value (Any): Candidate integer parameter.
        name (str): Parameter name for error reporting.

    Returns:
        int: Coerced Python `int`.

    Raises:
        TypeError: If `value` is a `bool` or not an integer.
    """
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise TypeError(
            f"{name} must be an integer, got {type(value).__name__}: {value!r}"
        )
    return int(value)


def _validate_ncc_value(value: Any) -> int:
    """Validate a connected-component count `ncc` value.

    Args:
        value (Any): Candidate non-negative integer component count.

    Returns:
        int: Validated non-negative integer `>= 0`.

    Raises:
        TypeError: If `value` is a `bool` or not an integer.
        ValueError: If `value < 0`.
    """
    ncc_int = _require_int_not_bool(value, "ncc")
    if ncc_int < 0:
        raise ValueError(
            f"ncc must be a non-negative integer, got {value!r}."
        )
    return ncc_int


def _resolve_cyclic_node_global_form(
    algebra: str,
    eff_n: int,
    raw_gf: Any,
) -> str | None:
    """Validate and canonicalize a cyclic center-quotient `global_form`.

    Args:
        algebra (str): Canonical unitary algebra (`"SU"` or `"U"`).
        eff_n (int): Defining fundamental dimension `N` of the node.
        raw_gf (Any): Candidate global-form specification (`None`, `"PSU"`,
            `"SU/Z{d}"`, `"U/Z{k}"`, or `"Z{d}"`).

    Returns:
        str | None: Canonical `global_form` (`"PSU"`, `"SU/Z{d}"`, `"U/Z{k}"`,
        or `None`).

    Raises:
        ValueError: If `raw_gf` is unsupported for `algebra`, if `eff_n` is too
            small, or if `d` does not divide `eff_n` on `"SU"`.
    """
    if raw_gf is None:
        return None
    if not isinstance(raw_gf, str):
        raise ValueError(
            f"global_form={raw_gf!r} is not supported for algebra={algebra!r}."
        )
    gf_clean = raw_gf.strip()
    gf_up = gf_clean.upper()
    if algebra == "SU":
        if gf_up == "SU":
            return None
        if gf_up == "PSU":
            if eff_n < 2:
                raise ValueError(
                    f"global_form='PSU' on 'SU' requires N >= 2, got N={eff_n}."
                )
            return "PSU"
        m_cyc = _CYCLIC_GF_RE.match(gf_clean)
        if m_cyc is not None:
            pref = m_cyc.group("pref")
            if pref is not None and pref.upper() != "SU":
                raise ValueError(
                    f"global_form={raw_gf!r} is not supported for "
                    f"algebra={algebra!r}."
                )
            d_ord = int(m_cyc.group("ord"))
            if eff_n < 2:
                raise ValueError(
                    f"Cyclic quotient global_form={raw_gf!r} on 'SU' requires "
                    f"N >= 2, got N={eff_n}."
                )
            if d_ord < 1:
                raise ValueError(
                    f"Cyclic quotient order d must be >= 1, got d={d_ord} in "
                    f"global_form={raw_gf!r}."
                )
            if eff_n % d_ord != 0:
                raise ValueError(
                    f"Cyclic quotient order d={d_ord} must divide N={eff_n} "
                    f"for SU({eff_n})."
                )
            if d_ord == 1:
                return None
            if d_ord == eff_n:
                return "PSU"
            return f"SU/Z{d_ord}"
        raise ValueError(
            f"global_form={raw_gf!r} is not supported for algebra={algebra!r}."
        )

    if gf_up == "U":
        return None
    m_u = _CYCLIC_GF_RE.match(gf_clean)
    if m_u is not None:
        pref_u = m_u.group("pref")
        if pref_u is not None and pref_u.upper() != "U":
            raise ValueError(
                f"global_form={raw_gf!r} is not supported for "
                f"algebra={algebra!r}."
            )
        k_ord = int(m_u.group("ord"))
        if eff_n < 1:
            raise ValueError(
                f"Cyclic quotient global_form={raw_gf!r} on 'U' requires "
                f"N >= 1, got N={eff_n}."
            )
        if k_ord < 1:
            raise ValueError(
                f"Cyclic quotient order k must be >= 1, got k={k_ord} in "
                f"global_form={raw_gf!r}."
            )
        if k_ord == 1:
            return None
        return f"U/Z{k_ord}"
    raise ValueError(
        f"global_form={raw_gf!r} is not supported for algebra={algebra!r}."
    )


def _normalize_free_sector_quotient(
    quotient: Any,
    n_hypers: int | None = None,
) -> Any:
    """Validate and canonicalize an abelian quotient on decoupled hypers.

    Args:
        quotient (Any): Quotient specification:
            * `None` or `1` -> `None` (trivial action).
            * `int` `k >= 2` -> `int(k)` (uniform `Z_k` action `(+1, -1) mod k`
              on every hypermultiplet).
            * `Sequence[int]` `(k_1, ..., k_r)` -> `tuple[int, ...]` of orders
              `>= 2` with `1`s dropped (`None` if empty), acting with uniform
              charge `(1, ..., 1)` on each hypermultiplet.
            * `Mapping[str, Any]` `{"orders": (k_1, ...), "charges": ((q_11,
              ...), ...)}` -> canonical dict with `tuple[int, ...]` orders
              `k_j >= 2` and reduced integer charges `0 <= q_{a,j} < k_j`.
        n_hypers (int | None, optional): Number of decoupled hypermultiplets
            used to validate `len(charges) == n_hypers` when `n_hypers > 0`.
            Defaults to `None`.

    Returns:
        int | tuple[int, ...] | dict[str, Any] | None: Canonical normalized
        quotient representation.

    Raises:
        TypeError: If `quotient` (or any order/charge entry) is a `bool` or has
            an unsupported type.
        ValueError: If an integer quotient order is `< 1`, a mapping factor
            order is `< 2`, mapping keys are invalid, or `charges` dimensions
            mismatch `orders` or `n_hypers`.
    """
    if quotient is None:
        return None
    if isinstance(quotient, bool):
        raise TypeError(
            f"free-sector quotient cannot be a bool, got {quotient!r}."
        )
    if isinstance(quotient, (int, np.integer)):
        k_val = int(quotient)
        if k_val < 1:
            raise ValueError(
                f"free-sector quotient order must be >= 1, got {quotient!r}."
            )
        return None if k_val == 1 else k_val

    if isinstance(quotient, Sequence) and not isinstance(
        quotient, (str, bytes)
    ):
        orders_list: list[int] = []
        for idx, item in enumerate(quotient):
            k_item = _require_int_not_bool(item, f"quotient[{idx}]")
            if k_item < 1:
                raise ValueError(
                    "free-sector quotient factor order must be >= 1, "
                    f"got {item!r}."
                )
            if k_item >= 2:
                orders_list.append(k_item)
        return tuple(orders_list) if orders_list else None

    if isinstance(quotient, Mapping):
        allowed_keys = {"orders", "charges"}
        key_set = set(quotient.keys())
        if key_set != allowed_keys:
            raise ValueError(
                "Mapping free-sector quotient must contain exact keys "
                f"{{'orders', 'charges'}}, got {sorted(key_set)!r}."
            )
        raw_orders = quotient["orders"]
        raw_charges = quotient["charges"]
        if isinstance(raw_orders, (str, bytes)) or not isinstance(
            raw_orders, Sequence
        ):
            raise TypeError(
                "quotient['orders'] must be a sequence of integers >= 2, "
                f"got {type(raw_orders).__name__}."
            )
        if isinstance(raw_charges, (str, bytes)) or not isinstance(
            raw_charges, Sequence
        ):
            raise TypeError(
                "quotient['charges'] must be a sequence of per-hyper charge "
                f"tuples, got {type(raw_charges).__name__}."
            )
        orders_tup = tuple(
            _require_int_not_bool(k_raw, f"orders[{j}]")
            for j, k_raw in enumerate(raw_orders)
        )
        for k_j in orders_tup:
            if k_j < 2:
                raise ValueError(
                    "Mapping free-sector quotient orders must all be >= 2, "
                    f"got {k_j}."
                )
        if (
            n_hypers is not None
            and n_hypers > 0
            and len(raw_charges) != n_hypers
        ):
            raise ValueError(
                f"quotient['charges'] length ({len(raw_charges)}) must match "
                f"hypermultiplet count ({n_hypers})."
            )
        r_len = len(orders_tup)
        charges_rows: list[tuple[int, ...]] = []
        for a_idx, row in enumerate(raw_charges):
            if isinstance(row, (str, bytes)) or not isinstance(row, Sequence):
                raise TypeError(
                    f"quotient['charges'][{a_idx}] must be a sequence of "
                    f"integers, got {type(row).__name__}."
                )
            if len(row) != r_len:
                raise ValueError(
                    f"quotient['charges'][{a_idx}] length ({len(row)}) must "
                    f"match len(orders)={r_len}."
                )
            norm_row = tuple(
                _require_int_not_bool(q_val, f"charges[{a_idx}][{j_idx}]")
                % orders_tup[j_idx]
                for j_idx, q_val in enumerate(row)
            )
            charges_rows.append(norm_row)
        if not orders_tup:
            return None
        return {
            "orders": orders_tup,
            "charges": tuple(charges_rows),
        }

    raise TypeError(
        "Unsupported free-sector quotient specification; expected None, int, "
        "Sequence[int], or Mapping with 'orders' and 'charges', got "
        f"{type(quotient).__name__}: {quotient!r}."
    )


def _resolve_algebra_rank_n(
    algebra: str,
    rank: int | None,
    N: int | None,
    epsilon: int | None,
    global_form: str | None = None,
    discrete_theta: str | int | bool | None = None,
) -> tuple[str, int, int, str | None, str | None]:
    """Validate algebra, Cartan rank, defining dimension N, and global form.

    Args:
        algebra (str): Gauge or flavor Lie algebra label (`"U"`, `"SU"`,
            `"PSU"`, `"SO"`, `"Spin"`, `"O"`, `"O+"`, `"O-"`, `"Pin"`,
            `"Pin+"`, `"Pin-"`, `"USp"`, `"G2"`, `"F4"`, `"E6"`, `"E7"`, or
            `"E8"`).
        rank (int | None): Cartan rank r of the algebra.
        N (int | None): Fundamental representation dimension N.
        epsilon (int | None): Number of zero weights in the fundamental
            representation (0 or 1 for `SO(N)`, 1 for `G2`, 2 for `F4`,
            8 for `E8`).
        global_form (str | None, optional): Global group form override (`"SO"`,
            `"Spin"`, `"O"`, `"O+"`, `"O-"`, `"Pin"`, `"Pin+"`, `"Pin-"`,
            `"Ad"`, `"PSU"`, `"SU/Z{d}"`, `"U/Z{k}"`, `"Z{d}"`, or `None`).
            Defaults to `None`.
        discrete_theta (str | int | bool | None, optional): Discrete theta
            angle (`"+"`, `"-"`, or `None`) for disconnected orthogonal or Pin
            nodes. Defaults to `None`.

    Returns:
        tuple[str, int, int, str | None, str | None]: Normalized
        `(algebra, rank, epsilon, global_form, discrete_theta)`.

    Raises:
        TypeError: If `rank`, `N`, or `epsilon` is a `bool` or non-integer.
        ValueError: If the algebra or global form is unsupported or parameters
            conflict.
    """
    if rank is not None:
        rank = _require_int_not_bool(rank, "rank")
    if N is not None:
        N = _require_int_not_bool(N, "N")
    if epsilon is not None:
        epsilon = _require_int_not_bool(epsilon, "epsilon")

    norm_theta = _normalize_discrete_theta(discrete_theta)
    base_alg_raw, alg_quot = _split_algebra_quotient_token(algebra)
    algebra = _canonicalize_algebra_token(base_alg_raw, rank, N)
    if algebra not in _ALLOWED_ALGEBRAS:
        raise ValueError(
            f"Unsupported algebra {algebra!r}. Allowed algebras are "
            f"{_ALLOWED_ALGEBRAS} (use 'USp' with USp(2) = SU(2) instead "
            "of 'Sp')."
        )

    resolved_gf = global_form
    if isinstance(resolved_gf, str):
        gf_clean = resolved_gf.strip()
        gf_up = gf_clean.upper()
        if gf_up in ("O", "O+", "O-", "SO"):
            resolved_gf = gf_up
        elif gf_up in ("PIN", "PIN+", "PIN-"):
            resolved_gf = "Pin" + gf_up[3:]
        elif gf_up == "SPIN":
            resolved_gf = "Spin"
        elif gf_up == "PSU":
            resolved_gf = "PSU"
        elif gf_up in ("AD", "ADJOINT"):
            resolved_gf = "Ad"
        elif gf_up in ("SC", "SIMPLYCONNECTED", "SIMPLY_CONNECTED"):
            resolved_gf = None

    alg_implied_gf: str | None = alg_quot
    if algebra in ("Spin", "O", "O+", "O-", "Pin", "Pin+", "Pin-"):
        if resolved_gf is None:
            resolved_gf = algebra
        algebra = "SO"
    elif algebra == "PSU":
        alg_implied_gf = "PSU"
        if resolved_gf is None:
            resolved_gf = "PSU"
        algebra = "SU"
    elif alg_quot is not None and resolved_gf is None:
        resolved_gf = alg_quot

    if norm_theta is not None and algebra != "SO":
        raise ValueError(
            f"discrete_theta={discrete_theta!r} is only supported on "
            f"orthogonal ('SO'/'O'/'Pin') nodes, got algebra={algebra!r}."
        )

    if resolved_gf is not None and algebra not in ("SU", "U"):
        if algebra == "SO":
            if resolved_gf not in _ALL_ORTHO_GLOBAL_FORMS:
                raise ValueError(
                    f"Unsupported global_form {resolved_gf!r} for 'SO'. "
                    f"Allowed values are {_ALL_ORTHO_GLOBAL_FORMS} or None."
                )
            if resolved_gf == "SO":
                resolved_gf = None
            elif resolved_gf == "Pin":
                resolved_gf = "Pin-" if norm_theta == "-" else "Pin+"
            elif resolved_gf == "O":
                if norm_theta == "-":
                    resolved_gf = "O-"
                elif norm_theta == "+":
                    resolved_gf = "O+"
            elif resolved_gf == "O+" and norm_theta == "-":
                raise ValueError(
                    "Conflicting global_form='O+' and discrete_theta='-'."
                )
            elif resolved_gf == "O-" and norm_theta == "+":
                raise ValueError(
                    "Conflicting global_form='O-' and discrete_theta='+'."
                )
            elif resolved_gf == "Pin+" and norm_theta == "-":
                raise ValueError(
                    "Conflicting global_form='Pin+' and discrete_theta='-'."
                )
            elif resolved_gf == "Pin-" and norm_theta == "+":
                raise ValueError(
                    "Conflicting global_form='Pin-' and discrete_theta='+'."
                )
        elif algebra in ("E6", "E7"):
            if resolved_gf not in ("Ad",):
                raise ValueError(
                    f"Unsupported global_form {resolved_gf!r} for {algebra!r}. "
                    "Allowed values are 'Ad' or None."
                )
        else:
            raise ValueError(
                f"global_form={resolved_gf!r} is not supported for "
                f"algebra={algebra!r}."
            )

    if algebra == "SO" and norm_theta is None:
        if resolved_gf in ("O-", "Pin-"):
            norm_theta = "-"
        elif resolved_gf in ("O+", "Pin+"):
            norm_theta = "+"

    if algebra in _EXCEPTIONAL_SPECS:
        exp_rank, exp_n, exp_eps = _EXCEPTIONAL_SPECS[algebra]
        if epsilon is not None and epsilon not in (0, exp_eps):
            raise ValueError(
                f"Invalid epsilon={epsilon} for {algebra} (expected {exp_eps})."
            )
        if rank is not None and rank not in (exp_rank, exp_n):
            raise ValueError(
                f"Inconsistent rank={rank} for {algebra} "
                f"(expected rank={exp_rank})."
            )
        if N is not None and N not in (exp_n, exp_rank):
            raise ValueError(
                f"Inconsistent N={N} for {algebra} (expected N={exp_n})."
            )
        if (
            rank is not None
            and N is not None
            and not (rank == exp_rank and exp_n == N)
        ):
            raise ValueError(
                f"Inconsistent rank={rank} and N={N} for {algebra} "
                f"(expected rank={exp_rank}, N={exp_n})."
            )
        return algebra, exp_rank, exp_eps, resolved_gf, norm_theta

    eps = 0 if epsilon is None else epsilon
    if eps not in (0, 1):
        raise ValueError(f"epsilon must be 0 or 1, got {eps}")
    if eps == 1 and algebra != "SO":
        raise ValueError("epsilon can only be 1 for SO gauge groups (SO(odd))")

    if N is not None and rank is None:
        if N < 0:
            raise ValueError(f"Dimension N must be non-negative, got {N}")
        if algebra == "U":
            rank = N
        elif algebra == "SU":
            if N == 1:
                raise ValueError("SU(N) requires N >= 2 (or N = 0)")
            rank = N - 1 if N > 0 else 0
        elif algebra == "SO":
            rank = N // 2
            eps = N % 2
        elif algebra == "USp":
            if N % 2 != 0:
                raise ValueError(
                    f"USp(N) requires an even dimension N = 2r, got N={N}"
                )
            rank = N // 2
            eps = 0
    elif rank is not None and N is not None:
        if algebra == "U":
            expected_n = rank
        elif algebra == "SU":
            expected_n = rank + 1 if rank > 0 else 0
        elif algebra == "SO":
            if epsilon is None:
                eps = N % 2
            expected_n = 2 * rank + eps
        else:
            expected_n = 2 * rank
        if expected_n != N:
            raise ValueError(
                f"Inconsistent rank={rank} and N={N} for algebra={algebra!r} "
                f"(expected N={expected_n})."
            )
    elif rank is None and N is None:
        raise ValueError("Either 'rank' or 'N' must be provided to QuiverNode.")

    if rank is None:
        raise ValueError("Either 'rank' or 'N' must be provided to QuiverNode.")
    if rank < 0:
        raise ValueError(f"rank must be non-negative, got {rank}")
    if (
        algebra == "SO"
        and resolved_gf in ("Spin", "Pin+", "Pin-")
        and (2 * rank + eps) < 2
    ):
        raise ValueError(
            f"global_form={resolved_gf!r} requires N >= 2, got "
            f"N={2 * rank + eps}."
        )
    if algebra in ("SU", "U"):
        eff_n_unitary = (
            rank
            if algebra == "U"
            else (rank + 1 if rank > 0 else 0)
        )
        resolved_gf = _resolve_cyclic_node_global_form(
            algebra, eff_n_unitary, resolved_gf
        )
        if alg_implied_gf is not None and global_form is not None:
            implied_norm = _resolve_cyclic_node_global_form(
                algebra, eff_n_unitary, alg_implied_gf
            )
            if implied_norm != resolved_gf:
                raise ValueError(
                    f"Conflicting algebra quotient {alg_implied_gf!r} and "
                    f"global_form={global_form!r}."
                )

    return algebra, rank, eps, resolved_gf, norm_theta


@dataclass(init=False, eq=False)
class QuiverNode:
    """Data class representing a single gauge or flavor node in a quiver.

    Stores the Cartan rank `rank` (r), the Lie algebra family `algebra` (`U`,
    `SU`, `SO`, `USp`, `G2`, `F4`, `E6`, `E7`, or `E8`), the zero-weight parity
    count `epsilon`, the optional global Lie group form `global_form` (`"Spin"`,
    `"O"`, `"O+"`, `"O-"`, `"Pin+"`, `"Pin-"` for orthogonal nodes, `"Ad"` for
    adjoint `E6`/`E7`, or `None` for the default connected form), and the
    optional discrete theta angle `discrete_theta` (`"+"` or `"-"`), while
    exposing the minimal fundamental representation dimension `N`:

    * U(N): rank = N, N = rank.
    * SU(N): rank = N - 1, N = rank + 1.
    * SO(N) / Spin(N) / O(N) / O+(N) / O-(N) / Pin+(N) / Pin-(N):
      rank = floor(N / 2), epsilon = N mod 2, N = 2*rank + epsilon (in
      particular, SO(1) / O(1) has rank = 0, epsilon = 1, N = 1).
    * USp(2r): rank = r = N / 2, epsilon = 0, N = 2r (following the convention
      USp(2) ~= SU(2)).
    * G2: rank = 2, N = 7, epsilon = 1.
    * F4: rank = 4, N = 26, epsilon = 2.
    * E6: rank = 6, N = 27, epsilon = 0.
    * E7: rank = 7, N = 56, epsilon = 0.
    * E8: rank = 8, N = 248, epsilon = 8.

    Attributes:
        rank (int): Cartan rank r of the Lie algebra.
        is_flavor (bool): True if the node is a flavor node (drawn as a square).
        is_rebalancing (bool): True if the node was inserted for rebalancing.
        excess_number (int | float | None): Node excess e_i (balance parameter).
        cluster (str | None): Cluster identifier for grouped nodes.
        algebra (str): Lie algebra type (`"U"`, `"SU"`, `"SO"`, `"USp"`,
            `"G2"`, `"F4"`, `"E6"`, `"E7"`, or `"E8"`).
        epsilon (int): Number of zero weights in the fundamental representation
            (`N mod 2` in `{0, 1}` for `SO(N)`, `1` for `G2`, `2` for `F4`,
            `8` for `E8`, and `0` otherwise).
        global_form (str | None): Global group form (`"Spin"`, `"O"`, `"O+"`,
            `"O-"`, `"Pin+"`, `"Pin-"`, `"Ad"`, or `None`).
        discrete_theta (str | None): Discrete theta angle (`"+"`, `"-"`, or
            `None`) for disconnected orthogonal or Pin nodes.
        decoration (str | None): Optional decoration identifier (`"1"`, `"A"`,
            etc.) marking decorated nodes or groups (`None` if undecorated).
    """

    rank: int
    is_flavor: bool = False
    is_rebalancing: bool = False
    excess_number: int | float | None = None
    cluster: str | None = None
    algebra: str = "U"
    epsilon: int = 0
    global_form: str | None = None
    discrete_theta: str | None = None
    decoration: str | None = None

    def __init__(
        self,
        rank: int | str | None = None,
        is_flavor: bool = False,
        is_rebalancing: bool = False,
        excess_number: int | float | None = None,
        cluster: str | None = None,
        algebra: str | None = None,
        epsilon: int | None = None,
        *,
        N: int | None = None,
        global_form: str | None = None,
        discrete_theta: str | int | bool | None = None,
        decoration: str | int | None = None,
        label: str | None = None,
    ) -> None:
        """Initialize a QuiverNode from rank, defining dimension N, or string.

        Args:
            rank (int | str | None): Cartan rank r, or a string specification
                such as `"U(2)"`, `"[SU(3)]"`, `"SO(5)"`, `"Spin(7)"`,
                `"O(2)"`, `"O+(4)"`, `"O-(4)"`, `"Pin+(4)"`, `"USp(4)"`,
                `"G2"`, `"F4"`, `"E6"`, `"E7"`, `"E8"`, or `"U(2){dec=1}"`.
            is_flavor (bool): Whether the node is a flavor node. Defaults to
                False.
            is_rebalancing (bool): Whether the node is a rebalancing node.
                Defaults to False.
            excess_number (int | float | None): Precomputed excess number.
                Defaults to None.
            cluster (str | None): Cluster label. Defaults to None.
            algebra (str | None): Lie algebra family (`"U"`, `"SU"`, `"SO"`,
                `"Spin"`, `"O"`, `"O+"`, `"O-"`, `"Pin"`, `"Pin+"`, `"Pin-"`,
                `"USp"`, `"G2"`, `"F4"`, `"E6"`, `"E7"`, `"E8"`). Defaults to
                `None` (resolved to `"U"` when `rank` is not a string).
            epsilon (int | None): Parity/zero-weight indicator. Defaults to
                None (inferred from `N` or `algebra`).
            N (int | None): Defining representation dimension N. If given
                instead of `rank`, `rank` and `epsilon` are derived
                automatically.
            global_form (str | None, optional): Global group form (`"SO"`,
                `"Spin"`, `"O"`, `"O+"`, `"O-"`, `"Pin"`, `"Pin+"`, `"Pin-"`,
                `"Ad"`, or `None`). Defaults to `None`.
            discrete_theta (str | int | bool | None, optional): Discrete theta
                angle (`"+"`, `"-"`, or `None`) for disconnected orthogonal or
                Pin nodes. Defaults to `None`.
            decoration (str | int | None, optional): Optional decoration label
                (normalized to canonical `str`, or `None` when empty/omitted)
                identifying decorated quiver nodes. Defaults to `None`.
            label (str | None, optional): Ignored display label accepted for
                JSON dictionary deserialization compatibility. Defaults to
                `None`.

        Raises:
            TypeError: If `rank`, `N`, or `epsilon` is a `bool` or non-integer,
                or if `decoration` has an invalid type.
            ValueError: If explicit `algebra`, `N`, `epsilon`, `global_form`,
                `discrete_theta`, or `decoration` arguments conflict with a
                string `rank` token or with one another.
        """
        del label
        norm_dec = _normalize_decoration(decoration)
        if isinstance(rank, str):
            parsed = self.from_str(rank)
            if (
                decoration is not None
                and parsed.decoration is not None
                and norm_dec != parsed.decoration
            ):
                raise ValueError(
                    f"Explicit decoration={decoration!r} conflicts with "
                    f"string specification {rank!r} "
                    f"(decoration={parsed.decoration!r})."
                )
            if N is not None:
                n_chk = _require_int_not_bool(N, "N")
                if n_chk != parsed.N:
                    raise ValueError(
                        f"Explicit N={N} conflicts with string specification "
                        f"{rank!r} (N={parsed.N})."
                    )
            if epsilon is not None:
                eps_chk = _require_int_not_bool(epsilon, "epsilon")
                if eps_chk != parsed.epsilon:
                    raise ValueError(
                        f"Explicit epsilon={epsilon} conflicts with string "
                        f"specification {rank!r} (epsilon={parsed.epsilon})."
                    )
            parsed_gf = (
                "Pin"
                if (parsed.global_form == "Pin+" and "+" not in rank)
                else parsed.global_form
            )
            eff_gf = parsed_gf
            if global_form is not None:
                _, _, _, cand_gf, _ = _resolve_algebra_rank_n(
                    algebra=parsed.algebra,
                    rank=parsed.rank,
                    N=parsed.N,
                    epsilon=parsed.epsilon,
                    global_form=global_form,
                    discrete_theta=None,
                )
                if (
                    parsed_gf is not None
                    and cand_gf != parsed_gf
                    and not (
                        parsed_gf == "O" and cand_gf in ("O+", "O-")
                    )
                    and not (
                        parsed_gf == "Pin" and cand_gf in ("Pin+", "Pin-")
                    )
                ):
                    raise ValueError(
                        f"Explicit global_form={global_form!r} conflicts with "
                        f"string specification {rank!r} "
                        f"(global_form={parsed.global_form!r})."
                    )
                eff_gf = cand_gf
            if algebra is not None:
                base_alg_in, quot_alg_in = _split_algebra_quotient_token(
                    algebra
                )
                cand_tok = _canonicalize_algebra_token(
                    base_alg_in, parsed.rank, parsed.N
                )
                if cand_tok not in _ALLOWED_ALGEBRAS:
                    raise ValueError(
                        f"Unsupported algebra {algebra!r}. Allowed algebras "
                        f"are {_ALLOWED_ALGEBRAS}."
                    )
                if cand_tok in (
                    "Spin",
                    "O",
                    "O+",
                    "O-",
                    "Pin",
                    "Pin+",
                    "Pin-",
                ):
                    cand_alg = "SO"
                    cand_alg_gf: str | None = cand_tok
                elif cand_tok == "PSU":
                    cand_alg = "SU"
                    cand_alg_gf = "PSU"
                else:
                    cand_alg = cand_tok
                    cand_alg_gf = quot_alg_in
                if cand_alg_gf is not None and cand_alg in ("SU", "U"):
                    cand_alg_gf = _resolve_cyclic_node_global_form(
                        cand_alg, parsed.N, cand_alg_gf
                    )
                if cand_alg != parsed.algebra or (
                    cand_alg_gf is not None
                    and parsed_gf is not None
                    and cand_alg_gf != parsed_gf
                    and not (
                        parsed_gf == "O" and cand_alg_gf in ("O", "O+", "O-")
                    )
                    and not (
                        parsed_gf == "Pin"
                        and cand_alg_gf in ("Pin", "Pin+", "Pin-")
                    )
                ):
                    raise ValueError(
                        f"Explicit algebra={algebra!r} conflicts with string "
                        f"specification {rank!r} (algebra={parsed.algebra!r})."
                    )
                if eff_gf is None and cand_alg_gf is not None:
                    eff_gf = cand_alg_gf
            eff_theta = (
                (None if parsed_gf == "Pin" else parsed.discrete_theta)
                if discrete_theta is None
                else discrete_theta
            )
            alg, resolved_rank, eps, resolved_gf, resolved_theta = (
                _resolve_algebra_rank_n(
                    algebra=parsed.algebra,
                    rank=parsed.rank,
                    N=parsed.N,
                    epsilon=parsed.epsilon,
                    global_form=eff_gf,
                    discrete_theta=eff_theta,
                )
            )
            self.rank = resolved_rank
            self.is_flavor = parsed.is_flavor or is_flavor
            self.is_rebalancing = is_rebalancing
            self.excess_number = excess_number
            self.cluster = cluster
            self.algebra = alg
            self.epsilon = eps
            self.global_form = resolved_gf
            self.discrete_theta = resolved_theta
            self.decoration = (
                norm_dec if decoration is not None else parsed.decoration
            )
            return

        eff_algebra = "U" if algebra is None else algebra
        alg, resolved_rank, eps, resolved_gf, resolved_theta = (
            _resolve_algebra_rank_n(
                algebra=eff_algebra,
                rank=rank,
                N=N,
                epsilon=epsilon,
                global_form=global_form,
                discrete_theta=discrete_theta,
            )
        )
        self.rank = resolved_rank
        self.is_flavor = is_flavor
        self.is_rebalancing = is_rebalancing
        self.excess_number = excess_number
        self.cluster = cluster
        self.algebra = alg
        self.epsilon = eps
        self.global_form = resolved_gf
        self.discrete_theta = resolved_theta
        self.decoration = norm_dec

    @classmethod
    def from_str(cls, spec: str) -> QuiverNode:
        """Parse a concise string specification into a QuiverNode.

        Supports gauge strings such as `"U(2)"`, `"SU(3)"`, `"SO(5)"`,
        `"Spin(6)"`, `"O(2)"`, `"O+(4)"`, `"O-(4)"`, `"Pin+(4)"`, `"Pin-(6)"`,
        `"USp(4)"`, `"G2"`, `"F4"`, `"E6"`, `"E7"`, `"E8"`, or bare integer
        strings `"2"`, bracketed flavor strings such as `"[U(3)]"`,
        `"[SO(8)]"`, `"[Spin(7)]"`, `"[G2]"`, or `"[4]"`, and optional
        decoration suffixes `{dec=<tag>}` such as `"U(2){dec=1}"` or
        `"2{dec=A}"`.

        Args:
            spec (str): Node specification string.

        Returns:
            QuiverNode: Constructed node instance.

        Raises:
            ValueError: If the specification string is malformed or uses an
                unsupported algebra.
        """
        base_spec, dec_tag = _extract_node_decoration_suffix(spec)
        match = _NODE_SPEC_RE.match(base_spec)
        if not match:
            raise ValueError(
                f"Invalid QuiverNode specification {spec!r}. Expected forms "
                "like 'U(2)', '[SU(3)]', 'SO(5)', 'Spin(7)', 'O+(4)', "
                "'Pin+(4)', 'USp(4)', 'G2', 'F4', '2', '[3]', or "
                "'U(2){dec=1}'."
            )
        has_open = match.group("flavor") is not None
        has_close = match.group("flavor_close") is not None
        if has_open != has_close:
            raise ValueError(
                f"Mismatched brackets in QuiverNode specification {spec!r}."
            )
        is_flavor = has_open
        bare_n = match.group("bare_N")
        if bare_n is not None:
            return cls(
                N=int(bare_n),
                algebra="U",
                is_flavor=is_flavor,
                decoration=dec_tag,
            )

        exc_alg = match.group("exc")
        if exc_alg is not None:
            exc_gf = "Ad" if match.group("exc_gf") is not None else None
            return cls(
                algebra=exc_alg,
                is_flavor=is_flavor,
                global_form=exc_gf,
                decoration=dec_tag,
            )

        alg = match.group("alg")
        dim_n = int(match.group("N"))
        quot_gf = match.group("quot")
        return cls(
            N=dim_n,
            algebra=alg,
            is_flavor=is_flavor,
            global_form=quot_gf,
            decoration=dec_tag,
        )

    @property
    def N(self) -> int:
        """Return the minimal fundamental representation dimension N.

        Returns:
            int: Defining dimension N (`r` for `U(r)`, `r+1` for `SU(r+1)`,
            `2r+epsilon` for `SO(2r+epsilon)`, `2r` for `USp(2r)`, `7` for
            `G2`, `26` for `F4`, `27` for `E6`, `56` for `E7`, and `248` for
            `E8`).
        """
        if self.algebra in _EXCEPTIONAL_SPECS:
            return _EXCEPTIONAL_SPECS[self.algebra][1]
        if self.algebra == "U":
            return self.rank
        if self.algebra == "SU":
            return self.rank + 1 if self.rank > 0 else 0
        if self.algebra == "USp":
            return 2 * self.rank
        if self.algebra == "SO":
            return 2 * self.rank + self.epsilon
        return self.rank

    @N.setter
    def N(self, value: int) -> None:
        """Update rank and epsilon from a new defining dimension N.

        Args:
            value (int): New fundamental representation dimension N.
        """
        _, resolved_rank, eps, resolved_gf, _ = _resolve_algebra_rank_n(
            algebra=self.algebra,
            rank=None,
            N=value,
            epsilon=None,
            global_form=self.global_form,
            discrete_theta=self.discrete_theta,
        )
        self.rank = resolved_rank
        self.epsilon = eps
        self.global_form = resolved_gf

    @property
    def cyclic_quotient_order(self) -> int:
        """Return the cyclic center-quotient order `k` on `U` or `SU` nodes.

        Returns:
            int: `self.N` when `self.global_form == "PSU"`, `d` when
            `self.global_form` is `"SU/Z{d}"` or `"U/Z{d}"`, and `1`
            otherwise.
        """
        gf = self.global_form
        if gf is None:
            return 1
        if self.algebra == "SU" and gf == "PSU":
            return int(self.N)
        if self.algebra in ("SU", "U") and "/Z" in gf:
            return int(gf.split("/Z", 1)[1])
        return 1

    @property
    def is_gauge(self) -> bool:
        """Return True if this node is a gauge node (not a flavor node).

        Returns:
            bool: True if `self.is_flavor` is False, False otherwise.
        """
        return not self.is_flavor

    @property
    def label(self) -> str:
        """Return the human-readable algebra label of the node.

        Returns:
            str: Label such as `"U(2)"`, `"PSU(3)"`, `"SU(4)/Z2"`, `"U(3)/Z3"`,
            `"SO(5)"`, `"Spin(7)"`, `"O+(4)"`, `"Pin+(4)"`, `"G2"`, `"F4"`, or
            `"[USp(4)]"`.
        """
        if self.algebra in _EXCEPTIONAL_SPECS:
            core = (
                f"{self.algebra}_Ad"
                if self.global_form == "Ad"
                else self.algebra
            )
            return f"[{core}]" if self.is_flavor else core
        if self.algebra == "SU" and self.global_form == "PSU":
            core = f"PSU({self.N})"
            return f"[{core}]" if self.is_flavor else core
        if (
            self.algebra in ("SU", "U")
            and self.global_form is not None
            and "/Z" in self.global_form
        ):
            q_ord = self.global_form.split("/Z", 1)[1]
            core = f"{self.algebra}({self.N})/Z{q_ord}"
            return f"[{core}]" if self.is_flavor else core
        disp_alg = (
            self.global_form
            if self.global_form in ("Spin", "O", "O+", "O-", "Pin+", "Pin-")
            else self.algebra
        )
        core = f"{disp_alg}({self.N})"
        return f"[{core}]" if self.is_flavor else core

    @property
    def decorated_label(self) -> str:
        """Return the algebra label annotated with `{dec=...}` when decorated.

        Returns:
            str: `f"{self.label}{{dec={self.decoration}}}"` if
            `self.decoration is not None`, else `self.label`.
        """
        if self.decoration is not None:
            return f"{self.label}{{dec={self.decoration}}}"
        return self.label

    @property
    def latex(self) -> str:
        r"""Return the LaTeX-formatted algebra label of the node.

        Returns:
            str: LaTeX string such as `r"\mathrm{U}(2)"`,
            `r"\mathrm{PSU}(3)"`, `r"\mathrm{SU}(4)/\mathbb{Z}_{2}"`,
            `r"G_{2}"`, or `r"[\mathrm{SO}(5)]"`.
        """
        if self.algebra in _EXCEPTIONAL_SPECS:
            fam = self.algebra[0]
            rk = self.algebra[1:]
            core = rf"{fam}_{{{rk}}}"
            if self.global_form == "Ad":
                core += r"^{\mathrm{ad}}"
            return f"[{core}]" if self.is_flavor else core
        if self.algebra == "SU" and self.global_form == "PSU":
            core = rf"\mathrm{{PSU}}({self.N})"
            return f"[{core}]" if self.is_flavor else core
        if (
            self.algebra in ("SU", "U")
            and self.global_form is not None
            and "/Z" in self.global_form
        ):
            q_ord = self.global_form.split("/Z", 1)[1]
            core = (
                rf"\mathrm{{{self.algebra}}}({self.N})"
                rf"/\mathbb{{Z}}_{{{q_ord}}}"
            )
            return f"[{core}]" if self.is_flavor else core
        if self.global_form in ("O+", "O-", "Pin+", "Pin-"):
            base_gf = self.global_form[:-1]
            sign_gf = self.global_form[-1]
            disp_tex = rf"\mathrm{{{base_gf}}}^{{{sign_gf}}}"
        elif self.global_form in ("Spin", "O"):
            disp_tex = rf"\mathrm{{{self.global_form}}}"
        else:
            disp_tex = rf"\mathrm{{{self.algebra}}}"
        core = rf"{disp_tex}({self.N})"
        return f"[{core}]" if self.is_flavor else core

    def to_dict(self) -> dict[str, Any]:
        """Serialize this node into a JSON-compatible dictionary.

        The returned dictionary can be passed directly to `QuiverNode(**d)` or
        included in `Quiver(nodes, edges)`.

        Returns:
            dict[str, Any]: Dictionary encoding `label`, `algebra`, `rank`,
            `N`, `epsilon`, `is_flavor`, and optional `global_form`,
            `discrete_theta`, `decoration`, and `is_rebalancing`.
        """
        out: dict[str, Any] = {
            "label": self.label,
            "algebra": self.algebra,
            "rank": int(self.rank),
            "N": int(self.N),
            "epsilon": int(self.epsilon),
            "is_flavor": bool(self.is_flavor),
        }
        if self.global_form is not None:
            out["global_form"] = self.global_form
        if self.discrete_theta is not None:
            out["discrete_theta"] = self.discrete_theta
        if self.decoration is not None:
            out["decoration"] = self.decoration
        if self.is_rebalancing:
            out["is_rebalancing"] = True
        return out

    def __str__(self) -> str:
        """Return the concise human-readable node label.

        Returns:
            str: Node label string.
        """
        return self.label

    def __repr__(self) -> str:
        """Return a detailed representation with algebra, role, rank, and N.

        Returns:
            str: Detailed string representation of the `QuiverNode`.
        """
        role = "flavor" if self.is_flavor else "gauge"
        parts = [f"{self.label}", role, f"rank={self.rank}", f"N={self.N}"]
        if self.excess_number is not None:
            parts.append(f"excess={self.excess_number}")
        if self.is_rebalancing:
            parts.append("rebalancing")
        if self.decoration is not None:
            parts.append(f"decoration={self.decoration!r}")
        if self.cluster is not None:
            parts.append(f"cluster={self.cluster!r}")
        return f"QuiverNode({', '.join(parts)})"

    def __eq__(self, other: object) -> bool:
        """Compare two `QuiverNode` instances by algebra, rank, and role.

        If both nodes have an assigned `excess_number`, those are also
        compared; if either node is standalone (`excess_number is None`), only
        intrinsic node attributes are compared so that
        `Quiver("SO(5)")[0] == QuiverNode("SO(5)")`.

        Args:
            other (object): Object to compare against.

        Returns:
            bool: `True` if both nodes represent the same gauge/flavor node.
        """
        if not isinstance(other, QuiverNode):
            return NotImplemented
        intrinsic_eq = (
            self.rank == other.rank
            and self.is_flavor == other.is_flavor
            and self.is_rebalancing == other.is_rebalancing
            and self.algebra == other.algebra
            and self.epsilon == other.epsilon
            and self.global_form == other.global_form
            and self.discrete_theta == other.discrete_theta
            and self.decoration == other.decoration
        )
        if not intrinsic_eq:
            return False
        if (
            self.cluster is not None
            and other.cluster is not None
            and self.cluster != other.cluster
        ):
            return False
        if self.excess_number is not None and other.excess_number is not None:
            return self.excess_number == other.excess_number
        return True


class EdgeList(list):
    """List of `(u, v, weight)` edge tuples and hyperedges that is callable.

    Iterating over `quiver.edges` yields `(u, v, weight)` triples and any
    multi-node hyperedge tuples
    `((u_1, ..., u_p), multiplicity, charges, matter, reps)` directly, while
    calling `quiver.edges(data=True)` or `quiver.edges(data=False)` emulates
    the NetworkX `Graph.edges` interface on the 2-node graph edges.
    """

    def __call__(
        self, data: bool = False
    ) -> list[tuple[int, int]] | list[tuple[int, int, dict[str, Any]]]:
        """Return 2-node edges in NetworkX format when called as a method.

        Args:
            data (bool): If True, include edge attribute dictionaries
                `{"weight": w}`. Defaults to False.

        Returns:
            list: List of `(u, v)` pairs or `(u, v, {"weight": w})` triples.
        """
        two_node = [
            e
            for e in self
            if isinstance(e, (tuple, list))
            and len(e) == 3
            and isinstance(e[0], (int, np.integer))
        ]
        if data:
            return [(int(u), int(v), {"weight": w}) for u, v, w in two_node]
        return [(int(u), int(v)) for u, v, _ in two_node]


def _normalize_json_edge_weight(w: Any) -> Any:
    """Recursively convert list edge weights (e.g. from JSON) into tuples.

    Args:
        w (Any): Raw edge weight (integer, list, tuple, or dictionary).

    Returns:
        Any: Normalized edge weight with nested lists converted to tuples.
    """
    if isinstance(w, list):
        return tuple(_normalize_json_edge_weight(item) for item in w)
    return w


_NODE_INDEXED_HS_DICT_KEYS = frozenset(
    {
        "max_flux",
        "fugacities",
        "half_integer",
        "cyclic_quotient",
        "baryonic_flux",
        "parity",
        "discrete_theta",
        "flavor_reflection",
        "flavour_reflection",
        "phases",
        "weights",
        "charges",
        "coefficients",
    }
)


def _is_ascii_int_key(key: Any) -> bool:
    """Return True if `key` is an ASCII decimal integer string.

    Args:
        key (Any): Dictionary key candidate.

    Returns:
        bool: True when `key` is a string of optional leading `'-'` followed by
        ASCII digits.
    """
    if not isinstance(key, str) or not key.isascii():
        return False
    return key.isdigit() or (key.startswith("-") and key[1:].isdigit())


def _restore_int_keyed_mapping(mapping: Mapping[Any, Any]) -> dict[Any, Any]:
    """Coerce ASCII integer string keys of `mapping` back to `int`.

    Args:
        mapping (Mapping[Any, Any]): Node-indexed dictionary whose keys may
            have been stringified by JSON serialization.

    Returns:
        dict[Any, Any]: Dictionary with integer keys restored.
    """
    out: dict[Any, Any] = {}
    for k, v in mapping.items():
        new_k = int(k) if _is_ascii_int_key(k) else k
        if isinstance(v, Mapping):
            out[new_k] = _restore_int_keyed_mapping(v)
        else:
            out[new_k] = v
    return out


def _restore_nested_spec_entry(entry: Any) -> Any:
    """Restore node-indexed dictionaries inside `discrete_gauging` or specs.

    Args:
        entry (Any): Nested specification dictionary or sequence.

    Returns:
        Any: Specification with integer keys restored inside node-indexed
        sub-mappings.
    """
    if isinstance(entry, Mapping):
        if entry and all(_is_ascii_int_key(k) for k in entry):
            return _restore_int_keyed_mapping(entry)
        restored: dict[Any, Any] = {}
        for sk, sv in entry.items():
            eff_sk = int(sk) if _is_ascii_int_key(sk) else sk
            if isinstance(sv, Mapping) and (
                sk in _NODE_INDEXED_HS_DICT_KEYS
                or (sv and all(_is_ascii_int_key(ik) for ik in sv))
            ):
                restored[eff_sk] = _restore_int_keyed_mapping(sv)
            elif isinstance(sv, list):
                restored[eff_sk] = [
                    _restore_nested_spec_entry(item) for item in sv
                ]
            elif isinstance(sv, tuple):
                restored[eff_sk] = tuple(
                    _restore_nested_spec_entry(item) for item in sv
                )
            else:
                restored[eff_sk] = sv
        return restored
    if isinstance(entry, list):
        return [_restore_nested_spec_entry(item) for item in entry]
    if isinstance(entry, tuple):
        return tuple(_restore_nested_spec_entry(item) for item in entry)
    return entry


def _restore_hs_kwargs(raw: Mapping[str, Any] | None) -> dict[str, Any]:
    """Restore integer node-index keys in deserialized `hs_kwargs` mappings.

    JSON serialization coerces integer dictionary keys (`{0: ...}`) to strings
    (`{"0": ...}`). This helper restores integer keys inside node-indexed
    `hs_kwargs` options (`max_flux`, `fugacities`, `half_integer`, `parity`,
    `discrete_theta`, `flavor_reflection`) as well as nested node-keyed
    dictionaries inside `discrete_gauging` and `lattice_constraints`.

    Args:
        raw (Mapping[str, Any] | None): Raw or JSON-loaded `hs_kwargs` mapping.

    Returns:
        dict[str, Any]: Normalized `hs_kwargs` dictionary with integer node
        keys restored.
    """
    if not raw or not isinstance(raw, Mapping):
        return {}
    out: dict[str, Any] = {}
    for k, v in raw.items():
        key_str = str(k)
        if key_str in _NODE_INDEXED_HS_DICT_KEYS and isinstance(v, Mapping):
            out[key_str] = _restore_int_keyed_mapping(v)
        elif key_str in ("discrete_gauging", "lattice_constraints"):
            out[key_str] = _restore_nested_spec_entry(v)
        else:
            out[key_str] = v
    return out


def _remap_int_mapping(
    mapping: Mapping[Any, Any], node_map: Mapping[int, int]
) -> dict[Any, Any]:
    """Remap integer node keys of `mapping` through `node_map`.

    Args:
        mapping (Mapping[Any, Any]): Node-indexed dictionary.
        node_map (Mapping[int, int]): Old-to-new vertex index mapping.

    Returns:
        dict[Any, Any]: Dictionary retaining only surviving integer node keys
        (mapped to their new indices) alongside any non-integer keys.
    """
    out: dict[Any, Any] = {}
    for k, v in mapping.items():
        if isinstance(k, (int, np.integer)) and not isinstance(k, bool):
            k_int = int(k)
            if k_int not in node_map:
                continue
            new_k: Any = node_map[k_int]
        else:
            new_k = k
        if isinstance(v, Mapping) and v and all(
            isinstance(ik, (int, np.integer)) and not isinstance(ik, bool)
            for ik in v
        ):
            sub_v = _remap_int_mapping(v, node_map)
            if sub_v:
                out[new_k] = sub_v
        else:
            out[new_k] = copy.deepcopy(v)
    return out


def _remap_nested_hs_entry(
    entry: Any, node_map: Mapping[int, int]
) -> Any:
    """Remap nested `discrete_gauging` or `lattice_constraints` specs.

    Args:
        entry (Any): Nested specification dictionary or sequence.
        node_map (Mapping[int, int]): Old-to-new vertex index mapping.

    Returns:
        Any: Remapped specification, or `None` if its target node(s) are absent
        from `node_map`.
    """
    if isinstance(entry, Mapping):
        if entry and all(
            isinstance(ik, (int, np.integer)) and not isinstance(ik, bool)
            for ik in entry
        ):
            rem_all = _remap_int_mapping(entry, node_map)
            return rem_all if rem_all else None
        remapped: dict[Any, Any] = {}
        for sk, sv in entry.items():
            if (
                sk == "node"
                and isinstance(sv, (int, np.integer))
                and not isinstance(sv, bool)
            ):
                if int(sv) not in node_map:
                    return None
                remapped[sk] = node_map[int(sv)]
            elif sk == "nodes" and isinstance(
                sv, (list, tuple, set, frozenset)
            ):
                mapped_nodes = [
                    node_map[int(u)]
                    for u in sv
                    if isinstance(u, (int, np.integer))
                    and not isinstance(u, bool)
                    and int(u) in node_map
                ]
                if sv and not mapped_nodes:
                    return None
                remapped[sk] = (
                    type(sv)(mapped_nodes)
                    if isinstance(sv, (tuple, set, frozenset))
                    else mapped_nodes
                )
            elif sk == "terms" and isinstance(sv, (list, tuple)):
                mapped_terms = [
                    rt
                    for item in sv
                    if (rt := _remap_nested_hs_entry(item, node_map))
                    is not None
                ]
                if sv and not mapped_terms:
                    return None
                remapped[sk] = (
                    tuple(mapped_terms)
                    if isinstance(sv, tuple)
                    else mapped_terms
                )
            elif isinstance(sv, Mapping) and (
                sk in _NODE_INDEXED_HS_DICT_KEYS
                or (
                    sv
                    and all(
                        isinstance(ik, (int, np.integer))
                        and not isinstance(ik, bool)
                        for ik in sv
                    )
                )
            ):
                rem_sub = _remap_int_mapping(sv, node_map)
                if sv and not rem_sub:
                    return None
                remapped[sk] = rem_sub
            elif isinstance(sv, (list, tuple)):
                mapped_seq = [
                    ri
                    for item in sv
                    if (ri := _remap_nested_hs_entry(item, node_map))
                    is not None
                ]
                remapped[sk] = (
                    tuple(mapped_seq) if isinstance(sv, tuple) else mapped_seq
                )
            else:
                remapped[sk] = copy.deepcopy(sv)
        return remapped
    if isinstance(entry, (list, tuple)):
        items = [
            ri
            for item in entry
            if (ri := _remap_nested_hs_entry(item, node_map)) is not None
        ]
        return tuple(items) if isinstance(entry, tuple) else items
    return copy.deepcopy(entry)


def _remap_hs_kwargs(
    hs_kwargs: Mapping[str, Any] | None,
    node_map: Mapping[int, int],
) -> dict[str, Any]:
    """Remap node-indexed `hs_kwargs` entries under a vertex relabeling.

    Preserves global options (`refined=True`, `double_charge`, `slansky`,
    `order`, etc.) while filtering and remapping integer node indices in
    `max_flux`, `fugacities`, `half_integer`, `parity`, `discrete_theta`,
    `flavor_reflection`, `decoupling_node`, `unrefine_nodes`, sequence/set
    `refined`, `discrete_gauging`, and `lattice_constraints`.

    Args:
        hs_kwargs (Mapping[str, Any] | None): Source `hs_kwargs` dictionary.
        node_map (Mapping[int, int]): Mapping `{old_node_idx: new_node_idx}`
            for surviving vertices.

    Returns:
        dict[str, Any]: Remapped `hs_kwargs` dictionary.
    """
    if not hs_kwargs:
        return {}
    norm_kw = _restore_hs_kwargs(hs_kwargs)
    out: dict[str, Any] = {}
    for k, v in norm_kw.items():
        if k in _NODE_INDEXED_HS_DICT_KEYS and isinstance(v, Mapping):
            rem_d = _remap_int_mapping(v, node_map)
            if rem_d:
                out[k] = rem_d
        elif k in ("decoupling_node", "unrefine_nodes", "baryonic_flux"):
            if isinstance(v, bool) or v is None:
                out[k] = v
            elif isinstance(v, (int, np.integer)):
                if int(v) in node_map:
                    out[k] = node_map[int(v)]
            elif isinstance(v, (list, tuple, set, frozenset)):
                rem_seq = [
                    node_map[int(u)]
                    for u in v
                    if isinstance(u, (int, np.integer))
                    and not isinstance(u, bool)
                    and int(u) in node_map
                ]
                if rem_seq:
                    out[k] = (
                        type(v)(rem_seq)
                        if isinstance(v, (tuple, set, frozenset))
                        else rem_seq
                    )
        elif k == "refined" and isinstance(v, (list, tuple, set, frozenset)):
            rem_ref = [
                node_map[int(u)]
                for u in v
                if isinstance(u, (int, np.integer))
                and not isinstance(u, bool)
                and int(u) in node_map
            ]
            out[k] = (
                type(v)(rem_ref)
                if isinstance(v, (tuple, set, frozenset))
                else rem_ref
            )
        elif k in ("discrete_gauging", "lattice_constraints"):
            rem_nested = _remap_nested_hs_entry(v, node_map)
            if rem_nested:
                out[k] = rem_nested
        else:
            out[k] = copy.deepcopy(v)
    return out


def _canonicalize_hyperedge_rep(rep: str | None) -> str:
    """Normalize a hyperedge leg representation token to canonical form.

    Args:
        rep (str | None): Raw representation label.

    Returns:
        str: Canonical representation token (`"fundamental"`,
        `"antifundamental"`, `"adjoint"`, `"antisymmetric"`, `"symmetric"`,
        or `"determinant"`).

    Raises:
        ValueError: If `rep` is not a supported hyperedge representation.
    """
    if rep is None:
        return "fundamental"
    clean = str(rep).strip().lower().replace("-", "_").replace(" ", "_")
    if clean in ("fund", "fundamental", "vector", "vec", "def", "defining"):
        return "fundamental"
    if clean in (
        "antifund",
        "antifundamental",
        "anti_fundamental",
        "conj",
        "conjugate",
        "bar",
    ):
        return "antifundamental"
    if clean in ("adj", "adjoint"):
        return "adjoint"
    if clean in (
        "antisym",
        "antisymmetric",
        "anti_symmetric",
        "asym",
        "wedge2",
        "lambda2",
        "exterior2",
        "rank2_antisymmetric",
    ):
        return "antisymmetric"
    if clean in ("sym", "symmetric", "sym2", "rank2_symmetric"):
        return "symmetric"
    if clean in ("det", "determinant", "ab", "abelian"):
        return "determinant"
    raise ValueError(
        f"Unsupported representation {rep!r}. Allowed representations are "
        "'fundamental', 'antifundamental', 'adjoint', 'antisymmetric', "
        "'symmetric', or 'determinant'."
    )


def _normalize_hyperedge_spec(
    spec: Any,
    *,
    multiplicity: int | None = None,
    charges: Sequence[int] | None = None,
    matter: str | float | bool | None = None,
    reps: Sequence[str | None] | None = None,
) -> dict[str, Any] | None:
    """Normalize a raw multi-node hyperedge specification into canonical form.

    Args:
        spec (Any): Hyperedge dictionary, node sequence `(u_1, ..., u_p)`, or
            tuple `(nodes, multiplicity[, charges[, matter[, reps]]])`.
        multiplicity (int | None, optional): Explicit multiplicity override.
            Defaults to None.
        charges (Sequence[int] | None, optional): Explicit per-leg charges
            override. Defaults to None.
        matter (str | float | bool | None, optional): Matter content selector
            (`"full"` or `"half"`). Defaults to None.
        reps (Sequence[str | None] | None, optional): Explicit per-leg
            representation names. Defaults to None.

    Returns:
        dict[str, Any] | None: Canonicalized hyperedge dictionary with keys
        `"nodes"`, `"multiplicity"`, `"charges"`, `"matter"`, and `"reps"`,
        or `None` when multiplicity is zero.

    Raises:
        TypeError: If `multiplicity` is a boolean or non-integer.
        ValueError: If fewer than 2 nodes are provided, `multiplicity < 0`, or
            leg attribute lengths do not match `len(nodes)`.
    """
    raw_nodes: Any = None
    raw_mult: Any = multiplicity
    raw_charges: Any = charges
    raw_matter: Any = matter
    raw_reps: Any = reps

    if isinstance(spec, dict):
        raw_nodes = spec.get("nodes", spec.get("vertices"))
        if raw_mult is None:
            raw_mult = spec.get("multiplicity", spec.get("mult", 1))
        if raw_charges is None:
            raw_charges = spec.get("charges")
        if raw_matter is None:
            if "matter" in spec:
                raw_matter = spec["matter"]
            elif "half_hyper" in spec:
                raw_matter = "half" if spec["half_hyper"] else "full"
            elif "half" in spec:
                raw_matter = "half" if spec["half"] else "full"
        if raw_reps is None:
            raw_reps = spec.get("reps", spec.get("representations"))
    elif isinstance(spec, (tuple, list)):
        if (
            len(spec) >= 1
            and isinstance(spec[0], (tuple, list))
            and not isinstance(spec[0], (str, bytes))
        ):
            raw_nodes = spec[0]
            if len(spec) == 2 and isinstance(spec[1], dict):
                w_dict = spec[1]
                if raw_mult is None:
                    raw_mult = w_dict.get(
                        "multiplicity",
                        w_dict.get("mult", w_dict.get("weight", 1)),
                    )
                if raw_charges is None:
                    raw_charges = w_dict.get("charges")
                if raw_matter is None and "matter" in w_dict:
                    raw_matter = w_dict["matter"]
                if raw_reps is None:
                    raw_reps = w_dict.get("reps", w_dict.get("representations"))
            else:
                if raw_mult is None and len(spec) >= 2:
                    raw_mult = spec[1]
                if raw_charges is None and len(spec) >= 3:
                    raw_charges = spec[2]
                if raw_matter is None and len(spec) >= 4:
                    raw_matter = spec[3]
                if raw_reps is None and len(spec) >= 5:
                    raw_reps = spec[4]
        else:
            raw_nodes = spec
    else:
        raise ValueError(f"Unsupported hyperedge specification: {spec!r}")

    if raw_nodes is None:
        raise ValueError(f"Hyperedge specification missing 'nodes': {spec!r}")
    nodes_list = [int(u) for u in raw_nodes]
    p = len(nodes_list)
    if p < 2:
        raise ValueError(
            f"Hyperedge requires at least 2 nodes, got {p}: {nodes_list!r}"
        )

    mult_val = (
        1
        if raw_mult is None
        else _require_int_not_bool(raw_mult, "multiplicity")
    )
    if mult_val < 0:
        raise ValueError(
            f"Hyperedge multiplicity must be non-negative, got {raw_mult!r}."
        )
    if mult_val == 0:
        # Zero multiplicity represents an absent hyperedge (e.g. from
        # template subtraction remainders) and is treated as a no-op.
        return None

    if raw_charges is None:
        charges_list = [1] * p
    else:
        charges_list = [int(q) for q in raw_charges]
        if len(charges_list) != p:
            raise ValueError(
                f"Hyperedge charges length {len(charges_list)} does not match "
                f"nodes length {p}."
            )

    if raw_reps is None:
        reps_list = ["fundamental"] * p
    else:
        reps_list = [_canonicalize_hyperedge_rep(r) for r in raw_reps]
        if len(reps_list) != p:
            raise ValueError(
                f"Hyperedge reps length {len(reps_list)} does not match "
                f"nodes length {p}."
            )

    if raw_matter in ("half", "half-hyper", "half_hyper", "1/2", 0.5, True):
        matter_str = "half"
    else:
        matter_str = "full"

    legs = sorted(
        zip(nodes_list, charges_list, reps_list, strict=True),
        key=lambda item: (item[0], item[1], item[2]),
    )
    sorted_nodes = tuple(item[0] for item in legs)
    sorted_charges = tuple(item[1] for item in legs)
    sorted_reps = tuple(item[2] for item in legs)

    return {
        "nodes": sorted_nodes,
        "multiplicity": mult_val,
        "charges": sorted_charges,
        "matter": matter_str,
        "reps": sorted_reps,
    }


def _leg_frobenius_schur(
    node_data: QuiverNode, rep: str | None, charge: int
) -> int:
    """Return the Frobenius--Schur indicator (`-1`, `0`, or `+1`) of a leg.

    Evaluates the Frobenius--Schur indicator `FS(R)` in `{-1, 0, +1}` of a
    single hyperedge leg representation `rep` with charge `charge` on
    `node_data`: `+1` for real (orthogonal) representations, `-1` for
    pseudoreal (symplectic / quaternionic) representations, and `0` for
    complex representations.

    Args:
        node_data (QuiverNode): Target gauge or flavor node metadata.
        rep (str | None): Hyperedge representation label (`"fundamental"`,
            `"antifundamental"`, `"adjoint"`, `"antisymmetric"`,
            `"symmetric"`, `"determinant"`, or alias).
        charge (int): Integer hyperedge leg charge `q`.

    Returns:
        int: Frobenius--Schur indicator in `{-1, 0, 1}`.

    Raises:
        ValueError: If `rep == "determinant"` on an algebra without a
            non-trivial determinant character, or if `rep` is unsupported
            for `node_data.algebra`.
    """
    rep_norm = _canonicalize_hyperedge_rep(rep)
    n_val = int(getattr(node_data, "N", 0))
    if n_val <= 0:
        return 1
    alg = getattr(node_data, "algebra", "U")
    q = int(charge)

    if rep_norm == "determinant":
        if alg in ("SO", "O", "SU"):
            return 1
        if alg == "U":
            return 1 if q == 0 else 0
        raise ValueError(
            f"Representation 'determinant' is not supported for algebra "
            f"{alg!r} (only U(N), SU(N), and O(N) carry a determinant "
            "character)."
        )

    if alg == "U":
        if rep_norm == "adjoint":
            return 1
        return 0

    if alg == "SU":
        if rep_norm == "adjoint" or n_val == 1:
            return 1
        if rep_norm in ("fundamental", "antifundamental"):
            return -1 if n_val == 2 else 0
        if rep_norm == "antisymmetric":
            return 1 if n_val in (2, 4) else 0
        if rep_norm == "symmetric":
            return 1 if n_val == 2 else 0

    if alg == "USp":
        if rep_norm in ("fundamental", "antifundamental"):
            return -1
        if rep_norm in ("adjoint", "symmetric", "antisymmetric"):
            return 1

    if alg in ("SO", "O") and rep_norm in (
        "fundamental",
        "antifundamental",
        "adjoint",
        "antisymmetric",
        "symmetric",
    ):
        return 1

    if alg in ("G2", "F4", "E8"):
        return 1

    if alg == "E6":
        if rep_norm == "adjoint":
            return 1
        if rep_norm in (
            "fundamental",
            "antifundamental",
            "symmetric",
            "antisymmetric",
        ):
            return 0

    if alg == "E7":
        if rep_norm in ("fundamental", "antifundamental"):
            return -1
        if rep_norm in ("adjoint", "symmetric", "antisymmetric"):
            return 1

    raise ValueError(f"Unsupported representation {rep!r} on algebra {alg!r}.")


class CoreQuiver:
    """Core Quiver class handling graph structure and basic operations.

    Represents a quiver diagram as a `networkx.Graph` whose nodes store
    `QuiverNode` instances under the `"data"` key and whose edges carry a
    `"weight"` attribute encoding link multiplicity or charge pairs.
    """

    def __init__(
        self,
        node_list: (
            list[QuiverNode | int | str | dict[str, Any]] | dict[str, Any]
        ),
        edges_list: (
            list[tuple[int, int] | tuple[int, int, Any] | Any] | None
        ) = None,
        graph_type: str = "A",
        hyperedges: Sequence[Any] | None = None,
        hs_kwargs: dict[str, Any] | None = None,
        free_hypers: int = 0,
        free_twisted_hypers: int = 0,
        free_hypers_quotient: Any = None,
        free_twisted_hypers_quotient: Any = None,
    ) -> None:
        """Initialize the CoreQuiver.

        Args:
            node_list (list[QuiverNode | int | str | dict] | dict[str, Any]):
                Sequence of `QuiverNode` objects, integers (cast to gauge `U(N)`
                nodes), node strings (parsed via `QuiverNode.from_str`), or
                keyword dictionaries; or a full quiver dictionary containing
                `"nodes"` and `"edges"`.
            edges_list (list[tuple] | None, optional): Sequence of edges given
                as `(u, v)` (default weight 1), `(u, v, weight)`, or hyperedges
                `((u_1, ..., u_p), mult, charges, matter, reps)`.
            graph_type (str): Quiver family identifier (e.g. `"A"` for simply
                laced or `"B"`, `"C"`, `"D"` for folded quivers). Defaults to
                `"A"`.
            hyperedges (Sequence[Any] | None, optional): Optional sequence of
                multi-node hyperedge specifications (e.g. trifundamental or
                p-fundamental hypermultiplets or half-hypermultiplets).
                Defaults to None.
            hs_kwargs (dict[str, Any] | None, optional): Default keyword
                arguments forwarded to Hilbert series evaluation across Coulomb,
                Higgs, and wreathed branches (e.g. `branch`, `wreathed`,
                `group`, `subgroup`, `generators`, `refined`,
                `unrefine_nodes`, `fugacities`, `decoupling_node`,
                `double_charge`, `half_integer`, `cyclic_quotient`,
                `baryonic_flux`, `ungauge_mode`, `lattice_constraints`,
                `discrete_gauging`, `max_flux`, `slansky`). Defaults to None.
            free_hypers (int, optional): Number of decoupled Higgs-branch free
                hypermultiplets (`>= 0`) accompanying the quiver. Contributes
                `+free_hypers` to `dim_hb` and convolved free-hyper series to
                `higgs_hs`. Defaults to 0.
            free_twisted_hypers (int, optional): Number of decoupled
                Coulomb-branch free twisted hypermultiplets (`>= 0`).
                Contributes `+free_twisted_hypers` to `dim_cb` and convolved
                free-hyper series to `coulomb_hs`. Defaults to 0.
            free_hypers_quotient (Any, optional): Optional finite abelian
                symplectic quotient specification acting on `free_hypers`.
                Defaults to `None`.
            free_twisted_hypers_quotient (Any, optional): Optional finite
                abelian symplectic quotient specification acting on
                `free_twisted_hypers`. Defaults to `None`.

        Raises:
            TypeError: If `node_list` is a `str` or `bytes`, or if an element
                of `node_list`, free-sector parameter, or edge endpoint cannot
                be coerced as expected.
            ValueError: If `free_hypers` or `free_twisted_hypers` is negative,
                a free-sector quotient is invalid, or an edge specification is
                malformed.
            KeyError: If an edge, self-loop, or hyperedge references a node
                index absent from `self.graph`.
        """
        if isinstance(node_list, (str, bytes)):
            raise TypeError(
                "CoreQuiver node_list must be a sequence of node "
                "specifications or a dictionary, not a string or bytes."
            )
        fh_int = _require_int_not_bool(free_hypers, "free_hypers")
        fth_int = _require_int_not_bool(
            free_twisted_hypers, "free_twisted_hypers"
        )
        raw_dec_groups: Any = None
        if isinstance(node_list, dict):
            if "quiver" in node_list and isinstance(node_list["quiver"], dict):
                node_list = node_list["quiver"]
            if edges_list is None:
                edges_list = list(node_list.get("edges", []))
            if hyperedges is None and "hyperedges" in node_list:
                hyperedges = list(node_list["hyperedges"])
            if graph_type == "A" and "graph_type" in node_list:
                graph_type = str(node_list["graph_type"])
            if fh_int == 0 and "free_hypers" in node_list:
                fh_int = _require_int_not_bool(
                    node_list["free_hypers"], "free_hypers"
                )
            if fth_int == 0 and "free_twisted_hypers" in node_list:
                fth_int = _require_int_not_bool(
                    node_list["free_twisted_hypers"], "free_twisted_hypers"
                )
            if (
                free_hypers_quotient is None
                and "free_hypers_quotient" in node_list
            ):
                free_hypers_quotient = node_list["free_hypers_quotient"]
            if (
                free_twisted_hypers_quotient is None
                and "free_twisted_hypers_quotient" in node_list
            ):
                free_twisted_hypers_quotient = node_list[
                    "free_twisted_hypers_quotient"
                ]
            if "decoration_groups" in node_list:
                raw_dec_groups = node_list["decoration_groups"]
            if hs_kwargs is None:
                raw_kw = node_list.get(
                    "hs_kwargs", node_list.get("coulomb_hs_kwargs")
                )
                if isinstance(raw_kw, dict):
                    hs_kwargs = dict(raw_kw)
            node_list = list(node_list.get("nodes", []))
        if edges_list is None:
            edges_list = []

        if fh_int < 0:
            raise ValueError(
                f"free_hypers must be non-negative, got {fh_int}"
            )
        if fth_int < 0:
            raise ValueError(
                f"free_twisted_hypers must be non-negative, got {fth_int}"
            )
        norm_fh_q = _normalize_free_sector_quotient(
            free_hypers_quotient, n_hypers=fh_int
        )
        norm_fth_q = _normalize_free_sector_quotient(
            free_twisted_hypers_quotient, n_hypers=fth_int
        )

        self.graph_type = graph_type
        self.graph = nx.Graph()
        self.graph.graph["hyperedges"] = []
        self.graph.graph["decoration_groups"] = []
        self.graph.graph["hs_kwargs"] = (
            _restore_hs_kwargs(hs_kwargs) if hs_kwargs else {}
        )
        self.graph.graph["free_hypers"] = fh_int
        self.graph.graph["free_twisted_hypers"] = fth_int
        self.graph.graph["free_hypers_quotient"] = norm_fh_q
        self.graph.graph["free_twisted_hypers_quotient"] = norm_fth_q

        for i, node in enumerate(node_list):
            if isinstance(node, QuiverNode):
                qnode = copy.copy(node)
            elif isinstance(node, (int, np.integer)) and not isinstance(
                node, bool
            ):
                qnode = QuiverNode(rank=int(node))
            elif isinstance(node, str):
                qnode = QuiverNode.from_str(node)
            elif isinstance(node, dict):
                qnode = QuiverNode(**node)
            else:
                raise TypeError(
                    f"Unsupported node specification at index {i}: {node!r}"
                )
            self.graph.add_node(i, data=qnode)

        if isinstance(raw_dec_groups, Sequence) and not isinstance(
            raw_dec_groups, (str, bytes)
        ):
            for grp in raw_dec_groups:
                if not isinstance(grp, Mapping):
                    continue
                gid = _normalize_decoration(grp.get("id"))
                raw_gnodes = grp.get("nodes", ())
                if gid is None or not isinstance(
                    raw_gnodes, (list, tuple, set, frozenset)
                ):
                    continue
                gnodes = tuple(
                    sorted(
                        {
                            _require_int_not_bool(u, "decoration node")
                            for u in raw_gnodes
                            if int(u) in self.graph
                        }
                    )
                )
                if not gnodes:
                    continue
                gcol_raw = grp.get("color")
                gcol = (
                    str(gcol_raw).strip() or None
                    if gcol_raw is not None
                    else None
                )
                self.graph.graph["decoration_groups"].append(
                    {"id": gid, "nodes": gnodes, "color": gcol}
                )
                for u_g in gnodes:
                    if self.graph.nodes[u_g]["data"].decoration is None:
                        self.graph.nodes[u_g]["data"].decoration = gid

        for edge in edges_list:
            self._add_single_edge_or_hyperedge(edge)

        if hyperedges:
            for h_spec in hyperedges:
                self._append_hyperedge_spec(h_spec)

    def __setattr__(self, name: str, value: Any) -> None:
        """Validate attribute assignments such as `ncc` across subclasses.

        Args:
            name (str): Attribute identifier.
            value (Any): Assigned value.
        """
        if name == "ncc":
            value = _validate_ncc_value(value)
        super().__setattr__(name, value)

    def compute_connection(self) -> int:
        """Assign cluster IDs to connected components of the quiver graph.

        Updates `self.ncc` with the total number of connected components.

        Returns:
            int: Total number of connected components (`>= 0`).
        """
        from . import analysis

        self.ncc = analysis.compute_connection(self)
        return self.ncc

    @property
    def ncc(self) -> int:
        """Return the number of connected components in the quiver.

        Accounts for both 2-node edges and multi-node hyperedges.

        Returns:
            int: Total number of connected components.
        """
        cached = self.__dict__.get("_ncc")
        if cached is None:
            return self.compute_connection()
        return int(cached)

    @ncc.setter
    def ncc(self, value: int) -> None:
        """Store the precomputed number of connected components.

        Args:
            value (int): Non-negative connected component count.

        Raises:
            TypeError: If `value` is a boolean or non-integer.
            ValueError: If `value < 0`.
        """
        self.__dict__["_ncc"] = _validate_ncc_value(value)

    def _add_single_edge_or_hyperedge(self, edge: Any) -> None:
        """Insert or merge a single 2-node edge, self-loop, or hyperedge.

        Args:
            edge (Any): 2-node edge tuple `(u, v[, weight])`, self-loop, or
                multi-node hyperedge specification.

        Raises:
            ValueError: If `edge` is not a 2- or 3-element sequence (or valid
                hyperedge specification).
            TypeError: If edge endpoints are booleans or non-integers.
            KeyError: If `u` or `v` is not a node index in `self.graph`.
        """
        from .physics import _unpack_edge_channels

        if isinstance(edge, dict) or (
            isinstance(edge, (tuple, list))
            and len(edge) >= 1
            and isinstance(edge[0], (tuple, list))
            and not isinstance(edge[0], (str, bytes))
        ):
            self._append_hyperedge_spec(edge)
            return

        if (
            not isinstance(edge, Sequence)
            or isinstance(edge, (str, bytes))
            or len(edge) not in (2, 3)
        ):
            raise ValueError(
                "2-node edge specification must be a 2- or 3-element sequence "
                f"(u, v[, weight]), got {edge!r}."
            )
        if (
            isinstance(edge[0], bool)
            or not isinstance(edge[0], (int, np.integer))
            or isinstance(edge[1], bool)
            or not isinstance(edge[1], (int, np.integer))
        ):
            raise TypeError(
                f"Edge endpoints must be integer node indices, got {edge!r}."
            )
        u, v = int(edge[0]), int(edge[1])
        weight = _normalize_json_edge_weight(edge[2]) if len(edge) > 2 else 1
        if u == v:
            self._add_or_merge_self_loop(u, weight)
            return
        if u not in self.graph or v not in self.graph:
            missing = u if u not in self.graph else v
            raise KeyError(
                f"Edge ({u}, {v}) references unknown node index {missing}."
            )

        is_multi_edge = (
            isinstance(weight, (tuple, list))
            and len(weight) > 0
            and all(isinstance(item, (tuple, list)) for item in weight)
        )
        if self.graph.has_edge(u, v) or is_multi_edge:
            u_lo, u_hi = (u, v) if u < v else (v, u)
            is_lo_f = (
                self.graph.nodes[u_lo]["data"].is_flavor
                if u_lo in self.graph
                else False
            )
            is_hi_f = (
                self.graph.nodes[u_hi]["data"].is_flavor
                if u_hi in self.graph
                else False
            )
            is_u_f = (
                self.graph.nodes[u]["data"].is_flavor
                if u in self.graph
                else False
            )
            is_v_f = (
                self.graph.nodes[v]["data"].is_flavor
                if v in self.graph
                else False
            )
            raw_ch: list[tuple[int, int, int]] = []
            if self.graph.has_edge(u_lo, u_hi):
                old_w = self.graph.edges[u_lo, u_hi].get("weight", 1)
                raw_ch.extend(
                    _unpack_edge_channels(old_w, u_lo, u_hi, is_lo_f, is_hi_f)
                )
            for m_e, q_u, q_v in _unpack_edge_channels(
                weight, u, v, is_u_f, is_v_f
            ):
                if m_e < 0:
                    raise ValueError(
                        "Edge channel multiplicity must be non-negative, "
                        f"got {m_e}."
                    )
                q_lo, q_hi = (q_u, q_v) if u < v else (q_v, q_u)
                raw_ch.append((m_e, q_lo, q_hi))
            merged_ch: dict[tuple[int, int], int] = {}
            for m_e, q_lo, q_hi in raw_ch:
                # Zero-multiplicity channels represent absent links (e.g. from
                # adjacency matrices or subtraction remainders) and are skipped.
                if m_e > 0:
                    key_e = (q_lo, q_hi)
                    merged_ch[key_e] = merged_ch.get(key_e, 0) + m_e
            if not merged_ch:
                return
            if len(merged_ch) == 1:
                (q_lo, q_hi), m_e = next(iter(merged_ch.items()))
                stored_w: Any = (
                    m_e if (q_lo == 1 and q_hi == 1) else (m_e, q_lo, q_hi)
                )
            else:
                stored_w = tuple(
                    (m_e, q_lo, q_hi) for (q_lo, q_hi), m_e in merged_ch.items()
                )
            self.graph.add_edge(u_lo, u_hi, weight=stored_w)
            self.__dict__.pop("_ncc", None)
            return

        if isinstance(weight, tuple):
            if u > v:
                if len(weight) == 3:
                    weight = (weight[0], weight[2], weight[1])
                elif len(weight) == 2:
                    weight = (weight[1], weight[0])
            if len(weight) == 3:
                m_e, q0, q1 = (
                    int(weight[0]),
                    int(weight[1]),
                    int(weight[2]),
                )
                if m_e < 0:
                    raise ValueError(
                        "Edge channel multiplicity must be non-negative, "
                        f"got {m_e}."
                    )
                if m_e == 0:
                    # Zero multiplicity represents an absent edge (e.g. from
                    # adjacency matrices or subtraction remainders).
                    return
                if q0 < 0:
                    weight = (m_e, -q0, -q1)
            elif len(weight) == 2:
                q0, q1 = int(weight[0]), int(weight[1])
                if q0 < 0:
                    weight = (-q0, -q1)
            self.graph.add_edge(u, v, weight=weight)
            self.__dict__.pop("_ncc", None)
            return

        if isinstance(weight, bool) or not isinstance(
            weight, (int, float, np.integer, np.floating)
        ):
            raise TypeError(
                "Edge weight must be numeric or a charge tuple, "
                f"got {weight!r}."
            )
        if weight < 0:
            raise ValueError(
                f"Edge multiplicity must be non-negative, got {weight!r}."
            )
        if weight == 0:
            # Zero multiplicity denotes an absent edge (e.g. from adjacency
            # matrices or template subtraction remainders) and is a no-op.
            return
        self.graph.add_edge(u, v, weight=weight)
        self.__dict__.pop("_ncc", None)

    def add_edge(
        self,
        u_or_spec: Any,
        v_or_mult: Any = None,
        weight: Any = 1,
        *,
        charges: Sequence[int] | None = None,
        matter: str | None = None,
        reps: Sequence[str | None] | None = None,
    ) -> CoreQuiver:
        """Add a 2-node edge, self-loop, or multi-node hyperedge to the quiver.

        Accepts either `(u, v[, weight])` for a standard 2-node edge or
        self-loop, a single edge/hyperedge tuple or dictionary `u_or_spec`, or
        `([u_1, ..., u_p], multiplicity, ...)` for a multi-node hyperedge.

        Args:
            u_or_spec (Any): First endpoint node index `u`, node sequence
                `[u_1, ..., u_p]`, or complete edge/hyperedge specification.
            v_or_mult (Any, optional): Second endpoint node index `v` (when
                `u_or_spec` is an integer node index) or hyperedge multiplicity
                (when `u_or_spec` is a node sequence). Defaults to `None`.
            weight (Any, optional): Edge weight or multiplicity when adding a
                2-node edge `(u, v, weight)`. Defaults to `1`.
            charges (Sequence[int] | None, optional): Per-leg charges when
                adding a hyperedge. Defaults to `None`.
            matter (str | None, optional): Matter content (`"full"` or
                `"half"`) when adding a hyperedge. Defaults to `None`.
            reps (Sequence[str | None] | None, optional): Per-leg
                representations when adding a hyperedge. Defaults to `None`.

        Returns:
            CoreQuiver: `self` for method chaining.

        Raises:
            ValueError: If `u_or_spec` is an integer node index and `v_or_mult`
                is `None`.
            TypeError: If `u_or_spec` is not a supported edge or hyperedge
                specification.
        """
        if isinstance(u_or_spec, (int, np.integer)) and not isinstance(
            u_or_spec, bool
        ):
            if v_or_mult is None:
                raise ValueError(
                    "Second endpoint node index v is required when u is an int."
                )
            if charges is None and matter is None and reps is None:
                self._add_single_edge_or_hyperedge(
                    (int(u_or_spec), int(v_or_mult), weight)
                )
                return self
            if not isinstance(weight, (int, np.integer)) or isinstance(
                weight, bool
            ):
                raise ValueError(
                    "Edge weight must be an integer multiplicity when "
                    "charges, matter, or reps keyword arguments are supplied, "
                    f"got {weight!r}."
                )
            m = int(weight)
            if m < 0:
                raise ValueError(
                    f"Edge multiplicity must be non-negative, got {weight!r}."
                )
            u, v = int(u_or_spec), int(v_or_mult)
            if matter is not None and (
                (not isinstance(matter, bool) and isinstance(matter, int))
                or matter
                not in (
                    "full",
                    "half",
                    "half-hyper",
                    "half_hyper",
                    "1/2",
                    0.5,
                    True,
                    False,
                )
            ):
                raise ValueError(
                    f"Unsupported matter specification {matter!r}; "
                    "expected 'full' or 'half'."
                )
            is_half = matter is True or (
                not isinstance(matter, bool)
                and matter in ("half", "half-hyper", "half_hyper", "1/2", 0.5)
            )
            if (
                u == v
                and not is_half
                and (charges is None or len(charges) == 1)
                and (reps is None or len(reps) == 1)
            ):
                q_val = 1 if charges is None else int(charges[0])
                r_val = (
                    None
                    if reps is None
                    else _canonicalize_hyperedge_rep(reps[0])
                )
                if r_val in ("fundamental", "antifundamental"):
                    q_loop = (
                        -abs(q_val) if r_val == "antifundamental" else q_val
                    )
                    self._add_or_merge_self_loop(
                        u, {"mult": m, "q": q_loop, "rep": r_val}
                    )
                else:
                    self._add_or_merge_self_loop(
                        u, {"mult": m, "q": q_val, "rep": r_val}
                    )
                return self
            # Standard 2-node edges between self-dual algebras (SO, O, USp, G2,
            # F4, E7, E8) encode half-hypermultiplets on pseudoreal/real pairs;
            # explicit `matter="full"` (or `"half"`) must therefore be stored
            # as a 2-leg hyperedge to avoid doubling/halving ambiguity.
            both_self_dual = (
                u != v
                and u in self.graph
                and v in self.graph
                and self.graph.nodes[u]["data"].algebra
                in ("SO", "O", "USp", "G2", "F4", "E7", "E8")
                and self.graph.nodes[v]["data"].algebra
                in ("SO", "O", "USp", "G2", "F4", "E7", "E8")
            )
            if (
                u != v
                and not is_half
                and reps is None
                and not (matter is not None and both_self_dual)
            ):
                if charges is None:
                    self._add_single_edge_or_hyperedge((u, v, m))
                    return self
                if len(charges) != 2:
                    raise ValueError(
                        "2-node edge charges must have length 2, "
                        f"got {len(charges)}."
                    )
                q_u, q_v = int(charges[0]), int(charges[1])
                if u < v:
                    self._add_single_edge_or_hyperedge((u, v, (m, q_u, q_v)))
                else:
                    self._add_single_edge_or_hyperedge((v, u, (m, q_v, q_u)))
                return self
            if charges is not None and len(charges) != 2:
                raise ValueError(
                    "2-node hyperedge charges must have length 2, "
                    f"got {len(charges)}."
                )
            if reps is not None and len(reps) != 2:
                raise ValueError(
                    "2-node hyperedge reps must have length 2, "
                    f"got {len(reps)}."
                )
            self._append_hyperedge_spec(
                [u, v],
                multiplicity=m,
                charges=charges,
                matter=("half" if is_half else "full"),
                reps=reps,
            )
            return self
        if isinstance(u_or_spec, dict):
            self._append_hyperedge_spec(u_or_spec)
            return self
        if isinstance(u_or_spec, (tuple, list)):
            if (
                v_or_mult is None
                and charges is None
                and matter is None
                and reps is None
            ):
                if (
                    len(u_or_spec) in (2, 3)
                    and isinstance(u_or_spec[0], (int, np.integer))
                    and isinstance(u_or_spec[1], (int, np.integer))
                ):
                    self._add_single_edge_or_hyperedge(u_or_spec)
                    return self
                if len(u_or_spec) >= 1 and isinstance(
                    u_or_spec[0], (tuple, list)
                ):
                    self._append_hyperedge_spec(u_or_spec)
                    return self
            self._append_hyperedge_spec(
                u_or_spec,
                multiplicity=(1 if v_or_mult is None else int(v_or_mult)),
                charges=charges,
                matter=matter,
                reps=reps,
            )
            return self
        raise TypeError(f"Unsupported edge specification: {u_or_spec!r}")

    def _append_hyperedge_spec(
        self,
        spec: Any,
        *,
        multiplicity: int | None = None,
        charges: Sequence[int] | None = None,
        matter: str | float | bool | None = None,
        reps: Sequence[str | None] | None = None,
    ) -> dict[str, Any] | None:
        """Normalize and merge a hyperedge specification into `self.graph`.

        Args:
            spec (Any): Hyperedge dictionary, node sequence, or tuple.
            multiplicity (int | None, optional): Multiplicity override.
                Defaults to None.
            charges (Sequence[int] | None, optional): Per-leg charges override.
                Defaults to None.
            matter (str | float | bool | None, optional): Matter content
                (`"full"` or `"half"`). Defaults to None.
            reps (Sequence[str | None] | None, optional): Per-leg
                representation names. Defaults to None.

        Returns:
            dict[str, Any] | None: Canonicalized hyperedge dict, or `None` when
            ignored.

        Raises:
            KeyError: If any referenced node index does not exist in
                `self.graph`.
            ValueError: If `matter == "half"` and the tensor-product
                representation across legs is not pseudoreal
                (`prod_a FS(R_a) != -1`).
        """
        norm = _normalize_hyperedge_spec(
            spec,
            multiplicity=multiplicity,
            charges=charges,
            matter=matter,
            reps=reps,
        )
        if norm is None:
            return None
        for u in norm["nodes"]:
            if u not in self.graph:
                raise KeyError(f"Hyperedge references unknown node index {u}.")
        if norm["matter"] == "half":
            prod_fs = 1
            has_complex = False
            leg_summary: list[str] = []
            for u_a, q_a, r_a in zip(
                norm["nodes"], norm["charges"], norm["reps"], strict=True
            ):
                nd_a = self.graph.nodes[u_a]["data"]
                fs_a = _leg_frobenius_schur(nd_a, r_a, q_a)
                leg_summary.append(
                    f"node {u_a} ({nd_a.label}, rep={r_a!r}, q={q_a}: "
                    f"FS={fs_a})"
                )
                if fs_a == 0:
                    has_complex = True
                prod_fs *= fs_a
            if has_complex or prod_fs != -1:
                total_fs = 0 if has_complex else prod_fs
                kind_desc = (
                    "0 (complex)"
                    if total_fs == 0
                    else "+1 (strictly real / orthogonal)"
                )
                raise ValueError(
                    "Half-hypermultiplet hyperedge (matter='half') requires "
                    "a pseudoreal tensor-product representation "
                    "(prod_a FS(R_a) == -1), whereas the supplied legs "
                    f"[{', '.join(leg_summary)}] have total Frobenius-Schur "
                    f"indicator {kind_desc}."
                )
        he_list: list[dict[str, Any]] = self.graph.graph.setdefault(
            "hyperedges", []
        )
        key_new = (
            norm["nodes"],
            norm["charges"],
            norm["matter"],
            norm["reps"],
        )
        for existing in he_list:
            key_ex = (
                existing["nodes"],
                existing["charges"],
                existing["matter"],
                existing["reps"],
            )
            if key_ex == key_new:
                existing["multiplicity"] += norm["multiplicity"]
                self.__dict__.pop("_ncc", None)
                return existing
        he_list.append(norm)
        self.__dict__.pop("_ncc", None)
        return norm

    def add_hyperedge(
        self,
        nodes: Sequence[int] | dict[str, Any],
        multiplicity: int = 1,
        charges: Sequence[int] | None = None,
        matter: str = "full",
        reps: Sequence[str | None] | None = None,
        kind: str | None = None,
    ) -> CoreQuiver:
        """Add a multi-node hypermultiplet or half-hypermultiplet hyperedge.

        Args:
            nodes (Sequence[int] | dict[str, Any]): Ordered sequence of `>= 2`
                node indices `(u_1, ..., u_p)` or a full hyperedge dictionary.
            multiplicity (int, optional): Number of copies of the hyperedge.
                Defaults to 1.
            charges (Sequence[int] | None, optional): Per-leg charges
                `(q_1, ..., q_p)`. Defaults to `(1, ..., 1)`.
            matter (str, optional): `"full"` for a full hypermultiplet or
                `"half"` for a half-hypermultiplet. Defaults to `"full"`.
            reps (Sequence[str | None] | None, optional): Per-leg
                representation labels (`"fundamental"`, `"antifundamental"`,
                `"adjoint"`, `"antisymmetric"`, `"symmetric"`, `"determinant"`).
                Defaults to `("fundamental", ..., "fundamental")`.
            kind (str | None, optional): Alias for `matter` (`"full"` or
                `"half"`). Defaults to `None`.

        Returns:
            CoreQuiver: `self` for method chaining.
        """
        eff_matter = kind if kind is not None else matter
        if isinstance(nodes, dict):
            self._append_hyperedge_spec(nodes)
        else:
            self._append_hyperedge_spec(
                nodes,
                multiplicity=multiplicity,
                charges=charges,
                matter=eff_matter,
                reps=reps,
            )
        return self

    def _add_or_merge_self_loop(self, u: int, weight: Any) -> None:
        """Add or merge a self-loop weight specification onto node `u`.

        Args:
            u (int): Target node index in `self.graph`.
            weight (Any): Self-loop multiplicity, tuple, channel list, or
                dictionary specification.

        Raises:
            KeyError: If `u` is not a node in `self.graph`.
            ValueError: If a self-loop channel has negative multiplicity or
                zero charge.
        """
        if u not in self.graph:
            raise KeyError(f"Self-loop references unknown node index {u}.")
        from .physics import _unpack_self_loop_channels

        u_alg = self.graph.nodes[u]["data"].algebra
        raw_channels: list[tuple[int, int, str | None, bool]] = []
        if self.graph.has_edge(u, u):
            old_w = self.graph.edges[u, u].get("weight", 1)
            raw_channels.extend(_unpack_self_loop_channels(old_w, u_alg))
        for m_new, q_new, rep_new, tr_new in _unpack_self_loop_channels(
            weight, u_alg
        ):
            if m_new < 0:
                raise ValueError(
                    "Self-loop multiplicity must be non-negative, "
                    f"got {m_new}."
                )
            raw_channels.append((m_new, q_new, rep_new, tr_new))
        merged_self: dict[tuple[int, str | None, bool], int] = {}
        for m_c, q_c, rep_c, tr_c in raw_channels:
            # Zero-multiplicity self-loop channels denote absent loops (no-op).
            if m_c > 0:
                if q_c == 0:
                    raise ValueError(
                        "Matter channel charge cannot be 0 (use "
                        "quiver.free_hypers for gauge-neutral free "
                        "hypermultiplets)."
                    )
                key_c = (abs(q_c), rep_c, tr_c)
                merged_self[key_c] = merged_self.get(key_c, 0) + m_c
        if not merged_self:
            return
        if len(merged_self) == 1:
            (q_c, rep_c, tr_c), m_c = next(iter(merged_self.items()))
            if q_c == 1 and rep_c is None and not tr_c:
                stored_self: Any = m_c
            elif rep_c is None and not tr_c:
                stored_self = (m_c, q_c, q_c)
            elif not tr_c:
                stored_self = (m_c, q_c, rep_c)
            else:
                def_rep = "antisymmetric" if u_alg == "USp" else "adjoint"
                stored_self = (m_c, q_c, rep_c or def_rep, True)
        else:
            stored_self = tuple(
                (m_c, q_c, rep_c, tr_c)
                if tr_c
                else (m_c, q_c, q_c if rep_c is None else rep_c)
                for (q_c, rep_c, tr_c), m_c in merged_self.items()
            )
        self.graph.add_edge(u, u, weight=stored_self)

    def add_matter(
        self,
        node: int,
        rep: str = "adjoint",
        count: int = 1,
        *,
        charge: int = 1,
        traceless: bool = False,
        flavor_algebra: str = "U",
    ) -> CoreQuiver:
        """Attach `count` hypermultiplets in representation `rep` to `node`.

        For single-node rank-2 or abelian representations (`"adjoint"`,
        `"antisymmetric"`, `"symmetric"`, `"determinant"`), merges the matter
        channel into the self-loop on `(node, node)`. For `"fundamental"` or
        `"antifundamental"`, appends a new flavor node `[flavor_algebra(count)]`
        linked to `node`.

        Args:
            node (int): Target gauge node index in `self.graph`.
            rep (str, optional): Representation identifier (`"adjoint"` /
                `"adj"`, `"antisymmetric"` / `"asym"`, `"symmetric"` /
                `"sym"`, `"determinant"` / `"det"`, `"fundamental"` /
                `"fund"`, or `"antifundamental"` / `"antifund"`). Defaults to
                `"adjoint"`.
            count (int, optional): Number of hypermultiplets `>= 1` to add.
                Defaults to 1.
            charge (int, optional): Abelian or U(1) baryonic charge `q` of the
                hypermultiplet channel. Defaults to 1.
            traceless (bool, optional): If True, removes the neutral trace
                singlet from `"adjoint"`, `"antisymmetric"`, or `"symmetric"`
                self-loop channels. Defaults to False.
            flavor_algebra (str, optional): Flavor node algebra (`"U"`,
                `"SO"`, `"USp"`) used when `rep` is `"fundamental"` or
                `"antifundamental"`. Defaults to `"U"`.

        Returns:
            CoreQuiver: `self` for method chaining.

        Raises:
            KeyError: If `node` is not in `self.graph`.
            ValueError: If `count <= 0` or `rep` is not recognized.
        """
        if node not in self.graph:
            raise KeyError(f"Node index {node} not found in quiver.")
        mult = int(count)
        if mult <= 0:
            raise ValueError(
                f"Matter multiplicity count must be positive, got {count}."
            )
        norm_rep = _canonicalize_hyperedge_rep(rep)
        q_val = int(charge)
        if q_val == 0:
            raise ValueError(
                "Matter channel charge cannot be 0 (use quiver.free_hypers "
                "for gauge-neutral free hypermultiplets)."
            )
        if norm_rep in ("fundamental", "antifundamental"):
            f_idx = max(self.graph.nodes(), default=-1) + 1
            fnode = QuiverNode(N=mult, is_flavor=True, algebra=flavor_algebra)
            self.graph.add_node(f_idx, data=fnode)
            q_edge = -abs(q_val) if norm_rep == "antifundamental" else q_val
            w_edge: Any = 1 if q_edge == 1 else (1, q_edge, 1)
            self.graph.add_edge(node, f_idx, weight=w_edge)
            self.__dict__.pop("_ncc", None)
            return self
        self._add_or_merge_self_loop(
            node,
            {
                "mult": mult,
                "q": q_val,
                "rep": norm_rep,
                "traceless": bool(traceless),
            },
        )
        return self

    @property
    def hyperedges(self) -> list[dict[str, Any]]:
        """Return the list of standard multi-node hyperedge specifications.

        Returns:
            list[dict[str, Any]]: List of hyperedge dictionaries with keys
            `"nodes"`, `"multiplicity"`, `"charges"`, `"matter"`, and `"reps"`.
        """
        raw = self.graph.graph.get("hyperedges", [])
        return [
            dict(he)
            for he in raw
            if all(u in self.graph for u in he.get("nodes", ()))
        ]

    @property
    def n(self) -> int:
        """Return the total number of nodes currently in the quiver.

        Returns:
            int: Total node count.
        """
        return self.graph.number_of_nodes()

    @property
    def nodes(self) -> list[QuiverNode]:
        """Return QuiverNode objects ordered by graph index.

        Returns:
            list[QuiverNode]: Nodes ordered by ascending vertex index.
        """
        return [self.graph.nodes[i]["data"] for i in sorted(self.graph.nodes())]

    @property
    def nodes_data(self) -> list[QuiverNode]:
        """Return dynamic compatibility accessor for quiver nodes.

        Returns:
            list[QuiverNode]: Nodes ordered by ascending vertex index.
        """
        return self.nodes

    @property
    def edges(self) -> EdgeList:
        """Return the list of `(u, v, weight)` and hyperedge tuples.

        Returns:
            EdgeList: Callable list of `(u, v, weight)` triples and multi-node
            hyperedge tuples
            `((u_1, ..., u_p), multiplicity, charges, matter, reps)`.
        """
        items: list[Any] = [
            (min(u, v), max(u, v), data.get("weight", 1))
            for u, v, data in sorted(
                self.graph.edges(data=True),
                key=lambda e: (min(e[0], e[1]), max(e[0], e[1])),
            )
        ]
        for he in self.hyperedges:
            items.append(
                (
                    he["nodes"],
                    he["multiplicity"],
                    he["charges"],
                    he["matter"],
                    he["reps"],
                )
            )
        return EdgeList(items)

    @property
    def hs_kwargs(self) -> dict[str, Any]:
        """Return default Hilbert series evaluation options for this quiver.

        Returns:
            dict[str, Any]: Dictionary of default keyword arguments inherited by
            `hilbert_series`, `hilbert_series_coulomb_branch`,
            `hilbert_series_coulomb_branch_wreathed`,
            `hilbert_series_higgs_branch`, and
            `hilbert_series_higgs_branch_wreathed`.
        """
        raw = self.graph.graph.get("hs_kwargs")
        return dict(raw) if isinstance(raw, dict) else {}

    @hs_kwargs.setter
    def hs_kwargs(self, value: dict[str, Any] | None) -> None:
        """Set default Hilbert series evaluation options for this quiver.

        Args:
            value (dict[str, Any] | None): Dictionary of evaluation keyword
                arguments or `None` to clear.
        """
        self.graph.graph["hs_kwargs"] = (
            _restore_hs_kwargs(value) if value else {}
        )

    @property
    def free_hypers(self) -> int:
        """Return the number of decoupled Higgs-branch free hypermultiplets.

        Returns:
            int: Count of decoupled Higgs-branch free hypermultiplets (`>= 0`).
        """
        return int(self.graph.graph.get("free_hypers", 0))

    @free_hypers.setter
    def free_hypers(self, value: int) -> None:
        """Set the number of decoupled Higgs-branch free hypermultiplets.

        Args:
            value (int): Non-negative count of free hypermultiplets.

        Raises:
            TypeError: If `value` is a `bool` or non-integer.
            ValueError: If `value < 0` or conflicts with
                `self.free_hypers_quotient`.
        """
        fh_int = _require_int_not_bool(value, "free_hypers")
        if fh_int < 0:
            raise ValueError(f"free_hypers must be non-negative, got {value}")
        cur_q = self.graph.graph.get("free_hypers_quotient")
        if fh_int > 0 and cur_q is not None:
            _normalize_free_sector_quotient(cur_q, n_hypers=fh_int)
        self.graph.graph["free_hypers"] = fh_int

    @property
    def free_twisted_hypers(self) -> int:
        """Return the number of decoupled Coulomb-branch twisted hypers.

        Returns:
            int: Count of decoupled Coulomb-branch free twisted hypermultiplets
            (`>= 0`).
        """
        return int(self.graph.graph.get("free_twisted_hypers", 0))

    @free_twisted_hypers.setter
    def free_twisted_hypers(self, value: int) -> None:
        """Set the number of decoupled Coulomb-branch twisted hypermultiplets.

        Args:
            value (int): Non-negative count of free twisted hypermultiplets.

        Raises:
            TypeError: If `value` is a `bool` or non-integer.
            ValueError: If `value < 0` or conflicts with
                `self.free_twisted_hypers_quotient`.
        """
        fth_int = _require_int_not_bool(value, "free_twisted_hypers")
        if fth_int < 0:
            raise ValueError(
                f"free_twisted_hypers must be non-negative, got {value}"
            )
        cur_q = self.graph.graph.get("free_twisted_hypers_quotient")
        if fth_int > 0 and cur_q is not None:
            _normalize_free_sector_quotient(cur_q, n_hypers=fth_int)
        self.graph.graph["free_twisted_hypers"] = fth_int

    @property
    def free_hypers_quotient(self) -> Any:
        """Return the normalized abelian quotient on `self.free_hypers`.

        Returns:
            int | tuple[int, ...] | dict[str, Any] | None: Canonical normalized
            quotient specification or `None`.
        """
        return self.graph.graph.get("free_hypers_quotient")

    @free_hypers_quotient.setter
    def free_hypers_quotient(self, value: Any) -> None:
        """Validate and set the abelian quotient on `self.free_hypers`.

        Args:
            value (Any): Quotient specification (`None`, `int`, `Sequence[int]`,
                or `{"orders": ..., "charges": ...}`).
        """
        self.graph.graph["free_hypers_quotient"] = (
            _normalize_free_sector_quotient(value, n_hypers=self.free_hypers)
        )

    @property
    def free_twisted_hypers_quotient(self) -> Any:
        """Return the normalized abelian quotient on `self.free_twisted_hypers`.

        Returns:
            int | tuple[int, ...] | dict[str, Any] | None: Canonical normalized
            quotient specification or `None`.
        """
        return self.graph.graph.get("free_twisted_hypers_quotient")

    @free_twisted_hypers_quotient.setter
    def free_twisted_hypers_quotient(self, value: Any) -> None:
        """Validate and set the abelian quotient on `self.free_twisted_hypers`.

        Args:
            value (Any): Quotient specification (`None`, `int`, `Sequence[int]`,
                or `{"orders": ..., "charges": ...}`).
        """
        self.graph.graph["free_twisted_hypers_quotient"] = (
            _normalize_free_sector_quotient(
                value, n_hypers=self.free_twisted_hypers
            )
        )

    def interacting_quiver(self) -> Self:
        """Return a deep copy with all decoupled free-hyper sectors cleared.

        Zeros `free_hypers` and `free_twisted_hypers` and clears
        `free_hypers_quotient`, `free_twisted_hypers_quotient`, and any
        per-component free-sector metadata.

        Returns:
            Self: Deep copy of `self` with zero free and twisted-free hypers.
        """
        q_int = copy.deepcopy(self)
        q_int.graph.graph["free_hypers_quotient"] = None
        q_int.graph.graph["free_twisted_hypers_quotient"] = None
        q_int.graph.graph["free_hypers"] = 0
        q_int.graph.graph["free_twisted_hypers"] = 0
        for k_meta in [
            k
            for k in q_int.graph.graph
            if k.startswith(("_component_free_", "_empty_branch_free_"))
        ]:
            q_int.graph.graph.pop(k_meta, None)
        return q_int

    def to_dict(self, compact: bool = False) -> dict[str, Any]:
        """Serialize this quiver into a JSON-compatible dictionary.

        Both standard 2-node edges `[u, v, weight]` and multi-node hyperedges
        `[[u_1, ..., u_p], multiplicity, charges, matter, reps]` are included in
        the `"edges"` list so `Quiver(d["nodes"], d["edges"])` or `Quiver(d)`
        reconstructs the quiver directly.

        Args:
            compact (bool, optional): If `True`, serializes standard nodes as
                concise label strings (e.g. `"U(2)"`, `"[SO(4)]"`) instead of
                expanded attribute dictionaries. Defaults to `False`.

        Returns:
            dict[str, Any]: JSON-serializable quiver dictionary.
        """

        def _json_val(v: Any) -> Any:
            """Recursively convert tuples and NumPy integers to JSON types.

            Args:
                v (Any): Raw edge or attribute value.

            Returns:
                Any: JSON-compatible list or primitive value.
            """
            if isinstance(v, (tuple, list, set, frozenset)):
                return [_json_val(x) for x in v]
            if isinstance(v, np.integer):
                return int(v)
            if isinstance(v, dict):
                return {k: _json_val(val) for k, val in v.items()}
            return v

        if compact:
            nodes_out: list[Any] = [
                nd.to_dict()
                if (
                    nd.is_rebalancing
                    or nd.decoration is not None
                    or (
                        nd.discrete_theta is not None and nd.global_form is None
                    )
                )
                else nd.label
                for nd in self.nodes
            ]
        else:
            nodes_out = [nd.to_dict() for nd in self.nodes]
        edges_out = [_json_val(e) for e in self.edges]
        out: dict[str, Any] = {
            "nodes": nodes_out,
            "edges": edges_out,
        }
        if self.graph_type != "A":
            out["graph_type"] = self.graph_type
        if self.free_hypers > 0:
            out["free_hypers"] = int(self.free_hypers)
        if self.free_twisted_hypers > 0:
            out["free_twisted_hypers"] = int(self.free_twisted_hypers)
        if self.free_hypers_quotient is not None:
            out["free_hypers_quotient"] = _json_val(self.free_hypers_quotient)
        if self.free_twisted_hypers_quotient is not None:
            out["free_twisted_hypers_quotient"] = _json_val(
                self.free_twisted_hypers_quotient
            )
        if self.decoration_groups:
            out["decoration_groups"] = _json_val(self.decoration_groups)
        if self.hs_kwargs:
            out["hs_kwargs"] = _json_val(self.hs_kwargs)
        return out

    @property
    def decorations(self) -> dict[int, str]:
        """Return mapping of decorated node indices to canonical decoration IDs.

        Returns:
            dict[int, str]: Mapping `{node_id: decoration_label}` for every
            node carrying a non-`None` `decoration`.
        """
        return {
            nid: nd.decoration
            for nid in sorted(self.graph.nodes())
            if (nd := self.graph.nodes[nid].get("data")) is not None
            and nd.decoration is not None
        }

    @property
    def decoration_groups(self) -> list[dict[str, Any]]:
        """Return graph-level decorated subgraph group metadata dictionaries.

        Returns:
            list[dict[str, Any]]: List of group dictionaries with keys
            `"id"` (`str`), `"nodes"` (`tuple[int, ...]`), and `"color"`
            (`str | None`).
        """
        raw = self.graph.graph.get("decoration_groups", [])
        out: list[dict[str, Any]] = []
        for grp in raw:
            if not isinstance(grp, Mapping):
                continue
            gid = grp.get("id")
            gnodes = tuple(
                int(u) for u in grp.get("nodes", ()) if int(u) in self.graph
            )
            if gid is not None and gnodes:
                out.append(
                    {
                        "id": str(gid),
                        "nodes": gnodes,
                        "color": grp.get("color"),
                    }
                )
        return out

    def set_decoration(
        self,
        nodes: int | Sequence[int],
        label: str | int | None = "1",
        *,
        color: str | None = None,
    ) -> Self:
        """Assign or clear a decoration label on one or more quiver nodes.

        Updates `QuiverNode.decoration` on each specified node and synchronizes
        multi-node or colored entries in `self.graph.graph["decoration_groups"]`
        for decorated quiver and subgraph constructions.

        Args:
            nodes (int | Sequence[int]): Single integer vertex index or
                non-empty sequence of integer vertex indices.
            label (str | int | None, optional): Decoration identifier (e.g.
                `"1"`, `1`, `"A"`), or `None` / `""` to clear decorations on
                `nodes`. Defaults to `"1"`.
            color (str | None, optional): Optional highlight color associated
                with the decoration group. Defaults to `None`.

        Returns:
            Self: `self` for fluent method chaining.

        Raises:
            TypeError: If `nodes`, `label`, or `color` has an invalid type.
            ValueError: If `nodes` is an empty sequence.
            KeyError: If any index in `nodes` is absent from `self.graph`.
        """
        if isinstance(nodes, (int, np.integer)) and not isinstance(
            nodes, bool
        ):
            node_ids = [int(nodes)]
        elif isinstance(nodes, Sequence) and not isinstance(
            nodes, (str, bytes)
        ):
            node_ids = [_require_int_not_bool(u, "node") for u in nodes]
        else:
            raise TypeError(
                "nodes must be an integer node index or sequence of integer "
                f"node indices, got {type(nodes).__name__}: {nodes!r}"
            )
        if not node_ids:
            raise ValueError(
                "nodes sequence in set_decoration cannot be empty."
            )
        for nid in node_ids:
            if nid not in self.graph:
                raise KeyError(f"Node index {nid} not found in quiver.")

        norm_lbl = _normalize_decoration(label)
        if color is not None and not isinstance(color, str):
            raise TypeError(
                f"color must be a str or None, got {type(color).__name__}."
            )
        norm_color = color.strip() or None if isinstance(color, str) else None

        for nid in node_ids:
            self.graph.nodes[nid]["data"].decoration = norm_lbl

        target_set = set(node_ids)
        raw_groups = list(self.graph.graph.get("decoration_groups", []))
        updated_groups: list[dict[str, Any]] = []
        merged_into_existing = False

        for grp in raw_groups:
            gid = str(grp.get("id", ""))
            prev_nodes = [
                int(u) for u in grp.get("nodes", ()) if int(u) in self.graph
            ]
            if norm_lbl is not None and gid == norm_lbl:
                merged_nodes = tuple(sorted(set(prev_nodes) | target_set))
                eff_col = (
                    norm_color if norm_color is not None else grp.get("color")
                )
                updated_groups.append(
                    {"id": norm_lbl, "nodes": merged_nodes, "color": eff_col}
                )
                merged_into_existing = True
            else:
                rem_nodes = tuple(
                    sorted(u for u in prev_nodes if u not in target_set)
                )
                if rem_nodes:
                    updated_groups.append(
                        {
                            "id": gid,
                            "nodes": rem_nodes,
                            "color": grp.get("color"),
                        }
                    )

        if (
            norm_lbl is not None
            and not merged_into_existing
            and (len(target_set) >= 2 or norm_color is not None)
        ):
            updated_groups.append(
                {
                    "id": norm_lbl,
                    "nodes": tuple(sorted(target_set)),
                    "color": norm_color,
                }
            )

        self.graph.graph["decoration_groups"] = updated_groups
        return self

    def clear_decorations(self) -> Self:
        """Remove all node and subgraph decorations from this quiver.

        Returns:
            Self: `self` for fluent method chaining.
        """
        for _, data in self.graph.nodes(data=True):
            nd = data.get("data")
            if nd is not None:
                nd.decoration = None
        self.graph.graph["decoration_groups"] = []
        return self

    @classmethod
    def from_dict(cls, data: dict[str, Any], **kwargs: Any) -> CoreQuiver:
        """Construct a quiver instance from a serialized dictionary.

        Args:
            data (dict[str, Any]): Dictionary containing `"nodes"` and
                `"edges"` (or a top-level record containing `"quiver"`).
            **kwargs (Any): Additional keyword arguments forwarded to the class
                constructor.

        Returns:
            CoreQuiver: Reconstructed quiver instance.
        """
        return cls(data, **kwargs)

    @property
    def gauge_nodes(self) -> dict[int, QuiverNode]:
        """Return mapping of gauge node indices to QuiverNode instances.

        Returns:
            dict[int, QuiverNode]: Dictionary of gauge nodes keyed by index.
        """
        return {
            i: self.graph.nodes[i]["data"]
            for i in sorted(self.graph.nodes())
            if not self.graph.nodes[i]["data"].is_flavor
        }

    @property
    def flavor_nodes(self) -> dict[int, QuiverNode]:
        """Return mapping of flavor node indices to QuiverNode instances.

        Returns:
            dict[int, QuiverNode]: Dictionary of flavor nodes keyed by index.
        """
        return {
            i: self.graph.nodes[i]["data"]
            for i in sorted(self.graph.nodes())
            if self.graph.nodes[i]["data"].is_flavor
        }

    @property
    def ranks(self) -> dict[int, int]:
        """Return mapping of node indices to Cartan ranks `rank`.

        Returns:
            dict[int, int]: Node index to Cartan rank dictionary.
        """
        return {
            i: self.graph.nodes[i]["data"].rank
            for i in sorted(self.graph.nodes())
        }

    @property
    def N_dict(self) -> dict[int, int]:
        """Return mapping of node indices to defining dimensions `N`.

        Returns:
            dict[int, int]: Node index to fundamental dimension dictionary.
        """
        return {
            i: self.graph.nodes[i]["data"].N for i in sorted(self.graph.nodes())
        }

    def adjacency_matrix(self, absent_value: float = 0.0) -> np.ndarray:
        """Return the adjacency matrix of the quiver as a 2D NumPy array.

        Args:
            absent_value (float): Value placed at entries with no edge between
                distinct nodes. Defaults to `0.0`.

        Returns:
            np.ndarray: n x n adjacency matrix indexed in sorted node order
            (with directed hypermultiplet charge weights `mult * q_u` at
            `[u, v]` and `mult * q_v` at `[v, u]` for non-simply-laced bonds).
        """
        from .physics import _unpack_edge_channels, _unpack_self_loop_channels

        node_ids = sorted(self.graph.nodes())
        idx_map = {nid: pos for pos, nid in enumerate(node_ids)}
        n = len(node_ids)
        adj = np.full((n, n), absent_value, dtype=float)
        np.fill_diagonal(adj, 0.0)

        for u, v, data in self.graph.edges(data=True):
            w = data.get("weight", 1)
            nu = self.graph.nodes[u]["data"]
            nv = self.graph.nodes[v]["data"]
            iu, iv = idx_map[u], idx_map[v]
            if u == v:
                self_ch = _unpack_self_loop_channels(w, nu.algebra)
                adj[iu, iu] = float(
                    sum(m_c for m_c, _, _, _ in self_ch if m_c > 0)
                )
            else:
                channels = _unpack_edge_channels(
                    w, u, v, nu.is_flavor, nv.is_flavor
                )
                adj[iu, iv] = float(
                    sum(m * abs(q_u) for m, q_u, _ in channels if m > 0)
                )
                adj[iv, iu] = float(
                    sum(m * abs(q_v) for m, _, q_v in channels if m > 0)
                )
        return adj

    def get_adj_matrix(self) -> list[list[float]]:
        """Return the original adjacency matrix (`np.inf` for absent edges).

        Returns:
            list[list[float]]: 2D list representing the adjacency matrix.
        """
        from .physics import _unpack_edge_channels, _unpack_self_loop_channels

        node_ids = sorted(self.graph.nodes())
        idx_map = {nid: pos for pos, nid in enumerate(node_ids)}
        n = len(node_ids)
        adj = np.full((n, n), np.inf)
        np.fill_diagonal(adj, 0.0)

        for u, v, data in self.graph.edges(data=True):
            w = data.get("weight", 1)
            nu = self.graph.nodes[u]["data"]
            nv = self.graph.nodes[v]["data"]
            iu, iv = idx_map[u], idx_map[v]
            if u == v:
                self_ch = _unpack_self_loop_channels(w, nu.algebra)
                adj[iu][iu] = float(
                    sum(m_c for m_c, _, _, _ in self_ch if m_c > 0)
                )
            else:
                channels = _unpack_edge_channels(
                    w, u, v, nu.is_flavor, nv.is_flavor
                )
                adj[iu][iv] = float(
                    sum(m * abs(q_u) for m, q_u, _ in channels if m > 0)
                )
                adj[iv][iu] = float(
                    sum(m * abs(q_v) for m, _, q_v in channels if m > 0)
                )
        return adj.tolist()

    def add_node(
        self, node_spec: QuiverNode | int | str | dict[str, Any]
    ) -> int:
        """Append a single gauge or flavor node to the quiver graph.

        Inserts the new node at the next contiguous integer vertex index
        (`max(self.graph.nodes()) + 1` when non-empty, else `0`).

        Args:
            node_spec (QuiverNode | int | str | dict[str, Any]): `QuiverNode`
                instance (copied before insertion), non-negative integer Cartan
                rank `r` for a `U(r)` gauge node, concise node string parsed
                via `QuiverNode.from_str`, or `QuiverNode` keyword dictionary.

        Returns:
            int: Newly assigned integer vertex identifier.

        Raises:
            TypeError: If `node_spec` is a boolean or unsupported type.
        """
        if isinstance(node_spec, QuiverNode):
            qnode = copy.copy(node_spec)
        elif isinstance(node_spec, (int, np.integer)) and not isinstance(
            node_spec, bool
        ):
            qnode = QuiverNode(rank=int(node_spec))
        elif isinstance(node_spec, str):
            qnode = QuiverNode.from_str(node_spec)
        elif isinstance(node_spec, dict):
            qnode = QuiverNode(**node_spec)
        else:
            raise TypeError(f"Unsupported node specification: {node_spec!r}")
        new_id = max(self.graph.nodes()) + 1 if self.graph.nodes() else 0
        self.graph.add_node(int(new_id), data=qnode)
        self.__dict__.pop("_ncc", None)
        return int(new_id)

    def remove_node(
        self,
        node_id: int,
        *,
        reindex: bool = True,
        inplace: bool = True,
    ) -> Self:
        """Remove a vertex and prune incident edges, hyperedges, and options.

        Deletes `node_id` from `self.graph` (or a copy when `inplace=False`),
        pruning all incident 2-node edges, self-loops, and multi-node
        `hyperedges` referencing `node_id`. When `reindex=True`, compacts
        surviving vertex IDs to `0..n-1` in ascending order and remaps
        surviving `hyperedges` and `hs_kwargs`; when `reindex=False`, drops
        `node_id` from node-indexed `hs_kwargs` entries without shifting
        surviving vertex IDs.

        Args:
            node_id (int): Target integer vertex index to remove.
            reindex (bool, optional): If `True`, relabel surviving vertices to
                `0..n-1`. Defaults to `True`.
            inplace (bool, optional): If `True`, mutate `self` in place and
                return `self`; otherwise return a modified copy. Defaults to
                `True`.

        Returns:
            Self: Modified quiver instance.

        Raises:
            TypeError: If `node_id` is a boolean or non-integer.
            KeyError: If `node_id` is not present in `self.graph`.
        """
        nid = _require_int_not_bool(node_id, "node_id")
        target = self if inplace else self.copy()
        if nid not in target.graph:
            raise KeyError(f"Node index {nid} not found in quiver.")

        old_hyperedges = list(target.graph.graph.get("hyperedges", []))
        old_dec_groups = list(target.graph.graph.get("decoration_groups", []))
        old_hs_kw = target.graph.graph.get("hs_kwargs")
        old_comp_fh = target.graph.graph.get("_component_free_hypers")
        target.graph.remove_node(nid)

        surviving = sorted(target.graph.nodes())
        if reindex:
            mapping = {
                old_idx: new_idx for new_idx, old_idx in enumerate(surviving)
            }
            target.graph = nx.relabel_nodes(target.graph, mapping)
        else:
            mapping = {old_idx: old_idx for old_idx in surviving}

        if old_hs_kw:
            target.graph.graph["hs_kwargs"] = _remap_hs_kwargs(
                old_hs_kw, mapping
            )
        if isinstance(old_comp_fh, dict):
            rem_comp_fh = {
                mapping[k]: v for k, v in old_comp_fh.items() if k in mapping
            }
            if rem_comp_fh:
                target.graph.graph["_component_free_hypers"] = rem_comp_fh
            else:
                target.graph.graph.pop("_component_free_hypers", None)

        new_dec_groups: list[dict[str, Any]] = []
        for grp in old_dec_groups:
            mapped_g = tuple(
                sorted(mapping[u] for u in grp.get("nodes", ()) if u in mapping)
            )
            if mapped_g:
                new_dec_groups.append(
                    {
                        "id": str(grp["id"]),
                        "nodes": mapped_g,
                        "color": grp.get("color"),
                    }
                )
        target.graph.graph["decoration_groups"] = new_dec_groups

        new_hyperedges: list[dict[str, Any]] = []
        for he in old_hyperedges:
            if all(u in mapping for u in he.get("nodes", ())):
                relabeled = dict(he)
                relabeled["nodes"] = tuple(mapping[u] for u in he["nodes"])
                norm_he = _normalize_hyperedge_spec(relabeled)
                if norm_he is not None:
                    new_hyperedges.append(norm_he)
        target.graph.graph["hyperedges"] = new_hyperedges
        target.__dict__.pop("_ncc", None)
        return target

    def copy(self) -> Self:
        """Return a deep copy of the quiver.

        Returns:
            Self: Deep copy of this quiver instance.
        """
        return copy.deepcopy(self)

    def drop_zeros(self, inplace: bool = True) -> Self:
        """Remove nodes with defining dimension N == 0 and re-index the graph.

        Orthogonal `SO(1)` / `O+(1)` nodes carry Cartan `rank == 0` with
        defining dimension `N == 1` and are retained.

        Args:
            inplace (bool): If True, mutate this quiver in place and return
                `self`. If False, return a pruned copy without modifying
                `self`. Defaults to True.

        Returns:
            Self: The pruned quiver instance.
        """
        target = self if inplace else self.copy()
        nodes_to_remove = [
            n
            for n, data in target.graph.nodes(data=True)
            if data["data"].N == 0
        ]

        if not nodes_to_remove:
            return target

        target.graph.remove_nodes_from(nodes_to_remove)

        mapping = {
            old_idx: new_idx
            for new_idx, old_idx in enumerate(sorted(target.graph.nodes()))
        }
        old_hyperedges = list(target.graph.graph.get("hyperedges", []))
        old_dec_groups = list(target.graph.graph.get("decoration_groups", []))
        old_hs_kw = target.graph.graph.get("hs_kwargs")
        target.graph = nx.relabel_nodes(target.graph, mapping)
        if old_hs_kw:
            target.graph.graph["hs_kwargs"] = _remap_hs_kwargs(
                old_hs_kw, mapping
            )
        new_dec_groups_dz: list[dict[str, Any]] = []
        for grp in old_dec_groups:
            mapped_g = tuple(
                sorted(mapping[u] for u in grp.get("nodes", ()) if u in mapping)
            )
            if mapped_g:
                new_dec_groups_dz.append(
                    {
                        "id": str(grp["id"]),
                        "nodes": mapped_g,
                        "color": grp.get("color"),
                    }
                )
        target.graph.graph["decoration_groups"] = new_dec_groups_dz
        new_hyperedges: list[dict[str, Any]] = []
        for he in old_hyperedges:
            if all(u in mapping for u in he["nodes"]):
                relabeled = dict(he)
                relabeled["nodes"] = tuple(mapping[u] for u in he["nodes"])
                norm_he = _normalize_hyperedge_spec(relabeled)
                if norm_he is not None:
                    new_hyperedges.append(norm_he)
        target.graph.graph["hyperedges"] = new_hyperedges
        target.__dict__.pop("_ncc", None)
        return target

    def __repr__(self) -> str:
        """Return a developer representation of this CoreQuiver.

        Returns:
            str: Formatted `CoreQuiver(...)` summary string.
        """
        from .utils import _format_quiver_repr

        return _format_quiver_repr(self)

    def __str__(self) -> str:
        """Return a human-readable ASCII summary of this CoreQuiver.

        Returns:
            str: Concise quiver topology string.
        """
        from .utils import _format_quiver_str

        return _format_quiver_str(self)

    def _repr_html_(self) -> str:
        """Render an HTML summary table of this CoreQuiver for Jupyter.

        Returns:
            str: HTML table markup.
        """
        from .utils import _format_quiver_html

        return _format_quiver_html(self)

    def __len__(self) -> int:
        """Return the number of nodes in the quiver.

        Returns:
            int: Total node count.
        """
        return self.graph.number_of_nodes()

    def __iter__(self) -> Iterator[QuiverNode]:
        """Iterate over the QuiverNode instances in sorted node index order.

        Returns:
            Iterator[QuiverNode]: Iterator over `QuiverNode` instances.
        """
        return iter(self.nodes)

    def __contains__(self, item: int | QuiverNode) -> bool:
        """Check whether a node index or QuiverNode belongs to the quiver.

        Args:
            item (int | QuiverNode): Graph vertex index or `QuiverNode`
                instance.

        Returns:
            bool: True if `item` is present in the quiver, False otherwise.
        """
        if isinstance(item, QuiverNode):
            return any(
                data["data"] is item or data["data"] == item
                for _, data in self.graph.nodes(data=True)
            )
        return item in self.graph

    def __getitem__(self, node_id: int) -> QuiverNode:
        """Return the QuiverNode stored at graph vertex `node_id`.

        Args:
            node_id (int): Graph vertex identifier.

        Returns:
            QuiverNode: The node data stored at `node_id`.

        Raises:
            KeyError: If `node_id` is not a vertex in `self.graph`.
        """
        if node_id not in self.graph:
            raise KeyError(f"Node index {node_id} not found in quiver.")
        return self.graph.nodes[node_id]["data"]
