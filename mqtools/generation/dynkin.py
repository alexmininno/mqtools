"""Generation and database of affine Dynkin quivers.

Constructs simply laced, non-simply laced, and twisted affine Dynkin diagrams
across infinite families (A, B, C, D) and exceptional algebras (E6, E7, E8,
F4, G2).
"""

import copy
import html
import re
from collections.abc import Generator
from pathlib import Path
from typing import Any

import networkx as nx

from ..liealgebras.properties import (
    canonicalize_algebra,
    kac_marks,
    valid_affine_twists,
)
from ..liealgebras.root_space import RootSpace
from ..physics import dim_hb as _dim_hb
from ..quiver import Quiver, QuiverNode


def _extract_affine_twist_suffix(token: str) -> tuple[str, int | None]:
    """Split an optional trailing `^(twist)` superscript from an algebra token.

    Args:
        token (str): Raw algebra or template identifier string.

    Returns:
        tuple[str, int | None]: Base algebra token and integer twist order
            (`1`, `2`, or `3`), or `None` if no superscript was supplied.

    Raises:
        ValueError: If a trailing superscript specifies an invalid twist order
            or malformed `^(` syntax.
    """
    stripped = token.strip()
    match = re.match(r"^(.*?)\^\((\d+)\)\s*$", stripped)
    if match:
        base = match.group(1).strip()
        tw = int(match.group(2))
        if tw not in (1, 2, 3):
            raise ValueError(
                f"Unsupported affine twist {tw} in {token!r}; "
                "expected 1, 2, or 3."
            )
        if not base:
            raise ValueError(f"Empty algebra base in {token!r}.")
        return base, tw
    if "^(" in stripped:
        raise ValueError(
            f"Malformed affine twist superscript in {token!r}; "
            "expected '^(1)', '^(2)', or '^(3)'."
        )
    return stripped, None


def _normalize_algebra_filter_token(
    token: str, *, preserve_d3: bool = False
) -> str:
    """Normalize a family or specific algebra filter token to Cartan form.

    Args:
        token (str): Algebra family letter, physics group prefix, or Cartan
            string.
        preserve_d3 (bool, optional): If `True`, keep `"D3"` instead of
            collapsing to `"A3"` (used for twisted `D3^(2)` matching).
            Defaults to `False`.

    Returns:
        str: Normalized Cartan family letter or canonical simple algebra
            string.
    """
    clean, _ = _extract_affine_twist_suffix(token)
    upper = clean.upper()
    family_map = {
        "A": "A",
        "B": "B",
        "C": "C",
        "D": "D",
        "E": "E",
        "F": "F",
        "G": "G",
        "SU": "A",
        "SL": "A",
        "U": "A",
        "SO_ODD": "B",
        "USP": "C",
        "SP": "C",
        "SO_EVEN": "D",
    }
    if upper in family_map:
        return family_map[upper]
    if preserve_d3 and upper == "D3":
        return "D3"
    try:
        canon = canonicalize_algebra(clean)
    except ValueError:
        # Family or non-Cartan filter token is not a standalone simple algebra
        return upper
    if canon == "B2":
        return "C2"
    if canon == "D3" and not preserve_d3:
        return "A3"
    return canon


def _expand_algebra_filter_token(
    token: str, *, preserve_d3: bool = False
) -> list[str]:
    """Expand a filter token into one or more normalized Cartan tokens.

    Maps orthogonal group prefixes `"SO"` and `"O"` to both odd and even
    orthogonal Cartan families `["B", "D"]`.

    Args:
        token (str): Algebra family letter, physics group prefix, or Cartan
            string.
        preserve_d3 (bool, optional): If `True`, keep `"D3"` distinct from
            `"A3"`. Defaults to `False`.

    Returns:
        list[str]: Normalized Cartan family letters or canonical algebra
            strings.
    """
    clean, _ = _extract_affine_twist_suffix(token)
    if clean.upper() in ("SO", "O", "SPIN"):
        return ["B", "D"]
    return [_normalize_algebra_filter_token(clean, preserve_d3=preserve_d3)]


def _scale_quiver_ranks(quiver: Quiver, k: int) -> Quiver:
    """Multiply all node ranks of `quiver` by `k` and recompute excess.

    Args:
        quiver (Quiver): Template quiver to scale in place.
        k (int): Positive integer scaling factor (`k >= 1`).

    Returns:
        Quiver: The scaled `Quiver` instance.
    """
    if k > 1:
        for node in quiver.nodes:
            node.rank *= k
        quiver.compute_excess()
    return quiver


def _validate_positive_k(k: object) -> int:
    """Validate non-boolean positive integer scaling factor `k >= 1`.

    Args:
        k (object): Candidate scaling multiplier.

    Returns:
        int: Validated integer `k >= 1`.

    Raises:
        TypeError: If `k` is a boolean or non-integer.
        ValueError: If `k < 1`.
    """
    if isinstance(k, bool) or not isinstance(k, int):
        raise TypeError(
            f"k must be an integer >= 1, got {type(k).__name__}: {k!r}."
        )
    if k < 1:
        raise ValueError(f"k must be >= 1, got {k}.")
    return k


def _format_catalog_summary(
    title: str,
    items: list[tuple[str, Quiver]],
    max_rows: int | None = None,
) -> str:
    """Format a plain-text tabular summary of `(name, quiver)` catalog pairs.

    Args:
        title (str): Header line identifying the catalog configuration.
        items (list[tuple[str, Quiver]]): Materialized `(name, quiver)` pairs.
        max_rows (int | None, optional): Maximum rows displayed before
            truncation (`None` displays all rows). Defaults to `None`.

    Returns:
        str: Multi-line ASCII summary table.

    Raises:
        TypeError: If `max_rows` is not an integer or `None`.
        ValueError: If `max_rows < 0`.
    """
    if max_rows is not None:
        if isinstance(max_rows, bool) or not isinstance(max_rows, int):
            raise TypeError(
                "max_rows must be an integer >= 0 or None, "
                f"got {type(max_rows).__name__}: {max_rows!r}."
            )
        if max_rows < 0:
            raise ValueError(f"max_rows must be >= 0, got {max_rows}.")
    shown = items if max_rows is None else items[:max_rows]
    lines = [
        f"{title} ({len(items)} quivers)",
        f"{'#':>3}  {'Template':<16} {'Nodes':>5} "
        f"{'dim_CB':>6} {'dim_HB':>6}  {'Status':<6}",
        "-" * 50,
    ]
    for idx, (name, q) in enumerate(shown):
        hb_val = _dim_hb(q, warn=False)
        hb_str = "N/A" if hb_val is None else str(hb_val)
        lines.append(
            f"{idx:>3}  {name:<16} {q.n:>5} "
            f"{q.dim_cb:>6} {hb_str:>6}  {q.classify_quiver():<6}"
        )
    if max_rows is not None and len(items) > max_rows:
        lines.append(f"... ({len(items) - max_rows} more quivers omitted)")
    return "\n".join(lines)


def _format_catalog_html(
    title: str, items: list[tuple[str, Quiver]], max_rows: int = 30
) -> str:
    """Render an HTML diagnostic table of `(name, quiver)` catalog entries.

    Args:
        title (str): Header label identifying the catalog configuration.
        items (list[tuple[str, Quiver]]): Materialized `(name, quiver)` pairs.
        max_rows (int, optional): Maximum rows displayed before truncation.
            Defaults to 30.

    Returns:
        str: HTML table string for Jupyter display.
    """
    esc_title = html.escape(title)
    rows = [
        "<div style='margin:4px 0'>",
        f"<strong>{esc_title}</strong> ({len(items)} quivers)",
        "<table style='border-collapse:collapse;margin-top:4px'>",
        "<thead><tr>"
        "<th style='padding:3px 8px;text-align:right'>#</th>"
        "<th style='padding:3px 8px;text-align:left'>Template</th>"
        "<th style='padding:3px 8px;text-align:right'>Nodes</th>"
        "<th style='padding:3px 8px;text-align:right'>dim_H(C)</th>"
        "<th style='padding:3px 8px;text-align:right'>dim_H(H)</th>"
        "<th style='padding:3px 8px;text-align:left'>Status</th>"
        "</tr></thead><tbody>",
    ]
    for idx, (name, q) in enumerate(items[:max_rows]):
        esc_name = html.escape(name)
        status = html.escape(q.classify_quiver())
        hb_val = _dim_hb(q, warn=False)
        hb_str = "N/A" if hb_val is None else str(hb_val)
        rows.append(
            "<tr>"
            f"<td style='padding:2px 8px;text-align:right'>{idx}</td>"
            f"<td style='padding:2px 8px'><code>{esc_name}</code></td>"
            f"<td style='padding:2px 8px;text-align:right'>{q.n}</td>"
            f"<td style='padding:2px 8px;text-align:right'>{q.dim_cb}</td>"
            f"<td style='padding:2px 8px;text-align:right'>{hb_str}</td>"
            f"<td style='padding:2px 8px'>{status}</td>"
            "</tr>"
        )
    if len(items) > max_rows:
        rem = len(items) - max_rows
        rows.append(
            "<tr><td colspan='6' style='padding:3px 8px;font-style:italic'>"
            f"... {rem} more entries omitted ...</td></tr>"
        )
    rows.append("</tbody></table></div>")
    return "".join(rows)


def _resolve_affine_dynkin_spec(
    algebra: str | tuple[str, int],
    n: int | None = None,
    k: int = 1,
    *,
    twist: int = 1,
) -> tuple[str, int, int, int]:
    """Resolve `(algebra, n, k, twist)` for untwisted or twisted affine quivers.

    Args:
        algebra (str | tuple[str, int]): Lie algebra or group name (optionally
            carrying `"^(1)"`, `"^(2)"`, or `"^(3)"`), Cartan series letter
            when `n` is supplied, or `(series, rank)` tuple.
        n (int | None, optional): Cartan rank or group parameter. Defaults to
            `None`.
        k (int, optional): Multiplicative rank scaling factor. Defaults to `1`.
        twist (int, optional): Kac outer-automorphism twist order (`1`, `2`,
            or `3`). Defaults to `1`.

    Returns:
        tuple[str, int, int, int]: Resolved `(cartan_series, cartan_rank,
        scale, eff_twist)` tuple.

    Raises:
        TypeError: If `twist` is a boolean or non-integer.
        ValueError: If `algebra`, `n`, `k`, or `twist` is invalid or if an
            explicit `twist != 1` conflicts with a superscript on `algebra`.
    """
    if not isinstance(k, int) or isinstance(k, bool) or k < 1:
        raise ValueError(f"Rank scaling factor k must be >= 1, got {k!r}.")
    if isinstance(twist, bool) or not isinstance(twist, int):
        raise TypeError(
            f"twist must be an integer in (1, 2, 3), "
            f"got {type(twist).__name__}: {twist!r}."
        )
    if twist not in (1, 2, 3):
        raise ValueError(f"twist must be 1, 2, or 3, got {twist}.")

    if isinstance(algebra, tuple):
        if n is not None or len(algebra) != 2:
            raise ValueError(
                f"Invalid Dynkin tuple specification: {algebra!r} (n={n!r})."
            )
        algebra, n = algebra[0], algebra[1]
    if not isinstance(algebra, str) or not algebra.strip():
        raise ValueError(f"Invalid Dynkin algebra specification: {algebra!r}.")

    clean, suffix_tw = _extract_affine_twist_suffix(algebra)
    if suffix_tw is not None:
        if twist != 1 and twist != suffix_tw:
            raise ValueError(
                f"Conflicting affine twist={twist} for algebra={algebra!r} "
                f"(superscript specifies twist={suffix_tw})."
            )
        eff_twist = suffix_tw
    else:
        eff_twist = twist

    upper = clean.upper()
    if n is not None:
        if not isinstance(n, int) or isinstance(n, bool) or n < 1:
            raise ValueError(f"Rank parameter n must be >= 1, got {n!r}.")
        if upper in ("A", "B", "C", "D", "E", "F", "G"):
            spec = f"{upper}{n}"
        elif upper in ("SU", "SL"):
            spec = f"SU({n})"
        elif upper == "SO":
            spec = f"SO({n})"
        elif upper == "SO_EVEN":
            spec = f"D{n}"
        elif upper == "SO_ODD":
            spec = f"B{n}"
        elif upper in ("USP", "SP"):
            spec = f"USp({n})"
        else:
            raise ValueError(
                f"Cannot combine algebra={algebra!r} with explicit rank n={n}."
            )
    else:
        spec = clean

    canon = canonicalize_algebra(spec)
    if canon == "D2":
        raise ValueError(
            f"Algebra {algebra!r} (canonicalized to 'D2' ~ 'A1 + A1') is "
            "semisimple and does not define a connected Dynkin quiver."
        )
    if canon == "U1" or "+" in canon:
        raise ValueError(
            f"Algebra {algebra!r} (canonicalized to {canon!r}) does not "
            "define a simple connected Dynkin quiver."
        )
    if eff_twist == 1:
        if canon == "B2":
            canon = "C2"
        elif canon == "D3":
            canon = "A3"
    else:
        allowed_twists = valid_affine_twists(canon)
        if eff_twist not in allowed_twists:
            raise ValueError(
                f"Twist {eff_twist} is not valid for algebra {canon!r}; "
                f"valid affine twists are {allowed_twists}."
            )

    m = re.match(r"^([A-G])(\d+)$", canon)
    if not m:
        raise ValueError(
            f"Unsupported Dynkin algebra {algebra!r} (parsed as {canon!r})."
        )
    series = m.group(1)
    rk = int(m.group(2))
    if series in ("E", "F", "G") and f"{series}{rk}" not in (
        "E6",
        "E7",
        "E8",
        "F4",
        "G2",
    ):
        raise ValueError(
            f"Unsupported exceptional Dynkin algebra {f'{series}{rk}'!r}."
        )
    return series, rk, k, eff_twist


def _resolve_dynkin_spec(
    algebra: str | tuple[str, int], n: int | None = None, k: int = 1
) -> tuple[str, int, int]:
    """Resolve `(algebra, n, k)` into `(cartan_series, cartan_rank, scale)`.

    Args:
        algebra (str | tuple[str, int]): Lie algebra or group name, Cartan
            series letter when `n` is supplied, or `(series, rank)` tuple.
        n (int | None, optional): Cartan rank or group parameter. Defaults to
            `None`.
        k (int, optional): Multiplicative rank scaling factor. Defaults to `1`.

    Returns:
        tuple[str, int, int]: Resolved `(cartan_series, cartan_rank, scale)`
            tuple.

    Raises:
        ValueError: If `algebra`, `n`, or `k` does not specify a connected
            untwisted simple Dynkin quiver.
    """
    series, rk, scale, eff_twist = _resolve_affine_dynkin_spec(
        algebra, n=n, k=k, twist=1
    )
    if eff_twist != 1:
        raise ValueError(
            f"Twisted affine algebra {algebra!r} is not valid for finite "
            "Dynkin diagrams."
        )
    return series, rk, scale


def _validate_catalog_init_args(
    rank_limit: int | None,
    rank_algebra: int | None,
    min_hb: object,
    max_hb: int | None,
    min_cb: int | None,
    max_cb: int | None,
    algebra: object,
    *,
    default_rank: int,
    k: int = 1,
) -> tuple[
    int,
    int | None,
    int | None,
    int | None,
    int | None,
    str | list[str] | None,
    int,
]:
    """Validate and normalize catalog constructor arguments eagerly.

    Args:
        rank_limit (int | None): Optional maximum Cartan rank.
        rank_algebra (int | None): Legacy alias for `rank_limit`.
        min_hb (object): Optional minimum Higgs branch dimension (or positional
            shorthand for `algebra`).
        max_hb (int | None): Optional maximum Higgs branch dimension.
        min_cb (int | None): Optional minimum Coulomb branch dimension.
        max_cb (int | None): Optional maximum Coulomb branch dimension.
        algebra (object): Optional algebra family or label filter.
        default_rank (int): Default `rank_limit` when omitted.
        k (int, optional): Uniform node-rank scaling multiplier (`k >= 1`).
            Defaults to `1`.

    Returns:
        tuple: Validated `(rank_limit, min_hb, max_hb, min_cb, max_cb,
        algebra, k)`.

    Raises:
        TypeError: If any argument has an unsupported type.
        ValueError: If `rank_limit < 1`, `k < 1`, bounds are inverted
            (`min > max`), or `algebra` contains empty strings.
    """
    eff_k = _validate_positive_k(k)
    if isinstance(min_hb, (str, list, tuple)) and algebra is None:
        if isinstance(min_hb, str):
            algebra = min_hb
        else:
            if not all(isinstance(s, str) for s in min_hb):
                raise TypeError(
                    "Positional algebra sequence must contain only str "
                    f"elements, got {min_hb!r}."
                )
            algebra = list(min_hb)
        min_hb = None

    if rank_algebra is not None:
        if isinstance(rank_algebra, bool) or not isinstance(rank_algebra, int):
            raise TypeError(
                "rank_algebra must be an integer >= 1, "
                f"got {type(rank_algebra).__name__}: {rank_algebra!r}."
            )
        if rank_algebra < 1:
            raise ValueError(
                f"rank_algebra must be >= 1, got {rank_algebra}."
            )

    if rank_limit is not None:
        if isinstance(rank_limit, bool) or not isinstance(rank_limit, int):
            raise TypeError(
                "rank_limit must be an integer >= 1, "
                f"got {type(rank_limit).__name__}: {rank_limit!r}."
            )
        if rank_limit < 1:
            raise ValueError(f"rank_limit must be >= 1, got {rank_limit}.")
        eff_rank = rank_limit
    else:
        eff_rank = default_rank if rank_algebra is None else rank_algebra

    def _chk_opt_int(val: object, nm: str) -> int | None:
        """Validate an optional non-boolean integer bound.

        Args:
            val (object): Candidate integer bound or `None`.
            nm (str): Parameter name for error diagnostics.

        Returns:
            int | None: Validated integer bound or `None`.

        Raises:
            TypeError: If `val` is a `bool` or non-integer object.
        """
        if val is None:
            return None
        if isinstance(val, bool) or not isinstance(val, int):
            raise TypeError(
                f"{nm} must be an integer or None, "
                f"got {type(val).__name__}: {val!r}."
            )
        return val

    eff_min_hb = _chk_opt_int(min_hb, "min_hb")
    eff_max_hb = _chk_opt_int(max_hb, "max_hb")
    eff_min_cb = _chk_opt_int(min_cb, "min_cb")
    eff_max_cb = _chk_opt_int(max_cb, "max_cb")

    if (
        eff_min_hb is not None
        and eff_max_hb is not None
        and eff_min_hb > eff_max_hb
    ):
        raise ValueError(
            f"min_hb ({eff_min_hb}) must be <= max_hb ({eff_max_hb})."
        )
    if (
        eff_min_cb is not None
        and eff_max_cb is not None
        and eff_min_cb > eff_max_cb
    ):
        raise ValueError(
            f"min_cb ({eff_min_cb}) must be <= max_cb ({eff_max_cb})."
        )

    eff_alg: str | list[str] | None
    if algebra is None:
        eff_alg = None
    elif isinstance(algebra, str):
        if not algebra.strip():
            raise ValueError("algebra string cannot be empty.")
        eff_alg = algebra
    elif isinstance(algebra, (list, tuple, set, frozenset)):
        alg_list: list[str] = []
        for item in algebra:
            if not isinstance(item, str):
                raise TypeError(
                    "algebra sequence elements must be strings, "
                    f"got {type(item).__name__}: {item!r}."
                )
            if not item.strip():
                raise ValueError(
                    "algebra sequence cannot contain empty strings."
                )
            alg_list.append(item)
        eff_alg = alg_list
    else:
        raise TypeError(
            "algebra must be a str, sequence of str, or None, "
            f"got {type(algebra).__name__}: {algebra!r}."
        )

    return (
        eff_rank,
        eff_min_hb,
        eff_max_hb,
        eff_min_cb,
        eff_max_cb,
        eff_alg,
        eff_k,
    )


class AffineDynkinQuivers:
    """Database of untwisted and twisted Affine Dynkin Quivers.

    Generates `Quiver` objects representing untwisted (`g^(1)`) and twisted
    (`g^(2)`, `g^(3)`) affine Dynkin diagrams across families A, B, C, D, E,
    F, and G with dual Kac comarks as balanced `U(N)` node ranks.
    """

    def __init__(
        self,
        rank_limit: int | None = None,
        min_hb: int | str | list[str] | None = None,
        max_hb: int | None = None,
        min_cb: int | None = None,
        max_cb: int | None = None,
        algebra: str | list[str] | None = None,
        unique: bool = True,
        *,
        rank_algebra: int | None = None,
        k: int = 1,
        include_twisted: bool = False,
    ) -> None:
        """Initialize the affine Dynkin quiver generator.

        Args:
            rank_limit (int | None, optional): Maximum rank of the algebras to
                generate. Defaults to 8 if neither `rank_limit` nor
                `rank_algebra` is provided.
            min_hb (int | str | list[str] | None, optional): Minimum Higgs
                branch dimension (or positional shorthand for `algebra`).
                Defaults to `None`.
            max_hb (int | None, optional): Maximum Higgs branch dimension.
                Defaults to `None`.
            min_cb (int | None, optional): Minimum Coulomb branch dimension.
                Defaults to `None`.
            max_cb (int | None, optional): Maximum Coulomb branch dimension.
                Defaults to `None`.
            algebra (str | list[str] | None, optional): Specific algebra
                families or Cartan labels to include. Defaults to `None`.
            unique (bool, optional): If `True`, filters out isomorphic quivers
                using Weisfeiler--Lehman hashes. Defaults to `True`.
            rank_algebra (int | None, optional): Alias for `rank_limit`.
            k (int, optional): Positive integer rank scaling multiplier applied
                to all dual Kac comarks. Defaults to `1`.
            include_twisted (bool, optional): If `True`, includes twisted
                affine Dynkin quivers (`A_{2n}^(2)`, `A_{2n-1}^(2)`,
                `D_{n+1}^(2)`, `E_6^(2)`, `D_4^(3)`). Defaults to `False`.
        """
        (
            self.rank_limit,
            self.min_hb,
            self.max_hb,
            self.min_cb,
            self.max_cb,
            self.algebra,
            self.k,
        ) = _validate_catalog_init_args(
            rank_limit,
            rank_algebra,
            min_hb,
            max_hb,
            min_cb,
            max_cb,
            algebra,
            default_rank=8,
            k=k,
        )
        self.unique = bool(unique)
        self.include_twisted = bool(include_twisted)

    @property
    def rank_algebra(self) -> int:
        """Compatibility property for original `rank_algebra` attribute.

        Returns:
            int: Configured maximum Cartan rank (`rank_limit`).
        """
        return self.rank_limit

    @staticmethod
    def get_an(n: int) -> Quiver:
        """Generate the affine Dynkin quiver of type A.

        Args:
            n (int): The rank of the algebra (`n >= 1`).

        Returns:
            Quiver: The quiver object corresponding to A_n^(1).

        Raises:
            TypeError: If `n` is not an integer.
            ValueError: If `n < 1`.
        """
        if isinstance(n, bool) or not isinstance(n, int):
            raise TypeError(
                f"n must be an integer >= 1, got {type(n).__name__}: {n!r}."
            )
        if n < 1:
            raise ValueError(
                f"n must be >= 1 for affine A_n^(1) quiver, got {n}."
            )
        if n == 1:
            nodes = [QuiverNode(rank=1), QuiverNode(rank=1)]
            edges = [(0, 1, 2)]
            return Quiver(nodes, edges)
        # A_n^(1) has n+1 nodes, all marks 1, cycle structure
        nodes = [QuiverNode(rank=1) for _ in range(n + 1)]
        edges = [(i, (i + 1) % (n + 1), 1) for i in range(n + 1)]
        return Quiver(nodes, edges)

    @staticmethod
    def get_bn(n: int) -> Quiver | None:
        """Generate the affine Dynkin quiver of type `B_n^(1)`.

        Uses dual Kac comarks `[1, 1, 2, ..., 2, 1]` as `U(N)` node ranks and
        encodes the non-simply-laced bond from long node `n - 1` to short node
        `n` via the directed charge tuple `(1, 2, 1)`.

        Args:
            n (int): Cartan rank of `B_n` (`n >= 3`).

        Returns:
            Quiver | None: Affine Dynkin quiver corresponding to `B_n^(1)`, or
            `None` when `n < 3`.
        """
        if n < 3:
            return None
        ranks = [1, 1] + [2] * (n - 2) + [1]
        nodes = [QuiverNode(rank=r) for r in ranks]
        edges: list[tuple[int, int, int | tuple[int, int, int]]] = [
            (0, 2, 1),
            (1, 2, 1),
        ]
        for i in range(2, n - 1):
            edges.append((i, i + 1, 1))
        edges.append((n - 1, n, (1, 2, 1)))
        return Quiver(nodes, edges)

    @staticmethod
    def get_cn(n: int) -> Quiver | None:
        """Generate the affine Dynkin quiver of type `C_n^(1)`.

        Uses dual Kac comarks `[1, 1, ..., 1]` (`n + 1` nodes of `U(1)`) and
        encodes the two inward-pointing double bonds at the affine and right
        endpoints via `(0, 1, (1, 2, 1))` and `(n - 1, n, (1, 1, 2))`.

        Args:
            n (int): Cartan rank of `C_n` (`n >= 2`).

        Returns:
            Quiver | None: Affine Dynkin quiver corresponding to `C_n^(1)`, or
            `None` when `n < 2`.
        """
        if n < 2:
            return None
        ranks = [1] * (n + 1)
        nodes = [QuiverNode(rank=r) for r in ranks]
        edges: list[tuple[int, int, int | tuple[int, int, int]]] = [
            (0, 1, (1, 2, 1))
        ]
        for i in range(1, n - 1):
            edges.append((i, i + 1, 1))
        edges.append((n - 1, n, (1, 1, 2)))
        return Quiver(nodes, edges)

    @staticmethod
    def get_dn(n: int) -> Quiver | None:
        """Generate the affine Dynkin quiver of type D.

        Args:
            n (int): The rank of the algebra (`n >= 4`).

        Returns:
            Quiver | None: The quiver object corresponding to `D_n^(1)`, or
            `None` when `n < 4`.
        """
        if n < 4:
            return None
        # D_n^(1) marks: 1, 1 at ends, 2 in middle.
        ranks = [1, 1] + [2] * (n - 3) + [1, 1]
        nodes = [QuiverNode(rank=r) for r in ranks]
        edges = [(0, 2, 1), (1, 2, 1)]
        for i in range(2, n - 2):
            edges.append((i, i + 1, 1))
        edges.append((n - 2, n - 1, 1))
        edges.append((n - 2, n, 1))
        return Quiver(nodes, edges)

    @staticmethod
    def get_e6() -> Quiver:
        """Generate the affine Dynkin quiver of type E6.

        Returns:
            Quiver: The quiver object corresponding to E_6^(1).
        """
        ranks = [1, 2, 3, 2, 1, 2, 1]
        nodes = [QuiverNode(rank=r) for r in ranks]
        edges = [
            (0, 1, 1),
            (1, 2, 1),
            (2, 3, 1),
            (3, 4, 1),
            (2, 5, 1),
            (5, 6, 1),
        ]
        return Quiver(nodes, edges)

    @staticmethod
    def get_e7() -> Quiver:
        """Generate the affine Dynkin quiver of type E7.

        Returns:
            Quiver: The quiver object corresponding to E_7^(1).
        """
        ranks = [1, 2, 3, 4, 3, 2, 1, 2]
        nodes = [QuiverNode(rank=r) for r in ranks]
        edges = [
            (0, 1, 1),
            (1, 2, 1),
            (2, 3, 1),
            (3, 4, 1),
            (4, 5, 1),
            (5, 6, 1),
            (3, 7, 1),
        ]
        return Quiver(nodes, edges)

    @staticmethod
    def get_e8() -> Quiver:
        """Generate the affine Dynkin quiver of type E8.

        Returns:
            Quiver: The quiver object corresponding to E_8^(1).
        """
        # Main chain 0..7 with dual Kac comarks [1, 2, 3, 4, 5, 6, 4, 2] and
        # branch node 8 (comark 3) attached to hub node 5 (comark 6).
        ranks = [1, 2, 3, 4, 5, 6, 4, 2, 3]
        nodes = [QuiverNode(rank=r) for r in ranks]
        edges = [
            (0, 1, 1),
            (1, 2, 1),
            (2, 3, 1),
            (3, 4, 1),
            (4, 5, 1),
            (5, 6, 1),
            (6, 7, 1),
            (5, 8, 1),
        ]
        return Quiver(nodes, edges)

    @staticmethod
    def get_f4() -> Quiver:
        """Generate the affine Dynkin quiver of type `F_4^(1)`.

        Uses dual Kac comarks `[1, 2, 3, 2, 1]` and encodes the central double
        bond from long node 2 (`U(3)`) to short node 3 (`U(2)`) as
        `(2, 3, (1, 2, 1))`.

        Returns:
            Quiver: Affine Dynkin quiver corresponding to `F_4^(1)`.
        """
        ranks = [1, 2, 3, 2, 1]
        nodes = [QuiverNode(rank=r) for r in ranks]
        edges = [(0, 1, 1), (1, 2, 1), (2, 3, (1, 2, 1)), (3, 4, 1)]
        return Quiver(nodes, edges)

    @staticmethod
    def get_g2() -> Quiver:
        """Generate the affine Dynkin quiver of type `G_2^(1)`.

        Uses dual Kac comarks `[1, 2, 1]` and encodes the triple bond from
        long node 1 (`U(2)`) to short node 2 (`U(1)`) as `(1, 2, (1, 3, 1))`.

        Returns:
            Quiver: Affine Dynkin quiver corresponding to `G_2^(1)`.
        """
        ranks = [1, 2, 1]
        nodes = [QuiverNode(rank=r) for r in ranks]
        edges = [(0, 1, 1), (1, 2, (1, 3, 1))]
        return Quiver(nodes, edges)

    @staticmethod
    def _build_twisted(canon: str, twist: int) -> Quiver:
        """Build a balanced twisted affine Dynkin quiver `g^(twist)`.

        Assigns dual Kac comarks `a_i^v = kac_marks(canon, twist=twist,
        dual=True)` as `U(N)` node ranks and reads directed non-simply-laced
        charges `(1, -C_{ij}, -C_{ji})` from `RootSpace(canon)
        .affine_cartan_matrix(twist=twist)` so `C @ a^v == 0` enforces exact
        zero excess (`e_i == 0`) on every gauge node.

        Args:
            canon (str): Canonical simple Lie algebra label (`"A2"`, `"A3"`,
                `"A4"`, `"D3"`, `"D4"`, `"E6"`, etc.).
            twist (int): Kac outer-automorphism twist order (`2` or `3`).

        Returns:
            Quiver: Balanced twisted affine Dynkin quiver.
        """
        cartan = RootSpace(canon).affine_cartan_matrix(twist=twist)
        comarks = kac_marks(canon, twist=twist, dual=True)
        nodes = [QuiverNode(rank=int(r)) for r in comarks]
        n_nodes = len(nodes)
        edges: list[tuple[int, int, int | tuple[int, int, int]]] = []
        for i in range(n_nodes):
            for j in range(i + 1, n_nodes):
                cij = int(cartan[i, j])
                cji = int(cartan[j, i])
                if cij == 0 and cji == 0:
                    continue
                p = -cij
                q = -cji
                w: int | tuple[int, int, int] = (
                    1 if (p == 1 and q == 1) else (1, p, q)
                )
                edges.append((i, j, w))
        return Quiver(nodes, edges)

    @classmethod
    def get(
        cls,
        algebra: str | tuple[str, int],
        n: int | None = None,
        k: int = 1,
        *,
        twist: int = 1,
    ) -> Quiver:
        """Construct an untwisted or twisted affine Dynkin quiver `g^(twist)`.

        Supports Cartan identifiers (`"A3"`, `"D4"`, `"E6"`, `"E6^(1)"`,
        `"A4^(2)"`, `"D4^(2)"`, `"E6^(2)"`, `"D4^(3)"`, or `("A", 3)`) and
        physics group names (`"SU(4)"`, `"SO(8)"`, `"USp(4)"`, `"SO(7)"`).
        Explicit twisted superscripts (`"^(2)"`, `"^(3)"`) are parsed
        automatically even when `twist=1`.

        Args:
            algebra (str | tuple[str, int]): Lie algebra or group name,
                Cartan series letter when `n` is supplied, or `(series, rank)`
                tuple.
            n (int | None, optional): Cartan rank (or group parameter when
                `algebra` is a group prefix). Defaults to `None`.
            k (int, optional): Multiplicative rank scaling factor applied to
                all dual Kac comarks. Defaults to `1`.
            twist (int, optional): Kac outer-automorphism twist order (`1`,
                `2`, or `3`). Defaults to `1`.

        Returns:
            Quiver: The corresponding affine Dynkin quiver.

        Raises:
            TypeError: If `twist` is not an integer.
            ValueError: If the algebra specification, rank scaling factor `k`,
                or twist order is invalid.
        """
        series, rk, scale, eff_twist = _resolve_affine_dynkin_spec(
            algebra, n=n, k=k, twist=twist
        )
        if eff_twist == 1:
            if series in ("A", "B", "C", "D"):
                q = getattr(cls, f"get_{series.lower()}n")(rk)
            else:
                q = getattr(cls, f"get_{series.lower()}{rk}")()
            if q is None:
                raise ValueError(
                    "Invalid affine Dynkin rank for "
                    f"algebra={algebra!r} (n={n})."
                )
        else:
            q = cls._build_twisted(f"{series}{rk}", eff_twist)
        return _scale_quiver_ranks(q, scale)

    def _get_quiver_hash(self, quiver: Quiver) -> str:
        """Computes the Weisfeiler--Lehman graph hash for a quiver.

        Args:
            quiver (Quiver): Quiver theory to hash.

        Returns:
            str: Hexadecimal Weisfeiler--Lehman graph hash.
        """
        return quiver.get_wl_hash(include_rebalancing=True)

    def _filter(
        self, quiver: Quiver, seen_hashes: set | None = None
    ) -> Generator[Quiver]:
        """Filters a quiver by moduli-space dimensions and uniqueness.

        Args:
            quiver (Quiver): Candidate quiver to filter.
            seen_hashes (set | None, optional): Set of previously emitted WL
                hashes. Defaults to None.

        Yields:
            Quiver: The input quiver if it satisfies all dimension and
                uniqueness filters.
        """
        if quiver is None:
            return
        if self.min_hb is not None or self.max_hb is not None:
            hb = _dim_hb(quiver, warn=False)
            if hb is None:
                return
            if self.min_hb is not None and hb < self.min_hb:
                return
            if self.max_hb is not None and hb > self.max_hb:
                return
        if self.min_cb is not None or self.max_cb is not None:
            cb = int(quiver.dim_cb)
            if self.min_cb is not None and cb < self.min_cb:
                return
            if self.max_cb is not None and cb > self.max_cb:
                return

        if self.unique and seen_hashes is not None:
            h = self._get_quiver_hash(quiver)
            if h in seen_hashes:
                return
            seen_hashes.add(h)

        yield quiver

    def _matches_algebra(self, algebra: str) -> bool:
        """Checks whether an affine template label matches `self.algebra`.

        Args:
            algebra (str): Candidate Cartan or affine template label (e.g.,
                `"A3"`, `"A3^(1)"`, `"A4^(2)"`, `"D4^(3)"`).

        Returns:
            bool: True if the candidate matches `self.algebra` (or if no
                filter is set).
        """
        if self.algebra is None:
            return True
        raw_algs = (
            [self.algebra] if isinstance(self.algebra, str) else self.algebra
        )
        cand_base, cand_tw = _extract_affine_twist_suffix(algebra)
        cand = cand_base.upper()
        keep_d3 = cand_tw == 2 and cand == "D3"
        for a in raw_algs:
            tok_base, tok_tw = _extract_affine_twist_suffix(a)
            if (
                tok_tw is not None
                and cand_tw is not None
                and tok_tw != cand_tw
            ):
                continue
            for norm in _expand_algebra_filter_token(
                tok_base, preserve_d3=keep_d3
            ):
                if len(norm) == 1:
                    if cand.startswith(norm):
                        return True
                elif cand == norm:
                    return True
        return False

    def _iter_named(self) -> Generator[tuple[str, Quiver]]:
        """Yield `(name, quiver)` pairs matching all configured filters.

        Yields:
            tuple[str, Quiver]: Canonical affine template name and `Quiver`.
        """
        seen_hashes: set[str] | None = set() if self.unique else None
        for name, q in self.get_templates(
            rank_limit=self.rank_limit,
            algebra=self.algebra,
            k=self.k,
            include_twisted=self.include_twisted,
        ):
            for filtered_q in self._filter(q, seen_hashes):
                yield name, filtered_q

    def __iter__(self) -> Generator[Quiver]:
        """Yield generated Dynkin quivers matching the specified filters.

        Yields:
            Quiver: Generated affine Dynkin quiver matching the configured
                filters.
        """
        for _, q in self._iter_named():
            yield q

    def items(self) -> list[tuple[str, Quiver]]:
        """Materialize `(name, quiver)` pairs matching all configured filters.

        Returns:
            list[tuple[str, Quiver]]: List of `(template_name, quiver)` pairs.
        """
        return list(self._iter_named())

    @property
    def names(self) -> list[str]:
        """Return template names of all matching affine Dynkin quivers.

        Returns:
            list[str]: Ordered list of template names (e.g. `"E6^(1)"`).
        """
        return [name for name, _ in self._iter_named()]

    @classmethod
    def get_templates(
        cls,
        rank_limit: int = 8,
        algebra: str | list[str] | None = None,
        *,
        k: int = 1,
        include_twisted: bool = False,
    ) -> Generator[tuple[str, Quiver]]:
        """Generate `(name, quiver)` pairs for affine Dynkin templates.

        Args:
            rank_limit (int, optional): Maximum Cartan rank to generate.
                Defaults to 8.
            algebra (str | list[str] | None, optional): Optional algebra family
                or Cartan label filter. Defaults to None.
            k (int, optional): Positive integer rank scaling multiplier applied
                to all dual Kac comarks. Defaults to `1`.
            include_twisted (bool, optional): If `True`, appends twisted
                affine Dynkin quivers (`A_r^(2)` for `r >= 2`, `D_r^(2)` for
                `r >= 3`, `E_6^(2)`, and `D_4^(3)`). Defaults to `False`.

        Yields:
            tuple[str, Quiver]: Pair `(name, quiver)` for each matching
                affine Dynkin diagram.
        """
        eff_k = _validate_positive_k(k)
        temp_db = cls(
            rank_limit=rank_limit,
            algebra=algebra,
            unique=True,
            include_twisted=include_twisted,
        )

        # Priority order (untwisted): A, D, E, C, B, F, G
        # 1. A^(1)
        for r in range(1, rank_limit + 1):
            if temp_db._matches_algebra(f"A{r}^(1)"):
                yield f"A{r}^(1)", _scale_quiver_ranks(cls.get_an(r), eff_k)

        # 2. D^(1)
        for r in range(4, rank_limit + 1):
            if temp_db._matches_algebra(f"D{r}^(1)"):
                yield f"D{r}^(1)", _scale_quiver_ranks(cls.get_dn(r), eff_k)

        # 3. E^(1)
        if rank_limit >= 6 and temp_db._matches_algebra("E6^(1)"):
            yield "E6^(1)", _scale_quiver_ranks(cls.get_e6(), eff_k)
        if rank_limit >= 7 and temp_db._matches_algebra("E7^(1)"):
            yield "E7^(1)", _scale_quiver_ranks(cls.get_e7(), eff_k)
        if rank_limit >= 8 and temp_db._matches_algebra("E8^(1)"):
            yield "E8^(1)", _scale_quiver_ranks(cls.get_e8(), eff_k)

        # 4. C^(1)
        for r in range(2, rank_limit + 1):
            if temp_db._matches_algebra(f"C{r}^(1)"):
                yield f"C{r}^(1)", _scale_quiver_ranks(cls.get_cn(r), eff_k)

        # 5. B^(1)
        for r in range(3, rank_limit + 1):
            if temp_db._matches_algebra(f"B{r}^(1)"):
                yield f"B{r}^(1)", _scale_quiver_ranks(cls.get_bn(r), eff_k)

        # 6. F^(1)
        if rank_limit >= 4 and temp_db._matches_algebra("F4^(1)"):
            yield "F4^(1)", _scale_quiver_ranks(cls.get_f4(), eff_k)

        # 7. G^(1)
        if rank_limit >= 2 and temp_db._matches_algebra("G2^(1)"):
            yield "G2^(1)", _scale_quiver_ranks(cls.get_g2(), eff_k)

        if include_twisted:
            # 8. A_r^(2) (r >= 2: A_{2n}^(2) and A_{2n-1}^(2))
            for r in range(2, rank_limit + 1):
                t_name = f"A{r}^(2)"
                if temp_db._matches_algebra(t_name):
                    yield t_name, _scale_quiver_ranks(
                        cls._build_twisted(f"A{r}", 2), eff_k
                    )

            # 9. D_r^(2) (r >= 3: D_{n+1}^(2))
            for r in range(3, rank_limit + 1):
                t_name = f"D{r}^(2)"
                if temp_db._matches_algebra(t_name):
                    yield t_name, _scale_quiver_ranks(
                        cls._build_twisted(f"D{r}", 2), eff_k
                    )

            # 10. E6^(2)
            if rank_limit >= 6 and temp_db._matches_algebra("E6^(2)"):
                yield "E6^(2)", _scale_quiver_ranks(
                    cls._build_twisted("E6", 2), eff_k
                )

            # 11. D4^(3)
            if rank_limit >= 4 and temp_db._matches_algebra("D4^(3)"):
                yield "D4^(3)", _scale_quiver_ranks(
                    cls._build_twisted("D4", 3), eff_k
                )

    def count(self) -> int:
        """Count the total number of quivers in the database.

        Returns:
            int: Number of generated quivers.
        """
        return sum(1 for _ in self)

    def to_list(self) -> list[Quiver]:
        """Convert the database generator into a list.

        Returns:
            list[Quiver]: A list of all generated quivers.
        """
        return list(self)

    def __len__(self) -> int:
        """Return the number of quivers in the database.

        Returns:
            int: Number of generated quivers.
        """
        return self.count()

    def __getitem__(self, index: int | slice | str) -> Quiver | list[Quiver]:
        """Index, slice, or look up by algebra name in the affine catalog.

        Args:
            index (int | slice | str): Integer position, slice object, or
                algebra identifier (e.g. `"E7^(1)"`, `"E7"`, `"SO(8)"`,
                `"A4^(2)"`, `"D4^(3)"`).

        Returns:
            Quiver | list[Quiver]: Indexed `Quiver` or sliced list of `Quiver`
                instances.

        Raises:
            KeyError: If a string key does not match any quiver in the catalog.
        """
        if isinstance(index, str):
            entries = self.items()
            by_name = dict(entries)
            key = index.strip()
            if key in by_name:
                return by_name[key]
            if key.upper() in by_name:
                return by_name[key.upper()]
            if f"{key.upper()}^(1)" in by_name:
                return by_name[f"{key.upper()}^(1)"]
            try:
                ser, rk, _, eff_tw = _resolve_affine_dynkin_spec(key)
                cand = f"{ser}{rk}^({eff_tw})"
                if cand in by_name:
                    return by_name[cand]
                if eff_tw == 2 and f"{ser}{rk}" == "D3" and "A3^(2)" in by_name:
                    return by_name["A3^(2)"]
            except ValueError:
                # Unparseable Dynkin token falls through to KeyError below
                cand = None
            raise KeyError(
                f"Template {index!r} not found in filtered "
                f"AffineDynkinQuivers catalog."
            )
        return self.to_list()[index]

    def summary(self, max_rows: int | None = None) -> str:
        """Return a tabular plain-text summary of matching affine quivers.

        Args:
            max_rows (int | None, optional): Maximum rows displayed before
                truncation (`None` displays all rows). Defaults to `None`.

        Returns:
            str: Formatted ASCII table of catalog entries.
        """
        return _format_catalog_summary(repr(self), self.items(), max_rows)

    def save(
        self, path: str | Path, format: str | None = None, **kwargs: Any
    ) -> Path:
        """Save this `AffineDynkinQuivers` descriptor to disk.

        Args:
            path (str | Path): Destination filesystem path (`.mqdb`, `.json`,
                or `.pkl`).
            format (str | None, optional): Explicit serialization format
                override. Defaults to `None`.
            **kwargs (Any): Additional keyword arguments forwarded to
                `mqtools.io.save`.

        Returns:
            Path: Resolved output filesystem path.
        """
        from ..io import save as _save_mqtools

        return _save_mqtools(self, path, format=format, **kwargs)

    def _repr_html_(self) -> str:
        """Return an HTML table summary for Jupyter notebook display.

        Returns:
            str: HTML table string.
        """
        return _format_catalog_html(repr(self), self.items())

    def __repr__(self) -> str:
        """Return a concise summary string of the generator configuration.

        Returns:
            str: String representation of `AffineDynkinQuivers`.
        """
        tw_str = ", include_twisted=True" if self.include_twisted else ""
        k_str = f", k={self.k}" if self.k != 1 else ""
        return (
            f"AffineDynkinQuivers(rank_limit={self.rank_limit}, "
            f"algebra={self.algebra!r}, unique={self.unique}"
            f"{tw_str}{k_str})"
        )


class DynkinDiagram:
    """Database and factory of Finite Dynkin Diagrams.

    Finite Dynkin diagrams are derived from Affine Dynkin diagrams by
    removing the affine extension node.
    """

    def __init__(
        self,
        rank_limit: int | None = None,
        min_hb: int | str | list[str] | None = None,
        max_hb: int | None = None,
        min_cb: int | None = None,
        max_cb: int | None = None,
        algebra: str | list[str] | None = None,
        unique: bool = True,
        *,
        rank_algebra: int | None = None,
        unit_ranks: bool = False,
        k: int = 1,
    ) -> None:
        """Initialize the finite Dynkin quiver catalog.

        Args:
            rank_limit (int | None, optional): Maximum rank of the algebras to
                generate. Defaults to `8`.
            min_hb (int | str | list[str] | None, optional): Minimum
                quaternionic Higgs branch dimension filter (or positional
                shorthand for `algebra`). Defaults to `None`.
            max_hb (int | None, optional): Maximum quaternionic Higgs branch
                dimension filter. Defaults to `None`.
            min_cb (int | None, optional): Minimum quaternionic Coulomb branch
                dimension filter. Defaults to `None`.
            max_cb (int | None, optional): Maximum quaternionic Coulomb branch
                dimension filter. Defaults to `None`.
            algebra (str | list[str] | None, optional): Specific algebra
                families or Cartan labels to include. Defaults to `None`.
            unique (bool, optional): If `True`, filters out isomorphic quivers.
                Defaults to `True`.
            rank_algebra (int | None, optional): Alias for `rank_limit`.
            unit_ranks (bool, optional): If `True`, assigns rank `1` (`U(1)`)
                (scaled by `k`) to every node of each finite Dynkin quiver
                instead of dual Kac comarks. Defaults to `False`.
            k (int, optional): Positive integer rank scaling multiplier applied
                to all node ranks. Defaults to `1`.
        """
        (
            self.rank_limit,
            self.min_hb,
            self.max_hb,
            self.min_cb,
            self.max_cb,
            self.algebra,
            self.k,
        ) = _validate_catalog_init_args(
            rank_limit,
            rank_algebra,
            min_hb,
            max_hb,
            min_cb,
            max_cb,
            algebra,
            default_rank=8,
            k=k,
        )
        self.unique = bool(unique)
        self.unit_ranks = bool(unit_ranks)

    @property
    def rank_algebra(self) -> int:
        """Compatibility property for original `rank_algebra` attribute.

        Returns:
            int: Configured maximum Cartan rank (`rank_limit`).
        """
        return self.rank_limit

    @staticmethod
    def _remove_affine_node(
        quiver: Quiver | None,
        node_idx: int = 0,
        *,
        unit_ranks: bool = False,
    ) -> Quiver | None:
        """Helper to remove a node and return a new Quiver.

        Args:
            quiver (Quiver | None): Affine Dynkin quiver from which to delete
                the affine node.
            node_idx (int, optional): Index of the affine extension node to
                remove. Defaults to 0.
            unit_ranks (bool, optional): If `True`, sets all surviving finite
                node ranks to `1`. Defaults to `False`.

        Returns:
            Quiver | None: Resulting finite Dynkin quiver (or `None` if
            `quiver` is `None`).
        """
        if quiver is None:
            return None
        g = quiver.graph.copy()
        g.remove_node(node_idx)
        # Relabel nodes to be continuous 0...n-1
        mapping = {old: i for i, old in enumerate(sorted(g.nodes()))}
        new_g = nx.relabel_nodes(g, mapping)

        nodes = []
        for i in range(len(new_g)):
            nd_copy = copy.deepcopy(new_g.nodes[i]["data"])
            if unit_ranks:
                nd_copy.rank = 1
            nodes.append(nd_copy)

        edges = []
        for u, v, data in new_g.edges(data=True):
            edges.append((u, v, data.get("weight", 1)))

        return Quiver(nodes, edges)

    @staticmethod
    def get_an(n: int, *, unit_ranks: bool = False) -> Quiver:
        """Generate the finite Dynkin quiver of type A.

        Args:
            n (int): The rank of the algebra (`n >= 1`).
            unit_ranks (bool, optional): Compatibility flag; type `A_n` nodes
                always have unit comark `1`. Defaults to `False`.

        Returns:
            Quiver: The quiver object corresponding to A_n.

        Raises:
            TypeError: If `n` is not an integer.
            ValueError: If `n < 1`.
        """
        _ = unit_ranks
        if isinstance(n, bool) or not isinstance(n, int):
            raise TypeError(
                f"n must be an integer >= 1, got {type(n).__name__}: {n!r}."
            )
        if n < 1:
            raise ValueError(
                f"n must be >= 1 for finite A_n quiver, got {n}."
            )
        # Finite A_n is a line of n nodes, ranks all 1
        nodes = [QuiverNode(rank=1) for _ in range(n)]
        edges = [(i, i + 1, 1) for i in range(n - 1)]
        return Quiver(nodes, edges)

    @staticmethod
    def get_bn(n: int, *, unit_ranks: bool = False) -> Quiver | None:
        """Generate the finite Dynkin quiver of type B.

        Args:
            n (int): The rank of the algebra (`n >= 3`).
            unit_ranks (bool, optional): If `True`, assigns rank `1` to all
                nodes instead of dual Kac comarks. Defaults to `False`.

        Returns:
            Quiver | None: The quiver object corresponding to `B_n`, or `None`
            when `n < 3`.
        """
        # B_n finite. Affine B_n has n+1 nodes.
        return DynkinDiagram._remove_affine_node(
            AffineDynkinQuivers.get_bn(n), node_idx=0, unit_ranks=unit_ranks
        )

    @staticmethod
    def get_cn(n: int, *, unit_ranks: bool = False) -> Quiver | None:
        """Generate the finite Dynkin quiver of type C.

        Args:
            n (int): The rank of the algebra (`n >= 2`).
            unit_ranks (bool, optional): If `True`, assigns rank `1` to all
                nodes instead of dual Kac comarks. Defaults to `False`.

        Returns:
            Quiver | None: The quiver object corresponding to `C_n`, or `None`
            when `n < 2`.
        """
        # C_n finite.
        return DynkinDiagram._remove_affine_node(
            AffineDynkinQuivers.get_cn(n), node_idx=0, unit_ranks=unit_ranks
        )

    @staticmethod
    def get_dn(n: int, *, unit_ranks: bool = False) -> Quiver | None:
        """Generate the finite Dynkin quiver of type D.

        Args:
            n (int): The rank of the algebra (`n >= 4`).
            unit_ranks (bool, optional): If `True`, assigns rank `1` to all
                nodes instead of dual Kac comarks. Defaults to `False`.

        Returns:
            Quiver | None: The quiver object corresponding to `D_n`, or `None`
            when `n < 4`.
        """
        # D_n finite.
        return DynkinDiagram._remove_affine_node(
            AffineDynkinQuivers.get_dn(n), node_idx=0, unit_ranks=unit_ranks
        )

    @staticmethod
    def get_e6(*, unit_ranks: bool = False) -> Quiver:
        """Generate the finite Dynkin quiver of type E6.

        Args:
            unit_ranks (bool, optional): If `True`, assigns rank `1` to all
                nodes instead of dual Kac comarks. Defaults to `False`.

        Returns:
            Quiver: The quiver object corresponding to E_6.
        """
        return DynkinDiagram._remove_affine_node(
            AffineDynkinQuivers.get_e6(), node_idx=0, unit_ranks=unit_ranks
        )

    @staticmethod
    def get_e7(*, unit_ranks: bool = False) -> Quiver:
        """Generate the finite Dynkin quiver of type E7.

        Args:
            unit_ranks (bool, optional): If `True`, assigns rank `1` to all
                nodes instead of dual Kac comarks. Defaults to `False`.

        Returns:
            Quiver: The quiver object corresponding to E_7.
        """
        return DynkinDiagram._remove_affine_node(
            AffineDynkinQuivers.get_e7(), node_idx=0, unit_ranks=unit_ranks
        )

    @staticmethod
    def get_e8(*, unit_ranks: bool = False) -> Quiver:
        """Generate the finite Dynkin quiver of type E8.

        Args:
            unit_ranks (bool, optional): If `True`, assigns rank `1` to all
                nodes instead of dual Kac comarks. Defaults to `False`.

        Returns:
            Quiver: The quiver object corresponding to E_8.
        """
        # Affine node is index 0 (rank 1)
        return DynkinDiagram._remove_affine_node(
            AffineDynkinQuivers.get_e8(), node_idx=0, unit_ranks=unit_ranks
        )

    @staticmethod
    def get_f4(*, unit_ranks: bool = False) -> Quiver:
        """Generate the finite Dynkin quiver of type F4.

        Args:
            unit_ranks (bool, optional): If `True`, assigns rank `1` to all
                nodes instead of dual Kac comarks. Defaults to `False`.

        Returns:
            Quiver: The quiver object corresponding to F_4.
        """
        # Affine Node in F4^(1) is the first U(1) (index 0)
        return DynkinDiagram._remove_affine_node(
            AffineDynkinQuivers.get_f4(), node_idx=0, unit_ranks=unit_ranks
        )

    @staticmethod
    def get_g2(*, unit_ranks: bool = False) -> Quiver:
        """Generate the finite Dynkin quiver of type G2.

        Args:
            unit_ranks (bool, optional): If `True`, assigns rank `1` to all
                nodes instead of dual Kac comarks. Defaults to `False`.

        Returns:
            Quiver: The quiver object corresponding to G_2.
        """
        # Affine Node in G2^(1) is the U(1) with single weight (index 0)
        return DynkinDiagram._remove_affine_node(
            AffineDynkinQuivers.get_g2(), node_idx=0, unit_ranks=unit_ranks
        )

    @classmethod
    def get(
        cls,
        algebra: str,
        n: int | None = None,
        *,
        k: int = 1,
        unit_ranks: bool = False,
    ) -> Quiver:
        """Construct the finite Dynkin quiver `g` for `algebra`.

        Supports both Cartan identifiers (`"A3"`, `"D4"`, `"E6"`, or
        `("A", 3)`) and physics group names (`"SU(4)"`, `"SO(8)"`,
        `"USp(4)"`, `"SO(7)"`). Low-rank classical isomorphisms
        (`B_1 ~= C_1 ~= A_1`, `B_2 ~= C_2`, `D_3 ~= A_3`) are
        resolved automatically.

        Args:
            algebra (str): Lie algebra or group name, or Cartan series letter
                when `n` is supplied.
            n (int | None, optional): Cartan rank (or group parameter when
                `algebra` is a group prefix). Defaults to `None`.
            k (int, optional): Multiplicative rank scaling factor applied to all
                node ranks. Defaults to `1`.
            unit_ranks (bool, optional): If `True`, assigns unit rank `1`
                (scaled by `k`) to every node instead of dual Kac comarks.
                Defaults to `False`.

        Returns:
            Quiver: The corresponding finite Dynkin quiver.

        Raises:
            ValueError: If the algebra specification or rank scaling factor `k`
                is invalid.
        """
        series, rk, scale = _resolve_dynkin_spec(algebra, n=n, k=k)
        if series in ("A", "B", "C", "D"):
            q = getattr(cls, f"get_{series.lower()}n")(
                rk, unit_ranks=unit_ranks
            )
        else:
            q = getattr(cls, f"get_{series.lower()}{rk}")(unit_ranks=unit_ranks)
        if q is None:
            raise ValueError(
                f"Invalid finite Dynkin rank for algebra={algebra!r} (n={n})."
            )
        if scale > 1:
            for node in q.nodes:
                node.rank *= scale
            q.compute_excess()
        return q

    @classmethod
    def get_templates(
        cls,
        rank_limit: int = 8,
        algebra: str | list[str] | None = None,
        *,
        unit_ranks: bool = False,
        k: int = 1,
    ) -> Generator[tuple[str, Quiver]]:
        """Generate `(name, quiver)` pairs for finite Dynkin templates.

        Args:
            rank_limit (int, optional): Maximum Cartan rank to generate.
                Defaults to 8.
            algebra (str | list[str] | None, optional): Optional algebra family
                or Cartan label filter. Defaults to None.
            unit_ranks (bool, optional): If `True`, assigns rank `1` (scaled
                by `k`) to all nodes of each finite template instead of dual
                Kac comarks. Defaults to `False`.
            k (int, optional): Positive integer rank scaling multiplier applied
                to all node ranks. Defaults to `1`.

        Yields:
            tuple[str, Quiver]: Pair `(name, quiver)` for each matching
                finite Dynkin diagram.
        """
        eff_k = _validate_positive_k(k)

        def matches(cand_alg: str, search: str | list[str] | None) -> bool:
            """Checks whether `cand_alg` satisfies the algebra filter.

            Args:
                cand_alg (str): Candidate Cartan algebra label.
                search (str | list[str] | None): Algebra filter specification.

            Returns:
                bool: True if `cand_alg` matches the filter.
            """
            if search is None:
                return True
            searches = [search] if isinstance(search, str) else search
            for s in searches:
                for norm in _expand_algebra_filter_token(s):
                    if len(norm) == 1:
                        if cand_alg.startswith(norm):
                            return True
                    elif cand_alg == norm:
                        return True
            return False

        # Priority order: A, D, E, C, B, F, G
        # 1. A
        for r in range(1, rank_limit + 1):
            if matches(f"A{r}", algebra):
                yield f"A{r}", _scale_quiver_ranks(
                    cls.get_an(r, unit_ranks=unit_ranks), eff_k
                )

        # 2. D
        for r in range(4, rank_limit + 1):
            if matches(f"D{r}", algebra):
                yield f"D{r}", _scale_quiver_ranks(
                    cls.get_dn(r, unit_ranks=unit_ranks), eff_k
                )

        # 3. E
        if rank_limit >= 6 and matches("E6", algebra):
            yield "E6", _scale_quiver_ranks(
                cls.get_e6(unit_ranks=unit_ranks), eff_k
            )
        if rank_limit >= 7 and matches("E7", algebra):
            yield "E7", _scale_quiver_ranks(
                cls.get_e7(unit_ranks=unit_ranks), eff_k
            )
        if rank_limit >= 8 and matches("E8", algebra):
            yield "E8", _scale_quiver_ranks(
                cls.get_e8(unit_ranks=unit_ranks), eff_k
            )

        # 4. C
        for r in range(2, rank_limit + 1):
            if matches(f"C{r}", algebra):
                yield f"C{r}", _scale_quiver_ranks(
                    cls.get_cn(r, unit_ranks=unit_ranks), eff_k
                )

        # 5. B
        for r in range(3, rank_limit + 1):
            if matches(f"B{r}", algebra):
                yield f"B{r}", _scale_quiver_ranks(
                    cls.get_bn(r, unit_ranks=unit_ranks), eff_k
                )

        # 6. F
        if rank_limit >= 4 and matches("F4", algebra):
            yield "F4", _scale_quiver_ranks(
                cls.get_f4(unit_ranks=unit_ranks), eff_k
            )

        # 7. G
        if rank_limit >= 2 and matches("G2", algebra):
            yield "G2", _scale_quiver_ranks(
                cls.get_g2(unit_ranks=unit_ranks), eff_k
            )

    def _iter_named(self) -> Generator[tuple[str, Quiver]]:
        """Yield `(name, quiver)` pairs matching all configured filters.

        Yields:
            tuple[str, Quiver]: Canonical finite Dynkin name and `Quiver`.
        """
        seen_hashes: set[str] | None = set() if self.unique else None
        need_hb = self.min_hb is not None or self.max_hb is not None
        need_cb = self.min_cb is not None or self.max_cb is not None
        for name, q in self.get_templates(
            rank_limit=self.rank_limit,
            algebra=self.algebra,
            unit_ranks=self.unit_ranks,
            k=self.k,
        ):
            if need_hb:
                hb = _dim_hb(q, warn=False)
                if hb is None:
                    continue
                if self.min_hb is not None and hb < self.min_hb:
                    continue
                if self.max_hb is not None and hb > self.max_hb:
                    continue
            if need_cb:
                cb = int(q.dim_cb)
                if self.min_cb is not None and cb < self.min_cb:
                    continue
                if self.max_cb is not None and cb > self.max_cb:
                    continue
            if seen_hashes is not None:
                h = q.get_wl_hash(include_rebalancing=True)
                if h in seen_hashes:
                    continue
                seen_hashes.add(h)
            yield name, q

    def __iter__(self) -> Generator[Quiver]:
        """Yield finite Dynkin quivers matching the configured filters.

        Yields:
            Quiver: Generated finite Dynkin quiver matching the configured
                filters.
        """
        for _, q in self._iter_named():
            yield q

    def items(self) -> list[tuple[str, Quiver]]:
        """Materialize `(name, quiver)` pairs matching all configured filters.

        Returns:
            list[tuple[str, Quiver]]: List of `(template_name, quiver)` pairs.
        """
        return list(self._iter_named())

    @property
    def names(self) -> list[str]:
        """Return template names of all matching finite Dynkin quivers.

        Returns:
            list[str]: Ordered list of template names (e.g. `"E6"`).
        """
        return [name for name, _ in self._iter_named()]

    def count(self) -> int:
        """Count the total number of finite Dynkin quivers in the database.

        Returns:
            int: Number of generated finite Dynkin quivers.
        """
        return sum(1 for _ in self)

    def to_list(self) -> list[Quiver]:
        """Materialize the finite Dynkin quiver generator into a list.

        Returns:
            list[Quiver]: Materialized list of finite Dynkin quivers.
        """
        return list(self)

    def __len__(self) -> int:
        """Return the number of finite Dynkin quivers in the database.

        Returns:
            int: Number of generated finite Dynkin quivers.
        """
        return self.count()

    def __getitem__(self, index: int | slice | str) -> Quiver | list[Quiver]:
        """Index, slice, or look up by algebra name in the finite catalog.

        Args:
            index (int | slice | str): Integer position, slice object, or
                algebra identifier (e.g. `"E6"`, `"SO(9)"`).

        Returns:
            Quiver | list[Quiver]: Indexed `Quiver` or sliced list of `Quiver`
                instances.

        Raises:
            KeyError: If a string key does not match any quiver in the catalog.
        """
        if isinstance(index, str):
            by_name = dict(self._iter_named())
            key = index.strip()
            if key in by_name:
                return by_name[key]
            if key.upper() in by_name:
                return by_name[key.upper()]
            try:
                ser, rk, _ = _resolve_dynkin_spec(key)
                cand = f"{ser}{rk}"
                if cand in by_name:
                    return by_name[cand]
            except ValueError:
                # Unparseable Dynkin token falls through to KeyError below
                cand = None
            raise KeyError(
                f"Template {index!r} not found in filtered "
                f"DynkinDiagram catalog."
            )
        return self.to_list()[index]

    def summary(self, max_rows: int | None = None) -> str:
        """Return a tabular plain-text summary of matching finite quivers.

        Args:
            max_rows (int | None, optional): Maximum rows displayed before
                truncation (`None` displays all rows). Defaults to `None`.

        Returns:
            str: Formatted ASCII table of catalog entries.
        """
        return _format_catalog_summary(repr(self), self.items(), max_rows)

    def save(
        self, path: str | Path, format: str | None = None, **kwargs: Any
    ) -> Path:
        """Save this `DynkinDiagram` descriptor to disk.

        Args:
            path (str | Path): Destination filesystem path (`.mqdb`, `.json`,
                or `.pkl`).
            format (str | None, optional): Explicit serialization format
                override. Defaults to `None`.
            **kwargs (Any): Additional keyword arguments forwarded to
                `mqtools.io.save`.

        Returns:
            Path: Resolved output filesystem path.
        """
        from ..io import save as _save_mqtools

        return _save_mqtools(self, path, format=format, **kwargs)

    def _repr_html_(self) -> str:
        """Return an HTML table summary for Jupyter notebook display.

        Returns:
            str: HTML table string.
        """
        return _format_catalog_html(repr(self), self.items())

    def __repr__(self) -> str:
        """Return a concise summary string of the generator configuration.

        Returns:
            str: String representation of `DynkinDiagram`.
        """
        ur_str = f", unit_ranks={self.unit_ranks}" if self.unit_ranks else ""
        k_str = f", k={self.k}" if self.k != 1 else ""
        return (
            f"DynkinDiagram(rank_limit={self.rank_limit}, "
            f"algebra={self.algebra!r}, unique={self.unique}{ur_str}{k_str})"
        )


def dynkin_quiver(
    algebra: str | tuple[str, int],
    n: int | None = None,
    *,
    affine: bool = False,
    k: int = 1,
    unit_ranks: bool = False,
    twist: int = 1,
) -> Quiver:
    """Construct a finite or affine Dynkin quiver by algebra name.

    Supports both Cartan strings (`"A3"`, `"D4"`, `"E6"`, `"A4^(2)"`,
    `"D4^(3)"`, or `("A", 3)`) and physics group names (`"SU(4)"`,
    `"SO(8)"`, `"USp(4)"`, `"SO(7)"`).

    Args:
        algebra (str | tuple[str, int]): Lie algebra or group identifier,
            Cartan series letter when `n` is supplied, or `(series, rank)`
            tuple.
        n (int | None, optional): Cartan rank when `algebra` is a series letter.
            Defaults to `None`.
        affine (bool, optional): If `True`, constructs the extended affine
            Dynkin quiver `g^(twist)`; if `False`, constructs the finite
            Dynkin quiver `g`. Defaults to `False`.
        k (int, optional): Multiplicative rank scaling factor applied to all
            node ranks. Defaults to `1`.
        unit_ranks (bool, optional): If `True` (with `affine=False`), assigns
            unit rank `1` (scaled by `k`) to every node of the finite Dynkin
            quiver instead of dual Kac comarks. Defaults to `False`.
        twist (int, optional): Kac outer-automorphism twist order (`1`, `2`,
            or `3`) when `affine=True`. Defaults to `1`.

    Returns:
        Quiver: The constructed finite or affine Dynkin quiver.

    Raises:
        ValueError: If `unit_ranks=True` is passed with `affine=True` or
            `twist != 1` is passed with `affine=False`.
    """
    if affine:
        if unit_ranks:
            raise ValueError(
                "unit_ranks=True is only supported for finite Dynkin quivers "
                "(affine=False)."
            )
        return AffineDynkinQuivers.get(algebra, n=n, k=k, twist=twist)
    if twist != 1:
        raise ValueError(
            "twist != 1 is only supported for affine Dynkin quivers "
            "(affine=True)."
        )
    return DynkinDiagram.get(algebra, n=n, k=k, unit_ranks=unit_ranks)


def affine_dynkin_quiver(
    algebra: str | tuple[str, int],
    n: int | None = None,
    k: int = 1,
    *,
    twist: int = 1,
) -> Quiver:
    """Construct an untwisted or twisted affine Dynkin quiver `g^(twist)`.

    Args:
        algebra (str | tuple[str, int]): Lie algebra or group identifier (e.g.
            `"A3"`, `"E6"`, `"E6^(1)"`, `"A4^(2)"`, `"D4^(3)"`, `"SU(4)"`,
            `"SO(8)"`), Cartan series letter when `n` is supplied, or
            `(series, rank)` tuple.
        n (int | None, optional): Cartan rank when `algebra` is a series letter.
            Defaults to `None`.
        k (int, optional): Multiplicative rank scaling factor applied to all
            dual Kac comarks. Defaults to `1`.
        twist (int, optional): Kac outer-automorphism twist order (`1`, `2`,
            or `3`). Defaults to `1`.

    Returns:
        Quiver: The constructed affine Dynkin quiver.
    """
    return AffineDynkinQuivers.get(algebra, n=n, k=k, twist=twist)


def dynkin_quivers(
    rank_limit: int | None = None,
    min_hb: int | str | list[str] | None = None,
    max_hb: int | None = None,
    min_cb: int | None = None,
    max_cb: int | None = None,
    algebra: str | list[str] | None = None,
    unique: bool = True,
    *,
    rank_algebra: int | None = None,
    unit_ranks: bool = False,
    k: int = 1,
) -> DynkinDiagram:
    """Create a filterable, sliceable catalog of finite Dynkin quivers.

    Args:
        rank_limit (int | None, optional): Maximum Cartan rank to generate.
            Defaults to `8`.
        min_hb (int | str | list[str] | None, optional): Minimum quaternionic
            Higgs branch dimension filter (or positional shorthand for
            `algebra`). Defaults to `None`.
        max_hb (int | None, optional): Maximum quaternionic Higgs branch
            dimension filter. Defaults to `None`.
        min_cb (int | None, optional): Minimum quaternionic Coulomb branch
            dimension filter. Defaults to `None`.
        max_cb (int | None, optional): Maximum quaternionic Coulomb branch
            dimension filter. Defaults to `None`.
        algebra (str | list[str] | None, optional): Specific algebra families
            or Cartan labels to include. Defaults to `None`.
        unique (bool, optional): If `True`, deduplicates isomorphic quivers.
            Defaults to `True`.
        rank_algebra (int | None, optional): Legacy alias for `rank_limit`.
        unit_ranks (bool, optional): If `True`, assigns rank `1` (scaled by
            `k`) to every node of each finite Dynkin quiver instead of dual Kac
            comarks. Defaults to `False`.
        k (int, optional): Positive integer rank scaling multiplier applied to
            all node ranks. Defaults to `1`.

    Returns:
        DynkinDiagram: Iterable and sliceable catalog of finite Dynkin quivers.
    """
    return DynkinDiagram(
        rank_limit=rank_limit,
        min_hb=min_hb,
        max_hb=max_hb,
        min_cb=min_cb,
        max_cb=max_cb,
        algebra=algebra,
        unique=unique,
        rank_algebra=rank_algebra,
        unit_ranks=unit_ranks,
        k=k,
    )


def affine_dynkin_quivers(
    rank_limit: int | None = None,
    min_hb: int | str | list[str] | None = None,
    max_hb: int | None = None,
    min_cb: int | None = None,
    max_cb: int | None = None,
    algebra: str | list[str] | None = None,
    unique: bool = True,
    *,
    rank_algebra: int | None = None,
    k: int = 1,
    include_twisted: bool = False,
) -> AffineDynkinQuivers:
    """Create a filterable, sliceable catalog of affine Dynkin quivers.

    Args:
        rank_limit (int | None, optional): Maximum Cartan rank to generate.
            Defaults to `8`.
        min_hb (int | str | list[str] | None, optional): Minimum quaternionic
            Higgs branch dimension filter (or positional shorthand for
            `algebra`). Defaults to `None`.
        max_hb (int | None, optional): Maximum quaternionic Higgs branch
            dimension filter. Defaults to `None`.
        min_cb (int | None, optional): Minimum quaternionic Coulomb branch
            dimension filter. Defaults to `None`.
        max_cb (int | None, optional): Maximum quaternionic Coulomb branch
            dimension filter. Defaults to `None`.
        algebra (str | list[str] | None, optional): Specific algebra families
            or Cartan labels to include. Defaults to `None`.
        unique (bool, optional): If `True`, deduplicates isomorphic quivers.
            Defaults to `True`.
        rank_algebra (int | None, optional): Legacy alias for `rank_limit`.
        k (int, optional): Positive integer rank scaling multiplier applied to
            all dual Kac comarks. Defaults to `1`.
        include_twisted (bool, optional): If `True`, includes twisted affine
            Dynkin quivers (`A_r^(2)`, `D_r^(2)`, `E_6^(2)`, `D_4^(3)`).
            Defaults to `False`.

    Returns:
        AffineDynkinQuivers: Iterable and sliceable catalog of affine Dynkin
            quivers.
    """
    return AffineDynkinQuivers(
        rank_limit=rank_limit,
        min_hb=min_hb,
        max_hb=max_hb,
        min_cb=min_cb,
        max_cb=max_cb,
        algebra=algebra,
        unique=unique,
        rank_algebra=rank_algebra,
        k=k,
        include_twisted=include_twisted,
    )
