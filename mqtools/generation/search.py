"""Combinatorial search and database generation for star and partition quivers.

Enumerates admissible nilpotent orbit partition configurations to build
structured databases of 3d N=4 star-shaped magnetic quivers.
"""

import html
import itertools
import re
from collections.abc import Generator
from pathlib import Path
from typing import Any

from ..core import QuiverNode
from ..physics import dim_hb as _dim_hb
from ..quiver import Quiver
from .merging import TRhoSigmaMerger, _parse_central_hub_spec
from .t_rho_sigma import (
    OrthoGlobalFormSpec,
    _expand_ortho_gf_schedule,
    _normalize_partition_algebra,
    is_partition,
)


def _resolve_partitions_spec(n: int | str, algebra: str) -> tuple[int, str]:
    """Resolve `(n, algebra)` when `n` may be a group or Cartan string.

    Args:
        n (int | str): Integer size to partition, or group/Cartan label such
            as `"U(4)"`, `"SU(4)"`, `"SO(6)"`, `"USp(4)"`, `"B2"`, or `"D4"`.
        algebra (str): Classical partition constraint family.

    Returns:
        tuple[int, str]: Resolved `(target_n, family_code)` pair.

    Raises:
        ValueError: If a specification cannot be parsed into a valid classical
            partition target or violates parity / semisimplicity rules.
    """
    if isinstance(n, int) and not isinstance(n, bool):
        if not isinstance(algebra, str) or not algebra.strip():
            raise ValueError(f"Invalid algebra specification: {algebra!r}.")
        alg_compact = re.sub(r"[\s_]+", "", algebra.strip()).upper()
        if any(ch.isdigit() for ch in alg_compact) and "2N" not in alg_compact:
            exp_n, fam = _resolve_partitions_spec(algebra, "A")
            if exp_n != n:
                raise ValueError(
                    f"Partition size n={n} conflicts with algebra={algebra!r} "
                    f"(expected N={exp_n})."
                )
        else:
            fam = _normalize_partition_algebra(algebra, total=n)
        if fam == "B":
            if n < 3 or n % 2 != 1:
                raise ValueError(
                    "Odd orthogonal ('B' / 'SO_odd') partitions require odd "
                    f"n >= 3, got n={n}."
                )
        elif fam in ("C", "C_PRIME"):
            if n < 2 or n % 2 != 0:
                raise ValueError(
                    "Symplectic ('C' / 'USp') partitions require positive "
                    f"even n >= 2, got n={n}."
                )
        elif fam == "D":
            if n < 4 or n % 2 != 0:
                raise ValueError(
                    "Even orthogonal ('D' / 'SO_even') partitions require "
                    f"even n >= 4 (SO(2) is abelian), got n={n}."
                )
        elif n < 0:
            raise ValueError(
                f"Partition size n must be non-negative, got n={n}."
            )
        return n, ("C" if fam == "C_PRIME" else fam)
    if not isinstance(n, str):
        raise ValueError(
            f"Expected integer n or classical group/Cartan string, got {n!r}."
        )

    compact = re.sub(r"[\s_]+", "", n).upper()
    m_u = re.match(r"^U\((\d+)\)$", compact)
    if m_u:
        val = int(m_u.group(1))
        if val < 1:
            raise ValueError(f"Unitary group {n!r} requires N >= 1.")
        return val, "A"
    m_su = re.match(r"^(?:SU|SL)\((\d+)\)$", compact)
    if m_su:
        val = int(m_su.group(1))
        if val < 2:
            raise ValueError(f"Special unitary group {n!r} requires N >= 2.")
        return val, "A"
    m_so = re.match(r"^S?O\((\d+)\)$", compact)
    if m_so:
        val = int(m_so.group(1))
        if val < 3:
            raise ValueError(
                f"Orthogonal group {n!r} requires N >= 3 "
                "(SO(1) is trivial and SO(2) is abelian)."
            )
        return val, ("B" if val % 2 == 1 else "D")
    m_sp = re.match(
        r"^(?:USP|SP)(?:PRIME|')?\((\d+)\)$",
        compact,
    )
    if m_sp:
        val = int(m_sp.group(1))
        if val < 2 or val % 2 != 0:
            raise ValueError(
                f"Symplectic group {n!r} requires a positive even "
                "dimension 2N >= 2."
            )
        return val, "C"
    m_cartan = re.match(r"^([ABCD])(\d+)$", compact)
    if m_cartan:
        fam, rk = m_cartan.group(1), int(m_cartan.group(2))
        if rk < 1:
            raise ValueError(f"Cartan rank in {n!r} must be >= 1.")
        if fam == "D" and rk < 2:
            raise ValueError(
                f"Even orthogonal algebra {n!r} requires rank >= 2 "
                "('D1' ~ so(2) is abelian)."
            )
        if fam == "A":
            return rk + 1, "A"
        if fam == "B":
            return 2 * rk + 1, "B"
        return 2 * rk, fam
    raise ValueError(
        f"Cannot infer partition size and classical family from {n!r}."
    )


def get_partitions(n: int | str, algebra: str = "A") -> list[list[int]]:
    """Generates integer partitions of `n` subject to `algebra` parity rules.

    Accepts either `(n, algebra)` (e.g. `get_partitions(6, "SO")`) or a single
    group/Cartan string (e.g. `get_partitions("SO(6)")`,
    `get_partitions("USp(4)")`, `get_partitions("B2")`).

    Args:
        n (int | str): Positive integer to partition, or classical group /
            Cartan label encoding both size and algebra family.
        algebra (str, optional): Classical partition constraint type:
            - `"A"` (`"SU"`): All integer partitions of `n` (for `SU(N)`).
            - `"B"` (`"SO_odd"`): Partitions of `n` (`n = 2N+1`) where even
              parts have even multiplicity (for `SO(2N+1)`).
            - `"C"` (`"USp"`, `"USp_prime"`): Partitions of `n` (`n = 2N`)
              where odd parts have even multiplicity (for `USp(2N)`).
            - `"D"` (`"SO_even"`): Partitions of `n` (`n = 2N`) where even
              parts have even multiplicity (for `SO(2N)`).
            - `"SO"`: Disambiguates `"B"` vs `"D"` from the parity of `n`.
            Defaults to `"A"`.

    Returns:
        list[list[int]]: Admissible integer partitions in non-increasing order.
    """
    target_n, eff_alg = _resolve_partitions_spec(n, algebra)
    if target_n <= 0:
        return []
    partitions = []

    def accel_asc(m_target: int) -> Generator[list[int]]:
        """Yield integer partitions of `m_target` in ascending part order.

        Args:
            m_target (int): Positive integer to partition.

        Yields:
            list[int]: Ascending integer partition of `m_target`.
        """
        a = [0 for _ in range(m_target + 1)]
        k = 1
        y = m_target - 1
        while k != 0:
            x = a[k - 1] + 1
            k -= 1
            while 2 * x <= y:
                a[k] = x
                y -= x
                k += 1
            idx_l = k + 1
            while x <= y:
                a[k] = x
                a[idx_l] = y
                yield a[: k + 2]
                x += 1
                y -= 1
            a[k] = x + y
            y = x + y - 1
            yield a[: k + 1]

    for p in accel_asc(target_n):
        partitions.append(sorted(p, reverse=True))

    return [
        p for p in partitions if is_partition(p, algebra=eff_alg, n=target_n)
    ]


def _node_vector_dim(algebra: str, dim_n: int) -> int:
    """Return vector multiplet dimension `dim(G)` for gauge node `(alg, N)`.

    Args:
        algebra (str): Gauge node algebra (`"U"`, `"SO"`, or `"USp"`).
        dim_n (int): Defining representation dimension `N`.

    Returns:
        int: Lie group dimension (`N^2`, `N(N-1)/2`, or `N(N+1)/2`).
    """
    if algebra == "U":
        return dim_n * dim_n
    if algebra == "SO":
        return dim_n * (dim_n - 1) // 2
    if algebra == "USp":
        return dim_n * (dim_n + 1) // 2
    return max(0, dim_n * dim_n - 1)


class StarQuiverDatabase:
    """Generator for creating databases of star-shaped quivers.

    A star-shaped quiver consists of a central gauge node with `k`
    `T_rho[G]` tails attached. This class generates configurations that
    satisfy given Coulomb Branch and Higgs Branch dimension constraints.
    """

    def __init__(
        self,
        N: int,
        k: int,
        min_hb: int | None = None,
        max_hb: int | None = None,
        min_cb: int | None = None,
        max_cb: int | None = None,
        central_node_type: str = "U",
        as_quivers: bool = True,
        *,
        good_only: bool = True,
        unique: bool = True,
        ortho_global_form: OrthoGlobalFormSpec = None,
        central_global_form: str | None = None,
        central_discrete_theta: str | int | bool | None = None,
    ):
        """Initialize the database iterator for star-shaped quivers.

        Args:
            N (int): Dimension `N` of the central gauge group (`U(N)`,
                `SO(2n)` with `N = 2n`, `USp(2n)` with `N = 2n`, or `SO(2n+1)`
                with `N = 2n+1`).
            k (int): Number of `T_rho[G]` tails to attach.
            min_hb (int | None, optional): Minimum Higgs Branch dimension
                (inclusive). Defaults to `None`.
            max_hb (int | None, optional): Maximum Higgs Branch dimension
                (inclusive). Defaults to `None`.
            min_cb (int | None, optional): Minimum Coulomb Branch dimension
                (inclusive). Defaults to `None`.
            max_cb (int | None, optional): Maximum Coulomb Branch dimension
                (inclusive). Defaults to `None`.
            central_node_type (str, optional): Lie algebra or group type of the
                central gauge node (`"U"`, `"SO_even"`, `"USp"`, `"SO_odd"`,
                `"USp_prime"`, or explicit group tokens such as `"Spin(8)"` or
                `"O+(6)"`). Defaults to `"U"`.
            as_quivers (bool, optional): If `True`, iterating over the database
                yields merged `Quiver` instances (with `.generating_partitions`
                attached). If `False`, yields raw partition lists
                `list[list[int]]`. Defaults to `True`.
            good_only (bool, optional): If `True`, retains only `"Good"`
                3d N=4 star quivers whose gauge nodes all satisfy `e_i >= 0`.
                Defaults to `True`.
            unique (bool, optional): If `True`, deduplicates orthosymplectic
                tail partitions that collapse to isomorphic single-leg quivers,
                retaining the dominant partition. Defaults to `True`.
            ortho_global_form (OrthoGlobalFormSpec, optional): Global group
                form forwarded to orthogonal gauge nodes of generated tails.
                Defaults to `None`.
            central_global_form (str | None, optional): Global group form for
                the central gauge node (overrides any form inferred from
                `central_node_type`). Defaults to `None`.
            central_discrete_theta (str | int | bool | None, optional):
                Discrete theta angle (`"+"`, `"-"`, or `None`) for the central
                gauge node. Defaults to `None`.

        Raises:
            ValueError: If `N` or `k` violates positivity or parity rules for
                `central_node_type`, if an explicit dimension in
                `central_node_type` conflicts with `N`, or if global-form /
                discrete-theta options are incompatible with the central node.
        """
        if not isinstance(N, int) or isinstance(N, bool) or N < 1:
            raise ValueError(f"Central dimension N must be >= 1, got {N!r}.")
        if not isinstance(k, int) or isinstance(k, bool) or k < 1:
            raise ValueError(f"Tail count k must be >= 1, got {k!r}.")
        central_key, inferred_central_gf, _ = _parse_central_hub_spec(
            central_node_type, hint_n=N
        )
        eff_central_gf = (
            central_global_form
            if central_global_form is not None
            else inferred_central_gf
        )
        if central_key in ("SO_even", "USp", "USp_prime") and (
            N < 2 or N % 2 != 0
        ):
            raise ValueError(
                f"central_node_type={central_key!r} requires positive "
                f"even N, got N={N}."
            )
        if central_key == "SO_odd" and (N < 3 or N % 2 != 1):
            raise ValueError(
                f"central_node_type='SO_odd' requires odd N >= 3, got N={N}."
            )
        if central_key == "U":
            if ortho_global_form is not None:
                raise ValueError(
                    "ortho_global_form is only supported for orthosymplectic "
                    "star quivers, not 'U'."
                )
            QuiverNode(
                rank=N,
                algebra="U",
                global_form=eff_central_gf,
                discrete_theta=central_discrete_theta,
            )
        else:
            if isinstance(ortho_global_form, str):
                _expand_ortho_gf_schedule(
                    ortho_global_form, [], "ortho_global_form"
                )
            hub_alg = "SO" if central_key in ("SO_even", "SO_odd") else "USp"
            hub_eps = 1 if central_key == "SO_odd" else 0
            QuiverNode(
                rank=N // 2,
                algebra=hub_alg,
                epsilon=hub_eps,
                global_form=eff_central_gf,
                discrete_theta=central_discrete_theta,
            )

        self.N = N
        self.k = k
        self.min_hb = min_hb
        self.max_hb = max_hb
        self.min_cb = min_cb
        self.max_cb = max_cb
        self.central_node_type = central_key
        self.as_quivers = as_quivers
        self.good_only = good_only
        self.unique = unique
        self.ortho_global_form = ortho_global_form
        self.central_global_form = eff_central_gf
        self.central_discrete_theta = central_discrete_theta

        if central_key == "SO_even":
            algebra = "D"
            part_n = N
        elif central_key == "USp":
            algebra = "B"
            part_n = N + 1
        elif central_key == "SO_odd":
            algebra = "C"
            part_n = N - 1
        elif central_key == "USp_prime":
            algebra = "C"
            part_n = N
        else:
            algebra = "A"
            part_n = N

        raw_partitions = (
            [[1, 1]]
            if (algebra == "D" and part_n == 2)
            else get_partitions(part_n, algebra=algebra)
        )
        self._metrics_cache: dict[tuple[int, ...], tuple[int, int, int]] = {}
        self._leg_lengths: dict[tuple[int, ...], int] = {}

        by_leg_hash: dict[str, list[list[int]]] = {}
        valid_raw: list[list[int]] = []
        temp_metrics: dict[tuple[int, ...], tuple[int, int, int, int]] = {}

        for rho in raw_partitions:
            evaluated = self._evaluate_single_tail(rho)
            if evaluated is None:
                continue
            n_half, hb_c, cb_c, leg_len, leg_hash = evaluated
            temp_metrics[tuple(rho)] = (n_half, hb_c, cb_c, leg_len)
            if self.unique:
                by_leg_hash.setdefault(leg_hash, []).append(rho)
            else:
                valid_raw.append(rho)

        if self.unique:
            chosen = [max(group) for group in by_leg_hash.values()]
            valid_raw = [p for p in raw_partitions if p in chosen]

        self.partitions = valid_raw
        for rho in self.partitions:
            key = tuple(rho)
            n_half, hb_c, cb_c, leg_len = temp_metrics[key]
            self._metrics_cache[key] = (n_half, hb_c, cb_c)
            self._leg_lengths[key] = leg_len

    def _evaluate_single_tail(
        self, rho: list[int]
    ) -> tuple[int, int, int, int, str] | None:
        """Evaluate single-leg gauge validity, excess, and dimension metrics.

        Args:
            rho (list[int]): Candidate partition defining `T_rho[G]`.

        Returns:
            tuple[int, int, int, int, str] | None: Tuple
            `(n_half_center, hb_contrib, cb_contrib, leg_len, leg_hash)`, or
            `None` if the partition yields zero gauge leg nodes or violates
            `self.good_only` on interior leg nodes.

        Raises:
            ValueError: If `TRhoSigmaMerger.merge` rejects `rho` for reasons
                other than zero-rank flavor gauging.
        """
        try:
            q = TRhoSigmaMerger.merge(
                [rho],
                central_node_type=self.central_node_type,
                ortho_global_form=self.ortho_global_form,
                central_global_form=self.central_global_form,
                central_discrete_theta=self.central_discrete_theta,
            )
        except ValueError as e:
            if "Cannot gauge" in str(e):
                return None
            raise

        if q.n <= 1:
            return None

        q.compute_excess()
        if self.good_only:
            for idx in range(1, q.n):
                exc = q.graph.nodes[idx]["data"].excess_number
                if exc is not None and exc < 0:
                    return None

        n_half_center = 0
        for neighbor in q.graph.neighbors(0):
            w = q.graph.edges[0, neighbor].get("weight", 1)
            neighbor_node = q.graph.nodes[neighbor]["data"]
            n_half_center += w * neighbor_node.N

        is_os = any(node.algebra in ("SO", "USp") for node in q.nodes)
        nh_tail = 0
        for u, v, data in q.graph.edges(data=True):
            if u == v:
                continue
            w = data.get("weight", 1)
            nu = q.graph.nodes[u]["data"].N
            nv = q.graph.nodes[v]["data"].N
            nh_tail += (w * nu * nv) // 2 if is_os else (w * nu * nv)

        nv_tail = sum(
            _node_vector_dim(node.algebra, node.N)
            for i, node in enumerate(q.nodes)
            if not node.is_flavor and i != 0
        )
        hb_contrib = nh_tail - nv_tail
        cb_contrib = sum(
            n.rank for i, n in enumerate(q.nodes) if not n.is_flavor and i != 0
        )
        leg_len = q.n - 1
        leg_hash = q.get_wl_hash()
        return n_half_center, hb_contrib, cb_contrib, leg_len, leg_hash

    def _calculate_metrics(self, rho: list[int]) -> tuple[int, int, int]:
        """Calculate contributions of a tail `T_rho[G]` to central invariants.

        Args:
            rho (list[int]): Partition defining the tail.

        Returns:
            tuple[int, int, int]: Tuple `(n_half_center, hb_contrib,
                cb_contrib)`.
        """
        key = tuple(rho)
        if key in self._metrics_cache:
            return self._metrics_cache[key]
        evaluated = self._evaluate_single_tail(rho)
        if evaluated is None:
            return 0, 0, 0
        return evaluated[0], evaluated[1], evaluated[2]

    def _check_config(self, tail_config: tuple[list[int], ...]) -> bool:
        """Check whether a tail configuration satisfies balance and bounds.

        Args:
            tail_config (tuple[list[int], ...]): Tuple of `k` tail partitions.

        Returns:
            bool: `True` if the central node satisfies balance constraints and
            Higgs/Coulomb branch dimensions fall within configured bounds.
        """
        total_n_half = 0
        total_hb_contrib = 0
        total_cb_contrib = 0

        for rho in tail_config:
            e, h, c = self._metrics_cache[tuple(rho)]
            total_n_half += e
            total_hb_contrib += h
            total_cb_contrib += c

        if self.central_node_type == "U":
            excess: float = float(total_n_half - 2 * self.N)
        elif self.central_node_type in ("SO_even", "SO_odd"):
            excess = 0.5 * total_n_half - self.N + 1
        else:
            excess = 0.5 * total_n_half - self.N - 1

        if self.good_only and excess < 0:
            return False

        if self.min_hb is not None or self.max_hb is not None:
            if self.central_node_type == "U":
                nv_center = self.N * self.N - 1
            elif self.central_node_type in ("SO_even", "SO_odd"):
                nv_center = self.N * (self.N - 1) // 2
            else:
                nv_center = self.N * (self.N + 1) // 2
            hb_val = total_hb_contrib - nv_center
            if hb_val < 0:
                return False

            if self.min_hb is not None and hb_val < self.min_hb:
                return False
            if self.max_hb is not None and hb_val > self.max_hb:
                return False

        if self.min_cb is not None or self.max_cb is not None:
            if self.central_node_type == "U":
                cb_val = (self.N - 1) + total_cb_contrib
            else:
                cb_val = (self.N // 2) + total_cb_contrib

            if self.min_cb is not None and cb_val < self.min_cb:
                return False
            if self.max_cb is not None and cb_val > self.max_cb:
                return False

        return True

    def _iter_configs_and_quivers(
        self,
    ) -> Generator[tuple[list[list[int]], Quiver]]:
        """Yield `(partition_config, merged_quiver)` for admissible configs.

        Yields:
            tuple[list[list[int]], Quiver]: Pair of tail partition list and the
            corresponding merged star-shaped `Quiver`.
        """
        for tail_config in itertools.combinations_with_replacement(
            self.partitions, self.k
        ):
            if self._check_config(tail_config):
                parts = [list(p) for p in tail_config]
                q = TRhoSigmaMerger.merge(
                    parts,
                    central_node_type=self.central_node_type,
                    ortho_global_form=self.ortho_global_form,
                    central_global_form=self.central_global_form,
                    central_discrete_theta=self.central_discrete_theta,
                )
                if q.is_scaled_affine():
                    continue
                if self.good_only and q.classify_quiver() != "Good":
                    continue
                q.generating_partitions = parts
                yield parts, q

    def iter_partitions(self) -> Generator[list[list[int]]]:
        """Generate partition configurations `list[list[int]]`.

        Yields:
            list[list[int]]: Admissible list of `k` tail partitions.
        """
        for parts, _ in self._iter_configs_and_quivers():
            yield parts

    def to_partitions(self) -> list[list[list[int]]]:
        """Materialize all admissible partition configurations into a list.

        Returns:
            list[list[list[int]]]: List of admissible tail partition lists.
        """
        return list(self.iter_partitions())

    def iter_quivers(self) -> Generator[Quiver]:
        """Generate merged `Quiver` objects (with `.generating_partitions`).

        Yields:
            Quiver: Merged star-shaped `Quiver` instance.
        """
        for _, q in self._iter_configs_and_quivers():
            yield q

    def to_quivers(self) -> list[Quiver]:
        """Materialize all admissible star-shaped `Quiver` objects.

        Returns:
            list[Quiver]: List of merged star-shaped `Quiver` instances.
        """
        return list(self.iter_quivers())

    def generate(
        self, as_quivers: bool | None = None
    ) -> list[Quiver] | list[list[list[int]]]:
        """Materialize the database as `Quiver` objects or partition configs.

        Args:
            as_quivers (bool | None, optional): If `True`, returns a list of
                `Quiver` objects; if `False`, returns a list of partition
                lists. Defaults to `self.as_quivers`.

        Returns:
            list[Quiver] | list[list[list[int]]]: Materialized database items.
        """
        use_quivers = self.as_quivers if as_quivers is None else as_quivers
        return self.to_quivers() if use_quivers else self.to_partitions()

    def __iter__(self) -> Generator[Quiver | list[list[int]]]:
        """Iterate over all admissible star-shaped quivers (or configs).

        Yields:
            Quiver | list[list[int]]: Merged `Quiver` objects when
            `self.as_quivers=True` (default), or `list[list[int]]` partition
            configurations when `self.as_quivers=False`.
        """
        if self.as_quivers:
            yield from self.iter_quivers()
        else:
            yield from self.iter_partitions()

    def count(self) -> int:
        """Return the total number of admissible quivers in this database.

        Returns:
            int: Total count of admissible star-shaped quivers.
        """
        return sum(1 for _ in self._iter_configs_and_quivers())

    def to_list(self) -> list[Quiver | list[list[int]]]:
        """Materialize the database into a list of quivers or configs.

        Returns:
            list[Quiver | list[list[int]]]: Materialized database entries.
        """
        return list(self)

    def __len__(self) -> int:
        """Return the total number of items in the database.

        Returns:
            int: Total count of admissible items in the database.
        """
        return self.count()

    def __getitem__(
        self, index: int | slice
    ) -> Quiver | list[list[int]] | list[Quiver | list[list[int]]]:
        """Index or slice into the materialized database.

        Args:
            index (int | slice): Integer index or slice object.

        Returns:
            Quiver | list[list[int]] | list[Quiver | list[list[int]]]: Selected
            database entry or slice of entries.
        """
        return self.to_list()[index]

    def summary(self, max_rows: int | None = None) -> str:
        """Return a tabular plain-text summary of matching star quivers.

        Args:
            max_rows (int | None, optional): Maximum rows displayed before
                truncation (`None` displays all rows). Defaults to `None`.

        Returns:
            str: Formatted ASCII table of generated star quivers.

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
        entries = list(self._iter_configs_and_quivers())
        shown = entries if max_rows is None else entries[:max_rows]
        lines = [
            f"{self!r} ({len(entries)} quivers)",
            f"{'#':>3}  {'Nodes':>5} {'dim_CB':>6} {'dim_HB':>6}  "
            f"{'Partitions'}",
            "-" * 68,
        ]
        for idx, (parts, q) in enumerate(shown):
            hb_val = _dim_hb(q, warn=False)
            hb_str = "N/A" if hb_val is None else str(hb_val)
            lines.append(
                f"{idx:>3}  {q.n:>5} {q.dim_cb:>6} {hb_str:>6}  {parts}"
            )
        if max_rows is not None and len(entries) > max_rows:
            lines.append(
                f"... ({len(entries) - max_rows} more quivers omitted)"
            )
        return "\n".join(lines)

    def save(
        self, path: str | Path, format: str | None = None, **kwargs: Any
    ) -> Path:
        """Save this star quiver database descriptor to disk.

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
        entries = list(self._iter_configs_and_quivers())
        esc_title = html.escape(repr(self))
        max_rows = 25
        rows = [
            "<div style='margin:4px 0'>",
            f"<strong>{esc_title}</strong> ({len(entries)} quivers)",
            "<table style='border-collapse:collapse;margin-top:4px'>",
            "<thead><tr>"
            "<th style='padding:3px 8px;text-align:right'>#</th>"
            "<th style='padding:3px 8px;text-align:right'>Nodes</th>"
            "<th style='padding:3px 8px;text-align:right'>dim_H(C)</th>"
            "<th style='padding:3px 8px;text-align:right'>dim_H(H)</th>"
            "<th style='padding:3px 8px;text-align:left'>Status</th>"
            "<th style='padding:3px 8px;text-align:left'>Tail Partitions</th>"
            "</tr></thead><tbody>",
        ]
        for idx, (parts, q) in enumerate(entries[:max_rows]):
            esc_parts = html.escape(str(parts))
            status = html.escape(q.classify_quiver())
            hb_val = _dim_hb(q, warn=False)
            hb_str = "N/A" if hb_val is None else str(hb_val)
            rows.append(
                "<tr>"
                f"<td style='padding:2px 8px;text-align:right'>{idx}</td>"
                f"<td style='padding:2px 8px;text-align:right'>{q.n}</td>"
                f"<td style='padding:2px 8px;text-align:right'>"
                f"{q.dim_cb}</td>"
                f"<td style='padding:2px 8px;text-align:right'>"
                f"{hb_str}</td>"
                f"<td style='padding:2px 8px'>{status}</td>"
                f"<td style='padding:2px 8px'><code>{esc_parts}</code></td>"
                "</tr>"
            )
        if len(entries) > max_rows:
            rem = len(entries) - max_rows
            rows.append(
                "<tr><td colspan='6' style='padding:3px 8px;font-style:italic'>"
                f"... {rem} more entries omitted ...</td></tr>"
            )
        rows.append("</tbody></table></div>")
        return "".join(rows)

    def __repr__(self) -> str:
        """Return a concise summary string of the database configuration.

        Returns:
            str: String representation of the database parameters.
        """
        return (
            f"{self.__class__.__name__}(N={self.N}, k={self.k}, "
            f"central_node_type={self.central_node_type!r}, "
            f"as_quivers={self.as_quivers})"
        )


class E8QuiverDatabase(StarQuiverDatabase):
    """Specialized generator for E_8-family star-shaped quivers."""

    def __init__(
        self,
        N: int,
        min_hb: int | None = None,
        max_hb: int | None = None,
        min_cb: int | None = None,
        max_cb: int | None = None,
        central_node_type: str = "U",
        as_quivers: bool = True,
        *,
        good_only: bool = True,
        unique: bool = True,
        ortho_global_form: OrthoGlobalFormSpec = None,
        central_global_form: str | None = None,
        central_discrete_theta: str | int | bool | None = None,
    ):
        """Initialize the E_8 star quiver database for central dimension `N`.

        For unitary hubs (`central_node_type="U"`), enforces `k = 3` tails with
        gauge leg lengths `(1, 2, >= 5)` generalizing `E_8^(1)`. For
        orthosymplectic hubs (`central_node_type != "U"`, such as `"SO_even"`,
        `"USp"`, `"SO_odd"`, or `"USp_prime"`), enforces `k = 3` tails with
        gauge leg lengths `(1, >= 6, >= 6)` matching the orthosymplectic `E_8`
        class-S family.

        Args:
            N (int): Defining dimension of the central gauge node.
            min_hb (int | None, optional): Minimum Higgs branch dimension.
                Defaults to `None`.
            max_hb (int | None, optional): Maximum Higgs branch dimension.
                Defaults to `None`.
            min_cb (int | None, optional): Minimum Coulomb branch dimension.
                Defaults to `None`.
            max_cb (int | None, optional): Maximum Coulomb branch dimension.
                Defaults to `None`.
            central_node_type (str, optional): Central gauge node type (`"U"`,
                `"SO_even"`, `"USp"`, `"SO_odd"`, `"USp_prime"`, or explicit
                group tokens such as `"Spin(8)"`). Defaults to `"U"`.
            as_quivers (bool, optional): If `True`, yields merged `Quiver`
                objects; if `False`, yields raw partition lists. Defaults to
                `True`.
            good_only (bool, optional): If `True`, retains only `"Good"` star
                quivers. Defaults to `True`.
            unique (bool, optional): If `True`, deduplicates collapsed single
                legs. Defaults to `True`.
            ortho_global_form (OrthoGlobalFormSpec, optional): Global group
                form forwarded to orthogonal gauge nodes of generated tails.
                Defaults to `None`.
            central_global_form (str | None, optional): Global group form for
                the central gauge node. Defaults to `None`.
            central_discrete_theta (str | int | bool | None, optional):
                Discrete theta angle (`"+"`, `"-"`, or `None`) for the central
                gauge node. Defaults to `None`.
        """
        super().__init__(
            N,
            k=3,
            min_hb=min_hb,
            max_hb=max_hb,
            min_cb=min_cb,
            max_cb=max_cb,
            central_node_type=central_node_type,
            as_quivers=as_quivers,
            good_only=good_only,
            unique=unique,
            ortho_global_form=ortho_global_form,
            central_global_form=central_global_form,
            central_discrete_theta=central_discrete_theta,
        )

        self.s1 = [
            p for p in self.partitions if self._leg_lengths[tuple(p)] == 1
        ]
        if self.central_node_type == "U":
            self.s2 = [
                p for p in self.partitions if self._leg_lengths[tuple(p)] == 2
            ]
            self.s5 = [
                p for p in self.partitions if self._leg_lengths[tuple(p)] >= 5
            ]
        else:
            self.s2 = []
            self.s5 = [
                p for p in self.partitions if self._leg_lengths[tuple(p)] >= 6
            ]

    def _iter_configs_and_quivers(
        self,
    ) -> Generator[tuple[list[list[int]], Quiver]]:
        """Yield admissible `(partition_config, merged_quiver)` for E_8 family.

        Yields:
            tuple[list[list[int]], Quiver]: Pair of E_8 tail partition list and
            merged `Quiver`.
        """
        if self.central_node_type == "U":
            triple_iter: Generator[tuple[list[int], ...]] = (
                (p1, p2, p5)
                for p1 in self.s1
                for p2 in self.s2
                for p5 in self.s5
            )
        else:
            triple_iter = (
                (p1, p2, p3)
                for p1 in self.s1
                for p2, p3 in itertools.combinations_with_replacement(
                    self.s5, 2
                )
            )

        for tail_config in triple_iter:
            if self._check_config(tail_config):
                parts = [list(p) for p in tail_config]
                q = TRhoSigmaMerger.merge(
                    parts,
                    central_node_type=self.central_node_type,
                    ortho_global_form=self.ortho_global_form,
                    central_global_form=self.central_global_form,
                    central_discrete_theta=self.central_discrete_theta,
                )
                if q.is_scaled_affine():
                    continue
                if self.good_only and q.classify_quiver() != "Good":
                    continue
                q.generating_partitions = parts
                yield parts, q


class E7QuiverDatabase(StarQuiverDatabase):
    """Specialized generator for E_7-family star-shaped quivers."""

    def __init__(
        self,
        N: int,
        min_hb: int | None = None,
        max_hb: int | None = None,
        min_cb: int | None = None,
        max_cb: int | None = None,
        central_node_type: str = "U",
        as_quivers: bool = True,
        *,
        good_only: bool = True,
        unique: bool = True,
        ortho_global_form: OrthoGlobalFormSpec = None,
        central_global_form: str | None = None,
        central_discrete_theta: str | int | bool | None = None,
    ):
        """Initialize the E_7 star quiver database for central dimension `N`.

        For unitary hubs (`central_node_type="U"`), enforces `k = 3` tails with
        gauge leg lengths `(1, >= 3, >= 3)` generalizing `E_7^(1)`. For
        orthosymplectic hubs (`central_node_type != "U"`, such as `"SO_even"`,
        `"USp"`, `"SO_odd"`, or `"USp_prime"`), enforces `k = 3` tails with
        gauge leg lengths `(2, >= 4, >= 4)` matching the orthosymplectic `E_7`
        class-S family.

        Args:
            N (int): Defining dimension of the central gauge node.
            min_hb (int | None, optional): Minimum Higgs branch dimension.
                Defaults to `None`.
            max_hb (int | None, optional): Maximum Higgs branch dimension.
                Defaults to `None`.
            min_cb (int | None, optional): Minimum Coulomb branch dimension.
                Defaults to `None`.
            max_cb (int | None, optional): Maximum Coulomb branch dimension.
                Defaults to `None`.
            central_node_type (str, optional): Central gauge node type (`"U"`,
                `"SO_even"`, `"USp"`, `"SO_odd"`, `"USp_prime"`, or explicit
                group tokens such as `"Spin(8)"`). Defaults to `"U"`.
            as_quivers (bool, optional): If `True`, yields merged `Quiver`
                objects; if `False`, yields raw partition lists. Defaults to
                `True`.
            good_only (bool, optional): If `True`, retains only `"Good"` star
                quivers. Defaults to `True`.
            unique (bool, optional): If `True`, deduplicates collapsed single
                legs. Defaults to `True`.
            ortho_global_form (OrthoGlobalFormSpec, optional): Global group
                form forwarded to orthogonal gauge nodes of generated tails.
                Defaults to `None`.
            central_global_form (str | None, optional): Global group form for
                the central gauge node. Defaults to `None`.
            central_discrete_theta (str | int | bool | None, optional):
                Discrete theta angle (`"+"`, `"-"`, or `None`) for the central
                gauge node. Defaults to `None`.
        """
        super().__init__(
            N,
            k=3,
            min_hb=min_hb,
            max_hb=max_hb,
            min_cb=min_cb,
            max_cb=max_cb,
            central_node_type=central_node_type,
            as_quivers=as_quivers,
            good_only=good_only,
            unique=unique,
            ortho_global_form=ortho_global_form,
            central_global_form=central_global_form,
            central_discrete_theta=central_discrete_theta,
        )

        short_len = 1 if self.central_node_type == "U" else 2
        long_min = 3 if self.central_node_type == "U" else 4
        self.s1 = [
            p
            for p in self.partitions
            if self._leg_lengths[tuple(p)] == short_len
        ]
        self.s3 = [
            p
            for p in self.partitions
            if self._leg_lengths[tuple(p)] >= long_min
        ]

    def _iter_configs_and_quivers(
        self,
    ) -> Generator[tuple[list[list[int]], Quiver]]:
        """Yield admissible `(partition_config, merged_quiver)` for E_7 family.

        Yields:
            tuple[list[list[int]], Quiver]: Pair of E_7 tail partition list and
            merged `Quiver`.
        """
        for p1 in self.s1:
            for p2, p3 in itertools.combinations_with_replacement(self.s3, 2):
                tail_config = (p1, p2, p3)
                if self._check_config(tail_config):
                    parts = [list(p) for p in tail_config]
                    q = TRhoSigmaMerger.merge(
                        parts,
                        central_node_type=self.central_node_type,
                        ortho_global_form=self.ortho_global_form,
                        central_global_form=self.central_global_form,
                        central_discrete_theta=self.central_discrete_theta,
                    )
                    if q.is_scaled_affine():
                        continue
                    if self.good_only and q.classify_quiver() != "Good":
                        continue
                    q.generating_partitions = parts
                    yield parts, q


def star_quiver_database(
    N: int,
    k: int,
    min_hb: int | None = None,
    max_hb: int | None = None,
    min_cb: int | None = None,
    max_cb: int | None = None,
    central_node_type: str = "U",
    as_quivers: bool = True,
    *,
    good_only: bool = True,
    unique: bool = True,
    ortho_global_form: OrthoGlobalFormSpec = None,
    central_global_form: str | None = None,
    central_discrete_theta: str | int | bool | None = None,
) -> StarQuiverDatabase:
    """Create a filterable search database of `k`-tail star-shaped quivers.

    Args:
        N (int): Defining dimension of the central gauge node.
        k (int): Number of `T_rho[G]` tails glued to the central node.
        min_hb (int | None, optional): Minimum Higgs branch dimension. Defaults
            to `None`.
        max_hb (int | None, optional): Maximum Higgs branch dimension. Defaults
            to `None`.
        min_cb (int | None, optional): Minimum Coulomb branch dimension.
            Defaults to `None`.
        max_cb (int | None, optional): Maximum Coulomb branch dimension.
            Defaults to `None`.
        central_node_type (str, optional): Central gauge node type (`"U"`,
            `"SO_even"`, `"USp"`, `"SO_odd"`, `"USp_prime"`, or explicit group
            tokens such as `"Spin(8)"`). Defaults to `"U"`.
        as_quivers (bool, optional): If `True`, yields merged `Quiver` objects;
            if `False`, yields raw partition lists. Defaults to `True`.
        good_only (bool, optional): If `True`, retains only `"Good"` star
            quivers (`e_i >= 0` on all gauge nodes). Defaults to `True`.
        unique (bool, optional): If `True`, deduplicates collapsed single legs.
            Defaults to `True`.
        ortho_global_form (OrthoGlobalFormSpec, optional): Global group form
            forwarded to orthogonal gauge nodes of generated tails. Defaults to
            `None`.
        central_global_form (str | None, optional): Global group form for the
            central gauge node. Defaults to `None`.
        central_discrete_theta (str | int | bool | None, optional): Discrete
            theta angle (`"+"`, `"-"`, or `None`) for the central gauge node.
            Defaults to `None`.

    Returns:
        StarQuiverDatabase: Iterable and sliceable star-quiver search database.
    """
    return StarQuiverDatabase(
        N=N,
        k=k,
        min_hb=min_hb,
        max_hb=max_hb,
        min_cb=min_cb,
        max_cb=max_cb,
        central_node_type=central_node_type,
        as_quivers=as_quivers,
        good_only=good_only,
        unique=unique,
        ortho_global_form=ortho_global_form,
        central_global_form=central_global_form,
        central_discrete_theta=central_discrete_theta,
    )


def e7_quiver_database(
    N: int,
    min_hb: int | None = None,
    max_hb: int | None = None,
    min_cb: int | None = None,
    max_cb: int | None = None,
    central_node_type: str = "U",
    as_quivers: bool = True,
    *,
    good_only: bool = True,
    unique: bool = True,
    ortho_global_form: OrthoGlobalFormSpec = None,
    central_global_form: str | None = None,
    central_discrete_theta: str | int | bool | None = None,
) -> E7QuiverDatabase:
    """Create a filterable search database of E_7-family star-shaped quivers.

    Args:
        N (int): Defining dimension of the central gauge node.
        min_hb (int | None, optional): Minimum Higgs branch dimension. Defaults
            to `None`.
        max_hb (int | None, optional): Maximum Higgs branch dimension. Defaults
            to `None`.
        min_cb (int | None, optional): Minimum Coulomb branch dimension.
            Defaults to `None`.
        max_cb (int | None, optional): Maximum Coulomb branch dimension.
            Defaults to `None`.
        central_node_type (str, optional): Central gauge node type (`"U"`,
            `"SO_even"`, `"USp"`, `"SO_odd"`, `"USp_prime"`, or explicit group
            tokens such as `"Spin(8)"`). Defaults to `"U"`.
        as_quivers (bool, optional): If `True`, yields merged `Quiver` objects;
            if `False`, yields raw partition lists. Defaults to `True`.
        good_only (bool, optional): If `True`, retains only `"Good"` star
            quivers. Defaults to `True`.
        unique (bool, optional): If `True`, deduplicates collapsed single legs.
            Defaults to `True`.
        ortho_global_form (OrthoGlobalFormSpec, optional): Global group form
            forwarded to orthogonal gauge nodes of generated tails. Defaults to
            `None`.
        central_global_form (str | None, optional): Global group form for the
            central gauge node. Defaults to `None`.
        central_discrete_theta (str | int | bool | None, optional): Discrete
            theta angle (`"+"`, `"-"`, or `None`) for the central gauge node.
            Defaults to `None`.

    Returns:
        E7QuiverDatabase: Iterable and sliceable E_7 star-quiver database.
    """
    return E7QuiverDatabase(
        N=N,
        min_hb=min_hb,
        max_hb=max_hb,
        min_cb=min_cb,
        max_cb=max_cb,
        central_node_type=central_node_type,
        as_quivers=as_quivers,
        good_only=good_only,
        unique=unique,
        ortho_global_form=ortho_global_form,
        central_global_form=central_global_form,
        central_discrete_theta=central_discrete_theta,
    )


def e8_quiver_database(
    N: int,
    min_hb: int | None = None,
    max_hb: int | None = None,
    min_cb: int | None = None,
    max_cb: int | None = None,
    central_node_type: str = "U",
    as_quivers: bool = True,
    *,
    good_only: bool = True,
    unique: bool = True,
    ortho_global_form: OrthoGlobalFormSpec = None,
    central_global_form: str | None = None,
    central_discrete_theta: str | int | bool | None = None,
) -> E8QuiverDatabase:
    """Create a filterable search database of E_8-family star-shaped quivers.

    Args:
        N (int): Defining dimension of the central gauge node.
        min_hb (int | None, optional): Minimum Higgs branch dimension. Defaults
            to `None`.
        max_hb (int | None, optional): Maximum Higgs branch dimension. Defaults
            to `None`.
        min_cb (int | None, optional): Minimum Coulomb branch dimension.
            Defaults to `None`.
        max_cb (int | None, optional): Maximum Coulomb branch dimension.
            Defaults to `None`.
        central_node_type (str, optional): Central gauge node type (`"U"`,
            `"SO_even"`, `"USp"`, `"SO_odd"`, `"USp_prime"`, or explicit group
            tokens such as `"Spin(8)"`). Defaults to `"U"`.
        as_quivers (bool, optional): If `True`, yields merged `Quiver` objects;
            if `False`, yields raw partition lists. Defaults to `True`.
        good_only (bool, optional): If `True`, retains only `"Good"` star
            quivers. Defaults to `True`.
        unique (bool, optional): If `True`, deduplicates collapsed single legs.
            Defaults to `True`.
        ortho_global_form (OrthoGlobalFormSpec, optional): Global group form
            forwarded to orthogonal gauge nodes of generated tails. Defaults to
            `None`.
        central_global_form (str | None, optional): Global group form for the
            central gauge node. Defaults to `None`.
        central_discrete_theta (str | int | bool | None, optional): Discrete
            theta angle (`"+"`, `"-"`, or `None`) for the central gauge node.
            Defaults to `None`.

    Returns:
        E8QuiverDatabase: Iterable and sliceable E_8 star-quiver database.
    """
    return E8QuiverDatabase(
        N=N,
        min_hb=min_hb,
        max_hb=max_hb,
        min_cb=min_cb,
        max_cb=max_cb,
        central_node_type=central_node_type,
        as_quivers=as_quivers,
        good_only=good_only,
        unique=unique,
        ortho_global_form=ortho_global_form,
        central_global_form=central_global_form,
        central_discrete_theta=central_discrete_theta,
    )
