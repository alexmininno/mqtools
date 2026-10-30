"""Combinatorial search and database generation for star and partition quivers.

Enumerates admissible nilpotent orbit partition configurations to build
structured databases of 3d N=4 star-shaped magnetic quivers.
"""

import itertools
import re
from collections.abc import Generator

from ..quiver import Quiver
from .merging import TRhoSigmaMerger, _normalize_central_node_type
from .t_rho_sigma import is_partition


def _resolve_partitions_spec(n: int | str, algebra: str) -> tuple[int, str]:
    """Resolve `(n, algebra)` when `n` may be a group or Cartan string.

    Args:
        n (int | str): Integer size to partition, or group/Cartan label such
            as `"SU(4)"`, `"SO(6)"`, `"USp(4)"`, `"B2"`, or `"D4"`.
        algebra (str): Classical partition constraint family.

    Returns:
        tuple[int, str]: Resolved `(target_n, family_code)` pair.

    Raises:
        ValueError: If a string specification cannot be parsed into a valid
            classical partition target.
    """
    if isinstance(n, int) and not isinstance(n, bool):
        return n, algebra
    if not isinstance(n, str):
        raise ValueError(
            f"Expected integer n or classical group/Cartan string, got {n!r}."
        )

    compact = re.sub(r"[\s_]+", "", n).upper()
    m_su = re.match(r"^(?:SU|SL)\((\d+)\)$", compact)
    if m_su:
        return int(m_su.group(1)), "A"
    m_so = re.match(r"^S?O\((\d+)\)$", compact)
    if m_so:
        val = int(m_so.group(1))
        return val, ("B" if val % 2 == 1 else "D")
    m_sp = re.match(
        r"^(?:USP|SP)(?:PRIME|')?\((\d+)\)$",
        compact,
    )
    if m_sp:
        val = int(m_sp.group(1))
        if val % 2 != 0:
            raise ValueError(
                f"Symplectic group {n!r} requires an even dimension 2N."
            )
        return val, "C"
    m_cartan = re.match(r"^([ABCD])(\d+)$", compact)
    if m_cartan:
        fam, rk = m_cartan.group(1), int(m_cartan.group(2))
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
    ):
        """Initialize the database iterator for star-shaped quivers.

        Args:
            N (int): Dimension `N` of the central gauge group (`U(N)`,
                `SO(2n)` with `N = 2n`, `USp(2n)` with `N = 2n`, or `SO(2n+1)`
                with `N = 2n+1`).
            k (int): Number of `T_rho[G]` tails to attach.
            min_hb (int, optional): Minimum Higgs Branch dimension
                (inclusive).
            max_hb (int, optional): Maximum Higgs Branch dimension
                (inclusive).
            min_cb (int, optional): Minimum Coulomb Branch dimension
                (inclusive).
            max_cb (int, optional): Maximum Coulomb Branch dimension
                (inclusive).
            central_node_type (str, optional): Lie algebra type of the central
                gauge node (`"U"`, `"SO_even"`, `"USp"`, `"SO_odd"`, or
                `"USp_prime"`). Defaults to `"U"`.
            as_quivers (bool, optional): If `True`, iterating over the database
                yields merged `Quiver` instances (with `.generating_partitions`
                attached). If `False`, yields raw partition lists
                `list[list[int]]`. Defaults to `True`.
        """
        central_node_type = _normalize_central_node_type(central_node_type)
        self.N = N
        self.k = k
        self.min_hb = min_hb
        self.max_hb = max_hb
        self.min_cb = min_cb
        self.max_cb = max_cb
        self.central_node_type = central_node_type
        self.as_quivers = as_quivers

        if central_node_type == "SO_even":
            algebra = "D"
            part_n = N
        elif central_node_type == "USp":
            algebra = "B"
            part_n = N + 1
        elif central_node_type == "SO_odd":
            algebra = "C"
            part_n = N - 1
        elif central_node_type == "USp_prime":
            algebra = "C"
            part_n = N
        else:
            algebra = "A"
            part_n = N

        self.partitions = get_partitions(part_n, algebra=algebra)

        # Pre-calculate metrics for each partition
        # Stores (excess_contrib, hb_contrib, cb_contrib)
        self._metrics_cache = {}
        for _idx, rho in enumerate(self.partitions):
            self._metrics_cache[tuple(rho)] = self._calculate_metrics(rho)

    def _calculate_metrics(self, rho: list[int]) -> tuple[int, int, int]:
        """Calculates contributions of a tail T_rho[G] to central invariants.

        Computes Excess, HB, and CB contributions.

        Args:
            rho (list[int]): Partition defining the tail.

        Returns:
            tuple[int, int, int]: Tuple of (excess_contrib, hb_contrib,
                cb_contrib).

        Raises:
            ValueError: If `TRhoSigmaMerger.merge` fails with an error
                other than an ungaugeable tail.
        """
        try:
            q = TRhoSigmaMerger.merge(
                [rho], central_node_type=self.central_node_type
            )
        except ValueError as e:
            if "Cannot gauge" in str(e):
                return 0, 0, 0
            raise
        # 1. Excess Contrib
        excess_contrib = 0
        for neighbor in q.graph.neighbors(0):
            w = q.graph.edges[0, neighbor].get("weight", 1)
            neighbor_node = q.graph.nodes[neighbor]["data"]
            excess_contrib += w * getattr(
                neighbor_node, "N", neighbor_node.rank
            )

        # 2. HB Contrib
        is_orthosymplectic = any(
            node.algebra in ("SO", "USp") for node in q.nodes
        )

        if not is_orthosymplectic:
            # Unitary
            nv_tail = sum(
                node.rank**2
                for i, node in enumerate(q.nodes)
                if not node.is_flavor and i != 0
            )
            nh_tail = sum(
                q.graph.nodes[u]["data"].rank
                * q.graph.nodes[v]["data"].rank
                * data.get("weight", 1)
                for u, v, data in q.graph.edges(data=True)
            )
            hb_contrib = nh_tail - nv_tail
        else:
            dim_h_contrib = 0.0
            for u, v, data in q.graph.edges(data=True):
                if u != v:
                    w = data.get("weight", 1)
                    node_u = q.graph.nodes[u]["data"]
                    node_v = q.graph.nodes[v]["data"]
                    e_u = getattr(node_u, "epsilon", 0)
                    e_v = getattr(node_v, "epsilon", 0)
                    dim_h_contrib += (
                        0.5
                        * w
                        * (2 * node_u.rank + e_u)
                        * (2 * node_v.rank + e_v)
                    )

            for i, node_data in q.graph.nodes(data=True):
                if i == 0:
                    continue
                node = node_data["data"]
                if not node.is_flavor:
                    a_ii = (
                        q.graph.edges[i, i].get("weight", 1)
                        if q.graph.has_edge(i, i)
                        else 0
                    )
                    e_i = getattr(node, "epsilon", 0)
                    s_i = 1 if node.algebra == "USp" else -1
                    dim_h_contrib += (
                        (a_ii - 1) * node.rank * (2 * node.rank + s_i + 2 * e_i)
                    )

            hb_contrib = int(dim_h_contrib)

        # 3. CB Contrib
        cb_contrib = sum(
            n.rank for i, n in enumerate(q.nodes) if not n.is_flavor and i != 0
        )

        return excess_contrib, hb_contrib, cb_contrib

    def _check_config(self, tail_config: tuple[list[int], ...]) -> bool:
        """Check whether a tail configuration satisfies balance and bounds.

        Args:
            tail_config (tuple[list[int], ...]): Tuple of `k` tail partitions.

        Returns:
            bool: True if the central node has non-negative balance and the
            Higgs and Coulomb branch dimensions satisfy the configured bounds.
        """
        total_excess_contrib = 0
        total_hb_contrib = 0
        total_cb_contrib = 0

        for rho in tail_config:
            e, h, c = self._metrics_cache[tuple(rho)]
            total_excess_contrib += e
            total_hb_contrib += h
            total_cb_contrib += c

        # Excess >= 0
        if self.central_node_type == "U":
            excess = total_excess_contrib - 2 * self.N
        elif self.central_node_type == "SO_even":
            excess = total_excess_contrib - self.N + 1
        elif self.central_node_type == "USp":
            excess = total_excess_contrib - self.N - 1
        elif self.central_node_type == "SO_odd":
            excess = total_excess_contrib - self.N + 1
        else:
            excess = 0

        if excess < 0:
            return False

        # Check HB
        if self.min_hb is not None or self.max_hb is not None:
            if self.central_node_type == "U":
                hb_val = total_hb_contrib - (self.N**2) + 1
            else:
                central_n = self.N // 2
                e_i = 1 if self.central_node_type == "SO_odd" else 0
                s_i = 1 if self.central_node_type == "USp" else -1
                hb_val = total_hb_contrib - central_n * (
                    2 * central_n + s_i + 2 * e_i
                )

            if self.min_hb is not None and hb_val < self.min_hb:
                return False
            if self.max_hb is not None and hb_val > self.max_hb:
                return False

        # Check CB
        if self.min_cb is not None or self.max_cb is not None:
            if self.central_node_type == "U":
                cb_val = self.N + total_cb_contrib - 1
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
                try:
                    parts = [list(p) for p in tail_config]
                    q = TRhoSigmaMerger.merge(
                        parts,
                        central_node_type=self.central_node_type,
                    )
                    if q.is_scaled_affine():
                        continue
                    q.generating_partitions = parts
                    yield parts, q
                except (
                    ValueError,
                    KeyError,
                    IndexError,
                    TypeError,
                    AttributeError,
                ) as e:
                    print(
                        f"Warning: Failed to merge TSUs for "
                        f"tail_config {tail_config}: {e}"
                    )

    def iter_partitions(self) -> Generator[list[list[int]]]:
        """Yield raw partition configurations `list[list[int]]`.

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
        """Yield merged `Quiver` instances (with `.generating_partitions`).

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
        """Iterate over all 'Good' star-shaped quivers (or partition configs).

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
        """Return the total number of Good quivers in this database.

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
    """Specialized generator for E8-type star-shaped quivers."""

    def __init__(
        self,
        N: int,
        min_hb: int | None = None,
        max_hb: int | None = None,
        min_cb: int | None = None,
        max_cb: int | None = None,
        central_node_type: str = "U",
        as_quivers: bool = True,
    ):
        """Initialize the E8 Quiver Database for a central rank N.

        E8 constraints:
        - Exactly k = 3 tails.
        - Tail 1: Partition length 1 (rho size 2).
        - Tail 2: Partition length 2 (rho size 3).
        - Tail 3: Partition length >= 5 (rho size >= 6).

        Args:
            N (int): Rank of the central node.
            min_hb (int, optional): Minimum Higgs Branch dimension.
            max_hb (int, optional): Maximum Higgs Branch dimension.
            min_cb (int, optional): Minimum Coulomb Branch dimension.
            max_cb (int, optional): Maximum Coulomb Branch dimension.
            central_node_type (str, optional): Lie algebra type of the central
                gauge node ("U", "SO_even", "USp", or "SO_odd"). Defaults
                to "U".
            as_quivers (bool, optional): If `True`, yields merged `Quiver`
                objects; if `False`, yields raw partition lists. Defaults to
                `True`.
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
        )

        # Filter partitions
        self.s1 = [p for p in self.partitions if len(p) == 2]
        self.s2 = [p for p in self.partitions if len(p) == 3]
        self.s5 = [p for p in self.partitions if len(p) >= 6]

    def _iter_configs_and_quivers(
        self,
    ) -> Generator[tuple[list[list[int]], Quiver]]:
        """Yield admissible `(partition_config, merged_quiver)` for E8.

        Yields:
            tuple[list[list[int]], Quiver]: Pair of E8 tail partition list and
            merged `Quiver`.
        """
        for p1 in self.s1:
            for p2 in self.s2:
                for p5 in self.s5:
                    tail_config = (p1, p2, p5)
                    if self._check_config(tail_config):
                        try:
                            parts = [list(p) for p in tail_config]
                            q = TRhoSigmaMerger.merge(
                                parts,
                                central_node_type=self.central_node_type,
                            )
                            if q.is_scaled_affine():
                                continue
                            q.generating_partitions = parts
                            yield parts, q
                        except (
                            ValueError,
                            KeyError,
                            IndexError,
                            TypeError,
                            AttributeError,
                        ) as e:
                            print(
                                f"Warning: Failed to merge TSUs for "
                                f"tail_config {tail_config}: {e}"
                            )


class E7QuiverDatabase(StarQuiverDatabase):
    """Specialized generator for E7-type star-shaped quivers."""

    def __init__(
        self,
        N: int,
        min_hb: int | None = None,
        max_hb: int | None = None,
        min_cb: int | None = None,
        max_cb: int | None = None,
        central_node_type: str = "U",
        as_quivers: bool = True,
    ):
        """Initialize the E7 Quiver Database for a central rank N.

        E7 constraints:
        - Exactly k = 3 tails.
        - Tail 1: Partition length 1 (rho size 2).
        - Tail 2: Partition length >= 3 (rho size >= 4).
        - Tail 3: Partition length >= 3 (rho size >= 4).

        Args:
            N (int): Rank of the central node.
            min_hb (int, optional): Minimum Higgs Branch dimension.
            max_hb (int, optional): Maximum Higgs Branch dimension.
            min_cb (int, optional): Minimum Coulomb Branch dimension.
            max_cb (int, optional): Maximum Coulomb Branch dimension.
            central_node_type (str, optional): Lie algebra type of the central
                gauge node ("U", "SO_even", "USp", or "SO_odd"). Defaults
                to "U".
            as_quivers (bool, optional): If `True`, yields merged `Quiver`
                objects; if `False`, yields raw partition lists. Defaults to
                `True`.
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
        )

        self.s1 = [p for p in self.partitions if len(p) == 2]
        self.s3 = [p for p in self.partitions if len(p) >= 4]

    def _iter_configs_and_quivers(
        self,
    ) -> Generator[tuple[list[list[int]], Quiver]]:
        """Yield admissible `(partition_config, merged_quiver)` for E7.

        Yields:
            tuple[list[list[int]], Quiver]: Pair of E7 tail partition list and
            merged `Quiver`.
        """
        for p1 in self.s1:
            for p2, p3 in itertools.combinations_with_replacement(self.s3, 2):
                tail_config = (p1, p2, p3)
                if self._check_config(tail_config):
                    try:
                        parts = [list(p) for p in tail_config]
                        q = TRhoSigmaMerger.merge(
                            parts,
                            central_node_type=self.central_node_type,
                        )
                        if q.is_scaled_affine():
                            continue
                        q.generating_partitions = parts
                        yield parts, q
                    except (
                        ValueError,
                        KeyError,
                        IndexError,
                        TypeError,
                        AttributeError,
                    ) as e:
                        print(
                            f"Warning: Failed to merge TSUs for "
                            f"tail_config {tail_config}: {e}"
                        )
