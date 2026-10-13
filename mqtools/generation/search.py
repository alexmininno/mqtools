r"""Combinatorial search and database generation for star and partition quivers.

Enumerates admissible nilpotent orbit partition configurations to build
structured databases of 3d N=4 star-shaped magnetic quivers.
"""

import itertools
from collections.abc import Generator

# Clean imports from new structure
from .merging import TRhoSigmaMerger


def get_partitions(n: int, ptype: str = "A") -> list[list[int]]:
    """Generates integer partitions of n subject to constraints based on ptype.

    Args:
        n (int): Integer to partition.
        ptype (str): Partition constraint type:
            - "A": All integer partitions of n (for SU(N)).
            - "B": Partitions of n (n=2N+1) where even parts have even
              multiplicity (for SO(2N+1)).
            - "C": Partitions of n (n=2N) where odd parts have even
              multiplicity (for USp(2N)).
            - "D": Partitions of n (n=2N) where even parts have even
              multiplicity (for SO(2N)).
            Defaults to "A".

    Returns:
        list[list[int]]: Admissible integer partitions.
    """
    partitions = []

    def accel_asc(n):
        a = [0 for i in range(n + 1)]
        k = 1
        y = n - 1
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

    # Convert generator to list of lists, sort descending for standard form
    for p in accel_asc(n):
        partitions.append(sorted(p, reverse=True))

    valid_partitions = []
    for p in partitions:
        if ptype == "A":
            valid_partitions.append(p)
        elif ptype in ["B", "D"]:
            counts = {}
            for x in p:
                counts[x] = counts.get(x, 0) + 1
            if all(counts[x] % 2 == 0 for x in counts if x % 2 == 0):
                valid_partitions.append(p)
        elif ptype == "C":
            counts = {}
            for x in p:
                counts[x] = counts.get(x, 0) + 1
            if all(counts[x] % 2 == 0 for x in counts if x % 2 != 0):
                valid_partitions.append(p)

    return valid_partitions


class StarQuiverDatabase:
    """Generator for creating databases of star-shaped quivers.

    A star-shaped quiver consists of a central U(N) gauge node with `k`
    T_rho(SU(N)) tails attached. This class generates configurations that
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
    ):
        """Initialize the database iterator for star-shaped quivers.

        Args:
            N (int): Rank of the central node.
            k (int): Number of T[SU(N)] tails to attach.
            min_hb (int, optional): Minimum Higgs Branch dimension
                (inclusive).
            max_hb (int, optional): Maximum Higgs Branch dimension
                (inclusive).
            min_cb (int, optional): Minimum Coulomb Branch dimension
                (inclusive).
            max_cb (int, optional): Maximum Coulomb Branch dimension
                (inclusive).
            central_node_type (str, optional): Lie algebra type of the central
                gauge node ("U", "SO_even", "USp", or "SO_odd"). Defaults
                to "U".
        """
        self.N = N
        self.k = k
        self.min_hb = min_hb
        self.max_hb = max_hb
        self.min_cb = min_cb
        self.max_cb = max_cb
        self.central_node_type = central_node_type

        if central_node_type == "SO_even":
            ptype = "D"
        elif central_node_type == "USp":
            ptype = "C"
        elif central_node_type == "SO_odd":
            ptype = "B"
        else:
            ptype = "A"

        self.partitions = get_partitions(N, ptype=ptype)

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
            dim_H_contrib = 0.0
            for u, v, data in q.graph.edges(data=True):
                if u != v:
                    w = data.get("weight", 1)
                    node_u = q.graph.nodes[u]["data"]
                    node_v = q.graph.nodes[v]["data"]
                    e_u = getattr(node_u, "epsilon", 0)
                    e_v = getattr(node_v, "epsilon", 0)
                    dim_H_contrib += (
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
                    A_ii = (
                        q.graph.edges[i, i].get("weight", 1)
                        if q.graph.has_edge(i, i)
                        else 0
                    )
                    e_i = getattr(node, "epsilon", 0)
                    s_i = 1 if node.algebra == "USp" else -1
                    dim_H_contrib += (
                        (A_ii - 1) * node.rank * (2 * node.rank + s_i + 2 * e_i)
                    )

            hb_contrib = int(dim_H_contrib)

        # 3. CB Contrib
        cb_contrib = sum(
            n.rank for i, n in enumerate(q.nodes) if not n.is_flavor and i != 0
        )

        return excess_contrib, hb_contrib, cb_contrib

    def _check_config(self, tail_config: tuple[list[int], ...]) -> bool:
        """Checks if a configuration satisfies all constraints."""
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
                central_N = self.N // 2
                e_i = 1 if self.central_node_type == "SO_odd" else 0
                s_i = 1 if self.central_node_type == "USp" else -1
                hb_val = total_hb_contrib - central_N * (
                    2 * central_N + s_i + 2 * e_i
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

    def __iter__(self) -> Generator[list[list[int]]]:
        """Iterates over all 'Good' star-shaped configurations.

        Yields:
            List[List[int]]: A list of k partitions (rhos) forming a good
                              quiver.
        """
        # Iterate over all combinations of k partitions with replacement
        for tail_config in itertools.combinations_with_replacement(
            self.partitions, self.k
        ):
            if self._check_config(tail_config):
                # Additional check for scaled affine
                # Construct the quiver to check its shape/ranks
                try:
                    q = TRhoSigmaMerger.merge(
                        list(tail_config),
                        central_node_type=self.central_node_type,
                    )
                    if q.is_scaled_affine():
                        continue
                except (
                    ValueError,
                    KeyError,
                    IndexError,
                    TypeError,
                    AttributeError,
                ) as e:
                    # If merging fails (shouldn't if check_config passed),
                    # ignore but log it
                    print(
                        f"Warning: Failed to merge TSUs for "
                        f"tail_config {tail_config}: {e}"
                    )

                yield list(tail_config)

    def count(self) -> int:
        """Returns the total number of Good quivers in this database."""
        return sum(1 for _ in self)

    def to_list(self) -> list[list[list[int]]]:
        """Materializes the database into a list of configurations."""
        return list(self)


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
        """
        super().__init__(
            N,
            k=3,
            min_hb=min_hb,
            max_hb=max_hb,
            min_cb=min_cb,
            max_cb=max_cb,
            central_node_type=central_node_type,
        )

        # Filter partitions
        self.s1 = [p for p in self.partitions if len(p) == 2]
        self.s2 = [p for p in self.partitions if len(p) == 3]
        self.s5 = [p for p in self.partitions if len(p) >= 6]

    def __iter__(self) -> Generator[list[list[int]]]:
        """Yield admissible partition configurations for E8 star quivers."""
        # Iterate over product of sets
        for p1 in self.s1:
            for p2 in self.s2:
                for p5 in self.s5:
                    tail_config = (p1, p2, p5)
                    if self._check_config(tail_config):
                        # Additional check for scaled affine
                        try:
                            q = TRhoSigmaMerger.merge(
                                list(tail_config),
                                central_node_type=self.central_node_type,
                            )
                            if q.is_scaled_affine():
                                continue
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

                        yield list(tail_config)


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
        """
        super().__init__(
            N,
            k=3,
            min_hb=min_hb,
            max_hb=max_hb,
            min_cb=min_cb,
            max_cb=max_cb,
            central_node_type=central_node_type,
        )

        self.s1 = [p for p in self.partitions if len(p) == 2]
        self.s3 = [p for p in self.partitions if len(p) >= 4]

    def __iter__(self) -> Generator[list[list[int]]]:
        """Yield admissible partition configurations for E7 star quivers."""
        # Iterate p1 in s1
        for p1 in self.s1:
            # Iterate (p2, p3) in combinations_with_replacement(s3, 2)
            for p2, p3 in itertools.combinations_with_replacement(self.s3, 2):
                tail_config = (p1, p2, p3)
                if self._check_config(tail_config):
                    # Additional check for scaled affine
                    try:
                        q = TRhoSigmaMerger.merge(
                            list(tail_config),
                            central_node_type=self.central_node_type,
                        )
                        if q.is_scaled_affine():
                            continue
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

                    yield list(tail_config)
