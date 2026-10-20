r"""Disk-backed queue data structures for memory-constrained search.

Provides persistent file-based queues for large-scale graph exploration and
quiver deformation state-space traversals.
"""

from __future__ import annotations

import os
import pickle
from typing import Any


class DiskQueue:
    """A disk-based queue implementation for large-scale BFS.

    It manages two files:
    1. 'current' file: read-only, contains items for the current layer.
    2. 'next' file: write-only, accumulating items for the next layer.
    """

    def __init__(
        self,
        directory: str,
        N: int | None = None,
        hb: int = 0,
        *,
        n_val: int | None = None,
    ) -> None:
        """Initializes the disk queue for BFS over quiver topologies.

        Args:
            directory (str): Path where layer files are stored.
            N (int | None, optional): Node count parameterizing the search
                stratum.
            hb (int, optional): Higgs branch dimension indexing the search
                slice. Defaults to `0`.
            n_val (int | None, optional): Alias for `N`.

        Raises:
            ValueError: If neither `N` nor `n_val` is specified.
        """
        if N is None:
            if n_val is None:
                raise ValueError(
                    "DiskQueue requires either 'N' or 'n_val' to be specified."
                )
            N = n_val
        self.directory = directory
        self.N = N
        self.hb = hb

        # Ensure directory exists
        os.makedirs(self.directory, exist_ok=True)

        # File paths
        self.current_file_path = os.path.join(
            self.directory, f"queue_current_n{N}_hb{hb}.pkl"
        )
        self.next_file_path = os.path.join(
            self.directory, f"queue_next_n{N}_hb{hb}.pkl"
        )

        # File handles
        self.current_file = None
        self.next_file = None

        # State
        self.current_count = 0  # Items remaining in current file
        self.next_count = 0  # Items written to next file

        # Open 'next' file for writing initially (to add seeds).
        # Long-lived stream managed by the DiskQueue context lifecycle.
        self.next_file = open(self.next_file_path, "wb")  # noqa: SIM115

    @property
    def n_val(self) -> int:
        """Compatibility property for legacy n_val attribute.

        Returns:
            int: Node count parameter `N`.
        """
        return self.N

    def enqueue(self, item: Any) -> None:
        """Add an item to the 'next' layer queue.

        Args:
            item (Any): Picklable quiver or state object to enqueue.
        """
        if self.next_file is None:
            # Reopen stream in append mode across incremental enqueue calls.
            self.next_file = open(self.next_file_path, "ab")  # noqa: SIM115

        pickle.dump(item, self.next_file)
        self.next_count += 1

    def fetch_batch(self, batch_size: int) -> list[Any]:
        """Fetch a batch of items from the 'current' layer queue.

        Returns fewer than batch_size if end of file is reached.

        Args:
            batch_size (int): Maximum number of items to read.

        Returns:
            list[Any]: Deserialized items from the current layer.
        """
        if self.current_file is None:
            return []

        batch = []
        try:
            for _ in range(batch_size):
                item = pickle.load(self.current_file)
                batch.append(item)
        except EOFError:
            # End of current layer
            pass

        self.current_count -= len(batch)
        return batch

    def swap_layers(self) -> bool:
        """Rotate the queues.

        - Close current and next files.
        - Delete old current file.
        - Rename next file to current file.
        - Open new next file for writing.

        Returns:
            True if the new current file has items, False if BFS is complete.
        """
        # 1. Close files
        if self.current_file:
            self.current_file.close()
            self.current_file = None

        if self.next_file:
            self.next_file.close()
            self.next_file = None

        # 2. Check if we have any items for the next layer
        if self.next_count == 0:
            # cleanup will be called by caller or at end
            return False

        # 3. Rotate files
        if os.path.exists(self.current_file_path):
            os.remove(self.current_file_path)

        if os.path.exists(self.next_file_path):
            os.rename(self.next_file_path, self.current_file_path)

        # 4. Open new handles.
        # Long-lived read stream maintaining cursor across batch fetches.
        self.current_file = open(self.current_file_path, "rb")  # noqa: SIM115
        # Next file will be opened on first enqueue to avoid empty file
        # creation if not needed immediately.

        # 5. Update counts
        self.current_count = self.next_count
        self.next_count = 0

        return True

    def cleanup(self) -> None:
        """Remove all temporary queue files."""
        if self.current_file:
            self.current_file.close()
        if self.next_file:
            self.next_file.close()

        if os.path.exists(self.current_file_path):
            os.remove(self.current_file_path)
        if os.path.exists(self.next_file_path):
            os.remove(self.next_file_path)

    def __len__(self) -> int:
        """Return total items pending (current + next).

        Returns:
            int: Total items pending across current and next layers.
        """
        return self.current_count + self.next_count

    def __repr__(self) -> str:
        """Return a summary string of the disk queue state.

        Returns:
            str: Summary string of the disk queue state.
        """
        return (
            f"DiskQueue(directory={self.directory!r}, N={self.N}, "
            f"hb={self.hb}, pending={len(self)})"
        )

    def __enter__(self) -> DiskQueue:
        """Enter context manager, returning the disk queue instance.

        Returns:
            DiskQueue: The active disk queue instance.
        """
        return self

    def __exit__(
        self, exc_type: Any, exc_val: Any, exc_tb: Any
    ) -> None:
        """Exit context manager and clean up disk queue storage.

        Args:
            exc_type (Any): Exception class if raised within the context.
            exc_val (Any): Exception instance if raised within the context.
            exc_tb (Any): Traceback object if raised within the context.
        """
        self.cleanup()
