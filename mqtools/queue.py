"""Disk-backed queue data structures for memory-constrained search.

Provides persistent file-based queues for large-scale graph exploration and
quiver deformation state-space traversals.
"""

from __future__ import annotations

import os
import pickle
import shutil
import tempfile
import weakref
from pathlib import Path
from typing import Any


def _cleanup_temp_dir(directory: str) -> None:
    """Remove a self-managed temporary queue directory if it still exists.

    Args:
        directory (str): Filesystem path to the temporary directory.
    """
    if os.path.isdir(directory):
        shutil.rmtree(directory, ignore_errors=True)


class DiskQueue:
    """Out-of-core two-layer disk queue for breadth-first quiver searches.

    Manages two serialized stream files per `(N, hb)` search stratum:
    1. `current` file: read-only frontier consumed in batches via
       `fetch_batch`.
    2. `next` file: append-only buffer populated via `enqueue` and rotated
       into `current` via `swap_layers`.
    """

    def __init__(
        self,
        directory: str | None = None,
        N: int | None = None,
        hb: int = 0,
        *,
        n_val: int | None = None,
    ) -> None:
        """Initialize the disk queue for BFS over quiver topologies.

        Args:
            directory (str | None, optional): Directory path where layer files
                are stored. When `None`, allocates a self-managed temporary
                directory that is automatically removed by `cleanup()` or on
                context-manager exit. Defaults to `None`.
            N (int | None, optional): Node-count or central-rank label
                indexing the queue filenames. Defaults to `0` when neither `N`
                nor `n_val` is provided.
            hb (int, optional): Higgs branch dimension indexing the search
                slice. Defaults to `0`.
            n_val (int | None, optional): Legacy alias for `N`.
        """
        if N is None:
            N = 0 if n_val is None else n_val

        if directory is None:
            self.directory = tempfile.mkdtemp(prefix="mqtools_queue_")
            self._owns_temp_dir = True
        else:
            self.directory = directory
            self._owns_temp_dir = False
            os.makedirs(self.directory, exist_ok=True)

        self.N = N
        self.hb = hb

        self.current_file_path = os.path.join(
            self.directory, f"queue_current_n{N}_hb{hb}.pkl"
        )
        self.next_file_path = os.path.join(
            self.directory, f"queue_next_n{N}_hb{hb}.pkl"
        )

        self._write_buf: list[Any] = []
        self._read_offset: int = 0
        self._has_current: bool = False
        self._owner_pid: int = os.getpid()
        Path(self.next_file_path).write_bytes(b"")

        self.current_count = 0
        self.next_count = 0
        self._finalizer: weakref.finalize[..., Any] | None = (
            weakref.finalize(self, _cleanup_temp_dir, self.directory)
            if self._owns_temp_dir
            else None
        )

    def _flush_next(self) -> None:
        """Flush buffered `next`-layer items to `self.next_file_path`."""
        if not self._write_buf:
            return
        payload = b"".join(
            pickle.dumps(obj, protocol=pickle.HIGHEST_PROTOCOL)
            for obj in self._write_buf
        )
        os.makedirs(self.directory, exist_ok=True)
        with Path(self.next_file_path).open("ab") as fh:
            fh.write(payload)
        self._write_buf.clear()

    @property
    def n_val(self) -> int:
        """Compatibility property returning `self.N`.

        Returns:
            int: Stratum index `N`.
        """
        return self.N

    def path_for(self, filename: str) -> str:
        """Join `filename` onto `self.directory` for co-located artifacts.

        Args:
            filename (str): Relative file name to place inside the queue
                workspace directory.

        Returns:
            str: Full filesystem path inside `self.directory`.
        """
        return os.path.join(self.directory, filename)

    def enqueue(self, item: Any) -> None:
        """Append a picklable quiver or traversal record to the `next` layer.

        Args:
            item (Any): Picklable quiver or state tuple to enqueue.
        """
        self._write_buf.append(item)
        self.next_count += 1
        if len(self._write_buf) >= 512:
            self._flush_next()

    def fetch_batch(self, batch_size: int) -> list[Any]:
        """Deserialize up to `batch_size` items from the `current` layer.

        Args:
            batch_size (int): Maximum number of items to read.

        Returns:
            list[Any]: Deserialized items from the active frontier layer
            (fewer than `batch_size` when EOF is reached).
        """
        if not self._has_current or not os.path.exists(self.current_file_path):
            return []

        batch: list[Any] = []
        with Path(self.current_file_path).open("rb") as fh:
            fh.seek(self._read_offset)
            for _ in range(batch_size):
                try:
                    item = pickle.load(fh)
                except EOFError:
                    # Concatenated pickle stream reached end-of-file
                    break
                batch.append(item)
            self._read_offset = fh.tell()

        self.current_count = max(0, self.current_count - len(batch))
        return batch

    def swap_layers(self) -> bool:
        """Rotate `next` into `current` to begin the next BFS layer.

        Flushes buffered items, removes the consumed `current` file, renames
        `next` to `current`, and resets the read offset for the new frontier.

        Returns:
            bool: `True` if the new `current` frontier is non-empty; `False`
            when no items were enqueued for the next layer.
        """
        self._flush_next()
        self._has_current = False
        self._read_offset = 0

        if self.next_count == 0:
            self.current_count = 0
            return False

        if os.path.exists(self.current_file_path):
            os.remove(self.current_file_path)

        if os.path.exists(self.next_file_path):
            os.replace(self.next_file_path, self.current_file_path)

        self._has_current = True
        self.current_count = self.next_count
        self.next_count = 0
        return True

    def cleanup(self) -> None:
        """Clear buffers and remove temporary queue files.

        When the queue allocated a self-managed temporary directory
        (`directory=None`), the temporary directory itself is also removed.
        """
        if self._finalizer is not None:
            self._finalizer.detach()
            self._finalizer = None

        self._write_buf.clear()
        self._has_current = False
        self._read_offset = 0

        self.current_count = 0
        self.next_count = 0

        if os.path.exists(self.current_file_path):
            os.remove(self.current_file_path)
        if os.path.exists(self.next_file_path):
            os.remove(self.next_file_path)
        if self._owns_temp_dir and os.path.isdir(self.directory):
            shutil.rmtree(self.directory, ignore_errors=True)

    def __getstate__(self) -> dict[str, Any]:
        """Return picklable queue state after flushing buffered items.

        Returns:
            dict[str, Any]: Picklable instance attribute dictionary.
        """
        self._flush_next()
        state = dict(self.__dict__)
        state.pop("_finalizer", None)
        return state

    def __setstate__(self, state: dict[str, Any]) -> None:
        """Restore queue state and re-register temp-directory finalizer.

        Args:
            state (dict[str, Any]): Unpickled instance attribute dictionary.
        """
        self.__dict__.update(state)
        owner_pid = self.__dict__.get("_owner_pid", os.getpid())
        if self._owns_temp_dir and os.getpid() == owner_pid:
            if not os.path.isdir(self.directory):
                os.makedirs(self.directory, exist_ok=True)
            self._finalizer = weakref.finalize(
                self, _cleanup_temp_dir, self.directory
            )
        else:
            self._finalizer = None

    def __len__(self) -> int:
        """Return total items pending across `current` and `next` layers.

        Returns:
            int: Sum `current_count + next_count`.
        """
        return self.current_count + self.next_count

    def __repr__(self) -> str:
        """Return a summary string of the disk queue state.

        Returns:
            str: String representation of `DiskQueue`.
        """
        return (
            f"DiskQueue(directory={self.directory!r}, N={self.N}, "
            f"hb={self.hb}, pending={len(self)})"
        )

    def __enter__(self) -> DiskQueue:
        """Enter context manager, returning the active `DiskQueue`.

        Returns:
            DiskQueue: Active disk queue instance.
        """
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        """Exit context manager and invoke `cleanup()`.

        Args:
            exc_type (Any): Exception class if raised within the context.
            exc_val (Any): Exception instance if raised within the context.
            exc_tb (Any): Traceback object if raised within the context.
        """
        self.cleanup()


def disk_queue(
    directory: str | None = None,
    N: int | None = None,
    hb: int = 0,
    *,
    n_val: int | None = None,
) -> DiskQueue:
    """Create an out-of-core two-layer `DiskQueue` for BFS searches.

    Args:
        directory (str | None, optional): Directory path for serialized queue
            files. When `None`, allocates a self-managed temporary directory
            cleaned up on `cleanup()` or `with` exit. Defaults to `None`.
        N (int | None, optional): Stratum label `N` in queue filenames.
            Defaults to `0` when omitted.
        hb (int, optional): Higgs branch dimension label. Defaults to `0`.
        n_val (int | None, optional): Legacy alias for `N`.

    Returns:
        DiskQueue: Configured disk-backed BFS queue.
    """
    return DiskQueue(directory=directory, N=N, hb=hb, n_val=n_val)
