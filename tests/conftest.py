"""Shared pytest configuration and canonical quiver fixtures for `mqtools`."""

from __future__ import annotations

from collections.abc import Generator

import matplotlib


matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import pytest  # noqa: E402

import mqtools as mq  # noqa: E402


def pytest_configure(config: pytest.Config) -> None:
    """Register custom test markers for the `mqtools` test suite.

    Args:
        config (pytest.Config): Active pytest configuration instance.
    """
    config.addinivalue_line(
        "markers",
        "slow: marks exhaustive combinatorial or multi-order integration tests",
    )


@pytest.fixture(autouse=True)
def _close_matplotlib_figures() -> Generator[None]:
    """Close all open Matplotlib figures after each test execution.

    Yields:
        None: Control back to the executing test function.
    """
    yield
    plt.close("all")


@pytest.fixture
def t_su3_quiver() -> mq.Quiver:
    """Return a fresh self-mirror `T[SU(3)]` unitary quiver `(1)-(2)-[3]`.

    Returns:
        mq.Quiver: Canonical `T[SU(3)]` framed linear quiver.
    """
    return mq.t_su(3)


@pytest.fixture
def affine_e6_quiver() -> mq.Quiver:
    """Return a fresh untwisted affine `E_6^(1)` magnetic quiver.

    Returns:
        mq.Quiver: Unframed balanced affine `E_6^(1)` quiver.
    """
    return mq.affine_dynkin_quiver("E6")


@pytest.fixture
def orthosymplectic_quiver() -> mq.Quiver:
    """Return a fresh balanced framed orthosymplectic quiver.

    Returns:
        mq.Quiver: Framed alternating `SO(3)-USp(4)-[SO(6)]` quiver.
    """
    return mq.Quiver.from_string("SO(3) - USp(4) - [SO(6)]")
