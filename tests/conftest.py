"""Shared fixtures.

Tests that need the lab share are skipped rather than failed when it is not mounted, so
the suite still runs on a machine without `N:`.  Tests that only need the staged parquet
run anywhere once `cli extract` has been run once.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from electrode_labeling import config          # noqa: E402
from electrode_labeling.atlas import Atlas     # noqa: E402


def _share_available() -> bool:
    try:
        return config.LEGUI_ATLASES["NMM"][0].exists()
    except OSError:
        return False


needs_share = pytest.mark.skipif(not _share_available(),
                                 reason="LeGUI share not mounted")


@pytest.fixture(scope="session")
def nmm() -> Atlas:
    if not _share_available():
        pytest.skip("LeGUI share not mounted")
    return Atlas.legui("NMM")


def _staged(name: str) -> pd.DataFrame:
    path = config.OUTPUT / name
    if not path.exists():
        pytest.skip(f"{name} not staged; run `python -m electrode_labeling.cli run`")
    return pd.read_parquet(path)


@pytest.fixture(scope="session")
def raw_contacts() -> pd.DataFrame:
    return _staged("contacts_raw.parquet")


@pytest.fixture(scope="session")
def labeled_contacts() -> pd.DataFrame:
    return _staged("contacts_labeled.parquet")
