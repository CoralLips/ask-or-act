import os
from pathlib import Path

import pytest

from benchmarks import hawkins
from run_benchmarks import DEFAULT_HAWKINS


@pytest.fixture(scope="session")
def hawkins_games():
    override = os.environ.get("HAWKINS_DATA")
    directory = Path(override) if override else DEFAULT_HAWKINS
    missing = [name for name in hawkins.SHA256 if not (directory / name).is_file()]
    if len(missing) == len(hawkins.SHA256) and not override:
        pytest.skip("Optional Hawkins data absent; set HAWKINS_DATA to the reference TSV directory.")
    if missing:
        pytest.fail(f"Incomplete Hawkins data in {directory}: {', '.join(missing)}")
    return hawkins.load(directory)
