"""Settings shared by every test directory."""

import tempfile

import pytest


@pytest.fixture(scope="session", autouse=True)
def _temp_files_in_pytest_tmp(tmp_path_factory):
    """Send everything written to the system temp folder into pytest's own temporary directory.

    ``tempfile`` users, the Firefox profiles of the browser tests and the temp files of
    child processes then land under pytest's base temporary directory, which the
    ``tmp_path_retention_*`` settings in pyproject.toml remove.
    """
    temp = tmp_path_factory.mktemp("tempfile")
    with pytest.MonkeyPatch.context() as mp:
        for var in ("TEMP", "TMP", "TMPDIR"):
            mp.setenv(var, str(temp))
        mp.setattr(tempfile, "tempdir", str(temp))
        yield
