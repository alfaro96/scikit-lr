import re

import pytest

from sklr._sklearn_version import check_sklearn_version


@pytest.mark.parametrize(
    "build_version, runtime_version",
    [
        ("1.9.1", "1.9.1"),
        ("1.9.0", "1.9.1"),
        ("1.9.0rc1", "1.9.1"),
        ("1.9.dev0", "1.9.0"),
        ("1.9.1", "1.9.1.post1"),
    ],
)
def test_check_sklearn_version_same_minor(build_version, runtime_version):
    """Check that versions of the same minor release are accepted."""
    check_sklearn_version(build_version, runtime_version)


@pytest.mark.parametrize(
    "build_version, runtime_version",
    [
        ("1.9.1", "1.10.0"),
        ("1.9.1", "1.8.2"),
        ("1.9.1", "2.9.1"),
        ("1.9.1", "1.10.dev0"),
        ("1.1.0", "1.10.0"),  # 1.1 is a string prefix of 1.10, not the same minor
    ],
)
def test_check_sklearn_version_different_minor(build_version, runtime_version):
    """Check that versions of different minor releases are rejected."""
    err_msg = (
        f"scikit-lr was built against scikit-learn {build_version}, but "
        f"scikit-learn {runtime_version} is installed."
    )
    with pytest.raises(ImportError, match=re.escape(err_msg)):
        check_sklearn_version(build_version, runtime_version)
