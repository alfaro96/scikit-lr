import importlib.metadata
import subprocess
import sys

import pytest

import sklr


def test_import_star():
    """Check that everything in the public API can be imported with a star."""
    # "import *" is only allowed at module level, so run it in a fresh interpreter
    subprocess.run([sys.executable, "-c", "from sklr import *"], check=True)


def test_version_matches_distribution_metadata():
    """Check that the version of the package is that of the distribution."""
    # The distribution takes its version from sklr/__init__.py at build time,
    # read by sklr/_build_utils/version.py, so this also checks that script
    assert sklr.__version__ == importlib.metadata.version("scikit-lr")


def test_dir_lists_public_api():
    """Check that dir lists the public API."""
    assert sorted(dir(sklr)) == sorted(sklr.__all__)


def test_getattr_unknown_name():
    """Check the error of an unknown attribute of the package."""
    err_msg = "Module 'sklr' has no attribute 'foo'"
    with pytest.raises(AttributeError, match=err_msg):
        sklr.foo  # noqa: B018
