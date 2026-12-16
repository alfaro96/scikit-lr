import os
import re

import pytest

from sklr import __check_build
from sklr.__check_build import check_build, raise_build_error


def test_check_build():
    """Check that the extensions are built."""
    assert check_build() is None


def test_raise_build_error():
    """Check the error that explains how to build the extensions."""
    error = ImportError("No module named 'sklr.__check_build._check_build'")
    # The message lists the contents of the directory to help debugging
    local_dir = os.path.dirname(__check_build.__file__)
    err_msg = f"{error}\nContents of {local_dir}:\n"
    with pytest.raises(ImportError, match=re.escape(err_msg)) as exc_info:
        raise_build_error(error)
    assert exc_info.value.__cause__ is error
    assert "__init__.py" in str(exc_info.value)
    assert "It seems that scikit-lr has not been built correctly" in str(exc_info.value)
