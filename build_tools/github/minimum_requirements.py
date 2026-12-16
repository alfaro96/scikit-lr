"""Print the minimum supported version of every runtime dependency.

The versions are the lower bounds of the ranges in ``pyproject.toml``,
written as requirements that pin them, so they can be installed to test
the package with its oldest supported dependencies.

Run it from the root of the repository.
"""

import sys
import tomllib

from packaging.requirements import Requirement
from packaging.specifiers import SpecifierSet


def lower_bound(specifier):
    """Return the version of the single lower bound of `specifier`, or ``None``."""
    bounds = [
        spec.version
        for spec in SpecifierSet(str(specifier))
        if spec.operator in (">=", "~=", "==")
    ]
    return bounds[0] if len(bounds) == 1 else None


def main():
    with open("pyproject.toml", "rb") as file:
        dependencies = tomllib.load(file)["project"]["dependencies"]
    for requirement in map(Requirement, dependencies):
        minimum = lower_bound(requirement.specifier)
        if minimum is None:
            sys.exit(
                f"{requirement.name} in project.dependencies in pyproject.toml must "
                "have a single '>=', '~=' or '==' bound to find its minimum "
                f"supported version, got {str(requirement.specifier)!r}"
            )
        print(f"{requirement.name}=={minimum}")


if __name__ == "__main__":
    sys.exit(main())
