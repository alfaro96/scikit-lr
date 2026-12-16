#!/bin/bash

set -euo pipefail

python -m pip install pytest packaging

# The packages to test in their upcoming releases, given as a space separated
# list in PACKAGES
read -r -a packages <<< "$PACKAGES"

# Building without isolation needs the build requirements installed, and also
# ninja, which meson-python only adds to an isolated build environment. The
# packages are left out of them and installed in their latest stable releases,
# which bring their dependencies, and then only the packages are upgraded to
# their upcoming releases, so a failure points to them and not to a pre-release
# of another package. Only wheels are installed, which is how users get them
requirements="$RUNNER_TEMP/build-requirements.txt"
python build_tools/github/build_requirements.py "${packages[@]}" > "$requirements"
cat "$requirements"
python -m pip install --only-binary :all: --requirement "$requirements" ninja "${packages[@]}"

# The upcoming releases are the nightly wheels when RELEASE is "nightly", and
# the latest releases on PyPI, release candidates included, otherwise
options=(--pre --upgrade --no-deps --only-binary :all:)
if [[ "$RELEASE" == "nightly" ]]; then
    options+=(--index-url https://pypi.anaconda.org/scientific-python-nightly-wheels/simple)
fi
python -m pip install "${options[@]}" "${packages[@]}"

# The nightly index also has the stable releases, which pip keeps installed
# when it finds no nightly wheel for this platform, so the job would test
# the stable releases without failing
if [[ "$RELEASE" == "nightly" ]]; then
    for package in "${packages[@]}"; do
        version=$(python -c "import importlib.metadata; print(importlib.metadata.version('$package'))")
        if [[ "$version" != *.dev* ]]; then
            echo "Expected a nightly release of $package, got $version" >&2
            exit 1
        fi
    done
fi

# Fail if the upcoming releases need newer dependencies than the ones installed,
# or if the installed packages do not allow them. It runs before installing
# scikit-lr, whose requirements may not allow them
python -m pip check

# Without isolation, so the extension modules are compiled against the upcoming
# releases, and without dependencies, which would otherwise replace them with
# the releases that scikit-lr requires
python -m pip install --verbose --no-build-isolation --no-deps .
