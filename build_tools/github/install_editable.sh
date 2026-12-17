#!/bin/bash

set -euo pipefail

# An editable install, so the tests import the package from the repository,
# where coverage.py finds the Cython sources. Importing the package rebuilds
# it, so it is built without isolation, with the packages of the environment
options=(--verbose --no-build-isolation --no-deps)

if [[ "${LINETRACE:-false}" == "true" ]]; then
    options+=(--config-settings=setup-args=-Dlinetrace=true)
fi

python -m pip install "${options[@]}" --editable .
