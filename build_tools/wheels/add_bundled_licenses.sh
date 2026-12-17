#!/bin/bash

set -euo pipefail

# Append to the license of scikit-lr the licenses of the libraries that the
# repair of the wheels bundles with them, so that the wheels distribute them
project_dir="$1"
bundled_licenses="$2"
license_file="$project_dir/COPYING"

# cibuildwheel runs this script before building each wheel, in the same
# directory on macOS and Windows, so the licenses are appended only once
if ! grep -q "also bundles the following software" "$license_file"; then
    printf "\n----\n\n" >> "$license_file"
    cat "$project_dir/$bundled_licenses" >> "$license_file"
fi
