#!/bin/bash

set -euo pipefail

# The cells were computed by other jobs, so Snakemake finds their results and
# only writes the reports and the packages of the environment. Those of a
# development version may already be in the branch from an earlier run, and
# the environment has no input that would make Snakemake notice that they are
# outdated, so both are written again
cd reproducibility
snakemake --cores "$(nproc)" --forcerun environment report
