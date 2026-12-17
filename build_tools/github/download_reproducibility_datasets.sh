#!/bin/bash

set -euo pipefail

python build_tools/github/download_reproducibility_datasets.py "$DATA_HOME"
