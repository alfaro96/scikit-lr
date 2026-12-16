#!/bin/bash

set -euo pipefail

gh pr edit "$PR_NUMBER" --remove-label "$LABEL"
