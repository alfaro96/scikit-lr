#!/bin/bash

set -euo pipefail

source build_tools/shared.sh

title="CI failed on $WORKFLOW_NAME"
issue=$(find_issue "$title")

date=$(date -u +%Y-%m-%d)

# A cancelled run says nothing about the code, so only a failure or a success
# changes the issue
if [[ "$RESULT" == "failure" ]]; then
    update_issue "$issue" "$title" "The \"$WORKFLOW_NAME\" workflow failed on $date, see [its run]($RUN_URL).

This issue was opened by the workflow, which updates it while it keeps failing and closes it once it passes again."
elif [[ "$RESULT" == "success" && -n "$issue" ]]; then
    gh issue close "$issue" --comment "The workflow passed again on $date, see [its run]($RUN_URL)."
fi
