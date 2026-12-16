#!/bin/bash

set -euo pipefail

source build_tools/shared.sh

title="Supported versions to update"
issue=$(find_issue "$title")

date=$(date -u +%Y-%m-%d)

# An empty report may still come with the line break of its output
if [[ -n "${REPORT//[[:space:]]/}" ]]; then
    # Editing the issue notifies nobody, so a change to the list of what is due,
    # such as a new release of scikit-learn, is also commented. The body is read
    # before searching it, so that a failure of gh fails the job instead of
    # commenting
    if [[ -n "$issue" ]]; then
        previous_body=$(gh issue view "$issue" --json body --jq .body)
        previous=$(grep "^\* " <<< "$previous_body" || true)
    fi
    update_issue "$issue" "$title" "The \"$WORKFLOW_NAME\" workflow found these changes to the supported versions on $date, see [its run]($RUN_URL):

$REPORT

This issue was opened by the workflow, which updates it every week while there is something to change and closes it once there is nothing left."
    if [[ -n "$issue" && "$(grep "^\* " <<< "$REPORT" || true)" != "$previous" ]]; then
        gh issue comment "$issue" --body "What is due changed on $date, see [its run]($RUN_URL):

$REPORT"
    fi
elif [[ -n "$issue" ]]; then
    gh issue close "$issue" --comment "Nothing is left to change on $date, see [its run]($RUN_URL)."
fi
