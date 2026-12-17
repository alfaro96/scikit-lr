#!/bin/bash

set -euo pipefail

# The scheduled and manual runs always test. A pull request only tests when the
# message of its latest commit has the marker of the workflow, or when it changes
# one of the files of the workflow, given as a space separated list in PATHS,
# which must be tested before they reach master. The message and the changed
# files are read before searching them, so that a failure of git fails the job
# instead of skipping the tests
if [[ "$EVENT_NAME" != "pull_request" ]]; then
    run=true
else
    message=$(git log -1 --format=%B "$HEAD_SHA")
    changed_files=$(git diff --name-only "origin/$BASE_REF...$HEAD_SHA")
    if grep -qF "$MARKER" <<< "$message" \
        || grep -qxF -f <(tr ' ' '\n' <<< "$PATHS") <<< "$changed_files"; then
        run=true
    else
        run=false
    fi
fi
echo "Run the tests: $run"
echo "run=$run" >> "$GITHUB_OUTPUT"
