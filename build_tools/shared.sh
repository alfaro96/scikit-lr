# Functions shared by the scripts of build_tools/github, which source this file

# Print the number of the open issue with the given title that the workflow
# opened itself with the label in LABEL, if any, so the issues that people open
# with the same label or a similar title are left alone. gh reads the repository
# and the token from GH_REPO and GH_TOKEN
find_issue() {
    local title="$1"
    gh issue list --state open --app github-actions --label "$LABEL" \
        --search "\"$title\" in:title" --json number,title \
        --jq "map(select(.title == \"$title\")) | first | .number // empty"
}

# Replace the body of the given issue, or open a new one with the given title
# and the label in LABEL when no issue is given
update_issue() {
    local issue="$1" title="$2" body="$3"
    if [[ -n "$issue" ]]; then
        gh issue edit "$issue" --body "$body"
        echo "Updated issue #$issue"
    else
        gh issue create --title "$title" --label "$LABEL" --body "$body"
    fi
}

# Print the URL that pushes to the repository with the token in GITHUB_TOKEN,
# since the checkouts do not keep their credentials
push_url() {
    echo "https://x-access-token:${GITHUB_TOKEN}@github.com/${GITHUB_REPOSITORY}.git"
}

# Commit with the given options as the bot of GitHub Actions
commit_as_bot() {
    git -c user.name="github-actions[bot]" \
        -c user.email="41898282+github-actions[bot]@users.noreply.github.com" \
        commit --quiet "$@"
}
