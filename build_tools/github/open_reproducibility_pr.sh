#!/bin/bash

set -e

# Imported from the reproduction directory, so that the installed package is
# found instead of the sources of the repository
version=$(cd reproducibility && python -c "import sklr; print(sklr.__version__)")
branch="reproducibility-$version-$GITHUB_RUN_ID"

git switch --create "$branch"
# Only the latest results of a development version are kept, so the results of
# any development version are replaced by those of this run, or dropped by those
# of a release
git rm -r --cached --quiet --ignore-unmatch -- "reproducibility/*/results/*dev*"
# The results of each cell of a development version would grow the history of
# the development branch with every run, so only the aggregated results, the
# reports and the environment of the papers are kept for it
if [[ "$version" == *dev* ]]; then
    git add reproducibility/*/results/"$version"/{results.csv,report.md,environment.txt}
else
    git add reproducibility/*/results/"$version"
fi
git -c user.name="github-actions[bot]" \
    -c user.email="41898282+github-actions[bot]@users.noreply.github.com" \
    commit --quiet --message "docs: add the reproduction of the papers with scikit-lr $version"
git push "https://x-access-token:${GITHUB_TOKEN}@github.com/${GITHUB_REPOSITORY}.git" "$branch"

gh pr create --base "$BASE_BRANCH" --head "$branch" \
    --title "docs: add the reproduction of the papers with scikit-lr $version" \
    --body "Results of the reproduction of the papers with scikit-lr $version, from \
run $GITHUB_SERVER_URL/$GITHUB_REPOSITORY/actions/runs/$GITHUB_RUN_ID of the \
\"Reproducibility\" workflow on $GITHUB_SHA. Review the reports in \
\`reproducibility/<paper>/results/$version/report.md\` before merging."
