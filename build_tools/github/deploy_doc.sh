#!/bin/bash

set -euo pipefail

source build_tools/shared.sh

remote=$(push_url)

# The commit of the published site, empty before the first deployment
published=$(git ls-remote "$remote" refs/heads/gh-pages | cut -f1)

if [[ -n "$published" ]]; then
    git clone --quiet --depth 1 --branch gh-pages "$remote" "$SITE_DIR"
    rm -rf "$SITE_DIR/.git"
else
    mkdir "$SITE_DIR"
fi

python build_tools/github/update_doc_site.py "$HTML_DIR" "$SITE_DIR" "$SITE_URL"

# The branch is replaced by a single commit with the whole site, so the clones
# of the repository do not download the pages of every past deployment
cd "$SITE_DIR"
git init --quiet --initial-branch gh-pages
git add --all
commit_as_bot --message "Deploy the documentation of $GITHUB_REF_NAME ($GITHUB_SHA)"
git push --force-with-lease="gh-pages:$published" "$remote" gh-pages
