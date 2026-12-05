#!/usr/bin/env bash
# Copyright © 2026
# Publish the locally built DocC site to the `gh-pages` branch (GitHub Pages serves it as-is;
# no CI build). Run `Scripts/build_docs.sh` first, or use `make docs-publish`.
#
# The branch holds a single commit, replaced on every publish, so old builds don't
# accumulate in the repository.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
REMOTE="${REMOTE:-origin}"
DOCS="$ROOT/docs"
[ -f "$DOCS/index.html" ] || { echo "No $DOCS/index.html; run Scripts/build_docs.sh" >&2; exit 1; }
URL="$(git -C "$ROOT" remote get-url "$REMOTE")"
REV="$(git -C "$ROOT" rev-parse --short HEAD)"

TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT
cp -R "$DOCS/." "$TMP/"
touch "$TMP/.nojekyll"   # serve DocC's files verbatim
git -C "$TMP" init -q -b gh-pages
git -C "$TMP" add -A
git -C "$TMP" -c user.name="$(git -C "$ROOT" config user.name)" \
    -c user.email="$(git -C "$ROOT" config user.email)" \
    commit -q -m "DocC for $REV"
git -C "$TMP" push -q -f "$URL" gh-pages
echo "Published docs for $REV to $REMOTE/gh-pages."
