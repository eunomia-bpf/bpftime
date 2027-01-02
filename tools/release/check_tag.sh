#!/usr/bin/env bash
# Guard: live (non-dry-run) releases require an existing tag resolving to HEAD,
# so a workflow-created release push is not the first tag sighting and docker.yml
# (triggered by the tag push) sees the version. Mismatched tags always fail.
# Usage: check_tag.sh <tag> <dry_run:true|false> [head-sha]
# Overrides for tests: TAG_REF (default refs/tags/<tag>), HEAD_SHA (default HEAD).
set -euo pipefail

tag="${1:?usage: check_tag.sh <tag> [dry_run:true|false] [head-sha]}"
dry_run="${2:-false}"
head_sha="${3:-${HEAD_SHA:-HEAD}}"
ref="${TAG_REF:-refs/tags/$tag}"

case "$dry_run" in
  true|false) ;;
  *)
    echo "invalid dry_run '$dry_run' (expected true, false, or empty)" >&2
    exit 1
    ;;
esac

if ! git show-ref --verify --quiet "$ref"; then
  if [ "$dry_run" = "true" ]; then
    echo "tag $tag absent; allowed for dry run" >&2
    exit 0
  fi
  echo "tag $tag does not exist; refusing live release (tag must exist and resolve to HEAD)" >&2
  exit 1
fi

tag_sha=$(git rev-parse "${ref}^{commit}")
head_resolved=$(git rev-parse "$head_sha")
if [ "$tag_sha" != "$head_resolved" ]; then
  echo "tag $tag resolves to $tag_sha, not HEAD $head_resolved" >&2
  exit 1
fi
