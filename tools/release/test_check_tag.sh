#!/usr/bin/env bash
# No-publish tests for tools/release/check_tag.sh.
# Covers: absent+dry-run passes, absent+live fails, mismatched fails, matching passes.
set -euo pipefail
root="$(cd "$(dirname "$0")/../.." && pwd)"
guard="$root/tools/release/check_tag.sh"

tmp=$(mktemp -d); trap 'rm -rf "$tmp"' EXIT
cd "$tmp"
git init -q -b main
git config user.email t@t; git config user.name t
echo a > f; git add f; git commit -qm init
head=$(git rev-parse HEAD)
echo b >> f; git commit -qam second
other=$(git rev-parse HEAD)
git tag -a -m x v1.2.3 "$head"   # points at earlier commit, not HEAD
# Explicit cases (clearer than helper indirection):
expect() { local name="$1" want="$2"; shift 2; set +e; "$@" >/dev/null 2>&1; local got=$?; set -e
  [ "$got" = "$want" ] || { echo "FAIL $name: want rc=$want got $got" >&2; exit 1; }
  echo "ok $name (rc=$got)"; }

expect "absent tag + dry run passes" 0 env TAG_REF=refs/tags/v9.9.9 "$guard" v9.9.9 true
expect "absent tag + live fails" 1 env TAG_REF=refs/tags/v9.9.9 "$guard" v9.9.9 false
expect "mismatched tag fails (dry run)" 1 env TAG_REF=refs/tags/v1.2.3 "$guard" v1.2.3 true
expect "mismatched tag fails (live)" 1 env TAG_REF=refs/tags/v1.2.3 "$guard" v1.2.3 false
expect "matching tag passes (dry run)" 0 env TAG_REF=refs/tags/v1.2.3 "$guard" v1.2.3 true "$head"
expect "matching tag passes (live)" 0 env TAG_REF=refs/tags/v1.2.3 "$guard" v1.2.3 false "$head"
expect "tag push empty dry_run + absent tag fails" 1 env TAG_REF=refs/tags/v9.9.9 "$guard" v9.9.9 ""
expect "tag push empty dry_run + mismatched tag fails" 1 env TAG_REF=refs/tags/v1.2.3 "$guard" v1.2.3 "" "$other"
expect "tag push empty dry_run + matching tag passes" 0 env TAG_REF=refs/tags/v1.2.3 "$guard" v1.2.3 "" "$head"
echo "all check_tag tests passed"
