#!/usr/bin/env bash
# Merges the official Mornye into this repository.
#   bash tools/update_upstream.sh            the latest official main
#   bash tools/update_upstream.sh v5.6.1     an official release
# It only commits here and never pushes. The state before is tagged before-<version>, so
# `git reset --hard before-<version>` undoes it. Needs Flutter, Python and the remote "upstream":
#   git remote add upstream https://github.com/mornyeapp/Mornye.git
set -euo pipefail
BRANCH=main
cd "$(dirname "${BASH_SOURCE[0]}")/.."

[ "$(git branch --show-current)" = "$BRANCH" ] || { echo "Stop: not on $BRANCH." >&2; exit 1; }
[ -z "$(git status --porcelain --untracked-files=no)" ] || { echo "Stop: uncommitted changes. Commit them first." >&2; git status --short >&2; exit 1; }
git rev-parse -q --verify MERGE_HEAD >/dev/null && { echo "Stop: a merge is already in progress." >&2; exit 1; }

git fetch -q --tags upstream
TARGET=${1:-upstream/main}
git rev-parse -q --verify "$TARGET^{commit}" >/dev/null || { echo "Stop: $TARGET does not exist." >&2; exit 1; }
NEW=$(git rev-list --count "HEAD..$TARGET")
[ "$NEW" -gt 0 ] || { echo "Already up to date with $TARGET."; exit 0; }
echo "$NEW new commits in $TARGET ($(git describe --tags "$TARGET" 2>/dev/null || echo "$TARGET"))."

MARK="before-$(git describe --tags --abbrev=0 "$TARGET" 2>/dev/null || date +%Y%m%d)"
git tag -f "$MARK" HEAD >/dev/null
echo "Saved the current state as tag $MARK."

MERGED=1
git merge --no-ff --no-commit "$TARGET" >/dev/null 2>&1 || MERGED=0
git rev-parse -q --verify MERGE_HEAD >/dev/null || { echo "Stop: git could not start the merge. Try: git merge --no-commit $TARGET" >&2; exit 1; }

# These are ours alone: never take the official ones.
git rm -rqf --ignore-unmatch .github README.md CHANGELOG.md
git checkout -q HEAD -- .github README.md CHANGELOG.md

if [ "$MERGED" = 0 ]; then
  ARB=lib/l10n/arb/app_en.arb
  if git diff --name-only --diff-filter=U | grep -qx "$ARB"; then
    # Both sides only add texts: keep upstream's file as it is and add ours at the end.
    python - "$ARB" <<'PY'
import collections, json, subprocess, sys
p = sys.argv[1]
def show(rev): return subprocess.run(['git', 'show', f'{rev}:{p}'], capture_output=True, text=True, encoding='utf-8', check=True).stdout
load = lambda t: json.loads(t, object_pairs_hook=collections.OrderedDict)
base = load(show(subprocess.run(['git', 'merge-base', 'HEAD', 'MERGE_HEAD'], capture_output=True, text=True, check=True).stdout.strip()))
ours, theirs_text = load(show('HEAD')), show('MERGE_HEAD')
theirs = load(theirs_text)
clash = [k for k in ours if k in base and ours[k] != base[k]]
if clash: sys.exit(f'Stop: we changed upstream texts too, merge {p} by hand: {clash[:5]}')
new = collections.OrderedDict((k, v) for k, v in ours.items() if k not in base and k not in theirs)
t = theirs_text.rstrip()
out = t[:-1].rstrip() + (',\n' + json.dumps(new, ensure_ascii=False, indent=2)[1:-1].strip('\n') if new else '') + '\n}\n'
json.loads(out)
open(p, 'w', encoding='utf-8', newline='\n').write(out)
print(f'{p}: added our {len(new)} texts after the official ones.')
PY
    git add "$ARB"
  fi
  LEFT=$(git diff --name-only --diff-filter=U)
  if [ -n "$LEFT" ]; then
    echo "Stop: merge these files by hand:" >&2
    echo "$LEFT" | sed 's/^/  /' >&2
    echo "Then: git add <file>, git commit. Or undo it all: git merge --abort" >&2
    exit 2
  fi
fi

dart run scripts/gen_l10n.dart | tail -1
LOG=$(mktemp)
if ! flutter analyze >"$LOG" 2>&1; then
  echo "Stop: flutter analyze finds problems after the merge (the merge is not committed yet):" >&2
  grep -E "error|warning" "$LOG" | head -20 >&2
  echo "Undo it all: git merge --abort" >&2
  exit 3
fi
git commit -q -m "Merge upstream $(git describe --tags "$TARGET" 2>/dev/null || echo "$TARGET")"
VERSION=$(sed -n 's/^version: *\([0-9.]*\)+.*/\1/p' pubspec.yaml)
echo "Done: $(git log --oneline -1). Next: add \"## $VERSION-vocal.1 - $(date +%F)\" to CHANGELOG.md, run the tests and push."
