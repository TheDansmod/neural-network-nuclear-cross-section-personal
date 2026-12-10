#!/usr/bin/env bash
# Download a GitHub Actions artifact with parallel HTTP range requests, then unzip it.
#
#   scripts/download_artifact.sh <run-id> <artifact-name> <dest-dir> [parts]
#
# Why: `gh run download` uses one connection, and the artifact store throttled it to
# ~0.13 MB/s per connection on 2026-12-09 (the 1.7 GB phase4-runs artifact would have taken
# hours); 24 parallel ranges reached ~1.5 MB/s. The blob URL behind the API redirect accepts
# Range requests and expires after a short time, so every (re)try fetches a fresh one and
# resumes from the bytes already on disk. The zip is checked (size and `unzip -t`) before
# extraction. Needs `gh auth login`.
set -euo pipefail
RUN=$1; NAME=$2; DEST=$3; N=${4:-24}
REPO=$(gh repo view --json nameWithOwner -q .nameWithOwner)
read -r ID SIZE < <(gh api "repos/$REPO/actions/runs/$RUN/artifacts" --paginate \
    -q ".artifacts[] | select(.name == \"$NAME\") | \"\(.id) \(.size_in_bytes)\"")
[ -n "${ID:-}" ] || { echo "no artifact $NAME in run $RUN" >&2; exit 1; }
mkdir -p "$DEST"; ZIP="$DEST/$NAME.zip"; PARTS="$ZIP.parts"; mkdir -p "$PARTS"
url() { curl -s -o /dev/null -w '%{redirect_url}' -H "Authorization: Bearer $(gh auth token)" \
    "https://api.github.com/repos/$REPO/actions/artifacts/$ID/zip"; }
CH=$(( (SIZE + N - 1) / N ))
part() {
    local i=$1 start end want have
    start=$(( i * CH )); end=$(( start + CH - 1 )); [ "$end" -ge "$SIZE" ] && end=$(( SIZE - 1 ))
    want=$(( end - start + 1 ))
    for _ in $(seq 1 50); do
        have=$(stat -c %s "$PARTS/$i" 2>/dev/null || echo 0)
        [ "$have" -ge "$want" ] && return 0
        curl -s --max-time 1800 -r "$(( start + have ))-$end" "$(url)" >> "$PARTS/$i" || true
    done
    return 1
}
echo "$NAME: $SIZE bytes in $N parts"
for i in $(seq 0 $(( N - 1 ))); do part "$i" & done
wait
for i in $(seq 0 $(( N - 1 ))); do cat "$PARTS/$i"; done > "$ZIP"
[ "$(stat -c %s "$ZIP")" -eq "$SIZE" ] || { echo "size mismatch" >&2; exit 1; }
unzip -tq "$ZIP" && unzip -q -o "$ZIP" -d "$DEST/$NAME" && rm -rf "$PARTS" "$ZIP"
echo "extracted to $DEST/$NAME"
