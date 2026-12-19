#!/bin/bash
# Prove that compressing and restoring a folder gives back exactly the same files. Your originals are only read.
#
#   bash trial.sh /Volumes/Photos/2026/Japan
#
# It works on a copy next to the folder. All comparing is done by macOS's own shasum and cmp, not by nefz.
# Every hash is written to the report. The last line is PASS only if every check succeeded.
set -euo pipefail

src=$(cd "$1" && pwd)
nefz="$(cd "$(dirname "$0")" && pwd)/.venv/bin/nefz"
work="$src-nefz-trial"
report="$(cd "$(dirname "$0")" && pwd)/trial-reports/$(basename "$src")-$(date +%Y%m%d-%H%M%S)"
[ ! -e "$work" ] || { echo "$work already exists. Remove it first."; exit 1; }
mkdir -p "$report"
trap 'echo "FAIL: stopped at line $LINENO. Your originals were not touched. The copy is in $work"' ERR

list() { (cd "$1" && find . -type f ! -name '.*' ! -path './.nefz/*' "${@:2}" | LC_ALL=C sort); }
raws() { list "$1" \( -iname '*.nef' -o -iname '*.raf' \); }

echo "1. SHA-256 of every original (shasum)"
list "$src" | tr '\n' '\0' | (cd "$src" && xargs -0 shasum -a 256) > "$report/originals.sha256"
total=$(wc -l < "$report/originals.sha256" | tr -d ' ')
echo "   $total files, $(raws "$src" | wc -l | tr -d ' ') of them raws"

echo "2. Copy the folder, then compress the copy and DELETE its raws"
cp -cRp "$src" "$work"
raws "$work" > "$report/raws-before.txt"
"$nefz" compress "$work" --delete > "$report/compress.log"
tail -2 "$report/compress.log" | sed 's/^/   /'
raws "$work" > "$report/raws-left.txt"
list "$work" -name '*.nefz' > "$report/compressed.txt"
gone=$(comm -23 "$report/raws-before.txt" "$report/raws-left.txt" | wc -l | tr -d ' ')
echo "   raws that no longer exist in the copy: $gone"
[ "$gone" -gt 0 ] && [ "$gone" = "$(wc -l < "$report/compressed.txt" | tr -d ' ')" ]

echo "3. Restore them. Only the .nefz files are left to restore from"
tr '\n' '\0' < "$report/compressed.txt" | (cd "$work" && xargs -0 "$nefz" restore) > "$report/restore.log"

echo "4. Compare the copy with the hashes from step 1 (shasum -c)"
(cd "$work" && shasum -a 256 -c "$report/originals.sha256") > "$report/compare-hashes.txt"
echo "   $(grep -c ': OK$' "$report/compare-hashes.txt") of $total match"

echo "5. Compare every restored raw with its original, byte by byte (cmp)"
same=0
while IFS= read -r f; do cmp "$src/$f" "$work/$f"; same=$((same + 1)); done < "$report/raws-before.txt"
echo "   $same of $(wc -l < "$report/raws-before.txt" | tr -d ' ') identical"

echo "6. Can this check fail? Change one byte in one restored raw and compare again"
f=$(sed -n 's/\.nefz$//p' "$report/compressed.txt" | head -1)
old=$(dd if="$work/$f" bs=1 skip=1000000 count=1 2>/dev/null | xxd -p)
printf "\\x$(printf '%02x' $((0x$old ^ 1)))" | dd of="$work/$f" bs=1 seek=1000000 conv=notrunc 2>/dev/null
if (cd "$work" && shasum -a 256 -c "$report/originals.sha256") > "$report/damaged-on-purpose.txt" 2>&1; then
  echo "FAIL: the damage was not noticed"; exit 1
fi
[ "$(grep -c ': FAILED$' "$report/damaged-on-purpose.txt")" = 1 ]
echo "   noticed: $(grep ': FAILED$' "$report/damaged-on-purpose.txt")"

echo "7. Are your originals still the same? (shasum -c)"
(cd "$src" && shasum -a 256 -c "$report/originals.sha256") > "$report/originals-after.txt"
echo "   $(grep -c ': OK$' "$report/originals-after.txt") of $total unchanged"

echo
echo "Report with every hash: $report"
echo "The copy can be deleted: $work"
echo "PASS"
