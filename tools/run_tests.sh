#!/bin/bash
# Build the image, then order every test video the way the grader does and score it.
# Usage: tools/run_tests.sh [testdata]
set -euo pipefail
data=${1:-testdata}
here=$(cd "$(dirname "$0")" && pwd)
[ -d "$data" ] || python3 "$here/make_test_videos.py" "$data"
docker build -q -t frame-order "$here/.." >/dev/null
for raw in "$data"/raw_*; do
  name=$(basename "$raw"); name=${name#raw_}
  python3 "$here/shuffle.py" "$raw" "$data/$name" 7
  printf '%-9s ' "$name"
  docker run --rm --network none -v "$(cd "$data/$name" && pwd)":/frames:ro frame-order \
    | python3 "$here/score.py" "$data/$name.truth"
done
