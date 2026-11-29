#!/bin/bash
# Render every rally of the match in Design v12 (3 at a time), plus a 960x540 copy for the web report.
# Resumable: rallies whose web copy exists are skipped. Output: scripts/video/design_v12/cache/match/
cd "$(dirname "$0")/../../.." || exit 1
D=scripts/video/design_v12; O=$D/cache/match; mkdir -p $O
one() { R=$1; D=scripts/video/design_v12; O=$D/cache/match
  [ -s $O/p$R.web.mp4 ] && return 0
  python $D/design_v12.py $O/p$R.mp4 $R > $O/p$R.log 2>&1 || { echo "FAILED $R"; return 0; }
  ffmpeg -v error -y -i $O/p$R.mp4 -vf scale=960:540 -c:v libx264 -crf 27 -preset slow -pix_fmt yuv420p -movflags +faststart -an $O/p$R.web.mp4
  [ "$R" != 51 ] && [ ! -L $D/cache/full_frames_$R ] && find $D/cache/full_frames_$R -name '*.jpg' -delete 2>/dev/null
  echo "done $R"; }
export -f one
python -c "import pandas as pd; print('\n'.join(str(r) for r in pd.read_csv('data/points/rallies_v3video.csv').rally))" | xargs -P 3 -I{} bash -c 'one {}'
