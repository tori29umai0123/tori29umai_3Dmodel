#!/usr/bin/env bash
# お部屋デートに部屋の背景を付けた動画を作る: bash scripts/115_room_video.sh [人物の色 c###.png のフォルダ] [線画 ###.png のフォルダ]
# 人物の絵は 97_render_video.sh を KEEP=フォルダ 付きで実行したときの c と f。省略すると97番から作り直す
set -euo pipefail; cd "$(dirname "$0")/.."; O=output_render/muscle_chicken_date; N=450; H=$(mktemp -d); trap 'rm -r "$H"' EXIT; mkdir $H/b; C=${1:-}; L=${2:-}
if [ -z "$C" ]; then mkdir $H/k; KEEP=$H/k bash scripts/97_render_video.sh date $N; C=$H/k/c; L=$H/k/f; fi
env/blender.sh -b ${O}_combined.blend -P scripts/113_room.py -- $PWD/${O}_room.blend >$H/m.log 2>&1 || true; grep "ROOM OK" $H/m.log || { tail -20 $H/m.log; exit 1; }
for s in 1 2 3 4; do env/blender.sh -b ${O}_combined.blend -P scripts/113_room.py -- - $H/b $(seq -s, $s 4 $N) >$H/b$s.log 2>&1 & done; wait
[ $(ls $H/b | wc -l) = $N ] || { echo コマ不足; tail -5 $H/b?.log; exit 1; }
env/venv/bin/python scripts/114_room_overlay.py $H/b $C $L $H/o; [ -z "${KEEPO:-}" ] || cp -r $H/o $KEEPO
ffmpeg -v error -y -framerate 30 -start_number 1 -i $H/o/%03d.png -c:v libx264 -preset slow -crf 14 -pix_fmt yuv420p -movflags +faststart ${O}_room.mp4; echo ROOM VIDEO OK
