#!/usr/bin/env bash
# 描画用モデルで、色+線・線画だけ・色だけの3本の動画を作る: scripts/97_render_video.sh date 450 [出力先] (お披露目は debut 300)
# ゲーム用の動き(output_game/muscle_chicken_○○.blend)→描画用モデル(色だけ)→線画(103番)と色を別々に描く→重ねる→MP4
set -euo pipefail; cd "$(dirname "$0")/.."; K=$1; N=$2; O=$(realpath -m ${3:-output_render}); mkdir -p $O; H=${KEEP:-$(mktemp -d)}; [ -n "${KEEP:-}" ] || trap 'rm -r "$H"' EXIT; mkdir -p $H/c
env/blender.sh -b output_game/muscle_chicken_$K.blend -P scripts/94_render_model.py -- $O/muscle_chicken_${K}_render.blend >$H/m.log 2>&1 || true; grep "RENDER MODEL OK" $H/m.log || { tail -20 $H/m.log; exit 1; }
for s in 1 2 3; do MODES=c env/blender.sh -b $O/muscle_chicken_${K}_render.blend -P scripts/95_render_passes.py -- $H/c $(seq -s, $s 3 $N) >$H/c$s.log 2>&1 & done
KEEP=$H scripts/103_line_video.sh $K $N $O; wait; [ $(ls $H/c | wc -l) = $N ] || { echo コマ不足; tail -5 $H/c?.log; exit 1; }
env/blender.sh -b $O/muscle_chicken_${K}_line.blend -P scripts/106_combined_model.py -- $O/muscle_chicken_${K}_combined.blend >$H/k.log 2>&1 || true; grep "COMBINED MODEL OK" $H/k.log || { tail -20 $H/k.log; exit 1; }   # 色と線画を1つにまとめたモデル
env/venv/bin/python scripts/104_overlay.py $H/c $H/f $H/o
ffmpeg -v error -y -framerate 30 -start_number 1 -i $H/c/c%03d.png -c:v libx264 -preset slow -crf 14 -pix_fmt yuv420p -movflags +faststart $O/muscle_chicken_${K}_color.mp4   # 線なし・色だけ
ffmpeg -v error -y -framerate 30 -start_number 1 -i $H/o/%03d.png -c:v libx264 -preset slow -crf 14 -pix_fmt yuv420p -movflags +faststart $O/muscle_chicken_${K}_render.mp4; echo VIDEO OK $K
