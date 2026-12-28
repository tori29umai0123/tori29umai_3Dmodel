#!/usr/bin/env bash
# 白黒の線画モデルと動画を作る: scripts/103_line_video.sh date 450 (お披露目は debut 300)
# 描画用モデル→線画モデル→線を取り出す→なめらかにする→焼き込む→描く→MP4
set -euo pipefail; cd "$(dirname "$0")/.."; K=$1; N=$2; O=$(realpath -m ${3:-output_render}); H=${KEEP:-$(mktemp -d)}; [ -n "${KEEP:-}" ] || trap 'rm -r "$H"' EXIT; mkdir -p $H/x $H/f
run(){ local l=$H/log_$1_$2; env/blender.sh -b "$3" -P scripts/$1 -- "${@:4}" >$l 2>&1 || true; ! grep -q "^Traceback\|^Error" $l || { grep -A8 "^Traceback\|^Error" $l; return 1; }; }
par(){ local p=() x; for s in $(seq 1 $1); do run $2 $s "$3" "$4" $(seq -s, $s $1 $N) & p+=($!); done; for x in ${p[@]}; do wait $x || exit 1; done; }
run 98_line_model.py 0 $O/muscle_chicken_${K}_render.blend $H/m.blend
par 4 99_line_extract.py $H/m.blend $H/x; env/venv/bin/python scripts/100_line_smooth.py $H/x $N
TB=scripts/108_line_table_$K.json; if [ -f $TB ]; then CUT=${CUT:-90}; p=(); for s in $(seq 1 $CUT $N); do run 108_line_keep.py $s --factory-startup $H/x $s $((s+CUT-1<N?s+CUT-1:N)) $TB & p+=($!); done; for x in ${p[@]}; do wait $x || exit 1; done   # カット(CUTコマごと)の表に従って、線を引き続ける/引かない
env/venv/bin/python scripts/100_line_smooth.py $H/x $N; fi
run 101_line_bake.py 0 $H/m.blend $H/x $N $O/muscle_chicken_${K}_line.blend
par 5 102_line_render.py $O/muscle_chicken_${K}_line.blend $H/f; [ $(ls $H/f/*_2x.png | wc -l) = $N ] || { echo コマ不足; exit 1; }
env/venv/bin/python scripts/105_specks.py $H/f
env/venv/bin/python scripts/109_line_steady.py $H/x $H/f $H/g $N && cp $H/g/*.png $H/f/ || exit 1   # 前後のコマとの多数決で、数コマだけの出っぱりを消す
ffmpeg -v error -y -framerate 30 -start_number 1 -i $H/f/%03d.png -c:v libx264 -preset medium -crf 14 -pix_fmt yuv420p -movflags +faststart $O/muscle_chicken_${K}_line.mp4; echo LINE VIDEO OK $K
