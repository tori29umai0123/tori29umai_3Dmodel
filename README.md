# 筋肉ニワトリ 3Dモデル 配布データ

トゥーン調の筋肉ニワトリの3Dモデルです。配信・ゲーム用の軽いモデルと、アニメ描画用のモデル(動き付き2種類を含む)が入っています。
画像テクスチャは使わず、色はすべて材質の色です。

## とりにくアバターの四面図

[![筋肉ニワトリの全身を同じ縮尺で並べた四面図](images/preview/avatar_4views.webp)](images/avatar_4views.png)

左から **正面・左向き・背面・右向き**。描画用モデルを平行投影でレンダリングしました。

[四面図の原寸PNG（3278 × 1800）](images/avatar_4views.png)　｜　[アバターの描画用モデル](output_render/muscle_chicken_combined.blend)

## 動画

画像をクリックすると、元の画質の動画(mp4)を開けます。

### お部屋デート

[![お部屋デートの動画](videos/muscle_chicken_date_room.webp)](videos/muscle_chicken_date_room.mp4)

### 筋肉ポーズ

[![筋肉ポーズの動画](videos/muscle_chicken_debut_render.webp)](videos/muscle_chicken_debut_render.mp4)

### 元の動画とモデルの比較

左から、入力にしたターンテーブル動画、配信・ゲーム用モデル、ワイヤーフレームです。

[![元の動画とモデルの比較](videos/compare_lite.webp)](videos/compare_lite.mp4)

## どれを開けばいい?

| やりたいこと | ファイル |
|---|---|
| 配信ソフトでアバターとして使う | `output_game/muscle_chicken_lite.vrm` |
| ゲームエンジンに読み込む | `output_game/muscle_chicken_lite.fbx` |
| Blenderで開く・自分で動きを付ける | `output_game/muscle_chicken_lite.blend` |
| 好きなポーズで、線画つきの絵を描く | `output_render/muscle_chicken_combined.blend` |
| 筋肉ポーズの動画を描く(縦長・青バック) | `output_render/muscle_chicken_debut_combined.blend` |
| お部屋デート動画を描く(横長・部屋の背景つき) | `output_render/muscle_chicken_date_room.blend` |
| このようなモデルの作り方を知る | [`knowhow/README.md`](knowhow/README.md) |
| おまけ・人物なしの部屋に自分のアバターを置く | [toriniku_room.blend](output_render/toriniku_room.blend) |

## 動作環境

- 作成と確認に使ったのは **Blender 4.1** です。4.2以降では、描画の仕組みやグリースペンシル(輪郭線)の扱いが変わっているため、見え方が変わることがあります(未確認)
- `scripts/render.py` はBlenderだけで動きます
- 動きや動画を作り直すスクリプトには、ほかに bash・ffmpeg・Python(numpy、scipy、pillow)が必要です

## 中身

```
output_game/
  muscle_chicken_lite.blend             配信・ゲーム用(ボーン・表情・筋肉シェイプ入り)
  muscle_chicken_lite.fbx               同じモデルのFBX
  muscle_chicken_lite.vrm               同じモデルのVRM(VRM 0.x・Tポーズ・揺れ物と輪郭線の設定入り)
output_render/
  muscle_chicken_combined.blend         描画用のベースモデル(色+線画)
  muscle_chicken_debut_combined.blend   筋肉ポーズの動き付き(1080×1920・30fps・300コマ)
  muscle_chicken_date_room.blend        お部屋デートの動き+部屋(1920×1080・30fps・450コマ)
  toriniku_room.blend                   人物なしの部屋（室内・真上のカメラ付き）
images/                                 アバターの四面図と部屋のレンダリング（PNG）、表示用の縮小版（WebP）
scripts/                                描画と動画作りのスクリプト
videos/                                 紹介用の動画(mp4)と、説明書に表示する軽い版(webp)
knowhow/                                作り方の知見集と参考スクリプト
env/blender.sh                          スクリプトからBlenderを呼ぶための入口
RENDERING.md                            描き方・線・合成の詳しい仕様
requirements.txt                        Pythonのライブラリ
LICENSE.txt                             利用条件(CC0 1.0)の全文
```

**フォルダの名前と並びは変えないでください。** スクリプトがこの並びを前提にしています。

---

## 1. 配信・ゲーム用モデル

| 項目 | 内容 |
|---|---|
| 大きさ | 高さ約1.76m(とさかの先まで)。1単位=1m、Zが上、正面は−Y |
| 面の数 | 13,476三角形(Head 2,446 / Body 5,170 / Accessories 5,860) |
| オブジェクト | `Head`(顔・とさか・目) `Body`(胴から爪先) `Accessories`(頭巾・襟・ベルト・腰布・腕輪・足環) |
| ボーン | 55本(うち揺れ物12本)。`.vrm` には、対応するアプリを増やすため指先の骨も足してあります(動かしても形は変わりません) |
| 姿勢 | `.blend` と `.fbx` はAポーズ、`.vrm` はTポーズ |

`_L` はキャラクターの左、`_R` は右です。`.fbx` と `.vrm` では、オブジェクト名が `Head_Mesh` `Body_Mesh` `Accessories_Mesh` になります(骨の `Head` と同じ名前だと、Unityで人型として認識されないため)。

### VRM(`muscle_chicken_lite.vrm`)

VRM 0.x形式です。VRM 1.0だけに対応したソフトでは読み込めません。

| 項目 | 内容 |
|---|---|
| 表情 | まばたき(左右別も)、あいうえお、`Joy`(笑顔の閉じ目)、`Fun`(笑顔+口を開ける)、視線の上下左右 |
| 筋肉 | `Flex_All`(全身)と、`Flex_Biceps` など部位ごと。独自の表情として入っています |
| 揺れ物 | とさか・頭巾の垂れ・前垂れ。体への当たり判定つき |
| 見た目 | MToon。黒い輪郭線つき |

- `Angry` と `Sorrow` は枠だけで、顔は変わりません。「あいうえお」は口の開き具合の違いだけです
- `Joy` や `Fun` を出している間は、自動まばたきを止めてください。まぶたの動きが重なって形が崩れます
- `Body` の `UnderSkirt` は、はじめから形に反映してあります(キーはありません)
- 使ってよい人・商用利用などの許諾情報がファイルの中にあり、多くのソフトで読み込み時に表示されます。このファイルはCC0で、だれでも自由に使える設定です。改変版を別の条件で配るときなどは、`scripts/116_vrm.py` の先頭の `META` を書き換えて、次のコマンドで作り直します

```bash
blender -b output_game/muscle_chicken_lite.blend -P scripts/116_vrm.py
```

### FBX(`muscle_chicken_lite.fbx`)とほかの形式

glTFなどが必要なときは、Blenderの「ファイル → エクスポート」で、シェイプキーも一緒に書き出してください。

- 色は材質の「ベースカラー」に入っています。アニメ調に見せるには、書き出した先でUnlitやトゥーンのシェーダーを割り当てます
- 筋肉の黒い線は面でできているので、そのまま出ます。外側の輪郭線は(VRM以外では)出ないので、書き出した先のアウトライン機能を使ってください
- ボーン名は `Hips` `Spine` `Chest` `UpperChest` `Neck` `Head` `UpperArm_L` … で、Unityのヒューマノイドに対応づけやすい名前です。指は1本につき2節です。目のボーンはなく、視線はシェイプで動かします

Blenderで輪郭線を見たいときは、各オブジェクトのモディファイア `Outline` をオンにします(最初はオフです)。

### 表情(`Head` のシェイプキー、0〜1)

| 名前 | 動き |
|---|---|
| `Blink` `Blink_L` `Blink_R` | まばたき |
| `EyeSmile` `EyeSmile_L` `EyeSmile_R` | 笑顔の閉じ目(^ ^) |
| `MouthOpen` | 口を開ける |
| `LookUp` `LookDown` `LookLeft` `LookRight` | 視線。上下と左右は一緒に使えます |

同じまぶたを動かすので、`Blink` 系と `EyeSmile` 系の合計が1を超えないようにします。`Blink` と `Blink_L` のような、両目用と片目用の同時使いも避けてください。

### 筋肉(`Body` のシェイプキー、0〜1)

`Flex_○○` を上げると、その筋肉が盛り上がります。`Flex_Abs`(腹筋)以外は左右別です。

`Biceps`(力こぶ) `Triceps`(二の腕の裏) `Forearms`(前腕) `Delts`(肩) `Pecs`(胸) `Traps`(首の後ろ〜背中) `Lats`(背中) `Abs` `Obliques`(脇腹) `Quads`(前もも) `Hamstrings`(裏もも) `Calves`(すね・ふくらはぎ)

### 布のためのシェイプキー

| 名前 | 使い方 |
|---|---|
| `Body` の `UnderSkirt` | **いつも1のままにします。** 肌が腰布から突き出るのを防ぎます。書き出した先でも1か確かめてください |
| `Accessories` の `HoodHem_L` `HoodHem_R` | 首をかしげて頭巾のすそが肩に刺さるときに上げます |

### 揺れ物のボーン

| ボーン | 場所 |
|---|---|
| `Comb1`〜`2` | とさか |
| `HoodStrap1`〜`3` の `_L` `_R` | 頭巾の左右の垂れ |
| `Apron1`〜`4` | 腰の前垂れ |

`.blend` と `.fbx` には揺れの設定は入っていません(VRMには入っています)。使うソフトの揺れ物機能(スプリングボーンなど)に、根元のボーンから割り当ててください。

---

## 2. アニメ描画用モデル

色と線画を別々に描いて、重ねる方式です。光や影は使いません。

### いちばん簡単な描き方

```bash
blender -b output_render/muscle_chicken_debut_combined.blend -P scripts/render.py -- 出力先           # 全部
blender -b output_render/muscle_chicken_date_room.blend      -P scripts/render.py -- 出力先 1-90      # 1〜90コマ
blender -b output_render/muscle_chicken_date_room.blend      -P scripts/render.py -- 出力先 150,330   # 指定のコマだけ
```

出力先に、次の連番PNGができます。

| フォルダ | 中身 |
|---|---|
| `color/` | 色だけ(部屋の背景は色のほうに入ります) |
| `line/` | 白地に黒の線画 |
| `final/` | 重ねた完成の絵 |

動画にするには:

```bash
ffmpeg -framerate 30 -start_number 1 -i 出力先/final/%04d.png -c:v libx264 -crf 14 -pix_fmt yuv420p 動画.mp4
```

途中のコマから描いたときは、`-start_number` を最初のコマの番号にします。

### Blenderの画面から描く

「レンダー → アニメーションレンダリング」でも、コンポジターで色・線画・完成の3種類が出る設定にしてあります。**ただし、この方法は通常版のBlenderで動作を確かめていません。** うまくいかないときは `render.py` を使ってください。

- 画面右上のビューレイヤーで、`Combined`(両方・確認用) `Color`(色だけ) `Line`(線画だけ)を切り替えられます
- 出力は `.blend` と同じ場所の `○○_combined_frames/` です。`muscle_chicken_date_room.blend` の出力先は `muscle_chicken_date_combined_frames/` になります

### ポーズや動きを変えるとき

| ファイル | 線画 |
|---|---|
| `muscle_chicken_combined.blend` | ポーズやカメラを変えると、輪郭線も付いてきます |
| 動き付きの2つ | 輪郭線を1コマずつ焼き込んであります。**ポーズやカメラを変えても線は付いてきません。** 変えたら次の「3. 動画を作り直す」の手順で作り直します |

### 背景を切り抜く・差し替える

`color/` の絵だけを青で切り抜き、背景に置いてから、`line/` を「乗算」で重ねます。`final/` を切り抜くと、線のふちに青が残ります。

### 部屋について

- 部屋は `Room` コレクションにまとまっています。家具は `Room_Sofa` `Room_Bed` のように分かれています
- カメラと人物の間に入る家具や壁は、カットごとに自動で隠れます(表示・非表示のキー)
- 人物が家具に埋もれて見えないよう、`RoomPush` で部屋全体をカメラから奥へ下げています。部屋を実寸で見たいときは、`RoomPush` の動きを消して、位置0・拡大1にします

---

## 3. 動画を作り直す(上級者向け)

動きを直して、線画のちらつき対策まで入れた動画を作る手順です。Linuxで確認しています(Windowsでは動作未確認です)。

### 準備

```bash
python3 -m venv env/venv
env/venv/bin/pip install -r requirements.txt
export BLENDER=/Blenderの場所/blender      # blender コマンドが使えるなら不要
```

### 手順

```bash
# 1. 動きを付ける(配信・ゲーム用モデルから作る)
env/blender.sh -b output_game/muscle_chicken_lite.blend -P scripts/85_debut_anim.py    # 筋肉ポーズ
env/blender.sh -b output_game/muscle_chicken_lite.blend -P scripts/88_date_anim.py     # お部屋デート

# 2. 線画を作って描き、動画にする
bash scripts/97_render_video.sh debut 300
bash scripts/97_render_video.sh date 450

# 3. 部屋の背景を付ける(お部屋デートだけ。人物の絵から描き直す)
bash scripts/115_room_video.sh
```

- **`output_render/` の同じ名前のファイルは上書きされます。** 先にフォルダごと控えを取ってください
- 試すときは `bash scripts/97_render_video.sh debut 6 試し先` のように、少ないコマ数(5以上)と別の出力先を付けます
- 何コマも並列で描くので、メモリが少ないマシンでは時間がかかります

### どこを直すか

| 直したいもの | 場所 |
|---|---|
| 筋肉ポーズの姿勢・カメラ・筋肉の強さ | `scripts/85_debut_anim.py` |
| お部屋デートの姿勢・カメラ・表情 | `scripts/88_date_poses.py` |
| 線の太さ・消す線 | `RENDERING.md` の6章 |
| 部屋の家具・色・小物 | `scripts/113_room.py`(座面とベッドの高さは人物に合わせてあります) |

お部屋デートの線の選び方は `scripts/108_line_table_date.json` に頂点番号で書いてあります。ポーズ・カメラ・メッシュを大きく変えたら、このファイルを外すと自動の判定だけで線を引きます。

### スクリプト一覧

| ファイル | 役割 |
|---|---|
| `render.py` | 色・線画・完成の連番を描く(単体で使える) |
| `85_debut_anim.py` | 筋肉ポーズの動きを作る |
| `88_date_anim.py` `88_date_poses.py` | お部屋デートの動きを作る / 姿勢の表 |
| `94_render_model.py` | 配信・ゲーム用から、描画用モデル(色だけ)を作る |
| `95_render_passes.py` | 色の絵を描く |
| `97_render_video.sh` | 94〜109番を通して、動画とモデルを作る |
| `98_line_model.py` | 線画モデルを作る |
| `99_line_extract.py` `100_line_smooth.py` `108_line_keep.py` `101_line_bake.py` | 線を取り出し、ちらつきを抑えて、モデルに焼き込む |
| `102_line_render.py` `105_specks.py` `109_line_steady.py` | 線画を描き、小さな点や出っぱりを消す |
| `103_line_video.sh` | 98〜109番を通す(97番から呼ばれる) |
| `104_overlay.py` | 色と線画を重ねる |
| `106_combined_model.py` | 色と線画を1つのモデルにまとめる |
| `113_room.py` `114_room_overlay.py` `115_room_video.sh` | 部屋を作る / 重ねる / 動画にする |
| `116_vrm.py` | VRMを作る(単体で使える) |
| `colors.py` | 色の一覧 |

---

## 利用条件

作者: **tori29umai**(X: [@tori29umai](https://x.com/tori29umai))

このフォルダのモデル・動き・動画・スクリプト・文書は、すべて [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/deed.ja) で公開しています。作者は、法律で認められる範囲で著作権などの権利を放棄しています。

| 使い方 | |
|---|---|
| 個人・法人での利用、配信、動画、ゲームへの組み込み | できます |
| 商用利用 | できます |
| 改変、改変したものの公開 | できます |
| 再配布、販売 | できます |
| クレジット表記・連絡 | 必要ありません(していただけるとうれしいです) |

無保証です。使ったことで起きた問題について、作者は責任を負いません。全文は `LICENSE.txt` にあります。

---

## おまけ　とりにくルーム

「お部屋デート」の舞台を、人物なしで使えるようにしました。好きなアバターを置いたり、家具を動かして模様替えしたりできます。

[![窓を正面に、左にソファ、右にベッドを配置したとりにくルームの広角レンダリング](images/preview/wide.webp)](images/room/wide.png)

**[部屋だけをダウンロード（.blend・約5.7 MB）](https://github.com/tori29umai0123/tori29umai_3Dmodel/raw/refs/heads/main/output_render/toriniku_room.blend)**　｜　[広角画像の原寸PNG](images/room/wide.png)

| 室内からの眺め | 真上から見た間取り |
|:---:|:---:|
| [![入口から窓側を見た室内](images/preview/interior.webp)](images/room/interior.png) | [![入口を下、窓を上にした平行投影図](images/preview/overhead.webp)](images/room/overhead.png) |
| [室内 PNG · 2600 × 1900](images/room/interior.png) | [間取り PNG · 2200 × 2000](images/room/overhead.png) |

Blender 4.1.1 で確認しています。ファイルを開いて **F12** を押すと室内を描画できます。真上から見るには、シーンプロパティのカメラを `Interior` から `Plan` に切り替え、出力サイズを 2200 × 2000 にしてください。

広角画像では入口側の壁とドア、手前の棚・鉢植え・キャビネットを非表示にしています。配布ファイルにはすべて入っています。
