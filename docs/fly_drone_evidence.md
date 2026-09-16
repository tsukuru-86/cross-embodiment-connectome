# ハエ回路をドローンへ：根拠・実装境界・次の検証

2026-09-16確認。ユーザー提供の技術メモを一次資料と現在のデータに照合した記録。
**採用するのは、機能別の小さな回路から検証する方針。全脳搭載や実機回避の成功を宣言するものではない。**

## 1. 何を採用し、何を保留するか

|提案|根拠と修正|このプロジェクトでの扱い|
|---|---|---|
|LPLC2：looming（像の拡大）検出|放射状外向き運動への選択性と運動の拮抗を生理実験で示す。[Klapoetke 2017](https://www.nature.com/articles/nature24626)|優先候補。ただし現在は画像エンコーダ未実装|
|LC4＋LPLC2→GF|LC4は角速度、LPLC2はサイズ成分をGF経路へ提供するモデル。[Ache 2019](https://www.janelia.org/publication/neural-basis-for-looming-size-and-velocity-encoding-in-the-drosophila-giant-fiber-escape)|今回、実データの接続を監査し、人工刺激とsilencingで試験|
|GF→緊急ロール・最大推力|ハエの離陸選択とクアッドの安全な回避方向は別問題|直接割当は保留。天井や横の障害物へ衝突させる可能性がある|
|DNa02→yaw|左右活動差と旋回の対応は歩行研究に根拠がある。[eLife](https://elifesciences.org/articles/102230)|ドローンへの符号・ゲイン・遅延は工学的仮説として校正する|
|腹側optic flow調節|昆虫型OF調節器を飛行ロボットで検証。[Franceschini 2007](https://doi.org/10.1016/j.cub.2006.12.032)|次段階の独立baseline。現行Brainへ隠して混ぜない|
|70KB・96.1%|[Liu et al. preprint](https://arxiv.org/abs/2509.13827)が報告するColias地上ロボットのモデル容量と衝突検出成功率|ドローン飛行成功率でも、搭載計算機全体のメモリでもない。未再現|
|多ターゲットmLPLC2|[2025 preprint](https://arxiv.org/abs/2504.04477)は航空ロボット映像等で評価|映像評価と閉ループ自律飛行の実証を区別する|
|OppLoD|[2023 preprint](https://arxiv.org/abs/2302.10284)の放射方向拮抗モデル|比較候補。今は未実装|

Acheのサイズ項は単に「生のサイズにGaussianを掛ける」と決め打ちしない。
今回の入力は論文の式を再現したものではなく、0〜1の無次元の人工入力である。
GFのrate変化を「1スパイク」「緊急発火」と表示しない。

### ライブラリ／デモの扱い

- [flybrain PyPI](https://pypi.org/project/flybrain/)は第三者実装。確認したv0.1.0はCPU/NumbaまたはNVIDIA CUDA/CuPyを使用。
  掲載CPU/RTX速度をM2の性能としない。「step」の定義を揃えず生物時間の実時間比へ換算しない。
  データの既定保存先は`~/fly-data`なので、本プロジェクトの外部書込み禁止とも調整が必要。今回は導入しない。
- [neurosight](https://pypi.org/project/neurosight/)の一次配布ページ取得はこの確認時に失敗。
  15MB・45〜50FPS・対応API・M2での動作は未検証。新たな依存関係にはしない。
- Zhaoらの[論文](https://pmc.ncbi.nlm.nih.gov/articles/PMC10073940/)は候補として保持するが、本文取得が遮断されたため細部の再確認は未了。
- c10ned、boat.horse、SNS/RedditはI/O仮説を探す手掛かり。査読実証として扱わない。
  「網膜注入は必ず失敗」「120msが普遍的最適値」「dopamine刺激があれば学習成立」は採用しない。
  学習の主張には重み更新の記録と非学習・報酬シャッフル対照が必要。

## 2. 現在のsubsetに本当にあるもの

`data/processed/malecns_v1.npz`（MaleCNS v1.0、6033細胞）のannotationを使用。

|細胞型|細胞数|DNp01への直接接続ペア|その注釈シナプス数|
|---|---:|---:|---:|
|LC4|126|126|6362|
|LPLC2|185|185|4862|
|DNp01 / GF|2|—|—|
|DNa02|2|—|—|

GFのIDは10001（R）、10010（L）。全対象IDは試験summaryのauditに保存。
T4/T5・HS/VS・LC10というprefix、LLPC1というexact typeは**この選択subsetにはない**。
MaleCNS全体に存在しないという意味ではない。類似した名前の細胞を勝手に代用品としない。
接続ペア数とシナプス数は別の単位であり、方向と両端のIDを保持する。

## 3. 実装した神経刺激試験

```bash
./scripts/validate_visual_circuit.sh
# 既存結果を上書きしない。再試験は未使用の出力先を指定
./scripts/validate_visual_circuit.sh --side L --output experiments/visual-circuit-left
./scripts/test.sh tests/test_visual_circuit.py -q
```

入力 → 実際のLC4/LPLC2細胞 → 固定MaleCNS再帰接続 → 実際のDNp01/DNa02 rateを記録する。
`VisualCircuitProbeBrain`は隔離された試験用subclass。飛行modeには登録しない。
外部駆動だけを交換し、従来のrate方程式・固定重み・伝達物質の符号仮定を利用する。
計算されたActionIntentは捨て、身体・モーターへ送らない。カメラ画像も距離センサーも入力しない。

- 8条件 × 入力強度0.1/0.4/0.8 = 24条件。それぞれ同じ介入・seed・初期状態の無刺激対照付き（計48軌跡）。
- seed11、noise0、plasticity off。0〜1秒baseline、1〜1.4秒刺激、1.4〜2秒回復。
- 記録100Hz、rate積分100Hz。時刻はstepの終了時刻。実測発火Hzとは異なる。
- LC4のみ、LPLC2のみ、両方、LC4抑制、LPLC2抑制、両入力抑制、GF抑制、全再帰gain0を比較。
- 各介入の無刺激対照との差を取る。lesionで変わる基礎活動を刺激応答と誤認しないため。
- `summary.json`にgraph/code SHA256、実行時commit、UTC、設定、ID、接続数を保存。
  実行時の未commit変更もsource SHAで特定する。各NPZは入力・時刻・細胞ID/型/左右・刺激/対照のrate全軌跡。
  NPZはローカル保持（Git対象外）、同じコマンドで再生成可能。

### 測定結果（両側刺激、強度0.4）

|条件|GF R：刺激中平均差|GF L：刺激中平均差|
|---|---:|---:|
|LC4のみ|+0.044998|+0.035158|
|LPLC2のみ|+0.053075|+0.029257|
|両方|+0.089756|+0.060303|
|両入力細胞を抑制|0|0|
|GFを抑制|0|0|
|再帰接続を無効化|0|0|

値は無次元rateの「刺激−対照」。左右差の存在だけで旋回方向を決められない。
片方の入力を抑制した場合の残存応答もsummaryに保存。
結果：[summary](../experiments/visual-circuit/summary.json)。

**言えること：** この簡略モデルで、選択した実配線を介して人工入力がGFへ伝わる。
**言えないこと：** 映像からのloom検出、生理学的発火の再現、経路固有の優位性、回避成功、実機安全性。
全接続offは信号経路の対照であり、degree-preserving shuffleや小型RNNとの性能比較ではない。
noise0の決定論的smoke testなのでseedを増やして独立した生物学的反復と数えない。

## 4. 小さな機体へ向けた次の順序

1. **画像入力の検証**：前方の実MuJoCo camera frame → 軽量flow/loom。
   現在のThree.js FPVは見た目のpreviewであり、Brainの画像入力ではない。
   ray距離微分から作る既存loom-like信号は別物としてログする。
2. **誤検出試験**：正面接近、横切り、離反、自機yaw/roll、低texture、照明変化、複数物体。
   IMUによる回転補償、coherence（運動方向の整合性）、時間積分を個別ablation。
   false positive/negative、検出遅延、到達前の余裕時間を測る。120ms固定を前提にしない。
3. **同一入力の比較**：軽量loom engineering baseline対LC4/LPLC2注入→GF/DN readout。
   同じ画像/IMU/遅延/速度制約、heldout seed、神経silencing、graph shuffleで評価。
   制御を出すactive modeと、ログのみのshadow modeを必ず表示する。
4. **身体に合わせる**：GFを直接最大推力にしない。ActionIntent → Body Adapter → 従来FCという分離を維持。
   衝突回避方向・制動距離・機体寸法・天井/床クリアランス・timeoutを検証。
   PX4等のvelocity/attitude/rate commandは単位も制約も異なるので、機体未定の汎用cmd_vel対応表は作らない。
5. **搭載性能計測**：まずM2、後に選定CPUで前処理込みのp50/p95遅延、RAM、消費電力を測定。
   機上は軽量encoder＋反応回路、全脳/大subsetは研究用companionという分離を候補とする。
   通信断でも従来FCが安全に動く必要がある。今回は実機や外部FCを操作しない。

`ω ≈ Vx/h`は「速い／地面に近いほど床模様が速く流れる」という近似。
flowだけから速度と高さをそれぞれ一意に測れる式ではない。hoverや無地の床では情報が乏しい。
したがって当面はIMU＋下向き測距を残し、前方cameraの死角を追加測距か移動制限で扱う。
イベントカメラは候補だが、重量・電力・照明条件・対応encoderを比較する前に採用を確定しない。

## 5. 初学者の読み方

- **Looming / 接近による像の拡大**：画像内の模様が外へ広がる現象。物体の実距離そのものではない。
- **Optic flow / 視覚流**：画像上の動き。物体が動く場合も、自機が回転する場合も生じる。
- **Radial opponency / 放射方向の拮抗**：外向き運動を促進し、逆向き等を抑制する計算。単なる「画像差分が大きい」とは違う。
- **Feature injection / 特徴層への注入**：カメラの全画素ではなく抽出した特徴を選んだ神経群へ渡す。生体入力の完全再現ではない。
- **Shadow mode / 並走記録**：神経は動くが操縦権を持たない。行動を操縦したという証拠にはならない。
- **Paired control / 対応対照**：同じ初期状態と介入のまま、刺激だけ有無を変える比較。

Web解説：[基礎リファレンスの追加章](http://127.0.0.1:8765/viewer/foundations.html#fly-drone)。
