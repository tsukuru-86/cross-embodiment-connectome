# Cross-Embodiment Connectome — Experiment 01 学習ガイド

Web版は `/viewer/learn.html`、ライブダッシュボードは `/` で開く。

追加解説: [障害物の検知・反応・回避とマウス操作](obstacle_sensing.md)。
カメラではなく8方向・最大8m・20Hzの仮想測距を使い、近さと接近指標をBrainへ入力する。
動かせる球は実際のMuJoCo測距・接触対象で、マウス位置はBrainへ渡さない。

> Can an evolved biological connectome learn to inhabit and control an
> artificial body that it never evolved to possess?

この実験の中心課題は、MaleCNS由来の接続構造を持つBrain Coreを、進化上経験して
いない人工身体へ接続できるかである。ドローンを上手に飛ばすことだけが目的ではない。
BrainとBodyの境界を保ち、同じ `ActionIntent` を四足・六足などへ移せる実験基盤を作る。

## 1. 何をシミュレートし、何を表示するか

- Brain Core: 6,033 neurons / 704,549 directed connections
- 内訳: descending 1,314、navigation/CX 2,950、selected visual 1,257、intermediate 512
- 3D解剖表示: 位置情報を持つ139,662 somaの文脈
- ActionIntent: forward、lateral、vertical、yaw、urgencyの5次元

139,662個の表示点すべてをシミュレートしているわけではない。活動を更新するのは
6,033個で、残りは解剖学的位置関係を示す灰色のcontextである。位置のないactive cellに
架空の座標は与えない。

処理グラフは公式MaleCNS v1.0から抽出した部分グラフであり、全MaleCNSではない。
選択外ニューロンとその接続は含まれない。

## 2. 層構造

```text
MuJoCo Environment
  → SensorFrame: IMU / body velocity / 8 rays / battery / scalar beacon
  → Sensor Adapter: 25 normalized features
  → MaleCNS Brain Core: sparse recurrent rate dynamics
  → descending neuron pools
  → ActionIntent: 5 bounded values
  → Drone Adapter: velocity / altitude reference / yaw rate
  → Low-level controller: attitude and four-motor allocation
  → MuJoCo quadrotor
```

Brainはworld position、dock coordinates、rotor thrust、MuJoCo objectを受け取らない。
Body Adapterは障害物回避判断を持たず、意図を身体コマンドへ翻訳する。別身体へ移るときは
ActionIntentより下をgait controllerなどへ交換する。

物理は標準200 Hz、action/sensorは20 Hz、神経積分は100 Hz以上で動く。描画fpsは
物理計算から独立している。

## 3. 今、1 decisionで何が起きるか

1. 身体がIMU、身体中心速度、8方向距離、battery、scalar beaconを測る。
2. 距離をproximity、距離変化をlooming-like信号にして25特徴を作る。
3. 入力、接続行列、baseline、adaptation、neural noiseからrateを更新する。
4. 1,314 DNを32 poolと平均値へまとめ、ActionIntentへdecodeする。
5. Drone Adapterが意図を速度・高度・yawへ変換し、低レベル制御が4ローターを駆動する。
6. outcome、reward、collision、battery、rateを次の観測とrecordingへ残す。

## 4. Rate modelはspike modelではない

各ニューロンは0〜1のdimensionless rateを持つ。

```text
tau_r dr/dt = -r + clip(tanh(0.16 + g W r + B u - 0.35 a + noise), 0, 1)
tau_a da/dt = (r - resting_reference) - a
```

Viewerのrate rasterは実際のrateを量子化したheatmapであり、真の発火spike、Hz、膜電位
ではない。明るいpixelを「1 spike」と読んではいけない。

`W` のトポロジーとsynapse count比は公式データ由来だが、次は工学的な仮定である。

- rayからvisual cellへの電極対応。解剖学的sideは保持するがretinotopyは未検証。
- proprioception、energy、beaconからCX cellへの対応。
- transmitter signとrate time constants。
- DNの32 poolと5次元readout。
- type別相関neural noise。

現在のadaptive vertical readoutは、DNから投影したvertical driveから8秒時定数のEWMA
tonic driveを引き、0.75 scaleでvertical intentへ使う。これは持続的な上昇biasを抑えつつ
変動を残すengineered decoderであり、生物学的vertical motor code、時間oscillator、高度rule
ではない。historical comparisonにはlegacy vertical readout（scale 0.30）の結果が含まれるため、
readout modeを区別して読む。

2026-09-16の3 paired seeds × 2 modes、各60秒の検証では全6 runが衝突0だった。adaptiveは
mean累積上昇2.896 m／下降2.329 m、mean max z 2.055 m、vertical velocityの方向反転31.0回、
legacyは2.096 m／0.395 m、2.923 m、15.67回だった。反転は±0.03 m/sを越える符号変化である。
これは上下レパートリーとdriftの工学的検証であり、生物学的vertical controlの証明ではない。

## 5. ActionIntentと身体速度

全intentは `[-1, 1]`。

| intent | Droneでの意味 |
|---|---|
| forward / lateral | 現heading基準の水平速度 |
| vertical | climb/descentと積分高度参照 |
| yaw | yaw rate |
| urgency | 非負部分が速度scaleへ影響 |

`vertical = 0` はmotor停止ではなく高度参照の保持を意味する。Dashboardのbody speed
multiplierは0.25×〜1.5×で、同じActionIntentの水平速度とyaw envelopeを変える身体側の
介入である。1倍より上でもverticalは増速しない。Brainを高速化したりActionIntentを
作り直したりせず、値はtelemetryへ記録される。

## 6. Brain Viewerの読み方

- **Artificial body**: 機体と障害物。映像1回ではなくcollisionと複数episodeを見る。
- **MaleCNS anatomy**: 灰色はcontext、色付きsubsetの明るさはrate。
- **Neuron inspector**: body ID、type、side、group、1–2 hopのbounded connection query。
- **Telemetry**: time、speed multiplier、battery、reward、collision、neural mean、ActionIntent。
- **Rate raster**: actual quantized rates。spike rasterではない。
- **Replay**: 保存frameのclient-side再生。live workerのBrain状態や時刻を変えない。

Replay中はlive controlを無効にし、過去の観察と現在への介入を混同しない。

## 7. Silence介入

Silenceは指定neuron/populationのrateを各neural substepで0に固定し、DN readoutから除外する。
CSR接続を削除・変更しない。Enableで可逆的に戻せる。

因果比較は同じbrain seed、environment seed、layoutでnormalとsilencedをpairにする。
Visual silenceで挙動が変わることは現在の経路への因果的関与を示すが、それだけで生物学的
機能や適応的障害物回避を証明しない。全DNをsilenceした検証では、感覚入力とnoiseが
あってもActionIntentが厳密に0になる。

## 8. 現時点で言えること

- 感覚入力はconnectome経路を通ってDNとActionIntentを変える。
- recurrent gainを0にするとvisual/navigation入力のDN・action差が0になり、直接の
  sensor-to-action bypassがない。
- baseline、recurrent dynamics、neural noiseから明示的random walkなしに活動が変化する。
- historical legacy-readout評価（2026-09-16、9 evaluation episodes）ではfixedとplasticの
  mean collision eventsはともに0.33で、plasticityによる衝突低減利益は見えていない。
  adaptive-readout rerunとは分け、最新値は `docs/results.md` を参照する。
- Dock hardware、scalar beacon、contact chargingは実装済みだが、自律的な接近・着陸・
  充電・再出発は学習できたとは言えない。historical評価のcharging successは0だった。

感覚応答、weight change、collision-free hoverは、学習済み回避や別身体への転移の証明ではない。

## 9. Experiment 02

1. 左右looming、latency、sign、gain sweepで入出力mapを校正する。
2. degree-preserving shuffled graph、zero recurrence、no noise、matched RNN/SNNを加える。
3. training seedとdurationを増やし、held-out paired effect sizeとuncertaintyを報告する。
4. Dock課題をapproach、landing、charge completion、departureへ分解する。
5. 同じActionIntentでQuadruped Adapterへ移し、frozen transfer、fresh readout、limited
   adaptationを別条件として比較する。

## 10. 観察のための問い

1. 機体の動きはBrain由来か、baselineまたは身体制御由来か？
2. 衝突0は、単に動かなかった結果ではないか？ distanceとexplored areaはどうか？
3. Silence前後は同じseed・sceneで比較されているか？
4. 表示された活動はsimulated subsetか、灰色contextか？
5. 結果はcurrent adaptive readoutか、historical legacy readoutか？
6. 1 episodeの映像ではなく、paired multi-seed metricsがあるか？

## 11. 用語

- **Connectome**: ニューロン間接続グラフ。
- **Rate**: 0〜1の連続状態。spike countやHzではない。
- **DN**: descending neuron。DN poolをActionIntent readoutに使う。
- **CX**: central complex。heading/navigationに関係する領域群を含む分類。
- **ActionIntent**: body-independentを目指す5次元の行動意図。
- **Plasticity**: 現在は5×33 DN-to-intent readoutのみのreward-modulated更新。
- **Replay**: 保存済みtelemetryの再生。live simulationを変更しない。

Web版にはIMU、gyro、accelerometer、ToF、FOV、optical flow、latency、Hz、resolution、
monocular/stereo、occlusion、ground truth、sensor fusion、connectome、rate、DN、readout、
plasticity、TTC、dropout、ego rotation、ActionIntentの検索可能な初心者用語集がある。
各項目は例、単位、よくある誤解、このprojectでの意味を分けて説明する。

## 12. 実機センサーへの移行

推奨する最初の屋内構成は、flight-controller IMU、down ToF、down optical flow、front
low-resolution monocular camera、front 8×8 multizone ToFである。cameraは記録と将来の
wide-field/appearance入力に含めるが、現行Brainは画像を入力していない。幾何previewも
画像認識の検証ではない。

front-onlyでは、back/lateral/upも出せる現Brainの全運動を監視できない。rear / side / up
sensingを足すか、未観測方向へのmotion constraintを検証する。欠測をclearと扱わず、
`valid`、`quality`、`timestamp`、`age`をSensor Adapterより前で保持する。

Brain Coreは現在Macで動作し、小型MCUでの性能を未測定である。初期実機はonboard flight
controllerが高速安定化とfailsafeを担当し、Mac Brainをoffboard接続する。全onboard化は
CPU/RAM/latency/power profile後の課題とする。

現MuJoCo bodyは1kg、arm 0.23mで、20–50g級microdroneの実現性を検証していない。
mass、inertia、thrust、payload、powerを実機ごとに再計算する。具体的候補、一次資料、
rolling-shutter camera、ToF環境光、停止距離、AI-deck tooling注意は
[hardware_sensors.md](hardware_sensors.md)を参照する。

## Sources

- [MaleCNS official project](https://male-cns.janelia.org/)
- [MaleCNS v1.0 official downloads](https://male-cns.janelia.org/download/)
- [Authors' supplemental repository](https://github.com/flyconnectome/2025malecns)
- [Westeinde et al., Nature 2024](https://www.nature.com/articles/s41586-024-07039-2)
- [Mussells Pires et al., Nature 2024](https://www.nature.com/articles/s41586-023-07006-3)

データのattribution、license、source checksumは `data/processed/malecns_v1.json`、実装上の
科学的境界は `docs/malecns_integration.md` を参照する。
