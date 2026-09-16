# Experiment 01 — 測定結果 / Results

測定日: 2026-09-16、Apple Silicon arm64 / macOS 15.7.2 / Python 3.12.13。
実データ6,033 neurons / 704,549 directed edges、rate model。
これは実行済みの工学実験報告であり、生物学的な制御機構や転移能力の証明ではありません。

## 現行モデルの比較 / Adaptive readout

データ: [experiment01-adaptive](../experiments/experiment01-adaptive/summary.json)。
mixed24 geom、standard身体、最大60秒、seed 11/22/33。
各seedで3訓練episode、その後に別の環境seedで3評価episode。
各条件9評価episodeの平均（独立した学習replicateは3個）。評価中の学習は停止。

| Controller / 条件 | 衝突イベント/episode | 移動距離 m | 探索面積 m² | 継続秒 | 累積reward |
|---|---:|---:|---:|---:|---:|
| Random / 無作為 | 0.889 | 20.526 | 17.000 | 53.317 | 0.632 |
| Heuristic / 規則 | 0.000 | 11.640 | 13.667 | 60.000 | 2.457 |
| MaleCNS fixed / 固定 | 0.667 | 11.038 | 12.556 | 60.000 | 0.640 |
| MaleCNS plastic / 学習後 | 0.778 | 11.041 | 12.667 | 60.000 | 0.416 |

学習前はfixedと一致します。**学習で回避が改善したとは言えません。** 今回は平均衝突が
増え、rewardも低下しました。重みが変わることと、望ましい行動を学ぶことは別です。
標準偏差・全episode・seedはリンク先のJSON/CSVに保持しています。小標本であり有意差や
connectomeの優位性を主張しません。探索面積は水平1mセルの被覆で、3D体積ではありません。

## 上下運動 / Bidirectional motion

[paired validation](../experiments/vertical-validation/summary.json): agile身体、mixed24、
60秒×seed 11/22/33、旧legacyと新adaptiveの同条件比較（計6本）。

| 3 episode平均 | Legacy / 旧 | Adaptive / 新 |
|---|---:|---:|
| 最高高度 m | 2.923 | 2.055 |
| 累積上昇量 m | 2.096 | 2.896 |
| 累積下降量 m | 0.395 | 2.329 |
| 上下反転回数 | 15.67 | 31.00 |
| vertical意図の最大−最小 | 0.198 | 0.491 |
| 衝突数 | 0 | 0 |

反転は実測高度差から求めた速度が±0.03m/sを超えるサンプルの符号変化です。
adaptiveはDNから読み出したvertical driveの持続成分を8秒の指数平均で差し引きます。
外部からsin波、高度目標、ランダム上下指令を加えていません。ゲインも0.30→0.75へ
変更した複合的な工学調整であり、適応だけの因果効果を分離した実験ではありません。
3本で無衝突でも別環境の安全性は保証しません。上表のheld-out比較には衝突があります。

## 飛行・性能 / Flight and performance

- 60秒hover、速度指令、yaw、停止時の制動を実MuJoCoで検証。
- [agility acceptance](../experiments/agility_acceptance.json): 3秒前進指令でstandard 2.32m、agile 4.87m。
- [現行benchmark](../experiments/benchmark-adaptive/benchmark.json):
  60秒simulationを7.94秒、**実時間比7.56倍**、CPU約98%（約1コア）、worker peak RSS約106MiB。
  headless計測。バックグラウンドViewer等が稼働しており、機械全体の隔離benchmarkではありません。
- 6,033 cellsの10Hz binary telemetryは1 packet 12,262bytes、約123kB/s（フレームヘッダー等を除く）。
  初回解剖metadata/positionsは別送です。ブラウザGPU/FPSはこのCPU/RSS値に含みません。

## 因果経路 / Causal checks

全DNをsilenceすると、慣性で機体が即停止するわけではありませんが、神経のActionIntentは
厳密にゼロになります。visual群をsilenceすると同じseedでのvisual入力応答差が消えます。
接続行列は変更せずmaskで介入し、再有効化とresetで応答を再現できます。

[legacy visual lesion](../experiments/lesion/summary.json)は10 paired seed×30秒。
normalは平均衝突0・面積7.1m²、visual silenceは0.7・2.3m²でした。
これは**旧readoutでのモデル内介入**であり、現行adaptiveの結果や生物の実験に流用しません。
Viewerの明るさは実rateであり、合成スパイクの演出はありません。

## 検証境界と次の実験

### 動く物体の検知・反応試験

[moving-obstacle/summary.json](../experiments/moving-obstacle/summary.json):
実MuJoCo球を6m先から0.9m先へ動かし、機体をhover指令で保持した感覚試験では、
前方ray距離が5.55m→0.45m、接近指標が最大1.0へ変化しました。
同じseedで固定物体と比較すると、ActionIntent差の最大ノルムは約0.128〜0.133。
visual群を抑制すると差は厳密に0でした。距離入力が実際の因果経路を通っています。

一方、Brainに操縦させる8秒の接近物体試験（3seed）では、2本で1回ずつ接触しました。
**動く物体へ反応する機構はあるが、確実にかわす能力は未達成**です。
反応試験では出力を操縦へ適用せず、自由飛行試験とは区別しています。
最小距離指標は機体中心から球表面までであり、機体外形の厳密なclearanceではありません。
静止物体条件は遠方に置いた対照なので、その無衝突率を回避性能の比較とは解釈しません。

### センサー構成比較プレビュー

`assets/sensor_lab/scenarios.json`: MuJoCo固定姿勢、半径0.25mの対象球、5軌道×81時刻。
現在相当8ray、前方8×8 ToF、6方向測距を比較し、seed42、距離ノイズ標準偏差0.02m、
sample欠落確率0.02、構成別の仮定した遅延を含みます。実機校正値ではありません。
前方ToFの後側横切り検知割合は0、上方から前方へ降りる球は約0.37、8rayでは約0.17でした。
壁の背後の対象は全構成で0です。指標は配信フレームに評価対象へのray hitがある割合であり、
空間被覆率や画像検出精度・回避成功率ではありません。range/FOV/Hzが異なる構成の複合比較です。

ToFではno echo/out-of-rangeをnullとし、個別valid maskで未知と区別します。
zone中心のrayで近似しているため、有限の受光範囲、反射率、光、透明物、複数反射は未再現です。
前方カメラ画面は同じtelemetry姿勢のThree.js形状再構成で、画像認識の結果ではありません。

自動テスト147件、CEC1/CEC2 binary decoderと用語集JavaScript検証を通過しました。
[実API smoke](../experiments/viewer-api-smoke.json)ではHTTP/WebSocket、ACK付きspeed/silence、
binary recording/replay、consumer切断後のworker継続を確認しました。ユーザーの希望により、最新UIのブラウザ操作・目視確認は
ユーザーが担当します。自動APIテストはUIの視認性やクリック動作の検証を代替しません。

残る限界: 21 simulated cellsのsoma座標欠損、8rayの死角、人工入出力対応、未獲得の自律充電、
未検証の他身体転移。次はcalibration、より多い独立seed、shuffle graph / small RNN対照、
readout適応とgainの分離比較、そして同一BrainでQuadrupedを評価します。

`experiments/experiment01`は旧legacy比較、`experiments/comparison`はさらに古い疎な障害物の
開発記録です。現行モデルの結果と混ぜません。元のログは上書きせず保持しています。
