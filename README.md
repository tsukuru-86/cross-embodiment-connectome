# Cross-Embodiment Connectome — Experiment 01

引き継ぎ・再開時は **[docs/HANDOFF.md](docs/HANDOFF.md)** →
[STATE](docs/STATE.md) → [ARCHITECTURE](docs/ARCHITECTURE.md) →
[INTERFACES](docs/INTERFACES.md) の順に確認してください。

MaleCNS由来の神経回路を、身体に依存しない `ActionIntent` を介してMuJoCoの
クアッドコプターへ接続する実験環境です。Apple Silicon CPUで動作し、CUDAや
大規模MLフレームワークは使いません。

**実データを使う研究用プロトタイプです。** 生物の飛行制御の再現、学習による
回避性能の向上、自律充電の獲得、別身体への転移を証明したものではありません。
測定した結果と制限は [実験結果](docs/results.md) を参照してください。

## 起動

```bash
./scripts/setup.sh
./scripts/test.sh -q
./scripts/run_viewer.sh --seconds 180 --repeat 20
```

ブラウザで **http://127.0.0.1:8765/** を開きます。ドローンの実測姿勢と神経活動を
同じ時刻で表示します。日本語の学習用ページは **http://127.0.0.1:8765/learn**、
ファイル版は [実験ガイド](docs/guide.md) です。インターネット/CDN接続は不要です。
上記は最大3分×20 episodeを明示的にリセットして実行する表示用設定です。
各episodeは別の記録になり、seedも1ずつ変化します。連続した一回の成功ではありません。

`./scripts/view_demo.sh` は別途MuJoCoの3Dウィンドウを開き、実時間で飛行します。
macOSでは自動的に同梱の `mjpython` を使用します。マウスで視点を回転、
スクロールでズームし、ウィンドウを閉じると終了します。

### Brain Viewer / 神経活動画面

**障害物検知はカメラではなく、最大8m・20Hzの8方向仮想距離センサーです。**
近さと接近指標をMaleCNSへ入力しますが、安定した回避学習はまだ未達成です。
[検知・反応・回避の違いと操作方法](docs/obstacle_sensing.md)を参照してください。

- 上段：MuJoCoの実測ドローン状態、実座標のMaleCNS点群。灰色の点は未シミュレーションです。
- 下段：DN等の集団活動、ActionIntent、rate raster、電池、報酬、衝突。
- 速度スライダー：身体側の速度上限を0.25〜1.5倍に変更。神経出力の代わりに行動を作りません。
- `Silence / 抑制`：選択神経群の活動をゼロにします。DN全体を抑制すると意図出力もゼロになります。
- `Replay / 再生`：保存した記録を再生・停止・1フレーム送り・seek。ライブシミュレーションとは独立です。
- `Move object / 物体を動かす`：マウスで球のXY移動先、高さスライダーでZを指定。
  実際のMuJoCo物体が最大1.5m/sで動き、センサーと衝突に反映されます。
  `Show rays / センサー線`と8方向の距離表示で検知状況を確認できます。
- Viewerを閉じてもシミュレーションは継続します。10Hzのバイナリ通信を使い、遅いconsumerのフレームを捨てます。

### 5地点巡回・近接物体回避（工学baseline）

```bash
./scripts/run_viewer.sh --driver waypoint --route 1 2 3 4 5 --seconds 180 --repeat 20
```

画面で `1→2→3→4→5`、`1→5→3→4`、`5→4→2→1` または任意の順序を指定します。
5地点は高さも異なります。`Avoid & hold / 回避保持` では近づく球を避け、
危険が去ると保持位置へ戻ります。球は `Move object / 物体操作` と高さスライダーで動かせます。

**巡回・回避保持はMaleCNSではありません。** 正確な地図・自己位置・球位置を使う
工学的比較基準です。この間は神経更新を止め、活動を0・未使用と明示します。
`MaleCNS exploration / 神経探索` で実際の神経制御へ戻せます。
接近速度・壁際・速度倍率次第では接触し、安全保証はありません。

[操作・評価方法](docs/waypoint_navigation.md) / [有用性の客観評価と未証明事項](docs/objective_evaluation.md)。
学習ページの [14章](http://127.0.0.1:8765/learn#navigation)・[15章](http://127.0.0.1:8765/learn#evaluation)
でも、仕組みと研究上の意味を初心者向けに説明しています。

### 神経目標制御の実験

`Neural goal / 神経目標` は、目標方向・距離の6入力をCX群へ入れ、
**実際のMaleCNS活動→DN→ActionIntent**だけで巡回する別モードです。
A*・教師制御・工学的回避を実行中の行動へ混ぜません。

```bash
# 1,314 DNの読み出しのみ教師あり校正し、5条件×2環境×3seed×2順序を評価
./scripts/run_neural_goal.sh --calibrate --jobs 3

# 起動中のViewerを停止してから、新規起動する場合
./scripts/run_viewer.sh --driver neural_goal --route 1 5 3 4 --seconds 180 --repeat 20
```

これは報酬から自力で巡回を獲得した学習ではなく、**固定connectome＋教師ありDN読み出し校正**です。
評価では神経回路自身が行動を出します。シミュレーターによる正確な目標方向の入力を使い、
カメラ自己位置推定や実機の測位は未実装です。
[実験方法・限界](docs/neural_goal_experiment.md)／[評価データ](experiments/neural-goal/summary.json)。

MaleCNS・グラフ・神経ダイナミクス・reservoir・学習則・因果介入の基礎は、
**[基礎リファレンス](http://127.0.0.1:8765/viewer/foundations.html)** にまとめました。
検索・展開できる用語解説、数式の読み方、一次資料へのリンク付きです。

ハエ由来loom/flow技術メモの[一次資料照合と搭載ロードマップ](docs/fly_drone_evidence.md)を追加しました。
`./scripts/validate_visual_circuit.sh`でLC4/LPLC2→GFの24条件・対応対照付き神経刺激試験を実行できます。
これは画像検出器や回避controllerではなく、実配線を使うoffline rate応答試験です。
[解説ページの追加章](http://127.0.0.1:8765/viewer/foundations.html#fly-drone)にも結果と用語を掲載しています。

### 前方カメラと実機構成の検討

前方カメラを搭載する方針です。初期案は **IMU＋下向きToF/optical flow＋前方低解像度カメラ＋前方8×8 ToF**。
現在の自由な横・後退・上下運動には、側方・後方・上方の追加測距か、検証済みの移動制限も必要です。
推奨の根拠、実部品と基板のサイズ・電力の違い、通信断対策は
[実機センサー移行案](docs/hardware_sensors.md)に記載しました。

- Viewer内の前方カメラ表示は**Three.js形状再構成による配置プレビュー**です。
  画角60〜120°で比較できますが、MuJoCoの画像センサーや物体認識を実装した表示ではありません。
  Brainは引き続き距離入力を使用し、カメラ画像は未接続です。
- **http://127.0.0.1:8765/viewer/sensor-lab.html** では、同じ物体軌道に対する3構成の測距を比較できます。
  実MuJoCo raycastの固定姿勢試験に、明示した遅れ・ノイズ・欠測を加えたオフライン表示です。
  回避率・実機性能・カメラ検出精度の実証ではありません。
- **http://127.0.0.1:8765/learn#hardware** から、構成案と検索可能な23語の初心者向け用語解説を読めます。

現在の物理モデルは1kg級です。小型機は質量・慣性・推力・電池・積載を再同定する必要があり、
センサー部品の小ささだけから小型実機で飛べるとは判断しません。

```bash
# センサー構成比較用データの再生成
PYTHONPATH=src .venv/bin/python scripts/build_sensor_lab.py
# 動く物体の感覚・神経応答と自由飛行を別々に検証
PYTHONPATH=src .venv/bin/python scripts/validate_moving_obstacle.py
# ブラウザ操作をしない実HTTP/WebSocket検証（起動済みViewerが必要）
PYTHONPATH=src .venv/bin/python scripts/smoke_viewer.py --output experiments/viewer-api-smoke-cec2.json
```

神経モデルは**rate modelでありスパイクモデルではありません**。Rasterは実際のrateのヒートマップです。
実座標を持つ139,662ニューロンを背景表示し、計算しているのは6,033ニューロンだけです。
計算対象のうち21個は座標が欠損し、位置を捏造せずID検索で参照します。
記録は `recordings/`（Git対象外）に保存。実際のセンサー・行動・姿勢・reward・神経活動・
介入イベント、seed/config/commit/source hash、正確なMuJoCo XMLを含みます。

```bash
# 描画なしで60秒の飛行、ログと軌跡PNGを保存
./scripts/run_demo.sh --controller malecns-fixed --seconds 60 --seed 11

# 比較用のヒューリスティックを画面表示
./scripts/view_demo.sh --controller heuristic

# より俊敏な身体、24個の障害物geom、別の配置
./scripts/run_viewer.sh --flight-profile agile --layout warehouse --obstacles 24

# 固定回路と可塑性の比較：3 seed × 3訓練episode、別環境で各3評価episode
./scripts/run_experiment.sh

# CPU/RAMと実時間倍率、必要ならプロファイル
./scripts/benchmark.sh --seconds 60
./scripts/benchmark.sh --seconds 20 --profile --output experiments/profile
```

Python 3.12を推奨。setupは `.venv`・キャッシュ・データをこのフォルダ内へ作成し、
sudo・global install・OS設定変更は行いません。初回に依存パッケージを取得します。
抽出済みの公式グラフを同梱しているため、通常は大きな原データの再取得は不要です。
原データから再構築する場合は約1.1 GBをダウンロードします。macOSの外付け
ファイルシステムで生成される `.venv/lib` 内のAppleDoubleメタデータだけをsetupが
整理し、MuJoCoによる誤認を防ぎます。

## 構成

`Environment → Sensors → Sensor Adapter → Brain Core → ActionIntent → Body Adapter
→ Low-Level Controller → MuJoCo Body` を分離しています。

- `src/cec/interfaces.py`: 身体間で共有する契約
- `physics.py`: 部屋、ランダム障害物、レイ、IMU、4ローター、安定化制御、電池と充電接触
- `sensors.py`: 距離・looming・固有感覚・電池・スカラービーコンの符号化
- `connectome.py`: 公式MaleCNSデータの取得・抽出・出典記録
- `brain.py`: 6,033ニューロン／704,549接続の疎なrate dynamicsと限定可塑性
- `baselines.py`: Random／Heuristic／固定出力Stub（比較専用）
- `runner.py`: 報酬、学習、独立seedによる評価、時系列・CPU/RAM測定
- `visualization.py`: 描画なしの図作成と独立した3D表示

Brainは座標・ドック位置・ローター・MuJoCoを知りません。ニューラルノイズと
再帰回路から自発活動を生み、下行ニューロンの活動を行動へ読み出します。
距離入力から行動へのif文回避ルールはHeuristic baselineにだけあります。
学習対象は下行ニューロンからActionIntentへの165個のreadout weightです。

上下出力には8秒時定数の人工的なreadout適応を追加し、持続的な上昇バイアスを抑えます。
高度目標や周期運動をBrainへ注入する処理ではありません。旧モデルの比較ログと区別して、
新モデルを `adaptive`、旧モデルを `legacy` と記録します。旧checkpointの混用も拒否します。

[アーキテクチャ](docs/ARCHITECTURE.md) ／ [物理モデル](docs/physics.md) ／
[MaleCNSの出典・対応・仮定](docs/malecns_integration.md)

## 再現性と評価

`requirements-lock.txt` は検証済みバージョンです。`configs/default.json` は標準値の
参照用スナップショットで、実行時の変更はCLI引数で行います。各ログには実際の
timestep、seed、報酬、Python/MuJoCo/NumPyのバージョンとグラフchecksumを記録します。

比較はRandom、Heuristic、MaleCNS fixed、MaleCNS plastic（学習前・学習後）を含み、
固定／学習済み条件で同じ環境と神経ノイズseedを使います。評価中は学習を停止し、
訓練用と評価用の環境seedを分離します。初期状態は毎episodeでリセットしますが、
同一訓練replicate内のreadout学習だけは引き継ぎます。

`experiments/` にJSON/CSV、NPZ時系列、学習曲線、比較図、checkpointを保存します。
指標は飛行時間、距離、衝突イベント数、最小レイ距離（全方向／水平を別記）、
1mグリッドの探索面積、電池消費、充電成功、行動量、神経活動、報酬、実時間倍率、
CPU時間・使用率、サンプリングしたプロセスRSSです。CPU 100%は概ね1コア分です。
衝突イベントは接触が0.25秒以上途切れた後に再計数します。

```bash
# 感覚→接続グラフ→DN→行動の因果経路を検証
PYTHONPATH=src .venv/bin/python scripts/validate_connectome.py

# 原データから再構築（公開データ、認証不要）
PYTHONPATH=src .venv/bin/python -m cec.connectome --download --rebuild

# 保存された飛行の軌跡を再描画
PYTHONPATH=src .venv/bin/python -m cec.cli replay experiments/demo/malecns-fixed_b11_e11_ep0.npz

# macOSの3Dリプレイ
PYTHONPATH=src .venv/bin/mjpython -m cec.cli replay experiments/demo/malecns-fixed_b11_e11_ep0.npz --viewer
```

## 制限と次の実験

入出力対応、rate dynamics、伝達物質の符号は簡略化した工学モデルです。全MaleCNS
や完全な視覚系を再現していません。8本のレイには死角があり、理想化した速度推定を
使います。機体は中心衝突箱と理想的な推力モデルで、実機の空力・故障・遅延は未実装です。
高度・加速度の制限は低レベル制御にありますが、障害物回避を肩代わりしません。

充電パッド、物理接触時の充電、電池枯渇、電池状態によるビーコン入力の強調を実装済みです。
ビーコン探索→着陸→満充電→再出発の自律行動は、現在の学習で獲得できたとは言えません。
3 seedの初期比較から生物connectomeの優位性を主張することもできません。

[Experiment 02](docs/experiment02.md) では入出力校正と対照実験を増やし、その後に
同一Brain／ActionIntentをQuadruped Adapterへ移植して転移を測定します。

データのライセンスと原著者への帰属は
[データmanifest](data/processed/malecns_v1.json) を参照してください。
