# Project handoff / 引き継ぎ

更新日: 2026-09-16  
対象commit: この文書を含むGit HEAD  
目的: MaleCNS由来connectomeを身体非依存のBrain Coreとして扱い、MuJoCo droneから別形態へ移植可能な研究基盤を作る。

## 最初に読む順序

1. [STATE.md](STATE.md) — 現在できていること、正式な結果、未達項目
2. [ARCHITECTURE.md](ARCHITECTURE.md) — component分離とdata flow
3. [INTERFACES.md](INTERFACES.md) — SensorFrame、NeuralInput、ActionIntent、telemetryの契約
4. [README.md](../README.md) — setup、test、demo、experimentの実行方法
5. [objective_evaluation.md](objective_evaluation.md) — 現時点の客観評価

詳細資料:

- [malecns_foundations.md](malecns_foundations.md) — MaleCNSと数理モデルの基礎
- [malecns_integration.md](malecns_integration.md) — dataset、mapping、簡略化の境界
- [neural_goal_experiment.md](neural_goal_experiment.md) — 神経制御による目標巡回実験
- [fly_drone_evidence.md](fly_drone_evidence.md) — LC4/LPLC2/GF、camera/flowの根拠と次実験
- [hardware_sensors.md](hardware_sensors.md) — 小型実機向けセンサー構成案
- [results.md](results.md) — baseline比較とnegative result
- [experiment02.md](experiment02.md) — 次段階の候補

## 現在の科学的結論

- Droneの安定飛行、Universal Action Interface、ray/IMU/battery、Viewer、record/replay、silencingは実装済み。
- 現行Brainは公式MaleCNS v1.0から抽出した6033細胞・704549有向接続の無次元rate model。全166k細胞の生理モデルではない。
- 神経goal modeはclear環境で6/6巡回完了・無衝突。clutter環境では6試行中1完了、無衝突完了0。学習済み回避は成立していない。
- LC4/LPLC2への人工刺激が実接続を通ってDNp01/GFへ届くことはpaired controlで確認済み。これはcamera looming検出や飛行回避の証明ではない。
- 現在のFPV cameraはThree.js表示用geometry。camera imageはBrain入力になっていない。
- privileged waypoint baselineの成功をMaleCNSの成功として扱わない。driverとactive/inactive brain表示を維持する。
- connectome固有の優位性は未証明。graph shuffleと情報量を揃えたsmall RNN controlが必要。

正式な数値は[STATE.md](STATE.md)と各`experiments/*/summary.json`を参照し、成功動画だけから結論を出さないこと。

## 次に実施する実験

最優先は、実MuJoCo camera frameからのloom/optic-flow入力を追加し、知覚と制御を段階的に検証すること。

1. Camera frame、IMU、ground truthを同時記録する。ground truthは評価専用でBrainへ渡さない。
2. 正面接近、横切り、離反、自機yaw/roll、低texture、照明変化、複数物体でfalse positive/negative、p50/p95 latency、time-to-contact marginを測る。
3. 工学的な軽量loom baselineと、同一特徴をLC4/LPLC2へ注入してGF/DNから読むneural conditionを比較する。
4. 固定connectome、限定plasticity、LC4/LPLC2/GF silencing、degree-preserving graph shuffle、small RNNを同一sensor・速度・seedで比較する。
5. 静止障害物から移動障害物、上下接近、waypoint巡回との同時実行へ進める。

合格条件は「未知配置で衝突率が下がる」「検出遅延と誤反応が許容範囲」「silencingで因果的に性能が変わる」「同じ情報を持つ対照より何が違うか説明できる」。否定的結果も保存する。

## 再開手順

```bash
./scripts/setup.sh
./scripts/test.sh

# 現行の神経goal viewer
./scripts/run_viewer.sh --driver neural_goal --route 1 5 3 4 --seconds 180 --repeat 20

# LC4/LPLC2→GF offline probe（既存出力を上書きしない）
./scripts/validate_visual_circuit.sh --output experiments/visual-circuit-rerun
```

ブラウザの可視QAはユーザーが実施する方針。自動確認はHTTP/WebSocket/API/static testで行う。

## GitHubに含まれるもの

- `src/`, `tests/`, `scripts/`, `configs/`, `assets/`, `viewer/`
- README、architecture/interface/state/handoffを含む`docs/`
- 再現に必要な処理済みconnectome `data/processed/malecns_v1.npz`とgoal readout
- 主要な実験summary、CSV、小型JSON trace、benchmark結果
- vendored Three.js files。viewer実行時にCDNを必要としない。

100MBを超えるtracked fileはなく、Git LFSは不要。

## GitHubに含まれないローカルデータ

`.gitignore`により次はpushされない。

- `.venv/`（約4.4GB）— `setup.sh`で再作成
- `recordings/`（約1.9GB）— Viewerのbinary replay。SSD上だけに残る
- `data/raw/` — 公式sourceから再取得するraw data
- `experiments/**/*.npz` — 大きなactivity/trajectory時系列。summaryは追跡済み
- cache、ログ、macOS AppleDouble files

したがってGitHubはコード・文書・主要結果の引き継ぎには十分だが、全録画のバックアップではない。録画が必要ならSSDを保管するか、別の明示的な大容量保管先へ複製する。

## 安全・設計上の不変条件

- Brain CoreからMuJoCo、motor thrust、privileged world poseを参照しない。
- `ActionIntent(forward, lateral, vertical, yaw, urgency)`を身体境界として維持する。
- Baseline、teacher、shadow mode、active neural controlを表示・記録で区別する。
- GF activityを直接「最大推力」に割り当てない。Body Adapterと従来のlow-level stabilizationを残す。
- 実機へ進む前にtimeout、rate limit、geofence、manual override、通信断時の安全状態を仕様化する。
- 現行rateは発火Hzでもmembrane potentialでもない。Viewerでfake spikeと表記しない。

## ローカルSSD停止時の状態

2026-09-16にMuJoCo/Viewer workerを停止し、書込み中file descriptorが0であること、Gitがcleanであること、OS cacheの`sync`完了を確認した。通常終了に応答しなかった古いworker 2件は停止し、部分recordingは削除せずSSD上に保持した。
