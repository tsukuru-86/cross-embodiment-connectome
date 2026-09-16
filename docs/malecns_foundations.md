# MaleCNS基礎 — 科学的な読み方

2026-09-16確認。初学者向けの対話ページは `viewer/foundations.html`。ここでは同じ内容と科学的境界を、レビューしやすい形で記録する。

## 4つの層

1. **解剖データ:** MaleCNS v1.0のbody ID、注釈、有向synapse count、予測neurotransmitter。
2. **ダイナミクス:** 選択グラフ上で動かす、このプロジェクト独自の連続rate式。
3. **人工的な入出力:** 25基礎sensor featuresに加え、goal modeではCXだけに置く6 goal electrodes。DN活動を5 ActionIntentへ読むdecoderも人工設計。
4. **身体化:** ActionIntentを物理commandへ変換するbody adapterと低レベルcontroller。

connectomeは解剖学的な経路候補を制約するが、膜生理、実測発火率、受容体別符号、遅延、state-dependent neuromodulation、task policyを単独では与えない。したがって **connectomeはfunctional physiologyではない**。

## 公式datasetと現行subset

公式論文は166,700-neuronの雄ショウジョウバエ全CNS connectomeを報告する。現行計算は、その中から選んだ **6,033 neurons / 704,549 directed edges**：descending 1,314、CX/navigation 2,950、selected visual 1,257、bridge 512。選択ID間のpositive-count edgeを保持するが、選択外neuronとedgeは存在しない。subset内の欠落を全解剖での欠落とは結論できない。

`bodyId`は識別子であり、密なmatrix offsetや座標ではない。接続は `pre -> post` の向きを持つ。CSR行列はpostsynaptic row / presynaptic columnなので、`W @ r` が各post neuronの入力を集める。incoming absolute row sumを最大1へ正規化し、同一row内のcount比は保つ。

## 生物学ラベルと仮定

- **CX (central complex):** ellipsoid body、fan-shaped body、protocerebral bridge、noduliなどを含む。heading-to-steering研究はCXを残す動機になるが、人工ドローンmappingの検証にはならない。
- **DN (descending neuron):** brainからVNC方向へ情報を送る。DN labelは1 neuron = 1 commandを意味しない。legacyの32 poolsもgoal modeのindividual-DN decoderも工学的readout。
- **Predicted neurotransmitter:** datasetのaggregate prediction。現行codeはGABA、histamine、glutamateをnegative、その他/unclearをpositiveとする。glutamate作用は受容体依存であり、これは普遍的生理ではなく簡略仮定。

## Rate式でありspikeではない

実装式：

```text
tau_r dr/dt = -r + clip(tanh(0.16 + g W r + B u - 0.35 a + xi), 0, 1)
tau_a da/dt = (r - r0) - a
```

`r`はdimensionlessな連続活動、`Wr`は再帰graph入力、`Bu`は人工sensor入力、`a`はadaptation、`xi`はcell-type相関のOrnstein–Uhlenbeck noise。rate 0.08 s、adaptation 1.5 sなどはmodel parameterで、MaleCNS各cellの測定値ではない。Viewer rasterはrateの量子化表示であり、spike、Hz、膜電位を推定しない。

LIFは代わりに膜電位様stateを追い、thresholdでeventを出しresetするため、STDPに必要なspike timingを持てる。現行modelはLIFではない。

## 固定reservoirと2種類のreadout

Goal-conditioned mode（現行）：

```text
31 features (25 base + 6 goal) -> fixed 6,033-cell rate reservoir
                               -> 1,314 individual DNs + DN mean (1,315)
                               -> 5 ActionIntent outputs
```

Goal 6 channelsは前後・左右・上下の非負値で、annotated CX subsetだけに固定人工電極として入る。校正するのは `5 x 1,315 = 6,575` DN-to-intent weightsだけ。704,549 recurrent edgesのtrained countは0で、reward learningも行わない。

Legacy exploration mode（保持）：

```text
25 sensor features -> fixed 6,033-cell recurrent rate system
                   -> 32 DN pools + DN mean (33 features)
                   -> 5 ActionIntent outputs
```

legacyは `5 x 33 = 165` weightsだけをbounded reward-modulated covariance/Hebbian則で更新できる。どちらもconnectome recurrenceは固定で、whole-brain trainingではない。

## Offline ridge校正とruntimeを分ける

Goal modeでは500 synthetic sensor statesを各10 step流し、後半3 stepを使った1,500 training rowsでridge regressionを行った。別の80 synthetic statesはheld-out校正確認で、評価trajectoryは混ぜていない。

```text
W* = argmin_W ||XW - Y||^2 + lambda ||W||^2
```

校正時だけsensor-matched engineering teacherがtarget `Y` を作る。teacherは同じ31入力だけを使い、global mapやA* plannerを持たない。runtime経路は次だけであり、teacherや反射ruleは呼ばれない。

```text
goal input -> CX electrodes -> actual MaleCNS selected graph
           -> individual DNs -> calibrated decoder -> ActionIntent
```

STDPはpre/post spike timingに依存するが、現行rate modelにはspike時刻がない。goal ridge校正にもlegacy covariance則にもSTDPはない。

## 閉ループ証拠と因果対照

open-loop sensory responseよりclosed-loop task successの方が強い証拠になる。goal progress/success、collision/crash、distance/coverage、time/energy/control effort、独立seed間のばらつきを同時に報告する。collisionだけなら停止が有利になり、progressだけなら危険な近道が有利になる。

対照にはuncalibrated、goal removed、DN silenced、sensor-matched teacher、graph shuffle、matched small RNN/SNNが必要。sensor/body/seedsを揃え、neural change → action → behavioral outcomeを追う。ablation deficitは必要性を支持し得るが、十分性は示さない。

## Goal-conditioned mode — 60 trial評価完了

入力・CX・実MaleCNS graph・DN・actionの経路を実装し、120秒 × 60 trialsで評価した。1 calibration seed（1702）による1回のfitを、fresh evaluation seeds 41 / 52 / 63 × 2 routesで比較した結果であり、独立した複数training replicateではない。

| layout / condition | complete | collision-free complete | 平均collision |
|---|---:|---:|---:|
| clear · calibrated neural | 6 / 6 | 6 / 6 | 0 |
| clear · uncalibrated | 0 / 6 | 0 / 6 | — |
| clear · goal removed | 0 / 6 | 0 / 6 | — |
| clear · DN silenced | 0 / 6 | 0 / 6 | — |
| clear · sensor teacher | 6 / 6 | 6 / 6 | 0 |
| clutter · calibrated neural | 1 / 6 | 0 / 6 | 2.333 |
| clutter · sensor teacher | 1 / 6 | 1 / 6 | 1.833 |

したがって、**clear roomでの目標追従は成立**した。uncalibrated、goal removed、DN silencedが0 / 6だったことは、校正readout、goal入力、DN出力がこの実装の追従に必要だったことを支持する。ただしclutterでcalibrated neuralのcollision-free completeは0 / 6であり、**学習済み障害物回避は示していない**。graph shuffleやmatched RNNとの比較も未実施なので、**connectome topologyの優位性も示していない**。

詳細な全条件とtrial-level結果は `experiments/neural-goal/summary.json` および `/viewer/learn.html#neural-goal` を参照。

privileged-map waypoint controllerは明示されたbaselineのまま保ち、hidden fallbackやsynthetic neural activityとして使わない。

embodimentではsensor placement、latency、body dynamics、actuatorも閉ループの一部になる。sim-to-realにはnoise/dropout/latency測定、actuator limit、system identification、安全controller、段階的hardware-in-the-loopが必要。simulation成功はhardware safetyを証明しない。

## Primary and official sources

- Berg et al. (2026), *Sexual dimorphism in the complete Drosophila male central
  nervous system connectome*, Cell. <https://doi.org/10.1016/j.cell.2026.08.015>
- MaleCNS official project and v1.0 downloads, including `male-cns:v1.0` neuPrint
  access. <https://male-cns.janelia.org/> and
  <https://male-cns.janelia.org/download/>
- Westeinde et al. (2024), fly heading-to-steering transformation.
  <https://www.nature.com/articles/s41586-024-07039-2>
- Mussells Pires et al. (2024), fly steering circuits.
  <https://www.nature.com/articles/s41586-023-07006-3>
- Wilson & Cowan (1972), nonlinear population-rate dynamics.
  <https://pmc.ncbi.nlm.nih.gov/articles/PMC1484078/>
- Jaeger (2001), *The “echo state” approach to analysing and training recurrent
  neural networks*. <https://doi.org/10.24406/publica-fhg-291111>
- Hoerl & Kennard (1970), ridge regression.
  <https://doi.org/10.1080/00401706.1970.10488634>
- Bi & Poo (1998), spike-timing-dependent synaptic modification.
  <https://doi.org/10.1523/JNEUROSCI.18-24-10464.1998>
- Izhikevich (2007), reward-modulated STDP.
  <https://doi.org/10.1093/cercor/bhl152>
- Brunel & van Rossum (2007), translation and discussion of Lapicque's 1907
  integrate-and-fire work. <https://pubmed.ncbi.nlm.nih.gov/17968583/>
