# Experiment 01 — 実機センサー移行案

この文書は「いま買えば、そのままMaleCNSドローンが完成する」というBOMではない。
simulationの8方向rayを実機観測へ置き換えるための、最小構成、候補部品、未検証事項を
区別した設計ノートである。

## 結論

最初の屋内実機では次を推奨する。

1. flight controller上のIMU
2. 下向きToF
3. 下向きoptical flow
4. 前方低解像度monocular camera
5. 前方8×8 multizone ToF

役割は重複しているようで異なる。

| 観測 | 主な役割 | 単独では分からないこと |
|---|---|---|
| IMU | 高速な姿勢、角速度、加速度 | 壁までの距離、長時間の絶対位置 |
| down ToF | 床までの高度 | 水平移動、前方障害物 |
| down optical flow | 床模様に対する水平移動 | 模様なし・暗所・高高度での確実な速度 |
| front low-res camera | 広い視野の記録、将来の外観/flow入力 | 1枚からの一意な絶対距離 |
| front 8×8 ToF | 前方64 zoneの直接距離 | rear / side / up、透明・低反射物の確実な距離 |

現行Brainはforwardだけでなくback、lateral、verticalも出力する。したがってfront-onlyは
全方向安全ではない。rear / left / right / up sensingを追加するか、未観測方向への速度を
制限し、そのmotion constraintを含めて安全性を試験する。

## cameraを含めるが、現在のBrain入力とは呼ばない

front cameraは推奨構成に含める。用途は次の段階に分ける。

1. timestamp付き画像を記録する。
2. 操作者用previewとToF zoneの対応を確認する。
3. IMUでego rotationを補償したoptic flow / loomingをoffline評価する。
4. held-out試験を通った特徴だけをSensor Adapter契約へ追加する。

現行25特徴はcamera imageを受けない。予定する幾何学的FPV previewもFOVの説明であり、
画像認識や実camera perceptionの検証ではない。

simulation cameraの出発点は320×240または320×320、15–30Hz、約90° FOVとする。
90°はlens込みのsimulation仮定で、image sensor chipそのものの保証仕様ではない。
monocular cameraは単独で絶対depthを一意に与えないため、ToFと併用する。少なくとも
camera intrinsics、camera–ToF extrinsics、timestamp offsetを校正する。

rolling shutterでは画面の上と下を同時刻に撮らない。速いyaw、長いexposure、暗所では
skewとmotion blurが増える。lighting、texture、exposure、yaw rateをsweepし、gyro同期の
ego-rotation compensationを検証する。

## 候補1: ST VL53L5CX multizone ToF

[公式datasheet rev. 13](https://www.st.com/resource/en/datasheet/vl53l5cx.pdf)に基づく。

- component package: 6.4 × 3.0 × 1.5mm
- resolution: 最大8×8 zone
- FOV: horizontal 45°、vertical 45°、diagonal 65°（Table 2）
- 公称最大range: 4m
- 8×8・15Hz evaluation例:
  - dark、white target: typical 3.5m
  - 5klx ambient、white target: typical 1.1m
- datasheetの連続動作例: 約216mW（2.8V / 1.8V rails、p.18記載条件）

「4m」は全対象・全照明で必ず得られる距離ではない。reflectance、ambient light、cover
glass、target size、integration timeで変わる。8×8 15Hzはここでは公式評価条件として扱い、
あらゆる設定での一律最大更新率とは表現しない。

6.4 × 3.0 × 1.5mmはcomponent packageであり、breakout board、connector、cover window、
mount、wireの寸法・質量ではない。

## 候補2: Himax HM01B0 low-power image sensor

[公式product page](https://www.himax.com.tw/products/cmos-image-sensor/always-on-vision-sensors/hm01b0/)
に基づく。

- 320 × 320 active pixels
- rolling shutter
- QVGA 30fps
- QVGA 30fpsで2mW未満（sensor component）

2mW未満はcamera module全体ではない。lens、PCB、clock、ISP、host compute、storage、radio、
power conversionは別に必要である。完成payloadの質量・電力として足し算しない。

## 候補3: Bitcraze decksを使う統合試験

既製基板で早くdata contractを試す代案である。

- [Flow deck v2](https://www.bitcraze.io/documentation/hardware/flow_deck_2/flow_deck_2-datasheet.pdf):
  1.6g。down optical flowとdown rangingをまとめる。
- [Multi-ranger deck](https://www.bitcraze.io/documentation/hardware/multi_ranger_deck/multi_ranger_deck-datasheet.pdf):
  2.3g、35 × 35 × 5mm。up / front / back / left / rightの5方向、最大4m。

両deckの公称基板質量合計は3.9g。これはmount、connector、wiring、camera、機体側改造を
含まない。実際のtakeoff mass増加は完成状態で測る。

### AI-deckを現時点で購入推奨しない理由

[AI-deck](https://www.bitcraze.io/products/ai-deck/)は4.4g、30 × 52 × 8mmで、GAP8、camera、
Wi-Fiを搭載する研究基板である。しかし[公式store](https://store.bitcraze.io/products/ai-deck-1-1)
は2026-09-16時点でAutoTiler toolchain downloadが利用できず、programmingにJTAG debuggerが
必要と警告している。このtooling riskが解消・検証されるまで、購入推奨にはしない。

## 計算配置: stabilization onboard、Brain offboardから始める

現在の6,033-neuron MaleCNS Brain CoreはMacで動く。小型MCU上のruntime、RAM、worst-case
latency、電力をまだprofileしていないため「このMCUで動く」とは主張しない。

初期構成:

```text
onboard flight controller
  IMU → attitude estimator → rate/attitude loop → motor failsafe
                 ↑
offboard Mac: sensors → Sensor Adapter → MaleCNS → ActionIntent
                 ↓ timestamp付きbounded command
```

通信断、packet age超過、NaN、sequence gapをflight controller側で検知する。failsafeは
hover、land、motor killのどれかを環境別に事前検証し、Brain接続が切れても高速安定化を
止めない。全onboard化はprofile後の別milestoneである。

## 現simulationはmicrodrone feasibility testではない

現在のMuJoCo modelはbody mass 1kg、arm 0.23mである。将来の20–50g級は検討クラスであり、
選定済みhardwareではない。実機候補ごとに次を再計算・同定する。

- total takeoff massと重心
- inertia tensor
- motor / propeller thrust curveと余剰推力
- sensor、compute、radio、regulatorを含む総電力
- battery dischargeと実飛行時間
- vibration、mount剛性、controller gain

component寸法、evaluation board質量、完成payloadを混同しない。不明な部品を推測で補った
BOM totalは示さない。現在のsimulation benchmarkはhardware搭載可能性の証明ではない。

## Simulation-to-real sensor roadmap

### 1. FOVとspatial resolution

1本rayをconeまたは8×8 zoneへ置き換える。zone overlap、target angular size、ray間を抜ける
細い物体を含める。cameraとToFは別FOVなのでextrinsic calibration errorも乱数化する。

### 2. latency、Hz、jitter

取得時刻、到着時刻、現在時刻を分ける。20Hzならnominal periodは50msだが、processingと
radioが加わる。高Hzは低latencyを自動的に保証しない。

### 3. noise、quality、dropout

距離依存noise、外れ値、連続欠測を入れる。観測は値だけでなく次を持つ。

```text
value, valid, quality, timestamp, age
```

missing valueを最大距離へ置換して「clear」と解釈しない。Sensor Adapterはunknownとclearを
別に符号化する。

### 4. lighting、reflectance、glass

暗色、白色、鏡面、斜面、透明板、強いambient light、cover glass汚れを別条件にする。
公称rangeだけから安全速度を決めない。

### 5. ego rotation、texture、rolling shutter

gyroとcamera timestampを同期し、rotation由来flowを引く。textureなし、反復模様、暗所、
motion blur、rolling-shutter skewを再現する。画像が動いたことをmoving obstacleと直結しない。

### 6. moving hazardと停止可能性

距離だけでなくrelative velocityとTTCを測る。横切り、加速、sensor miss、制御飽和を含める。
静止障害物に向かう機体の、一定減速を仮定した停止距離の概算は

```text
d_stop >= v L + v^2 / (2 a)
```

である。`v` は機体速度[m/s]、`L` はsensorからactuationまでの総latency[s]、`a` は利用可能な
減速度[m/s²]。推定誤差、傾斜、battery、風のmarginをさらに足す。
動く相手が向かってくる場合、自機が停止するだけでは衝突を防げないため、この式だけを
安全判定に使わない。相対速度・相手の軌道予測・回避方向の空間も別に評価する。

## 検証順序

1. propellerを外し、timestamp・欠測・方向・単位を確認する。
2. tether / guarded standでattitude loopと通信failsafeを確認する。
3. 低速・一方向・soft obstacleでsensor coverageを測る。
4. front moving obstacleをhover機へ接近させ、検知と反応を分ける。
5. rear / side / upを追加するまで未観測方向を制限する。
6. paired trialsでcollision、minimum distance、TTC、false positive、dropoutを記録する。
7. Brain interventionとbaselineを同じscene・seed相当条件で比較する。

simulationの対話実験は `/viewer/sensor-lab.html` で参照できる。これは安全な実機試験の
代替ではなく、FOV、noise、latency、dropout仮説を先に失敗させるための場所である。

## 一次資料

- [ST VL53L5CX datasheet rev. 13](https://www.st.com/resource/en/datasheet/vl53l5cx.pdf)
- [Himax HM01B0 official product page](https://www.himax.com.tw/products/cmos-image-sensor/always-on-vision-sensors/hm01b0/)
- [Bitcraze Flow deck v2 datasheet](https://www.bitcraze.io/documentation/hardware/flow_deck_2/flow_deck_2-datasheet.pdf)
- [Bitcraze Multi-ranger deck datasheet](https://www.bitcraze.io/documentation/hardware/multi_ranger_deck/multi_ranger_deck-datasheet.pdf)
- [Bitcraze AI-deck specification](https://www.bitcraze.io/products/ai-deck/)
- [Bitcraze AI-deck official store warning](https://store.bitcraze.io/products/ai-deck-1-1)
