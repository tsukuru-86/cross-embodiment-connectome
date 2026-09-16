# Current state — 2026-09-16

DONE
- MuJoCo4-rotor body, stable60s hover/velocity/yaw, isolated ActionIntent.
- 8rays/IMU/velocity/battery/scalar beacon, contact-only charging mechanism.
- Official MaleCNSv1.0:6033cells,704549edges; graph/source checksums.
- Sparse rate dynamics,neural-noise exploration,165-weight bounded Hebbian readout.
- Mixed/warehouse/slalom scenes,24geoms including actual gates/overhead beams.
- Standard/agile body,manual speed envelope .25..1.5,physics acceptance tests.
- Adaptive vertical readout removes DC drift (8s tonic filter,.75gain).
  Three paired60s agile seeds show bidirectional travel; no action oscillator.
  Legacy mode retained; checkpoint modes cannot be mixed.
- Anatomy:139662valid soma positions,6012plotted active cells,21additional
  simulated cells without coordinates (inspectable by ID).
- Separate nonblocking simulation worker/aiohttp/browser consumers.
- 10Hz binary actual-rate telemetry; synchronized body/action/raster/populations.
- Selection/graph,ID search,reversible silencing,bounded control commands.
- 20Hz decision recording+10Hz binary replay,exact MJCF,hashes/config/seeds.
- Bilingual dashboard,solid floor,height ruler/projection,side/top/ISO views.
- /learn educational Japanese-first whitepaper,printable,glossary/limitations.
- Expanded glossary23 searchable/detail terms + official-source hardware proposal.
- User chose frontcamera: IMU/downToF/flow+frontcamera+front8x8ToF proposed.
  CameraFPV is Three.js geometry/FOV preview ONLY,notcameraBraininput.
- Optional actualMuJoCo moving sphere .45m,mouseXY/height,target speedlimit1.5m/s.
  CEC2 appends exactspherepose/8rawrays; oldCEC1 replay retained.
- Separate privileged-map NavigationController: five3Dwaypoints/customorders,
  A* staticpath + moving-sphere avoidance, shared ActionIntent; NOT MaleCNS.
  Explicit modes malecns/waypoint/hold; baseline stops brain/learn and reports0
  rates/inactive label. No hidden engineering fallback in neural mode.
- CEC3 driver/target/progress/avoidance replay, CEC1/2compatibility, commandaudit.
- Numberedwaypoints/target,progress,preset/customroute UI; FPV excludesmarkers.
- docs/objective_evaluation.md and /learn chapters14/15 clarify scientificclaims.
- Neuralgoal:31sensorfeatures,6artificialCXelectrodes,unchangedMaleCNSrecurrent
  graph,1314DN+mean→5intent (6575supervisedridgeweights), NO runtime teacher/A*.
  Separate GoalConditionedBrain checkpoint; no online rewardlearning inthismode.
- CEC4 goal6+driver3,activebrainlesion,checkpointSHAaudit,oldreplaycompatibility.
- /viewer/foundations.html Japanese searchable theoryreference withprimarysources;
  /learn#neural-goal + docs/neural_goal_experiment.md explain60trials/limitations.
- agent.md user Token-Efficient Execution Policy added verbatim.
- SensorLab offline realray assay:3profiles×5scenarios,explicitFOV/range/latency,
  seed42syntheticnoise/dropout; noechoToFnull + perrayvalid masks.
- Real API smoke passed:speed ACK,DNsilence exactzero,restore,byte-identical replay,
  simulation progresses after client disconnect. See experiments/viewer-api-smoke.json.

CURRENT
- Automated194tests passed; later targetedgoal-experiment/telemetry43passed.
  CEC1/2/3/4decoder+navigationstatic+foundations+glossaryJS passed.
  User owns browservisual QA; assistant did not operate a browser.
- User requested NO assistant browser操作. User performs visible UI checks;
  automated protocol/API/static/physics tests remain permitted.
- Viewer server127.0.0.1:8765; /learn educational page.
  Display run180s×20independently reset/labelled episodes,not one continuous success.

RESULTS / AUTHORITATIVE ARTIFACTS
- experiments/experiment01-adaptive:current default,3replicate seeds×3heldout
  episodes/control. Fixed collisions .667;plastic .778;heuristic0;random.889.
  No learned avoidance improvement. See docs/results.md;negative results retained.
- experiments/vertical-validation:paired legacy/adaptive agile60s×3seeds.
  Mean cumulative up/down2.896/2.329m adaptive vs2.096/.395m legacy.
- experiments/benchmark-adaptive:60s in7.94s (~7.56x),worker peak106MiB.
- experiments/experiment01 and experiments/lesion are LEGACY readout history.
- experiments/comparison is older sparse-scene development;do not cite as current.
- experiments/moving-obstacle:real sphere5.55→.45m raydistance,3seeds neuralresponse;
  visualsilence response difference0. Freeflight2/3approach trials touched sphere.
  Reactive input path confirmed,successful moving-object avoidanceNOTachieved.
- experiments/viewer-api-smoke-cec2.json:liveCEC2 obstacleACK/motion/rays/replay passed.
- experiments/navigation-api-smoke.json:actualCEC3 waypoint/hold inactivebrain,
  returnMaleCNS active,baseline-silence rejected,byte-identical replay forboth
  drivers,physics advancedafterWSdisconnect (90.5→92.1s).
- experiments/navigation/summary.json:privilegedbaseline3seeds×3orders9/9
  completed,0collision/crash,27.25–39s; ascent2.23–4.36m/descent1.80–2.82m.
  Sphereapproachesfront/left/above3/3avoidedvsunprotected3/3contact;
  clear-room fixedtarget approaches only,notadversarialpursuit/crowdedguarantee.
  Live-equivalentseed11routewithsphere enabled40.90s complete0collision.
- experiments/neural-goal/summary.json:60trials,5conditions×2layouts×3seeds×2orders.
  Onecalibrationseed1702,development11,evaluation41/52/63,horizon120s.
  Clearcalibrated6/6complete0collisions;uncalibrated/goalremoved/DNsilenced0/6.
  Cluttercalibrated1/6completeBUT0/6collisionfreecomplete,mean2.333collisions,
  2/6crashes;matchedsensor_teacher1/6collisionfreecomplete,mean1.833collisions.
  Noindependenttrainedreplicates,nographshuffle/RNNadvantageclaim.
  Includesdecision/outcome/pose/31inputs/64DNactivity/reward/CPU/RAM metrics;
  checkpointdata/processed/goal_readout.npz,sourcehashesverified.
- experiments/goal-viewer-api-smoke.json:liveCEC4driver3 actualactivity/motion,
  DNsilence exactzeroaction→enable resumes,byte-identicalgoal/ratesreplay,
  simulationtime advances aftersocketdisconnect. Serverrunningneural_goal.

KNOWN LIMITS / NEXT
- Dimensionless rate model,not spikes/membrane potential/actual firing Hz.
- Artificial sensory/DN mappings,transmitter sign assumptions;not full CNS.
- Learned dock acquisition/charging cycle and cross-body transfer not achieved.
- Eight rays have blind spots;collisions remain in heldout environments.
- Waypoint/hold baseline uses privileged map/pose/sphere,not camera/ray-only
  perception. Its successes are NOT neural learning or information-matched
  comparison. Neural-goal nowhasrelativegoalinputsusingideal simulatorlocalizer;
  no camera/SLAM or measuredlocalizationnoise. Itsavoidance remainsunsuccessful.
- Up/down filter and gain changed together;separate ablation is future work.
- Latest UI visual correctness/clicks require user's manual check by request.
- Currentbody1kg/.23marm,NOTmicrodronevalidation. HardwareforecastnotBOM.
- Cameraimageperception/flow notimplemented; geometricFPVnotcalibratedimagery.
- Sensorlab modelszonecenterrays,notreflectivity/glass/ambient/rolling-shutterphysics.
- Next:calibration+more independent seeds+shuffled graph/RNN controls,
  adaptive/gain ablation,then same Brain/ActionIntent on quadruped.

Project memory order: STATE.md → INTERFACES.md → relevant component only.
