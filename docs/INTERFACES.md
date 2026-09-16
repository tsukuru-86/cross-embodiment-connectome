# Component contracts — v1

## Core

`SensorFrame` (environment → adapter): time seconds; orientation float[4] wxyz;
angular_velocity float[3] rad/s; acceleration float[3] m/s² specific force;
velocity float[3] egocentric m/s; distances float[8] meters (front, front_left,
front_right,left,right,up,down,back); battery [0,1]; beacon_strength [0,1]; collision bool.

`NeuralInput` (adapter → brain): values float32[25], names tuple; FEATURE_NAMES
in sensors.py. No world position/dock coordinates. `ActionIntent` (brain → body):
forward,lateral,vertical,yaw,urgency, all [-1,1].

`MaleCNSBrain`: reset(seed) keeps learned weights; step(input,dt) returns intent;
learn(reward,dt); rates float32[N] [0,1]; ids int64[N]; groups/types/sides str[N];
disabled_neuron_mask bool[N]; set_disabled(indices,disabled); statistics/save/load.
Silenced neurons are clamped each neural substep and excluded from DN readout.
`vertical_mode` adaptive (default) or legacy; adaptive subtracts8s tonic projected
DN drive from vertical readout and uses .75gain. Reset clears this state. DN
intervention clears retained vertical drive. Checkpoints bind vertical mode.

`DroneEnvironment`: step(intent,dt), observe(), model_xml, position/velocity;
layout mixed|warehouse|slalom, obstacle_count24, flight_profile standard|agile.
`env.adapter.speed_multiplier` [0.25,1.5], manual physical speed envelope;
urgency still comes from brain. Viewer never fabricates an ActionIntent.

## Viewer static metadata (root produces assets/brain/)

`metadata.json`: schema_version1, dataset, coordinate_units="micrometers",
coordinate_source="somaLocation (8nm voxel coordinates)", ids[number M],
types[string M], regions[string M] (class/superclass annotation, not inferred ROI),
sides[string M], groups[string M], active_indices[number N] (context indices
in exact Brain order), active_ids[number N], active_groups[string N],
graph_sha256. M is full annotated neuron context with valid soma coordinates;
N=6033 simulated neurons. Unsimulated context has no activity and must show gray.
active_indices uses -1 for21active cells without somaLocation; skip their3D points,
never invent positions. active_metadata has parallel ids/types/regions/sides/groups
for allN cells (use it for inspection,raster,population controls).
`positions.f32`: little-endian float32[M,3], absolute anatomical µm coordinates.
Frontend centers/scales only for display, uploads once. Missing coordinates
are reported in metadata and must not be replaced with synthetic anatomy.
`connections.npz`: active-index pre/post int32[E], counts float32[E]; server-only.

## Binary TelemetryFrame v1 (simulation → server → browser)

Little endian, exactly `96 + 2*N + 4*25` bytes:

| offset | type | value |
|---|---|---|
| 0 | 4 ASCII bytes | CEC1 |
| 4 | uint32 | sequence |
| 8 | float64 | simulation timestamp seconds |
| 16 | float32[3] | drone world position meters |
| 28 | float32[4] | orientation quaternion wxyz |
| 44 | float32[5] | ActionIntent |
| 64 | float32 | battery |
| 68 | float32 | transition reward |
| 72 | uint32 | cumulative collision events |
| 76 | float32 | body speed multiplier |
| 80 | float32[3] | world velocity m/s |
| 92 | float32 | neural mean |
| 96 | uint8[N] | round(255*rate), actual rates only |
| 96+N | uint8[N] | disabled mask (0/1) |
| 96+2N | float32[25] | normalized sensor features (unaligned: DataView) |

Frame timestamp is post-transition physical time; action, neural rates and
input came from decision at timestamp-control_dt. Record both decision time and
outcome time. Rate model has NO biological spikes: raster uses actual rate
heatmap or explicitly labelled threshold crossings, never invented spike trains.

## Local HTTP / WebSocket API (server agent owns)

Bind 127.0.0.1:8765. GET / serves viewer/index.html; /viewer/* assets;
/brain/* static anatomy. WS /ws sends initial JSON {type:"hello",n,dt,telemetry_hz,
scene:{obstacles:[...],dock_position:[...]},recording,seed,config,commit}; then binary frames.
GET /status => {simulation_time,sequence,alive,clients,dropped,...} independent of viewer.
GET /connections?index=I&hops=1|2&threshold=K returns bounded active graph
{nodes:[active indices],edges:[{pre,post,weight}],truncated}; max2000 edges.
GET /recordings => [{id,frames,duration,...}]. GET /recording/{id}/index =>
{frames,timestamps,frame_bytes,hello}; GET /recording/{id}/frame/{i} => binary frame.
Replay is client-side consumer, never seeks/mutates live simulation.

WS commands JSON {type:"silence",indices:[active indices],disabled:true|false}
or {type:"silence",population:"navigation|visual|intermediate|descending",disabled:bool}
or {type:"speed",value:.25..1.5}. Simulation applies bounded commands at
decision boundaries and logs {timestamp,command}. Replies JSON
{type:"ack",command,...} after applied; unknown/nonfinite/out-of-range rejected.
No Python evaluation/file path from clients. Replays disable all live controls.

## CEC2 moving-object extension (backward compatible)

CEC2 recordings remain readable. CEC2 keeps all offsets above and appends48bytes
at base=96+2*N+4*25: obstacle_position float32[3] atbase; actual ray_distances
float32[8] atbase+12; interactive_enabled uint32(0|1) atbase+44.
For6033neurons frame size12310bytes. Ray/pose timestamp is post-transition t;
neural input/activity/action is from decision t-control_dt. UI labels the offset.
Recordings save the frame version and all actual poses, no command-driven fake replay.

WS {type:"obstacle_target",position:[x,y,z]} sets a kinematic sphere target;
x/y∈[-9,9]m,z∈[.5,4.5]m,finite numbers only. ACK follows boundary application.
`DroneEnvironment(interactive_obstacle=False)` defaults OFF for headless studies;
dashboard opts in. `interactive_obstacle_state` returns enabled,position,target,
radius. `set_obstacle_target(position)` validates and sets target; MuJoCo physics
moves the mocap sphere at at most1.5m/s. Brain never receives target or sphere
coordinates. Actual raycasting/contact use the same collidable sphere.

## CEC3 navigation extension

CEC3 recordings remain supported; live version is CEC4 below.
Append32bytes to CEC2 (base=96+2*N+4*25+48): uint32 driver at+0
(0=MaleCNS,1=waypoint baseline,2=hold baseline), uint32 target_id at+4
(0=none), uint32 route_index at+8, uint32 route_length at+12, uint32 flags
at+16 (bit0=completed,bit1=avoidance active), float32[3] target_position at+20
(world meters). N6033 →12342bytes. All describe the same recorded transition;
replay must not substitute current live navigation state.

hello.scene.waypoints=[{id:1..5,position:[x,y,z]}] records actual per-episode
targets. WS {type:"navigation",mode:"waypoint",route:[1,5,3,4]} starts a route
(1..20 integer IDs, duplicates permitted); mode:"hold" or "malecns" takes no route.
Applied commands are ACKed and audited at decision boundaries.

`NavigationController(env)` is an explicitly privileged engineering baseline,
NOT a Brain Core. It reads exact world pose, static geometry and moving sphere;
start(route), hold(), step(SensorFrame,dt)→ActionIntent, status()→mode/route/
route_index/target_id/completed/avoidance_active/reached/position_error.
position_error is Euclidean meters; reached contains ordered IDs.
It never writes MuJoCo qpos or motor thrust. In baseline modes, brain step/learn
are inactive, transmitted/recorded neural rates are zero, and silence commands
are rejected. Return to MaleCNS resets neural state and sensor temporal state.
The viewer must explicitly label this information advantage and inactive brain.

## Goal-conditioned neural mode and CEC4

`relative_goal(position,orientation,target)` → yaw/gravity-aligned egocentric
error[3] meters. This uses an explicitly ideal simulator localizer outside Brain.
`GoalSensorAdapter.encode(SensorFrame,dt,goal_error=None)` → NeuralInput[31],
base25 + goal_forward/backward/left/right/up/down, each[0,1], positive/negative
split of tanh(error/2m). None → zero goal cues. No action is generated here.
`WaypointTask(waypoints,route)` → start(route), update(position,velocity,dt),
target_position, status(position). Radius.42m, speed<.70m/s, dwell.20s;
completed route_index equals len(route). It emits targets only, not actions.

`GoalConditionedBrain`: MaleCNSBrain subclass,31-input override; six artificial
CX electrode channels, unchanged recurrent weights/dynamics,1314individualDN
deviations plus DNmean → 5×1315 supervised-ridge decoder. Same ActionIntent.
reset/step/rates/masks use the existing API; save_goal/load_goal bind graph,
DN order, feature names, scales, mapping, recurrent gain and checkpoint version.
calibration_metadata includes method, seed, validation error and loaded SHA256.
Legacy exploration stays unchanged; supervised goal mode does not learn online.

Live CEC4 appends24bytes to CEC3: float32[6] goal_features, decision-time inputs,
all[0,1]. N6033 gives12366bytes. Driver3=neural_goal is legal only inCEC4;
drivers0..2 and all old frame layouts are retained. hello.goal_feature_names
and goal_checkpoint disclose checkpoint hash and supervised method. Commands
{type:"navigation",mode:"neural_goal",route:[1,5,3,4]} load/validate a goal
checkpoint before switching; actual loaded hash is in ACK/audit. Silence acts
on the selected neural brain. Baselines still disable brain execution.
No engineered avoidance flag is asserted for neural goals; False does not
mean absence of neural response. New target is post-transition; goal cues,
rates and action are from t-control_dt. Record both timestamps.

## Sensor hardware design preview

GET /sensor-lab/scenarios.json is an offline, seeded MuJoCo raycast assay;
notliveBrain data and not a camera object detector. Front-ToF/6direction/legacy8
profiles encode explicit FOV/range/rate/latency/noise assumptions, validity and
sampleage; target-hit IDs are evaluation ground truth only. Browser compares
coverage, not avoidance success. /viewer/sensor-lab.html is its standalone UI.

## Isolation / recording

Simulation subprocess owns brain/environment. Nonblocking bounded telemetry
queue max2; latest frames may be dropped if consumer stalls. HTTP/WS server
never holds simulation lock. Commands use separate bounded queue. Browser close,
socket backlog or server death must not terminate worker. Worker records binary
frames to local append-only frames.bin + index.json at exit/periodically; raw
sensor values/orientation/activity/reward/action aligned in trace.npz. Full
activity option; default selected DN/population sample plus binary quantized
full rates already retained for replay. Log seed/config/commit/UTC timestamp.

## Files / ownership

Offline visual-circuit probe (`cec.visual_circuit`): NeuralInput.names =
`("lc4_drive", "lplc2_drive")`, values float[2], finite [0,1], dimensionless
artificial current, NOT optical flow/Hz. Exact LC4/LPLC2 type + optional L/R
electrodes only; producer is paired_trial, consumer VisualCircuitProbeBrain.
Output NPZ: time_s[T] interval-end seconds; inputs[T,2]; ids/types/sides[K];
control_rates/stimulated_rates[T,K] dimensionless [0,1], K = DNp01 + DNa02.
No body consumer; returned ActionIntent discarded. Eight interventions × three
amplitudes, matched mask/gain/seed zero-input controls; no flight driver added.
Summary records IDs/counts, graph/code SHA256, commit, UTC, config, response.

Root: brain.py, anatomy.py, metadata, protocol architecture/integration.
Backend agent: telemetry.py, dashboard.py, tests/test_telemetry.py,
scripts/run_viewer.sh (server+worker), local recordings.
Frontend agent: viewer/* only (vanilla JS, vendored Three.js, no CDN runtime).
Physics agent: speed_multiplier changes/tests only; documents speed envelope.
