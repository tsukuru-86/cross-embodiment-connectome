# Architecture — Experiment 01

```text
MuJoCo room, obstacles, dock
       │ physical observations
       ▼
SensorFrame (IMU, ideal egocentric velocity, 8 rays, energy, scalar beacon)
       │ DistanceSensorAdapter
       ▼
NeuralInput (25 named, normalized features)
       │
       ▼
MaleCNSBrain: visual/CX input → sparse recurrent rate dynamics → DN pools
       │ bounded plastic readout
       ▼
ActionIntent(forward, lateral, vertical, yaw, urgency)
       │ DroneAdapter
       ▼
DroneCommand(velocity, altitude reference, yaw rate)
       │ QuadrotorController: velocity → attitude → motor allocation
       ▼
4 MuJoCo rotor site actuators
```

`interfaces.py` is the body replacement boundary. `brain.py` imports no MuJoCo,
physics, drone, world coordinates or motor commands. `sensors.py` encodes measured
quantities and their temporal changes; it cannot emit actions. `baselines.py` is
used only when explicitly selected in the runner, never as a fallback in MaleCNS.

Coordinates: sensor axes x forward, y left, z up; quaternion w,x,y,z. All five
action components lie in [-1,1]. Urgency is signed at the universal interface;
the drone uses its nonnegative part to scale speed. Zero vertical intent holds
an integrated altitude reference. Controller altitude limits and acceleration
limits are explicit embodiment-level actuator/flight-envelope constraints.
No obstacle-dependent override, learned policy or return-to-home rule exists in
the body adapter or low-level controller.

Physics runs at 200 Hz by default, action decisions and sensors at 20 Hz,
neural integration at at least 100 Hz. Low-level motor control runs each physics
step. A recorded trace drives GUI replay independently; rendering never gates
the measured headless loop. Offline charts do not require a display server.

The runner owns reward, coverage grid and metrics. Only its scalar reward is
passed to `learn()`. World positions are available to evaluation and plots,
not to the brain. Sparse distance rays do not establish full-body clearance;
this limitation is measured through actual MuJoCo contact events as well.

Learning changes only a 5×33 DN-to-intent matrix (165 weights). The recurrent
connectome and artificial input electrodes remain fixed. Reset clears neural
state and eligibility but preserves learned readout weights; each replicate
constructs a fresh brain. Saved checkpoints bind the readout to the exact graph
checksum and feature names. Loading does not resume neural state or RNG state;
it restores a policy for a fresh episode.

For another body, implement a new environment/sensor source, preserve feature
semantics through a sensor adapter, and replace `DroneAdapter` plus the low-level
controller with gait/control machinery. Hold graph, readout and action meanings
fixed for a transfer test. Retraining adapters versus transferring learned
readouts must be reported as separate experimental conditions.

## Viewer and vertical readout revision

The default `adaptive` vertical readout subtracts an 8-second exponential tonic
average from the DN-projected vertical drive before tanh (gain .75). The old
`legacy` mode uses direct tanh (gain .30). This is an engineered readout filter,
not validated fly physiology. There is no clock oscillator, imposed altitude
trajectory or obstacle-dependent action rule. Lesion clears retained decoded
drive; silencing all DNs produces exactly zero intent. Checkpoints bind mode.

The simulation subprocess owns all physics/brain state. A separately scheduled
aiohttp consumer serves local assets and bounded binary WebSocket telemetry.
Slow/disconnected viewers cannot block the producer. Recording preserves all
20Hz decisions and 10Hz visualization packets, with distinct decision/outcome
timestamps. Browser replay never seeks live physics. A Three.js world displays
MuJoCo poses, not an independently simulated second body. `/learn` provides the
educational paper; `/` provides the bilingual interactive dashboard.

An opt-in mocap sphere provides interactive moving-obstacle interventions.
Validated mouse targets go to the simulation worker, never the brain; actual
geometry moves with a speed limit. CEC2 includes measured position and raw rays
for faithful replay, with CEC1 compatibility. The headless comparison default
remains unchanged (no sphere). The sensor-lab preview is a distinct offline
fixed-body MuJoCo coverage assay, not learned behavior or camera perception.

Safety scope: software simulation only, no hardware transport, credential,
external service, telemetry, CUDA or global package dependency. Shell wrappers
put caches, temporary data and virtual environments inside this repository.

## Explicit navigation baseline (not part of MaleCNS)

`navigation.py` is a separate privileged-map engineering controller: numbered
3D waypoints → inflated-geometry A* path → velocity tracking and dynamic sphere
avoidance → the same ActionIntent/DroneAdapter/low-level controller. It never
teleports the body or edits neural activity to mimic cognition. The dashboard
selects exactly one driver: MaleCNS, waypoint baseline, or avoidance/hold baseline.
Baseline modes do not step/learn the brain and record zero activity with an
explicit inactive label; no silent fallback is installed in the neural path.
Perfect map/pose/sphere state is a deliberate information advantage and precludes
claiming fair superiority over the distance-only neural controller.

CEC3 adds driver, target and route progress to the time-aligned binary recording;
CEC1/2 replay remains supported. Waypoint coordinates are episode metadata,
route changes are audited commands. Viewer replay cannot drive the live worker.

## Neural goal experiment

The optional `neural_goal` driver has a separate GoalConditionedBrain and
checkpoint. An external WaypointTask supplies a target; the sensor adapter
converts ideal-localizer relative error into six sensory channels. Artificial
CX electrodes feed the same fixed connectome, and individual DN activity feeds
a supervised calibrated decoder. There is no direct target→action skip, A*,
teacher execution or engineered avoidance fallback during neural evaluation.
The `goal_experiment.py` teacher is used only offline for calibration and as an
explicit sensor-matched evaluation condition. It is not imported by GoalBrain.
This mode uses no online reward update; legacy exploration remains unchanged.

CEC4 preserves existing packet layout and adds the six actual goal channels,
with a distinct driver identifier. Dataset anatomy and active-neuron ordering
stay identical. The viewer supports active-brain lesions, same-clock replay,
and a locally served foundations reference with primary citations.
