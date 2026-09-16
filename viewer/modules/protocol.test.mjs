import assert from "node:assert/strict";
import { buildNavigationCommand, decodeTelemetryFrame, expectedFrameBytes, expectedExtendedFrameBytes, expectedNavigationFrameBytes, expectedGoalFrameBytes } from "./protocol.js";

const n = 3;
const buffer = new ArrayBuffer(expectedFrameBytes(n));
const bytes = new Uint8Array(buffer);
bytes.set([67, 69, 67, 49]); // CEC1
const view = new DataView(buffer);
view.setUint32(4, 17, true);
view.setFloat64(8, 12.5, true);
for (let i = 0; i < 3; i += 1) view.setFloat32(16 + i * 4, i + 0.25, true);
for (let i = 0; i < 4; i += 1) view.setFloat32(28 + i * 4, i / 10, true);
for (let i = 0; i < 5; i += 1) view.setFloat32(44 + i * 4, -0.5 + i / 10, true);
view.setFloat32(64, 0.8, true);
view.setFloat32(68, -0.25, true);
view.setUint32(72, 4, true);
view.setFloat32(76, 1.25, true);
for (let i = 0; i < 3; i += 1) view.setFloat32(80 + i * 4, i + 1.25, true);
view.setFloat32(92, 0.2, true);
bytes.set([0, 128, 255], 96);
bytes.set([0, 1, 0], 99);
for (let i = 0; i < 25; i += 1) view.setFloat32(102 + i * 4, i / 10, true);

const frame = decodeTelemetryFrame(buffer, n);
assert.equal(frame.sequence, 17);
assert.equal(frame.timestamp, 12.5);
assert.deepEqual([...frame.rates], [0, 128, 255]);
assert.deepEqual([...frame.disabled], [0, 1, 0]);
assert.equal(frame.sensors[0], 0);
assert.equal(frame.driver, 0);
assert.equal(frame.targetId, 0);
assert.ok(Math.abs(frame.sensors[24] - 2.4) < 1e-6);
assert.throws(() => decodeTelemetryFrame(buffer.slice(0, -1), n), /size/);
assert.throws(() => decodeTelemetryFrame(buffer, 4), /size/);

const extended = new ArrayBuffer(expectedExtendedFrameBytes(n));
new Uint8Array(extended).set(new Uint8Array(buffer));
new Uint8Array(extended).set([67, 69, 67, 50]); // CEC2
const extendedView = new DataView(extended);
const extra = expectedFrameBytes(n);
extendedView.setFloat32(extra, 2.5, true);
extendedView.setFloat32(extra + 4, -1.25, true);
extendedView.setFloat32(extra + 8, 3.75, true);
for (let i = 0; i < 8; i += 1) extendedView.setFloat32(extra + 12 + i * 4, i + 0.5, true);
extendedView.setUint32(extra + 44, 1, true);
const extendedFrame = decodeTelemetryFrame(extended, n);
assert.equal(extendedFrame.protocolVersion, 2);
assert.deepEqual([...extendedFrame.obstaclePosition], [2.5, -1.25, 3.75]);
assert.deepEqual([...extendedFrame.rayDistances], [0.5, 1.5, 2.5, 3.5, 4.5, 5.5, 6.5, 7.5]);
assert.equal(extendedFrame.interactiveEnabled, true);
const navigation = new ArrayBuffer(expectedNavigationFrameBytes(n));
new Uint8Array(navigation).set(new Uint8Array(extended));
new Uint8Array(navigation).set([67, 69, 67, 51]); // CEC3
const navigationView = new DataView(navigation);
const navigationOffset = expectedExtendedFrameBytes(n);
navigationView.setUint32(navigationOffset, 1, true); // waypoint driver
navigationView.setUint32(navigationOffset + 4, 4, true);
navigationView.setUint32(navigationOffset + 8, 2, true);
navigationView.setUint32(navigationOffset + 12, 5, true);
navigationView.setUint32(navigationOffset + 16, 3, true); // complete + avoid active
navigationView.setFloat32(navigationOffset + 20, 1.5, true);
navigationView.setFloat32(navigationOffset + 24, -2.5, true);
navigationView.setFloat32(navigationOffset + 28, 2.25, true);
const navigationFrame = decodeTelemetryFrame(navigation, n);
assert.equal(navigationFrame.protocolVersion, 3);
assert.equal(navigationFrame.driver, 1);
assert.equal(navigationFrame.targetId, 4);
assert.equal(navigationFrame.routeIndex, 2);
assert.equal(navigationFrame.routeLength, 5);
assert.equal(navigationFrame.navFlags, 3);
assert.deepEqual([...navigationFrame.targetPosition], [1.5, -2.5, 2.25]);
const goal = new ArrayBuffer(expectedGoalFrameBytes(n));
new Uint8Array(goal).set(new Uint8Array(navigation));
new Uint8Array(goal).set([67, 69, 67, 52]); // CEC4
const goalView = new DataView(goal);
goalView.setUint32(navigationOffset, 3, true); // neural goal driver
const goalOffset = expectedNavigationFrameBytes(n);
for (let i = 0; i < 6; i += 1) goalView.setFloat32(goalOffset + i * 4, (i + 1) / 10, true);
const goalFrame = decodeTelemetryFrame(goal, n);
assert.equal(goalFrame.protocolVersion, 4);
assert.equal(goalFrame.driver, 3);
assert.ok(Math.abs(goalFrame.goalFeatures[5] - 0.6) < 1e-6);
assert.equal(goal.byteLength, expectedNavigationFrameBytes(n) + 24);
const corruptGoal = goal.slice(0);
new DataView(corruptGoal).setFloat32(goalOffset, 1.1, true);
assert.throws(() => decodeTelemetryFrame(corruptGoal, n), /goal feature 0/);
const corruptDriver = goal.slice(0);
new DataView(corruptDriver).setUint32(navigationOffset, 4, true);
assert.throws(() => decodeTelemetryFrame(corruptDriver, n), /navigation telemetry/);
assert.deepEqual(buildNavigationCommand("hold"), { type: "navigation", mode: "hold" });
assert.deepEqual(buildNavigationCommand("malecns", [5]), { type: "navigation", mode: "malecns" });
assert.deepEqual(buildNavigationCommand("waypoint", [1, 5]), { type: "navigation", mode: "waypoint", route: [1, 5] });
assert.deepEqual(buildNavigationCommand("neural_goal", [5, 2]), { type: "navigation", mode: "neural_goal", route: [5, 2] });
assert.deepEqual(buildNavigationCommand("hold", [1]), { type: "navigation", mode: "hold" });
console.log("protocol decoder: ok");
