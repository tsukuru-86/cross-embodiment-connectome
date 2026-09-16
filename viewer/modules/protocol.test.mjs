import assert from "node:assert/strict";
import { decodeTelemetryFrame, expectedFrameBytes, expectedExtendedFrameBytes } from "./protocol.js";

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
console.log("protocol decoder: ok");
