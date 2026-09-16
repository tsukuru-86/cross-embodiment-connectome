import assert from "node:assert/strict";
import { decodeTelemetryFrame, expectedFrameBytes } from "./protocol.js";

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
console.log("protocol decoder: ok");
