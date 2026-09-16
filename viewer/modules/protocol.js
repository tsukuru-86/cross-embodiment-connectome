/** Binary protocol helpers for TelemetryFrame v1.
 *
 * All fields are decoded with DataView so the unaligned sensor block and the
 * little endian wire format are explicit.  The decoder returns Uint8Array
 * rates/masks without inventing spikes or interpolated activity.
 */

export const TELEMETRY_MAGIC = "CEC1";
export const TELEMETRY_HEADER_BYTES = 96;
export const SENSOR_FEATURE_COUNT = 25;

function finite(value, label) {
  if (!Number.isFinite(value)) throw new Error(`non-finite ${label}`);
  return value;
}

export function expectedFrameBytes(neuronCount) {
  if (!Number.isInteger(neuronCount) || neuronCount < 1) {
    throw new Error("neuronCount must be a positive integer");
  }
  return TELEMETRY_HEADER_BYTES + 2 * neuronCount + 4 * SENSOR_FEATURE_COUNT;
}

export function decodeTelemetryFrame(buffer, neuronCount) {
  const expected = expectedFrameBytes(neuronCount);
  if (!(buffer instanceof ArrayBuffer)) {
    throw new TypeError("TelemetryFrame must be an ArrayBuffer");
  }
  if (buffer.byteLength !== expected) {
    throw new Error(`TelemetryFrame size ${buffer.byteLength} != ${expected}`);
  }
  const view = new DataView(buffer);
  let magic = "";
  for (let index = 0; index < 4; index += 1) magic += String.fromCharCode(view.getUint8(index));
  if (magic !== TELEMETRY_MAGIC) throw new Error(`bad telemetry magic ${magic}`);

  const sequence = view.getUint32(4, true);
  const timestamp = finite(view.getFloat64(8, true), "timestamp");
  const position = new Float32Array(3);
  for (let index = 0; index < 3; index += 1) position[index] = finite(view.getFloat32(16 + 4 * index, true), "position");
  const orientation = new Float32Array(4);
  for (let index = 0; index < 4; index += 1) orientation[index] = finite(view.getFloat32(28 + 4 * index, true), "orientation");
  const action = new Float32Array(5);
  for (let index = 0; index < 5; index += 1) action[index] = finite(view.getFloat32(44 + 4 * index, true), "action");
  const battery = finite(view.getFloat32(64, true), "battery");
  const reward = finite(view.getFloat32(68, true), "reward");
  const collisions = view.getUint32(72, true);
  const speedMultiplier = finite(view.getFloat32(76, true), "speed multiplier");
  const velocity = new Float32Array(3);
  for (let index = 0; index < 3; index += 1) velocity[index] = finite(view.getFloat32(80 + 4 * index, true), "velocity");
  const neuralMean = finite(view.getFloat32(92, true), "neural mean");

  const rates = new Uint8Array(buffer, TELEMETRY_HEADER_BYTES, neuronCount).slice();
  const disabled = new Uint8Array(buffer, TELEMETRY_HEADER_BYTES + neuronCount, neuronCount).slice();
  const sensorOffset = TELEMETRY_HEADER_BYTES + 2 * neuronCount;
  const sensors = new Float32Array(SENSOR_FEATURE_COUNT);
  for (let index = 0; index < SENSOR_FEATURE_COUNT; index += 1) {
    sensors[index] = finite(view.getFloat32(sensorOffset + 4 * index, true), `sensor ${index}`);
  }

  return {
    sequence,
    timestamp,
    position,
    orientation,
    action,
    battery,
    reward,
    collisions,
    speedMultiplier,
    velocity,
    neuralMean,
    rates,
    disabled,
    sensors,
  };
}

