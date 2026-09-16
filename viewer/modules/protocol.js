/** Binary protocol helpers for TelemetryFrame v1 through v4.
 *
 * All fields are decoded with DataView so the unaligned sensor block and the
 * little endian wire format are explicit.  The decoder returns Uint8Array
 * rates/masks without inventing spikes or interpolated activity.
 */

export const TELEMETRY_MAGIC = "CEC1";
export const TELEMETRY_MAGIC_V2 = "CEC2";
export const TELEMETRY_MAGIC_V3 = "CEC3";
export const TELEMETRY_MAGIC_V4 = "CEC4";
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

export function expectedExtendedFrameBytes(neuronCount) {
  return expectedFrameBytes(neuronCount) + 48;
}

export function expectedNavigationFrameBytes(neuronCount) {
  return expectedExtendedFrameBytes(neuronCount) + 32;
}

export function expectedGoalFrameBytes(neuronCount) {
  return expectedNavigationFrameBytes(neuronCount) + 24;
}

export function buildNavigationCommand(mode, route = []) {
  if (!["waypoint", "neural_goal", "hold", "malecns"].includes(mode)) throw new Error("invalid navigation mode");
  const command = { type: "navigation", mode };
  if (mode === "waypoint" || mode === "neural_goal") {
    if (!Array.isArray(route) || route.length < 1 || route.length > 20) throw new Error("waypoint route must contain 1 to 20 IDs");
    command.route = route.slice();
  }
  return command;
}

export function decodeTelemetryFrame(buffer, neuronCount) {
  const expected = expectedFrameBytes(neuronCount);
  if (!(buffer instanceof ArrayBuffer)) {
    throw new TypeError("TelemetryFrame must be an ArrayBuffer");
  }
  if (buffer.byteLength !== expected && buffer.byteLength !== expectedExtendedFrameBytes(neuronCount) && buffer.byteLength !== expectedNavigationFrameBytes(neuronCount) && buffer.byteLength !== expectedGoalFrameBytes(neuronCount)) {
    throw new Error(`TelemetryFrame size ${buffer.byteLength} does not match a CEC1–CEC4 frame`);
  }
  const view = new DataView(buffer);
  let magic = "";
  for (let index = 0; index < 4; index += 1) magic += String.fromCharCode(view.getUint8(index));
  const version = magic === TELEMETRY_MAGIC_V4 ? 4 : magic === TELEMETRY_MAGIC_V3 ? 3 : magic === TELEMETRY_MAGIC_V2 ? 2 : magic === TELEMETRY_MAGIC ? 1 : 0;
  if (!version) throw new Error(`bad telemetry magic ${magic}`);
  if ((version === 1 && buffer.byteLength !== expected) || (version === 2 && buffer.byteLength !== expectedExtendedFrameBytes(neuronCount)) || (version === 3 && buffer.byteLength !== expectedNavigationFrameBytes(neuronCount)) || (version === 4 && buffer.byteLength !== expectedGoalFrameBytes(neuronCount))) {
    throw new Error(`Telemetry ${magic} size ${buffer.byteLength} does not match neuron count ${neuronCount}`);
  }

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

  const frame = {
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
  if (version >= 2) {
    const extraOffset = expected;
    const obstaclePosition = new Float32Array(3);
    const rayDistances = new Float32Array(8);
    for (let index = 0; index < 3; index += 1) obstaclePosition[index] = finite(view.getFloat32(extraOffset + 4 * index, true), `obstacle position ${index}`);
    for (let index = 0; index < 8; index += 1) rayDistances[index] = finite(view.getFloat32(extraOffset + 12 + 4 * index, true), `ray distance ${index}`);
    frame.obstaclePosition = obstaclePosition;
    frame.rayDistances = rayDistances;
    frame.interactiveEnabled = view.getUint32(extraOffset + 44, true) !== 0;
    frame.protocolVersion = version;
  } else {
    frame.obstaclePosition = null;
    frame.rayDistances = null;
    frame.interactiveEnabled = false;
    frame.protocolVersion = 1;
  }
  if (version >= 3) {
    const navigationOffset = expectedExtendedFrameBytes(neuronCount);
    frame.driver = view.getUint32(navigationOffset, true);
    frame.targetId = view.getUint32(navigationOffset + 4, true);
    frame.routeIndex = view.getUint32(navigationOffset + 8, true);
    frame.routeLength = view.getUint32(navigationOffset + 12, true);
    frame.navFlags = view.getUint32(navigationOffset + 16, true);
    if ((version === 3 && frame.driver > 2) || (version >= 4 && frame.driver > 3) || (frame.navFlags & ~3) !== 0) {
      throw new Error("invalid navigation telemetry fields");
    }
    const targetPosition = new Float32Array(3);
    for (let index = 0; index < 3; index += 1) targetPosition[index] = finite(view.getFloat32(navigationOffset + 20 + 4 * index, true), `navigation target position ${index}`);
    frame.targetPosition = targetPosition;
  } else {
    frame.driver = 0;
    frame.targetId = 0;
    frame.routeIndex = 0;
    frame.routeLength = 0;
    frame.navFlags = 0;
    frame.targetPosition = null;
  }
  if (version >= 4) {
    const goalOffset = expectedNavigationFrameBytes(neuronCount);
    const goalFeatures = new Float32Array(6);
    for (let index = 0; index < 6; index += 1) {
      const value = finite(view.getFloat32(goalOffset + 4 * index, true), `goal feature ${index}`);
      if (value < 0 || value > 1) throw new Error(`goal feature ${index} must be in [0, 1]`);
      goalFeatures[index] = value;
    }
    frame.goalFeatures = goalFeatures;
  } else {
    frame.goalFeatures = null;
  }
  return frame;
}
