import * as THREE from "/viewer/vendor/three.module.js";
import { OrbitControls } from "/viewer/vendor/OrbitControls.js";
import { buildNavigationCommand, decodeTelemetryFrame } from "./modules/protocol.js";

const $ = (id) => document.getElementById(id);
const state = {
  mode: "live",
  n: 0,
  metadata: null,
  positions: null,
  currentFrame: null,
  history: [],
  runningMean: null,
  selected: null,
  contextToActive: new Map(),
  reconnectTimer: null,
  socket: null,
  replay: null,
  liveScene: null,
  lastLiveFrame: null,
  liveHello: null,
  liveN: 0,
  liveEpisodeKey: null,
  mappingValid: true,
  mappingError: "",
  statusSerial: 0,
  graphStats: null,
  interactiveAvailable: false,
  interactiveEnabled: false,
  desiredObstacleTarget: null,
  obstacleEditPending: false,
  obstacleCommandTimer: null,
  obstacleLastSent: null,
  waypoints: [],
  navigationRoute: [],
  navigationMode: "malecns",
  navigationDriver: 0,
  navigationRequestedMode: "malecns",
};

const fmt = (value, digits = 3) => Number.isFinite(value) ? Number(value).toFixed(digits) : "—";
const fmtPercent = (value) => Number.isFinite(value) ? `${(value * 100).toFixed(1)}%` : "—";
const clamp = (value, lo, hi) => Math.min(hi, Math.max(lo, value));
const bi = (english, japanese) => `${english} / ${japanese}`;

function notify(message, persistent = false) {
  const toast = $("toast");
  toast.textContent = message;
  toast.classList.add("visible");
  if (!persistent) window.setTimeout(() => toast.classList.remove("visible"), 3000);
}

function metadataValue(name, index, fallback = "—") {
  const values = state.metadata?.[name];
  return values && index >= 0 && index < values.length ? values[index] : fallback;
}

function activeMetadata(name) {
  const metadata = state.metadata;
  if (!metadata) return [];
  if (Array.isArray(metadata[`active_${name}`])) return metadata[`active_${name}`];
  if (metadata.active_metadata && Array.isArray(metadata.active_metadata[name])) return metadata.active_metadata[name];
  const full = metadata[name];
  const indices = metadata.active_indices;
  if (!Array.isArray(full) || !Array.isArray(indices)) return [];
  return indices.map((contextIndex) => contextIndex >= 0 ? full[contextIndex] : "unmapped");
}

function metadataActiveIds() {
  return activeMetadata("ids").map((value) => String(value));
}

function validateActiveMapping(message) {
  const announced = message?.active_ids;
  if (!state.metadata || !Array.isArray(announced)) {
    state.mappingValid = true;
    state.mappingError = "";
    return true;
  }
  const expected = metadataActiveIds();
  const actual = announced.map((value) => String(value));
  state.mappingValid = expected.length === actual.length && expected.every((value, index) => value === actual[index]);
  state.mappingError = state.mappingValid ? "" : bi("active neuron ID mapping mismatch", "activeニューロンID対応が不一致");
  return state.mappingValid;
}

function episodeKey(message) {
  return JSON.stringify({ recording: message?.recording ?? null, seed: message?.seed ?? null, config: message?.config?.seed ?? null });
}

class WorldView {
  constructor(container) {
    this.container = container;
    this.scene = new THREE.Scene();
    this.scene.background = new THREE.Color(0x070a10);
    this.camera = new THREE.PerspectiveCamera(42, 1, 0.05, 100);
    this.camera.up.set(0, 0, 1);
    this.camera.position.set(11, -13, 9);
    this.renderer = new THREE.WebGLRenderer({ antialias: true, powerPreference: "high-performance" });
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    container.appendChild(this.renderer.domElement);
    this.controls = new OrbitControls(this.camera, this.renderer.domElement);
    this.controls.target.set(0, 0, 1.2);
    this.controls.enableDamping = true;
    this.scene.add(new THREE.HemisphereLight(0xa9c8ff, 0x182030, 1.6));
    const key = new THREE.DirectionalLight(0xffffff, 1.6);
    key.position.set(4, -5, 12);
    this.scene.add(key);
    const floor = new THREE.Mesh(new THREE.PlaneGeometry(20, 20), new THREE.MeshStandardMaterial({ color: 0x101925, roughness: 0.92, metalness: 0.02 }));
    floor.position.z = -0.012;
    this.scene.add(floor);
    this.grid = new THREE.GridHelper(20, 20, 0x27364d, 0x172338);
    this.grid.rotation.x = Math.PI / 2;
    this.grid.position.z = 0.002;
    this.scene.add(this.grid);
    this.axis = new THREE.ArrowHelper(new THREE.Vector3(0, 0, 1), new THREE.Vector3(-8.8, -8.8, 0), 5, 0x69d6e8, 0.22, 0.12);
    this.scene.add(this.axis);
    this.staticGroup = new THREE.Group();
    this.scene.add(this.staticGroup);
    this.waypointGroup = new THREE.Group();
    this.scene.add(this.waypointGroup);
    this.waypointMarkers = new Map();
    this.waypointTarget = new THREE.Mesh(new THREE.SphereGeometry(0.22, 18, 12), new THREE.MeshBasicMaterial({ color: 0xffd45c, transparent: true, opacity: 0.92 }));
    this.waypointTarget.visible = false;
    this.scene.add(this.waypointTarget);
    this.waypointRoute = new THREE.Line(new THREE.BufferGeometry(), new THREE.LineBasicMaterial({ color: 0xffd45c, transparent: true, opacity: 0.78 }));
    this.waypointRoute.visible = false;
    this.scene.add(this.waypointRoute);
    this.telemetryGroup = new THREE.Group();
    this.scene.add(this.telemetryGroup);
    this.interactiveRadius = 0.45;
    this.interactiveObstacle = new THREE.Mesh(
      new THREE.SphereGeometry(this.interactiveRadius, 24, 16),
      new THREE.MeshStandardMaterial({ color: 0xf06d74, emissive: 0x351419, emissiveIntensity: 0.65, roughness: 0.42, transparent: true, opacity: 0.9 }),
    );
    this.interactiveObstacle.visible = false;
    this.telemetryGroup.add(this.interactiveObstacle);
    this.obstacleGhost = new THREE.Mesh(
      new THREE.SphereGeometry(this.interactiveRadius, 20, 12),
      new THREE.MeshBasicMaterial({ color: 0xffc857, wireframe: true, transparent: true, opacity: 0.75 }),
    );
    this.obstacleGhost.visible = false;
    this.telemetryGroup.add(this.obstacleGhost);
    this.rayGroup = new THREE.Group();
    this.telemetryGroup.add(this.rayGroup);
    this.rayDirections = [
      new THREE.Vector3(1, 0, 0), new THREE.Vector3(Math.SQRT1_2, Math.SQRT1_2, 0),
      new THREE.Vector3(Math.SQRT1_2, -Math.SQRT1_2, 0), new THREE.Vector3(0, 1, 0),
      new THREE.Vector3(0, -1, 0), new THREE.Vector3(0, 0, 1),
      new THREE.Vector3(0, 0, -1), new THREE.Vector3(-1, 0, 0),
    ];
    this.rayLines = this.rayDirections.map((direction, index) => {
      const geometry = new THREE.BufferGeometry();
      geometry.setAttribute("position", new THREE.Float32BufferAttribute([0, 0, 0, direction.x, direction.y, direction.z], 3));
      const line = new THREE.Line(geometry, new THREE.LineBasicMaterial({ color: [0x64d8cb, 0x7cc9ff, 0x7cc9ff, 0x7de2a4, 0x7de2a4, 0xc8a6ff, 0xffa6c8, 0xffcf70][index], transparent: true, opacity: 0.75 }));
      line.visible = false;
      this.rayGroup.add(line);
      return line;
    });
    this.showRays = true;
    this.editing = false;
    this.editHeight = 1.2;
    this.editCallback = null;
    this.editPointerId = null;
    this.raycaster = new THREE.Raycaster();
    this.editPlane = new THREE.Plane(new THREE.Vector3(0, 0, 1), -this.editHeight);
    this.renderer.domElement.addEventListener("pointerdown", (event) => this.handleEditPointerDown(event));
    this.renderer.domElement.addEventListener("pointermove", (event) => this.handleEditPointerMove(event));
    this.renderer.domElement.addEventListener("pointerup", (event) => this.handleEditPointerUp(event));
    this.renderer.domElement.addEventListener("pointercancel", (event) => this.handleEditPointerUp(event));
    this.altitudeLineGeometry = new THREE.BufferGeometry();
    this.altitudeLineGeometry.setAttribute("position", new THREE.Float32BufferAttribute([0, 0, 0, 0, 0, 0], 3));
    this.altitudeLine = new THREE.Line(this.altitudeLineGeometry, new THREE.LineBasicMaterial({ color: 0x69d6e8, transparent: true, opacity: 0.8 }));
    this.altitudeLine.visible = false;
    this.telemetryGroup.add(this.altitudeLine);
    this.groundMarker = new THREE.Mesh(new THREE.RingGeometry(0.13, 0.18, 24), new THREE.MeshBasicMaterial({ color: 0x69d6e8, transparent: true, opacity: 0.85, side: THREE.DoubleSide }));
    this.groundMarker.visible = false;
    this.telemetryGroup.add(this.groundMarker);
    this.drone = this.makeDrone();
    this.drone.visible = false;
    this.scene.add(this.drone);
    this.resizeObserver = new ResizeObserver(() => this.resize());
    this.resizeObserver.observe(container);
    this.resize();
    this.setCameraPreset("iso");
    this.animate = this.animate.bind(this);
    requestAnimationFrame(this.animate);
  }

  makeDrone() {
    const group = new THREE.Group();
    const body = new THREE.Mesh(
      new THREE.BoxGeometry(0.34, 0.34, 0.12),
      new THREE.MeshStandardMaterial({ color: 0x6fd7e5, roughness: 0.45, metalness: 0.35 }),
    );
    group.add(body);
    const armMaterial = new THREE.MeshStandardMaterial({ color: 0x8795aa, roughness: 0.6 });
    for (const rotation of [Math.PI / 4, -Math.PI / 4]) {
      const arm = new THREE.Mesh(new THREE.BoxGeometry(0.82, 0.045, 0.035), armMaterial);
      arm.rotation.z = rotation;
      group.add(arm);
    }
    const rotorMaterial = new THREE.MeshBasicMaterial({ color: 0xf6c969, transparent: true, opacity: 0.68 });
    for (const [x, y] of [[0.29, 0.29], [0.29, -0.29], [-0.29, -0.29], [-0.29, 0.29]]) {
      const rotor = new THREE.Mesh(new THREE.RingGeometry(0.07, 0.082, 18), rotorMaterial);
      rotor.position.set(x, y, 0.03);
      group.add(rotor);
    }
    return group;
  }

  setScene(sceneData) {
    while (this.staticGroup.children.length) {
      const object = this.staticGroup.children.pop();
      object.traverse((child) => {
        child.geometry?.dispose();
        child.material?.dispose();
      });
    }
    for (const obstacle of sceneData?.obstacles || []) {
      const position = obstacle.position || obstacle.pos || [0, 0, 0];
      const size = obstacle.size || [0.5, 0.5, 0.5];
      let mesh;
      if ((obstacle.kind || obstacle.type) === "cylinder") {
        const radius = Number(size[0]) || 0.4;
        const height = (Number(size[1]) || 0.5) * 2;
        mesh = new THREE.Mesh(new THREE.CylinderGeometry(radius, radius, height, 18), new THREE.MeshStandardMaterial({ color: 0x43566c, roughness: 0.85 }));
        mesh.rotation.x = Math.PI / 2;
      } else {
        mesh = new THREE.Mesh(new THREE.BoxGeometry((Number(size[0]) || 0.5) * 2, (Number(size[1]) || 0.5) * 2, (Number(size[2]) || 0.5) * 2), new THREE.MeshStandardMaterial({ color: 0x43566c, roughness: 0.85 }));
      }
      mesh.position.fromArray(position);
      this.staticGroup.add(mesh);
    }
    const dock = sceneData?.dock_position;
    if (Array.isArray(dock) && dock.length >= 3) {
      const dockMesh = new THREE.Mesh(new THREE.CylinderGeometry(0.72, 0.72, 0.04, 32), new THREE.MeshStandardMaterial({ color: 0x43bd82, emissive: 0x123923, emissiveIntensity: 0.5 }));
      dockMesh.rotation.x = Math.PI / 2;
      dockMesh.position.fromArray(dock);
      this.staticGroup.add(dockMesh);
    }
    const interactive = sceneData?.interactive_obstacle;
    this.interactiveEnabled = Boolean(interactive?.enabled);
    state.interactiveAvailable = Boolean(interactive?.enabled);
    if (Number.isFinite(Number(interactive?.radius)) && Number(interactive.radius) > 0) {
      this.interactiveRadius = Number(interactive.radius);
      this.interactiveObstacle.geometry.dispose();
      this.interactiveObstacle.geometry = new THREE.SphereGeometry(this.interactiveRadius, 24, 16);
      this.obstacleGhost.geometry.dispose();
      this.obstacleGhost.geometry = new THREE.SphereGeometry(this.interactiveRadius, 20, 12);
    }
    if (Array.isArray(interactive?.target) && interactive.target.length >= 3) this.setDesiredTarget(interactive.target, "desired");
    else this.setDesiredTarget(null);
    this.setWaypoints(sceneData?.waypoints || []);
    updateInteractiveAvailability();
  }

  makeWaypointLabel(id) {
    const canvas = document.createElement("canvas"); canvas.width = 96; canvas.height = 96;
    const context = canvas.getContext("2d"); context.clearRect(0, 0, 96, 96); context.fillStyle = "#0a111c"; context.beginPath(); context.arc(48, 48, 31, 0, Math.PI * 2); context.fill(); context.strokeStyle = "#f6c969"; context.lineWidth = 5; context.stroke(); context.fillStyle = "#fff1bd"; context.font = "bold 38px sans-serif"; context.textAlign = "center"; context.textBaseline = "middle"; context.fillText(String(id), 48, 50);
    const texture = new THREE.CanvasTexture(canvas); const material = new THREE.SpriteMaterial({ map: texture, transparent: true, depthTest: false }); const sprite = new THREE.Sprite(material); sprite.scale.set(0.48, 0.48, 0.48); return sprite;
  }

  setWaypoints(waypoints) {
    while (this.waypointGroup.children.length) {
      const object = this.waypointGroup.children.pop(); object.traverse((child) => { child.geometry?.dispose(); if (child.material?.map) child.material.map.dispose(); child.material?.dispose(); });
    }
    this.waypointMarkers.clear();
    state.waypoints = (waypoints || []).filter((waypoint) => Number.isInteger(Number(waypoint.id)) && Array.isArray(waypoint.position) && waypoint.position.length >= 3).map((waypoint) => ({ id: Number(waypoint.id), position: waypoint.position.slice(0, 3).map(Number) }));
    for (const waypoint of state.waypoints) {
      const group = new THREE.Group(); const marker = new THREE.Mesh(new THREE.SphereGeometry(0.14, 16, 10), new THREE.MeshStandardMaterial({ color: 0xf6c969, emissive: 0x493c18, emissiveIntensity: 0.45 })); marker.position.fromArray(waypoint.position); group.add(marker);
      const label = this.makeWaypointLabel(waypoint.id); label.position.set(waypoint.position[0], waypoint.position[1], waypoint.position[2] + 0.28); group.add(label); this.waypointGroup.add(group); this.waypointMarkers.set(waypoint.id, { group, marker, label });
    }
    this.setWaypointRoute(state.navigationRoute);
  }

  setWaypointRoute(route) {
    state.navigationRoute = Array.isArray(route) ? route.map(Number).filter(Number.isInteger) : [];
    const points = state.navigationRoute.map((id) => state.waypoints.find((waypoint) => waypoint.id === id)?.position).filter(Boolean);
    if (points.length < 2) { this.waypointRoute.visible = false; return; }
    const positions = new Float32Array(points.flat()); this.waypointRoute.geometry.dispose(); this.waypointRoute.geometry = new THREE.BufferGeometry(); this.waypointRoute.geometry.setAttribute("position", new THREE.BufferAttribute(positions, 3)); this.waypointRoute.visible = true;
  }

  highlightWaypoint(targetId) {
    for (const [id, item] of this.waypointMarkers) { const active = Number(id) === Number(targetId) && Number(targetId) > 0; item.marker.material.color.setHex(active ? 0xff7e82 : 0xf6c969); item.marker.scale.setScalar(active ? 1.55 : 1); }
  }

  setFrame(frame) {
    this.currentRayFrame = frame;
    this.drone.visible = true;
    this.drone.position.fromArray(frame.position);
    const q = frame.orientation;
    const norm = Math.hypot(q[0], q[1], q[2], q[3]);
    if (norm > 1e-6) this.drone.quaternion.set(q[1] / norm, q[2] / norm, q[3] / norm, q[0] / norm);
    const line = this.altitudeLineGeometry.getAttribute("position");
    line.setXYZ(0, frame.position[0], frame.position[1], 0);
    line.setXYZ(1, frame.position[0], frame.position[1], frame.position[2]);
    line.needsUpdate = true;
    this.altitudeLine.visible = true;
    this.groundMarker.position.set(frame.position[0], frame.position[1], 0.006);
    this.groundMarker.visible = true;
    const hasInteractive = frame.protocolVersion >= 2 && frame.interactiveEnabled && frame.obstaclePosition && frame.obstaclePosition.length >= 3;
    this.interactiveObstacle.visible = hasInteractive;
    if (hasInteractive) this.interactiveObstacle.position.fromArray(frame.obstaclePosition);
    if (frame.protocolVersion < 2) this.obstacleGhost.visible = false;
    else if (!this.editing && !state.obstacleEditPending && state.desiredObstacleTarget) this.obstacleGhost.visible = true;
    const hasRays = frame.protocolVersion >= 2 && frame.interactiveEnabled && frame.rayDistances;
    for (let index = 0; index < this.rayLines.length; index += 1) {
      const line = this.rayLines[index];
      line.visible = Boolean(hasRays && this.showRays);
      if (!line.visible) continue;
      const direction = this.rayDirections[index].clone().applyQuaternion(this.drone.quaternion).normalize();
      const distance = clamp(Number(frame.rayDistances[index]), 0, 8);
      const positions = line.geometry.getAttribute("position");
      positions.setXYZ(0, frame.position[0], frame.position[1], frame.position[2]);
      positions.setXYZ(1, frame.position[0] + direction.x * distance, frame.position[1] + direction.y * distance, frame.position[2] + direction.z * distance);
      positions.needsUpdate = true;
    }
    const hasNavigationTarget = frame.protocolVersion >= 3 && frame.targetPosition && frame.targetPosition.length >= 3 && (frame.targetId > 0 || frame.driver === 2 || frame.driver === 3);
    this.waypointTarget.visible = Boolean(hasNavigationTarget);
    if (hasNavigationTarget) this.waypointTarget.position.fromArray(frame.targetPosition);
    this.highlightWaypoint(hasNavigationTarget ? frame.targetId : 0);
  }

  setRaysVisible(visible) {
    this.showRays = Boolean(visible);
    if (!this.currentRayFrame) return;
    this.setFrame(this.currentRayFrame);
  }

  setDesiredTarget(target, status = "desired") {
    if (!target || target.length < 3 || !Array.from(target).slice(0, 3).every(Number.isFinite)) {
      this.obstacleGhost.visible = false;
      state.desiredObstacleTarget = null;
      return;
    }
    state.desiredObstacleTarget = target.slice(0, 3);
    this.obstacleGhost.position.fromArray(state.desiredObstacleTarget);
    this.obstacleGhost.visible = this.editing || status === "pending" || (status === "desired" && state.mode === "live");
  }

  setEditMode(enabled, height, callback) {
    this.editing = Boolean(enabled);
    this.editHeight = clamp(Number(height) || 1.2, 0.5, 4.5);
    this.editPlane.constant = -this.editHeight;
    this.editCallback = callback || null;
    this.controls.enabled = !this.editing;
    if (!this.editing) this.obstacleGhost.visible = false;
    else if (state.desiredObstacleTarget) this.obstacleGhost.visible = true;
  }

  setEditHeight(height) {
    this.editHeight = clamp(Number(height) || 1.2, 0.5, 4.5);
    this.editPlane.constant = -this.editHeight;
  }

  editPoint(event) {
    const rect = this.renderer.domElement.getBoundingClientRect();
    const pointer = new THREE.Vector2((event.clientX - rect.left) / rect.width * 2 - 1, -(event.clientY - rect.top) / rect.height * 2 + 1);
    this.raycaster.setFromCamera(pointer, this.camera);
    const hit = new THREE.Vector3();
    if (!this.raycaster.ray.intersectPlane(this.editPlane, hit)) return null;
    hit.x = clamp(hit.x, -9, 9); hit.y = clamp(hit.y, -9, 9); hit.z = this.editHeight;
    return [hit.x, hit.y, hit.z];
  }

  handleEditPointerDown(event) {
    if (!this.editing || event.button !== 0) return;
    const target = this.editPoint(event);
    if (!target) return;
    this.editPointerId = event.pointerId;
    this.renderer.domElement.setPointerCapture?.(event.pointerId);
    this.editCallback?.(target, true);
    event.preventDefault();
  }

  handleEditPointerMove(event) {
    if (!this.editing || this.editPointerId !== event.pointerId) return;
    const target = this.editPoint(event);
    if (target) this.editCallback?.(target, false);
  }

  handleEditPointerUp(event) {
    if (this.editPointerId !== event.pointerId) return;
    this.editPointerId = null;
    this.renderer.domElement.releasePointerCapture?.(event.pointerId);
  }

  setCameraPreset(preset) {
    const target = new THREE.Vector3(0, 0, 1.2);
    if (preset === "top") {
      this.camera.up.set(0, 1, 0);
      this.camera.position.set(0, 0, 15);
    } else if (preset === "side") {
      this.camera.up.set(0, 0, 1);
      this.camera.position.set(14, 0, 4.5);
    } else {
      this.camera.up.set(0, 0, 1);
      this.camera.position.set(11, -13, 9);
    }
    this.controls.target.copy(target);
    this.controls.update();
    for (const button of document.querySelectorAll(".camera-button")) button.classList.toggle("active", button.id === `camera-${preset}`);
  }

  resize() {
    const width = Math.max(1, this.container.clientWidth);
    const height = Math.max(1, this.container.clientHeight);
    this.camera.aspect = width / height;
    this.camera.updateProjectionMatrix();
    this.renderer.setSize(width, height, false);
  }

  animate() {
    this.controls.update();
    this.renderer.render(this.scene, this.camera);
    requestAnimationFrame(this.animate);
  }
}

class FpvView {
  constructor(container, world) {
    this.container = container;
    this.world = world;
    world.fpvView = this;
    this.scene = world.scene;
    this.camera = new THREE.PerspectiveCamera(50, 4 / 3, 0.03, 60);
    this.horizontalFov = 90;
    this.renderer = new THREE.WebGLRenderer({ antialias: true, powerPreference: "high-performance" });
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    container.appendChild(this.renderer.domElement);
    this.latestFrame = null;
    this.lastRenderedAt = 0;
    this.rendering = false;
    this.hiddenObjects = [world.grid, world.axis, world.altitudeLine, world.groundMarker, world.rayGroup, world.obstacleGhost, world.drone, world.waypointGroup, world.waypointTarget, world.waypointRoute];
    this.resizeObserver = new ResizeObserver(() => this.resize());
    this.resizeObserver.observe(container);
    this.resize();
    this.tick = this.tick.bind(this);
    requestAnimationFrame(this.tick);
  }

  setFov(degrees) {
    this.horizontalFov = clamp(Number(degrees) || 90, 60, 120);
    this.updateProjection();
  }

  setFrame(frame) {
    this.latestFrame = frame;
  }

  updateProjection() {
    const aspect = Math.max(0.1, this.container.clientWidth / Math.max(1, this.container.clientHeight));
    this.camera.aspect = aspect;
    this.camera.fov = THREE.MathUtils.radToDeg(2 * Math.atan(Math.tan(THREE.MathUtils.degToRad(this.horizontalFov) / 2) / aspect));
    this.camera.updateProjectionMatrix();
  }

  resize() {
    const width = Math.max(1, this.container.clientWidth);
    const height = Math.max(1, this.container.clientHeight);
    this.renderer.setSize(width, height, false);
    this.updateProjection();
  }

  renderLatest(now) {
    const frame = this.latestFrame;
    if (!frame || now - this.lastRenderedAt < 95) return;
    this.lastRenderedAt = now;
    const position = new THREE.Vector3().fromArray(frame.position);
    const q = frame.orientation;
    const norm = Math.hypot(q[0], q[1], q[2], q[3]);
    if (norm <= 1e-6) return;
    const orientation = new THREE.Quaternion(q[1] / norm, q[2] / norm, q[3] / norm, q[0] / norm);
    const forward = new THREE.Vector3(1, 0, 0).applyQuaternion(orientation).normalize();
    const up = new THREE.Vector3(0, 0, 1).applyQuaternion(orientation).normalize();
    this.camera.position.copy(position);
    this.camera.up.copy(up);
    this.camera.lookAt(position.clone().add(forward));
    const previous = this.hiddenObjects.map((object) => object.visible);
    this.hiddenObjects.forEach((object) => { object.visible = false; });
    this.rendering = true;
    try {
      this.renderer.render(this.scene, this.camera);
    } finally {
      this.rendering = false;
      this.hiddenObjects.forEach((object, index) => { object.visible = previous[index]; });
    }
    $("fpv-status").textContent = `${bi("geometry preview", "形状プレビュー")} · t ${fmt(frame.timestamp, 2)} s · FOV ${this.horizontalFov.toFixed(0)}°`;
  }

  tick(now) {
    this.renderLatest(now);
    requestAnimationFrame(this.tick);
  }
}

class AnatomyView {
  constructor(container) {
    this.container = container;
    this.scene = new THREE.Scene();
    this.scene.background = new THREE.Color(0x070a10);
    this.camera = new THREE.PerspectiveCamera(42, 1, 0.01, 100);
    this.camera.position.set(0, -0.2, 13);
    this.renderer = new THREE.WebGLRenderer({ antialias: true, powerPreference: "high-performance" });
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    container.appendChild(this.renderer.domElement);
    this.controls = new OrbitControls(this.camera, this.renderer.domElement);
    this.controls.enableDamping = true;
    this.points = null;
    this.pointContextIndices = [];
    this.activity = null;
    this.disabled = null;
    this.selectedMarker = new THREE.Mesh(new THREE.SphereGeometry(0.09, 16, 10), new THREE.MeshBasicMaterial({ color: 0xffffff, wireframe: true }));
    this.selectedMarker.visible = false;
    this.scene.add(this.selectedMarker);
    this.edgeObject = null;
    this.contextDisplay = new Map();
    this.activeDisplay = new Map();
    this.resizeObserver = new ResizeObserver(() => this.resize());
    this.resizeObserver.observe(container);
    container.addEventListener("pointerdown", (event) => this.pick(event));
    this.resize();
    this.animate = this.animate.bind(this);
    requestAnimationFrame(this.animate);
  }

  shaderMaterial() {
    return new THREE.ShaderMaterial({
      transparent: true,
      depthWrite: false,
      uniforms: {},
      vertexShader: `
        attribute float aActivity;
        attribute float aActive;
        attribute float aDisabled;
        attribute float aCategory;
        varying float vActivity;
        varying float vActive;
        varying float vDisabled;
        varying float vCategory;
        void main() {
          vActivity = aActivity; vActive = aActive; vDisabled = aDisabled; vCategory = aCategory;
          vec4 mvPosition = modelViewMatrix * vec4(position, 1.0);
          float baseSize = aActive > 0.5 ? 3.3 : 1.5;
          float minSize = aActive > 0.5 ? 2.1 : 1.0;
          float maxSize = aActive > 0.5 ? 4.2 : 2.0;
          gl_PointSize = clamp(baseSize * (28.0 / max(14.0, -mvPosition.z)), minSize, maxSize);
          gl_Position = projectionMatrix * mvPosition;
        }
      `,
      fragmentShader: `
        varying float vActivity;
        varying float vActive;
        varying float vDisabled;
        varying float vCategory;
        vec3 ramp(float x) {
          vec3 rateColor = mix(vec3(0.10, 0.24, 0.45), vec3(0.95, 0.38, 0.22), smoothstep(0.05, 0.75, x));
          vec3 categoryColor = vCategory < 0.5 ? vec3(0.30, 0.62, 0.88) : (vCategory < 1.5 ? vec3(0.68, 0.45, 0.92) : (vCategory < 2.5 ? vec3(0.91, 0.65, 0.27) : (vCategory < 3.5 ? vec3(0.37, 0.82, 0.58) : vec3(0.48, 0.52, 0.62))));
          return mix(rateColor, categoryColor, 0.28);
        }
        void main() {
          vec2 p = gl_PointCoord - vec2(0.5);
          if (dot(p, p) > 0.25) discard;
          vec3 color = vActive > 0.5 ? ramp(vActivity) : vec3(0.25, 0.29, 0.36);
          float alpha = vActive > 0.5 ? (vDisabled > 0.5 ? 0.18 : 0.86) : 0.38;
          gl_FragColor = vec4(color, alpha);
        }
      `,
    });
  }

  setMetadata(metadata, positions) {
    this.clearPoints();
    this.contextDisplay.clear();
    this.activeDisplay.clear();
    const ids = metadata.ids || [];
    const pointCount = Math.min(ids.length, Math.floor((positions?.length || 0) / 3));
    const valid = [];
    const min = new THREE.Vector3(Infinity, Infinity, Infinity);
    const max = new THREE.Vector3(-Infinity, -Infinity, -Infinity);
    for (let index = 0; index < pointCount; index += 1) {
      const source = new THREE.Vector3(positions[index * 3], positions[index * 3 + 1], positions[index * 3 + 2]);
      if (!source.toArray().every(Number.isFinite)) continue;
      valid.push({ index, source });
      min.min(source); max.max(source);
    }
    if (!valid.length) {
      $("anatomy-state").textContent = bi("No coordinates available", "座標なし");
      return;
    }
    const center = min.clone().add(max).multiplyScalar(0.5);
    const span = Math.max(max.x - min.x, max.y - min.y, max.z - min.z, 1);
    const scale = 9 / span;
    const contextToActive = state.contextToActive;
    const activeIndices = metadata.active_indices || [];
    const pointPositions = new Float32Array(valid.length * 3);
    const activities = new Float32Array(valid.length);
    const activeFlags = new Float32Array(valid.length);
    const disabled = new Float32Array(valid.length);
    const categories = new Float32Array(valid.length);
    const pointContext = new Int32Array(valid.length);
    const activeGroups = activeMetadata("groups");
    for (let point = 0; point < valid.length; point += 1) {
      const { index, source } = valid[point];
      const display = source.clone().sub(center).multiplyScalar(scale);
      pointPositions.set(display.toArray(), point * 3);
      pointContext[point] = index;
      this.contextDisplay.set(index, display);
      const active = contextToActive.get(index);
      if (active !== undefined) {
        activeFlags[point] = 1;
        const group = activeGroups[active] || "";
        categories[point] = group === "descending" ? 0 : group === "visual" ? 1 : group === "navigation" ? 2 : group === "intermediate" ? 3 : 4;
        this.activeDisplay.set(active, display.clone());
      }
    }
    // active_indices may contain -1 for simulated neurons without anatomical
    // coordinates; those neurons remain available to the raster/inspector.
    const geometry = new THREE.BufferGeometry();
    geometry.setAttribute("position", new THREE.BufferAttribute(pointPositions, 3));
    geometry.setAttribute("aActivity", new THREE.BufferAttribute(activities, 1).setUsage(THREE.DynamicDrawUsage));
    geometry.setAttribute("aActive", new THREE.BufferAttribute(activeFlags, 1));
    geometry.setAttribute("aDisabled", new THREE.BufferAttribute(disabled, 1).setUsage(THREE.DynamicDrawUsage));
    geometry.setAttribute("aCategory", new THREE.BufferAttribute(categories, 1));
    this.points = new THREE.Points(geometry, this.shaderMaterial());
    this.points.frustumCulled = false;
    this.pointContextIndices = pointContext;
    this.activity = activities;
    this.disabled = disabled;
    this.scene.add(this.points);
    this.controls.target.set(0, 0, 0);
    this.camera.position.set(0, -0.2, 14);
    const missing = (activeIndices.filter((index) => index < 0).length);
    const contextCount = Number(metadata.context_count || ids.length || valid.length);
    const omittedContext = Math.max(0, contextCount - valid.length);
    $("anatomy-state").textContent = `${contextCount.toLocaleString()} context · ${valid.length.toLocaleString()} plotted${omittedContext ? ` · ${omittedContext.toLocaleString()} missing coords` : ""} · ${missing} active without coordinates`;
  }

  clearPoints() {
    if (!this.points) return;
    this.scene.remove(this.points);
    this.points.geometry.dispose();
    this.points.material.dispose();
    this.points = null;
  }

  updateActivity(frame) {
    if (!this.points || !this.activity) return;
    if (!state.mappingValid) return;
    for (let point = 0; point < this.pointContextIndices.length; point += 1) {
      const active = state.contextToActive.get(this.pointContextIndices[point]);
      if (active !== undefined && active < frame.rates.length) {
        this.activity[point] = frame.rates[active] / 255;
        this.disabled[point] = frame.disabled[active] ? 1 : 0;
      }
    }
    this.points.geometry.getAttribute("aActivity").needsUpdate = true;
    this.points.geometry.getAttribute("aDisabled").needsUpdate = true;
  }

  setSelection(contextIndex) {
    const display = this.contextDisplay.get(contextIndex);
    this.selectedMarker.visible = Boolean(display);
    if (display) this.selectedMarker.position.copy(display);
  }

  setEdges(graph) {
    if (this.edgeObject) {
      this.scene.remove(this.edgeObject);
      this.edgeObject.geometry.dispose();
      this.edgeObject.material.dispose();
      this.edgeObject = null;
    }
    const edges = (graph?.edges || []).slice(0, 2000);
    if (!edges.length) return;
    const vertices = [];
    const colors = [];
    for (const edge of edges) {
      const pre = this.activeDisplay.get(Number(edge.pre));
      const post = this.activeDisplay.get(Number(edge.post));
      if (!pre || !post) continue;
      vertices.push(...pre.toArray(), ...post.toArray());
      const color = Number(edge.weight) >= 0 ? [0.33, 0.72, 0.86] : [0.93, 0.35, 0.38];
      colors.push(...color, ...color);
    }
    if (!vertices.length) return;
    const geometry = new THREE.BufferGeometry();
    geometry.setAttribute("position", new THREE.Float32BufferAttribute(vertices, 3));
    geometry.setAttribute("color", new THREE.Float32BufferAttribute(colors, 3));
    this.edgeObject = new THREE.LineSegments(geometry, new THREE.LineBasicMaterial({ vertexColors: true, transparent: true, opacity: 0.42 }));
    this.scene.add(this.edgeObject);
  }

  pick(event) {
    if (!this.points || !state.metadata) return;
    const rect = this.renderer.domElement.getBoundingClientRect();
    const pointer = new THREE.Vector2((event.clientX - rect.left) / rect.width * 2 - 1, -(event.clientY - rect.top) / rect.height * 2 + 1);
    const raycaster = new THREE.Raycaster();
    raycaster.params.Points.threshold = 0.09;
    raycaster.setFromCamera(pointer, this.camera);
    const hit = raycaster.intersectObject(this.points, false)[0];
    if (!hit || hit.index === undefined) return;
    const contextIndex = this.pointContextIndices[hit.index];
    selectNeuron(contextIndex);
  }

  resize() {
    const width = Math.max(1, this.container.clientWidth);
    const height = Math.max(1, this.container.clientHeight);
    this.camera.aspect = width / height;
    this.camera.updateProjectionMatrix();
    this.renderer.setSize(width, height, false);
  }

  animate() {
    this.controls.update();
    this.renderer.render(this.scene, this.camera);
    requestAnimationFrame(this.animate);
  }
}

let worldView;
let anatomyView;
let fpvView;
const RAY_NAMES = ["front", "front-left", "front-right", "left", "right", "up", "down", "back"];

function populateSensorRows() {
  const body = $("sensor-rows");
  if (!body) return;
  body.innerHTML = RAY_NAMES.map((name, index) => `<tr><th>${name}</th><td id="sensor-dist-${index}">—</td><td id="sensor-loom-${index}">—</td></tr>`).join("");
}

function updateInteractiveAvailability() {
  const frameAvailable = state.currentFrame?.protocolVersion >= 2 && state.currentFrame.interactiveEnabled;
  const available = frameAvailable || (state.mode === "live" && state.interactiveAvailable);
  const protocol = $("obstacle-protocol");
  if (protocol) protocol.textContent = available
    ? bi("CEC2 obstacle + ray telemetry", "CEC2障害物・rayテレメトリ")
    : bi("CEC1: obstacle/rays unavailable", "CEC1: 障害物・ray情報なし");
  const toggle = $("obstacle-edit-toggle");
  if (toggle && state.mode === "live") toggle.disabled = !available;
  const rayToggle = $("ray-toggle");
  if (rayToggle) rayToggle.disabled = state.mode !== "live" || !available;
  if (!available && toggle) {
    toggle.checked = false;
    worldView?.setEditMode(false, Number($("obstacle-height")?.value || 1.2));
  }
}

function updateSensorReadout(frame) {
  const hasRays = frame?.protocolVersion >= 2 && frame.rayDistances && frame.rayDistances.length >= 8;
  const loomingOffset = 8;
  for (let index = 0; index < 8; index += 1) {
    const distance = hasRays ? Number(frame.rayDistances[index]) : NaN;
    const looming = frame?.sensors?.length > loomingOffset + index ? Number(frame.sensors[loomingOffset + index]) : NaN;
    $(`sensor-dist-${index}`)?.replaceChildren(document.createTextNode(Number.isFinite(distance) ? `${fmt(distance, 2)} m` : "—"));
    $(`sensor-loom-${index}`)?.replaceChildren(document.createTextNode(Number.isFinite(looming) ? fmt(looming, 3) : "—"));
  }
  state.interactiveEnabled = Boolean(hasRays && frame.interactiveEnabled);
  updateInteractiveAvailability();
  const interactiveInfo = frame?.protocolVersion >= 2 || (state.mode === "live" && state.interactiveAvailable);
  const actual = interactiveInfo && frame?.obstaclePosition?.length >= 3 ? `${fmt(frame.obstaclePosition[0], 2)}, ${fmt(frame.obstaclePosition[1], 2)}, ${fmt(frame.obstaclePosition[2], 2)} m` : "—";
  const desired = interactiveInfo && state.desiredObstacleTarget ? `${state.desiredObstacleTarget.map((value) => fmt(value, 2)).join(", ")} m` : "—";
  const suffix = state.obstacleEditPending ? bi(" · Pending / 送信待ち", " · Pending / 送信待ち") : "";
  $("obstacle-target-label").textContent = `${bi("Actual", "実位置")}: ${actual} · ${bi("Desired", "目標")}: ${desired}${suffix}`;
}

function buildContextMaps(metadata) {
  state.contextToActive = new Map();
  for (let active = 0; active < (metadata.active_indices || []).length; active += 1) {
    const context = Number(metadata.active_indices[active]);
    if (context >= 0) state.contextToActive.set(context, active);
  }
  state.runningMean = new Float32Array(activeMetadata("ids").length || state.n || 0);
}

async function loadMetadata() {
  const metadataResponse = await fetch("/brain/metadata.json");
  if (!metadataResponse.ok) throw new Error(`metadata HTTP ${metadataResponse.status}`);
  const metadata = await metadataResponse.json();
  state.metadata = metadata;
  buildContextMaps(metadata);
  validateActiveMapping(state.mode === "replay" ? state.replay?.hello : state.liveHello);
  $("dataset-label").textContent = `${metadata.dataset || "MaleCNS"} · ${activeMetadata("ids").length || 0} simulated / シミュレーション`;
  const positionResponse = await fetch("/brain/positions.f32");
  if (!positionResponse.ok) throw new Error(`positions HTTP ${positionResponse.status}`);
  const bytes = await positionResponse.arrayBuffer();
  if (bytes.byteLength % 4 !== 0) throw new Error("positions.f32 is not float32 aligned");
  state.positions = new Float32Array(bytes);
  anatomyView.setMetadata(metadata, state.positions);
  populateRasterOptions();
}

function updateInspector() {
  const panel = $("inspector");
  const selected = state.selected;
  if (!selected || !state.metadata) {
    panel.innerHTML = `<div><dt>${bi("selection", "選択")}</dt><dd>${bi("Click an anatomical neuron", "解剖ニューロンをクリック")}</dd></div>`;
    return;
  }
  const context = selected.contextIndex;
  const active = selected.activeIndex;
  const current = state.currentFrame && active >= 0 && active < state.currentFrame.rates.length ? state.currentFrame.rates[active] / 255 : NaN;
  const mean = state.runningMean && active >= 0 ? state.runningMean[active] : NaN;
  const readMetadata = (name) => context >= 0 ? metadataValue(name, context, activeMetadata(name)[active] ?? "—") : (activeMetadata(name)[active] ?? "—");
  const pairs = [
    [bi("index", "インデックス"), context >= 0 ? context : bi("unmapped", "未対応")], ["ID", readMetadata("ids")], [bi("type", "タイプ"), readMetadata("types")],
    [bi("region", "領域"), readMetadata("regions")], [bi("side", "側"), readMetadata("sides")],
    [bi("group", "集団"), readMetadata("groups")], [bi("active index", "activeインデックス"), active >= 0 ? active : bi("unavailable", "利用不可")],
    [bi("rate", "レート"), fmtPercent(current)], [bi("running mean", "移動平均"), fmtPercent(mean)],
  ];
  if (state.graphStats && state.graphStats.activeIndex === active) {
    pairs.push([bi("incoming shown", "入力表示数"), state.graphStats.incoming], [bi("outgoing shown", "出力表示数"), state.graphStats.outgoing]);
  }
  panel.innerHTML = pairs.map(([key, value]) => `<div><dt>${key}</dt><dd>${String(value)}</dd></div>`).join("");
}

function updateAction(frame) {
  const names = [bi("forward", "前進"), bi("lateral", "左右"), bi("vertical", "上下"), bi("yaw", "旋回"), bi("urgency", "緊急度")];
  $("action-values").innerHTML = `<span>${bi("ActionIntent", "行動意図")}</span>${names.map((name, i) => `<span class="action-value">${name} ${fmt(frame.action[i], 3)}</span>`).join("")}`;
}

function navigationDriverLabel(driver) {
  if (driver === 1) return bi("waypoint baseline", "地点巡回baseline");
  if (driver === 2) return bi("avoid-and-hold baseline", "回避待機baseline");
  if (driver === 3) return bi("neural goal", "神経目標");
  return bi("MaleCNS", "MaleCNS");
}

function updateNavigation(frame) {
  const isNavigationFrame = frame?.protocolVersion >= 3;
  const driver = isNavigationFrame ? Number(frame.driver) : 0;
  state.navigationDriver = driver;
  const requestedBaseline = state.navigationRequestedMode === "waypoint" || state.navigationRequestedMode === "hold";
  const baseline = driver === 1 || driver === 2 || (requestedBaseline && state.mode === "live" && !isNavigationFrame);
  const status = $("controller-status");
  const navigates = driver === 1 || driver === 2 || driver === 3;
  const targetText = isNavigationFrame && navigates ? (frame.targetId > 0 ? `target #${frame.targetId}` : bi("target none", "targetなし")) : "";
  const progressFlag = isNavigationFrame && navigates ? ` · ${frame.navFlags & 1 ? bi("complete", "完了") : bi("in progress", "進行中")}` : "";
  const avoidanceFlag = driver === 3 ? ` · ${bi("no engineered avoidance override", "工学回避補助なし")}` : (driver === 1 || driver === 2) ? ` · ${frame.navFlags & 2 ? bi("avoidance active", "回避 active") : bi("avoidance idle", "回避 idle")}` : "";
  const navFlags = `${progressFlag}${avoidanceFlag}`;
  const targetPosition = isNavigationFrame && navigates && frame.targetPosition ? ` · pos ${Array.from(frame.targetPosition).map((value) => fmt(value, 2)).join(",")} m` : "";
  if (driver === 1 || driver === 2) {
    const progress = frame.routeLength ? ` · reached ${Math.min(frame.routeIndex, frame.routeLength)}/${frame.routeLength}` : "";
    status.textContent = `${bi("Controller", "制御器")}: ${navigationDriverLabel(driver)}${progress} · ${targetText}${navFlags}${targetPosition} · ${bi("MaleCNS inactive; rate 0 is not silence", "MaleCNS非実行・rate 0は抑制ではありません")}`;
  } else if (driver === 3) {
    const progress = frame.routeLength ? ` · reached ${Math.min(frame.routeIndex, frame.routeLength)}/${frame.routeLength}` : "";
    status.textContent = `${bi("Controller", "制御器")}: ${navigationDriverLabel(3)}${progress} · ${targetText}${navFlags}${targetPosition} · ${bi("actual goal-conditioned MaleCNS activity", "実Goal-conditioned MaleCNS活動")}`;
  } else if (isNavigationFrame || state.navigationRequestedMode === "malecns") {
    status.textContent = `${bi("Controller", "制御器")}: ${navigationDriverLabel(0)} · ${bi("neural control active", "神経制御中")}`;
  } else {
    status.textContent = `${bi("Controller", "制御器")}: ${bi("waiting for navigation telemetry", "ナビテレメトリ待機中")}`;
  }
  const silenceButtons = [$("silence-on"), $("silence-off")];
  for (const button of silenceButtons) if (button) button.disabled = state.mode !== "live" || baseline;
  const navStatus = $("navigation-status");
  if (navStatus && isNavigationFrame && navigates) navStatus.textContent = `${bi("Recorded frame", "記録フレーム")} · ${navigationDriverLabel(driver)} · ${targetText}${navFlags}${targetPosition}`;
  else if (navStatus && state.mode === "live" && state.navigationRequestedMode !== "malecns") navStatus.textContent = bi(`Requested ${state.navigationRequestedMode}; awaiting navigation telemetry`, `${state.navigationRequestedMode}を要求・ナビテレメトリ待機中`);
  else if (navStatus) navStatus.textContent = bi("No goal navigation active", "目標ナビ非実行");
}

function updateGoalFeatures(frame) {
  const panel = $("goal-features");
  if (!panel) return;
  const names = [bi("forward", "前"), bi("backward", "後"), bi("left", "左"), bi("right", "右"), bi("up", "上"), bi("down", "下")];
  if (frame?.protocolVersion >= 4 && frame.goalFeatures) {
    panel.innerHTML = `<span>${bi("Goal features", "目標入力")}</span>${names.map((name, index) => `<span class="action-value">${name} ${fmt(frame.goalFeatures[index], 3)}</span>`).join("")}`;
  } else {
    panel.innerHTML = `<span>${bi("Goal features", "目標入力")}</span><em>${bi("unavailable before CEC4", "CEC4以前は未収録")}</em>`;
  }
}

function parseNavigationRoute() {
  const raw = $("navigation-custom").value.trim() || $("navigation-preset").value;
  const route = raw.split(",").map((value) => Number(value.trim()));
  if (!route.length || route.length > 20 || route.some((id) => !Number.isInteger(id) || id < 1 || id > 5)) {
    notify(bi("Route must contain waypoint IDs 1–5, max 20", "routeはwaypoint ID 1〜5、最大20件です")); return null;
  }
  return route;
}

function sendNavigation(mode, route = []) {
  if (state.mode !== "live") { sendCommand(buildNavigationCommand(mode)); return; }
  if (mode === "waypoint" || mode === "neural_goal") route = parseNavigationRoute();
  if (!route && (mode === "waypoint" || mode === "neural_goal")) return;
  const command = buildNavigationCommand(mode, route);
  const sent = sendCommand(command);
  if (sent === false) return;
  state.navigationRequestedMode = ["waypoint", "neural_goal", "hold"].includes(mode) ? mode : "malecns";
  state.navigationRoute = mode === "waypoint" || mode === "neural_goal" ? route.slice() : [];
  worldView.setWaypointRoute(state.navigationRoute);
  updateNavigation(state.currentFrame);
}

function updatePopulation(frame) {
  const groups = activeMetadata("groups");
  const sides = activeMetadata("sides");
  const buckets = new Map();
  for (let index = 0; index < Math.min(groups.length, frame.rates.length); index += 1) {
    const key = groups[index] || "unknown";
    if (!buckets.has(key)) buckets.set(key, { total: 0, count: 0 });
    const bucket = buckets.get(key);
    bucket.total += frame.rates[index] / 255;
    bucket.count += 1;
  }
  const items = [];
  for (const [name, bucket] of buckets) items.push([name, bucket.total / Math.max(1, bucket.count), bucket.count]);
  for (const side of ["L", "R"]) {
    let total = 0; let count = 0;
    for (let index = 0; index < groups.length && index < frame.rates.length; index += 1) {
      if (groups[index] === "descending" && sides[index] === side) { total += frame.rates[index] / 255; count += 1; }
    }
    if (count) items.unshift([`DN ${side}`, total / count, count]);
  }
  $("population-panel").innerHTML = items.slice(0, 9).map(([name, value, count]) => `<div class="population-item"><small>${name} · ${count}</small><strong>${fmtPercent(value)}</strong></div>`).join("") || `<span class="muted">${bi("No population metadata", "集団メタデータなし")}</span>`;
}

function populateRasterOptions() {
  const select = $("raster-target");
  if (!select || !state.metadata) return;
  const current = select.value;
  const groups = [...new Set(activeMetadata("groups"))].filter(Boolean).sort();
  const types = [...new Set(activeMetadata("types"))].filter(Boolean).sort();
  select.innerHTML = "";
  for (const [value, label] of [["group:descending", bi("population · descending", "集団・下降")], ["selected", bi("selected neuron + population", "選択＋集団")], ["all", bi("all active (first 80)", "全active（先頭80）")]]) {
    const option = document.createElement("option"); option.value = value; option.textContent = label; select.appendChild(option);
  }
  if (groups.length) {
    const groupLabel = document.createElement("optgroup"); groupLabel.label = bi("population", "集団");
    for (const group of groups) { const option = document.createElement("option"); option.value = `group:${group}`; option.textContent = group; groupLabel.appendChild(option); }
    select.appendChild(groupLabel);
  }
  if (types.length) {
    const typeLabel = document.createElement("optgroup"); typeLabel.label = bi("cell type", "細胞タイプ");
    for (const type of types) { const option = document.createElement("option"); option.value = `type:${type}`; option.textContent = type; typeLabel.appendChild(option); }
    select.appendChild(typeLabel);
  }
  if ([...select.options].some((option) => option.value === current)) select.value = current;
}

function drawRaster() {
  const canvas = $("raster");
  const context = canvas.getContext("2d");
  const width = canvas.width; const height = canvas.height;
  context.fillStyle = "#080d16"; context.fillRect(0, 0, width, height);
  if (!state.history.length) {
    context.fillStyle = "#8e9bb1"; context.font = "12px ui-monospace"; context.fillText("Waiting for actual rate frames / 実レート待機中", 15, 28); return;
  }
  let rows = [];
  if (state.selected?.activeIndex >= 0) rows.push(state.selected.activeIndex);
  const groups = activeMetadata("groups");
  const types = activeMetadata("types");
  const target = $("raster-target")?.value || "group:descending";
  const targetName = target.slice(target.indexOf(":") + 1);
  for (let index = 0; index < groups.length && rows.length < 80; index += 1) {
    const selectedGroup = state.selected ? metadataValue("groups", state.selected.contextIndex, "") : "descending";
    const matches = target === "all" || (target === "selected" && groups[index] === selectedGroup) || (target.startsWith("group:") && groups[index] === targetName) || (target.startsWith("type:") && types[index] === targetName);
    if (matches && !rows.includes(index)) rows.push(index);
  }
  for (let index = 0; index < state.n && rows.length < 80; index += 1) if (!rows.includes(index)) rows.push(index);
  const columns = state.history.length;
  const cellWidth = width / columns; const cellHeight = height / Math.max(1, rows.length);
  for (let column = 0; column < columns; column += 1) {
    const rates = state.history[column].rates;
    for (let row = 0; row < rows.length; row += 1) {
      const value = rates[rows[row]] / 255;
      context.fillStyle = `rgb(${Math.round(25 + value * 220)}, ${Math.round(45 + value * 95)}, ${Math.round(82 - value * 45)})`;
      context.fillRect(column * cellWidth, row * cellHeight, Math.ceil(cellWidth), Math.ceil(cellHeight));
    }
  }
}

function applyFrame(frame, source = "live") {
  if (source === "live") state.lastLiveFrame = frame;
  state.currentFrame = frame;
  state.history.push(frame);
  if (state.history.length > 360) state.history.shift();
  if (!state.runningMean || state.runningMean.length !== frame.rates.length) state.runningMean = new Float32Array(frame.rates.length);
  for (let index = 0; index < frame.rates.length; index += 1) state.runningMean[index] += 0.08 * (frame.rates[index] / 255 - state.runningMean[index]);
  worldView.setFrame(frame);
  fpvView?.setFrame(frame);
  updateSensorReadout(frame);
  anatomyView.updateActivity(frame);
  $("world-state").textContent = bi(`t ${fmt(frame.timestamp, 2)} s · seq ${frame.sequence}`, `時刻 ${fmt(frame.timestamp, 2)}秒・seq ${frame.sequence}`);
  $("telemetry-sequence").textContent = `#${frame.sequence}`;
  $("metric-time").textContent = `${fmt(frame.timestamp, 3)} s`;
  $("metric-speed").textContent = `${fmt(frame.speedMultiplier, 2)}×`;
  $("metric-battery").textContent = fmtPercent(frame.battery);
  $("metric-reward").textContent = fmt(frame.reward, 4);
  $("metric-collisions").textContent = String(frame.collisions);
  $("metric-neural").textContent = fmtPercent(frame.neuralMean);
  $("world-altitude").textContent = `${fmt(frame.position[2], 2)} m`;
  $("world-vertical-speed").textContent = `${fmt(frame.velocity[2], 2)} m/s`;
  updateAction(frame); updateGoalFeatures(frame); updateNavigation(frame); updatePopulation(frame); updateInspector(); drawRaster();
}

function selectNeuron(contextIndex) {
  const activeIndex = state.contextToActive.has(contextIndex) ? state.contextToActive.get(contextIndex) : -1;
  state.selected = { contextIndex, activeIndex };
  state.graphStats = null;
  anatomyView.setSelection(contextIndex);
  updateInspector(); drawRaster();
  $("graph-status").textContent = activeIndex >= 0 ? `${bi(`Active index ${activeIndex}; graph not loaded`, `active ${activeIndex}・グラフ未読込`)}` : bi("This context neuron has no simulated activity", "このcontextニューロンにシミュレーション活動なし");
}

function selectActiveNeuron(activeIndex) {
  const contextIndex = Number(state.metadata?.active_indices?.[activeIndex] ?? -1);
  state.selected = { contextIndex, activeIndex };
  state.graphStats = null;
  anatomyView.setSelection(contextIndex);
  updateInspector(); drawRaster();
  $("graph-status").textContent = contextIndex >= 0 ? bi(`Active index ${activeIndex}; graph not loaded`, `active ${activeIndex}・グラフ未読込`) : bi("This active neuron has no anatomical coordinates", "このactiveニューロンに解剖座標なし");
}

function inspectNeuronById() {
  const query = $("neuron-search").value.trim();
  if (!query || !state.metadata) return;
  const fullIds = state.metadata.ids || [];
  const contextIndex = fullIds.findIndex((id) => String(id) === query);
  if (contextIndex >= 0) { selectNeuron(contextIndex); return; }
  const activeIndex = activeMetadata("ids").findIndex((id) => String(id) === query);
  if (activeIndex >= 0) { selectActiveNeuron(activeIndex); return; }
  $("graph-status").textContent = bi(`Neuron ID ${query} not found`, `ニューロンID ${query} が見つかりません`);
}

async function loadGraph() {
  if (!state.selected || state.selected.activeIndex < 0) { $("graph-status").textContent = bi("Select a simulated neuron with anatomical coordinates", "解剖座標のあるシミュレーションニューロンを選択"); return; }
  const hops = $("graph-hops").value; const threshold = Number($("graph-threshold").value || 0);
  $("graph-status").textContent = bi("Loading bounded graph…", "上限付きグラフを読込中…");
  try {
    const response = await fetch(`/connections?index=${state.selected.activeIndex}&hops=${hops}&threshold=${encodeURIComponent(threshold)}`);
    if (!response.ok) throw new Error(`HTTP ${response.status}`);
    const graph = await response.json();
    anatomyView.setEdges(graph);
    const selectedActive = state.selected.activeIndex;
    state.graphStats = {
      activeIndex: selectedActive,
      incoming: (graph.edges || []).filter((edge) => Number(edge.post) === selectedActive).length,
      outgoing: (graph.edges || []).filter((edge) => Number(edge.pre) === selectedActive).length,
    };
    updateInspector();
    $("graph-status").textContent = bi(`${graph.edges?.length || 0} edges · ${graph.nodes?.length || 0} nodes${graph.truncated ? " · truncated at 2000" : ""}`, `${graph.edges?.length || 0}エッジ・${graph.nodes?.length || 0}ノード${graph.truncated ? "・2000件で切詰め" : ""}`);
  } catch (error) { $("graph-status").textContent = bi(`Graph unavailable: ${error.message}`, `グラフ利用不可: ${error.message}`); }
}

function setConnection(online, label = online ? "Live" : "Disconnected") {
  $("connection-dot").className = `dot ${online ? "online" : "offline"}`;
  const labels = { Live: bi("Live", "ライブ"), Connecting: bi("Connecting", "接続中"), Disconnected: bi("Disconnected", "未接続"), Reconnecting: bi("Reconnecting", "再接続中"), "Connection error": bi("Connection error", "接続エラー"), Finished: bi("Finished", "終了"), Resetting: bi("Resetting", "リセット中"), Replay: bi("Replay", "リプレイ") };
  $("connection-label").textContent = labels[label] || label;
}

function handleBackendStatus(message) {
  if (state.mode !== "live") return;
  const backendState = String(message.state || "").toLowerCase();
  if (message.error || backendState === "error") {
    setConnection(false, "Connection error");
    setLiveControls(false, bi("ERROR", "エラー"));
    $("command-status").textContent = bi(`Backend error: ${message.error || "unknown error"}`, `バックエンドエラー: ${message.error || "不明なエラー"}`);
  } else if (message.alive === false || backendState === "finished" || backendState === "stopped") {
    setConnection(false, "Finished");
    setLiveControls(false, bi("FINISHED", "終了"));
    $("command-status").textContent = bi("Simulation finished; waiting for a new run", "シミュレーション終了・新しい実行を待機中");
  } else if (backendState === "resetting") {
    setConnection(false, "Resetting");
    setLiveControls(false, bi("RESETTING", "リセット中"));
    $("command-status").textContent = bi("Simulation resetting", "シミュレーションをリセット中");
  } else if (message.alive === true && state.socket?.readyState === WebSocket.OPEN) {
    setConnection(true, "Live");
    setLiveControls(true);
  }
}

async function pollBackendStatus() {
  const serial = ++state.statusSerial;
  try {
    const response = await fetch("/status", { cache: "no-store" });
    if (response.ok && serial === state.statusSerial) handleBackendStatus(await response.json());
  } catch { /* WS connection status remains authoritative while the server is unreachable. */ }
}

function sendCommand(command) {
  if (state.mode !== "live") { $("command-status").textContent = bi("Replay mode disables live controls", "リプレイ中はライブ操作を無効化"); return false; }
  if (!state.socket || state.socket.readyState !== WebSocket.OPEN) { $("command-status").textContent = bi("Command unavailable while disconnected", "未接続のため操作不可"); return false; }
  const generatedId = globalThis.crypto?.randomUUID ? globalThis.crypto.randomUUID() : `ui-${Date.now()}-${Math.random().toString(16).slice(2)}`;
  state.socket.send(JSON.stringify({ ...command, id: command.id || generatedId }));
  $("command-status").textContent = bi(`Sent ${command.type}; waiting for ACK…`, `${command.type}送信・ACK待機中…`);
  return true;
}

function queueObstacleTarget(target) {
  const available = state.interactiveAvailable || (state.currentFrame?.protocolVersion >= 2 && state.currentFrame.interactiveEnabled);
  if (state.mode !== "live" || !available) return;
  state.desiredObstacleTarget = target.slice(0, 3);
  state.obstacleEditPending = true;
  worldView.setDesiredTarget(state.desiredObstacleTarget, "pending");
  updateSensorReadout(state.currentFrame);
  if (state.obstacleCommandTimer !== null) return;
  if (state.mode !== "live" || !state.desiredObstacleTarget) return;
  const targetCopy = state.desiredObstacleTarget.slice(0, 3);
  state.obstacleLastSent = targetCopy;
  sendCommand({ type: "obstacle_target", position: targetCopy });
  state.obstacleCommandTimer = window.setTimeout(() => {
    state.obstacleCommandTimer = null;
    if (state.mode === "live" && state.desiredObstacleTarget && JSON.stringify(state.desiredObstacleTarget) !== JSON.stringify(state.obstacleLastSent)) queueObstacleTarget(state.desiredObstacleTarget);
  }, 100);
}

function selectedSilence(disabled) {
  const requestedBaseline = state.navigationRequestedMode === "waypoint" || state.navigationRequestedMode === "hold";
  if (state.navigationDriver === 1 || state.navigationDriver === 2 || (requestedBaseline && state.mode === "live")) {
    $("command-status").textContent = bi("Silence disabled: MaleCNS is inactive under baseline control", "抑制不可：baseline制御中はMaleCNS非実行"); return;
  }
  if (!state.mappingValid) { $("command-status").textContent = state.mappingError; return; }
  const target = $("silence-target").value;
  if (target === "selected") {
    if (!state.selected || state.selected.activeIndex < 0) { $("command-status").textContent = bi("Select a simulated neuron first", "先にシミュレーションニューロンを選択"); return; }
    sendCommand({ type: "silence", indices: [state.selected.activeIndex], disabled });
  } else {
    sendCommand({ type: "silence", population: target.split(":")[1], disabled });
  }
}

function handleHello(message) {
  const nextN = Number(message.n) || state.liveN || state.n;
  const nextKey = episodeKey(message);
  const episodeChanged = state.liveEpisodeKey !== null && nextKey !== state.liveEpisodeKey;
  state.liveN = nextN;
  state.liveHello = message;
  state.liveEpisodeKey = nextKey;
  if (episodeChanged) { state.lastLiveFrame = null; state.navigationRoute = []; state.navigationRequestedMode = "malecns"; }
  if (state.mode === "live" && ["waypoint", "neural_goal", "hold", "malecns"].includes(message.config?.driver)) {
    state.navigationRequestedMode = message.config.driver;
    if (["waypoint", "neural_goal"].includes(message.config.driver) && Array.isArray(message.config.route)) state.navigationRoute = message.config.route.slice(0, 20).map(Number);
    if (!["waypoint", "neural_goal"].includes(message.config.driver)) state.navigationRoute = [];
  }
  if (state.mode === "live") validateActiveMapping(message);
  if (state.metadata && metadataActiveIds().length !== state.liveN) notify(bi(`Telemetry N=${state.liveN}; metadata active count=${metadataActiveIds().length}`, `テレメトリN=${state.liveN}・メタデータactive数=${metadataActiveIds().length}`));
  state.liveScene = JSON.parse(JSON.stringify(message.scene || {}));
  if (state.mode === "live") {
    state.n = state.liveN;
    if (episodeChanged) {
      state.history = [];
      state.runningMean = new Float32Array(state.liveN);
      state.currentFrame = null;
      state.lastLiveFrame = null;
      drawRaster();
    }
    worldView.setScene(message.scene || {});
    setConnection(true, "Live");
    setLiveControls(true);
    $("command-status").textContent = state.mappingValid
      ? bi(`Connected · ${message.telemetry_hz || "?"} Hz telemetry`, `接続済み・${message.telemetry_hz || "?"} Hzテレメトリ`)
      : state.mappingError;
  }
}

function connectLive() {
  if (state.mode !== "live") return;
  if (state.socket && state.socket.readyState <= WebSocket.OPEN) return;
  const protocol = location.protocol === "https:" ? "wss" : "ws";
  const socket = new WebSocket(`${protocol}://${location.host}/ws`);
  state.socket = socket; socket.binaryType = "arraybuffer";
  setConnection(false, "Connecting");
  socket.onopen = () => setConnection(true, "Live");
  socket.onmessage = (event) => {
    if (typeof event.data === "string") {
      try {
        const message = JSON.parse(event.data);
        if (message.type === "hello") handleHello(message);
        else if (message.type === "ack" && state.mode === "live") {
          const commandType = message.command?.type || message.command || "command";
          if (commandType === "obstacle_target") state.obstacleEditPending = false;
          if (commandType === "navigation") $("navigation-status").textContent = bi("Navigation command acknowledged", "ナビコマンドACK済み");
          $("command-status").textContent = bi(`ACK ${commandType}`, `ACK ${commandType}`);
          updateSensorReadout(state.currentFrame);
        }
        else if (message.type === "error" && message.id && state.mode === "live") {
          const actualMode = state.navigationDriver === 3 ? "neural_goal" : state.navigationDriver === 2 ? "hold" : state.navigationDriver === 1 ? "waypoint" : "malecns";
          state.navigationRequestedMode = actualMode;
          if (!["waypoint", "neural_goal"].includes(actualMode)) state.navigationRoute = [];
          worldView.setWaypointRoute(state.navigationRoute);
          setLiveControls(true);
          updateNavigation(state.currentFrame);
          $("command-status").textContent = bi(`Command rejected: ${message.error}`, `コマンド拒否: ${message.error}`);
          $("navigation-status").textContent = bi(`Control unchanged (${actualMode})`, `制御は変更なし (${actualMode})`);
        }
        else if (message.type === "status" || message.type === "error") handleBackendStatus(message);
      } catch (error) { $("command-status").textContent = bi(`Protocol message error: ${error.message}`, `プロトコルメッセージエラー: ${error.message}`); }
      return;
    }
    if (!state.liveN && !state.n) return;
    try {
      const frame = decodeTelemetryFrame(event.data, state.liveN || state.n);
      state.lastLiveFrame = frame;
      if (state.mode === "live") {
        if (!state.mappingValid) { $("command-status").textContent = state.mappingError; return; }
        state.n = state.liveN || state.n;
        applyFrame(frame, "live");
      }
    }
    catch (error) { $("command-status").textContent = bi(`Telemetry error: ${error.message}`, `テレメトリエラー: ${error.message}`); }
  };
  socket.onclose = () => {
    if (state.socket === socket) state.socket = null;
    setConnection(false, state.mode === "replay" ? "Replay" : "Reconnecting");
    if (state.mode === "live" && !state.reconnectTimer) state.reconnectTimer = window.setTimeout(() => { state.reconnectTimer = null; connectLive(); }, 1600);
  };
  socket.onerror = () => setConnection(false, "Connection error");
}

function setLiveControls(enabled, modeLabel = enabled ? bi("LIVE", "ライブ") : bi("REPLAY", "リプレイ")) {
  document.querySelectorAll(".live-only").forEach((row) => row.querySelectorAll("button, input, select").forEach((element) => { element.disabled = !enabled; }));
  const requestedBaseline = state.navigationRequestedMode === "waypoint" || state.navigationRequestedMode === "hold";
  const baselineNavigation = state.navigationDriver === 1 || state.navigationDriver === 2 || (requestedBaseline && state.mode === "live");
  for (const button of [$("silence-on"), $("silence-off")]) if (button) button.disabled = !enabled || baselineNavigation;
  $("mode-label").textContent = modeLabel;
  $("mode-label").className = enabled ? "mode-live" : "badge";
  $("exit-replay").disabled = enabled || !state.replay;
  $("replay-play").disabled = enabled || !state.replay;
  $("replay-step").disabled = enabled || !state.replay;
  $("replay-slider").disabled = enabled || !state.replay;
  if (!enabled && worldView?.editing) {
    $("obstacle-edit-toggle").checked = false;
    worldView.setEditMode(false, Number($("obstacle-height")?.value || 1.2));
  }
  updateInteractiveAvailability();
}

async function refreshRecordings() {
  try {
    const response = await fetch("/recordings");
    if (!response.ok) return;
    const recordings = await response.json();
    const select = $("recording-select"); select.innerHTML = "";
    for (const recording of recordings || []) {
      const option = document.createElement("option"); option.value = recording.id;
      option.textContent = `${recording.id} · ${recording.frames || "?"} frames / フレーム · ${fmt(recording.duration, 1)}s`;
      select.appendChild(option);
    }
    if (!recordings?.length) { const option = document.createElement("option"); option.textContent = bi("No recordings", "記録なし"); option.value = ""; select.appendChild(option); }
  } catch { /* server may start before its recording index exists */ }
}

async function showReplayFrame(index) {
  if (!state.replay) return;
  const replay = state.replay;
  const bounded = clamp(index, 0, replay.frames - 1);
  const requestId = ++replay.requestId;
  let frame;
  if (replay.cache.has(bounded)) frame = replay.cache.get(bounded);
  else {
    const response = await fetch(`/recording/${encodeURIComponent(replay.id)}/frame/${bounded}`);
    if (!response.ok) throw new Error(`frame HTTP ${response.status}`);
    frame = decodeTelemetryFrame(await response.arrayBuffer(), state.n);
    if (state.replay !== replay || replay.requestId !== requestId) return;
    replay.cache.set(bounded, frame);
    while (replay.cache.size > 12) replay.cache.delete(replay.cache.keys().next().value);
  }
  if (state.replay !== replay || replay.requestId !== requestId) return;
  applyFrame(frame, "replay");
  replay.index = bounded;
  $("replay-slider").value = bounded;
  $("replay-position").textContent = `${bounded + 1}/${replay.frames}`;
}

async function replayTick() {
  const replay = state.replay;
  if (!replay?.playing) return;
  if (replay.index >= replay.frames - 1) { replay.playing = false; $("replay-play").textContent = bi("Play", "再生"); return; }
  const timestamps = replay.timestamps || [];
  const delta = timestamps[replay.index + 1] - timestamps[replay.index];
  try { await showReplayFrame(replay.index + 1); }
  catch (error) { replay.playing = false; $("replay-play").textContent = bi("Play", "再生"); notify(bi(`Replay error: ${error.message}`, `リプレイエラー: ${error.message}`)); return; }
  if (state.replay !== replay || !replay.playing) return;
  window.setTimeout(replayTick, clamp((Number.isFinite(delta) ? delta * 1000 : 100), 30, 1000));
}

async function loadReplay() {
  const id = $("recording-select").value;
  if (!id) return;
  try {
    const response = await fetch(`/recording/${encodeURIComponent(id)}/index`);
    if (!response.ok) throw new Error(`index HTTP ${response.status}`);
    const index = await response.json();
    state.statusSerial += 1;
    state.mode = "replay";
    state.navigationRoute = [];
    state.navigationRequestedMode = "malecns";
    state.n = Number(index.hello?.n || state.n);
    state.replay = { id, frames: Number(index.frames), timestamps: index.timestamps || [], index: 0, playing: false, requestId: 0, cache: new Map(), hello: index.hello || null };
    validateActiveMapping(state.replay.hello);
    state.history = [];
    state.runningMean = new Float32Array(state.n);
    $("replay-slider").max = Math.max(0, state.replay.frames - 1);
    setLiveControls(false);
    if (index.hello?.scene) worldView.setScene(index.hello.scene);
    worldView.setWaypointRoute([]);
    await showReplayFrame(0);
    setConnection(false, "Replay");
  } catch (error) { notify(bi(`Replay unavailable: ${error.message}`, `リプレイ利用不可: ${error.message}`)); state.mode = "live"; state.replay = null; state.n = state.liveN || state.n; validateActiveMapping(state.liveHello); setLiveControls(true); }
}

function exitReplay() {
  if (state.replay) { state.replay.playing = false; state.replay.requestId += 1; }
  state.statusSerial += 1;
  state.mode = "live"; state.replay = null; state.history = []; state.currentFrame = null;
  state.navigationRoute = []; state.navigationRequestedMode = "malecns";
  if (["waypoint", "neural_goal"].includes(state.liveHello?.config?.driver) && Array.isArray(state.liveHello.config.route)) {
    state.navigationRequestedMode = state.liveHello.config.driver; state.navigationRoute = state.liveHello.config.route.slice(0, 20).map(Number);
  } else if (state.liveHello?.config?.driver === "hold") state.navigationRequestedMode = "hold";
  validateActiveMapping(state.liveHello);
  state.n = state.liveN || state.n;
  if (state.liveScene) worldView.setScene(state.liveScene);
  worldView.setWaypointRoute(state.navigationRoute);
  $("world-state").textContent = bi("Awaiting live telemetry", "ライブテレメトリ待機中");
  $("telemetry-sequence").textContent = "—";
  for (const id of ["metric-time", "metric-speed", "metric-battery", "metric-reward", "metric-collisions", "metric-neural"]) $(id).textContent = "—";
  $("world-altitude").textContent = "—";
  $("world-vertical-speed").textContent = "—";
  $("action-values").innerHTML = `<span>${bi("ActionIntent", "行動意図")}</span><em>${bi("awaiting live frame", "ライブフレーム待機中")}</em>`;
  $("goal-features").innerHTML = `<span>${bi("Goal features", "目標入力")}</span><em>${bi("awaiting live frame", "ライブフレーム待機中")}</em>`;
  $("population-panel").innerHTML = `<span class="muted">${bi("Population activity awaits telemetry", "集団活動待機中")}</span>`;
  if (state.lastLiveFrame && state.mappingValid && state.lastLiveFrame.rates.length === state.n) applyFrame(state.lastLiveFrame, "live");
  else { state.runningMean = new Float32Array(state.n); state.navigationDriver = 0; drawRaster(); updateInspector(); }
  setLiveControls(true); $("replay-position").textContent = "—"; $("command-status").textContent = bi("Returned to live telemetry", "ライブテレメトリへ復帰");
  connectLive();
}

function wireControls() {
  populateSensorRows();
  $("camera-iso").addEventListener("click", () => worldView.setCameraPreset("iso"));
  $("camera-top").addEventListener("click", () => worldView.setCameraPreset("top"));
  $("camera-side").addEventListener("click", () => worldView.setCameraPreset("side"));
  $("clear-selection").addEventListener("click", () => { state.selected = null; anatomyView.setSelection(-1); updateInspector(); drawRaster(); });
  $("neuron-search-button").addEventListener("click", inspectNeuronById);
  $("neuron-search").addEventListener("keydown", (event) => { if (event.key === "Enter") inspectNeuronById(); });
  $("raster-target").addEventListener("change", drawRaster);
  $("load-graph").addEventListener("click", loadGraph);
  $("speed-slider").addEventListener("input", (event) => { $("speed-value").textContent = `${Number(event.target.value).toFixed(2)}×`; });
  $("speed-slider").addEventListener("change", (event) => sendCommand({ type: "speed", value: Number(event.target.value) }));
  $("silence-on").addEventListener("click", () => selectedSilence(true));
  $("silence-off").addEventListener("click", () => selectedSilence(false));
  $("navigation-start").addEventListener("click", () => sendNavigation("waypoint"));
  $("navigation-neural-goal").addEventListener("click", () => sendNavigation("neural_goal"));
  $("navigation-hold").addEventListener("click", () => sendNavigation("hold"));
  $("navigation-malecns").addEventListener("click", () => sendNavigation("malecns"));
  $("load-replay").addEventListener("click", loadReplay);
  $("exit-replay").addEventListener("click", exitReplay);
  $("replay-step").addEventListener("click", () => showReplayFrame((state.replay?.index || 0) + 1));
  $("replay-play").addEventListener("click", () => { if (!state.replay) return; state.replay.playing = !state.replay.playing; $("replay-play").textContent = state.replay.playing ? bi("Pause", "一時停止") : bi("Play", "再生"); if (state.replay.playing) replayTick(); });
  $("replay-slider").addEventListener("input", (event) => showReplayFrame(Number(event.target.value)));
  $("ray-toggle").addEventListener("change", (event) => worldView.setRaysVisible(event.target.checked));
  $("obstacle-height").addEventListener("input", (event) => {
    const height = clamp(Number(event.target.value), 0.5, 4.5);
    $("obstacle-height-value").textContent = `${height.toFixed(1)} m`;
    worldView.setEditHeight(height);
    if ($("obstacle-edit-toggle").checked) $("obstacle-edit-status").textContent = bi("Drag on XY plane; height follows slider", "XY平面をドラッグ・高さはスライダーに追従");
  });
  $("obstacle-edit-toggle").addEventListener("change", (event) => {
    const available = state.interactiveAvailable || (state.currentFrame?.protocolVersion >= 2 && state.currentFrame.interactiveEnabled);
    const enabled = event.target.checked && state.mode === "live" && available;
    if (!enabled) {
      event.target.checked = false;
      worldView.setEditMode(false, Number($("obstacle-height").value));
      $("obstacle-edit-status").textContent = bi("Edit off; actual obstacle follows telemetry", "編集オフ・実障害物はテレメトリに従います");
      return;
    }
    worldView.setEditMode(true, Number($("obstacle-height").value), (target) => {
      worldView.setDesiredTarget(target, "pending");
      $("obstacle-edit-status").textContent = bi("Target pending; command is throttled to 10 Hz", "目標送信待ち・コマンドは10Hzに制限");
      queueObstacleTarget(target);
    });
    $("obstacle-edit-status").textContent = bi("Drag/click the XY plane; capture is active", "XY平面をドラッグ／クリック・編集受付中");
  });
  $("fpv-fov").addEventListener("input", (event) => {
    const fov = clamp(Number(event.target.value), 60, 120);
    $("fpv-fov-value").textContent = `${fov.toFixed(0)}°`;
    fpvView?.setFov(fov);
  });
}

async function start() {
  worldView = new WorldView($("world-view"));
  fpvView = new FpvView($("fpv-view"), worldView);
  anatomyView = new AnatomyView($("anatomy-view"));
  wireControls(); setLiveControls(true); drawRaster(); updateInteractiveAvailability();
  loadMetadata().catch((error) => { $("anatomy-state").textContent = bi(`Metadata unavailable: ${error.message}`, `メタデータ利用不可: ${error.message}`); notify(error.message, true); });
  refreshRecordings(); connectLive(); pollBackendStatus(); window.setInterval(pollBackendStatus, 3000);
}

start();

export { applyFrame, state };
