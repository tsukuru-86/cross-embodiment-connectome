import assert from "node:assert/strict";
import { readFileSync } from "node:fs";

const app = readFileSync(new URL("../app.js", import.meta.url), "utf8");
assert.match(app, /frame\.protocolVersion >= 2 && frame\.interactiveEnabled/);
assert.match(app, /world\.waypointGroup, world\.waypointTarget, world\.waypointRoute/);
assert.match(app, /const baselineNavigation = state\.navigationDriver === 1 \|\| state\.navigationDriver === 2/);
assert.match(app, /button\.disabled = !enabled \|\| baselineNavigation/);
assert.match(app, /reached \$\{Math\.min\(frame\.routeIndex, frame\.routeLength\)\}/);
assert.match(app, /driver === 3\) return bi\("neural goal"/);
assert.match(app, /const navigates = driver === 1 \|\| driver === 2 \|\| driver === 3/);
assert.match(app, /requestedBaseline = state\.navigationRequestedMode === "waypoint" \|\| state\.navigationRequestedMode === "hold"/);
assert.match(app, /updateGoalFeatures\(frame\)/);
assert.match(app, /navigation-neural-goal"\)\.addEventListener\("click", \(\) => sendNavigation\("neural_goal"\)\)/);
assert.match(app, /actual goal-conditioned MaleCNS activity/);
assert.match(app, /no engineered avoidance override/);
assert.match(app, /Command rejected:/);
assert.match(app, /Control unchanged/);
console.log("navigation UI regression checks: ok");
