import assert from "node:assert/strict";
import { readFileSync } from "node:fs";

const app = readFileSync(new URL("../app.js", import.meta.url), "utf8");
assert.match(app, /frame\.protocolVersion >= 2 && frame\.interactiveEnabled/);
assert.match(app, /world\.waypointGroup, world\.waypointTarget, world\.waypointRoute/);
assert.match(app, /const baselineNavigation = state\.navigationDriver === 1 \|\| state\.navigationDriver === 2/);
assert.match(app, /button\.disabled = !enabled \|\| baselineNavigation/);
assert.match(app, /reached \$\{Math\.min\(frame\.routeIndex, frame\.routeLength\)\}/);
assert.match(app, /isNavigationFrame && \(driver === 1 \|\| driver === 2\) \? \(frame\.targetId/);
console.log("navigation UI regression checks: ok");
