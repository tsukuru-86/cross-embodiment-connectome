import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import test from "node:test";
import vm from "node:vm";

const root = path.resolve(import.meta.dirname, "..");
const html = fs.readFileSync(path.join(root, "viewer/foundations.html"), "utf8");
const js = fs.readFileSync(path.join(root, "viewer/foundations.js"), "utf8");
const docs = fs.readFileSync(path.join(root, "docs/malecns_foundations.md"), "utf8");

test("foundations JavaScript parses", () => {
  assert.doesNotThrow(() => new vm.Script(js));
});

test("every internal hash link resolves to a unique id", () => {
  const ids = [...html.matchAll(/\bid="([^"]+)"/g)].map((match) => match[1]);
  assert.equal(new Set(ids).size, ids.length, "duplicate HTML id");
  for (const [, target] of html.matchAll(/href="#([^"]+)"/g)) {
    assert.ok(ids.includes(target), `missing #${target}`);
  }
});

test("page preserves current scientific boundaries and mode split", () => {
  for (const phrase of [
    "connectome ≠ functional physiology",
    "6,033 neurons / 704,549 directed connections",
    "dimensionless",
    "5 × 1,315 = 6,575",
    "5 × 33 = 165",
    "31",
    "目標追従は成立しました",
    "学習済み障害物回避とconnectome固有の優位性は示していません",
    "goal-relative input",
    "actual MaleCNS subset",
  ]) assert.ok(html.includes(phrase), `missing phrase: ${phrase}`);
  assert.match(html, /STDP[\s\S]*実装していません/);
  assert.match(html, /実行時にteacher、planner、反射ruleを呼びません/);
  assert.match(docs, /60 trial評価完了/);
  assert.match(html, /clear · calibrated neural[\s\S]*6 \/ 6[\s\S]*6 \/ 6/);
  assert.match(html, /clear · uncalibrated<\/td><td>0 \/ 6<\/td><td>0 \/ 6/);
  assert.match(html, /clear · goal removed<\/td><td>0 \/ 6<\/td><td>0 \/ 6/);
  assert.match(html, /clear · DN silenced<\/td><td>0 \/ 6<\/td><td>0 \/ 6/);
  assert.match(html, /clear · sensor teacher<\/td><td>6 \/ 6<\/td><td>6 \/ 6<\/td><td>0/);
  assert.match(html, /clutter · calibrated neural[\s\S]*1 \/ 6[\s\S]*0 \/ 6[\s\S]*2\.333/);
  assert.match(html, /clutter · sensor teacher<\/td><td>1 \/ 6<\/td><td>1 \/ 6<\/td><td>1\.833/);
  assert.match(html, /1 calibration seed（1702）/);
  assert.match(html, /fresh evaluation seeds 41 \/ 52 \/ 63 × 2 routes/);
  assert.match(html, /href="\/viewer\/learn\.html#neural-goal"/);
});

test("calibration description matches checked metadata", () => {
  assert.match(html, /500 synthetic sensor states/);
  assert.match(html, /1,500 training rows/);
  assert.match(html, /80 synthetic states/);
  assert.match(html, /recurrent edgeの学習数は0/);
  assert.match(docs, /reward learningも行わない/);
});

test("official and primary citations use direct links", () => {
  for (const url of [
    "https://doi.org/10.1016/j.cell.2026.08.015",
    "https://male-cns.janelia.org/download/",
    "https://neuprint.janelia.org/",
    "https://pmc.ncbi.nlm.nih.gov/articles/PMC1484078/",
    "https://doi.org/10.24406/publica-fhg-291111",
    "https://doi.org/10.1080/00401706.1970.10488634",
    "https://doi.org/10.1523/JNEUROSCI.18-24-10464.1998",
    "https://doi.org/10.1093/cercor/bhl152",
  ]) assert.ok(html.includes(url), `missing citation: ${url}`);
});

test("dictionary is substantial, searchable and expandable", () => {
  const terms = [...html.matchAll(/<details class="term"/g)];
  assert.ok(terms.length >= 20, `only ${terms.length} terms`);
  assert.match(html, /id="term-search"/);
  assert.match(html, /id="expand-all"/);
  assert.match(js, /normalize\("NFKC"\)/);
});

test("navigation links return to both existing learning surfaces", () => {
  assert.match(html, /href="\/viewer\/learn\.html"/);
  assert.match(html, /href="\/"/);
});

test("fly circuit chapter matches measured probe and labels its scope", () => {
  const report = JSON.parse(fs.readFileSync(path.join(root, "experiments/visual-circuit/summary.json"), "utf8"));
  assert.equal(report.trials.length, 24);
  for (const condition of ["lc4", "lplc2", "both"]) {
    const row = report.trials.find((item) => item.condition === condition && item.level === .4);
    for (const value of row.gf_mean_evoked_during_stimulus) {
      assert.ok(html.includes(`+${value.toFixed(6)}`), `missing measured response: ${condition}`);
    }
  }
  assert.match(html, /id="fly-drone"/);
  assert.match(html, /ActionIntentは身体へ送っていません/);
  assert.match(html, /地上ロボットの衝突検出/);
  assert.match(html, /T4\/T5[\s\S]*選択subsetにはありません/);
  assert.match(html, /https:\/\/www.nature.com\/articles\/nature24626/);
});
