import assert from 'node:assert/strict';
import fs from 'node:fs';
import vm from 'node:vm';

const source = fs.readFileSync(new URL('../viewer/learn.js', import.meta.url), 'utf8');
const handlers = {};
const makeItem = text => ({dataset: {}, textContent: text, hidden: false, open: false,
  classList: {contains: name => name === 'glossary-item'}});
const items = [makeItem('ToF 距離 光'), makeItem('IMU 加速度 姿勢')];
const input = {value: '', addEventListener: (name, fn) => { handlers[name] = fn; }};
const status = {textContent: ''};
const location = {hash: ''};
const context = {
  document: {
    querySelector: selector => {
      assert.ok(selector, 'empty selector must never be passed');
      return selector === '#glossary-search' ? input : status;
    },
    querySelectorAll: () => items,
    getElementById: id => id === 'term-tof' ? items[0] : null,
  },
  location,
  window: {addEventListener: (name, fn) => { handlers[name] = fn; }},
};
vm.runInNewContext(source, context);
assert.equal(status.textContent, '2語を表示');
input.value = 'imu'; handlers.input();
assert.equal(items[0].hidden, true);
assert.equal(items[1].hidden, false);
location.hash = '#term-tof'; handlers.hashchange();
assert.equal(input.value, '');
assert.equal(items[0].hidden, false);
assert.equal(items[0].open, true);
location.hash = '#%'; assert.doesNotThrow(handlers.hashchange);
console.log('glossary: empty hash, filtering, deep link and malformed hash passed');
