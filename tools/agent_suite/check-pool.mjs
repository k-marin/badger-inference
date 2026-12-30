import assert from 'node:assert/strict';
import {runPool} from './pool.mjs';

for (const n of [0, -2, 1.5, NaN, Infinity, '1', null]) {
  let started = false;
  await assert.rejects(runPool([], n), RangeError);
  await assert.rejects(runPool([() => { started = true; }], n), RangeError);
  assert.equal(started, false);
}
assert.deepEqual(await runPool([], 1), []);
assert.deepEqual(await runPool([() => 1, async () => 2], 99), [1, 2]);

const tick = () => new Promise(resolve => setImmediate(resolve));
function queue() {
  const started = [], controls = [];
  const jobs = Object.freeze(Array.from({length: 5}, (_, i) => () => {
    started.push(i);
    return new Promise((resolve, reject) => { controls[i] = {resolve, reject}; });
  }));
  return {jobs, started, controls};
}
const q = queue();
const output = runPool(q.jobs, 2);
await tick();
assert.deepEqual(q.started, [0, 1], 'initial concurrency');
for (const i of [1, 2, 3, 4, 0]) {
  q.controls[i].resolve(i);
  await tick();
  assert.deepEqual(q.started, [0,1,2,3,4].slice(0, i === 0 ? 5 : i + 2), 'slot refill');
}
assert.deepEqual(await output, [0,1,2,3,4]);
const error = new Error('first');
const failed = queue();
let reason;
const result = runPool(failed.jobs, 2).catch(e => { reason = e; });
await tick();
failed.controls[1].reject(error);
await tick();
assert.equal(reason, error, 'prompt failure');
failed.controls[0].reject(new Error('late'));
await result;
await tick();
assert.deepEqual(failed.started, [0,1]);
let extra = false;
await assert.rejects(runPool([() => { throw error; }, () => { extra = true; }], 1), e => e === error);
assert.equal(extra, false);
console.log('POOL_OK');
