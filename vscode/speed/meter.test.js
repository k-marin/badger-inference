'use strict';

const assert = require('node:assert/strict');
const test = require('node:test');
const fs = require('node:fs/promises');
const os = require('node:os');
const path = require('node:path');
const { rate, view, history, readServers } = require('./meter');

const sample = { at: 10, inputs: 22075, tokens: 365, decode: 18.2017, ttft: 39.194, elapsed: 57.4 };
const base = { alias: 'DeepSeek', current: null, recent: [] };

test('measures only the tokens after the first, including buffered tools', () => {
    assert.equal(rate(sample), '20.00 t/s');
    assert.equal(rate({ ...sample, tokens: 496, decode: 21.2121 }), '23.34 t/s');
    assert.equal(rate({ tokens: 1, decode: 0 }), undefined);
    assert.equal(rate({ tokens: 3, decode: 0 }), undefined);
});

test('shows waiting, live, last and interrupted without mixing requests', () => {
    const server = { ...base, recent: [sample] };
    assert.match(view(base).text, /Idle/);
    assert.match(view(server).text, /Last 20.00 t\/s/);
    server.current = { at: 8, inputs: 100, tokens: 0, ttft: null };
    assert.match(view(server, 12.5).text, /Prompt 4s/);
    server.current = { ...sample, at: 200, tokens: 36, decode: 2 };
    assert.match(view(server).text, /17.50 t\/s/);
    assert.match(view(server).tip, /39.19s/);
    assert.deepEqual(history([server]).map(row => row.at), [200, 10]);
    assert.match(view({ ...base, recent: [{...sample, failed: true}] }).text, /Interrupted/);
});

test('ignores incomplete, stale and mismatched process records, preferring live models', async t => {
    const dir = await fs.mkdtemp(path.join(os.tmpdir(), 'badger-meter-'));
    t.after(() => fs.rm(dir, { recursive: true, force: true }));
    const write = (name, data) => fs.writeFile(path.join(dir, name), JSON.stringify(data));
    const server = { pid: process.pid, started: 52, recent: [sample], updated: 1 };
    await write('a.speed.json', { ...server, current: sample });
    await write('a.status.json', { ...server, started: 20 });
    assert.deepEqual(await readServers(dir), []);
    await write('a.status.json', server);
    await write('b.speed.json', { ...server, updated: 100 });
    await write('b.status.json', server);
    await fs.writeFile(path.join(dir, 'invalid.speed.json'), '{');
    assert.deepEqual((await readServers(dir)).map(s => s.alias), ['a', 'b']);
    assert.deepEqual(await readServers(dir, () => { throw Error('gone'); }), []);
});
