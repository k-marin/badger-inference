'use strict';

const fs = require('node:fs/promises');
const path = require('node:path');

function rate(sample) {
    if (!sample || sample.tokens < 2 || !(sample.decode > 0)) return undefined;
    const speed = (sample.tokens - 1) / sample.decode;
    return Number.isFinite(speed) ? speed.toFixed(2) + ' t/s' : undefined;
}

function view(server, now = Date.now() / 1000) {
    const { alias, current, recent } = server;
    const sample = current || recent[0];
    if (!sample) return { text: '$(pulse) Badger · Idle', tip: alias + '\nWaiting for a request' };
    const elapsed = current ? Math.max(0, now - sample.at) : sample.elapsed;
    const time = elapsed.toFixed(1) + 's';
    const speed = rate(sample);
    const waiting = current && !sample.tokens;
    let label;
    if (waiting) label = 'Prompt ' + Math.floor(elapsed) + 's';
    else if (current) label = sample.decode < 0.15 ? 'Generating' : speed || 'Generating';
    else if (sample.failed) label = 'Interrupted';
    else label = 'Last ' + (speed || (sample.tokens === 1 ? '1 token' : '0 tokens'));
    const tip = [
        alias,
        (current ? 'Live' : 'Last generation') + ' · ' + time + ' · ' + sample.inputs + ' input tokens',
        sample.ttft == null ? 'Waiting for first token' :
            'First token in ' + sample.ttft.toFixed(2) + 's · ' + sample.tokens + ' output tokens',
        'Speed excludes prompt processing and the first token.',
        'Click for recent generations, including separate tool responses.'
    ].join('\n');
    return { text: (current ? '$(sync~spin)' : '$(pulse)') + ' Badger · ' + label, tip };
}

function history(servers) {
    return servers.flatMap(({ alias, current, recent }) =>
        (current ? [current, ...recent] : recent).map(sample => {
            const stamp = new Date(sample.at * 1000).toLocaleTimeString();
            const state = sample === current ? 'Live' : sample.failed ? 'Interrupted' : 'Last';
            const label = (state === 'Last' ? '' : state + ' · ') +
                (rate(sample) || (sample === current ? 'Starting' : 'No rate')) +
                '  ·  ' + sample.tokens + ' tokens';
            const parts = [sample.inputs + ' input'];
            if (sample.ttft != null) parts.push(sample.ttft.toFixed(2) + 's to first token');
            if (sample.elapsed != null) parts.push(sample.elapsed.toFixed(2) + 's total');
            return { at: sample.at, label, description: stamp + ' · ' + parts.join(' · '), detail: alias };
        })
    ).sort((a, b) => b.at - a.at);
}

async function readServers(dir, alive = pid => process.kill(pid, 0)) {
    const names = await fs.readdir(dir, { withFileTypes: true }).catch(() => []);
    const files = names.filter(entry => entry.isFile() &&
        /^[a-zA-Z0-9][\w.-]{0,95}\.speed\.json$/.test(entry.name));
    const data = await Promise.all(files.map(async ({ name }) => {
        const alias = name.slice(0, -'.speed.json'.length);
        try {
            const read = async file => JSON.parse(await fs.readFile(path.join(dir, file), 'utf8'));
            const [stats, server] = await Promise.all([read(name), read(alias + '.status.json')]);
            if (!Number.isSafeInteger(stats.pid) || stats.pid < 1 || stats.pid !== server.pid ||
                stats.started !== server.started || !Array.isArray(stats.recent)) return;
            alive(stats.pid); // Signal zero only checks that the server process exists.
            return { ...stats, alias };
        } catch { return undefined; } // File replacement or shutdown during a refresh.
    }));
    return data.filter(Boolean).sort((a, b) => Number(!!b.current) - Number(!!a.current) ||
        b.updated - a.updated);
}

module.exports = { rate, view, history, readServers };

