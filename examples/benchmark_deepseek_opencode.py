"""Measure a running local Badger DeepSeek server from OpenCode, using fresh directories."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import tempfile
import time

ALIAS = 'mlx-community-DeepSeek-V4.1-Flash-1214-oQ4e-ngram-mtp'
PROVIDER = 'badger-deep'
FILES = {'index.html', 'styles.css', 'app.js'}
PROMPT_FILE = Path(__file__).resolve().parents[1] / "docs" / "benchmark-prompt.txt"
PROMPT = PROMPT_FILE.read_text(encoding="utf-8").rstrip("\n")


def metrics(folder, start, end, samples):
    files = {f.name: f.stat().st_mtime - start for f in folder.iterdir() if f.is_file()}
    if set(files) != FILES or min(files.values()) < 0:
        raise RuntimeError(f'Expected exactly three fresh files, saw {list(files)}')
    elapsed = max(files.values())
    series = sorted((x for x in samples if start <= x['at'] <= end), key=lambda x: x['at'])
    writing = [x for x in series if x['at'] - start <= elapsed]
    if not writing or any(x['failed'] for x in series):
        raise RuntimeError('Missing or failed Badger measurements')
    rate = sum(max(0, x['tokens']-1) for x in writing) / sum(x['decode'] for x in writing)
    return dict(first_token_s=writing[0]['ttft'], cached=writing[0].get('cached', 0),
                inputs=writing[0]['inputs'], output=sum(x['tokens'] for x in writing),
                files_s=elapsed, chat_s=end-start, decode_tps=rate,
                followup_s=sum(x['elapsed'] for x in series[len(writing):]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runs', type=int, default=2)
    args = parser.parse_args()
    if args.runs < 1:
        parser.error('Use at least one run')
    speed = Path.home()/'.config/badger-inference'/(ALIAS+'.speed.json')
    if not speed.exists() or json.loads(speed.read_text())['current']:
        parser.error('Start an idle DeepSeek server first')
    root = Path(tempfile.mkdtemp(prefix='badger-todo-')).resolve()
    print('Benchmark folder', root, flush=True)
    folder = root/'deep'
    config = dict(enabled_providers=[PROVIDER], share='disabled',
                  permission={'*':'deny','edit':'allow','external_directory':'deny'},
                  agent={'title':{'disable':True},'summary':{'disable':True}})
    env = dict(os.environ, PWD=str(folder), OPENCODE_DISABLE_MODELS_FETCH='1',
               OPENCODE_DISABLE_AUTOUPDATE='1', OPENCODE_CONFIG_CONTENT=json.dumps(config))
    for i in range(1, args.runs+1):
        folder.mkdir()
        start = time.time()
        proc = subprocess.run(['opencode', 'run', '--format', 'json', '--title',
                               'Todo benchmark deep', '-m', PROVIDER+'/'+ALIAS, PROMPT],
                              cwd=folder, env=env, check=True, stdout=subprocess.PIPE)
        end = time.time()
        events = [json.loads(line) for line in proc.stdout.splitlines()]
        if any(e['type']=='error' for e in events):
            raise RuntimeError('OpenCode returned an error')
        result = metrics(folder, start, end, json.loads(speed.read_text())['recent'])
        result['tools'] = [e['part']['tool'] for e in events if e['type']=='tool_use']
        folder.rename(root/f'run-{i}')
        (root/f'run-{i}.json').write_text(json.dumps(result, indent=2))
        print(i, json.dumps(result), flush=True)


if __name__ == '__main__':
    main()
