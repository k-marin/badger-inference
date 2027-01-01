"""One local OpenCode engine per invocation. Run with the other model unloaded."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import time

MODEL = 'DeepSeek-V4.1-Flash-1214-oQ4e-ngram-mtp'
ALIAS = 'mlx-community-' + MODEL
HOME = Path.home()
SPEED = HOME/'.config/badger-inference'/(ALIAS+'.speed.json')
LOG = Path(os.environ['OMLX_BENCH_LOG']) if os.getenv('OMLX_BENCH_LOG') else None
DOC = Path(__file__).resolve().parents[1]/'docs'


def client(engine, folder):
    if engine == 'badger':
        profile = json.loads((SPEED.parent/'models.json').read_text())[ALIAS]
        port, model = profile['port'], ALIAS
        key = (SPEED.parent/(ALIAS+'.key')).read_text().strip()
    else:
        port, model = int(os.getenv("OMLX_BENCH_PORT", "8000")), MODEL
        key = os.environ["OMLX_BENCH_KEY"]
        if LOG is None:
            raise ValueError("Set OMLX_BENCH_LOG to an explicit benchmark log file")
    provider = dict(npm='@ai-sdk/openai-compatible', name='DeepSeek local',
                    options=dict(baseURL=f'http://127.0.0.1:{int(port)}/v1',
                                 apiKey='{env:BENCH_LOCAL_KEY}'),
                    models={model:dict(name=model,tool_call=True,
                                       limit=dict(context=49152,output=4096))})
    cfg = dict(provider={'localbench':provider}, enabled_providers=['localbench'],
               share='disabled', permission={'external_directory':'deny','bash':'ask',
                                             'webfetch':'ask','websearch':'ask'})
    env = dict(os.environ, PWD=str(folder), BENCH_LOCAL_KEY=key,
               OPENCODE_DISABLE_AUTOUPDATE='1', OPENCODE_DISABLE_MODELS_FETCH='1',
               OPENCODE_CONFIG_CONTENT=json.dumps(cfg))
    return ['opencode','run','--format','json','-m','localbench/'+model],env


def run(engine, root, docs, *, fixed_title=False, scenario=None):
    cases = json.loads((docs/'deepseek-scenarios.json').read_text())
    if scenario is not None:
        cases = [case for case in cases if case['id'] == scenario]
        if len(cases) != 1:
            raise ValueError(f'Unknown or ambiguous scenario {scenario!r}')
    for case in cases:
        folder = root/'workspace'
        dest = root/engine/case['id']
        dest.mkdir(parents=True)
        folder.mkdir()
        for name,content in case.get('fixture',{}).items():
            (folder/name).write_text(content)
        prompt = case.get('prompt') or (docs/case['prompt_file']).read_text().rstrip('\n')
        cmd, env = client(engine, folder)
        if fixed_title:
            cmd.extend(['--title', case['id']])
        offset = LOG.stat().st_size if engine=='omlx' else 0
        with (dest/'events.jsonl').open('wb') as out,(dest/'stderr').open('wb') as err:
            start = time.time()
            (dest/'start').write_text(str(start))
            proc = subprocess.run(cmd+[prompt],env=env,cwd=folder,stdout=out,stderr=err)
            end = time.time()
        files = {f.name: f.stat().st_mtime-start for f in folder.iterdir() if f.is_file()}
        if engine=='badger':
            samples = [s for s in json.loads(SPEED.read_text())['recent'] if start<=s['at']<=end]
            (dest/'samples.json').write_text(json.dumps(samples[::-1],indent=2))
        else:
            with LOG.open('rb') as f:
                f.seek(offset)
                lines = f.read().decode(errors='replace').splitlines()
            (dest/'server.log').write_text('\n'.join(l for l in lines if
                any(x in l for x in ('Chat completion: model='+MODEL+',','Prefix cache restore','MoE offload: request=','MTP['))))
        folder.rename(dest/'output')
        info = dict(fixed_title=fixed_title,start=start,elapsed=end-start,exit_code=proc.returncode,files=files)
        (dest/'timing.json').write_text(json.dumps(info,indent=2))
        print(case['id'],info,flush=True)


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('engine',choices=['badger','omlx'])
    cli.add_argument('root',type=Path)
    cli.add_argument('--docs',type=Path,default=DOC)
    cli.add_argument('--fixed-title',action='store_true',
                     help='Use scenario names as titles for a separate timing experiment')
    cli.add_argument('--case',dest='scenario',help='Run one manifest case for a separate diagnostic')
    args = cli.parse_args()
    run(args.engine,args.root.resolve(),args.docs.resolve(),fixed_title=args.fixed_title,scenario=args.scenario)
