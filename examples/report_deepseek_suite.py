"""Read local benchmark events and produce shareable metrics without file contents."""
import argparse
import json
from pathlib import Path
import re

DOC = Path(__file__).resolve().parents[1]/'docs'


def server_samples(dest):
    path = dest/'samples.json'
    if path.exists():
        return json.loads(path.read_text())
    samples = []
    # Title generation and the agent can overlap. A restore may be logged
    # before another call completes. Match on reconstructed prompt length.
    restores = {}
    for line in (dest/'server.log').read_text().splitlines():
        hit = re.search(r'Prefix cache restore .*cached=(\d+) suffix=(\d+)', line)
        if hit:
            length = int(hit[1])+int(hit[2])
            restores.setdefault(length, []).append(int(hit[1]))
        m = re.search(r'Chat completion: model=.*?, (\d+) tokens in ([\d.]+)s .*?prompt: (\d+), '
                      r'finish_reason=(\w+).*?stream_model_ttft=([\d.]+)s', line)
        if m:
            pending = restores.get(int(m[3]), [])
            cached = pending.pop(0) if pending else 0
            samples.append(dict(tokens=int(m[1]),elapsed=float(m[2]),inputs=int(m[3]),
                                finish=m[4],ttft=float(m[5]),cached=cached,
                                decode=float(m[2])-float(m[5])))
    return samples


def summarize(dest, case):
    timing = json.loads((dest/'timing.json').read_text())
    events = [json.loads(l) for l in (dest/'events.jsonl').read_text().splitlines()]
    tools = [e['part'] for e in events if e['type']=='tool_use']
    done = [e['part'] for e in events if e['type']=='step_finish']
    calls = [p['tool'] for p in tools]
    ok = not timing['exit_code'] and not any(e['type']=='error' for e in events)
    ok = ok and all(p['state']['status']=='completed' for p in tools)
    files = timing['files']
    ok = ok and set(files)==set(case.get('files',[]))
    if 'json' in case:
        text = ''.join(e['part']['text'] for e in events if e['type']=='text')
        try:
            answer = json.loads(text)
            ok = ok and not tools and answer==case['json']
        except ValueError:
            ok = False
    elif 'expected' in case:
        ok = ok and calls[:1]==['read'] and 'edit' in calls and set(calls)<={'read','edit'}
        for name, expected in case['expected'].items():
            path = dest/'output'/name
            ok = ok and not path.is_symlink() and path.read_bytes()==expected.encode()
    else:
        # Never read the generated app. Use write events, file names and timestamps.
        ok = ok and calls==['write']*3
    ok = bool(ok and done and done[-1]['reason']!='length')
    ready = max(files.values()) if ok and files else None
    samples = server_samples(dest)
    # Agent title calls do not have step_finish events. Check counts first.
    title = None
    small = [i for i,s in enumerate(samples) if s['inputs'] < 2048]
    if len(samples)==len(done)+1 and len(small)==1:
        title = samples.pop(small[0])['elapsed']
    row = dict(engine=dest.parent.name,scenario=case['id'],passed=ok,
               fixed_title=timing.get('fixed_title',False),
               file_s=ready,chat_s=timing['elapsed'],title_s=title,
               tools=','.join(calls),status=','.join(p['reason'] for p in done))
    if not samples or len(samples)!=len(done):
        row['warning']='Check server call count'
        return row
    count = len(samples)
    if ready:
        count = sum(e['timestamp']/1000-timing['start']<=ready+0.002
                    for e in events if e['type']=='step_start')
    main = samples[:count]
    if not main:
        row['warning']='Check file and step timestamps'
        return row
    decoded = sum(max(0,s['tokens']-1) for s in main)
    seconds = sum(s['decode'] for s in main)
    row.update(input_tokens=main[0]['inputs'],cached=main[0].get('cached',0),
               ttft_s=main[0]['ttft'],output_tokens=sum(s['tokens'] for s in main),
               decode_tps=decoded/seconds if seconds>0 else None,
               followup_s=sum(s['elapsed'] for s in samples[count:]))
    return row


def report(root, docs):
    cases = json.loads((docs/'deepseek-scenarios.json').read_text())
    for engine in ('badger','omlx'):
        for case in cases:
            dest = root/engine/case['id']
            if (dest/'timing.json').exists():
                row = summarize(dest, case)
                print(json.dumps({k:round(v,3) if isinstance(v,float) else v
                                  for k,v in row.items()}))


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    parser.add_argument('--docs',type=Path,default=DOC)
    args = parser.parse_args()
    report(args.root,args.docs)
