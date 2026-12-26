import json
import tempfile
import unittest
from pathlib import Path

from examples.report_deepseek_suite import server_samples, summarize

DOC = Path(__file__).resolve().parents[1]/'docs'


class SuiteTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.work = Path(tmp.name)/'badger'/'case'
        self.work.mkdir(parents=True)
        (self.work/'output').mkdir()
        self.cases = json.loads((DOC/'deepseek-scenarios.json').read_text())

    def make(self, files, tools, answer='', finish='stop'):
        d = self.work
        timing = dict(start=10,elapsed=4.5,exit_code=0,files={f:4.0 for f in files})
        (d/'timing.json').write_text(json.dumps(timing))
        events = [dict(type='step_start',timestamp=11000)]
        events.extend(dict(type='tool_use',part=dict(tool=t,state=dict(status='completed')))
                      for t in tools)
        events.extend([dict(type='text',part=dict(text=answer)),
                       dict(type='step_finish',part=dict(reason=finish))])
        (d/'events.jsonl').write_text('\n'.join(map(json.dumps,events)))
        samples = [dict(inputs=600,elapsed=.9),
                   dict(inputs=5000,cached=4500,tokens=31,ttft=.35,decode=2.,elapsed=2.35)]
        (d/'samples.json').write_text(json.dumps(samples))

    def test_todo(self):
        one,two = self.cases[:2]
        self.assertEqual(one['prompt_file'],two['prompt_file'])
        self.assertEqual(one['prompt_file'],'benchmark-prompt.txt')
        self.make(one['files'],['write']*3)
        row = summarize(self.work,one)
        self.assertTrue(row['passed'])
        self.assertEqual(row['title_s'],.9)
        self.assertEqual(row['decode_tps'],15)
        self.make(one['files'],['read','write','write','write'])
        self.assertFalse(summarize(self.work,one)['passed'])
        self.make([],[],finish='length')
        self.assertFalse(summarize(self.work,one)['passed'])

    def test_edit(self):
        case = self.cases[2]
        self.make(case['files'],['read','edit'])
        path = self.work/'output'/'styles.css'
        path.write_text(case['expected']['styles.css'])
        self.assertTrue(summarize(self.work,case)['passed'])
        path.write_text(case['fixture']['styles.css'])
        self.assertFalse(summarize(self.work,case)['passed'])

    def test_logic(self):
        case = self.cases[3]
        self.make([],[],json.dumps(case['json']))
        self.assertTrue(summarize(self.work,case)['passed'])
        self.make([],[],'no')
        self.assertFalse(summarize(self.work,case)['passed'])

    def test_omlx(self):
        (self.work/'server.log').write_text(
            'Prefix cache restore for id: source=paged cached=120 suffix=10\n'
            'Chat completion: model=deep, 2 tokens in 0.4s (10 tok/s), prompt: 30, '
            'finish_reason=stop, stream_model_ttft=0.1s\n'
            'Chat completion: model=deep, 11 tokens in 2.00s (10 tok/s), prompt: 130, '
            'finish_reason=stop, stream_model_ttft=1.00s')
        title,s = server_samples(self.work)
        self.assertEqual(title["cached"],0)
        self.assertEqual((s['tokens'],s['cached'],s['decode']),(11,120,1.))

    def test_fixed_title_passes_verbatim_prompt(self):
        from unittest.mock import patch
        from examples import benchmark_deepseek_suite as runner
        root = self.work/'control'
        samples = self.work/'speed'
        samples.write_text('{"recent":[]}')
        with patch.object(runner,'SPEED',samples), patch.object(
                runner,'client',return_value=(['opencode','run'],{})), patch.object(
                runner.subprocess,'run') as call:
            call.return_value.returncode = 0
            runner.run('badger',root,DOC,fixed_title=True,scenario='todo-first')
            call.assert_called_once()
            self.assertEqual(call.call_args.args[0],['opencode','run','--title','todo-first',
                (DOC/'benchmark-prompt.txt').read_text().rstrip('\n')])
            self.assertTrue(json.loads((root/'badger/todo-first/timing.json').read_text())['fixed_title'])
            with self.assertRaises(ValueError):
                runner.run('badger',root,DOC,scenario='missing')
