import os
from pathlib import Path
from tempfile import TemporaryDirectory, TemporaryFile
from types import SimpleNamespace as NS
from unittest import TestCase, mock

import numpy as np

from badger_inference import muse_io
from badger_inference.adapters import deepseek_disk, dsml
from badger_inference.adapters.deepseek_ahead import DraftRoutes


class ShortPrompt(TestCase):
    def test_anchor(self):
        self.assertEqual(dsml.system_end([1]*2932+[7,9],7),2933)
        self.assertEqual(dsml.system_end([1]*510+[7,9],7),0)

    def test_disk(self):
        try:
            import mlx.core as mx
        except ImportError:
            self.skipTest('MLX only')
        with TemporaryDirectory() as t:
            disk = deepseek_disk.Disk(t, 'abc', lambda *msg: None)
            values = [mx.array([1,2])] + [None]*6
            for i in range(1,4):
                disk.write(mx, [1]*i, [NS(state=(values,None,None))])
            self.assertEqual(len(disk.files()), 2)
            new = lambda: [NS()]
            self.assertIsNone(disk.restore(mx, [1,2,1,1], 0, new))
            self.assertIsNone(disk.restore(mx, [1]*4, 3, new))
            n, layers = disk.restore(mx, [1]*4, 0, new)
            self.assertEqual(n,3)
            self.assertEqual(layers[0].state[0][0].tolist(), [1,2])
            next(Path(t).glob('abc-3-*')).write_bytes(b'bad')
            self.assertEqual(disk.restore(mx, [1]*4, 0, new)[0],2)
            self.assertEqual(len(disk.files()),1)
            self.assertFalse(deepseek_disk.Disk(t,'changed',print).files())

    def test_async(self):
        with mock.patch.dict(os.environ, BADGER_DEEPSEEK_ASYNC='1'):
            reader = muse_io.load_reader()
        if reader is None or not hasattr(reader, 'batch'):
            self.skipTest('build native reader first')
        with TemporaryFile() as f:
            f.write(b'abcdef')
            f.flush()
            views = [np.zeros((2,3),dtype=np.uint8)]
            specs = [(f.fileno(),0,6,None,(2,))]
            with muse_io.during_read(reader, specs, views, [(1,0),(0,1)]):
                pass
            self.assertEqual(views[0].tobytes(),b'defabc')
            f.truncate(1)
            with self.assertRaises(OSError):
                with muse_io.during_read(reader, specs, views, [(1,0)]):
                    pass

    def test_draft_check(self):
        banks = [NS(slot_of={},_ahead={},_views_current=lambda:True) for _ in range(3)]
        ahead = DraftRoutes(banks)
        self.addCleanup(ahead.pool.shutdown)
        self.addCleanup(ahead.finish)
        views = [np.zeros((10,2), dtype=np.uint8)]
        def read(reader, specs, dest, jobs):
            for row,i in jobs:
                dest[0][i] = row
        with mock.patch('badger_inference.adapters.deepseek_overlap.spans',return_value=([],views)), \
                mock.patch('badger_inference.muse_io.read_rows',side_effect=read):
            ahead.begin([1],2,[3])
            for b in banks:
                ahead.observe(b, [], [6,7], None)
            ahead.observe(banks[0], [], [6], None)
            first = ahead.observe(banks[1], [], [6,8], None)
            banks[2].slot_of[6]=1
            second = ahead.observe(banks[2], [], [6,7], None)
            self.assertEqual(list(first),[6])
            self.assertEqual(list(second),[7])
            self.assertEqual(first[6][0].tolist(),[[6,6]])
            self.assertFalse(np.shares_memory(first[6][0],second[7][0]))

    def test_retain_capacity(self):
        bank = NS(slot_of={1:0,2:1,3:2},free=[3])
        ahead = DraftRoutes([bank])
        self.addCleanup(ahead.pool.shutdown)
        ahead.block = 10
        ahead.following[10] = 11
        ahead.history[(id(bank),11)] = (3,2,1)
        protected = {1,4,5}
        ahead.protect(bank, protected)
        self.assertEqual(protected,{1,3,4,5})

    def test_dsml_separator(self):
        chat = mock.Mock()
        chat.apply_chat_template.return_value = [1]
        body = {'messages':[dict(role='user',content='hello'),
                            dict(role='assistant',content='Starting.\n\n',
                                 tool_calls=[dict(id='x',function=dict(name='write',arguments={}))]),
                            dict(role='tool',tool_call_id='x',content='ok')]}
        dsml.prepare(chat,body)
        messages = chat.apply_chat_template.call_args.args[0]
        self.assertEqual(messages[1]['content'],'Starting.')
        self.assertEqual(body['messages'][1]['content'],'Starting.\n\n')

    def test_priming_is_exact_and_evicted(self):
        from badger_inference.adapters.deepseek_prefix import Boundaries
        cache = Boundaries(14)
        layer = NS(state=([NS(nbytes=10)],None,None))
        cache.add([1,2], [layer])
        scores, taps = NS(nbytes=3), NS(nbytes=1)
        cache.prime([1,2],scores,taps)
        self.assertEqual(cache.size,14)
        self.assertIsNone(cache.exact([1,3]))
        self.assertEqual(cache.exact([1,2]),([layer], (scores,taps)))
        cache.add([1,3],[layer])
        self.assertIsNone(cache.exact([1,2]))
        self.assertEqual(cache.size,10)

    def test_async_launch_failure_drains_reader(self):
        with mock.patch.dict(os.environ, BADGER_DEEPSEEK_ASYNC='1'):
            reader = muse_io.load_reader()
        if reader is None or not hasattr(reader, 'batch'):
            self.skipTest('build native reader first')
        with TemporaryFile() as f:
            f.write(bytes([5])*8192)
            f.flush()
            dest = np.zeros((1,8192), dtype=np.uint8)
            with self.assertRaisesRegex(RuntimeError, 'launch'):
                with muse_io.during_read(reader,[(f.fileno(),0,8192,None,(1,))],[dest],[(0,0)]):
                    raise RuntimeError('launch')
            self.assertTrue(np.all(dest==5))

    def test_draft_width_tracks_consumption(self):
        with mock.patch.dict(os.environ, BADGER_DEEPSEEK_DRAFT_ROWS="auto"):
            routes = DraftRoutes([])
        self.addCleanup(routes.pool.shutdown)
        self.assertEqual(routes.row_limit(), 2)
        routes.scheduled, routes.used = 127, 0
        self.assertEqual(routes.row_limit(), 2)
        routes.scheduled = 128
        self.assertEqual(routes.row_limit(), 1)
        for _ in range(8):
            routes.scheduled += 128
            routes.used += 128
            routes.row_limit()
        self.assertEqual(routes.row_limit(), 6)
        for _ in range(8):
            routes.scheduled += 128
            routes.row_limit()
        self.assertEqual(routes.row_limit(), 1)

    def test_draft_width_override(self):
        for value in ('0', '2', '6'):
            with mock.patch.dict(os.environ, BADGER_DEEPSEEK_DRAFT_ROWS=value):
                routes = DraftRoutes([])
            self.addCleanup(routes.pool.shutdown)
            routes.scheduled = 256
            self.assertEqual(routes.row_limit(), int(value))
        with mock.patch.dict(os.environ, BADGER_DEEPSEEK_DRAFT_ROWS='7'):
            with self.assertRaises(ValueError):
                DraftRoutes([])

    def test_branch_exact_early_boundary(self):
        from badger_inference.adapters.deepseek_prefix import Boundaries
        cache = Boundaries()
        layer = NS(state=([NS(nbytes=10)],None,None))
        ids = [1]*7168
        cache.add(ids, [layer], system=True)
        cache.add(ids+[2]*80, [layer], system=True)
        self.assertEqual(cache.match(ids+[3],0)[0],tuple(ids))
        self.assertIsNone(cache.match(ids[:-1]+[2,3],0))
        self.assertIsNone(cache.match(ids+[3],7168))
        self.assertEqual(len(cache.match(ids+[2]*80+[4],0)[0]),7248)
