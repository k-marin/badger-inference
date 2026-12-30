from unittest import TestCase,mock
from types import SimpleNamespace as NS
import os
import numpy as np
from badger_inference.adapters.deepseek_ahead import DraftRoutes

class Pipeline(TestCase):
    def test_backoff_resumes_after_unproductive_predictions(self):
        r = self.routes
        r.policy, r.backoff = "auto", True
        r.scheduled, r.used = 128, 24
        self.assertEqual([r.row_limit() for _ in range(512)], [0]*512)
        self.assertEqual(r.row_limit(), 1)
        r.scheduled += 128
        r.used += 124
        self.assertEqual(r.row_limit(), 2)

    def setUp(self):
        self.banks = [NS(slot_of={},_ahead={},_views_current=lambda:True) for _ in range(7)]
        with mock.patch.dict(os.environ,BADGER_DEEPSEEK_PREFETCH_LAYERS='3',BADGER_DEEPSEEK_DRAFT_ROWS='2'):
            self.routes = DraftRoutes(self.banks)
        self.addCleanup(self.routes.pool.shutdown)
        self.addCleanup(self.routes.finish)
        source = mock.patch('badger_inference.adapters.deepseek_overlap.spans',
                            return_value=([],[np.zeros((10,2),dtype=np.uint8)]))
        source.start()
        self.addCleanup(source.stop)
        self.routes.begin([1],2,[3])
        for i,b in enumerate(self.banks):
            self.routes.history[id(b),self.routes.block] = (i+1,i+10)

    def test_depth_filter_and_buffer_ownership(self):
        def read(reader,specs,dest,jobs):
            for row,i in jobs:
                dest[0][i] = row
        with mock.patch('badger_inference.muse_io.read_rows',side_effect=read):
            for i,b in enumerate(self.banks):
                got = self.routes.observe(b,[],[i+10],None)
                self.assertLessEqual(len(self.routes.pipeline),3)
                if not i:
                    self.assertEqual(len(self.routes.pipeline),3)
                else:
                    self.assertEqual(list(got),[i+10])
                    self.assertEqual(got[i+10][0].tolist(),[[i+10]*2])
                    self.assertTrue(all(not np.shares_memory(got[i+10][0],buf[0])
                                        for _,buf,_ in self.routes.pipeline.values()))
        self.assertFalse(self.routes.pipeline)

    def test_skipped_layers_and_block_change(self):
        with mock.patch('badger_inference.muse_io.read_rows',side_effect=OSError('io')):
            self.routes.observe(self.banks[0],[],[],None)
            self.assertFalse(self.routes.observe(self.banks[2],[],[3],None))
            self.assertEqual(self.routes.failed,1)
            self.routes.begin([9],4,[3])
            self.assertFalse(self.routes.pipeline)
            self.assertFalse(self.routes.observe(self.banks[0],[],[],None))
            self.assertEqual(len(self.routes.scratch),4)

    def test_cancel_drains(self):
        with mock.patch('badger_inference.muse_io.read_rows'):
            self.routes.observe(self.banks[0],[],[],None)
            jobs = list(self.routes.pipeline.values())
            self.routes.finish()
            self.assertTrue(all(f.done() for _,_,f in jobs))
            self.assertFalse(self.routes.pipeline)
            self.assertEqual(len(self.routes.scratch),4)

    def test_depth_checked(self):
        with mock.patch.dict(os.environ,BADGER_DEEPSEEK_PREFETCH_LAYERS='5'):
            with self.assertRaises(ValueError):
                DraftRoutes([])

    def test_copy_overlaps_disjoint_demand_before_publish(self):
        from contextlib import contextmanager
        from badger_inference.adapters import deepseek_overlap as overlap
        bank = self.banks[0]
        bank.free, bank.hits, bank.misses = [0,1], 0, 0
        bank.fetched_bytes, bank.expert_bytes = 0, 2
        dest = np.zeros((2,2),dtype=np.uint8)
        slots = []
        bank._badger_ahead = NS(used=0, observe=lambda *args: {2:[np.array([[3,4]])]})
        bank._badger_phases = [0.]*4+[0,0]
        bank._badger_gaps = []
        @contextmanager
        def during(reader, specs, views, jobs):
            self.assertEqual(jobs, [(5,0)])
            yield
            self.assertFalse(bank.slot_of)
            self.assertEqual(dest.tolist(),[[0,0],[3,4]])
            dest[0]=[8,9]
        def launch(ids):
            self.assertFalse(dest.any())
            slots.extend(ids)
        with mock.patch.object(overlap,'spans',return_value=([],[dest])), \
                mock.patch('badger_inference.muse_io.during_read',during):
            ids=overlap.fill(bank,[2,5],[2,5],launch,lambda:None,NS(batch=True),self.fail)
        self.assertEqual((ids,slots),([1,0],[~1,~0]))
        self.assertEqual(dest.tolist(),[[8,9],[3,4]])
        self.assertEqual(len(bank._badger_gaps),1)

    def test_gpu_sample_guard_and_small_windows(self):
        from examples.deepseek_gpu import window
        request = dict(at=100, ttft=2, decode=12)
        readings = [(103,0), *((t,60) for t in range(104,113)), (113,100)]
        self.assertEqual(window(readings,request),
                         dict(samples=9, system_gpu_busy_percent=60))
        self.assertIsNone(window(readings[2:],request)['system_gpu_busy_percent'])
