"""Muse-specific tests that run without loading a checkpoint or Metal."""
from concurrent.futures import ThreadPoolExecutor
from tempfile import TemporaryFile
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

import numpy as np

from badger_inference.budget import apportion
from badger_inference.muse_draft import Draft, rollback
from badger_inference.muse_io import Lookahead, load_reader, read_rows


class RoutingTests(TestCase):
    def test_generate_routes_before_decoding(self):
        try:
            from badger_inference import server
        except ModuleNotFoundError as exc:
            if exc.name not in ("mlx", "mlx_lm"):
                raise
            self.skipTest("requires MLX runtime")
        store = SimpleNamespace(family="muse_spark", hits=0, reads=0,
                                budget=SimpleNamespace(mode="hybrid", tick=Mock(), live=True))
        route = Mock(return_value=(None, "user"))
        mx = Mock()
        mx.argmax.return_value.item.return_value = 0
        with patch.multiple(server, store=store, route=route, mx=mx, worker=None, stops={0},
                            meter=None, log=Mock(), create=True):
            self.assertEqual(list(server.generate([7], 4)), [])
        route.assert_called_once_with([7], ("user",))


class DraftTests(TestCase):
    def test_proposals(self):
        d = Draft([1, 2, 3, 4, 5, 99, 1, 2, 3], 6, {99})
        self.assertEqual(d.propose(6), [4, 5])
        self.assertEqual(d.propose(1), [4])
        self.assertEqual(d.propose(0), [])
        self.assertEqual(d.accept([4, 5], [4, 6, 7]), 1)
        self.assertEqual(d.accept([4, 5], [2, 5, 6]), 0)
        self.assertEqual(d.propose(6), [])
        self.assertEqual((d.accepted, d.proposed), (1, 4))
        with self.assertRaises(ValueError):
            d.accept([4], [4])

    def test_longest_match(self):
        d = Draft([0, 1, 2, 3, 4, 1, 2, 3, 8, 0, 1, 2, 3], 1, set())
        self.assertEqual(d.propose(6), [4])

    def test_trim_every_layer(self):
        class Cache:
            offset = 42

            def trim(self, n):
                self.offset -= n
                return n

        layers = [Cache(), Cache()]
        rollback(layers, 35, 7, 3)
        self.assertEqual([x.offset for x in layers], [38, 38])
        with self.assertRaises(ValueError):
            rollback(layers, 38, 7, 1)
        with self.assertRaises(ValueError):
            rollback(layers, 35, 3, 0)

    def test_budget(self):
        self.assertEqual(apportion(10, 64, [0, 32]), [10, 10])
        self.assertEqual(apportion(2, 64, [10, 32]), [2, 2])
        for cap in range(8, 65):
            sizes = apportion(cap, 64, [12, 22, 38, 64])
            self.assertTrue(all(8 <= n <= 64 for n in sizes))
            self.assertLessEqual(sum(sizes), cap * len(sizes))
        self.assertGreater(apportion(20, 64, [12, 36])[1], 20)


class ReadTests(TestCase):
    def setUp(self):
        self.file = TemporaryFile()
        self.addCleanup(self.file.close)
        self.file.write(bytes(range(48)))
        self.file.flush()
        self.specs = [(self.file.fileno(), 0, 48, "U8", (12, 4))]
        self.view = np.zeros((2, 4), np.uint8)

    def test_bounds_before_native_call(self):
        for jobs in ([], [(1, 0), (2, 0)], [(12, 0)], [(2, -1)]):
            with self.assertRaises((ValueError, IndexError)):
                read_rows(None, self.specs, [self.view], jobs)
        with self.assertRaises(ValueError):
            read_rows(None, self.specs, [self.view.T], [(1, 0)])

    @patch.dict("os.environ", BADGER_MUSE_ASYNC="1")
    def test_native_batches_join_by_layer_and_retry_short_reads(self):
        reader = load_reader()
        if not hasattr(reader, "batch"):
            self.skipTest("Build native/muse first")
        with ThreadPoolExecutor(1) as pool:
            ahead = Lookahead(pool, reader, width=2)
            pages = [SimpleNamespace(specs=self.specs, bank=SimpleNamespace(views=[self.view]),
                                     capacity=2, count=12, cache={}) for _ in range(2)]
            for page in pages:
                ahead.submit(page, np.arange(12))
                self.assertEqual(ahead.reservations(page), [11, 10])
            self.assertEqual(len(ahead.batches), 2)
            self.assertEqual(ahead.consume(pages[0], [10], {10: 0}, [self.view]), [10])
            self.assertEqual(self.view[0].tolist(), [40, 41, 42, 43])
            self.assertEqual(self.view[1].tolist(), [0, 0, 0, 0])
            ahead.finish()
            self.assertFalse(ahead.batches)
            self.file.truncate(10)
            ahead.submit(pages[0], np.arange(12))
            self.assertEqual(ahead.consume(pages[0], [11], {11: 1}, [self.view]), [])
            self.assertEqual(self.view[1].tolist(), [0, 0, 0, 0])

    def test_native_and_predictions(self):
        reader = load_reader()
        if reader is None:
            self.skipTest("Build native/muse first")
        read_rows(reader, self.specs, [self.view], [(8, 1), (0, 0)])
        self.assertEqual(self.view.tolist(), [[0, 1, 2, 3], [32, 33, 34, 35]])
        page = SimpleNamespace(specs=self.specs, bank=SimpleNamespace(views=[self.view]),
                               capacity=2, cache={11: 1})
        with ThreadPoolExecutor(1) as pool:
            ahead = Lookahead(pool, reader)
            ahead.submit(page, np.arange(12))
            self.assertEqual(ahead.finish(page, [10])[1][0].tolist(), [[40, 41, 42, 43]])
            ahead.submit(page, np.arange(12))
            self.assertIsNone(ahead.finish(page, [9]))
            self.assertEqual((ahead.scheduled, ahead.used), (2, 1))
            self.file.truncate(10)
            ahead.submit(page, np.arange(12))
            self.assertIsNone(ahead.finish(page, [10]))
            with self.assertRaises(OSError):
                read_rows(reader, self.specs, [self.view], [(10, 0)])


class GenerationTests(TestCase):
    def test_verify_and_resume(self):
        import sys
        from unittest.mock import patch
        from badger_inference.muse_draft import tokens

        class Cache:
            offset = 7

            def trim(self, amount):
                self.offset -= amount
                return amount

        class Prefix:
            ids = [1, 2, 3, 4, 5, 1, 2]
            kv = [Cache(), Cache()]

            def feed(self, seq):
                self.ids.extend(seq)
                for cache in self.kv:
                    cache.offset += len(seq)
                return np.eye(10)[9]

        def verify(x, cache, verify):
            self.assertTrue(verify)
            self.assertEqual(x.tolist(), [[3, 4, 5]])
            for layer in cache:
                layer.offset += x.shape[1]
            # Only the first proposal is correct. The final prediction is invalidated.
            return np.eye(10)[[[4, 6, 8]]]

        prefix = Prefix()
        with patch.dict(sys.modules, {"mlx": SimpleNamespace(core=np), "mlx.core": np}):
            out = list(tokens(verify, prefix, np.eye(10)[3], {9}, 4, 2, None))
        self.assertEqual(out, [3, 4, 6, 9])
        self.assertEqual(prefix.ids[-3:], [3, 4, 6])
        self.assertEqual([c.offset for c in prefix.kv], [len(prefix.ids)] * 2)


class MuseVerification(TestCase):
    def test_parameter_header_hints_exclude_values(self):
        from badger_inference.muse_draft import frame_proposals, frame_tail

        frames = frame_proposals(dict(required=["path", "file_text"]), list)
        self.assertEqual(frame_tail(frames, ["<"], 4, set()), list("atem"))
        self.assertEqual(frame_tail(frames, ["<"], 4, {"t"}), ["a"])
        self.assertEqual(frame_tail(frames, list("unknown path"), 5, set()), [])
        self.assertEqual(frame_tail(frames, list("</atem:parameter>\n"), 6, set()), list("<atem:"))

    def test_compact_prompt_preserves_user_and_schemas(self):
        from badger_inference.adapters import protocol

        body = dict(messages=[dict(role="user", content="Review the changes")],
                    tools=[dict(type="function", function=dict(name="read", description="Read file"))])
        plain = protocol.prompt(body)
        compact = protocol.prompt(body, compact=True)
        self.assertEqual(plain[1:], compact[1:])
        self.assertIn("Review the changes", compact[0])
        self.assertIn("Read file", compact[0])
        self.assertIn("Group related edits", compact[0])
        self.assertNotIn("Group related edits", plain[0])

    def test_tree_uses_only_verified_sibling(self):
        import sys
        from badger_inference.muse_draft import tokens

        class Cache:
            offset = 12
            keys = np.zeros((1, 1, 20, 1))
            values = np.zeros((1, 1, 20, 1))

            def trim(self, n):
                self.offset -= n
                return n

        p = SimpleNamespace(ids=[1, 2, 3, 4, 5, 1, 2, 3, 6, 7, 1, 2], kv=[Cache()])

        def verify(x, cache, verify, fork):
            self.assertEqual(fork, 3)
            self.assertEqual(x.tolist(), [[3, 6, 7, 4, 5]])
            c = cache[0]
            c.keys[0, 0, 12:17, 0] = x[0]
            c.values[0, 0, 12:17, 0] = x[0]
            c.offset += 5
            return np.eye(10)[[[4, 8, 8, 5, 9]]]

        with patch.dict(sys.modules, {"mlx": SimpleNamespace(core=np), "mlx.core": np}), \
             patch.dict("os.environ", BADGER_MUSE_TREE="1"):
            result = list(tokens(verify, p, np.eye(10)[3], {9}, 6, 4, None))
        self.assertEqual(result, [3, 4, 5, 9])
        self.assertEqual(p.ids[-3:], [3, 4, 5])
        self.assertEqual(p.kv[0].offset, 15)
        for t in (p.kv[0].keys, p.kv[0].values):
            self.assertEqual(t[0, 0, 12:15, 0].tolist(), [3, 4, 5])

    def test_branch_attention_matches_two_independent_paths(self):
        try:
            import mlx.core as mx
            from mlx_lm.models.cache import KVCache
            from badger_inference.adapters.tower import Attention, ModelArgs, branch_mask, _mask
        except ModuleNotFoundError:
            self.skipTest("requires MLX")
        for window in (None, 4):
            args = ModelArgs(hidden_size=32, head_dim=16, num_attention_heads=2,
                             num_key_value_heads=1, num_hidden_layers=1, sliding_window=4,
                             layer_types=["sliding_attention" if window else "full_attention"],
                             layer_rope_theta=[10000 if window else 0])
            layer = Attention(args, 0)
            prefix = mx.random.normal((1, 6, 32))
            x = mx.random.normal((1, 5, 32))
            off = 3 if window else 6

            def run(inputs, mask):
                cache = KVCache()
                mx.eval(layer(prefix, _mask(6, 0, window), cache))
                return layer(inputs, mask, cache)

            tree = run(x, (branch_mask(5, off, window, 3), 3))
            for indexes in ([0, 1, 2], [0, 3, 4]):
                idx = mx.array(indexes)
                expected = run(mx.take(x, idx, 1), _mask(3, off, window))
                self.assertTrue(mx.allclose(mx.take(tree, idx, 1), expected, atol=1e-5).item())

    def test_m5_grouped_projection_uses_original_token_order(self):
        try:
            import mlx.core as mx
            from badger_inference.adapters.muse_metal import grouped
        except ModuleNotFoundError:
            self.skipTest("requires MLX")
        if "M5" not in mx.device_info().get("device_name", ""):
            self.skipTest("requires M5")
        layer = SimpleNamespace(
            weight=mx.random.randint(0, 2147483647, (9, 4096, 256), dtype=mx.uint32),
            scales=mx.full((9, 4096, 64), .005, mx.bfloat16),
            biases=mx.full((9, 4096, 64), -.007, mx.bfloat16),
        )
        op = SimpleNamespace(up_proj=layer, gate_proj=layer, down_proj=layer,
                             activation=lambda a, b: a * mx.sigmoid(b))
        for width in (2, 7):
            x = mx.random.normal((1, width, 4096)).astype(mx.bfloat16)
            ids = mx.array([[(np.arange(8) + i).tolist() for i in range(width)]], mx.uint32) % 9

            def linear(z):
                return mx.gather_qmm(z, layer.weight, layer.scales, layer.biases,
                                     rhs_indices=ids, transpose=True, group_size=64, bits=2)

            up = linear(x[:, :, None, None, :])
            ref = linear(op.activation(up, up)).squeeze(-2)
            actual = grouped(op, x, ids)
            delta = mx.linalg.norm((actual - ref).astype(mx.float32))
            self.assertLess((delta / mx.linalg.norm(ref.astype(mx.float32))).item(), .01)
