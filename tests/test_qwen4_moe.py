"""Header-only Qwen4 tests run without the local 35 GB checkpoint."""
from pathlib import Path
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

from badger_inference.adapters import flash_mlx, flash_next, qwen4_moe as q4
from badger_inference.planning import GB, choose


class Qwen4Moe(TestCase):
    def setUp(self):
        text = dict(hidden_size=2048, num_hidden_layers=40, num_experts=256,
                    num_experts_per_tok=8, moe_intermediate_size=512,
                    heads_per_ngram=8, ngram_size=3, ple_layer_ids=[2],
                    ngram_vocab_size_base=10000000, split_ngram_parts=128,
                    vocab_size=248320, mtp_num_hidden_layers=1)
        self.store = SimpleNamespace(
            family="qwen4_moe", total=35 * GB, ple_bytes=12 * GB,
            cfg=dict(text_config=text, quantization=dict(bits=4), eos_token_id=[248046, 248044]),
            layouts={f"model.layers.{i}.mlp.switch_mlp.": (256, 2048, 512, 1) for i in range(40)},
            quant=lambda _: dict(bits=4, group_size=32), root=Path("model"),
            files={"test.safetensors": SimpleNamespace(fileno=lambda: 10)},
            index={"mtp.fc_embedding.weight": None},
        )
        for i in range(128):
            for kind, dtype, width in (("weight", "U32", 16), ("scales", "BF16", 4),
                                       ("biases", "BF16", 4)):
                key = f"{flash_next.PLE}{i}.{kind}"
                self.store.index[key] = (10, 0, 0, dtype, (1250028, width))

    def test_mapped_rows_and_layout(self):
        q4.validate(self.store)
        manifest = flash_mlx.manifest(self.store)
        self.assertEqual(manifest["row_width"], 128)
        self.assertEqual(manifest["shards"][127]["row_start"], 127 * 1250028)
        self.store.index.pop(flash_next.PLE + "127.biases")
        with self.assertRaisesRegex(ValueError, "Invalid PLE"):
            q4.validate(self.store)

    def test_different_quant_or_backbone_rejected(self):
        self.store.cfg["quantization"]["bits"] = 8
        with self.assertRaises(ValueError):
            q4.validate(self.store)
        self.store.cfg["quantization"]["bits"] = 4
        self.store.cfg["text_config"]["num_experts"] = 512
        with self.assertRaises(ValueError):
            q4.validate(self.store)

    def test_plan_reserves_memory_for_fast_prefixes(self):
        mem = SimpleNamespace(total=128 * GB, available=80 * GB)
        p = dict(input=49152, output=16384)
        native = choose(self.store, p, "auto", 64, mem)
        self.assertEqual(native.mode, "flash-mlx")
        self.store.native_fast = True
        fast = choose(self.store, p, "auto", 64, mem)
        self.assertGreater(fast.resident, native.resident)
        with self.assertRaises(MemoryError):
            choose(self.store, p, "auto", 16, mem)
        with self.assertRaises(ValueError):
            choose(self.store, p, "hybrid", 64, mem)

    def test_snapshot_is_independent_and_exact(self):
        state = ([bytearray(b"a"), None], 4)
        snapshot = q4._snapshot(state, bytearray)
        state[0][0][0] = 98
        self.store.prompt = ([1, 2], [snapshot])
        cache = [SimpleNamespace(state=None)]
        for ids in ([1, 2], [1, 3, 4]):
            self.assertEqual(q4._restore(self.store, ids, cache), 0)
            self.assertIsNone(cache[0].state)
        self.assertEqual(q4._restore(self.store, [1, 2, 3], cache), 2)
        self.assertEqual(cache[0].state, ([bytearray(b"a"), None], 4))
        self.assertIsNone(self.store.prompt)

    def test_compacted_history_uses_only_an_exact_anchor(self):
        cache = [SimpleNamespace(state=None)]
        self.store.anchor = ([1, 2], ["system"])
        self.store.prompt = ([1, 2, 3, 4], ["full"])
        self.assertEqual(q4._restore(self.store, [1, 9, 4], cache), 0)
        self.assertEqual(q4._restore(self.store, [1, 2, 3, 4, 5], cache), 4)
        self.assertEqual(cache[0].state, "full")
        self.store.prompt = ([1, 2, 3, 4], ["full"])
        self.assertEqual(q4._restore(self.store, [1, 2, 8], cache), 2)
        self.assertEqual(cache[0].state, "system")
        self.assertIsNone(self.store.anchor)

    def test_draft_cannot_cross_families(self):
        with patch("pathlib.Path.is_file", return_value=True), patch("pathlib.Path.open"), \
                patch("hashlib.file_digest") as digest:
            digest.return_value.hexdigest.return_value = "9b707b7f542bedc150929ccaa303f1d9a86214d9ea8dabdb24f09189373881a1"
            with self.assertRaises(ValueError):
                flash_next.dflash2_weights(Path("draft"))

    def test_lookup_only_proposes_complete_repeated_sequences(self):
        history = q4._Continuations()
        prefix = list(range(14))
        history.append(prefix)
        self.assertEqual(history.propose(7), [])
        history.append([20, 21, 22, 23, 24, 25, 26] + prefix)
        self.assertEqual(history.propose(7), list(range(20, 27)))
        history.cooldown = 2
        self.assertEqual(history.propose(7), [])
        self.assertEqual(history.propose(7), [])
        self.assertEqual(history.propose(7), list(range(20, 27)))
        history.append([99])
        self.assertEqual(history.propose(7), [])

    def test_rejected_copy_resumes_at_target_bonus(self):
        try:
            import mlx.core as mx
            from mlx_vlm.speculative import mtp
        except ModuleNotFoundError as exc:
            if exc.name not in ("mlx", "mlx_vlm"):
                raise
            self.skipTest("requires MLX")
        # At position 29 the previous fourteen tokens repeat, but only
        # the first two copied tokens still agree with the target.
        expected = list(range(15)) + list(range(14)) + [14, 0, 99] + list(range(80, 94))
        draft = Mock()
        cursor = 1
        commits = []

        def propose(bonus, hidden, cache, size, sampler, greedy):
            return mx.array([expected[cursor:cursor + size - 1]])

        def verify(lm, inputs, cache, sampler):
            width = inputs.shape[1]
            self.assertEqual(inputs[0, 0].item(), expected[cursor - 1])

            def commit(model, caches, accepted, size):
                nonlocal cursor
                self.assertEqual(size, width)
                commits.append((size, accepted))
                cursor += accepted + 1

            return SimpleNamespace(target_tokens=mx.array([expected[cursor:cursor + width]]),
                                   hidden=mx.zeros((1, width, 1)), commit=commit, abort=Mock())

        draft.draft_block.side_effect = propose
        target = SimpleNamespace(language=Mock(), draft=draft)
        stats = {}
        with patch.object(mtp, "_mtp_verify_target", verify):
            result = list(q4._rounds(target, [], None, 0, 32, len(expected) - 1, 3, stats))
        self.assertEqual(result, expected[1:])
        self.assertIn((8, 2), commits)
        self.assertEqual(stats["copy_accepted"], 2)

    def test_native_presets_need_only_embedded_mtp(self):
        from badger_inference import flash_presets
        from badger_inference.__main__ import parser

        cli = parser()
        for name in ("fast", "normal"):
            args = cli.parse_args(["serve", "test", "--preset", name])
            flash_presets.configure(args, self.store)
            self.assertEqual(self.store.native_fast, name == "fast")
            self.assertEqual(args.mtp_depth, 3)
            self.assertIsNone(args.dflash2)
        for flags in (["--dflash2", "other"],
                      ["--mtp-depth", "0"], ["--optimize", "off"]):
            args = cli.parse_args(["serve", "test", "--preset", "fast", *flags])
            with self.assertRaisesRegex(ValueError, "native MLX"):
                flash_presets.configure(args, self.store)

    def test_verified_prefix_keeps_target_correction_and_respects_limit(self):
        from badger_inference.adapters.qwen4_fast import verified_prefix

        for n in range(8):
            guesses = list(range(7))
            winners = guesses[:n] + [99] * (8 - n)
            for limit in range(1, 10):
                self.assertEqual(verified_prefix(guesses, winners, limit),
                                 (guesses[:n] + [99])[:limit])
        with self.assertRaises(ValueError):
            verified_prefix([1], [1], 2)

    def test_native_q6_matches_affine_projection(self):
        try:
            import mlx.core as mx
        except ModuleNotFoundError:
            self.skipTest("requires MLX")
        if not mx.metal.is_available():
            self.skipTest("requires Metal")
        from badger_inference.adapters.qwen4_metal import scores

        w = mx.sin(mx.arange(32 * 2048).reshape(32, 2048) * 0.071)
        x = mx.cos(mx.arange(2048) * 0.081).reshape(1, 1, 2048)
        packed, scales, biases = mx.quantize(w, group_size=64, bits=6)
        head = SimpleNamespace(weight=packed, scales=scales, biases=biases)
        ref = x @ mx.dequantize(packed, scales, biases, group_size=64, bits=6).T
        self.assertTrue(mx.allclose(scores(head, x), ref, atol=0.001).item())
        compact = scores(head, x, ranges=(12, 28))
        expected = mx.concatenate([ref[..., :12], ref[..., 28:]], axis=-1)
        self.assertTrue(mx.allclose(compact, expected, atol=0.001).item())
        with self.assertRaises(ValueError):
            scores(head, x, ranges=(26, 14))

    def test_fast_resume_chooses_longest_exact_prefix_and_keeps_suffix(self):
        cache = [SimpleNamespace(state=None)]
        self.store.shared = ([1, 2, 3, 4], ["shared"])
        self.store.prompt = ([1, 2, 3], ["prompt"])
        self.store.early = ([1], ["early"])
        stats = {}
        self.assertEqual(q4._restore(self.store, [1, 2, 3, 4], cache, stats), 3)
        self.assertEqual(stats["cache_source"], "prompt")
        self.assertEqual(q4._restore(self.store, [1, 8, 3, 4, 5], cache, stats), 1)
        self.assertEqual(cache[0].state, "early")
        self.assertEqual(q4._restore(self.store, [9, 2, 3, 4, 5], cache), 0)
        self.assertEqual(q4._restore(self.store, [1, 2, 3, 4, 5], cache, stats), 4)
        self.assertEqual(cache[0].state, "shared")
        self.assertEqual(stats["cache_source"], "shared")

    def test_fast_prompt_copy_requires_complete_non_control_tokens(self):
        from badger_inference.adapters.qwen4_fast import prompt_index

        key = tuple(range(q4.MATCH))
        text = list(key) + [52] * q4.COPY
        self.assertEqual(prompt_index(text, q4.MATCH, q4.COPY)[key], q4.MATCH)
        for invalid in (text[:-1], text[:-1] + [248046], text + [0] * 16384):
            self.assertNotIn(key, prompt_index(invalid, q4.MATCH, q4.COPY))
        repeated = text + text
        self.assertEqual(prompt_index(repeated, q4.MATCH, q4.COPY)[key], len(text) + q4.MATCH)

    def test_sparse_verification_keeps_pair_order_and_per_row_causal_ends(self):
        try:
            import mlx.core as mx
            from badger_inference.adapters import qwen4_verify as verify
        except ModuleNotFoundError as exc:
            if exc.name not in ("mlx", "mlx_vlm"):
                raise
            self.skipTest("requires MLX")
        block = verify.BlockVerifier()
        cache = SimpleNamespace(offset=2052)
        index = Mock(block_topk=512, compress_ratio=4)
        att = Mock(indexer=index)
        offsets = []

        def select(x, state, pos):
            offsets.append(state.offset)
            self.assertEqual(pos[0, 0].item(), state.offset)
            return SimpleNamespace(selected_blocks=pos[..., None], query_ends=pos + 1)

        def prepare(q, k, v, state, *args):
            state.offset += q.shape[1]
            return q[:, None], k, v, q, None

        index.select_from_projected.side_effect = select
        att._prepare_projected_qkv.side_effect = prepare
        x = mx.ones((1, 7, 4))
        positions = mx.arange(2052, 2059)[None]
        with patch.object(block, "_linear", side_effect=lambda layer, value: value), \
             patch.object(block, "_linears", return_value=(x, x, x)) as project, \
             patch.object(verify, "dispatch_qsa_attention", return_value=x[:, None]) as dispatch:
            out = block._qsa_attention(att, x, cache, positions, None)
        self.assertEqual(out.shape, x.shape)
        self.assertEqual(offsets, [2052, 2054, 2056, 2058])
        self.assertEqual(cache.offset, 2059)
        project.assert_called_once()
        dispatch.assert_called_once()
        self.assertEqual(dispatch.call_args.args[4].tolist(), (positions + 1).tolist())
        self.assertTrue(dispatch.call_args.kwargs["causal"])

    def test_shortlist_restores_control_token_ids(self):
        try:
            import mlx.core as mx
        except ModuleNotFoundError:
            self.skipTest("requires MLX")
        if not mx.metal.is_available():
            self.skipTest("requires Metal")
        from badger_inference.adapters import qwen4_fast, qwen4_metal

        head = SimpleNamespace(weight=SimpleNamespace(shape=(248320, 384)),
                               group_size=64, bits=6, mode="affine")
        for token in (0, 98303, 247808, 248046, 248319):
            scores = mx.zeros((1, 1, 98304 + 512))
            scores[0, 0, token if token < 98304 else token - 247808 + 98304] = 1
            with patch.object(qwen4_metal, "scores", return_value=scores):
                predicted = qwen4_fast.predict_token(head, mx.zeros((1, 1, 2048)), True)
            self.assertEqual(predicted.item(), token)
