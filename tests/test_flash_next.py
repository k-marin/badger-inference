import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from badger_inference.__main__ import context, parser
from badger_inference.adapters import ADAPTERS
from badger_inference.adapters.flash_next import PLE, text_index, validate
from badger_inference.onboard import suggest
from badger_inference.planning import GB, G, choose


class FlashNext(unittest.TestCase):
    def setUp(self):
        self.vm = SimpleNamespace(total=128 * G, available=105 * GB)
        self.p = dict(input=8192, output=2048)
        self.s = SimpleNamespace(
            family="qwen4_exp",
            adapter=ADAPTERS["qwen4_exp"],
            root=Path("/tmp/Flash Next").resolve(),
            total=107 * GB,
            ple_bytes=32 * GB,
            cfg={},
        )

    @patch("badger_inference.onboard.next_port", return_value=18107)
    def test_profile_window(self, _port):
        for window, expected in (
            (262144, (114688, 16384)),
            (131072, (114688, 16384)),
            (65536, (49152, 16384)),
            (32768, (28672, 4096)),
            (None, (28672, 4096)),
            (8192, (6144, 2048)),
        ):
            with self.subTest(window=window):
                self.s.cfg = {"text_config": {"max_position_embeddings": window}}
                _, profile = suggest(self.s, {})
                self.assertEqual((profile["input"], profile["output"]), expected)
                context(self.s, profile)
                with self.assertRaises(ValueError):
                    context(self.s, dict(profile, input=profile["input"] + 1))

    def test_extended_worker_handshake(self):
        from badger_inference.adapters.flash_next import check_worker

        check_worker("ready 131072 8192", 131072)
        with self.assertRaises(ValueError):
            check_worker("ready 65536 8192", 131072)
        check_worker("ready", 32768)
        check_worker("ready 65536 8192", 65536)
        for reply in ("ready", "ready 32768 8192", "ready 65536 4096", "error"):
            with self.assertRaisesRegex(ValueError, "Rebuild"):
                check_worker(reply, 65536)

    def test_flash_editor_reserve(self):
        import json
        import tempfile
        from badger_inference import vscode

        p = dict(input=57344, output=8192, port=18107)
        with tempfile.TemporaryDirectory() as tmp, patch.object(vscode, "HOME", Path(tmp)):
            path = Path(tmp) / "picker.json"
            for family, size in [("qwen4_exp", 49152), ("qwen3_next", 57344)]:
                vscode.register("demo", p, True, path=path, family=family)
                row = json.loads(path.read_text())[0]["models"][0]
                self.assertEqual((row["maxInputTokens"], row["maxOutputTokens"]), (size, 8192))
                self.assertTrue(row["toolCalling"])
        self.assertEqual(p["input"], 57344)

    def test_long_context_ram_and_editor(self):
        from badger_inference.adapters.flash_next import editor_input
        p = dict(input=114688, output=16384, ple_ram_shards=0)
        self.assertEqual(editor_input(p["input"], p["output"]), 106496)
        plan = choose(self.s, p, "auto", 95, self.vm)
        self.assertEqual(plan.resident, 75 * GB + 12 * G + 3221225472)
        self.assertEqual(self.s.ple_ram_bytes, 0)

    def test_output_bound(self):
        self.s.cfg = {"max_position_embeddings": 65536}
        context(self.s, dict(input=32768, output=32768, batch=512))
        with self.assertRaises(ValueError):
            context(self.s, dict(input=32767, output=32769, batch=512))

    def test_counts_only_resident_weights(self):
        p = choose(self.s, self.p, "auto", 100, self.vm)
        self.assertEqual(p.mode, "flash-next")
        self.assertEqual(p.resident, 75 * GB + 12 * G + 24576 * 10240)
        with self.assertRaises(MemoryError):
            choose(self.s, self.p, "auto", 75, self.vm)

    def test_tiled_input_reserve(self):
        self.s.dflash2 = Path("draft")
        self.s.flash_kernels = ("BADGER_FLASH_M5_HEADS",)
        with patch.dict("os.environ", BADGER_TILED_INPUTS="0", BADGER_TILED_HEAD="0"):
            normal = choose(self.s, self.p, "auto", 90, self.vm)
        with patch.dict("os.environ", BADGER_TILED_INPUTS="1", BADGER_TILED_HEAD="0"):
            with self.assertRaises(MemoryError):
                choose(self.s, self.p, "auto", 90, self.vm)
            tiled = choose(self.s, self.p, "auto", 100, self.vm)
            self.assertEqual(tiled.resident - normal.resident, 2069114880)
            self.assertEqual(self.s.tiled_input_bytes, 2069114880)
            self.s.flash_kernels = ()
            self.assertEqual(choose(self.s, self.p, "auto", 90, self.vm).resident, normal.resident)
            self.assertEqual(self.s.tiled_input_bytes, 0)

    def test_tiled_head_reserve(self):
        self.s.flash_kernels = ("BADGER_FLASH_M5_HEADS",)
        with patch.dict("os.environ", BADGER_TILED_HEAD="0"):
            normal = choose(self.s, self.p, "auto", 100, self.vm)
        with patch.dict("os.environ", BADGER_TILED_HEAD="1"):
            tiled = choose(self.s, self.p, "auto", 100, self.vm)
            self.assertEqual(tiled.resident - normal.resident, 248320 * 2560 * 68 // 64)
            self.s.flash_kernels = ()
            self.assertEqual(choose(self.s, self.p, "auto", 100, self.vm).resident, normal.resident)

    def test_flash_available(self):
        from badger_inference.planning import flash_available
        vm = SimpleNamespace(free=80 * G, available=98 * G)
        stats = "page size of 16384 bytes\nFile-backed pages: 2097152."
        self.assertEqual(flash_available(vm, stats), 109 * G)
        self.assertEqual(flash_available(vm, ""), vm.available)

    def test_preloaded_shards(self):
        from badger_inference.adapters.flash_next import check_worker
        p = dict(self.p, ple_ram_shards=83)
        vm = SimpleNamespace(total=128 * G, available=120 * GB)
        plan = choose(self.s, p, "auto", 112, vm)
        self.assertEqual(self.s.ple_ram_bytes, 83 * 250000000)
        self.assertEqual(plan.resident, 95750000000 + 12 * G + 24576 * 10240)
        with self.assertRaises(MemoryError):
            choose(self.s, p, "auto", 90, vm)
        with self.assertRaises(ValueError):
            choose(self.s, dict(p, ple_ram_shards=129), "auto", 112, vm)
        check_worker("ready 65536 8192 ple=83", 65536, 83)
        with self.assertRaises(ValueError):
            check_worker("ready 65536 8192", 65536, 83)

    def test_no_expert_paging(self):
        with self.assertRaises(ValueError):
            choose(self.s, self.p, "hybrid", 100, self.vm)

    def test_namespaces(self):
        spans = {
            "language_model." + PLE + "0.weight": (0, 0, 80),
            "vision_tower.weight": (0, 0, 200),
            "mtp.fc_embedding.weight": (0, 0, 20),
        }
        text, size = text_index(spans)
        self.assertEqual(size, 80)
        self.assertEqual(set(text), {PLE + "0.weight", "mtp.fc_embedding.weight"})

    def test_reject_pruned(self):
        self.s.cfg = dict(
            text_config=dict(hidden_size=2560, num_hidden_layers=48, num_experts=288)
        )
        with self.assertRaises(ValueError):
            validate(self.s)

    def test_depth(self):
        for cmd in ("serve", "run"):
            args = parser().parse_args(
                [cmd, "flash"]
                + (["test"] if cmd == "run" else [])
                + ["--mtp-depth", "0"]
            )
            self.assertEqual(args.mtp_depth, 0)

    def test_q8_paging(self):
        from badger_inference.adapters.flash_next import check_worker
        s = self.s
        s.cfg = {"quantization": {"bits": 8}}
        s.ple_bytes = 57600276480
        s.base = 65614464698
        s.layouts = {str(i): (512, 2560, 640, 5222400) for i in range(48)}
        s.total = s.base + 512*48*5222400
        p = dict(input=57344, output=8192)
        plan = choose(s, p, "auto", 100, self.vm)
        self.assertEqual(s.q8_slots, 334)
        self.assertLessEqual(plan.resident, 100*GB)
        self.assertEqual(s.q8_offloaded, (512-334)*48*5222400)
        check_worker("ready 65536 8192 q8=334", 65536, 0, 334)
        with self.assertRaises(ValueError):
            check_worker("ready 65536 8192", 65536, 0, 334)
        with self.assertRaises(ValueError):
            choose(s, dict(p, ple_ram_shards=1), "auto", 100, self.vm)
        with self.assertRaises(MemoryError):
            choose(s, p, "auto", 25, self.vm)


class FlashContinuation(unittest.TestCase):
    def test_residency_refresh_respects_overrides(self):
        from badger_inference.swift import SwiftWorker
        for slots in (0, 334):
            for setting in (None, "0", "750"):
                env = {} if setting is None else {"MLX_METAL_RESIDENCY_REFRESH_INTERVAL_MS": setting}
                store = SimpleNamespace(family="qwen4_exp", root=Path("/model"), total=107 * GB,
                                        q8_slots=slots)
                with patch.dict("os.environ", env, clear=True), patch.object(Path, "is_file", return_value=True), \
                     patch("badger_inference.swift.subprocess.Popen") as launch, \
                     patch("badger_inference.swift.ResidentBudget"):
                    ready = "ready 131072 8192" + (" q8=334" if slots else "")
                    launch.return_value.stdout.readline.return_value = ready
                    SwiftWorker(store, "flash-next", SimpleNamespace(gb=95, usable=95 * GB), 1)
                    self.assertEqual(launch.call_args.kwargs["env"]["MLX_METAL_RESIDENCY_REFRESH_INTERVAL_MS"],
                                     setting or "500")

    def test_resume_exact_tokens(self):
        from badger_inference.swift import SwiftWorker
        worker = SwiftWorker.__new__(SwiftWorker)
        worker.flash_next = True
        calls = []

        def generate(prompt, size, *args):
            self.assertTrue(args[-1])
            calls.append((list(prompt), size))
            yield from range(size)

        worker._tokens = generate
        ids = [101]
        self.assertEqual(list(worker.tokens(ids, 8194, set(), agent=True)), list(range(8192)) + [0, 1])
        self.assertEqual(calls, [([101], 8192), ([101] + list(range(8192)), 2)])
        self.assertEqual(ids, [101])

    def test_stop_cancel_and_bounds(self):
        from badger_inference.swift import SwiftWorker
        worker = SwiftWorker.__new__(SwiftWorker)
        worker.flash_next = True
        with patch.object(worker, "_tokens", side_effect=lambda *args: (i for i in [7])) as generate:
            self.assertEqual(list(worker.tokens([1], 16384, set())), [7])
            stream = worker.tokens([1], 16384, set())
            self.assertEqual(next(stream), 7)
            stream.close()
            with self.assertRaises(ValueError):
                list(worker.tokens([1] * 114689, 16384, set()))
            self.assertEqual(generate.call_count, 2)

    def test_one_validated_call_across_worker_boundary(self):
        import json
        from badger_inference.adapters import qwen
        from badger_inference.swift import SwiftWorker

        worker = SwiftWorker.__new__(SwiftWorker)
        worker.flash_next = True
        body = "x" * 8200
        xml = (qwen.OPEN + "<function=create>\n<parameter=content>\n" + body
               + "\n</parameter>\n</function>" + qwen.CLOSE)
        def chunk(prompt, size, *_):
            offset = len(prompt) - 1
            yield from map(ord, xml[offset:offset + size])
        worker._tokens = chunk
        output = "".join(map(chr, worker.tokens([1], 16384, set())))
        visible, call = qwen.split(output)
        self.assertEqual(visible, "")
        schema = dict(type="object", required=["content"], properties={"content": {"type": "string"}})
        parsed = qwen.parse(call.split(qwen.CLOSE)[0], {"create": dict(name="create", parameters=schema)})
        self.assertEqual(json.loads(parsed["function"]["arguments"])["content"], body)
