import importlib.util
from pathlib import Path
import unittest

path = Path(__file__).resolve().parents[1] / "native/flash-next/tools/summarize_gpu.py"
spec = importlib.util.spec_from_file_location("summarize_gpu", path)
gpu = importlib.util.module_from_spec(spec)
spec.loader.exec_module(gpu)


class TraceTests(unittest.TestCase):
    def test_hybrid_group_counts(self):
        prefix = "BadgerRoutes rows="
        trace = [
            "Flash prefix prompt=33",
            prefix + "1 unique=10 groups=10 singles=10 pairs=0 triples=0 cap4=10",
            prefix + "3 unique=18 groups=20 singles=10 pairs=10 triples=0 cap4=18",
            prefix + "6 unique=32 groups=35 singles=15 pairs=15 triples=5 cap4=33",
        ]
        result = gpu.summarize_routes(trace)
        self.assertEqual(list(result["by_width"]), ["3", "6"])
        self.assertEqual(result["totals"], dict(layers=2, unique=50, groups=55,
                                                 singles=25, pairs=25, triples=5, cap4=51))
        reduced = prefix + "3 unique=12 groups=15 singles=10 pairs=5 triples=0 cap4=12 tail=5"
        self.assertEqual(gpu.summarize_routes([reduced])["totals"]["groups"], 15)
        with self.assertRaises(ValueError):
            gpu.summarize_routes([reduced.replace("tail=5", "tail=4")])
        for bad in (trace[:2], [prefix + "3"], [trace[-1].replace("pairs=15", "pairs=16")]):
            with self.assertRaises(ValueError):
                gpu.summarize_routes(bad)

    def test_last_request_and_union_across_streams(self):
        trace = [
            "BadgerRound 0 3 0 1 2",
            "BadgerGPU 1 1 0 0.1 1 batch",
            "BadgerGPU 1 1 10.1 10.2 10.4 batch",
            "BadgerGPU 2 1 10.2 10.3 10.5 batch",
            "BadgerGPU 1 0 10.5 10.5 10.7 batch",
            "BadgerRound 0 6 10 10.3 11",
            "BadgerGPU 1 1 10.6 10.8 10.9 batch",
        ]
        result = gpu.summarize(trace)
        self.assertEqual(result["rounds"], 1)
        self.assertEqual(result["rows"], 6)
        self.assertEqual(result["covered_ms"], 400)
        self.assertEqual(result["before_submit_ms"], 200)
        self.assertEqual(result["after_submit_ms"], 300)
        self.assertEqual(result["tail_ms"], 100)
        self.assertEqual(result["stages"]["batch"]["buffers"], 3)
        self.assertEqual(result["wall_ms_by_width"], {"6": dict(rounds=1, draft=300, verify=700, cycle=1000)})

    def test_draft_topk_precedes_vocabulary_width(self):
        for stage in ("topk_96032_188", "topk_248320_485", "topk_merge_188_6"):
            self.assertEqual(gpu.stage("custom_kernel_badger_dflash_" + stage + "_float"), "draft_topk")

    def test_full_vocabulary_draft_and_target(self):
        head = "custom_kernel_badger_m5_q8_2560_7_248320_0_288"
        result = gpu.summarize([
            f"BadgerGPU 0 1 1 1.1 1.2 {head}",
            f"BadgerGPU 0 1 1.5 1.6 1.8 {head}",
            "BadgerRound 0 7 1 1.4 2",
        ])
        self.assertEqual(result["stages"]["draft/draft_head"]["ms"], 100)
        self.assertEqual(result["stages"]["verify/target_head"]["ms"], 200)

    def test_fused_projection_label(self):
        label = "CompiledBroadcastBroadcastBroadcastDivideSigmoidMultiplyBroadcastMultiplyAdd"
        self.assertEqual(gpu.stage(label), "residual_inject")
        self.assertEqual(gpu.stage("custom_kernel_badger_recurrent_inject_float16_t_6144_7_324"),
                         "recurrent_projection_inject")

    def test_column_labels(self):
        self.assertEqual(gpu.stage("custom_kernel_badger_chain_column_packed_up_2560"), "expert_gate_up")
        self.assertEqual(gpu.stage("custom_kernel_badger_chain_column_packed_down_2560"), "expert_down")
        self.assertEqual(gpu.stage("custom_kernel_badger_m5_q8_2560_7_96032_152288"), "draft_head")
        self.assertEqual(gpu.stage("custom_kernel_badger_m5_tiled_head_2560_3_248320_0_288"), "target_head")
        self.assertEqual(gpu.stage("custom_kernel_badger_m5_tiled_head_2560_7_96032_152288_288"), "draft_head")
        self.assertEqual(gpu.stage("custom_kernel_badger_chain_column_up_2560"), "expert_gate_up")
        self.assertEqual(gpu.stage("custom_kernel_badger_chain_column_down_2560"), "expert_down")

    def test_density_labels(self):
        prefix = "custom_kernel_badger_m5_expert_2560_640_10_8_64_"
        self.assertEqual(gpu.stage(prefix + "1_1_float16_t"), "expert_gate_up")
        self.assertEqual(gpu.stage(prefix + "0_2_float16_t"), "expert_down")

    def test_stage_attribution(self):
        trace = [
            "BadgerGPU 0 1 1 1.1 1.2 custom_kernel_badger_m5_q8_2560_7_65824_182496",
            "BadgerGPU 0 1 1.6 1.7 1.9 custom_kernel_qwen4_exp_moe_experts_up_float16_t",
            "BadgerRound 0 4 1 1.5 2",
        ]
        result = gpu.summarize(trace)
        self.assertEqual(result["stages"]["draft/draft_head"]["ms"], 100)
        self.assertEqual(result["stages"]["verify/expert_gate_up"]["ms"], 200)
        self.assertEqual(result["expert_ms_by_width"]["4"], dict(rounds=1, expert_gate_up=200))
        with self.assertRaises(ValueError):
            gpu.summarize(trace[:-1])
