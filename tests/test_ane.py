from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

import numpy as np

from badger_inference import ane


class SharedExpert(TestCase):
    def setUp(self):
        self.original = Mock(side_effect=lambda x: x)
        for proj in ("up_proj", "gate_proj", "down_proj"):
            setattr(self.original, proj, SimpleNamespace(weight=np.eye(4)))
        self.mlp = SimpleNamespace(shared_expert=self.original, switch_mlp=Mock())
        self.model = SimpleNamespace(model=SimpleNamespace(layers=[SimpleNamespace(mlp=self.mlp)]))
        self.log = Mock()

    def install(self, predictor):
        with patch.object(ane, "compile_expert", return_value=predictor):
            ane.install(self.model, 1, np, self.log)

    def test_full_tiles_only(self):
        predict = Mock(side_effect=lambda x: x)
        self.install(predict)
        predict.reset_mock()
        for shape in [(1, 1, 4), (2, 512, 4), (1, 1025, 4)]:
            x = np.ones(shape, dtype=np.float16)
            np.testing.assert_array_equal(self.mlp.shared_expert(x), x)
        self.assertEqual(predict.call_count, 2)

    def test_bad_probe_keeps_mlx(self):
        self.install(lambda x: x * 2)
        self.assertIs(self.mlp.shared_expert, self.original)
        self.assertIn("failed MLX comparison", str(self.log.call_args))

    def test_runtime_failure_falls_back_permanently(self):
        predict = Mock(side_effect=lambda x: x)
        self.install(predict)
        predict.side_effect = RuntimeError("device unavailable")
        x = np.ones((1, 512, 4), dtype=np.float16)
        for _ in range(2):
            self.assertIs(self.mlp.shared_expert(x), x)
        self.assertEqual(predict.call_count, 2)
