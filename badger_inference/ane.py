"""Optional Core ML prefill for the dense shared expert of Qwen3-Next and Flash Next."""
import sys
import time
from pathlib import Path

import numpy as np


def compile_network(dim, rows, forward):
    # The bundled oMLX interpreter has no pip. Allow an isolated optional install.
    optional = str(Path(__file__).resolve().parents[1] / ".badger" / "ane")
    if optional not in sys.path and Path(optional).is_dir():
        sys.path.append(optional)
    import coremltools as ct
    from coremltools.converters.mil import Builder as mb
    from coremltools.models.compute_device import MLNeuralEngineComputeDevice
    from coremltools.models.compute_plan import MLComputePlan

    @mb.program(input_specs=[mb.TensorSpec(shape=(1, dim, 1, rows))],
                opset_version=ct.target.macOS14)
    def program(x):
        return forward(mb, x)

    units = ct.ComputeUnit.CPU_AND_NE
    model = ct.convert(program, compute_units=units, minimum_deployment_target=ct.target.macOS14)
    plan = MLComputePlan.load_from_path(model.get_compiled_model_path(), compute_units=units)
    ops = plan.model_structure.program.functions["main"].block.operations
    placements = [plan.get_compute_device_usage_for_mlprogram_operation(op)
                  for op in ops if op.operator_name.split(".")[-1] == "conv"]
    if not placements or not all(isinstance(p.preferred_compute_device, MLNeuralEngineComputeDevice)
                                 for p in placements):
        raise RuntimeError("Core ML did not place the projections on the Neural Engine")
    output = model.get_spec().description.output[0].name

    def predict(x):
        data = np.ascontiguousarray(x.T[None, :, None, :])
        result = model.predict({"x": data})[output]
        return np.ascontiguousarray(result[0, :, 0].T)

    return predict


def compile_expert(weights, rows):
    gate, up, down = weights

    def forward(mb, x):
        def project(a, weight):
            return mb.conv(x=a, weight=weight[:, :, None, None])

        h = project(x, gate)
        return project(mb.mul(x=mb.silu(x=h), y=project(x, up)), down)

    return compile_network(gate.shape[1], rows, forward)


ROWS = 512


def install(model, count, mx, log):
    """Keep the original MLX path for decode, partial tiles and failures."""
    def unpack(projection):
        w = projection.weight
        if hasattr(projection, "scales"):
            w = mx.dequantize(w, projection.scales, projection.biases,
                              group_size=projection.group_size, bits=projection.bits,
                              mode=projection.mode)
        return np.array(w.astype(mx.float32))

    class Routed:
        # Submit independent GPU work before Core ML's synchronous prediction.
        def __init__(self, original, shared):
            self.original = original
            self.shared = shared

        def __call__(self, x, indices):
            result = self.original(x, indices)
            if self.shared.predict and x.shape[0] == 1 and x.shape[1] >= ROWS:
                mx.async_eval(x, result)
            return result

    class Shared:
        def __init__(self, original, index):
            self.original = original
            self.index = index
            self.logged = False
            weights = [unpack(p) for p in (original.gate_proj, original.up_proj, original.down_proj)]
            self.predict = compile_expert(weights, ROWS)
            probe = np.random.default_rng(0).standard_normal((ROWS, weights[0].shape[1]), dtype=np.float32)
            expected = np.array(original(mx.array(probe).astype(mx.float16)).astype(mx.float32))
            start = time.perf_counter()
            actual = self.predict(probe)
            elapsed = time.perf_counter() - start
            error = np.linalg.norm(actual - expected) / max(np.linalg.norm(expected), 1e-8)
            if not np.isfinite(error) or error > 0.02:
                raise ValueError(f"ANE shared expert failed MLX comparison ({error:.4g})")
            log(f"ANE layer {index} | relative error {error:.5f} | probe {elapsed*1000:.2f} ms")

        def __call__(self, x):
            if self.predict is None or x.shape[1] < ROWS or x.shape[0] != 1:
                return self.original(x)
            try:
                blocks = []
                end = x.shape[1] // ROWS * ROWS
                for offset in range(0, end, ROWS):
                    tile = np.array(x[0, offset:offset + ROWS].astype(mx.float32))
                    y = self.predict(tile)
                    if not np.isfinite(y).all():
                        raise ValueError("nonfinite Core ML output")
                    blocks.append(mx.array(y)[None].astype(x.dtype))
                if end < x.shape[1]:
                    blocks.append(self.original(x[:, end:]))
                if not self.logged:
                    log("ANE prefill layer", self.index, "processed", end, "tokens")
                    self.logged = True
                return mx.concatenate(blocks, axis=1)
            except Exception as exc:
                self.predict = None
                log("ANE disabled for layer", self.index, str(exc))
                return self.original(x)

    for index, layer in enumerate(model.model.layers[:count]):
        try:
            shared = Shared(layer.mlp.shared_expert, index)
            layer.mlp.switch_mlp = Routed(layer.mlp.switch_mlp, shared)
            layer.mlp.shared_expert = shared
        except Exception as exc:
            log("ANE setup failed, remaining layers use MLX:", str(exc))
            break
