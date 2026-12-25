"""Compare equal-width DeepSeek V4.1 verifier states with different rejected suffixes."""
import argparse
import json
import sys
from pathlib import Path


def verify(server, prompt):
    """Use the live model in a single offline process. Verify all seven cache fields."""
    mx, model, prefix = server.mx, server.model, server.prefix
    if len(prompt) < 125:
        raise ValueError("Provide at least 125 tokens")
    ids = prompt[:125]
    prefix.start(ids, capture=True)
    chosen = prompt[:6]
    # Include the all-accepted control and a narrower multi-row control.
    for keep, width in [(0, 2)] + [(n, 6) for n in range(6)]:
        changed = chosen[:keep+1] + [(x + 1) % 8192 for x in chosen[keep+1:width]]
        states = []
        predictions = []
        for tokens in (chosen, changed):
            kv = prefix.copy_deepseek(prefix.kv)
            if kv is None:
                raise RuntimeError("Cannot clone an incomplete prefix")
            output, taps = model(mx.array([tokens]), cache=kv, target_verify=True,
                                 return_dspark_hidden=True)
            mx.eval(output, taps)
            if not model.mtp_partial_rollback(kv, keep, len(tokens) - 1):
                raise RuntimeError("Rollback failed")
            if any(layer.size() != len(ids)+keep+1 or layer.has_pending() for layer in kv):
                raise RuntimeError("Invalid length or pending compressor state")
            states.append(kv)
            predictions.append(mx.argmax(output[0, keep]).item())
        checks = []
        for i, (left, right) in enumerate(zip(*states, strict=True)):
            for j, (a, b) in enumerate(zip(left.state[0], right.state[0], strict=True)):
                if a is None and b is None:
                    continue
                if a is None or b is None or a.shape != b.shape or a.dtype != b.dtype:
                    raise RuntimeError(f"State layout mismatch in layer {i}, field {j}")
                checks.append((i, j, mx.array_equal(a, b)))
        mx.eval(*(v for _, _, v in checks))
        different = [(i, j) for i, j, v in checks if not v.item()]
        following = [mx.argmax(model(mx.array([[predictions[0]]]), cache=kv)[0, -1]).item()
                     for kv in states]
        print(json.dumps(dict(accepted=keep, reference_width=width, checked=len(checks),
                              differences=different, predictions=predictions, following=following)),
              flush=True)
        if different or predictions[0] != predictions[1] or following[0] != following[1]:
            raise RuntimeError("Rejected suffix or verification width changed the committed result")
    prefix.reset()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("alias")
    parser.add_argument("--ram-gb", type=int, default=110)
    args = parser.parse_args()
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from badger_inference.config import HOME, path_of, profiles
    if any(HOME.glob("*.status.json")):
        parser.error("Stop Badger servers before an offline weight allocation")
    from badger_inference import server
    from badger_inference.adapters import deepseek_v41, deepseek_prefill
    from badger_inference.checkpoint import Store
    from badger_inference.planning import choose

    profile = profiles()[args.alias]
    store = Store(path_of(profile)).validate()
    if store.family != "deepseek_v41":
        parser.error("Expected a V4.1 model")
    deepseek_v41.check_depth(store, 5)
    store.mtp_depth = 5
    store.lookup_depth = 15
    plan = choose(store, profile, "auto", args.ram_gb, optimize=True)
    store.prefill_width = deepseek_prefill.width(plan.usable, 512)
    server.store = store
    server.model, chat = deepseek_v41.load(store, args.alias, plan, False)
    try:
        server.prefix.reset()
        source = "Review this Swift function. Explain the result.\n" + "let x = 27\n"*24
        verify(server, chat.tokenizer.encode(source, add_special_tokens=False))
    finally:
        store.vendor.close()


if __name__ == "__main__":
    main()
