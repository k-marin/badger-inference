"""Token-only DFlash2 worker. Run with the pinned Splash release's own Python."""
import argparse
import array
import json
import math
from pathlib import Path
import queue
import sys
import threading


def engine_options(context, memory, options):
    from server import serve_options
    from server.thinking import load_thinking_key

    parser = argparse.ArgumentParser(allow_abbrev=False)
    serve_options.add_serve_arguments(parser)
    args = parser.parse_args(["--max-context", context, "--max-memory", memory,
                              "--max-concurrent-requests", "1", "--idle-release", "off",
                              *options])
    serve_options.check_serve_arguments(parser, args)
    if args.persistent_cache:
        load_thinking_key()
    return serve_options.engine_argv(args)


def main(root, target, draft, context, memory, *options):
    sys.path.insert(0, root)
    from install.local import prepare_local_model
    from install import assembly
    from server import protocol as wire, runtime

    # Keep the native process off HTTP. Badger owns chat formatting, auth,
    # sampling policy, stop handling, tool parsing and the public listener.
    argv = engine_options(context, memory, options)
    model = prepare_local_model(target, draft, language_only=True)
    model, held = assembly.hold(model)
    command = [str(Path(root) / "engine/splash"), "serve-native", str(model), *argv]
    engine = runtime.MultiplexedRuntime(command, pending_limit=1)
    inbox = queue.SimpleQueue()

    def read():
        try:
            for line in sys.stdin:
                inbox.put(line.strip())
        finally:
            inbox.put(None)

    try:
        engine.start()
        if not engine.wait_ready() or engine.capabilities.max_context_tokens < int(context):
            raise RuntimeError("Splash could not provide the requested context")
        if engine.capabilities.vocabulary_size != 248320:
            raise RuntimeError("Unexpected Flash Next vocabulary")
        print("ready", engine._process.pid, flush=True)
        threading.Thread(target=read, daemon=True).start()
        while (line := inbox.get()) is not None:
            if line == "cancel":
                continue
            request = json.loads(line)
            frame = wire.RequestFrame(
                request_id=0, priority=wire.RequestPriority.NORMAL,
                absolute_deadline_unix_micros=0, remaining_deadline_micros=0,
                logical_max_output_tokens=request["count"],
                prompt_tokens=array.array("I", request["prompt"]),
                sampling=wire.SamplingParameters(), seed=0, constraint=wire.ConstraintMode.NONE,
                image_spans=(), score_tokens=(), generation_prompt_tokens=0,
                flags=wire.RequestFlag.RETURN_PROGRESS, cache_salt=0,
            )
            job = runtime.GenerationRequest(frame, math.inf, None, wire.request_fingerprint(frame))
            call = engine.submit(job, on_event=lambda _, event: inbox.put(event),
                                 on_complete=lambda _: inbox.put("finished"))
            stops = set(request["stops"])
            stopped = False
            first = True
            while True:
                event = inbox.get()
                if event is None:
                    call.cancel()
                    return
                if event == "finished":
                    result = call.result()
                    if result.bounded or (result.reason == wire.FinishReason.CANCELLED and not stopped):
                        raise RuntimeError("Unexpected native capacity limit or cancellation")
                    print(f"Splash cycles={result.draft_cycles} "
                          f"accepted={result.accepted_draft_tokens}/{result.drafted_tokens} "
                          f"decode_us={result.decode_micros} prefill_us={result.prefill_micros}",
                          file=sys.stderr)
                    print("done", flush=True)
                    break
                if event == "cancel":
                    stopped = True
                    call.cancel()
                elif isinstance(event, wire.StartEvent):
                    print(f"Splash prefix reused={event.matched_prompt_tokens}", file=sys.stderr)
                elif isinstance(event, wire.PromptProgressEvent):
                    print("prefill", event.processed_tokens, flush=True)
                elif isinstance(event, wire.TokensEvent) and not stopped:
                    if first:
                        print("prefill", len(frame.prompt_tokens))
                        first = False
                    for token in event.tokens:
                        if token in stops:
                            stopped = True
                            call.cancel()
                            break
                        print(token)
                    sys.stdout.flush()
    finally:
        engine.close()
        held.close()


if __name__ == "__main__":
    main(*sys.argv[1:])
