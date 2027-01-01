# Visual Studio Code and local API

## Automatic model switching

With the manager running, choose a model under **Badger** in a fresh VS Code chat and send a message. The first authenticated chat or token-count request starts the selected server. Opening the picker, listing models and polling health leave the current model in memory. A cold start can take tens of seconds. Streaming clients receive a comment every five seconds while waiting.

The manager owns the existing profile ports on loopback. It serializes requests, finishes the active response before switching and unloads its previous child before starting another. A switch discards the previous in-memory prompt cache. After 30 idle minutes it frees the model while continuing to listen. It does not unload other applications. Use `./badger status ALIAS` for the loaded model. The manager's `/ready` endpoint reports listener readiness and a separate `loaded` flag.

To run in the foreground, stop standalone Badger servers first, register the desired aliases with `./badger vscode ALIAS`, then run:

```sh
./badger manager --idle-minutes 30
```

Use zero minutes to keep the last model loaded. Stop the manager before using the standalone launch commands below. Restart it after adding a profile or changing ports or launch options. If installed as a macOS login agent, use these commands to stop it and start it again:

```sh
launchctl bootout gui/$(id -u)/local.badger.manager
launchctl bootstrap gui/$(id -u) ~/Library/LaunchAgents/local.badger.manager.plist
```

By default the manager runs `./badger serve ALIAS` with the saved profile. Optional `~/.config/badger-inference/manager.json` settings are keyed by alias. Merge overrides with any existing settings. For example, `{"Jundot-Qwen3.8-Flash-Next-oQ4e-mtp":{"args":["--preset","fast"]}}` enables the full-expert DFlash2 preset. Each entry also accepts an `env` object with string-valued `BADGER_` options. Only the DeepSeek V4.1 Flash 1214 alias supports `"deepseek_vscode": true` to use the tuned VS Code launcher. Keep the editor's advertised token limits in sync with launch overrides. Never supply `--vscode` to a managed child because it uses a private port.

## Flash Next Q4

After [setting up the local draft](flash-presets.md#setup), launch the M5 configuration with `./badger serve Jundot-Qwen3.8-Flash-Next-oQ4e-mtp --preset fastest --vscode`. It uses approximate verification with five experts on later rows. Choose `--preset fast` for ten experts throughout, or `--preset normal` to use the built-in draft.

Wait for **Badger ready** and open a new Agent chat with **Jundot-Qwen3.8-Flash-Next-oQ4e-mtp (Badger)**. The three presets share one VS Code entry. Check the active preset with `./badger status Jundot-Qwen3.8-Flash-Next-oQ4e-mtp`. To switch, stop the current server and start the next preset. See [launch commands and measured trade-offs](flash-presets.md).

## Register a model

```sh
# From the repository root
./badger serve staccs-Muse-Spark-Open-816B-A42B-lecore-mlx --vscode
```

The server binds to 127.0.0.1, loads the base weights, and adds the model to the shared **Badger** provider. Registration also consolidates older per-model Badger groups. In VS Code Chat, choose **staccs-Muse-Spark-Open-816B-A42B-lecore-mlx (Badger)**. Start a fresh chat after switching models. If necessary use ⌘⇧P and **Developer: Reload Window**. The picker entry persists while the server is offline. Start the same server again before sending a request when using standalone mode.

Use `./badger serve NexVeridian-Qwen3-Coder-Next-8bit --vscode` for Qwen. Select **NexVeridian-Qwen3-Coder-Next-8bit (Badger)** in Ask or Agent. Qwen3-Coder-Next, [Flash Next](../native/flash-next/README.md), Muse and [DeepSeek V4.1 Flash 1214](deepseek-glm.md#deepseek-v41-flash-1214) support functions. For Agent mode, retain manual permissions and start with a read-only instruction such as “List the workspace root with the directory tool. Make no changes.” VS Code provides tool definitions, executes approved calls, and passes results back. The server has no commands to access the workspace itself. Check all proposed edits and shell commands.

For V4.1, restart the server with `--vscode` after upgrading from the text-only adapter. Start a new Agent chat and search the picker for `1214`. Select the **mlx-community** entry ending in **(Badger)**. A previous session can still be using an offline model. Verify the model in the response details and check for a positive tool count in the server log. Literal `<bash>` text means no shell call was issued by that text. Look for the editor's tool result and verify the actual file before accepting a claim that it was created.

### Preview, update and remove

```sh
./badger vscode staccs-Muse-Spark-Open-816B-A42B-lecore-mlx --dry-run
./badger vscode staccs-Muse-Spark-Open-816B-A42B-lecore-mlx
./badger vscode staccs-Muse-Spark-Open-816B-A42B-lecore-mlx --remove
```

Registration edits the stable macOS VS Code file `~/Library/Application Support/Code/User/chatLanguageModels.json`. It requires a JSON array. Comments or trailing commas cause a parse error before a write. A private copy of the old file goes in `~/.config/badger-inference/backups`. The writer verifies the replacement, updates the one Badger group and leaves other groups intact. Re-registering updates only the selected model and preserves the other entries. To remove just the Badger entry, use the remove command. Restoring an entire backup would also undo unrelated later edits.

Each profile has a random local key in `~/.config/badger-inference/ID.key`. VS Code stores each key in that model’s `X-Badger-Key` request header. The shared provider uses a placeholder for its API key. Protect the settings file and backups. Avoid committing or sharing those files. Badger does not reuse the oMLX API key. Do not expose the loopback service on a public network.

## Token speed in Agent chat

To show speed under the reply while Agent works, set these two properties in VS Code User Settings (JSON). They apply to all chat providers in that profile.

```json
{
    "chat.responseStats": "progress",
    "chat.responseStatsTokens": "speed"
}
```

The [VS Code progress indicator](https://code.visualstudio.com/updates/v1_149/) shows elapsed time and the output rate of the latest model call with reported timing. It can show only the timer until a call finishes. In a multi-step task, the speed shown while Agent writes its reply can belong to the preceding tool call. When the response finishes, hover over its details to see token totals. Use the Badger status bar for the live generation rate.

| Display | Calculation |
|---|---|
| Agent progress · tk/s | Output tokens divided by the full duration of the latest reported call, including prompt processing |
| Badger status bar · t/s | Tokens after the first divided by the time from first to last output token |

For example, in a V4.1 test, VS Code recorded an 88-token file call lasting 68.36 seconds. It displayed 1.3 tk/s while the next call was streaming. Badger measured 87 tokens in 5.6562 seconds after the first token on the file call, or 15.38 t/s. The second call produced 256 tokens. The response details showed 344 output tokens, 44,341 input tokens and 22,188 cached input tokens across the two calls.

Badger supplies the counts through the chat completions API. The progress display works independently of the Badger extension. No timing text is added to the reply or the tool payload. If a previously running server reports zero counts, restart it with the updated code and try a new turn.

For timing a real task, use the [editor test procedure](benchmark-template.md#exercise-the-actual-editor). The [DeepSeek retry example](deepseek-glm.md#why-a-23-ts-file-call-took-nearly-three-minutes) separates an empty first attempt, the successful file call and the final reply.

## Token speed in the status bar

The **Badger Token Speed** extension adds a meter at the bottom left of VS Code. It follows the active local Badger server in every window, including requests from another workspace or an API client. It hides when no compatible server is running.

| Display | Meaning |
|---|---|
| Badger · Idle | The server is ready for the first request. |
| Badger · Prompt 12s | Badger has spent 12 seconds waiting for the first output token, including prompt processing. |
| Badger · 20.34 t/s | Cumulative decode rate for this generation, sampled about twice per second. |
| Badger · Last 20.34 t/s | Final decode rate of the latest generation. A single output token has no measurable decode interval. |

Hover for the model ID, token counts, elapsed server time and time to first token. Click the meter or run **Badger: Show Token Speed** to see a snapshot of the current generation and the six most recent calls per server. Reopen the list to refresh it. The status bar continues to update while the list is open.

One Agent chat can generate several calls. A file write and its short acknowledgement have separate speeds. Check the earlier, longer entry to see file generation speed. For whole-chat latency, use VS Code's elapsed time, which includes client delays, tool execution and retries.

The rate is `(output tokens − 1) / seconds from first to last output token`. Badger counts accepted model output including tool syntax, even while the chat UI buffers the call. It excludes stop tokens and rejected drafts. Prompt time is separate. The timer starts inside Badger after request validation. The meter uses the same timestamps as the decode profiler when profiling is enabled. Profiling is optional.

### Install or update the meter

From the repository root, build the VSIX with the Python standard library and install it with the stable macOS VS Code CLI.

```sh
vsix="$(python3 vscode/speed/package.py)"
"/Applications/Visual Studio Code.app/Contents/Resources/app/bin/code" --install-extension "$vsix"
```

Restart an older Badger server after it goes idle. Keep the usual launch flags. If the meter is hidden, check that **Badger Token Speed** is enabled in Extensions and selected in the status bar context menu. Uninstall the extension in Extensions to remove it.

The desktop extension reads only matching `ID.speed.json` and `ID.status.json` files in `~/.config/badger-inference`. If using a custom `BADGER_HOME`, give both processes the same absolute directory. The speed file holds the running process identity, timing data, token counts and failure flags. It contains no request text, output text, file paths or API keys. The server removes it on normal shutdown. The extension ignores missing or mismatched server identities. No additional network service is required.

## HTTP checks

```sh
curl -fsS http://127.0.0.1:18101/v1/models
python3 examples/client.py staccs-Muse-Spark-Open-816B-A42B-lecore-mlx --stream
python3 examples/client.py staccs-Muse-Spark-Open-816B-A42B-lecore-mlx "What is 3 plus 9?" --tokens 8
python3 examples/tool_roundtrip.py
```

Use the examples from a second terminal with the server running. The first endpoint lists the served ID without authentication. The chat endpoint accepts a local bearer token or X-Badger-Key. The Python client loads the key from disk. The round-trip script simulates a ticket lookup and checks its result without sending anything to an external service.

| Request | Contract |
|---|---|
| GET /v1/models | One active model |
| POST /v1/chat/completions | OpenAI-style messages, model, stream, max_tokens or max_completion_tokens |
| Muse, Qwen3-Coder and Flash Next functions | tools and tool_choice with auto, none, required or a named function |
| Streaming | Server-sent events with a final finish reason and [DONE]. Keepalive comments during prompt processing. |

Non-streaming completions include `usage`. For a streaming request set `"stream_options": {"include_usage": true}` to receive one extra event after the finish reason and before `[DONE]`. Its `choices` array is empty. Read `usage` before indexing the choices. The counts cover the final model generation for the request, including tool syntax. Cached prefix tokens are reported when the backend measures them.

Requests are serialized. The body limit is 1 MiB. Decoding is greedy. Images, audio, parallel tool execution, sampling controls, embeddings, the Responses API and token billing are outside this implementation. One tool call can be returned per turn. A client may make multiple turns.

## Troubleshooting

| Symptom | Action |
|---|---|
| No entry in picker | Confirm Chat and its Custom Endpoint provider are available. Run registration again, then reload the window. |
| Connection refused | Check `./badger status ID` and the port. The old Muse SSD server is on 18081. Badger Muse is on 18101 by default. |
| 401 or a wrapped 502 | Re-register the correct profile to refresh its header. Confirm the terminal and client use the same settings directory. |
| Static context exceeds budget | Start a fresh chat, detach unneeded files and reduce tools. Adjust input and output together within the model window and re-register. |
| Waiting for the first token | Run `./badger status ID`. A short greeting can include thousands of file and system tokens. HTTP 200 alone means the stream opened. |
| Memory guard | Stop other large models, reduce the target or batch size and retry. A target below base plus staging cannot load. |
| Incomplete tool request | Retry a smaller task with a higher output allowance. Invalid tool arguments are rejected. |


### Qwen prints a command or raw tool markup

A literal Python block containing `view` is text. It does not read a file. Qwen3-Coder and Flash Next use the native XML template, validate the requested name and arguments, and return a structured tool call for VS Code to run. Badger never executes Markdown examples. After updating and restarting the server, refresh with `./badger vscode NexVeridian-Qwen3-Coder-Next-8bit` or `./badger vscode Jundot-Qwen3.8-Flash-Next-oQ4e-mtp`, and start a **new** Agent chat so earlier placeholders are not replayed. The server log should show a positive tools count. Turn on only the tools needed for the task. When no functions are supplied, attach the file directly.
