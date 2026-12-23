# Visual Studio Code and local API

## Register a model

```sh
cd ~/dev/badger-inference
./badger serve muse-spark --vscode
```

The server binds to 127.0.0.1, loads the base weights, and registers a **Badger / muse-spark** custom endpoint. Each ID gets one group. In VS Code Chat, choose **muse-spark (Badger)**. Start a fresh chat after switching models. If necessary use ⌘⇧P and **Developer: Reload Window**. The picker entry persists while the server is offline. Start the same server again before sending a request.

Use `./badger serve qwen-coder --vscode` for Qwen. Select **qwen-coder (Badger)** in Ask or Agent. Qwen3-Coder-Next, [Flash Next](../native/flash-next/README.md) and Muse support functions. For Agent mode, retain manual permissions and start with a read-only instruction such as “List the workspace root with the directory tool. Make no changes.” VS Code provides tool definitions, executes approved calls, and passes results back. The server has no commands to access the workspace itself. Check all proposed edits and shell commands.

### Preview, update and remove

```sh
./badger vscode muse-spark --dry-run
./badger vscode muse-spark
./badger vscode muse-spark --remove
```

Registration edits the stable macOS VS Code file `~/Library/Application Support/Code/User/chatLanguageModels.json`. It requires a JSON array. Comments or trailing commas cause a parse error before a write. A private copy of the old file goes in `~/.config/badger-inference/backups`. The writer verifies the replacement, updates the one Badger group and leaves other groups intact. Re-registering replaces manual changes inside that group. To remove just the Badger entry, use the remove command. Restoring an entire backup would also undo unrelated later edits.

Each profile has a random local key in `~/.config/badger-inference/ID.key`. VS Code receives a copy in the provider settings and a dedicated X-Badger-Key header. Protect the settings file and backups. Avoid committing or sharing those files. Badger does not reuse the oMLX API key. Do not expose the loopback service on a public network.

## HTTP checks

```sh
curl -fsS http://127.0.0.1:18101/v1/models
python3 examples/client.py muse-spark --stream
python3 examples/client.py muse-spark "What is 3 plus 9?" --tokens 8
python3 examples/tool_roundtrip.py
```

Use the examples from a second terminal with the server running. The first endpoint lists the served ID without authentication. The chat endpoint accepts a local bearer token or X-Badger-Key. The Python client loads the key from disk. The round-trip script simulates a ticket lookup and checks its result without sending anything to an external service.

| Request | Contract |
|---|---|
| GET /v1/models | One active model |
| POST /v1/chat/completions | OpenAI-style messages, model, stream, max_tokens or max_completion_tokens |
| Muse, Qwen3-Coder and Flash Next functions | tools and tool_choice with auto, none, required or a named function |
| Streaming | Server-sent events with a final finish reason and [DONE]. Keepalive comments during prompt processing. |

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

A literal Python block containing `view` is text. It does not read a file. Qwen3-Coder and Flash Next use the native XML template, validate the requested name and arguments, and return a structured tool call for VS Code to run. Badger never executes Markdown examples. After updating and restarting the server, refresh with `./badger vscode qwen-coder` or `./badger vscode flash-next`, and start a **new** Agent chat so earlier placeholders are not replayed. The server log should show a positive tools count. Turn on only the tools needed for the task. When no functions are supplied, attach the file directly.
