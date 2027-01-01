# Q8 coding in VS Code Agent mode

The task was `create todo app html js`. The final Badger configuration completed the task in a median of 29 seconds versus 46 seconds for oMLX. That saves 17 seconds, or 37%, against a target of at least 20% lower median elapsed time.

| VS Code Agent | Run 1 | Run 2 | Run 3 | Median |
|---|---:|---:|---:|---:|
| oMLX Qwen3 Coder Next 8bit | 46 s | 46 s | 46 s | 46 s |
| Badger Swift Q8 with compact guidance | 40 s | 27 s | 29 s | 29 s |

## How to use the measured configuration

After building the current Swift worker, stop any previous server for this alias and unload the Qwen checkpoint from oMLX. From the Badger repository root run

```sh
./badger serve NexVeridian-Qwen3-Coder-Next-8bit --swift --compact-agent --vscode
```

Select **NexVeridian-Qwen3-Coder-Next-8bit (Badger)** in Agent mode. Omit `--compact-agent` to use ordinary tool guidance. The measured configuration leaves speculative lookup disabled. The optional `--lookup 96` is useful for editing long passages already in the prompt.

## What changed

- Compact mode puts tool definitions before variable workspace details, keeps the original user text, and adds guidance for concise, readable implementations. For small standalone apps in an empty workspace it prefers a direct file write and a single self-contained file. The guidance is optional, and can change the design and amount of code produced.
- Swift retains at most six prompt checkpoints, with a combined limit of 114,688 token positions. It restores the longest exact matching prefix with attention and recurrent state. A restart clears the cache. Responses are generated each time.
- While a Swift tool call is incomplete, Badger checks a short token suffix for the closing XML tag, then decodes and validates the full call before returning it to VS Code.

The first optimized run processed 20,201 tokens in 14.60 seconds before decoding. Subsequent fresh chats reused 18,432 initial tokens and processed the remaining prompt in 1.71 and 1.69 seconds. Median output across the file operation and summary was 1,795 tokens versus 2,292 on oMLX, about 22% less. Timing includes both the effect of different generated code and prompt reuse. The result does not establish a 37% increase in raw model throughput.

## Verification and limitations

The test used the same NexVeridian Qwen3-Coder-Next-8bit checkpoint on one Mac, one loaded inference engine at a time, with fresh Agent chats and empty test folders. VS Code provided the elapsed times through tool execution and final response. Model startup was excluded. Badger used its fused FP16 compute path on the original Q8 weights. The two earlier successful oMLX control runs and one additional control used the same task. Runs were sequential, with different cache histories. These results describe this task and configuration only.

All six scored apps were tested on separate local browser origins. Each added a task, restored it on reload, marked it complete, hid it in Active, showed it in Completed, and retained deletion after reload. The outputs varied in styling and optional controls. For example, the first Badger app lacked a bulk clear button. The tests do not establish equivalent design quality or accessibility.

The earlier Badger configuration took 53 and 43 seconds after a separate 32-second failed attempt reached a 1,024-token tool-call cap. Development pilots before the final configuration took 55, 50 and 40 seconds. The latter two needed directory approval. All three consecutive trials of the final configuration completed without approval and are included, including the uncached first trial.
