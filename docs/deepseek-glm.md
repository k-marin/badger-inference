# DeepSeek V4 and GLM 5.3 Flash

These text adapters use the MLX-VLM language models bundled with oMLX on this Mac. They support Ask chat and streaming. They omit vision, speculative multi-token prediction (MTP) and tool calling. The checkpoints stay intact.

| Local alias | Jundot download | Indexed GB | Text GB | Base GB | Routed experts |
|---|---|---:|---:|---:|---|
| deepseek-v4 | DeepSeek-V4-Flash-0731-oQ2e-mtp | 105.23 | 94.30 | 7.73 | 43 banks of 256 |
| glm-5-3 | GLM-5.3-Flash-oQ2e-mtp | 110.30 | 104.86 | 9.74 | 42 banks of 288 |
| glm-5-3-25 | GLM-5.3-Flash-oQ2.5e-mtp | 127.21 | 121.78 | 9.74 | 42 banks of 288 |

## Start one model

From the repository, check which server is running. Stop any other large server in its terminal with Control-C before starting another. The alias is the same for all commands.

```sh
./badger list --configured
./badger plan deepseek-v4
./badger serve deepseek-v4 --vscode
```

Wait for Badger ready. Select **deepseek-v4 (Badger)** in VS Code Ask with tools disabled. To switch, stop that server and replace the alias with `glm-5-3` or `glm-5-3-25`. The local profiles use auto with a 100 GB target, 8,192 input, 2,048 output and a 512-token prefill batch. All three select hybrid at that target when enough memory is available. The runtime can reduce the expert cache under pressure. Short prompts can be slow with a cold cache.

## Add another download

Use an exact checkpoint folder or its unique directory name. On a fresh setup, for example, preview and then register the larger GLM variant with these commands.

```sh
./badger auto-add GLM-5.3-Flash-oQ2.5e-mtp --alias glm-5-3-25 --dry-run
./badger auto-add GLM-5.3-Flash-oQ2.5e-mtp --alias glm-5-3-25
./badger verify glm-5-3-25
./badger plan glm-5-3-25
./badger run glm-5-3-25 "What is the capital of France?" --tokens 32
```

Omit `--alias` to derive a name from the directory. Use `--ram-gb` to override the 100 GB default. The command matches a tested family, validates headers, checks for duplicates, finds an available local port and saves a profile. It never overwrites an existing alias. Use `list --configured` if the profile already exists. Header validation cannot establish model quality or guarantee runtime compatibility.

The loader selects the installed tower from a fixed registry. It derives expert dimensions, offsets, bit widths and cache costs per layer. DeepSeek uses its own prompt encoder, limited SwiGLU activation and MXFP8 base projections. GLM combines compatible projections in memory, closes the prompt's opening thinking block and supports mixed 2-bit and 3-bit banks. Both reset their attention caches between requests. Unrecognized routing, activations, packing or chat protocols still require reviewed implementation and testing. Badger does not execute Python from model folders.

## Local checks

With the bundled MLX-VLM 0.8.1 build, all three ran in hybrid mode at a 30 GB target and answered Paris. The full and paged operator outputs matched exactly on the sampled inputs, including repeat reads and one bank per distinct expert quantization. Both GLM downloads answered 42 on a multiplication test. DeepSeek returned 7 for one wording and 6 * 7 = 42 for another. Check important answers independently. These short checks do not establish long-context quality or full resident performance. GLM 4.5 Air is a separate model whose local download lacks tokenizer.json.
