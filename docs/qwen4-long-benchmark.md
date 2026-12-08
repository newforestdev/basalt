# Qwen4 long benchmark

The public long benchmark uses `data/bench/qwen4-source-256k.txt`, generated from the first 256,000 characters of sorted C++ source files in fork commit `e346ea0f`. Its SHA-256 is `5cb0460858cc4dec1cc5442c97d94ee586178089435006a1caef788e44c4c017`. It contains source code already published in the fork and no Hermes request data.

Run against a running OpenAI-compatible Basalt server:

```sh
python3 tests/qwen4_long_bench.py --output /path/to/results.jsonl --settings "revision, GPU and power limit, pack, cache, context, sessions and prefill settings"
```

Specify `--url` and `--model` for different server settings. Results are written incrementally; the output file must not already exist. Three distinct 77k source prompts replace the private Hermes requests. Three runs each of conversation, structured output, prose and coding follow, then two identical greedy 77k prompts whose output hashes can be compared, and finally two uncached reads each at roughly 19k and 77k tokens. Token counts depend on the model tokenizer. The last four prompts use the exact source slices and instruction format from earlier measurements. The new 77k source tests differ from Hermes, so their speeds and hashes cannot be directly compared with earlier Hermes results. The identity check can use a cached prefix and is not a substitute for pinned expert placement when checking reproducibility. Record placement and all settings when comparing results.

## Comparing another GPU

The [5070 Ti baseline](qwen4-baseline-5070ti.md) includes individual results, the tested engine revision, pack checksum, hardware and server settings. To reproduce it on a 5090:

1. Build the engine at the baseline revision using the normal [build instructions](building.md). Use this version of the runner and fixture from the fork's main branch. Record the engine revision, binary checksum, GPU, driver, CPU, available RAM, OS and GPU power limit.
2. Use the same model pack, verify its checksum, and start Basalt with the baseline settings. Record any differences, actual expert placement and KV allocation. The pack is supplied separately; it is not part of the repository. With automatic expert placement, the 5090's larger VRAM can change placement, so this is a hardware-and-placement comparison rather than a GPU-only comparison.
3. Start from the same state: model unloaded after idle, no competing requests. Run the command above and save the complete JSONL. The first request includes model-load time in wall time and may have a cold expert cache. Keep the same test order and settings; do not average away individual runs.
4. Report each run's prompt and decode throughput, finish reason, JSON validity, identity hashes and cached-token counts. Include the raw JSONL and note any failures or truncation. The structured test requests raw JSON; Markdown fences fail strict JSON parsing even if their contents are valid.

The 77k source test is not the former private Hermes workload. For a comparison of engine builds rather than whole systems, use the project's paired ABBA procedure with matched expert placement and power settings.

For the reference machine's startup configuration and live-update procedure, see [Qwen4 WSL service](qwen4-service-wsl.md).
