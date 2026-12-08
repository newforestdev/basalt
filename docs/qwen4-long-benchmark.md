# Qwen4 long benchmark

The public long benchmark uses `data/bench/qwen4-source-256k.txt`, generated from the first 256,000 characters of sorted C++ source files in fork commit `e346ea0f`. Its SHA-256 is `5cb0460858cc4dec1cc5442c97d94ee586178089435006a1caef788e44c4c017`. It contains source code already published in the fork and no Hermes request data.

Run against a running OpenAI-compatible Basalt server:

```sh
python3 tests/qwen4_long_bench.py --output /path/to/results.jsonl --settings "revision, GPU and power limit, pack, cache, context, sessions and prefill settings"
```

Specify `--url` and `--model` for different server settings. Results are written incrementally; the output file must not already exist. Three distinct 77k source prompts replace the private Hermes requests. Three runs each of conversation, structured output, prose and coding follow, then two identical greedy 77k prompts whose output hashes can be compared, and finally two uncached reads each at roughly 19k and 77k tokens. Token counts depend on the model tokenizer. The last four prompts use the exact source slices and instruction format from earlier measurements. The new 77k source tests differ from Hermes, so their speeds and hashes cannot be directly compared with earlier Hermes results. The identity check can use a cached prefix and is not a substitute for pinned expert placement when checking reproducibility. Record placement and all settings when comparing results.
