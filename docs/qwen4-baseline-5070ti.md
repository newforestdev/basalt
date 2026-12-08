# Qwen4 long benchmark: RTX 5070 Ti

Recorded 2026-12-08 on the public long suite. [Raw per-run JSONL](../data/bench/results/qwen4-5070ti-2026-12-08.jsonl).

Engine: fork merge `ceb84910991a91a686a4fe41ec82985ef62199c8` (upstream `b22da876`); binary SHA-256 `774305d5280cd58f10bb23ff6e78d6acc05801d9dd43e7f64c8e1e40cee7b677`. The runner is the version in the commit containing this report; its structured-output limit is 4,096 tokens.

Hardware: RTX 5070 Ti, 16,303 MiB reported VRAM, 300 W power limit; Intel Core i5-14400F, 16 CPUs visible, 58 GiB WSL RAM, Linux WSL2 6.6.87.1, NVIDIA driver 621.24.

Model: Qwen4-35B-A3B NVFP4 v0.7.1 pack, SHA-256 `82d6bdee6ec49ecf56ba38c55265d698d0954070ca8089c368820c14bfdd9371`; DFlash2, NVFP4 KV, 262,144 max context, four sessions, 16,384 prefill, automatic resident experts, 256 MiB VRAM reserve and 8,192 MiB RAM reserve. On loading, the log reported 13.1 GiB placed on GPU, 6.5 GiB in RAM, and four elastic KV slots.

The model was unloaded after idle before the first request. Its first wall time includes model loading; its prompt timing excludes that loading but reflects a cold expert cache. A separate pack checksum read was started during model loading and stopped before completion; the disk activity may have affected the cold first run. All other runs follow in the order listed. The model server remained running afterward.

| Test | Run | Prompt tokens/s | Decode tokens/s | Finish | Check |
|---|---:|---:|---:|---|---|
| source_77k | 1 | 8,998.3 | 187.2 | length |  |
| source_77k | 2 | 17,923.7 | 243.2 | length |  |
| source_77k | 3 | 18,425.8 | 254.1 | length |  |
| conversation | 1 | 304.6 | 255.4 | stop |  |
| conversation | 2 | 277.5 | 274.8 | stop |  |
| conversation | 3 | 292.4 | 287.0 | stop |  |
| structured | 1 | 429.1 | 404.2 | stop | valid JSON: false |
| structured | 2 | 798.9 | 382.0 | stop | valid JSON: false |
| structured | 3 | 770.6 | 386.5 | stop | valid JSON: false |
| prose | 1 | 470.1 | 209.9 | length |  |
| prose | 2 | 542.4 | 204.3 | length |  |
| prose | 3 | 515.0 | 191.4 | length |  |
| coding | 1 | 329.0 | 348.0 | length |  |
| coding | 2 | 437.6 | 384.1 | length |  |
| coding | 3 | 428.5 | 395.3 | length |  |
| identity | 1 | 17,127.1 | 201.7 | length | 2ddb054c6f56 |
| identity | 2 | 357.1 | 234.9 | length | c99fad39e14a |
| prefill_64000 | 1 | 16,968.9 | 233.4 | length |  |
| prefill_64000 | 2 | 17,089.2 | 210.6 | length |  |
| prefill_256000 | 1 | 18,781.3 | 255.0 | length |  |
| prefill_256000 | 2 | 18,765.7 | 247.1 | length |  |

The structured responses stopped normally rather than hitting the 4,096-token limit, but all three failed strict JSON parsing. A separate repeat produced the full 80-item array inside a Markdown code fence. The identity hashes differ, and the second identity request reused most of the prompt cache; this is not a pinned-placement reproducibility test. Source and prose/coding runs marked `length` reached their stated token cap.
