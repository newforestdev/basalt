# AGENTS.md

Basalt is a local inference engine built for NVIDIA Blackwell (sm_120) on Linux and Windows x64. A model runs on one Blackwell GPU, optionally with more GPUs as peer expert tiers, and, for the mixture-of-experts models, system RAM holding the rest (a dense model runs fully on one GPU). The C++/CUDA engine is in `src/` and `include/`, each model's own code under `src/models/<model>`, and the Python server with an OpenAI- and Anthropic-compatible API is in `serve/`.

## Rules

[CONTRIBUTING.md](CONTRIBUTING.md) is the project's rulebook and applies to agents in full: scope, platform and model layering, one fast path, what every change must include, benchmark hygiene, commits and docs. The rules below are only for agents.

- **Design the end state first.** Before writing code, design the architecture properly and read similar code. If a model already implements the feature, reuse that logic or make it shared. Do not propose features or improvements before testing them and checking the architecture.
- **Flag odd numbers.** Sanity-check every result before reporting it (size against speed, run-to-run spread, earlier numbers) and report anything odd with its suspected cause.
- **Read before answering.** Check the code, docs and existing results before stating a fact about Basalt.
- **No amends, no force-pushes.** Always make new commits.
- **Don't push or publish anywhere** (GitHub, HF, any remote) without the user's approval.
- **Don't write tools nobody asked for.**

## Local Qwen4 work

- On this system, use the `llamacpp` WSL distribution and its Linux filesystem for Basalt source, builds, models and tests. Use the single checkout at `/home/chris/basalt`; use branches, not extra checkouts.
- Use SSH for the fork `git@github.com:newforestdev/basalt.git`. Keep the server on port 8181 and check the actual running service and configuration before changing it. Preserve existing models and local work.
- A short test is one uncached Hermes request and one coding request. A long test is the original broader suite; fixtures and results are under `/home/chris/basalt-local/tests/qwen4`. Record cache format, drafter, session limit, reserves and GPU power, and save response contents if they will be compared.
- NVFP4 KV with solo windows returns the previous prompt loan before a short read. The DFlash2/NVFP4 four-session long test had one SIGSEGV; later attempts did not reproduce it, so stability is not established.
- On Linux x86-64, the crash handler logs the instruction pointer, executable image base and, for a null instruction pointer when readable, a stack return address. For a return address in the executable, subtract the image base and one byte, then use `addr2line` on the matching binary. The handler runs only on a crash; the output may be incomplete.
