# Qwen4 WSL service and updates

This describes the 5070 Ti reference setup. Paths and settings on another machine may differ. Run Basalt in the Linux filesystem of the `llamacpp` WSL distribution, not on a Windows-mounted drive. The model pack is distributed separately.

## Current setup

- Checkout: `/home/chris/basalt`; Git fork: `git@github.com:newforestdev/basalt.git`.
- Config: `/home/chris/basalt-local/basalt_config.json`; model pack: `/home/chris/basalt/models/Qwen4-35B-A3B-NVFP4-v0.7.1.basalt`.
- Service: systemd `basalt.service`, enabled, port 8181. It starts `/home/chris/basalt/bin/basalt serve --config /home/chris/basalt-local/basalt_config.json` from the checkout, and restarts on failure. A systemd drop-in also sets the working directory and command; inspect both with `systemctl cat basalt`.
- `/etc/wsl.conf` enables systemd. The service starts when the WSL distribution starts; this does not by itself start WSL when Windows boots. Inspect Windows startup or scheduled tasks separately if automatic startup at Windows boot is needed.
- The config uses model alias `qwen4-35b-a3b`, GPU 0, max context 262144, NVFP4 KV, four running sessions, automatic resident experts, pool workers 9, prefill 16384, VRAM reserve 256 MiB and RAM reserve 8192 MiB. Reasoning effort is none. The server listens on `0.0.0.0:8181`; an idle model unloads after 600 seconds and reloads for the next request. The pack selects DFlash2 by default on one card.
- The existing `build` directory uses Release, `BASALT_MODELS=qwen4exp` and Unix Makefiles. See [building](building.md) for prerequisites and build options.

## Inspect and compare another machine

From its Linux environment, adjust paths and service name to match what actually exists:

```sh
systemctl cat basalt
systemctl is-enabled basalt
systemctl status basalt --no-pager -l
systemctl show basalt -p MainPID -p ExecStart -p ActiveState
cat /etc/wsl.conf
cd /home/chris/basalt
git status --short --branch
git remote -v
git log -1 --oneline
sha256sum bin/basalt
nvidia-smi --query-gpu=name,driver_version,memory.total,power.limit --format=csv
```

Read the config path and any drop-ins shown by systemd and compare model, cache, context, sessions, prefill, reserves and port with the baseline above. Avoid publishing API keys or other credentials from configuration and environment files. Record pack checksum, engine binary hash and actual GPU/RAM expert placement from startup logs. Automatic placement may differ substantially on a 5090. `git log` identifies the checkout, not necessarily the binary already built or the code running in an existing process. The [5070 Ti benchmark](qwen4-baseline-5070ti.md) records the engine binary and revision used for that run.

## Updating the live service

An update can interrupt active requests. Check the actual unit, process, branch, remotes and local changes first, and preserve uncommitted work, packs and test history. Do not merge an experiment into fork `main` without an explicit request. Choose and verify the intended fork revision; fetching alone changes neither the checkout nor the running service. Integrate it without discarding local changes, using a fast-forward where appropriate. Avoid changing the upstream remote when updating the fork.

After selecting the revision, arrange a maintenance window and stop the service before building into the live `bin/` directory. Keep a copy of the previous binary and note the previous source revision and configuration so rollback remains possible. On this machine:

```sh
sudo systemctl stop basalt
cd /home/chris/basalt
cmake --build build -j 8
```

The build writes executables into `bin/`. Check the build succeeded and run tests appropriate to the change before restarting. Python server code is also read from the checkout, so a service restart is required for server changes as well as a new engine binary. Do not stop or replace a running service unless the update has been authorized. If the build or verification fails, restore a matching known-good source revision and binary before restarting; preserve any local work during rollback.

```sh
sudo systemctl start basalt
systemctl is-active basalt
systemctl status basalt --no-pager -l
journalctl -u basalt -n 100 --no-pager
```

Verify that the intended model loads, the service responds on port 8181, and a short request succeeds. Record the checkout revision, new binary checksum, settings and result. Preserve the existing config and model pack unless the selected update actually requires changing them. Repacking is not required solely because code was updated. If model or pack compatibility is uncertain, verify it before deployment. To reproduce the benchmark, follow [Qwen4 long benchmark](qwen4-long-benchmark.md).
