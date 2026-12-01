# Appendix: Symptom to Cause

[Roadmap](./00_roadmap.md) · [Part 2](./part2_fixing_zerogpu_to_paid_gpu_space_migrations.md) · [ZeroGPU-specific failures](./appendix_zerogpu_specific_failures.md) · [Copy-paste snippets](./appendix_copy_paste_snippets.md)

## How to use this appendix

Use this file when you already have a visible symptom and need the **smallest useful next step**.

Do not try to explain everything at once. For each symptom:
1. confirm whether it is mainly a **build**, **runtime**, **access**, or **platform-state** problem
2. collect the small evidence listed here
3. make one small change
4. retest

If two or more symptoms seem to fit, start with the one that requires the **least code change**.

## Quick lookup table

| Symptom | Likely cause | First move | Useful evidence | Real-world examples | Next read |
|---|---|---|---|---|---|
| Build fails during `pip install` | dependency drift, unsupported version combination, missing wheel | pin or simplify the first failing package set before touching application code | failing package name, Python version, full build log | [Build error for an unchanged Space](https://discuss.huggingface.co/t/build-error-for-spaces-model/52882) · [Duplicate-only build error](https://discuss.huggingface.co/t/how-come-i-get-build-error-just-for-duplicating-a-space-that-contained-no-errors/144309) | [Part 2](./part2_fixing_zerogpu_to_paid_gpu_space_migrations.md) |
| Build fails only in the duplicate | fresh rebuild difference, missing setting, missing Secret, builder-side issue | compare duplicate settings, then try a controlled reboot path | duplicate settings, build log, whether source still works | [Duplicate-only build error](https://discuss.huggingface.co/t/how-come-i-get-build-error-just-for-duplicating-a-space-that-contained-no-errors/144309) · [DreamBooth duplicate build error](https://discuss.huggingface.co/t/duplicated-dreambooth-space-build-error/102752) | [Part 2](./part2_fixing_zerogpu_to_paid_gpu_space_migrations.md) |
| Build never gets past `Building` or stays there for a long time | queued infra state, stuck builder, broken build step, large downloads at startup | decide whether it is truly building or only stuck, then compare timestamps and try a tiny control Space | build timestamps, last visible log line, whether other Spaces show the same symptom | [Infra-side "Building" stuck](https://discuss.huggingface.co/t/spaces-and-building-stuck-infra-side-issue-and-how-to-troubleshoot-further/54158) · [Space stuck for hours in build state](https://discuss.huggingface.co/t/space-is-stuck-for-hours-in-build-state/145005) | [Further reading](./appendix_further_reading.md) |
| Worked before restart, un-pause, or hardware switch, then failed with the same repo | fresh rebuild drift, base-image change, dependency re-resolution, platform-side runtime change | compare the last known-good state with the rebuilt state before changing app logic | last known-good commit, old vs new versions, restart timing, whether others report it too | [ZeroGPU worker error after rebuild](https://discuss.huggingface.co/t/zero-gpu-worker-error/166246) · [Space stuck at starting after restart](https://discuss.huggingface.co/t/space-is-stuck-at-starting-status-hugging-face/92854) | [Maintenance basics appendix](./appendix_maintenance_basics_and_handling_change.md) |
| Space shows **Configuration error** before normal startup | broken `README.md` YAML, unsupported SDK combination, invalid config fields | read the `README.md` front matter before editing app code | full YAML front matter, SDK type, Python version, exact UI message | [Configuration error help](https://discuss.huggingface.co/t/configuration-error-help/25808) · ["Static SDK is not supported"](https://discuss.huggingface.co/t/hf-space-static-sdk-is-not-supported/173178) | [Part 2](./part2_fixing_zerogpu_to_paid_gpu_space_migrations.md) |
| Runtime starts then crashes immediately | missing Secret, bad path, gated model access, startup exception | inspect run logs before changing dependencies | startup traceback, missing file path, auth message | [503 on restart with Docker Space](https://discuss.huggingface.co/t/spaces-docker-build-pauses-and-503-error-on-restart/171149) · [Paused then 503 on restart](https://discuss.huggingface.co/t/my-space-was-paused-and-503-when-restart/171474) | [Part 2](./part2_fixing_zerogpu_to_paid_gpu_space_migrations.md) |
| Runtime changed after a library upgrade and now API or schema errors appear | dependency drift, client/server version mismatch, changed validation behavior | restore the last known-good pin set, then re-upgrade one package at a time | old vs new package versions, exact schema or client error, whether UI still works | [Gradio schema bug](https://github.com/gradio-app/gradio/issues/9278) · [Spaces loading another Space broke after version shift](https://github.com/gradio-app/gradio/issues/6476) | [Maintenance basics appendix](./appendix_maintenance_basics_and_handling_change.md) |
| `torch.cuda.is_available()` is `False` | wrong hardware, CPU-only install, runtime mismatch, GPU not exposed yet | confirm actual hardware and install state first | `ACCELERATOR`, torch version, install log, runtime badge | [ZeroGPU shows no CUDA GPUs](https://discuss.huggingface.co/t/does-zerogpu-not-work-for-all-spaces/113888) · [Runs on ZeroGPU but fails on paid GPU](https://discuss.huggingface.co/t/help-neede-for-building-space-running-on-zero-gpu-but-fails-on-other/169483) | [Part 2](./part2_fixing_zerogpu_to_paid_gpu_space_migrations.md) |
| `ACCELERATOR` or runtime hardware does not match what you selected | requested hardware has not been applied yet, hardware request failed, you are reading the wrong signal | check both requested and current hardware before deeper debugging | hardware badge, runtime API output, recent settings change time | [Building/starting states overlap with scheduling](https://discuss.huggingface.co/t/im-new-here-i-created-a-space-but-it-just-stays-on-building-even-new-spaces-arent-loading/173864) · [Stuck on Starting after restart](https://discuss.huggingface.co/t/hf-space-stuck-at-starting/170911) | [Part 1](./part1_moving_a_hugging_face_space_from_zerogpu_to_paid_gpu.md) |
| `Expected all tensors to be on the same device` | mixed device handling in code | move model, inputs, and generated tensors consistently | stack trace, `.to(device)` handling, pipeline placement code | [ZeroGPU rebuild thread with mixed runtime drift](https://discuss.huggingface.co/t/zero-gpu-worker-error/166246) | [Part 2](./part2_fixing_zerogpu_to_paid_gpu_space_migrations.md) |
| `No CUDA GPUs are available` | wrong runtime, transient ZeroGPU issue, no visible GPU, stale runtime state | check hardware, compare with a tiny control test, then retry deliberately | exact error, CUDA checks, whether source still works | [ZeroGPU reports no CUDA GPUs](https://discuss.huggingface.co/t/does-zerogpu-not-work-for-all-spaces/113888) · [ZeroGPU startup decorator confusion](https://discuss.huggingface.co/t/fast-api-zero-gpu-problem/159053) | [ZeroGPU-specific failures](./appendix_zerogpu_specific_failures.md) |
| `CUDA out of memory` or immediate OOM | GPU VRAM too small, model too large, batch too large, duplicate lost a memory-saving setting | reduce memory pressure before changing architecture | VRAM size, model size, batch size, dtype, first failing step | [OOM after restart/build debugging guide](https://discuss.huggingface.co/t/ritical-failures-autotrain-space-stuck-on-building-or-crashing/171052) · [General CUDA OOM discussion](https://discuss.huggingface.co/t/cuda-out-of-memory-when-using-trainer-with-compute-metrics/2941) | [Part 2](./part2_fixing_zerogpu_to_paid_gpu_space_migrations.md) |
| `illegal duration` | ZeroGPU request duration exceeds current allowance | shorten the workload or move the workload off ZeroGPU assumptions | requested duration, task size, account tier, decorator usage | [ZeroGPU worker error thread](https://discuss.huggingface.co/t/zero-gpu-worker-error/166246) · [Quota and duration confusion](https://discuss.huggingface.co/t/what-is-the-quota-on-zerogpu-for-pro-users/94203) | [ZeroGPU-specific failures](./appendix_zerogpu_specific_failures.md) |
| Original works, duplicate fails | fresh rebuild, dependency drift, missing Secrets, different hardware, storage mismatch | compare requirements, hardware, storage, and settings line by line | source vs duplicate versions, Secrets checklist, storage choice | [Duplicate-only build error](https://discuss.huggingface.co/t/how-come-i-get-build-error-just-for-duplicating-a-space-that-contained-no-errors/144309) · [ZeroGPU duplicate rebuild drift](https://discuss.huggingface.co/t/zero-gpu-worker-error/166246) | [Part 2](./part2_fixing_zerogpu_to_paid_gpu_space_migrations.md) |
| First request is extremely slow but later requests are normal | cold start, model download, cache miss, warm-up work | separate first-run cost from steady-state failure | first and second request timings, download logs, cache location | [Starting/build overlap explained](https://discuss.huggingface.co/t/im-new-here-i-created-a-space-but-it-just-stays-on-building-even-new-spaces-arent-loading/173864) · [Persistent `/data` usage questions](https://discuss.huggingface.co/t/using-persistent-storage-on-hf-spaces/114926) | [Storage and repo layout](./appendix_storage_and_repo_layout_patterns.md) |
| Every request is slow, not just the first one | GPU too small, queue pressure, CPU fallback, unnecessary data transfers | confirm the app is truly using GPU and profile one request path | per-step timings, queue behavior, device placement, model load path | [Runs on ZeroGPU but not well elsewhere](https://discuss.huggingface.co/t/help-neede-for-building-space-running-on-zero-gpu-but-fails-on-other/169483) · [Starting/scheduling confusion](https://discuss.huggingface.co/t/space-is-building-permanently/99740) | [Part 2](./part2_fixing_zerogpu_to_paid_gpu_space_migrations.md) |
| Paid GPU feels weaker than ZeroGPU | VRAM mismatch, different GPU class, different software stack | compare source runtime expectations and target GPU size | source behavior, target tier, memory usage, dtype | [Runs on ZeroGPU but fails on L4](https://discuss.huggingface.co/t/help-neede-for-building-space-running-on-zero-gpu-but-fails-on-other/169483) · [Quota/runtime expectations differ on ZeroGPU](https://discuss.huggingface.co/t/what-is-the-quota-on-zerogpu-for-pro-users/94203) | [Part 1](./part1_moving_a_hugging_face_space_from_zerogpu_to_paid_gpu.md) |
| 401 or 403 when loading a model, dataset, or API | missing token, missing READ scope, gated access, wrong visibility assumption | verify auth setup without pasting secrets | exact error, repo visibility, token scope, where the token is read | [How to test a private Space API](https://discuss.huggingface.co/t/how-to-test-api-of-a-private-space/25211) · [Private Space JS client issue](https://github.com/gradio-app/gradio/issues/9861) | [Using AI appendix](./appendix_using_ai_to_help_maintain_hf_spaces.md) |
| `view_api()` works but prediction fails | endpoint mismatch, client-side bug, auth path problem, queue/protocol difference | test the same endpoint with the Python client before changing server code | `view_api()` output, endpoint name, Python client result, JS client result | [Private Space: `view_api()` works, `predict()` fails](https://github.com/gradio-app/gradio/issues/9861) · [JS client issue with file/image payloads](https://github.com/gradio-app/gradio/issues/8402) | [Further reading](./appendix_further_reading.md) |
| Public source Space works from URL, but your private target cannot be debugged the same way | visibility difference, code and logs are not equally inspectable | switch from URL-first to attachment-first debugging | target visibility, redacted logs, key code excerpts, hardware info | [How to test a private Space API](https://discuss.huggingface.co/t/how-to-test-api-of-a-private-space/25211) | [Using AI appendix](./appendix_using_ai_to_help_maintain_hf_spaces.md) |
| Build expects an env var but it is missing | build-time vs runtime env mismatch, wrong Space SDK assumption | confirm where the variable exists in your Space type | build logs, Dockerfile step, runtime env check | ["Static SDK is not supported" and config confusion](https://discuss.huggingface.co/t/hf-space-static-sdk-is-not-supported/173178) · [Configuration error help](https://discuss.huggingface.co/t/configuration-error-help/25808) | [Storage and repo layout](./appendix_storage_and_repo_layout_patterns.md) |
| Secret exists in the source but not in the duplicate | duplication does not copy Secrets | re-add the Secret before changing code | duplicate settings, startup error, auth failures | [Duplicate-only build error](https://discuss.huggingface.co/t/how-come-i-get-build-error-just-for-duplicating-a-space-that-contained-no-errors/144309) · [How to test a private Space API](https://discuss.huggingface.co/t/how-to-test-api-of-a-private-space/25211) | [Part 1](./part1_moving_a_hugging_face_space_from_zerogpu_to_paid_gpu.md) |
| `/data` path fails or is empty | persistent storage not enabled, wrong assumption about mount timing, build-time misuse | verify storage choice and runtime mount first | storage setting, runtime `ls /data`, Dockerfile usage | [Accessing `/data` in persistent storage](https://discuss.huggingface.co/t/accessing-data-folder-of-persistent-storage/46681) · [Using persistent storage on Spaces](https://discuss.huggingface.co/t/using-persistent-storage-on-hf-spaces/114926) | [Storage and repo layout](./appendix_storage_and_repo_layout_patterns.md) |
| App works in runtime but fails during image build when using a secret or path | build-time vs runtime separation, Docker secret handling confusion | inspect the Docker build step and stop assuming runtime state exists there | failing Dockerfile step, use of `ARG`, use of secret mounts, any `/data` access in build | [Docker build pauses and restart 503](https://discuss.huggingface.co/t/spaces-docker-build-pauses-and-503-error-on-restart/171149) · [Configuration or startup confusion thread](https://discuss.huggingface.co/t/hf-space-static-sdk-is-not-supported/173178) | [Storage and repo layout](./appendix_storage_and_repo_layout_patterns.md) |
| Stuck on `Scheduling Space` or long wake-up | hardware availability, queue pressure, sleep/wake delay, ZeroGPU contention | distinguish scheduling delay from application crash | wake-up time, sleep setting, whether logs ever start, whether retries help | [Starting/build overlap explained](https://discuss.huggingface.co/t/im-new-here-i-created-a-space-but-it-just-stays-on-building-even-new-spaces-arent-loading/173864) · [Space is building permanently](https://discuss.huggingface.co/t/space-is-building-permanently/99740) | [ZeroGPU-specific failures](./appendix_zerogpu_specific_failures.md) |
| `Usage quota exceeded` or similar GPU quota message | ZeroGPU usage limit or account-side quota state | confirm the message is quota-related before changing code | exact quota message, requested duration, sign-in state, account tier | [Usage quota exceeded](https://discuss.huggingface.co/t/usage-quota-exceeded/106619) · [Quota issue on PRO account](https://discuss.huggingface.co/t/issue-with-zerogpu-quota-on-hugging-face-pro-account/154576) | [ZeroGPU-specific failures](./appendix_zerogpu_specific_failures.md) |
| DNS or outbound network errors appear suddenly | transient platform/network issue, upstream outage, hostname resolution issue | verify whether the failure reproduces across retries and across Spaces | exact hostname, timestamp, whether public internet calls fail broadly | [Persistent DNS resolution errors](https://discuss.huggingface.co/t/persistent-dns-resolution-errors/153827/15) · [Related 404/DNS report](https://discuss.huggingface.co/t/404-error-for-models/154282) | [Further reading](./appendix_further_reading.md) |
| Logs are empty or behavior changes after restart, duplicate, or Factory Reboot | platform-side issue, queue issue, stale builder state, non-deterministic runtime state | capture timestamps and try a control Space before large edits | before/after behavior, timestamps, other community reports | [Error while cloning repository for all Spaces](https://discuss.huggingface.co/t/build-error-error-while-cloning-space-repository-for-all-spaces/79004) · [Stuck on building with empty or unhelpful logs](https://discuss.huggingface.co/t/spaces-and-building-stuck-infra-side-issue-and-how-to-troubleshoot-further/54158) | [Further reading](./appendix_further_reading.md) |
| Works after restart or duplicate with no code change | transient runtime state, stale cache, scheduler issue, builder issue | capture evidence before you trust the fix | timestamps, before/after logs, whether it recurs | [ZeroGPU worker error changed after restart/duplicate](https://discuss.huggingface.co/t/zero-gpu-worker-error/166246) · [Page 2 follow-up with same pattern](https://discuss.huggingface.co/t/zero-gpu-worker-error/166246?page=2) | [Further reading](./appendix_further_reading.md) |

### Reading the example links safely

Treat each forum thread or GitHub issue as a **reported case**, not as a guaranteed diagnosis. Use the example links to recognize patterns, not to copy fixes blindly. Start from the official docs and your own logs first, then use the example links to check whether other users saw a similar failure mode.


## Quick triage flow

### 1. Does it fail before the app is usable?
- Yes → start with **build** or **configuration** causes.
- No → start with **runtime** or **access** causes.

### 2. Is the Space definitely on the intended hardware right now?
- No or unclear → confirm both the requested hardware and the actual runtime hardware.
- Yes → check CUDA visibility next.

### 3. Are required Secrets definitely present again in the duplicate?
- No → fix that before deeper debugging.
- Yes → continue.

### 4. Does `torch.cuda.is_available()` return `True`?
- No → suspect hardware, wheel, runtime state, or pending hardware change.
- Yes → suspect memory, model placement, endpoint behavior, or app logic.

### 5. Does the original source still work while the duplicate fails?
- Yes → suspect fresh-build differences, duplicate settings, or storage and auth differences.
- No → suspect a wider problem in source code, dependencies, or platform state.

### 6. Does restart, duplicate, or Factory Reboot change the symptom without a code change?
- Yes → raise platform-state suspicion and collect evidence before editing more code.
- No → keep debugging locally within your app or dependency set.

## Symptom clusters that save time

### Build and configuration cluster
Use this cluster first when the app never becomes usable.

Common signals:
- `pip install` failures
- unsupported SDK or configuration messages
- `Building` never finishes
- image build failures in Docker Spaces

Best first evidence:
- full build log
- `README.md` YAML front matter
- Python version
- exact first failing dependency or Docker step

### Runtime and GPU cluster
Use this when the app boots but predictions fail or performance is wrong.

Common signals:
- `torch.cuda.is_available()` is `False`
- `No CUDA GPUs are available`
- OOM
- device mismatch
- requests are much slower than expected

Best first evidence:
- hardware badge
- `ACCELERATOR`
- VRAM info
- torch and CUDA versions
- the smallest failing input

### Access and visibility cluster
Use this when the Space itself seems alive but models, endpoints, or clients fail.

Common signals:
- 401 or 403
- private Space API calls fail
- `view_api()` works but `predict()` does not
- source Space can be inspected from the web, target cannot

Best first evidence:
- target visibility
- token scope
- whether the same call works with the Python client
- exact endpoint name and payload

### Platform-state cluster
Use this when behavior looks random or changes without code edits.

Common signals:
- restart or duplicate changes behavior
- logs are empty
- multiple unrelated Spaces fail similarly
- DNS or scheduling issues appear suddenly

Best first evidence:
- timestamps
- whether a tiny control Space behaves the same way
- community reports in the same time window
- before/after screenshots or copied status text

## Minimal evidence pack by symptom family

### For build and configuration symptoms
Collect:
- the first failing log block
- your `README.md` YAML front matter
- `requirements.txt` or `Dockerfile`
- whether the source Space still builds

### For runtime and GPU symptoms
Collect:
- runtime logs
- `ACCELERATOR`
- `torch.cuda.is_available()`
- VRAM or memory info
- the smallest input that still fails

### For access and visibility symptoms
Collect:
- exact 401, 403, 404, or client error text
- Space visibility
- whether the resource is gated or private
- whether the Python client works
- confirmation that secrets are set, without pasting values

### For platform-state symptoms
Collect:
- UTC or local timestamps
- whether restart, duplicate, or Factory Reboot changes behavior
- whether a tiny control Space works
- links to matching community reports if you find them

## When to stop editing and escalate

Stop changing code and prepare a forum post or issue draft when one or more of these are true:
- you can reproduce the same symptom in a tiny control Space
- restart or duplicate changes behavior without a code change
- logs are empty or inconsistent
- you have already confirmed hardware, Secrets, and basic config
- other users report the same symptom in the same time window

At that point, switch to [Appendix: Copy-paste snippets](./appendix_copy_paste_snippets.md) and use the ready-made forum, issue, or AI handoff templates.
