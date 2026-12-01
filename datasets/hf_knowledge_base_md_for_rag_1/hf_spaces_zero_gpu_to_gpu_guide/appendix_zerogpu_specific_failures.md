# Appendix: ZeroGPU-specific Failures

[Roadmap](./00_roadmap.md) · [Part 2](./part2_fixing_zerogpu_to_paid_gpu_space_migrations.md) · [Symptom to cause](./appendix_symptom_to_cause.md) · [Maintenance basics appendix](./appendix_maintenance_basics_and_handling_change.md)

## What belongs here

This appendix is only for failures that are especially tied to **ZeroGPU semantics**, not general paid-GPU issues.

Use it when the source Space is still on ZeroGPU, or when a migration keeps failing because the original app was built around ZeroGPU-specific rules.

## ZeroGPU facts that affect debugging

- ZeroGPU is a shared runtime, not a dedicated paid GPU.
- ZeroGPU currently uses H200-backed allocations.
- the default `@spaces.GPU` size is `large`
- `xlarge` requests a larger H200-backed allocation and uses more quota
- `@spaces.GPU` duration settings affect queueing and execution behavior
- the decorator is documented as effect-free outside ZeroGPU
- ZeroGPU is designed for Gradio Spaces, not as a general dedicated-GPU replacement

## A practical ZeroGPU mental model

A ZeroGPU app is easiest to debug when you assume these rules:

1. GPU access is **scheduled**, not continuously attached.
2. CUDA work should start inside the managed GPU path, not as a casual side effect at import time.
3. quota, queue, and scheduler behavior are part of normal debugging, not weird edge cases.
4. a problem can be real even when the same code worked last week.

That last point matters. ZeroGPU is a managed runtime, so platform-side changes can expose assumptions that used to go unnoticed.

## Common ZeroGPU-specific failures

| Symptom | What it often means | First move | Real-world examples |
|---|---|---|---|
| `Zero GPU Worker Error` | The job reached the worker, then crashed, aborted, or hit a dependency/runtime mismatch. | Re-run with pinned versions and inspect the runtime traceback, not only the UI message. | [Zero GPU Worker Error](https://discuss.huggingface.co/t/zero-gpu-worker-error/166246) · [FLUX widget worker error that often clears after restart or duplicate](https://discuss.huggingface.co/t/zerogpu-worker-error-runtimeerror-in-the-flux-1-schnell-demo-widget/173376) |
| `No CUDA GPUs are available` on ZeroGPU | The GPU was not actually ready for that code path, or the runtime was in a bad state. | Confirm the hardware is really ZeroGPU, then run the smallest `@spaces.GPU` smoke test. | [ZeroGPU Space: `No CUDA GPUs are available`](https://discuss.huggingface.co/t/zerogpu-space-no-cuda-gpus-are-available/154885) · [Does ZeroGPU not work for all Spaces?](https://discuss.huggingface.co/t/does-zerogpu-not-work-for-all-spaces/113888) |
| `illegal duration` | The requested GPU duration is longer than ZeroGPU currently allows. | Lower the requested duration or make the duration dynamic and closer to the real task size. | [ZeroGPU illegal duration](https://discuss.huggingface.co/t/zerogpu-illegal-duration-the-requested-gpu-duration-300s-is-larger-than-the-maximum-allowed/140849) · [Usage quota exceeded / requested duration too large](https://discuss.huggingface.co/t/usage-quota-exceeded/106619) |
| `CUDA must not be initialized in the main process` | CUDA was touched too early in a stateless GPU environment. | Move CUDA initialization, model-to-device calls, and similar code into the managed GPU path. | [ZeroGPU Explorers: HF-wide renovation discussion with reproducible crash](https://huggingface.co/spaces/zero-gpu-explorers/README/discussions/104) |
| `ZeroGPU has not been initialized` | ZeroGPU runtime state is missing, stale, or the app path is not entering the managed GPU route correctly. | Confirm hardware and `@spaces.GPU` usage first, then retry with a tiny control app. | [ZeroGPU has not been initialized after disabling Dev Mode](https://discuss.huggingface.co/t/zerogpu-has-not-been-initialized-error-after-disabling-dev-mode/91994) · [Related user report in a duplicated Space](https://discuss.huggingface.co/t/does-zerogpu-not-work-for-all-spaces/113888) |
| quota or retry-later errors | The issue is quota or queue state, not model logic. | Read the exact quota message before changing code. | [Usage quota exceeded](https://discuss.huggingface.co/t/usage-quota-exceeded/106619) · [Quota issue on PRO account](https://discuss.huggingface.co/t/issue-with-zerogpu-quota-on-hugging-face-pro-account/154576) |
| works on CPU, fails only on ZeroGPU | This is probably ZeroGPU-specific, not a general Python bug. | Keep the same tiny repro and compare CPU vs ZeroGPU behavior line by line. | [Error while initializing ZeroGPU](https://discuss.huggingface.co/t/error-while-initializing-zerogpu/158578) · [ZeroGPU worker error thread](https://discuss.huggingface.co/t/zero-gpu-worker-error/166246) |
| restart or duplicate changes the result without a code change | Strong platform-state or dependency-resolution suspicion. | Capture evidence before editing code, then try a minimal control Space. | [If your Space stops working after restarting](https://huggingface.co/posts/John6666/369491746519704) · [ZeroGPU worker error page 2](https://discuss.huggingface.co/t/zero-gpu-worker-error/166246?page=2) |
| 500s on multiple “outside” ZeroGPU Spaces at once | A browser, cache, or platform-side incident may be involved. | Check whether other users report the same thing before rewriting the app. | [ZeroGPU Explorers: 500 internal error on outside Spaces](https://huggingface.co/spaces/zero-gpu-explorers/README/discussions/123) |

## A debugging order that saves time

Use this order for ZeroGPU work:

### 1. Confirm you are really on ZeroGPU
Check the Space settings and stop guessing. A surprising number of “ZeroGPU bugs” are really CPU or paid-GPU misreads.

### 2. Separate scheduler problems from code problems
Questions to ask:

- Is this a quota error?
- Is this a queue or wake-up delay?
- Did the runtime actually attach a GPU to the call path?
- Does a tiny `@spaces.GPU` smoke test fail too?

### 3. Separate import-time CUDA from managed GPU execution
If CUDA is touched before the managed GPU path runs, fix that first. Do not debug model logic before fixing this layer.

### 4. Compare CPU and ZeroGPU with the same tiny repro
If the repro fails on both, it is probably not ZeroGPU-specific.

If it fails only on ZeroGPU, keep the repro tiny and continue from there.

### 5. Check version drift before large code edits
ZeroGPU problems often get worse when:

- old Torch builds no longer fit the current hardware expectations
- Gradio and `spaces` are too old for the current runtime behavior
- support libraries such as `huggingface_hub` or `pydantic` shifted under the app

## Patterns that often break after runtime changes

These are not universal rules, but they are common traps:

### Import-time GPU setup
Examples:

- `torch.cuda.is_available()` used as startup logic
- `model.to("cuda")` at import time
- loading a CUDA-backed pipeline before the event path enters `@spaces.GPU`

### Over-long duration assumptions
Examples:

- hard-coding a generous duration for every request
- assuming a longer request is always safer
- forgetting that shorter, more realistic durations improve queue behavior

### Hidden dependency drift
Examples:

- an unpinned app that suddenly fails after restart
- a working duplicate that stops working after rebuild
- a forum workaround that turns out to be version pinning, not app logic repair

### Confusing “temporary fix” with “root cause fixed”
If restart or duplicate makes the Space work again, that can be useful evidence. It is not proof that your app is clean.

## No-panic checks for ZeroGPU incidents

When a ZeroGPU app suddenly breaks:

1. capture the exact error text
2. note whether it is build, runtime, quota, or queue related
3. try one tiny control test
4. compare CPU and ZeroGPU on the same minimal path when possible
5. search for matching reports in the same time window
6. only then change code or pins

## When moving from ZeroGPU to paid GPU

Do not assume all ZeroGPU behavior disappears when you switch hardware.

Source apps often carry ZeroGPU-era assumptions such as:

- `@spaces.GPU` wrappers designed around queueing
- code arranged to avoid import-time CUDA
- duration hacks or workaround code
- dependency choices that were made only to survive ZeroGPU behavior

Some of those assumptions remain harmless on paid GPU. Some become noise. Some hide the real migration problem.

If the paid duplicate fails, ask:

- is the app still shaped around ZeroGPU quirks?
- did the duplicate lose a setting, Secret, or hardware choice?
- did the fresh rebuild expose dependency drift that the source runtime had not yet seen?

## Related files in this guide set

- Open [Part 2](./part2_fixing_zerogpu_to_paid_gpu_space_migrations.md) for the main migration troubleshooting path.
- Open [Appendix: Symptom to cause](./appendix_symptom_to_cause.md) for a faster symptom-first lookup.
- Open [Appendix: Maintenance basics and handling change](./appendix_maintenance_basics_and_handling_change.md) when the failure started after a restart, un-pause, or unexplained environment shift.
