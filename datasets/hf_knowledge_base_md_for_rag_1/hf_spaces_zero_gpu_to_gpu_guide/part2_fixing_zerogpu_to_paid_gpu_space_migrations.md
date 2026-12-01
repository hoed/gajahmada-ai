# Part 2: Fixing ZeroGPU → Paid GPU Space Migrations

[Roadmap](./00_roadmap.md) · [Part 1](./part1_moving_a_hugging_face_space_from_zerogpu_to_paid_gpu.md) · [Maintenance basics appendix](./appendix_maintenance_basics_and_handling_change.md) · [AI maintenance appendix](./appendix_using_ai_to_help_maintain_hf_spaces.md) · [Symptom to cause](./appendix_symptom_to_cause.md) · [Copy-paste snippets](./appendix_copy_paste_snippets.md)

## What this guide is for

This guide starts after the move has already gone wrong.

Use it when the duplicate fails to build, starts but crashes, acts like CPU, shows CUDA-related errors, or behaves differently from the source Space.

## The first rule: classify before editing

Most migration failures fit into one of five buckets:

1. build-time failure
2. runtime failure
3. CUDA / device failure
4. storage / assets / download failure
5. platform or incident-like behavior

Do not start by editing random files. Start by deciding which bucket you are in.

## If the failure appeared after an upgrade or restart

Do not immediately assume the app logic became bad overnight.

A previously working Space can break because of:

- a fresh dependency resolution during rebuild
- a Python or SDK version mismatch
- a new runtime or base-image behavior
- ZeroGPU or hardware-specific enforcement changes
- repo-size or storage assumptions that only surfaced on rebuild

When that pattern fits, also read [Appendix: Maintenance basics and handling change](./appendix_maintenance_basics_and_handling_change.md).

## 1. Look in the right place first

Your first stop should be the right evidence source:

- build logs for install and image problems
- run logs for startup and inference problems
- hardware selection for CUDA visibility problems
- status signals and control tests for platform-wide issues
- settings for Secrets, Variables, and storage choices

## 2. Fast decision tree

If you already know the symptom, the fastest follow-up is often the matching starter pack in [Appendix: Copy-paste snippets](./appendix_copy_paste_snippets.md).

Use this short routing flow:

### A. Did the failure happen before the app became usable?
- Yes → start with **build** causes.
- No → start with **runtime** causes.

### B. Is the duplicate definitely on the intended paid GPU?
- No → fix hardware first.
- Yes → capture `ACCELERATOR`, `MEMORY`, and `torch.cuda.is_available()`.

### C. Are Secrets definitely present again in the duplicate?
- No → fix that before deeper debugging.
- Yes → continue.

### D. Does the source still work while the duplicate fails?
- Yes → suspect fresh-build differences, hardware mismatch, or missing settings.
- No → suspect source-level regressions, dependency drift, or platform behavior.

### E. Are you checking current hardware or only requested hardware?
- Only requested hardware → verify the current runtime too. A Space can still be building or waiting to switch.
- Current runtime is already correct → continue with CUDA and startup checks.

## Use the further-reading appendix as an outside-evidence index

When you want more than this guide set, do not search randomly. Open [Appendix: Further reading](./appendix_further_reading.md) and go to the section that matches your symptom.

Use it in this order:

1. read the official docs linked for that symptom
2. compare them with the matching appendix or section in this guide set
3. only then open the forum or GitHub links as reported cases

This keeps you from copying old workarounds before you confirm the current documented behavior.

## 3. Build failures

Common causes:

- dependency drift
- wrong Python version or incompatible package set
- missing system packages
- oversized repo or clone-related issues
- Docker mistakes, if it is a Docker Space
- build-time assumptions about environment variables or `/data`

A duplicate-only build failure often points to a fresh rebuild difference, not a mystery bug in the source app.

### High-value build check

Before changing application code, check whether the failure is actually from:

- a package resolver conflict
- an old `requirements.txt`
- a README YAML mismatch such as Python or SDK version
- a Docker build step that expects runtime-only resources

### Configuration failures are often `README.md` failures

If the error looks like a configuration problem instead of a Python traceback, inspect the `README.md` YAML block before touching the app.

Check these first:

- the YAML front matter is at the very top of the file
- `sdk` is correct for the Space
- `python_version` and `sdk_version` are valid for the app
- `app_file` or `app_port` matches the actual app layout

This check is cheap and catches a surprising number of “it builds but does not launch correctly” cases.

### Real-world examples

- [Duplicate-only build failure after copying a working Space](https://discuss.huggingface.co/t/how-come-i-get-build-error-just-for-duplicating-a-space-that-contained-no-errors/144309)
- [Spaces stuck in `Building` while logs look finished](https://discuss.huggingface.co/t/spaces-and-building-stuck-infra-side-issue-and-how-to-troubleshoot-further/54158)
- [All Spaces stuck in `Building` with empty logs, including minimal test apps](https://discuss.huggingface.co/t/all-my-spaces-stuck-in-building-with-empty-logs/174316)

## 4. Runtime failures

Common causes:

- missing Secrets
- bad paths
- gated model access failures
- host RAM or VRAM exhaustion
- model load exceptions
- bad startup assumptions after duplication

Before deep debugging, verify that the duplicate has the right hardware and the right Secrets.

## 5. CUDA and device failures

Common causes:

- wrong hardware
- CPU-only framework install
- model never moved to GPU
- mixed-device tensor flow
- assumptions copied from the source app without checking the new runtime

If `torch.cuda.is_available()` is false, fix that before doing anything clever.

### Real-world examples

- [ZeroGPU Space: `No CUDA GPUs are available`](https://discuss.huggingface.co/t/zerogpu-space-no-cuda-gpus-are-available/154885)
- [Does ZeroGPU not work for all Spaces? `No CUDA GPUs are available` and `ZeroGPU has not been initialized`](https://discuss.huggingface.co/t/does-zerogpu-not-work-for-all-spaces/113888)

## 6. Access, token, and API failures

Sometimes the Space boots, but API calls still fail. Common causes are:

- private or protected visibility assumptions
- missing READ token scope for private repos or Spaces
- testing `predict()` before checking `view_api()`
- client-specific behavior differences, especially with private Spaces

A practical order is:

1. confirm whether the target is public, protected, or private
2. confirm the token exists and has the needed scope
3. check `view_api()` first
4. only then test one tiny `predict()` call

If Python works but a JS client or browser-side call fails on a private Space, do not immediately blame the model. Treat it as an access-path problem until proven otherwise.

### Real-world examples

- [How to test the API of a private Space](https://discuss.huggingface.co/t/how-to-test-api-of-a-private-space/25211)
- [Private Space 404 via API, accessible when public](https://discuss.huggingface.co/t/private-space-404-via-api-accessible-when-public/88872)
- [Gradio JS client: `view_api()` works but `predict()` fails on a private Space](https://github.com/gradio-app/gradio/issues/9861)

## 7. Duplicate-only failures

When the source still works but the duplicate fails, suspect:

- dependency drift
- missing Secrets
- different hardware
- fresh environment behavior
- settings that were never re-entered
- storage choices that changed between source and target

This is common enough that it should be your default suspicion for duplicate-only regressions.

### Real-world examples

- [Working source, broken duplicate build](https://discuss.huggingface.co/t/how-come-i-get-build-error-just-for-duplicating-a-space-that-contained-no-errors/144309)
- [Duplicate workflow itself failing for multiple users](https://discuss.huggingface.co/t/no-matter-what-i-cant-duplicate-any-space/173190)

## 8. ZeroGPU leftovers that still matter

Even on paid GPU, some source apps still carry ZeroGPU-era assumptions.

That can show up as:

- duration assumptions
- awkward device entrypoints
- code written around transient GPU access
- fragile workarounds that made sense only on ZeroGPU

If the source still uses ZeroGPU-specific patterns, also read [Appendix: ZeroGPU-specific failures](./appendix_zerogpu_specific_failures.md).

## 9. Memory, disk, and asset issues

A lot of “mysterious” migration failures are actually:

- a smaller paid GPU than the source effectively depended on
- repeated downloads
- bad repo layout
- cache growth or runtime disk pressure
- using ephemeral storage as if it were durable

Read [Appendix: Storage and repo layout patterns](./appendix_storage_and_repo_layout_patterns.md) if the repo or data layout is part of the problem.

### Real-world examples

- [Repository storage limit reached (Max: 1 GB)](https://discuss.huggingface.co/t/error-repository-storage-limit-reached-max-1-gb/128910)
- [Force-push blocked by Space repo storage limit](https://discuss.huggingface.co/t/spaces-force-push-getting-repository-storage-limit-reached/130269)

## 10. Platform-side problems

Not every failure is your bug.

Suspect a platform-side problem sooner when:

- logs are empty or stop advancing
- restart, duplicate, or Factory Reboot changes behavior without a code change
- several unrelated Spaces fail the same way
- a tiny control Space behaves differently from your main Space

When that happens, capture before-and-after evidence instead of thrashing the codebase.

### Real-world examples

- [All my Spaces stuck in `Building` with empty logs](https://discuss.huggingface.co/t/all-my-spaces-stuck-in-building-with-empty-logs/174316)
- [Infra-side `Building` stuck behavior on multiple private Spaces](https://discuss.huggingface.co/t/spaces-and-building-stuck-infra-side-issue-and-how-to-troubleshoot-further/54158)
- [Error while cloning Space repository for all Spaces](https://discuss.huggingface.co/t/build-error-error-while-cloning-space-repository-for-all-spaces/79004)

## 11. Minimal reproducible example workflow

When the app is large, reduce it aggressively:

1. keep one tiny call
2. keep one model
3. remove optional UI complexity
4. pin the versions
5. re-add pieces one at a time

The goal is not elegance. The goal is to isolate the cause.

## 12. Factory Reboot and control tests

Use these deliberately:

### Restart
Good for quick retrying.

### Factory Reboot
Good when you suspect stale caches, stale requirements, or builder state.

### Tiny control Space
Good when you cannot tell whether the issue is your app or the platform.

These are evidence-gathering moves. They are not substitutes for diagnosis.

## 13. What to post when you need help

When you ask the community or another maintainer for help, include:

- Space link
- whether the issue is build or runtime
- selected hardware
- exact error text
- relevant version pins
- whether the source Space still works
- whether restart, Factory Reboot, or duplication changed the result
- whether the target is public, protected, private, or local-only

> **If you want AI help before posting publicly**
>
> Use [Appendix: Using AI to help maintain HF Spaces](./appendix_using_ai_to_help_maintain_hf_spaces.md) to turn your logs, URLs, code excerpts, and guide files into a bounded prompt before drafting a forum post or issue.

## Final triage checklist

- I know whether the failure is build or runtime.
- I confirmed the duplicate is on the intended paid GPU.
- I confirmed all required Secrets are present.
- I captured `ACCELERATOR`, `MEMORY`, and `SPACE_ID`.
- I checked CUDA visibility if relevant.
- I checked whether the chosen GPU is too small.
- I checked whether the `README.md` YAML block still matches the app.
- I verified current hardware, not just requested hardware.
- I tried the smallest meaningful control test.
- I know which evidence to hand to a human or AI helper next.
