# Part 1: Moving a Hugging Face Space from ZeroGPU to Paid GPU

[Roadmap](./00_roadmap.md) · [Part 2](./part2_fixing_zerogpu_to_paid_gpu_space_migrations.md) · [Maintenance basics appendix](./appendix_maintenance_basics_and_handling_change.md) · [AI maintenance appendix](./appendix_using_ai_to_help_maintain_hf_spaces.md) · [Copy-paste snippets](./appendix_copy_paste_snippets.md)

## What this guide is for

This guide is for people who already have a working or partly working **ZeroGPU** Space and want to move it to **paid GPU hardware** with the fewest avoidable mistakes.

It is intentionally focused on **ZeroGPU → paid GPU**, not CPU porting. CPU-only Spaces behave differently enough that they deserve a separate adaptation path.

## The short version

> **If you want a calmer mental model for future upgrades and runtime changes**
>
> Read [Appendix: Maintenance basics and handling change](./appendix_maintenance_basics_and_handling_change.md) after this guide.


The shortest safe route is:

1. Duplicate the Space.
2. Choose the paid GPU deliberately.
3. Re-enter Secrets.
4. Boot the duplicate with minimal changes.
5. Verify hardware and CUDA visibility.
6. Fix only what actually breaks.

## 1. Understand what changes

ZeroGPU is not just “free paid GPU.” It is a shared runtime with dynamic GPU allocation. Paid GPU Spaces are dedicated runtimes with their own cost, startup, and framework expectations.

That difference explains why some source Spaces migrate almost unchanged, while others need fixes around memory, dependencies, startup behavior, or device placement.

### Important compatibility note

The `@spaces.GPU` decorator can usually stay in your code during this migration.

That is often the safest beginner move because the decorator is documented as effect-free outside ZeroGPU. Remove it only if you have a clear reason, not as a reflex.

## 2. Separate the source from the target

Keep these roles separate in your head:

- **Source Space**: often a public ZeroGPU Gradio Space that already works
- **Target Space**: your duplicate, often on paid GPU, and possibly private, protected, or still local-only

This matters because the source may be inspectable from its URL, while the target may need logs, snippets, settings checks, and local diffs.

## 3. Before you duplicate anything

Check these first:

- Does the app depend on private models, private datasets, or API keys?
- Do you know roughly how much VRAM it needs?
- Does the code assume CUDA too early?
- Is the repo full of large assets that do not belong there?
- Does the source still depend on ZeroGPU-specific duration behavior?

### High-value warning

A duplicate can fail even when the source Space still works. Treat duplication as a **fresh rebuild of the same repo**, not as a frozen copy of the same runtime state.

## 4. Duplicate the Space safely

The duplicate workflow is the right place to start.

The most important practical rules are:

- public Variables may carry over
- Secrets do not carry over automatically
- the duplicate often starts on **free CPU** unless you change hardware
- if the original uses persistent storage, duplication can prompt you to choose a storage tier

### First duplication checklist

- pick the target owner and name
- confirm visibility
- set the intended paid hardware
- choose storage deliberately if prompted
- re-enter all required Secrets
- verify any public Variables

### Real-world examples

- Duplicate-only build failure example: [forum thread](https://discuss.huggingface.co/t/how-come-i-get-build-error-just-for-duplicating-a-space-that-contained-no-errors/144309).
- Infrastructure-side **Building** stall example: [forum thread](https://discuss.huggingface.co/t/spaces-and-building-stuck-infra-side-issue-and-how-to-troubleshoot-further/54158).

### Advanced but useful note

If you manage Spaces programmatically, you can also set hardware, sleep time, storage, Variables, and Secrets during creation or duplication. That is useful when you want reproducible migrations instead of clicking through the UI each time.

See [Appendix: Copy-paste snippets](./appendix_copy_paste_snippets.md) for minimal `huggingface_hub` examples.

## 5. Pick paid GPU by VRAM first

Choose by **VRAM**, then by host RAM, then by price.

A beginner rule of thumb:

- T4 for light workloads
- L4 or A10G for moderate workloads
- A100 when the source relied heavily on a large memory profile

If the tier you want is greyed out, do not assume the migration is impossible. In some cases that reflects account access rather than a code issue.

### Real-world examples

- ZeroGPU-era app shows `No CUDA GPUs are available` when assumptions leak into the wrong runtime: [forum thread](https://discuss.huggingface.co/t/does-zerogpu-not-work-for-all-spaces/113888).
- Source works on one hardware path but fails on another after a rebuild or hardware change: [forum thread](https://discuss.huggingface.co/t/help-neede-for-building-space-running-on-zero-gpu-but-fails-on-other/169483).

## 6. Handle storage the current way

Keep the Space repo small.

Use:

- the Space repo for app code and light assets
- a model repo for large reusable weights
- a dataset repo for durable outputs or app data
- `/data` only when you deliberately chose persistent storage and understand its lifecycle

Read [Appendix: Storage and repo layout patterns](./appendix_storage_and_repo_layout_patterns.md) before moving large files or relying on old storage assumptions.

### Real-world examples

- Space repo size limit example: [forum thread](https://discuss.huggingface.co/t/error-repository-storage-limit-reached-max-1-gb/128910).
- Clarification that repo limit and runtime storage are different: [forum thread](https://discuss.huggingface.co/t/1gb-storage-limit-in-spaces/170196).

## 7. First boot: do less, not more

For the first boot, resist the urge to refactor everything.

- re-enter Secrets
- confirm hardware
- boot the duplicate with minimal code changes
- read build logs before editing
- read runtime logs before editing
- run one tiny inference before a realistic one

### Tiny first-boot checklist

Confirm these facts early:

- `ACCELERATOR` matches the intended hardware
- `MEMORY` and `CPU_CORES` are plausible for that hardware
- `torch.cuda.is_available()` is `True` if the app needs CUDA
- the app starts without immediately pulling the wrong models or caches
- if you check runtime programmatically, `requested_hardware` is not lagging behind `hardware`

> **Need help packaging evidence for AI?**
>
> If the source Space is public but your migrated version is private or local-only, use [Appendix: Using AI to help maintain HF Spaces](./appendix_using_ai_to_help_maintain_hf_spaces.md) to package URLs, logs, code excerpts, and the right guide files without leaking secrets.

If you already know the symptom, the starter packs in [Appendix: Copy-paste snippets](./appendix_copy_paste_snippets.md) can save time.

## 8. The most common code changes

The most common safe changes are:

- clean device selection
- explicit `.to("cuda")` when needed
- avoiding scattered hard-coded CUDA assumptions
- lowering overly aggressive defaults when the paid GPU is smaller than the source environment
- moving heavy downloads or caches out of the repo and into a deliberate storage path

For ready-to-paste checks, use [Appendix: Copy-paste snippets](./appendix_copy_paste_snippets.md).

### Real-world examples

- ZeroGPU worker failures that changed after restart or duplicate: [forum thread](https://discuss.huggingface.co/t/zero-gpu-worker-error/166246).
- Duplicate of a previously working ZeroGPU Space starts working only after a fresh restart or duplicate: [forum thread](https://discuss.huggingface.co/t/zerogpu-worker-error-runtimeerror-in-the-flux-1-schnell-demo-widget/173376).

## 9. Fix dependencies before blaming the platform

One of the most common duplicate-only failures is **dependency drift**.

The source Space may still work because it is already built. The duplicate rebuilds in a fresh environment, so unpinned packages can resolve differently.

A conservative policy is:

- pin the main framework versions that matter
- pin Gradio if the app depends on specific behavior
- pin `python_version` or `sdk_version` when that is part of the failure pattern
- only widen versions after the paid GPU duplicate is already healthy

### Configuration drift matters too

Some migration failures are not dependency problems. They are configuration drift in `README.md`.

Check these before changing code:

- the YAML block is really at the top of `README.md`
- `sdk` matches the actual Space type
- `python_version` and `sdk_version` still match the app
- for Docker Spaces, `app_port` matches the port your container actually serves

This is especially important when the UI shows a configuration-style failure such as a missing app file, wrong SDK, or a Space that never becomes healthy after an apparently successful build.

### Real-world examples

- Configuration metadata fix example: [Space commit with YAML correction](https://huggingface.co/spaces/bravedims/AI_Avatar_Chat/commit/89db37c5bc1b255fb788eceb8248cf6d326d192d).
- Duplicate-only rebuild drift example: [forum thread](https://discuss.huggingface.co/t/how-come-i-get-build-error-just-for-duplicating-a-space-that-contained-no-errors/144309).

## 10. Verify that the port really worked

Do not stop at “the build passed.”

A useful acceptance check is:

- the Space builds
- the app starts
- the hardware badge is correct
- `ACCELERATOR` matches the target tier
- CUDA is visible in logs if relevant
- one tiny inference succeeds
- one realistic inference succeeds
- logs do not show repeated crashes or obvious memory churn
- API use works if the app is meant to be called programmatically

### Real-world examples

- Private Space API mismatch example where `view_api()` works but client prediction fails: [GitHub issue](https://github.com/gradio-app/gradio/issues/9861).
- Basic private Space API testing discussion: [forum thread](https://discuss.huggingface.co/t/how-to-test-api-of-a-private-space/25211).

## 11. Cost and operations after the move

A working migration is not really finished until you check:

- whether the Space should sleep when unused
- whether it should be paused between sessions
- whether replicas matter for your use case
- whether persistent storage cost is still justified if you enabled it

### Real-world examples

- Spaces can get stuck in **Building** or fail with empty logs even when the repo looks fine: [forum thread](https://discuss.huggingface.co/t/all-my-spaces-stuck-in-building-with-empty-logs/174316).
- A single Space can also get trapped in a long build state with little or no useful output: [forum thread](https://discuss.huggingface.co/t/space-is-stuck-for-hours-in-build-state/145005).

## 12. When not to keep debugging in place

Stop making random edits and switch to a cleaner workflow when:

- restart, duplicate, or Factory Reboot changes behavior with no code change
- the source works but every fresh duplicate fails during rebuild
- logs are empty or look platform-side
- you cannot tell whether the issue is build, runtime, or access-related

That is the point to move to [Part 2](./part2_fixing_zerogpu_to_paid_gpu_space_migrations.md), reduce the problem, and package better evidence.

## Final checklist

- The duplicate is on the intended paid GPU tier.
- All required Secrets are present.
- Any required Variables are correct.
- CUDA is visible if the app uses PyTorch directly.
- The model is actually using the GPU.
- The chosen hardware matches the app’s memory needs.
- The repo is not being used as general storage.
- Sleep, pause, and billing settings match how the Space will be used.
- The `README.md` YAML block still matches the actual runtime setup.
