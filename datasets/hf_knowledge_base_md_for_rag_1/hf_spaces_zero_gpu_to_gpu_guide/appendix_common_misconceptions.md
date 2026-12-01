# Appendix: Common Misconceptions

[Roadmap](./00_roadmap.md) · [Part 1](./part1_moving_a_hugging_face_space_from_zerogpu_to_paid_gpu.md) · [Part 2](./part2_fixing_zerogpu_to_paid_gpu_space_migrations.md) · [Maintenance basics appendix](./appendix_maintenance_basics_and_handling_change.md)

## Misconception 1

**“Any paid GPU is automatically stronger than ZeroGPU.”**

Not necessarily. A smaller paid tier can have much less VRAM than the source workload effectively depended on.

## Misconception 2

**“If the source works, the duplicate should work too.”**

A duplicate is a fresh rebuild in a fresh environment. That is exactly where dependency drift and missing Secrets show up.

## Misconception 3

**“Restart and duplicate are basically the same thing.”**

They are not. Restart often keeps the same built environment. Duplicate usually forces a fresh rebuild under a new target setup.

## Misconception 4

**“Secrets will carry over automatically.”**

Do not assume that. Check them explicitly.

## Misconception 5

**“Variables and Secrets are basically the same thing.”**

No. Public Variables are meant for non-sensitive values and can be auto-populated in duplicates. Secrets are private and must be re-entered.

## Misconception 6

**“A private or protected target can be debugged from the URL alone.”**

No. URL-first help works best for public sources. Private, protected, and local-only targets usually need attachments, pasted logs, or authenticated access.

## Misconception 7

**“AI can see my local unpublished patch if it has the repo URL.”**

No. If it is not public or not attached, AI does not reliably have it.

## Misconception 8

**“The first slow request means the migration failed.”**

Not always. Cold downloads, warm-up, and cache misses can make the first request much slower than later ones.

## Misconception 9

**“A duplicate is an exact clone of the original runtime.”**

No. It is a new repo instance with its own hardware choice, settings, rebuild path, caches, and failure surface.

## Misconception 10

**“`/data` is always there and always usable the same way.”**

No. Durable `/data` behavior depends on persistent storage. In Docker workflows, `/data` is a runtime concept, not a build-step guarantee.

## Misconception 11

**“Factory Reboot is a magic fix.”**

No. It can help with stale build state or caches, but it does not fix bad dependencies, missing Secrets, wrong hardware, or broken code logic.

## Misconception 12

**“Dev Mode is the normal baseline workflow for everyone.”**

No. It is useful, but it is not the baseline assumption for all paid-GPU users or all debugging situations.

## Misconception 13

**“If `torch.cuda.is_available()` is false, the model code is the first thing to rewrite.”**

Usually not. First confirm hardware selection, package install, and runtime visibility.

## Misconception 14

**“Putting weights in the Space repo is the simplest safe default.”**

Usually not. Large repos make duplication, rebuilds, and debugging harder.

## Misconception 15

**“If I requested a paid GPU, I am already running on it.”**

Not always. Requested hardware and current hardware can differ while the Space is still rebuilding or waiting to switch.

## Misconception 16

**“If the build succeeded, `README.md` configuration cannot be the problem.”**

Not true. A Space can still fail to launch correctly because the YAML block is wrong, misplaced, or no longer matches the app.

## Misconception 17

**“Private Space API access behaves the same in every client.”**

Not always. Test the access path itself first, especially if `view_api()` works but `predict()` fails or if Python works while browser-side or JS calls fail.

## Misconception 18

**“Docker Variables and Docker Secrets work the same way at build time.”**

No. Build-time Variables and build-time Secrets use different mechanisms in Docker Spaces. Runtime access is different again.

## Misconception 19

**“Nothing changed in my repo, so this cannot be a version or runtime problem.”**

Not true. Rebuilds, restarts, hardware switches, and platform-side updates can expose dependency or runtime drift even when your app code did not change.

## Misconception 20

**“Upgrading Python and several core libraries at the same time saves time.”**

Usually it saves time only when everything works. When something breaks, it hides the cause. One upgrade axis at a time is much easier to debug.

## Misconception 21

**“Latest is always the safest choice for production-like Spaces.”**

Not always. Newer can be better, but known-good pins are often safer until you have tested the newer stack on your exact app.

## Misconception 22

**“If a major library release happened, I should rewrite the whole app.”**

Usually not. Start with the migration guide, find the few removed or renamed APIs your app actually uses, and patch those first.

## Examples of these misconceptions in the wild

- Duplicate does not mean identical runtime: [duplicate-only build failure](https://discuss.huggingface.co/t/how-come-i-get-build-error-just-for-duplicating-a-space-that-contained-no-errors/144309)
- Requested hardware is not always current hardware yet: [manage your Space runtime and check `requested_hardware`](https://huggingface.co/docs/huggingface_hub/en/guides/manage-spaces)
- Private Space API behavior differs by client path: [Gradio JS client predict failure on private Space](https://github.com/gradio-app/gradio/issues/9861)
- Storage repo limit and runtime disk are different problems: [repository storage limit reached](https://discuss.huggingface.co/t/error-repository-storage-limit-reached-max-1-gb/128910)
- Platform-side runtime shifts can break working Spaces after restart: [If your Space stops working after restarting](https://huggingface.co/posts/John6666/369491746519704)
