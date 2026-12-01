# Appendix: Maintenance Basics and Handling Change

[Roadmap](./00_roadmap.md) · [Part 1](./part1_moving_a_hugging_face_space_from_zerogpu_to_paid_gpu.md) · [Part 2](./part2_fixing_zerogpu_to_paid_gpu_space_migrations.md) · [Common misconceptions](./appendix_common_misconceptions.md) · [Copy-paste snippets](./appendix_copy_paste_snippets.md) · [Further reading](./appendix_further_reading.md)

## What this appendix is for

This appendix is for beginners who want a calmer mental model for maintaining Hugging Face Spaces over time.

A lot of Space breakage feels scary because it looks random. In practice, most problems come from a small number of change types:

- your repo changed
- a dependency changed
- Python changed
- the Space runtime or base image changed
- ZeroGPU or hardware behavior changed
- storage or repo size assumptions stopped being true

The goal is not to stop all breakage.

The goal is to make breakage easier to classify, easier to test, and easier to recover from.

## 1. A simple maintenance mental model

A Space is easier to maintain when you treat it as a few separate layers instead of one mysterious app.

### Layer 1: the repo
This is your code, `README.md`, config files, and small assets.

### Layer 2: the build environment
This is where package resolution, system packages, Docker steps, and image creation happen.

### Layer 3: the runtime
This is the live app process with its actual hardware, memory, disk, environment variables, and logs.

### Layer 4: external dependencies
This includes model repos, dataset repos, external APIs, tokens, and downloaded assets.

### Layer 5: platform behavior
This includes Hugging Face builder behavior, base image changes, ZeroGPU scheduling, and service-side incidents.

When something breaks, the fastest question is usually not:

> What code should I rewrite?

It is:

> Which layer changed?

## 2. What changes normally over time

Some change is normal even when you did not edit the main app code.

### Changes you made directly
- a new commit
- a changed `requirements.txt`
- a new `README.md` YAML setting
- a new hardware tier
- a moved model or dataset

### Changes caused by upgrades
- a library released a new version
- a dependency of your dependency changed
- a new Python minor version exposed an old incompatibility
- a major release removed deprecated APIs

### Changes caused by the platform
- the Space base image changed
- a Docker template assumption stopped working
- ZeroGPU rules became stricter
- the runtime now ships a newer supporting library stack
- a builder or scheduler issue changed behavior without a repo change

Do not treat all of these as the same class of problem.

## 3. What to ask first when a previously working Space breaks

Use these questions in order.

1. Did the failure start in **build** or **runtime**?
2. Did anything change in the repo, even a tiny config or dependency pin?
3. Did the Python version, SDK version, or hardware change?
4. Is the current runtime hardware the same as the requested hardware?
5. Does the smallest control test fail too?
6. Does the source Space still work while the duplicate fails?
7. Are other users reporting the same symptom now?

These questions usually shrink the search space faster than editing code.

## 4. A no-panic response pattern

When a Space suddenly fails, use this pattern.

### Step 1: freeze the current evidence
Capture:

- exact error text
- build or run log excerpt
- current hardware and requested hardware
- Python and package versions
- whether the source still works
- whether the duplicate only fails

### Step 2: change one axis at a time
Good single-axis changes:

- pin one package
- revert one package
- change one hardware tier
- replace one model call with a smoke test
- remove one optional dependency

Bad multi-axis changes:

- upgrade Python, Gradio, Torch, and Transformers at the same time
- refactor the UI and the model pipeline in one commit
- change repo layout while also changing hardware

### Step 3: test the smallest meaningful path
Examples:

- a minimal Gradio echo app
- one tiny model load
- one tiny `predict()` call
- one ZeroGPU smoke test

### Step 4: keep notes
A short log is enough:

- symptom
- hypothesis
- small test
- result
- next move

This is one of the easiest ways to reduce panic on the next incident.

## 5. Safe maintenance habits that prevent future chaos

### Keep version pins intentional
Pin the versions that matter for reproducibility.

Typical high-value pins:

- `python_version` in `README.md`
- `sdk_version` for Gradio Spaces
- critical libraries in `requirements.txt` such as `torch`, `gradio`, `transformers`, `diffusers`, `accelerate`, `huggingface_hub`

Do not pin everything blindly forever. But do pin the parts that define your runtime behavior.

### Keep `README.md` YAML explicit
Treat the YAML block as part of deployment, not decoration.

It should stay aligned with:

- the SDK you actually use
- the app file or port
- the Python version you expect
- any deliberate hardware hints

### Keep the repo small
A Space repo is not general-purpose storage.

Large weights, datasets, and growing artifacts should usually live elsewhere.

### Keep a known-good smoke test
A tiny control app or tiny inference function is valuable because it helps answer:

> Is the platform broken, or is my real app broken?

### Keep at least one environment fingerprint
Have a fast way to print:

- Python version
- platform
- key package versions
- `ACCELERATOR`
- `MEMORY`
- CUDA visibility

### Keep source and target separate in your head
A public source Space and a private paid target can differ in:

- visibility
- tokens
- storage
- hardware
- fresh-build behavior

### Keep one short maintenance note per change
For each meaningful deployment change, write down:

- what changed
- why it changed
- how you tested it
- how to undo it

## 6. A safe upgrade playbook

Use this when you want to upgrade Python or libraries without turning the Space into a guessing game.

### Step 1: snapshot the current working state
Record:

- current commit
- current package versions
- current README YAML
- current hardware
- one or two known-good test inputs

### Step 2: choose one upgrade scope
Examples of good scopes:

- only Gradio
- only Transformers
- only Python minor version
- only Torch-related stack

### Step 3: read the upgrade notes first
For major changes, first look for:

- official migration guide
- release notes
- recent GitHub issues
- HF forum threads if the problem appears Space-specific

### Step 4: test locally or in a control Space
Try the upgrade on the smallest possible version of the app first.

### Step 5: deploy with a rollback path
Do not delete the previous known-good information.

Keep enough information to roll back quickly:

- old version pins
- old README YAML
- old hardware choice if relevant
- the last known-good commit

### Step 6: only then stack the next upgrade
If you want to change Python and Transformers, do not do both at once unless you are ready to debug both at once.

## 7. Common change scenarios

### Scenario A: a dependency upgrade changed behavior
Typical signs:

- the app builds but runtime behavior changed
- schema or validation errors appear
- API clients fail while the UI still works
- deprecation warnings turned into real failures

Useful first move:

- compare the last known-good versions with the current versions
- pin the previously known-good set
- then re-upgrade one dependency at a time

Real-world examples:

- [Gradio + pydantic-core breakage after an upstream release](https://github.com/gradio-app/gradio/issues/9278)
- [Community workaround list after restart-time breakage](https://huggingface.co/posts/John6666/369491746519704)

### Scenario B: a Python upgrade exposed compatibility problems
Typical signs:

- import-time failures
- build failures in C-extension packages
- previously ignored warnings becoming errors
- dependency resolver conflicts

Useful first move:

- return to the previous Python minor version if you do not need the new one immediately
- then verify package support before trying again

Real-world examples:

- [Configuration and version confusion in a fresh Space launch](https://discuss.huggingface.co/t/hf-space-static-sdk-is-not-supported/173178)
- [Programmatic Streamlit Space creation changed after platform updates](https://discuss.huggingface.co/t/programmatically-create-streamlit-space/157848)

### Scenario C: a major library release broke old code
This is common with libraries that remove long-deprecated behavior.

Examples of changes that deserve a migration check:

- renamed arguments
- removed old helper APIs
- changed return types
- stricter validation behavior
- new default behavior around training, generation, or quantization

Useful first move:

- read the migration guide
- identify the small number of removed APIs that your app actually uses
- patch those first instead of rewriting unrelated code

Real-world examples:

- [Transformers v5 announcement](https://huggingface.co/blog/transformers-v5)
- [Transformers v5 migration guide](https://github.com/huggingface/transformers/blob/main/MIGRATION_GUIDE_V5.md)
- [Third-party breakage right after `transformers==5.0.0`](https://github.com/explosion/spacy/issues/13915)

### Scenario D: HF runtime behavior changed without your repo changing
Typical signs:

- the same commit worked before restart and fails after restart
- build behavior changed after hardware switching or un-pausing
- multiple unrelated Spaces show similar errors
- ZeroGPU-specific rules start failing code that used to work

Useful first move:

- reduce to a tiny control Space or smoke test
- compare local behavior with Space behavior
- look for recent platform-side reports before assuming your app is uniquely broken

Real-world examples:

- [If your Space stops working after restarting](https://huggingface.co/posts/John6666/369491746519704)
- [All my Spaces stuck in `Building` with empty logs](https://discuss.huggingface.co/t/all-my-spaces-stuck-in-building-with-empty-logs/174316)
- [HF-wide ZeroGPU renovation discussion](https://huggingface.co/spaces/zero-gpu-explorers/README/discussions/104)

### Scenario E: storage assumptions drifted
Typical signs:

- clone failures
- repeated downloads
- cache blowups
- runtime disk eviction
- confusion between repo size and runtime disk

Useful first move:

- decide whether the problem is **repo size**, **ephemeral disk**, or **persistent storage**
- then move the data to the correct place instead of only deleting files randomly

Real-world examples:

- [Repository storage limit reached (Max: 1 GB)](https://discuss.huggingface.co/t/error-repository-storage-limit-reached-max-1-gb/128910)
- [Accessing `/data` in persistent storage](https://discuss.huggingface.co/t/accessing-data-folder-of-persistent-storage/46681)

## 8. Examples of changes that often surprise beginners

### README metadata drift
A Space can build differently because `README.md` metadata changed or stopped matching the app.

### Gradio and client/schema drift
Sometimes the UI still loads, but the API path or client path starts failing because the Gradio stack changed.

### Transformers major-version drift
A major release can remove deprecated arguments or change recommended loading and generation patterns.

### ZeroGPU rule changes
Code that touched CUDA too early may have worked before and then start failing once ZeroGPU enforcement becomes stricter.

### Docker base-image drift
Old `apt` assumptions can break after a base OS refresh.

### Repo-limit surprises
A Space repo that used to be tolerated can become unmaintainable after duplication or rebuild if the repo history is too heavy.

## 9. Signs that the problem may be platform-side

You should raise platform-side suspicion sooner when:

- several unrelated Spaces fail in the same time window
- your control Space also fails
- logs are missing, frozen, or obviously inconsistent
- restart, duplicate, or Factory Reboot changes behavior without code changes
- the error looks tied to scheduler, builder, DNS, or service availability rather than your app logic

Platform-side suspicion does not prove your code is fine.

It only means you should stop making broad code changes until you collect better evidence.

## 10. What to record before asking for help

Keep this small but specific.

- Space URL or repo ID
- visibility: public / protected / private
- issue type: build or runtime
- selected hardware and current hardware
- Python version
- key package versions
- exact error text
- whether the source still works
- whether only the duplicate fails
- what changed recently
- one small thing you already tried

## 11. A small watchlist that keeps panic down

If your Space matters to you over time, keep a short reading list instead of depending on memory.

Useful watch points:

- [Spaces Changelog](https://huggingface.co/docs/hub/spaces-changelog)
- [Spaces Overview](https://huggingface.co/docs/hub/spaces-overview)
- [Spaces Configuration Reference](https://huggingface.co/docs/hub/spaces-config-reference)
- [Spaces ZeroGPU](https://huggingface.co/docs/hub/spaces-zerogpu)
- [Gradio releases](https://github.com/gradio-app/gradio/releases)
- [Gradio 6 migration guide](https://www.gradio.app/guides/gradio-6-migration-guide)
- [Transformers releases](https://github.com/huggingface/transformers/releases)
- [Transformers v5 announcement](https://huggingface.co/blog/transformers-v5)
- [Spaces category on the HF forum](https://discuss.huggingface.co/c/spaces/31)
- [ZeroGPU Explorers discussions](https://huggingface.co/spaces/zero-gpu-explorers/README/discussions)

A calm routine is enough:

1. before a planned upgrade, read the release or migration page once
2. when a stable Space breaks, check the changelog and the forum before rewriting code
3. when the symptom looks new, open [Appendix: Further reading](./appendix_further_reading.md) and go to the matching symptom section

## 12. A practical beginner checklist for ongoing maintenance

Revisit this list whenever the Space feels fragile.

- I know where my large files actually live.
- I know which versions I depend on.
- I know whether the Space is build-broken or runtime-broken.
- I can print a basic environment fingerprint quickly.
- I have one tiny smoke test.
- I know how to tell current hardware from requested hardware.
- I do not rely on secrets being copied automatically.
- I do not treat the Space repo as long-term storage.
- I make one significant change at a time when debugging.
- I keep enough information to roll back a failed upgrade.

## Related files in this guide set

- Open [Appendix: Common misconceptions](./appendix_common_misconceptions.md) when the problem is really a bad assumption.
- Open [Appendix: Copy-paste snippets](./appendix_copy_paste_snippets.md) when you need commands or tiny checks.
- Open [Appendix: Symptom to cause](./appendix_symptom_to_cause.md) when you want a faster classification path.
- Open [Appendix: Storage and repo layout patterns](./appendix_storage_and_repo_layout_patterns.md) when the issue touches repo size, `/data`, or asset placement.
- Open [Appendix: Further reading](./appendix_further_reading.md) when you want the current docs, migration guides, and selected issue threads.
