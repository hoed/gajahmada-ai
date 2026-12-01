# Appendix: Further Reading

[Roadmap](./00_roadmap.md) · [Part 1](./part1_moving_a_hugging_face_space_from_zerogpu_to_paid_gpu.md) · [Part 2](./part2_fixing_zerogpu_to_paid_gpu_space_migrations.md) · [Maintenance basics appendix](./appendix_maintenance_basics_and_handling_change.md) · [AI maintenance appendix](./appendix_using_ai_to_help_maintain_hf_spaces.md)

## What this appendix is for

Use this file when you want to go beyond the guide set and read the original docs, migration notes, forum threads, or GitHub issues.

This appendix is now organized as a **symptom-first reading index**.

A practical order is:

1. start with the official docs that define the current intended behavior
2. read the matching internal appendix or main guide in this folder
3. only then open forum or GitHub links as **reported cases**

## Quick symptom map

- **A duplicate fails but the source still works**
  - Internal guides: [Part 1](./part1_moving_a_hugging_face_space_from_zerogpu_to_paid_gpu.md), [Part 2](./part2_fixing_zerogpu_to_paid_gpu_space_migrations.md), [Appendix: Symptom to cause](./appendix_symptom_to_cause.md)
  - Start here below: [1. Duplicate works differently from source](#1-duplicate-works-differently-from-source)
- **The Space is stuck in `Building`, has empty logs, or fails while cloning**
  - Internal guides: [Part 2](./part2_fixing_zerogpu_to_paid_gpu_space_migrations.md), [Appendix: Copy-paste snippets](./appendix_copy_paste_snippets.md)
  - Start here below: [2. `Building` stuck, empty logs, or clone/build failures](#2-building-stuck-empty-logs-or-clonebuild-failures)
- **The app launches, but runtime requests fail**
  - Internal guides: [Part 2](./part2_fixing_zerogpu_to_paid_gpu_space_migrations.md), [Appendix: Symptom to cause](./appendix_symptom_to_cause.md)
  - Start here below: [3. Runtime crashes, 5xx errors, or request-time failures](#3-runtime-crashes-5xx-errors-or-request-time-failures)
- **CUDA is missing, ZeroGPU is unstable, or the app acts like CPU**
  - Internal guides: [Appendix: ZeroGPU-specific failures](./appendix_zerogpu_specific_failures.md), [Appendix: Symptom to cause](./appendix_symptom_to_cause.md)
  - Start here below: [4. CUDA, ZeroGPU, or hardware-behavior mismatches](#4-cuda-zerogpu-or-hardware-behavior-mismatches)
- **The browser works, but programmatic API calls fail**
  - Internal guides: [Part 2](./part2_fixing_zerogpu_to_paid_gpu_space_migrations.md), [Appendix: Using AI to help maintain HF Spaces](./appendix_using_ai_to_help_maintain_hf_spaces.md)
  - Start here below: [5. Private API, token, and client mismatches](#5-private-api-token-and-client-mismatches)
- **Storage, `/data`, repo limit, or large-file layout is the problem**
  - Internal guides: [Appendix: Storage and repo layout patterns](./appendix_storage_and_repo_layout_patterns.md), [Appendix: Copy-paste snippets](./appendix_copy_paste_snippets.md)
  - Start here below: [6. Repo size, `/data`, and runtime disk confusion](#6-repo-size-data-and-runtime-disk-confusion)
- **A restart, rebuild, or upgrade broke a previously stable Space**
  - Internal guides: [Appendix: Maintenance basics and handling change](./appendix_maintenance_basics_and_handling_change.md), [Appendix: Copy-paste snippets](./appendix_copy_paste_snippets.md)
  - Start here below: [7. Upgrades, rebuilds, and server-side behavior shifts](#7-upgrades-rebuilds-and-server-side-behavior-shifts)
- **It looks like an infra incident or platform-wide issue**
  - Internal guides: [Part 2](./part2_fixing_zerogpu_to_paid_gpu_space_migrations.md), [Appendix: Maintenance basics and handling change](./appendix_maintenance_basics_and_handling_change.md)
  - Start here below: [8. Platform-side incidents and "it is not just my repo" patterns](#8-platform-side-incidents-and-it-is-not-just-my-repo-patterns)
- **It is a Docker Space and build-time vs runtime env rules are confusing**
  - Internal guides: [Appendix: Copy-paste snippets](./appendix_copy_paste_snippets.md), [Appendix: Common misconceptions](./appendix_common_misconceptions.md)
  - Start here below: [9. Docker-specific build/runtime behavior](#9-docker-specific-buildruntime-behavior)

## 1. Duplicate works differently from source

### Read the official docs first
- [Spaces Overview](https://huggingface.co/docs/hub/spaces-overview)
- [Managing your Space runtime](https://huggingface.co/docs/huggingface_hub/package_reference/space_runtime)
- [Manage your Space with `huggingface_hub`](https://huggingface.co/docs/huggingface_hub/en/guides/manage-spaces)

### Why these docs matter
- Duplicates default to a new Space configuration flow where visibility, hardware, storage, and secrets/variables can differ from the source.
- Variables and Secrets behave differently.
- `requested_hardware` and current `hardware` can differ for a while.

### Then read inside this guide set
- [Part 1](./part1_moving_a_hugging_face_space_from_zerogpu_to_paid_gpu.md)
- [Part 2](./part2_fixing_zerogpu_to_paid_gpu_space_migrations.md)
- [Appendix: Symptom to cause](./appendix_symptom_to_cause.md)
- [Appendix: Common misconceptions](./appendix_common_misconceptions.md)

### Real-world examples
- [How come I get build error just for duplicating a Space that contained no errors?](https://discuss.huggingface.co/t/how-come-i-get-build-error-just-for-duplicating-a-space-that-contained-no-errors/144309)
- [No matter what, I cannot duplicate any Space](https://discuss.huggingface.co/t/no-matter-what-i-cant-duplicate-any-space/173190)
- [Can I force rebuild a Hugging Face Space?](https://discuss.huggingface.co/t/can-i-force-rebuild-a-huggingface-space/18419)

## 2. `Building` stuck, empty logs, or clone/build failures

### Read the official docs first
- [Spaces Overview](https://huggingface.co/docs/hub/spaces-overview)
- [Spaces Configuration Reference](https://huggingface.co/docs/hub/spaces-config-reference)
- [Using GPU Spaces](https://huggingface.co/docs/hub/spaces-gpus)
- [Docker Spaces](https://huggingface.co/docs/hub/spaces-sdks-docker)

### Why these docs matter
- The README YAML block controls SDK, Python version, and app layout.
- Paid Spaces expose SSE endpoints for logs, events, and metrics.
- Docker Spaces have build-time rules that differ from runtime rules.

### Then read inside this guide set
- [Part 2](./part2_fixing_zerogpu_to_paid_gpu_space_migrations.md)
- [Appendix: Copy-paste snippets](./appendix_copy_paste_snippets.md)
- [Appendix: Symptom to cause](./appendix_symptom_to_cause.md)

### Real-world examples
- [All my Spaces stuck in `Building` with empty logs](https://discuss.huggingface.co/t/all-my-spaces-stuck-in-building-with-empty-logs/174316)
- [Spaces and `Building` stuck: infra-side issue and how to troubleshoot further](https://discuss.huggingface.co/t/spaces-and-building-stuck-infra-side-issue-and-how-to-troubleshoot-further/54158)
- [Space is permanently `Building`](https://discuss.huggingface.co/t/space-is-permanently-building/140495)
- [Space is in `Building` forever with no build logs](https://discuss.huggingface.co/t/space-is-in-building-state-forever-with-no-build-logs/170594)
- [Build error: Error while cloning repository](https://discuss.huggingface.co/t/build-error-error-while-cloning-repository/146725)
- [Build error: Error while cloning Space repository for all Spaces](https://discuss.huggingface.co/t/build-error-error-while-cloning-space-repository-for-all-spaces/79004)

## 3. Runtime crashes, 5xx errors, or request-time failures

### Read the official docs first
- [Spaces Overview](https://huggingface.co/docs/hub/spaces-overview)
- [Using GPU Spaces](https://huggingface.co/docs/hub/spaces-gpus)
- [Managing your Space runtime](https://huggingface.co/docs/huggingface_hub/package_reference/space_runtime)

### Then read inside this guide set
- [Part 2](./part2_fixing_zerogpu_to_paid_gpu_space_migrations.md)
- [Appendix: Symptom to cause](./appendix_symptom_to_cause.md)
- [Appendix: Copy-paste snippets](./appendix_copy_paste_snippets.md)

### Real-world examples
- [My Space suddenly went offline. The CPU cannot restart](https://discuss.huggingface.co/t/my-space-suddenly-went-offline-the-cpu-cannot-restart/151121)
- [Build error with Factory rebuild](https://discuss.huggingface.co/t/build-error-with-factory-rebuild/79232)
- [Streamlit Docker build pauses and 503 error on restart](https://discuss.huggingface.co/t/spaces-docker-build-pauses-and-503-error-on-restart/171149)

## 4. CUDA, ZeroGPU, or hardware-behavior mismatches

### Read the official docs first
- [Spaces ZeroGPU](https://huggingface.co/docs/hub/spaces-zerogpu)
- [Using GPU Spaces](https://huggingface.co/docs/hub/spaces-gpus)
- [Spaces Overview](https://huggingface.co/docs/hub/spaces-overview)

### Why these docs matter
- ZeroGPU is not a standard always-on GPU runtime.
- ZeroGPU is Gradio-only and expects GPU work inside `@spaces.GPU` calls.
- Upgraded paid hardware has different billing, sleep, and replica behavior.

### Then read inside this guide set
- [Appendix: ZeroGPU-specific failures](./appendix_zerogpu_specific_failures.md)
- [Appendix: Symptom to cause](./appendix_symptom_to_cause.md)
- [Part 2](./part2_fixing_zerogpu_to_paid_gpu_space_migrations.md)

### Real-world examples
- [Zero GPU Worker Error](https://discuss.huggingface.co/t/zero-gpu-worker-error/166246)
- [Zero GPU Worker Error, page 2](https://discuss.huggingface.co/t/zero-gpu-worker-error/166246?page=2)
- [ZeroGPU Space: No CUDA GPUs are available](https://discuss.huggingface.co/t/zerogpu-space-no-cuda-gpus-are-available/154885)
- [Does ZeroGPU not work for all Spaces?](https://discuss.huggingface.co/t/does-zerogpu-not-work-for-all-spaces/113888)
- [ZeroGPU illegal duration](https://discuss.huggingface.co/t/zerogpu-illegal-duration-the-requested-gpu-duration-300s-is-larger-than-the-maximum-allowed/140849)
- [ZeroGPU has not been initialized after disabling Dev Mode](https://discuss.huggingface.co/t/zerogpu-has-not-been-initialized-error-after-disabling-dev-mode/91994)
- [HF-wide ZeroGPU renovation discussion](https://huggingface.co/spaces/zero-gpu-explorers/README/discussions/104)
- [500 internal error on outside ZeroGPU Spaces](https://huggingface.co/spaces/zero-gpu-explorers/README/discussions/123)
- [ZeroGPU worker error on a public Space discussion](https://huggingface.co/spaces/3DAIGC/LHM/discussions/5)

## 5. Private API, token, and client mismatches

### Read the official docs first
- [Spaces as API endpoints](https://huggingface.co/docs/hub/spaces-api-endpoints)
- [Spaces Overview](https://huggingface.co/docs/hub/spaces-overview)
- [View API page](https://www.gradio.app/guides/view-api-page)
- [Getting started with the Python client](https://www.gradio.app/guides/getting-started-with-the-python-client)
- [Querying Gradio apps with curl](https://www.gradio.app/guides/querying-gradio-apps-with-curl)
- [Gradio 6 migration guide](https://www.gradio.app/guides/gradio-6-migration-guide)

### Why these docs matter
- Private Spaces need a token with READ permissions.
- API surface, Python client usage, and curl flow are documented.
- Gradio 6 changed some client details, including `hf_token` → `token`.

### Then read inside this guide set
- [Part 2](./part2_fixing_zerogpu_to_paid_gpu_space_migrations.md)
- [Appendix: Copy-paste snippets](./appendix_copy_paste_snippets.md)
- [Appendix: Using AI to help maintain HF Spaces](./appendix_using_ai_to_help_maintain_hf_spaces.md)

### Real-world examples
- [How to test the API of a private Space](https://discuss.huggingface.co/t/how-to-test-api-of-a-private-space/25211)
- [Private Space 404 via API, accessible when public](https://discuss.huggingface.co/t/private-space-404-via-api-accessible-when-public/88872)
- [Private Space authentication for external API calls](https://discuss.huggingface.co/t/private-space-authentication-for-external-api-calls/167772)
- [Issue with Flask API in a private Space after sleeping mode](https://discuss.huggingface.co/t/issue-with-flaskapi-in-a-private-space-after-sleeping-mode/147150)
- [Gradio JS Client Predict Error on Private Space](https://github.com/gradio-app/gradio/issues/9861)
- [Successful use of Gradio SSE with private HF Space, but predict path fails](https://github.com/gradio-app/gradio/issues/8266)
- [JS gradio client does not work with private Spaces](https://github.com/gradio-app/gradio/issues/5044)
- [Bug: cannot access Space by gradio_client since gradio 4.x](https://discuss.huggingface.co/t/bug-cant-access-space-by-gradio-client-since-gradio-4-x/63222)

## 6. Repo size, `/data`, and runtime disk confusion

### Read the official docs first
- [Disk usage on Spaces](https://huggingface.co/docs/hub/spaces-storage)
- [Storage limits](https://huggingface.co/docs/hub/storage-limits)
- [Docker Spaces](https://huggingface.co/docs/hub/spaces-sdks-docker)
- [Downloading files with `huggingface_hub`](https://huggingface.co/docs/huggingface_hub/en/guides/download)

### Why these docs matter
- Space repo size, runtime disk, and persistent `/data` are different things.
- Docker build-time and runtime access differ.
- Runtime download patterns are often safer than committing heavy artifacts into the Space repo.

### Then read inside this guide set
- [Appendix: Storage and repo layout patterns](./appendix_storage_and_repo_layout_patterns.md)
- [Appendix: Copy-paste snippets](./appendix_copy_paste_snippets.md)
- [Appendix: Symptom to cause](./appendix_symptom_to_cause.md)

### Real-world examples
- [Error: Repository storage limit reached (Max: 1 GB)](https://discuss.huggingface.co/t/error-repository-storage-limit-reached-max-1-gb/128910)
- [Space force-push getting `Repository storage limit reached`](https://discuss.huggingface.co/t/spaces-force-push-getting-repository-storage-limit-reached/130269)
- [1GB storage limit in Spaces?](https://discuss.huggingface.co/t/1gb-storage-limit-in-spaces/170196)
- [Storage usage never updates?](https://discuss.huggingface.co/t/storage-usage-never-update/166182)
- [Accessing `/data` in persistent storage](https://discuss.huggingface.co/t/accessing-data-folder-of-persistent-storage/46681)
- [Using persistent storage on Spaces](https://discuss.huggingface.co/t/using-persistent-storage-on-hf-spaces/114926)

## 7. Upgrades, rebuilds, and server-side behavior shifts

### Read the official docs first
- [Spaces Changelog](https://huggingface.co/docs/hub/spaces-changelog)
- [Spaces Configuration Reference](https://huggingface.co/docs/hub/spaces-config-reference)
- [Spaces ZeroGPU](https://huggingface.co/docs/hub/spaces-zerogpu)
- [Transformers v5 announcement](https://huggingface.co/blog/transformers-v5)
- [Transformers migration guide (`main` branch)](https://github.com/huggingface/transformers/blob/main/MIGRATION_GUIDE_V5.md)
- [Transformers releases](https://github.com/huggingface/transformers/releases)
- [Gradio 6 migration guide](https://www.gradio.app/guides/gradio-6-migration-guide)

### Why these docs matter
- Restarts and rebuilds can re-resolve dependencies.
- Major library releases can invalidate old parameters and client calls.
- Spaces platform behavior can change even when your repo does not.

### Then read inside this guide set
- [Appendix: Maintenance basics and handling change](./appendix_maintenance_basics_and_handling_change.md)
- [Appendix: Copy-paste snippets](./appendix_copy_paste_snippets.md)
- [Appendix: Common misconceptions](./appendix_common_misconceptions.md)

### Real-world examples
- [If your Space stops working after restarting](https://huggingface.co/posts/John6666/369491746519704)
- [HF Space `Static SDK is not supported`](https://discuss.huggingface.co/t/hf-space-static-sdk-is-not-supported/173178)
- [My Space randomly stopped working: no application file](https://discuss.huggingface.co/t/my-space-randomly-stopped-working-no-application-file/170511)
- [Programmatically create Streamlit Space after platform updates](https://discuss.huggingface.co/t/programmatically-create-streamlit-space/157848)
- [Gradio issue: pydantic-core 2.23.2 is breaking gradio](https://github.com/gradio-app/gradio/issues/9278)
- [Gradio issue: application does not launch](https://github.com/gradio-app/gradio/issues/10649)
- [Gradio issue: gradio v6.0.0 not getting deployed on Hugging Face Spaces](https://github.com/gradio-app/gradio/issues/12451)
- [Transformers v5 caused third-party import breakage](https://github.com/explosion/spacy/issues/13915)

## 8. Platform-side incidents and "it is not just my repo" patterns

### Read the official docs first
- [Spaces Overview](https://huggingface.co/docs/hub/spaces-overview)
- [Using GPU Spaces](https://huggingface.co/docs/hub/spaces-gpus)
- [Spaces Changelog](https://huggingface.co/docs/hub/spaces-changelog)

### Then read inside this guide set
- [Part 2](./part2_fixing_zerogpu_to_paid_gpu_space_migrations.md)
- [Appendix: Maintenance basics and handling change](./appendix_maintenance_basics_and_handling_change.md)
- [Appendix: Symptom to cause](./appendix_symptom_to_cause.md)

### Real-world examples
- [All my Spaces stuck in `Building` with empty logs](https://discuss.huggingface.co/t/all-my-spaces-stuck-in-building-with-empty-logs/174316)
- [Spaces and `Building` stuck: infra-side issue and how to troubleshoot further](https://discuss.huggingface.co/t/spaces-and-building-stuck-infra-side-issue-and-how-to-troubleshoot-further/54158)
- [Persistent DNS resolution errors](https://discuss.huggingface.co/t/persistent-dns-resolution-errors/153827)
- [My Space suddenly went offline. The CPU cannot restart](https://discuss.huggingface.co/t/my-space-suddenly-went-offline-the-cpu-cannot-restart/151121)
- [Space is permanently `Building`](https://discuss.huggingface.co/t/space-is-permanently-building/140495)
- [Help: Space stuck on `building` forever](https://discuss.huggingface.co/t/help-space-stuck-on-building-forever/162951)

## 9. Docker-specific build/runtime behavior

### Read the official docs first
- [Docker Spaces](https://huggingface.co/docs/hub/spaces-sdks-docker)
- [Spaces Configuration Reference](https://huggingface.co/docs/hub/spaces-config-reference)
- [Disk usage on Spaces](https://huggingface.co/docs/hub/spaces-storage)

### Why these docs matter
- Build-time secrets are mounted differently from runtime environment variables.
- User permissions and workdir setup matter for Docker Spaces.
- `/data` is about persistent runtime storage, not a general build-time workspace.

### Then read inside this guide set
- [Appendix: Copy-paste snippets](./appendix_copy_paste_snippets.md)
- [Appendix: Common misconceptions](./appendix_common_misconceptions.md)
- [Part 2](./part2_fixing_zerogpu_to_paid_gpu_space_migrations.md)

### Real-world examples
- [Streamlit Docker build pauses and 503 error on restart](https://discuss.huggingface.co/t/spaces-docker-build-pauses-and-503-error-on-restart/171149)
- [Build error: Job failed with exit code 1 while creating a Space](https://discuss.huggingface.co/t/build-error-job-failed-with-exit-code-1-while-creating-a-space-at-hugging-face/166760)
- [Programmatically create Streamlit Space after platform updates](https://discuss.huggingface.co/t/programmatically-create-streamlit-space/157848)

## Official docs by subsystem

### Core Spaces behavior
- [Spaces Overview](https://huggingface.co/docs/hub/spaces-overview)
- [Spaces Configuration Reference](https://huggingface.co/docs/hub/spaces-config-reference)
- [Spaces Changelog](https://huggingface.co/docs/hub/spaces-changelog)
- [Manage your Space with `huggingface_hub`](https://huggingface.co/docs/huggingface_hub/en/guides/manage-spaces)
- [Managing your Space runtime](https://huggingface.co/docs/huggingface_hub/package_reference/space_runtime)

### Hardware, logs, and ZeroGPU
- [Using GPU Spaces](https://huggingface.co/docs/hub/spaces-gpus)
- [Spaces ZeroGPU](https://huggingface.co/docs/hub/spaces-zerogpu)
- [Spaces Dev Mode](https://huggingface.co/docs/hub/spaces-dev-mode)

### API, storage, and environment
- [Spaces as API endpoints](https://huggingface.co/docs/hub/spaces-api-endpoints)
- [Disk usage on Spaces](https://huggingface.co/docs/hub/spaces-storage)
- [Docker Spaces](https://huggingface.co/docs/hub/spaces-sdks-docker)
- [Security: secrets scanning](https://huggingface.co/docs/hub/security-secrets)
- [Environment variables in `huggingface_hub`](https://huggingface.co/docs/huggingface_hub/en/package_reference/environment_variables)
- [Storage limits](https://huggingface.co/docs/hub/storage-limits)

## Official migration and release material

### Transformers
- [Transformers v5 announcement](https://huggingface.co/blog/transformers-v5)
- [Transformers migration guide (`main` branch)](https://github.com/huggingface/transformers/blob/main/MIGRATION_GUIDE_V5.md)
- [Transformers releases](https://github.com/huggingface/transformers/releases)

### Gradio
- [View API page](https://www.gradio.app/guides/view-api-page)
- [Getting started with the Python client](https://www.gradio.app/guides/getting-started-with-the-python-client)
- [Getting started with the JS client](https://www.gradio.app/guides/getting-started-with-the-js-client)
- [Querying Gradio apps with curl](https://www.gradio.app/guides/querying-gradio-apps-with-curl)
- [Gradio 6 migration guide](https://www.gradio.app/guides/gradio-6-migration-guide)

## A small maintainer watchlist

These links are worth checking when your Space suddenly changes behavior without a clear repo diff:

- [Spaces Changelog](https://huggingface.co/docs/hub/spaces-changelog)
- [Spaces Overview](https://huggingface.co/docs/hub/spaces-overview)
- [Spaces ZeroGPU](https://huggingface.co/docs/hub/spaces-zerogpu)
- [Spaces category on the HF forum](https://discuss.huggingface.co/c/spaces/31)
- [ZeroGPU Explorers discussions](https://huggingface.co/spaces/zero-gpu-explorers/README/discussions)
- [Gradio releases](https://github.com/gradio-app/gradio/releases)
- [Transformers releases](https://github.com/huggingface/transformers/releases)

## How to read issue threads safely

Treat forum threads and GitHub issues as **reported cases**, not as official guarantees.

Use them to answer questions like:

- Has someone else seen this exact symptom?
- Did it happen to several users at once?
- Was the first useful move a version pin, config fix, cleanup, or platform retry?
- Does the thread still look relevant to the current docs and current release family?

Do not copy a workaround blindly just because the titles look similar.
