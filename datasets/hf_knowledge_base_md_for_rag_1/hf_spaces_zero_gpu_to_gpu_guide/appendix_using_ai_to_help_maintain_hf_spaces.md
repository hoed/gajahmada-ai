# Appendix: Using AI to Help Maintain HF Spaces

[Roadmap](./00_roadmap.md) · [Part 1](./part1_moving_a_hugging_face_space_from_zerogpu_to_paid_gpu.md) · [Part 2](./part2_fixing_zerogpu_to_paid_gpu_space_migrations.md) · [Further reading](./appendix_further_reading.md)

## What this appendix is for

This appendix explains a practical way to use AI as a maintenance helper for Hugging Face Spaces.

The goal is **not** to ask AI to run the Space for you or to guess hidden settings. The goal is to give AI enough context so it can do bounded, useful work such as:

- explain an error message in plain language
- summarize likely causes
- review a small code patch
- point out risky device-handling or dependency choices
- draft a forum post, issue, or PR description
- turn logs and guide files into a cleaner troubleshooting plan

## Best default: use a hybrid workflow

The most reliable workflow is usually hybrid:

1. Give AI the **public source Space URL or repo ID** when you have one.
2. Give AI the **private or local migration context** as attachments.
3. Add the most relevant local guide files as background.
4. Ask for a **small, explicit task**, not a full rewrite.

If you already know the symptom, pair this appendix with the symptom starter packs in [Appendix: Copy-paste snippets](./appendix_copy_paste_snippets.md).

## Two working styles

### URL-first

Use this when the source Space or source repo is public.

Good inputs:

- Space URL
- repo ID
- public README
- public files
- public API information
- OpenAPI output or `view_api()` output when available

### Attachment-first

Use this when the target Space is private, protected, local-only, or not yet pushed.

Good inputs:

- error logs
- `requirements.txt`
- relevant code snippets
- a small diff
- redacted screenshots of settings
- local Markdown guides such as Part 1, Part 2, or the appendices

## Visibility matrix

| Situation | URL-first useful? | Attachment-first useful? | Practical note |
|---|---:|---:|---|
| Public Space | Yes | Optional | Best fit for source ZeroGPU Spaces |
| Protected Space | Partial | Yes | App behavior may be visible, source code may not be |
| Private Space | Limited | Yes | Tokened access or attachments are usually needed |
| Local, not yet uploaded | No | Yes | URL alone cannot help |

## What AI is good at

- translating logs into plain language
- turning a vague failure into a short hypothesis list
- checking whether your code is mixing devices badly
- spotting obvious dependency or packaging risks
- turning raw notes into a clean support request
- suggesting the smallest safe next check

## What AI is bad at

- guessing hidden secrets or configuration values
- knowing the true runtime state from a URL alone
- making large rewrites without breaking other things
- inferring unpublished local code
- safely deciding everything from one error string with no context

## Gather these inputs before asking AI for help

- Space URL and/or repo ID
- whether the issue is **build** or **runtime**
- selected hardware
- exact error text
- relevant logs
- `requirements.txt`
- whether the original source Space still works
- whether only the duplicate fails
- result of `torch.cuda.is_available()` if PyTorch is involved
- any local patch or diff that changed behavior
- whether the target is public, protected, private, or local-only

## Evidence package template

Use a compact package like this:

```text
space_url: <url-or-none>
repo_id: <repo-or-none>
issue_type: build / runtime
hardware: <hardware>
visibility: public / protected / private / local-only
source_still_works: yes / no
duplicate_only_fails: yes / no
cuda_available: true / false / unknown
requirements: <paste or attach>
logs: <paste excerpt or attach>
code_excerpt: <small relevant snippet>
```

## Failure-class evidence sets

Use a different evidence package depending on what is actually broken. This reduces vague AI answers.

| Failure class | Best evidence to attach | Best local guide files to attach | Good bounded request |
|---|---|---|---|
| Build / configuration | build logs, `README.md`, `requirements.txt`, `Dockerfile`, exact build status | [Part 2](./part2_fixing_zerogpu_to_paid_gpu_space_migrations.md), [Appendix: Copy-paste snippets](./appendix_copy_paste_snippets.md), [Appendix: Symptom to cause](./appendix_symptom_to_cause.md) | classify build vs config and suggest the smallest next check |
| Runtime / CUDA | runtime logs, exact traceback, environment printout, CUDA visibility, tiny failing input | [Part 2](./part2_fixing_zerogpu_to_paid_gpu_space_migrations.md), [Appendix: ZeroGPU-specific failures](./appendix_zerogpu_specific_failures.md), [Appendix: Symptom to cause](./appendix_symptom_to_cause.md) | explain the runtime failure and propose one tiny smoke test |
| Storage / repo size | repo size symptom, large-file listing, `df -h`, cache paths, whether `/data` is mounted | [Appendix: Storage and repo layout patterns](./appendix_storage_and_repo_layout_patterns.md), [Appendix: Copy-paste snippets](./appendix_copy_paste_snippets.md) | separate repo-limit vs runtime-disk causes and suggest one safe cleanup path |
| Access / private API | visibility, token scope, `view_api()` output, smallest failing request, redacted curl or client code | [Part 2](./part2_fixing_zerogpu_to_paid_gpu_space_migrations.md), [Appendix: Copy-paste snippets](./appendix_copy_paste_snippets.md), [Appendix: Further reading](./appendix_further_reading.md) | explain whether this is auth, schema, or client mismatch |
| Platform-side / rebuild-only | evidence that restart or duplicate changes behavior, minimal control Space result, build or events stream, recent community reports | [Appendix: Maintenance basics and handling change](./appendix_maintenance_basics_and_handling_change.md), [Appendix: Symptom to cause](./appendix_symptom_to_cause.md), [Appendix: Further reading](./appendix_further_reading.md) | rank platform-side vs code-side causes and suggest the smallest control test |
| Upgrade / change-management | before/after versions, commit diff, whether restart alone triggered failure, migration notes | [Appendix: Maintenance basics and handling change](./appendix_maintenance_basics_and_handling_change.md), [Appendix: Copy-paste snippets](./appendix_copy_paste_snippets.md), [Appendix: Further reading](./appendix_further_reading.md) | identify the likeliest version drift and the safest rollback or pin |

## Use the further-reading appendix to choose outside links

If you want AI to look at web material too, do not attach a random pile of forum links.

Open [Appendix: Further reading](./appendix_further_reading.md), go to the symptom section that matches your case, and pick only:

1. one or two official docs that define the current expected behavior
2. one or two recent reported cases that look genuinely similar

This gives AI better context and reduces the risk of copying outdated workarounds into a new Space.

## Good attachment bundles from this guide set

Use a small bundle, not the whole folder, unless the problem is genuinely broad.

- **Build / config**: attach Part 2 + Symptom appendix + relevant snippet section.
- **Runtime / CUDA**: attach Part 2 + ZeroGPU appendix + Symptom appendix.
- **Storage / repo**: attach Storage appendix + Symptom appendix + relevant snippet section.
- **Access / private API**: attach Part 2 + AI appendix + relevant snippet section.
- **Platform-side / upgrade**: attach Maintenance appendix + Further reading + the smallest relevant main guide.

## What you may share

Usually safe to share:

- public Space URLs
- repo IDs
- error messages
- build logs and runtime logs
- relevant code snippets
- `requirements.txt`
- small diffs
- output of environment checks such as `ACCELERATOR`, `MEMORY`, or `torch.cuda.is_available()`
- screenshots of non-sensitive settings

## What you should never paste into AI chats

Do **not** paste any of these unless you have deliberately redacted them:

- API keys
- access token values
- secret environment variable values
- Bearer tokens in curl commands
- signed URLs with embedded credentials
- screenshots that reveal tokens or secret settings
- `.env` contents with real values
- full config dumps that include hidden credentials
- private links that contain secrets in query parameters

If needed, replace values with placeholders such as `<HF_TOKEN>`, `<API_KEY_REDACTED>`, or `<SECRET_REDACTED>`.

## Prompt templates

### Error explanation template

```text
I am migrating a Hugging Face Space from ZeroGPU to paid GPU.

Source Space URL or repo ID:
<space-url-or-repo-id>

The migrated version is currently:
- public / protected / private / local only
- hardware: <hardware>
- issue type: build / runtime

Relevant context:
- original source space still works? <yes/no>
- only duplicate fails? <yes/no>
- torch.cuda.is_available(): <result>

Please:
1. explain this error in plain language,
2. list the 3 most likely causes,
3. tell me the safest first check,
4. avoid suggesting broad rewrites.

Error/logs:
<paste here>
```

### Code review template

```text
I am migrating a Hugging Face Space from ZeroGPU to paid GPU.

Please review this code excerpt only for:
- device handling
- ZeroGPU leftovers that may still matter
- paid-GPU assumptions
- obvious dependency risks

Do not rewrite the full file.
Suggest the smallest safe patch first.

Code:
<paste here>
```

### Small-patch request template

```text
I do not want a full rewrite.
Please propose the smallest safe patch for the specific issue below.

Constraints:
- preserve current structure as much as possible
- explain each changed line briefly
- do not invent secrets, paths, or tokens
- if uncertain, say so clearly

Problem:
<paste here>
```

### Public-source + private-target workflow

```text
Use the public source Space URL for context.
Use the attached logs and code snippets for the private target.
Do not assume the target matches the public source exactly.
Highlight the top differences that could explain the failure.
```


## Failure-class prompt templates

### Build or configuration prompt

```text
Treat this as a Hugging Face Spaces build/configuration problem.

Please do only these things:
1. classify whether this is a README metadata problem, dependency resolution problem, Docker/build problem, or platform-side build problem,
2. list the top 3 likely causes,
3. suggest the smallest next check,
4. do not suggest a full rewrite.

Evidence:
- build status: <status>
- build logs: <paste>
- README YAML: <paste>
- requirements or Dockerfile excerpt: <paste>
```

### Runtime or CUDA prompt

```text
Treat this as a Hugging Face Spaces runtime/CUDA problem.

Please:
1. explain the failure in plain English,
2. tell me whether this looks like device placement, missing CUDA, memory pressure, or startup-order trouble,
3. suggest one tiny smoke test,
4. keep the patch minimal.

Evidence:
- runtime traceback: <paste>
- ACCELERATOR: <value>
- torch.cuda.is_available(): <value>
- one tiny failing input: <describe>
```

### Storage or repo-limit prompt

```text
Treat this as a Hugging Face Spaces storage problem.

Please separate:
- Space repo size limit,
- runtime disk usage,
- persistent /data usage,
- cache placement.

Then suggest the safest first cleanup or redesign step.

Evidence:
- exact error: <paste>
- df -h: <paste>
- largest repo files: <paste>
- whether /data exists: <yes/no>
```

### Access or private API prompt

```text
Treat this as a Hugging Face Spaces access/API problem.

Please decide whether the main issue is:
- token or visibility,
- API schema mismatch,
- client-library problem,
- app-side runtime failure.

Then suggest the smallest reproducible request.

Evidence:
- visibility: <public/protected/private>
- token type: <read/write/fine-grained/unknown>
- view_api output: <paste>
- failing curl or client call: <paste>
```

### Platform-side or rebuild-only prompt

```text
Treat this as a Hugging Face Spaces platform-side or rebuild-only problem.

Please:
1. separate code-side causes from platform-side causes,
2. rank them,
3. suggest one control test,
4. draft a short forum post if the evidence already points to infra.

Evidence:
- source still works: <yes/no>
- duplicate only fails: <yes/no>
- minimal control Space result: <paste>
- build/events logs: <paste>
- similar recent forum reports: <paste links or titles>
```

### Upgrade or change-management prompt

```text
Treat this as a change-management problem caused by a rebuild, restart, or version shift.

Please:
1. identify the most likely changed layer,
2. suggest the safest rollback or pin,
3. propose one-axis-at-a-time testing,
4. avoid broad refactors.

Evidence:
- before/after package versions: <paste>
- recent change or restart event: <describe>
- framework versions: <paste>
- migration notes already checked: <yes/no>
```

## Use API and reproducibility information when possible

When the app is public or otherwise callable, giving AI API-facing information is often better than describing the UI in vague terms.

Useful inputs include:

- the public Space URL
- the `hf.space` app URL if applicable
- View API output
- Python client code
- curl requests and responses
- the smallest failing payload

## Dev Mode is optional, not baseline

Dev Mode can be helpful for collecting better evidence, but it is **not** the baseline assumption for this appendix.

Use Dev Mode only if it is available to you and genuinely helps gather facts.
