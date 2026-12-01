# Appendix: Copy-paste Snippets

[Roadmap](./00_roadmap.md) · [Part 1](./part1_moving_a_hugging_face_space_from_zerogpu_to_paid_gpu.md) · [Part 2](./part2_fixing_zerogpu_to_paid_gpu_space_migrations.md) · [Symptom appendix](./appendix_symptom_to_cause.md)

## How to use this appendix

Use the section that matches the failure class you are looking at right now.

Quick jump:
- [Build and configuration failures](#1-build-and-configuration-failures)
- [Runtime, CUDA, and device failures](#2-runtime-cuda-and-device-failures)
- [Storage, repo, and disk problems](#3-storage-repo-and-disk-problems)
- [Access, Secrets, and private API failures](#4-access-secrets-and-private-api-failures)
- [Platform-side or rebuild-only failures](#5-platform-side-or-rebuild-only-failures)
- [Upgrade and change management](#6-upgrade-and-change-management)
- [AI and support handoff](#7-ai-and-support-handoff)

- **Build or configuration**: the Space does not build, or the app never becomes healthy after build.
- **Runtime / CUDA / device**: the app builds but fails when it starts or when it serves requests.
- **Storage / repo / disk**: the repo is too large, `/data` assumptions are wrong, or caches are in the wrong place.
- **Access / Secrets / API**: the app works in the browser but fails with tokens, private access, or programmatic calls.
- **Platform-side or rebuild-only**: restart, duplicate, or Factory Reboot changes the behavior with no code change.
- **Upgrade and change management**: the breakage started after a dependency, Python, SDK, or runtime change.
- **AI or support handoff**: you need to package clean evidence for another human or tool.

Keep the workflow narrow. Run the smallest check that confirms or disproves your current guess.


## Fast starter packs by symptom

Use these when you already know the symptom and want the **first three useful moves** without reading the whole appendix.

### Starter pack: `Building` stuck or empty build logs

1. Confirm whether even a **minimal control Space** also gets stuck.
2. Stream **build logs** and **events** before changing application code.
3. Check the forum for same-day reports before rewriting `requirements.txt`.

Start with:

```bash
curl -N -H "Authorization: Bearer $HF_TOKEN" "https://huggingface.co/api/spaces/<namespace>/<repo>/logs/build"
curl -N -H "Authorization: Bearer $HF_TOKEN" "https://huggingface.co/api/spaces/<namespace>/<repo>/events"
```

Then compare with:
- [Part 2](./part2_fixing_zerogpu_to_paid_gpu_space_migrations.md)
- [Appendix: Symptom to cause](./appendix_symptom_to_cause.md)
- [Appendix: Maintenance basics and handling change](./appendix_maintenance_basics_and_handling_change.md)

### Starter pack: source still works but the duplicate fails

1. Confirm the duplicate is on the intended hardware, not free CPU.
2. Re-check all required Secrets and Variables.
3. Compare **current** runtime state, not just requested settings.

Start with:

```python
from huggingface_hub import HfApi

api = HfApi(token="<HF_TOKEN_IF_NEEDED>")
runtime = api.get_space_runtime("<namespace>/<repo>")
print("stage:", runtime.stage)
print("hardware:", runtime.hardware)
print("requested_hardware:", runtime.requested_hardware)
print("raw:", runtime.raw)
```

Then compare with:
- [Part 1](./part1_moving_a_hugging_face_space_from_zerogpu_to_paid_gpu.md)
- [Part 2](./part2_fixing_zerogpu_to_paid_gpu_space_migrations.md)
- [Appendix: Common misconceptions](./appendix_common_misconceptions.md)

### Starter pack: `No CUDA GPUs are available` or `torch.cuda.is_available() == False`

1. Print `ACCELERATOR`, `MEMORY`, and CUDA visibility in the running app.
2. Confirm the failing code path is not calling CUDA too early.
3. Reduce to one tiny model load and one tiny inference.

Start with:

```python
import os
import torch

print("ACCELERATOR:", os.getenv("ACCELERATOR"))
print("MEMORY:", os.getenv("MEMORY"))
print("cuda available:", torch.cuda.is_available())
print("cuda device count:", torch.cuda.device_count())
```

Then compare with:
- [Part 2](./part2_fixing_zerogpu_to_paid_gpu_space_migrations.md)
- [Appendix: ZeroGPU-specific failures](./appendix_zerogpu_specific_failures.md)
- [Appendix: Symptom to cause](./appendix_symptom_to_cause.md)

### Starter pack: `Repository storage limit reached (Max: 1 GB)`

1. Distinguish **repo size** from **runtime disk** immediately.
2. Find the largest files and review whether heavy history is involved.
3. Move large assets to a model repo, dataset repo, or runtime download path.

Start with:

```bash
find . -type f -printf '%s\t%p\n' | sort -nr | head -20
df -h
du -sh . ~/.cache/huggingface 2>/dev/null
```

Then compare with:
- [Appendix: Storage and repo layout patterns](./appendix_storage_and_repo_layout_patterns.md)
- [Appendix: Symptom to cause](./appendix_symptom_to_cause.md)
- [Appendix: Further reading](./appendix_further_reading.md)

### Starter pack: `view_api()` works but prediction calls fail

1. Test with the **Python client** before assuming the app schema is fine.
2. Confirm the Space is public or that your token has the right access.
3. Use the smallest payload that can still fail.

Start with:

```python
from gradio_client import Client

client = Client("<namespace>/<repo>", token="<HF_TOKEN_IF_NEEDED>")
print(client.view_api())
# result = client.predict("hello", api_name="/predict")
```

Then compare with:
- [Part 2](./part2_fixing_zerogpu_to_paid_gpu_space_migrations.md)
- [Appendix: Using AI to help maintain HF Spaces](./appendix_using_ai_to_help_maintain_hf_spaces.md)
- [Appendix: Further reading](./appendix_further_reading.md)

### Starter pack: a restart, rebuild, or upgrade broke a previously stable Space

1. Treat the problem as **change management first**, not random breakage.
2. Record current package versions before changing anything else.
3. Change one axis at a time: Python, Gradio, Transformers, Torch stack, or runtime assumptions.

Start with:

```bash
pip freeze | sort > env.after.txt
```

```python
import importlib
for name in ["torch", "gradio", "gradio_client", "pydantic", "transformers", "huggingface_hub"]:
    try:
        module = importlib.import_module(name)
        print(name, getattr(module, "__version__", "unknown"))
    except Exception as e:
        print(name, "not importable:", e)
```

Then compare with:
- [Appendix: Maintenance basics and handling change](./appendix_maintenance_basics_and_handling_change.md)
- [Appendix: Using AI to help maintain HF Spaces](./appendix_using_ai_to_help_maintain_hf_spaces.md)
- [Appendix: Further reading](./appendix_further_reading.md)

## 1. Build and configuration failures

### Basic environment fingerprint

```python
import os
import sys
import platform

print("Python:", sys.version)
print("Platform:", platform.platform())
print("ACCELERATOR:", os.getenv("ACCELERATOR"))
print("CPU_CORES:", os.getenv("CPU_CORES"))
print("MEMORY:", os.getenv("MEMORY"))
print("SPACE_ID:", os.getenv("SPACE_ID"))
print("SPACE_HOST:", os.getenv("SPACE_HOST"))
print("HF_TOKEN present:", bool(os.getenv("HF_TOKEN")))
```

### Print key package versions

```python
import importlib

for name in ["torch", "gradio", "transformers", "diffusers", "huggingface_hub"]:
    try:
        module = importlib.import_module(name)
        print(name, getattr(module, "__version__", "unknown"))
    except Exception as e:
        print(name, "not importable:", e)
```

### README YAML sanity check for a Gradio Space

```yaml
---
title: My Space
sdk: gradio
python_version: 3.10
sdk_version: 5.29.0
app_file: app.py
---
```

### README YAML sanity check for a Docker Space

```yaml
---
title: My Docker Space
sdk: docker
app_port: 7860
startup_duration_timeout: 1h
---
```

### README placement reminder

```text
The YAML block must be the first thing in README.md.
Do not put badges, headings, or code fences above it.
```

### Minimal Gradio control Space

```python
import gradio as gr

def health():
    return "ok"

gr.Interface(fn=health, inputs=None, outputs="text").launch()
```

### Configuration error template

```text
Symptom:
The Space shows a configuration-style error or never becomes healthy.

Checks already done:
- README YAML is at the top of the file
- sdk matches the Space type
- python_version / sdk_version are intentional
- app_file or app_port matches the app
- build logs and run logs were checked separately
```

### Docker build-time Variable example

```dockerfile
ARG MODEL_REPO_ID
FROM python:3.10-slim
RUN echo "model repo is $MODEL_REPO_ID"
```

### Docker build-time Secret example

```dockerfile
RUN --mount=type=secret,id=HF_TOKEN,mode=0444,required=true \
    export HF_TOKEN=$(cat /run/secrets/HF_TOKEN) && \
    python - <<'PYCODE'
import os
print(bool(os.getenv("HF_TOKEN")))
PYCODE
```

## 2. Runtime, CUDA, and device failures

### CUDA visibility check

```python
import torch

print("cuda available:", torch.cuda.is_available())
print("cuda device count:", torch.cuda.device_count())
if torch.cuda.is_available():
    idx = torch.cuda.current_device()
    print("current device:", idx)
    print("device name:", torch.cuda.get_device_name(idx))
```

### Quick VRAM snapshot

```python
import torch

if torch.cuda.is_available():
    free_bytes, total_bytes = torch.cuda.mem_get_info()
    print("free GB:", round(free_bytes / 1024**3, 2))
    print("total GB:", round(total_bytes / 1024**3, 2))
```

### Safe device handling

```python
import torch

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# model = load_model(...)
# model = model.to(DEVICE)
# inputs = inputs.to(DEVICE)
```

### Fail fast on missing Secrets

```python
import os

required = ["HF_TOKEN", "MODEL_REPO_ID"]
missing = [k for k in required if not os.getenv(k)]
if missing:
    raise RuntimeError(f"Missing required environment variables: {missing}")
```

### Tiny smoke-test reminder

```text
Use this order:
1. one import test
2. one tiny model load
3. one tiny inference
4. one realistic inference

Do not jump directly to the heaviest prompt or the longest audio/video sample.
```

## 3. Storage, repo, and disk problems

### Basic disk inspection

```bash
df -h
du -sh . ~/.cache/huggingface 2>/dev/null
```

### Show the largest files in the repo

```bash
find . -type f -printf '%s\t%p\n' | sort -nr | head -20
```

### Check whether `/data` is actually mounted at runtime

```bash
ls -lah /data 2>/dev/null || echo "/data not available"
```

### Suggested persistent cache location

```bash
export HF_HOME=/data/.huggingface
```

### Quick repo-vs-runtime note

```text
Space repo limit and Space runtime disk are different things.
Persistent storage helps runtime data.
It does not increase the Space repo size limit.
```

### Move caches out of the repo mindset

```text
Good places for large artifacts:
- model repo
- dataset repo
- persistent /data, if deliberately enabled

Bad default place:
- committing big weights or outputs into the Space repo
```

## 4. Access, Secrets, and private API failures

### Private Space API smoke-test order

```python
from gradio_client import Client

client = Client("<namespace>/<repo>", token="<HF_TOKEN_IF_NEEDED>")
print(client.view_api())
# Only then try one tiny predict call.
# result = client.predict("hello", api_name="/predict")
```

### Python client smoke test for a public or tokened Space

```python
from gradio_client import Client

client = Client("<namespace>/<repo>", token="<HF_TOKEN_IF_NEEDED>")
print(client.view_api())
```

### Curl request placeholder for a private Space

```bash
curl -X POST \
  -H "Authorization: Bearer <HF_TOKEN>" \
  -H "Content-Type: application/json" \
  "https://<space-subdomain>.hf.space/gradio_api/call/<api-name>" \
  -d '{"data": ["<replace-with-small-test-input>"]}'
```

### OpenAPI endpoint for a public Gradio Space

```text
https://<space-subdomain>.hf.space/gradio_api/openapi.json
```

### Secret-safety reminder

```text
Never paste:
- real API keys
- real tokens
- secret env values
- Bearer headers with real credentials
- screenshots that show credentials
```

### Safe redaction example

```text
Before:
Authorization: Bearer hf_abcd1234realvalue
DB_URL=postgres://user:password@host/db

After:
Authorization: Bearer <HF_TOKEN_REDACTED>
DB_URL=<DB_URL_REDACTED>
```

## 5. Platform-side or rebuild-only failures

### Check current runtime vs requested runtime with `huggingface_hub`

```python
from huggingface_hub import HfApi

api = HfApi(token="<HF_TOKEN_IF_NEEDED>")
runtime = api.get_space_runtime("<namespace>/<repo>")
print("stage:", runtime.stage)
print("hardware:", runtime.hardware)
print("requested_hardware:", runtime.requested_hardware)
print("sleep_time:", runtime.sleep_time)
print("raw:", runtime.raw)
```

### Duplicate a Space with hardware, storage, Variables, and Secrets

```python
from huggingface_hub import HfApi

api = HfApi(token="<HF_TOKEN>")
api.duplicate_repo(
    from_id="<source-namespace>/<source-repo>",
    repo_id="<target-namespace>/<target-repo>",
    repo_type="space",
    space_hardware="t4-medium",
    space_storage="small",
    space_sleep_time=3600,
    space_variables=[{"key": "MODEL_REPO_ID", "value": "<user>/<repo>"}],
    space_secrets=[{"key": "HF_TOKEN", "value": "<secret-value>"}],
)
```

### Request hardware after duplication

```python
from huggingface_hub import HfApi

api = HfApi(token="<HF_TOKEN>")
api.request_space_hardware("<namespace>/<repo>", hardware="t4-medium", sleep_time=3600)
```

### Request or delete persistent storage

```python
from huggingface_hub import HfApi

api = HfApi(token="<HF_TOKEN>")
api.request_space_storage("<namespace>/<repo>", storage="small")
# api.delete_space_storage("<namespace>/<repo>")
```

### Keep one minimal control test for the platform itself

```text
Goal:
- confirm whether the platform/runtime is healthy before debugging the full app

Good control tests:
- minimal Gradio echo app
- tiny model load
- tiny API call
- tiny @spaces.GPU smoke test
```

### Stream run logs with SSE

```bash
curl -N \
  -H "Authorization: Bearer $HF_TOKEN" \
  "https://huggingface.co/api/spaces/<namespace>/<repo>/logs/run"
```

### Stream build logs with SSE

```bash
curl -N \
  -H "Authorization: Bearer $HF_TOKEN" \
  "https://huggingface.co/api/spaces/<namespace>/<repo>/logs/build"
```

### Stream Space events with SSE

```bash
curl -N \
  -H "Authorization: Bearer $HF_TOKEN" \
  "https://huggingface.co/api/spaces/<namespace>/<repo>/events"
```

### Stream Space metrics with SSE

```bash
curl -N \
  -H "Authorization: Bearer $HF_TOKEN" \
  "https://huggingface.co/api/spaces/<namespace>/<repo>/metrics"
```

## 6. Upgrade and change management

### Freeze package versions from a working Space or local env

```bash
pip freeze > requirements.freeze.txt
```

### Save a sorted snapshot that is easier to diff

```bash
pip freeze | sort > env.snapshot.txt
```

### Compare before and after version snapshots

```bash
diff -u env.before.txt env.after.txt || true
```

### Quick upgrade notebook for one change at a time

```text
Change scope:
- only Python / only Gradio / only Transformers / only Torch stack

Known-good state:
- commit: <commit>
- hardware: <hardware>
- python: <version>
- key packages: <versions>

Tests:
- smoke test: pass / fail
- one real input: pass / fail

Rollback target:
- previous pins: <paste>
```

### Version drift check for common Space troublemakers

```python
import importlib

for name in [
    "torch",
    "gradio",
    "gradio_client",
    "pydantic",
    "pydantic_core",
    "transformers",
    "diffusers",
    "accelerate",
    "huggingface_hub",
    "spaces",
]:
    try:
        module = importlib.import_module(name)
        print(f"{name}:", getattr(module, "__version__", "unknown"))
    except Exception as e:
        print(f"{name}: not importable -> {e}")
```

### Roll back to last known-good pins

```bash
pip install -r requirements.freeze.txt
```

### README YAML pin example

```yaml
---
title: My Space
sdk: gradio
sdk_version: 5.29.0
python_version: 3.10
---
```

### Upgrade triage reminder

```text
When a Space breaks after a restart or rebuild, do not assume your code changed.
A fresh build can resolve newer package versions or run on a changed platform state.
Treat it as change management first, debugging second.
```

## 7. AI and support handoff

If you are sending evidence to AI, pair the symptom starter packs above with the failure-class prompt templates in [Appendix: Using AI to help maintain HF Spaces](./appendix_using_ai_to_help_maintain_hf_spaces.md).

### Minimal AI handoff checklist

```text
- public source Space URL or repo ID, if available
- target visibility: public / protected / private / local-only
- build or runtime
- selected hardware
- exact error text
- relevant logs
- requirements.txt
- smallest relevant code excerpt
- whether the original source still works
- whether only the duplicate fails
```

### Bounded AI request template

```text
I am migrating a Hugging Face Space from ZeroGPU to paid GPU.

Please do only these things:
1. classify the issue as build, runtime, hardware, storage, access, or platform,
2. rank the top 3 likely causes,
3. suggest the smallest safe next check,
4. avoid broad rewrites.

Facts:
- source still works: <yes/no>
- duplicate only fails: <yes/no>
- target visibility: <public/protected/private/local-only>
- hardware: <hardware>
- torch.cuda.is_available(): <result>

Logs:
<paste here>
```

### Forum post template

```text
Title:
Duplicate of working HF Space fails after ZeroGPU -> paid GPU migration

Summary:
I duplicated a working source Space and moved the duplicate to paid GPU.
The source still works, but the duplicate fails.

Details:
- Space URL: <url>
- issue type: build / runtime
- hardware: <hardware>
- source still works: yes / no
- duplicate only fails: yes / no
- exact error: <paste>
- what I already tried: restart / Factory Reboot / pinning / re-entered Secrets

Question:
What is the most likely cause, and what is the smallest next check?
```

### GitHub issue / maintainer note template

```text
Summary
A duplicated Hugging Face Space behaves differently from the working source Space after migration from ZeroGPU to paid GPU.

Environment
- target visibility: <public/protected/private>
- hardware: <hardware>
- python: <version>
- gradio: <version>
- torch: <version>

Observed behavior
<paste short symptom summary>

Expected behavior
The duplicate should build and boot with the same repo content after required settings are restored.

Evidence
- source still works: <yes/no>
- duplicate only fails: <yes/no>
- torch.cuda.is_available(): <result>
- logs: <paste excerpt>
- recent changes: <short diff summary>
```

### Support reply request template

```text
Please review this as a Hugging Face Spaces migration problem, not a general ML problem.

Do these in order:
1. classify build vs runtime,
2. check hardware vs requested_hardware,
3. check Secrets / Variables,
4. inspect README YAML assumptions,
5. suggest the smallest reversible next step.
```

### Dev Mode commit reminder

```bash
git add .
git commit -m "Persist changes from Dev Mode"
git push
```
