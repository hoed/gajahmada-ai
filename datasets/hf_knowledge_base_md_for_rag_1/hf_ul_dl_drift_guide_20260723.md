# HF Hub Upload, Download, and Xet Transfer Drift Runbook

This guide uses a Hub transfer snapshot from **2026-07-23**. At that checkpoint, the latest stable `huggingface_hub` release was 1.24.0 (released 2026-07-17), and the latest stable `hf-xet` release was 1.5.2 (released 2026-07-16). An `hf-xet` 1.6.0 development prerelease existed on that date, but it was not used as the stable operational baseline. Do not treat these versions as permanent minimums or guarantees; verify current releases before applying incident advice.

## 0. Reader Contract

This runbook is for maintainers who see Hugging Face Hub transfers become slow, unstable, confusing, or different from older instructions. It covers uploads, downloads, command-line transfers, `huggingface_hub` Python transfers, Xet-backed transfers, HTTP fallback, cache behavior, authentication state, rate limits, and dataset format choices such as auto-converted Parquet.

This runbook is intentionally narrow. It is not a complete Hugging Face Hub guide, not a Git tutorial, not a full dataset engineering guide, not an account-plan guide, and not a replacement for official documentation. It is a recovery-oriented checklist for transfer drift.

The central idea is simple: do not debug every slow Hub transfer as a generic internet problem first. The Hub transfer stack has moved from older `hf_transfer`-era advice toward Xet-backed transfer paths. During that transition, several things can drift at the same time: client version, `hf_xet` version, Xet enablement, HTTP fallback, cache location, file size, file count, operating system, authentication state, account plan, and dataset access path.

The priorities are:

1. get the transfer to complete;
2. record enough context to explain why it completed;
3. separate transfer-path problems from auth, rate-limit, cache, filesystem, and dataset-layout problems;
4. tune for speed only after the stable path is repeatable.

The fastest path is only useful after it is repeatable and attributable.

This guide distinguishes current official behavior, dated version observations, issue reports, recommendations, and open research questions. A release-note fix establishes only the named fix; it does not prove that every transfer failure with a similar symptom has the same cause.

## 1. Fast Triage

If a transfer is slow, stalled, or behaving differently from an older guide, do this before changing many variables:

```bash
hf version
hf env
hf auth whoami
python - <<'PY'
import os, platform
print('python', platform.python_version())
print('platform', platform.platform())
print('HF_TOKEN present:', bool(os.environ.get('HF_TOKEN')))
import huggingface_hub
print('huggingface_hub', huggingface_hub.__version__)
try:
    import hf_xet
    print('hf_xet', getattr(hf_xet, '__version__', 'unknown'))
except Exception as e:
    print('hf_xet unavailable:', repr(e))
PY
```

Set environment variables before starting the command, worker, or notebook process whenever possible. In Python, set them before importing `huggingface_hub`, `datasets`, `transformers`, or another library that may import them. Start with the default adaptive Xet path, not high-performance mode:

```bash
# Default adaptive path.
hf download REPO_ID FILENAME

# Preview file count and bytes before a repository download.
hf download REPO_ID --dry-run

# Xet-disabled path, where HTTP fallback is possible.
HF_HUB_DISABLE_XET=1 hf download REPO_ID FILENAME
```

Only add this test on a high-bandwidth machine with enough memory:

```bash
# Current Xet documentation says this preset is intended for machines
# with at least 64 GB of RAM for buffering.
HF_XET_HIGH_PERFORMANCE=1 hf download REPO_ID FILENAME
```

Use equivalent `hf upload` commands for upload failures. Default adaptive concurrency is now the normal first path. Fixed upload/download concurrency is an advanced isolation tool, not a required baseline. For cache checks on current `hf` CLI versions, prefer `hf cache ls`, `hf cache prune --dry-run`, and `hf cache verify`; older cache-scan references may come from pre-v1 instructions.

Do not rely on this older flag as proof that a high-speed transfer mode was tested:

```bash
HF_HUB_ENABLE_HF_TRANSFER=1
```

In the v1-era Hub client, `hf_transfer` support was removed and this variable is ignored. Use `HF_XET_HIGH_PERFORMANCE` and `HF_HUB_DISABLE_XET` as the main Xet-era diagnostic switches.

## 2. Choose the Failure Class

When a Hub transfer is slow or stuck, classify the problem before changing many variables.

| Failure class | Typical symptom | First useful test |
|---|---|---|
| Old transfer advice | Older guides recommend `HF_HUB_ENABLE_HF_TRANSFER=1`; nothing changes. | Check `huggingface_hub` version and replace old `hf_transfer` assumptions with Xet-era tests. |
| Xet upload drift | Upload starts, bursts, then stalls or times out. | Test default, `HF_XET_HIGH_PERFORMANCE=1`, and `HF_HUB_DISABLE_XET=1` separately. |
| Xet download drift | Download reaches some point, then appears frozen, extremely slow, or silent. | Test the same file with and without Xet; record cache path, disk type, route, and client versions. |
| Misleading burst speed | Progress begins at hundreds of MB/s, then stops after a small amount. | Treat the burst as a local-buffer or path artifact until sustained network and disk activity are confirmed. |
| HTTP fallback limit | Xet is disabled, but a very large file cannot download at all. | Treat regular HTTP fallback as a diagnostic path, not a guaranteed large-file path; retry with current `hf_xet`. |
| Dataset format drift | Raw dataset download is slow, but a Parquet path is available. | Try auto-converted Parquet, split-level access, streaming, DuckDB, Polars, or column selection. |
| Cache/local state drift | Repeated attempts behave inconsistently or stall at similar points. | Check `HF_HOME`, `HF_HUB_CACHE`, `HF_XET_CACHE`, free disk, cache health, and filesystem type. |
| Account/auth drift | 401, 403, 429, rate-limit messages, anonymous-request warnings, or inconsistent CLI/API login state. | Check CLI auth, Python API auth, token propagation, account plan, shared IPs, and worker count. |
| Large folder drift | Many small files upload slowly, produce several commits, or trigger 429/errors. | Use current `hf upload`, record commit count, and distinguish expected multi-commit behavior from failure. |
| Deprecated large-folder command | `hf upload-large-folder` emits a deprecation warning or behaves differently from `hf upload`. | Move the reproduction to `hf upload`; current CLI docs say it resumes automatically on re-run. |
| Dual progress-bar drift | Network bytes advance while reconstruction is slow, or reconstruction advances after network activity falls. | Record both `downloading bytes` and `reconstructing file`; they represent different phases. |
| Incomplete snapshot | Offline or failed `snapshot_download()` raises `IncompleteSnapshotError`. | Treat this as an explicit completeness failure, not as a generic cache miss. |
| OAuth or OIDC auth drift | Login worked earlier, but a headless worker or CI upload later fails. | Record token type, expiry/refresh state, `HF_OIDC_RESOURCE`, and the actual process identity. |
| Identity-selection drift | A human token, preset token, service account, or OIDC publisher is used outside its intended boundary. | Record who owns the identity, its scope, expiry, organization policy, and whether it is interactive or automated. |
| Repository-versus-Bucket drift | Mutable checkpoints or logs are pushed into versioned repos, or release artifacts are copied into a mutable Bucket and treated as immutable. | Choose the storage surface from the retention/versioning contract before tuning transfer speed. |
| Server-side copy drift | Repo-to-Bucket copy completes with little local traffic, fails across regions, or omits small files from the server-side path. | Verify source/destination access, storage region, Xet tracking, path shape, and the destination listing. |
| Unified-copy path drift | `hf cp` places a directory under an extra nesting level or flattens one unexpectedly. | Record the exact `hf://` source and destination and compare source paths with and without a trailing slash. |
| Bucket sync drift | `hf sync` or `hf buckets sync` uploads, downloads, skips, or deletes different paths than expected. | Use `--dry-run` or generate and review a plan; record direction, comparison mode, filters, and whether `--delete` was present. |
| Non-transactional Bucket mutation | A batch upload/copy/delete fails after only part of the requested set changed. | List the destination and classify every intended operation as applied, absent, or uncertain before retrying. |
| Timeout or 5xx remote-state drift | The client reports failure after bytes or commit work may already have reached the Hub. | Check the remote repository or Bucket before retrying or deleting local state. |
| Runtime wrapper drift | `datasets`, `transformers`, notebooks, or worker processes call the Hub differently than the CLI test. | Test CLI and Python paths separately and record which process receives the token and env vars. |

Do not compare two tests unless you also record the client version, `hf_xet` version, OS, Python version, authentication state, account plan, file size, file count, cache path, and environment variables.

## 3. Mental Model: Hub Transfer Is Now a Stack

A Hub transfer is not one pipe. A slow or stuck transfer may involve several layers:

```text
user command or library call
  -> huggingface_hub / datasets / transformers / CLI / git
  -> auth and account tier
  -> Xet session path or HTTP fallback
  -> CAS / range requests / chunking / staging / reconstruction
  -> repository tree metadata cache and file snapshot cache
  -> local Xet cache, Hub cache, and filesystem
  -> network route, proxy, VPN, cloud provider, or campus network
  -> file layout and dataset format
```

A useful runbook does not ask, "Is the internet slow?" first. It asks, "Which layer changed?"

Common examples:

```text
Old flag changed:
  HF_HUB_ENABLE_HF_TRANSFER no longer tests the intended path.

Transfer path changed:
  The same file behaves differently with and without Xet.

Account context changed:
  Anonymous, Free, PRO, Team, and Enterprise traffic may not see the same limits.

Data layout changed:
  Raw JSONL or thousands of files are slow; Parquet or split-level reads are fast.

Local state changed:
  A warm cache, stale Xet cache, NFS mount, or nearly full disk changes behavior.
```

## 4. Symptom-First Recovery Recipes

### Problem: old tutorials say to enable `HF_HUB_ENABLE_HF_TRANSFER`

Older instructions often say:

```bash
HF_HUB_ENABLE_HF_TRANSFER=1 hf download ...
HF_HUB_ENABLE_HF_TRANSFER=1 hf upload ...
```

In `huggingface_hub` v1.x, this is stale advice. The official migration guide says all repositories are Xet-enabled, `hf_xet` is the default way to download and upload files, support for the `hf_transfer` optional package was removed, and `HF_HUB_ENABLE_HF_TRANSFER` is ignored. The current environment-variable docs also describe `HF_HUB_ENABLE_HF_TRANSFER` as deprecated and point users toward `HF_XET_HIGH_PERFORMANCE` for high-performance Xet behavior. Use Xet controls instead.

Use this version check first:

```bash
hf version
python - <<'PY'
import huggingface_hub
print('huggingface_hub', huggingface_hub.__version__)
try:
    import hf_xet
    print('hf_xet', getattr(hf_xet, '__version__', 'unknown'))
except Exception as e:
    print('hf_xet import failed:', repr(e))
PY
```

Then test current transfer modes explicitly:

```bash
# Default adaptive behavior.
hf download REPO_ID --repo-type model

# Xet disabled / HTTP fallback.
HF_HUB_DISABLE_XET=1 hf download REPO_ID --repo-type model

# Optional only on a high-bandwidth host with at least 64 GB RAM.
HF_XET_HIGH_PERFORMANCE=1 hf download REPO_ID --repo-type model
```

For uploads:

```bash
# Default adaptive behavior.
hf upload REPO_ID LOCAL_PATH PATH_IN_REPO

# Xet disabled / HTTP fallback.
HF_HUB_DISABLE_XET=1 hf upload REPO_ID LOCAL_PATH PATH_IN_REPO

# Optional only on a high-bandwidth host with at least 64 GB RAM.
HF_XET_HIGH_PERFORMANCE=1 hf upload REPO_ID LOCAL_PATH PATH_IN_REPO
```

If a legacy flag is left in place, you may think you have already tested a fast transfer mode when you have not.

Use this interpretation table for the first pass:

| Test result | Safe interpretation | Do not overclaim |
|---|---|---|
| Default fails, `HF_HUB_DISABLE_XET=1` completes | The Xet path, Xet cache, client version, route, or filesystem is suspicious. | Do not say Xet is globally broken. |
| Default fails, `HF_XET_HIGH_PERFORMANCE=1` completes | Default/adaptive behavior may be unsuitable for that machine or route. | Do not make high-performance mode the default everywhere. |
| `HF_HUB_DISABLE_XET=1` fails for a very large file | HTTP fallback may not support that file or route. | Do not treat Xet disablement as a universal final fix. |
| All paths fail the same way | Auth, rate limit, local disk, proxy/VPN, file layout, or backend behavior may be involved. | Do not keep toggling transfer flags without checking the rest of the stack. |


### Problem: upload starts quickly, then stalls or slows to almost zero

This is a common large-file drift symptom. It is suspicious when it appears with large `.safetensors`, GGUF files, model shards, large dataset shards, or first-time uploads.

First capture a baseline:

```bash
hf version
hf auth whoami
hf env
```

Then test the default and fallback paths separately. Add high-performance mode only when the host meets its memory and bandwidth assumptions:

```bash
# Baseline: current adaptive default.
hf upload REPO_ID LOCAL_PATH PATH_IN_REPO

# Xet disabled / HTTP fallback.
HF_HUB_DISABLE_XET=1 hf upload REPO_ID LOCAL_PATH PATH_IN_REPO

# Optional only on a high-bandwidth host with at least 64 GB RAM.
HF_XET_HIGH_PERFORMANCE=1 hf upload REPO_ID LOCAL_PATH PATH_IN_REPO
```

If the fallback is slower but completes, use it to recover the upload first. Treat speed tuning as a second phase.

If the Xet path bursts and then fails, look for Xet/CAS timeout signatures such as `upload_xorb`, `IncompleteBody`, timeout near a fixed duration, or repeated retry behavior. In Xet issue threads, large upload behavior has been tied to timeout and request behavior, not just raw bandwidth.

### Problem: download bursts fast, then appears frozen

A very fast initial burst does not prove the transfer path is healthy. Some Xet-backed download reports show high apparent early throughput followed by a complete stall after a small amount of transferred data.

Use paired tests:

```bash
# Xet default or enabled path.
hf download REPO_ID FILENAME --repo-type model

# Disable Xet to isolate the path.
HF_HUB_DISABLE_XET=1 hf download REPO_ID FILENAME --repo-type model
```

If `HF_HUB_DISABLE_XET=1` is stable but slower, the problem is likely not a generic internet failure. It may be Xet path, cache, filesystem, OS, client version, or route-specific behavior.

Do not stop at one observation. Record:

```text
repo_id
filename
file size
huggingface_hub version
hf_xet version
Python version
OS and filesystem
cache location
free disk space
authenticated or anonymous
account plan
environment variables
whether browser/wget/API behavior differs
```

### Problem: progress reaches 99-100%, then slows dramatically

Late-stage slowness can be confusing because most bytes appear complete. Do not assume the file is healthy until the command exits successfully and the local file is usable.

Check:

```text
- is network still active?
- is disk still writing?
- is CPU busy hashing or reconstructing?
- is cache or staging growing?
- does the same point repeat after restart?
- does disabling Xet change the final-stage behavior?
```

If the file is a shard in a multi-file model, verify all shards completed. One missing shard can later look like a model-loading problem rather than a transfer problem.

### Problem: disabling Xet fixes one file but breaks another

`HF_HUB_DISABLE_XET=1` is an isolation test, not a universal final solution. For very large files, the regular HTTP path may be unavailable, inefficient, or route-limited, and `hf_xet` may be required. Treat exact size thresholds as issue-specific unless confirmed in current official documentation or by a current maintainer response.

The safe interpretation is:

```text
HF_HUB_DISABLE_XET=1 works:
  Xet path is suspicious for this file, route, cache, or client version.

HF_HUB_DISABLE_XET=1 fails on a very large file:
  the HTTP fallback path may not support that file size; test with current hf_xet.
```

Do not write a runbook or script that permanently disables Xet for every case. Use it to isolate a failure, then decide whether the stable path or the Xet path is appropriate for that file.

### Problem: dataset download is slow but not obviously stuck

Dataset transfer speed can be dominated by file format and access path. A raw repository download of CSV, JSON, JSONL, or many small files can be much slower than reading auto-converted Parquet shards or only the split and columns you need.

Try this diagnostic path:

```bash
# Inspect repository files through the Python API.
python - <<'PY'
from huggingface_hub import HfApi
for path in HfApi().list_repo_files('DATASET_REPO', repo_type='dataset'):
    print(path)
PY
```

Then check whether auto-converted Parquet exists. Hugging Face Dataset Viewer exposes Parquet conversion endpoints for supported datasets. In some workflows, the `@~parquet` revision can access the converted Parquet branch (`refs/convert/parquet`). Remember that conversion may be unavailable or partial; for large non-Parquet datasets, the generated Parquet representation may cover only part of the dataset.

```bash
# List auto-converted Parquet files if available.
hf datasets parquet DATASET_REPO
```

Practical alternatives:

```text
- Use datasets streaming when you do not need the whole dataset locally.
- Use auto-converted Parquet when available.
- Read only the needed split.
- Read only the needed columns.
- Use DuckDB or Polars against Parquet when appropriate.
- Avoid cloning or downloading the entire raw repository if the task is analytical.
```

Key point: not every slow dataset download is a network problem. It can be a dataset layout problem.

### Problem: `load_dataset()` hangs but direct Hub paths differ

This is a cross-layer failure. `datasets.load_dataset()` can involve Hub metadata, file resolution, cache, Arrow/Parquet materialization, streaming choices, and Xet-backed file transfer.

Test separately:

```bash
python - <<'PY'
import datasets, huggingface_hub
print('datasets', datasets.__version__)
print('huggingface_hub', huggingface_hub.__version__)
PY
```

```bash
# Direct Hub test.
hf download DATASET_REPO --repo-type dataset

# Xet disabled direct test.
HF_HUB_DISABLE_XET=1 hf download DATASET_REPO --repo-type dataset
```

Then test the dataset library path with the same environment variables:

```bash
HF_HUB_DISABLE_XET=1 python - <<'PY'
from datasets import load_dataset
# Replace with the minimal split/config that reproduces the issue.
ds = load_dataset('DATASET_REPO', split='train', streaming=True)
print(ds)
PY
```

If direct Hub download works but `load_dataset()` hangs, record both results. The issue may sit at the intersection of transfer, dataset script, format conversion, cache, and streaming/materialization.

### Problem: 429 or rate-limit behavior appears

Rate-limit problems are different from Xet stalls, but they often appear in the same workflows.

First check authentication:

```bash
hf auth whoami
python - <<'PY'
from huggingface_hub import HfApi
try:
    print(HfApi().whoami())
except Exception as e:
    print(type(e).__name__, e)
PY
```

Then check whether your token is actually present in the process that performs the transfer:

```bash
python - <<'PY'
import os
print('HF_TOKEN present:', bool(os.environ.get('HF_TOKEN')))
PY
```

If many workers download the same model or dataset, do not let every worker hit the Hub independently. Pre-download once to a shared cache or local directory, then use local files:

```python
from huggingface_hub import snapshot_download

snapshot_download(
    repo_id='org/repo',
    local_dir='/srv/hf-cache/org-repo',
)
```

Then load locally:

```python
from transformers import AutoModelForCausalLM

model = AutoModelForCausalLM.from_pretrained(
    '/srv/hf-cache/org-repo',
    local_files_only=True,
)
```

For repeated jobs, prefer controlled pre-download, shared cache, and `local_files_only=True` over many independent Hub requests.

### Problem: CLI auth and Python auth disagree

Do not assume that the CLI and Python API see the same token. In notebooks, Colab, Kaggle, CI, containers, and servers, the token source can differ between shell commands and Python processes.

Run both:

```bash
hf auth whoami
```

```bash
python - <<'PY'
from huggingface_hub import HfApi
try:
    print(HfApi().whoami())
except Exception as e:
    print(type(e).__name__, e)
PY
```

If they disagree, record:

```text
HF_TOKEN
HF_TOKEN_PATH
HF_STORED_TOKENS_PATH
HF_HOME
HF_HUB_CACHE
shell type
notebook/runtime type
whether the command runs in a subprocess
whether secrets are injected only into Python
```

### Problem: many small files upload slowly or hit 429

A huge number of files can stress the Hub through request count, metadata operations, commit design, and local filesystem overhead. This is not the same problem as one 40 GB file stalling.

Try:

```text
- reduce file count if possible;
- use shards rather than thousands of tiny files;
- group tiny artifacts into archives only when that does not damage downstream usability;
- use folder-oriented upload rather than repeated single-file upload;
- avoid every worker uploading independently;
- use fewer commits for large initial imports;
- record whether the issue is API rate limit, upload throughput, or commit overhead.
```

Do not blindly split one large file into thousands of small files. That can trade a transfer-size problem for a request-count problem.


### Problem: `hf upload` creates several commits or resumes differently than older instructions

Starting with `huggingface_hub` 1.20.0, current `hf upload` and `upload_folder()` use a streamed Xet-backed multi-commit pipeline for folder uploads. Large folders can be split into adaptive batches, while small folders can still result in one commit. Re-running the same command is the supported recovery action: already committed files are skipped and already uploaded chunks can be deduplicated by Xet.

This changes the incident questions:

```text
Expected current behavior:
  one command may create multiple commits;
  a retry may continue without a local resume-state file;
  already committed files may be skipped;
  Xet may avoid retransferring already known chunks.

Suspicious behavior:
  the same committed files are repeatedly uploaded;
  no new commit appears after bytes finish;
  retry starts from zero and transfers the same bytes again;
  a PR/revision workflow behaves differently from a direct main-branch upload.
```

Capture the commit URLs or hashes produced by every retry. Do not diagnose multiple commits by itself as repository corruption.

Current boundary: `upload_folder(create_pr=True)` opens a PR against `main`; it is not a generic way to open a folder-upload PR against an arbitrary revision. Test branch and PR behavior separately from direct uploads.

### Problem: an old procedure still uses `hf upload-large-folder`

The current CLI marks `hf upload-large-folder` as deprecated and directs users to `hf upload`, which now handles very large folders and resumes automatically on re-run.

Use:

```bash
hf upload ORG_OR_USER/REPO ./large_folder .
```

Do not preserve `hf upload-large-folder` merely because it was once the dedicated large-folder path. Keep it only when reproducing a legacy failure, and label that reproduction as legacy-command evidence.

### Problem: two download progress bars disagree

Current Xet downloads can show separate phases:

```text
downloading bytes:
  network transfer into buffers;

reconstructing file:
  writing buffered chunks into the final local file.
```

A slow reconstruction bar with active disk I/O points toward storage, filesystem, antivirus, or reconstruction pressure more than raw network throughput. A network bar that stops while reconstruction continues may be normal draining of buffered data. A true stall is more likely when both bars stop and network, disk, cache, and CPU activity remain flat.

Do not compare a current dual-bar run directly with a pre-1.23 single-bar screenshot without noting the client version. `huggingface_hub` 1.24.0 also corrected aggregate Xet download-rate reporting, so a displayed speed difference can be instrumentation drift rather than a real transfer regression.

### Problem: `snapshot_download()` now raises `IncompleteSnapshotError`

From `huggingface_hub` 1.22.0, repository file listings can be cached under a `trees/` directory. When the Hub is unavailable and the requested local snapshot is incomplete, `snapshot_download()` raises `IncompleteSnapshotError` instead of silently returning a partial folder.

Treat this as a useful safety boundary:

```python
from huggingface_hub import IncompleteSnapshotError, snapshot_download

try:
    path = snapshot_download("ORG_OR_USER/REPO", local_files_only=True)
except IncompleteSnapshotError as exc:
    print("Incomplete local snapshot:", exc.snapshot_path)
    raise
```

Do not catch the exception and continue as though the snapshot were complete. Use `allow_patterns` or `ignore_patterns` when a deliberately partial snapshot is the intended contract.

### Problem: download or upload appears to hang on retries with a recent Xet stack

As of the 2026-07-22 recheck, `hf-xet` 1.5.2 is the current release. Its release notes describe a fix for an HTTP retry-configuration bug that could cause apparent hangs on poor networks after a request was retried more than twice. `hf-xet` 1.5.1 fixed missing final progress updates and a shutdown panic.

Therefore, record the exact `hf_xet` version before applying older stall workarounds. When the symptom matches repeated HTTP retries or a progress bar that never emits its final update, retest with a current compatible `huggingface_hub`/`hf-xet` pair before permanently disabling Xet.

This version-specific observation does not establish that every hang is fixed by 1.5.2.

### Problem: login worked earlier, but a later worker or CI transfer is unauthorized

Current `hf auth login` can use browser-based OAuth device login. The 1.20.0 release notes state that OAuth access tokens expire after 30 days and use a refresh token; `get_token()` refreshes them when less than a day remains. For CI/CD, Trusted Publishers can exchange OIDC identity for a short-lived, repo-scoped token by setting `HF_OIDC_RESOURCE`.

Capture:

```bash
hf auth list
hf auth whoami
```

```text
auth method: pasted user token / browser OAuth / OIDC / notebook secret
token visible to the failing process: yes/no/unknown
auth list expiry shown: value or not applicable
HF_OIDC_RESOURCE: value or unset
long-running process restarted after auth change: yes/no
```

Do not paste tokens into the incident report. A shell that can refresh OAuth does not prove a detached worker, container, subprocess, or old process has refreshed credentials.

### Problem: the data is already on the Hub but now needs mutable working storage

Do not download a large repository to the operator machine only to upload the same content into a Storage Bucket when the supported server-side path fits the job. Current Bucket documentation allows Xet-tracked files to be copied from a model, dataset, Space, or Bucket into a destination Bucket by migrating content hashes rather than re-uploading bytes.

```bash
hf buckets cp \
  hf://datasets/ORG_OR_USER/SOURCE_REPO/data \
  hf://buckets/ORG_OR_USER/DEST_BUCKET/data
```

```python
from huggingface_hub import HfApi

HfApi().copy_files(
    "hf://datasets/ORG_OR_USER/SOURCE_REPO/data",
    "hf://buckets/ORG_OR_USER/DEST_BUCKET/data",
)
```

Apply these boundaries:

```text
source permission:
  read access required;

destination permission:
  write access required;

storage region:
  source and destination must be in the same region for server-side copy;

Xet tracking:
  Xet-tracked content uses the server-side hash path;
  small non-Xet files can still be downloaded and re-uploaded by the operation;

direction:
  repository-or-Bucket -> Bucket is supported;
  Bucket -> Git-based repository without re-upload is not currently supported;

retention semantics:
  a Bucket is mutable and non-versioned;
  the copy is not evidence of a versioned release, immutable backup, or preserved Git history.
```

Because the main Xet content path is server-side, low local NIC usage is not a failure signal. That is an inference from the documented no-download/no-re-upload path. Verify completion by listing the destination and comparing expected paths and sizes:

```bash
hf buckets list ORG_OR_USER/DEST_BUCKET/data -R -h
```

Do not call the operation complete merely because the command returned success. For important data, verify a representative object or downstream read as well.

### Problem: `hf cp` or `hf sync` changed the wrong paths

The current CLI exposes one unified copy operation as `hf cp`, with `hf repos cp` and `hf buckets cp` as aliases. For directory copies, the source's trailing slash changes the path shape in an rsync-like way:

```bash
# Copies the directory itself under the destination.
hf cp \
  hf://buckets/ORG_OR_USER/SOURCE/logs \
  hf://buckets/ORG_OR_USER/DEST/

# Copies only the directory contents into the destination.
hf cp \
  hf://buckets/ORG_OR_USER/SOURCE/logs/ \
  hf://buckets/ORG_OR_USER/DEST/
```

Before a large copy, record the literal source and destination URI, including the trailing slash. Verify a small prefix first when an extra directory level would be expensive to repair.

For a local-directory-to-Bucket or Bucket-to-local synchronization, use `hf sync` or its identical `hf buckets sync` form. Synchronization compares the source and destination and transfers files it considers changed. Current documentation says the default comparison uses both file size and modification time. This is a transfer-selection rule, not a cryptographic equality check.

```bash
# Preview without changing either side.
hf sync ./checkpoints hf://buckets/ORG_OR_USER/BUCKET/checkpoints --dry-run

# Produce a reviewable JSONL plan, then apply exactly that plan.
hf sync ./checkpoints hf://buckets/ORG_OR_USER/BUCKET/checkpoints \
  --plan sync-plan.jsonl
hf sync --apply sync-plan.jsonl
```

Apply these safety boundaries:

```text
direction:
  sync is local directory <-> Bucket;
  do not assume it is a repository synchronization command;

comparison:
  default selection uses size and modification time;
  clock drift or preserved timestamps can change the selected operations;
  verify checksums separately when content identity matters;

delete behavior:
  default sync adds or updates and does not delete extraneous destination files;
  --delete can remove remote Bucket files or local files, depending on direction;
  a Bucket is mutable and non-versioned, so remote deletion is not a Git revert;

filter behavior:
  record include, exclude, filter-file, existing, and ignore-existing rules;
  treat first-match filter ordering as part of the incident context;

execution:
  use dry-run or plan/apply before destructive or high-volume changes;
  preserve the plan and post-operation listing when the operation matters;

partial mutation:
  batch Bucket operations are documented as non-transactional;
  after an error, assume a mixed result until destination inspection proves otherwise.
```

After any failed or interrupted sync, do not immediately rerun with `--delete`. First compare the plan, local tree, destination listing, and a representative checksum. Re-running an incompletely understood destructive sync can convert a recoverable partial result into data loss.

### Problem: an upload, commit, or copy times out or returns 5xx after work may have completed

A client-visible timeout is not always proof that the remote operation was rolled back. Official Hub storage guidance notes that a commit request can time out client-side while the server still completes it. Treat this as a remote-state verification problem before treating it as a clean failure.

For a repository, check the expected revision and files through the Hub UI or API:

```python
from huggingface_hub import HfApi

api = HfApi()
print(api.list_repo_files("ORG_OR_USER/REPO", repo_type="dataset", revision="main"))
```

For a Bucket:

```bash
hf buckets list ORG_OR_USER/BUCKET/PREFIX -R -h
```

Record:

```text
operation and destination
client exception class and HTTP status
Request ID if present
last reported commit URL or hash
expected path count and total size
remote listing after the failure
representative checksum or open/read result
whether a retry created duplicates or extra commits
```

Only retry after classifying remote state as absent, partial, or complete. Avoid deleting local staging or starting a different upload shape until that check is captured.

## 5. What Changed: From hf_transfer-Era Advice to the Current Xet Stack

Older Hub performance advice often revolved around `hf_transfer`, especially for faster downloads or uploads. That advice became stale as Hub storage and transfer moved to Xet-backed paths.

The first major boundary is `huggingface_hub` v1.0. The v1 migration documentation says that Hub repositories are Xet-enabled, `hf_xet` is the default transfer implementation, the optional `hf_transfer` package was removed, and `HF_HUB_ENABLE_HF_TRANSFER` is ignored.

The next operational boundaries are also important:

| Version and date | Transfer-relevant change | Diagnostic consequence |
|---|---|---|
| `huggingface_hub` 1.18.0 — 2026-06-05 | Unified `hf cp` for local, repository, and Bucket copy paths, plus broader storage reporting. | Record source/destination URI and trailing-slash semantics instead of assuming each alias has different behavior. |
| `huggingface_hub` 1.19.0 — 2026-06-11 | `hf://` URIs; OIDC Trusted Publisher auth; migration to the session-based Xet API requiring `hf-xet >=1.5.0`. | Record URI parsing, auth source, and compatible Xet version. |
| `huggingface_hub` 1.20.0 — 2026-06-18 | Browser OAuth login; streamed, resumable, stateless, multi-commit `hf upload` / `upload_folder()`. | Multiple commits and retry-from-another-machine can be expected behavior. |
| `huggingface_hub` 1.22.0 — 2026-07-03 | Repository `trees/` cache; explicit `IncompleteSnapshotError`; cache pruning of `.incomplete` files. | Offline partial snapshots no longer silently look complete. |
| `huggingface_hub` 1.23.0 — 2026-07-09 | Dual Xet download/reconstruction progress bars; Windows path-filter regression from 1.22 fixed. | Interpret network and reconstruction separately; upgrade before diagnosing skipped Windows files. |
| `hf-xet` 1.5.2 — 2026-07-16 | HTTP retry fix for apparent hangs after repeated retries. | Version-check before applying persistent Xet-disable workarounds. |
| `huggingface_hub` 1.24.0 — 2026-07-17 | Aggregate Xet download-rate display fixed. | Displayed throughput may drift across versions even when real throughput does not. |

A development prerelease tag is not the same as the latest stable operational release. If an automated version check sorts tags lexically or selects prereleases, record that explicitly before comparing behavior with the stable pair.

This is why old snippets can mislead users:

```bash
# Old mental model. In v1-era clients, do not assume this does anything useful.
HF_HUB_ENABLE_HF_TRANSFER=1 hf upload ...
```

Use the current default first:

```bash
hf upload ORG_OR_USER/REPO LOCAL_PATH PATH_IN_REPO
hf download ORG_OR_USER/REPO FILENAME
```

Then isolate one variable at a time:

```bash
# Xet disabled / HTTP fallback where available.
HF_HUB_DISABLE_XET=1 hf download ORG_OR_USER/REPO FILENAME

# High-performance preset only on a high-bandwidth host with at least 64 GB RAM.
HF_XET_HIGH_PERFORMANCE=1 hf download ORG_OR_USER/REPO FILENAME
```

Do not make the high-performance preset the universal second step on low-memory machines. Current Xet documentation says the default adaptive controller is intended to saturate most network paths without tuning.

## 6. Why Xet Drift Can Feel Strange

Xet-backed transfers can feel unintuitive because the system is not just streaming one file from one URL. It may involve a shared session, chunking, range requests, deduplication, local staging, cache reuse, reconstruction, adaptive concurrency, and separate progress reporting for network transfer and local file reconstruction.

That means several observations can be true at the same time:

```text
- the first seconds look fast;
- the progress bar later appears stuck;
- the cache grows but the final file is not complete;
- disabling Xet makes one transfer stable but makes another very large file unavailable;
- upgrading hf_xet fixes one environment but not another route;
- a browser download behaves differently from huggingface_hub;
- a dataset Parquet path is faster than raw repository download.
```

This is why the runbook focuses on paired tests and recorded context rather than one magic flag.

## 7. Required Diagnostic Capture

Before opening an issue, changing account plan, reinstalling clients, or rewriting the repository layout, capture a minimal diagnostic block.

```bash
hf version
hf env
hf auth whoami
```

```bash
python - <<'PY'
import os, platform
print('python', platform.python_version())
print('platform', platform.platform())
print('HF_TOKEN present', bool(os.environ.get('HF_TOKEN')))
print('HF_OIDC_RESOURCE', os.environ.get('HF_OIDC_RESOURCE'))

import huggingface_hub
print('huggingface_hub', huggingface_hub.__version__)
try:
    import hf_xet
    print('hf_xet', getattr(hf_xet, '__version__', 'unknown'))
except Exception as e:
    print('hf_xet unavailable:', repr(e))

for key in [
    'HF_HOME',
    'HF_HUB_CACHE',
    'HF_XET_CACHE',
    'HF_HUB_DISABLE_XET',
    'HF_XET_HIGH_PERFORMANCE',
    'HF_XET_FIXED_UPLOAD_CONCURRENCY',
    'HF_XET_FIXED_DOWNLOAD_CONCURRENCY',
    'HF_XET_NUM_CONCURRENT_RANGE_GETS',
    'HF_XET_RECONSTRUCT_WRITE_SEQUENTIALLY',
    'HF_XET_CHUNK_CACHE_SIZE_BYTES',
    'HF_XET_SHARD_CACHE_SIZE_LIMIT',
    'HF_HUB_DOWNLOAD_TIMEOUT',
    'HF_HUB_ETAG_TIMEOUT',
    'HF_HUB_OFFLINE',
    'HF_HUB_DISABLE_SYMLINKS',
    'HF_OIDC_RESOURCE',
]:
    print(key, os.environ.get(key))
PY
```

Also record:

```text
operation: upload / download / dataset load / snapshot_download / hf CLI / Git
repo type: model / dataset / space
repo visibility: public / private / gated
file size: largest file and total size
file count: approximate number of files
file layout: one huge file / shards / many small files / dataset raw files / Parquet
OS: Windows / Linux / macOS / WSL / Colab / Kaggle / CI / server
filesystem: local SSD / HDD / NFS / network drive / container volume
network: home / cloud / campus / corporate proxy / VPN / GCP / AWS / Azure
account state: anonymous / Free / PRO / Team / Enterprise
worker count: one process / many workers / distributed job
cache state: new cache / warm cache / moved cache / nearly full disk / incomplete files present
auth method: pasted token / browser OAuth / OIDC / notebook secret / unknown
progress shape: one bar / dual download-and-reconstruction bars / quiet mode
commit shape for upload: one commit / multiple commits / no commit after transfer
```

## 8. Environment Variable Checklist

| Variable | Use | Caution |
|---|---|---|
| `HF_HUB_DISABLE_XET=1` | Disable `hf-xet` when available, to isolate Xet path problems. | Diagnostic switch, not a universal final fix; very large files may need Xet. |
| `HF_XET_HIGH_PERFORMANCE=1` | Apply a preset that increases concurrency, buffers, and parallel file limits. | Current Xet docs target high-bandwidth machines with at least 64 GB RAM; less memory may degrade performance. |
| `HF_XET_FIXED_UPLOAD_CONCURRENCY` | Pin upload concurrency and bypass the adaptive controller. | Advanced Xet tuning; use small controlled values first and compare with the default adaptive path. |
| `HF_XET_FIXED_DOWNLOAD_CONCURRENCY` | Pin download concurrency and bypass the adaptive controller. | Advanced Xet tuning; record the value and revert to default after the experiment. |
| `HF_XET_NUM_CONCURRENT_RANGE_GETS` | Tune concurrent range GETs per file for Xet downloads. | Dated 2026-07-22: default is 16; change only in a controlled comparison. |
| `HF_XET_RECONSTRUCT_WRITE_SEQUENTIALLY` | Make reconstruction writes sequential, useful to test HDD or slow-disk behavior. | Mainly relevant when disk seek behavior is the bottleneck. |
| `HF_XET_CHUNK_CACHE_SIZE_BYTES` | Enable or size the local chunk cache used on the download path. | Dated 2026-07-22: default is `0`; current docs suggest 10 GB or more when deliberately enabling it, while one-off transfers can be faster with it disabled. |
| `HF_XET_SHARD_CACHE_SIZE_LIMIT` | Size the shard cache used on the upload path. | Dated 2026-07-22: default soft limit is 4,000,000,000 bytes; useful for repeated uploads, not a first-time failure guarantee. |
| `HF_XET_CACHE` | Move Xet cache to a suitable disk. | Prefer fast local SSD/NVMe; avoid unstable network mounts for heavy transfers. |
| `HF_HOME` | Move the whole HF home/cache root. | Changes token/cache locations; document it before comparing tests. |
| `HF_HUB_CACHE` | Move standard Hub cache. | Do not confuse Hub cache and Xet cache. |
| `HF_HUB_DOWNLOAD_TIMEOUT` | Adjust HTTP download timeout. | Does not solve every Xet/CAS timeout. |
| `HF_HUB_ETAG_TIMEOUT` | Adjust metadata timeout. | Metadata timeout is different from large file transfer. |
| `HF_TOKEN` | Pass token to the actual process. | Do not print the token value in logs. |
| `HF_HUB_DISABLE_IMPLICIT_TOKEN` | Avoid implicit token use in some tests. | Can hide private resources and change listing behavior; document it. |
| `HF_OIDC_RESOURCE` | Request a short-lived repo- or namespace-scoped token through a configured Trusted Publisher. | CI-only when the publisher is configured; record the resource without exposing token material. |
| `HF_HUB_OFFLINE=1` | Force cache-only access and skip Hub HTTP checks. | A missing or incomplete snapshot should fail; do not use it to conceal a required online refresh. |
| `HF_HUB_DISABLE_SYMLINKS=1` | Force a degraded no-symlink Hub cache. | Can duplicate huge files; use only for filesystems that cannot handle symlinks reliably. |
| `HF_DEBUG=1` | Emit more debug information and cURL-like request logs. | Logs can include sensitive URLs or headers; sanitize before sharing. |

Set environment variables before starting the command or worker process. In Python scripts and notebooks, set them before importing `huggingface_hub`, `datasets`, `transformers`, or any library that may import the Hub client, so every layer sees the same transfer settings.


## 9. Upload Drift Details

### Single large file

Large model files, `.safetensors`, GGUF files, and dataset shards can trigger Xet path issues, route-specific stalls, timeout behavior, or fallback limitations.

Recommended order:

```text
1. Try the default adaptive upload once and record behavior.
2. Verify a current compatible huggingface_hub / hf_xet pair.
3. Try HF_HUB_DISABLE_XET=1 as a stability test where fallback is possible.
4. On a >=64 GB high-bandwidth host, optionally test HF_XET_HIGH_PERFORMANCE=1.
5. If Xet fails and HTTP fallback completes, recover with the stable path while retaining diagnostics.
6. If HTTP fallback cannot handle the file, retry current Xet with a fresh local cache and one controlled route.
7. If all paths fail, reduce variables: different OS, different network, smaller test file, fresh cache.
```

### Large folder or many files

Current default: use `hf upload`, not the deprecated `hf upload-large-folder`. Since `huggingface_hub` 1.20.0, a large folder can be streamed through a resumable, stateless, Xet-backed multi-commit pipeline. Re-run the same command after interruption before inventing a custom resume database.

A folder with many small files may fail for reasons unrelated to raw bandwidth. You may be hitting request count, commit overhead, local filesystem overhead, or metadata handling.

Recommended order:

```text
1. Count files and total size.
2. Use `hf upload REPO LOCAL_FOLDER PATH_IN_REPO` rather than repeated single-file calls.
3. Record whether the client creates one or several adaptive commits.
4. Re-run the identical command once to test current stateless resume behavior.
5. Avoid per-worker upload.
6. Consider sharding small files into larger logical groups when downstream usability permits.
7. If 429 occurs, treat it as rate-limit/request-count drift first.
```

### Resume and restart behavior

For large transfers, resume behavior is part of the diagnosis. Current `hf upload` folder resume is designed to be stateless: already committed files are detected, and Xet deduplication can avoid retransferring known chunks. If a restart loses committed progress or retransfers the same content, record that separately from transfer speed.

Use a small reproducible test whenever possible:

```text
- same file;
- same client versions;
- same env vars;
- same cache path;
- interrupted once at a known point;
- restarted once;
- note whether data is reused or resent.
```

### Commit design

For large repositories, transfer may complete but the commit step may fail or time out. Distinguish these states:

```text
bytes uploaded but commit fails:
  likely commit/request/server-timeout or repository-scale problem;

bytes never finish uploading:
  likely transfer path, network, cache, disk, or file-size problem;

many small files finish slowly:
  likely request-count, metadata, or filesystem overhead;

same large file re-uploads after restart:
  likely resume/staging/cache/version behavior;

multiple commits appear after one folder command:
  expected on sufficiently large folders in current clients unless another failure is present.
```

### Bucket upload and synchronization

Do not substitute Bucket sync for repository publication. Use it when the destination is mutable working storage and versioned Git history is not required.

For a high-value directory upload:

```text
1. Confirm the destination is a Bucket, not a repository URI.
2. Run a dry-run or generate a plan.
3. Review uploads, skips, and deletes separately.
4. Record include/exclude and comparison options.
5. Apply the reviewed plan.
6. List the destination recursively.
7. Verify representative content independently when integrity matters.
```

A sync plan explains what the client intends to do under its comparison rules. It is not proof that source and destination are byte-identical, and it is not a transaction log guaranteeing all operations committed atomically.

## 10. Download Drift Details

### Large model files

Large model downloads may involve `snapshot_download`, `hf_hub_download`, `transformers.from_pretrained`, `datasets.load_dataset`, or the `hf` CLI. Each route can load authentication, cache, and Xet settings differently.

Preview before transferring when the repository is large:

```bash
hf download REPO_ID --dry-run
```

Compare these paths:

```bash
# CLI.
hf download REPO_ID FILENAME

# Python direct Hub API.
python - <<'PY'
from huggingface_hub import hf_hub_download
print(hf_hub_download('REPO_ID', 'FILENAME'))
PY

# Xet disabled.
HF_HUB_DISABLE_XET=1 hf download REPO_ID FILENAME
```

If a browser or `wget` path behaves differently from `huggingface_hub`, treat this as client/transfer-path drift, not just a network issue.

### Progress bar looks stuck

Current Xet-aware clients can report `downloading bytes` and `reconstructing file` separately. Older clients may show one bar, and `huggingface_hub` 1.24.0 corrected aggregate Xet rate display. A progress bar that appears silent is not always a dead transfer, but it should be checked with the exact client version recorded.

Check system activity:

```text
- network receive/send rate;
- disk write rate;
- CPU usage;
- cache directory growth;
- whether the same byte count repeats for many minutes;
- whether the network and reconstruction bars are both flat;
- whether `.incomplete` files continue growing;
- debug logs if safe to enable.
```

If there is no network activity, no disk activity, and no cache growth, it is more likely to be stuck.

### Browser, CLI, and Python disagree

Treat disagreement as useful evidence.

```text
Browser succeeds, huggingface_hub fails:
  suspect client version, Xet path, auth path, cache, or Python runtime.

CLI succeeds, Python fails:
  suspect Python process env vars, token source, library version, or wrapper library.

Python succeeds, CLI fails:
  suspect shell token state, PATH, virtualenv mismatch, or CLI using another installation.

HTTP fallback succeeds, Xet fails:
  suspect Xet path, cache, route, hf_xet version, or local filesystem.

Xet succeeds, HTTP fallback fails:
  suspect large-file requirements or HTTP path limitation.
```

## 11. Dataset and Parquet Path Drift

Dataset transfers have two separate questions:

```text
1. How are bytes transferred?
2. Which bytes are you asking for?
```

A raw dataset repository can contain many JSON, CSV, image, archive, or shard files. A task may not require the raw repository layout. It may be faster and more stable to access an auto-converted Parquet representation, a specific split, a subset of columns, or a streaming view.

Try this sequence:

```text
1. Check whether the dataset has auto-converted Parquet files.
2. If using analytics, prefer Parquet with DuckDB, Polars, pandas, or datasets streaming.
3. If training, read only the split and columns needed.
4. Avoid full repo clone/download unless the raw layout is required.
5. If load_dataset hangs only with Xet, test HF_HUB_DISABLE_XET=1 and record datasets version.
```

Example diagnostic:

```bash
python - <<'PY'
import datasets, huggingface_hub
print('datasets', datasets.__version__)
print('huggingface_hub', huggingface_hub.__version__)
PY
```

If the Parquet path is much faster, document that the fix is a format/access-path change, not a network-speed fix.

Useful access patterns:

```text
hf datasets parquet DATASET_REPO
hf://datasets/namespace/dataset@~parquet/path/to/file.parquet
Dataset Viewer /parquet endpoint
streaming=True in datasets when local materialization is unnecessary
```

## 12. Cache and Local Filesystem Drift

Hub transfers are not stateless. The standard Hub cache and Xet cache can affect speed, retries, deduplication, and apparent progress.

Important paths:

```text
HF_HOME
HF_HUB_CACHE
HF_XET_CACHE
~/.cache/huggingface/hub
~/.cache/huggingface/xet
```

Xet cache includes local state such as chunk cache, shard cache, and staging areas. If cache is on a slow disk, network filesystem, nearly full disk, antivirus-scanned directory, or unstable mount, transfers can behave badly.

Checklist:

```bash
# Show configured environment.
hf env

# Inspect cache summary on current hf CLI versions.
hf cache ls
hf cache ls --revisions

# Verify cached files when corruption is suspected.
hf cache verify REPO_ID

# Dry-run cache pruning. This also previews interrupted-download cleanup.
hf cache prune --dry-run
```

Current cache boundaries:

```text
Hub cache:
  refs / blobs / snapshots / trees / .no_exist

Xet cache:
  chunk_cache / shard_cache / staging

Interrupted downloads:
  .incomplete blobs are reported by `hf cache ls` and removed by `hf cache prune`.
```

`trees/` is a repository file-list cache keyed by immutable commit. It can reduce repeated metadata calls and lets `snapshot_download()` detect an incomplete local snapshot. Do not delete it as a generic speed fix without first preserving the incident context.

Rules:

```text
- Prefer local SSD cache for large transfers.
- Avoid NFS/network mounts for high-volume Xet cache when possible.
- Do not modify files inside the standard Hub cache manually.
- For Xet-cache isolation, prefer moving the Xet cache aside or using a fresh `HF_XET_CACHE`; official cache docs also describe removing the `xet` cache directory as a way to reclaim space or debug Xet-cache issues.
- Always keep enough disk headroom for temporary/staging and reconstruction files.
- Use `hf cache prune --dry-run` before deleting `.incomplete` files.
- Treat `IncompleteSnapshotError` as a completeness signal, not as permission to use a partial tree.
```

## 13. Account, Authentication, and Rate-Limit Drift

Authentication and plan tier can affect rate limits and bandwidth. Official rate-limit tiers distinguish Anonymous, Free, PRO, Team, Enterprise, and Enterprise Plus traffic, and PRO documentation lists higher bandwidth and API rate limits as a benefit. Therefore, record account state in every transfer report.

Also record the authentication mechanism. Current clients can use a pasted user token, browser OAuth device login, an environment token, notebook secrets, a fine-grained preset or custom token, an Enterprise service-account token, or OIDC Trusted Publisher exchange in CI. Browser OAuth, service accounts, and OIDC are not equivalent to a static human token copied into every worker.

Choose the identity path deliberately:

| Identity path | Appropriate use | Boundary to record |
|---|---|---|
| Browser OAuth or pasted user token | Interactive human CLI and one-off scripts. | User ownership, expiry/refresh behavior, process propagation, and least privilege. |
| Fine-grained preset or custom token | Bounded application or workflow access. Current presets include Read-Only, Inference, Write, CI/CD, and Full Access. | A preset is a starting scope, not proof every included permission is required. |
| Enterprise service account | Organization-owned automation identity. | Enterprise-only; use fine-grained tokens and resource-group controls. |
| OIDC repo publisher | Secretless CI write to one configured repo or Bucket. | Token lasts 60 minutes, has no refresh token, and is scoped to that resource. |
| OIDC user publisher | CI read of gated repos available to the user. | Read-only `gated-repos` scope; no private-repo or write access. |

For Trusted Publisher failures, record the provider, configured issuer/subject/claim filters, `HF_OIDC_RESOURCE`, `HF_OIDC_ID_TOKEN` presence for non-GitHub providers, exchange time, and Request ID. Long jobs must re-exchange after expiry rather than assuming refresh.

Do not use account tier as the first explanation for deterministic stalls. A logged-in or paid account can still hit Xet path bugs, cache problems, OS issues, client regressions, file-layout problems, or local disk bottlenecks.

Use this separation:

| Symptom | More likely class |
|---|---|
| `429 Too Many Requests` | Rate limit / request count / worker count / authentication. |
| `401` or `403` | Token, gated repo, private repo, or auth path. |
| Warning about unauthenticated requests | Missing token in that process. |
| Same transfer stalls after login | Xet/cache/client/network/file-layout may still be active. |
| Many workers fail but one worker succeeds | Request fan-out and cache design. |
| PRO improves throughput but stall remains | Rate/bandwidth improved; transfer path still suspect. |
| `hf auth list` shows an expired OAuth token | Refresh/login state, process lifetime, or credential propagation. |
| CI has `HF_OIDC_RESOURCE` but no token | Verify Trusted Publisher setup and OIDC permission before debugging Xet. |

Use shared cache and local loads for distributed jobs:

```python
from huggingface_hub import snapshot_download

snapshot_download('org/repo', local_dir='/mnt/shared/hf/org-repo')
```

Then:

```python
from transformers import AutoTokenizer

tok = AutoTokenizer.from_pretrained('/mnt/shared/hf/org-repo', local_files_only=True)
```

## 14. OS, Runtime, and Native Component Drift

`hf_xet` is not just ordinary Python code. It involves native components and Xet/CAS transfer behavior. OS, libc, Python version, packaging method, and runtime environment can matter.

Record:

```text
Windows / Linux / macOS / WSL
Colab / Kaggle / CI / Docker / bare metal
Python version
pip vs conda
x86_64 vs arm64
glibc vs musl
corporate proxy or VPN
local SSD vs HDD vs network mount
```

Version-specific Windows boundary: `huggingface_hub` 1.23.0 fixed a 1.22 regression where backslashes in repository path filters could cause `snapshot_download()` to skip files silently. Reproduce skipped-file reports on 1.23 or later before treating them as a current server-side issue.

Examples of useful distinctions:

```text
- CLI command fails, Python API works.
- Python API fails, browser download works.
- Windows upload stalls, Linux upload completes.
- Colab token is visible to Python but not to shell CLI.
- Xet disabled works for 10 GB but not for 60 GB.
```

## 15. Recommended Troubleshooting Order

Use this order when the cause is unclear.

### Phase 1: Capture context

```text
- command used;
- exact error or stall point;
- file size and file count;
- client versions;
- auth/account state;
- OS and cache path;
- env vars;
- whether this is upload, download, dataset load, or folder transfer.
```

### Phase 2: Test path isolation

```bash
# Default adaptive path.
hf download REPO_ID FILENAME

# Fallback isolation where supported.
HF_HUB_DISABLE_XET=1 hf download REPO_ID FILENAME

# Optional only on a >=64 GB high-bandwidth machine.
HF_XET_HIGH_PERFORMANCE=1 hf download REPO_ID FILENAME
```

Use equivalent upload commands for upload failures. Treat high-performance mode as a bounded host-capacity experiment, not as the normal first-line fix.

### Phase 3: Test auth and rate class

```bash
hf auth whoami
python - <<'PY'
from huggingface_hub import HfApi
print(HfApi().whoami())
PY
```

If rate limits are suspected, reduce worker count and pre-download to shared cache before changing account plan.

### Phase 4: Test cache and disk

```bash
hf cache ls
hf cache ls --revisions
hf cache prune --dry-run
```

Try a fresh cache on local SSD if cache corruption or filesystem speed is plausible.

### Phase 5: Test file layout

```text
- single huge file vs shards;
- many tiny files vs fewer shards;
- raw dataset vs Parquet;
- full repo download vs split/columns only;
- repeated upload_file vs upload_folder.
```

### Phase 6: Preview mutable storage operations

For Bucket directory operations, capture the intended mutation before execution:

```bash
hf sync SOURCE DESTINATION --dry-run
# or
hf sync SOURCE DESTINATION --plan sync-plan.jsonl
```

If deletion is requested, verify the direction twice. Preserve the plan and destination listing. A plan is especially important when source timestamps were copied, clocks differ, filters are ordered, or the destination is shared.

### Phase 7: Change one variable at a time

Do not upgrade the client, change cache, disable Xet, change token, move OS, change sync comparison rules, and split files in one attempt. You will lose the explanation of what fixed it.

## 16. Troubleshooting Stories

These are not universal diagnoses. They are examples of how to think.

### Story 1: The old fast flag that did nothing

A maintainer follows an old snippet and sets `HF_HUB_ENABLE_HF_TRANSFER=1`. Upload remains slow. The correct interpretation is not "fast mode failed." In v1-era clients, that variable may be ignored. The maintainer has not tested the current default adaptive Xet path versus an explicit fallback. High-performance mode is an additional large-memory-host test, not proof of the ordinary default path.

### Story 2: The burst that looked healthy

A download shows a very high initial speed, then stops. The first burst may reflect local buffering, cache behavior, or an early stage of transfer rather than sustained end-to-end progress. A useful test compares default Xet with `HF_HUB_DISABLE_XET=1`, while also watching network, disk, and cache growth.

### Story 3: The dataset that was not a bandwidth problem

A raw dataset repository downloads slowly. The Parquet path is fast. The root problem was not the network link; it was the data access path. The fix is to read the auto-converted Parquet branch, a split, or selected columns instead of downloading the whole raw repository.

### Story 4: The paid account that did not fix the stall

A PRO account can provide higher bandwidth and rate limits, but Xet path bugs, cache problems, and filesystem bottlenecks can remain. If login or plan upgrade changes 429 behavior but not a deterministic stall, continue with transfer-path and cache diagnostics.

### Story 5: The many-worker cluster that looked like a Hub outage

A training job starts many workers. Each worker downloads the same model independently. Rate limits, repeated metadata calls, duplicated network traffic, and cache contention appear. The better design is to pre-download once, use a shared local path, and run workers with `local_files_only=True`.

## 17. Timeline of Relevant Transfer-Stack Drift

This timeline is not a complete product history. It is included to explain why older advice and newer behavior can disagree. Treat issue reports as examples of observed failure classes, not proof that every local failure has the same root cause.

| Date | Event or report | Use in this runbook |
|---|---|---|
| 2024-08 | Hugging Face acquired XetHub to replace Git LFS on the Hub. | Explains why Xet became a normal storage and transfer concept rather than an optional edge feature. |
| 2024-2025 | Older guidance often referenced `hf_transfer` and `HF_HUB_ENABLE_HF_TRANSFER`. | Useful historical context, but not sufficient for v1-era diagnosis. |
| 2025-10-27 | `huggingface_hub` v1.0 was released. | Major boundary: Python 3.9+ requirement, HTTPX migration, `hf_transfer` removal, `hf_xet` default transfer path, and ignored `HF_HUB_ENABLE_HF_TRANSFER`. |
| 2026-03 | A Windows report described uploads with new data above 2 GB slowing or stalling near 1.98 GB. | Useful direct example of upload drift; do not generalize it to all OSes without testing. |
| 2026-03 | A report described regular HTTP download limitations for very large files. | Explains why `HF_HUB_DISABLE_XET=1` is a diagnostic tool, not a universal final mode. |
| 2026-04 | Reports described Xet-backed downloads stalling in Colab or cloud routes, sometimes changing when Xet was disabled. | Supports paired default/Xet-disabled testing for download drift. |
| 2026-04 | Xet issues discussed timeout and stall behavior. | Supports recording Xet version, cache path, route, timeout, and retry behavior. |
| 2026-05 | A report described `HF_HUB_ENABLE_HF_TRANSFER=1` as a silent no-op on v1 upload paths. | Reinforces that old flags can make a test look meaningful when it is not. |
| 2026-05-22 | The Hub added repository/Bucket-to-Bucket server-side copy for Xet-tracked content. | Separate server-side hash migration from local download/re-upload and preserve Bucket mutability boundaries. |
| 2026-06-08 | Trusted Publishers added short-lived OIDC exchange for CI. | Separate secretless repo-scoped or gated-read CI identity from human tokens. |
| 2026-06-11 | `huggingface_hub` 1.19.0 added `hf://` transfer URIs, OIDC Trusted Publisher auth, and the `XetSession` integration boundary. | Record URI, auth mechanism, and compatible `hf-xet` version. |
| 2026-06-12 | Enterprise service accounts added organization-owned automation identities. | Keep this as an Enterprise-specific branch with fine-grained scopes. |
| 2026-06-18 | `huggingface_hub` 1.20.0 made `hf upload` folder transfers streamed, stateless, resumable, and multi-commit. | Multiple commits and retry behavior changed from older runbooks. |
| 2026-07-03 | 1.22.0 added repository tree caching, `IncompleteSnapshotError`, and incomplete-download pruning. | Cache completeness is now explicit. |
| 2026-07-09 | 1.23.0 added dual Xet progress bars and fixed the Windows backslash filtering regression from 1.22. | Separate network/reconstruction and retest skipped-file reports on a fixed version. |
| 2026-07-14 | Fine-grained token presets added Read-Only, Inference, Write, CI/CD, and Full Access starting points. | Record the actual permissions; do not equate a preset with a least-privilege proof. |
| 2026-07-16 | `hf-xet` 1.5.2 fixed an HTTP retry bug that could look like a hang on poor networks. | Upgrade/version-check before preserving a workaround. |
| 2026-07-17 | `huggingface_hub` 1.24.0 corrected aggregate Xet download-rate display. | Do not infer a throughput regression from cross-version displayed rates alone. |

## 18. Known Issue Map

Use these links as starting points, not as proof that every local failure has the same root cause. Prefer the official documentation anchors first, then compare issue reports only after matching the command path, operating system, client versions, file shape, and failure signature.

### Official documentation anchors

| Anchor | Scope | What to use it for |
|---|---|---|
| [Migrating to huggingface_hub v1.0](https://huggingface.co/docs/huggingface_hub/concepts/migration) | v1 boundary, HTTPX, `hf_transfer` removal, `hf_xet` default | Decide whether old instructions are stale. |
| [huggingface_hub environment variables](https://huggingface.co/docs/huggingface_hub/package_reference/environment_variables) | `HF_HUB_DISABLE_XET`, `HF_XET_HIGH_PERFORMANCE`, Xet cache vars, deprecated vars | Verify exact env-var spelling and meaning. |
| [Using Xet Storage](https://huggingface.co/docs/hub/xet/using-xet-storage) | Xet workflow, Git Xet, adaptive/fixed concurrency | Explain why transfer behavior can vary by client, cache, and route. |
| [huggingface_hub cache management](https://huggingface.co/docs/huggingface_hub/guides/manage-cache) | standard cache and Xet cache layout | Diagnose cache, shard, chunk, and staging behavior. |
| [huggingface_hub CLI guide](https://huggingface.co/docs/huggingface_hub/en/guides/cli) | `hf auth`, `hf download`, `hf upload`, `hf cache`, `hf env`, `hf datasets parquet` | Keep commands current; `hf upload-large-folder` is deprecated. |
| [Upload files to the Hub](https://huggingface.co/docs/huggingface_hub/guides/upload) | default Xet upload, large-folder guidance, local Xet cache on clusters | Verify the supported upload path and cluster cache placement. |
| [Download files from the Hub](https://huggingface.co/docs/huggingface_hub/guides/download) | cache-backed download, `snapshot_download`, `local_dir` | Keep cache and local-directory semantics separate. |
| [`huggingface_hub` releases](https://github.com/huggingface/huggingface_hub/releases) | versioned behavior changes and regressions | Date-bound upload, download, cache, CLI, and progress changes. |
| [`hf-xet` releases](https://github.com/huggingface/xet-core/releases) | native transfer fixes and version boundaries | Check whether a reported stall matches a fixed client version. |
| [Trusted Publishers](https://huggingface.co/docs/hub/trusted-publishers) | OIDC exchange, resource scope, expiry, provider claims, Request IDs | Diagnose secretless CI auth separately from Xet transfer. |
| [User access tokens](https://huggingface.co/docs/hub/security-tokens) | fine-grained production token guidance and CI alternatives | Choose human/application credentials deliberately. |
| [Storage Buckets](https://huggingface.co/docs/hub/storage-buckets) | mutable storage, server-side copy, region and direction limits | Separate repo transfer from Bucket copy and storage-contract drift. |
| [Hub storage limits](https://huggingface.co/docs/hub/storage-limits) | commit/request boundaries and post-timeout remote-state caveat | Verify remote state before blind retry. |
| [Hub rate limits](https://huggingface.co/docs/hub/rate-limits) | Anonymous, Free, PRO, Team, Enterprise tiers | Separate rate-limit symptoms from transfer-path stalls. |
| [HF PRO account benefits](https://huggingface.co/docs/hub/pro) | PRO bandwidth and rate-limit benefits | Avoid overclaiming PRO as a fix for client/cache/Xet bugs. |
| [Dataset Viewer Parquet endpoint](https://huggingface.co/docs/dataset-viewer/parquet) | converted Parquet files, partial conversion, API endpoint | Diagnose dataset access-path drift. |
| [DuckDB and the `@~parquet` revision](https://huggingface.co/docs/hub/datasets-duckdb) | querying auto-converted Parquet through `hf://` | Use Parquet directly instead of raw repo download when appropriate. |

### Transfer-stack issue examples

Before using an older issue as a workaround source, compare it with the current dated release notes. Several 2026 stall, progress, retry, truncation, and Windows-path behaviors have received client-side fixes.

| Link | Main scope | Use carefully |
|---|---|---|
| [`HF_HUB_ENABLE_HF_TRANSFER=1` no-op on v1 upload path](https://github.com/huggingface/huggingface_hub/issues/4219) | stale env-var / v1 upload-path confusion | Good evidence for warning users away from legacy `hf_transfer` assumptions. |
| [Upload speeds extremely slow / stalling since April 1st](https://discuss.huggingface.co/t/upload-speeds-extremely-slow-stalling-since-april-1st/174910) | large upload burst-then-stall reports | Forum evidence; use as symptom context, not final root cause. |
| [Uploads with new data over 2 GB get stuck on Windows](https://github.com/huggingface/huggingface_hub/issues/3871) | Windows large-upload drift | Do not generalize to Linux/macOS without reproducing. |
| [Large file upload failures](https://github.com/huggingface/huggingface_hub/issues/3747) | large upload failure examples | Compare command, OS, version, and file shape before applying. |
| [Large folder upload pain points](https://github.com/huggingface/huggingface_hub/issues/2612) | many-file / large-repo uploads | Use for file-count and commit-design diagnosis. |
| [Xet upload timeout / `upload_xorb` timeout discussion](https://github.com/huggingface/xet-core/issues/807) | timeout and retry behavior | Useful for timeout vocabulary and retry-capture fields. |
| [Xet downloads stalling](https://github.com/huggingface/xet-core/issues/789) | download stalls | Use for paired Xet/default/fallback thinking. |
| [Xet-backed downloads stall on GCP](https://github.com/huggingface/xet-core/issues/800) | route/cloud-specific download drift | Good reminder to record cloud provider and route. |
| [Large downloads via Hub stuck in Colab](https://github.com/huggingface/huggingface_hub/issues/4085) | notebook/cloud download drift | Good reminder to record runtime and auth path. |
| [HTTP download fails for files above 50 GB](https://github.com/huggingface/huggingface_hub/issues/3868) | large-file fallback limitation | Treat as issue-specific evidence that HTTP fallback may not be enough. |
| [Downloading not working with hf_xet](https://github.com/huggingface/huggingface_hub/issues/3960) | incomplete or failing download path | Compare against current `hf_xet` and client versions. |
| [`HF_HUB_DISABLE_XET` version-specific behavior](https://github.com/huggingface/huggingface_hub/issues/3266) | env-var behavior drift | Useful reminder to record exact client versions. |
| [CLI auth and Python auth can differ in Colab](https://github.com/huggingface/huggingface_hub/issues/3774) | auth path mismatch | Use when CLI and Python behavior disagree. |
| [Many-file upload and rate-limit discussion](https://discuss.huggingface.co/t/how-to-get-around-rate-limits/151947) | many workers / many requests / rate limits | Separate request fan-out from raw bandwidth. |
| [Download speed improved by Parquet access path](https://discuss.huggingface.co/t/download-speed-way-too-slow/169824/12) | dataset format-path drift | Use as a prompt to test Parquet/streaming. |
| [Kaggle dataset download stuck with Xet path](https://discuss.huggingface.co/t/huggingface-dataset-download-stuck-in-kaggle/175183) | hosted notebook / route / Xet path | Record platform and cache details. |
| [datasets `load_dataset` hang with hf_xet path](https://github.com/huggingface/datasets/issues/8129) | datasets wrapper plus Xet path | Keep direct Hub tests separate from `datasets` behavior. |

## 19. Minimal Issue Template

When reporting or handing off a Hub transfer problem, include this block.

```text
Problem summary:
  upload/download/dataset load/folder upload is slow/stuck/failing

Operation:
  hf CLI / huggingface_hub Python / datasets / transformers / git

Command or code:
  <paste sanitized command or minimal code>

Repo:
  repo_id:
  repo_type:
  public/private/gated:

Data shape:
  largest file size:
  total size:
  file count:
  format:
  raw files or Parquet:

Client stack:
  huggingface_hub:
  hf_xet:
  hf CLI:
  datasets:
  transformers:
  Python:
  OS:
  pip/conda/container:

Authentication:
  anonymous/free/pro/team/enterprise:
  hf auth whoami result:
  Python HfApi().whoami result:
  auth method: pasted token / OAuth / preset token / custom fine-grained token / service account / OIDC / notebook secret / unknown
  identity owner: human / organization / CI publisher / unknown
  hf auth list expiry status:
  token or exchange visible to the actual process: yes/no/unknown
  OIDC provider and resource:
  OIDC Request ID if failed:

Environment variables:
  HF_HUB_DISABLE_XET:
  HF_XET_HIGH_PERFORMANCE:
  HF_XET_FIXED_UPLOAD_CONCURRENCY:
  HF_XET_FIXED_DOWNLOAD_CONCURRENCY:
  HF_XET_NUM_CONCURRENT_RANGE_GETS:
  HF_HOME:
  HF_HUB_CACHE:
  HF_XET_CACHE:
  HF_HUB_OFFLINE:
  HF_HUB_DISABLE_SYMLINKS:
  HF_OIDC_RESOURCE:

Cache and disk:
  cache location:
  disk type:
  free disk:
  shared or local:
  antivirus/proxy/VPN:

Path tests:
  default result:
  HF_XET_HIGH_PERFORMANCE result:
  HF_HUB_DISABLE_XET result:
  browser/wget result if tested:
  Parquet path result if dataset:

Observed failure:
  exact error:
  HTTP status and Request ID:
  stall point:
  timeout duration:
  retry behavior:
  progress bar behavior: single / downloading / reconstructing / both flat
  storage surface: model repo / dataset repo / Space repo / Bucket
  operation path: local transfer / server-side copy / sync / commit
  exact source URI or local path:
  exact destination URI or local path:
  source trailing slash present: yes/no/not applicable
  sync comparison mode: size+mtime / ignore-times / ignore-sizes / other / not applicable
  sync filters and ordering:
  sync delete enabled: yes/no/not applicable
  dry-run or plan preserved: path / no / not applicable
  source and destination region if relevant:
  remote state after timeout or 5xx: absent / partial / complete / unchecked
  destination listing or representative read:
  commit count and commit URLs for upload:
  incomplete snapshot path if raised:
```

## 20. Practical Defaults

These defaults are intentionally conservative. They are meant to produce a useful first recovery path without hiding the cause of the failure.

For a first recovery attempt:

```text
- Record `hf version`, `hf env`, `huggingface_hub`, and `hf_xet` versions first.
- Verify auth in the actual process and record whether it is a human token, OAuth, preset/custom token, service account, OIDC exchange, or notebook secret.
- Use OIDC Trusted Publishers for supported CI publication/read paths when short-lived resource scope fits; do not treat them as refreshable long-job credentials.
- Choose a versioned repository for published artifacts and a Bucket for mutable working storage.
- Prefer supported server-side repo/Bucket-to-Bucket copy when data already resides on the Hub and the same-region/direction rules fit.
- Record trailing-slash path semantics for `hf cp` directory copies.
- Use `hf sync --dry-run` or plan/apply before large or destructive Bucket synchronization.
- Treat the default size-plus-modification-time sync comparison as a selection rule, not a checksum guarantee.
- Do not use `--delete` until direction, filters, plan, and recovery expectations are explicit.
- After a failed non-transactional Bucket batch, inspect the destination before retrying.
- Verify remote repository or Bucket state after a timeout or 5xx before retrying.
- Use the default adaptive Xet path first.
- Use `HF_HUB_DISABLE_XET=1` as a bounded fallback/isolation test, not as a universal permanent mode.
- Use `HF_XET_HIGH_PERFORMANCE=1` only on a high-bandwidth machine with at least 64 GB RAM.
- Use fixed Xet concurrency only for controlled experiments and remove it afterward.
- Use current `hf upload` for folders; do not start new procedures with deprecated `hf upload-large-folder`.
- Re-run the identical `hf upload` command once after interruption to test current stateless resume.
- Expect multiple commits for sufficiently large folders and record them before calling the upload corrupt.
- Use `hf download --dry-run` before large repository downloads.
- Interpret `downloading bytes` and `reconstructing file` as separate phases.
- Use current `hf cache ls`, `hf cache prune --dry-run`, and `hf cache verify` commands.
- Treat `IncompleteSnapshotError` as an explicit incomplete-cache result.
- Use local SSD/NVMe for `HF_XET_CACHE` on clusters and distributed filesystems.
- For datasets, check Parquet or streaming before downloading raw repositories.
- For clusters, pre-download once and reuse a controlled shared cache or local directory.
- For many-file uploads, reduce request fan-out rather than only changing bandwidth settings.
```

Dated defaults observed on 2026-07-23:

```text
HF_XET_CHUNK_CACHE_SIZE_BYTES default = 0
HF_XET_SHARD_CACHE_SIZE_LIMIT default = 4,000,000,000 bytes
HF_XET_NUM_CONCURRENT_RANGE_GETS default = 16
latest stable huggingface_hub observed = 1.24.0
latest hf-xet observed = 1.5.2
```

Verify current values before using them in automation or incident advice.


## Open Research Questions

These questions remain unresolved or intentionally bounded. They are not active instructions beyond the stated evidence.

### HTTP fallback ceiling after current client updates

```text
status = unresolved
question = Which current file-size, route, and backend combinations remain unavailable when Xet is disabled?
evidence = Older issue reports showed very-large-file HTTP limitations.
current_boundary = Not re-established end-to-end against every 1.24.0 / 1.5.2 route.
action = Keep HF_HUB_DISABLE_XET as a diagnostic path, not a universal guarantee.
probe_trigger = A reproducible current failure where fallback size is the deciding factor.
```

### Portable fixed-concurrency defaults

```text
status = intentionally_unset
question = Are there portable fixed upload/download concurrency values worth recommending?
evidence = Current official guidance prefers adaptive concurrency and exposes fixed values for advanced tuning.
current_boundary = Hardware, RAM, disk, route, proxy, and file shape materially change the result.
action = Do not publish one fixed value as a general default.
probe_trigger = Repeated failures on a defined fleet with stable hardware and route.
```

### Multi-commit PR and non-main revision edge cases

```text
status = bounded
question = Which folder-upload PR/revision combinations need separate operator recipes?
evidence = Current release notes state that create_pr=True targets main in the revamped folder path.
current_boundary = This runbook does not claim every branch, PR, or protected-repo combination was exercised.
action = Record revision, PR target, commit URLs, and permissions for each incident.
probe_trigger = A real failure where direct main upload succeeds but the required review workflow fails.
```

### Repo-to-Bucket copy edge semantics

```text
status = bounded
question = Which overwrite, metadata, mount, and mixed Xet/non-Xet cases need a dedicated operator recipe?
evidence = Official docs establish same-region server-side copy for Xet-tracked content, automatic transfer handling for small non-Xet files, and source-read/destination-write requirements.
current_boundary = No disposable matrix was executed across private/public, cross-namespace, overwrite, mounted-consumer, and mixed-file cases.
action = Use the documented broad path, verify the destination, and do not claim Git history or immutability.
probe_trigger = A real workflow depends on overwrite guarantees, metadata preservation, mounted access, or cross-region/cross-direction behavior.
```

### Custom endpoint Xet capability fallback

```text
status = unresolved
question = When a compatible client has hf_xet installed but a custom Hub endpoint does not expose the expected Xet server capability, which upload APIs should fall back automatically?
evidence = An open huggingface_hub issue reports upload_folder raising from the Xet path when the target server reports no Xet capability.
current_boundary = The report concerns a server-capability mismatch and does not establish behavior for the public Hugging Face Hub or every custom deployment.
action = Record endpoint, xetEnabled or token-endpoint behavior, client pair, and explicit HF_HUB_DISABLE_XET result; do not assume fallback.
probe_trigger = A current reproducible failure against a supported custom or Enterprise endpoint.
```

## 21. Closing Rule

A Hub transfer failure is rarely explained by one variable alone. Treat `huggingface_hub`, `hf_xet`, adaptive or fixed Xet concurrency, HTTP fallback, identity mechanism, account and organization policy, repository-versus-Bucket storage contract, local or server-side data path, copy path shape, sync comparison and deletion rules, remote-state verification, repository tree cache, Xet cache, filesystem, OS, file layout, commit shape, and dataset format as one transfer stack. Change one variable at a time, keep the test record, and retest old workarounds against a current compatible client pair before making them permanent.
