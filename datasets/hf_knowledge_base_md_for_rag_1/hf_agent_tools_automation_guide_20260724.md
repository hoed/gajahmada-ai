# Hugging Face Agent Tools and Automation Operations Guide

_Choosing, configuring, and operating Hugging Face agent surfaces without confusing instructions, tools, identities, execution, and evidence._

> Hugging Face agent products, tool schemas, supported clients, authentication flows, quotas, and experimental capabilities change quickly. Verify the official Agents documentation and the exact client configuration before a consequential or public operation.

## 0. Reader contract

This guide is for people who want an AI coding agent, chat assistant, or custom agent application to work with Hugging Face resources.

It covers:

- the Hugging Face MCP Server;
- the `hf` CLI and its generated Skill;
- task-specific Hugging Face Agent Skills;
- Gradio Spaces exposed through `agents.md` or MCP;
- custom agents built with the Hugging Face SDK, `tiny-agents`, or related libraries;
- Jobs and temporary sandboxes used by agents;
- agent traces stored in datasets or Storage Buckets;
- authentication, authorization, approval, verification, and drift recovery.

It is not:

- a general introduction to every kind of AI agent;
- a full MCP protocol specification;
- a replacement for the `hf` CLI reference;
- a guarantee that one client supports every tool or authentication mode;
- permission to let an agent perform destructive, public, private-data, or billable actions without review.

The central rule is:

> Treat instructions, tools, identity, execution, and evidence as separate layers.

A Skill can explain a command without granting access. An MCP connection can expose a tool without proving the tool is appropriate. A successful agent message can describe an intended action without proving that the remote state changed.

---

## 1. The surface map in one page

The current Hugging Face agent surface is a family of complementary routes.

| Surface | Primary role | Best first use | Important boundary |
|---|---|---|---|
| `hf` CLI | Deterministic Hub, repository, Bucket, Space, and Job operations | Repeatable command-line work | Commands can mutate or delete remote state. |
| Generated CLI Skill | Teaches a coding agent the locally installed `hf` commands | Let an agent plan or run CLI work | It is guidance, not authorization or approval. |
| Hugging Face MCP Server | Gives MCP-compatible clients Hub search and selected tools | Interactive discovery and controlled operations | Enabled tools and client behavior vary. Some tools are experimental. |
| Task-specific Skills | Reusable procedural instructions in `SKILL.md` files | Training, datasets, evaluation, tracking, papers, tool building | A Skill may require separate tools, compute, credentials, and review. |
| Space `agents.md` | Plain-text call contract for a Gradio Space | One-shot agent calls without a dedicated client library | It is a discovery contract, not a trust or health certificate. |
| MCP-enabled Space | Exposes Gradio functions as MCP tools | Tool interoperability and composition | Tool descriptions, file handling, quota, and runtime health still need checking. |
| Hugging Face SDK | Programmatic Agent and MCP client primitives | Custom applications and controlled orchestration | Application policy, retries, evaluation, and security remain your responsibility. |
| `tiny-agents` / agent libraries | Lightweight agent runners and integrations | Small custom or local experiments | Model, provider, tool, and transport compatibility can drift independently. |
| Jobs / sandboxes | Finite remote execution and temporary environments | Training, processing, evaluation, agent workspaces | Job filesystems are ephemeral unless outputs are persisted. |
| Agent traces | Reviewable session records in datasets or Buckets | Debugging, research, evaluation, and provenance | Traces may contain secrets, private code, paths, screenshots, and personal data. |

Official starting points:

- [Agents overview](https://huggingface.co/docs/hub/agents-overview)
- [Hugging Face CLI for AI Agents](https://huggingface.co/docs/hub/agents-cli)
- [Hugging Face MCP Server](https://huggingface.co/docs/hub/agents-mcp)
- [Hugging Face Agent Skills](https://huggingface.co/docs/hub/agents-skills)
- [Spaces as Agent Tools](https://huggingface.co/docs/hub/spaces-agents)
- [Building with the SDK](https://huggingface.co/docs/hub/agents-sdk)
- [Agent Libraries](https://huggingface.co/docs/hub/agents-libraries)
- [Agent Traces](https://huggingface.co/docs/hub/agent-traces)

---

## 2. Choose the narrowest useful route

Do not start by enabling every available agent feature. Choose the route from the operation you need.

### 2.1 Use the CLI route when the action should be explicit

Prefer the `hf` CLI when you need:

- a command that a human can inspect before execution;
- a repeatable upload, download, repository, Bucket, Space, or Job operation;
- logs and exit status that can be recorded;
- a small script or CI workflow;
- a clear separation between planning and applying.

The generated CLI Skill is useful because it follows the locally installed CLI version. The official guide states that `hf skills add` creates a Skill from that installed version. This reduces stale command memory, but it does not prove that the installed CLI itself is current or that the proposed command is safe.

A useful pattern is:

```text
agent explains command
→ human or policy checks target and side effects
→ command runs
→ live remote state is read back
```

### 2.2 Use the hosted MCP Server for interactive discovery and selected tools

Prefer the Hugging Face MCP Server when you want an MCP-compatible client to:

- search models, datasets, Spaces, papers, or documentation;
- inspect Hub resources conversationally;
- use configured community tools;
- run or manage Jobs when that tool is enabled;
- create or use a temporary sandbox when that tool is enabled;
- contribute to repositories through explicitly enabled tools.

Use the signed-in [MCP settings page](https://huggingface.co/settings/mcp) to generate the client-specific configuration. Do not copy an old config from another client and assume the transport, login flow, tool names, or restart behavior are identical.

The official MCP documentation marks some capabilities as experimental. Treat an experimental tool as a changing interface. Record the tool name and schema observed during the actual run.

### 2.3 Use a task-specific Skill when the problem is procedural

A Skill is a self-contained `SKILL.md` that gives an agent task-specific guidance. Current official examples include Skills for:

- Hub CLI operations;
- dataset exploration and filtering;
- LLM and vision training;
- community evaluation;
- experiment tracking;
- paper discovery and publishing;
- reusable Hub API tooling.

Use a Skill when the hard part is the procedure, not merely access to one API.

Do not assume that installing a Skill also installs:

- a GPU runtime;
- a dataset;
- write permission;
- a paid compute entitlement;
- an MCP server;
- a compatible model;
- a human approval policy.

### 2.4 Use `agents.md` for a direct Space call

Current official documentation says every Gradio Space exposes a plain-text `agents.md` route:

```text
https://huggingface.co/spaces/<namespace>/<repo>/agents.md
```

The response can describe:

- the API schema URL;
- call and polling routes;
- file-upload steps;
- request fields;
- an authentication hint.

Use this route when an agent needs a direct call contract without a dedicated Python or JavaScript client.

Do not treat `agents.md` as evidence that:

- the Space is currently healthy;
- the tool output is correct;
- the Space is safe for private files;
- the Space is deterministic;
- the request will fit the caller's quota;
- the owner intended the Space for your production workflow.

### 2.5 Use an MCP-enabled Space when tool discovery matters

A Gradio app can expose functions as MCP tools. This is useful when the client already speaks MCP and should discover function names, descriptions, and arguments.

This differs from `agents.md`:

- `agents.md` is a plain-text call contract for direct API use;
- an MCP-enabled Space participates as an MCP tool server;
- an ordinary Gradio Space can have `agents.md` without being added to your MCP configuration;
- adding a community Space to one MCP client does not configure every client.

### 2.6 Use the SDK when you own the application loop

Use the Hugging Face SDK when you need programmatic control over:

- the model and Inference Provider;
- MCP server connections;
- messages and streaming;
- tool-call processing;
- retries, timeouts, and cancellation;
- application-specific policy.

The current SDK documentation exposes an `Agent` class for the chat and tool loop and an `MCPClient` for lower-level control. This is a starting surface, not a complete operating policy.

### 2.7 Use Jobs or sandboxes for remote execution

Use Jobs when the work is finite:

- training;
- batch inference;
- evaluation;
- dataset processing;
- one-off generation or conversion;
- a temporary agent workspace.

The Jobs documentation also presents exposed ports as a way to build temporary sandboxes for agents and LLM applications.

A Job is not a continuously available service. Its filesystem is deleted when the Job ends unless the output is persisted elsewhere.

---

## 3. Keep five layers separate

Many agent incidents become confusing because several layers are compressed into “the agent did it.” Record them separately.

### 3.1 Instruction layer

Examples:

- a user prompt;
- a repository instruction file;
- a CLI Skill;
- a task-specific Skill;
- a generated Space-building command;
- a system policy.

The instruction layer says what the agent should do. It does not prove that a tool exists or that the actor has permission.

### 3.2 Tool layer

Examples:

- an MCP tool;
- the `hf` executable;
- an `agents.md` call route;
- a Gradio MCP function;
- an SDK method;
- a shell command inside a sandbox.

Record the observed name, arguments, transport, and version context. A human-readable label is not enough when the schema can change.

### 3.3 Identity layer

Examples:

- anonymous access;
- a browser session;
- a personal user token;
- a fine-grained app token;
- a Trusted Publisher identity;
- a service account token;
- a client login flow through the MCP settings page.

Identity determines what the call can see and change. It can also determine rate limits, gated access, organization policy, and billing attribution.

### 3.4 Execution layer

Examples:

- the local terminal;
- an IDE extension;
- the hosted MCP Server;
- a Gradio Space;
- a Job;
- a sandbox;
- a local `llama.cpp` server;
- an Inference Provider.

Execution determines filesystem lifetime, network access, hardware, secrets, logs, timeouts, and cost.

### 3.5 Evidence layer

Examples:

- command output;
- a Job status;
- a tool result;
- a trace;
- a repository commit;
- a Bucket listing;
- a live Space runtime status;
- an API readback.

An execution message is not automatically final evidence. Prefer the authoritative live resource after the action.

---

## 4. Identity and authorization

### 4.1 Use one credential per app or usage

The official token guidance recommends separate tokens for separate applications or usages and fine-grained tokens for production. This limits the impact of revocation or leakage.

For an agent workflow, record:

```text
actor
credential owner
credential type
token scope or permissions
target namespace and resources
interactive or automated use
expiry or rotation policy
approval state, if applicable
```

Do not put a broad personal write token into every editor, agent, notebook, and Space.

### 4.2 Prefer fine-grained access

A useful hierarchy is:

1. read-only discovery without a token when public access is sufficient;
2. a fine-grained read token for private or gated resources;
3. a fine-grained write token limited to the intended repository or organization resources;
4. a service account or short-lived CI identity when the workflow is organizational and automated.

Organization policy can change token behavior. A fine-grained token may be pending administrator approval, denied, or revoked. A token can still work for unrelated resources while returning `403` for one organization.

### 4.3 Distinguish human, CI, and service identities

Use a human user identity for interactive work that belongs to that person.

Use [Trusted Publishers](https://huggingface.co/docs/hub/trusted-publishers) for supported CI/CD publication paths when a short-lived OIDC exchange can replace a stored long-lived secret.

Use [Service Accounts](https://huggingface.co/docs/hub/enterprise-service-accounts) for eligible organization automation that should not belong to a person. Service accounts do not sign in interactively; their access comes entirely from issued fine-grained tokens.

### 4.4 Never infer write authority from successful reads

A token that can search or download may not be able to:

- create a repository;
- push a commit;
- change visibility;
- start paid hardware;
- upload to a Bucket;
- delete an object;
- manage organization members.

Test the smallest non-destructive operation that exercises the required permission before a long or expensive workflow.

### 4.5 Gated access belongs to an individual user

Gated model access is granted to individual users, not automatically to an entire organization. An organization-scoped workflow still needs an identity that has the relevant access and a token whose scope permits the read.

---

## 5. Approval and verification contract

Before an agent can mutate Hugging Face state, define an operation contract.

### 5.1 Classify the operation

| Class | Examples | Default handling |
|---|---|---|
| Read-only | search, inspect card, list files, read logs | May run automatically within data policy. |
| Local mutation | generate a file, edit a local checkout | Review diff before remote publication. |
| Reversible remote mutation | create a draft branch, upload to a temporary private repo | Require target and readback checks. |
| Destructive mutation | delete, overwrite, sync with `--delete`, revoke | Require explicit approval and recovery plan. |
| Visibility or data-boundary change | private to public, trace upload, external tool call | Require content and privacy review. |
| Billable or scarce compute | paid hardware, Job, Endpoint, prolonged Space use | Require budget, timeout, and stop condition. |
| Identity or policy change | create token, change permissions, org settings | Require privileged human approval. |

### 5.2 Require a preflight record

For a consequential operation, record:

```text
objective
target resource and namespace
current remote state
planned command or tool call
identity and effective scope
expected side effects
cost or quota exposure
rollback or recovery path
verification readback
```

### 5.3 Prefer preview or plan modes

Use dry-run, plan, diff, or listing modes when the selected command supports them.

Examples include:

- `hf download --dry-run` for download size and file planning;
- `hf sync --dry-run` or a generated sync plan before applying Bucket changes;
- a local Git diff before upload;
- a target listing before and after a copy;
- a Job command review before submission.

A preview can still be incomplete if permissions, server state, or source data change before execution. Record when the preview was generated.

### 5.4 Read back from the authoritative surface

After the action, query the resource again.

Examples:

- list the repository revision and files;
- fetch the commit and inspect the changed paths;
- list the Bucket prefix;
- read the Space runtime and hardware state;
- inspect Job status and logs;
- verify that a final artifact exists and is downloadable;
- check that visibility is what was intended.

Do not accept “done” from the agent as the only completion signal.

### 5.5 Separate command success from outcome success

A command can exit successfully while the intended outcome is incomplete.

Examples:

- a Job exits but outputs were written only to its ephemeral filesystem;
- a generated command was copied but never run;
- an upload wrote files to the wrong nested path;
- a public trace renders but still contains private data;
- an MCP call succeeded but returned an application-level error;
- a Space call produced a file that the next tool cannot interpret.

Define outcome checks before execution.

---

## 6. Setup patterns

### 6.1 CLI and generated Skill

Install or update the `hf` CLI using the current official instructions, then authenticate:

```bash
hf version
hf auth login
hf auth whoami
```

Install the project-scoped CLI Skill when only one repository should load it:

```bash
hf skills add
```

Install globally only when the same instruction surface should be available across projects:

```bash
hf skills add --global
```

Use the current Claude-specific flag or plugin route when applicable. Do not copy installation flags from an old post without checking the current CLI guide.

After installation, ask the agent to show:

- which Skill file it loaded;
- the detected `hf` version;
- the exact command it intends to run;
- the target URI or repository;
- whether the command mutates or deletes state.

### 6.2 Hosted MCP Server

1. Sign in to Hugging Face.
2. Open the [MCP settings page](https://huggingface.co/settings/mcp).
3. Select the actual client.
4. Enable only the required tools.
5. Copy the generated configuration.
6. Save it in the client's documented location.
7. restart or reload the client;
8. confirm the connected server and enumerate tools.

Do not hand-write the configuration unless you have a specific reason and can test the transport and login flow.

When adding community Spaces:

- add only the tools needed for the task;
- restart or refresh the client;
- inspect the tool schema again;
- verify the Space owner and data handling;
- assume uploaded files leave the local environment.

### 6.3 Direct Space call through `agents.md`

A safe first test is:

1. open the Space page;
2. review the card, owner, visibility, runtime status, and input policy;
3. fetch `agents.md`;
4. inspect the schema and route;
5. use a small non-sensitive input;
6. verify the returned type and content;
7. only then add files or chain the result into another tool.

For file inputs, the current official pattern is upload first, then pass the returned path in the call payload. Treat the upload response as temporary server-side state, not a durable artifact reference.

### 6.4 SDK agent

Before running a custom SDK agent, pin or record:

- `huggingface_hub` version;
- model ID and revision when available;
- Inference Provider;
- MCP server URL and transport;
- tool schemas;
- timeout and cancellation behavior;
- token source;
- trace policy.

Start with one tool and one small request. Add multiple servers only after the base loop is stable.

### 6.5 Local agents

A local model server does not make the whole workflow local if the agent still calls remote MCP tools, Spaces, providers, or Hub APIs.

Record:

- local model server URL;
- model artifact and quantization;
- agent process;
- remote tools enabled;
- credentials exposed to the agent;
- which data crosses the machine boundary.

---

## 7. Space tools and composition

### 7.1 Inspect before composing

A Space tool chain can be useful, but every hop adds a contract.

For each tool, record:

```text
Space repository
owner
revision or observed update time
visibility
runtime state
input schema
output schema
file lifetime
auth requirement
quota or hardware dependency
content policy and privacy boundary
```

### 7.2 Validate every handoff

If one Space produces input for another:

- validate file type and size;
- validate dimensions, sample rate, encoding, or schema;
- preserve provenance;
- store a durable copy when the intermediate output matters;
- stop the chain when output is empty, truncated, unsafe, or outside expected bounds.

Do not assume that two tools agreeing on the word “image,” “audio,” or “JSON” means their actual contracts match.

### 7.3 Keep tool descriptions operational

For a Space you publish as an agent tool:

- use clear function and parameter names;
- write docstrings that explain units and accepted formats;
- separate required and optional arguments;
- define output shape;
- return actionable errors;
- avoid hidden side effects;
- document whether files are retained;
- state whether the call can trigger paid or scarce compute.

Gradio can derive MCP tool descriptions from application functions and docstrings. Poor descriptions therefore become poor agent behavior.

### 7.4 Treat generated Space-building commands as proposals

The Space creation surface can generate a command for an AI agent to build and iterate on a Space. Save that command as an instruction artifact.

Then verify:

- which directory or model the command references;
- which namespace and repository it will use;
- visibility;
- SDK choice;
- secrets and variables;
- hardware;
- files committed;
- resulting remote state.

The generated command is not evidence that the Space exists or matches the intended configuration.

---

## 8. Jobs and sandboxes

### 8.1 Treat a Job as finite and its filesystem as disposable

The current Jobs documentation states that a Job filesystem is deleted when the Job ends.

Persist results before exit:

- intermediate artifacts, checkpoints, and logs to a mounted Storage Bucket;
- final models or datasets to a Hub repository;
- key metrics to logs as a last-resort recovery path.

A Job has no Hugging Face token unless one is explicitly passed. Bucket volume mounts can be authorized when the Job is created, while `push_to_hub()` or repository creation needs an appropriate token.

### 8.2 Prove persistence early

Before a long run:

1. start a short Job;
2. write a small file to the intended durable destination;
3. finish the Job;
4. list or download the file outside the Job;
5. only then run the expensive workload.

This catches permission and path errors before hours of compute are spent.

### 8.3 Bound agent-created compute

For any agent-submitted Job or sandbox, set or record:

- hardware flavor;
- timeout;
- image or environment;
- command;
- secrets;
- mounted storage;
- exposed ports;
- expected outputs;
- stop and cleanup conditions.

Do not let “try again” create an unbounded series of paid Jobs.

### 8.4 Verify after `COMPLETED`

A `COMPLETED` status means the command exited successfully. It does not prove that the expected files reached the durable destination.

Read back the repository or Bucket after completion.

---

## 9. Traces, evaluation, and publication

### 9.1 What a trace can establish

A trace can help show:

- prompts and messages;
- tool calls and results;
- commands and outputs;
- timing and sequence;
- model and harness metadata;
- where an agent diverged from the intended plan.

A trace does not automatically establish:

- that every hidden state was captured;
- that the run was correct;
- that the environment can be reproduced;
- that the remote action completed;
- that publication is safe.

### 9.2 Current trace storage routes

The Hub can render supported JSONL sessions stored in:

- a dataset, through Data Studio;
- a Storage Bucket, by opening an individual `.jsonl` file.

Claude Code, Codex, and Pi session locations are currently documented. Custom harnesses can emit the Session Trace Simple Format: a session header followed by message lines in JSONL.

### 9.3 Redact before public upload

Official documentation warns that traces can include:

- prompts;
- tool inputs;
- command output;
- local paths;
- screenshots;
- secrets;
- private code;
- personal data.

Use this order:

1. decide whether public upload is necessary;
2. keep the destination private when uncertain;
3. remove or replace known secrets;
4. inspect command output and file paths;
5. inspect screenshots and embedded data;
6. review a rendered sample;
7. verify access settings after upload.

Automated scanning and LLM review can reduce risk, but neither establishes that a trace is safe for every organization or jurisdiction.

### 9.4 Separate evaluation traces from production logs

Evaluation traces should have:

- a defined task set;
- known tool and model versions;
- outcome labels;
- failure categories;
- a stable redaction policy.

Production logs may have different retention, privacy, and compliance requirements. Do not reuse one public trace pipeline for all production sessions by default.

---

## 10. Failure diagnosis

### 10.1 MCP server does not appear

Check:

1. the configuration came from the settings page for the actual client;
2. the client file was saved in the right location;
3. the client was restarted or reloaded;
4. the login flow completed;
5. the server is listed as connected;
6. the client can enumerate tools;
7. proxy, VPN, or enterprise network policy is not blocking the transport.

Do not debug tool schemas until the client proves the server connection.

### 10.2 A newly enabled tool is missing

- refresh the MCP settings;
- confirm the tool is enabled;
- restart the client;
- compare the current tool list with the expected one;
- remember that experimental tools can be added, renamed, or removed.

### 10.3 Read works but write returns `403`

Check:

- token scope;
- organization role;
- resource group access;
- token approval state;
- whether the organization accepts only fine-grained tokens;
- whether the tool is acting as the expected identity;
- whether repository creation and repository write are separate permissions.

A denied or revoked organization token can continue to work elsewhere. Record the exact target.

### 10.4 Requests return `429`

Hub rate limits are separated into API, Resolver, and Page buckets. Record:

- authenticated identity;
- request class;
- `RateLimit` and `RateLimit-Policy` headers;
- client and SDK version;
- concurrency;
- retry behavior.

Current `huggingface_hub` versions include smart retry handling for supported 429 paths. Prefer the current SDK over a custom blind retry loop.

### 10.5 The agent claims success but no remote change exists

- inspect the exact tool result or command output;
- confirm the target namespace and revision;
- query the repository or Bucket directly;
- check whether a local-only edit was mistaken for a remote push;
- check whether the operation created a different nested path;
- check whether a command was generated but not executed;
- inspect Job or Space logs.

### 10.6 A Job completed but the output is missing

- inspect logs for the final upload step;
- check whether the file was written only to the ephemeral filesystem;
- check Bucket mount path and repository target;
- verify token write and create permissions;
- list the durable destination;
- recover final metrics from logs when available.

### 10.7 A Space tool fails only for files

- fetch the current `agents.md` or MCP schema;
- upload the file first when the contract requires it;
- pass the returned server path in the documented shape;
- verify file size and MIME assumptions;
- check authentication and visibility;
- test a small non-sensitive file;
- inspect whether the temporary upload expired before polling completed.

### 10.8 One client works and another does not

Record separately:

- client name and version;
- configuration format;
- transport;
- authentication flow;
- enabled tools;
- image/file support;
- restart behavior;
- tool-call rendering.

Do not infer a universal server defect from a client-specific failure.

### 10.9 A Skill proposes a stale or invalid command

- confirm which Skill file was loaded;
- check the installed CLI version;
- regenerate the CLI Skill;
- compare with the current CLI reference;
- inspect renamed or deprecated commands;
- test a read-only command first.

### 10.10 A tool call is slow or keeps retrying

Separate:

- model inference time;
- tool execution time;
- queue or compute allocation;
- file upload;
- polling interval;
- Hub rate limiting;
- client retry logic;
- duplicate submissions.

Add an idempotency or duplicate-detection strategy before allowing automatic retries of mutations.

---

## 11. Drift and compatibility management

### 11.1 Record the observed contract

For each maintained workflow, keep a compact record:

```text
date checked
client and version
huggingface_hub and hf CLI version
Skill source or file hash
MCP server configuration source
enabled tool names and schemas
Space repo and observed revision
model and provider
identity type and scope
Job or hardware configuration
trace format and redaction policy
```

### 11.2 Recheck the correct layer

| Symptom | First recheck |
|---|---|
| Command missing | CLI version and generated CLI Skill |
| Tool missing | MCP settings, client reload, current server tool list |
| Tool arguments changed | Current MCP or Space schema |
| Auth changed | Token status, organization policy, acting identity |
| Space call changed | Space revision, `agents.md`, Gradio schema, runtime state |
| Job output missing | persistence route, token, mount, final readback |
| Trace no longer renders | current supported format and harness identifier |
| Different client behavior | client-specific configuration and capabilities |
| Unexpected cost | hardware, duration, retries, duplicate Jobs, quota and billing surface |

### 11.3 Treat generated instructions as versioned artifacts

The following can drift even when their human-readable purpose stays the same:

- a generated MCP configuration;
- a generated CLI Skill;
- a task-specific Skill;
- a Space `agents.md` response;
- a Space creation command;
- an SDK example;
- an `agent.json` configuration;
- a trace schema.

Store the version or hash when reproduction matters. Regenerate from the current source before assuming old instructions remain valid.

### 11.4 Stop when further checking will not change the operation

A useful stopping rule is reached when:

- the actual tool schema is known;
- the acting identity and permission are proven;
- a small test succeeds;
- side effects are bounded;
- the remote outcome is read back;
- remaining uncertainty does not change the next safe action.

Do not collect every possible agent framework detail before running a bounded test.

---

## 12. Operational checklists

### 12.1 Read-only discovery

- [ ] Choose CLI, MCP, or SDK intentionally.
- [ ] Confirm the acting identity.
- [ ] Use public or read-only access when sufficient.
- [ ] Record search filters and returned repository IDs.
- [ ] Open the card and source repository before recommending an artifact.
- [ ] Treat rankings and tool summaries as discovery evidence, not final evaluation.

### 12.2 Remote mutation

- [ ] Record exact target namespace and resource.
- [ ] Record current remote state.
- [ ] Show the command or tool call before execution.
- [ ] Use the narrowest credential.
- [ ] Review visibility, deletion, and billing effects.
- [ ] Use preview or plan mode where available.
- [ ] Execute once.
- [ ] Read back authoritative remote state.
- [ ] Record the resulting revision, object listing, or Job ID.

### 12.3 Space tool

- [ ] Verify owner, card, visibility, and runtime status.
- [ ] Fetch the current `agents.md` or MCP schema.
- [ ] Test with a small non-sensitive input.
- [ ] Validate outputs before chaining.
- [ ] Record quota, hardware, and file-handling boundaries.
- [ ] Do not treat temporary file paths as durable artifacts.

### 12.4 Agent-created Job or sandbox

- [ ] Set hardware and timeout.
- [ ] Bound retry count.
- [ ] Pass only required secrets.
- [ ] Test durable output with a short run.
- [ ] Record image, command, mounts, and ports.
- [ ] Verify outputs after completion.
- [ ] Stop or remove unneeded compute.

### 12.5 Trace publication

- [ ] Confirm publication is necessary.
- [ ] Review prompts and tool inputs.
- [ ] Review command output and local paths.
- [ ] Remove secrets and private code.
- [ ] Review screenshots and files.
- [ ] Test the rendered trace.
- [ ] Verify dataset or Bucket visibility.
- [ ] State what the trace does and does not establish.

---

## 13. Compact decision table

| Goal | First route | Escalate when |
|---|---|---|
| Search the Hub conversationally | MCP Server | You need deterministic scripting or custom policy. |
| Run repeatable Hub commands | CLI + generated Skill | You need a custom application loop. |
| Train or evaluate through a known procedure | Task-specific Skill | The Skill lacks the required tool, compute, or control. |
| Call one Gradio Space | `agents.md` | You need MCP discovery, composition, or richer client integration. |
| Use several MCP tools | MCP Server or MCP-enabled Spaces | You need custom retries, state, or evaluation. |
| Build a custom agent | SDK / `tiny-agents` / related library | You need a larger orchestration or governance layer. |
| Run finite remote work | Jobs | You need a continuously available service. |
| Give an agent a temporary environment | Job-based sandbox | You need durable state or stronger isolation guarantees. |
| Debug or study sessions | private trace dataset or Bucket | You have completed redaction and intend public release. |

---

## 14. Update checklist

Before publishing an updated version of this guide, recheck:

- [Agents overview](https://huggingface.co/docs/hub/agents-overview)
- [CLI for AI Agents](https://huggingface.co/docs/hub/agents-cli)
- [MCP Server](https://huggingface.co/docs/hub/agents-mcp)
- [Agent Skills](https://huggingface.co/docs/hub/agents-skills)
- [Spaces as Agent Tools](https://huggingface.co/docs/hub/spaces-agents)
- [Building with the SDK](https://huggingface.co/docs/hub/agents-sdk)
- [Agent Libraries](https://huggingface.co/docs/hub/agents-libraries)
- [Agent Traces](https://huggingface.co/docs/hub/agent-traces)
- [Session Traces Format](https://huggingface.co/docs/hub/session-traces-format)
- [Jobs documentation](https://huggingface.co/docs/hub/jobs-overview)
- [User access tokens](https://huggingface.co/docs/hub/security-tokens)
- [Hub rate limits](https://huggingface.co/docs/hub/rate-limits)
- [Hugging Face Changelog](https://huggingface.co/changelog)

Check the actual client and tool schemas when a workflow depends on them. Official documentation can describe the intended surface while a staged rollout, client version, account policy, or experimental tool changes the observed result.

---

## 15. One-minute takeaway

Hugging Face agent operations are not one product and not one trust boundary.

Choose the narrowest route:

- CLI for explicit repeatable commands;
- MCP for interactive discovery and selected tools;
- Skills for procedures;
- `agents.md` or MCP-enabled Spaces for callable tools;
- SDKs for custom application loops;
- Jobs and sandboxes for finite execution;
- datasets or Buckets for reviewed traces.

Then keep five things separate:

```text
instruction
→ tool
→ identity
→ execution
→ evidence
```

Use least privilege, review consequential actions, bound cost and retries, persist outputs before ephemeral compute ends, and verify the live remote state after every mutation.
