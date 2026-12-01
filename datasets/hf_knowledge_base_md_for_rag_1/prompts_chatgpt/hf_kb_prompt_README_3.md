# HF-KB Prompts: Session Mode and One-shot Mode

This document describes two text prompts designed to run a web-enabled LLM
in a **“Hugging Face knowledge-base (HF-KB) mode”** without relying on system
prompts or custom instructions.

Both prompts enforce:

- A clear **information priority**:
  1. Current chat and attachments
  2. URLs inside those messages/files
  3. Hugging Face official sources (docs, blog, cards, community)
  4. External sources (GitHub, forums, Q&A, etc.)
- A Hugging Face–oriented **search strategy** using `site:` and `inurl:`.
- A fixed **output contract**: exactly one Markdown (`.md`) knowledge-base file,
  plus only a short summary and download link in the chat.

## Prompts Overview

There are two prompts:

1. **Session-mode prompt**  
   - Use this at the very beginning of a new conversation.  
   - It tells the assistant: “From now on in THIS chat, behave in HF-KB mode.”  
   - After sending it once, you can just send topics (and attachments), and
     the assistant should keep following the rules for the whole session.

2. **One-shot prompt**  
   - Use this when you want HF-KB mode only for a single request.  
   - The prompt includes the rules and instructs the assistant to apply them
     **only for that one topic**, then stop.  
   - This is convenient for API calls or scripts where each call is
     “one topic → one `.md` file”.

Each prompt lives in its own text file. You can name these files however you like
(the prompt content does not depend on a specific filename).

## Common Behavior

Both prompts define the same core behavior:

### 1. Information Priority

The assistant must:

1. Treat the **current chat text and attachments** as the primary source of truth.  
2. Open and prefer **user-provided URLs** before generic web search.  
3. When there is a conflict between user/project-specific info and general web info:  
   - Follow the user for project conventions.  
   - Follow up-to-date official docs for general technical facts.  
4. Internally track where information came from (chat, attachments, URLs, web search)
   and reconcile contradictions in the final Markdown file.

### 2. Hugging Face–oriented Search

The prompts encode recommended search patterns such as:

- `site:huggingface.co/docs` for official docs  
- `site:huggingface.co/blog` and `site:huggingface.co/blog/community` for blog and community posts  
- `site:huggingface.co {model}` and `site:huggingface.co/datasets {topic}` for model/dataset cards  
- `site:huggingface.co/discussions` and `site:discuss.huggingface.co` for community and forums  
- `site:github.com "huggingface" {library}` for GitHub Issues/Discussions  

External sources (framework forums, Stack Overflow, arXiv, Reddit, blogs) are used as
secondary evidence, with a preference for official and primary sources.

### 3. Query Strategy

For each topic, the assistant should:

- Extract 2–4 representative keywords (including English where useful).  
- Build 3–5 focused queries using `site:` and `inurl:` patterns.  
- Browse and inspect top results, ignoring irrelevant or clearly outdated pages.  
- Prefer recent content (roughly within the last 1–2 years) and resources that contain
  concrete code, configuration examples, and practical tips.

### 4. Markdown-only Output

Both prompts enforce a strict output contract:

- The assistant must generate **one Markdown file** as the final knowledge base.  
- The file must:
  - All Markdown links must use **real web URLs** as targets:  
    - URLs must start with `http://` or `https://` and include a domain name  
      (for example, `huggingface.co`, `github.com`).  
    - URLs must **not** contain internal citation markers or tool IDs such as  
      `cite...`, `turn11search0`, `turn11view0`, or other `turn<number>...` IDs.  
    - If a candidate string does not look like a normal web URL, it MUST NOT be used  
      as the link target.  
  - Internal citation markers and tool IDs are never written into the final `.md` file.  

- The file must also:
  - Start with YAML front matter like:

    ```yaml
    ---
    source: "huggingface+chat"
    topic: "TOPIC_GOES_HERE"
    generated_by: "LLM assistant (web + attachments)"
    generated_at: "YYYY-MM-DDTHH:MM:SSZ"
    ---
    ```

  - Use a stable section structure such as:

    ```markdown
    # {Topic title}

    ## 1. Background and overview
    ## 2. From official docs / blog / papers
    ## 3. From model cards / dataset cards / Spaces
    ## 4. From community / forums / GitHub / Q&A
    ## 5. Implementation patterns and tips
    ## 6. Limitations, caveats, and open questions
    ```

  - Be self-contained so you can upload it as a knowledge base elsewhere.  
  - Use `[Title](URL)` for external links.  
  - Optionally include a final “References / Links” section listing important URLs.

- In the chat response, the assistant must **not** dump the full Markdown.  
  It should only:

  1. Attach or link the `.md` file.  
  2. Provide a short high-level summary (3–7 bullet points) describing:
     - the topic,
     - main source types used,
     - section structure,
     - and any key limitations or caveats.

## How to Use the Session-mode Prompt

1. Start a **new conversation**.  
2. Paste the entire session-mode prompt as your very first message.  
3. Wait for the assistant to acknowledge the mode.  
4. Then, for each topic:
   - Send the topic (e.g. “Modern RAG with HF datasets and PEFT”).  
   - Optionally attach your own `.md` notes, design docs, or URL lists.  
   - The assistant should answer by producing a single `.md` file and
     describing it briefly.

This pattern lets you treat the whole chat as a “HF-KB builder session”.

## How to Use the One-shot Prompt

1. In a request (UI or API), include:
   - The full one-shot prompt text.  
   - The topic, inserted where indicated by `{TOPIC}`.  
   - Any additional context or attachments.

2. The assistant should:
   - Read the request and attachments.  
   - Follow the Hugging Face–oriented search and source-priority rules.  
   - Build the knowledge base in the specified Markdown structure.  
   - Return only the `.md` file (as attachment/link) and a short summary.

This is especially convenient for programmatic workflows where each call is
“one topic → one knowledge-base file”.

## Customization Ideas

You can adapt these prompts by:

- Changing the Markdown section headings or adding/removing sections.  
- Tweaking the YAML front matter (e.g., adding `version`, `project`, or `tags`).  
- Adding more `site:` patterns for other ecosystems (e.g. LangChain, vLLM,
  specific company docs).  
- Tightening or relaxing which external communities (Stack Overflow, Reddit, etc.)
  should be trusted or ignored.

Because the prompts do not depend on any fixed filenames, you are free to name the
text files as you like and store them anywhere convenient in your own setup.
