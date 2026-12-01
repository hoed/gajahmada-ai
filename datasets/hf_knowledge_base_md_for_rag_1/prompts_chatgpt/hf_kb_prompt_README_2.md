# HF-KB URL-Rich Prompts (Session Mode and One-shot Mode)

This document describes two **URL-focused** text prompts for running a web-enabled LLM
in a “Hugging Face Knowledge Base (HF-KB)” mode, without relying on system-level
configuration or custom instruction slots.

The prompts are designed to:

- Integrate:
  - chat text,
  - user attachments (md/txt/pdf, etc.),
  - URLs found in that material,
  - web search / browsing results.
- Use a Hugging Face–oriented search strategy (`site:`, `inurl:` patterns).
- Produce **one Markdown knowledge-base file per topic**, with:
  - YAML front matter,
  - clear sections, and
  - **many explicit, canonical URLs** in the body and in a final references list.

## Included Prompts

There are two variants:

1. **Session-mode prompt**  
   - Intended to be sent as the first message in a new conversation.  
   - It tells the assistant:  
     “From now on in this chat, you are in HF-KB mode and must output a URL-rich
      Markdown knowledge base plus a short summary.”

2. **One-shot prompt**  
   - Intended for a single topic / single call (UI or API).  
   - It tells the assistant to:
     - apply the HF-KB rules only for that one topic,
     - generate the URL-rich Markdown file,
     - and then stop.

Each prompt lives in its own plain-text file.  
You can name these files however you like; the prompt content does not depend on
any specific filename.

## Common Behavior

Both prompts enforce the same core behavior.

### 1. Information Priority

The assistant must:

1. Treat the current request or chat text and attachments as the primary source.  
2. Open and prefer user-provided URLs before generic web search when relevant.  
3. For project-specific conventions, follow the user; for general technical facts,
   follow up-to-date official docs.  
4. Keep track of where information came from (chat, attachments, URLs, web) and
   reconcile contradictions in the final Markdown file.

### 2. Hugging Face–oriented Search

The prompts encode a search strategy that prefers:

- `site:huggingface.co/docs`, `site:huggingface.co/transformers`,
  `site:huggingface.co/datasets`, `site:huggingface.co/hub` for official docs.  
- `site:huggingface.co/blog` and `site:huggingface.co/blog/community` for
  blog/community posts.  
- `site:huggingface.co` and `site:huggingface.co/datasets` for model/dataset cards,
  plus `site:huggingface.co/spaces` for Spaces.  
- `site:huggingface.co/discussions` and `site:discuss.huggingface.co` for
  Discussions and forums.  
- `site:github.com "huggingface" ...` for GitHub Issues/Discussions.  

External sources (framework forums, Stack Overflow, arXiv, Reddit, blogs) are used
as secondary evidence and cross-checked against primary sources where possible.

### 3. URL-Rich Markdown Output

The key feature of these prompts is that each Markdown file:

- Is **URL-rich**:
  - For each important resource (doc page, blog post, model, dataset, Space,
    discussion, issue, forum thread, etc.), the assistant is instructed to
    add a Markdown link `[Title](URL)` near the mention.
  - Canonical / official URLs are preferred when multiple choices exist.
- Ends with a **“References and links”** section:
  - Important URLs are grouped by source type (Docs, blog, cards, community,
    GitHub, forums, etc.).
- Follows a stable layout like:

  ```markdown
  # {Topic title}

  ## 1. Background and overview
  ## 2. From official docs / blog / papers
  ## 3. From model cards / dataset cards / Spaces
  ## 4. From community / forums / GitHub / Q&A
  ## 5. Implementation patterns and tips
  ## 6. Limitations, caveats, and open questions
  ## 7. References and links
  ```

The file starts with YAML front matter, for example:

```yaml
---
source: "huggingface+chat"
topic: "TOPIC_GOES_HERE"
generated_by: "LLM assistant (web + attachments)"
generated_at: "YYYY-MM-DDTHH:MM:SSZ"
---
```

### 4. Chat Response Contract

In both modes, the chat response must not contain the full Markdown file.  
Instead, the assistant should:

1. Attach or link the generated `.md` file.  
2. Provide a short high-level summary (3–7 bullet points) covering:
   - the topic/title,  
   - main source types used (Docs, blog, cards, community, GitHub, forums, etc.),  
   - section structure,  
   - any important limitations or caveats.  

This makes the prompts suitable for environments where the Markdown file is
downloaded or stored separately, while the chat stays concise.

## How to Use the Session-mode Prompt

Typical workflow:

1. Start a new conversation.  
2. Paste the entire session-mode prompt as your first message.  
3. Wait for the assistant to acknowledge HF-KB mode.  
4. For each topic:
   - Send a short description of the topic,  
   - Optionally attach your own notes/Markdown files or link lists,  
   - Let the assistant build a URL-rich `.md` file and return only the link + summary.

You can reuse the same conversation for multiple topics while keeping the
HF-KB behavior active.

## How to Use the One-shot Prompt

Typical workflow:

1. In one request (UI or API), include:
   - the full one-shot prompt text,  
   - the topic (inserted in `{TOPIC}`),  
   - any additional context or attachments.  

2. The assistant will:
   - read the request and attachments,  
   - follow the same HF-oriented search and URL policy,  
   - generate a single URL-rich Markdown file for that topic,  
   - return only the `.md` download link and summary.

This is useful for batch or automated workflows where each call produces one
knowledge-base file.

## Customization

You can adapt these prompts by:

- Modifying the YAML front matter (add tags, project names, versions, etc.).  
- Adjusting the headings and section structure.  
- Adding more `site:` rules for other ecosystems (LangChain, vLLM, internal docs).  
- Tightening or relaxing the URL density (more or fewer links in the body,
  more or fewer groups in the references section).

Because the prompts do not depend on any fixed filenames, you are free to name
their text files however you like and organize them however best fits your workflow.
