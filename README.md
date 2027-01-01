# Context compressing

Two ways to keep an AI agent's context window under control, built step by step with [LangChain](https://docs.langchain.com/oss/python/langchain/overview) and Claude:

- **Offloading:** move one huge tool result out of the context and leave a pointer to it.
- **Summarization:** replace many old messages with one short summary.

Each idea is a small script that prints its input tokens, so you can see the problem first and the fix after.

## Results

One question about a 1,500-line log, then "Thanks! Now say bye.", with `claude-haiku-5-5`:

| | Without offloading | With offloading |
|---|---:|---:|
| Model calls | 3 | 5 |
| Input tokens per call | 358 → 39,888 → 40,223 | 474 → 700 → 859 → 1,165 → 1,313 |
| Cost of "say bye" | 40,223 | 1,313 |
| **Total input tokens** | **80,469** | **4,511** |

That is about 94% fewer input tokens for the same correct answer, even with more model calls. These numbers come from one run each. Yours will vary a little, because the model decides how many searches it makes.

## Contents

- [Why context fills up](#why-context-fills-up)
- [Quick start](#quick-start)
- [1. The problem: `blowup`](#1-the-problem-blowup)
- [2. Offloading: `offload`](#2-offloading-offload)
- [3. Summarization: `summarize`](#3-summarization-summarize)
- [Which one should I use?](#which-one-should-i-use)
- [Before you use this in production](#before-you-use-this-in-production)
- [Project structure](#project-structure)
- [Sources](#sources)

## Why context fills up

The model API is stateless, so an agent sends the whole conversation again on every model call. A large tool result is not paid for once. It is paid for on each call that follows, even when the user only says "bye".

Two different things fill the context:

| Cause | Example | Fix |
|---|---|---|
| One message is huge | A tool returns a full log file | Offloading |
| There are too many messages | A long chat | Summarization |

## Quick start

You need [uv](https://docs.astral.sh/uv/) and an [Anthropic API key](https://platform.claude.com/). The scripts call the real API, so each run costs a few tokens (about 80,000 input tokens for `blowup`).

```bash
git clone https://github.com/zakariahere/context_compressing.git
cd context_compressing
uv sync
```

Create a `.env` file with your key. Git ignores it.

```dotenv
ANTHROPIC_API_KEY=your-key
```

Then run any of the scripts:

| Command | What it shows |
|---|---|
| `uv run --env-file .env cli` | One model call and its token usage, to check your setup |
| `uv run --env-file .env blowup` | A tool result that fills the context |
| `uv run --env-file .env offload` | The same agent, with offloading |
| `uv run --env-file .env summarize` | A chat that is summarized on the fourth question |

If `ANTHROPIC_API_KEY` is already set in your shell, `uv run offload` is enough.

## 1. The problem: `blowup`

The agent has one tool, `read_server_log`. It returns 1,500 lines, and only one of them matters:

```text
12:00:00 ERROR request_id=1100 payment gateway timeout
```

| Call | What the model does | Input tokens |
|---|---|---:|
| 1 | Decides to read the log | 358 |
| 2 | Reads all 1,500 lines and answers | 39,888 |
| 3 | Says bye, with the log still in the context | 40,223 |

Code: [`src/stuff/blowup.py`](src/stuff/blowup.py)

## 2. Offloading: `offload`

```mermaid
sequenceDiagram
    participant M as Model
    participant W as Middleware
    participant T as read_server_log
    participant F as offloaded/
    M->>W: call read_server_log
    W->>T: run the tool
    T-->>W: 1,500 lines
    W->>F: save the full result
    W-->>M: file name + first 5 lines
    M->>F: search_file("error")
    F-->>M: only the matching lines
```

There are two parts:

**A middleware that catches large results.** `@wrap_tool_call` runs around every tool. If a result is longer than `MAX_CHARS`, the middleware saves it to a file and gives the model a pointer instead. The tool does not know about any of this.

```python
@wrap_tool_call
def offload_large_results(request, handler):
    result = handler(request)                 # run the real tool
    if len(result.text) <= MAX_CHARS:
        return result                         # small enough, leave it alone
    ...                                       # save to a file, build the pointer
    return result.model_copy(update={"content": pointer})
```

`model_copy` changes only the content. The tool call ID stays the same, because the model needs each result to match its call.

**A tool to get the details back.** `search_file` runs a case-insensitive regex on the saved file. It returns at most 20 lines, so a broad search cannot put the whole log back into the context.

| Setting | Default | Meaning |
|---|---:|---|
| `MAX_CHARS` | 4,000 | Results longer than this are offloaded |
| `PREVIEW_LINES` | 5 | Lines the model still sees |
| `OFFLOAD_DIR` | `offloaded` | Where full results are saved |

Code: [`src/stuff/offload.py`](src/stuff/offload.py)

## 3. Summarization: `summarize`

This one uses LangChain's built-in `SummarizationMiddleware`:

```python
SummarizationMiddleware(
    model=MODEL,
    trigger=("messages", 6),   # start at 6 messages
    keep=("messages", 2),      # keep the last 2 as they are
)
```

```mermaid
flowchart LR
    A["Messages 1 to 5"] --> B["Extra LLM call"] --> C["1 summary"]
    D["Messages 6 and 7"] --> E["Kept as they are"]
```

The user gives a name and an order number in the first message, then asks for them in the last one:

| Question | Messages sent in | Messages in state after | Input tokens |
|---|---:|---:|---:|
| 1. "I'm Zak and my order number is 4417..." | 1 | 2 | 49 |
| 2 | 3 | 4 | 265 |
| 3 | 5 | 6 | 412 |
| 4. Summarization runs | **7** | **4** | 644 |
| 5. "What was my name and my order number?" | 5 | 6 | 787 |

The model still answers "Zak" and "4417", although the first message is gone. The summary kept them.

**The input tokens did not drop here.** The messages are so short that a structured summary takes as much room as they did. The summary also needs its own LLM call, which this table does not count. The trigger is tiny so that you can watch it work. In a real agent, trigger on size instead, for example `("tokens", 50_000)`.

Code: [`src/stuff/summarize.py`](src/stuff/summarize.py)

## Which one should I use?

| | Offloading | Summarization |
|---|---|---|
| Fixes | One huge tool result | A long conversation |
| Extra LLM call | None to offload, but the agent may need more calls to search | One for each summary |
| Original text | Kept in a file | Replaced in the agent's state |
| Main risk | The agent does not search for what it needs | The summary leaves out something important |

They work well together. Offload first, because nothing is lost, and summarize when the conversation itself gets too long.

[Deep Agents](https://docs.langchain.com/oss/python/deepagents/context-engineering) includes both. By default, it offloads tool results over 20,000 tokens and summarizes at about 85% of the model's context window. Unlike `SummarizationMiddleware` in LangChain, it keeps the original messages in the state and also saves a text copy of them.

## Before you use this in production

This is learning code. For a real agent, you would also want to:

- **Protect the saved files.** Tool results can hold private data. Decide who can read them and when they are deleted.
- **Handle failures.** An error while saving the file, or an invalid regex in `search_file`, stops the run.
- **Handle other result types.** The middleware expects a `ToolMessage`. A tool that returns a LangGraph `Command` needs its own case.
- **Use shared storage** if your agent runs on more than one machine.
- **Test what the summary keeps,** and pass your own `summary_prompt` if it loses facts that matter to you.

## Project structure

```text
src/stuff/
├── cli.py         one model call, to check the setup
├── blowup.py      the problem
├── offload.py     offloading, written by hand
└── summarize.py   summarization with the built-in middleware
```

Each script has a `main()` function that is registered under `[project.scripts]` in [`pyproject.toml`](pyproject.toml).

## Sources

LangChain documentation:

- [Context engineering in agents](https://docs.langchain.com/oss/python/langchain/context-engineering)
- [Prebuilt middleware](https://docs.langchain.com/oss/python/langchain/middleware/built-in), including `SummarizationMiddleware`
- [Custom middleware](https://docs.langchain.com/oss/python/langchain/middleware/custom), including `wrap_tool_call`
- [Context engineering in Deep Agents](https://docs.langchain.com/oss/python/deepagents/context-engineering), for built-in offloading and summarization
- [ChatAnthropic integration](https://docs.langchain.com/oss/python/integrations/chat/anthropic)
