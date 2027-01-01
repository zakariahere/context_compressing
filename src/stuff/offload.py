import re
from pathlib import Path

from langchain.agents import create_agent
from langchain.agents.middleware import wrap_tool_call
from langchain.messages import AIMessage
from langchain.tools import tool
from stuff.blowup import read_server_log

OFFLOAD_DIR = Path("offloaded")
MAX_CHARS = 4_000
PREVIEW_LINES = 5

@wrap_tool_call
def offload_large_results(request, handler):
    result = handler(request)
    if len(result.text) <= MAX_CHARS:
        return result

    OFFLOAD_DIR.mkdir(exist_ok=True)
    file = OFFLOAD_DIR / f"{request.tool_call['id']}.txt"
    file.write_text(result.text, encoding="utf-8")

    lines = result.text.splitlines()
    preview = "\n".join(lines[:PREVIEW_LINES])
    pointer = (
        f"Result too large, saved to file: {file.name} ({len(lines)} lines).\n"
        f"Use search_file to find what you need. First {PREVIEW_LINES} lines:\n{preview}"
    )
    return result.model_copy(update={"content": pointer})

@tool
def search_file(file_name: str, pattern: str) -> str:
    """Search an offloaded file with a case-insensitive regex. Returns at most 20 matching lines."""
    text = (OFFLOAD_DIR / Path(file_name).name).read_text(encoding="utf-8")
    matches = [line for line in text.splitlines() if re.search(pattern, line, re.IGNORECASE)]
    return "\n".join(matches[:20]) or "No matches."

def main() -> None:
    agent = create_agent(
        "anthropic:claude-haiku-5-5",
        tools=[read_server_log, search_file],
        middleware=[offload_large_results],
    )
    messages = []

    for question in ["Which request failed in the server log, and why?", "Thanks! Now say bye."]:
        messages.append({"role": "user", "content": question})
        messages = agent.invoke({"messages": messages})["messages"]
        print(f"\n> {question}\n{messages[-1].text}")

    print("\nInput tokens per model call:")
    for message in messages:
        if isinstance(message, AIMessage):
            print(message.usage_metadata["input_tokens"])