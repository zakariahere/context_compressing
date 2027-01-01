from langchain.agents import create_agent
from langchain_core.messages import  AIMessage
from langchain_core.tools import tool


@tool
def read_server_log() -> str:
    """Read the full server log."""
    lines = [f"12:00:00 INFO request_id={i} path=/api/orders status=200" for i in range(1500)]
    lines[1100] = "12:00:00 ERROR request_id=1100 payment gateway timeout"
    return "\n".join(lines)

def main() -> None:
    print("*** Starting agent ***")
    agent = create_agent("anthropic:claude-haiku-5-5", tools=[read_server_log])
    messages = []

    for question in ["Which request failed in the server log, and why?", "Thanks! Now say bye."]:
        messages.append({"role" : "user", "content" : question})
        messages = agent.invoke({"messages" : messages})["messages"]
        print(f"\n>{question}\n{messages[-1].text}")

        print("\nInput tokens per model call:")
        for message in messages:
            if isinstance(message, AIMessage):
                print(f"> {message.usage_metadata["input_tokens"]}")