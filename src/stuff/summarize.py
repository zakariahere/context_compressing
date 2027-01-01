from langchain.agents import create_agent
from langchain.agents.middleware import SummarizationMiddleware

MODEL = "anthropic:claude-haiku-5-5"

QUESTIONS = [
    "Hi! I'm Zak and my order number is 4417. Explain what a message queue is.",
    "How is a topic different from a queue?",
    "What is a consumer group?",
    "What does at-least-once delivery mean?",
    "What was my name and my order number?",
]

def main() -> None:
    agent = create_agent(
        MODEL,
        system_prompt="Answer in two or three sentences.",
        middleware=[
            SummarizationMiddleware(
                model=MODEL,
                trigger=("messages", 6),
                keep=("messages", 2),
            ),
        ],
    )
    messages = []

    for question in QUESTIONS:
        messages.append({"role": "user", "content": question})
        sent = len(messages)
        messages = agent.invoke({"messages": messages})["messages"]
        tokens = messages[-1].usage_metadata["input_tokens"]
        print(f"\n> {question}\n{messages[-1].text}")
        print(f"[messages sent in: {sent}, messages in state now: {len(messages)}, input tokens: {tokens}]")

    print("\n=== Final state ===")
    for message in messages:
        print(f"\n[{message.type}] {message.text}")