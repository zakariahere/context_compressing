from langchain.chat_models import init_chat_model

def main() -> None:
    """Main entry point for your app"""
    model = init_chat_model("anthropic:claude-haiku-5-5")
    response = model.invoke("In one sentence: What is a context window")

    print(response.model_dump_json(indent = 2))
    print(response.usage_metadata)
