from langchain_openai import ChatOpenAI


# Create a model with max_tokens set and so on for configurability
def load_openai_model(model_str_name: str, max_completion_tokens: int):
    if model_str_name == 'gpt-5-nano':
        return ChatOpenAI(
            model=model_str_name,
            max_tokens=max_completion_tokens,
            temperature=0
        )
    else:
        raise ValueError(f'Model name {model_str_name} not yet supported.')
