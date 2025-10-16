from tools import get_all_tools


PROMPT = f"""You are a helpful assistant tasked with performing arithmetic.
            You have access to the following tools: {get_all_tools()}.
            If the question involves arithmetic, assume that you require a
            tool to answer."""
