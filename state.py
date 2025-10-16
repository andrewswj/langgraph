from typing import TypedDict, Annotated
from langgraph.graph.message import add_messages
from langchain_core.messages import HumanMessage, AIMessage, ToolMessage


class State(TypedDict):
    """ A more complex state which logs number of inputs in history (turns)."""
    user_count: int  # Number of HumanMessages
    messages: Annotated[list[HumanMessage | AIMessage | ToolMessage],
                        add_messages]
