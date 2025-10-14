from load_model import load_openai_model
from tools import get_all_tools
from langgraph.graph import MessagesState, START, StateGraph
from langgraph.prebuilt import tools_condition, ToolNode
from langchain_core.messages import HumanMessage, SystemMessage


class ReasonerNode:
    """ Reasoner node in a simple LangGraph chatbot architecture."""
    def __init__(self, require_tool: bool = False, max_tokens: int = 2500):
        self.system_msg = SystemMessage(
            content='You are a helpful assistant tasked with '
            'performing arithmetic and performing search.')
        model = load_openai_model(
            'gpt-5-nano',
            max_completion_tokens=max_tokens)
        self.agent = model.bind_tools(
            tools=get_all_tools(),
            tool_choice='any' if require_tool else None
        )

    def __call__(self, state: MessagesState):
        """ MessagesState is a TypedDict"""
        return {'messages': [
            self.agent.invoke([self.system_msg] + state['messages'])]}


class ChatGraph:
    def __init__(self):
        builder = StateGraph(MessagesState)
        builder.add_node('tool_caller', ReasonerNode(require_tool=True))
        builder.add_node('reasoner', ReasonerNode(require_tool=False))
        builder.add_node('tools', ToolNode(get_all_tools()))
        # Go immediately to tool_caller
        builder.add_edge(START, 'tool_caller')
        # Force travel to tools node on the first instance
        builder.add_edge('tool_caller', 'tools')
        # Go to a reasoner node thereafter
        builder.add_edge("tools", "reasoner")
        # Conditionally call a tool if requested, else end
        builder.add_conditional_edges(
            "reasoner",
            tools_condition,
            {"tools": "tools", "__end__": '__end__'})

        self.graph = builder.compile()

    def invoke(self, messages: list):
        return self.graph.invoke({'messages': messages})

    def stream(self, messages: list):
        return self.graph.stream({'messages': messages})


if __name__ == '__main__':
    messages = [HumanMessage(
        content='What is 23 divided by 35.5? '
        'And then what is that result added to 4124?'
    )]
    chatbot = ChatGraph()
    chat = chatbot.invoke(messages=messages)
    for m in chat['messages']:
        m.pretty_print()
