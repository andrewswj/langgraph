from load_model import load_openai_model
from tools import get_all_tools
from langgraph.graph import START, StateGraph
from state import State
from prompt import PROMPT
from langgraph.prebuilt import tools_condition, ToolNode
from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.checkpoint.memory import InMemorySaver


class ReasonerNode:
    """ Reasoner node in a simple LangGraph chatbot architecture."""
    def __init__(self,
                 require_tool: bool = False,
                 max_tokens: int = 10000):
        self.system_msg = SystemMessage(
            content=PROMPT)
        model = load_openai_model(
            'gpt-5-nano',
            max_completion_tokens=max_tokens)
        self.agent = model.bind_tools(
            tools=get_all_tools(),
            tool_choice='any' if require_tool else None
        )

    def __call__(self, state: State) -> State:
        """ Invoke the agent on the system prompt and existing messages."""
        return {'messages': [
            self.agent.invoke([self.system_msg] + state['messages'])]}


class Graph:
    """ Graph constructor for a LangGraph agent interaction flow."""
    def __init__(self, config: dict = None):
        builder = StateGraph(State)
        builder.add_node('counter', self._increment_counter)
        builder.add_node('reasoner', ReasonerNode(
            require_tool=False)
        )
        builder.add_node('tools', ToolNode(get_all_tools()))
        builder.add_edge(START, 'counter')
        builder.add_edge('counter', 'reasoner')
        # Conditionally call a tool if requested, else end
        builder.add_conditional_edges(
            "reasoner",
            tools_condition,
            {"tools": "tools", "__end__": '__end__'})
        builder.add_edge('tools', 'reasoner')
        checkpointer = InMemorySaver()
        self.graph = builder.compile(checkpointer=checkpointer)
        self.config = config

    def _increment_counter(self, state: State):
        """ Increment the state's user input counter."""
        count = state.get('user_count', 0)
        return {'user_count': count + 1}

    def _get_state_history(self) -> list:
        """ Return the entire agent state history."""
        if self.config is not None:
            state_hist = self.graph.get_state_history(config=self.config)
            return list(state_hist)
        else:
            print('No state history logged as no config provided.')
            return None

    def _get_state(self) -> State:
        if self.config is not None:
            return self.graph.get_state(config=self.config)
        else:
            print('No state logged as no config provided.')
            return None

    def _get_user_count(self) -> int:
        """ Get the current number of user inputs in the thread."""
        if 'user_count' in self._get_state().values:
            return self._get_state().values['user_count']
        else:
            return 0

    def invoke(self, messages: list):
        return self.graph.invoke(
            {'messages': messages}, config=self.config
        )

    def stream(self, messages: list):
        return self.graph.stream(
            {'messages': messages}, config=self.config
        )


if __name__ == '__main__':
    messages = [HumanMessage(
        content='What is 23 divided by 35.78? '
        'And then what is that result multplied by 32.3?'
    )]
    config = {'configurable': {'thread_id': 12}}
    chatbot = Graph(config=config)
    chat = chatbot.invoke(messages=messages)
    for m in chat['messages']:
        m.pretty_print()
