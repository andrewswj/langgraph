from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import InMemorySaver
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
from state import State
from pprint import pprint


def node_a(state: State):
    return {"user_count": 0, "messages": [HumanMessage('hi')]}


def node_b(state: State):
    return {"user_count": 0, "messages": [AIMessage("bye")]}


workflow = StateGraph(State)
workflow.add_node(node_a)
workflow.add_node(node_b)
workflow.add_edge(START, "node_a")
workflow.add_edge("node_a", "node_b")
workflow.add_edge("node_b", END)

checkpointer = InMemorySaver()
graph = workflow.compile(checkpointer=checkpointer)

config = {"configurable": {"thread_id": "1"}}
graph.invoke({"user_count": 0, "messages": [SystemMessage('START')]}, config)

# print(graph.get_state(config))  # Get the last state
pprint(list(graph.get_state_history(config)))  # Get all the history
