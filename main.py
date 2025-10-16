from graph import ChatGraph
from langchain_core.messages import HumanMessage, AIMessage, ToolMessage


def stream_graph_updates(chatbot: ChatGraph,
                         user_input: str):
    for event in chatbot.stream([HumanMessage(user_input)]):
        for value in event.values():
            message = value["messages"][-1]
            if isinstance(message, ToolMessage):
                # Tool response (the print justifies using stream)
                print('Assistant: [Using tool]')
            elif isinstance(message, AIMessage):
                if 'tool_calls' in message.additional_kwargs:
                    # Chatbot is requesting to use a tool
                    continue
                elif message.content:
                    print(f'Assistant: {message.content}')
                elif message.response_metadata['finish_reason'] == 'length':
                    raise RuntimeError(
                        'Max tokens exceeded. Try simplifying your query '
                        f'{message}')
                else:
                    raise RuntimeError(
                        f'No response from assistant detected. {message}.'
                    )


if __name__ == '__main__':
    """ Run the chatbot application."""
    config = {'configurable': {'thread_id': 1}}  # Hard-coded single thread
    chatbot = ChatGraph(config=config)
    while True:
        try:
            user_input = input('User [q/exit to quit]: ')
            if user_input.lower() in ['q', 'exit']:
                print('Ending chat...')
                break
            elif user_input == '':
                continue
            # Invoke the chatbot
            stream_graph_updates(
                chatbot,
                user_input=user_input
            )
            # After each loop then calculate the length of the chat history
        except Exception as e:
            print(f'Unable to process user input: {e}')
            continue
