from graph import Graph
from langchain_core.messages import HumanMessage, AIMessage, ToolMessage


class ChatBotSession:
    """ A handler for conversational interactions using the LangGraph. This
    mandates memory, so a separate class is used than the Graph where memory
    is optional.

    This class adds methods like memory resets/UI-related methods. Functional
    conversational flow is implemented in the Graph.
    """
    def __init__(self, thread_id: int, max_turns: int):
        config = self._initialize_config(thread_id=thread_id)
        self.graph = Graph(config=config)
        self.max_turns = max_turns

    @staticmethod
    def _initialize_config(thread_id: int):
        """ Format the thread_id into a config friendly to LangGraph API."""
        if not isinstance(thread_id, int) or thread_id <= 0:
            raise ValueError(f'Thread ID {thread_id} must be a valid int >= 0')
        return {'configurable': {'thread_id': thread_id}}

    def _memory_is_full(self):
        """ Check if the user has sent in max_turns queries."""
        num_turns = self.graph._get_user_count()
        return num_turns >= self.max_turns

    def _run_ai_turn(self, user_input: str):
        """ Run the AI's conversation turn."""
        for event in self.graph.stream(messages=[HumanMessage(user_input)]):
            for value in event.values():
                messages = value.get("messages", [])
                if messages == []:
                    continue
                message = messages[-1]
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

    def start(self):
        """ Start the session."""
        while True:
            try:
                user_input = input('User [q/exit to quit]: ')
                if user_input.lower() in ['q', 'exit']:
                    print('Ending chat...')
                    break
                elif user_input == '':
                    continue
                if self._memory_is_full():
                    print('[This chat session is out of memory. '
                          'Start another session to continue interacting.]')
                    break
                # Invoke the chatbot
                session._run_ai_turn(
                    user_input=user_input
                )
            except Exception as e:
                print(f'Unable to process user input: {e}')
                continue


if __name__ == '__main__':
    """ Run the chatbot application."""
    # Initialise the session
    session = ChatBotSession(thread_id=1, max_turns=10)
    session.start()
