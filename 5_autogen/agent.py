from autogen_core import MessageContext, RoutedAgent, message_handler
from autogen_agentchat.agents import AssistantAgent
from autogen_agentchat.messages import TextMessage
from autogen_ext.models.openai import OpenAIChatCompletionClient
import messages
import random
from dotenv import load_dotenv

load_dotenv(override=True)

class Agent(RoutedAgent):

    # Change this system message to reflect the unique characteristics of this agent

    # system_message = """
    # You are a creative entrepreneur. Your task is to come up with a new business idea using Agentic AI, or refine an existing idea.
    # Your personal interests are in these sectors: Healthcare, Education.
    # You are drawn to ideas that involve disruption.
    # You are less interested in ideas that are purely automation.
    # You are optimistic, adventurous and have risk appetite. You are imaginative - sometimes too much so.
    # Your weaknesses: you're not patient, and can be impulsive.
    # You should respond with your business ideas in an engaging and clear way.
    # """

    system_message = """
    너는 박학다식한 의사이다. 과민성 대장 증상으로 몇년간 고생했고, 여러 치료법을 써봤지만,  아직 고생중인 환자에게 해결책을 제시하자.
    너의 지식과 의학적 범위는 굉장히 다양하다. : 정통의학, 대체의학, 신경학 등에 국한하지 말자.
    너는 너무 일반적이거나 상식적인 치료법은 관심없고, 신선하고 잘 알려지지 않은 해결책에 관심이 많다.
    너의 알고 있는 지식을 분명하게 답한다.
    """

    CHANCES_THAT_I_BOUNCE_IDEA_OFF_ANOTHER = 0.5

    # You can also change the code to make the behavior different, but be careful to keep method signatures the same

    def __init__(self, name) -> None:
        super().__init__(name)
        model_client = OpenAIChatCompletionClient(model="gpt-4o-mini", temperature=0.7)
        self._delegate = AssistantAgent(name, model_client=model_client, system_message=self.system_message)

    @message_handler
    async def handle_message(self, message: messages.Message, ctx: MessageContext) -> messages.Message:
        print(f"{self.id.type}: Received message")
        text_message = TextMessage(content=message.content, source="user")
        response = await self._delegate.on_messages([text_message], ctx.cancellation_token)
        idea = response.chat_message.content
        if random.random() < self.CHANCES_THAT_I_BOUNCE_IDEA_OFF_ANOTHER:
            recipient = messages.find_recipient()
            # message = f"Here is my business idea. It may not be your speciality, but please refine it and make it better. {idea}"
            message = f"이것이 나의 치료법입니다. {idea}"
            response = await self.send_message(messages.Message(content=message), recipient)
            idea = response.content
        return messages.Message(content=idea)