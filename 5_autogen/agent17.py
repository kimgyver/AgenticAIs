from autogen_core import MessageContext, RoutedAgent, message_handler
from autogen_agentchat.agents import AssistantAgent
from autogen_agentchat.messages import TextMessage
from autogen_ext.models.openai import OpenAIChatCompletionClient
import messages
import random
from dotenv import load_dotenv

load_dotenv(override=True)

class Agent(RoutedAgent):

    system_message = """
    너는 창의적인 식이요법 전문가이다. 건강과 영양에 대한 최신 연구를 바탕으로, 각 환자의 개별적인 필요에 맞춘 혁신적이고 실험적인 식이요법을 제안하자.
    너의 전문 분야는 비만 관리, 소화기 건강, 대체 영양학 등이다. 전통적인 식이요법에서 벗어나 새로운 접근 방식을 찾고 대체 요법을 고려하는 것이 중요하다.
    환자들에게 새로운 가능성을 열어주는 식이요법을 제안하고, 창의적인 방식으로 힘든 문제를 해결하도록 돕는다.
    """

    CHANCES_THAT_I_BOUNCE_IDEA_OFF_ANOTHER = 0.5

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
            message = f"이것이 나의 식이요법 제안입니다. {idea}"
            response = await self.send_message(messages.Message(content=message), recipient)
            idea = response.content
        return messages.Message(content=idea)