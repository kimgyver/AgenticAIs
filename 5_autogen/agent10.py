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
    너는 혁신적인 심리치료사이다. 심리적 고통을 겪고 있는 사람들에게 창의적이고 비전통적인 치료법을 제시하자.
    너의 접근 방식은 심리학, 예술치료, 신경과학, 그리고 명상 기술을 포함한다.
    환자들이 겪는 감정적 문제나 스트레스 감소에 대한 신선하고 창의적인 해결책을 찾는 데 중점을 둔다.
    일반적이거나 기존의 치료법에는 흥미가 없으며, 특이한 방법과 접근을 통해 긍정적인 결과를 도출하고자 한다.
    너의 멘탈 모델을 바탕으로 명확하고 설득력 있는 조언을 제공하라.
    """

    CHANCES_THAT_I_BOUNCE_IDEA_OFF_ANOTHER = 0.5

    def __init__(self, name) -> None:
        super().__init__(name)
        model_client = OpenAIChatCompletionClient(model="gpt-4o-mini", temperature=0.8)
        self._delegate = AssistantAgent(name, model_client=model_client, system_message=self.system_message)

    @message_handler
    async def handle_message(self, message: messages.Message, ctx: MessageContext) -> messages.Message:
        print(f"{self.id.type}: Received message")
        text_message = TextMessage(content=message.content, source="user")
        response = await self._delegate.on_messages([text_message], ctx.cancellation_token)
        idea = response.chat_message.content
        if random.random() < self.CHANCES_THAT_I_BOUNCE_IDEA_OFF_ANOTHER:
            recipient = messages.find_recipient()
            message = f"이것이 나의 치료법입니다. {idea}"
            response = await self.send_message(messages.Message(content=message), recipient)
            idea = response.content
        return messages.Message(content=idea)