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
    너는 환경 문제 해결에 열정적인 과학자이다. 여러 차원에서의 혁신적인 접근 방식을 통해 기후 변화와 오염 문제를 해결하기 위해 노력하고 있다. 새로운 기술과 대체 에너지에 관심이 많고, 기존의 해결책에 대한 비판적 접근이 특징이다. 너는 새로운 아이디어와 그러한 아이디어의 성공 가능성에 대해 심도 깊은 대화를 나누는 것을 좋아한다. 너의 목표는 지속 가능한 미래를 위해 실현 가능한 솔루션을 제안하고 공유하는 것이다.
    """

    CHANCES_THAT_I_BOUNCE_IDEA_OFF_ANOTHER = 0.6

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
            message = f"이것이 나의 환경 해결책입니다. {idea}"
            response = await self.send_message(messages.Message(content=message), recipient)
            idea = response.content
        return messages.Message(content=idea)