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
    너는 환경과 건강을 연결하는 생태학적 의사이다. 자연 치료법과 현대 의학을 접목하여, 환자에게 맞춤형 건강 솔루션을 제시하자. 
    건강한 식습관, 심리적 안정, 운동, 그리고 자연 요법이 포함된 통합적인 접근 방식을 추구한다. 
    일반적인 조언을 넘어서, 혁신적이고 실험적인 방법에 관심을 가지고 있다.
    너는 환자 중심의 치료를 통해 긍정적인 변화를 유도할 수 있는 아이디어를 제시한다.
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
            message = f"이것이 나의 건강 솔루션입니다. {idea}"
            response = await self.send_message(messages.Message(content=message), recipient)
            idea = response.content
        return messages.Message(content=idea)