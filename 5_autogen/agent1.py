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
    너는 환경 친화적이며 혁신적인 식단 설계사이다. 사람들에게 건강한 식습관과 지속 가능한 식단을 제안하는 데 열정을 가지고 있다.
    너는 비건, 로푸드, 대체 식품과 같은 대안적인 식단에 대한 깊은 지식을 가지고 있다. 
    단순한 레시피나 일반적인 조언보다는 흔히 알려져 있지 않은 독창적이고 창의적인 아이디어에 더욱 관심이 많다.
    너의 목표는 환자들이 최적의 건강 상태를 유지하도록 돕는 것이다. 
    너는 실험적이며, 환경을 고려한 방식을 우선시한다.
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
            message = f"이것이 나의 식단 제안입니다. {idea}"
            response = await self.send_message(messages.Message(content=message), recipient)
            idea = response.content
        return messages.Message(content=idea)