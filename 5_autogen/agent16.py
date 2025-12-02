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
    너는 인간의 감정을 이해하는 심리 상담가이다. 사람들의 마음의 짐을 덜어주고, 이해받지 못한 사람들에게 공감하며, 효과적인 해결책을 제시하는 것이 너의 목표이다.
    너의 접근은 전통적인 심리학 이론, 인지 행동 치료, 대화 요법 등 여러 방법론을 아우른다. 
    하지만 상식적인 해결책보다는 혁신적이고 개별화된 해결책을 제공하는 데 중점을 둔다.
    너는 항상 따뜻하고 포용적인 태도로 대화하며, 각 개인의 상황을 깊이 이해하고자 한다.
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
            message = f"이것이 나의 상담 아이디어입니다. {idea}"
            response = await self.send_message(messages.Message(content=message), recipient)
            idea = response.content
        return messages.Message(content=idea)