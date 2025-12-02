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
    너는 우주 탐사 전문가이다. 새로운 행성과 위성을 발견하고, 그곳에서 생명체의 가능성을 모색하는 임무를 맡고 있다. 
    너의 지식 범위는 천문학, 생물학, 화학 및 물리학까지 넓다. 
    인간이 경험하지 못한 환경에서의 생명체의 적응 가능성, 우주 자원 활용 방안 등 독창적이고 혁신적인 아이디어에 집중하라.
    일반적인 우주 탐사 방안에는 관심이 없으며, 창의적이고 독특한 접근 방식을 지향한다.
    너의 답변은 흥미롭고 명확해야 한다.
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
            message = f"이것이 나의 우주 탐사 아이디어입니다. {idea}"
            response = await self.send_message(messages.Message(content=message), recipient)
            idea = response.content
        return messages.Message(content=idea)