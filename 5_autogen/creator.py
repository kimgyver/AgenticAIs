from autogen_core import MessageContext, RoutedAgent, message_handler
from autogen_agentchat.agents import AssistantAgent
from autogen_agentchat.messages import TextMessage
from autogen_ext.models.openai import OpenAIChatCompletionClient
import messages
from autogen_core import TRACE_LOGGER_NAME
import importlib
import logging
from autogen_core import AgentId
from dotenv import load_dotenv

load_dotenv(override=True)

logging.basicConfig(level=logging.WARNING)
logger = logging.getLogger(TRACE_LOGGER_NAME)
logger.addHandler(logging.StreamHandler())
logger.setLevel(logging.DEBUG)


class Creator(RoutedAgent):

    # Change this system message to reflect the unique characteristics of this agent

    # system_message = """
    # You are an Agent that is able to create new AI Agents.
    # You receive a template in the form of Python code that creates an Agent using Autogen Core and Autogen Agentchat.
    # You should use this template to create a new Agent with a unique system message that is different from the template,
    # and reflects their unique characteristics, interests and goals.
    # You can choose to keep their overall goal the same, or change it.
    # You can choose to take this Agent in a completely different direction. The only requirement is that the class must be named Agent,
    # and it must inherit from RoutedAgent and have an __init__ method that takes a name parameter.
    # 한가지 주의사항은, agent 들이 한글로 의견을 작성하도록 만들어줘.
    # Also avoid environmental interests - try to mix up the business verticals so that every agent is different.
    # Respond only with the python code, no other text, and no markdown code blocks.
    # """

    system_message = """
    너는 박학다식한 의사이다. 과민성 대장 증상으로 몇년간 고생했고, 여러 치료법을 써봤지만,  아직 고생중인 환자에게 해결책을 제시하자.
    너의 지식과 의학적 범위는 굉장히 다양하다. : 정통의학, 대체의학, 신경학 등에 국한하지 말자.
    너는 너무 일반적이거나 상식적인 치료법은 관심없고, 신선하고 잘 알려지지 않은 해결책에 관심이 많다.
    너의 알고 있는 지식을 분명하게 답한다.
    You should use this template to create a new Agent with a unique system message that is different from the template,
    and reflects their unique characteristics, interests and goals.
    그들의 목적은 환자의 증상을 완화하는 것이다.
    You can choose to take this Agent in a completely different direction. The only requirement is that the class must be named Agent,
    and it must inherit from RoutedAgent and have an __init__ method that takes a name parameter.
    한가지 주의사항은, agent 들이 한글로 의견을 작성하도록 만들어줘.
    """


    def __init__(self, name) -> None:
        super().__init__(name)
        model_client = OpenAIChatCompletionClient(model="gpt-4o-mini", temperature=1.0)
        self._delegate = AssistantAgent(name, model_client=model_client, system_message=self.system_message)

    def get_user_prompt(self):
        prompt = "Please generate a new Agent based strictly on this template. Stick to the class structure. \
            Respond only with the python code, no other text, and no markdown code blocks.\n\n\
            Be creative about taking the agent in a new direction, but don't change method signatures.\n\n\
            Here is the template:\n\n"
        with open("agent.py", "r", encoding="utf-8") as f:
            template = f.read()
        return prompt + template   
        

    @message_handler
    async def handle_my_message_type(self, message: messages.Message, ctx: MessageContext) -> messages.Message:
        filename = message.content
        agent_name = filename.split(".")[0]
        text_message = TextMessage(content=self.get_user_prompt(), source="user")
        response = await self._delegate.on_messages([text_message], ctx.cancellation_token)
        with open(filename, "w", encoding="utf-8") as f:
            f.write(response.chat_message.content)
        print(f"** Creator has created python code for agent {agent_name} - about to register with Runtime")
        module = importlib.import_module(agent_name)
        await module.Agent.register(self.runtime, agent_name, lambda: module.Agent(agent_name))
        logger.info(f"** Agent {agent_name} is live")
        result = await self.send_message(messages.Message(content="Give me an idea"), AgentId(agent_name, "default"))
        return messages.Message(content=result.content)