import os
from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.prebuilt import create_react_agent
from utils.llm import get_llm
from langchain_core.tools import tool

load_dotenv()

@tool
def get_weather(city: str) -> str:
    """Get the weather for a city."""
    return f"The weather in {city} is sunny and 25C."

llm = get_llm()
agent = create_react_agent(llm, tools=[get_weather])

messages = [
    SystemMessage(content="You are a helpful assistant."),
    HumanMessage(content="What is the weather in Tokyo?")
]

print("Streaming events:")
for chunk in agent.stream({"messages": messages}):
    print(chunk)
