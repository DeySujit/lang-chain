from typing import List
from pydantic import BaseModel, Field
from dotenv import load_dotenv

load_dotenv()

from langchain.agents import create_agent
from langchain_core.messages import HumanMessage
from langchain_tavily import TavilySearch
from langchain_groq import ChatGroq

# (Optional) Keep schema for later/manual parsing
class Source(BaseModel):
    url: str = Field(description="The URL of the source")

class AgentResponse(BaseModel):
    answer: str
    sources: List[Source] = Field(default_factory=list)

# ✅ Groq model (NO structured output wrapper)
llm = ChatGroq(
    temperature=0,
    model="llama-3.3-70b-versatile"
)

tools = [TavilySearch()]

# ✅ Agent with tools 
agent = create_agent(
    model=llm,
    tools=tools
)

def main():
    result = agent.invoke(
        {
            "messages": HumanMessage(
                content=(
                    "Weather report of Kolkata in past 3 days."
                )
            )
        }
    )
    print("Raw Result",result)

    formatter_llm = llm.with_structured_output(AgentResponse)

    structured = formatter_llm.invoke(
        f"Convert this into JSON with 'answer' and 'sources':\n{result}"
    )

    print("Structure result",structured)

if __name__ == "__main__":
    main()