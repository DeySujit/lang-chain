# from typing import TypedDict, Annotated

# from dotenv import load_dotenv

# load_dotenv()

# from langchain_core.messages import BaseMessage, HumanMessage
# from langgraph.graph import END, StateGraph
# from langgraph.graph.message import add_messages

# from chains import generate_chain, reflect_chain

# print("CODE IS EXECUTING:......")
# class MessageGraph(TypedDict):
#     messages: Annotated[list[BaseMessage], add_messages]


# REFLECT = "reflect"
# GENERATE = "generate"


# def generation_node(state: MessageGraph):
#     return {"messages": [generate_chain.invoke({"messages": state["messages"]})]}


# def reflection_node(state: MessageGraph):
#     res = reflect_chain.invoke({"messages": state["messages"]})
#     return {"messages": [HumanMessage(content=res.content)]}


# builder = StateGraph(state_schema=MessageGraph)
# builder.add_node(GENERATE, generation_node)
# builder.add_node(REFLECT, reflection_node)
# builder.set_entry_point(GENERATE)


# def should_continue(state: MessageGraph):
#     if len(state["messages"]) > 6:
#         return END
#     return REFLECT


# builder.add_conditional_edges(GENERATE, should_continue)
# builder.add_edge(REFLECT, GENERATE)

# graph = builder.compile()
# print(graph.get_graph().draw_mermaid())
# graph.get_graph().print_ascii()

# if __name__ == "__main__":
#     print("Hello LangGraph")
#     inputs = {
#         "messages": [
#             HumanMessage(
#                 content="""Make this tweet better:"
#                                     @LangChainAI
#             — newly Tool Calling feature is seriously underrated.

#             After a long wait, it's  here- making the implementation of agents across different models with function calling - super easy.

#             Made a video covering their newest blog post

#                                   """
#             )
#         ]
#     }
#     response = graph.invoke(inputs)
#     print(response)


# =========================
# main.py
# =========================

from typing import TypedDict, Annotated

from dotenv import load_dotenv

load_dotenv()

from langchain_core.messages import (
    BaseMessage,
    HumanMessage,
    AIMessage,
)

from langgraph.graph import END, StateGraph
from langgraph.graph.message import add_messages

from chains import generate_chain, reflect_chain


# =========================
# STATE
# =========================

class MessageGraph(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]


REFLECT = "reflect"
GENERATE = "generate"


# =========================
# GENERATION NODE
# =========================

def generation_node(state: MessageGraph):

    response = generate_chain.invoke(
        {
            "messages": state["messages"][-4:]
        }
    )

    return {
        "messages": [
            AIMessage(content=response.content)
        ]
    }


# =========================
# REFLECTION NODE
# =========================

def reflection_node(state: MessageGraph):

    response = reflect_chain.invoke(
        {
            "messages": state["messages"][-4:]
        }
    )

    return {
        "messages": [
            HumanMessage(content=response.content)
        ]
    }


# =========================
# GRAPH
# =========================

builder = StateGraph(MessageGraph)

builder.add_node(GENERATE, generation_node)
builder.add_node(REFLECT, reflection_node)

builder.set_entry_point(GENERATE)


# =========================
# STOP CONDITION
# =========================

def should_continue(state: MessageGraph):

    # limit iterations
    if len(state["messages"]) >= 4:
        return END

    return REFLECT


builder.add_conditional_edges(
    GENERATE,
    should_continue
)

builder.add_edge(
    REFLECT,
    GENERATE
)

graph = builder.compile()


# =========================
# MAIN
# =========================

if __name__ == "__main__":

    inputs = {
        "messages": [
            HumanMessage(
                content="""
Make this tweet better:

@LangChainAI's new Tool Calling feature is underrated.

It makes building agents across multiple LLMs dramatically easier.

I made a full video breaking it down.
                """
            )
        ]
    }

    response = graph.invoke(inputs)

    print("\nFINAL RESPONSE:\n")

    for m in response["messages"]:
        print("\n-----------------\n")
        print(m.content)
