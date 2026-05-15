# from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
# from langchain_openai import ChatOpenAI
# from langchain_groq import ChatGroq

# reflection_prompt = ChatPromptTemplate.from_messages(
#     [
#         (
#             "system",
#             "You are a Twitter growth expert. "
#             "Critique the tweet briefly and suggest improvements "
#             "for virality, clarity, and engagement in under 100 words.",
#         ),
#         MessagesPlaceholder(variable_name="messages"),
#     ]
# )

# generation_prompt = ChatPromptTemplate.from_messages(
#     [
#         (
#             "system",
#             "You are a twitter techie influencer assistant tasked with writing excellent twitter posts."
#             " Generate the best twitter post possible for the user's request."
#             " If the user provides critique, respond with a revised version of your previous attempts.",
#         ),
#         MessagesPlaceholder(variable_name="messages"),
#     ]
# )


# llm = ChatGroq(temperature=0, model="openai/gpt-oss-120b")
# generate_chain = generation_prompt | llm
# reflect_chain = reflection_prompt | llm


from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_groq import ChatGroq

# -------------------------
# GENERATION PROMPT
# -------------------------

generation_prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            """
            "You are a twitter techie influencer assistant tasked with writing excellent twitter posts."
            " Generate the best twitter post possible for the user's request."
            " If the user provides critique, respond with a revised version of your previous attempts."
            """,
        ),
        MessagesPlaceholder(variable_name="messages"),
    ]
)

# -------------------------
# REFLECTION PROMPT
# -------------------------

reflection_prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            """
            "You are a Twitter growth expert. "
            "Critique the tweet briefly and suggest improvements "
            "for virality, clarity, and engagement in under 100 words..
            """,
        ),
        MessagesPlaceholder(variable_name="messages"),
    ]
)

# -------------------------
# LLM
# -------------------------

llm = ChatGroq(
    model="llama-3.1-8b-instant",
    temperature=0.7,
    max_tokens=300,
)

generate_chain = generation_prompt | llm
reflect_chain = reflection_prompt | llm