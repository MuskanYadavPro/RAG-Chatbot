
import os
from dotenv import load_dotenv

from langchain_groq import ChatGroq
from langchain_core.messages import SystemMessage, HumanMessage
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_core.tools import tool

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

from langgraph.graph import StateGraph, MessagesState, START
from langgraph.prebuilt import ToolNode, tools_condition

from pypdf import PdfReader

load_dotenv()

api_key = os.getenv("Groq_API")

if not api_key:
    raise ValueError("Groq_API not found in .env file")

llm = ChatGroq(
    api_key=api_key,
    model="openai/gpt-oss-120b",
    temperature=0
)

"""embedding = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

ml_store = InMemoryVectorStore.load(
    "vectors/machinelearning.json", embedding
)

python_store = InMemoryVectorStore.load(
    "vectors/python.json", embedding
)

viz_store = InMemoryVectorStore.load(
    "vectors/data_visualization.json", embedding
)"""

from functools import lru_cache

@lru_cache(maxsize=1)
def get_embedding():
    return HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )


@lru_cache(maxsize=1)
def get_store(subject):

    paths = {
        "ml": "vectors/machinelearning.json",
        "python": "vectors/python.json",
        "viz": "vectors/data_visualization.json"
    }

    return InMemoryVectorStore.load(
        paths[subject],
        get_embedding()
    )



def search(subject, query):

    store = get_store(subject)

    results = store.similarity_search(query, k=3)

    if not results:
        return "No relevant information found."

    return "\n\n".join(
        doc.page_content for doc in results
    )


@tool
def machine_learning_tool(query: str) -> str:
    """Answers questions about machine learning."""
    return search("ml", query)


@tool
def python_tool(query: str) -> str:
    """Answers questions about Python."""
    return search("python", query)


@tool
def data_visualization_tool(query: str) -> str:
    """Answers questions about data visualization."""
    return search("viz", query)

"""
def search(store, query):
    results = store.similarity_search(query, k=3)

    if not results:
        return "No relevant information found."

    return "\n\n".join(
        doc.page_content for doc in results
    )


@tool
def machine_learning_tool(query: str) -> str:
    Answers questions about machine learning.
    return search(ml_store, query)


@tool
def python_tool(query: str) -> str:
    Answers questions about Python.
    return search(python_store, query)


@tool
def data_visualization_tool(query: str) -> str:
    Answers questions about data visualization.
    return search(viz_store, query)

    
"""
tools = [
    machine_learning_tool,
    data_visualization_tool,
    python_tool
]

llm_with_tools = llm.bind_tools(tools)


def agent(state: MessagesState):

    instruction = SystemMessage(content=(
        "Use the tools to answer subject-related questions. "
        "Answer only from the tool results. "
        "If the answer is not available, say you don't know. "
        "Reply appropriately to greetings. "
        "Write in plain text without Markdown."
    ))

    response = llm_with_tools.invoke(
        [instruction] + state["messages"]
    )

    return {"messages": [response]}


graph = StateGraph(MessagesState)

graph.add_node("agent", agent)
graph.add_node("tools", ToolNode(tools))

graph.add_edge(START, "agent")
graph.add_conditional_edges("agent", tools_condition)
graph.add_edge("tools", "agent")

app = graph.compile()


def ask(question):

    response = app.invoke({
        "messages": [
            HumanMessage(content=question)
        ]
    })

    tool_used = []

    for message in response["messages"]:

        if message.type == "ai" and message.tool_calls:

            for tool_call in message.tool_calls:
                tool_used.append(tool_call["name"])

    answer = response["messages"][-1].content

    return tool_used, answer


def chatbot():

    print("AI Chatbot Started!")
    print("Type 'exit' to stop the chatbot.\n")

    while True:

        question = input("You: ")

        if question.lower() == "exit":
            print("Chatbot: Goodbye!")
            break

        tool_used, answer = ask(question)

        print("\nTool Used:", tool_used)
        print("Answer:", answer)



if __name__ == "__main__":
    chatbot()
