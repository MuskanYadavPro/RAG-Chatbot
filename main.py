
from fastapi import FastAPI
from pydantic import BaseModel, Field
from RAGAgent import ask

app = FastAPI(title="RAG Multi Agentic Chatbot API")


class Question(BaseModel):
    question: str = Field(min_length=1)


@app.get("/")
def home():
    return {"message": "Chatbot API is running"}


@app.post("/chat")
def chat(data: Question):
    tool_used, answer = ask(data.question)

    return {
        "tool_used": tool_used,
        "answer": answer
    }
