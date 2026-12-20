
import requests
import os
import streamlit as st

API_URL = st.secrets.get(
    "API_URL",
    os.getenv("API_URL", "http://127.0.0.1:8000")
)

st.title("Study Chatbot")
st.caption("Ask about Machine Learning, Python, Data Visualization")

if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.write(message["text"])

question = st.chat_input("Type your question")

if question:

    st.session_state.messages.append(
        {"role": "user", "text": question}
    )

    with st.chat_message("user"):
        st.write(question)

    with st.chat_message("assistant"):

        with st.spinner("Thinking..."):

            try:
                response = requests.post(
                    f"{API_URL.rstrip('/')}/chat",
                    json={"question": question},
                    timeout=120
                )

                response.raise_for_status()
                data = response.json()

                text = (
                    f"{data['answer']}\n\n"
                    f"*Tool used: {data['tool_used']}*"
                )

            except requests.RequestException:
                text = (
                    "No answer received. Check that "
                    "the FastAPI server is running."
                )

            st.write(text)

    st.session_state.messages.append(
        {"role": "assistant", "text": text}
    )
