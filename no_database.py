#to run:
#streamlit run proj.py

import os

#from IPython.testing.globalipapp import get_ipython

#get_ipython().run_line_magic('pip', 'install streamlit ollama langchain langchain-core langchain-community langchain-ollama')

#pip install -r requirements.txt

import streamlit as st
from dotenv import load_dotenv

from typing import List, Any

from langchain_core.messages import AIMessage, HumanMessage

from langchain_ollama import ChatOllama

from langchain.tools import tool
from langchain.agents import create_agent
import logging

from utils import *

logging.basicConfig(level=logging.INFO)
load_dotenv()

st.set_page_config(page_title="Chatbot ADiIO", page_icon="⚡")
st.title("⚡ Chatbot ADiIO")
st.caption("Chatbot do nauki ADiIO")

# ------------------ INITIAL HISTORY ------------------

if "messages" not in st.session_state:
    st.session_state.messages = [{"role": "assistant", "content": "Cześć! Z czym mogę Ci dzisiaj pomóc?"}]

provider = 'Ollama (local)'
st.session_state.selected_model = provider

def load_model():
    try:
        #return ChatOllama(model="gemma3:4b", temperature=0.3)      #deosn't support tools
        #return ChatOllama(model="llama3.1:8b", temperature=0.3)    #bad Polish
        return ChatOllama(model="qwen2.5:7b", temperature=0.0)      #good
    except Exception as e:
        print(f"Error pulling model: {e}")

model = load_model()


def extract_content(msg):
    """Returns normalized text from AIMessage/HumanMessage."""
    c = msg.content

    # Typical case: plain string
    if isinstance(c, str):
        return c

    # Gemini / Google: list of blocks [{"type": "text", "text": "..."}]
    if isinstance(c, list):
        collected = []
        for block in c:
            if isinstance(block, dict) and "text" in block:
                collected.append(block["text"])
        return "\n".join(collected)

    return str(c)

# ------------------ TOOLS DEFINITION ------------------
#@tool
#def search_database(query: str) -> str:
#    """Search the ADiIO database for relevant information."""
#    results = adiio_db.similarity_search(query, k=3)
#    context = "\n\n".join([doc.page_content for doc in results])
#    return f"Relevant ADiIO information:\n{context}"
#    #return f"Results for '{query}' from ADiIO database."
#tools = [search_database]
tools = []
# ------------------ AGENT ------------------
agent = create_agent(
    model=model,
    tools=tools,
    system_prompt="""You are a helpful assistant. You respond in user's prompt language, and you always double-check if
    your responses answer the exact questions that user asked. If you can't find relevant information, say so. Don't make up
    information. Don't provide additional information that user did not specifically ask for. Assume that all questions regard
    the ADiIO subject, unless strictly informed otherwise."""
)

# ------------------ HISTORY CONVERSION ------------------
def convert_messages(history: List[dict]):
    fixed = []
    for m in history:
        if m["role"] == "assistant":
            fixed.append(AIMessage(content=m["content"]))
        else:
            fixed.append(HumanMessage(content=m["content"]))
    return fixed

# ------------------ CHAT UI ------------------
# Display history
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.write(msg["content"])

# User input
user_input = st.chat_input("Zapytaj...")
if user_input:
    st.session_state.messages.append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.write(user_input)

    fixed_messages = convert_messages(st.session_state.messages)

    logText = "\n[MY LOG PRMPT]".join(
        f"{item['role']}: {item['content']}" for item in (st.session_state.messages))
    logging.info(logText)

    result = agent.invoke({"messages": fixed_messages})

    logging.info(f"[DEBUG] Result of inquiry: {result}")

    response = None

    # 1) if it has .content
    if hasattr(result, "content"):
        response = extract_content(result)

    # 2) If there is a dict from "messages"
    elif isinstance(result, dict) and "messages" in result:
        for msg in reversed(result["messages"]):
            text = extract_content(msg)
            if text.strip():
                response = text
                break

    # 3) If the message list
    elif isinstance(result, list):
        for msg in reversed(result):
            text = extract_content(msg)
            if text.strip():
                response = text
                break

    if response is None:
        response = str(result)  # fallback

    with st.chat_message("assistant"):
        st.write(response)

    st.session_state.messages.append({"role": "assistant", "content": response})
