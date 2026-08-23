import streamlit as st
from langchain_core.messages import HumanMessage, AIMessage

from chatbot import run_chatbot

st.set_page_config(page_title="Branch + Parallel Chatbot", page_icon="🤖")
st.header("🤖 Multi-Domain Chatbot")
st.caption(
    "Routes your question with RunnableBranch (Programming / Math / General), "
    "runs RunnableParallel for summary + keywords, and returns a Pydantic "
    "structured response."
)

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

if "structured_history" not in st.session_state:
    st.session_state.structured_history = []

# ---- render existing chat history ----
for msg in st.session_state.chat_history:
    role = "assistant" if isinstance(msg, AIMessage) else "user"
    with st.chat_message(role):
        st.write(msg.content)

# ---- sidebar: chat history + optional clear button ----
with st.sidebar:
    st.subheader("Chat History")
    if not st.session_state.chat_history:
        st.write("(empty)")
    else:
        for msg in st.session_state.chat_history:
            role = "AI" if isinstance(msg, AIMessage) else "Human"
            st.write(f"**{role}:** {msg.content}")

    st.divider()
    if st.button("Clear Chat"):
        st.session_state.chat_history = []
        st.session_state.structured_history = []
        st.rerun()

# ---- chat input ----
user_input = st.chat_input("Ask a programming, math, or general question")

if user_input:
    if user_input.strip().lower() == "exit":
        st.stop()

    st.session_state.chat_history.append(HumanMessage(content=user_input))
    with st.chat_message("user"):
        st.write(user_input)

    with st.spinner("Routing and generating response..."):
        response = run_chatbot(user_input)

    with st.chat_message("assistant"):
        st.write(response.answer)
        with st.expander("📋 Structured Output Details"):
            st.markdown(f"**Category:** `{response.category}`")
            st.markdown(f"**Summary:** {response.summary}")
            st.markdown(f"**Keywords:** {', '.join(response.keywords)}")
            st.markdown(f"**Confidence:** {response.confidence:.2f}")
            st.json(response.model_dump())

    st.session_state.chat_history.append(AIMessage(content=response.answer))
    st.session_state.structured_history.append(response.model_dump())
