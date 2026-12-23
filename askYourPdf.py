import streamlit as st
import tempfile
import os

from rag_engine import create_rag_chain


# -----------------------------
# API KEY
# -----------------------------
os.environ["OPENAI_API_KEY"] = st.secrets["OPENAI_API_KEY"]


# -----------------------------
# APP TITLE
# -----------------------------
st.title("📄 Chat with your PDF")


# -----------------------------
# SESSION STATE
# -----------------------------
if "qa" not in st.session_state:
    st.session_state.qa = None

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

if "messages" not in st.session_state:
    st.session_state.messages = []


# -----------------------------
# UPLOAD PDF
# -----------------------------
uploaded_file = st.file_uploader("Upload a PDF", type="pdf")

if uploaded_file and st.session_state.qa is None:

    with st.spinner("Processing PDF..."):

        # Save uploaded PDF temporarily
        with tempfile.NamedTemporaryFile(
            delete=False,
            suffix=".pdf"
        ) as tmp_file:

            tmp_file.write(uploaded_file.read())
            file_path = tmp_file.name

        # Create RAG chain using shared engine
        st.session_state.qa = create_rag_chain(file_path)

    st.success("PDF ready! Start chatting below 👇")


# -----------------------------
# SHOW CHAT HISTORY
# -----------------------------
for msg in st.session_state.messages:

    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])


# -----------------------------
# CHAT INPUT
# -----------------------------
if prompt := st.chat_input("Ask something about your PDF..."):

    if st.session_state.qa is None:

        st.warning("Please upload a PDF first.")

    else:

        # Save user message
        st.session_state.messages.append({
            "role": "user",
            "content": prompt
        })

        with st.chat_message("user"):
            st.markdown(prompt)

        # Get AI response
        result = st.session_state.qa({
            "question": prompt,
            "chat_history": st.session_state.chat_history
        })

        answer = result["answer"]

        # Show retrieved context for evaluation
        source_documents = result.get("source_documents", [])

        with st.expander("Retrieved Context"):
            for doc in source_documents:
                st.write(doc.page_content)

        # Save assistant message
        st.session_state.messages.append({
            "role": "assistant",
            "content": answer
        })

        # Update conversational history
        st.session_state.chat_history.append((prompt, answer))

        with st.chat_message("assistant"):
            st.markdown(answer)
