import streamlit as st
from pathlib import Path
from utils.ingest import load_pdfs_from_folder
from utils.section_extractor import extract_by_heading
from utils.chunking import chunk_and_tag
from utils.embeddings import EmbeddingsWrapper
from utils.db import create_vectorstore, load_vectorstore
from utils.llm import query_llm

st.set_page_config(page_title="Research Gap Assistant", layout="wide")
st.title("💬 Research Gap Chat (Gemini + Groq Fallback)")

# Upload PDFs
uploaded_files = st.file_uploader("Upload PDFs", type="pdf", accept_multiple_files=True)
if uploaded_files:
    Path("./pdfs").mkdir(exist_ok=True)
    for f in uploaded_files:
        with open(f"./pdfs/{f.name}", "wb") as out:
            out.write(f.read())
    st.success(f"{len(uploaded_files)} PDFs uploaded!")

# Load PDFs
if st.button("Process PDFs"):
    papers = load_pdfs_from_folder("./pdfs")
    all_docs = []
    for paper in papers:
        sections = extract_by_heading(paper.page_content)
        if not sections:
            sections = [paper.page_content]
        for sec in sections:
            chunks = chunk_and_tag(sec, {"source_file": paper.metadata.get("source_file","unknown")})
            all_docs.extend(chunks)
    embeddings = EmbeddingsWrapper()
    vectorstore = create_vectorstore(all_docs, embeddings)
    st.success("✅ PDFs processed and stored in ChromaDB!")

# Show ChromaDB contents
if st.checkbox("Show Vector DB (first 10 chunks)"):
    embeddings = EmbeddingsWrapper()
    vectorstore = load_vectorstore(embeddings)
    data = vectorstore.get()
    for i, doc in enumerate(data["documents"][:10]):
        with st.expander(f"Chunk {i+1} - {data['metadatas'][i]['source_file']}"):
            st.write(doc)
            st.write("Metadata:", data["metadatas"][i])

# --- Modern Chat UI ---
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

st.markdown("### 🤖 Chat with Research Assistant")
user_input = st.chat_input("Ask a research question...")

if user_input:
    embeddings = EmbeddingsWrapper()
    vectorstore = load_vectorstore(embeddings)
    retriever = vectorstore.as_retriever(search_kwargs={"k": 3})
    docs = retriever.get_relevant_documents(user_input)
    context = " ".join([d.page_content for d in docs])
    # Use Gemini first, fallback to Groq
    answer = query_llm(user_input, context, prefer_gemini=True)
    st.session_state.chat_history.append({"user": user_input, "bot": answer})

# Display chat history (modern look)
for chat in st.session_state.chat_history:
    with st.chat_message("user"):
        st.markdown(chat["user"])
    with st.chat_message("assistant"):
        st.markdown(chat["bot"])
