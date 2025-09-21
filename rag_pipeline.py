from utils.ingest import load_pdfs_from_folder
from utils.section_extractor import extract_by_heading
from utils.chunking import chunk_and_tag
from utils.embeddings import EmbeddingsWrapper
from utils.db import create_vectorstore
from utils.llm import query_llm

from langchain.schema import Document

# 1. Load PDFs
papers = load_pdfs_from_folder("./pdfs")
all_docs = []

# 2. Extract sections & chunk
metadata_template = lambda p: {"source_file": p.metadata.get("source_file","unknown")}
for paper in papers:
    text = paper.page_content
    sections = extract_by_heading(text)
    if not sections:
        sections = [text]  # fallback
    for sec in sections:
        chunks = chunk_and_tag(sec, metadata_template(paper))
        all_docs.extend(chunks)

# 3. Create embeddings + ChromaDB
embeddings = EmbeddingsWrapper()
vectorstore = create_vectorstore(all_docs, embeddings)

# 4. Demo query
query = input("Ask a research question: ")
retrieved_docs = vectorstore.as_retriever(search_kwargs={"k":3}).get_relevant_documents(query)
context = " ".join([d.page_content for d in retrieved_docs])
answer = query_llm(query, context)
print("Answer:\n", answer)
