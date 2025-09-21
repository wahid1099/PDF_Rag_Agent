from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.schema import Document

splitter = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=200)

def chunk_and_tag(text, metadata):
    text = text.strip()
    if not text:
        return []
    docs = splitter.split_text(text)
    lang_docs = []
    for i, d in enumerate(docs):
        lang_docs.append(Document(page_content=d, metadata={**metadata, "chunk_id": i}))
    return lang_docs
