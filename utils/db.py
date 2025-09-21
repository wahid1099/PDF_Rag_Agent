from langchain_community.vectorstores import Chroma

def create_vectorstore(docs, embeddings, persist_dir="chroma_db"):
    if not docs:
        raise ValueError("No documents to upsert into vector DB!")
    vectorstore = Chroma.from_documents(docs, embeddings, persist_directory=persist_dir)
    vectorstore.persist()
    return vectorstore

def load_vectorstore(embeddings, persist_dir="chroma_db"):
    return Chroma(persist_directory=persist_dir, embedding_function=embeddings)
