from pathlib import Path
from langchain_community.document_loaders import PyPDFLoader

def load_pdfs_from_folder(folder_path="./pdfs"):
    docs = []
    for p in Path(folder_path).glob("**/*.pdf"):
        loader = PyPDFLoader(str(p))
        pages = loader.load()
        for pg in pages:
            pg.metadata.update({
                "source_file": p.name,
                "full_path": str(p)
            })
        docs.extend(pages)
    return docs
