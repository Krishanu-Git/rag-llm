import re
from langchain_community.document_loaders import PyMuPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pathlib import Path
from typing import List, Any, Dict

def load_and_split_documents(directory_path: str, chunk_size: int = 1000, chunk_overlap: int = 200) -> List[Dict[str, Any]]:
    """
    Load documents from the specified directory, split them into chunks, and return a list of document chunks.

    Args:
        directory_path (str): The path to the directory containing documents.
        chunk_size (int): The size of each chunk.
        chunk_overlap (int): The overlap between chunks.

    Returns:
        List[Dict[str, Any]]: A list of document chunks with metadata.
    """
    all_chunks = []
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        length_function=len,
        separators=["\n\n", "\n", " ", ""]
    )
    pdf_dir = Path(directory_path)
    pdf_files = list(pdf_dir.glob("**/*.pdf"))

    for pdf_file in pdf_files:
        if pdf_file.is_file():
            loader = PyMuPDFLoader(str(pdf_file))
            documents = loader.load()
            for doc in documents:
                chunks = text_splitter.split_text(doc.page_content)
                for i, chunk in enumerate(chunks):
                    state, standard, subject, medium = pdf_file.name.split('_')
                    all_chunks.append({
                        "content": chunk,
                        "metadata": {
                            "source": pdf_file.name,
                            "state": state.capitalize(),
                            "standard": int(re.findall(r'\d+', standard)[0]) if re.findall(r'\d+', standard) else standard,
                            "subject": subject.capitalize(),
                            "medium": medium.replace('.pdf', '').capitalize(),
                            "chunk_index": i
                        }
                    })

    return all_chunks

directory = "data"
document_chunks = load_and_split_documents(directory)
print(f"Loaded and split documents from directory: {directory}")
print(f"Total chunks created: {len(document_chunks)}")
print(f"Sample chunk content: {document_chunks[0]['content'][:200]}..." if document_chunks else "No chunks created")
print("Sample chunk metadata:", document_chunks[0]['metadata'] if document_chunks else "No chunks created")