from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.documents import Document

filename = "Implementationdoc.pdf"

loader = PyPDFLoader(filename)
documents = loader.load()

full_text = " ".join([doc.page_content for doc in documents])

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=500,
    separators=["\n\n", "\n", " ", ""],
)

chunks = text_splitter.split_text(full_text)

chunk_documents = [Document(page_content=chunk) for chunk in chunks]

#texts = [doc.page_content for doc in chunk_documents]

embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

vectordb = Chroma.from_documents(
    documents= chunk_documents,
    embedding=embeddings,
    persist_directory="./chroma_db"
)

#vectordb.persist()
print(" Embeddings successfully stored in Chroma DB!")

