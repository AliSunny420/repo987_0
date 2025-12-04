from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings

embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

vectordb = Chroma(
    persist_directory="./chroma_db",
    embedding_function=embeddings
)

query = "What is the initial implementation?"

results = vectordb.similarity_search(query, k=3)

for i, res in enumerate(results):
   print(f"\n--- Result {i} ---\n")
print(res.page_content)

#vector = embeddings.embed_query("What is the purpose of this document?")
#print(vector)
#print(f"Length of vector: {len(vector)}")