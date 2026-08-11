
import pandas as pd
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma

# Load job dataset
df = pd.read_csv("data/job_descriptions.csv")

print("Job dataset loaded successfully!")
print("Number of jobs:", len(df))

# Convert jobs into documents
documents = []

for _, row in df.iterrows():

    content = f"""
Job Title: {row['job_title']}
Company: {row['company']}
Location: {row['location']}
Experience: {row['experience']}
Skills: {row['skills']}

Job Description:
{row['job_description']}
"""

    document = Document(
        page_content=content,
        metadata={
            "job_id": int(row["job_id"]),
            "job_title": row["job_title"],
            "company": row["company"],
            "location": row["location"]
        }
    )

    documents.append(document)

print("RAG documents created:", len(documents))

# Create embedding model
print("\nLoading embedding model...")

embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

print("Embedding model loaded successfully!")

# Create embeddings for all documents
print("\nCreating embeddings...")

vectors = embeddings.embed_documents(
    [doc.page_content for doc in documents]
)

print("Embeddings created successfully!")
print("Number of vectors:", len(vectors))
print("Vector size:", len(vectors[0]))
# Create ChromaDB vector database
print("\nCreating ChromaDB vector database...")

vectorstore = Chroma.from_documents(
    documents=documents,
    embedding=embeddings,
    persist_directory="embeddings/job_market_db"
)

print("ChromaDB created successfully!")
# Test similarity search
print("\nTesting RAG retrieval...")

query = "What skills are required for Data Analyst jobs?"

results = vectorstore.similarity_search(query, k=3)

print("\nTop 3 relevant jobs:\n")

for i, doc in enumerate(results, start=1):
    print(f"--- Result {i} ---")
    print(doc.page_content)
    print()