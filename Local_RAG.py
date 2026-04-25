import os
from langchain_community.document_loaders import TextLoader
from langchain_community.vectorstores import Chroma
from langchain_ollama import OllamaEmbeddings, OllamaLLM
from langchain_text_splitters import RecursiveCharacterTextSplitter

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough

# -----------------------------
# 1. CONFIG
# -----------------------------
FILE_PATH = "data.txt"
MODEL_NAME = "llama3"
EMBEDDING_MODEL = "nomic-embed-text"
DB_DIR = "./chroma_db"

# -----------------------------
# 2. CREATE SAMPLE DATA
# -----------------------------
sample_text = """
VACATION DESTINATION: Blue Lagoon Island
ACCOMMODATION: The "Sunset Hut" is the best room. It has a blue door and a hammock.
ACTIVITIES: Morning: Scuba diving. Afternoon: Coconut bowling. Evening: Fire dancing.
FOOD: The signature drink is the "Pineapple Punch" which costs $5. 
The local specialty is Spicy Mango Shrimp. Avoid the "Seaweed Soup."
VIBE: The resident cat is named "Captain Whiskers."
"""

with open(FILE_PATH, "w") as f:
    f.write(sample_text)

print("✅ Step 1: Data ready")

# -----------------------------
# 3. LOAD + SPLIT
# -----------------------------
loader = TextLoader(FILE_PATH)
docs = loader.load()

splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=50
)

chunks = splitter.split_documents(docs)
print(f"✅ Step 2: Created {len(chunks)} chunks")

# -----------------------------
# 4. INIT MODELS
# -----------------------------
print("🚀 Warming up Ollama models...")
embeddings = OllamaEmbeddings(model=EMBEDDING_MODEL)
llm = OllamaLLM(model=MODEL_NAME, temperature=0)

# -----------------------------
# 5. VECTOR STORE (PERSISTENT)
# -----------------------------
if os.path.exists(DB_DIR):
    print("✅ Loading existing DB...")
    vectorstore = Chroma(
        persist_directory=DB_DIR,
        embedding_function=embeddings
    )
else:
    print("⚠️ Creating new DB...")
    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=DB_DIR
    )

retriever = vectorstore.as_retriever(search_kwargs={"k": 2})

# -----------------------------
# 6. MODERN RAG CHAIN (LCEL)
# -----------------------------
prompt = ChatPromptTemplate.from_template("""
Answer ONLY from the context below.
If you don't know, say you don't know.

Context:
{context}

Question:
{input}
""")

qa_chain = (
    {"context": retriever, "input": RunnablePassthrough()}
    | prompt
    | llm
)

print("✅ Step 3: RAG system ready!")

# -----------------------------
# 7. QUERY LOOP
# -----------------------------
query = input("\nAsk a question: ")

if query:
    print(f"\n🔍 Searching for: {query}")
    response = qa_chain.invoke(query)

    print("\n--- AI RESPONSE ---")
    print(response)
