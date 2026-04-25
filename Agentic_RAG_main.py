import os

from langchain_ollama import OllamaEmbeddings, OllamaLLM
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import TextLoader
from langchain_chroma import Chroma
from langchain_community.tools import DuckDuckGoSearchRun

# -----------------------------
# CONFIG
# -----------------------------
FILE_PATH = "data.txt"
MODEL_NAME = "llama3"
EMBEDDING_MODEL = "nomic-embed-text"
DB_DIR = "./chroma_db"

MAX_ITERATIONS = 2

# -----------------------------
# SAMPLE DATA
# -----------------------------
text = """
VACATION DESTINATION: Blue Lagoon Island
ACCOMMODATION: Sunset Hut is the best room
ACTIVITIES: scuba diving, coconut bowling
FOOD: Pineapple Punch is signature drink
"""

with open(FILE_PATH, "w") as f:
    f.write(text)

print("✅ Data ready")

# -----------------------------
# LOAD + SPLIT
# -----------------------------
loader = TextLoader(FILE_PATH)
docs = loader.load()

splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=50
)

chunks = splitter.split_documents(docs)

print(f"✅ Created {len(chunks)} chunks")

# -----------------------------
# MODELS
# -----------------------------
print("🚀 Loading models...")

embeddings = OllamaEmbeddings(model=EMBEDDING_MODEL)
llm = OllamaLLM(model=MODEL_NAME, temperature=0)

# -----------------------------
# VECTOR STORE
# -----------------------------
if os.path.exists(DB_DIR):
    vectorstore = Chroma(
        persist_directory=DB_DIR,
        embedding_function=embeddings
    )
else:
    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=DB_DIR
    )

retriever = vectorstore.as_retriever(search_kwargs={"k": 2})

# -----------------------------
# WEB TOOL (SAFE INIT)
# -----------------------------
web_search = DuckDuckGoSearchRun()

# -----------------------------
# UTIL
# -----------------------------
def format_docs(docs):
    return "\n\n".join(d.page_content for d in docs)

# -----------------------------
# LOCAL ANSWER
# -----------------------------
def answer(question: str, context: str) -> str:
    prompt = f"""
You are a precise QA system.

Answer ONLY using the context.

If the answer exists, extract it.
If not, say "I don't know".

Context:
{context}

Question:
{question}

Answer:
"""
    return llm.invoke(prompt).strip()

# -----------------------------
# QUERY REWRITE
# -----------------------------
def rewrite_query(q: str) -> str:
    prompt = f"""
Rewrite this into a better search query:

{q}

Return ONLY the query.
"""
    return llm.invoke(prompt).strip()

# -----------------------------
# WEB ANSWER (FALLBACK)
# -----------------------------
def web_answer(question: str) -> str:
    try:
        results = web_search.run(question)

        prompt = f"""
Answer the question using ONLY these web results:

{results}

Question:
{question}

Return a clean final answer.
"""
        return llm.invoke(prompt).strip()

    except Exception as e:
        return f"Web search failed: {str(e)}"

# -----------------------------
# AGENT LOOP
# -----------------------------
def run_agent(question: str):
    query = question

    for i in range(MAX_ITERATIONS):

        print(f"\n🔁 Iteration {i+1}")

        docs = retriever.invoke(query)
        context = format_docs(docs)

        print("📄 Context preview:", context[:200], "...")

        response = answer(question, context)

        print("🤖 Response:", response)

        # EXIT condition
        if "i don't know" not in response.lower():
            print("✅ Answer found → exiting")
            return response

        print("⚠️ No answer → rewriting query")
        query = rewrite_query(query)

    print("\n🌐 Switching to WEB SEARCH...")
    return web_answer(question)

# -----------------------------
# RUN
# -----------------------------
print("\n🚀 Agentic RAG Ready", flush=True)

q = input("\nAsk a question: ").strip()

if q:
    print(f"\nYou asked: {q}\n", flush=True)
    print("--- FINAL ANSWER ---")
    print(run_agent(q))
else:
    print("❌ Empty question. Exiting.")
