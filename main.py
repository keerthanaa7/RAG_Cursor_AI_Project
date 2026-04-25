from config import Settings
from ingest import load_documents, split_documents
from embed import build_embeddings, build_or_load_vectorstore
from llm import build_llm
from retriever import build_retriever


def main():
    print("\n🚀 Starting RAG pipeline...\n")

    settings = Settings()

    # 1. Load documents
    print("📄 Loading documents...")
    docs = load_documents("data.txt")
    print(f"✔ Loaded {len(docs)} document(s)")

    # 2. Split documents
    print("\n✂️ Splitting documents into chunks...")
    chunks = split_documents(
        docs,
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
    )
    print(f"✔ Created {len(chunks)} chunks")

    # 3. Embeddings + Vector DB
    print("\n🧠 Creating embeddings...")
    embeddings = build_embeddings(settings)

    print("📦 Building / loading vector database...")
    vectorstore = build_or_load_vectorstore(
        settings,
        chunks=chunks,
        embeddings=embeddings,
    )
    print("✔ Vectorstore ready")

    # 4. Retriever
    print("\n🔎 Setting up retriever...")
    retriever = build_retriever(vectorstore, k=settings.k)
    print("✔ Retriever ready")

    # 5. LLM
    print("\n🤖 Loading LLM...")
    llm = build_llm(settings)
    print("✔ LLM ready")

    # 6. CHATBOT LOOP
    print("\n💬 Chatbot is ready! Type 'exit' to quit.\n")

    while True:
        query = input("You: ")

        if query.lower() in ["exit", "quit"]:
            print("👋 Bye!")
            break

        print("\n🔎 Retrieving relevant context...")

        docs = retriever.invoke(query)
        print(f"✔ Retrieved {len(docs)} documents")

        context = "\n\n".join([d.page_content for d in docs])

        prompt = f"""
Answer the question using the context below.

Context:
{context}

Question: {query}
"""

        print("\n🤖 Thinking...\n")

        response = llm.invoke(prompt)

        print("Bot:", response)
        print("\n" + "-" * 50 + "\n")


if __name__ == "__main__":
    main()
