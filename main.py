import sys
from rag.loader import load_documents
from rag.chunker import chunk_documents
from rag.vectorstore import build_vectorstore, load_vectorstore, get_retriever
from rag.chain import build_rag_chain, ask
from memory import new_session

def ingest():
    print("\n📄 Ingesting documents...")
    docs = load_documents("data/")
    chunks = chunk_documents(docs)
    build_vectorstore(chunks)
    print("\n✅ Done! Run `python main.py` to start chatting.")

def chat():
    vectorstore = load_vectorstore()
    retriever = get_retriever(vectorstore, k=4)
    chain = build_rag_chain(retriever)
    session_id = new_session()

    print("\n" + "="*55)
    print("📚 RAG Chat — Ask questions about your documents")
    print(f"   Session: {session_id}")
    print("   Type 'sources' to see chunks used")
    print("   Type 'exit' to quit")
    print("="*55)

    last_sources = []

    while True:
        user_input = input("\nYou: ").strip()

        if not user_input:
            continue

        if user_input.lower() == "exit":
            print("Goodbye!")
            break

        if user_input.lower() == "sources":
            if last_sources:
                print("\n📎 Source chunks used:")
                for i, doc in enumerate(last_sources, 1):
                    print(f"\n  [{i}] Page {doc.metadata.get('page', '?')} — {doc.page_content[:150]}...")
            continue

        answer, sources = ask(chain, user_input, session_id)
        last_sources = sources
        print(f"\nAssistant: {answer}")

if __name__ == "__main__":
    if "--ingest" in sys.argv:
        ingest()
    else:
        chat()
