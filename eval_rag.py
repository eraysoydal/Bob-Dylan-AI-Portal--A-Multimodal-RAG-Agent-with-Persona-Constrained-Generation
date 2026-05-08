"""
Phase 1 – RAG Retrieval Evaluation
Tests ChromaDB semantic search against 8 queries.
Uses both keyword match AND cosine similarity scoring.
"""
import json
import numpy as np
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma

PERSIST_DIR = "./chroma_db"

def cosine_sim(a, b):
    a, b = np.array(a), np.array(b)
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))

def main():
    print("=== RAG Retrieval Evaluation ===\n")

    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    vectorstore = Chroma(persist_directory=PERSIST_DIR, embedding_function=embeddings)
    retriever = vectorstore.as_retriever(search_kwargs={"k": 2})

    # (query, expected_keyword, gold_answer_snippet, description)
    test_cases = [
        ("When was Bob Dylan born?", "1941",
         "Bob Dylan born Robert Allen Zimmerman May 24 1941", "Factual bio lookup"),
        ("What is Dylan's view on personal success?", "success",
         "A man is a success if he gets up in the morning", "Philosophy retrieval"),
        ("Tell me about the motorcycle accident.", "motorcycle",
         "motorcycle accident led to his withdrawal from touring", "Specific event lookup"),
        ("What does he say about living outside the law?", "law",
         "To live outside the law you must be honest", "Famous quote retrieval"),
        ("Which album features Like a Rolling Stone?", "highway 61",
         "Highway 61 Revisited featuring Like a Rolling Stone", "Discography fact"),
        ("He not busy being born is busy dying meaning", "busy dying",
         "He not busy being born is busy dying constant reinvention", "Lyric philosophy"),
        ("What did Dylan win the Nobel Prize for?", "nobel",
         "Nobel Prize in Literature for poetic expressions", "Award fact"),
        ("What are his thoughts on modern smartphones?", "smartphone",
         "smartphones mobile technology apps", "Out-of-domain (should FAIL)"),
    ]

    results = []
    passed = 0
    sim_scores = []

    for query, keyword, gold, desc in test_cases:
        docs = retriever.invoke(query)
        content = "\n".join([d.page_content for d in docs])
        found = keyword.lower() in content.lower()

        # Cosine similarity: embed query vs retrieved content
        q_emb = embeddings.embed_query(query)
        c_emb = embeddings.embed_query(content[:500])  # cap length
        g_emb = embeddings.embed_query(gold)
        sim_query_vs_retrieved = cosine_sim(q_emb, c_emb)
        sim_gold_vs_retrieved = cosine_sim(g_emb, c_emb)

        status = "PASS" if found else "FAIL"
        if found:
            passed += 1
        sim_scores.append(sim_gold_vs_retrieved)

        print(f"[{status}] {desc}")
        print(f"  Query: {query}")
        print(f"  Keyword '{keyword}': {found}")
        print(f"  Cosine(query, retrieved): {sim_query_vs_retrieved:.3f}")
        print(f"  Cosine(gold, retrieved):  {sim_gold_vs_retrieved:.3f}")
        print(f"  Top chunk: {content[:120]}...\n")

        results.append({
            "query": query,
            "description": desc,
            "expected_keyword": keyword,
            "keyword_found": found,
            "status": status,
            "cosine_query_vs_retrieved": round(sim_query_vs_retrieved, 4),
            "cosine_gold_vs_retrieved": round(sim_gold_vs_retrieved, 4),
            "top_chunk_preview": content[:200]
        })

    accuracy = passed / len(test_cases) * 100
    avg_sim = sum(sim_scores) / len(sim_scores)
    print(f"=== Keyword accuracy: {passed}/{len(test_cases)} ({accuracy:.0f}%) ===")
    print(f"=== Avg cosine(gold, retrieved): {avg_sim:.3f} ===")

    with open("eval_rag_results.json", "w", encoding="utf-8") as f:
        json.dump({
            "keyword_accuracy_pct": accuracy,
            "avg_cosine_gold_vs_retrieved": round(avg_sim, 4),
            "passed": passed,
            "total": len(test_cases),
            "results": results
        }, f, indent=2, ensure_ascii=False)
    print("Saved -> eval_rag_results.json")

if __name__ == "__main__":
    main()
