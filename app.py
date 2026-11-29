"""
app.py — Standalone Streamlit UI for HY.N.RE.E (Hybrid Narrative Retrieval Engine).

Usage:
    streamlit run app.py
"""

import sys
from pathlib import Path
import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
from retriever import HybridRetriever
from utils import load_json, EVAL_DIR

st.set_page_config(
    page_title="HY.N.RE.E — Narrative Retrieval Engine",
    page_icon="📖",
    layout="wide"
)

# ── Cached Model Singletons & Retriever Factory ──────────────────────────────

@st.cache_resource
def get_embedding_model():
    """Load dense SentenceTransformer embedding model once per process."""
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer("all-MiniLM-L6-v2")


@st.cache_resource
def get_reranker_model():
    """Load CrossEncoder reranker model once per process on demand."""
    from sentence_transformers import CrossEncoder
    return CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")


@st.cache_resource
def get_retriever(strategy: str) -> HybridRetriever:
    """Create and cache HybridRetriever once per chunking strategy."""
    retriever = HybridRetriever(strategy=strategy)
    retriever._embedding_model = get_embedding_model()
    # CrossEncoder is lazy-loaded only when a reranked method is actually invoked
    return retriever


# ── Title Header ──────────────────────────────────────────────────────────────
st.title("📖 HY.N.RE.E — Hybrid Narrative Retrieval Engine")
st.markdown(
    "A research-grade hybrid retrieval engine evaluated across *Pride and Prejudice*, *Jane Eyre*, and *Little Women*. "
    "Features live narrative passage search, 4-way side-by-side method comparison, and ablation benchmark metrics."
)

# ── System Configuration Mapping ──────────────────────────────────────────────
SYSTEM_CONFIGS = {
    "BM25 only": {"strategy": "scene", "method": "bm25"},
    "Dense only": {"strategy": "scene", "method": "dense"},
    "Hybrid (RRF)": {"strategy": "scene", "method": "hybrid"},
    "Hybrid + Rerank": {"strategy": "scene", "method": "hybrid_reranked"},
    "Contextual Hybrid + Rerank": {"strategy": "contextual", "method": "hybrid_reranked"},
}

BASE_NOVEL_OPTIONS = ["All Novels", "Pride and Prejudice", "Jane Eyre", "Little Women"]

# ── Sidebar Controls ──────────────────────────────────────────────────────────
st.sidebar.header("⚙️ Retrieval Settings")

selected_system = st.sidebar.selectbox("Retrieval System Config", list(SYSTEM_CONFIGS.keys()), index=3)
selected_novel = st.sidebar.selectbox("Novel Filter", BASE_NOVEL_OPTIONS, index=0)
top_k = st.sidebar.slider("Top-K Results", min_value=1, max_value=10, value=5)
expand_neighbors_toggle = st.sidebar.checkbox("Expand Neighbor Chunks (Evidence Window)", value=False)

st.sidebar.markdown("---")

# ── Notice for Custom Novel Upload ────────────────────────────────────────────
st.sidebar.header("📚 Upload Custom Novel")
st.sidebar.info(
    "ℹ️ **Notice:** Custom novel upload and live contextual enrichment are disabled in the public demo "
    "to preserve container memory and eliminate external API key requirements. "
    "The full benchmark corpus (*Pride and Prejudice*, *Jane Eyre*, *Little Women*) is pre-indexed and ready for search."
)

st.sidebar.markdown("---")
st.sidebar.caption("HY.N.RE.E Retrieval Pipeline | Powered by Qdrant, BM25 & MS-MARCO Reranker")

# ── Main Tabs ─────────────────────────────────────────────────────────────────
tab_search, tab_compare, tab_ablation, tab_about = st.tabs([
    "🔍 Live Search",
    "⚖️ Side-by-Side Comparison",
    "📊 Ablation Benchmark",
    "ℹ️ About & Methodology"
])

# ── Tab 1: Live Search ────────────────────────────────────────────────────────
with tab_search:
    st.subheader("Interactive Narrative Passage Search")
    
    default_query = "What does Elizabeth Bennet think of Mr. Darcy at the Netherfield ball?"
    query = st.text_input("Enter search query:", value=default_query)
    
    if st.button("Search Passages", type="primary") or query:
        cfg = SYSTEM_CONFIGS[selected_system]
        
        with st.spinner(f"Running {selected_system} search..."):
            retriever = get_retriever(cfg["strategy"])
            # Lazy-load cross-encoder only when reranked mode is selected
            if "rerank" in cfg["method"] and retriever._reranker is None:
                retriever._reranker = get_reranker_model()

            raw_results = retriever.retrieve(
                query=query,
                method=cfg["method"],
                top_k=top_k * 3 if selected_novel != "All Novels" else top_k,
                expand_neighbors=expand_neighbors_toggle,
            )
            
            # Filter by novel if selected
            filtered_results = []
            for r in raw_results:
                target_item = r["target"] if expand_neighbors_toggle else r
                if selected_novel == "All Novels" or target_item.get("novel") == selected_novel:
                    filtered_results.append(r)
                if len(filtered_results) >= top_k:
                    break

        st.success(f"Found {len(filtered_results)} passages using **{selected_system}**")
        st.markdown("---")

        for idx, item in enumerate(filtered_results, start=1):
            if expand_neighbors_toggle and isinstance(item, dict) and "target" in item:
                target = item["target"]
                before = item["before"]
                after = item["after"]
                
                st.markdown(f"### Result {idx}: {target['novel']} — {target['chapter']}")
                st.caption(f"**Chunk ID**: `{target['chunk_id']}` | **Score**: `{target['score']:.4f}` | **Method**: `{target['retrieval_method']}`")
                
                col_b, col_t, col_a = st.columns(3)
                
                with col_b:
                    st.markdown("**Preceding Chunk (Before)**")
                    if before:
                        st.info(before["text"])
                    else:
                        st.warning("*(Chapter Boundary — First Chunk)*")
                
                with col_t:
                    st.markdown("**Matched Target Chunk**")
                    st.success(target["text"])

                with col_a:
                    st.markdown("**Following Chunk (After)**")
                    if after:
                        st.info(after["text"])
                    else:
                        st.warning("*(Chapter Boundary — Last Chunk)*")

                st.markdown("---")
            else:
                r = item
                st.markdown(f"### #{r.get('rank', idx)} {r['novel']} — {r.get('chapter', '')}")
                st.caption(f"**Chunk ID**: `{r['chunk_id']}` | **Score**: `{r['score']:.4f}` | **Method**: `{r.get('retrieval_method', selected_system)}`")
                st.markdown(f"> {r['text']}")
                st.markdown("---")

# ── Tab 2: Side-by-Side Comparison ───────────────────────────────────────────
with tab_compare:
    st.subheader("⚖️ Side-by-Side Retrieval Comparison")
    st.markdown(
        "Run a single query across **BM25**, **Dense**, **Hybrid (RRF)**, and **Hybrid + Rerank** "
        "simultaneously to inspect how fusion and re-ranking alter evidence ranks."
    )
    
    compare_default_query = "What does Elizabeth Bennet think of Mr. Darcy at the Netherfield ball?"
    compare_query = st.text_input("Enter comparison query:", value=compare_default_query, key="compare_query_input")
    
    col_novel, col_top = st.columns([2, 1])
    with col_novel:
        compare_novel = st.selectbox("Filter Novel", BASE_NOVEL_OPTIONS, index=0, key="compare_novel_filter")
    with col_top:
        compare_top_k = st.slider("Passages per Column", min_value=1, max_value=10, value=5, key="compare_top_k_slider")
        
    if st.button("Compare All 4 Methods", type="primary", key="btn_run_compare"):
        compare_methods = [
            ("BM25 only", "bm25", "Exact keyword matching via BM25Okapi"),
            ("Dense only", "dense", "MiniLM dense semantic vector search"),
            ("Hybrid (RRF)", "hybrid", "Reciprocal Rank Fusion (k=60)"),
            ("Hybrid + Rerank", "hybrid_reranked", "RRF candidates re-scored with MS-MARCO"),
        ]
        
        retriever_scene = get_retriever("scene")
        # Ensure reranker is loaded for hybrid_reranked column
        if retriever_scene._reranker is None:
            retriever_scene._reranker = get_reranker_model()

        results_by_method = {}
        with st.spinner("Executing retrieval across all 4 methods in parallel..."):
            for title, method_key, desc in compare_methods:
                raw = retriever_scene.retrieve(
                    query=compare_query,
                    method=method_key,
                    top_k=compare_top_k * 3 if compare_novel != "All Novels" else compare_top_k,
                    expand_neighbors=False,
                )
                filtered = []
                for r in raw:
                    if compare_novel == "All Novels" or r.get("novel") == compare_novel:
                        filtered.append(r)
                    if len(filtered) >= compare_top_k:
                        break
                results_by_method[method_key] = filtered

        cols = st.columns(4)
        for i, (title, method_key, desc) in enumerate(compare_methods):
            with cols[i]:
                st.markdown(f"### {title}")
                st.caption(desc)
                res_list = results_by_method[method_key]
                if not res_list:
                    st.info("No matching passages found.")
                for idx, r in enumerate(res_list, start=1):
                    with st.expander(f"#{idx} {r['novel']} ({r.get('chapter', '')})", expanded=(idx <= 2)):
                        st.caption(f"Score: `{r['score']:.4f}` | Chunk: `{r['chunk_id']}`")
                        st.markdown(f"> {r['text']}")
                st.markdown("---")

# ── Tab 3: Ablation Benchmark ─────────────────────────────────────────────────
with tab_ablation:
    st.subheader("📊 Precomputed 5-System Ablation Results (49 Queries)")
    st.warning("⚠️ **Preliminary:** 49 queries, keyword-built labels, corrections in progress")
    
    ablation_file = EVAL_DIR / "ablation_results.json"
    if ablation_file.exists():
        data = load_json(ablation_file)
        df_overall = pd.DataFrame(data["overall_summary"]).T
        df_by_category = pd.DataFrame(data["by_category_summary"]).T
        
        st.markdown("### 1. Overall System Metrics")
        st.dataframe(df_overall, use_container_width=True)
        
        st.markdown("### 2. Metric Comparison Bar Chart")
        st.bar_chart(df_overall[["Recall@5", "MRR", "NDCG@10"]])
        
        st.markdown("### 3. Per-Category Breakdown (Recall@5 & MRR)")
        st.dataframe(df_by_category, use_container_width=True)
    else:
        st.warning("Ablation results file not found. Run `python src/evaluator.py` first.")

# ── Tab 4: About & Methodology ────────────────────────────────────────────────
with tab_about:
    st.subheader("About HY.N.RE.E")
    st.markdown(
        """
## 1. Project at a Glance

HY.N.RE.E is a search engine for novels. It finds the exact passages that answer a question about a story.

**Example question:**

> "What does Elizabeth know about Darcy's proposal before she visits Pemberley?"

The system does not just chat. It retrieves evidence. Then it measures how good that retrieval is. That measurement is the core contribution.

| Item                | Detail                                                                 |
| ------------------- | ---------------------------------------------------------------------- |
| **Type**            | Information-retrieval research project                                 |
| **Corpus**          | Three public-domain novels from Project Gutenberg, about 492,000 words |
| **Chunks**          | 3,098 scene-level chunks                                               |
| **Test queries**    | 49 hand-built queries across 7 categories                              |
| **Role in Mithras** | Becomes the retrieval layer of the final year project                  |

---

## 2. Why This Project

**Problem.** Most student RAG projects are "chat with PDF". They use one search method and never test it. They cannot say whether the method works.

**Two weaknesses of single methods:**

* Dense (meaning-based) search misses exact names and phrases.
* Keyword search misses paraphrased questions.

**Our answer.** Combine both. Re-rank the results. Add context to each chunk. Then prove with numbers which setup wins.

---

## 3. Key Concepts in Plain English

**RAG (Retrieval-Augmented Generation).**
A language model answers using passages fetched from a document collection. Retrieval quality decides answer quality. If retrieval fails, the answer fails.

**Chunking.**
Splitting a long novel into small pieces. A search engine cannot index a whole novel as one unit. We split by scene, not fixed length, so each chunk keeps one coherent event.

**Embedding.**
A list of numbers that captures the meaning of text. Similar meanings give similar numbers. We use a local sentence-transformers model.

**Dense retrieval.**
Embed the query. Find chunks with the closest embeddings. Good at meaning. Weak at exact words. We store vectors in Qdrant, a vector database.

**BM25 (sparse / keyword retrieval).**
Classic keyword scoring. Rewards rare matching words and penalizes long documents. Good for names like "Pemberley". Blind to synonyms.

**Hybrid search.**
Run dense and BM25 together. Merge the two ranked lists.

**RRF (Reciprocal Rank Fusion).**
The merging formula. Each chunk scores `1 / (k + rank)` in each list, with `k = 60`. Scores are summed. A chunk ranked high in both lists wins. It needs no score calibration between methods.

**Cross-encoder re-ranker.**
A model that reads the query and a chunk together and scores relevance. More accurate than embeddings. Also slower. So it only re-ranks the top fused candidates.

**Contextual retrieval.**
A chunk like "She refused and left the room" is ambiguous alone. An LLM writes a short preamble stating who, where, and what chapter. The preamble is attached before indexing. Anthropic reported this technique cut retrieval failures substantially.

**Ablation.**
Test the system with one component switched on at a time. This shows what each part contributes.

---

## 4. System Architecture

```mermaid
flowchart TD
    A[Novel text<br/>3 books] --> B[Scene-aware chunking<br/>3,098 chunks]
    B --> C[Contextual enrichment<br/>LLM writes a preamble per chunk, cached]

    C --> D[Dense retrieval<br/>Embeddings + Qdrant]
    C --> E[BM25 retrieval<br/>Keyword index]

    D --> F[RRF fusion<br/>k = 60]
    E --> F

    F --> G[Cross-encoder<br/>re-ranking]
    G --> H[Top-K evidence passages]
    H --> I[Evaluation harness<br/>Metrics]
```

---

## 5. Components and Status

| Component                           | Technology                       | Status                     |
| ----------------------------------- | -------------------------------- | -------------------------- |
| **Corpus preparation**              | Project Gutenberg text files     | Done                       |
| **Scene-aware chunking**            | Chapter and paragraph heuristics | Done                       |
| **Dense retrieval**                 | sentence-transformers + Qdrant   | Done                       |
| **BM25 retrieval**                  | rank_bm25                        | Done                       |
| **RRF fusion**                      | Custom implementation, `k = 60`  | Done                       |
| **Cross-encoder re-ranker**         | MiniLM cross-encoder             | Done                       |
| **Contextual enrichment**           | Gemini and Groq APIs, cached     | Done (rebuilt after fixes) |
| **Evaluation harness**              | Custom metrics code, 49 queries  | Done                       |
| **Final ablation rerun**            | Evaluator on rebuilt indices     | In progress                |
| **README and methodology write-up** | Markdown                         | In progress                |

---

## 6. How We Measure Quality

We built **49 ground-truth queries**. They cover 7 categories:

* Exact entity
* Semantic
* Relationship
* Temporal
* Event
* Canon rule
* Paraphrase

Each query has known relevant passages.

| Metric          | Meaning                                                                                           |
| --------------- | ------------------------------------------------------------------------------------------------- |
| **Recall@5**    | Share of relevant passages found in the top 5 results                                             |
| **Precision@5** | Share of the top 5 results that are relevant                                                      |
| **MRR**         | Average of `1 / rank` of the first relevant result. Higher means the right answer appears earlier |
| **NDCG@10**     | Rewards putting highly relevant passages near the top of the top 10                               |

Five systems are compared:

1. BM25 only
2. Dense only
3. Hybrid (RRF)
4. Hybrid + Rerank
5. Contextual Hybrid + Rerank

---

## 7. Results So Far (Preliminary)

First full ablation on the 492k-word corpus:

| System                         |   Recall@5 |        MRR |    NDCG@10 |
| ------------------------------ | ---------: | ---------: | ---------: |
| **BM25 only**                  |     0.2449 |     0.2389 |     0.2029 |
| **Dense only**                 |     0.1633 |     0.2536 |     0.1739 |
| **Hybrid (RRF)**               |     0.2347 |     0.2678 |     0.2144 |
| **Hybrid + Rerank**            |     0.2449 | **0.3027** | **0.2447** |
| **Contextual Hybrid + Rerank** | **0.2551** |     0.2967 |     0.2319 |

### What this shows

* **Hybrid + Rerank** gave the best MRR and NDCG. Fusion plus re-ranking beats either single method.
* **BM25** won on exact-entity queries. **Dense** won on paraphrase-style queries. This supports using both.
* **Dense alone** had the lowest Recall@5.

---

## 8. Problems Faced and How We Solved Them

| Problem                         | Cause                                        | Fix                                                |
| ------------------------------- | -------------------------------------------- | -------------------------------------------------- |
| 82% of preambles were templates | API keys were not visible to the subprocess  | Set environment variables and regenerate preambles |
| Gemini API returned 404         | `gemini-1.5-flash` was retired               | Switched to a current Gemini model                 |
| Cache write errors              | Cache file saved on every thread completion  | Batched cache writes                               |
| Qdrant lock conflict            | Stale lock from an interrupted run           | Cleared storage and rebuilt indices                |
| Unreliable results table        | Report was posted before evaluator succeeded | Re-ran evaluation and verified raw JSON output     |

---

## 9. Connection to Mithras

Mithras is an analysis-first narrative intelligence layer for fiction writers. It must find evidence in a manuscript to check continuity, voice, and character facts.

HY.N.RE.E becomes its **evidence layer**:

* **Chunking module** becomes manuscript preprocessing.
* **Hybrid retrieval and reranking** become the shared evidence engine used by the agents.
* **Evaluation harness** is reused to test Mithras itself.
* Later change: swap the embedding model and add **Hindi and Marathi support**.

"""
    )
