# Architecture

## Ingestion and query flow

```mermaid
flowchart LR
  subgraph Offline["Offline: build the index once per (chunker, embedder, store, doc set)"]
    A[Parse PDF<br/>page-aware] --> B[Chunk<br/>never crosses a page] --> C[Embed<br/>RETRIEVAL_DOCUMENT<br/>disk-cached] --> D[Index<br/>FAISS / Chroma / Qdrant]
  end
  subgraph Online["Online: every question"]
    Q[Question] --> E[Embed query<br/>RETRIEVAL_QUERY] --> F[Retrieve<br/>dense / BM25 / hybrid RRF] --> G[Re-rank<br/>cross-encoder, optional] --> H[Generate<br/>Gemini, cites p.N] --> I[Answer + citations<br/>+ timings + cost]
  end
  D --> F
```

Indexes are built lazily and memoised per config and document set; embeddings are cached on disk keyed by
`sha256(model, dim, text)`, so switching configs in the UI is cheap after the first run.

## Query sequence

```mermaid
sequenceDiagram
  participant UI as Streamlit
  participant API as FastAPI
  participant P as RAGPipeline
  participant R as Retriever
  participant L as Gemini
  UI->>API: POST /query/stream {question, config}
  API->>P: stream_query
  P->>R: retrieve(question)  (embed, search, rerank)
  R-->>P: ranked chunks
  P->>L: prompt with context and citation rules
  L-->>P: token stream
  P-->>UI: SSE tokens, then final result (citations, timings, usage)
```

## Failure-analysis loop

```mermaid
flowchart TD
  R[Run benchmark] --> J[Judge scores answers]
  J --> D{Failed?}
  D -- no --> S[Summarise metrics]
  D -- yes --> T[Auto-tag F1..F6]
  T --> X[Apply targeted fix<br/>chunking, hybrid, rerank, prompt, parser]
  X --> R2[Re-run same questions]
  R2 --> BA[Before / after counts per tag]
```

## Roadmap and gates

```mermaid
flowchart LR
  W1[Week 1<br/>ingest, FAISS, Gemini, CLI] -->|ask one PDF, get cited answer| W2[Week 2<br/>interfaces, API, UI]
  W2 -->|UI end to end, configs selectable| W3[Week 3<br/>more chunkers/embedders/stores, hybrid, rerank]
  W3 -->|E1 to E5 runnable| W4[Week 4<br/>test set, harness, E6-E10, report]
```

## Extension points

| To add | Implement | Register in |
| --- | --- | --- |
| Embedder | `Embedder` (`app/embeddings/base.py`) | `app/embeddings/factory.py` |
| Vector store | `VectorStore` (`app/stores/base.py`) | `app/stores/factory.py` and the `store` Literal in `app/core/config.py` |
| Retriever | `Retriever` (`app/retrieval/base.py`) | `RAGPipeline.get_index` |
| LLM provider | `LLMClient` (`app/llm/base.py`) | `app/llm/factory.py` |
