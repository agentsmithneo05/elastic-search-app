from fastapi import FastAPI
from pydantic import BaseModel
from sentence_transformers import SentenceTransformer, CrossEncoder
from elasticsearch import Elasticsearch
from fastapi.middleware.cors import CORSMiddleware

app = FastAPI()

# CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Models (load once)
embed_model = SentenceTransformer("all-MiniLM-L6-v2")
reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")

# Elasticsearch
es = Elasticsearch("http://localhost:9200")
INDEX = "documents"

class Query(BaseModel):
    query: str


@app.get("/")
def health():
    return {"status": "ok"}


@app.post("/search")
def search(q: Query):
    query = q.query.strip()

    if not query:
        return {"results": []}

    try:
        # Step 1: Embed query
        query_vector = embed_model.encode(query).tolist()

        # Step 2: Hybrid retrieval
        res = es.search(
            index=INDEX,
            knn={
                "field": "embedding",
                "query_vector": query_vector,
                "k": 10,
                "num_candidates": 20
            },
            query={
                "match": {
                    "text": query
                }
            }
        )

        hits = res.get("hits", {}).get("hits", [])

        if not hits:
            return {"results": []}

        # Step 3: Prepare reranking
        pairs = [(query, hit["_source"]["text"]) for hit in hits]

        # Step 4: Rerank (only if we have pairs)
        scores = reranker.predict(pairs) if pairs else []

        # Step 5: Sort
        reranked = sorted(
            zip(scores, hits),
            key=lambda x: x[0],
            reverse=True
        )

        # Step 6: Format results
        results = [
            {
                "score": float(score),
                "text": hit["_source"]["text"],
                "es_score": hit["_score"]
            }
            for score, hit in reranked[:5]
        ]

        return {"results": results}

    except Exception as e:
        return {
            "error": str(e),
            "results": []
        }