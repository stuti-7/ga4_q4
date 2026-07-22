from fastapi import FastAPI
from pydantic import BaseModel
import pandas as pd
import numpy as np
import json

app = FastAPI()

docs = pd.read_csv("documents.csv")

with open("embeddings.json") as f:
    embeddings = json.load(f)

with open("reranker_scores.json") as f:
    reranker = json.load(f)


class SearchRequest(BaseModel):
    query_id: str
    query_vector: list[float]
    top_k: int
    rerank_top_n: int
    filter: dict = {}


def cosine(a, b):
    a = np.array(a)
    b = np.array(b)
    denom = np.linalg.norm(a) * np.linalg.norm(b)
    if denom == 0:
        return -1
    return float(np.dot(a, b) / denom)


@app.post("/vector-search")
def vector_search(req: SearchRequest):

    df = docs.copy()

    # ---------------- FILTER ----------------

    for key, value in req.filter.items():

        if isinstance(value, dict):

            if "gte" in value:
                df = df[df[key] >= value["gte"]]

            if "lte" in value:
                df = df[df[key] <= value["lte"]]

            if "in" in value:
                df = df[df[key].isin(value["in"])]

        else:
            df = df[df[key] == value]

    # ---------------- VECTOR SEARCH ----------------

    scored = []

    for _, row in df.iterrows():

        doc_id = row["doc_id"]

        score = cosine(
            req.query_vector,
            embeddings[doc_id]
        )

        scored.append((doc_id, score))

    scored.sort(
        key=lambda x: (-x[1], x[0])
    )

    top_docs = [
        x[0]
        for x in scored[:req.top_k]
    ]

    # ---------------- RERANK ----------------

    scores = reranker.get(req.query_id, {})

    top_docs.sort(
        key=lambda d: (
            -scores.get(d, float("-inf")),
            d
        )
    )

    return {
        "matches": top_docs[:req.rerank_top_n]
    }