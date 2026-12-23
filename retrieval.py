"""Qdrant named dense and BM25 sparse vectors, RRF and optional BGE models."""
from collections import Counter
import math
import re
import threading
from typing import Iterable

import numpy as np
from qdrant_client import QdrantClient, models
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer, ENGLISH_STOP_WORDS
from sklearn.preprocessing import normalize

STOP = set(ENGLISH_STOP_WORDS) | {"section", "act", "law", "india", "indian", "provision"}


def terms(text):
    return [w for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in STOP]


def normalized(text):
    return " ".join(text.split())


def legal_chunks(sections: Iterable[dict]):
    """Keep section identity; split only at clause/proviso boundaries, not arbitrary characters."""
    for section in sections:
        # A complete section is always available in the corpus. Long sections
        # get page-span evidence chunks retaining the section and clause labels.
        parts = re.split(r"\n(?=\s*(?:\(\d+\)|Provided (?:further )?that|Explanation\b))", section["text"])
        for i, part in enumerate(parts):
            if part.strip():
                yield dict(section, section_id=section["id"], id=f'{section["id"]}:{i}', text=part.strip())


class LegalIndex:
    def __init__(self, sections, neural=False):
        self.docs = list(legal_chunks(sections))
        if len(self.docs) < 3:
            raise ValueError("At least three chunks required")
        self.neural = neural
        self.lock = threading.RLock()
        # Include act identity in each searchable representation; no changes to source text.
        self.texts = [f'{d["act_name"]} section {d["section_number"]} {d["text"]}' for d in self.docs]
        counts = [Counter(terms(t)) for t in self.texts]
        df = Counter()
        for c in counts:
            df.update(c.keys())
        self.vocab = {w:i for i,w in enumerate(sorted(df))}
        self.idf = {w:math.log(1+(len(counts)-v+.5)/(v+.5)) for w,v in df.items()}
        self.avg = sum(sum(c.values()) for c in counts) / len(counts)
        if neural:
            from sentence_transformers import SentenceTransformer, CrossEncoder
            self.embedder = SentenceTransformer("BAAI/bge-m3", device="cpu")
            self.reranker = CrossEncoder("BAAI/bge-reranker-v2-m3", device="cpu", max_length=1024)
            dense = self.embedder.encode(self.texts, normalize_embeddings=True, batch_size=8)
        else:
            self.tfidf = TfidfVectorizer(ngram_range=(1,2), sublinear_tf=True, max_features=16000)
            m = self.tfidf.fit_transform(self.texts)
            self.svd = TruncatedSVD(n_components=min(96,m.shape[0]-1,m.shape[1]-1), random_state=42)
            dense = normalize(self.svd.fit_transform(m))
        self.client = QdrantClient(":memory:")
        self.name = "nyayacite"
        self.client.create_collection(self.name,
            vectors_config={"dense":models.VectorParams(size=dense.shape[1], distance=models.Distance.COSINE)},
            sparse_vectors_config={"bm25":models.SparseVectorParams()})
        for start in range(0,len(self.docs),128):
            points=[]
            for i in range(start,min(start+128,len(self.docs))):
                c=counts[i]
                norm=1.2*(.25+.75*sum(c.values())/self.avg)
                sp=models.SparseVector(indices=[self.vocab[w] for w in c],
                    values=[self.idf[w]*2.2*c[w]/(c[w]+norm) for w in c])
                points.append(models.PointStruct(id=i,vector={"dense":dense[i].tolist(),"bm25":sp},payload=self.docs[i]))
            self.client.upsert(self.name,points)

    def vector(self, query):
        if self.neural:
            return self.embedder.encode([query],normalize_embeddings=True)[0].tolist()
        return normalize(self.svd.transform(self.tfidf.transform([query])))[0].tolist()

    def sparse(self, query):
        keys=sorted(set(terms(query)) & self.vocab.keys())
        return models.SparseVector(indices=[self.vocab[w] for w in keys], values=[1.]*len(keys))

    @staticmethod
    def requested(query):
        q=query.lower()
        act=None
        if re.search(r"\bbns\b|bharatiya nyaya sanhita",q): act="BNS"
        elif re.search(r"\bcpa\b|consumer protection act",q): act="CPA"
        elif re.search(r"\bmrc\b|maharashtra rent control act",q): act="MRC"
        section=re.search(r"\b(?:section|sec\.?|s\.)\s*(\d{1,3})\b",q)
        return act, section.group(1) if section else None

    def search(self, query, hybrid=True, limit=5):
        act, section=self.requested(query)
        filters=[]
        for key,val in (("act_id",act),("section_number",section)):
            if val:
                filters.append(models.FieldCondition(key=key,match=models.MatchValue(value=val)))
        f=models.Filter(must=filters) if filters else None
        with self.lock:
            v=self.vector(query)
            sp=self.sparse(query)
            if hybrid and sp.indices:
                result=self.client.query_points(self.name,prefetch=[
                    models.Prefetch(query=v,using="dense",limit=20,filter=f),
                    models.Prefetch(query=sp,using="bm25",limit=20,filter=f)],
                    query=models.FusionQuery(fusion=models.Fusion.RRF),query_filter=f,limit=20).points
            else:
                result=self.client.query_points(self.name,query=v,using="dense",query_filter=f,limit=20).points
            rows=[dict(p.payload,score=float(p.score)) for p in result]
            if hybrid and rows:
                if self.neural:
                    scores=self.reranker.predict([(query,d["text"]) for d in rows])
                else:
                    q=set(terms(query))
                    scores=[sum(self.idf.get(w,0) for w in q & set(terms(d["text"]))) + d["score"] for d in rows]
                rows=[r for _,r in sorted(zip(scores,rows),key=lambda x:-x[0])]
            # Deduplicate section IDs; keep the highest-ranked clause.
            seen=set(); output=[]
            for row in rows:
                if row["section_id"] not in seen:
                    seen.add(row["section_id"])
                    output.append(row)
            return output[:limit]

    def grade(self, query, rows):
        act,section=self.requested(query)
        specific=act and section
        if specific:
            return [r for r in rows if r["act_id"]==act and r["section_number"]==section]
        q=set(terms(query))
        # Conservative lexical gate; calibrated neural grading is future work.
        return [r for r in rows if len(q & set(terms(r["text"]))) >= min(2,len(q)) and q]
