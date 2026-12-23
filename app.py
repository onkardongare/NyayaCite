import json
import os
from functools import lru_cache
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse, StreamingResponse
from pydantic import BaseModel, Field

from retrieval import LegalIndex
from workflow import create_graph

ROOT=Path(__file__).resolve().parent
app=FastAPI(title="NyayaCite",version="0.2.0")


@lru_cache(maxsize=1)
def services():
    path=ROOT/"corpus.json"
    if not path.exists():
        raise HTTPException(503,"Run python corpus.py --download first")
    corpus=json.loads(path.read_text())
    index=LegalIndex(corpus["sections"],neural=os.getenv("NYAYA_NEURAL")=="1")
    return corpus,index,create_graph(index)


class Query(BaseModel):
    question:str=Field(min_length=5,max_length=700)
    live:bool=False


@app.get("/", response_class=HTMLResponse)
def home():
    return (ROOT/"index.html").read_text()


@app.get("/health")
def health():
    corpus,index,_=services()
    return {"status":"ready","sections":len(corpus["sections"]),"chunks":len(index.docs),
            "neural":index.neural,"sources":corpus["sources"]}


@app.get("/sections/{act_id}/{section_number}")
def section_detail(act_id: str, section_number: int):
    """Expose the complete indexed section to review a citation in context."""
    corpus,_,_=services()
    target=f"{act_id.upper()}:{section_number}"
    section=next((s for s in corpus["sections"] if s["id"]==target), None)
    if section is None:
        raise HTTPException(404, "Section not present in indexed editions")
    return {"section": section, "notice": "Indexed statutory snapshot; confirm against official law as in force."}


def initial(q):
    return {"question":q.question,"query":q.question,"attempts":0,"live":q.live,"trace":[]}


@app.post("/query")
def query(q:Query):
    _,_,graph=services()
    return graph.invoke(initial(q))["answer"]


@app.post("/stream")
def stream(q:Query):
    _,_,graph=services()
    def events():
        for update in graph.stream(initial(q),stream_mode="updates"):
            for node,data in update.items():
                yield json.dumps({"node":node,"answer":data.get("answer")},ensure_ascii=False)+"\n"
    return StreamingResponse(events(),media_type="application/x-ndjson")
