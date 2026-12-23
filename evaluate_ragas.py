"""Export and optionally judge actual graph outputs; no fabricated LLM scores."""
import argparse
import asyncio
import json
import math
import os
from pathlib import Path
from statistics import mean

from evaluate import CASES, ROOT
from retrieval import LegalIndex
from workflow import create_graph


def collect(corpus, cases, neural=False):
    index = LegalIndex(corpus["sections"], neural=neural)
    graph = create_graph(index)
    lookup = {s["id"]: s["text"] for s in corpus["sections"]}
    for question, target in cases:
        state = graph.invoke(dict(question=question, query=question, attempts=0, live=False, trace=[]))
        answer = state["answer"]
        yield {
            "user_input": question,
            "reference_section": target,
            "reference": lookup[target],
            "retrieved_contexts": [r["text"] for r in state["hits"]],
            "retrieved_section_ids": [r["section_id"] for r in state["hits"]],
            "response": "\n".join(c["claim"] for c in answer["citations"]) if answer["synthesis"] else "",
            "status": answer["status"],
            "synthesis": answer["synthesis"],
        }


async def judge(records, model):
    # Local-only OpenAI-compatible Ollama endpoint. No user queries or external services.
    os.environ.setdefault("RAGAS_DO_NOT_TRACK", "true")
    import httpx
    from openai import AsyncOpenAI
    from ragas.llms import llm_factory
    from ragas.metrics.collections import Faithfulness, ContextPrecision
    async with AsyncOpenAI(api_key="ollama", base_url="http://127.0.0.1:11434/v1", timeout=120,
                           http_client=httpx.AsyncClient(trust_env=False, timeout=120)) as client:
        llm = llm_factory(model, client=client, temperature=0)
        faithfulness, precision = Faithfulness(llm=llm), ContextPrecision(llm=llm)
        for row in records:
            scores = dict(faithfulness=None, context_precision=None, errors={})
            kwargs = dict(user_input=row["user_input"], retrieved_contexts=row["retrieved_contexts"])
            tasks = []
            if row["retrieved_contexts"]:
                tasks.append(("context_precision", precision, {**kwargs, "reference": row["reference"]}))
            if row["synthesis"] and row["status"] == "evidence" and row["response"]:
                tasks.append(("faithfulness", faithfulness, {**kwargs, "response": row["response"]}))
            for name, metric, inputs in tasks:
                try:
                    value = float((await metric.ascore(**inputs)).value)
                    if math.isfinite(value) and 0 <= value <= 1:
                        scores[name] = value
                    else:
                        scores["errors"][name] = "InvalidMetricRange"
                except Exception as exc:
                    scores["errors"][name] = type(exc).__name__
            row["ragas"] = scores


def summarize(records):
    result = {"questions": len(records), "synthesized": sum(r["synthesis"] for r in records)}
    for metric in ("faithfulness", "context_precision"):
        values = [r.get("ragas", {}).get(metric) for r in records]
        valid = [v for v in values if v is not None]
        result[metric] = {"mean": round(mean(valid), 4) if valid else None, "scored": len(valid)}
    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--output", type=Path, default=ROOT / "ragas-results.json")
    p.add_argument("--judge-model", help="Local Ollama model; omit for export only")
    p.add_argument("--limit", type=int, default=len(CASES), choices=range(1, len(CASES)+1))
    p.add_argument("--neural", action="store_true")
    args = p.parse_args()
    corpus = json.loads((ROOT/"corpus.json").read_text())
    records = list(collect(corpus, CASES[:args.limit], args.neural))
    if args.judge_model:
        asyncio.run(judge(records, args.judge_model))
    result = {"judge_model": args.judge_model, "generation_model": os.getenv("OLLAMA_MODEL"), "summary": summarize(records), "records": records}
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2))
    print(json.dumps(result["summary"], indent=2))


if __name__ == "__main__":
    main()
