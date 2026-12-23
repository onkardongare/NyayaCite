"""Fifty labeled section-search cases; evaluate recall, MRR, precision and latency."""
import argparse
import json
from pathlib import Path
from statistics import median
from time import perf_counter

from retrieval import LegalIndex
from workflow import create_graph, validate_claims

ROOT=Path(__file__).resolve().parent
CASES=[
("What is the definition of consumer under the Consumer Protection Act?", "CPA:2"),
("Which agency establishes the Central Consumer Protection Authority?", "CPA:10"),
("How can unfair trade practices be reported to the Central Authority?", "CPA:17"),
("What are the powers and functions of the Central Consumer Protection Authority?", "CPA:18"),
("Can dangerous goods be recalled and purchase price reimbursed?", "CPA:20"),
("What penalties are possible for misleading advertisements?", "CPA:21"),
("Which government establishes district consumer commissions?", "CPA:28"),
("What is the jurisdiction of the District Consumer Commission?", "CPA:34"),
("Who can file a complaint about goods sold or services rendered?", "CPA:35"),
("How does a District Commission process admitted complaints?", "CPA:38"),
("What remedies may the District Commission order for defective goods?", "CPA:39"),
("How can an aggrieved party appeal a District Commission order?", "CPA:41"),
("Which jurisdiction does the State Consumer Commission have?", "CPA:47"),
("Which jurisdiction does the National Consumer Commission have?", "CPA:58"),
("What is the limitation period for a consumer complaint?", "CPA:69"),
("When is product liability action applicable?", "CPA:82"),
("Against whom may a product liability action be brought?", "CPA:83"),
("When is a product manufacturer liable for a manufacturing defect?", "CPA:84"),
("When is a product service provider liable?", "CPA:85"),
("What conditions make a product seller liable?", "CPA:86"),
("What exceptions exist for a product liability action?", "CPA:87"),
("What provision concerns unfair trade practices in e-commerce?", "CPA:94"),
("What are the statutory punishments under BNS?", "BNS:4"),
("What is criminal conspiracy under BNS?", "BNS:61"),
("What is voluntarily causing hurt?", "BNS:115"),
("What is wrongful restraint?", "BNS:126"),
("What is wrongful confinement?", "BNS:127"),
("What is theft of movable property?", "BNS:303"),
("What is snatching?", "BNS:304"),
("What is extortion by putting a person in fear of injury?", "BNS:308"),
("What constitutes robbery under the Sanhita?", "BNS:309"),
("What provision addresses dishonest misappropriation of movable property?", "BNS:314"),
("What is criminal breach of trust when entrusted with property?", "BNS:316"),
("Which provision describes cheating by deception and dishonest inducement?", "BNS:318"),
("Which provision addresses cheating by personation?", "BNS:319"),
("What is mischief causing wrongful damage to property?", "BNS:324"),
("What is criminal trespass?", "BNS:329"),
("Which provision addresses forgery of electronic records?", "BNS:336"),
("What is criminal intimidation by threats?", "BNS:351"),
("Which section repeals the Indian Penal Code?", "BNS:358"),
("What is the geographical application of the Maharashtra Rent Control Act?", "MRC:2"),
("May a court fix standard rent?", "MRC:8"),
("Is rent in excess of standard rent illegal?", "MRC:10"),
("Who has the duty to keep rental premises in good repair?", "MRC:14"),
("Can a tenant be ejected despite willingness to pay standard rent?", "MRC:15"),
("When can a landlord recover licensed premises on expiry?", "MRC:24"),
("Can a landlord withhold essential water or electricity supply?", "MRC:29"),
("Must landlords give written receipts for amounts received?", "MRC:31"),
("Must tenancy agreements be registered in Maharashtra?", "MRC:55"),
("What lawful charges may tenants and landlords receive?", "MRC:56"),
]


def metrics(index, cases, hybrid=True):
    recall=rr=precision=0
    elapsed=[]
    for q,target in cases:
        start=perf_counter()
        rows=index.search(q,hybrid=hybrid,limit=5)
        elapsed.append(perf_counter()-start)
        rank=next((i for i,r in enumerate(rows,1) if r["section_id"]==target),None)
        recall+=bool(rank); rr+=1/rank if rank else 0
        precision+=bool(rank)/max(1,len(rows))
    return {"recall_at_5":round(recall/len(cases),4),"mrr_at_5":round(rr/len(cases),4),
            "precision_at_5":round(precision/len(cases),4),"median_latency_seconds":round(median(elapsed),4)}


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--neural",action="store_true")
    args=parser.parse_args()
    corpus=json.loads((ROOT/"corpus.json").read_text())
    index=LegalIndex(corpus["sections"], neural=args.neural)
    expected={d["id"] for d in corpus["sections"]}
    assert len(CASES)==50 and all(target in expected for _,target in CASES)
    graph=create_graph(index)
    hits=answered=0; durations=[]
    for q,target in CASES:
        start=perf_counter()
        answer=graph.invoke({"question":q,"query":q,"attempts":0,"live":False,"trace":[]})["answer"]
        durations.append(perf_counter()-start)
        answered+=answer["status"]=="evidence"
        hits+=any(c["chunk_id"].startswith(target+":") for c in answer["citations"])
    result={"questions":len(CASES),"embedding":"BGE-M3" if args.neural else "LSA",
            "dense_only":metrics(index,CASES,False),"hybrid_rerank":metrics(index,CASES,True),
            "graph":{"citation_section_recall":hits/len(CASES),"evidence_rate":answered/len(CASES),
                     "median_latency_seconds":round(median(durations),4)},
            "ragas_faithfulness":None,"ragas_context_precision":None,
            "notes":"One reference section per question; other passages may also be relevant. Not independently annotated. No live search, LLM generation, or Ragas run."}
    print(json.dumps(result,indent=2))

if __name__=="__main__": main()
