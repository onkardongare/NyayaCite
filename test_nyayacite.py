import json
import unittest
from pathlib import Path
from unittest.mock import patch
from fastapi.testclient import TestClient

from app import app,services
from retrieval import LegalIndex,legal_chunks
from workflow import create_graph, validate_claims, cite, official, web_search

class PipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.corpus,cls.index,cls.graph=services()
        cls.client=TestClient(app)

    def run_graph(self,q,live=False,graph=None):
        return (graph or self.graph).invoke({"question":q,"query":q,"attempts":0,"live":live,"trace":[]})["answer"]

    def test_corpus_counts(self):
        self.assertEqual(len(self.corpus["sections"]),525)
        self.assertEqual(len({s["id"] for s in self.corpus["sections"]}),525)

    def test_bns_section_exact(self):
        result=self.run_graph("Explain Section 318 BNS")
        self.assertEqual(result["status"],"evidence")
        self.assertEqual(result["citations"][0]["section_number"],"318")
        self.assertTrue(result["citations"][0]["chunk_id"].startswith("BNS:318:"))

    def test_mrc_section_exact(self):
        result=self.run_graph("Section 55 Maharashtra Rent Control Act")
        self.assertTrue(result["citations"][0]["chunk_id"].startswith("MRC:55:"))

    def test_cpa_section_exact(self):
        result=self.run_graph("Section 39 Consumer Protection Act")
        self.assertTrue(result["citations"][0]["chunk_id"].startswith("CPA:39:"))

    def test_missing_section(self):
        result=self.run_graph("Section 999 BNS")
        self.assertEqual(result["status"],"needs_verification")
        self.assertFalse(result["citations"])

    def test_retry_and_abstain(self):
        result=self.run_graph("zebrafish aquarium")
        self.assertEqual(result["status"],"needs_verification")
        self.assertEqual(sum("rewrite" in t for t in result["trace"]),1)
        self.assertFalse(result["citations"])

    def test_latest_never_asserted(self):
        result=self.run_graph("latest amendment BNS section 318")
        self.assertEqual(result["status"],"needs_verification")

    def test_official_domain(self):
        self.assertTrue(official("https://www.sci.gov.in/judgments"))
        self.assertFalse(official("https://sci.gov.in.example.com/fake"))
        self.assertFalse(official("http://sci.gov.in/judgments"))

    def test_citation_tamper(self):
        rows=self.index.search("section 318 BNS")
        claims=cite(rows)
        self.assertTrue(validate_claims(claims,rows))
        claims[0]["quote"]="Invented statement"
        self.assertFalse(validate_claims(claims,rows))

    def test_live_opt_in(self):
        calls=[]
        def fake(q):
            calls.append(q); return [{"title":"Example","url":"https://sci.gov.in","snippet":"lead"}],""
        graph=create_graph(self.index,fake)
        self.run_graph("recent court ruling on deposits",False,graph)
        self.assertEqual(calls,[])
        result=self.run_graph("recent court ruling on deposits",True,graph)
        self.assertEqual(len(calls),1)
        self.assertEqual(result["status"],"needs_verification")
        self.assertTrue(result["official_leads"])

    def test_health(self):
        self.assertEqual(self.client.get("/health").json()["sections"],525)

    def test_api(self):
        result=self.client.post("/query",json={"question":"section 318 BNS"})
        self.assertEqual(result.status_code,200)
        self.assertEqual(result.json()["status"],"evidence")

    def test_stream(self):
        result=self.client.post("/stream",json={"question":"section 318 BNS"})
        events=[json.loads(line) for line in result.text.splitlines()]
        self.assertEqual(events[-1]["node"],"answer")
        self.assertEqual(events[-1]["answer"]["status"],"evidence")

    def test_section_detail(self):
        result=self.client.get("/sections/BNS/318")
        self.assertEqual(result.status_code,200)
        section=result.json()["section"]
        self.assertEqual(section["id"],"BNS:318")
        answer=self.run_graph("Explain Section 318 BNS")
        citation=answer["citations"][0]
        self.assertEqual(citation["section_id"],section["id"])
        self.assertGreaterEqual(citation["page_end"],citation["page_start"])
        self.assertEqual(self.client.get("/sections/BNS/999").status_code,404)

    def test_historical_request(self):
        result=self.run_graph("What did BNS section 318 say in 2023?")
        self.assertEqual(result["status"],"needs_verification")
        self.assertFalse(result["synthesis"])

    def test_invalid_input(self):
        self.assertEqual(self.client.post("/query",json={"question":""}).status_code,422)

if __name__=="__main__": unittest.main()
