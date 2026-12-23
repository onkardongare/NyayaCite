"""Offline unit tests; no network, models or PDFs needed."""
import unittest
from workflow import needs_freshness, validate_claims, official, create_graph
from retrieval import LegalIndex
from evaluate_ragas import summarize


class SafeguardTests(unittest.TestCase):
    def test_date_specific_event_requires_verification(self):
        for question in ["What was the law in 2023?", "Before 2024 was this allowed?", "as of 1 July 2024", "latest amendments"]:
            self.assertTrue(needs_freshness(question), question)
        self.assertFalse(needs_freshness("Section 39 Consumer Protection Act 2019"))

    def test_whitespace_quote_rejected(self):
        row = {"id": "BNS:318:0", "section_number": "318", "act_name": "BNS", "text": "Evidence"}
        claim = {"chunk_id": row["id"], "section_number": "318", "act_name": "BNS", "quote": "  \n "}
        self.assertFalse(validate_claims([claim], [row]))

    def test_official_url_rejects_bad_urls(self):
        for url in ["https://[bad", "https://user@sci.gov.in", "https://sci.gov.in.example.com"]:
            self.assertFalse(official(url))
        self.assertTrue(official("https://www.sci.gov.in"))

    def test_offline_graph_with_synthetic_sections(self):
        def section(n, body):
            return {"id": f"BNS:{n}", "act_id": "BNS", "act_name": "BNS",
                    "section_number": str(n), "text": body, "url": "https://www.mha.gov.in/test.pdf",
                    "edition": "Synthetic fixture", "effective_date": None, "page_start": 1, "page_end": 1}
        # Fictional texts, not legal quotes.
        index = LegalIndex([section(1, "alpha sample one"), section(2, "beta sample two"), section(3, "gamma sample three")])
        graph = create_graph(index)
        result = graph.invoke({"question": "BNS Section 2", "query": "BNS Section 2",
                               "attempts": 0, "live": False, "trace": []})["answer"]
        self.assertEqual(result["status"], "evidence")
        self.assertEqual(result["citations"][0]["section_id"], "BNS:2")
        self.assertEqual(result["citations"][0]["quote"], "beta sample two")

    def test_summary_missing_scores_are_null(self):
        result = summarize([{"synthesis": False}, {"synthesis": True, "ragas": {"faithfulness": 0.5}}])
        self.assertEqual(result["faithfulness"], {"mean": 0.5, "scored": 1})
        self.assertEqual(result["context_precision"], {"mean": None, "scored": 0})


if __name__ == "__main__":
    unittest.main()
