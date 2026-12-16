import json
import math
import unittest
from unittest.mock import patch

import rag


class EvaluationTests(unittest.TestCase):
    def test_parallel_intents(self):
        docs, queries = rag.load()
        self.assertEqual(len(docs), 12)
        self.assertEqual(len(queries), 64)
        self.assertEqual(sum(not q[-1] for q in queries), 16)
        self.assertEqual(len({(k, lang) for k, lang, *_ in queries}), 64)

    def test_missing_evidence(self):
        self.assertEqual(rag.bm25({"A": "library"})("pool"), [])
        self.assertEqual(rag.extract({}), ("", ""))
        self.assertEqual(rag.score("N", "", [], "", ""), {"abstain": 1})
        self.assertEqual(rag.score("N", "", [], "", "A"), {"abstain": 0})

    def test_rank_discount_and_cutoffs(self):
        scores = rag.score("F", "12", list("ABCDEF"), "12", "F")
        self.assertEqual(scores["R@5"], 0)
        self.assertAlmostEqual(scores["MRR"], 1 / 6)
        self.assertAlmostEqual(scores["nDCG@10"], 1 / math.log2(7))
        self.assertEqual(scores["cite"], 0)
        self.assertEqual(rag.score("Z", "1", [], "", "")["MRR"], 0)

    def test_wrong_citation(self):
        scores = rag.score("B", "Room B12", ["A", "B"], "room  B12", "A")
        self.assertEqual(scores["EM"], 1)
        self.assertEqual(scores["joint"], 0)

    def test_fusion(self):
        self.assertEqual(rag.fuse(["A", "B"], ["C", "B"])[0], "B")

    def test_glossary(self):
        docs, _ = rag.load()
        search = rag.bm25(docs, True)
        for text in ["ہاسٹل چابی", "مفتاح السكن", "llave residencia"]:
            self.assertEqual(search(text)[0], "P09")

    @patch("rag.urllib.request.urlopen")
    def test_local_reader_contract(self, request):
        response = dict(response=json.dumps(dict(answer="12", citation="P")))
        request.return_value.__enter__.return_value.read.return_value = json.dumps(response)
        self.assertEqual(rag.generate("mock", "When?", {"P": "At 12"}), ("12", "P"))

    def test_report_and_denominators(self):
        rows = list(rag.evaluate(*rag.load()))
        self.assertEqual(len(rows), 128)
        for _, _, scores in rag.summarize(rows):
            self.assertEqual(len(scores), 8)
            self.assertTrue(all(0 <= v <= 1 for v in scores.values()))
        rows[0]["question"] = "<unsafe>"
        page = rag.report(rows, "reader")
        self.assertIn("&lt;unsafe&gt;", page)
        self.assertEqual(page.count("<details "), 128)


if __name__ == "__main__":
    unittest.main()
