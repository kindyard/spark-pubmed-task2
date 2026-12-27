import tempfile
import unittest
from pathlib import Path

from spark.compact import CompactIndex
from spark.corpus import Document
from spark.index import Index
from spark.pipeline import answer
from spark.relevance import extract


class RetrievalTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        self.docs = [
            Document("PMID", "1", "Caffeine and apnea in preterm infants",
                     "Caffeine reduced apnea in preterm infants.", "2020"),
            Document("PMID", "2", "Theophylline and apnea in preterm infants",
                     "Theophylline reduced apnea in preterm infants.", "2020"),
            Document("PMID", "3", "Vitamin A and bone health",
                     "Vitamin A supplementation increased bone fractures in adults.", "2020"),
            Document("PMID", "4", "Vitamin D and bone health",
                     "Vitamin D supplementation reduced bone fractures in adults.", "2020"),
            Document("PMID", "5", "Obesity and mortality",
                     "Obesity was associated with decreased mortality.", "2020"),
            Document("PMID", "6", "Obese patients and mortality",
                     "Obese patients were found to be at greater risk of mortality.", "2021"),
        ]

    def tearDown(self):
        self.tmp.cleanup()

    def ask(self, index, question):
        return answer(index, {"info_need_id": "q", "info_need": question}, "individual", "run1")

    def test_query_extraction_preserves_biomedical_identifiers(self):
        keys = [c.key for c in extract(
            "What does the current evidence show about the effects of vitamin D on fractures in patients?"
        )]
        self.assertIn("vitamin d", keys)
        self.assertNotIn("evidence", keys)
        self.assertNotEqual(
            [c.key for c in extract("vitamin A")],
            [c.key for c in extract("vitamin D")],
        )

    def test_precision_and_abstention_in_both_index_formats(self):
        for cls in (Index, CompactIndex):
            with self.subTest(index=cls.__name__):
                idx = cls(self.dir / (cls.__name__ + ".sqlite"))
                try:
                    idx.add(self.docs)
                    result = self.ask(idx, "What evidence shows the effects of caffeine on apnea in preterm infants?")
                    self.assertEqual(
                        {r["record_id"] for r in result["references"]}, {"PMID: 1"}
                    )
                    vitamin = self.ask(idx, "How does vitamin D supplementation affect bone fractures?")
                    self.assertEqual(
                        {r["record_id"] for r in vitamin["references"]}, {"PMID: 4"}
                    )
                    missing = self.ask(idx, "What is the effect of caffeine on bone fractures?")
                    self.assertEqual(missing["response_str"], "Unanswerable")
                    absent = self.ask(idx, "Does lecanemab improve migraine?")
                    self.assertEqual(absent["response_str"], "Unanswerable")
                finally:
                    idx.close()

    def test_synonyms_support_conflict_detection(self):
        idx = CompactIndex(self.dir / "conflicts.sqlite")
        try:
            idx.add(self.docs)
            result = self.ask(idx, "How is obesity associated with mortality?")
            self.assertEqual(
                {r["record_id"] for r in result["references"]}, {"PMID: 5", "PMID: 6"}
            )
            self.assertIn("decreased mortality", result["response_str"])
            self.assertIn("greater risk of mortality", result["response_str"])
        finally:
            idx.close()

    def test_existing_compact_index_without_identifier_setting(self):
        idx = CompactIndex(self.dir / "old.sqlite")
        try:
            idx.add(self.docs)
            idx.db.execute("DELETE FROM settings WHERE key='preserve_identifiers'")
            idx.db.commit()
            hits = idx.search("vitamin D bone fractures", 10)
            self.assertEqual({h.identifier for h in hits}, {"4"})
        finally:
            idx.close()

    def test_empty_and_generic_queries(self):
        idx = CompactIndex(self.dir / "empty.sqlite")
        try:
            self.assertEqual(idx.search("what is the evidence", 10), [])
            idx.add(self.docs)
            self.assertEqual(idx.search("caffeine", 0), [])
            self.assertEqual(self.ask(idx, "What is the evidence?")["response_str"], "Unanswerable")
        finally:
            idx.close()


if __name__ == "__main__":
    unittest.main()
