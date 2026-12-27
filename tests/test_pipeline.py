import copy
import gzip
import json
import socket
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from spark.corpus import Document, parse_pmc, parse_pubmed
from spark.index import Index
from spark.offline import offline
from spark.pipeline import answer, read_questions, run
from spark.scoring import conflict_f1, grounded_f1, task2_quality
from spark.validate import load_pmcids, parse_identifier, validate_file

ROOT = Path(__file__).resolve().parents[1]
SAMPLE = ROOT / "materials" / "PM_PMC_Task2_Sample_Submission.jsonl.txt"
PMCIDS = ROOT / "materials" / "Challenge_PMCIDs.txt"

PUBMED = """<?xml version="1.0" encoding="UTF-8"?>
<PubmedArticleSet>
<PubmedArticle><MedlineCitation><PMID>101</PMID><Article>
<ArticleTitle>Vitamin D supplementation and fractures</ArticleTitle>
<Abstract><AbstractText>Vitamin D supplementation reduced fractures in older adults.</AbstractText></Abstract>
<Journal><JournalIssue><PubDate><Year>2020</Year></PubDate></JournalIssue></Journal>
<PublicationTypeList><PublicationType>Journal Article</PublicationType></PublicationTypeList>
</Article></MedlineCitation></PubmedArticle>
<PubmedArticle><MedlineCitation><PMID>102</PMID><Article>
<ArticleTitle>Vitamin D preprint</ArticleTitle>
<Abstract><AbstractText>This preprint must not be indexed.</AbstractText></Abstract>
<PublicationTypeList><PublicationType UI="D000076942">Preprint</PublicationType></PublicationTypeList>
</Article></MedlineCitation></PubmedArticle>
</PubmedArticleSet>
"""

PMC = """<article article-type="research-article"><front><article-meta>
<article-id pub-id-type="pmcid">PMC176545</article-id>
<title-group><article-title>Vitamin D supplementation and fractures</article-title></title-group>
<abstract><p>This abstract should only be cited through PubMed.</p></abstract>
</article-meta></front><body><sec>
<p>However, vitamin D supplementation showed no significant effect on fractures in another trial.</p>
</sec></body><back><ref-list><p>Excluded bibliography text.</p></ref-list></back></article>
"""


class Base(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        if SAMPLE.exists():
            self.sample = [json.loads(x) for x in SAMPLE.read_text(encoding="utf-8").splitlines()]
        else:
            # Public checkouts omit the supplied challenge files.
            from tests.fixtures import sample_records
            self.sample = sample_records()

    def tearDown(self):
        self.tmp.cleanup()

    def write(self, records, name="submission.jsonl"):
        path = self.dir / name
        path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records), encoding="utf-8")
        return path

    def check(self, record, **kwargs):
        return validate_file(self.write([record]), **kwargs)


class ValidatorTests(Base):
    @unittest.skipUnless(SAMPLE.exists(), "official challenge sample is not distributed publicly")
    def test_official_sample_is_structurally_valid(self):
        report = validate_file(SAMPLE)
        self.assertEqual(report.errors, [])
        self.assertEqual(report.records, 6)
        self.assertTrue(report.warnings)

    @unittest.skipUnless(SAMPLE.exists() and PMCIDS.exists(), "official challenge files are not distributed publicly")
    def test_strict_mode_rejects_demo_placeholders(self):
        report = validate_file(SAMPLE, strict=True, pmcids=load_pmcids(PMCIDS))
        self.assertFalse(report.ok)
        self.assertTrue(any("placeholder" in e for e in report.errors))
        self.assertTrue(any("PMC12511246" in e for e in report.errors))

    def test_pdf_citation_field_is_supported(self):
        rec = copy.deepcopy(self.sample[0])
        for ref in rec["references"]:
            ref["citation"] = ref.pop("record_id")
        self.assertTrue(self.check(rec).ok)
        rec["references"][0]["record_id"] = rec["references"][0]["citation"]
        self.assertFalse(self.check(rec).ok)

    def test_unanswerable(self):
        rec = {"metadata": self.sample[0]["metadata"], "response_str": "Unanswerable"}
        self.assertTrue(self.check(rec, strict=True).ok)
        rec["references"] = self.sample[0]["references"]
        self.assertFalse(self.check(rec, strict=True).ok)

    def test_invalid_records(self):
        mutations = [
            lambda r: r.pop("metadata"),
            lambda r: r["metadata"].update(team_id=""),
            lambda r: r.update(extra=True),
            lambda r: r["sentences"][0]["sentence1"].update(supported_citations=["9"]),
            lambda r: r["sentences"][0]["sentence1"].update(supported_citations=[1]),
            lambda r: r["sentences"][0].update(sentence9=r["sentences"][0].pop("sentence1")),
            lambda r: r["references"][0].update(record_id="not an identifier"),
            lambda r: r["references"][0].update(ref_excerpt=""),
            lambda r: r["references"][1].update(reference_id="1"),
            lambda r: r.update(response_str=r["response_str"].split("\nReferences")[0]),
            lambda r: r.update(response_str=r["response_str"].replace(
                r["references"][0]["record_id"], "PMID: 11111111")),
        ]
        for i, mutate in enumerate(mutations):
            with self.subTest(i=i):
                rec = copy.deepcopy(self.sample[0])
                mutate(rec)
                self.assertFalse(self.check(rec).ok)

    def test_file_level_errors(self):
        path = self.dir / "bad.jsonl"
        for content in [b"", b"\xff\n", b"{bad}\n", b"\n", b'{"a":1,"a":2}\n', b"NaN\n"]:
            with self.subTest(content=content):
                path.write_bytes(content)
                self.assertFalse(validate_file(path).ok)
        self.assertFalse(validate_file(self.write([self.sample[0], self.sample[0]])).ok)
        other = copy.deepcopy(self.sample[1])
        other["metadata"]["submission_id"] = "another-run"
        self.assertFalse(validate_file(self.write([self.sample[0], other])).ok)

    def test_expected_questions(self):
        sample = self.write(self.sample, "expected.jsonl")
        report = validate_file(sample, expected={"PMT2_999": "Missing question"})
        self.assertFalse(report.ok)
        expected = {r["metadata"]["info_need_id"]: r["metadata"]["info_need"] for r in self.sample}
        self.assertTrue(validate_file(sample, expected=expected).ok)

    def test_record_limit(self):
        records = []
        for i in range(1001):
            meta = dict(self.sample[0]["metadata"], info_need_id=str(i))
            records.append({"metadata": meta, "response_str": "Unanswerable"})
        self.assertFalse(validate_file(self.write(records)).ok)

    def test_identifiers(self):
        self.assertEqual(parse_identifier("PMID: 34248972, PMCID: PMC8261291."),
                         {"PMID": "34248972", "PMCID": "PMC8261291"})
        self.assertEqual(parse_identifier("PMCID: 33333333."), {"PMCID": "PMC33333333"})
        self.assertIsNone(parse_identifier("PMID: abc"))

    @unittest.skipUnless(PMCIDS.exists(), "official corpus list is not distributed publicly")
    def test_corpus_list(self):
        self.assertEqual(len(load_pmcids(PMCIDS)), 532184)


class PipelineTests(Base):
    def setUp(self):
        super().setUp()
        self.pubmed = self.dir / "pubmed.xml.gz"
        with gzip.open(self.pubmed, "wt", encoding="utf-8") as f:
            f.write(PUBMED)
        self.pmc = self.dir / "PMC176545.1.xml"
        self.pmc.write_text(PMC, encoding="utf-8")
        self.db = self.dir / "index.sqlite"
        idx = Index(self.db)
        idx.add(parse_pubmed(self.pubmed))
        idx.add([parse_pmc(self.pmc, {"PMC176545"})])
        idx.close()
        self.questions = self.write([
            {"info_need_id": "q1", "info_need": "How does vitamin D supplementation affect fractures?"},
            {"info_need_id": "q2", "info_need": "What causes mitochondrial dysfunction in zebrafish?"},
        ], "questions.jsonl")

    def test_parsers(self):
        docs = list(parse_pubmed(self.pubmed))
        self.assertEqual([d.identifier for d in docs], ["101"])
        pmc = parse_pmc(self.pmc, {"PMC176545"})
        self.assertIn("However", pmc.text)
        self.assertNotIn("abstract", pmc.text.lower())
        self.assertNotIn("bibliography", pmc.text)
        with self.assertRaises(ValueError):
            parse_pmc(self.pmc, {"PMC1"})
        meta = self.dir / "PMC176545.1.json"
        meta.write_text(json.dumps({"pmcid": "PMC176545", "is_retracted": True}))
        self.assertIsNone(parse_pmc(self.pmc, {"PMC176545"}, meta))

    def test_pmc_removes_only_bibliographic_markers(self):
        xml = PMC.replace(
            "However, vitamin D supplementation",
            'However<xref ref-type="bibr">1</xref><xref ref-type="bibr">2</xref>, vitamin D supplementation',
        )
        self.pmc.write_text(xml, encoding="utf-8")
        doc = parse_pmc(self.pmc, {"PMC176545"})
        self.assertEqual(
            doc.text,
            "However, vitamin D supplementation showed no significant effect on fractures in another trial.",
        )

    def test_end_to_end_deterministic(self):
        out1, out2 = self.dir / "one.jsonl", self.dir / "two.jsonl"
        for out in (out1, out2):
            self.assertEqual(run(self.db, self.questions, out, "individual", "run1",
                                 pmcids={"PMC176545"}), 2)
        self.assertEqual(out1.read_bytes(), out2.read_bytes())
        rows = [json.loads(x) for x in out1.read_text().splitlines()]
        self.assertEqual(len(rows[0]["references"]), 2)
        self.assertIn("However", rows[0]["response_str"])
        self.assertEqual(rows[1]["response_str"], "Unanswerable")
        idx = Index(self.db, readonly=True)
        try:
            self.assertTrue(idx.contains("PMID:101", "Vitamin D supplementation reduced fractures in older adults."))
            self.assertFalse(idx.contains("PMID:101", "Invented evidence."))
            report = validate_file(out1, strict=True, evidence=idx.contains)
            self.assertEqual(report.errors, [])
        finally:
            idx.close()

    def test_readonly_index(self):
        import sqlite3
        idx = Index(self.db, readonly=True)
        try:
            with self.assertRaises(sqlite3.OperationalError):
                idx.add([Document("PMID", "999", "Title", "Another sentence about testing.")])
        finally:
            idx.close()

    def test_network_guard(self):
        with offline():
            with self.assertRaises(PermissionError):
                socket.getaddrinfo("example.com", 443)
            with socket.socket() as s:
                with self.assertRaises(PermissionError):
                    s.connect(("127.0.0.1", 9))

    def test_duplicate_questions_rejected(self):
        q = {"info_need_id": "q1", "info_need": "Question?"}
        with self.assertRaises(ValueError):
            read_questions(self.write([q, q], "dup.jsonl"))

    def test_cli(self):
        db = self.dir / "cli.sqlite"
        out = self.dir / "cli.jsonl"
        def call(*args):
            return subprocess.run([sys.executable, "-m", *args], cwd=ROOT,
                                  text=True, capture_output=True, check=True)
        pmcids = self.dir / "pmcids.txt"
        pmcids.write_text("PMC176545\n", encoding="utf-8")
        call("spark", "index", "--index", str(db), "--pubmed", str(self.pubmed),
             "--pmc", str(self.pmc), "--pmcids", str(pmcids))
        pmcids = self.dir / "pmcids.txt"
        pmcids.write_text("PMC176545\n", encoding="utf-8")
        call("spark", "run", "--index", str(db), "--questions", str(self.questions),
             "--output", str(out), "--team-id", "individual", "--submission-id", "run1",
             "--pmcids", str(pmcids), "--config", str(ROOT / "config.json"))
        result = call("spark.validate", str(out), "--strict", "--index", str(db),
                      "--pmcids", str(pmcids), "--questions", str(self.questions))
        self.assertIn("VALID:", result.stdout)
        sums = self.dir / "SHA256SUMS"
        call("spark", "checksums", str(db), "--output", str(sums))
        self.assertEqual(len(sums.read_text().splitlines()), 1)


class ScoringTests(unittest.TestCase):
    def test_formulas(self):
        # GNP = 3/4, GNR = 3/6
        self.assertAlmostEqual(grounded_f1(3, 4, 3, 6), 0.6)
        self.assertAlmostEqual(conflict_f1(2, 2, 0), 2 / 3)
        self.assertAlmostEqual(task2_quality(0.6, 0.3, 0.5), 0.45)
        self.assertEqual(grounded_f1(0, 0, 0, 0), 0)
        with self.assertRaises(ValueError):
            grounded_f1(3, 2, 1, 1)
        with self.assertRaises(ValueError):
            task2_quality(0.5, 0.5, 1.5)


if __name__ == "__main__":
    unittest.main()
