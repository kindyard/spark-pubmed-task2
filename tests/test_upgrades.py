import gzip
import hashlib
import io
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from spark import ingest
from spark.compact import CompactIndex
from spark.conflicts import detect_conflicts
from spark.corpus import Document
from spark.index import Hit, Index
from spark.pipeline import answer, run
from spark.validate import validate_file
from tests.test_pipeline import PMC, PUBMED

ROOT = Path(__file__).resolve().parents[1]


class Response(io.BytesIO):
    def __init__(self, data):
        super().__init__(data)
        self.headers = {"Content-Length": str(len(data))}


class IngestTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        self.out = self.dir / "ingest"
        raw = gzip.compress(PUBMED.encode())
        self.files = {}
        for n in (1, 2):
            name = f"pubmed27n{n:04d}.xml.gz"
            data = raw if n == 1 else gzip.compress(PUBMED.replace(">101<", ">103<").encode())
            self.files[ingest.PUBMED_BASE + name] = data
            self.files[ingest.PUBMED_BASE + name + ".md5"] = (
                f"MD5({name})= {hashlib.md5(data).hexdigest()}".encode()
            )
        self.requests = []
        self.fail_on = None

        def fake_open(url):
            self.requests.append(url)
            if self.fail_on and self.fail_on in url:
                raise OSError("simulated download failure")
            return Response(self.files[url])

        self.patch = mock.patch.object(ingest, "open_url", side_effect=fake_open)
        self.patch.start()

    def tearDown(self):
        self.patch.stop()
        self.tmp.cleanup()

    def state(self):
        return json.loads((self.out / "ingest-state.json").read_text())

    def assert_clean(self):
        self.assertFalse((self.out / ".ingest-tmp").exists())

    def pmc(self, pmcid):
        md = json.dumps({"pmcid": pmcid, "is_retracted": False, "license_code": "CC BY"}).encode()
        return {"pmcid": pmcid, "version": 1, "metadata_length": len(md),
                "xml_length": len(PMC.encode())}, md, PMC.encode()

    def test_download_compact_delete_and_resume(self):
        ing = ingest.Ingester(self.out, 1, 0, {"PMC176545"})
        with mock.patch.object(ingest, "get_pmc", side_effect=self.pmc):
            state = ing.run(["pubmed27n0001.xml.gz"], ["PMC176545"])
        self.assertEqual(state["documents"], 2)
        self.assertEqual(state["status"], "complete")
        self.assert_clean()
        idx = Index(self.out / "index.sqlite", readonly=True)
        try:
            self.assertIsInstance(idx, CompactIndex)
            hits = idx.search("vitamin D fractures", 10)
            self.assertEqual({h.source for h in hits}, {"PMID", "PMCID"})
            self.assertTrue(idx.contains("PMID:101", "Vitamin D supplementation reduced fractures in older adults."))
            self.assertFalse(idx.contains("PMID:101", "Invented evidence."))
            self.assertFalse(idx.contains("PMCID:PMC176545", "This abstract should only be cited through PubMed."))
        finally:
            idx.close()
        self.requests.clear()
        state = ingest.Ingester(self.out, 1, 0, {"PMC176545"}).run(["pubmed27n0001.xml.gz"])
        self.assertEqual(self.requests, [])
        self.assertEqual(state["documents"], 2)

    def test_failure_cleans_up_and_resumes_partial_work(self):
        ing = ingest.Ingester(self.out, 1, 0)
        self.fail_on = "pubmed27n0002.xml.gz"
        with self.assertRaises(OSError):
            ing.run(["pubmed27n0001.xml.gz", "pubmed27n0002.xml.gz"])
        self.assertEqual(self.state()["status"], "failed")
        self.assertIn("pubmed27n0001.xml.gz", self.state()["completed"])
        self.assert_clean()
        self.fail_on = None
        self.requests.clear()
        state = ing.run(["pubmed27n0001.xml.gz", "pubmed27n0002.xml.gz"])
        self.assertEqual(state["documents"], 2)
        self.assertFalse(any("pubmed27n0001" in u for u in self.requests))

    def test_interrupted_shard_does_not_duplicate_documents(self):
        ing = ingest.Ingester(self.out, 1, 0, batch_size=1)
        original = CompactIndex.add

        def interrupted(idx, docs, shard=None):
            original(idx, docs, shard=shard)
            raise KeyboardInterrupt()

        with mock.patch.object(CompactIndex, "add", interrupted):
            with self.assertRaises(KeyboardInterrupt):
                ing.run(["pubmed27n0001.xml.gz"])
        self.assertEqual(self.state()["status"], "interrupted")
        self.assertEqual(self.state()["documents"], 1)
        self.assert_clean()
        state = ing.run(["pubmed27n0001.xml.gz"])
        self.assertEqual(state["documents"], 1)
        self.assertEqual(state["status"], "complete")

    def test_disk_limit_halts_and_can_resume(self):
        ing = ingest.Ingester(self.out, 0.001, 0)
        with self.assertRaises(ingest.DiskLimit):
            ing.run(["pubmed27n0001.xml.gz"])
        self.assertEqual(self.requests, [])
        self.assert_clean()

        ing = ingest.Ingester(self.out, 1, 0)
        original = ing.constrain_db

        def halt():
            raise ingest.DiskLimit("simulated limit")

        with mock.patch.object(ing, "constrain_db", side_effect=halt):
            with self.assertRaises(ingest.DiskLimit):
                ing.run(["pubmed27n0001.xml.gz"])
        self.assertEqual(self.state()["status"], "halted")
        self.assert_clean()
        self.assertEqual(ing.run(["pubmed27n0001.xml.gz"])["documents"], 1)

    def test_free_space_reserve(self):
        self.out.mkdir()
        guard = ingest.Guard(self.out, 1, 2)
        fake = mock.Mock(free=1024)
        with mock.patch.object(ingest.shutil, "disk_usage", return_value=fake):
            with self.assertRaises(ingest.DiskLimit):
                guard.check()

    def test_checksum_failure_is_not_indexed(self):
        self.files[ingest.PUBMED_BASE + "pubmed27n0001.xml.gz.md5"] = b"0" * 32
        with self.assertRaisesRegex(ValueError, "checksum mismatch"):
            ingest.Ingester(self.out, 1, 0).run(["pubmed27n0001.xml.gz"])
        self.assertEqual(self.state()["documents"], 0)
        self.assert_clean()

    def test_pmc_version_selection_and_retraction(self):
        xml = PMC.encode()
        def metadata(v, manuscript=False, retracted=False):
            return json.dumps({
                "pmcid": "PMC176545", "version": v, "is_manuscript": manuscript,
                "is_retracted": retracted,
                "xml_url": f"s3://pmc-oa-opendata/PMC176545.{v}/PMC176545.{v}.xml?md5={hashlib.md5(xml).hexdigest()}",
            }).encode()

        objects = {
            ingest.PMC_BASE + "PMC176545.1/PMC176545.1.json": metadata(1),
            ingest.PMC_BASE + "PMC176545.2/PMC176545.2.json": metadata(2, manuscript=True),
            ingest.PMC_BASE + "PMC176545.1/PMC176545.1.xml": xml,
        }
        with mock.patch.object(ingest, "pmc_versions", return_value=[1, 2]), \
             mock.patch.object(ingest, "fetch", side_effect=lambda url, limit=0: objects[url]):
            header, _, _ = ingest.get_pmc("PMC176545")
            self.assertEqual(header["version"], 1)
            objects[ingest.PMC_BASE + "PMC176545.2/PMC176545.2.json"] = metadata(2, retracted=True)
            self.assertEqual(ingest.get_pmc("PMC176545")[0]["skip"], "retracted")

    def test_cli_defaults_and_restrictions(self):
        import argparse
        p = argparse.ArgumentParser()
        ingest.add_arguments(p)
        for extra, expected in (([], 15.0), (["--test"], 1.0), (["--max-disk-gb", "3"], 3.0)):
            args = p.parse_args(["--output-dir", str(self.out), "--pubmed", "pubmed27n0001.xml.gz"] + extra)
            with mock.patch.object(ingest, "Ingester") as cls:
                cls.return_value.run.return_value = {"status": "complete", "documents": 0,
                                                     "completed": {}, "peak_disk_bytes": 0}
                with mock.patch("sys.stdout", new=io.StringIO()):
                    self.assertEqual(ingest.main(args), 0)
                self.assertEqual(cls.call_args.args[1], expected)
        args = p.parse_args(["--output-dir", str(self.out), "--pubmed", "all", "--test", "--max-disk-gb", "3"])
        with self.assertRaises(ValueError):
            ingest.main(args)
        with self.assertRaises(ValueError):
            ingest.check_url("https://eutils.ncbi.nlm.nih.gov/entrez/eutils/")

    def test_legacy_index_is_not_overwritten(self):
        self.out.mkdir()
        idx = Index(self.out / "index.sqlite")
        idx.close()
        with self.assertRaisesRegex(ValueError, "non-compact"):
            ingest.Ingester(self.out, 1, 0).run(["pubmed27n0001.xml.gz"])

    def test_structured_sections_and_context(self):
        xml = PUBMED.replace(
            "<AbstractText>Vitamin D supplementation reduced fractures in older adults.</AbstractText>",
            "<AbstractText Label=\"METHODS\">We enrolled 240 participants in this study.</AbstractText>"
            "<AbstractText Label=\"CONCLUSIONS\">Vitamin D supplementation reduced fractures in older adults.</AbstractText>",
        )
        path = self.dir / "p.xml"
        path.write_text(xml)
        from spark.compact import compact_document, pubmed_documents
        d = compact_document(next(pubmed_documents(path)))
        self.assertIn(["Vitamin D supplementation reduced fractures in older adults.", "conclusions"], d["passages"])
        self.assertEqual(d["context"]["n"], 240)


def hit(identifier, text, title="Vitamin D supplementation and fractures", year="2020",
        types=None, source="PMID", linked=""):
    return Hit(source, identifier, title, text, year, types or [], 1.0, linked_pmid=linked)


class ConflictTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        self.db = self.dir / "index.sqlite"

    def tearDown(self):
        self.tmp.cleanup()

    def build(self, docs):
        idx = CompactIndex(self.db)
        idx.add(docs)
        return idx

    def detect(self, hits, question="How does vitamin D supplementation affect fractures?"):
        return detect_conflicts([(1.0, i, h) for i, h in enumerate(hits)], question)

    def test_opposing_directions_and_null_findings(self):
        a = hit("1", "Smoking was associated with increased risk of lung cancer.", "Smoking and lung cancer")
        b = hit("2", "There was no significant association between smoking and lung cancer.", "Smoking and lung cancer")
        c = hit("3", "Smoking was associated with decreased risk of lung cancer.", "Smoking and lung cancer")
        self.assertEqual(len(self.detect([a, b], "Is smoking associated with lung cancer?")), 1)
        self.assertEqual(len(self.detect([a, c], "Is smoking associated with lung cancer?")), 1)

    def test_nonconflicts_are_not_reported(self):
        a = hit("1", "Vitamin D supplementation reduced fractures in older adults.")
        same = hit("2", "Vitamin D supplementation decreased fractures in older adults.")
        other = hit("3", "Vitamin D supplementation increased calcium absorption in older adults.")
        self.assertEqual(self.detect([a, same]), [])
        self.assertEqual(self.detect([a, other]), [])
        duplicate = hit("PMC1", "Vitamin D supplementation increased fractures in older adults.",
                        source="PMCID", linked="1")
        self.assertEqual(self.detect([a, duplicate]), [])
        children = hit("4", "Vitamin D supplementation increased fractures in children.")
        self.assertEqual(self.detect([a, children]), [])

    def test_grounded_conflict_output_and_identifier_toggle(self):
        docs = [
            Document("PMID", "201", "Vitamin D supplementation and fractures",
                     "We enrolled 120 participants. Vitamin D supplementation reduced fractures in older adults.",
                     "2019", ["Randomized Controlled Trial"]),
            Document("PMID", "202", "Vitamin D and fracture outcomes",
                     "Vitamin D supplementation showed no significant effect on fractures in older adults.",
                     "2023", ["Observational Study"]),
        ]
        idx = self.build(docs)
        idx.close()
        questions = self.dir / "q.jsonl"
        questions.write_text(json.dumps({
            "info_need_id": "q1",
            "info_need": "How does vitamin D supplementation affect fractures?",
        }) + "\n")
        for field in ("record_id", "citation"):
            out = self.dir / f"{field}.jsonl"
            run(self.db, questions, out, "team", "run1", {"identifier_field": field})
            rec = json.loads(out.read_text())
            self.assertEqual(set(rec), {"metadata", "response_str", "sentences", "references"})
            self.assertEqual(len(rec["references"]), 2)
            first = rec["sentences"][0]["sentence1"]
            self.assertIn("2019 randomized controlled trial", first["text"])
            self.assertIn("n = 120", first["text"])
            self.assertIn("2023", rec["sentences"][1]["sentence2"]["text"])
            for i, ref in enumerate(rec["references"], 1):
                self.assertEqual(set(ref), {"reference_id", field, "ref_excerpt"})
                self.assertEqual(rec["sentences"][i - 1][f"sentence{i}"]["supported_citations"], [str(i)])
                source = next(d for d in docs if d.record_id == ref[field])
                self.assertIn(ref["ref_excerpt"], source.text)
            other = "citation" if field == "record_id" else "record_id"
            self.assertFalse(validate_file(out, strict=True, identifier_field=other).ok)

        idx = Index(self.db, readonly=True)
        try:
            q = {"info_need_id": "q1", "info_need": "How does vitamin D supplementation affect fractures?"}
            disabled = answer(idx, q, "team", "run1", {"detect_conflicts": False})
            self.assertNotIn("reported:", disabled["response_str"])
            with self.assertRaises(ValueError):
                answer(idx, q, "team", "run1", {"identifier_field": "invalid"})
        finally:
            idx.close()

    def test_container_entrypoint_offline(self):
        result = subprocess.run([sys.executable, "-m", "spark.container", "smoke"],
                                cwd=ROOT, text=True, capture_output=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("passed", result.stdout)
        result = subprocess.run([sys.executable, "-m", "spark.container", "ingest"],
                                cwd=ROOT, text=True, capture_output=True)
        self.assertEqual(result.returncode, 2)


if __name__ == "__main__":
    unittest.main()
