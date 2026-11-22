"""Protect complete frozen gold records when publishing the extension."""
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import v7ext_workflow as workflow


class FrozenGoldTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        root = Path(self.tmp.name)
        self.repo = root / "repo"
        self.eval = self.repo / "eval"
        self.frozen = self.eval / "frozen"
        self.parts = self.eval / "parts"
        self.frozen.mkdir(parents=True)
        (self.parts / "L").mkdir(parents=True)
        self.source = self.parts / "L" / "item.json"
        self.source.write_text('{"answer": "original"}\n')
        (self.parts / "L" / "slot.json").write_text('{"mode": "link"}\n')
        self.corpus = self.repo / "corpus.md"
        self.corpus.write_text("Original evidence\n")
        self.row = {
            "slot_id": "L", "gold_files": "corpus.md",
            "gold_seed_concepts": "P", "evidence": "Original evidence",
            "gold_answer": "Original answer", "gold_chunk_ids": "corpus.md#1",
            "anchor_event": "Original event",
        }
        snapshot = self.frozen / "rows.jsonl"
        snapshot.write_text(json.dumps(self.row) + "\n")
        manifest = {
            "slots": ["L"],
            "source_sha256": {str(self.source.relative_to(self.repo)): workflow.sha(self.source)},
            "corpus_sha256": {"corpus.md": workflow.sha(self.corpus)},
            "snapshot_sha256": {"rows.jsonl": workflow.sha(snapshot)},
        }
        workflow.write(self.frozen / "manifest.json", manifest)
        self.export = self.eval / "eval_v7_ext.jsonl"
        self.export.write_text("Existing export must survive a rejected publication\n")
        self.original_export = self.export.read_bytes()
        for obj, name, value in [
            (workflow, "FROZEN", self.frozen),
            (workflow, "MANIFEST", self.frozen / "manifest.json"),
            (workflow.ext, "REPO_ROOT", self.repo),
            (workflow.ext, "EVAL_DIR", self.eval),
            (workflow.ext, "PARTS_DIR", self.parts),
        ]:
            p = patch.object(obj, name, value)
            p.start()
            self.addCleanup(p.stop)

    def test_unchanged_baseline_verifies(self):
        self.assertEqual(workflow.verify()["slots"], ["L"])

    def test_changed_authoring_part_is_rejected(self):
        self.source.write_text('{"answer": "changed"}\n')
        with self.assertRaisesRegex(SystemExit, "changed frozen source"):
            workflow.verify()

    def test_changed_gold_file_content_is_rejected(self):
        self.corpus.write_text("Changed evidence\n")
        with self.assertRaisesRegex(SystemExit, "changed gold corpus file"):
            workflow.verify()

    def test_changed_snapshot_is_rejected(self):
        (self.frozen / "rows.jsonl").write_text("Changed snapshot\n")
        with self.assertRaisesRegex(SystemExit, "changed frozen snapshot"):
            workflow.verify()

    def test_every_gold_field_is_protected_before_export_replacement(self):
        for field in ("gold_files", "gold_seed_concepts", "evidence", "gold_answer"):
            with self.subTest(field=field):
                candidate = dict(self.row, **{field: "changed"})

                def emit():
                    workflow.ext.OUT_JSONL.write_text(json.dumps(candidate) + "\n")

                with patch.object(workflow, "accepted", return_value=["L"]), \
                     patch.object(workflow.ext, "emit", side_effect=emit):
                    with self.assertRaisesRegex(SystemExit, "Frozen gold record changed"):
                        workflow.publish()
                self.assertEqual(self.export.read_bytes(), self.original_export)

    def test_incomplete_set_cannot_be_published_as_complete(self):
        with patch.object(workflow, "accepted", return_value=["L"]):
            with self.assertRaisesRegex(SystemExit, "Need 17 links \\+ 33 checked siblings"):
                workflow.publish(require_complete=True)
        self.assertEqual(self.export.read_bytes(), self.original_export)


if __name__ == "__main__":
    unittest.main()
