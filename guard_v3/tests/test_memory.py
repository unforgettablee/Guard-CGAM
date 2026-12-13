"""Offline checks using synthetic trajectories and the upstream VibeMemBench registry.

Put VibeMemBench/scripts on PYTHONPATH and run python -B test_memory.py -v.
The tests load the two adjacent release plugins directly, before installation.
"""
from importlib.util import module_from_spec, spec_from_file_location
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import mock_open, patch

from memory_interface import HistorySession, MemoryScope, RetrievedMemory
import memory_systems
from memory_systems import load_method


FILE = "codec/encoder.py"
QUESTION = "How should encode_value(decimal) handle decimal digits?"
NOTE = "The digits helper receives the decimal argument before formatting."
CARD = dict(card_type="causal_invariant", subsystem_scope=[FILE], abstract_mechanism=NOTE)


def release_plugin(name):
    """Route the upstream registry and v2's v1 import to the same release."""
    path = Path(__file__).resolve().parents[1] / "memory_systems" / (name + ".py")
    fullname = "memory_systems." + name
    spec = spec_from_file_location(fullname, path)
    plugin = module_from_spec(spec)
    if fullname in sys.modules:
        unittest.addModuleCleanup(sys.modules.__setitem__, fullname, sys.modules[fullname])
    else:
        unittest.addModuleCleanup(sys.modules.pop, fullname, None)
    sys.modules[fullname] = plugin
    unittest.enterModuleContext(patch.object(memory_systems, name, plugin, create=True))
    spec.loader.exec_module(plugin)
    return plugin


def setUpModule():
    global cgam, cgam_v2
    cgam = release_plugin("cgam")
    cgam_v2 = release_plugin("cgam_v2")


def scope(user="A", target=10):
    return MemoryScope(
        user_id=user,
        repo="example/codec",
        repo_dirname="example__codec",
        language="python",
        target_instance_id=f"example__codec-{target}",
        base_commit="",
        created_at="",
    )


def history(number=4, *, prefix="example__codec", tested=True, status="Submitted", **meta):
    diff = f"""diff --git a/{FILE} b/{FILE}
--- a/{FILE}
+++ b/{FILE}
@@ -1,2 +1,2 @@
 def encode_value(decimal):
-    return str(decimal)
+    return digits(decimal)
"""
    messages = [{"role": "user", "content": "Fix encode_value for decimal digits"}]
    if tested:
        messages.extend([
            {"role": "assistant", "extra": {"actions": [
                {"command": "cd /codec && pytest -q", "tool_call_id": "check"}
            ]}},
            {"role": "tool", "tool_call_id": "check",
             "extra": {"raw_output": "1 passed", "returncode": 0}},
        ])
    messages.append({"role": "exit", "extra": {"exit_status": status, "submission": diff}})
    return HistorySession(
        session_id=f"{prefix}-{number}",
        messages=messages,
        trajectory_format=None,
        meta={"issue_number": number, "target_issue_number": 10, **meta},
    )


class EvidenceMemoryTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.dict(os.environ, {"VMB_CACHE_EXTRACT": "0"}, clear=True))
        for owner, name in (
            (cgam, "_get_llm_client"),
            (cgam, "_get_embed_model"),
            (cgam.CGAMMemorySystem, "_call_llm_json"),
            (cgam.CGAMMemorySystem, "_save_stage1_cache"),
        ):
            self.enterContext(patch.object(owner, name, side_effect=AssertionError(name)))
        self.memory = load_method("cgam_v2")()

    def add_with_cache(self, session, *, mode="h1_c1", used_llm=True):
        data = json.dumps({"mode_tag": mode, "used_llm": used_llm, "cards": [CARD]})
        settings = {"VMB_CACHE_DIR": "example-cache", "VMB_CACHE_EXTRACT": "1"}
        with patch.dict(os.environ, settings), patch.object(Path, "is_file", return_value=True):
            with patch("builtins.open", mock_open(read_data=data)) as reader:
                self.memory.add(session, scope=scope())
        reader.assert_called_once()
        path, mode = reader.call_args.args
        self.assertEqual(mode, "r")
        self.assertEqual(path.parent, Path("example-cache") / "cgam")
        self.assertTrue(path.name.startswith(f"h1_c1_{session.session_id}_"))

    def retrieve(self, query=QUESTION):
        hits = self.memory.search(query, scope=scope(), top_k=1)
        self.assertEqual(len(hits), 1)
        self.assertIsInstance(hits[0], RetrievedMemory)
        return hits[0]

    def test_registry_and_offline_defaults(self):
        self.assertIs(cgam_v2.v1, cgam)
        self.assertIsInstance(self.memory, cgam_v2.EvidenceMemory)
        self.assertIs(load_method("cgam"), cgam.CGAMMemorySystem)
        with self.assertRaises(RuntimeError):
            cgam._env_llm_config()
        with patch.dict(os.environ, {"CGAM_ABLATE": "no_causal"}):
            with self.assertRaises(ValueError):
                cgam_v2.EvidenceMemory()

    def test_no_inference_or_duplicate_votes(self):
        self.memory.add(history(), scope=scope())
        self.memory.add(history(), scope=scope())
        hits = self.memory.search(QUESTION + " unique_target_marker", scope=scope(), top_k=3)
        self.assertEqual(self.memory.count(), 1)
        self.assertEqual(len(hits), 1)
        hit = hits[0]
        self.assertEqual(hit.metadata["tier"], "location")
        self.assertEqual(hit.metadata["support"], 1)
        self.assertEqual(hit.metadata["path"], FILE)
        self.assertEqual(hit.source_session_id, "example__codec-4")
        self.assertNotIn("unique_target_marker", hit.content)

    def test_unrelated_query_uses_observed_workspace_only(self):
        self.memory.add(history(), scope=scope())
        hit = self.retrieve("astronomy nebula")
        self.assertEqual(hit.metadata["tier"], "workspace")
        self.assertIn("/codec", hit.content)
        self.assertIn("pytest", hit.content)
        self.assertNotIn(FILE, hit.content)

    def test_incomplete_submission_cannot_supply_a_location(self):
        self.memory.add(history(status="LimitsExceeded"), scope=scope())
        hit = self.retrieve()
        self.assertEqual(hit.metadata["tier"], "workspace")
        self.assertNotIn(FILE, hit.content)

    def test_valid_cache_can_ground_a_mechanism(self):
        self.add_with_cache(history())
        hit = self.retrieve()
        self.assertEqual(hit.metadata["tier"], "mechanism")
        self.assertIn(NOTE, hit.content)

    def test_cached_summary_requires_a_clean_post_edit_test(self):
        self.add_with_cache(history(tested=False))
        hit = self.retrieve()
        self.assertEqual(hit.metadata["tier"], "location")
        self.assertNotIn(NOTE, hit.content)

    def test_incompatible_cache_entries_cannot_supply_a_mechanism(self):
        for change in (dict(mode="h0_c1"), dict(used_llm=False)):
            with self.subTest(change=change):
                self.add_with_cache(history(), **change)
                self.assertEqual(self.retrieve().metadata["tier"], "location")

    def test_repository_and_time_boundaries_precede_parsing(self):
        with patch.object(self.memory.extractor, "add", side_effect=AssertionError("parsed")):
            for session in (history(10), history(11), history(prefix="elsewhere__codec"),
                            history(issue_number=3), history(target_issue_number=11)):
                with self.subTest(history=session.session_id), self.assertRaises(ValueError):
                    self.memory.add(session, scope=scope())
        self.assertEqual(self.memory.count(), 0)

    def test_namespace_and_empty_queries(self):
        self.memory.add(history(), scope=scope())
        for other in (scope(user="B"), scope(target=11)):
            self.assertEqual(self.memory.search(QUESTION, scope=other, top_k=1), [])
        self.assertEqual(self.memory.search("  ", scope=scope(), top_k=1), [])
        self.assertEqual(self.memory.search(QUESTION, scope=scope(), top_k=0), [])

    def test_deterministic_order_and_ambiguous_files(self):
        snapshots = []
        for order in ((4, 6), (6, 4)):
            self.memory = cgam_v2.EvidenceMemory()
            for number in order:
                self.memory.add(history(number), scope=scope())
            snapshots.append(self.retrieve().to_payload())
        self.assertEqual(snapshots[0], snapshots[1])
        self.assertEqual(snapshots[0]["metadata"]["support"], 2)
        hunks = "+def encode_value(decimal): pass"
        records = cgam_v2.make_evidence(
            history().session_id, 4, QUESTION, "GOLD_SUBMIT",
            {FILE: hunks, "codec/decoder.py": hunks}, [],
        )
        self.assertIsNone(cgam_v2.select(cgam_v2.rank(QUESTION, records)))

    def test_source_filter(self):
        paths = (FILE, "tests/x.py", "a/../x.py", "a/fixtures/t.py", "vendor/library.go",
                 "x.py\nother.py", "x.py;curl", "/abs.py")
        blocks = [SimpleNamespace(path=p, is_test=False, lines=["file", "@@ -1 +1 @@", "+x"])
                  for p in paths]
        blocks.extend([SimpleNamespace(path="other.py", is_test=True, lines=["file", "@@ test"]),
                       SimpleNamespace(path="stub.py", is_test=False, lines=["file"])])
        self.assertEqual(list(cgam_v2.source_files(blocks)), [FILE])

    def test_rejects_ungrounded_notes_and_instructions(self):
        for change in (dict(subsystem_scope=["other.py"]), dict(abstract_mechanism="Avoid " + NOTE),
                       dict(abstract_mechanism=NOTE + " {{x}}"), dict(card_type="patch_summary")):
            self.assertFalse(cgam_v2.guard_summary([CARD | change], FILE, cgam_v2.terms(NOTE)))
        workspace = dict(canonical_root="/codec;echo extra", runner_template="pytest -q && echo extra")
        self.assertEqual(cgam_v2.workspace_text(workspace), "Earlier test runner: pytest.")


if __name__ == "__main__":
    unittest.main()

