"""Unit tests for the agent orchestration system.

Run from the project root:
    python3 -m unittest discover -s tests -v
"""

import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from orchestration import (  # noqa: E402
    AnalystWorker,
    AuditTrace,
    ResearcherWorker,
    SharedMemory,
    Supervisor,
    Task,
)

JOB = {
    "title": "Synthetic brief",
    "documents": [
        "Solar pumps help farms. Solar irrigation saves water.",
        "Drip irrigation and solar pumps pair well.",
    ],
    "values": [10.0, 20.0, 30.0],
    "publish": True,
}


class TestSharedMemory(unittest.TestCase):
    def test_set_get_has_keys(self):
        memory = SharedMemory()
        memory.set("b", 2)
        memory.set("a", 1)
        self.assertEqual(memory.get("a"), 1)
        self.assertIsNone(memory.get("missing"))
        self.assertTrue(memory.has("b"))
        self.assertFalse(memory.has("missing"))
        self.assertEqual(memory.keys(), ["a", "b"])

    def test_json_round_trip(self):
        memory = SharedMemory()
        memory.set("research", {"document_count": 2})
        memory.set("analysis", {"mean": 20.0})
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "memory.json"
            memory.save_json(path)
            restored = SharedMemory.load_json(path)
            on_disk = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(restored.to_dict(), memory.to_dict())
        self.assertEqual(on_disk["analysis"]["mean"], 20.0)


class TestAuditTrace(unittest.TestCase):
    def test_step_numbers_are_sequential(self):
        audit = AuditTrace()
        audit.record("job_started", "supervisor", "x")
        audit.record("task_completed", "researcher", "t1")
        events = audit.to_list()
        self.assertEqual([e["step"] for e in events], [1, 2])
        self.assertEqual(audit.count("task_completed"), 1)
        self.assertEqual(audit.count("nope"), 0)


class TestWorkers(unittest.TestCase):
    def test_researcher_counts_documents_and_terms(self):
        memory = SharedMemory()
        task = Task("t1", "research", "r", payload={"documents": JOB["documents"]})
        output = ResearcherWorker().handle(task, memory)
        self.assertEqual(output["document_count"], 2)
        terms = {t["term"]: t["count"] for t in output["top_terms"]}
        self.assertEqual(terms["solar"], 3)
        self.assertEqual(memory.get("research"), output)

    def test_researcher_rejects_empty_documents(self):
        task = Task("t1", "research", "r", payload={"documents": []})
        with self.assertRaises(ValueError):
            ResearcherWorker().handle(task, SharedMemory())

    def test_analyst_statistics(self):
        memory = SharedMemory()
        task = Task("t2", "analysis", "a", payload={"values": [10.0, 20.0, 30.0]})
        output = AnalystWorker().handle(task, memory)
        self.assertEqual(output["count"], 3)
        self.assertEqual(output["mean"], 20.0)
        self.assertEqual(output["median"], 20.0)
        self.assertEqual(output["change_first_to_last"], 20.0)

    def test_analyst_even_median(self):
        task = Task("t2", "analysis", "a", payload={"values": [1.0, 2.0, 3.0, 10.0]})
        output = AnalystWorker().handle(task, SharedMemory())
        self.assertEqual(output["median"], 2.5)


class TestSupervisor(unittest.TestCase):
    def test_decompose_order_and_gate_flag(self):
        tasks = Supervisor().decompose(dict(JOB))
        self.assertEqual(
            [t.task_id for t in tasks],
            ["t1-research", "t2-analysis", "t3-review", "t4-publish"],
        )
        self.assertFalse(tasks[0].requires_approval)
        self.assertTrue(tasks[3].requires_approval)

    def test_decompose_without_publish(self):
        job = dict(JOB, publish=False)
        tasks = Supervisor().decompose(job)
        self.assertEqual(len(tasks), 3)

    def test_approved_run_completes_all_tasks(self):
        supervisor = Supervisor(approve=lambda task: True)
        summary = supervisor.run(dict(JOB))
        self.assertEqual(summary["completed"], 4)
        self.assertEqual(summary["blocked"], 0)
        self.assertEqual(summary["failed"], 0)
        self.assertIn("publication", summary["memory_keys"])
        self.assertEqual(supervisor.audit.count("approval_granted"), 1)

    def test_default_policy_denies_flagged_action(self):
        supervisor = Supervisor()  # deny-all by default
        summary = supervisor.run(dict(JOB))
        self.assertEqual(summary["completed"], 3)
        self.assertEqual(summary["blocked"], 1)
        self.assertNotIn("publication", summary["memory_keys"])
        self.assertEqual(supervisor.audit.count("approval_denied"), 1)
        publish = summary["tasks"][-1]
        self.assertEqual(publish["status"], "blocked")
        self.assertEqual(publish["attempts"], 0)

    def test_retry_recovers_from_transient_failure(self):
        job = dict(JOB, simulated_failures=1)
        supervisor = Supervisor(max_retries=2, approve=lambda task: True)
        summary = supervisor.run(job)
        analysis = summary["tasks"][1]
        self.assertEqual(analysis["status"], "completed")
        self.assertEqual(analysis["attempts"], 2)
        self.assertEqual(supervisor.audit.count("task_retry"), 1)

    def test_retry_exhaustion_fails_and_skips_dependents(self):
        job = dict(JOB, simulated_failures=5)
        supervisor = Supervisor(max_retries=2, approve=lambda task: True)
        summary = supervisor.run(job)
        statuses = {t["task_id"]: t["status"] for t in summary["tasks"]}
        self.assertEqual(statuses["t2-analysis"], "failed")
        self.assertEqual(statuses["t3-review"], "skipped")
        self.assertEqual(statuses["t4-publish"], "skipped")
        analysis = summary["tasks"][1]
        self.assertEqual(analysis["attempts"], 3)  # first try plus 2 retries
        self.assertIsNotNone(analysis["error"])

    def test_unknown_kind_fails_cleanly(self):
        supervisor = Supervisor(workers=[])
        summary = supervisor.run(dict(JOB))
        self.assertEqual(summary["tasks"][0]["status"], "failed")
        self.assertIn("no worker", summary["tasks"][0]["error"])

    def test_audit_trace_covers_job_lifecycle(self):
        supervisor = Supervisor(approve=lambda task: True)
        summary = supervisor.run(dict(JOB))
        events = [e["event"] for e in summary["audit"]]
        self.assertEqual(events[0], "job_started")
        self.assertEqual(events[-1], "job_finished")
        self.assertIn("job_decomposed", events)
        self.assertEqual(events.count("task_routed"), 4)
        self.assertEqual(events.count("task_completed"), 4)

    def test_run_is_deterministic(self):
        first = Supervisor(approve=lambda task: True).run(dict(JOB))
        second = Supervisor(approve=lambda task: True).run(dict(JOB))
        self.assertEqual(
            json.dumps(first, sort_keys=True),
            json.dumps(second, sort_keys=True),
        )


if __name__ == "__main__":
    unittest.main()
