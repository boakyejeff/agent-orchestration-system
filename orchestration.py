"""A small, deterministic agent orchestration system.

Pure standard library. No API keys, no network calls, no language models.
The "agents" here are plain Python classes with fixed, inspectable logic,
which makes the whole system testable and reproducible.

Pieces:
- Supervisor: decomposes a job into tasks, routes each task to a
  specialist worker, retries failures, enforces a human approval gate
  for flagged actions, and records an audit trace.
- Workers: ResearcherWorker, AnalystWorker, ReviewerWorker,
  PublisherWorker (the flagged, approval-gated action).
- SharedMemory: in-memory key/value store with JSON persistence.
- AuditTrace: ordered, step-numbered event log (no wall-clock time,
  so runs are deterministic).
"""

from __future__ import annotations

import json
import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional


# ---------------------------------------------------------------------------
# Shared memory
# ---------------------------------------------------------------------------

class SharedMemory:
    """Key/value memory shared by all workers, with JSON persistence."""

    def __init__(self) -> None:
        self._store: Dict[str, Any] = {}

    def set(self, key: str, value: Any) -> None:
        self._store[key] = value

    def get(self, key: str, default: Any = None) -> Any:
        return self._store.get(key, default)

    def has(self, key: str) -> bool:
        return key in self._store

    def keys(self) -> List[str]:
        return sorted(self._store.keys())

    def to_dict(self) -> Dict[str, Any]:
        return dict(self._store)

    def save_json(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(self._store, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        return path

    @classmethod
    def load_json(cls, path: str | Path) -> "SharedMemory":
        memory = cls()
        memory._store = json.loads(Path(path).read_text(encoding="utf-8"))
        return memory


# ---------------------------------------------------------------------------
# Audit trace
# ---------------------------------------------------------------------------

@dataclass
class AuditEvent:
    step: int
    event: str
    actor: str
    detail: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "step": self.step,
            "event": self.event,
            "actor": self.actor,
            "detail": self.detail,
        }


class AuditTrace:
    """Ordered event log. Step numbers keep it deterministic."""

    def __init__(self) -> None:
        self._events: List[AuditEvent] = []

    def record(self, event: str, actor: str, detail: str) -> AuditEvent:
        entry = AuditEvent(
            step=len(self._events) + 1, event=event, actor=actor, detail=detail
        )
        self._events.append(entry)
        return entry

    def events(self) -> List[AuditEvent]:
        return list(self._events)

    def to_list(self) -> List[Dict[str, Any]]:
        return [e.to_dict() for e in self._events]

    def count(self, event: str) -> int:
        return sum(1 for e in self._events if e.event == event)


# ---------------------------------------------------------------------------
# Tasks and results
# ---------------------------------------------------------------------------

@dataclass
class Task:
    task_id: str
    kind: str  # routing key, e.g. "research", "analysis", "review", "publish"
    title: str
    payload: Dict[str, Any] = field(default_factory=dict)
    requires_approval: bool = False
    depends_on: List[str] = field(default_factory=list)


@dataclass
class TaskResult:
    task_id: str
    kind: str
    status: str  # "completed", "blocked", "failed", "skipped"
    attempts: int
    output: Optional[Dict[str, Any]] = None
    error: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "task_id": self.task_id,
            "kind": self.kind,
            "status": self.status,
            "attempts": self.attempts,
            "output": self.output,
            "error": self.error,
        }


class TransientWorkerError(Exception):
    """A retryable worker failure."""


# ---------------------------------------------------------------------------
# Workers
# ---------------------------------------------------------------------------

class Worker:
    """Base worker. Subclasses implement handle()."""

    name = "worker"
    kind = "generic"

    def handle(self, task: Task, memory: SharedMemory) -> Dict[str, Any]:
        raise NotImplementedError

    def _maybe_fail(self, task: Task, attempt: int) -> None:
        """Deterministic fault injection for retry testing.

        If payload["simulated_failures"] is N, the first N attempts raise.
        """
        failures = int(task.payload.get("simulated_failures", 0))
        if attempt <= failures:
            raise TransientWorkerError(
                f"{self.name} simulated transient failure on attempt {attempt}"
            )


class ResearcherWorker(Worker):
    """Extracts simple facts from synthetic source documents."""

    name = "researcher"
    kind = "research"

    STOPWORDS = {
        "the", "a", "an", "and", "or", "of", "to", "in", "for", "on",
        "with", "is", "are", "was", "were", "by", "at", "from", "as",
    }

    def handle(self, task: Task, memory: SharedMemory) -> Dict[str, Any]:
        documents: List[str] = list(task.payload.get("documents", []))
        if not documents:
            raise ValueError("research task needs at least one document")
        words: List[str] = []
        for doc in documents:
            words.extend(re.findall(r"[a-z]+", doc.lower()))
        content_words = [w for w in words if w not in self.STOPWORDS]
        top_terms = Counter(content_words).most_common(5)
        output = {
            "document_count": len(documents),
            "total_words": len(words),
            "top_terms": [{"term": t, "count": c} for t, c in top_terms],
        }
        memory.set("research", output)
        return output


class AnalystWorker(Worker):
    """Computes descriptive statistics over a synthetic numeric series."""

    name = "analyst"
    kind = "analysis"

    def handle(self, task: Task, memory: SharedMemory) -> Dict[str, Any]:
        values = [float(v) for v in task.payload.get("values", [])]
        if not values:
            raise ValueError("analysis task needs at least one value")
        total = sum(values)
        mean = total / len(values)
        ordered = sorted(values)
        mid = len(ordered) // 2
        if len(ordered) % 2 == 1:
            median = ordered[mid]
        else:
            median = (ordered[mid - 1] + ordered[mid]) / 2
        output = {
            "count": len(values),
            "sum": round(total, 4),
            "mean": round(mean, 4),
            "median": round(median, 4),
            "min": min(values),
            "max": max(values),
            "change_first_to_last": round(values[-1] - values[0], 4),
        }
        memory.set("analysis", output)
        return output


class ReviewerWorker(Worker):
    """Checks that upstream outputs exist in shared memory and look sane."""

    name = "reviewer"
    kind = "review"

    def handle(self, task: Task, memory: SharedMemory) -> Dict[str, Any]:
        required = list(task.payload.get("required_keys", ["research", "analysis"]))
        checks = []
        for key in required:
            present = memory.has(key)
            checks.append({"key": key, "present": present})
        research = memory.get("research", {})
        analysis = memory.get("analysis", {})
        checks.append({
            "key": "research_has_top_terms",
            "present": bool(research.get("top_terms")),
        })
        checks.append({
            "key": "analysis_has_positive_count",
            "present": int(analysis.get("count", 0)) > 0,
        })
        passed = all(c["present"] for c in checks)
        output = {"checks": checks, "passed": passed}
        memory.set("review", output)
        return output


class PublisherWorker(Worker):
    """The flagged action: publishing a brief. Approval-gated by design.

    It does not send anything anywhere. It only writes a "published"
    marker into shared memory, so the demo has no external side effects.
    """

    name = "publisher"
    kind = "publish"

    def handle(self, task: Task, memory: SharedMemory) -> Dict[str, Any]:
        review = memory.get("review", {})
        if not review.get("passed"):
            raise ValueError("cannot publish: review has not passed")
        output = {
            "published": True,
            "title": task.payload.get("title", "untitled brief"),
            "channel": task.payload.get("channel", "internal-only"),
        }
        memory.set("publication", output)
        return output


# ---------------------------------------------------------------------------
# Supervisor
# ---------------------------------------------------------------------------

ApprovalCallback = Callable[[Task], bool]


def deny_all(task: Task) -> bool:
    """Default approval policy: deny every flagged action."""
    return False


class Supervisor:
    """Decomposes jobs, routes tasks, retries, gates, and audits."""

    def __init__(
        self,
        workers: Optional[List[Worker]] = None,
        max_retries: int = 2,
        approve: Optional[ApprovalCallback] = None,
    ) -> None:
        if max_retries < 0:
            raise ValueError("max_retries must be >= 0")
        self.memory = SharedMemory()
        self.audit = AuditTrace()
        self.max_retries = max_retries
        self.approve = approve if approve is not None else deny_all
        self._workers: Dict[str, Worker] = {}
        default_workers = [
            ResearcherWorker(),
            AnalystWorker(),
            ReviewerWorker(),
            PublisherWorker(),
        ]
        for worker in default_workers if workers is None else workers:
            self.register(worker)

    def register(self, worker: Worker) -> None:
        self._workers[worker.kind] = worker

    def worker_for(self, kind: str) -> Optional[Worker]:
        return self._workers.get(kind)

    def decompose(self, job: Dict[str, Any]) -> List[Task]:
        """Turn a job description into an ordered task list.

        Expected job keys: title, documents, values, and optionally
        simulated_failures (for the analysis task) and publish (bool).
        """
        tasks = [
            Task(
                task_id="t1-research",
                kind="research",
                title="Research source documents",
                payload={"documents": list(job.get("documents", []))},
            ),
            Task(
                task_id="t2-analysis",
                kind="analysis",
                title="Analyse numeric series",
                payload={
                    "values": list(job.get("values", [])),
                    "simulated_failures": int(job.get("simulated_failures", 0)),
                },
                depends_on=["t1-research"],
            ),
            Task(
                task_id="t3-review",
                kind="review",
                title="Review upstream outputs",
                payload={"required_keys": ["research", "analysis"]},
                depends_on=["t1-research", "t2-analysis"],
            ),
        ]
        if job.get("publish"):
            tasks.append(
                Task(
                    task_id="t4-publish",
                    kind="publish",
                    title="Publish the brief (flagged action)",
                    payload={
                        "title": job.get("title", "untitled brief"),
                        "channel": job.get("channel", "internal-only"),
                    },
                    requires_approval=True,
                    depends_on=["t3-review"],
                )
            )
        return tasks

    def run(self, job: Dict[str, Any]) -> Dict[str, Any]:
        title = str(job.get("title", "untitled job"))
        self.audit.record("job_started", "supervisor", title)
        tasks = self.decompose(job)
        self.audit.record(
            "job_decomposed", "supervisor",
            f"{len(tasks)} tasks: " + ", ".join(t.task_id for t in tasks),
        )
        results: List[TaskResult] = []
        status_by_id: Dict[str, str] = {}
        for task in tasks:
            result = self._run_task(task, status_by_id)
            results.append(result)
            status_by_id[task.task_id] = result.status
        summary = {
            "title": title,
            "tasks": [r.to_dict() for r in results],
            "completed": sum(1 for r in results if r.status == "completed"),
            "blocked": sum(1 for r in results if r.status == "blocked"),
            "failed": sum(1 for r in results if r.status == "failed"),
            "skipped": sum(1 for r in results if r.status == "skipped"),
            "total_attempts": sum(r.attempts for r in results),
            "memory_keys": self.memory.keys(),
            "audit_events": len(self.audit.events()),
        }
        self.audit.record(
            "job_finished", "supervisor",
            f"completed={summary['completed']} blocked={summary['blocked']} "
            f"failed={summary['failed']} skipped={summary['skipped']}",
        )
        summary["audit_events"] = len(self.audit.events())
        summary["audit"] = self.audit.to_list()
        summary["memory"] = self.memory.to_dict()
        return summary

    def _run_task(self, task: Task, status_by_id: Dict[str, str]) -> TaskResult:
        unmet = [d for d in task.depends_on if status_by_id.get(d) != "completed"]
        if unmet:
            self.audit.record(
                "task_skipped", "supervisor",
                f"{task.task_id} skipped, unmet dependencies: {', '.join(unmet)}",
            )
            return TaskResult(task.task_id, task.kind, "skipped", attempts=0)

        worker = self.worker_for(task.kind)
        if worker is None:
            self.audit.record(
                "task_failed", "supervisor",
                f"{task.task_id} has no worker for kind '{task.kind}'",
            )
            return TaskResult(
                task.task_id, task.kind, "failed", attempts=0,
                error=f"no worker registered for kind '{task.kind}'",
            )

        if task.requires_approval:
            approved = bool(self.approve(task))
            self.audit.record(
                "approval_granted" if approved else "approval_denied",
                "human_gate",
                f"{task.task_id} ({task.title})",
            )
            if not approved:
                return TaskResult(task.task_id, task.kind, "blocked", attempts=0)

        self.audit.record(
            "task_routed", "supervisor",
            f"{task.task_id} -> {worker.name}",
        )
        attempts = 0
        last_error: Optional[str] = None
        while attempts <= self.max_retries:
            attempts += 1
            try:
                worker._maybe_fail(task, attempts)
                output = worker.handle(task, self.memory)
            except TransientWorkerError as exc:
                last_error = str(exc)
                self.audit.record(
                    "task_retry", worker.name,
                    f"{task.task_id} attempt {attempts} failed: {exc}",
                )
                continue
            except Exception as exc:  # non-retryable
                self.audit.record(
                    "task_failed", worker.name,
                    f"{task.task_id} attempt {attempts} failed: {exc}",
                )
                return TaskResult(
                    task.task_id, task.kind, "failed",
                    attempts=attempts, error=str(exc),
                )
            self.audit.record(
                "task_completed", worker.name,
                f"{task.task_id} completed on attempt {attempts}",
            )
            return TaskResult(
                task.task_id, task.kind, "completed",
                attempts=attempts, output=output,
            )

        self.audit.record(
            "task_failed", worker.name,
            f"{task.task_id} exhausted retries after {attempts} attempts",
        )
        return TaskResult(
            task.task_id, task.kind, "failed",
            attempts=attempts, error=last_error,
        )
