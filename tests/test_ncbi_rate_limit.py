from multiprocessing import get_context
from multiprocessing.queues import Queue
from multiprocessing.synchronize import Barrier
from pathlib import Path
import time

import pytest

from app.ncbi import NcbiClient
from app.ncbi_rate_limit import SharedNcbiRateLimit


def _run_worker(db_path: Path, start: Barrier, output: Queue[list[float]]) -> None:
    budget = SharedNcbiRateLimit(db_path)
    start.wait(timeout=8)
    times = []
    for _ in range(3):
        budget.wait(0.08)
        times.append(time.monotonic())
    output.put(times)


def test_ncbi_budget_is_shared_between_processes(tmp_path: Path) -> None:
    context = get_context("spawn")
    start = context.Barrier(2)
    output: Queue[list[float]] = context.Queue()
    db_path = tmp_path / "requests.sqlite3"
    workers = [context.Process(target=_run_worker, args=(db_path, start, output)) for _ in range(2)]
    for worker in workers:
        worker.start()
    try:
        times = sorted(output.get(timeout=10) + output.get(timeout=10))
        for worker in workers:
            worker.join(timeout=2)
            assert worker.exitcode == 0
        assert len(times) == 6
        assert all(second - first >= 0.075 for first, second in zip(times, times[1:]))
    finally:
        for worker in workers:
            if worker.is_alive():
                worker.terminate()
            worker.join()
        output.close()
        output.join_thread()


def test_ncbi_clients_share_budget_file_and_keep_their_request_intervals(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("ECHIDNA_RUNS_DIR", str(tmp_path))
    monkeypatch.delenv("ECHIDNA_NCBI_RATE_LIMIT_DB_PATH", raising=False)
    anonymous = NcbiClient(api_key="")
    registered = NcbiClient(api_key="test-key")

    assert anonymous._rate_limit.db_path == registered._rate_limit.db_path == tmp_path / "ncbi-rate-limit.sqlite3"
    assert anonymous.min_interval_seconds == 0.34
    assert registered.min_interval_seconds == 0.11


def test_ncbi_requests_require_a_working_shared_budget(tmp_path: Path) -> None:
    blocked = tmp_path / "file"
    blocked.touch()
    budget = SharedNcbiRateLimit(blocked / "budget.sqlite3")

    with pytest.raises(RuntimeError, match="Cannot coordinate NCBI requests"):
        budget.wait(0.34)
