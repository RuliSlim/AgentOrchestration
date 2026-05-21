import subprocess
import sys
import threading
import time

import pytest

from src.agent.runtime import AgentRuntime


class TestAgentRuntime:
    def test_start_drains_large_stdout_and_stderr(self):
        # Regression for #1739: child writing more than the OS pipe buffer
        # (~64 KiB) to stdout/stderr must not deadlock because the runtime
        # leaves the pipes unmanaged.
        runtime = AgentRuntime()
        n = 256 * 1024  # 256 KiB on each stream — well above any pipe buffer
        script = (
            "import sys\n"
            f"sys.stdout.buffer.write(b'o' * {n})\n"
            "sys.stdout.flush()\n"
            f"sys.stderr.buffer.write(b'e' * {n})\n"
            "sys.stderr.flush()\n"
        )
        assert runtime.start("agent-drain", [sys.executable, "-c", script])

        proc = runtime._processes["agent-drain"]
        try:
            rc = proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
            pytest.fail("Child deadlocked writing to stdout/stderr — pipes not drained")
        assert rc == 0

        # Drain threads should exit shortly after the child closes its pipes.
        deadline = time.monotonic() + 5
        for t in runtime._drain_threads.get("agent-drain", []):
            remaining = max(0.0, deadline - time.monotonic())
            t.join(timeout=remaining)
            assert not t.is_alive(), "drain thread did not exit after child exit"

    def test_stop_joins_drain_threads(self):
        runtime = AgentRuntime()
        # Long-lived child so we exercise the SIGTERM path in stop().
        assert runtime.start(
            "agent-stop", [sys.executable, "-c", "import time; time.sleep(30)"]
        )
        threads = list(runtime._drain_threads["agent-stop"])
        assert runtime.stop("agent-stop", timeout=5)
        for t in threads:
            assert not t.is_alive(), "drain thread leaked after stop()"
        assert "agent-stop" not in runtime._drain_threads

    def test_no_thread_leak_across_starts(self):
        runtime = AgentRuntime()
        before = threading.active_count()
        for i in range(5):
            agent_id = f"agent-{i}"
            assert runtime.start(agent_id, [sys.executable, "-c", "pass"])
            proc = runtime._processes[agent_id]
            proc.wait(timeout=5)
            for t in runtime._drain_threads.get(agent_id, []):
                t.join(timeout=5)
        # Allow daemon threads a brief moment to be reaped by the OS.
        time.sleep(0.1)
        after = threading.active_count()
        assert after <= before + 1, f"thread count grew from {before} to {after}"
