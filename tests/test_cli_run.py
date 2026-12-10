import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml
from conftest import telemetry_payload, telemetry_records

from ar_kernel import cli, telemetry
from ar_kernel.archive.db import open_db
from ar_kernel.archive.nodes import NodeStore
from ar_kernel.config import GpuPolicyError
from ar_kernel.control import Control

REPO = Path(__file__).resolve().parents[1]


@pytest.fixture(autouse=True)
def _no_env_lists(monkeypatch):
    """`conda list` of each env takes seconds; record_envs has its own test."""
    monkeypatch.setattr(cli, "record_envs", lambda cfg: None)


def test_run_refuses_an_existing_run_without_resume(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(cli.KernelConfig, "runs_dir", property(lambda self: tmp_path))
    (tmp_path / "r1" / "config").mkdir(parents=True)
    (tmp_path / "r1" / "config" / "run.json").write_text("{}")
    assert cli.main(["run", "--run-id", "r1", "--max-nodes", "3"]) == 2
    assert "--resume" in capsys.readouterr().err


def test_stop_writes_the_request(tmp_path, monkeypatch):
    monkeypatch.setattr(cli.KernelConfig, "runs_dir", property(lambda self: tmp_path))
    (tmp_path / "r1" / "config").mkdir(parents=True)
    (tmp_path / "r1" / "config" / "run.json").write_text("{}")
    assert cli.main(["stop", "--run-id", "r1"]) == 0
    assert (tmp_path / "r1" / "control" / "stop").exists()


def test_a_new_run_without_max_nodes_creates_nothing(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(cli.KernelConfig, "runs_dir", property(lambda self: tmp_path))
    assert cli.main(["run", "--run-id", "r2"]) == 2
    assert "--max-nodes" in capsys.readouterr().err and not (tmp_path / "r2").exists()


def _existing_run(tmp_path, monkeypatch, num_gpus=4, root="scored", captioner=None):
    monkeypatch.setattr(cli.KernelConfig, "runs_dir", property(lambda self: tmp_path))
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-key")
    monkeypatch.setenv("OPENAI_MODEL", "m")
    run = tmp_path / "r1"
    (run / "config").mkdir(parents=True)
    raw = yaml.safe_load((REPO / "configs" / "kernel.yaml").read_text())
    raw["captioner"]["model"] = captioner or raw["captioner"]["model"]
    judge = {"kind": "local", "model": raw["captioner"]["model"], "url": None}
    (run / "config" / "run.json").write_text(json.dumps(
        {"metric_set": ["m"], "case_ids": ["1"], "versions": {}, "judge": judge}))
    raw["gpus"]["num_gpus"] = num_gpus
    (run / "config" / "kernel.yaml").write_text(yaml.safe_dump(raw))
    Control(run).save_args(max_nodes=1)
    if root is not None:
        conn = open_db(run)
        nodes = NodeStore(conn)
        nodes.create("root", None, 0)
        if root == "scored":
            nodes.record_score("root", 0.78, ["m"], {"m": 0.78})
        elif root != "running":
            nodes.set_status("root", root)
        conn.close()
    return run


class Reached(Exception):
    pass


def test_resume_claims_the_loop_before_its_cleanup(tmp_path, monkeypatch):
    run = _existing_run(tmp_path, monkeypatch)
    seen = []
    monkeypatch.setattr(cli, "check_tools_fit", lambda cfg, gpus: None)

    def cleanup(control):
        seen.append(Control(run).alive_pid())
        raise Reached
    monkeypatch.setattr(cli, "kill_recorded_groups", cleanup)
    with pytest.raises(Reached):
        cli.main(["run", "--run-id", "r1", "--resume"])
    assert seen == [os.getpid()]


def test_resume_chooses_gpus_by_the_runs_frozen_config(tmp_path, monkeypatch):
    _existing_run(tmp_path, monkeypatch, num_gpus=8)     # the live config says 4
    fit = []

    def reached(*args, **kwargs):
        raise Reached
    monkeypatch.setattr(cli, "check_tools_fit", lambda cfg, gpus: fit.append((cfg.get("gpus.num_gpus"), gpus)))
    monkeypatch.setattr(cli, "AgentsRepo", reached)              # the step after the checks
    with pytest.raises(Reached):
        cli.main(["run", "--run-id", "r1", "--resume"])
    assert fit == [(8, list(range(8)))]      # the fit check reads the frozen config too


def test_resume_checks_the_judge_against_the_runs_frozen_config(tmp_path, monkeypatch):
    _existing_run(tmp_path, monkeypatch, captioner="org/other-judge")     # the live config names another
    monkeypatch.delenv("VLM_API_KEY", raising=False)
    monkeypatch.setattr(cli, "check_tools_fit", lambda cfg, gpus: None)

    def reached(*args, **kwargs):
        raise Reached
    monkeypatch.setattr(cli, "AgentsRepo", reached)              # the step after the checks
    with pytest.raises(Reached):
        cli.main(["run", "--run-id", "r1", "--resume"])


def test_a_run_with_cuda_visible_devices_set_creates_nothing(tmp_path, monkeypatch):
    monkeypatch.setattr(cli.KernelConfig, "runs_dir", property(lambda self: tmp_path))
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-key")
    monkeypatch.setenv("OPENAI_MODEL", "m")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0,1,2,3")
    with pytest.raises(GpuPolicyError, match="unset CUDA_VISIBLE_DEVICES"):
        cli.main(["run", "--run-id", "r2", "--max-nodes", "1"])
    assert not (tmp_path / "r2").exists()


def test_a_new_run_without_the_llm_settings_creates_nothing(tmp_path, monkeypatch):
    monkeypatch.setattr(cli.KernelConfig, "runs_dir", property(lambda self: tmp_path))
    monkeypatch.setattr(cli, "load_dotenv", lambda path, env: [])
    monkeypatch.setattr(cli, "check_tools_fit", lambda cfg, gpus: None)
    monkeypatch.setenv("OPENAI_API_KEY", "")
    monkeypatch.setenv("OPENAI_MODEL", "m")
    with pytest.raises(ValueError, match="OPENAI_API_KEY"):
        cli.main(["run", "--run-id", "r2", "--max-nodes", "1"])
    assert not (tmp_path / "r2").exists()


def test_a_resume_without_the_llm_settings_is_refused_before_claiming(tmp_path, monkeypatch):
    run = _existing_run(tmp_path, monkeypatch)
    monkeypatch.setattr(cli, "load_dotenv", lambda path, env: [])
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-key")
    monkeypatch.setenv("OPENAI_MODEL", "")
    with pytest.raises(ValueError, match="OPENAI_MODEL"):
        cli.main(["run", "--run-id", "r1", "--resume"])
    assert Control(run).alive_pid() is None


def test_a_new_run_without_free_gpus_creates_nothing(tmp_path, monkeypatch):
    from ar_kernel import guards
    monkeypatch.setattr(cli.KernelConfig, "runs_dir", property(lambda self: tmp_path))
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-key")
    monkeypatch.setenv("OPENAI_MODEL", "m")
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    monkeypatch.setattr(guards, "gpu_memory_used", lambda: {0: 1, 1: 1, 2: 1, 3: 20000})
    monkeypatch.setattr(cli, "check_tools_fit", lambda cfg, gpus: None)
    with pytest.raises(GpuPolicyError, match="need 4 free GPUs"):
        cli.main(["run", "--run-id", "r2", "--max-nodes", "1"])
    assert not (tmp_path / "r2").exists()


def test_stop_without_a_running_loop_says_so(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(cli.KernelConfig, "runs_dir", property(lambda self: tmp_path))
    (tmp_path / "r1" / "config").mkdir(parents=True)
    (tmp_path / "r1" / "config" / "run.json").write_text("{}")
    assert cli.main(["stop", "--run-id", "r1"]) == 0
    assert "no loop is running" in capsys.readouterr().out


def test_a_new_run_with_an_unreachable_git_remote_creates_nothing(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(cli.KernelConfig, "runs_dir", property(lambda self: tmp_path))
    monkeypatch.setattr(cli, "load_dotenv", lambda path, env: [])
    monkeypatch.setattr(cli, "check_tools_fit", lambda cfg, gpus: None)
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-key")
    monkeypatch.setenv("OPENAI_MODEL", "m")
    missing = tmp_path / "no_such_repo.git"
    assert cli.main(["run", "--run-id", "r2", "--max-nodes", "1", "--git-remote", str(missing)]) == 2
    assert "cannot reach --git-remote" in capsys.readouterr().err and not (tmp_path / "r2").exists()


def test_a_new_run_named_like_a_run_on_its_git_remote_creates_nothing(tmp_path, monkeypatch, capsys):
    import subprocess
    monkeypatch.setattr(cli.KernelConfig, "runs_dir", property(lambda self: tmp_path))
    monkeypatch.setattr(cli, "load_dotenv", lambda path, env: [])
    monkeypatch.setattr(cli, "check_tools_fit", lambda cfg, gpus: None)
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-key")
    monkeypatch.setenv("OPENAI_MODEL", "m")
    remote, work = tmp_path / "remote.git", tmp_path / "work"
    subprocess.run(["git", "init", "--bare", "-q", str(remote)], check=True)
    subprocess.run(["git", "init", "-q", str(work)], check=True)
    subprocess.run(["git", "-C", str(work), "-c", "user.name=x", "-c", "user.email=x", "commit", "-q", "--allow-empty",
                    "-m", "x"], check=True)
    subprocess.run(["git", "-C", str(work), "push", "-q", str(remote), "HEAD:refs/heads/r2/node/root"], check=True)
    assert cli.main(["run", "--run-id", "r2", "--max-nodes", "1", "--git-remote", str(remote)]) == 2
    assert "already has a run named 'r2'" in capsys.readouterr().err and not (tmp_path / "r2").exists()


def test_resume_pushes_to_the_git_remote_the_run_was_started_with(tmp_path, monkeypatch):
    run = _existing_run(tmp_path, monkeypatch)
    Control(run).save_args(git_remote="git@example.com:me/runs.git")
    monkeypatch.setattr(cli, "check_tools_fit", lambda cfg, gpus: None)
    made = []

    class FakeRepo:
        check_remote = staticmethod(lambda url: None)

        def __init__(self, path, **kw):
            made.append(kw)

        def push(self):
            made.append("pushed")
    monkeypatch.setattr(cli, "AgentsRepo", FakeRepo)

    def cleanup(control):
        raise Reached
    monkeypatch.setattr(cli, "kill_recorded_groups", cleanup)
    with pytest.raises(Reached):
        cli.main(["run", "--run-id", "r1", "--resume"])
    assert made[0]["remote"] == "git@example.com:me/runs.git" and made[0]["namespace"] == "r1"
    assert made[1] == "pushed"


def test_resume_refuses_when_the_runs_git_remote_is_unreachable(tmp_path, monkeypatch, capsys):
    run = _existing_run(tmp_path, monkeypatch)
    Control(run).save_args(git_remote=str(tmp_path / "gone.git"))
    assert cli.main(["run", "--run-id", "r1", "--resume"]) == 2
    assert "cannot reach the run's git remote" in capsys.readouterr().err
    assert Control(run).alive_pid() is None


# ---- stop and resume around a kernel that will not exit ----

def _patch_until_drive(monkeypatch, drive):
    monkeypatch.setattr(cli, "check_tools_fit", lambda cfg, gpus: None)
    monkeypatch.setattr(cli, "build_run_kit", lambda *a, **k: SimpleNamespace(budget=None))
    monkeypatch.setattr(cli, "Loop", lambda *a, **k: None)
    monkeypatch.setattr(cli, "drive", drive)
    exits = []

    def exit_process(code):
        exits.append(code)
        raise Reached
    monkeypatch.setattr(cli, "exit_process", exit_process)
    return exits


@pytest.mark.parametrize("outcome,code", [("max_nodes reached", 0), ("graceful stop", 1), ("force stop (SIGTERM)", 1),
                                          ("budget exhausted", 1), ("raise", 1)])
def test_run_always_ends_the_process_after_drive(tmp_path, monkeypatch, outcome, code):
    _existing_run(tmp_path, monkeypatch)

    def drive(*a, **k):
        if outcome == "raise":
            raise RuntimeError("service thread(s) did not stop within the join timeout: ar-tools")
        return outcome
    exits = _patch_until_drive(monkeypatch, drive)
    with pytest.raises(Reached):
        cli.main(["run", "--run-id", "r1", "--resume"])
    assert exits == [code]


def test_resume_clears_partial_downloads_left_in_hf_tmp(tmp_path, monkeypatch):
    run = _existing_run(tmp_path, monkeypatch)
    (run / "hf_tmp" / "6963b829").mkdir(parents=True)
    (run / "hf_tmp" / "6963b829" / "part.mp4").write_bytes(b"x")
    exits = _patch_until_drive(monkeypatch, lambda *a, **k: "max_nodes reached")
    with pytest.raises(Reached):
        cli.main(["run", "--run-id", "r1", "--resume"])
    assert exits == [0] and list((run / "hf_tmp").iterdir()) == []


def _fake_loop(run, on_term):
    """A process holding the run's pid file; on SIGTERM it `exit`s after 1 s, or `ignore`s it."""
    import subprocess
    import sys
    from ar_kernel.subproc import proc_start_time
    handler = {"exit": "lambda *a: (time.sleep(1), sys.exit(0))", "ignore": "signal.SIG_IGN"}[on_term]
    proc = subprocess.Popen([sys.executable, "-c", "import signal, sys, time\n"
                             f"signal.signal(signal.SIGTERM, {handler})\nprint('up', flush=True)\n"
                             "time.sleep(60)\n"], stdout=subprocess.PIPE, text=True)
    assert proc.stdout.readline().strip() == "up"
    (run / "control").mkdir(parents=True, exist_ok=True)
    (run / "control" / "loop.pid").write_text(f"{proc.pid} {proc_start_time(proc.pid)}")
    return proc


def test_force_stop_waits_until_the_process_has_exited(tmp_path, monkeypatch, capsys):
    run = _existing_run(tmp_path, monkeypatch)
    proc = _fake_loop(run, "exit")
    try:
        assert cli.main(["stop", "--run-id", "r1", "--force"]) == 0
        assert proc.poll() is not None                     # gone before stop returned
        assert "stopped" in capsys.readouterr().out
    finally:
        proc.kill()
        proc.wait()


def test_force_stop_says_when_the_process_outlives_the_wait(tmp_path, monkeypatch, capsys):
    run = _existing_run(tmp_path, monkeypatch)
    monkeypatch.setattr(cli, "FORCE_STOP_WAIT_S", 1.0)
    proc = _fake_loop(run, "ignore")
    try:
        assert cli.main(["stop", "--run-id", "r1", "--force"]) == 1
        err = capsys.readouterr().err
        assert f"still running (pid {proc.pid})" in err and "kill -9" in err
    finally:
        proc.kill()
        proc.wait()


def test_a_new_run_whose_tools_do_not_fit_creates_nothing(tmp_path, monkeypatch):
    from ar_kernel.config import GpuPolicyError
    monkeypatch.setattr(cli.KernelConfig, "runs_dir", property(lambda self: tmp_path))
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-key"); monkeypatch.setenv("OPENAI_MODEL", "m")
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)

    def too_small(cfg, gpus):
        raise GpuPolicyError("enabled tools do not fit")
    monkeypatch.setattr(cli, "check_tools_fit", too_small)
    monkeypatch.setattr(cli, "bootstrap_run", lambda *a, **k: pytest.fail("the run was created"))
    with pytest.raises(GpuPolicyError, match="do not fit"):
        cli.main(["run", "--max-nodes", "1"])


def test_a_new_run_named_like_uploads_on_hugging_face_creates_nothing(tmp_path, monkeypatch, capsys):
    import huggingface_hub
    monkeypatch.setattr(cli.KernelConfig, "runs_dir", property(lambda self: tmp_path))
    monkeypatch.setattr(cli, "load_dotenv", lambda path, env: [])
    monkeypatch.setattr(cli, "check_tools_fit", lambda cfg, gpus: None)
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-key")
    monkeypatch.setenv("OPENAI_MODEL", "m")
    monkeypatch.setenv("HFK", "tok")
    hub = SimpleNamespace(whoami=lambda: {"name": "me"},
                          list_datasets=lambda author, search: [SimpleNamespace(id="me/r2-00001"),
                                                                SimpleNamespace(id="me/r2-extra")])
    monkeypatch.setattr(huggingface_hub, "HfApi", lambda token: hub)
    assert cli.main(["run", "--run-id", "r2", "--max-nodes", "1"]) == 2
    assert "already holds uploads of a run named 'r2' (me/r2-00001)" in capsys.readouterr().err
    assert not (tmp_path / "r2").exists()

    def unreachable(author, search):
        raise ConnectionError("hub down")
    hub.list_datasets = unreachable
    with pytest.raises(ConnectionError):                          # the check is never skipped
        cli.main(["run", "--run-id", "r2", "--max-nodes", "1"])
    assert not (tmp_path / "r2").exists()


def test_doctor_with_a_run_id_checks_under_the_runs_frozen_config(tmp_path, monkeypatch):
    _existing_run(tmp_path, monkeypatch, num_gpus=8)     # the live config says 4
    seen = []
    monkeypatch.setattr(cli, "run_checks", lambda cfg: seen.append(cfg.get("gpus.num_gpus")) or [])
    assert cli.main(["doctor", "--run-id", "r1"]) == 0
    assert cli.main(["doctor"]) == 0
    assert seen == [8, 4]
    with pytest.raises(ValueError, match="own frozen config"):
        cli.main(["doctor", "--run-id", "r1", "--config", "configs/h100.yaml"])
    with pytest.raises(cli.RunNotFound):
        cli.main(["doctor", "--run-id", "nope"])


def _tree(run) -> dict:
    return {str(p.relative_to(run)): p.stat().st_mtime_ns for p in run.rglob("*")}


def test_a_refused_start_creates_and_changes_no_file(tmp_path, monkeypatch, capsys):
    run = _existing_run(tmp_path, monkeypatch)
    (run / "control" / "run_args.json").write_text("{}")                # a resume that lost --max-nodes
    before = _tree(run)
    assert cli.main(["run", "--run-id", "r1", "--resume"]) == 2
    assert "--max-nodes" in capsys.readouterr().err and _tree(run) == before
    proc = _fake_loop(run, "exit")                                      # a live loop: said first
    try:
        before = _tree(run)
        assert cli.main(["run", "--run-id", "r1", "--resume", "--max-nodes", "2"]) == 2
        assert f"already running for this run (pid {proc.pid})" in capsys.readouterr().err
    finally:
        proc.kill()
        proc.wait()
    assert _tree(run) == before and not (run / "telemetry").exists()


def test_ar_run_records_where_and_how_it_started(tmp_path, monkeypatch):
    run = _existing_run(tmp_path, monkeypatch)
    _patch_until_drive(monkeypatch, lambda *a, **k: "max_nodes reached")
    with pytest.raises(Reached):
        cli.main(["run", "--run-id", "r1", "--resume"])
    [start] = [r for r in telemetry_records(run) if r["kind"] == "start" and r["name"] == "ar.run"]
    inputs = telemetry_payload(run, start["inputs"])
    assert inputs["cwd"] == os.getcwd() and inputs["gpus"] == [0, 1, 2, 3] and inputs["overlays"] == []
    assert inputs["env"]["OPENAI_API_KEY"] == "<redacted>" and inputs["env"]["OPENAI_MODEL"] == "m"


def test_a_resume_with_code_changes_warns_and_alerts_once_the_writer_opens(tmp_path, monkeypatch, capsys):
    run = _existing_run(tmp_path, monkeypatch)
    monkeypatch.setattr(cli, "code_changes", lambda cfg, versions: ["kernel was at aaaaaaaa, is at bbbbbbbb"])
    _patch_until_drive(monkeypatch, lambda *a, **k: "max_nodes reached")
    with pytest.raises(Reached):
        cli.main(["run", "--run-id", "r1", "--resume"])
    assert "warning: the code differs" in capsys.readouterr().err
    [alert] = [r for r in telemetry_records(run) if r["kind"] == "alert"]
    assert alert["name"] == "run.code_changed" and alert["details"] == {"changes": ["kernel was at aaaaaaaa, is at bbbbbbbb"]}


@pytest.mark.parametrize("reason,status", [("max_nodes reached", "ok"), ("graceful stop", "error")])
def test_ar_run_ends_once_after_the_loop_with_the_exit_code(tmp_path, monkeypatch, reason, status):
    run = _existing_run(tmp_path, monkeypatch)
    _patch_until_drive(monkeypatch, lambda *a, **k: reason)
    with pytest.raises(Reached):
        cli.main(["run", "--run-id", "r1", "--resume"])
    [end] = [r for r in telemetry_records(run) if r["kind"] == "end" and r["name"] == "ar.run"]
    assert end["status"] == status and telemetry_payload(run, end["output"]) == {"exit_code": int(status != "ok")}


def test_a_telemetry_failure_is_never_a_clean_exit(tmp_path, monkeypatch):
    _existing_run(tmp_path, monkeypatch)

    def drive(*a, **k):
        telemetry.writer().failed = True               # as `Writer._fail` leaves it, after the loop's last record
        return "max_nodes reached"
    exits = _patch_until_drive(monkeypatch, drive)
    with pytest.raises(Reached):
        cli.main(["run", "--run-id", "r1", "--resume"])
    assert exits == [1]


def test_an_error_before_the_loop_ends_ar_run_with_it(tmp_path, monkeypatch):
    run = _existing_run(tmp_path, monkeypatch)
    exits = _patch_until_drive(monkeypatch, lambda *a, **k: "max_nodes reached")

    def broken(*a, **k):
        raise RuntimeError("no kit")
    monkeypatch.setattr(cli, "build_run_kit", broken)
    with pytest.raises(RuntimeError, match="no kit"):
        cli.main(["run", "--run-id", "r1", "--resume"])
    [end] = [r for r in telemetry_records(run) if r["kind"] == "end" and r["name"] == "ar.run"]
    assert end["status"] == "error" and telemetry_payload(run, end["error"])["message"] == "no kit" and exits == []


def test_stop_records_an_ar_stop_tree(tmp_path, monkeypatch):
    run = _existing_run(tmp_path, monkeypatch)
    assert cli.main(["stop", "--run-id", "r1"]) == 0
    proc = _fake_loop(run, "exit")
    try:
        assert cli.main(["stop", "--run-id", "r1", "--force"]) == 0
    finally:
        proc.kill()
        proc.wait()
    records = telemetry_records(run)
    starts = [r for r in records if r["kind"] == "start"]
    ends = {r["span"]: r for r in records if r["kind"] == "end"}
    assert [s["name"] for s in starts] == ["ar.stop", "fs.write", "ar.stop", "process.kill", "stop.wait"]
    assert [s["parent"] for s in starts] == [None, starts[0]["span"], None, starts[2]["span"], starts[2]["span"]]
    assert telemetry_payload(run, starts[1]["inputs"])["path"] == str(run / "control" / "stop")
    assert telemetry_payload(run, starts[3]["inputs"]) == {"pid": proc.pid, "why": "ar stop --force"}
    assert telemetry_payload(run, ends[starts[4]["span"]]["output"]) == {"ended": True}
    assert [telemetry_payload(run, ends[s["span"]]["output"]) for s in (starts[0], starts[2])] == [{"exit_code": 0}] * 2


def test_a_failed_push_of_the_agents_repo_is_a_warning_and_an_alert(tmp_path, capsys):
    from ar_kernel import cli, telemetry
    from conftest import telemetry_records
    telemetry.open(tmp_path)
    telemetry.start("ar.run")
    cli._push_failed("git push failed: permission denied (publickey)")
    assert "warning: git push failed" in capsys.readouterr().err
    [alert] = [r for r in telemetry_records(tmp_path) if r["kind"] == "alert"]
    assert (alert["name"], alert["level"]) == ("git.push_failed", "warning") and "publickey" in alert["message"]
