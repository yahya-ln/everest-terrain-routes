import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

import publishing
from publishing import COMMITTED, CONTROL, RollbackFailed, publish, recover_pending_backup

ROOT = Path(__file__).resolve().parent.parent


def test_publish_rolls_back_and_keeps_the_previous_generation(tmp_path):
    out, prev = tmp_path / "out", tmp_path / ".prev"
    out.mkdir()
    (out / "a.txt").write_text("old")
    new = tmp_path / "stage_a.txt"
    new.write_text("new")
    publish({out / "a.txt": new}, {out / "a.txt": "a.txt"}, prev)
    assert (out / "a.txt").read_text() == "new" and (prev / "a.txt").read_text() == "old"


def test_recover_pending_backup_promotes_a_committed_one(tmp_path):
    prev = tmp_path / ".prev"
    pending = tmp_path / ".prev.new"
    (pending / CONTROL).mkdir(parents=True)
    (pending / CONTROL / COMMITTED).write_text("committed\n")
    (pending / "a.txt").write_text("replaced")
    recover_pending_backup(prev, {tmp_path / "out" / "a.txt": "a.txt"})
    assert (prev / "a.txt").read_text() == "replaced" and not pending.exists()
    assert not (prev / CONTROL).exists()                     # publish's records never reach previous


def test_publish_failure_restores_old_files(tmp_path):
    out, prev = tmp_path / "out", tmp_path / ".prev"
    out.mkdir()
    (out / "a.txt").write_text("old")
    new = tmp_path / "stage_a.txt"
    new.write_text("new")
    missing = tmp_path / "no_such_stage.txt"
    with pytest.raises(OSError):
        publish({out / "a.txt": new, out / "b.txt": missing},
                {out / "a.txt": "a.txt"}, prev)
    assert (out / "a.txt").read_text() == "old" and not (out / "b.txt").exists()
    assert not prev.exists() and not (tmp_path / ".prev.new").exists()
    assert issubclass(RollbackFailed, RuntimeError)


# ---- a publish killed part-way (a real hard kill: os._exit in a child process) ----------------

def _three_generations(tmp_path, new_names=("a.txt", "b.txt")):
    """Live a, b = "old"; previous a, b = "older"; staged new_names = "new". Returns
    (staged, owned, prev, out)."""
    out, prev, stage = tmp_path / "out", tmp_path / ".prev", tmp_path / "stage"
    for d in (out, prev, stage):
        d.mkdir()
    for n in ("a.txt", "b.txt"):
        (out / n).write_text("old")
        (prev / n).write_text("older")
    for n in new_names:
        (stage / n).write_text("new")
    owned = {out / n: n for n in ("a.txt", "b.txt", "c.txt")}
    staged = {out / n: stage / n for n in new_names}
    return staged, owned, prev, out


def _publish_killed_at(staged, owned, prev, n):
    """Run publish in a child process that is killed (os._exit, no cleanup of any kind) just
    before its n-th os.replace. Returns the child's exit code."""
    code = textwrap.dedent(f"""
        import os, sys
        from pathlib import Path
        sys.path.insert(0, {str(ROOT)!r})
        import publishing
        real, count = os.replace, [0]
        def replace(src, dst):
            count[0] += 1
            if count[0] == {n}:
                os._exit(9)
            return real(src, dst)
        os.replace = replace
        staged = {{Path(k): Path(v) for k, v in {[(str(k), str(v)) for k, v in staged.items()]!r}}}
        owned = {{Path(k): v for k, v in {[(str(k), v) for k, v in owned.items()]!r}}}
        publishing.publish(staged, owned, Path({str(prev)!r}))
        os._exit(0)
    """)
    return subprocess.run([sys.executable, "-c", code], capture_output=True, text=True).returncode


def _files(d):
    return {p.relative_to(d).as_posix(): p.read_text() for p in Path(d).rglob("*") if p.is_file()}


def test_a_publish_killed_after_its_first_backup_move_is_undone(tmp_path):
    staged, owned, prev, out = _three_generations(tmp_path)
    assert _publish_killed_at(staged, owned, prev, 2) == 9           # a moved out, b still live
    pending = tmp_path / ".prev.new"
    assert _files(pending) == {"a.txt": "old"} and _files(out) == {"b.txt": "old"}
    recover_pending_backup(prev, owned)
    assert _files(out) == {"a.txt": "old", "b.txt": "old"}            # the old run is back, whole
    assert _files(prev) == {"a.txt": "older", "b.txt": "older"}       # the last backup is untouched
    assert not pending.exists()


def test_a_publish_killed_during_installation_is_undone(tmp_path):
    # c is a new output with no old file: installed first, then the kill comes before a
    staged, owned, prev, out = _three_generations(tmp_path, ("c.txt", "a.txt", "b.txt"))
    assert _publish_killed_at(staged, owned, prev, 4) == 9            # a, b backed up; c in place
    assert _files(out) == {"c.txt": "new"}
    recover_pending_backup(prev, owned)
    assert _files(out) == {"a.txt": "old", "b.txt": "old"}            # c removed, a and b restored
    assert _files(prev) == {"a.txt": "older", "b.txt": "older"}
    assert not (tmp_path / ".prev.new").exists()


def test_a_publish_killed_after_its_commit_is_finished(tmp_path):
    staged, owned, prev, out = _three_generations(tmp_path)
    assert _publish_killed_at(staged, owned, prev, 5) == 9            # killed at the rotation
    assert (tmp_path / ".prev.new" / CONTROL / COMMITTED).is_file()
    recover_pending_backup(prev, owned)
    assert _files(out) == {"a.txt": "new", "b.txt": "new"}            # the new run stays live
    assert _files(prev) == {"a.txt": "old", "b.txt": "old"}           # and the run it replaced is kept
    assert not (tmp_path / ".prev.new").exists()


def test_the_next_publish_after_a_kill_keeps_a_complete_backup(tmp_path):
    """The review's sequence: killed after the first backup move, then a clean publish."""
    staged, owned, prev, out = _three_generations(tmp_path)
    assert _publish_killed_at(staged, owned, prev, 2) == 9
    publish(staged, owned, prev)                                      # recovers first, then publishes
    assert _files(out) == {"a.txt": "new", "b.txt": "new"}
    assert _files(prev) == {"a.txt": "old", "b.txt": "old"}           # both replaced files, not one


def test_an_unmappable_pending_file_is_left_for_inspection(tmp_path):
    prev, pending = tmp_path / ".prev", tmp_path / ".prev.new"
    pending.mkdir()
    (pending / "stray.txt").write_text("?")
    with pytest.raises(RuntimeError, match="stray.txt"):
        recover_pending_backup(prev, {tmp_path / "a.txt": "a.txt"})
    assert (pending / "stray.txt").exists()


def test_a_broken_output_stream_after_the_commit_does_not_fail_the_publish(tmp_path, monkeypatch):
    out, prev = tmp_path / "out", tmp_path / ".prev"
    out.mkdir()
    (out / "a.txt").write_text("old")
    new = tmp_path / "stage_a.txt"
    new.write_text("new")

    def broken(*a, **k):
        raise BrokenPipeError("stdout closed")
    monkeypatch.setattr(publishing, "print", broken, raising=False)
    publish({out / "a.txt": new}, {out / "a.txt": "a.txt"}, prev)     # no exception
    assert (out / "a.txt").read_text() == "new" and (prev / "a.txt").read_text() == "old"
    assert not (tmp_path / ".prev.new").exists()
