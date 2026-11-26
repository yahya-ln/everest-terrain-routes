"""Staged publishing shared by the pipeline phases (moved from phase3_route.py).

Files are published as one unit: the owned outputs currently in place are
moved into a pending backup, the staged files are moved in, and any failure
puts the previous run back. The previous generation is kept in `previous_dir`.

The pending backup (`previous_dir` + ".new") records how far a publish got, in
its CONTROL subfolder, so that a run killed at any point can be finished or
undone by the next one (recover_pending_backup):

  no CONTROL/TARGETS    the old files were still being moved out: nothing new is live
  CONTROL/TARGETS       the staged files were being moved in (one target per line)
  CONTROL/COMMITTED     every staged file was in place: the new run is published

CONTROL never reaches `previous_dir`: it is removed when the backup is rotated.
"""

import os
import shutil

CONTROL = ".publish"                       # inside the pending backup: publish's own records
TARGETS = "TARGETS"
COMMITTED = "COMMITTED"


class RollbackFailed(RuntimeError):
    """Publishing failed and putting the previous run back failed too."""


def _pending_backup(previous_dir):
    return previous_dir.with_name(previous_dir.name + ".new")


def _write_record(path, text):
    """Write a small record file and force it to disk before going on."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(text)
        fh.flush()
        os.fsync(fh.fileno())


def safe_print(msg):
    """Print a progress message; a broken or closed output stream must not turn a finished
    step into a failure (used after the commit point)."""
    try:
        print(msg, flush=True)
    except Exception:                       # noqa: BLE001 - BrokenPipeError, ValueError on a closed stream, ...
        pass


def _rotate(pending, previous_dir):
    """The committed pending backup becomes previous_dir (its CONTROL records dropped)."""
    shutil.rmtree(previous_dir, ignore_errors=True)
    os.replace(pending, previous_dir)
    shutil.rmtree(previous_dir / CONTROL, ignore_errors=True)


def _roll_back(pending, owned):
    """Undo an uncommitted publish from its pending backup: every backed-up file goes back to its
    published path, and every target the publish had started installing that had no old file
    is removed. Raises RuntimeError, leaving pending in place, if a backed-up file belongs to no
    owned output (it cannot be put back)."""
    by_rel = {str(r).replace("\\", "/"): target for target, r in owned.items()}
    backups = {}
    for p in pending.rglob("*"):
        if p.is_file() and CONTROL not in p.relative_to(pending).parts:
            r = p.relative_to(pending).as_posix()
            if r not in by_rel:
                raise RuntimeError(f"the pending backup {pending} holds {r}, which no owned output "
                                   f"maps to: left in place for inspection")
            backups[by_rel[r]] = p
    targets_file = pending / CONTROL / TARGETS
    installing = []
    if targets_file.is_file():
        installing = [type(pending)(t) for t in targets_file.read_text(encoding="utf-8").splitlines() if t]
    for target, backup in backups.items():
        target.parent.mkdir(parents=True, exist_ok=True)
        os.replace(backup, target)
    for target in installing:
        if target not in backups:
            target.unlink(missing_ok=True)


def recover_pending_backup(previous_dir, owned, rel=lambda p: p):
    """Finish or undo a publish that an earlier run left unfinished (a pending backup exists).

    Committed (CONTROL/COMMITTED present): the new run is live, so the backup becomes
    previous_dir, as the interrupted run would have done. Not committed: the publish never
    finished, so the old files go back to their published paths, any new file it had put in
    place without an old one is removed, previous_dir is left untouched, and the pending backup
    is deleted. `owned` is the publisher's {published path: path in a generation}."""
    pending = _pending_backup(previous_dir)
    if not pending.exists():
        return
    if (pending / CONTROL / COMMITTED).is_file():
        _rotate(pending, previous_dir)
        safe_print(f"recovered the pending backup {rel(pending)} as {rel(previous_dir)}")
        return
    _roll_back(pending, owned)
    shutil.rmtree(pending)
    safe_print(f"an earlier publish was interrupted before it committed: its old files are back in "
         f"place, {rel(previous_dir)} is unchanged and {rel(pending)} is removed")


def publish(staged, owned, previous_dir, rel=lambda p: p):
    """Move a complete staged run into place as one unit.

    `staged` maps each published path to its staged file. `owned` maps every
    published path this pipeline owns to its path relative to a generation
    directory. Every owned output currently published is first moved into a
    pending backup, then the staged files are moved in (os.replace: same
    volume, no copying). If any of those moves fails, the new files are
    removed and the previous ones put back, so the folders hold either the
    whole old run or the whole new one.

    Commit point: CONTROL/COMMITTED written, after the last staged file is in
    place. After it the new run is published whatever happens; the pending
    backup then becomes previous_dir. If that rotation fails, a warning says
    where the replaced run is, and the next publish recovers it first
    (recover_pending_backup). Before it, a run killed at any point is undone
    by the next one. Messages after the commit point cannot raise."""
    recover_pending_backup(previous_dir, owned, rel)
    pending = _pending_backup(previous_dir)
    moved, placed = [], []
    try:
        for target, r in owned.items():
            if target.is_file():
                backup = pending / r
                backup.parent.mkdir(parents=True, exist_ok=True)
                os.replace(target, backup)
                moved.append((target, backup))
        _write_record(pending / CONTROL / TARGETS, "".join(f"{t}\n" for t in staged))
        for target, src in staged.items():
            target.parent.mkdir(parents=True, exist_ok=True)
            os.replace(src, target)
            placed.append(target)
        _write_record(pending / CONTROL / COMMITTED, "committed\n")
    except BaseException as err:
        try:
            for target in placed:
                target.unlink(missing_ok=True)
            for target, backup in reversed(moved):
                os.replace(backup, target)
        except OSError as e:
            raise RollbackFailed(
                f"publishing failed ({err!r}) and restoring the previous run failed too ({e}): "
                f"the outputs may be incomplete; the previous run's unrestored files are in "
                f"{rel(pending)}, and the next run puts them back first") from err
        shutil.rmtree(pending, ignore_errors=True)
        print("publishing failed: the previous outputs were restored")
        raise
    # ---- committed: the new run is live; nothing below may raise ----
    for target in placed:
        safe_print(f"published {rel(target)}")
    try:
        _rotate(pending, previous_dir)
        safe_print(f"previous run kept in {rel(previous_dir)}")
    except OSError as e:
        safe_print(f"WARNING: the new run is published, but keeping the previous run failed ({e}); "
             f"it is in {rel(pending)} and the next run will recover it")
