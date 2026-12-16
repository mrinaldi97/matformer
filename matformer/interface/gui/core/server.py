"""Server version inspection and code synchronization (pure Python, zero toolkit imports)."""
from __future__ import annotations

import os

from matformer.interface.server.fleet import build_sync_steps
from matformer.interface.commands.sysinfo import repo_version_info
from .page import handler


def compare_versions(local: dict, remote: dict | None) -> tuple[bool, str, list[dict]]:
    """Compare local and remote repo_version_info dicts -> (mismatch, banner_text, table_rows)."""
    loc_short = local.get("short_commit") or "unknown"
    loc_branch = local.get("branch") or "unknown"
    loc_dirty = " (dirty)" if local.get("dirty") else ""
    if not isinstance(remote, dict):
        rows = [
            {"property": "local", "value": f"{loc_short} [{loc_branch}]{loc_dirty}"},
            {"property": "server", "value": "unknown (server offline or predates sys.version)"},
        ]
        return True, "Warning: server did not report a version (sync & restart server).", rows

    rem_short = remote.get("short_commit") or "unknown"
    rem_branch = remote.get("branch") or "unknown"
    rem_dirty = " (dirty)" if remote.get("dirty") else ""
    loc_commit = local.get("commit")
    rem_commit = remote.get("commit")
    commit_diff = bool(loc_commit and rem_commit and loc_commit != rem_commit)
    dirty_diff = bool(local.get("dirty")) and (remote.get("host") != os.uname().nodename if hasattr(os, "uname") else False)
    mismatch = commit_diff or dirty_diff

    rows = [
        {"property": "local commit", "value": f"{loc_short} [{loc_branch}]{loc_dirty}"},
        {"property": "server commit", "value": f"{rem_short} [{rem_branch}]{rem_dirty}"},
        {"property": "status", "value": "MISMATCH — sync recommended" if mismatch else "up to date"},
    ]
    if remote.get("host"):
        rows.append({"property": "server host", "value": str(remote["host"])})
    if remote.get("python"):
        rows.append({"property": "server python", "value": str(remote["python"])})

    if commit_diff:
        banner = f"⚠ Version mismatch: local {loc_short} ({loc_branch}) ≠ server {rem_short} ({rem_branch}). Sync Matformer and restart the server."
    elif dirty_diff:
        banner = f"⚠ Local repo has uncommitted changes on {loc_short}; sync Matformer if the remote server needs them."
    else:
        banner = ""
    return mismatch, banner, rows


def server_version_rows(page) -> list[dict]:
    return list(page.data.get("version_rows") or [])


@handler("server_check_version")
def server_check_version(app, page, ctx):
    """Compare local git commit with the connected server's sys.version response."""
    local = repo_version_info()
    res = (ctx or {}).get("result")
    remote = res if isinstance(res, dict) and not res.get("error") else None
    _mismatch, banner_text, rows = compare_versions(local, remote)
    page.data["version_rows"] = rows
    banner = page.refs.get("version_banner")
    if banner is not None:
        page.renderer.set_text(banner, banner_text)
    tbl = page.refs.get("version_table")
    if tbl is not None and hasattr(tbl, "refresh"):
        tbl.refresh()


@handler("server_sync_matformer")
def server_sync_matformer(app, page, ctx):
    """Sync local Matformer code to the active remote server (rsync or git pull) and optionally restart it."""
    step = (ctx or {}).get("step") or {}
    method = str(step.get("method") or "rsync").strip().lower()
    sname = getattr(app, "server_name", "")
    spec = next((s for s in (getattr(app, "server_specs", None) or []) if s.get("name") == sname), None)
    if not spec or not spec.get("ssh"):
        return app.toast(f"'{sname}' is not an SSH server (nothing to sync remotely).", error=True)
    try:
        steps = build_sync_steps(spec, method=method)
    except Exception as exc:
        return app.renderer.show_error(app, "Cannot sync Matformer", str(exc))

    def _finished(ok: bool, err: str):
        if not ok:
            app.toast(f"sync failed: {err}", error=True)
            return
        app.toast(f"synced Matformer to {sname} ({method})")
        if app.renderer.confirm(app, f"Sync to '{sname}' finished. Restart '{sname}' now to load the updated code?", page.view):
            if hasattr(app, "do_restart_server"):
                app.do_restart_server()
        elif hasattr(page, "fetch"):
            page.fetch(["version"])

    label = "git pull" if method == "git" else "rsync"
    app.renderer.run_remote_commands(app, f"Sync Matformer ({label}) — {sname}", steps, on_finish=_finished)
