"""Training page data: the config list, the overrides and a summary line. Only shapes page data;
the queueing itself is declared in train.toml and sent straight to the server."""
from .page import handler


def configs(page):
    page.data.setdefault("configs", [])
    page.data.setdefault("overrides", [])
    page.data.setdefault("options", {})
    page.data.setdefault("sweep", None)
    page.data.setdefault("sweep_runs", 0)
    page.data.setdefault("project", "gui")
    return page.data


def config_rows(page):
    return [{"config": path} for path in (configs(page).get("configs") or [])]


def override_rows(page):
    return [{"override": one} for one in (configs(page).get("overrides") or [])]


def summary(page):
    data = configs(page)
    parts = ([f"{len(data['configs'])} configs"] if data["configs"] else []) \
        + [f"{len(data['overrides'])} overrides"]
    if data["options"].get("checkpoint"):
        ckpt = str(data["options"]["checkpoint"])
        parts.append(f"ckpt: {ckpt.rsplit('/', 1)[-1]}")
    if data["sweep_runs"] > 1:
        parts.append(f"sweep: {data['sweep_runs']} runs")
    if data["sweep"]:
        parts.append(f"selected: {data['sweep']}")
    return "   ·   ".join(parts)


@handler("train_queued")
def train_queued(app, page, ctx):
    res = (ctx or {}).get("result")
    if not isinstance(res, dict):
        return
    if res.get("blocked_by_session"):
        msg = res.get("warning") or (
            "Training is queued because a live model session holds the GPU. "
            "Unload the live model when you want training to start."
        )
        app.renderer.show_warning(app, "Training waiting on live session", msg)