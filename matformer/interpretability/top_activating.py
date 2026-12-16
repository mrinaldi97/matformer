from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Callable, Optional, Sequence

import torch

from matformer import vectors as V
from matformer.matformer_registry import registry
from matformer.utils import matformer_assets
from matformer.vectors import analysis as A


def _load_sae_from_path(sae_path: str):
    from matformer.interpretability.sae.load_pretrained import SAECheckpointHolder

    raw = str(sae_path).strip()
    if raw.startswith("sae://"):
        raw = raw[6:]
    else:
        raw = os.path.expanduser(matformer_assets.expand(raw))
    holder = SAECheckpointHolder(raw, map_location="cpu")
    entry = holder.get_plugins()[0]
    kind = entry["type"]
    cfg_cls = registry.get_definition("plugin", kind)
    cfg = cfg_cls.from_dict(entry["config"])
    sae = registry.create("plugin", kind, config=cfg, model_config=None, cache=None)
    sae.load_state_dict(entry["state_dict"], strict=False)
    sae.eval()
    return sae


def _find_mounted_sae(model: Any, socket: Optional[str] = None):
    from matformer.interpretability.sae.sparse_autoencoders import SparseAutoEncoder

    if hasattr(model, "find_plugin"):
        if socket:
            matched = model.find_plugin(cls=SparseAutoEncoder, id_or_socket=socket, as_list=True)
            if matched:
                return matched[0]
        saes = model.find_plugin(cls=SparseAutoEncoder, as_list=True)
        return saes[0] if saes else None
    saes = [p for p in (getattr(model, "plugins", None) or {}).values() if isinstance(p, SparseAutoEncoder)]
    if not saes:
        return None
    if socket:
        for sae in saes:
            if getattr(getattr(sae, "socket", None), "address", None) == socket:
                return sae
    return saes[0]


def _resolve_scorer(
    *,
    channel: Optional[int] = None,
    direction: Any = None,
    vector_store: Any = None,
    vector_name: Optional[str] = None,
    sae: Any = None,
    sae_path: Optional[str] = None,
    latent: Optional[int] = None,
    model: Any = None,
    socket: Optional[str] = None,
    normalize_direction: bool = True,
) -> tuple[Callable[[torch.Tensor], torch.Tensor], str]:
    if latent is not None:
        lat_idx = int(latent)
        sae_obj = sae
        if sae_obj is None and sae_path:
            sae_obj = _load_sae_from_path(sae_path)
        if sae_obj is None and model is not None:
            sae_obj = _find_mounted_sae(model, socket=socket)
        if sae_obj is None:
            raise ValueError("latent scoring requires 'sae', 'sae_path', or a mounted SAE on the loaded model")
        if not (0 <= lat_idx < int(sae_obj.d_sae)):
            raise IndexError(f"SAE latent {lat_idx} out of range [0, {sae_obj.d_sae})")
        sae_device = sae_obj.W_enc.device
        sae_dtype = sae_obj.compute_dtype

        def _score_sae(mat: torch.Tensor) -> torch.Tensor:
            with torch.no_grad():
                x = mat.to(device=sae_device, dtype=sae_dtype)
                acts, _ = sae_obj.encode(x)
                if acts.is_sparse:
                    acts = acts.to_dense()
                return acts[..., lat_idx].detach().float().cpu()

        return _score_sae, f"sae:{lat_idx}"

    if direction is not None or vector_name:
        if direction is not None:
            vec = torch.as_tensor(direction, dtype=torch.float32).flatten()
            desc = f"direction(dim={vec.numel()})"
        else:
            if vector_store is None:
                raise ValueError("vector_name requires vector_store")
            spec = {"filename": str(vector_store), "readonly": True} if isinstance(vector_store, (str, Path)) else {**dict(vector_store), "readonly": True}
            physical = V.store(spec)
            rec = V.find(physical, str(vector_name))
            if rec is None:
                raise KeyError(f"vector '{vector_name}' not found in store")
            vec = V.vector_of(physical, rec).detach().float().flatten()
            desc = f"vector:{vector_name}"
        if vec.numel() == 0:
            raise ValueError("direction vector is empty")
        if normalize_direction:
            vec = vec / vec.norm().clamp_min(1e-12)

        def _score_dir(mat: torch.Tensor) -> torch.Tensor:
            if mat.shape[-1] != vec.numel():
                raise ValueError(f"dimension mismatch: activations have dim {mat.shape[-1]}, direction has {vec.numel()}")
            return (mat.float() @ vec).detach().cpu()

        return _score_dir, desc

    if channel is not None:
        ch_idx = int(channel)

        def _score_ch(mat: torch.Tensor) -> torch.Tensor:
            if not (0 <= ch_idx < mat.shape[-1]):
                raise IndexError(f"channel {ch_idx} out of range [0, {mat.shape[-1]})")
            return mat[..., ch_idx].detach().float().cpu()

        return _score_ch, f"channel:{ch_idx}"

    raise ValueError("top_activating needs one of: channel, direction, (vector_store + vector_name), or latent")


def _sequence_score(token_scores: torch.Tensor, score_mode: str) -> tuple[float, int]:
    if token_scores.numel() == 0:
        return 0.0, 0
    if score_mode == "max":
        pos = int(token_scores.argmax().item())
        return float(token_scores[pos].item()), pos
    if score_mode == "mean":
        pos = int(token_scores.argmax().item())
        return float(token_scores.mean().item()), pos
    if score_mode == "abs_max":
        pos = int(token_scores.abs().argmax().item())
        return float(token_scores[pos].abs().item()), pos
    if score_mode == "last":
        pos = int(token_scores.numel() - 1)
        return float(token_scores[pos].item()), pos
    raise ValueError(f"unknown score_mode '{score_mode}' (max, mean, abs_max, last)")


def _finalize_results(
    entries: list[dict[str, Any]],
    *,
    address: str,
    target_desc: str,
    score_mode: str,
    k: int,
    bottom_k: int,
) -> dict[str, Any]:
    scanned = len(entries)
    if scanned == 0:
        return {
            "address": address,
            "target_desc": target_desc,
            "score_mode": score_mode,
            "scanned": 0,
            "top": [],
            "bottom": [],
            "stats": {"mean": 0.0, "std": 0.0, "p95": 0.0, "p99": 0.0, "max": 0.0},
        }
    scores_t = torch.tensor([e["score"] for e in entries], dtype=torch.float32)
    q95, q99 = torch.quantile(scores_t, torch.tensor([0.95, 0.99], dtype=torch.float32)).tolist()
    stats = {
        "mean": float(scores_t.mean().item()),
        "std": float(scores_t.std().item()) if scanned > 1 else 0.0,
        "p95": float(q95),
        "p99": float(q99),
        "max": float(scores_t.max().item()),
        "min": float(scores_t.min().item()),
    }
    ordered_desc = sorted(entries, key=lambda r: r["score"], reverse=True)
    top_n = max(1, int(k or 20))
    top_rows = [{"rank": idx + 1, **row} for idx, row in enumerate(ordered_desc[:top_n])]
    bot_n = max(0, int(bottom_k or 0))
    bottom_rows = (
        [{"rank": idx + 1, **row} for idx, row in enumerate(reversed(ordered_desc[-bot_n:]))]
        if bot_n > 0 else []
    )
    return {
        "address": address,
        "target_desc": target_desc,
        "score_mode": score_mode,
        "scanned": scanned,
        "top": top_rows,
        "bottom": bottom_rows,
        "stats": stats,
    }


def _open_store_arg(store: Any, databank: str):
    if not isinstance(store, (str, Path, dict)):
        return store, False
    spec = {"filename": str(store)} if isinstance(store, (str, Path)) else dict(store)
    target = os.path.abspath(os.path.expanduser(matformer_assets.expand(str(spec.get("filename") or spec.get("path")))))
    be = str(spec.get("backend") or ("duckdb" if target.lower().endswith(".duckdb") else "lmdb")).lower()
    avail = V.list_databanks(target, backend=be)
    chosen = spec.get("databank") or databank
    if not chosen or (chosen == "default" and avail and "default" not in avail):
        chosen = "activations" if "activations" in avail else (avail[0] if avail else "default")
    return V.store({"filename": target, "backend": be, "databank": chosen, "readonly": True}), True


def top_activating_from_store(
    store: Any,
    address: str,
    *,
    channel: Optional[int] = None,
    direction: Any = None,
    vector_store: Any = None,
    vector_name: Optional[str] = None,
    sae: Any = None,
    sae_path: Optional[str] = None,
    latent: Optional[int] = None,
    k: int = 20,
    bottom_k: int = 0,
    score_mode: str = "max",
    databank: str = "default",
    label_filter: Any = None,
    search: str = "",
    limit_scan: Optional[int] = None,
) -> dict[str, Any]:
    eff_mode = str(score_mode or "max").strip().lower()
    if eff_mode not in ("max", "mean", "abs_max", "last"):
        raise ValueError(f"unknown score_mode '{eff_mode}' (max, mean, abs_max, last)")

    scorer, target_desc = _resolve_scorer(
        channel=channel,
        direction=direction,
        vector_store=vector_store,
        vector_name=vector_name,
        sae=sae,
        sae_path=sae_path,
        latent=latent,
    )

    store_obj, owned = _open_store_arg(store, databank)
    try:
        if not owned and databank and databank != "default" and getattr(store_obj, "databank", None) != databank:
            if databank in (store_obj.list_databank() or []):
                store_obj.switch_databank(databank)

        total = len(store_obj)
        cap = min(total, int(limit_scan)) if (limit_scan is not None and int(limit_scan) > 0) else total
        lf = A._parse_label_filter(label_filter, "label")
        needle = str(search or "").strip().lower()

        entries: list[dict[str, Any]] = []
        for start in range(0, cap, 128):
            chunk = list(range(start, min(start + 128, cap)))
            raw_metas = store_obj.metadata(chunk) if hasattr(store_obj, "metadata") else [None] * len(chunk)
            keep_positions: list[int] = []
            keep_ids: list[int] = []
            keep_metas: list[dict[str, Any]] = []
            keep_texts: list[str] = []
            for pos, (sid, raw_m) in enumerate(zip(chunk, raw_metas)):
                fm = A._flatten_meta(raw_m)
                txt = A._extract_text(fm)
                if lf and not all(A._matches_pattern(fm.get(col), pat) for col, pat in lf.items()):
                    continue
                if needle and needle not in txt.lower():
                    continue
                keep_positions.append(pos)
                keep_ids.append(sid)
                keep_metas.append(fm)
                keep_texts.append(txt)
            if not keep_ids:
                continue

            batch = store_obj.fetch(address, keep_ids)
            tensor = batch.tensor if hasattr(batch, "tensor") else batch
            mask = getattr(batch, "padding_mask", None)
            cu = getattr(batch, "cu_seqlens", None)
            flat = tensor.detach().cpu().float()
            pmask = mask.detach().cpu().bool() if mask is not None else None

            if pmask is not None:
                rows = [flat[i][~pmask[i]] for i in range(flat.shape[0])]
            elif cu is not None:
                cu_l = cu.tolist()
                rows = [flat[cu_l[i]:cu_l[i + 1]] for i in range(len(cu_l) - 1)]
            elif flat.ndim == 3:
                rows = [flat[i] for i in range(flat.shape[0])]
            elif flat.ndim == 2:
                rows = [flat[i].unsqueeze(0) for i in range(flat.shape[0])]
            else:
                rows = [flat.unsqueeze(0)]

            for sid, row, fm, txt in zip(keep_ids, rows, keep_metas, keep_texts):
                if row.numel() == 0:
                    continue
                t_scores = scorer(row).reshape(-1)
                score, peak_pos = _sequence_score(t_scores, eff_mode)
                raw_toks = fm.get("tokens")
                tok_list = [str(t) for t in raw_toks] if isinstance(raw_toks, (list, tuple)) else []
                peak_tok = tok_list[peak_pos] if 0 <= peak_pos < len(tok_list) else ""
                lbl = A._label_value(fm, "label")
                entries.append({
                    "id": sid,
                    "score": score,
                    "mean_score": float(t_scores.mean().item()),
                    "peak_pos": peak_pos,
                    "peak_token": peak_tok,
                    "label": lbl,
                    "text": txt,
                    "tokens": tok_list,
                    "token_scores": [float(v) for v in t_scores.tolist()],
                })
    finally:
        if owned:
            V.close_store(store_obj)

    return _finalize_results(
        entries,
        address=address,
        target_desc=target_desc,
        score_mode=eff_mode,
        k=k,
        bottom_k=bottom_k,
    )


def _decode_batch_tokens(tokenizer: Any, batch: Any, n_rows: int) -> list[list[str]]:
    if tokenizer is None:
        return [[] for _ in range(n_rows)]
    decode = getattr(tokenizer, "decode", None)
    if not callable(decode):
        return [[] for _ in range(n_rows)]
    try:
        padded = batch.pad() if hasattr(batch, "pad") else batch
        tids = padded.tensor.detach().cpu()
        pmask = getattr(padded, "padding_mask", None)
        pmask_cpu = pmask.detach().cpu().bool() if pmask is not None else None
    except Exception:
        return [[] for _ in range(n_rows)]
    out: list[list[str]] = []
    for i in range(min(n_rows, tids.shape[0])):
        seq = tids[i][~pmask_cpu[i]].tolist() if pmask_cpu is not None else tids[i].tolist()
        toks: list[str] = []
        for tid in seq:
            try:
                piece = decode([int(tid)])
                toks.append(piece[0] if isinstance(piece, list) else str(piece))
            except Exception:
                toks.append("")
        out.append(toks)
    while len(out) < n_rows:
        out.append([])
    return out


def top_activating_from_texts(
    session: Any,
    texts: Sequence[str],
    socket: str,
    *,
    channel: Optional[int] = None,
    direction: Any = None,
    vector_store: Any = None,
    vector_name: Optional[str] = None,
    sae: Any = None,
    sae_path: Optional[str] = None,
    latent: Optional[int] = None,
    k: int = 20,
    bottom_k: int = 0,
    score_mode: str = "max",
    batch_size: int = 32,
    labels: Optional[Sequence[Any]] = None,
) -> dict[str, Any]:
    eff_mode = str(score_mode or "max").strip().lower()
    if eff_mode not in ("max", "mean", "abs_max", "last"):
        raise ValueError(f"unknown score_mode '{eff_mode}' (max, mean, abs_max, last)")
    text_list = [texts] if isinstance(texts, str) else [str(t) for t in (texts or [])]
    if not text_list:
        raise ValueError("top_activating_from_texts needs at least one text")
    if not socket:
        raise ValueError("top_activating_from_texts needs a socket address")

    model = session.model
    cache = getattr(model, "cache", None)
    if cache is None:
        raise RuntimeError("loaded model has no activation cache")
    scorer, target_desc = _resolve_scorer(
        channel=channel,
        direction=direction,
        vector_store=vector_store,
        vector_name=vector_name,
        sae=sae,
        sae_path=sae_path,
        latent=latent,
        model=model,
        socket=socket,
    )

    temporary = None
    mounted = [
        plug for plug in (getattr(model, "plugins", None) or {}).values()
        if getattr(plug, "kind", "") == "activation_cache"
        and getattr(getattr(plug, "socket", None), "address", None) == socket
    ]
    if not mounted and hasattr(model, "attach"):
        definition = registry.get_definition("plugin", "activation_cache")
        cfg = definition(**{}) if isinstance(definition, type) else definition
        temporary = model.attach(socket, cfg, name="top_activating_cache")

    tok = getattr(session, "tokenizer", None) or getattr(model, "tokenizer", None)
    label_list = list(labels) if labels is not None else [None] * len(text_list)
    entries: list[dict[str, Any]] = []
    step = max(1, int(batch_size or 32))
    try:
        for start in range(0, len(text_list), step):
            chunk = text_list[start:start + step]
            batch = session.batch(chunk)
            batch_tokens = _decode_batch_tokens(tok, batch, len(chunk))
            cache.storage.setdefault("activation_cache", {}).clear()
            with torch.no_grad():
                model(batch)
            captured = (cache.storage.get("activation_cache") or {}).get(socket)
            if isinstance(captured, list) and captured:
                captured = captured[-1]
            if captured is None:
                raise RuntimeError(f"socket '{socket}' produced no activation cache entry")
            tensor = captured.tensor if hasattr(captured, "tensor") else captured
            mask = getattr(captured, "padding_mask", None)
            cu = getattr(captured, "cu_seqlens", None)
            flat = tensor.detach().cpu().float()
            pmask = mask.detach().cpu().bool() if mask is not None else None

            if pmask is not None:
                rows = [flat[i][~pmask[i]] for i in range(flat.shape[0])]
            elif cu is not None:
                cu_l = cu.tolist()
                rows = [flat[cu_l[i]:cu_l[i + 1]] for i in range(len(cu_l) - 1)]
            elif flat.ndim == 3:
                rows = [flat[i] for i in range(flat.shape[0])]
            else:
                rows = [flat]

            for offset, (row, txt, toks) in enumerate(zip(rows, chunk, batch_tokens)):
                idx = start + offset
                if row.numel() == 0:
                    continue
                t_scores = scorer(row).reshape(-1)
                score, peak_pos = _sequence_score(t_scores, eff_mode)
                eff_toks = toks[:t_scores.numel()] if toks else []
                peak_tok = eff_toks[peak_pos] if 0 <= peak_pos < len(eff_toks) else ""
                lbl = label_list[idx] if idx < len(label_list) else None
                entries.append({
                    "id": idx,
                    "score": score,
                    "mean_score": float(t_scores.mean().item()),
                    "peak_pos": peak_pos,
                    "peak_token": peak_tok,
                    "label": (str(lbl) if lbl is not None else None),
                    "text": txt,
                    "tokens": eff_toks,
                    "token_scores": [float(v) for v in t_scores.tolist()],
                })
    finally:
        if temporary:
            for plug in temporary:
                model.detach(plug.socket.address, plug.name)

    return _finalize_results(
        entries,
        address=socket,
        target_desc=target_desc,
        score_mode=eff_mode,
        k=k,
        bottom_k=bottom_k,
    )
