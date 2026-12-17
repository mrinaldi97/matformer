# matformer/vectors/pooling.py
"""Pool activations into vectors: sequence pooling, in-context span pooling, contextual word
embeddings, and per-token generation trajectory recording."""
from __future__ import annotations

import csv
import json
import re
import time
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional, Sequence

import torch

from matformer.matformer_registry import registry
from matformer.plugins.plugin_classes import Plugin, PluginConfig
from matformer.utils import env_variables as ENV
from matformer.utils.presentations.progress import MatformerProgress

LIVE_TRAJECTORIES: "OrderedDict[str, list[dict[str, Any]]]" = OrderedDict()
_MAX_LIVE_TRAJECTORIES = ENV.TRAJECTORY_CACHE_SIZE


def register_live_trajectory(generation_id: str, steps: list[dict[str, Any]]) -> None:
    LIVE_TRAJECTORIES[str(generation_id)] = steps
    LIVE_TRAJECTORIES.move_to_end(str(generation_id))
    while len(LIVE_TRAJECTORIES) > _MAX_LIVE_TRAJECTORIES:
        LIVE_TRAJECTORIES.popitem(last=False)


def get_live_trajectory(generation_id: Optional[str] = None) -> tuple[str, list[dict[str, Any]]]:
    if not LIVE_TRAJECTORIES:
        raise KeyError("no recorded generation trajectories available")
    if generation_id is None or str(generation_id).strip().lower() in ("", "latest"):
        gid = next(reversed(LIVE_TRAJECTORIES))
        return gid, LIVE_TRAJECTORIES[gid]
    gid = str(generation_id)
    if gid not in LIVE_TRAJECTORIES:
        raise KeyError(f"generation trajectory '{gid}' not found")
    return gid, LIVE_TRAJECTORIES[gid]


def find_char_spans(
    text: str,
    target: Any,
    *,
    case_sensitive: bool = False,
    whole_word: bool = False,
) -> list[tuple[int, int]]:
    """Find verbatim character spans of `target` (str or sequence of str) in `text`."""
    if not text or not target:
        return []
    targets = [target] if isinstance(target, str) else [str(t) for t in target if t]
    flags = 0 if case_sensitive else re.IGNORECASE
    spans: list[tuple[int, int]] = []
    for item in targets:
        if not item:
            continue
        esc = re.escape(item)
        left = r"(?<!\w)" if item[0].isalnum() or item[0] == "_" else ""
        right = r"(?!\w)" if item[-1].isalnum() or item[-1] == "_" else ""
        word_matches = [(m.start(), m.end()) for m in re.finditer(f"{left}{esc}{right}", text, flags)]
        if word_matches:
            spans.extend(word_matches)
        elif not whole_word:
            spans.extend((m.start(), m.end()) for m in re.finditer(esc, text, flags))
    spans.sort()
    return spans


def _extract_offsets_from_tokenizer(text: str, tokenizer: Any) -> Optional[list[tuple[int, int]]]:
    if tokenizer is None:
        return None
    inner = getattr(tokenizer, "tokenizer", tokenizer)
    for fn in (inner, getattr(tokenizer, "encode", None)):
        if not callable(fn):
            continue
        try:
            enc = fn(text, return_offsets_mapping=True, add_special_tokens=False)
            if isinstance(enc, dict) and enc.get("offset_mapping") is not None:
                raw = enc["offset_mapping"]
                if raw and isinstance(raw[0], list) and raw[0] and isinstance(raw[0][0], (list, tuple)):
                    raw = raw[0]
                return [(int(a), int(b)) for a, b in raw]
        except Exception:
            continue
    return None


def _reconstruct_offsets(
    text: str,
    *,
    tokenizer: Any = None,
    token_ids: Optional[Sequence[int]] = None,
    offsets: Optional[Sequence[tuple[int, int]]] = None,
) -> list[tuple[int, int]]:
    if offsets is not None:
        return [(int(a), int(b)) for a, b in offsets]
    if token_ids is None:
        tok_offsets = _extract_offsets_from_tokenizer(text, tokenizer)
        if tok_offsets is not None:
            return tok_offsets
    if tokenizer is None:
        return []
    ids: Optional[list[int]] = None
    if token_ids is not None:
        ids = [int(i) for i in (token_ids.tolist() if hasattr(token_ids, "tolist") else token_ids)]
    else:
        try:
            enc = tokenizer.encode(text, add_bos=False, add_eos=False)
            raw_ids = enc["input_ids"] if isinstance(enc, dict) else enc
            if raw_ids and isinstance(raw_ids[0], (list, tuple)):
                raw_ids = raw_ids[0]
            ids = [int(i) for i in raw_ids]
        except Exception:
            try:
                enc = tokenizer(text, add_special_tokens=False)
                raw_ids = enc["input_ids"] if isinstance(enc, dict) else enc
                if raw_ids and isinstance(raw_ids[0], (list, tuple)):
                    raw_ids = raw_ids[0]
                ids = [int(i) for i in raw_ids]
            except Exception:
                return []
    if not ids:
        return []
    # Progressive prefix decode aligns arbitrary tokenizers (BPE, SentencePiece, char, stubs)
    decode = getattr(tokenizer, "decode", None)
    if not callable(decode):
        return []
    out: list[tuple[int, int]] = []
    prev = ""
    cursor = 0
    text_lower = text.lower()
    for end in range(1, len(ids) + 1):
        try:
            decoded = decode(ids[:end])
        except Exception:
            decoded = prev
        if isinstance(decoded, list):
            decoded = decoded[0] if decoded else ""
        piece = decoded[len(prev):] if decoded.startswith(prev) else decoded
        prev = decoded
        if not piece:
            out.append((cursor, cursor))
            continue
        pos = text.find(piece, cursor)
        if pos < 0:
            pos = text_lower.find(piece.lower(), cursor)
        if pos < 0:
            stripped = piece.lstrip()
            if stripped:
                pos = text_lower.find(stripped.lower(), cursor)
                if pos >= 0:
                    piece = stripped
        if pos >= 0:
            out.append((pos, pos + len(piece)))
            cursor = pos + len(piece)
        else:
            out.append((cursor, min(len(text), cursor + len(piece))))
            cursor = min(len(text), cursor + len(piece))
    return out


def find_in_context_occurrence_groups(
    text: str,
    target: Any,
    *,
    tokenizer: Any = None,
    token_ids: Optional[Sequence[int]] = None,
    offsets: Optional[Sequence[tuple[int, int]]] = None,
    case_sensitive: bool = False,
    whole_word: bool = False,
) -> list[list[int]]:
    """Map each verbatim occurrence of `target` in `text` to its overlapping token indices."""
    char_spans = find_char_spans(text, target, case_sensitive=case_sensitive, whole_word=whole_word)
    if not char_spans:
        return []
    tok_offsets = _reconstruct_offsets(text, tokenizer=tokenizer, token_ids=token_ids, offsets=offsets)
    if not tok_offsets:
        return []
    groups: list[list[int]] = []
    for s, e in char_spans:
        matched = [
            idx for idx, (ts, te) in enumerate(tok_offsets)
            if te > ts and ts < e and te > s
        ]
        if matched:
            groups.append(matched)
    return groups


def find_in_context_token_indices(
    text: str,
    target: Any,
    *,
    tokenizer: Any = None,
    token_ids: Optional[Sequence[int]] = None,
    offsets: Optional[Sequence[tuple[int, int]]] = None,
    case_sensitive: bool = False,
    whole_word: bool = False,
) -> list[int]:
    """Sorted unique token indices overlapping all verbatim occurrences of `target` in `text`."""
    groups = find_in_context_occurrence_groups(
        text, target, tokenizer=tokenizer, token_ids=token_ids,
        offsets=offsets, case_sensitive=case_sensitive, whole_word=whole_word,
    )
    return sorted({idx for grp in groups for idx in grp})


_POOLING_MODES: tuple[dict[str, str], ...] = (
    {"name": "mean", "label": "Mean", "doc": "Average across all non-padded tokens."},
    {"name": "last", "label": "Last token", "doc": "Final non-padded token representation."},
    {"name": "first", "label": "First / CLS", "doc": "First token representation (index 0)."},
    {"name": "max", "label": "Max", "doc": "Element-wise maximum across tokens."},
    {"name": "min", "label": "Min", "doc": "Element-wise minimum across tokens."},
    {"name": "sum", "label": "Sum", "doc": "Element-wise sum across tokens."},
    {"name": "norm_max", "label": "Max L2 norm token", "doc": "Token with the largest L2 norm."},
    {"name": "token:<idx>", "label": "Single token (token:<idx>)", "doc": "Specific token position (supports negative indices, clamped)."},
    {"name": "tokens:<i,j,k>", "label": "Token indices (tokens:<i,j,k>)", "doc": "Mean across comma-separated token positions."},
    {"name": "match:<substr>", "label": "Matching tokens (match:<substr>)", "doc": "Mean across tokens whose text contains <substr>."},
    {"name": "in_context", "label": "In-context span", "doc": "Mean over tokens overlapping target verbatim spans in text."},
)


def list_pooling_modes() -> list[dict[str, str]]:
    return [dict(m) for m in _POOLING_MODES]


def _clamp_index(pos: int, length: int) -> int:
    idx = length + pos if pos < 0 else pos
    return max(0, min(length - 1, idx))


def _row_tokens(idx: int, n_rows: int, tokens, token_ids, tokenizer) -> list[str]:
    if tokens is not None:
        if isinstance(tokens, (list, tuple)) and tokens:
            if isinstance(tokens[0], (list, tuple)):
                return [str(t) for t in tokens[idx]] if idx < len(tokens) else []
            if n_rows == 1:
                return [str(t) for t in tokens]
    if token_ids is not None and tokenizer is not None:
        decode = getattr(tokenizer, "decode", None)
        if callable(decode):
            row_tids = (
                token_ids[idx] if isinstance(token_ids, (list, tuple)) and idx < len(token_ids)
                else (token_ids[idx].tolist() if isinstance(token_ids, torch.Tensor) and idx < token_ids.shape[0] else None)
            )
            if row_tids is not None:
                out_toks: list[str] = []
                for tid in row_tids:
                    try:
                        piece = decode([int(tid)])
                        out_toks.append(piece[0] if isinstance(piece, list) else str(piece))
                    except Exception:
                        out_toks.append("")
                return out_toks
    return []


def _pool_row_fallback(row: torch.Tensor, fallback: str, dim: int, dtype, device, pool_sequence) -> torch.Tensor:
    if fallback == "zero" or row.numel() == 0:
        return torch.zeros(dim, dtype=dtype, device=device)
    fb = "cls" if fallback == "first" else fallback
    if fb == "min":
        return row.min(dim=0).values
    if fb == "sum":
        return row.sum(dim=0)
    if fb == "norm_max":
        return row[int(row.norm(dim=-1).argmax().item())]
    return pool_sequence(row[None], None, fb)[0]


def pool_tensor(
    tensor,
    mask=None,
    cu_seqlens=None,
    pool="mean",
    positions=None,
    *,
    texts=None,
    targets=None,
    tokens=None,
    offsets=None,
    token_ids=None,
    tokenizer=None,
    case_sensitive: bool = False,
    whole_word: bool = False,
    in_context_fallback: str = "mean",
):
    from matformer.transformer_blocks.models.classification_models import pool_sequence

    flat = tensor.float()
    if mask is not None:
        rows = [flat[i][~mask[i]] for i in range(flat.shape[0])]
    elif cu_seqlens is not None:
        rows = [flat[cu_seqlens[i]:cu_seqlens[i + 1]] for i in range(len(cu_seqlens) - 1)]
    elif flat.ndim == 3:
        rows = [flat[i] for i in range(flat.shape[0])]
    elif flat.ndim == 1:
        rows = [flat.unsqueeze(0)]
    else:
        rows = [flat]

    raw_pool = str(pool or "mean").strip()
    low_pool = raw_pool.lower()
    pool_kind = low_pool.replace("-", "_")

    token_idx_spec: Optional[int] = None
    tokens_idx_spec: Optional[list[int]] = None
    match_substr: Optional[str] = None
    if low_pool.startswith("token:"):
        arg = raw_pool.split(":", 1)[1].strip()
        try:
            token_idx_spec = int(arg)
        except ValueError as exc:
            raise ValueError(f"invalid token pooling spec '{pool}': expected integer index") from exc
    elif low_pool.startswith("tokens:"):
        arg = raw_pool.split(":", 1)[1].strip()
        try:
            tokens_idx_spec = [int(part.strip()) for part in arg.split(",") if part.strip()]
        except ValueError as exc:
            raise ValueError(f"invalid tokens pooling spec '{pool}': expected comma-separated integers") from exc
        if not tokens_idx_spec:
            raise ValueError(f"invalid tokens pooling spec '{pool}': at least one index is required")
    elif low_pool.startswith("match:"):
        match_substr = raw_pool.split(":", 1)[1]
        if not match_substr:
            raise ValueError(f"invalid match pooling spec '{pool}': substring cannot be empty")

    dim = int(tensor.shape[-1])
    out = []
    n_rows = len(rows)
    for idx, row in enumerate(rows):
        if pool_kind == "in_context":
            text = texts[idx] if isinstance(texts, (list, tuple)) and idx < len(texts) else (texts if isinstance(texts, str) else None)
            target = targets[idx] if isinstance(targets, (list, tuple)) and idx < len(targets) else (targets if isinstance(targets, str) else None)
            row_offsets = offsets[idx] if isinstance(offsets, (list, tuple)) and idx < len(offsets) else None
            row_tids = token_ids[idx] if isinstance(token_ids, (list, tuple)) and idx < len(token_ids) else (
                token_ids[idx] if isinstance(token_ids, torch.Tensor) and idx < token_ids.shape[0] else None
            )
            matched = []
            if text and target:
                matched = [
                    p for p in find_in_context_token_indices(
                        str(text), target, tokenizer=tokenizer, token_ids=row_tids,
                        offsets=row_offsets, case_sensitive=case_sensitive, whole_word=whole_word,
                    )
                    if 0 <= p < row.shape[0]
                ]
            if matched:
                out.append(row[matched].mean(dim=0))
                continue
            if in_context_fallback == "error":
                raise ValueError(f"in_context pooling found no match for target {target!r} in text {text!r}")
            out.append(_pool_row_fallback(row, in_context_fallback, dim, flat.dtype, flat.device, pool_sequence))
            continue

        if positions:
            picked = [row[p] for p in positions if 0 <= p < row.shape[0]]
            row = torch.stack(picked) if picked else row
        if row.numel() == 0:
            out.append(torch.zeros(dim, dtype=flat.dtype, device=flat.device))
            continue

        seq_len = int(row.shape[0])
        if token_idx_spec is not None:
            out.append(row[_clamp_index(token_idx_spec, seq_len)])
            continue
        if tokens_idx_spec is not None:
            mapped = [_clamp_index(p, seq_len) for p in tokens_idx_spec]
            out.append(row[mapped].mean(dim=0))
            continue
        if match_substr is not None:
            row_toks = _row_tokens(idx, n_rows, tokens, token_ids, tokenizer)
            needle = match_substr if case_sensitive else match_substr.lower()
            matched = [
                p for p, tok in enumerate(row_toks[:seq_len])
                if needle in (tok if case_sensitive else tok.lower())
            ]
            if not matched and texts is not None and tokenizer is not None:
                text = texts[idx] if isinstance(texts, (list, tuple)) and idx < len(texts) else (texts if isinstance(texts, str) else None)
                row_tids = token_ids[idx] if isinstance(token_ids, (list, tuple)) and idx < len(token_ids) else (
                    token_ids[idx] if isinstance(token_ids, torch.Tensor) and idx < token_ids.shape[0] else None
                )
                if text:
                    matched = [
                        p for p in find_in_context_token_indices(
                            str(text), match_substr, tokenizer=tokenizer, token_ids=row_tids,
                            case_sensitive=case_sensitive, whole_word=whole_word,
                        )
                        if 0 <= p < seq_len
                    ]
            if matched:
                out.append(row[matched].mean(dim=0))
            elif in_context_fallback == "error":
                raise ValueError(f"match pooling found no token matching {match_substr!r}")
            else:
                out.append(_pool_row_fallback(row, in_context_fallback, dim, flat.dtype, flat.device, pool_sequence))
            continue

        if pool_kind == "min":
            out.append(row.min(dim=0).values)
        elif pool_kind == "sum":
            out.append(row.sum(dim=0))
        elif pool_kind == "norm_max":
            out.append(row[int(row.norm(dim=-1).argmax().item())])
        else:
            kind = "cls" if pool_kind == "first" else pool_kind
            out.append(pool_sequence(row[None], None, kind)[0])
    return torch.stack(out)


def _label_of(meta, key):
    if not isinstance(meta, dict):
        return None
    value = meta.get(key) if key else None
    if value is None and key != "label":
        value = meta.get("label", meta.get("labels"))
    if isinstance(value, (list, tuple)):
        return value[0] if value else None
    return value


def _extract_meta_field(meta, *keys):
    if not isinstance(meta, dict):
        return None
    for key in keys:
        if key and key in meta and meta[key] is not None:
            return meta[key]
    return None


def _in_context_kwargs(metas, vector_spec, tokenizer=None) -> dict:
    pool = str(vector_spec.get("pool") or "mean").strip().lower().replace("-", "_")
    if pool != "in_context":
        return {}
    text_col = vector_spec.get("text_column") or "text"
    pool_col = vector_spec.get("pooling_column") or "pooling"
    texts = [_extract_meta_field(m, text_col, "text", "original_text") for m in (metas or [])]
    targets = [_extract_meta_field(m, pool_col, "pooling", "target", "word") for m in (metas or [])]
    offsets = [_extract_meta_field(m, "offset_mapping", "offsets") for m in (metas or [])]
    tids = [_extract_meta_field(m, "input_ids", "token_ids") for m in (metas or [])]
    return {
        "texts": texts,
        "targets": targets,
        "offsets": offsets if any(o is not None for o in offsets) else None,
        "token_ids": tids if any(t is not None for t in tids) else None,
        "tokenizer": tokenizer or vector_spec.get("tokenizer"),
        "case_sensitive": bool(vector_spec.get("case_sensitive", False)),
        "whole_word": bool(vector_spec.get("whole_word", False)),
        "in_context_fallback": vector_spec.get("in_context_fallback") or "mean",
    }


def _save_pooled_batch(target, address, pooled, metas, start_id, vector_spec, label_key, model_source, *, id_stride: int = 1):
    from matformer import vectors as V
    kind = vector_spec.get("kind") or "embedding"
    pool = vector_spec.get("pool") or "mean"
    positions = vector_spec.get("positions") or None
    layer = address.split(".")[-2] if "." in address else "act"
    prefix = vector_spec.get("name_prefix") or "act"
    metric = vector_spec.get("metric") or "cosine"
    source = vector_spec.get("source")
    group_col = vector_spec.get("lemma_column") or vector_spec.get("group_column")
    pool_col = vector_spec.get("pooling_column")
    saved = 0
    for index in range(pooled.shape[0]):
        sid = start_id + index * id_stride
        meta = metas[index] if metas and index < len(metas) else None
        lemma = _extract_meta_field(meta, group_col, "lemma", "group")
        label = _label_of(meta, label_key)
        if label is None and lemma is not None:
            label = lemma
        rec_meta: dict[str, Any] = {"sequence": sid, "metadata": meta, "pool_positions": positions}
        if lemma is not None:
            rec_meta["lemma"] = lemma
            rec_meta["group"] = lemma
        if pool_col:
            rec_meta["pooling_target"] = _extract_meta_field(meta, pool_col)
        text = _extract_meta_field(meta, vector_spec.get("text_column") or "text", "text", "original_text")
        if text is not None:
            rec_meta["text"] = text
        V.save(target, V.VectorRecord(
            name=f"{prefix}-{layer}-{sid}",
            vector=pooled[index].tolist(),
            kind=kind,
            label=label,
            address=address,
            description=(json.dumps(meta)[:300] if meta else address),
            model=model_source,
            source=source,
            pool=pool,
            metric=metric,
            normalize=bool(vector_spec.get("normalize", pool in ("mean", "in_context", "in-context"))),
            meta=rec_meta,
        ))
        saved += 1
    return saved


def pool_activation_store(source, vector_spec, label_key="label", model_source=None, *, tokenizer=None):
    """Read every address of an already-open activation store and save one vector per sequence.
    `source` is the live store plugin (or any object with the ActivationStore read API)."""
    from matformer import vectors as V
    vector_spec = dict(vector_spec or {})
    target = V.store({"filename": vector_spec["filename"],
                      "backend": vector_spec.get("backend") or "lmdb",
                      "databank": vector_spec.get("databank") or "vectors", "readonly": False})
    kind = vector_spec.get("kind") or "embedding"
    pool = vector_spec.get("pool") or "mean"
    positions = vector_spec.get("positions") or None
    limit = int(vector_spec.get("limit") or len(source))
    addresses = list(source.available_addresses())
    total_seqs = min(limit, len(source))
    total_work = len(addresses) * total_seqs
    saved = 0
    with MatformerProgress(total=total_work, desc=f"vectorize ({pool})", unit="seq") as pbar:
        for address in addresses:
            ids = list(range(total_seqs))
            for start in range(0, len(ids), 128):
                chunk = ids[start:start + 128]
                batch = source.fetch(address, chunk)
                tensor = batch.tensor if hasattr(batch, "tensor") else batch
                mask = getattr(batch, "padding_mask", None)
                cu = getattr(batch, "cu_seqlens", None)
                metas = source.metadata(chunk)
                ic_kw = _in_context_kwargs(metas, vector_spec, tokenizer=tokenizer)
                pooled = pool_tensor(
                    tensor.detach().cpu(),
                    mask.detach().cpu() if mask is not None else None,
                    cu.tolist() if cu is not None else None,
                    pool,
                    positions,
                    **ic_kw,
                )
                saved += _save_pooled_batch(
                    target, address, pooled, metas, chunk[0], vector_spec, label_key, model_source
                )
                pbar.update(len(chunk))
    print(f"vectorized {saved} sequences into {vector_spec['filename']} ({kind})", flush=True)
    return saved


def execute_vectorize_job(spec: dict) -> dict:
    """Job entrypoint for pooling an activation store into vectors (streams progress to MATFORMER_STATUS)."""
    from matformer import vectors as V

    store_spec = dict(spec.get("store") or {})
    vector_spec = dict(spec.get("vectorize") or {})
    if not store_spec.get("filename") or not vector_spec.get("filename"):
        raise ValueError("execute_vectorize_job needs store.filename and vectorize.filename")
    source = V.store({**store_spec, "readonly": True})
    try:
        saved = pool_activation_store(
            source, vector_spec, spec.get("label_key") or "label", spec.get("model"),
        )
        return {"saved": saved, "file": vector_spec["filename"], "databank": vector_spec.get("databank")}
    finally:
        V.close_store(source)


class BatchVectorCollector:
    """Batch postprocessor that pools cached socket activations directly into a vector store."""

    def __init__(self, model, vector_spec: dict, label_key: str = "label", model_source=None):
        import torch.distributed as dist
        from matformer import vectors as V
        self.model = model
        self.vector_spec = dict(vector_spec or {})
        self.label_key = label_key or "label"
        self.model_source = model_source
        self.pool = self.vector_spec.get("pool") or "mean"
        self.positions = self.vector_spec.get("positions") or None
        is_dist = dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1
        self._rank = int(dist.get_rank()) if is_dist else 0
        self._world_size = int(dist.get_world_size()) if is_dist else 1
        raw_limit = int(self.vector_spec.get("limit") or 0)
        self.limit = ((raw_limit + self._world_size - 1 - self._rank) // self._world_size) if (raw_limit > 0 and is_dist) else raw_limit
        self.target = V.store({
            "filename": self.vector_spec["filename"],
            "backend": self.vector_spec.get("backend") or "lmdb",
            "databank": self.vector_spec.get("databank") or "vectors",
            "readonly": False,
        })
        self.seen = 0
        self.saved = 0

    def __call__(self, batch, result=None):
        cache = getattr(self.model, "cache", None)
        acts = (cache.storage.get("activation_cache") or {}) if cache is not None else {}
        if not acts:
            return batch, result
        if self.limit and self.seen >= self.limit:
            acts.clear()
            return batch, result
        metas = getattr(batch, "attributes", {}).get("metadata") if hasattr(batch, "attributes") else None
        if metas is None and cache is not None:
            metas = cache.storage.get("metadata_cache")
        tok = getattr(self.model, "tokenizer", None)
        batch_tids = None
        if hasattr(batch, "pad"):
            try:
                batch_tids = batch.pad().tensor.detach().cpu()
            except Exception:
                batch_tids = None
        batch_count = 0
        for address, captured in list(acts.items()):
            tensor = captured.tensor if hasattr(captured, "tensor") else captured
            mask = getattr(captured, "padding_mask", None)
            cu = getattr(captured, "cu_seqlens", None)
            ic_kw = _in_context_kwargs(metas if isinstance(metas, list) else [], self.vector_spec, tokenizer=tok)
            if batch_tids is not None and ic_kw and ic_kw.get("token_ids") is None:
                ic_kw["token_ids"] = batch_tids
            pooled = pool_tensor(
                tensor.detach().cpu(),
                mask.detach().cpu() if mask is not None else None,
                cu.tolist() if cu is not None else None,
                self.pool,
                self.positions,
                **ic_kw,
            )
            take = pooled.shape[0]
            if self.limit:
                take = min(take, max(0, self.limit - self.seen))
            if take <= 0:
                continue
            batch_count = max(batch_count, take)
            self.saved += _save_pooled_batch(
                self.target, address, pooled[:take],
                metas[:take] if isinstance(metas, list) else metas,
                self._rank + self.seen * self._world_size, self.vector_spec, self.label_key, self.model_source,
                id_stride=self._world_size,
            )
        self.seen += batch_count
        acts.clear()
        return batch, result

    def close(self):
        import torch.distributed as dist
        if hasattr(self.target, "sync"):
            self.target.sync()
        else:
            self.target.flush()
        if self._world_size > 1 and dist.is_available() and dist.is_initialized():
            from matformer.utils.gpu import accelerator
            dev = next((p.device for p in self.model.parameters()), torch.device("cpu")) if hasattr(self.model, "parameters") else torch.device("cpu")
            dev = accelerator.collective_device(torch.device("cpu"), fallback_device=dev, backend=dist.get_backend())
            t = torch.tensor(self.saved, dtype=torch.int64, device=dev)
            dist.all_reduce(t, op=dist.ReduceOp.SUM)
            self.saved = int(t.item())
            self.target.close()


# ── Contextual word embeddings shortcut ────────────────────────────────────────────────────────

def _load_corpus_rows(corpus, text_column: str = "text", limit: int = 0) -> list[dict[str, Any]]:
    if isinstance(corpus, (str, Path)):
        p = Path(corpus)
        suffix = p.suffix.lower()
        if p.is_dir() or suffix == ".mdat":
            if not p.exists():
                raise FileNotFoundError(f"MDAT corpus not found: {corpus}")
            from matformer.data.mdat.mdat import mdat_reader
            rows: list[dict[str, Any]] = []
            with mdat_reader(str(p), data_column=text_column, include_key=False) as reader:
                for row in reader:
                    rows.append(dict(row))
                    if limit and len(rows) >= limit:
                        break
            return rows
        if not p.is_file():
            raise FileNotFoundError(f"corpus file not found: {corpus}")
        if suffix == ".parquet":
            import pyarrow.parquet as pq
            rows = pq.read_table(p).to_pylist()
            return rows[:limit] if limit else rows
        if suffix in (".pl", ".py"):
            from matformer.data.generative_dataset import GenerativeDataset
            from matformer.dataclasses.data_dataclasses import GenerativeDataModuleConfig
            cfg = GenerativeDataModuleConfig(
                data_root=str(p),
                engine="prolog" if suffix == ".pl" else "python",
                text_column=text_column,
                num_samples=int(limit or 64),
                tokenize=False,
            )
            return GenerativeDataset(cfg).sample(int(limit or 64))
        rows = []
        with open(p, "r", encoding="utf-8") as handle:
            if suffix in (".csv", ".tsv"):
                for row in csv.DictReader(handle, delimiter="\t" if suffix == ".tsv" else ","):
                    rows.append(dict(row))
                    if limit and len(rows) >= limit:
                        break
            elif suffix in (".jsonl", ".json"):
                if suffix == ".json":
                    content = handle.read().strip()
                    if content.startswith("["):
                        parsed = json.loads(content)
                        items = parsed[:limit] if limit else parsed
                        return [obj if isinstance(obj, dict) else {text_column: str(obj)} for obj in items]
                    lines = content.splitlines()
                else:
                    lines = handle
                for line in lines:
                    line = line.strip()
                    if not line:
                        continue
                    obj = json.loads(line)
                    rows.append(obj if isinstance(obj, dict) else {text_column: str(obj)})
                    if limit and len(rows) >= limit:
                        break
            else:
                for line in handle:
                    line = line.strip()
                    if line:
                        rows.append({text_column: line})
                        if limit and len(rows) >= limit:
                            break
        return rows
    rows = []
    for item in corpus or []:
        if isinstance(item, dict):
            rows.append(dict(item))
        else:
            rows.append({text_column: str(item)})
        if limit and len(rows) >= limit:
            break
    return rows


def _normalize_word_map(words) -> list[tuple[str, str]]:
    """Normalize word list or `{word: lemma}` or `{lemma: [words]}` into `[(word, lemma), ...]`."""
    pairs: list[tuple[str, str]] = []
    if isinstance(words, dict):
        for k, v in words.items():
            if isinstance(v, (list, tuple, set)):
                for form in v:
                    if str(form).strip():
                        pairs.append((str(form).strip(), str(k).strip()))
            else:
                if str(k).strip():
                    pairs.append((str(k).strip(), str(v if v is not None else k).strip()))
    elif isinstance(words, str):
        for line in words.splitlines():
            w = line.strip()
            if w:
                pairs.append((w, w))
    else:
        for w in words or []:
            s = str(w).strip()
            if s:
                pairs.append((s, s))
    if not pairs:
        raise ValueError("words must contain at least one target word")
    return pairs


def _tokenize_texts_for_model(texts: list[str], tokenizer: Any, device: torch.device):
    from matformer.dataclasses.tensors_dataclasses import PaddedTensor
    encoded = tokenizer.encode(texts, add_bos=False, add_eos=False)
    raw_ids = encoded["input_ids"] if isinstance(encoded, dict) else encoded
    if isinstance(raw_ids, torch.Tensor):
        rows = [raw_ids[i].to(device=device, dtype=torch.long) for i in range(raw_ids.shape[0])]
        tids_cpu = [raw_ids[i].detach().cpu().tolist() for i in range(raw_ids.shape[0])]
    else:
        rows = [torch.tensor(seq, dtype=torch.long, device=device) for seq in raw_ids]
        tids_cpu = [list(seq) for seq in raw_ids]
    pad = getattr(getattr(tokenizer, "config", None), "pad_token_id", None) or 0
    batch = PaddedTensor.from_rows(rows, pad_value=pad)
    offsets = encoded.get("offset_mapping") if isinstance(encoded, dict) else None
    return batch, tids_cpu, offsets


def extract_word_embeddings(
    model,
    corpus,
    words,
    *,
    layer_socket: str,
    tokenizer=None,
    case_sensitive: bool = False,
    whole_word: bool = True,
    store_path: Optional[str] = None,
    backend: str = "lmdb",
    databank: str = "vectors",
    text_column: str = "text",
    batch_size: int = 16,
    limit: int = 0,
    aggregate_by_lemma: bool = False,
    normalize: bool = True,
    model_source: Optional[str] = None,
    name_prefix: str = "word",
) -> dict[str, Any]:
    """Extract contextual word embeddings by finding verbatim word occurrences in `corpus`
    and pooling their token representations with `in_context` pooling, grouped by lemma."""
    from matformer import vectors as V

    if not layer_socket:
        raise ValueError("extract_word_embeddings needs layer_socket")
    tok = tokenizer or getattr(model, "tokenizer", None)
    if tok is None:
        raise ValueError("extract_word_embeddings needs a tokenizer (on model or via tokenizer=)")
    rows = _load_corpus_rows(corpus, text_column=text_column, limit=limit)
    word_pairs = _normalize_word_map(words)

    # Match (row_idx, text, surface_word, lemma) upfront so we only run forward on matching texts.
    matched_items: list[dict[str, Any]] = []
    for row_idx, row in enumerate(rows):
        text = str(row.get(text_column) or "").strip()
        if not text:
            continue
        for surface, lemma in word_pairs:
            if find_char_spans(text, surface, case_sensitive=case_sensitive, whole_word=whole_word):
                matched_items.append({
                    "row_idx": row_idx,
                    "text": text,
                    "word": surface,
                    "lemma": lemma,
                    "row_meta": row,
                })
    if not matched_items:
        raise RuntimeError("no verbatim occurrences of the requested words were found in the corpus")

    cache = getattr(model, "cache", None)
    if cache is None:
        raise RuntimeError("model has no activation cache")
    temporary = None
    mounted = [
        plug for plug in (getattr(model, "plugins", None) or {}).values()
        if getattr(plug, "kind", "") == "activation_cache"
        and getattr(getattr(plug, "socket", None), "address", None) == layer_socket
    ]
    if not mounted and hasattr(model, "attach"):
        definition = registry.get_definition("plugin", "activation_cache")
        cfg = definition(**{}) if isinstance(definition, type) else definition
        temporary = model.attach(layer_socket, cfg, name="word_embed_cache")

    device = getattr(model, "device", None)
    if device is None:
        try:
            device = next(model.parameters()).device
        except StopIteration:
            device = torch.device("cpu")

    extracted: list[dict[str, Any]] = []
    step = max(1, int(batch_size or 16))
    try:
        with MatformerProgress(total=len(matched_items), desc="word_embeddings", unit="occ") as pbar:
            for start in range(0, len(matched_items), step):
                chunk = matched_items[start:start + step]
                texts = [c["text"] for c in chunk]
                targets = [c["word"] for c in chunk]
                batch, tids_cpu, offsets = _tokenize_texts_for_model(texts, tok, device)
                cache.storage.setdefault("activation_cache", {}).clear()
                with torch.no_grad():
                    model(batch)
                captured = (cache.storage.get("activation_cache") or {}).get(layer_socket)
                if captured is None:
                    raise RuntimeError(f"socket '{layer_socket}' produced no activation cache entry")
                tensor = captured.tensor if hasattr(captured, "tensor") else captured
                mask = getattr(captured, "padding_mask", None)
                cu = getattr(captured, "cu_seqlens", None)
                pooled = pool_tensor(
                    tensor.detach().cpu(),
                    mask.detach().cpu() if mask is not None else None,
                    cu.tolist() if cu is not None else None,
                    pool="in_context",
                    texts=texts,
                    targets=targets,
                    offsets=offsets,
                    token_ids=tids_cpu,
                    tokenizer=tok,
                    case_sensitive=case_sensitive,
                    whole_word=whole_word,
                    in_context_fallback="error",
                )
                for item, vec in zip(chunk, pooled):
                    extracted.append({**item, "vector": vec})
                pbar.update(len(chunk))
    finally:
        if temporary:
            for plug in temporary:
                model.detach(plug.socket.address, plug.name)

    records_out: list[dict[str, Any]] = []
    if aggregate_by_lemma:
        by_lemma: dict[str, list[dict[str, Any]]] = {}
        for item in extracted:
            by_lemma.setdefault(item["lemma"], []).append(item)
        for lemma, grp in sorted(by_lemma.items()):
            mean_vec = torch.stack([g["vector"] for g in grp]).mean(dim=0)
            records_out.append({
                "name": f"{name_prefix}-{lemma}",
                "kind": "prototype",
                "label": lemma,
                "lemma": lemma,
                "word": sorted({g["word"] for g in grp}),
                "count": len(grp),
                "text": grp[0]["text"],
                "vector": mean_vec,
                "meta": {
                    "lemma": lemma,
                    "group": lemma,
                    "forms": sorted({g["word"] for g in grp}),
                    "count": len(grp),
                    "sample_texts": [g["text"] for g in grp[:5]],
                },
            })
    else:
        for occ_idx, item in enumerate(extracted):
            records_out.append({
                "name": f"{name_prefix}-{item['lemma']}-{occ_idx}",
                "kind": "embedding",
                "label": item["lemma"],
                "lemma": item["lemma"],
                "word": item["word"],
                "text": item["text"],
                "vector": item["vector"],
                "meta": {
                    "text": item["text"],
                    "word": item["word"],
                    "lemma": item["lemma"],
                    "group": item["lemma"],
                    "row_idx": item["row_idx"],
                    "occurrence": occ_idx,
                },
            })

    dim = int(records_out[0]["vector"].numel())
    lemmas = sorted({r["lemma"] for r in records_out})
    saved_public = []
    if store_path:
        physical = V.store({
            "filename": store_path,
            "backend": backend or "lmdb",
            "databank": databank or "vectors",
            "readonly": False,
        })
        for rec in records_out:
            saved = V.save(physical, V.VectorRecord(
                name=rec["name"],
                vector=rec["vector"].tolist(),
                kind=rec["kind"],
                label=rec["label"],
                address=layer_socket,
                description=str(rec["text"])[:300],
                model=model_source,
                source="word_embeddings",
                pool="in_context",
                metric="cosine",
                normalize=normalize,
                meta=rec["meta"],
            ))
            saved_public.append(V.as_public(saved))

    out: dict[str, Any] = {
        "address": layer_socket,
        "count": len(records_out),
        "lemmas": lemmas,
        "dim": dim,
        "aggregated": bool(aggregate_by_lemma),
    }
    if store_path:
        out.update({"store": store_path, "databank": databank, "saved": len(saved_public), "vectors": saved_public})
    else:
        out["records"] = [{**{k: v for k, v in r.items() if k != "vector"}, "vector": r["vector"].tolist()} for r in records_out]
    return out


# ── Generation Trajectory Recorder plugin ──────────────────────────────────────────────────────

@registry.register_dataclass("plugin", "generation_trajectory")
@dataclass
class GenerationTrajectoryConfig(PluginConfig):
    pool: str = "last"                      # last | mean
    store_path: Optional[str] = None        # optional vector store to persist per-token steps
    backend: str = "lmdb"
    databank: str = "trajectories"
    kind: str = "trajectory"

    @classmethod
    def from_dict(cls, data: dict):
        d = dict(data or {})
        if "pooling" in d and "pool" not in d:
            d["pool"] = d.pop("pooling")
        else:
            d.pop("pooling", None)
        return super().from_dict(d)


@registry.register("plugin", "generation_trajectory", "default", requires=["torch"])
class GenerationTrajectoryRecorder(Plugin):
    """Lightweight plugin recording per-token pooled activations during generation.

    Works both mounted on a socket (via `forward`) and via GenerationMixin lifecycle hooks
    (`on_generation_start`, `on_generation_step`, `on_generation_end`). Optionally persists each
    generated token's activation directly into a vector/activation store."""

    name = "generation_trajectory"

    def __init__(self, config=None, model_config=None, cache=None, *, tokenizer=None, store=None):
        cfg = config if config is not None else GenerationTrajectoryConfig()
        super().__init__(cfg, model_config, cache)
        self.tokenizer = tokenizer
        self.pool = getattr(cfg, "pool", "last") or "last"
        self.store = store
        if self.store is None and getattr(cfg, "store_path", None):
            from matformer import vectors as V
            self.store = V.store({
                "filename": cfg.store_path,
                "backend": getattr(cfg, "backend", "lmdb") or "lmdb",
                "databank": getattr(cfg, "databank", "trajectories") or "trajectories",
                "readonly": False,
            })
        self._last_vec: Optional[torch.Tensor] = None
        self.trajectories: dict[str, list[dict[str, Any]]] = {}
        self._active_id: Optional[str] = None
        self._prefix_len: int = 0

    def forward(self, x, *args, **kwargs):
        tensor = x.tensor if hasattr(x, "tensor") else x
        if isinstance(tensor, torch.Tensor) and tensor.numel() > 0:
            t = tensor.detach().float().cpu()
            if t.ndim == 3:
                vec = t[0, -1, :] if self.pool == "last" else t[0].mean(dim=0)
            elif t.ndim == 2:
                vec = t[-1, :] if self.pool == "last" else t.mean(dim=0)
            else:
                vec = t.flatten()
            self._last_vec = vec
        return None

    def on_generation_start(self, state) -> None:
        gid = getattr(state, "generation_id", None) or f"gen-{int(time.time() * 1000)}"
        self._active_id = str(gid)
        self.trajectories[self._active_id] = []
        self._last_vec = None
        self._prefix_len = 0
        if self.tokenizer is not None and getattr(state, "prompt_ids", None) is not None:
            try:
                self._prefix_len = len(self.tokenizer.decode(state.prompt_ids[0].tolist()))
            except Exception:
                self._prefix_len = 0

    def on_generation_step(self, state, token_ids, logits=None) -> None:
        gid = str(getattr(state, "generation_id", None) or self._active_id or "gen")
        steps = self.trajectories.setdefault(gid, [])
        vec = self._last_vec
        if vec is None and self.cache is not None:
            acts = self.cache.storage.get("activation_cache") or {}
            addr = getattr(getattr(self, "socket", None), "address", None)
            captured = acts.get(addr) if addr in acts else (next(iter(acts.values())) if acts else None)
            if captured is not None:
                t = (captured.tensor if hasattr(captured, "tensor") else captured).detach().float().cpu()
                vec = t[0, -1, :] if t.ndim == 3 else (t[-1, :] if t.ndim == 2 else t.flatten())
        if vec is None:
            return
        tid = int(token_ids[0].item()) if isinstance(token_ids, torch.Tensor) else int(token_ids)
        token_text = str(tid)
        cumulative_text = ""
        if self.tokenizer is not None:
            try:
                token_text = self.tokenizer.decode([tid])
                if getattr(state, "generated_ids", None) is not None:
                    cumulative_text = self.tokenizer.decode(state.generated_ids[0].tolist())
            except Exception:
                pass
        addr = getattr(getattr(self, "socket", None), "address", None) or "trajectory"
        step_num = int(getattr(state, "step", len(steps) + 1))
        entry = {
            "generation_id": gid,
            "step": step_num,
            "token_id": tid,
            "token_text": token_text,
            "cumulative_text": cumulative_text,
            "address": addr,
            "vector": vec.clone(),
        }
        steps.append(entry)
        register_live_trajectory(gid, steps)
        if self.store is not None:
            from matformer import vectors as V
            V.save(self.store, V.VectorRecord(
                name=f"{gid}-step-{step_num:04d}",
                vector=vec.tolist(),
                kind=getattr(self.config, "kind", "trajectory") or "trajectory",
                label=gid,
                address=addr,
                description=cumulative_text[:300] or token_text,
                pool=self.pool,
                normalize=False,
                meta={
                    "generation_id": gid,
                    "step": step_num,
                    "token_id": tid,
                    "token_text": token_text,
                    "cumulative_text": cumulative_text,
                    "address": addr,
                },
            ))
        self._last_vec = None

    def on_generation_end(self, state) -> None:
        if self.store is not None:
            try:
                self.store.flush()
            except Exception:
                pass

    def get_trajectory(self, generation_id: Optional[str] = None) -> list[dict[str, Any]]:
        if generation_id is not None:
            return list(self.trajectories.get(str(generation_id), []))
        if self._active_id is not None:
            return list(self.trajectories.get(self._active_id, []))
        return []
