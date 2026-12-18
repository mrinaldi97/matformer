import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Callable, List, Optional, Tuple, Union

import torch
import torch.nn.functional as F

from matformer.dataclasses.tensors_dataclasses import TensorDC, NormalTensor, PaddedTensor, UnpaddedTensor

_GEN_HOOK_NAMES = ("on_generation_start", "on_generation_step", "on_generation_end")


def _iter_generation_plugins(model, state=None) -> list:
    """Collect unique plugins/hooks attached to `model` (or `state.hooks`) that implement any
    generation lifecycle hook (`on_generation_start`, `on_generation_step`, `on_generation_end`)."""
    seen: set[int] = set()
    found: list = []

    def _consider(obj):
        if obj is None:
            return
        oid = id(obj)
        if oid in seen:
            return
        seen.add(oid)
        if any(callable(getattr(obj, h, None)) for h in _GEN_HOOK_NAMES):
            found.append(obj)

    for source in (
        getattr(model, "plugins", None),
        getattr(getattr(model, "_wrapper", None), "plugins", None),
        getattr(state, "hooks", None),
    ):
        if isinstance(source, dict):
            for p in source.values():
                _consider(p)
        elif isinstance(source, (list, tuple, set)):
            for p in source:
                _consider(p)

    modules_fn = getattr(model, "modules", None)
    if callable(modules_fn):
        for mod in modules_fn():
            sockets = getattr(mod, "sockets", None)
            if isinstance(sockets, dict):
                for sock in sockets.values():
                    for comp in getattr(sock, "components", ()):
                        _consider(comp)
    return found


def notify_generation_plugins(model, hook_name: str, state, *args) -> None:
    """Invoke `hook_name` on every mounted plugin that defines it; zero overhead when none do."""
    for plug in _iter_generation_plugins(model, state):
        fn = getattr(plug, hook_name, None)
        if callable(fn):
            fn(state, *args)


def top_k_top_p_filtering(
    logits: torch.Tensor,
    top_k: int = 0,
    top_p: float = 1.0,
    filter_value: float = float("-inf"),
    min_tokens_to_keep: int = 1,
) -> torch.Tensor:
    """Top-k and/or nucleus (top-p) filtering on a batch of logit distributions."""
    if top_k > 0:
        top_k = min(max(top_k, min_tokens_to_keep), logits.size(-1))
        threshold = torch.topk(logits, top_k)[0][..., -1, None]
        logits[logits < threshold] = filter_value

    if top_p < 1.0:
        sorted_logits, sorted_indices = torch.sort(logits, descending=True)
        cumulative_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
        sorted_mask = cumulative_probs > top_p
        if min_tokens_to_keep > 1:
            sorted_mask[..., :min_tokens_to_keep] = False
        sorted_mask[..., 1:] = sorted_mask[..., :-1].clone()
        sorted_mask[..., 0] = False

        logits[sorted_mask.scatter(1, sorted_indices, sorted_mask)] = filter_value

    return logits


def calc_banned_ngram_tokens(
    input_ids: torch.LongTensor,
    num_hypos: int,
    no_repeat_ngram_size: int,
    cur_len: int,
) -> List[List[int]]:
    """Return, for each hypothesis, the tokens banned by the no-repeat-ngram constraint."""
    if cur_len < no_repeat_ngram_size:
        return [[] for _ in range(num_hypos)]

    ngram_dicts: List[dict] = [{} for _ in range(num_hypos)]
    for i in range(num_hypos):
        tokens = input_ids[i].tolist()
        d = ngram_dicts[i]
        for ngram in zip(*[tokens[j:] for j in range(no_repeat_ngram_size)]):
            prefix = tuple(ngram[:-1])
            d.setdefault(prefix, []).append(ngram[-1])

    def _banned(i: int) -> List[int]:
        prefix = tuple(
            input_ids[i, cur_len - (no_repeat_ngram_size - 1) : cur_len].tolist()
        )
        return ngram_dicts[i].get(prefix, [])

    return [_banned(i) for i in range(num_hypos)]


@dataclass
class GenerationState:
    """Resumable state of an autoregressive generation, allowing token-by-token stepping,
    pausing for mid-generation interventions (weight edits, steering, SAEs), and resumption."""
    prompt_ids: torch.LongTensor
    current_ids: torch.LongTensor
    generated_ids: torch.LongTensor
    finished: torch.BoolTensor
    kv_state: Any = None
    kv_owned: bool = False
    step: int = 0
    max_new_tokens: int = 200
    min_new_tokens: int = 0
    do_sample: bool = True
    temperature: float = 1.0
    top_k: int = 0
    top_p: float = 0.9
    repetition_penalty: float = 1.0
    no_repeat_ngram_size: int = 0
    pad_token_id: int = 0
    eos_token_id: Optional[int] = None
    paused: bool = False
    ended: bool = False
    last_logits: Optional[torch.Tensor] = None
    last_tokens: Optional[torch.LongTensor] = None
    output_scores: bool = False
    all_scores: Optional[List[torch.Tensor]] = None
    generation_id: str = field(default_factory=lambda: f"gen-{uuid.uuid4().hex[:10]}")
    started_at: float = field(default_factory=time.perf_counter)
    hooks: list = field(default_factory=list)

    @property
    def batch_size(self) -> int:
        return int(self.current_ids.shape[0])

    @property
    def prompt_len(self) -> int:
        return int(self.prompt_ids.shape[1])

    @property
    def is_finished(self) -> bool:
        return bool(self.ended or self.finished.all().item() or self.step >= self.max_new_tokens)


class GenerationMixin:

    def _generation_device(self) -> torch.device:
        dev = getattr(self, "device", None)
        if dev is not None:
            return dev
        try:
            return next(self.parameters()).device
        except StopIteration:
            return torch.device("cpu")

    def _get_logits(self, current_ids) -> torch.Tensor:
        """Run one forward pass and return logits (batch, seq_len, vocab_size)."""
        if isinstance(current_ids, torch.Tensor):
            current_ids = NormalTensor(tensor=current_ids)
        out = self(current_ids)
        return out.tensor if hasattr(out, "tensor") else out

    def paged_cache(self, tokens, dtype=None):
        """The KV cache for this model, sized once for `tokens` of conversation."""
        return self.cache.kv_cache(tokens=tokens, dtype=dtype or next(self.parameters()).dtype,
                                   device=self._generation_device())

    def _forward_generation_step(self, state: GenerationState, ids: torch.LongTensor,
                                 q_lens: List[int], phase: str) -> torch.Tensor:
        if state.kv_state is None:
            return self._get_logits(ids)
        state.kv_state.prepare(q_lens, phase=phase)
        step_input = NormalTensor(tensor=ids, attributes={
            "kv_state": state.kv_state,
            "seqlen_offsets": state.kv_state.lengths[0] - q_lens[0],
        })
        return self._get_logits(step_input)

    @torch.no_grad()
    def start_generation(
        self,
        input_ids: Optional[torch.LongTensor] = None,
        *,
        max_new_tokens: int = 200,
        min_new_tokens: int = 0,
        do_sample: bool = True,
        temperature: float = 1.0,
        top_k: int = 0,
        top_p: float = 0.9,
        repetition_penalty: float = 1.0,
        no_repeat_ngram_size: int = 0,
        num_return_sequences: int = 1,
        pad_token_id: Optional[int] = None,
        eos_token_id: Optional[int] = None,
        bos_token_id: Optional[int] = None,
        output_scores: bool = False,
        use_cache: bool = False,
        kv_state=None,
        paused: bool = False,
        generation_id: Optional[str] = None,
        hooks: Optional[list] = None,
    ) -> GenerationState:
        """Initialize a resumable GenerationState and notify plugins via `on_generation_start`."""
        self.eval()
        device = self._generation_device()
        cfg = getattr(self, "config", None)
        tok_cfg = getattr(cfg, "tokenizer_config", None) or getattr(cfg, "tokenizer", None)
        if tok_cfg is None and getattr(self, "tokenizer", None) is not None:
            tok_cfg = getattr(self.tokenizer, "config", None)

        def _resolve(name, override):
            if override is not None:
                return override
            return getattr(tok_cfg, name, None) if tok_cfg else None

        pad_token_id = _resolve("pad_token_id", pad_token_id) or 0
        eos_token_id = _resolve("eos_token_id", eos_token_id)
        bos_token_id = _resolve("bos_token_id", bos_token_id)

        if input_ids is None:
            if bos_token_id is None:
                raise ValueError("Provide either input_ids or bos_token_id.")
            input_ids = torch.full((1, 1), bos_token_id, dtype=torch.long, device=device)
        else:
            if hasattr(input_ids, "pad"):
                target = getattr(input_ids, "max_seq_len", None)
                if getattr(input_ids, "isUnpadded", False) and target:
                    input_ids = input_ids.pad(seq_len=target).pad_right().tensor
                else:
                    input_ids = input_ids.pad().pad_right().tensor
            if not isinstance(input_ids, torch.Tensor):
                input_ids = torch.tensor(input_ids, dtype=torch.long)
            if input_ids.dim() == 1:
                input_ids = input_ids.unsqueeze(0)
            input_ids = input_ids.to(device)

        if num_return_sequences > 1:
            input_ids = input_ids.repeat_interleave(num_return_sequences, dim=0)

        batch_size = input_ids.shape[0]
        prompt_len = input_ids.shape[1]

        kv, owned = kv_state, False
        if kv is None and use_cache and max_new_tokens > 0:
            if len(set(input_ids.ne(pad_token_id).sum(-1).tolist() + [prompt_len])) > 1:
                raise ValueError("Paged generation cannot start from a padded batch: every sequence "
                                 "needs the same number of real tokens.")
            # Round each sequence's budget up to the kernel's page size so batched short prompts get >=1 page per sequence.
            page_sz = max(16, max((l.get("page_multiple", 1) for l in getattr(self.cache, "kv_layers", {}).values()), default=1))
            per_seq = -(-(prompt_len + max_new_tokens) // page_sz) * page_sz
            kv = self.paged_cache(batch_size * per_seq).new_state(batch_size)
            owned = True

        state = GenerationState(
            prompt_ids=input_ids.clone(),
            current_ids=input_ids,
            generated_ids=torch.empty((batch_size, 0), dtype=torch.long, device=device),
            finished=torch.zeros(batch_size, dtype=torch.bool, device=device),
            kv_state=kv,
            kv_owned=owned,
            step=0,
            max_new_tokens=int(max_new_tokens),
            min_new_tokens=int(min_new_tokens),
            do_sample=bool(do_sample),
            temperature=float(temperature),
            top_k=int(top_k),
            top_p=float(top_p),
            repetition_penalty=float(repetition_penalty),
            no_repeat_ngram_size=int(no_repeat_ngram_size),
            pad_token_id=int(pad_token_id),
            eos_token_id=eos_token_id,
            paused=bool(paused),
            output_scores=bool(output_scores),
            all_scores=([] if output_scores else None),
            generation_id=generation_id or f"gen-{uuid.uuid4().hex[:10]}",
            hooks=list(hooks or []),
        )
        notify_generation_plugins(self, "on_generation_start", state)
        return state

    @torch.no_grad()
    def step_generation(
        self,
        state: GenerationState,
        n_tokens: int = 1,
        *,
        stopping_criteria: Optional[Callable[[torch.LongTensor, Optional[list]], bool]] = None,
        stream_callback: Optional[Callable[[torch.LongTensor, int], None]] = None,
    ) -> GenerationState:
        """Advance `state` by up to `n_tokens` decoding steps, firing plugin hooks on each step."""
        self.eval()
        n_steps = max(0, int(n_tokens))
        batch_size = state.batch_size
        prompt_len = state.prompt_len
        max_length = prompt_len + state.max_new_tokens
        min_length = prompt_len + state.min_new_tokens

        for _ in range(n_steps):
            if state.is_finished:
                break
            cur_step = state.step
            cur_len = state.current_ids.shape[1]

            use_full = state.kv_state is None or cur_step == 0
            logits = self._forward_generation_step(
                state,
                state.current_ids if use_full else state.current_ids[:, -1:],
                [prompt_len] * batch_size if cur_step == 0 else [1] * batch_size,
                "prefill" if cur_step == 0 else "decode",
            )
            next_token_logits = logits[:, -1, :]
            state.last_logits = next_token_logits.detach()

            if state.output_scores and state.all_scores is not None:
                state.all_scores.append(next_token_logits.clone())

            scores = self.postprocess_next_token_scores(
                scores=next_token_logits.clone(),
                input_ids=state.current_ids,
                no_repeat_ngram_size=state.no_repeat_ngram_size,
                cur_len=cur_len,
                min_length=min_length,
                max_length=max_length,
                eos_token_id=state.eos_token_id,
                repetition_penalty=state.repetition_penalty,
                batch_size=batch_size,
                num_beams=1,
            )

            if state.do_sample and state.temperature > 0.0:
                if state.temperature != 1.0:
                    scores = scores / state.temperature
                scores = top_k_top_p_filtering(scores, top_k=state.top_k, top_p=state.top_p)
                probs = F.softmax(scores, dim=-1)
                next_tokens = torch.multinomial(probs, num_samples=1).squeeze(1)
            else:
                next_tokens = torch.argmax(scores, dim=-1)

            next_tokens = next_tokens.masked_fill(state.finished, state.pad_token_id)
            state.current_ids = torch.cat([state.current_ids, next_tokens.unsqueeze(1)], dim=1)
            state.generated_ids = torch.cat([state.generated_ids, next_tokens.unsqueeze(1)], dim=1)
            state.last_tokens = next_tokens
            state.step += 1

            if stream_callback is not None:
                stream_callback(next_tokens, cur_step)

            notify_generation_plugins(self, "on_generation_step", state, next_tokens, state.last_logits)

            if state.eos_token_id is not None:
                state.finished = state.finished | (next_tokens == state.eos_token_id)

            if stopping_criteria is not None and stopping_criteria(state.current_ids, state.all_scores):
                self.finish_generation(state)
                break

            if state.finished.all() or state.step >= state.max_new_tokens:
                self.finish_generation(state)
                break

        return state

    def finish_generation(self, state: GenerationState) -> GenerationState:
        """Finalize `state` (idempotent): release owned KV cache and fire `on_generation_end`."""
        if state.ended:
            return state
        state.ended = True
        state.paused = False
        if state.kv_owned and state.kv_state is not None:
            state.kv_state.release()
            state.kv_owned = False
        notify_generation_plugins(self, "on_generation_end", state)
        return state

    @torch.no_grad()
    def generate(
        self,
        input_ids: Optional[torch.LongTensor] = None,
        *,
        max_new_tokens: int = 200,
        min_new_tokens: int = 0,
        do_sample: bool = True,
        temperature: float = 1.0,
        top_k: int = 0,
        top_p: float = 0.9,
        repetition_penalty: float = 1.0,
        no_repeat_ngram_size: int = 0,
        num_return_sequences: int = 1,
        pad_token_id: Optional[int] = None,
        eos_token_id: Optional[int] = None,
        bos_token_id: Optional[int] = None,
        output_scores: bool = False,
        stopping_criteria: Optional[Callable[[torch.LongTensor, Optional[list]], bool]] = None,
        stream_callback: Optional[Callable[[torch.LongTensor, int], None]] = None,
        return_timing: bool = False,
        use_cache: bool = False,
        kv_state=None,
    ) -> Union[torch.LongTensor, Tuple]:
        """Generate token sequences autoregressively via `start_generation` + `step_generation`."""
        t0 = time.perf_counter() if return_timing else None
        state = self.start_generation(
            input_ids=input_ids,
            max_new_tokens=max_new_tokens,
            min_new_tokens=min_new_tokens,
            do_sample=do_sample,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            repetition_penalty=repetition_penalty,
            no_repeat_ngram_size=no_repeat_ngram_size,
            num_return_sequences=num_return_sequences,
            pad_token_id=pad_token_id,
            eos_token_id=eos_token_id,
            bos_token_id=bos_token_id,
            output_scores=output_scores,
            use_cache=use_cache,
            kv_state=kv_state,
        )
        try:
            if max_new_tokens > 0:
                self.step_generation(
                    state,
                    n_tokens=max_new_tokens,
                    stopping_criteria=stopping_criteria,
                    stream_callback=stream_callback,
                )
        finally:
            self.finish_generation(state)

        extras = []
        if output_scores:
            scores = torch.stack(state.all_scores, dim=1) if state.all_scores else torch.empty(
                (state.batch_size, 0, 0), device=state.current_ids.device
            )
            extras.append(scores)
        if return_timing:
            steps_done = state.current_ids.shape[1] - state.prompt_len
            tok_per_sec = (steps_done * state.batch_size) / max(time.perf_counter() - t0, 1e-9)
            extras.append(tok_per_sec)

        return (state.current_ids, *extras) if extras else state.current_ids

    def enforce_repetition_penalty_(
        self,
        lprobs: torch.Tensor,
        batch_size: int,
        num_beams: int,
        prev_output_tokens: torch.LongTensor,
        repetition_penalty: float,
    ) -> None:
        """In-place repetition penalty (CTRL, Keskar et al. 2019)."""
        for i in range(batch_size * num_beams):
            for token in set(prev_output_tokens[i].tolist()):
                if lprobs[i, token] < 0:
                    lprobs[i, token] *= repetition_penalty
                else:
                    lprobs[i, token] /= repetition_penalty

    def postprocess_next_token_scores(
        self,
        scores: torch.Tensor,
        input_ids: torch.LongTensor,
        no_repeat_ngram_size: int,
        cur_len: int,
        min_length: int,
        max_length: int,
        eos_token_id: Optional[int],
        repetition_penalty: float,
        batch_size: int,
        num_beams: int,
    ) -> torch.Tensor:
        if repetition_penalty != 1.0:
            self.enforce_repetition_penalty_(
                scores, batch_size, num_beams, input_ids, repetition_penalty
            )

        if eos_token_id is not None and cur_len < min_length:
            scores[:, eos_token_id] = float("-inf")

        if no_repeat_ngram_size > 0:
            banned = calc_banned_ngram_tokens(
                input_ids, batch_size * num_beams, no_repeat_ngram_size, cur_len
            )
            for i, banned_tokens in enumerate(banned):
                if banned_tokens:
                    scores[i, banned_tokens] = float("-inf")

        return scores
