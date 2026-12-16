# matformer/tasks/generation.py
import time
from typing import Optional, ClassVar
import torch
from matformer.tasks.task import MatformerTask, TaskConfig, top_k
from matformer.matformer_registry import registry
from matformer.dataclasses.tensors_dataclasses import PaddedTensor
from dataclasses import dataclass


@registry.register_dataclass("task", "generation", default=True)
@dataclass
class GenerationTaskConfig(TaskConfig):
    max_new_tokens:       int           = 200
    min_new_tokens:       int           = 0
    temperature:          float         = 1.0
    top_k:                int           = 0
    top_p:                float         = 0.9
    repetition_penalty:   float         = 1.0
    no_repeat_ngram_size: int           = 0
    do_sample:            bool          = True
    prompt:               Optional[str] = None
    # Chat template: off by default so plain continuation keeps working unchanged. When on and the
    # model has a template, an interactive request is one turn of a conversation and a batch row is
    # its chat-formatted prompt. The template owns bos/eos, so no boundary token is added twice.
    use_chat_template:    bool          = False
    system_prompt:        Optional[str] = None   # prepended as a system message (interactive + batch)
    add_generation_prompt: bool         = True   # end the prompt with the assistant header
    continue_final_message: bool        = False  # keep the last turn open so the model continues it
    chat_options:         Optional[dict] = None  # template toggles, ex. {"enable_thinking": false}
    stream:               bool          = True   # print tokens as they are produced (interactive)
    keep_context:         bool          = True   # interactive: every request continues the previous ones
    max_context_tokens:   Optional[int] = None   # left-trim of the kept context, default: the model window
    use_cache:            bool          = False  # paged KV cache: needs an attention that reads it
                                                 # (--attention flash_kv / sdpa_kv / flashinfer)
    max_kv_tokens:        Optional[int] = None   # conversation budget the cache is reserved for
    topk_present:         int           = 5      # interactive: keep the top-k candidates of every
                                                 # generated token, so a UI can hover one and see
                                                 # what the model had instead of it. 0 = plain text
                                                 # (fastest), -1 = the whole vocabulary

    _basic_fields: ClassVar[tuple] = (
        "max_new_tokens", "temperature", "top_p", "top_k", "do_sample",
        "repetition_penalty", "keep_context", "stream", "use_chat_template",
        "topk_present", "presentation",
    )
    _non_live_fields: ClassVar[frozenset] = TaskConfig._non_live_fields | {"prompt"}
    _GENERATE_FIELDS: ClassVar[tuple] = (
        "max_new_tokens", "min_new_tokens", "temperature", "top_k",
        "top_p", "repetition_penalty", "no_repeat_ngram_size", "do_sample",
    )

    def generate_kwargs(self) -> dict:
        return {k: getattr(self, k) for k in self._GENERATE_FIELDS}

@registry.register("task", "generation", "default")
class GenerationTask(MatformerTask):
    """Autoregressive generation: one decoded text per item of the batch.

    Streaming is enabled by passing stream_callback to the task (see MatformerTask.__call__):
    it receives (next_tokens, step) after every decoding step, so a UI can print tokens as
    they are produced.

    With config.keep_context the task owns a running context: what was asked and what was
    answered stays in front of the next prompt, and only the newly produced text is returned.
    clear() throws it away. The chat plumbing (system prompt, template) is stored but not
    applied yet: applying it needs the tokenizer's template, which is the next step.
    """

    def begin_task(self):
        super().begin_task()
        self.reset()

    def reset(self):
        if getattr(self, "gen_state", None) is not None and not self.gen_state.ended:
            try:
                self.model.model.finish_generation(self.gen_state)
            except Exception:
                pass
        self.gen_state = None
        self.context = None
        self.kv_state = None
        self.messages = []          # committed chat turns (chat template mode only)
        self._pending_user = None   # the user turn whose reply is being generated
        self.rendered_prompt = None  # the exact templated prompt last sent (shown/hidden by the GUI)
        self._step_base_context = None
        self._step_keeping = False
        self._step_reused_kv = False
        self._step_base_msg_count = 0

    @property
    def context_tokens(self) -> int:
        if self.chat_mode:
            if not getattr(self, "messages", None):
                return 0
            messages = self._chat_messages()
            tok = getattr(self.model, "tokenizer", None)
            template = getattr(self.model, "chat_template", None)
            if template is not None and tok is not None and hasattr(tok, "encode_tokens"):
                try:
                    ids = template.encode(
                        messages, tok.encode_tokens,
                        add_generation_prompt=False,
                        continue_final_message=False,
                        options=self.config.chat_options or None,
                    )
                    return len(ids)
                except Exception:
                    pass
            if tok is not None:
                total = 0
                for msg in messages:
                    content = str(msg.get("content") or "")
                    if hasattr(tok, "encode_tokens"):
                        total += len(tok.encode_tokens(content))
                    else:
                        enc = tok.encode(content, add_bos=False, add_eos=False)
                        raw = enc["input_ids"] if isinstance(enc, dict) else enc
                        total += len(raw[0]) if (raw and isinstance(raw[0], (list, tuple))) else len(raw)
                return total
            return 0
        return 0 if self.context is None else int(self.context.numel())

    def window(self) -> int:
        if self.config.max_context_tokens:
            return int(self.config.max_context_tokens)
        max_pos = getattr(self.model.config, 'max_position_embeddings', None) or 0
        return max(0, int(max_pos) - int(self.config.max_new_tokens))

    def show_context(self) -> str:
        if not self.config.keep_context:
            return "context is off: every request starts fresh ('set keep_context true' to keep it)"
        n_tok = self.context_tokens
        if self.chat_mode:
            n_msgs = len(getattr(self, "messages", None) or [])
            return f"{n_tok} tokens in context ({n_msgs} messages, {n_msgs // 2} turn(s), chat mode)"
        cached = f", {self.kv_state.lengths[0]} of them cached" if self.kv_state is not None else ''
        return f"{n_tok} tokens in context{cached}"

    def clear(self) -> str:
        if getattr(self, "gen_state", None) is not None and not self.gen_state.ended:
            try:
                self.model.model.finish_generation(self.gen_state)
            except Exception:
                pass
        self.gen_state = None
        self.context, self.status = None, ""
        self.messages, self._pending_user, self.rendered_prompt = [], None, None
        self._step_base_context = None
        self._step_keeping = False
        self._step_reused_kv = False
        self._step_base_msg_count = 0
        if self.kv_state is not None:
            self.kv_state.release()
            self.kv_state = None
        return "context cleared" + (" (keep_context is off, so nothing was kept)"
                                    if not self.config.keep_context else "")

    def kv_budget(self) -> int:
        """Tokens of conversation the cache is reserved for: the window the context will ever
        need, so that no turn has to reallocate it behind the running state."""
        window = self.config.max_kv_tokens or self.config.max_context_tokens \
            or getattr(self.model.config, 'max_position_embeddings', None) or 0
        return int(window) + int(self.config.max_new_tokens)

    def set_system_prompt(self, text) -> str:
        """Set/clear the system message prepended to a conversation (interactive and batch)."""
        self.system_prompt = text or None
        return f"system prompt {'cleared' if not text else 'set'}"

    def set_chat_template(self, text) -> str:
        """off/none clears use of the template; on/default uses the model's own; anything else is an
        inline Jinja source or a .jinja path, installed onto the model as an override."""
        value = (text or '').strip()
        if value.lower() in ('', 'off', 'none', 'false'):
            self.config.use_chat_template = False
            return "chat template off: generation stays plain"
        if value.lower() in ('on', 'default', 'true'):
            self.config.use_chat_template = True
            has = bool(getattr(self.model, 'chat_template', None))
            return f"chat template on (model template: {'available' if has else 'missing'})"
        from pathlib import Path
        source = Path(value).read_text(encoding='utf-8') if Path(value).is_file() else value
        self.model.set_chat_template(source)
        self.config.use_chat_template = True
        return "chat template override applied"

    # --- chat template turns ----------------------------------------------------------------
    @property
    def chat_mode(self) -> bool:
        """True when a conversation is rendered through the model's template this run."""
        return bool(self.config.use_chat_template and getattr(self.model, 'chat_template', None))

    def _system_prompt(self):
        return getattr(self, 'system_prompt', None) or self.config.system_prompt

    def _chat_messages(self, user_text=None):
        """The conversation so far as {role, content} dicts: optional system prompt, committed
        turns, and (when given) the new user turn not yet committed."""
        messages = []
        if self._system_prompt():
            messages.append({"role": "system", "content": self._system_prompt()})
        messages.extend(self.messages)
        if user_text is not None:
            messages.append({"role": "user", "content": str(user_text)})
        return messages

    def build_chat_batch(self, texts):
        """One interactive turn: history + this user text rendered by the template. The text is
        remembered so process_batch can commit the exchange once the reply is generated."""
        self.ensure_began()   # reset() initialises the chat buffers on first use
        template = self.model.chat_template
        messages = self._chat_messages(texts[0])
        options = self.config.chat_options or None
        self.rendered_prompt = template.render(
            messages, add_generation_prompt=self.config.add_generation_prompt,
            continue_final_message=self.config.continue_final_message, options=options)
        ids = template.encode(
            messages, self.model.tokenizer.encode_tokens,
            add_generation_prompt=self.config.add_generation_prompt,
            continue_final_message=self.config.continue_final_message, options=options)
        self._pending_user = str(texts[0])
        pad = getattr(self.model.tokenizer.config, 'pad_token_id', None) or 0
        return PaddedTensor.from_rows([torch.tensor(ids, dtype=torch.long)], pad_value=pad)

    def _with_context(self, batch):
        """Rebuild the batch with the kept context in front of every row."""
        pad = getattr(self.model.tokenizer.config, 'pad_token_id', None) or 0
        rows = [torch.cat([self.context.to(row.device), row]) for row in batch.pad().detach()]
        return PaddedTensor.from_rows(rows, pad_value=pad)

    def _continue(self, batch):
        """The turn to feed when the conversation is cached: only what is new, since the state
        already holds everything before it. A state that no longer matches the context (first
        turn, context trimmed away, cache cleared) starts over with the whole thing."""
        rows = batch.pad().detach()
        if self.kv_state is not None and self.context is not None \
                and self.kv_state.lengths[0] == int(self.context.numel()) \
                and len(rows) == len(self.kv_state.lengths):
            return batch, self.kv_state, True
        if self.kv_state is not None:
            self.kv_state.release()    # that conversation is over: give its pages back
        pad = getattr(self.model.tokenizer.config, 'pad_token_id', None) or 0
        rows = [torch.cat([self.context.to(row.device), row]) if self.context is not None else row
                for row in rows]
        batch = PaddedTensor.from_rows(rows, pad_value=pad)
        state = self.model.model.paged_cache(self.kv_budget()).new_state(len(rows))
        return batch, state, False

    def process_batch(self, batch):
        if self.interactive and self.runtime.dp_world_size > 1:
            raise RuntimeError(
                "Interactive generation is not supported under data-parallel multi-GPU execution "
                "(use device_count=1 for interactive mode, or dataset/annotate mode for multi-GPU)."
            )
        if getattr(self, "gen_state", None) is not None and not self.gen_state.ended:
            self.model.model.finish_generation(self.gen_state)
            self.gen_state = None
        # In chat mode the conversation lives in self.messages, so the token-context accumulator is
        # off: each turn is re-rendered by the template. Plain mode keeps the old behaviour.
        keeping = self.config.keep_context and self.interactive and not self.chat_mode
        caching = keeping and self.config.use_cache
        reused_kv = False
        if caching:
            batch, self.kv_state, reused_kv = self._continue(batch)
        elif keeping and self.context is not None:
            batch = self._with_context(batch)
        prompt_len = int((~batch.pad().padding_mask).sum(-1).max())
        first = []
        callback = self.stream_callback

        def stream(next_tokens, step):
            if not first:
                first.append(time.perf_counter())
            if callback is not None:
                callback(next_tokens, step)

        started = time.perf_counter()
        detailed = self.interactive and (
            self.config.topk_present != 0 or self.config.presentation in ("probs", "full")
        )
        if self.interactive and hasattr(self.model.model, "start_generation"):
            if getattr(self, "gen_state", None) is not None and not self.gen_state.ended:
                self.model.model.finish_generation(self.gen_state)
            self._step_base_context = self.context
            self._step_base_msg_count = len(self.messages)
            self._step_keeping = keeping
            self._step_reused_kv = reused_kv
            state = self.model.model.start_generation(
                input_ids=batch,
                use_cache=self.config.use_cache,
                kv_state=self.kv_state,
                output_scores=detailed,
                paused=False,
                **self.config.generate_kwargs(),
            )
            self.gen_state = state
            paused_exc = None
            try:
                if state.max_new_tokens > 0:
                    self.model.model.step_generation(
                        state,
                        n_tokens=state.max_new_tokens,
                        stream_callback=stream,
                    )
            except Exception as exc:
                if type(exc).__name__ == "TaskPaused":
                    state.paused = True
                    self._sync_step_context()
                    paused_exc = exc
                else:
                    self.model.model.finish_generation(state)
                    raise
            if paused_exc is not None:
                raise paused_exc
            self.model.model.finish_generation(state)
            ids = state.current_ids
            scores = (
                torch.stack(state.all_scores, dim=1)
                if (detailed and state.all_scores)
                else (torch.empty((state.batch_size, 0, 0), device=ids.device) if detailed else None)
            )
        else:
            generated = self.model.model.generate(
                input_ids=batch,
                stream_callback=stream,
                output_scores=detailed, return_timing=False, use_cache=self.config.use_cache,
                kv_state=self.kv_state,
                **self.config.generate_kwargs(),
            )
            ids, scores = generated if detailed else (generated, None)
        new_tokens = int(ids.shape[-1] - prompt_len)
        ended = time.perf_counter()
        self.metrics = {'in_tokens': prompt_len, 'new_tokens': new_tokens,
                        'prefill_tokens': prompt_len, 'prefill_seconds': max(first[0] - started, 1e-9)
                        if first else ended - started}
        if new_tokens and first:
            self.metrics.update(decode_tokens=new_tokens, decode_seconds=max(ended - first[0], 1e-9))
        if keeping:
            whole = (torch.cat([self.context.to(ids.device), ids[0]])
                     if (reused_kv and self.context is not None) else ids[0])
            window = self.window()
            self.context = (whole[-window:] if window > 0 and whole.numel() > window else whole).detach()
            self.status = f"ctx {self.context_tokens} tok"
        rows = ids[:, prompt_len:] if (keeping or self.chat_mode) else ids
        # Never show the stop token itself: trim trailing eos/pad ids from the answer before decoding.
        eos = getattr(self.model.tokenizer.config, 'eos_token_id', None)
        pad = getattr(self.model.tokenizer.config, 'pad_token_id', None)
        stops = {token for token in (eos, pad) if token is not None}

        def _visible(row):
            seq = row.tolist()
            while seq and seq[-1] in stops:
                seq.pop()
            return seq
        texts = [self.model.tokenizer.decode(_visible(row)) for row in rows]
        if self.chat_mode and self.interactive and self._pending_user is not None:
            # Commit the exchange so the next turn sees it. Only the assistant scoring is kept out;
            # the user text and the reply are what a conversation is made of.
            if self.config.keep_context:
                self.messages.append({"role": "user", "content": self._pending_user})
                self.messages.append({"role": "assistant", "content": texts[0] if texts else ""})
                self.status = f"chat: {len(self.messages)} messages ({self.context_tokens} tok)"
            self._pending_user = None
        if detailed:
            return batch, [self._candidates(row, scores[i], texts[i])
                           for i, row in enumerate(ids[:, prompt_len:])]
        return batch, texts

    def _candidates(self, row, step_logits, text):
        """The text the model wrote, next to what it could have written: the surface form of every
        generated token and the probability of its top-k. Kept hidden until a UI asks for it."""
        if step_logits is None or step_logits.numel() == 0:
            return {'generated': text, 'tokens': [], 'pieces': []}
        want_k = self.config.topk_present if self.config.topk_present != 0 else 5
        k = top_k(want_k, step_logits.shape[-1])
        probs = torch.softmax(step_logits.float(), dim=-1)
        values, indices = probs.topk(k, dim=-1)
        ids = row.tolist()
        pieces, previous = [], ''
        for end in range(1, len(ids) + 1):
            whole = self.model.tokenizer.decode(ids[:end])
            pieces.append(whole[len(previous):])
            previous = whole
        return {'generated': text, 'tokens': self.model.tokenizer.tokens(ids),
                'pieces': pieces, 'topk_ids': indices, 'topk_probs': values}

    def step_candidates_rows(self) -> Optional[list]:
        state = getattr(self, "gen_state", None)
        if state is None or not getattr(state, "all_scores", None):
            return None
        scores = torch.stack(state.all_scores, dim=1)
        gen_row = state.generated_ids[0]
        if scores.shape[1] == 0 or gen_row.numel() == 0:
            return None
        text = self._decoded_generated(state)
        return [self._candidates(gen_row, scores[0], text)]

    def present(self, rows) -> Optional[str]:
        if self.config.presentation == 'full' or not rows:
            return None
        if not isinstance(rows[0], dict):
            return '\n'.join(str(row) for row in rows)
        return rows[0]['generated']

    # --- step-by-step resumable generation --------------------------------------------------
    def _visible_ids(self, seq_tensor) -> list:
        tok_cfg = getattr(getattr(self.model, "tokenizer", None), "config", None)
        eos = getattr(tok_cfg, "eos_token_id", None)
        pad = getattr(tok_cfg, "pad_token_id", None)
        stops = {t for t in (eos, pad) if t is not None}
        seq = seq_tensor.tolist()
        while seq and seq[-1] in stops:
            seq.pop()
        return seq

    def _decoded_generated(self, state) -> str:
        tok = getattr(self.model, "tokenizer", None)
        if state is None or not state.generated_ids.numel():
            return ""
        vis_ids = self._visible_ids(state.generated_ids[0])
        return tok.decode(vis_ids) if (tok is not None and vis_ids) else ""

    def _sync_step_context(self) -> None:
        state = getattr(self, "gen_state", None)
        if state is None or not self.config.keep_context:
            return
        if getattr(self, "_step_keeping", False):
            ids0 = state.current_ids[0]
            base = getattr(self, "_step_base_context", None)
            whole = (torch.cat([base.to(ids0.device), ids0])
                     if (getattr(self, "_step_reused_kv", False) and base is not None) else ids0)
            window = self.window()
            self.context = (whole[-window:] if window > 0 and whole.numel() > window else whole).detach()
            self.status = f"ctx {self.context_tokens} tok"
        elif self.chat_mode and self._pending_user is not None:
            base_n = getattr(self, "_step_base_msg_count", len(self.messages))
            reply = self._decoded_generated(state)
            self.messages[base_n:] = [
                {"role": "user", "content": self._pending_user},
                {"role": "assistant", "content": reply},
            ]
            self.status = f"chat: {len(self.messages)} messages ({self.context_tokens} tok)"
            if state.ended:
                self._pending_user = None

    def generation_state_dict(self, new_text: Optional[str] = None) -> dict:
        state = getattr(self, "gen_state", None)
        delta = "" if new_text is None else str(new_text)
        if state is None:
            return {
                "active": False,
                "paused": False,
                "finished": False,
                "ended": False,
                "step": 0,
                "max_new_tokens": int(self.config.max_new_tokens),
                "prompt_len": 0,
                "generation_id": None,
                "generated": "",
                "text": "",
                "new_text": delta,
                "token_ids": [],
                "tokens": [],
                "last_token_id": None,
                "last_token": None,
            }
        tok = getattr(self.model, "tokenizer", None)
        gen_ids = state.generated_ids[0].tolist() if state.generated_ids.numel() else []
        generated = self._decoded_generated(state)
        last_tid = int(state.last_tokens[0].item()) if state.last_tokens is not None else None
        last_tok = tok.decode([last_tid]) if (tok is not None and last_tid is not None) else (str(last_tid) if last_tid is not None else None)
        pieces = []
        if tok is not None and gen_ids:
            try:
                pieces = list(tok.tokens(gen_ids))
            except Exception:
                pieces = [tok.decode([i]) for i in gen_ids]
        out = {
            "active": not state.ended,
            "paused": bool(state.paused),
            "finished": bool(state.is_finished),
            "ended": bool(state.ended),
            "step": int(state.step),
            "max_new_tokens": int(state.max_new_tokens),
            "prompt_len": int(state.prompt_len),
            "generation_id": state.generation_id,
            "generated": generated,
            "text": generated,
            "new_text": delta,
            "token_ids": gen_ids,
            "tokens": pieces,
            "last_token_id": last_tid,
            "last_token": last_tok,
        }
        if state.last_logits is not None and state.last_logits.numel():
            probs = torch.softmax(state.last_logits[0].float(), dim=-1)
            k = min(5, int(probs.shape[-1]))
            vals, idxs = probs.topk(k)
            out["topk"] = [
                {
                    "token_id": int(i),
                    "token": (tok.decode([int(i)]) if tok is not None else str(int(i))),
                    "prob": float(v),
                }
                for i, v in zip(idxs.tolist(), vals.tolist())
            ]
        return out

    def start_step(self, batch, **overrides):
        self.ensure_began()
        if getattr(self, "gen_state", None) is not None and not self.gen_state.ended:
            self.model.model.finish_generation(self.gen_state)
            self._sync_step_context()
        keeping = bool(self.config.keep_context and not self.chat_mode)
        caching = keeping and bool(self.config.use_cache)
        self._step_base_context = self.context
        self._step_base_msg_count = len(self.messages)
        self._step_keeping = keeping
        self._step_reused_kv = False
        if caching:
            batch, self.kv_state, self._step_reused_kv = self._continue(batch)
        elif keeping and self.context is not None:
            batch = self._with_context(batch)
        kwargs = {**self.config.generate_kwargs(), **{k: v for k, v in overrides.items() if v is not None}}
        detailed = self.config.topk_present != 0 or self.config.presentation in ("probs", "full")
        self.gen_state = self.model.model.start_generation(
            input_ids=batch,
            use_cache=self.config.use_cache,
            kv_state=self.kv_state,
            output_scores=detailed,
            paused=True,
            **kwargs,
        )
        return self.gen_state

    def step(self, batch=None, n_tokens: int = 1, stream_callback=None, **overrides) -> dict:
        self.ensure_began()
        if batch is not None:
            self.start_step(batch, **overrides)
        if getattr(self, "gen_state", None) is None:
            raise RuntimeError("No active generation: provide a prompt to start one.")
        prev_text = self._decoded_generated(self.gen_state)
        if not self.gen_state.ended and int(n_tokens) > 0:
            self.gen_state.paused = False
            self.model.model.step_generation(
                self.gen_state,
                n_tokens=int(n_tokens),
                stream_callback=stream_callback,
            )
            if not self.gen_state.ended:
                self.gen_state.paused = True
            self._sync_step_context()
        full_text = self._decoded_generated(self.gen_state)
        delta = full_text[len(prev_text):] if full_text.startswith(prev_text) else full_text
        return self.generation_state_dict(new_text=delta)

    def pause(self) -> dict:
        self.ensure_began()
        if getattr(self, "gen_state", None) is not None and not self.gen_state.ended:
            self.gen_state.paused = True
            self._sync_step_context()
        return self.generation_state_dict(new_text="")

    def resume(self, n_tokens: Optional[int] = None, stream_callback=None) -> dict:
        self.ensure_began()
        state = getattr(self, "gen_state", None)
        if state is None:
            raise RuntimeError("No active generation to resume.")
        prev_text = self._decoded_generated(state)
        state.paused = False
        remaining = (
            max(0, state.max_new_tokens - state.step) if n_tokens is None else max(0, int(n_tokens))
        )
        if remaining > 0 and not state.ended:
            self.model.model.step_generation(
                state, n_tokens=remaining, stream_callback=stream_callback
            )
            if n_tokens is not None and not state.ended:
                state.paused = True
            self._sync_step_context()
        full_text = self._decoded_generated(state)
        delta = full_text[len(prev_text):] if full_text.startswith(prev_text) else full_text
        return self.generation_state_dict(new_text=delta)


@registry.register_documentation("task", "generation")
class GenerationTaskDoc:
    short_description = """Autoregressive text generation and interactive chat with streaming, sampling controls, and optional paged KV cache."""
    docstring = """
    `generation` drives autoregressive decoding for [[registry:model.language_model | language models]], either over a dataset or inside an interactive console session (`python3 run_task.py --model hf://... --task generation -i`).

    It exposes standard sampling controls (`temperature`, `top_k`, `top_p`, `repetition_penalty`, `no_repeat_ngram_size`, `do_sample`, `max_new_tokens`, `min_new_tokens`) alongside interactive features:

    * **Streaming & stepping**: `stream: true` emits tokens as they are produced (or delivers them to a UI `stream_callback`), and step-wise `pause()` / `resume()` lets you inspect or steer mid-generation.
    * **Conversation & chat templates**: `keep_context: true` preserves multi-turn history (left-trimmed to `max_context_tokens`), while `use_chat_template: true` formats turns with the model's Jinja chat template and optional `system_prompt`.
    * **Paged KV cache**: `use_cache: true` enables Matformer's paged KV cache (requires a KV-capable attention kernel such as `flash_kv`, `sdpa_kv`, or `flashinfer`).
    * **Candidate inspection**: `topk_present` records the top-k token alternatives at every generated step (`0` for plain text only, `-1` for the full vocabulary).

    ```yaml
    task:
      - name: chat
        type: generation
        max_new_tokens: 200
        temperature: 0.8
        top_p: 0.95
        stream: true
        keep_context: true
    ```
    """

