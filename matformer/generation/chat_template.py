# matformer/generation/chat_template.py
from __future__ import annotations

import json
import re
from datetime import datetime
from functools import lru_cache

import jinja2
import jinja2.ext
import jinja2.meta
from jinja2.sandbox import ImmutableSandboxedEnvironment

_OPEN = chr(0xE000)
_CLOSE = chr(0xE001)
_CONT = chr(0xE002)
_END_CONT = chr(0xE003)
_CONTINUE_TAG = _CONT + "CONTINUE" + _END_CONT

_PROVIDED = frozenset({
    "messages", "tools", "documents", "add_generation_prompt",
    "bos_token", "eos_token", "unk_token", "pad_token", "padding_token", "mask_token",
    "sep_token", "cls_token", "additional_special_tokens", "raise_exception", "strftime_now",
})
_MESSAGE_FIELDS = frozenset({"content", "role", "name", "reasoning_content", "tool_calls",
                             "tool_call_name", "tool_call_arguments", "last_query_index",
                             "multi_step_tool", "loop"})


def _raise_exception(message):
    raise jinja2.TemplateError(message)


def _tojson(value, ensure_ascii=False, indent=None, separators=None, sort_keys=False):
    return json.dumps(value, ensure_ascii=ensure_ascii, indent=indent, separators=separators, sort_keys=sort_keys)


def _strftime_now(fmt):
    return datetime.now().strftime(fmt)


@lru_cache(maxsize=None)
def _compile(source):
    env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True,
                                        extensions=[jinja2.ext.loopcontrols])
    env.filters["tojson"] = _tojson
    env.globals["raise_exception"] = _raise_exception
    env.globals["strftime_now"] = _strftime_now
    return env.from_string(source)


@lru_cache(maxsize=None)
def _feature_names(source):
    try:
        ast = _compile(source).environment.parse(source)
        names = jinja2.meta.find_undeclared_variables(ast) - _PROVIDED - _MESSAGE_FIELDS - _assigned_names(source)
        return tuple(sorted(names))
    except Exception:
        return ()


def _assigned_names(source):
    ident = "[A-Za-z_][A-Za-z0-9_]*"
    names = set()
    for pattern in ("set[ ]+(" + ident + ")", "for[ ]+([A-Za-z0-9_, ]+?)[ ]in[ ]",
                    "macro[ ]+(" + ident + ")", "call[ ]+(" + ident + ")", "as[ ]+(" + ident + ")"):
        for found in re.findall(pattern, source):
            for piece in found.split(","):
                if piece := piece.strip():
                    names.add(piece)
    return names


class ChatTemplate:
    def __init__(self, source, special=None):
        if not source or not source.strip():
            raise ValueError("ChatTemplate needs a non-empty Jinja source.")
        self.source = source
        self.special = dict(special or {})
        self._compiled = _compile(source)
        self._segment_cache = {}

    @property
    def features(self):
        return list(_feature_names(self.source))

    @staticmethod
    def default_option(feature):
        return not feature.startswith("no_")

    def __bool__(self):
        return True

    def __repr__(self):
        return "ChatTemplate(features=" + repr(self.features) + ")"

    def _context(self, messages, tools, documents, add_generation_prompt, options):
        ctx = dict(self.special)
        ctx.setdefault("padding_token", self.special.get("pad_token"))
        for feature in self.features:
            ctx[feature] = self.default_option(feature)
        ctx.update(messages=messages, tools=tools, documents=documents,
                   add_generation_prompt=add_generation_prompt)
        ctx.update(options or {})
        return ctx

    def render(self, messages, tools=None, documents=None, add_generation_prompt=False,
               continue_final_message=False, options=None):
        field = continue_final_message if isinstance(continue_final_message, str) else "content"
        chat = messages
        if continue_final_message and messages:
            chat = [dict(m) for m in messages]
            if chat[-1].get(field) is None:
                raise ValueError("continue_final_message: last message has no " + repr(field) + " to continue.")
            chat[-1][field] = str(chat[-1][field]) + _CONTINUE_TAG
        rendered = self._compiled.render(**self._context(
            chat, tools, documents, add_generation_prompt and not continue_final_message, options))
        return _strip_continue_tag(rendered, str(messages[-1][field])) if continue_final_message else rendered

    def segments(self, messages, tools=None, documents=None, add_generation_prompt=False, options=None):
        real = [m.get("content") for m in messages]
        marked, sentinels = [], []
        for index, message in enumerate(messages):
            body = dict(message)
            sentinel = _OPEN + str(index) + _CLOSE if isinstance(body.get("content"), str) else None
            if sentinel is not None:
                body["content"] = sentinel
            elif body.get("content") is None:
                body["content"] = ""
            marked.append(body)
            sentinels.append(sentinel)
        try:
            rendered = self.render(marked, tools=tools, documents=documents,
                                   add_generation_prompt=add_generation_prompt, options=options)
        except Exception:
            return None
        pieces, cursor = [], 0
        for index, sentinel in enumerate(sentinels):
            if sentinel is None:
                pieces.append(("lit", rendered[cursor:]))
                cursor = len(rendered)
            else:
                hit = rendered.find(sentinel, cursor)
                if hit < 0:
                    return None
                pieces.append(("lit", rendered[cursor:hit]))
                cursor = hit + len(sentinel)
            pieces.append(("content", real[index]))
        if cursor < len(rendered):
            pieces.append(("lit", rendered[cursor:]))
        return pieces

    def _literal_ids(self, text, tokenize):
        if not text:
            return []
        if (cached := self._segment_cache.get(text)) is None:
            cached = list(tokenize(text))
            self._segment_cache[text] = cached
        return cached

    def encode(self, messages, tokenize, tools=None, documents=None, add_generation_prompt=False,
               continue_final_message=False, options=None):
        if continue_final_message:
            return self.encode_whole(messages, tokenize, tools=tools, documents=documents,
                                     options=options, continue_final_message=continue_final_message)
        split = self.segments(messages, tools=tools, documents=documents,
                              add_generation_prompt=add_generation_prompt, options=options)
        if split is None:
            return self.encode_whole(messages, tokenize, tools=tools, documents=documents,
                                     add_generation_prompt=add_generation_prompt, options=options)
        ids = []
        for kind, value in split:
            ids.extend(self._literal_ids(value, tokenize) if kind == "lit" else list(tokenize(value)))
        return ids

    def encode_whole(self, messages, tokenize, **render_kwargs):
        return list(tokenize(self.render(messages, **render_kwargs)))


def _strip_continue_tag(rendered, final_text):
    head = rendered.rfind(_CONTINUE_TAG)
    if head < 0:
        raise ValueError("continue_final_message: the final message did not survive the template.")
    cut = rendered[:head]
    tail = rendered[head + len(_CONTINUE_TAG):]
    return cut[:len(cut.rstrip())] if (tail.strip() and final_text.rstrip() not in cut) else cut
