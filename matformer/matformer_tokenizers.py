#matformer/matformer_tokenizers.py
from __future__ import annotations

import json
import threading
import warnings
from pathlib import Path
from typing import Any

import torch
from matformer.dataclasses.model_dataclasses import TokenizerConfig
from matformer.matformer_registry import registry

@registry.register("tokenizer", "huggingface", "default", priority=0)
class MatformerTokenizer:
    """
    This is an abstract tokenizer that will wrap other tokenizers (such as a ByteLevelTokenizer or an huggingface-compatible tokenizer)
    to adapt it to the logic of the Matformer architecture.
    The best way to initialize is to provide a TokenizerConfig: the module will take care to initialize the tokenizer 
    Alternatively, it is also possible to directly pass a tokenizer as argument. It will work with HF tokenizers, but to be used with other tokenizers, it is 
    user's responsability to do the check.

    Args:
        config (TokenizerConfig): tokenizer configuration dataclass
        tokenizer (optional): any tokenizer module (HF-compatible)
        reload_hf_cfg (bool): instead of the special tokens id and vocab size provided in the config, reload them from the HF tokenizer
        max_seq_len (optional, int): if set, truncates the sequence at max_seq_len
        return_tensors (bool or str): if True/"pt", encode returns HF-style padded torch tensors; if "padded_tensor" or
            "unpadded_tensor", encode returns a matformer PaddedTensor/UnpaddedTensor instead (padding_mask is derived
            from the attention_mask, never from comparing token ids, so it stays correct even when pad_token_id == eos_token_id)
    """

    TENSOR_TYPE = "pt"
    SPECIAL_TOKENS = ("bos_token", "eos_token", "pad_token", "mask_token")
    chat_template = None
    supports_word_mapping: bool = True

    def __init__(
        self,
        config: TokenizerConfig | None = None,
        tokenizer: Any = None,
        reload_hf_cfg: bool = False,
        max_seq_len: int | None = None,
        return_tensors: bool | str = False,
    ) -> None:
        """Build the tokenizer from a config or from an existing tokenizer (see class docstring)."""
        self.config = config
        self.max_seq_len = max_seq_len

        if isinstance(return_tensors, bool):
            self.return_tensors = self.TENSOR_TYPE if return_tensors else None
        else:
            assert return_tensors in (self.TENSOR_TYPE, "padded_tensor", "unpadded_tensor"), (
                f"return_tensors must be a bool, '{self.TENSOR_TYPE}', 'padded_tensor' or 'unpadded_tensor', "
                f"got {return_tensors!r}"
            )
            self.return_tensors = return_tensors

        if config:
            if config.pretrained_name is None:
                self.tokenizer = None
            else:
                self.tokenizer = self._load_backend(config.pretrained_name)
                if reload_hf_cfg:
                    self._reload_huggingface_config()
                else:
                    self._sync_from_backend()
        else:
            assert tokenizer is not None
            self.tokenizer = self._load_backend(tokenizer)
            self._reload_huggingface_config()

    def _sync_from_backend(self) -> None:
        """Fill the special token ids missing in the config using the backend."""
        missing = [name for name in self.SPECIAL_TOKENS if getattr(self.config, f"{name}_id", None) is None]
        if not missing:
            return
        names = dict(getattr(self.tokenizer, 'special_tokens_map', None) or {})
        names.update({name: getattr(self.tokenizer, name, None) for name in self.SPECIAL_TOKENS})
        if not any(names.get(name) for name in missing):
            names.update(self._tokenizer_config())
        for name in missing:
            token = names.get(name)
            token = next((t for t in token if isinstance(t, str)), None) if isinstance(token, list) else token
            if token:
                setattr(self.config, f"{name}_id", self.token_id(token))

    def _tokenizer_config(self) -> dict:
        """Read tokenizer_config.json from the local folder or the hub."""
        source = getattr(self.tokenizer, 'name_or_path', None)
        if not source:
            return {}
        path = Path(source)
        if not path.is_dir():
            from huggingface_hub import hf_hub_download
            path = Path(hf_hub_download(source, 'tokenizer_config.json')).parent
        path = path / 'tokenizer_config.json'
        return json.loads(path.read_text()) if path.exists() else {}

    def token_id(self, token: str) -> int | None:
        """Id of a token string (None if the backend can't convert).

        Args:
            token: the token as a string, e.g. "<eos>".
        """
        convert = getattr(self.tokenizer, 'convert_tokens_to_ids', None)
        return convert(token) if convert is not None else None

    def _load_backend(self, source: Any) -> Any:
        """Load the underlying tokenizer from a pretrained name, or return it if already built."""
        if isinstance(source, str):
            from transformers import AutoTokenizer
            return AutoTokenizer.from_pretrained(source, trust_remote_code=True)
        return source

    def _reload_huggingface_config(self) -> None:
        """Rebuild the config (special token ids, vocab size) from the HF tokenizer."""
        self.config = TokenizerConfig.from_dict(
            {
                "type": "huggingface",
                "pretrained_name": self.tokenizer.name_or_path,
                "bos_token_id": self.tokenizer.bos_token_id or 0,
                "eos_token_id": self.tokenizer.eos_token_id or 0,
                "pad_token_id": self.tokenizer.pad_token_id or 0,
                "mask_token_id": self.tokenizer.mask_token_id or 0,
                "vocab_size": self.tokenizer.vocab_size,
            }
        )

    @classmethod
    def from_huggingface(cls, repo: str) -> MatformerTokenizer:
        """Make a tokenizer from a HF repo.

        Args:
            repo: HF repo name or local path.
        """
        from transformers import AutoTokenizer
        return cls(tokenizer=AutoTokenizer.from_pretrained(repo))

    def _add_special_tokens(self, seq: list[int], add_bos: bool, add_eos: bool) -> list[int]:
        """Put bos/eos around a sequence of ids."""
        if add_bos and self.config.bos_token_id is not None:
            seq = [self.config.bos_token_id] + seq
        if add_eos and self.config.eos_token_id is not None:
            seq = seq + [self.config.eos_token_id]
        return seq

    def chat_specials(self) -> dict:
        """Special tokens (bos, eos, ...) as strings, for chat templates."""
        specials = {}
        for name in self.SPECIAL_TOKENS:
            token_id = getattr(self.config, f"{name}_id", None)
            if token_id is None:
                continue
            surface = getattr(self.tokenizer, "convert_ids_to_tokens", None)
            specials[name] = surface(token_id) if surface is not None else self.decode([token_id])
        return specials

    def encode_tokens(self, text: str) -> list[int]:
        """Ids of a single text, no bos/eos.

        Args:
            text: the string to tokenize.
        """
        return self.encode(text, add_bos=False, add_eos=False)["input_ids"][0]

    def compare_with(self, other: MatformerTokenizer, texts: list[str]) -> list[dict[str, Any]]:
        """Compare token ids produced by self and another tokenizer on each text."""
        rows: list[dict[str, Any]] = []
        for sample in texts:
            a, b = list(self.encode_tokens(sample)), list(other.encode_tokens(sample))
            diff = next(
                (i for i, (x, y) in enumerate(zip(a, b)) if x != y),
                min(len(a), len(b)) if len(a) != len(b) else None,
            )
            rows.append({
                "text": sample,
                "match": a == b,
                "left_len": len(a),
                "right_len": len(b),
                "first_difference": "" if diff is None else diff,
            })
        return rows

    def _format_chat_inputs(
        self,
        text: str | list[str] | list[dict] | list[list[dict]],
        system_prompt: str | None = None,
        add_generation_prompt: bool = False,
        chat_options: dict | None = None,
    ) -> list[str]:
        if self.chat_template is None:
            raise ValueError(
                "apply_chat_template=True requires a chat_template on the tokenizer, "
                "but self.chat_template is None."
            )
        if isinstance(text, str):
            conversations = [[{"role": "user", "content": text}]]
        elif not text:
            conversations = []
        elif isinstance(text[0], dict):
            conversations = [text]
        elif isinstance(text[0], list):
            conversations = text
        else:
            conversations = [[{"role": "user", "content": t}] for t in text]

        rendered = []
        for messages in conversations:
            msgs = list(messages)
            if system_prompt:
                msgs = [{"role": "system", "content": system_prompt}, *msgs]
            rendered.append(
                self.chat_template.render(
                    msgs,
                    add_generation_prompt=add_generation_prompt,
                    options=chat_options,
                )
            )
        return rendered

    def encode(
        self,
        text: str | list[str] | list[dict] | list[list[dict]],
        max_length: int | None = None,
        add_eos: bool = False,
        add_bos: bool = False,
        return_offsets_mapping: bool = False,
        is_split_into_words: bool = False,
        return_word_ids: bool = False,
        apply_chat_template: bool = False,
        system_prompt: str | None = None,
        add_generation_prompt: bool = False,
        chat_options: dict | None = None,
    ) -> dict:
        """Tokenize text, returns a dict with input_ids, attention_mask, offset_mapping, was_truncated, word_ids."""
        if apply_chat_template:
            if is_split_into_words:
                raise ValueError("apply_chat_template cannot be combined with is_split_into_words")
            text = self._format_chat_inputs(
                text,
                system_prompt=system_prompt,
                add_generation_prompt=add_generation_prompt,
                chat_options=chat_options,
            )
            add_bos = False
            add_eos = False
        elif isinstance(text, str):
            text = [text]
        elif is_split_into_words and text and isinstance(text[0], str):
            text = [text]

        max_len = max_length or self.max_seq_len

        if self.return_tensors:
            assert max_len is not None, "max_seq_len must be set at initialization when return_tensors=True"
        if return_word_ids and self.return_tensors:
            raise ValueError(
                "return_word_ids is only supported in list mode: padding/unpadding would move the "
                "tokens away from the word they were aligned to"
            )

        kwargs = dict(
            return_offsets_mapping=return_offsets_mapping,
            return_tensors=(self.TENSOR_TYPE if self.return_tensors else None),
        )
        if is_split_into_words:
            kwargs["is_split_into_words"] = True
        if self.return_tensors:
            kwargs.update(padding="max_length", max_length=max_len - int(add_bos) - int(add_eos), truncation=True)

        encoded = self.tokenizer(text, add_special_tokens=False, **kwargs)
        input_ids = encoded["input_ids"]
        attention_mask = encoded.get("attention_mask", None)
        word_ids = None
        if return_word_ids:
            if not hasattr(encoded, "word_ids"):
                raise NotImplementedError(
                    f"{type(self.tokenizer).__name__} does not expose word_ids; word-level label "
                    f"alignment needs a fast HuggingFace tokenizer"
                )
            word_ids = [encoded.word_ids(index) for index in range(len(input_ids))]
        if torch.is_tensor(input_ids) and input_ids.dtype != torch.long:
            input_ids = input_ids.long()
        if torch.is_tensor(attention_mask) and attention_mask.dtype != torch.long:
            attention_mask = attention_mask.long()

        if self.return_tensors:
            B = input_ids.shape[0]
            if attention_mask is None:
                attention_mask = torch.ones_like(input_ids)
            if add_bos:
                input_ids = torch.cat([torch.full((B, 1), self.config.bos_token_id, dtype=input_ids.dtype), input_ids], dim=1)
                attention_mask = torch.cat([torch.ones(B, 1, dtype=attention_mask.dtype), attention_mask], dim=1)
            if add_eos:
                input_ids = torch.cat([input_ids, torch.full((B, 1), self.config.eos_token_id, dtype=input_ids.dtype)], dim=1)
                attention_mask = torch.cat([attention_mask, torch.ones(B, 1, dtype=attention_mask.dtype)], dim=1)
            if add_bos or add_eos:
                input_ids = input_ids[:, :max_len]
                attention_mask = attention_mask[:, :max_len]

            if self.return_tensors in ("padded_tensor", "unpadded_tensor"):
                from matformer.dataclasses.tensors_dataclasses import PaddedTensor
                padded = PaddedTensor(tensor=input_ids, padding_mask=~attention_mask.bool())
                result = padded.unpad() if self.return_tensors == "unpadded_tensor" else padded

                return {
                    "input_ids": result,
                    "offset_mapping": encoded.get("offset_mapping", None),
                    "was_truncated": max_len is not None,
                    "attention_mask": None,
                }
        else:
            for i, seq in enumerate(input_ids):
                input_ids[i] = self._add_special_tokens(seq, add_bos, add_eos)
                if max_len:
                    input_ids[i] = input_ids[i][:max_len]
            if word_ids is not None:
                word_ids = [([None] * int(add_bos) + wids + [None] * int(add_eos))[:max_len]
                            for wids in word_ids]

        return {
            "input_ids": input_ids,
            "offset_mapping": encoded.get("offset_mapping", None),
            "was_truncated": max_len is not None,
            "attention_mask": attention_mask,
            "word_ids": word_ids,
        }

    def decode(self, ids: list[int] | list[list[int]] | torch.Tensor) -> str | list[str]:
        """Ids back to text.

        Args:
            ids: a list of ids, a list of lists (batch) or a tensor.
        """
        if isinstance(ids, torch.Tensor):
            ids = ids.tolist()
        if isinstance(ids[0], list):
            return self.tokenizer.batch_decode(ids)
        return self.tokenizer.decode(ids)

    def tokens(self, ids: list[int] | torch.Tensor) -> list[str]:
        """Ids to token strings.

        Args:
            ids: a list of ids or a tensor.
        """
        if isinstance(ids, torch.Tensor):
            ids = ids.tolist()
        convert = getattr(self.tokenizer, 'convert_ids_to_tokens', None)
        if convert is not None:
            return list(convert(ids))
        return [self.decode([one]) for one in ids]


@registry.register("tokenizer", "huggingface", "gigatoken", priority=10,
                   requires=["gigatoken"],
                   constraints={"has_offset_mappings": False, "has_word_mapping": False})
class GigatokenTokenizer(MatformerTokenizer):
    """gigatoken backend (https://github.com/marcelroed/gigatoken)"""
    _pending = threading.local()
    supports_word_mapping: bool = False

    @staticmethod
    def _test_config(config: TokenizerConfig | None = None, tokenizer: Any = None, **kwargs) -> bool:
        source = config.pretrained_name if config is not None else tokenizer
        if source is None:
            return True
        import gigatoken
        from matformer.utils.matformer_registry_implementation import ImplementationNotAvailable
        try:
            backend = gigatoken.Tokenizer(source).as_hf()
        except Exception as error:
            warnings.warn(f"gigatoken cannot load {source!r} ({error}); "
                          "falling back to the default huggingface tokenizer implementation.")
            raise ImplementationNotAvailable(f"gigatoken cannot load {source!r}: {error}") from error
        GigatokenTokenizer._pending.loaded = (source, backend)
        return True

    def _load_backend(self, source: Any) -> Any:
        pending = getattr(self._pending, "loaded", None)
        self._pending.loaded = None
        if pending is not None and (pending[0] is source or (isinstance(source, str) and pending[0] == source)):
            backend = pending[1]
        else:
            import gigatoken
            backend = gigatoken.Tokenizer(source).as_hf()
        backend.name_or_path = source if isinstance(source, str) else getattr(source, "name_or_path", "")
        return backend

    def encode(
        self,
        text: str | list[str] | list[dict] | list[list[dict]],
        max_length: int | None = None,
        add_eos: bool = False,
        add_bos: bool = False,
        return_offsets_mapping: bool = False,
        is_split_into_words: bool = False,
        return_word_ids: bool = False,
        apply_chat_template: bool = False,
        system_prompt: str | None = None,
        add_generation_prompt: bool = False,
        chat_options: dict | None = None,
    ) -> dict:
        if return_offsets_mapping:
            raise NotImplementedError(
                "the gigatoken implementation has no offset mapping; create the tokenizer with "
                "registry.create('tokenizer', 'huggingface', constraints=['has_offset_mappings'], ...) "
                "to get the huggingface implementation")
        if return_word_ids:
            raise NotImplementedError(
                "the gigatoken implementation has no word mapping; create the tokenizer with "
                "registry.create('tokenizer', 'huggingface', constraints=['has_word_mapping'], ...) "
                "to get the huggingface implementation")
        return super().encode(
            text, max_length=max_length, add_eos=add_eos, add_bos=add_bos,
            is_split_into_words=is_split_into_words,
            apply_chat_template=apply_chat_template,
            system_prompt=system_prompt,
            add_generation_prompt=add_generation_prompt,
            chat_options=chat_options,
        )


def ensure_word_mapping_tokenizer(tokenizer: MatformerTokenizer) -> MatformerTokenizer:
    if getattr(tokenizer, "supports_word_mapping", True):
        return tokenizer
    variant = getattr(getattr(tokenizer, "config", None), "_matformer_variant", None) or "huggingface"
    replacement = registry.create(
        "tokenizer",
        variant,
        constraints=["has_word_mapping"],
        config=tokenizer.config,
        max_seq_len=tokenizer.max_seq_len,
        return_tensors=tokenizer.return_tensors or False,
    )
    if getattr(tokenizer, "chat_template", None) is not None and replacement.chat_template is None:
        replacement.chat_template = tokenizer.chat_template
    return replacement
