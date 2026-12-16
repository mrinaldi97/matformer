# matformer/interface/commands/tokenizer.py
"""Tokenizer introspection: encode text with a named backend and compare two backends."""
from __future__ import annotations

from matformer.interface.commands.base import MatformerCommands
from matformer.interface.commands.command_utils import build_tokenizer
from matformer.matformer_registry import registry
from matformer.utils.presentations.table import Table


@registry.register_commands("tokenizer", description="Tokenizer encodings and comparisons")
class TokenizerCommands(MatformerCommands):
    namespace = "tokenizer"

    def encode(self, text: str, tokenizer: str = "mrinaldi/Gettone",
               implementation: str = "gigatoken") -> dict:
        """Token ids, tokens, and decoded text for one input."""
        built = build_tokenizer(tokenizer, implementation)
        ids = list(built.encode_tokens(text))
        return {"text": text, "tokenizer": tokenizer, "implementation": implementation,
                "ids": ids, "tokens": built.tokens(ids), "decoded": built.decode(ids)}

    def preview_split(self, text=None, tokenizer: str = "mrinaldi/Gettone",
                      implementation: str = "gigatoken",
                      splitter: str = "split_and_tokenize_by_nltk_sentences",
                      splitter_init: dict = None, chunk_size: int = 1024,
                      strategy_name: str = "preview", vocab_size: int = 32768,
                      bos_token_id: int = 0, eos_token_id: int = 0, mask_token_id: int = 0,
                      supports_batch: bool = True) -> Table:
        """Run the pretokenization splitter pipeline on sample texts and check chunk coverage."""
        from matformer.data.mdat.strategy import PretokenizationStrategy
        if text is None:
            raise ValueError("text is required")
        texts = [text] if isinstance(text, str) else [str(v) for v in text]
        manifest = PretokenizationStrategy.build_manifest(
            name=strategy_name, tokenizer=tokenizer, chunk_size=chunk_size, splitter=splitter,
            tokenizer_args={"preferred": implementation},
            splitter_init=splitter_init or {"language": "italian"},
            vocab_size=vocab_size, bos_token_id=bos_token_id, eos_token_id=eos_token_id,
            mask_token_id=mask_token_id, supports_batch=bool(supports_batch),
        )
        strategy = PretokenizationStrategy.from_dict(
            db=None, pretok_path="", functions_path="",
            strategy_name=strategy_name, strategy_dict=manifest,
        )
        return Table(
            ["text", "tokenizer", "same_as_whole", "tokens", "chunks", "max_chunk", "problems"],
            strategy.validate_split(texts),
        )

    def compare(self, texts=None, tokenizer: str = "mrinaldi/Gettone", left: str = "default",
                right: str = "gigatoken") -> Table:
        """Compare token ids produced by two implementations of the same tokenizer."""
        if texts is None:
            raise ValueError("texts is required")
        samples = [texts] if isinstance(texts, str) else [str(v) for v in texts]
        rows = build_tokenizer(tokenizer, left).compare_with(build_tokenizer(tokenizer, right), samples)
        return Table(["text", "match", "left_len", "right_len", "first_difference"], rows)
