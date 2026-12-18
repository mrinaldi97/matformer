from dataclasses import dataclass, field

from typing import Any, Optional, Literal, ClassVar, Dict, List, Union
from matformer.dataclasses.matformer_config import MatformerConfig, MatformerMultiConfig
from matformer.matformer_registry import registry
from matformer.utils.env_variables import IGNORE_INDEX

@dataclass
class DataConfig(MatformerMultiConfig):
    name: Optional[str] = field(default="train", kw_only=True)
    _linked_fields: ClassVar[list] = ["tokenizer", "model", "training"]
    data_root: str = "/data"
    batch_size: Union[int, str] = 32  # positive int, or "auto" (memory probe finds largest fitting batch)
    num_workers: int = 1
    keep_metadata: bool = False
    metadata_columns: Optional[List[str]] = None
    head_samples: Optional[int] = None
    partition_start: Optional[int] = None
    partition_end: Optional[int] = None
    max_seq_len: Optional[int] = None   # None: inherit the model's window (see MatformerDataModule)
    varlen_strategy: str = "unpadding"
    # Labels & task configuration (shared across LazyDataModule and MDATDataModule)
    task: Literal["lm", "sentence-level", "token-level", "regression"] = "lm"
    label_column: Optional[str] = None
    label2id: Optional[Dict[str, int]] = None
    id2label: Optional[Dict[int, str]] = None  # filled in automatically when inferred from the data
    scan_labels: Optional[bool] = None         # None=automatic, True=always full pass, False=never (unless mandatory)
    missing_label_values: Optional[List[str]] = None  # extra strings treated as "no label" (null, none, NaN, ... are always included)

    def __post_init__(self) -> None:
        if self.metadata_columns:
            self.keep_metadata = True

    def filter_metadata(self, meta: Any) -> Any:
        if not self.metadata_columns or not isinstance(meta, dict):
            return meta
        nested = meta.get("meta") if isinstance(meta.get("meta"), dict) else None
        out = {}
        for key in self.metadata_columns:
            if key in meta:
                out[key] = meta[key]
            elif nested is not None and key in nested:
                out[key] = nested[key]
        return out

@registry.register_dataclass("data", "mdat")
@dataclass
class MDATDataModuleConfig(DataConfig):
    mdat_strategy: Optional[str] = None
    mdat_view: Optional[str] = "default"
    iteration_modality: str = "chunked_tokens"
    transform_fn: Optional[str] = None         # optional registered transform for raw MDAT text/document iteration
    extra_columns: Optional[List[str]] = None
    token_label_column: Optional[str] = None
    modality_mask: bool = False


@dataclass
class StreamingDataConfig(DataConfig):
    _linked_fields: ClassVar[list] = ['tokenizer', 'training', 'model']
    precompute_len: bool = True
    text_column: Optional[str] = "text"
    input_ids_column: str = "input_ids"
    tokenize: bool = True
    add_eos: bool = False
    add_bos: bool = True
    keep_original_text: bool = False
    use_chat_template: bool = False
    chat_column: Optional[str] = None
    role_column: Optional[str] = None
    system_prompt: Optional[str] = None
    prompt_prefix: Optional[str] = None
    add_generation_prompt: bool = False
    continue_final_message: bool = False
    chat_options: Optional[Dict[str, bool]] = None
    store_template_in_input_ids: bool = False


@registry.register_dataclass("data", "lazy", default=True)
@dataclass
class LazyDataModuleConfig(StreamingDataConfig):
    file_format: Optional[str] = None          # "jsonl","csv","conll","conllu","hf","mdat"
    mdat_dataset: Optional[str] = None         # dataset name when file_format == "mdat" points at a container
    transform_fn: Optional[str] = None         # optional registered transform name when file_format == "mdat"
    split: str = "train"
    hf_config: Optional[str] = None
    cache_in_memory: bool = False


@registry.register_dataclass("data", "generative")
@dataclass
class GenerativeDataModuleConfig(StreamingDataConfig):
    data_root: str = ""
    engine: str = "prolog"
    program: Optional[str] = None
    entry: str = "generate"
    num_samples: Optional[int] = None
    seed: Optional[int] = None
    variables: Dict[str, Any] = field(default_factory=dict)
    external_data: Optional[Dict[str, Any]] = None
    engine_args: Dict[str, Any] = field(default_factory=dict)
    precompute_len: bool = False
