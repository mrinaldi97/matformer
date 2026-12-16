from __future__ import annotations

from typing import Any, Dict, List, Optional

import numpy as np

from matformer.data.mdat.mdat_common import get_datatype_for_numpy
from matformer.matformer_registry import registry


@registry.register("mdat_splitter", "chunk_continuous_tensors", "default", default=True)
@registry.register("mdat_splitter", "ContinuousTensorSplitter", "default")
class chunk_continuous_tensors:
    """Chunk continuous [T, D] (or [T]) feature sequences from audio/vision autoencoders
    into fixed-window frame ranges using the standard MDAT chunks format."""

    def __init__(
        self,
        chunk_size: int,
        tokenizer: Any = None,
        source_key: Optional[str] = None,
        dtype: str = "float32",
        modality_id: Optional[int] = None,
    ):
        if chunk_size <= 0:
            raise ValueError(f"chunk_size must be positive, got {chunk_size}")
        self.chunk_size = int(chunk_size)
        self.source_key = source_key
        self.dtype = get_datatype_for_numpy(dtype)
        self.modality_id = modality_id

    def _extract_array(self, document: Any) -> np.ndarray:
        raw = document
        if isinstance(document, dict):
            if self.source_key and self.source_key in document:
                raw = document[self.source_key]
            elif "features" in document:
                raw = document["features"]
            elif "data" in document:
                raw = document["data"]
            else:
                raise KeyError(
                    f"ContinuousTensorSplitter could not find feature key "
                    f"{self.source_key or 'features'!r} in document keys {sorted(document)}"
                )
        if hasattr(raw, "detach") and hasattr(raw, "cpu"):
            raw = raw.detach().cpu().numpy()
        arr = np.ascontiguousarray(np.asarray(raw, dtype=self.dtype))
        if arr.ndim == 0:
            arr = arr.reshape(1, 1)
        return arr

    def __call__(self, document: Any) -> Dict[str, Any]:
        arr = self._extract_array(document)
        n_frames = int(arr.shape[0])
        chunks = [
            (start, min(start + self.chunk_size, n_frames))
            for start in range(0, n_frames, self.chunk_size)
        ] if n_frames > 0 else []
        out: Dict[str, Any] = {"features": arr, "chunks": chunks}
        if self.modality_id is not None:
            out["token_modality_ids"] = [int(self.modality_id)] * n_frames
        return out

    def batched(self, batch: List[Any]) -> List[Dict[str, Any]]:
        return [self(doc) for doc in batch]


ContinuousTensorSplitter = chunk_continuous_tensors
