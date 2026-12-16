from __future__ import annotations

from itertools import accumulate, chain
from typing import Any, Dict, List

from nltk.tokenize import PunktTokenizer

from matformer.matformer_registry import registry
from matformer.utils.env_variables import MDAT_MAX_SENTENCES_PER_CALL


@registry.register("mdat_splitter", "split_and_tokenize_by_nltk_sentences", "default", default=True)
@registry.register("mdat_splitter", "BatchedSentenceSplitter", "default")
class split_and_tokenize_by_nltk_sentences:
    """Divide documenti in chunk di token rispettando i confini delle frasi (NLTK Punkt).

    Batches all sentence pieces across documents into single tokenizer calls so fast
    backends without offset mappings (such as GigatokenTokenizer) run at full speed.
    """

    def __init__(
        self,
        language: str,
        chunk_size: int,
        tokenizer: Any,
        whitespace: str = "leading",
        max_sentences_per_call: int = MDAT_MAX_SENTENCES_PER_CALL,
    ):
        assert whitespace in ("leading", "trailing")
        self.punkt = PunktTokenizer(language)
        self.tokenizer = tokenizer
        self.language = language
        self.chunk_size = chunk_size
        self.whitespace = whitespace
        self.max_sentences_per_call = max_sentences_per_call

    def _pieces(self, document: str) -> List[str]:
        # Ottengo con NLTK gli span di ciascuna frase e li riallineo in modo da
        # coprire ogni carattere del documento esattamente una volta senza buchi.
        spans = list(self.punkt.span_tokenize(document))
        if not spans:
            return [document] if document else []
        if self.whitespace == "leading":
            # Lo spazio tra frasi va all'inizio della frase successiva (piu' fedele
            # alla tokenizzazione whole-document nei tokenizer BPE/GPT/Metaspace).
            cuts = [end for _, end in spans[:-1]]
        else:
            # Comportamento classico: la fine del primo span coincide con l'inizio del secondo.
            cuts = [start for start, _ in spans[1:]]
        bounds = [0] + cuts + [len(document)]
        return [document[a:b] for a, b in zip(bounds, bounds[1:]) if b > a]

    def _encode(self, pieces: List[str]) -> List[Any]:
        if not pieces:
            return []
        out: List[Any] = []
        step = self.max_sentences_per_call
        for i in range(0, len(pieces), step):
            part = pieces[i : i + step]
            if hasattr(self.tokenizer, "encode"):
                ids = self.tokenizer.encode(part, add_bos=False, add_eos=False)["input_ids"]
            else:
                ids = self.tokenizer(part, add_special_tokens=False)["input_ids"]
            out.extend(ids)
        return out

    def _pack(self, lengths: List[int]) -> List[int]:
        cs = self.chunk_size
        sizes: List[int] = []
        cur = 0
        for n in lengths:
            if n > cs:
                # Una singola "sentence" supera il numero massimo di token: salvo gli
                # appoggi precedenti e spezzo la frase in blocchi da chunk_size.
                if cur:
                    sizes.append(cur)
                full, rem = divmod(n, cs)
                sizes.extend([cs] * full)
                cur = rem
            elif cur + n > cs:
                # Questo span NON entra in chunk_size: salvo gli appoggi precedenti e passo a un nuovo segmento.
                sizes.append(cur)
                cur = n
            else:
                # Questo span entra, lo aggiungo al segmento corrente.
                cur += n
        if cur:  # Salvo eventuali residui
            sizes.append(cur)
        return sizes

    @staticmethod
    def _to_str(document: Any) -> str:
        if isinstance(document, bytes):
            document = document.decode("utf-8")
        if not isinstance(document, str):
            raise TypeError("Document must be a string or bytes")
        return document

    def batched(self, batch: List[Any]) -> List[Dict[str, Any]]:
        all_pieces: List[str] = []
        counts: List[int] = []
        for doc in batch:
            pieces = self._pieces(self._to_str(doc))
            counts.append(len(pieces))
            all_pieces.extend(pieces)

        encoded = self._encode(all_pieces)

        results, offset = [], 0
        for count in counts:
            sent_ids = encoded[offset : offset + count]
            offset += count
            sizes = self._pack([len(s) for s in sent_ids])
            # Crea le tuple (start, end) per ogni chunk e la lista appiattita di tutti i token
            ends = list(accumulate(sizes))
            starts = [0] + ends[:-1]
            results.append({
                "tokens": list(chain.from_iterable(sent_ids)),
                "chunks": list(zip(starts, ends)),
            })
        return results

    def __call__(self, document: Any) -> Dict[str, Any]:
        return self.batched([document])[0]


BatchedSentenceSplitter = split_and_tokenize_by_nltk_sentences
