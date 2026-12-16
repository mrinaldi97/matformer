# matformer/tasks/masking.py
from dataclasses import dataclass
from typing import ClassVar, Literal, Optional

import torch

from matformer.dataclasses.tensors_dataclasses import TensorDC
from matformer.matformer_registry import registry
from matformer.tasks.evaluation import EvaluationTask, EvaluationTaskConfig
from matformer.tasks.task import per_position, surface
from matformer.utils.masked_models import Maskerator


@registry.register_dataclass("task", "masking")
@dataclass
class MaskingTaskConfig(EvaluationTaskConfig):
    learning_signal: Optional[str] = None
    mode: Literal["auto", "manual", "maskerator"] = "auto"   # auto: use [MASK] if present, else maskerator
    masking_ratio: float = 0.15
    random_seed: Optional[int] = None
    bidirectional: bool = True                 # attend in both directions while restoring
    use_tokenizer: bool = True                 # predictions are vocabulary entries, not classes
    topk_present: int = 4                      # candidates per hole: 0 = none, -1 = whole vocabulary
    all_token_probs: bool = False              # score every token, not only masked positions

    _basic_fields: ClassVar[tuple] = (
        "mode", "masking_ratio", "all_token_probs", "topk_present", "presentation",
    )
    _non_live_fields: ClassVar[frozenset] = frozenset({
        "ref_data", "batch_preprocessors", "batch_postprocessors",
        "save_batch", "save_summary", "save_input_ids", "save_attributes",
        "save_following_attributes", "flatten_dict",
        "num_classes", "compute_confusion_matrix", "compute_perplexity_by_token",
        "topk", "save_logits", "save_logprobs", "save_argmax", "save_probs",
        "limit_to_classes", "logit_diff_classes", "use_tokenizer",
    })


@registry.register("task", "masking", "default")
class MaskingTask(EvaluationTask):
    """Cloze test: the training Maskerator hides a fraction of the tokens, the model restores
    them, and the score is the accuracy on the hidden positions only. Driven over a dataset it
    accumulates exactly the same metrics as the evaluation task; driven interactively it also
    shows what the model put in every hole, with the probability it gave it."""

    def begin_task(self):
        tokenizer = self.model.tokenizer.config
        if tokenizer.mask_token_id is None:
            raise ValueError("The masking task needs a tokenizer with a mask token.")
        mcfg = getattr(getattr(self.model, "configs", None), "masking", None)
        random_prob = getattr(mcfg, "random_probability", None) if mcfg is not None else None
        same_prob = getattr(mcfg, "same_probability", None) if mcfg is not None else None
        cloze_prob = getattr(mcfg, "cloze_probability", None) if mcfg is not None else None
        if random_prob is not None or same_prob is not None:
            if cloze_prob is None:
                cloze_prob = max(0.0, 1.0 - float(random_prob or 0.0) - float(same_prob or 0.0))
        else:
            cloze_prob = 1.0 if cloze_prob is None else float(cloze_prob)
        self.maskerator = Maskerator(mask_token=tokenizer.mask_token_id,
                                     substitution_rate=self.config.masking_ratio,
                                     pad_token_id=tokenizer.pad_token_id or 0,
                                     cloze_prob=cloze_prob,
                                     random_prob=random_prob,
                                     same_prob=same_prob,
                                     vocab_size=self.model.config.vocab_size,
                                     random_seed=self.config.random_seed)
        self.model_kwargs = {'is_causal': False} if self.config.bidirectional else {}
        super().begin_task()

    def _manual_mask(self, batch):
        mask_id = self.model.tokenizer.config.mask_token_id
        ids = (batch.tensor if isinstance(batch, TensorDC) else batch).reshape(-1)
        cloze = (ids == mask_id)
        return batch, cloze

    @torch.no_grad()
    def process_batch(self, batch):
        mask_id = self.model.tokenizer.config.mask_token_id
        ids = (batch.tensor if isinstance(batch, TensorDC) else batch).reshape(-1)
        has_explicit = bool((ids == mask_id).any())
        use_manual = self.config.mode == "manual" or (self.config.mode == "auto" and has_explicit)

        if use_manual:
            masked, cloze = self._manual_mask(batch)
            ratio = float(cloze.float().mean().item()) if ids.numel() else 0.0
        else:
            masked, ratio = self.maskerator(batch)
            cloze = masked.following_attributes['cloze_mask'].reshape(-1).bool()
        all_tokens = bool(self.interactive and getattr(self.config, "all_token_probs", False))
        if not bool(cloze.any()) and not all_tokens:
            return batch, None
        predictions = self.model(masked, **self.model_kwargs)
        preds = predictions.tensor if isinstance(predictions, TensorDC) else predictions
        preds = preds.reshape(-1, preds.shape[-1])
        # Gold is meaningful only when the maskerator hid real vocabulary tokens (not manual [MASK]).
        vocab_head = preds.shape[-1] >= self.model.config.vocab_size
        masked_pos = [int(i) for i in torch.nonzero(cloze).flatten().tolist()]
        if all_tokens:
            targets = ids if (vocab_head and not use_manual) else None
            data = self._process_single(preds, targets, None, self.interactive)
            if data is not None and self.interactive:
                tokenizer = self.model.tokenizer
                all_pos = list(range(int(ids.numel())))
                toks = tokenizer.tokens(ids.tolist())
                data.update(sentence=tokenizer.decode(ids.tolist()),
                            holes=[toks], tokens=[toks],
                            positions=[all_pos], masked_positions=[masked_pos],
                            all_token_probs=True,
                            length=int(ids.numel()), masking_ratio=ratio,
                            vocab_head=vocab_head, manual_mask=use_manual)
                if vocab_head and bool(cloze.any()):
                    filled = ids.clone()
                    filled[cloze] = data['argmax'][cloze]
                    data['restored'] = tokenizer.decode(filled.tolist())
            return batch, data
        targets = ids[cloze] if (vocab_head and not use_manual) else None
        data = self._process_single(preds[cloze], targets, None, self.interactive)
        if data is not None and self.interactive:
            tokenizer = self.model.tokenizer
            # One list per batch item: split_result() then returns the inner lists unchanged.
            data.update(sentence=tokenizer.decode(ids.tolist()),
                        holes=[tokenizer.tokens(ids[cloze].tolist())],
                        tokens=[tokenizer.tokens(ids.tolist())],
                        positions=[masked_pos], masked_positions=[masked_pos],
                        all_token_probs=False,
                        length=int(ids.numel()), masking_ratio=ratio,
                        vocab_head=vocab_head, manual_mask=use_manual)
            if vocab_head:
                filled = ids.clone()
                filled[cloze] = data['argmax']
                data['restored'] = tokenizer.decode(filled.tolist())
        return batch, data

    def present(self, rows) -> Optional[str]:
        show = self.config.presentation
        if show == 'full' or not rows or not isinstance(rows[0], dict) or 'sentence' not in rows[0]:
            return None
        row = rows[0]
        got = row['argmax'].reshape(-1).tolist()
        manual = bool(row.get('manual_mask'))
        head = f"  Input:    {row['sentence']}\n"
        if row.get('restored'):
            head += f"  Filled:   {row['restored']}\n"
        if row.get('all_token_probs'):
            mcount = len(row.get('masked_positions') or [])
            head += f"  Scored:   all {row['length']} tokens ({mcount} masked)"
            return head
        mode_tag = "manual [MASK]" if manual else f"maskerator {row['masking_ratio']:.0%}"
        head += f"  Masked:   {len(got)} / {row['length']} tokens ({mode_tag})"
        if row.get('targets') is not None:
            head += f"  |  accuracy {row['accuracy'].mean():.1%}"
        return head if show == 'argmax' else head + '\n' + self._table(row, got)

    def _table(self, row, got):
        ids, probs = per_position(row['topk_ids']), per_position(row['topk_probs'])
        gold = row['targets'].reshape(-1).tolist() if row.get('targets') is not None else None
        positions = row.get('positions') or list(range(ids.shape[0]))
        names = [[self.class_name(c) for c in one] for one in ids.tolist()]
        holes = [surface(hole) for hole in row['holes']]
        manual = bool(row.get('manual_mask'))
        width = max([max(len(n) for n in one) for one in names] + [len(str(h)) for h in holes] + [8])
        if manual:
            lines = [f"  {'pos':>4}  {'predicted':<{width}}  {'prob':>7}  alternatives"]
            for i in range(min(len(holes), ids.shape[0])):
                pos = positions[i] if i < len(positions) else i
                alts = '  '.join(f"{n} ({p:.0%})" for n, p in zip(names[i][1:], probs[i][1:].tolist()))
                lines.append(f"  {pos:>4}  {names[i][0]:<{width}}  {probs[i][0]:6.1%}  {alts}")
            return '\n'.join(lines)
        lines = [f"  {'pos':>4}  {'expected':<{width}}  {'predicted':<{width}}  {'ok':>2}  {'prob':>7}  alternatives"]
        for i, hole in enumerate(holes):
            if i >= ids.shape[0]:
                break
            pos = positions[i] if i < len(positions) else i
            alts = '  '.join(f"{n} ({p:.0%})" for n, p in zip(names[i][1:], probs[i][1:].tolist()))
            mark = '✓' if gold and gold[i] == got[i] else (' ' if gold is None else '✗')
            lines.append(f"  {pos:>4}  {str(hole):<{width}}  {names[i][0]:<{width}}  {mark:>2}  {probs[i][0]:6.1%}  {alts}")
        return '\n'.join(lines)


@registry.register_documentation("task", "masking")
class MaskingTaskDoc:
    short_description = """Cloze / masked language model evaluation and interactive hole-filling via explicit masks or Maskerator."""
    docstring = """
    `masking` evaluates masked language models (BERT-style or bidirectional hybrid models) by hiding positions and scoring the model's predictions on the masked slots. It subclasses [[registry:task.evaluation | `evaluation`]], so dataset runs accumulate the same perplexity, accuracy, Brier score, and top-k metrics automatically.

    `mode` controls how holes are chosen: `"auto"` (default) respects explicit `[MASK]` tokens when present in the input and otherwise falls back to [[components/maskerator | Maskerator]] at `masking_ratio`; `"manual"` only scores explicit masks; `"maskerator"` always samples random masks. Set `bidirectional: true` to pass `is_causal=False`, and in interactive mode use `topk_present` to inspect the ranked alternatives for each filled hole (or `all_token_probs: true` to inspect every token).
    """

