from dataclasses import dataclass, replace
from typing import ClassVar, List, Optional

import torch
import torch.nn as nn

from matformer.dataclasses.tensors_dataclasses import PaddedTensor
from matformer.matformer_registry import registry
from matformer.plugins.plugin_classes import Plugin, PluginConfig
from matformer.utils.matformer_cache import AdditionalLoss, ensure_cache


def scatter_topk(values: torch.Tensor, indices: torch.Tensor, shape, sparse: bool = False):
    if not sparse:
        return torch.zeros(shape, dtype=values.dtype, device=values.device).scatter(-1, indices, values)
    columns, order = indices.sort(dim=-1)
    rows = torch.arange(indices.shape[0], device=indices.device).repeat_interleave(indices.shape[1])
    return torch.sparse_coo_tensor(torch.stack([rows, columns.reshape(-1)]),
                                   values.gather(-1, order).reshape(-1), shape, is_coalesced=True)


def acts_times_w_dec(acts: torch.Tensor, W_dec: torch.Tensor, scale: Optional[torch.Tensor] = None):
    if acts.is_sparse:
        acts = acts.coalesce()
        if scale is not None:
            indices = acts.indices()
            acts = torch.sparse_coo_tensor(indices, acts.values() * scale[indices[-1]],
                                           acts.shape, is_coalesced=True)
        return torch.sparse.mm(acts, W_dec)
    return (acts * scale if scale is not None else acts) @ W_dec


@dataclass
class SparseAutoEncoderConfig(PluginConfig):
    d_in: Optional[int] = None
    d_sae: Optional[int] = None
    expansion_factor: int = 32
    dtype: str = "float32"
    loss: str = "mse_loss"
    l1_coefficient: float = 0.0
    lp_norm: float = 1.0
    coefficient_warm_up_steps: int = 0
    dead_feature_window: int = 1000
    decoder_init_norm: float = 0.1
    apply_b_dec_to_input: bool = True
    rescale_acts_by_decoder_norm: bool = False
    sparse_activations: bool = False
    ignore_sae_output: bool = True
    log_every_n_steps: int = 100

    use_error_term: bool = False
    normalize_activations: str = "none"
    reshape_activations: str = "none"

    NOT_IMPLEMENTED: ClassVar[dict] = {"normalize_activations": "none", "reshape_activations": "none"}

    def __post_init__(self):
        for name, default in self.NOT_IMPLEMENTED.items():
            if getattr(self, name) != default:
                raise NotImplementedError(
                    f"SAE config '{name}={getattr(self, name)}' is not implemented yet "
                    f"(matformer/interpretability/sae/sparse_autoencoders.py)")
        if self.dtype not in ("float32", "float16", "bfloat16", "float64"):
            raise ValueError(f"'{self.dtype}' is not one of float32, float16, bfloat16, float64")


@registry.register_gui_panel(
    "sae",
    title="SAE",
    slot="task_inspector",
    toml="gui_panels/sae.toml",
    plugin_kind="*sae*",
    when="mounted",
    order=20,
    description="Inspect top active SAE features and clamp or scale channels live",
)
class SparseAutoEncoder(Plugin):
    _params_names: ClassVar[dict] = {"W_enc": "W_enc", "W_dec": "W_dec",
                                     "b_enc": "b_enc", "b_dec": "b_dec"}

    def __init__(self, config, model_config, cache):
        super().__init__(config, model_config, ensure_cache(cache))
        self.d_in = config.d_in or model_config.hidden_size
        self.d_sae = config.d_sae or self.d_in * config.expansion_factor
        self.compute_dtype = getattr(torch, config.dtype)
        self.init_sockets()
        for name in ("sae_input", "hidden_pre", "feature_acts", "recons", "output"):
            self.add_socket(name)
        self.register_socket("activation", self.get_activation_fn(), attr="activation_fn")

        self.W_dec = nn.Parameter(torch.empty(self.d_sae, self.d_in, dtype=self.compute_dtype))
        self.W_enc = nn.Parameter(torch.empty(self.d_in, self.d_sae, dtype=self.compute_dtype))
        self.b_dec = nn.Parameter(torch.zeros(self.d_in, dtype=self.compute_dtype))
        self.b_enc = nn.Parameter(torch.zeros(self.d_sae, dtype=self.compute_dtype))
        self.init_weights()

        self.loss_fn = registry.create("loss", config.loss, reduction="none")
        self.forward_count = 0
        self.feature_clamps: dict[int, float] = {}
        self.feature_scales: dict[int, float] = {}
        self.intervene: bool = False
        self.capture_topk: int = 32
        self.last_top_features: list[dict] = []
        self.register_buffer("steps_since_fired", torch.zeros(self.d_sae, dtype=torch.long), persistent=False)
        self.register_buffer("tokens_seen", torch.zeros((), dtype=torch.long), persistent=False)
        self.register_buffer("firing_count", torch.zeros(self.d_sae, dtype=torch.long), persistent=False)

    def init_weights(self):
        w_dec = self.W_dec.data
        nn.init.kaiming_uniform_(w_dec)
        w_dec *= self.config.decoder_init_norm / w_dec.norm(dim=-1, keepdim=True).clamp(min=1e-8)
        self.W_enc.data.copy_(w_dec.T)
        self.b_dec.data.zero_()
        self.b_enc.data.zero_()

    def _apply(self, fn, recurse=True):
        # Keep SAE weights in their configured compute_dtype even when the backbone is cast.
        super()._apply(fn, recurse)
        for parameter in self.parameters():
            if parameter.is_floating_point() and parameter.dtype != self.compute_dtype:
                parameter.data = parameter.data.to(self.compute_dtype)
        return self

    def get_activation_fn(self) -> nn.Module:
        return nn.ReLU()

    @property
    def decoder_norms(self) -> torch.Tensor:
        return self.W_dec.norm(dim=1).clamp(min=1e-8)

    def direction(self, feature: int) -> torch.Tensor:
        return self.W_dec[feature]

    @staticmethod
    def activity(feature_acts: torch.Tensor, d_sae: int):
        if feature_acts.is_sparse:
            rows, columns = feature_acts.coalesce().indices()
            fired = torch.zeros(d_sae, dtype=torch.bool, device=feature_acts.device)
            return (fired.scatter_(0, columns, True),
                    torch.bincount(columns, minlength=d_sae),
                    torch.bincount(rows, minlength=feature_acts.shape[0]))
        nonzero = feature_acts != 0
        return nonzero.any(dim=0), nonzero.sum(dim=0), nonzero.sum(dim=-1)

    def encode(self, x: torch.Tensor, layout=None):
        self.stream.init(x - self.b_dec if self.config.apply_b_dec_to_input else x)
        self.stream.apply("sae_input")
        self.stream.x = self.stream.x @ self.W_enc + self.b_enc
        self.stream.apply("hidden_pre")
        if self.config.rescale_acts_by_decoder_norm:
            self.stream.x = self.stream.x * self.decoder_norms
        hidden_pre = self.stream.x
        self.stream.apply("activation")
        feature_acts = self.stream.x
        if layout is not None and not feature_acts.is_sparse:
            self.stream.x = replace(layout, tensor=feature_acts.reshape(*layout.shape[:-1], -1))
        self.stream.apply("feature_acts")
        return feature_acts, hidden_pre

    def decode(self, feature_acts: torch.Tensor) -> torch.Tensor:
        scale = 1.0 / self.decoder_norms if self.config.rescale_acts_by_decoder_norm else None
        self.stream.init(acts_times_w_dec(feature_acts, self.W_dec, scale) + self.b_dec)
        self.stream.apply("recons")
        self.stream.apply("output")
        return self.stream.x

    def calculate_aux_loss(self, sae_in, feature_acts, hidden_pre, sae_out,
                           dead_neuron_mask) -> List[AdditionalLoss]:
        if not self.config.l1_coefficient:
            return []
        acts = feature_acts.to_dense() if feature_acts.is_sparse else feature_acts
        sparsity = (acts * self.W_dec.norm(dim=1)).norm(p=self.config.lp_norm, dim=-1)
        return [AdditionalLoss(f"sae/{self.id}/l1_loss",
                               self.coefficient(self.config.l1_coefficient) * sparsity.mean())]

    def coefficient(self, value: float) -> float:
        warmup = self.config.coefficient_warm_up_steps
        return value if not warmup else value * min(1.0, self.forward_count / warmup)

    def additional_logs(self, sae_in, per_token_error, l0, dead_neuron_mask) -> None:
        if not self.config.log_every_n_steps or self.forward_count % self.config.log_every_n_steps:
            return
        prefix = f"sae/{self.id}"
        sae_in, per_token_error = sae_in.detach(), per_token_error.detach()
        variance = (sae_in - sae_in.mean(dim=0)).pow(2).sum(dim=-1).clamp(min=1e-12)
        explained = 1.0 - per_token_error / variance
        frequency = self.firing_count / self.tokens_seen.clamp(min=1)
        self.cache.additional_logs.update({
            f"{prefix}/explained_variance": explained.mean(),
            f"{prefix}/explained_variance_p10": explained.quantile(0.1),
            f"{prefix}/explained_variance_p50": explained.quantile(0.5),
            f"{prefix}/l0": l0.float().mean(),
            f"{prefix}/dead_latents": dead_neuron_mask.sum(),
            f"{prefix}/latent_frequency_p50": frequency.median(),
            f"{prefix}/latent_frequency_p99": frequency.quantile(0.99),
            f"{prefix}/latent_frequency_max": frequency.max(),
        })

    def runtime_summary(self) -> dict:
        from matformer.plugins.plugin_classes import json_safe_value
        return {
            "sae": {
                "d_in": int(self.d_in),
                "d_sae": int(self.d_sae),
                "compute_dtype": str(getattr(self, "compute_dtype", "")),
                "forward_count": int(getattr(self, "forward_count", 0)),
                "feature_clamps": json_safe_value(self.feature_clamps),
            }
        }

    def _clamp_label(self, idx: int) -> str:
        parts = []
        if idx in self.feature_scales:
            parts.append(f"x{self.feature_scales[idx]:g}")
        if idx in self.feature_clamps:
            parts.append(f"={self.feature_clamps[idx]:g}")
        return " ".join(parts)

    def sync_feature_labels(self) -> None:
        seen = set()
        for row in self.last_top_features:
            idx = int(row["feature"])
            row["clamped"] = self._clamp_label(idx)
            seen.add(idx)
        intervened = sorted((set(self.feature_clamps) | set(self.feature_scales)) - seen)
        total = self.last_top_features[0]["total_tokens"] if self.last_top_features else 0
        for idx in intervened:
            if 0 <= idx < self.d_sae:
                self.last_top_features.append({
                    "feature": int(idx),
                    "max": 0.0,
                    "mean": 0.0,
                    "active_tokens": 0,
                    "total_tokens": int(total),
                    "clamped": self._clamp_label(idx),
                })

    def intervention_state(self, *, include_maps: bool = True, topk: Optional[int] = None, **extra) -> dict:
        out = {
            "id": self.id,
            "socket": getattr(getattr(self, "socket", None), "address", ""),
            "intervene": bool(self.intervene),
        }
        if include_maps:
            out["clamps"] = {str(k): float(v) for k, v in sorted(self.feature_clamps.items())}
            out["scales"] = {str(k): float(v) for k, v in sorted(self.feature_scales.items())}
        if topk is not None:
            out["features"] = list(self.last_top_features[:max(1, int(topk))])
        out.update(extra)
        return out

    def clamp_feature(
        self,
        feature: int,
        *,
        value: Optional[float] = None,
        scale: Optional[float] = None,
        intervene: bool = True,
    ) -> dict:
        idx = int(feature)
        if not (0 <= idx < self.d_sae):
            raise ValueError(f"feature {idx} out of range [0, {self.d_sae})")
        has_val, has_scale = value not in (None, ""), scale not in (None, "")
        if not has_val and not has_scale:
            raise ValueError("sae.clamp needs either 'value' or 'scale'")
        if has_val:
            self.feature_clamps[idx] = float(value)
            if not has_scale:
                self.feature_scales.pop(idx, None)
        if has_scale:
            self.feature_scales[idx] = float(scale)
            if not has_val:
                self.feature_clamps.pop(idx, None)
        self.intervene = bool(intervene)
        self.sync_feature_labels()
        return self.intervention_state(msg=f"feature {idx} {self._clamp_label(idx)} ({self.id})")

    def clear_clamps(self, feature: Optional[int] = None) -> dict:
        if feature not in (None, ""):
            idx = int(feature)
            self.feature_clamps.pop(idx, None)
            self.feature_scales.pop(idx, None)
            if not self.feature_clamps and not self.feature_scales:
                self.intervene = False
            msg = f"cleared feature {idx} clamp ({self.id})"
        else:
            self.feature_clamps.clear()
            self.feature_scales.clear()
            self.intervene = False
            msg = f"cleared all SAE clamps ({self.id})"
        self.sync_feature_labels()
        return self.intervention_state(msg=msg)

    def _apply_feature_interventions(self, feature_acts: torch.Tensor) -> torch.Tensor:
        if not self.feature_clamps and not self.feature_scales:
            return feature_acts
        acts = feature_acts.to_dense() if feature_acts.is_sparse else feature_acts
        acts = acts.clone()
        for idx, scale in self.feature_scales.items():
            if 0 <= idx < self.d_sae:
                acts[..., idx] = acts[..., idx] * float(scale)
        for idx, val in self.feature_clamps.items():
            if 0 <= idx < self.d_sae:
                acts[..., idx] = float(val)
        return acts

    def _record_top_features(self, feature_acts: torch.Tensor) -> None:
        with torch.no_grad():
            if feature_acts.is_sparse:
                sp = feature_acts.detach().coalesce()
                total_tokens = int(sp.shape[0])
                if total_tokens == 0:
                    self.last_top_features = []
                    return
                vals = sp.values().float()
                cols = sp.indices()[-1]
                sums = torch.zeros(self.d_sae, dtype=torch.float32, device=vals.device)
                counts = torch.zeros(self.d_sae, dtype=torch.long, device=vals.device)
                maxs = torch.zeros(self.d_sae, dtype=torch.float32, device=vals.device)
                if vals.numel() > 0:
                    sums.scatter_add_(0, cols, vals)
                    counts.scatter_add_(0, cols, (vals != 0).long())
                    maxs.scatter_reduce_(0, cols, vals, reduce="amax", include_self=True)
                means = sums / float(total_tokens)
            else:
                acts = feature_acts.detach().reshape(-1, self.d_sae)
                total_tokens = int(acts.shape[0])
                if total_tokens == 0:
                    self.last_top_features = []
                    return
                maxs = acts.max(dim=0).values.float()
                means = acts.float().mean(dim=0)
                counts = (acts != 0).sum(dim=0)

            k = max(1, min(int(self.capture_topk or 32), self.d_sae))
            top_indices = torch.topk(maxs, k=k, sorted=True).indices.tolist()
            intervened = {
                int(idx) for idx in (set(self.feature_clamps) | set(self.feature_scales))
                if 0 <= int(idx) < self.d_sae
            }
            chosen = []
            seen = set()
            for idx in top_indices:
                if int(counts[idx].item()) > 0 or float(maxs[idx].item()) != 0.0 or idx in intervened:
                    chosen.append(int(idx))
                    seen.add(int(idx))
            for idx in sorted(intervened - seen):
                chosen.append(idx)
            self.last_top_features = [
                {
                    "feature": idx,
                    "max": round(float(maxs[idx].item()), 6),
                    "mean": round(float(means[idx].item()), 6),
                    "active_tokens": int(counts[idx].item()),
                    "total_tokens": total_tokens,
                    "clamped": self._clamp_label(idx),
                }
                for idx in chosen
            ]

    def forward(self, x, **kwargs):
        if self.config.use_error_term:
            raise NotImplementedError("use_error_term is not implemented yet "
                                      "(matformer/interpretability/sae/sparse_autoencoders.py)")
        is_plain_tensor = isinstance(x, torch.Tensor)
        unpadded = None
        if is_plain_tensor:
            activations = x.reshape(-1, self.d_in).to(self.compute_dtype)
        elif isinstance(x, PaddedTensor):
            unpadded = x.unpad()
            activations = unpadded.tensor.reshape(-1, self.d_in).to(self.compute_dtype)
        else:
            activations = x.tensor.reshape(-1, self.d_in).to(self.compute_dtype)
        with torch.autocast(activations.device.type, enabled=False):
            feature_acts, hidden_pre = self.encode(
                activations, layout=x if not is_plain_tensor and x is not None and hasattr(x, "tensor") else None)
            if not self.training:
                feature_acts = self._apply_feature_interventions(feature_acts)
                self._record_top_features(feature_acts)
            sae_out = self.decode(feature_acts)
            if self.training:
                self.forward_count += 1
                with torch.no_grad():
                    fired, hits, l0 = self.activity(feature_acts, self.d_sae)
                    self.steps_since_fired += 1
                    self.steps_since_fired[fired] = 0
                    self.firing_count += hits
                    self.tokens_seen += activations.shape[0]
                    dead_neuron_mask = self.steps_since_fired > self.config.dead_feature_window
                per_token_error = self.loss_fn(sae_out, activations).sum(dim=-1)
                self.cache.storage.setdefault("sae_losses", {})[self.id] = per_token_error.mean()
                self.cache.additional_losses += self.calculate_aux_loss(
                    activations, feature_acts, hidden_pre, sae_out, dead_neuron_mask)
                self.additional_logs(activations, per_token_error, l0, dead_neuron_mask)
                return None

        should_return = (
            self.intervene
            or bool(self.feature_clamps)
            or bool(self.feature_scales)
            or not self.config.ignore_sae_output
        )
        if not should_return:
            return None
        if is_plain_tensor:
            return sae_out.reshape(x.shape).to(x.dtype)
        if unpadded is not None:
            return replace(unpadded, tensor=sae_out.reshape(unpadded.tensor.shape).to(unpadded.tensor.dtype)).pad(x.tensor.shape[1])
        return replace(x, tensor=sae_out.reshape(x.tensor.shape).to(x.tensor.dtype))


class TopK(nn.Module):
    def __init__(self, k: int, relu: bool = True, sparse: bool = False):
        super().__init__()
        self.k = k
        self.relu = relu
        self.sparse = sparse

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        values, indices = torch.topk(x, k=self.k, dim=-1, sorted=False)
        return scatter_topk(values.relu() if self.relu else values, indices, x.shape, self.sparse)


@registry.register_dataclass("plugin", "topk_sae")
@dataclass
class TopKSAEConfig(SparseAutoEncoderConfig):
    k: int = 50
    expansion_factor: int = 16
    relu: bool = True
    aux_loss_coefficient: float = 1 / 32
    decoder_init_norm: float = 1.0
    rescale_acts_by_decoder_norm: bool = True
    sparse_activations: bool = True


@registry.register("plugin", "topk_sae", "default")
class TopKAutoEncoder(SparseAutoEncoder):
    name = "topk_sae"

    def get_activation_fn(self):
        return TopK(self.config.k, relu=self.config.relu, sparse=self.config.sparse_activations)

    def calculate_aux_loss(self, sae_in, feature_acts, hidden_pre, sae_out, dead_neuron_mask):
        losses = super().calculate_aux_loss(sae_in, feature_acts, hidden_pre, sae_out, dead_neuron_mask)
        if (num_dead := int(dead_neuron_mask.sum())) == 0:
            return losses
        k_aux = sae_in.shape[-1] // 2
        scale = min(num_dead / k_aux, 1.0)
        auxk_latents = torch.where(dead_neuron_mask[None], hidden_pre, -torch.inf)
        auxk_topk = auxk_latents.topk(min(k_aux, num_dead), sorted=False)
        auxk_acts = torch.zeros_like(hidden_pre).scatter_(-1, auxk_topk.indices, auxk_topk.values)
        scale_by_norm = 1.0 / self.decoder_norms if self.config.rescale_acts_by_decoder_norm else None
        recons = acts_times_w_dec(auxk_acts, self.W_dec, scale_by_norm)
        auxk = (recons - (sae_in - sae_out).detach()).pow(2).sum(-1).mean()
        losses.append(AdditionalLoss(f"sae/{self.id}/topk_aux_loss",
                                     self.coefficient(self.config.aux_loss_coefficient) * scale * auxk))
        return losses


class BatchTopK(nn.Module):
    def __init__(self, k: float, threshold_lr: float = 1e-3, relu: bool = True):
        super().__init__()
        self.k = k
        self.threshold_lr = threshold_lr
        self.relu = relu
        self.register_buffer("threshold", torch.zeros((), dtype=torch.float64))

    def _apply(self, fn, recurse=True):
        super()._apply(fn, recurse)
        if self.threshold.dtype != torch.float64:
            self.threshold = self.threshold.to(torch.float64)
        return self

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self.training:
            return (x.relu() if self.relu else x) * (x > self.threshold.to(x.dtype))
        acts = x.relu() if self.relu else x
        flat = acts.flatten()
        kept = torch.topk(flat, min(int(self.k * acts.shape[0]), flat.numel()), sorted=False)
        with torch.no_grad():
            if kept.values.numel():
                minimum = kept.values.min().to(self.threshold.dtype)
                self.threshold += self.threshold_lr * (minimum - self.threshold)
        return torch.zeros_like(flat).scatter_(-1, kept.indices, kept.values).reshape(acts.shape)


@registry.register_dataclass("plugin", "batchtopk_sae")
@dataclass
class BatchTopKSAEConfig(TopKSAEConfig):
    k: float = 1.0
    topk_threshold_lr: float = 1e-3


@registry.register("plugin", "batchtopk_sae", "default")
class BatchTopKAutoEncoder(TopKAutoEncoder):
    name = "batchtopk_sae"

    def get_activation_fn(self):
        return BatchTopK(self.config.k, self.config.topk_threshold_lr, relu=self.config.relu)


def rectangle(x: torch.Tensor) -> torch.Tensor:
    return ((x > -0.5) & (x < 0.5)).to(x)


class JumpReLUFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, threshold, bandwidth):
        ctx.save_for_backward(x, threshold)
        ctx.bandwidth = bandwidth
        return (x * (x > threshold)).to(x)

    @staticmethod
    def backward(ctx, grad_output):
        x, threshold = ctx.saved_tensors
        ste = (threshold / ctx.bandwidth) * rectangle((x - threshold) / ctx.bandwidth) * grad_output
        return (x > threshold) * grad_output, -ste.sum(dim=0), None


class StepFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, threshold, bandwidth):
        ctx.save_for_backward(x, threshold)
        ctx.bandwidth = bandwidth
        return (x > threshold).to(x)

    @staticmethod
    def backward(ctx, grad_output):
        x, threshold = ctx.saved_tensors
        ste = (1.0 / ctx.bandwidth) * rectangle((x - threshold) / ctx.bandwidth) * grad_output
        return None, -ste.sum(dim=0), None


class JumpReLU(nn.Module):
    def __init__(self, d_sae: int, init_threshold: float, bandwidth: float, dtype: torch.dtype = None):
        super().__init__()
        self.threshold = nn.Parameter(torch.full((d_sae,), init_threshold, dtype=dtype))
        self.bandwidth = bandwidth

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return JumpReLUFunction.apply(x, self.threshold.to(x.dtype), self.bandwidth)


@registry.register_dataclass("plugin", "jumprelu_sae")
@dataclass
class JumpReLUSAEConfig(SparseAutoEncoderConfig):
    jumprelu_init_threshold: float = 0.01
    jumprelu_bandwidth: float = 0.05
    l0_coefficient: float = 1.0
    apply_b_dec_to_input: bool = False


@registry.register("plugin", "jumprelu_sae", "default")
class JumpReLUAutoEncoder(SparseAutoEncoder):
    name = "jumprelu_sae"

    def get_activation_fn(self):
        return JumpReLU(self.d_sae, self.config.jumprelu_init_threshold,
                        self.config.jumprelu_bandwidth, dtype=self.compute_dtype)

    def init_weights(self):
        super().init_weights()
        self.activation_fn.threshold.data.fill_(self.config.jumprelu_init_threshold)

    def forward(self, x, **kwargs):
        if self.training:
            with torch.no_grad():
                self.activation_fn.threshold.clamp_(min=0.0)
        return super().forward(x, **kwargs)

    def calculate_aux_loss(self, sae_in, feature_acts, hidden_pre, sae_out, dead_neuron_mask):
        losses = super().calculate_aux_loss(sae_in, feature_acts, hidden_pre, sae_out, dead_neuron_mask)
        l0 = StepFunction.apply(hidden_pre, self.activation_fn.threshold.to(hidden_pre.dtype),
                               self.config.jumprelu_bandwidth).sum(dim=-1)
        losses.append(AdditionalLoss(f"sae/{self.id}/l0_loss",
                                     self.coefficient(self.config.l0_coefficient) * l0.mean()))
        return losses


@registry.register_dataclass("plugin", "standard_sae")
@dataclass
class StandardSAEConfig(SparseAutoEncoderConfig):
    l1_coefficient: float = 1e-3


@registry.register("plugin", "standard_sae", "default")
class StandardAutoEncoder(SparseAutoEncoder):
    name = "standard_sae"
