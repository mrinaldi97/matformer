# matformer/interface/commands/sae.py
"""Live Sparse Autoencoder feature inspection and clamping commands."""
from __future__ import annotations

from matformer.interface.commands.base import MatformerCommands
from matformer.interface.commands.command_utils import active_model, parse_bool
from matformer.interpretability.sae.sparse_autoencoders import SparseAutoEncoder
from matformer.matformer_registry import registry
from matformer.utils import env_variables


def _resolve_sae(id: str = None, required: bool = True) -> SparseAutoEncoder | None:
    model = active_model(required=required)
    if model is None:
        return None
    found = model.find_plugin(cls=SparseAutoEncoder, id_or_socket=id, as_list=True)
    if found:
        return found[0]
    if required:
        raise RuntimeError(f"no mounted SAE '{id}'" if id else "no SAE plugin mounted on the loaded model")
    return None


@registry.register_commands("sae", description="Live Sparse Autoencoder feature inspection and clamping")
class SAECommands(MatformerCommands):
    namespace = "sae"
    views = {
        "list": {"path": "saes", "columns": ["id", "socket", "kind", "d_in", "d_sae", "clamps", "intervene"],
                 "empty": "no SAE mounted"},
        "features": {"path": "features", "columns": ["feature", "max", "mean", "active_tokens", "clamped"],
                     "empty": "no active SAE features recorded"},
    }

    def list(self) -> dict:
        """List all Sparse Autoencoder plugins mounted on the active model."""
        model = active_model(required=False)
        saes = model.find_plugin(cls=SparseAutoEncoder, as_list=True) if model is not None else []
        return {"saes": [{
            "id": s.id, "socket": getattr(getattr(s, "socket", None), "address", ""),
            "kind": getattr(s, "kind", "") or getattr(type(s), "name", "sae"),
            "d_in": int(s.d_in), "d_sae": int(s.d_sae),
            "clamps": len(set(s.feature_clamps) | set(s.feature_scales)),
            "intervene": bool(s.intervene),
        } for s in saes]}

    def features(self, id: str = None, topk: int = env_variables.SAE_TOPK_DEFAULT) -> dict:
        """Return top-k active features and current clamp/scale state for a mounted SAE."""
        sae = _resolve_sae(id=id, required=False)
        if sae is None:
            return {"id": None, "socket": "", "intervene": False, "clamps": {}, "scales": {}, "features": []}
        return sae.intervention_state(topk=int(topk or env_variables.SAE_TOPK_DEFAULT))

    def clamp(self, feature: int, value: float = None, scale: float = None,
              id: str = None, intervene: bool = True) -> dict:
        """Clamp or scale a single SAE feature activation."""
        return _resolve_sae(id=id, required=True).clamp_feature(
            feature, value=value, scale=scale, intervene=parse_bool(intervene, default=True),
        )

    def clear_clamps(self, id: str = None, feature: int = None) -> dict:
        """Clear one or all feature clamps/scales on a mounted SAE."""
        return _resolve_sae(id=id, required=True).clear_clamps(feature=feature)

    def set_intervene(self, enabled: bool = True, id: str = None) -> dict:
        """Enable or disable live SAE feature interventions."""
        sae = _resolve_sae(id=id, required=True)
        sae.intervene = parse_bool(enabled, default=True)
        return sae.intervention_state(include_maps=False,
                                      msg=f"SAE intervene {'on' if sae.intervene else 'off'} ({sae.id})")
