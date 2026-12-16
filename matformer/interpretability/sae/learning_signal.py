from matformer.matformer_registry import registry
from matformer.training import LearningSignal


@registry.register("learning_signal", "sae_training", "default")
class SAETrainingLearningSignal(LearningSignal):
    def prepare_inputs(self, batch):
        return batch, {}

    def model_kwargs(self, metadata):
        return {"return_type": "hidden"}

    def select_targets(self, predictions, batch, metadata):
        losses = self.wrapper.cache.storage.pop("sae_losses", {})
        if not losses:
            raise ValueError("No SAE reported a reconstruction loss: is any SAE plugin mounted on a "
                             "socket the forward pass actually reaches, and is the model in training mode?")
        return losses, None

    def loss_function(self, predictions, targets):
        self.losses = predictions
        return sum(predictions.values())

    def post_loss(self, loss, predictions, targets):
        for sae, value in predictions.items():
            self.log(f"train/sae/{sae}/reconstruction", value.float(), prog_bar=False)
