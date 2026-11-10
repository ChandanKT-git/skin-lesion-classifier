class CheckpointSelector:
    """Selects the checkpoint maximizing mean high-risk recall at specificity >= 0.80."""

    def select(self, validation_outputs):
        raise NotImplementedError
