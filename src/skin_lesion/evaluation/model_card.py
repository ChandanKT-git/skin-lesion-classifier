class ModelCardGenerator:
    """Writes a versioned Markdown model card from OOF metrics and config hash."""

    def generate(self, metrics_report, metadata) -> str:
        raise NotImplementedError
