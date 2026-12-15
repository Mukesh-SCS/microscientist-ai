"""MicroEncoder — self-supervised survey representation learning.

Trains only on permitted development survey patches (or explicitly documented
synthetic pretraining). Never uses held-out AFM/EDS/evaluation imagery as
supervision. Downstream utility must be demonstrated separately from reconstruction.
"""

from .encoder import MicroEncoder, count_parameters
from .embeddings import EmbeddingExtractor, load_encoder_checkpoint

__all__ = [
    "MicroEncoder",
    "count_parameters",
    "EmbeddingExtractor",
    "load_encoder_checkpoint",
]
