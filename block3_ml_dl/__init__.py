"""Block 3: Classical Machine Learning and Sequential Deep Learning."""

from block3_ml_dl.ml_predictor import MLRiskPredictor

__all__ = ["MLRiskPredictor"]

try:
    from block3_ml_dl.dl_predictor import DLRiskPredictor  # noqa: F401

    __all__.append("DLRiskPredictor")
except ImportError:
    # Worker 2's Deep Learning predictor may not be merged yet.
    pass
