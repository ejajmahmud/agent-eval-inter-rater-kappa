"""Agent Eval Inter-Rater Kappa: Cohen's kappa, Fleiss' kappa, and confusion matrices."""
from .core import (
    InterRaterAgreementAnalyzer,
    MultiRaterReport,
    PairwiseKappaResult,
    interpret_kappa,
)

__version__ = "0.1.0"
__all__ = [
    "InterRaterAgreementAnalyzer",
    "MultiRaterReport",
    "PairwiseKappaResult",
    "interpret_kappa",
]
