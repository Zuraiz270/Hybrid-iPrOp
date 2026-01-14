"""
Backend module for Hybrid iPrOp.

This package contains:
- metrics.py: Jensen-Shannon Divergence and entropy calculations
- scorer.py: Local DistilBERT emotion classifier
- optimizer.py: Gemini-based OPRO/PE2 prompt optimization
"""

from .metrics import calculate_jsd, calculate_entropy
from .scorer import EmotionScorer
from .optimizer import PromptOptimizer, OptimizationStrategy

__all__ = [
    "calculate_jsd",
    "calculate_entropy", 
    "EmotionScorer",
    "PromptOptimizer",
    "OptimizationStrategy",
]
