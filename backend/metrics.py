"""
Metrics Module for Hybrid iPrOp.

Implements Jensen-Shannon Divergence (JSD) and entropy calculations for
quantifying prompt brittleness and output stability.

Mathematical Foundation:
========================

Jensen-Shannon Divergence (JSD) is the preferred metric for comparing 
probability distributions in prompt robustness research because:
1. Symmetric: JSD(P||Q) = JSD(Q||P)
2. Bounded: 0 ≤ JSD ≤ 1 (when using base-2 log)
3. Well-defined even when distributions have disjoint support

JSD is defined as:
    JSD(P || Q) = 0.5 * KL(P || M) + 0.5 * KL(Q || M)
    where M = 0.5 * (P + Q)

Reference:
- Li et al. (2025) - "Are Humans as Brittle as Large Language Models?"
  Uses JSD to measure output stability under prompt perturbations.

Type Safety:
- All functions use NumPy arrays with explicit dtype
- Input validation prevents division by zero
- Return types are explicitly annotated
"""

from __future__ import annotations

import logging
from typing import Union, List, TypeAlias

import numpy as np
from scipy.spatial.distance import jensenshannon
from scipy.stats import entropy as scipy_entropy

logger = logging.getLogger(__name__)

# Type aliases for clarity
ProbabilityVector: TypeAlias = Union[np.ndarray, List[float]]


# =============================================================================
# CORE METRICS
# =============================================================================

def calculate_jsd(
    dist_a: ProbabilityVector,
    dist_b: ProbabilityVector,
    validate: bool = True,
) -> float:
    """
    Calculate Jensen-Shannon Divergence between two probability distributions.
    
    JSD measures the similarity between two distributions, with:
    - 0.0 = identical distributions (no brittleness)
    - 1.0 = maximally different distributions (high brittleness)
    
    Args:
        dist_a: First probability distribution (e.g., softmax output for prompt A)
        dist_b: Second probability distribution (e.g., softmax output for prompt B)
        validate: Whether to validate inputs (disable for performance in tight loops)
    
    Returns:
        JSD value in range [0, 1]. Lower values indicate more similar distributions.
    
    Raises:
        ValueError: If distributions have different lengths or are empty
    
    Example:
        >>> dist_a = [0.1, 0.7, 0.1, 0.05, 0.05]  # Original prompt output
        >>> dist_b = [0.15, 0.65, 0.1, 0.05, 0.05]  # Perturbed prompt output
        >>> jsd = calculate_jsd(dist_a, dist_b)
        >>> print(f"Brittleness: {jsd:.4f}")  # Low JSD = robust prompt
        Brittleness: 0.0023
    
    Note:
        scipy.spatial.distance.jensenshannon returns sqrt(JSD), so we square it.
    """
    # Convert to numpy arrays with explicit dtype
    p = np.asarray(dist_a, dtype=np.float64)
    q = np.asarray(dist_b, dtype=np.float64)
    
    if validate:
        _validate_distributions(p, q)
    
    # Normalize to ensure valid probability distributions
    p = _normalize_distribution(p)
    q = _normalize_distribution(q)
    
    # scipy.spatial.distance.jensenshannon returns sqrt(JSD)
    jsd_sqrt = jensenshannon(p, q, base=2)
    
    return float(jsd_sqrt ** 2)


def calculate_entropy(
    distribution: ProbabilityVector,
    validate: bool = True,
) -> float:
    """
    Calculate Shannon entropy of a probability distribution.
    
    Entropy measures uncertainty/confidence:
    - Low entropy = confident predictions (peaked distribution)
    - High entropy = uncertain predictions (flat distribution)
    
    For a distribution over N classes:
    - Minimum entropy: 0 (deterministic, all mass on one class)
    - Maximum entropy: log2(N) (uniform distribution)
    
    Args:
        distribution: Probability distribution (e.g., softmax output)
        validate: Whether to validate input
    
    Returns:
        Entropy value in bits (base-2 log). Range [0, log2(N)].
    
    Example:
        >>> confident = [0.9, 0.05, 0.025, 0.025]
        >>> uncertain = [0.25, 0.25, 0.25, 0.25]
        >>> print(f"Confident prediction entropy: {calculate_entropy(confident):.2f} bits")
        Confident prediction entropy: 0.57 bits
        >>> print(f"Uncertain prediction entropy: {calculate_entropy(uncertain):.2f} bits")
        Uncertain prediction entropy: 2.00 bits
    """
    p = np.asarray(distribution, dtype=np.float64)
    
    if validate:
        if p.size == 0:
            raise ValueError("Distribution cannot be empty")
        if np.any(p < 0):
            raise ValueError("Distribution cannot contain negative values")
    
    p = _normalize_distribution(p)
    
    return float(scipy_entropy(p, base=2))


# =============================================================================
# COMPOSITE METRICS
# =============================================================================

def calculate_brittleness_score(
    original_dist: ProbabilityVector,
    perturbed_dists: List[ProbabilityVector],
) -> dict:
    """
    Calculate comprehensive brittleness metrics for a prompt.
    
    Given the output distribution for an original prompt and multiple
    perturbed versions, compute stability metrics that quantify how
    much the model's predictions change under semantically equivalent
    perturbations.
    
    A robust prompt should have low brittleness scores (outputs remain
    stable despite surface-level changes to the prompt).
    
    Args:
        original_dist: Distribution from the original prompt
        perturbed_dists: List of distributions from semantically equivalent 
                        perturbations (typos, label reordering, paraphrases)
    
    Returns:
        Dictionary containing:
        - mean_jsd: Average JSD across all perturbations
        - max_jsd: Maximum JSD (worst-case brittleness)
        - min_jsd: Minimum JSD (best-case stability)
        - std_jsd: Standard deviation of JSD values
        - original_entropy: Entropy of original distribution
        - n_perturbations: Number of perturbations tested
    
    Example:
        >>> original = [0.1, 0.8, 0.1]
        >>> perturbed = [[0.1, 0.75, 0.15], [0.15, 0.7, 0.15]]
        >>> metrics = calculate_brittleness_score(original, perturbed)
        >>> print(f"Average brittleness: {metrics['mean_jsd']:.4f}")
    """
    base_result = {
        "mean_jsd": 0.0,
        "max_jsd": 0.0,
        "min_jsd": 0.0,
        "std_jsd": 0.0,
        "original_entropy": calculate_entropy(original_dist),
        "n_perturbations": 0,
    }
    
    if not perturbed_dists:
        logger.warning("No perturbations provided for brittleness calculation")
        return base_result
    
    jsd_values = []
    for i, perturbed in enumerate(perturbed_dists):
        try:
            jsd = calculate_jsd(original_dist, perturbed)
            jsd_values.append(jsd)
        except ValueError as e:
            logger.warning(f"Skipping perturbation {i}: {e}")
            continue
    
    if not jsd_values:
        logger.error("No valid perturbations for brittleness calculation")
        return base_result
    
    jsd_array = np.array(jsd_values)
    
    return {
        "mean_jsd": float(np.mean(jsd_array)),
        "max_jsd": float(np.max(jsd_array)),
        "min_jsd": float(np.min(jsd_array)),
        "std_jsd": float(np.std(jsd_array)),
        "original_entropy": base_result["original_entropy"],
        "n_perturbations": len(jsd_values),
    }


def calculate_prediction_confidence(distribution: ProbabilityVector) -> dict:
    """
    Calculate confidence metrics for a prediction distribution.
    
    Useful for understanding model certainty beyond just the argmax.
    
    Args:
        distribution: Probability distribution (e.g., softmax output)
    
    Returns:
        Dictionary containing:
        - max_prob: Maximum probability (top-1 confidence)
        - margin: Difference between top-1 and top-2 probabilities
        - entropy: Shannon entropy (uncertainty measure)
        - normalized_entropy: Entropy / max_entropy (0=certain, 1=uniform)
    """
    p = np.asarray(distribution, dtype=np.float64)
    p = _normalize_distribution(p)
    
    sorted_probs = np.sort(p)[::-1]  # Descending order
    
    max_prob = sorted_probs[0]
    margin = sorted_probs[0] - sorted_probs[1] if len(sorted_probs) > 1 else 1.0
    entropy = calculate_entropy(p, validate=False)
    max_entropy = np.log2(len(p)) if len(p) > 1 else 1.0
    
    return {
        "max_prob": float(max_prob),
        "margin": float(margin),
        "entropy": float(entropy),
        "normalized_entropy": float(entropy / max_entropy) if max_entropy > 0 else 0.0,
    }


# =============================================================================
# INTERNAL UTILITIES
# =============================================================================

def _validate_distributions(p: np.ndarray, q: np.ndarray) -> None:
    """Validate that two distributions are compatible for comparison."""
    if p.size == 0 or q.size == 0:
        raise ValueError("Distributions cannot be empty")
    
    if p.shape != q.shape:
        raise ValueError(f"Distribution shapes must match: {p.shape} vs {q.shape}")
    
    if np.any(p < 0) or np.any(q < 0):
        raise ValueError("Distributions cannot contain negative values")


def _normalize_distribution(p: np.ndarray, epsilon: float = 1e-10) -> np.ndarray:
    """
    Normalize array to valid probability distribution.
    
    Adds small epsilon to avoid log(0) in entropy/JSD calculations,
    then re-normalizes to ensure sum = 1.
    """
    # Ensure non-negative
    p = np.maximum(p, 0.0)
    
    # Add epsilon to avoid log(0)
    p = np.clip(p, epsilon, None)
    
    # Normalize to sum to 1
    total = np.sum(p)
    if total > 0:
        p = p / total
    else:
        # Fallback to uniform if all zeros
        p = np.ones_like(p) / len(p)
    
    return p
