"""
Scorer Module for Hybrid iPrOp.

Provides local emotion classification using DistilBERT, enabling zero-cost
evaluation during the prompt optimization loop.

Architecture:
=============
Since DistilBERT is a fine-tuned classification model (not an instruction-
following LLM), we use **Input Augmentation** to simulate prompt-conditioned
classification:

    input = f"{prompt}\\nText: {sample_text}"

This prepends the optimization prompt to each text sample, allowing the
model to (partially) condition on the instruction style.

Model Details:
- Name: bhadresh-savani/distilbert-base-uncased-emotion
- Labels: sadness, joy, love, anger, fear, surprise (6 classes)
- Base: DistilBERT (66M parameters)
- Task: Multi-class emotion classification

Thread Safety:
- Model is loaded once and cached
- Inference is thread-safe (no shared mutable state)
- Batch processing for efficiency
"""

from __future__ import annotations

import logging
from typing import List, Optional
from dataclasses import dataclass, field

import torch
import numpy as np
from transformers import (
    pipeline, 
    AutoModelForSequenceClassification, 
    AutoTokenizer,
    Pipeline,
)
from sklearn.metrics import accuracy_score, f1_score

from config import get_config, EMOTION_LABELS

logger = logging.getLogger(__name__)


# =============================================================================
# DATA CLASSES
# =============================================================================

@dataclass
class ErrorCase:
    """
    A single misclassification case for error analysis.
    
    Used in PE2-style meta-prompts to provide specific examples
    of model failures.
    """
    index: int
    text: str
    predicted: str
    gold: str
    confidence: float = 0.0
    
    def to_dict(self) -> dict:
        """Convert to dictionary for serialization."""
        return {
            "index": self.index,
            "text": self.text[:100],  # Truncate for display
            "predicted": self.predicted,
            "gold": self.gold,
            "confidence": self.confidence,
        }


@dataclass
class EvaluationResult:
    """
    Container for evaluation metrics from a single prompt.
    
    Provides comprehensive metrics for optimization:
    - accuracy: Overall classification accuracy
    - f1_macro: Macro-averaged F1 (balanced across classes)
    - f1_weighted: Weighted F1 (accounts for class imbalance)
    - distribution_vectors: Per-sample probability distributions (for JSD)
    - predictions: List of predicted labels
    - gold_labels: List of ground truth labels
    - errors: Misclassified samples for error analysis
    """
    accuracy: float
    f1_macro: float
    f1_weighted: float
    distribution_vectors: List[np.ndarray] = field(default_factory=list)
    predictions: List[str] = field(default_factory=list)
    gold_labels: List[str] = field(default_factory=list)
    errors: List[ErrorCase] = field(default_factory=list)
    
    @property
    def error_rate(self) -> float:
        """Proportion of incorrect predictions."""
        return 1.0 - self.accuracy
    
    @property
    def n_samples(self) -> int:
        """Number of samples evaluated."""
        return len(self.predictions)
    
    @property
    def n_errors(self) -> int:
        """Number of misclassifications."""
        return len(self.errors)
    
    def get_confusion_pairs(self) -> dict:
        """
        Get counts of confusion pairs (predicted -> gold).
        
        Useful for identifying systematic error patterns.
        """
        confusion = {}
        for err in self.errors:
            pair = (err.predicted, err.gold)
            confusion[pair] = confusion.get(pair, 0) + 1
        return confusion


# =============================================================================
# MAIN SCORER CLASS
# =============================================================================

class EmotionScorer:
    """
    Local DistilBERT-based emotion classifier for prompt evaluation.
    
    Uses Input Augmentation strategy: prepends the optimization prompt
    to each text sample before classification. This simulates how a
    prompting-based model would use instructions.
    
    Thread Safety:
        - Model is loaded once in __init__
        - evaluate() is thread-safe (no shared mutable state)
        - Use a single instance across threads
    
    Memory Management:
        - Model is loaded to specified device (CPU/CUDA)
        - Batch processing reduces memory spikes
        - Distributions are stored as float32 for efficiency
    
    Example:
        >>> scorer = EmotionScorer()
        >>> result = scorer.evaluate(
        ...     prompt="Classify the emotional appraisal of the writer",
        ...     texts=["I missed the bus again"],
        ...     labels=["sadness"]
        ... )
        >>> print(f"F1: {result.f1_macro:.3f}")
        F1: 0.847
    """
    
    def __init__(self, device: Optional[str] = None):
        """
        Initialize the emotion scorer.
        
        Args:
            device: Device to run inference on ("cuda", "cpu", or None for auto)
        
        Note:
            Model loading may take a few seconds on first initialization.
            The model is cached after first load.
        """
        self._config = get_config()
        self._device = device or self._config.scorer.device
        self._model_name = self._config.scorer.model_name
        
        # Auto-detect CUDA availability
        if self._device == "cuda" and not torch.cuda.is_available():
            logger.warning("CUDA requested but not available, falling back to CPU")
            self._device = "cpu"
        
        logger.info(f"Loading emotion model: {self._model_name}")
        logger.info(f"Using device: {self._device}")
        
        # Load model and tokenizer
        try:
            self._tokenizer = AutoTokenizer.from_pretrained(self._model_name)
            self._model = AutoModelForSequenceClassification.from_pretrained(self._model_name)
            self._model.to(self._device)
            self._model.eval()
            
            # Create pipeline for efficient batch inference
            self._classifier: Pipeline = pipeline(
                "text-classification",
                model=self._model,
                tokenizer=self._tokenizer,
                device=0 if self._device == "cuda" else -1,
                return_all_scores=True,
            )
            
            logger.info("Model loaded successfully")
            
        except Exception as e:
            logger.error(f"Failed to load model: {e}")
            raise RuntimeError(f"Model initialization failed: {e}") from e
        
        # Build label mappings
        self._label2id = {label: i for i, label in enumerate(EMOTION_LABELS)}
        self._id2label = {i: label for i, label in enumerate(EMOTION_LABELS)}
    
    @property
    def device(self) -> str:
        """The device being used for inference."""
        return self._device
    
    @property
    def model_name(self) -> str:
        """The Hugging Face model identifier."""
        return self._model_name
    
    def _augment_input(self, prompt: str, text: str) -> str:
        """
        Apply Input Augmentation strategy.
        
        Prepends the optimization prompt to the input text, simulating
        how instruction-tuned models process prompts.
        
        Args:
            prompt: The instruction/prompt being optimized
            text: The text sample to classify
        
        Returns:
            Augmented input string
        """
        # Clean inputs
        prompt = prompt.strip()
        text = text.strip()
        
        return f"{prompt}\nText: {text}"
    
    def evaluate(
        self,
        prompt: str,
        texts: List[str],
        labels: List[str],
        return_distributions: bool = True,
        max_errors: int = 10,
    ) -> EvaluationResult:
        """
        Evaluate a prompt on a set of text samples.
        
        Args:
            prompt: The prompt/instruction to evaluate
            texts: List of text samples
            labels: Ground truth emotion labels for each sample
            return_distributions: Whether to return per-sample probability vectors
            max_errors: Maximum number of error cases to collect
        
        Returns:
            EvaluationResult containing accuracy, F1, distributions, and errors
        
        Raises:
            ValueError: If texts and labels have different lengths
        """
        if len(texts) != len(labels):
            raise ValueError(f"texts ({len(texts)}) and labels ({len(labels)}) must have same length")
        
        if not texts:
            return EvaluationResult(
                accuracy=0.0,
                f1_macro=0.0,
                f1_weighted=0.0,
            )
        
        # Augment inputs with prompt
        augmented_inputs = [self._augment_input(prompt, text) for text in texts]
        
        # Run batch inference
        predictions: List[str] = []
        distributions: List[np.ndarray] = []
        confidences: List[float] = []
        
        batch_size = self._config.scorer.batch_size
        
        with torch.no_grad():
            for i in range(0, len(augmented_inputs), batch_size):
                batch = augmented_inputs[i:i + batch_size]
                outputs = self._classifier(batch)
                
                for sample_output in outputs:
                    dist, pred_label, pred_score = self._parse_classifier_output(sample_output)
                    
                    predictions.append(pred_label)
                    confidences.append(pred_score)
                    if return_distributions:
                        distributions.append(dist)
        
        # Calculate metrics (only for valid labels)
        valid_mask = [l.lower() in self._label2id for l in labels]
        valid_labels = [l.lower() for l, m in zip(labels, valid_mask) if m]
        valid_preds = [p for p, m in zip(predictions, valid_mask) if m]
        
        if valid_labels:
            accuracy = accuracy_score(valid_labels, valid_preds)
            f1_macro = f1_score(valid_labels, valid_preds, average="macro", zero_division=0)
            f1_weighted = f1_score(valid_labels, valid_preds, average="weighted", zero_division=0)
        else:
            accuracy = f1_macro = f1_weighted = 0.0
        
        # Collect error cases
        errors: List[ErrorCase] = []
        for i, (text, pred, gold, conf) in enumerate(zip(texts, predictions, labels, confidences)):
            if pred != gold.lower() and len(errors) < max_errors:
                errors.append(ErrorCase(
                    index=i,
                    text=text,
                    predicted=pred,
                    gold=gold.lower(),
                    confidence=conf,
                ))
        
        return EvaluationResult(
            accuracy=accuracy,
            f1_macro=f1_macro,
            f1_weighted=f1_weighted,
            distribution_vectors=distributions,
            predictions=predictions,
            gold_labels=[l.lower() for l in labels],
            errors=errors,
        )
    
    def _parse_classifier_output(self, sample_output: List[dict]) -> tuple:
        """
        Parse the classifier pipeline output into distribution and prediction.
        
        Args:
            sample_output: List of {label, score} dicts from pipeline
        
        Returns:
            Tuple of (distribution_array, predicted_label, confidence)
        """
        dist = np.zeros(len(EMOTION_LABELS), dtype=np.float32)
        pred_label = "unknown"
        pred_score = 0.0
        
        for item in sample_output:
            label = item["label"].lower()
            if label in self._label2id:
                idx = self._label2id[label]
                dist[idx] = item["score"]
                if item["score"] > pred_score:
                    pred_score = item["score"]
                    pred_label = label
        
        return dist, pred_label, pred_score
    
    def get_aggregated_distribution(
        self,
        prompt: str,
        texts: List[str],
    ) -> np.ndarray:
        """
        Get the mean probability distribution across all samples.
        
        Useful for calculating JSD between prompt variants to measure
        brittleness at the aggregate level.
        
        Args:
            prompt: The prompt to evaluate
            texts: Text samples to aggregate over
        
        Returns:
            Mean probability vector across all samples (shape: [n_classes])
        """
        result = self.evaluate(
            prompt=prompt,
            texts=texts,
            labels=[""] * len(texts),  # Dummy labels
            return_distributions=True,
        )
        
        if not result.distribution_vectors:
            return np.ones(len(EMOTION_LABELS)) / len(EMOTION_LABELS)
        
        distributions = np.array(result.distribution_vectors)
        return distributions.mean(axis=0)
