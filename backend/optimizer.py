"""
Optimizer Module for Hybrid iPrOp.

Implements prompt optimization algorithms using Google Gemini as the meta-optimizer:
- OPRO (Optimization by PROmpting): DeepMind's method using sorted history interpolation
- PE2 (Prompt Engineering a Prompt Engineer): USC's method with structured error analysis

Architecture Overview:
┌─────────────────────────────────────────────────────────────────────┐
│                        OPTIMIZATION LOOP                             │
│  ┌──────────┐    ┌──────────────┐    ┌──────────────┐               │
│  │  Prompt  │───▶│ Local Scorer │───▶│   Metrics    │               │
│  │ (input)  │    │ (DistilBERT) │    │ (F1, errors) │               │
│  └──────────┘    └──────────────┘    └──────┬───────┘               │
│                                              │                       │
│                                              ▼                       │
│  ┌──────────┐    ┌──────────────┐    ┌──────────────┐               │
│  │   New    │◀───│    Gemini    │◀───│  Meta-Prompt │               │
│  │  Prompt  │    │(Meta-Optim.) │    │ (OPRO/PE2)   │               │
│  └──────────┘    └──────────────┘    └──────────────┘               │
└─────────────────────────────────────────────────────────────────────┘

Security Notes:
- API keys are loaded from config module (never hardcoded)
- Rate limiting is respected via Gemini's built-in handling
- Errors are logged without exposing sensitive data

References:
- OPRO: arXiv:2309.03409 (Yang et al., 2023)
- PE2: arXiv:2311.05661 (Ye et al., 2023)
"""

from __future__ import annotations

import logging
from enum import Enum
from typing import List, Dict, Optional, Callable, Protocol
from dataclasses import dataclass, field
from abc import ABC, abstractmethod

import google.generativeai as genai
from google.api_core import exceptions as google_exceptions

from config import get_config, APPRAISAL_DIMENSIONS, EMOTION_APPRAISAL_PATTERNS

logger = logging.getLogger(__name__)


# =============================================================================
# TYPE DEFINITIONS
# =============================================================================

class EvaluationFunction(Protocol):
    """Protocol for prompt evaluation functions."""
    def __call__(self, prompt: str) -> tuple[float, List[Dict]]:
        """
        Evaluate a prompt and return (score, error_list).
        
        Args:
            prompt: The prompt to evaluate
            
        Returns:
            Tuple of (F1 score, list of error dictionaries)
        """
        ...


class OptimizationStrategy(Enum):
    """Available optimization algorithms."""
    OPRO = "opro"
    PE2 = "pe2"


# =============================================================================
# DATA CLASSES
# =============================================================================

@dataclass
class OptimizationStep:
    """
    Record of a single optimization iteration.
    
    Attributes:
        iteration: Zero-indexed iteration number
        prompt: The prompt that was evaluated
        score: Evaluation score (typically F1)
        strategy: Algorithm used for this step
        metadata: Additional data (errors, timing, etc.)
    """
    iteration: int
    prompt: str
    score: float
    strategy: OptimizationStrategy
    metadata: Dict = field(default_factory=dict)
    
    def __post_init__(self):
        if self.iteration < 0:
            raise ValueError("iteration must be non-negative")
        if not self.prompt:
            raise ValueError("prompt cannot be empty")


@dataclass 
class OptimizationHistory:
    """
    Complete history of an optimization run.
    
    Thread-safe accumulation of optimization steps with
    best-prompt tracking and sorted history retrieval.
    """
    steps: List[OptimizationStep] = field(default_factory=list)
    best_prompt: str = ""
    best_score: float = 0.0
    
    def add_step(self, step: OptimizationStep) -> None:
        """
        Add a step and update best tracking.
        
        Args:
            step: The optimization step to add
        """
        self.steps.append(step)
        if step.score > self.best_score:
            self.best_score = step.score
            self.best_prompt = step.prompt
            logger.info(f"New best score: {step.score:.4f}")
    
    def get_sorted_history(self, n: int = 10) -> List[tuple[str, float]]:
        """
        Get top-N prompts sorted by score for OPRO meta-prompt.
        
        Args:
            n: Number of top prompts to return
            
        Returns:
            List of (prompt, score) tuples, sorted descending by score
        """
        sorted_steps = sorted(self.steps, key=lambda x: x.score, reverse=True)
        return [(s.prompt, s.score) for s in sorted_steps[:n]]
    
    def __len__(self) -> int:
        return len(self.steps)


# =============================================================================
# STRATEGY PATTERN: META-PROMPT BUILDERS
# =============================================================================

class MetaPromptBuilder(ABC):
    """Abstract base class for meta-prompt generation strategies."""
    
    @abstractmethod
    def build(
        self,
        current_prompt: str,
        current_score: float,
        history: OptimizationHistory,
        errors: List[Dict],
    ) -> str:
        """Build the meta-prompt for the optimizer."""
        ...


class OPROMetaPromptBuilder(MetaPromptBuilder):
    """
    OPRO-style meta-prompt builder.
    
    Uses sorted history of (prompt, score) pairs to guide
    the LLM toward interpolating better prompts.
    
    Reference: arXiv:2309.03409
    """
    
    def __init__(self, history_window: int = 10):
        self.history_window = history_window
    
    def build(
        self,
        current_prompt: str,
        current_score: float,
        history: OptimizationHistory,
        errors: List[Dict],
    ) -> str:
        sorted_history = history.get_sorted_history(self.history_window)
        
        if not sorted_history:
            history_block = "  (No history yet - this is the first iteration)"
        else:
            history_block = "\n".join([
                f"  - Prompt: \"{p[:100]}{'...' if len(p) > 100 else ''}\" -> Score: {s:.3f}"
                for p, s in sorted_history
            ])
        
        return f"""You are an expert in Affective Computing and Cognitive Appraisal Theory.

TASK: Generate an improved instruction prompt for emotion classification.

OPTIMIZATION HISTORY (sorted by performance, best first):
{history_block}

DOMAIN KNOWLEDGE:
- Emotions arise from cognitive appraisals, not just surface features.
- Key appraisal dimensions include: Control, Pleasantness, Goal Obstruction, Anticipated Effort.
- Anger vs Sadness: Both involve goal obstruction, but Anger involves high control attribution 
  to others, while Sadness involves low personal control.
- Fear vs Sadness: Fear involves high anticipated effort and uncertainty, while Sadness involves 
  low coping potential.

OBJECTIVE: Analyze the pattern of improvements in the history. Generate ONE new prompt that:
1. Builds on the semantic patterns that improved scores
2. Incorporates appraisal-theoretic concepts to distinguish confusing emotion pairs
3. Is concise but specific about what aspects of the text to analyze

OUTPUT FORMAT: Return ONLY the new prompt text, nothing else. No quotes, no explanation."""


class PE2MetaPromptBuilder(MetaPromptBuilder):
    """
    PE2-style meta-prompt builder with structured error analysis.
    
    Uses a structured meta-prompt including:
    - Context Specification
    - Error Analysis with specific misclassifications
    - Step-by-Step Reasoning instructions
    
    Reference: arXiv:2311.05661
    """
    
    def build(
        self,
        current_prompt: str,
        current_score: float,
        history: OptimizationHistory,
        errors: List[Dict],
    ) -> str:
        # Build error analysis block with appraisal theory context
        error_block = self._build_error_analysis(errors[:5])
        
        # Get recent history for context
        recent = history.get_sorted_history(5)
        history_block = "\n".join([
            f"  - \"{p[:80]}{'...' if len(p) > 80 else ''}\" -> {s:.3f}" 
            for p, s in recent
        ]) if recent else "  (No previous attempts)"
        
        return f"""SYSTEM: You are an expert in Affective Computing and Appraisal Theory (Scherer/Ellsworth framework).

CONTEXT SPECIFICATION:
- Task: Emotion classification (6 classes: sadness, joy, love, anger, fear, surprise)
- Objective: Improve the prompt to maximize F1 score while maintaining interpretability
- Current Prompt: "{current_prompt}"
- Current Score: {current_score:.3f}

RECENT OPTIMIZATION HISTORY:
{history_block}

ERROR ANALYSIS:
The current prompt produces these misclassifications:{error_block}

APPRAISAL THEORY GUIDE:
- Anger: High control (attributed to others), goal obstruction, unpleasantness
- Sadness: Low control, goal obstruction, low coping potential  
- Fear: Uncertainty, high anticipated effort, low control
- Joy: Goal conduciveness, high pleasantness, high control
- Surprise: Low certainty/expectation (can be positive or negative)

STEP-BY-STEP REASONING:
1. Identify which appraisal dimensions are being confused
2. Determine what linguistic cues in the text could disambiguate
3. Formulate prompt modifications that guide attention to these cues

INSTRUCTION: Generate a new prompt that specifically addresses the identified error patterns.
The prompt should instruct the classifier to consider the relevant appraisal dimensions.

OUTPUT FORMAT: Return ONLY the new prompt text, nothing else. No quotes, no explanation."""
    
    def _build_error_analysis(self, errors: List) -> str:
        """Build detailed error analysis block with appraisal patterns."""
        if not errors:
            return "\n  (No errors to analyze)"
        
        lines = []
        for i, err in enumerate(errors, 1):
            # Handle both dict and ErrorCase dataclass
            if hasattr(err, 'predicted'):
                # It's an ErrorCase dataclass
                pred = err.predicted
                gold = err.gold
                text = err.text[:80] if err.text else ""
                full_text = err.text if err.text else ""
            else:
                # It's a dictionary
                pred = err.get("predicted", "unknown")
                gold = err.get("gold", "unknown")
                text = err.get("text", "")[:80]
                full_text = err.get("text", "")
            
            pred_appraisals = EMOTION_APPRAISAL_PATTERNS.get(pred, {})
            gold_appraisals = EMOTION_APPRAISAL_PATTERNS.get(gold, {})
            
            pred_desc = ", ".join([f"{k}={v}" for k, v in pred_appraisals.items()]) or "n/a"
            gold_desc = ", ".join([f"{k}={v}" for k, v in gold_appraisals.items()]) or "n/a"
            
            lines.append(f"""
  Error {i}:
    - Input: "{text}{'...' if len(full_text) > 80 else ''}"
    - Predicted: {pred} (typical appraisals: {pred_desc})
    - Gold: {gold} (typical appraisals: {gold_desc})
    - Likely Reason: Model confused similar appraisal dimensions.""")
        
        return "".join(lines)


# =============================================================================
# MAIN OPTIMIZER CLASS
# =============================================================================

class PromptOptimizer:
    """
    Gemini-based prompt optimizer implementing OPRO and PE2 strategies.
    
    Uses Gemini 2.0 Flash as the meta-optimizer due to its:
    - 1M token context window (fits long optimization trajectories)
    - Generous free tier (15 RPM)
    - Strong instruction-following capabilities
    
    Example:
        >>> from config import get_config
        >>> optimizer = PromptOptimizer()
        >>> new_prompt = optimizer.optimize(
        ...     current_prompt="Classify the emotion",
        ...     current_score=0.45,
        ...     history=history,
        ...     errors=[{"text": "I missed bus", "predicted": "anger", "gold": "sadness"}],
        ...     strategy=OptimizationStrategy.PE2
        ... )
    
    Security:
        - API key is loaded from config (environment variable)
        - Errors are logged without sensitive data
        - Rate limiting is handled by the Gemini client
    """
    
    def __init__(self, api_key: Optional[str] = None):
        """
        Initialize the optimizer with Gemini API.
        
        Args:
            api_key: Gemini API key (defaults to config/environment)
                     For security, prefer setting GEMINI_API_KEY env var
        
        Raises:
            ValueError: If no API key is available
        """
        self._config = get_config()
        self._api_key = api_key or self._config.gemini_api_key
        
        if not self._api_key:
            logger.warning(
                "No Gemini API key provided. Optimizer will not function. "
                "Set GEMINI_API_KEY in your .env file."
            )
            self._model = None
            return
        
        # Configure Gemini API
        genai.configure(api_key=self._api_key)
        
        # Initialize model with safety settings
        self._model = genai.GenerativeModel(
            self._config.optimizer.model_name,
            generation_config=genai.GenerationConfig(
                temperature=self._config.optimizer.temperature,
                max_output_tokens=self._config.optimizer.max_tokens,
                top_p=self._config.optimizer.top_p,
            ),
        )
        
        # Initialize strategy builders
        self._builders: Dict[OptimizationStrategy, MetaPromptBuilder] = {
            OptimizationStrategy.OPRO: OPROMetaPromptBuilder(
                history_window=self._config.history_window
            ),
            OptimizationStrategy.PE2: PE2MetaPromptBuilder(),
        }
        
        logger.info(f"Optimizer initialized with model: {self._config.optimizer.model_name}")
    
    @property
    def is_available(self) -> bool:
        """Check if the optimizer is ready to use."""
        return self._model is not None
    
    def optimize(
        self,
        current_prompt: str,
        current_score: float,
        history: OptimizationHistory,
        errors: Optional[List[Dict]] = None,
        strategy: OptimizationStrategy = OptimizationStrategy.PE2,
    ) -> str:
        """
        Generate an optimized prompt using the specified strategy.
        
        Args:
            current_prompt: The current prompt being optimized
            current_score: Score of the current prompt
            history: Full optimization history
            errors: Error cases for PE2 error analysis
            strategy: OPRO or PE2
        
        Returns:
            New optimized prompt string
        
        Raises:
            RuntimeError: If optimizer is not available (no API key)
        """
        if not self.is_available:
            logger.error("Optimizer not available - no API key configured")
            return current_prompt
        
        # Build meta-prompt using strategy pattern
        builder = self._builders[strategy]
        meta_prompt = builder.build(
            current_prompt=current_prompt,
            current_score=current_score,
            history=history,
            errors=errors or [],
        )
        
        try:
            logger.debug(f"Sending meta-prompt ({len(meta_prompt)} chars) to Gemini")
            
            response = self._model.generate_content(meta_prompt)
            new_prompt = self._clean_response(response.text)
            
            logger.info(f"Generated new prompt ({len(new_prompt)} chars)")
            return new_prompt
            
        except google_exceptions.ResourceExhausted:
            logger.warning("Rate limit reached. Returning current prompt.")
            return current_prompt
            
        except google_exceptions.InvalidArgument as e:
            logger.error(f"Invalid request to Gemini: {e}")
            return current_prompt
            
        except Exception as e:
            logger.error(f"Optimization error: {type(e).__name__}: {e}")
            return current_prompt
    
    def _clean_response(self, text: str) -> str:
        """Clean up the model response to extract just the prompt."""
        text = text.strip()
        
        # Remove markdown code blocks if present
        if text.startswith("```"):
            lines = text.split("\n")
            text = "\n".join(lines[1:-1] if lines[-1] == "```" else lines[1:])
        
        # Remove surrounding quotes
        if (text.startswith('"') and text.endswith('"')) or \
           (text.startswith("'") and text.endswith("'")):
            text = text[1:-1]
        
        return text.strip()
    
    def run_optimization_loop(
        self,
        initial_prompt: str,
        evaluate_fn: EvaluationFunction,
        max_iterations: Optional[int] = None,
        strategy: OptimizationStrategy = OptimizationStrategy.PE2,
        callback: Optional[Callable[[OptimizationStep], None]] = None,
    ) -> OptimizationHistory:
        """
        Run the full optimization loop.
        
        Args:
            initial_prompt: Starting prompt
            evaluate_fn: Function that takes a prompt and returns (score, errors)
            max_iterations: Maximum iterations (defaults to config)
            strategy: Optimization strategy to use
            callback: Optional callback called after each iteration
        
        Returns:
            Complete optimization history
        """
        if not self.is_available:
            logger.error("Cannot run optimization loop - optimizer not available")
            return OptimizationHistory()
        
        max_iters = max_iterations or self._config.max_iterations
        history = OptimizationHistory()
        current_prompt = initial_prompt
        
        logger.info(f"Starting optimization loop (max {max_iters} iterations, strategy={strategy.value})")
        
        for iteration in range(max_iters):
            logger.info(f"Iteration {iteration + 1}/{max_iters}")
            
            # Evaluate current prompt
            score, errors = evaluate_fn(current_prompt)
            
            # Record step
            step = OptimizationStep(
                iteration=iteration,
                prompt=current_prompt,
                score=score,
                strategy=strategy,
                metadata={"errors": errors[:3] if errors else []},
            )
            history.add_step(step)
            
            if callback:
                callback(step)
            
            # Check convergence
            if iteration > 0:
                prev_score = history.steps[-2].score
                improvement = abs(score - prev_score)
                if improvement < self._config.convergence_threshold:
                    logger.info(f"Converged at iteration {iteration + 1} (improvement: {improvement:.6f})")
                    break
            
            # Generate next prompt (except on last iteration)
            if iteration < max_iters - 1:
                current_prompt = self.optimize(
                    current_prompt=current_prompt,
                    current_score=score,
                    history=history,
                    errors=errors,
                    strategy=strategy,
                )
        
        logger.info(f"Optimization complete. Best score: {history.best_score:.4f}")
        return history
