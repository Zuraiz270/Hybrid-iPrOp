"""
Configuration Management for Hybrid iPrOp.

This module implements secure, production-grade configuration management:
- Environment variable loading with python-dotenv
- Type-safe configuration classes with validation
- Secure API key handling (never logged or exposed)
- Sensible defaults with environment overrides

Security Best Practices:
1. API keys are loaded from environment variables, never hardcoded
2. Secrets are masked in logs and error messages
3. Configuration validation prevents runtime errors
4. .env files are gitignored to prevent accidental commits

Usage:
    from config import get_config
    config = get_config()
    # API key is securely loaded from GEMINI_API_KEY env var
"""

from __future__ import annotations

import os
import logging
from dataclasses import dataclass, field
from typing import Optional, Dict, Any
from pathlib import Path
from functools import lru_cache

# Load environment variables from .env file
from dotenv import load_dotenv

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)


# =============================================================================
# SECURITY UTILITIES
# =============================================================================

def mask_secret(secret: str, visible_chars: int = 4) -> str:
    """
    Mask a secret string for safe logging.
    
    Args:
        secret: The secret string to mask
        visible_chars: Number of characters to show at the end
    
    Returns:
        Masked string like "****xyz1"
    """
    if not secret or len(secret) <= visible_chars:
        return "****"
    return "*" * (len(secret) - visible_chars) + secret[-visible_chars:]


def validate_api_key(key: Optional[str], name: str) -> bool:
    """
    Validate that an API key exists and has reasonable format.
    
    Args:
        key: The API key to validate
        name: Name of the key for error messages
    
    Returns:
        True if valid, raises ValueError otherwise
    """
    if not key:
        logger.warning(f"{name} is not set. Some features will be unavailable.")
        return False
    
    if len(key) < 10:
        raise ValueError(f"{name} appears to be invalid (too short)")
    
    if key.startswith("your_") or key == "your_gemini_api_key_here":
        raise ValueError(f"{name} contains placeholder value. Please set a real API key.")
    
    logger.info(f"{name} loaded: {mask_secret(key)}")
    return True


# =============================================================================
# CONFIGURATION CLASSES
# =============================================================================

@dataclass(frozen=True)
class ModelConfig:
    """
    Configuration for the local scorer model.
    
    Attributes:
        model_name: Hugging Face model identifier
        device: Compute device ("cuda" or "cpu")
        max_length: Maximum sequence length for tokenization
        batch_size: Inference batch size
    """
    model_name: str = "bhadresh-savani/distilbert-base-uncased-emotion"
    device: str = "cpu"  # Safe default; override to "cuda" if available
    max_length: int = 512
    batch_size: int = 16
    
    def __post_init__(self):
        if self.batch_size < 1:
            raise ValueError("batch_size must be positive")
        if self.max_length < 1:
            raise ValueError("max_length must be positive")


@dataclass(frozen=True)
class OptimizerConfig:
    """
    Configuration for the Gemini meta-optimizer.
    
    Attributes:
        model_name: Gemini model identifier
        temperature: Sampling temperature (0.0-1.0)
        max_tokens: Maximum output tokens
        top_p: Nucleus sampling threshold
    """
    model_name: str = "gemini-2.0-flash"
    temperature: float = 0.7
    max_tokens: int = 1024
    top_p: float = 0.95
    
    def __post_init__(self):
        if not 0.0 <= self.temperature <= 2.0:
            raise ValueError("temperature must be between 0.0 and 2.0")
        if not 0.0 <= self.top_p <= 1.0:
            raise ValueError("top_p must be between 0.0 and 1.0")


@dataclass
class AppConfig:
    """
    Application-wide configuration with secure API key handling.
    
    API keys are loaded from environment variables and never logged in full.
    Use get_config() to obtain a validated configuration instance.
    """
    # API Keys (loaded from environment, never hardcoded)
    _gemini_api_key: str = field(default="", repr=False)  # repr=False hides from logs
    
    # Sub-configurations
    scorer: ModelConfig = field(default_factory=ModelConfig)
    optimizer: OptimizerConfig = field(default_factory=OptimizerConfig)
    
    # Optimization settings
    max_iterations: int = 20
    convergence_threshold: float = 0.001
    history_window: int = 10
    
    # Paths
    data_dir: Path = field(default_factory=lambda: Path(__file__).parent / "data")
    log_dir: Path = field(default_factory=lambda: Path(__file__).parent / "logs")
    
    # Logging
    log_level: str = "INFO"
    
    @property
    def gemini_api_key(self) -> str:
        """Secure accessor for Gemini API key."""
        return self._gemini_api_key
    
    @property
    def has_gemini_key(self) -> bool:
        """Check if Gemini API key is configured."""
        return bool(self._gemini_api_key) and len(self._gemini_api_key) > 10
    
    def validate(self) -> None:
        """Validate configuration and log warnings for missing optional values."""
        if not self.has_gemini_key:
            logger.warning(
                "GEMINI_API_KEY not set. Meta-optimization will be unavailable. "
                "Set the key in your .env file or environment."
            )
        
        if self.max_iterations < 1:
            raise ValueError("max_iterations must be positive")
        
        if self.convergence_threshold <= 0:
            raise ValueError("convergence_threshold must be positive")


# =============================================================================
# CONFIGURATION FACTORY
# =============================================================================

@lru_cache(maxsize=1)
def get_config() -> AppConfig:
    """
    Load and validate application configuration.
    
    Configuration is loaded from:
    1. .env file in project root (if exists)
    2. Environment variables (override .env)
    3. Default values (fallback)
    
    Returns:
        Validated AppConfig instance (cached for performance)
    
    Raises:
        ValueError: If configuration is invalid
    
    Example:
        >>> config = get_config()
        >>> print(config.optimizer.model_name)
        'gemini-2.0-flash'
    """
    # Find and load .env file
    project_root = Path(__file__).parent
    env_path = project_root / ".env"
    
    if env_path.exists():
        load_dotenv(env_path)
        logger.info(f"Loaded environment from {env_path}")
    else:
        logger.info("No .env file found, using environment variables only")
    
    # Build configuration from environment
    config = AppConfig(
        _gemini_api_key=os.getenv("GEMINI_API_KEY", ""),
        scorer=ModelConfig(
            model_name=os.getenv("SCORER_MODEL", ModelConfig.model_name),
            device=os.getenv("SCORER_DEVICE", ModelConfig.device),
        ),
        optimizer=OptimizerConfig(
            model_name=os.getenv("OPTIMIZER_MODEL", OptimizerConfig.model_name),
        ),
        max_iterations=int(os.getenv("MAX_ITERATIONS", "20")),
        convergence_threshold=float(os.getenv("CONVERGENCE_THRESHOLD", "0.001")),
        log_level=os.getenv("LOG_LEVEL", "INFO"),
    )
    
    # Validate and log
    config.validate()
    
    # Set logging level
    logging.getLogger().setLevel(getattr(logging, config.log_level.upper()))
    
    return config


# =============================================================================
# DOMAIN CONSTANTS
# =============================================================================

# Emotion labels from the DistilBERT emotion classifier
EMOTION_LABELS: tuple[str, ...] = (
    "sadness", "joy", "love", "anger", "fear", "surprise"
)

# Appraisal dimensions from Scherer's Cognitive Appraisal Theory
# Reference: Scherer, K. R. (2001). Appraisal considered as a process of 
# multilevel sequential checking.
APPRAISAL_DIMENSIONS: Dict[str, str] = {
    "control": "Did the writer have control over the event?",
    "pleasantness": "Is the event intrinsically positive?",
    "anticipated_effort": "Did the event require high energy to cope?",
    "goal_obstruction": "Did the event block the writer's goals?",
    "certainty": "Was the outcome of the event predictable?",
    "responsibility": "Who is responsible for the event (self/other)?",
}

# Emotion-to-appraisal mappings based on Ellsworth & Scherer's theory
# Used for generating appraisal-aware optimization prompts
EMOTION_APPRAISAL_PATTERNS: Dict[str, Dict[str, str]] = {
    "anger": {
        "control": "high",
        "pleasantness": "low",
        "goal_obstruction": "high",
        "responsibility": "other",
    },
    "sadness": {
        "control": "low",
        "pleasantness": "low",
        "goal_obstruction": "high",
        "anticipated_effort": "low",
    },
    "fear": {
        "control": "low",
        "pleasantness": "low",
        "anticipated_effort": "high",
        "certainty": "low",
    },
    "joy": {
        "control": "high",
        "pleasantness": "high",
        "goal_obstruction": "low",
    },
    "surprise": {
        "certainty": "low",
    },
    "love": {
        "pleasantness": "high",
        "responsibility": "other",
    },
}


# =============================================================================
# MODULE INITIALIZATION
# =============================================================================

# Backwards compatibility: expose a default config instance
# New code should use get_config() for explicit loading
config = get_config()
