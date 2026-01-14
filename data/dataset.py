"""
Dataset module for Hybrid iPrOp.

Provides loaders for emotion classification datasets commonly used in
NLP affective computing research:
- enISEAR: Emotion-labeled sentences based on appraisal events
- TEC: Twitter Emotion Corpus

Reference: romanklinger.de/data-sets (Prof. Klinger's curated datasets)
"""

import pandas as pd
import numpy as np
from pathlib import Path
from typing import List, Tuple, Optional, Dict
from dataclasses import dataclass


@dataclass
class DataSample:
    """Single sample from an emotion dataset."""
    text: str
    emotion: str
    metadata: Dict = None


class EmotionDataset:
    """
    Base class for emotion classification datasets.
    
    Provides common functionality for loading, sampling, and splitting
    emotion-labeled text data.
    """
    
    def __init__(self, samples: List[DataSample]):
        self.samples = samples
        self._train_indices = None
        self._val_indices = None
    
    def __len__(self) -> int:
        return len(self.samples)
    
    def __getitem__(self, idx: int) -> DataSample:
        return self.samples[idx]
    
    @property
    def texts(self) -> List[str]:
        return [s.text for s in self.samples]
    
    @property
    def labels(self) -> List[str]:
        return [s.emotion for s in self.samples]
    
    @property
    def label_distribution(self) -> Dict[str, int]:
        """Get count of samples per emotion label."""
        dist = {}
        for s in self.samples:
            dist[s.emotion] = dist.get(s.emotion, 0) + 1
        return dist
    
    def split(self, val_ratio: float = 0.2, seed: int = 42) -> Tuple["EmotionDataset", "EmotionDataset"]:
        """
        Split dataset into train and validation sets.
        
        Args:
            val_ratio: Fraction of data for validation
            seed: Random seed for reproducibility
        
        Returns:
            Tuple of (train_dataset, val_dataset)
        """
        np.random.seed(seed)
        indices = np.random.permutation(len(self.samples))
        split_point = int(len(indices) * (1 - val_ratio))
        
        train_samples = [self.samples[i] for i in indices[:split_point]]
        val_samples = [self.samples[i] for i in indices[split_point:]]
        
        return EmotionDataset(train_samples), EmotionDataset(val_samples)
    
    def sample(self, n: int, stratified: bool = True, seed: int = None) -> "EmotionDataset":
        """
        Sample n examples from the dataset.
        
        Args:
            n: Number of samples to return
            stratified: Whether to maintain label distribution
            seed: Random seed
        
        Returns:
            New dataset with sampled examples
        """
        if seed is not None:
            np.random.seed(seed)
        
        if not stratified:
            indices = np.random.choice(len(self.samples), min(n, len(self.samples)), replace=False)
            return EmotionDataset([self.samples[i] for i in indices])
        
        # Stratified sampling
        samples_per_label = n // len(self.label_distribution)
        sampled = []
        
        for label, count in self.label_distribution.items():
            label_samples = [s for s in self.samples if s.emotion == label]
            n_sample = min(samples_per_label, len(label_samples))
            indices = np.random.choice(len(label_samples), n_sample, replace=False)
            sampled.extend([label_samples[i] for i in indices])
        
        return EmotionDataset(sampled)


def load_enisear(filepath: Optional[str] = None) -> EmotionDataset:
    """
    Load the enISEAR dataset.
    
    enISEAR contains sentences describing emotional events, labeled with
    7 basic emotions. It's based on the ISEAR (International Survey on 
    Emotion Antecedents and Reactions) psychology study.
    
    Args:
        filepath: Path to CSV file (defaults to data/enisear.csv)
    
    Returns:
        EmotionDataset with loaded samples
    """
    if filepath is None:
        filepath = Path(__file__).parent.parent / "data" / "enisear.csv"
    
    samples = []
    
    try:
        df = pd.read_csv(filepath)
        
        # Handle common column naming variations
        text_col = next((c for c in df.columns if c.lower() in ["text", "sentence", "content"]), df.columns[0])
        label_col = next((c for c in df.columns if c.lower() in ["emotion", "label", "class"]), df.columns[1])
        
        for _, row in df.iterrows():
            samples.append(DataSample(
                text=str(row[text_col]),
                emotion=str(row[label_col]).lower(),
            ))
    except FileNotFoundError:
        print(f"⚠️ Dataset not found at {filepath}. Using FALLBACK DEBUG data.")
        samples = _get_fallback_debug_data()
    
    return EmotionDataset(samples)


def load_tec(filepath: Optional[str] = None) -> EmotionDataset:
    """
    Load the Twitter Emotion Corpus (TEC).
    
    TEC contains tweets labeled with 6 emotions using hashtag-based
    distant supervision.
    
    Args:
        filepath: Path to CSV file
    
    Returns:
        EmotionDataset with loaded samples
    """
    if filepath is None:
        filepath = Path(__file__).parent.parent / "data" / "tec.csv"
    
    samples = []
    
    try:
        df = pd.read_csv(filepath)
        text_col = next((c for c in df.columns if c.lower() in ["text", "tweet"]), df.columns[0])
        label_col = next((c for c in df.columns if c.lower() in ["emotion", "label"]), df.columns[1])
        
        for _, row in df.iterrows():
            samples.append(DataSample(
                text=str(row[text_col]),
                emotion=str(row[label_col]).lower(),
            ))
    except FileNotFoundError:
        print(f"⚠️ Dataset not found at {filepath}. Using FALLBACK DEBUG data.")
        samples = _get_fallback_debug_data()
    
    return EmotionDataset(samples)


def _get_fallback_debug_data() -> List[DataSample]:
    """
    Generate sample emotion data ONLY for fallback/debug purposes.
    
    Used when CSV datasets are missing.
    """
    samples = [
        # Sadness - Low control, goal obstruction, low coping potential
        DataSample("I found out my grandmother passed away last night.", "sadness"),
        DataSample("My best friend is moving to another country permanently.", "sadness"),
        DataSample("I didn't get the job I had been hoping for.", "sadness"),
        DataSample("My pet hamster died this morning.", "sadness"),
        DataSample("I realized I will never see them again.", "sadness"),
        
        # Anger - Goal obstruction, high control attributed to others, unpleasantness
        DataSample("Someone cut in front of me in line after I waited an hour.", "anger"),
        DataSample("My coworker took credit for my work in the meeting.", "anger"),
        DataSample("The landlord increased rent by 30% with no warning.", "anger"),
        DataSample("They cancelled my flight and offered no compensation.", "anger"),
        DataSample("He lied to me about where he was last night.", "anger"),
        
        # Fear - Uncertainty, high anticipated effort, low control
        DataSample("I heard strange noises coming from downstairs.", "fear"),
        DataSample("The doctor said they found something concerning in my tests.", "fear"),
        DataSample("I think someone has been following me home.", "fear"),
        DataSample("The plane started shaking violently during the storm.", "fear"),
        DataSample("I might lose my job in the upcoming layoffs.", "fear"),
        
        # Joy - Goal conduciveness, high pleasantness, high control
        DataSample("I just got accepted into my dream university!", "joy"),
        DataSample("My partner said yes when I proposed!", "joy"),
        DataSample("I finally finished writing my first novel.", "joy"),
        DataSample("We won the championship after years of training.", "joy"),
        DataSample("The baby took her first steps today!", "joy"),
        
        # Surprise - Low certainty/expectation
        DataSample("I walked into my house and everyone yelled 'surprise!'", "surprise"),
        DataSample("I never expected to see my old friend here of all places.", "surprise"),
        DataSample("The ending of that movie completely shocked me.", "surprise"),
        DataSample("I didn't know she could speak five languages.", "surprise"),
        DataSample("The package arrived a week earlier than expected.", "surprise"),
        
        # Love - High pleasantness, other-focused, affective attachment
        DataSample("Watching my children play together fills my heart.", "love"),
        DataSample("She stood by me through the hardest time of my life.", "love"),
        DataSample("I can't imagine my life without my partner.", "love"),
        DataSample("My parents sacrificed so much to give me opportunities.", "love"),
        DataSample("He drove four hours just to bring me soup when I was sick.", "love"),
    ]
    
    return samples


def get_brittleness_perturbations(text: str) -> List[str]:
    """
    Generate semantically equivalent perturbations of a text for brittleness testing.
    
    Based on Li et al. (2025), these perturbations should not change the
    underlying emotion but may cause model output instability.
    
    Args:
        text: Original text
    
    Returns:
        List of perturbed versions
    """
    perturbations = []
    
    # Type 1: Minor typo insertion
    words = text.split()
    if len(words) > 3:
        # Swap two adjacent letters in a random word
        mid_word = words[len(words) // 2]
        if len(mid_word) > 3:
            typo_word = mid_word[0] + mid_word[2] + mid_word[1] + mid_word[3:]
            perturbed = " ".join(words[:len(words)//2] + [typo_word] + words[len(words)//2+1:])
            perturbations.append(perturbed)
    
    # Type 2: Add filler phrase
    perturbations.append(f"Well, {text.lower()}")
    perturbations.append(f"{text} I think.")
    
    # Type 3: Paraphrase start
    if text.endswith("."):
        perturbations.append(f"Honestly, {text[:-1]}.")
    
    return perturbations
