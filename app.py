"""
Hybrid iPrOp - Interactive Prompt Optimization Workbench

A Human-in-the-Loop (HITL) system for benchmarking "Prompt Brittleness" in 
Emotion Analysis. Extends the BamNLP iPrOp architecture with real-time editing
capabilities during the optimization trajectory.

Author: Zuraiz
Based on: iPrOp (Li & Klinger, 2025), OPRO (DeepMind), PE2 (USC)
"""

from taipy.gui import Gui, State, notify
import numpy as np
from typing import List, Dict

from config import config, EMOTION_LABELS
from backend import EmotionScorer, PromptOptimizer, OptimizationStrategy
from backend.metrics import calculate_jsd, calculate_brittleness_score
from data.dataset import load_enisear, get_brittleness_perturbations


# =============================================================================
# STATE VARIABLES
# =============================================================================

# Current prompt being optimized (EDITABLE - Critical Feature)
current_prompt = "Classify the emotion expressed in the following text."

# Optimization history for visualization
optimization_history: List[Dict] = []

# Selected algorithm
selected_algorithm = "PE2"
algorithm_options = ["OPRO", "PE2"]

# Current metrics - None means "not yet evaluated"
current_score = 0.0
current_brittleness = 0.0

# UI state
iteration_count = 0
status_message = "Ready — Click EVALUATE to begin"
has_evaluated = False

# Best results
best_prompt = "Not yet evaluated"
best_score = 0.0

# Error Analysis Cards (Fixed slots for stability & design)
error_cards = [
    {"visible": False, "text": "", "pred": "", "gold": ""},
    {"visible": False, "text": "", "pred": "", "gold": ""},
    {"visible": False, "text": "", "pred": "", "gold": ""},
    {"visible": False, "text": "", "pred": "", "gold": ""},
    {"visible": False, "text": "", "pred": "", "gold": ""},
]
error_msg = "Click EVALUATE to see analysis"

# Test Sandbox State
test_input = "I am so happy that my code is finally working!"
test_result = {"visible": False, "pred": "", "conf": "", "badge_class": ""}  # badge_class: badge-pred or badge-gold

# Chart data - Optimization trajectory
chart_data = {
    "Iteration": [0],
    "F1 Score": [0.0],
    "Brittleness": [0.0],
}

# Emotion distribution chart
emotion_distribution = {
    "Emotion": ["sadness", "joy", "love", "anger", "fear", "surprise"],
    "Count": [0, 0, 0, 0, 0, 0],
}

# Confusion data
confusion_pairs = {
    "Pair": ["anger→sadness", "fear→sadness", "love→joy"],
    "Count": [0, 0, 0],
}


# =============================================================================
# BACKEND INSTANCES (lazy loaded)
# =============================================================================

_scorer = None
_optimizer = None
_dataset = None


def get_scorer() -> EmotionScorer:
    global _scorer
    if _scorer is None:
        _scorer = EmotionScorer()
    return _scorer


def get_optimizer() -> PromptOptimizer:
    global _optimizer
    if _optimizer is None:
        _optimizer = PromptOptimizer()
    return _optimizer


def get_dataset():
    global _dataset
    if _dataset is None:
        _dataset = load_enisear()
        _dataset = _dataset.sample(100, stratified=True, seed=42)
    return _dataset


# =============================================================================
# CORE FUNCTIONS
# =============================================================================

def evaluate_prompt(prompt: str) -> tuple:
    """Evaluate a prompt and return (F1 score, error list)."""
    scorer = get_scorer()
    dataset = get_dataset()
    
    result = scorer.evaluate(
        prompt=prompt,
        texts=dataset.texts,
        labels=dataset.labels,
        return_distributions=True,
    )
    
    return result.f1_macro, result.errors, result.predictions, result.gold_labels


def calculate_prompt_brittleness(prompt: str) -> float:
    """Calculate brittleness score for a prompt using JSD."""
    scorer = get_scorer()
    dataset = get_dataset()
    
    original_dist = scorer.get_aggregated_distribution(prompt, dataset.texts[:20])
    
    perturbed_prompts = [
        f"Please {prompt.lower()}",
        f"{prompt} Be precise.",
        f"Task: {prompt}",
    ]
    
    perturbed_dists = [
        scorer.get_aggregated_distribution(p, dataset.texts[:20])
        for p in perturbed_prompts
    ]
    
    metrics = calculate_brittleness_score(original_dist, perturbed_dists)
    return metrics["mean_jsd"]


# =============================================================================
# UI CALLBACKS
# =============================================================================

def on_evaluate_click(state: State):
    """Handle manual evaluation of current prompt."""
    state.status_message = "⏳ Evaluating... (loading model)"
    notify(state, "info", "Evaluating prompt...")
    
    try:
        score, errors, predictions, gold_labels = evaluate_prompt(state.current_prompt)
        brittleness = calculate_prompt_brittleness(state.current_prompt)
        
        state.current_score = round(score, 3)
        state.current_brittleness = round(brittleness, 4)
        
        # Update Error Cards
        new_cards = []
        for i in range(5):
            if i < len(errors):
                e = errors[i]
                # Extract data safely
                if hasattr(e, 'text'):
                    txt, pred, gold = e.text, e.predicted, e.gold
                else:
                    txt = e.get("text", "")
                    pred = e.get("predicted", "?")
                    gold = e.get("gold", "?")
                
                new_cards.append({
                    "visible": True,
                    "text": txt[:150] + "..." if len(txt) > 150 else txt,
                    "pred": pred,
                    "gold": gold
                })
            else:
                new_cards.append({"visible": False, "text": "", "pred": "", "gold": ""})
        
        state.error_cards = new_cards
        state.error_msg = "" if errors else "No errors found! Great job! 🎉"
        state.has_evaluated = True
        
        # Update emotion distribution
        from collections import Counter
        pred_counts = Counter(predictions)
        state.emotion_distribution = {
            "Emotion": list(EMOTION_LABELS),
            "Count": [pred_counts.get(e, 0) for e in EMOTION_LABELS],
        }
        
        # Update confusion pairs
        confusion = {}
        for e in errors[:20]:
            if hasattr(e, 'predicted'):
                pair = f"{e.predicted}→{e.gold}"
            else:
                pair = f"{e.get('predicted', '?')}→{e.get('gold', '?')}"
            confusion[pair] = confusion.get(pair, 0) + 1
        
        top_pairs = sorted(confusion.items(), key=lambda x: -x[1])[:5]
        state.confusion_pairs = {
            "Pair": [p[0] for p in top_pairs] if top_pairs else ["No errors"],
            "Count": [p[1] for p in top_pairs] if top_pairs else [0],
        }
        
        # Update chart
        if len(state.chart_data["Iteration"]) == 1 and state.chart_data["F1 Score"][0] == 0.0:
            state.chart_data = {
                "Iteration": [0],
                "F1 Score": [score],
                "Brittleness": [brittleness],
            }
        
        state.status_message = f"✅ F1: {score:.3f} | JSD: {brittleness:.4f}"
        notify(state, "success", "Evaluation complete!")
        
    except Exception as e:
        state.status_message = f"❌ Error: {str(e)}"
        notify(state, "error", f"Evaluation failed: {str(e)}")


def on_optimize_step(state: State):
    """Run a single optimization step."""
    if not state.has_evaluated:
        state.status_message = "⚠️ Click EVALUATE first!"
        notify(state, "warning", "Evaluate first to establish baseline.")
        return
    
    state.status_message = "⏳ Optimizing with Gemini..."
    notify(state, "info", "Calling Gemini API...")
    
    try:
        optimizer = get_optimizer()
        
        from backend.optimizer import OptimizationHistory, OptimizationStep
        history = OptimizationHistory()
        for i, entry in enumerate(state.optimization_history):
            history.add_step(OptimizationStep(
                iteration=i,
                prompt=entry["prompt"],
                score=entry["score"],
                strategy=OptimizationStrategy[state.selected_algorithm],
            ))
        
        score, errors, _, _ = evaluate_prompt(state.current_prompt)
        
        strategy = OptimizationStrategy[state.selected_algorithm]
        new_prompt = optimizer.optimize(
            current_prompt=state.current_prompt,
            current_score=score,
            history=history,
            errors=errors,
            strategy=strategy,
        )
        
        state.current_prompt = new_prompt
        state.iteration_count += 1
        
        # Re-evaluate
        new_score, new_errors, preds, golds = evaluate_prompt(new_prompt)
        new_brittleness = calculate_prompt_brittleness(new_prompt)
        
        state.current_score = round(new_score, 3)
        state.current_brittleness = round(new_brittleness, 4)
        
        # Update Error Cards
        new_cards = []
        for i in range(5):
            if i < len(new_errors):
                e = new_errors[i]
                if hasattr(e, 'text'):
                    txt, pred, gold = e.text, e.predicted, e.gold
                else:
                    txt = e.get("text", "")
                    pred = e.get("predicted", "?")
                    gold = e.get("gold", "?")
                
                new_cards.append({
                    "visible": True,
                    "text": txt[:150] + "..." if len(txt) > 150 else txt,
                    "pred": pred,
                    "gold": gold
                })
            else:
                new_cards.append({"visible": False, "text": "", "pred": "", "gold": ""})
        
        state.error_cards = new_cards
        state.error_msg = "" if new_errors else "No errors found! Great job! 🎉"
        
        # Update history
        state.optimization_history = state.optimization_history + [{
            "iteration": state.iteration_count,
            "prompt": new_prompt,
            "score": new_score,
            "brittleness": new_brittleness,
        }]
        
        # Update chart
        state.chart_data = {
            "Iteration": state.chart_data["Iteration"] + [state.iteration_count],
            "F1 Score": state.chart_data["F1 Score"] + [new_score],
            "Brittleness": state.chart_data["Brittleness"] + [new_brittleness],
        }
        
        # Track best
        if new_score > state.best_score:
            state.best_score = round(new_score, 3)
            state.best_prompt = new_prompt
        
        improvement = new_score - score
        emoji = "📈" if improvement > 0 else "📉"
        state.status_message = f"{emoji} Step {state.iteration_count}: F1={new_score:.3f} ({'+' if improvement >= 0 else ''}{improvement:.3f})"
        notify(state, "success", f"Optimization complete! F1: {new_score:.3f}")
        
    except Exception as e:
        state.status_message = f"❌ Error: {str(e)}"
        notify(state, "error", f"Optimization failed: {str(e)}")


def on_reset_click(state: State):
    """Reset optimization state."""
    state.current_prompt = "Classify the emotion expressed in the following text."
    state.optimization_history = []
    state.chart_data = {"Iteration": [0], "F1 Score": [0.0], "Brittleness": [0.0]}
    state.iteration_count = 0
    state.current_score = 0.0
    state.current_brittleness = 0.0
    state.best_score = 0.0
    state.best_prompt = "Not yet evaluated"
    state.error_cards = [{"visible": False, "text": "", "pred": "", "gold": ""} for _ in range(5)]
    state.error_msg = "Click EVALUATE to see analysis"
    state.has_evaluated = False
    
    # Reset test sandbox
    state.test_input = "I am so happy that my code is finally working!"
    state.test_result = {"visible": False, "pred": "", "conf": "", "badge_class": ""}


def on_test_click(state: State):
    """Run manual test on a single input."""
    if not state.test_input.strip():
        return

    notify(state, "info", "Testing input...")
    
    try:
        # Run inference on single sample
        scorer = get_scorer()
        # We pass a valid dummy label to reuse evaluate() logic safely
        result = scorer.evaluate(
            prompt=state.current_prompt,
            texts=[state.test_input],
            labels=["joy"], # Dummy label, doesn't matter for prediction
            return_distributions=True
        )
        
        pred = result.predictions[0]
        # Calculate confidence from distribution
        probs = result.distribution_vectors[0]
        conf = float(np.max(probs))
        
        # Determine badge color (just use pred style for now)
        badge_class = "badge-pred"
        
        state.test_result = {
            "visible": True,
            "pred": pred.upper(),
            "conf": f"{conf:.1%}",
            "badge_class": badge_class
        }
        
    except Exception as e:
        import traceback
        traceback.print_exc()
        notify(state, "error", "Test failed")


def on_use_best_click(state: State):
    """Replace current prompt with the best found prompt."""
    if state.best_prompt and state.best_prompt != "Not yet evaluated":
        state.current_prompt = state.best_prompt
        notify(state, "success", "Loaded best prompt")


# =============================================================================
# PAGE LAYOUT - Professional Dashboard Design
# =============================================================================

page = """
<|layout|columns=280px 1|gap=0|

<|part|class_name=sidebar|
# 🧪 Hybrid iPrOp

---

### Configuration

**Algorithm**
<|{selected_algorithm}|selector|lov={algorithm_options}|dropdown|class_name=fullwidth|>

---

### Actions

<|EVALUATE|button|on_action=on_evaluate_click|class_name=fullwidth primary-btn|>

<|OPTIMIZE|button|on_action=on_optimize_step|class_name=fullwidth secondary-btn|>

<|RESET|button|on_action=on_reset_click|class_name=fullwidth|>

---

### Current Metrics

**F1 Score**
<|{current_score}|text|format=%.3f|class_name=metric-large|>

**Brittleness (JSD)**
<|{current_brittleness}|text|format=%.4f|class_name=metric-large|>

**Iteration**
<|{iteration_count}|text|class_name=metric-large|>

---

### Status
<|{status_message}|text|class_name=status-text|>
|>

<|part|class_name=main-content|

<|layout|columns=1 1 1|gap=20px|

<|card card-prompt|
### 📝 Prompt Editor
<|{current_prompt}|input|multiline|class_name=prompt-textarea|>
|>

<|card|
### 🧪 Test Sandbox
<|{test_input}|input|class_name=fullwidth|>
<|Test|button|on_action=on_test_click|class_name=secondary-btn fullwidth|>

<|part|render={test_result["visible"]}|class_name=test-result-box|
**Result:** <|{test_result["pred"]}|text|class_name=badge {test_result["badge_class"]}|> 
**Conf:** <|{test_result["conf"]}|text|class_name=conf-text|>
|>
|>

<|card|
### 📈 Optimization Progress
<|{chart_data}|chart|type=line|x=Iteration|y[1]=F1 Score|y[2]=Brittleness|color[1]=#e94560|color[2]=#ffa500|>
|>

|>

<|layout|columns=1 1 1|gap=20px|

<|card|
### 🎯 Prediction Distribution
<|{emotion_distribution}|chart|type=bar|x=Emotion|y=Count|color=#e94560|>
|>

<|card|
### ⚠️ Top Confusion Pairs
<|{confusion_pairs}|chart|type=bar|x=Pair|y=Count|color=#ffa500|orientation=h|>
|>

<|card|
### 🏆 Best Result

**Best F1:** <|{best_score}|text|format=%.3f|>

**Prompt:**
<|{best_prompt}|text|class_name=best-prompt-text|>

<|Use Best|button|on_action=on_use_best_click|class_name=use-best-btn|>
|>

|>

<|card|
### 🔍 Error Analysis (Source: data/enisear.csv)
<|{error_msg}|text|class_name=error-status|>

<|part|render={error_cards[0]["visible"]}|class_name=error-card|
<|layout|columns=1 1|gap=10px|
**Pred:** <|{error_cards[0]["pred"]}|text|class_name=badge badge-pred|>
**Gold:** <|{error_cards[0]["gold"]}|text|class_name=badge badge-gold|>
|>
<|{error_cards[0]["text"]}|text|class_name=error-text|>
|>

<|part|render={error_cards[1]["visible"]}|class_name=error-card|
<|layout|columns=1 1|gap=10px|
**Pred:** <|{error_cards[1]["pred"]}|text|class_name=badge badge-pred|>
**Gold:** <|{error_cards[1]["gold"]}|text|class_name=badge badge-gold|>
|>
<|{error_cards[1]["text"]}|text|class_name=error-text|>
|>

<|part|render={error_cards[2]["visible"]}|class_name=error-card|
<|layout|columns=1 1|gap=10px|
**Pred:** <|{error_cards[2]["pred"]}|text|class_name=badge badge-pred|>
**Gold:** <|{error_cards[2]["gold"]}|text|class_name=badge badge-gold|>
|>
<|{error_cards[2]["text"]}|text|class_name=error-text|>
|>

<|part|render={error_cards[3]["visible"]}|class_name=error-card|
<|layout|columns=1 1|gap=10px|
**Pred:** <|{error_cards[3]["pred"]}|text|class_name=badge badge-pred|>
**Gold:** <|{error_cards[3]["gold"]}|text|class_name=badge badge-gold|>
|>
<|{error_cards[3]["text"]}|text|class_name=error-text|>
|>

<|part|render={error_cards[4]["visible"]}|class_name=error-card|
<|layout|columns=1 1|gap=10px|
**Pred:** <|{error_cards[4]["pred"]}|text|class_name=badge badge-pred|>
**Gold:** <|{error_cards[4]["gold"]}|text|class_name=badge badge-gold|>
|>
<|{error_cards[4]["text"]}|text|class_name=error-text|>
|>
|>

|>

|>
"""

# =============================================================================
# STYLING
# =============================================================================

css = """
<style>
:root {
    --sidebar-bg: #f5f5f0;
    --card-bg: #ffffff;
    --primary: #e94560;
    --secondary: #ffa500;
    --text-dark: #2d3436;
    --text-muted: #636e72;
    --border: #dfe6e9;
}

.sidebar {
    background: var(--sidebar-bg);
    padding: 20px;
    border-right: 1px solid var(--border);
    min-height: 100vh;
}

.main-content {
    background: #f0f0e8;
    padding: 20px;
    min-height: 100vh;
}

.taipy-card, .card {
    background: var(--card-bg) !important;
    border: 1px solid var(--border) !important;
    border-radius: 8px !important;
    padding: 20px !important;
    margin-bottom: 20px !important;
    box-shadow: 0 2px 4px rgba(0,0,0,0.05) !important;
}

.card h3 {
    color: var(--text-dark);
    font-size: 14px;
    font-weight: 600;
    margin-bottom: 15px;
    text-transform: uppercase;
    letter-spacing: 0.5px;
}

.prompt-textarea textarea {
    width: 100% !important;
    min-height: 100px !important;
    border: 1px solid var(--border) !important;
    border-radius: 4px !important;
    padding: 12px !important;
    font-size: 14px !important;
    resize: vertical !important;
}

.metric-large {
    font-size: 28px !important;
    font-weight: 700 !important;
    color: var(--primary) !important;
    display: block;
    margin: 5px 0 15px 0;
}

.primary-btn button {
    background: var(--primary) !important;
    color: white !important;
    border: none !important;
    padding: 12px !important;
    border-radius: 4px !important;
    font-weight: 600 !important;
    margin-bottom: 10px !important;
}

.secondary-btn button {
    background: var(--secondary) !important;
    color: white !important;
    border: none !important;
    padding: 12px !important;
    border-radius: 4px !important;
    font-weight: 600 !important;
    margin-bottom: 10px !important;
}

.fullwidth {
    width: 100% !important;
}

.fullwidth button {
    width: 100% !important;
}

.status-text {
    font-size: 12px;
    color: var(--text-muted);
    padding: 10px;
    background: #fff;
    border-radius: 4px;
    border: 1px solid var(--border);
}

.best-prompt-text {
    font-size: 13px;
    color: var(--text-muted);
    background: #f9f9f9;
    padding: 10px;
    border-radius: 4px;
    margin: 10px 0;
    display: block;
    max-height: 80px;
    overflow-y: auto;
}

.use-best-btn button {
    background: #00b894 !important;
    color: white !important;
    border: none !important;
    padding: 8px 16px !important;
    border-radius: 4px !important;
}

/* Table styling */
.taipy-table {
    font-size: 13px;
}

.taipy-table th {
    background: var(--sidebar-bg);
    font-weight: 600;
    text-transform: uppercase;
    font-size: 11px;
}

/* Error Card Styling */
.error-card {
    border-left: 4px solid var(--primary) !important;
    background: #fff !important;
    padding: 10px !important;
    margin-bottom: 8px !important;
    font-size: 13px !important;
    border-radius: 4px !important;
    border: 1px solid var(--border);
}

.error-text {
    color: var(--text-dark);
    margin-top: 5px;
    display: block;
    line-height: 1.4;
    font-family: monospace;
    background: #f9f9f9;
    padding: 6px;
    border-radius: 4px;
}

.badge {
    display: inline-block;
    padding: 2px 8px;
    border-radius: 12px;
    font-size: 11px;
    font-weight: 700;
    color: white;
    text-transform: uppercase;
}

.badge-pred {
    background-color: var(--primary);
}

.badge-gold {
    background-color: #00b894;
}
.test-result-box {
    margin-top: 15px;
    padding: 12px;
    background: #f5f5f5;
    border-radius: 6px;
    text-align: center;
    border: 1px dashed #ccc;
}

.conf-text {
    font-size: 12px;
    color: #666;
    font-weight: 500;
    margin-left: 10px;
}
</style>
"""

# =============================================================================
# MAIN
# =============================================================================

if __name__ == "__main__":
    gui = Gui(page=css + page)
    gui.run(
        title="Hybrid iPrOp",
        port=5000,
        dark_mode=False,  # Light theme for professional look
        use_reloader=False,
    )
