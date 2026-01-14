# Hybrid iPrOp: Interactive Prompt Optimization Workbench

<p align="center">
  <img src="docs/hybrid_iprop_final_demo.webp" alt="Hybrid iPrOp Demo" width="800">
</p>

**Hybrid iPrOp** is a human-in-the-loop system for benchmarking "Prompt Brittleness" in Emotion Analysis., built for the [INPROMPT research project](https://gitlab.rz.uni-bamberg.de/nlproc/JL/iPrOp) at the University of Bamberg.

---

## 🎯 Research Context

This project addresses a key limitation identified in current prompt optimization research:

> *"iPrOp does not yet support manual prompt adjustments"* — Li & Klinger, 2025

**Hybrid iPrOp** extends the official BamNLP iPrOp architecture with:

- **Real-time prompt editing** during optimization trajectories
- **Jensen-Shannon Divergence (JSD)** metrics for brittleness quantification
- **Appraisal Theory integration** for emotion classification

### Theoretical Foundation

Based on **Cognitive Appraisal Theory** (Scherer/Ellsworth):

| Emotion           | Control      | Pleasantness | Goal Obstruction |
| ----------------- | ------------ | ------------ | ---------------- |
| **Anger**   | High (other) | Low          | High             |
| **Sadness** | Low          | Low          | High             |
| **Fear**    | Low          | Low          | —               |
| **Joy**     | High         | High         | Low              |

---

## 🖥️ Dashboard Overview

The dashboard features a professional, clean design with intuitive navigation:

<p align="center">
  <img src="docs/dashboard_initial.png" alt="Dashboard Initial State" width="800">
</p>

### Dashboard Layout

| Section                           | Location           | Purpose                                   |
| --------------------------------- | ------------------ | ----------------------------------------- |
| **Sidebar**                 | Left panel         | Configuration, actions, and live metrics  |
| **Prompt Editor**           | Top-left card      | Edit your classification prompt           |
| **Test Sandbox**            | Top-right card     | **[NEW]** Live manual testing input |
| **Optimization Progress**   | Top card           | Line chart showing F1 and Brittleness     |
| **Prediction Distribution** | Bottom-left card   | Bar chart of emotion predictions          |
| **Top Confusion Pairs**     | Bottom-center card | Common misclassification patterns         |
| **Best Result**             | Bottom-right card  | Best prompt found so far                  |
| **Error Analysis**          | Bottom card        | Detailed list of misclassified samples    |

---

## 🚀 Quick Start

### Prerequisites

- Python 3.10+
- Gemini API key ([get one free](https://aistudio.google.com/app/apikey))
- (Optional) NVIDIA GPU for faster inference

### Installation

```bash
# Clone the repository
git clone https://github.com/Zuraiz270/Hybrid-iPrOp.git
cd Hybrid-iPrOp

# Create virtual environment
python -m venv venv
venv\Scripts\activate  # Windows
# source venv/bin/activate  # Linux/Mac

# Install dependencies
pip install -r requirements.txt

# Configure API key
copy .env.example .env
# Edit .env and add your GEMINI_API_KEY
```

### Running the Application

```bash
python app.py
# Open http://localhost:5000 in your browser
```

---

## 📊 Experiment Guide

### Experiment 1: Baseline Evaluation

**Goal:** Establish baseline performance with the default prompt.

<p align="center">
  <img src="docs/video_exp1_baseline.webp" alt="Baseline Demo" width="800">
</p>

**Algorithm:** Not applicable (evaluation only)

```
STEPS:
1. Open http://localhost:5000
2. In the SIDEBAR, find the "Actions" section
3. Click the red "EVALUATE" button
4. Wait 10-15 seconds for model loading
5. Check the "Current Metrics" section in the sidebar:
   - F1 Score → Higher is better (target: >0.45)
   - Brittleness (JSD) → Lower is better (target: <0.05)
```

**Expected Results:**

| Metric      | Value   | Interpretation       |
| ----------- | ------- | -------------------- |
| F1 Score    | ~0.497  | Moderate performance |
| Brittleness | ~0.0066 | Very stable prompt   |

---

### Experiment 2: Test a Custom Prompt

**Goal:** See how prompt wording affects performance.

<p align="center">
  <img src="docs/video_exp2_modify.webp" alt="Modify Prompt Demo" width="800">
</p>

**Algorithm:** Not applicable (manual testing, evaluation only)

> 💡 **Tip:** This is the "Human-in-the-Loop" part! You're testing your own intuition before letting the AI optimize.

```
STEPS:
1. In the "PROMPT EDITOR" card (top-left), select all text
2. Replace with: "What emotion is the author feeling?"
3. Click "EVALUATE" in the sidebar
4. Compare the new F1 Score and Brittleness to baseline
5. Try other variants:
   - "Identify if this text shows sadness, joy, love, anger, fear, or surprise"
   - "Based on the writer's word choices, determine their emotional state"
```

**Record your results:**

| Prompt Variant | F1 Score | Brittleness |
| -------------- | -------- | ----------- |
| Baseline       | 0.497    | 0.0066      |
| Variant 1      | 0.467    | 0.0497      |
| Variant 2      | 0.357    | 0.0044      |
| Variant 3      | 0.250    | 0.0192      |

---

### Experiment 3: Automatic Optimization

**Goal:** Let Gemini generate improved prompts.

<p align="center">
  <img src="docs/video_exp3_optimize.webp" alt="Optimize Demo" width="800">
</p>

**Algorithm:** Start with **PE2** (recommended for first-time users)

> 💡 **Why PE2?** PE2 uses error analysis to fix specific misclassifications. It looks at which emotions get confused (e.g., anger→sadness) and generates prompts that address those patterns.

```
STEPS:
1. Start with any prompt
2. Click "EVALUATE" first (required)
3. In the sidebar, ensure "PE2" is selected as Algorithm
4. Click the orange "OPTIMIZE" button
5. Wait 15-30 seconds for Gemini to respond
6. Observe:
   - The prompt text changes automatically
   - The "Optimization Progress" chart updates
   - The sidebar metrics update
7. Repeat steps 4-6 until F1 stops improving (typically 5-10 steps)
```

**When to switch to OPRO:** If PE2 seems stuck after 5 steps, try OPRO for a different optimization approach.

**Check the "Optimization Progress" chart** to see how metrics change over iterations.

---

### Experiment 4: Compare Algorithms

**Goal:** Compare OPRO vs PE2 optimization strategies.

```
STEPS:
1. Click "RESET" to start fresh
2. In the Configuration section, select "OPRO"
3. Click "EVALUATE" then "OPTIMIZE" 5 times
4. Note the final F1 Score
5. Click "RESET"
6. Select "PE2" and repeat
7. Compare which algorithm performed better
```

---

## 🔬 Algorithm Selection Guide

### When to Use OPRO

**Best for:**

- When you have **limited error data** (cold start)
- When you want **smooth, gradual improvements**
- When you're **exploring** and don't know what's wrong
- For **general-purpose** prompt optimization

**How it works:** OPRO maintains a sorted history of (prompt, score) pairs and asks the LLM to "interpolate" toward better prompts based on patterns in successful attempts.

```
Use Case: You just started and want to see what prompts work best
→ Select OPRO for the first 3-5 iterations
```

---

### When to Use PE2

**Best for:**

- When you have **specific error cases** to fix
- When you're **stuck** and need targeted improvements
- When certain **emotion pairs** get confused (e.g., anger↔sadness)
- For **fine-tuning** after initial exploration

**How it works:** PE2 analyzes specific misclassifications and instructs the LLM to generate prompts that address those exact error patterns using appraisal theory.

```
Use Case: You see "anger→sadness" in Top Confusion Pairs
→ Select PE2 to get prompts that specifically address this confusion
```

---

### Algorithm Comparison Table

| Aspect                     | OPRO                    | PE2                              |
| -------------------------- | ----------------------- | -------------------------------- |
| **Approach**         | Pattern interpolation   | Structured error analysis        |
| **Best for**         | Exploration, cold start | Targeted fixes, plateau-breaking |
| **Speed**            | Slower, steady gains    | Faster initial gains             |
| **When stuck**       | May plateau             | Breaks through with error focus  |
| **API calls**        | Simpler prompts         | Longer, detailed prompts         |
| **Appraisal Theory** | Not used                | Deeply integrated                |

---

### Recommended Workflow

```
1. START with OPRO (3-5 steps)
   → Get a feel for what prompt styles work
   
2. ANALYZE the "Top Confusion Pairs" chart
   → Identify which emotions are being confused

3. SWITCH to PE2 (3-5 steps)
   → Let the optimizer target those specific confusions
   
4. IF still stuck, MANUALLY EDIT the prompt
   → Add specific instructions like "Check if the text mentions control or blame"
   
5. EVALUATE your manual edit
   → See if human intuition beats the algorithm
   
6. REPEAT until F1 > 0.55 or improvement < 0.01 per step
```

---

### Experiment 5: Analyze Errors

**Goal:** Understand why the model makes mistakes.

**UI Feature:** Look for the **Error Analysis Cards** at the bottom of the dashboard.

<p align="center">
  <img src="docs/video_exp5_errors.webp" alt="Error Analysis Demo" width="800">
</p>

```
STEPS:
1. After clicking "EVALUATE", scroll down to "Error Analysis"
2. You will see 5 detailed cards showing misclassified samples
3. Each card shows:
   - 🔴 **Pred**: What the model predicted (incorrectly)
   - 🟢 **Gold**: The actual true label
   - **Text**: The input text that confused the model
```

**Analysis Tips:**

- If you see many `anger` → `sadness` errors, the model might be missing "active/dominant" cues.
- If `joy` → `love`, the distinction might be too subtle for the current prompt.

### Experiment 6: Live Manual Testing

**Goal:** Prove the model is running live and test your own inputs.

<p align="center">
  <img src="docs/video_exp6_sandbox.webp" alt="Test Sandbox Demo" width="800">
</p>

```
STEPS:
1. Locate the "Test Sandbox" card (top right).
2. Type any sentence (e.g., "I am feeling great!").
3. Click "Test".
4. Check the Prediction Badge and Confidence score.
5. CHALLENGE: Change the prompt to "Always output 'anger'." and re-test. 
   The result should change to ANGER immediately, proving the system is dynamic.
```

---

## 🏗️ Architecture

```
┌─────────────────────────────────────────────────────────────────────┐
│                        OPTIMIZATION LOOP                             │
│  ┌──────────┐    ┌──────────────┐    ┌──────────────┐               │
│  │  Prompt  │───▶│ Local Scorer │───▶│   Metrics    │               │
│  │ (input)  │    │ (DistilBERT) │    │ (F1, JSD)    │               │
│  └──────────┘    └──────────────┘    └──────┬───────┘               │
│       ▲                                      │                       │
│       │ HITL                                 ▼                       │
│       │ Edit    ┌──────────────┐    ┌──────────────┐               │
│       └─────────│    Gemini    │◀───│  Meta-Prompt │               │
│                 │(Meta-Optim.) │    │ (OPRO/PE2)   │               │
│                 └──────────────┘    └──────────────┘               │
└─────────────────────────────────────────────────────────────────────┘
```

### Components

| Component           | Technology       | Purpose                      |
| ------------------- | ---------------- | ---------------------------- |
| **Frontend**  | Taipy            | Professional dashboard UI    |
| **Scorer**    | DistilBERT       | Local emotion classification |
| **Optimizer** | Gemini 2.0 Flash | Meta-prompt generation       |
| **Metrics**   | SciPy            | JSD, entropy, F1 calculation |

---

## 📁 Project Structure

```
hybrid-iprop/
├── app.py                    # Taipy dashboard (main entry)
├── config.py                 # Secure configuration
├── requirements.txt          # Dependencies
├── .env.example              # Environment template
├── .gitignore                # Security exclusions
├── README.md                 # This file
├── backend/
│   ├── __init__.py           # Package exports
│   ├── metrics.py            # JSD & entropy
│   ├── scorer.py             # DistilBERT classifier
│   └── optimizer.py          # OPRO/PE2 algorithms
├── data/
│   └── dataset.py            # Dataset loaders
└── docs/
    ├── dashboard_initial.png
    ├── dashboard_evaluated.png
    └── professional_dashboard_demo.webp
```

---

## 📈 Metrics Explained

### F1 Score (Macro)

- **Range:** 0.0 - 1.0
- **Goal:** Higher is better
- **Meaning:** Balanced accuracy across all 6 emotion classes

### Jensen-Shannon Divergence (JSD)

- **Range:** 0.0 - 1.0
- **Goal:** Lower is better
- **Meaning:** How stable is the model's output when the prompt is slightly rephrased?

| JSD Range  | Stability | Recommendation        |
| ---------- | --------- | --------------------- |
| 0.00–0.05 | Excellent | Production ready ✅   |
| 0.05–0.10 | Good      | Acceptable            |
| 0.10–0.20 | Moderate  | Use with caution ⚠️ |
| > 0.20     | Poor      | Too brittle ❌        |

---

## 🔒 Security

- API keys loaded from `.env` (never hardcoded)
- Secrets masked in logs
- `.env` files gitignored
- Input validation on all parameters

---

## 📚 References

| Resource          | Link                                                                                      |
| ----------------- | ----------------------------------------------------------------------------------------- |
| iPrOp Official    | [gitlab.rz.uni-bamberg.de/nlproc/JL/iPrOp](https://gitlab.rz.uni-bamberg.de/nlproc/JL/iPrOp) |
| OPRO Paper        | [arXiv:2309.03409](https://arxiv.org/abs/2309.03409)                                         |
| PE2 Paper         | [arXiv:2311.05661](https://arxiv.org/abs/2311.05661)                                         |
| Brittleness Paper | [arXiv:2509.07869](https://arxiv.org/abs/2509.07869)                                         |
| enISEAR Dataset   | [romanklinger.de/data-sets](https://www.romanklinger.de/data-sets/)                          |

---

## 👤 Author

**Zuraiz**
MS International Software Systems Science
Otto-Friedrich-University Bamberg

---

## 📄 License

MIT License
