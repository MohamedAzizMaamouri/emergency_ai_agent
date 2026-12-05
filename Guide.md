# Project Setup & Run Guide

Quick instructions to install dependencies, run the interactive dashboard, and verify all tests for the **Integrated Emergency Management AI Agent**.

---

## 1. Prerequisites
- **Python 3.10+** (verify with `python --version`)
- **Git** (to clone the repository)

---

## 2. Clone & Install Dependencies

Open a terminal inside the project folder and run:

```bash
# 1. Install lightweight CPU PyTorch first (fast, ~125 MB instead of 2.5 GB CUDA build)
pip install --index-url https://download.pytorch.org/whl/cpu torch

# 2. Install the remaining project dependencies
pip install -r requirements.txt
```

---

## 3. Run the Interactive Dashboard (Streamlit)

All ML and DL models are already trained and saved in `block3_ml_dl/saved_models/`, so you can launch the app directly:

```bash
streamlit run main_app.py
```

Your browser will open at **`http://localhost:8501`**.

### What to Try in the Dashboard
- **Tabs 1–5:** Follow the initial scenario (`P1`, `P2`, `P3`) across **Environment (Block 1)** → **ML vs. DL (Block 3)** → **Reasoning & Resolution Proofs (Block 2)** → **A\* vs. UCS Search (Block 4)** → **Validated STRIPS Plan (Block 5)**.
- **Left Sidebar — Dynamic Shocks:**
  - Click **Shock A: Disable ICU1 + Add Critical P4** or **Shock B: Deteriorate P2 Vitals**, then open **Tab 6 (Dynamic Replanning)** to compare the old `[OBSOLETE]` plan against the newly adapted `[ACTIVE & VALID]` plan.
  - Use **Toggle Resource Availability** or **Add Custom Patient** to test live replanning.
  - Click **Reset to Static Scenario** anytime to return to Cycle 1 *(nothing on disk is modified during live runs)*.
- Press **`Ctrl + C`** in the terminal to stop the server.

---

## 4. Run Automated Tests

Run all **34 unit & integration tests** across Blocks 1–6:

```bash
python -m unittest discover -s tests -v
```

Run tests for a single block (examples):
```bash
python -m unittest tests/test_block1.py -v
python -m unittest tests/test_block2_reasoning.py -v
python -m unittest tests/test_block3_ml.py -v
python -m unittest tests/test_block3_dl.py -v
python -m unittest tests/test_block4_search.py -v
python -m unittest tests/test_block5_planning.py -v
python -m unittest tests/test_block6_agent.py -v
```

---

## 5. Optional: Retrain Models or Re-run Benchmarks

Only needed if you want to regenerate datasets, weights, or report charts from scratch:

```bash
# Retrain Classical ML (Random Forest vs. Logistic Regression & SVM)
python -m block3_ml_dl.ml_train

# Retrain Deep Learning (PyTorch LSTM)
python -m block3_ml_dl.dl_train

# Re-run UCS vs. A* Search Benchmarks (3, 5, 7 patients)
python -m block4_search.benchmarks
```
