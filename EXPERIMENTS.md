# Adyft "Maximum Efficiency" Research Plan
# Platform: Google Colab (T4 GPU)
# Goal: Complete 18-run experiment in < 3 hours
# Methodology: Low-Resource Fine-Tuning (500 Samples)

## 🛠 SETUP (Run in every new Colab session)
# !pip install -q git+https://github.com/shrey1720/adyft.git
# !pip install -q unsloth xformers
# !adyft doctor

## 🧪 VALIDATION
# RUN 0: Verification of Fixes
# !adyft train -m TinyLlama/TinyLlama-1.1B-Chat-v1.0 -d yahma/alpaca-cleaned --max-trials 1 --seed 42 --max-samples 500 --unsloth

# ============================================================
# PHASE 1: ADYFT OPTIMIZED (3 trials) — 12 runs
# ============================================================

# --- TinyLlama 1.1B ---
# RUN 1:  !adyft train -m TinyLlama/TinyLlama-1.1B-Chat-v1.0 -d yahma/alpaca-cleaned --max-trials 3 --seed 42 --max-samples 500 --unsloth --continue-best-epochs 1
# RUN 2:  !adyft train -m TinyLlama/TinyLlama-1.1B-Chat-v1.0 -d yahma/alpaca-cleaned --max-trials 3 --seed 123 --max-samples 500 --unsloth --continue-best-epochs 1
# RUN 3:  !adyft train -m TinyLlama/TinyLlama-1.1B-Chat-v1.0 -d yahma/alpaca-cleaned --max-trials 3 --seed 7 --max-samples 500 --unsloth --continue-best-epochs 1

# RUN 4:  !adyft train -m TinyLlama/TinyLlama-1.1B-Chat-v1.0 -d medalpaca/medical_meadow_medical_flashcards --max-trials 3 --seed 42 --max-samples 500 --unsloth --continue-best-epochs 1
# RUN 5:  !adyft train -m TinyLlama/TinyLlama-1.1B-Chat-v1.0 -d medalpaca/medical_meadow_medical_flashcards --max-trials 3 --seed 123 --max-samples 500 --unsloth --continue-best-epochs 1
# RUN 6:  !adyft train -m TinyLlama/TinyLlama-1.1B-Chat-v1.0 -d medalpaca/medical_meadow_medical_flashcards --max-trials 3 --seed 7 --max-samples 500 --unsloth --continue-best-epochs 1

# --- Qwen 1.5B ---
# RUN 7:  !adyft train -m Qwen/Qwen2.5-1.5B -d yahma/alpaca-cleaned --max-trials 3 --seed 42 --max-samples 500 --unsloth --continue-best-epochs 1
# RUN 8:  !adyft train -m Qwen/Qwen2.5-1.5B -d yahma/alpaca-cleaned --max-trials 3 --seed 123 --max-samples 500 --unsloth --continue-best-epochs 1
# RUN 9:  !adyft train -m Qwen/Qwen2.5-1.5B -d yahma/alpaca-cleaned --max-trials 3 --seed 7 --max-samples 500 --unsloth --continue-best-epochs 1

# RUN 10: !adyft train -m Qwen/Qwen2.5-1.5B -d medalpaca/medical_meadow_medical_flashcards --max-trials 3 --seed 42 --max-samples 500 --unsloth --continue-best-epochs 1
# RUN 11: !adyft train -m Qwen/Qwen2.5-1.5B -d medalpaca/medical_meadow_medical_flashcards --max-trials 3 --seed 123 --max-samples 500 --unsloth --continue-best-epochs 1
# RUN 12: !adyft train -m Qwen/Qwen2.5-1.5B -d medalpaca/medical_meadow_medical_flashcards --max-trials 3 --seed 7 --max-samples 500 --unsloth --continue-best-epochs 1


# ============================================================
# PHASE 2: BASELINES (1 trial only) — 4 runs
# ============================================================

# RUN 13: !adyft train -m TinyLlama/TinyLlama-1.1B-Chat-v1.0 -d yahma/alpaca-cleaned --max-trials 1 --seed 42 --max-samples 500 --unsloth
# RUN 14: !adyft train -m TinyLlama/TinyLlama-1.1B-Chat-v1.0 -d medalpaca/medical_meadow_medical_flashcards --max-trials 1 --seed 42 --max-samples 500 --unsloth
# RUN 15: !adyft train -m Qwen/Qwen2.5-1.5B -d yahma/alpaca-cleaned --max-trials 1 --seed 42 --max-samples 500 --unsloth
# RUN 16: !adyft train -m Qwen/Qwen2.5-1.5B -d medalpaca/medical_meadow_medical_flashcards --max-trials 1 --seed 42 --max-samples 500 --unsloth


# ============================================================
# PHASE 3: SCIENTIFIC DEPTH — 2 runs
# ============================================================

# --- Stress Test: Convergence Proof (10 trials) ---
# RUN 17: !adyft train -m Qwen/Qwen2.5-1.5B -d yahma/alpaca-cleaned --max-trials 10 --seed 42 --max-samples 500 --unsloth

# --- Domain Depth: Medical focus (High samples) ---
# RUN 18: !adyft train -m TinyLlama/TinyLlama-1.1B-Chat-v1.0 -d medalpaca/medical_meadow_medical_flashcards --max-trials 3 --seed 42 --max-samples 1000 --unsloth


# ============================================================
# PHASE 4: EVALUATION & EXPORT
# ============================================================
# !adyft benchmark --run <run_id>
# !python -m adyft.utils.export_results
