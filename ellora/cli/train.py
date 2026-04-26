"""train command — Main training entry point."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Optional

import typer

from ellora.core.config import GoalType, TrainingConfig
from ellora.core.constants import DB_FILENAME
from ellora.core.presets import get_preset, list_presets
from ellora.dataset.formatter import format_for_training, split_dataset
from ellora.dataset.loader import load_dataset
from ellora.dataset.validator import validate_dataset
from ellora.db.store import RunStore
from ellora.hardware.analyzer import detect_hardware, recommend_strategy
from ellora.tuner.engine import run_tuning
from ellora.trainer.lora_trainer import train_lora
from ellora.utils.display import (
    console,
    print_dataset_report,
    print_error,
    print_final_summary,
    print_hardware_report,
    print_header,
    print_info,
    print_step,
    print_success,
    print_warning,
)
from ellora.utils.fs import create_run_directory, generate_run_id


def _check_transformers_model_support(model_name: str) -> tuple[bool, str | None]:
    """Verify whether installed transformers can load the model architecture."""
    if "gguf" in model_name.lower():
        return (
            False,
            f"Model '{model_name}' appears to be a GGUF repo. Ellora training requires standard Transformers model weights, not GGUF files.",
        )

    try:
        from transformers import AutoConfig
        from transformers.models.auto.configuration_auto import CONFIG_MAPPING
    except Exception:
        # If transformers itself is not importable here, let downstream path handle it.
        return True, None

    try:
        config = AutoConfig.from_pretrained(model_name, trust_remote_code=True)
    except Exception as e:
        msg = str(e).lower()
        if (
            "gated repo" in msg
            or "cannot access gated repo" in msg
            or "401" in msg
            or "you must have access to it and be authenticated" in msg
        ):
            return (
                False,
                f"Model '{model_name}' is gated and this environment is not authenticated or lacks access.",
            )
        if "not a string" in msg and "gguf" in model_name.lower():
            return (
                False,
                f"Model '{model_name}' is likely a GGUF checkpoint layout that Transformers cannot fine-tune directly in this pipeline.",
            )
        # If config can't be fetched for other reasons (temporary network, etc.), don't hard-block.
        return True, f"Could not preflight model config: {e}"

    model_type = getattr(config, "model_type", None)
    if model_type and model_type not in CONFIG_MAPPING:
        msg = (
            f"Installed transformers does not support model architecture '{model_type}' for '{model_name}'. "
            "Please upgrade transformers (or install from source for very new models)."
        )
        return False, msg

    return True, None


def _find_latest_checkpoint_dir(checkpoints_root: Path) -> Optional[Path]:
    """Return latest Trainer checkpoint dir (checkpoint-<step>) if present."""
    if not checkpoints_root.exists() or not checkpoints_root.is_dir():
        return None
    candidates = []
    for p in checkpoints_root.iterdir():
        if not p.is_dir():
            continue
        m = re.fullmatch(r"checkpoint-(\d+)", p.name)
        if not m:
            continue
        candidates.append((int(m.group(1)), p))
    if not candidates:
        return None
    candidates.sort(key=lambda item: item[0])
    return candidates[-1][1]


def train_command(
    model: str = typer.Option(
        ..., "--model", "-m",
        help="HuggingFace model name or local path (e.g., mistralai/Mistral-7B-v0.1).",
    ),
    data: str = typer.Option(
        ..., "--data", "-d",
        help="Path to dataset file (JSON, JSONL, CSV, TXT).",
    ),
    preset: Optional[str] = typer.Option(
        None, "--preset", "-p",
        help="Training preset: chatbot, coding, summarizer, qa, domain.",
    ),
    max_trials: int = typer.Option(
        10, "--max-trials", "-t",
        help="Maximum number of tuning trials.",
    ),
    max_hours: float = typer.Option(
        4.0, "--max-hours",
        help="Maximum runtime in hours.",
    ),
    epochs: int = typer.Option(
        3, "--epochs", "-e",
        help="Training epochs (default, may be tuned by Optuna).",
    ),
    batch_size: int = typer.Option(
        4, "--batch-size", "-b",
        help="Batch size (default, may be tuned by Optuna).",
    ),
    learning_rate: float = typer.Option(
        2e-4, "--lr",
        help="Learning rate (default, may be tuned by Optuna).",
    ),
    max_seq_length: int = typer.Option(
        512, "--max-seq-length",
        help="Maximum sequence length.",
    ),
    target_vram: Optional[float] = typer.Option(
        None, "--target-vram",
        help="Target VRAM limit in GB.",
    ),
    output_dir: str = typer.Option(
        "outputs", "--output-dir", "-o",
        help="Output directory.",
    ),
    seed: int = typer.Option(42, "--seed", help="Random seed."),
    use_wandb: bool = typer.Option(False, "--wandb", help="Enable W&B tracking."),
    use_unsloth: bool = typer.Option(True, "--unsloth/--no-unsloth", help="Use Unsloth optimization (if available)."),
    continue_best_epochs: int = typer.Option(
        0,
        "--continue-best-epochs",
        help="After tuning, continue training best trial for N extra epochs from its latest checkpoint (safe carry-forward mode).",
    ),
    max_samples: Optional[int] = typer.Option(None, "--max-samples", "-n", help="Maximum number of samples to load."),
    verbose: bool = typer.Option(False, "--verbose", help="Enable verbose output."),
) -> None:
    """🚀 Train a LoRA adapter with automatic hyperparameter optimization.

    Runs Optuna-based tuning to find the best LoRA configuration for your
    model and dataset, then saves the best adapter.
    """
    print_header(
        "Ellora — Training",
        f"Model: {model} | Trials: {max_trials}",
    )
    console.print()

    total_steps = 7

    # ─── Step 1: Validate inputs ─────────────────────────────────
    print_step(1, total_steps, "Validating inputs...")

    data_path = Path(data)
    is_hub = not data_path.exists() and "/" in data and not data.endswith((".json", ".jsonl", ".csv", ".txt"))
    
    if not data_path.exists() and not is_hub:
        print_error(f"Dataset not found: {data}")
        raise typer.Exit(1)

    # Fast-fail on unsupported model architectures (e.g., very new checkpoints).
    model_supported, model_message = _check_transformers_model_support(model)
    if not model_supported:
        print_error(model_message or "Model architecture is not supported by installed transformers.")
        if "gated" in (model_message or "").lower():
            print_info("Request model access on Hugging Face and authenticate this environment with `huggingface-cli login`.")
        elif "gguf" in (model_message or "").lower():
            print_info("Use a non-GGUF Hugging Face model repo (safetensors/pytorch format) for LoRA training.")
        else:
            print_info("Try: pip install --upgrade transformers")
            print_info("If still unsupported: pip install git+https://github.com/huggingface/transformers.git")
        raise typer.Exit(1)
    if verbose and model_message:
        print_warning(model_message)

    # Load preset if specified
    preset_config = None
    preset_space = None
    if preset:
        try:
            preset_config = get_preset(preset)
            preset_space = preset_config.search_space
            max_seq_length = preset_config.max_seq_length
            print_success(f"Using preset: {preset} — {preset_config.description}")
        except ValueError as e:
            print_error(str(e))
            raise typer.Exit(1)

    print_success("Inputs validated")

    # ─── Step 2: Detect hardware ─────────────────────────────────
    print_step(2, total_steps, "Detecting hardware...")
    hardware = detect_hardware()
    strategy = recommend_strategy(hardware)

    if verbose:
        print_hardware_report(hardware)
    else:
        if hardware.has_gpu:
            print_success(f"GPU: {hardware.gpu_name} ({hardware.vram_gb:.1f}GB) → {strategy.value.upper()}")
        else:
            print_warning("No GPU — using CPU mode (will be slow)")

    # ─── Step 3: Load and analyze dataset ────────────────────────
    print_step(3, total_steps, "Loading and analyzing dataset...")

    raw_data = load_dataset(data, max_samples=max_samples)
    report = validate_dataset(raw_data)

    if verbose:
        print_dataset_report(report)
    else:
        print_success(f"Dataset: {report.total_rows} rows | quality: {report.quality_score:.2f}")

    if not report.is_healthy:
        print_warning("Dataset quality is below threshold — training may produce poor results")
        for w in report.warnings:
            print_warning(f"  {w}")

    # ─── Step 4: Format dataset ──────────────────────────────────
    print_step(4, total_steps, "Formatting dataset for training...")

    formatted = format_for_training(raw_data, report.format_detected, max_seq_length)
    train_data, val_data = split_dataset(formatted, val_ratio=0.1, seed=seed)

    print_success(f"Train: {len(train_data)} samples | Val: {len(val_data)} samples")

    # ─── Step 5: Set up run ──────────────────────────────────────
    print_step(5, total_steps, "Setting up training run...")

    run_id = generate_run_id()
    run_dirs = create_run_directory(Path(output_dir), run_id)

    # Initialize database
    store = RunStore(DB_FILENAME)
    store.create_run(
        run_id=run_id,
        model_name=model,
        dataset_path=str(data_path.resolve()) if not is_hub else data,
        goal_type=preset_config.goal_type.value if preset_config else "general",
        preset=preset,
        strategy=strategy.value,
        max_trials=max_trials,
        config={
            "model": model,
            "max_trials": max_trials,
            "max_hours": max_hours,
            "epochs": epochs,
            "batch_size": batch_size,
            "learning_rate": learning_rate,
            "max_seq_length": max_seq_length,
            "seed": seed,
        },
        output_path=str(run_dirs["root"]),
    )

    print_success(f"Run ID: {run_id}")
    print_info(f"Output: {run_dirs['root']}")

    # ─── Step 6: Run tuning ──────────────────────────────────────
    print_step(6, total_steps, f"Starting hyperparameter tuning ({max_trials} trials)...")
    console.print()

    report_to = "wandb" if use_wandb else "none"

    try:
        result = run_tuning(
            model_name=model,
            train_data=train_data,
            val_data=val_data,
            run_id=run_id,
            output_dir=str(run_dirs["root"]),
            hardware=hardware,
            strategy=strategy,
            preset_space=preset_space,
            max_trials=max_trials,
            max_hours=max_hours,
            max_seq_length=max_seq_length,
            seed=seed,
            report_to=report_to,
            use_unsloth=use_unsloth,
        )

        # Optional safe carry-forward stage: continue only the best completed trial.
        if continue_best_epochs > 0 and result.best_trial is not None:
            print_step(7, total_steps, f"Continuing best trial for {continue_best_epochs} extra epochs...")
            best = result.best_trial
            trial_dir = run_dirs["root"] / f"trial_{best.trial_number:03d}"
            latest_ckpt = _find_latest_checkpoint_dir(trial_dir / "checkpoints")
            if latest_ckpt is None:
                print_warning(
                    "No checkpoint found for best trial; skipping continuation stage."
                )
            else:
                from ellora.core.config import LoRAConfig

                resumed_lora = LoRAConfig(
                    rank=int(best.lora_config["rank"]),
                    alpha=int(best.lora_config["alpha"]),
                    dropout=float(best.lora_config["dropout"]),
                    target_modules=list(best.lora_config["target_modules"]),
                )
                continued_output = run_dirs["root"] / "best_trial_continued"
                total_epochs = int(best.lora_config["epochs"]) + continue_best_epochs
                print_info(f"Resuming from: {latest_ckpt}")
                print_info(f"Continuation output: {continued_output}")
                cont_result = train_lora(
                    model_name=model,
                    train_data=train_data,
                    val_data=val_data,
                    lora_config=resumed_lora,
                    output_dir=str(continued_output),
                    strategy=strategy,
                    epochs=total_epochs,
                    batch_size=int(best.lora_config["batch_size"]),
                    learning_rate=float(best.lora_config["learning_rate"]),
                    warmup_ratio=float(best.lora_config["warmup_ratio"]),
                    max_seq_length=max_seq_length,
                    seed=seed,
                    report_to=report_to,
                    use_unsloth=use_unsloth,
                    resume_from_checkpoint=str(latest_ckpt),
                )

                if cont_result.success:
                    print_success(
                        f"Continuation complete: val_loss={cont_result.val_loss:.4f}, "
                        f"adapter={cont_result.adapter_path}"
                    )
                    store.add_artifact(
                        run_id,
                        "adapter",
                        cont_result.adapter_path,
                        "Continued best-trial adapter",
                    )
                else:
                    print_warning(
                        f"Continuation failed (original best trial remains valid): {cont_result.error}"
                    )

        # Save trial results to database
        for trial in result.all_trials:
            trial_id = store.add_trial(run_id, trial.trial_number, trial.lora_config)
            if trial.status == "completed":
                store.complete_trial(
                    trial_id, run_id,
                    trial.train_loss, trial.val_loss, trial.perplexity,
                    trial.runtime_seconds, trial.peak_memory_gb,
                    trial.tokens_per_second, trial.score, trial.adapter_path,
                )
            elif trial.status == "failed":
                store.fail_trial(trial_id, trial.error_message)

        # Update run status
        if result.best_trial:
            store.complete_run(
                run_id,
                best_trial_id=result.best_trial.trial_number,
                best_score=result.best_trial.score,
                total_runtime=result.total_runtime_seconds,
            )

            # Save best config as JSON
            config_path = run_dirs["root"] / "best_config.json"
            config_path.write_text(json.dumps(result.best_trial.lora_config, indent=2))
            store.add_artifact(run_id, "config", str(config_path), "Best LoRA configuration")

            # Save summary
            summary = {
                "run_id": run_id,
                "model": model,
                "dataset": data,
                "strategy": strategy.value,
                "best_trial": result.best_trial.trial_number,
                "best_score": result.best_trial.score,
                "best_val_loss": result.best_trial.val_loss,
                "total_trials": len(result.all_trials),
                "completed_trials": len(result.completed_trials),
                "total_runtime_seconds": result.total_runtime_seconds,
                "best_config": result.best_trial.lora_config,
                "adapter_path": result.best_trial.adapter_path,
            }
            summary_path = run_dirs["root"] / "summary.json"
            summary_path.write_text(json.dumps(summary, indent=2))
            store.add_artifact(run_id, "summary", str(summary_path), "Run summary")
        else:
            store.fail_run(run_id, "No trials completed successfully")

    except Exception as e:
        store.fail_run(run_id, str(e))
        print_error(f"Training failed: {e}")
        raise typer.Exit(1)

    # ─── Step 7: Summary ─────────────────────────────────────────
    print_step(7, total_steps, "Done!")
    print_final_summary(result)

    if result.best_trial:
        print_info("Next steps:")
        print_info(f"  ellora runs show {run_id}")
        print_info(f"  ellora report --run {run_id}")
        print_info(f"  ellora benchmark --run {run_id}")
        print_info(f"  ellora export --run {run_id}")
    console.print()
