"""Tests for tuning engine interruption-safe bookkeeping."""

import optuna

from ellora.core.config import TrialResult
from ellora.tuner.engine import _sync_trial_results_from_study


def test_sync_trial_results_adds_missing_trials() -> None:
    study = optuna.create_study(direction="minimize")
    trial_complete = optuna.trial.create_trial(
        params={"rank": 8},
        distributions={"rank": optuna.distributions.IntDistribution(4, 16)},
        value=1.23,
    )
    study.add_trial(trial_complete)

    trial_failed = optuna.trial.create_trial(
        params={"rank": 16},
        distributions={"rank": optuna.distributions.IntDistribution(4, 16)},
        state=optuna.trial.TrialState.FAIL,
    )
    study.add_trial(trial_failed)

    existing = [
        TrialResult(
            trial_number=0,
            lora_config={"rank": 8},
            training_args={},
            status="completed",
        )
    ]

    _sync_trial_results_from_study(existing, study)

    assert len(existing) == 2
    missing = [t for t in existing if t.trial_number == 1][0]
    assert missing.status == "failed"


def test_sync_trial_results_marks_running_as_interrupted() -> None:
    study = optuna.create_study(direction="minimize")
    running = optuna.trial.create_trial(
        params={"batch_size": 4},
        distributions={"batch_size": optuna.distributions.IntDistribution(1, 8)},
        state=optuna.trial.TrialState.RUNNING,
    )
    study.add_trial(running)

    results: list[TrialResult] = []
    _sync_trial_results_from_study(results, study)

    assert len(results) == 1
    assert results[0].status == "interrupted"
