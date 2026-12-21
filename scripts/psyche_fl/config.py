"""Settings shared by every module of the PSYCHE-D SensorThings federated learning study.

Research data: PSYCHE-D (Zenodo 10.5281/zenodo.5085146, CC BY-NC 4.0). Participant-level files (SensorThings store,
feature tables, predictions, checkpoints) are written only under research_datasets/ (git-ignored); results/ holds
aggregates only.
"""
from __future__ import annotations
import json, os
from dataclasses import dataclass, asdict, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "research_datasets" / "old" / "psyche_d"
# Outcome: "phq10" (primary: PHQ-9 >= 10 at the target assessment) or "worsening" (secondary: PHQ-9 severity
# category at the target assessment higher than at prediction time). Chosen with PSYCHE_FL_OUTCOME; the secondary
# outcome writes to its own sub-folders and uses the same participants, split, inputs and settings.
OUTCOME = os.environ.get("PSYCHE_FL_OUTCOME", "phq10")
assert OUTCOME in ("phq10", "worsening")
_SUB = "" if OUTCOME == "phq10" else OUTCOME
BASE_PRIVATE = ROOT / "research_datasets" / "psyche_fl"     # participant-level, git-ignored
PRIVATE = BASE_PRIVATE / _SUB
STA_DIR = BASE_PRIVATE / "sensorthings"
RUNS = PRIVATE / "runs"
CKPT = PRIVATE / "checkpoints"
OUT = ROOT / "results" / "psyche_fl" / _SUB                  # aggregates only
LOGS = OUT / "logs"
FIGS = OUT / "figures"

# Input configurations: six required (E1-E6) and one optional reference (E7).
CONFIGS = {"W": ("W",), "C": ("C",), "Q": ("Q",), "W+C": ("W", "C"), "W+Q": ("W", "Q"), "C+Q": ("C", "Q"),
           "W+C+Q": ("W", "C", "Q")}
REQUIRED = ["W", "C", "Q", "W+C", "W+Q", "C+Q"]
OPTIONAL = ["W+C+Q"]


@dataclass
class Settings:
    # ---- outcome and timing (fixed before any training) ----
    target_months: tuple = (6, 9, 12)        # PHQ-9 assessments that can be forecast (a full earlier quarter exists)
    horizon_months: int = 3                  # prediction time T = target month - 3 (the previous PHQ-9 assessment)
    input_window_months: int = 3             # wearable and monthly context inputs: study months T-2 .. T
    phq9_cutoff: int = 10                    # outcome: PHQ-9 total score >= 10 at the target assessment
    # ---- partition ----
    split_seed: int = 20261202
    train_frac: float = 0.70
    val_frac: float = 0.15
    public_frac: float = 0.10                # share of training participants whose labels are hidden (reference set)
    n_clients: int = 5
    seeds: tuple = (1, 2, 3, 4, 5)           # matched across methods: client assignment and model initialisation
    # ---- model ----
    model: str = "mlp"
    hidden: tuple = (32, 16)
    # ---- training (same for both methods unless noted) ----
    lr_grid: tuple = (0.0003, 0.001, 0.003, 0.01)   # same tuning budget for every method; selected on validation AUROC
    batch: int = 32
    rounds: int = 50                         # maximum; the round with the best validation AUROC is the reported model
    epochs_per_round: int = 2
    dcfed_initial_epochs: int = 20           # Algorithm 1 line 1 (thesis: 100); maximum, early stopping on the client's own validation data
    check_every_epochs: int = 2              # validation check interval for models trained without rounds
    # ---- DCFed (Algorithm 1; thesis p. 54, Eq. 4.1-4.4) ----
    alpha: float = 0.7                       # weight of the performance share in Eq. 4.1
    beta: float = 0.3                        # weight of the data-size share in Eq. 4.1
    tau: float = 0.5                         # binarisation threshold (not stated in the thesis)
    top_k: float = 0.5                       # share of lowest-uncertainty public examples kept (not stated)
    # ---- evaluation ----
    n_boot: int = 1000
    extra: dict = field(default_factory=dict)

    def dump(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(asdict(self), indent=2))


S = Settings()
for _d in (PRIVATE, STA_DIR, RUNS, CKPT, OUT, LOGS, FIGS):
    _d.mkdir(parents=True, exist_ok=True)
