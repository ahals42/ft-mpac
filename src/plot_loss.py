"""Plot training vs validation loss from the trainer's log, and save the log for the report."""

import json
from pathlib import Path

import matplotlib.pyplot as plt

from train import load_config

OUTPUTS = Path("outputs")


def find_log(output_dir: str) -> Path:
    """The trainer_state.json in the latest checkpoint, which holds the full log history."""
    checkpoints = list(Path(output_dir).glob("checkpoint-*"))

    if not checkpoints:
        raise FileNotFoundError(f"No checkpoints in {output_dir}; run full training first")

    latest = max(checkpoints, key=lambda path: int(path.name.split("-")[-1]))

    return latest / "trainer_state.json"


def split_losses(log_history: list[dict]) -> tuple[list[tuple], list[tuple]]:
    """(epoch, loss) points for training and for validation."""
    train = [(entry["epoch"], entry["loss"]) for entry in log_history if "loss" in entry]
    val = [(entry["epoch"], entry["eval_loss"]) for entry in log_history if "eval_loss" in entry]

    return train, val


def plot(train: list[tuple], val: list[tuple], path: Path) -> None:
    """Save a training vs validation loss chart."""
    plt.figure(figsize=(6, 4))
    plt.plot(*zip(*train), label="Training")
    plt.plot(*zip(*val), marker="o", label="Validation")

    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()
    plt.tight_layout()

    plt.savefig(path, dpi=300)


def main() -> None:
    log_path = find_log(load_config()["training"]["output_dir"])
    state = json.loads(log_path.read_text())

    OUTPUTS.mkdir(exist_ok=True)
    (OUTPUTS / "training_log.json").write_text(json.dumps(state, indent=2))

    train, val = split_losses(state["log_history"])
    plot(train, val, OUTPUTS / "loss_curve.png")

    print(f"Saved {OUTPUTS / 'loss_curve.png'} and {OUTPUTS / 'training_log.json'}")


if __name__ == "__main__":
    main()
