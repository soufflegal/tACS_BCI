import os
import glob
import re
import numpy as np
import matplotlib.pyplot as plt

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "Data")

SUBJECTS = {
    "P822": {"group": "Active", "pred_dir": os.path.join(DATA_DIR, "sub-P822", "predictions")},
    "P521": {"group": "Active",   "pred_dir": os.path.join(DATA_DIR, "sub-P521", "predictions")},
    "P522": {"group": "Sham",   "pred_dir": os.path.join(DATA_DIR, "sub-P522", "predictions")},

}


def parse_predictions_file(filepath):
    """
    Parse a predictions .csv file.
    Returns: run number (int), list of (true_label, pred_label) tuples
    """
    trials = []
    run_num = None

    with open(filepath, "r") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            if line.startswith("===") or line.startswith("timestamp"):
                continue

            # extract run number
            run_match = re.search(r"run (\d+)", line)
            if run_match and run_num is None:
                run_num = int(run_match.group(1))

            # extract true label and predicted label
            true_match = re.search(r"true label (\d+)", line)
            pred_match = re.search(r"predicted label (\d+)", line)

            if true_match and pred_match:
                true_label = int(true_match.group(1))
                pred_label = int(pred_match.group(1))
                trials.append((true_label, pred_label))

    return run_num, trials


def compute_accuracy(trials):
    if not trials:
        return None
    correct = sum(1 for t, p in trials if t == p)
    return correct / len(trials) * 100


def process_subject(pred_dir):
    run_accuracies = {}

    for run_num in range(1, 9):
        run_folder = os.path.join(pred_dir, str(run_num))
        files = glob.glob(os.path.join(run_folder, "*.txt"))

        if not files:
            print(f"  Run {run_num}: no file found, skipping.")
            continue

        # for 1 folder 1 file
        run_num_parsed, trials = parse_predictions_file(files[0])
        if not trials:
            print(f"  Run {run_num}: could not parse, skipping.")
            continue

        acc = compute_accuracy(trials)
        run_accuracies[run_num] = acc
        print(f"  Run {run_num}: {len(trials)} trials, Accuracy = {acc:.1f}%")

    return run_accuracies

def plot_results(results):
    fig, ax = plt.subplots(figsize=(10, 6))

    colors = {
        "P822": "#0077B6",
        "P521": "#2DC653",
        "P522": "#F77F00",
    }

    positions = []
    labels = []
    data_to_plot = []

    for i, (subj_id, info) in enumerate(results.items()):
        run_nums = sorted(info["accuracies"].keys())
        accs = [info["accuracies"][r] for r in run_nums]
        data_to_plot.append(accs)
        positions.append(i)
        labels.append(f"{info['group']}\n({subj_id})")

    bp = ax.boxplot(data_to_plot, positions=positions, patch_artist=True,
                    widths=0.5)

    for patch, subj_id in zip(bp['boxes'], results.keys()):
        patch.set_facecolor(colors[subj_id])
        patch.set_alpha(0.7)

    # individual dots
    for i, (subj_id, info) in enumerate(results.items()):
        run_nums = sorted(info["accuracies"].keys())
        accs = [info["accuracies"][r] for r in run_nums]
        ax.scatter([i] * len(accs), accs,
                   color=colors[subj_id], zorder=5, s=40, edgecolors='black')

    ax.axhline(50, color="black", linestyle="--", linewidth=0.8, label="Chance (50%)")
    ax.set_xticks(positions)
    ax.set_xticklabels(labels)
    ax.set_title("BCI Classifier Accuracy Across Runs (Day 2)", fontsize=13)
    ax.set_ylabel("Accuracy (%)")
    ax.set_ylim(30, 100)
    ax.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(BASE_DIR, "bci_accuracy_results.png"), dpi=150)
    plt.show()
if __name__ == "__main__":
    results = {}

    for subj_id, info in SUBJECTS.items():
        print(f"\n--- {info['group']} Subject {subj_id} ---")
        accuracies = process_subject(info["pred_dir"])
        results[subj_id] = {"group": info["group"], "accuracies": accuracies}

    plot_results(results)


