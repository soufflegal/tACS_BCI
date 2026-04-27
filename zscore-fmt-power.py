import os
import glob
import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import butter, filtfilt, iirnotch, welch
from scipy.integrate import trapezoid
import pyxdf

# CONFIG
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "Data")

SUBJECTS = {
    "P822": {"group": "Active", "bci": os.path.join(DATA_DIR, "sub-P822", "ses-S015", "eeg")},
    "P521": {"group": "Active", "bci": os.path.join(DATA_DIR, "sub-P521", "ses-S015", "eeg")},
    "P522": {"group": "Sham",   "bci": os.path.join(DATA_DIR, "sub-P522", "ses-S015", "eeg")},
}

SFREQ = 500
BASELINE_SAMPLES = int(1500 / 1000 * SFREQ)  # 750
STIMULUS_SAMPLES = int(1100 / 1000 * SFREQ)  # 550 samples (stimulus 500ms + response 600ms)
FZ_CH = 5
CZ_CH = 15  # Cz
THETA_BAND = (4, 8)
MARKER_TRIAL_START = 0


def load_xdf_files(folder):
    xdf_files = sorted(glob.glob(os.path.join(folder, "*.xdf")))
    if not xdf_files:
        raise FileNotFoundError(f"No xdf files in: {folder}")
    print(f"  Found {len(xdf_files)} runs")
    all_eeg, all_markers = [], []
    for f in xdf_files:
        streams, _ = pyxdf.load_xdf(f)
        eeg_stream, marker_stream = None, None
        for s in streams:
            if int(s['info']['channel_count'][0]) >= 32:
                eeg_stream = s
            else:
                marker_stream = s
        if eeg_stream is None:
            continue
        eeg_data = np.array(eeg_stream['time_series']).T[:32, :]
        eeg_ts = np.array(eeg_stream['time_stamps'])
        markers = None
        if marker_stream is not None:
            markers = {
                'values': np.array(marker_stream['time_series']).flatten(),
                'timestamps': np.array(marker_stream['time_stamps'])
            }
        all_eeg.append((eeg_data, eeg_ts))
        all_markers.append(markers)
    return all_eeg, all_markers


def preprocess(eeg_data):
    nyq = 0.5 * SFREQ
    b, a = butter(4, [1.0 / nyq, 50.0 / nyq], btype='band')
    eeg = filtfilt(b, a, eeg_data, axis=-1)
    b, a = iirnotch(60.0 / nyq, 30)
    return filtfilt(b, a, eeg, axis=-1)




def extract_stimulus(eeg_data, eeg_ts, markers):
    if markers is None:
        return None
    trial_starts = np.where(markers['values'] == MARKER_TRIAL_START)[0]
    trial_starts = trial_starts[trial_starts < len(markers['timestamps'])]
    epochs = []
    for idx in trial_starts:
        t_start = markers['timestamps'][idx]
        eeg_idx = np.searchsorted(eeg_ts, t_start)
        # after baseline 1500ms , stimulus start
        stim_start = eeg_idx + BASELINE_SAMPLES
        stim_end = stim_start + STIMULUS_SAMPLES
        if stim_end > eeg_data.shape[1]:
            continue
        epochs.append(eeg_data[:, stim_start:stim_end])
    return np.array(epochs) if epochs else None


def compute_theta_power(signal):
    freqs, psd = welch(signal, fs=SFREQ, nperseg=256)
    idx = (freqs >= THETA_BAND[0]) & (freqs <= THETA_BAND[1])
    return trapezoid(psd[idx], freqs[idx])


def zscore(arr):
    if np.std(arr) == 0:
        return arr
    return (arr - np.mean(arr)) / np.std(arr)

def process_subject(folder):
    all_eeg, all_markers = load_xdf_files(folder)
    run_theta = []
    for run_idx, ((eeg_data, eeg_ts), markers) in enumerate(zip(all_eeg, all_markers)):
        eeg_clean = preprocess(eeg_data)
        epochs = extract_stimulus(eeg_clean, eeg_ts, markers)
        if epochs is None or len(epochs) == 0:
            print(f"    Run {run_idx+1}: no epochs, skipping")
            continue
        theta_vals = [compute_theta_power(epoch[FZ_CH]) for epoch in epochs]
        mean_theta = np.mean(theta_vals)
        run_theta.append(mean_theta)
        print(f"    Run {run_idx+1}: {len(epochs)} epochs, theta={mean_theta:.4f}")
    return np.array(run_theta)


if __name__ == "__main__":
    results = {}
    for subj_id, info in SUBJECTS.items():
        print(f"\n--- {info['group']} ({subj_id}) ---")
        try:
            theta = process_subject(info["bci"])
            results[subj_id] = {"group": info["group"], "theta": theta}
        except FileNotFoundError as e:
            print(f"  {e}")

    fig, ax = plt.subplots(figsize=(10, 6))

    active_all = []

    active_colors = {"P822": "#0077B6", "P521": "#2DC653"}

    for subj_id, info in results.items():
        theta = info["theta"][1:]
        runs = np.arange(2, len(theta) + 2)

        if info["group"] == "Active":
            theta_z = zscore(theta)
            print(f"  > {subj_id} (Active) Z-scores: {np.round(theta_z, 4)}")
            ax.plot(runs, theta_z, color=active_colors[subj_id], linewidth=1.5,
                    linestyle="--", alpha=0.4, label=f"Active ({subj_id})")
            active_all.append(theta_z)
        else:
            theta_z = zscore(theta)
            print(f"  > {subj_id} (Sham) Z-scores: {np.round(theta_z, 4)}")
            ax.plot(runs, theta_z, color="#F77F00", linewidth=2.5,
                    marker="o", label=f"Sham ({subj_id})")

    # Active 평균은 파랑으로
    if active_all:
        min_len = min(len(t) for t in active_all)
        active_mean = np.mean([t[:min_len] for t in active_all], axis=0)
        runs_mean = np.arange(2, min_len + 2)
        ax.plot(runs_mean, active_mean, color="#0077B6", linewidth=2.5,
                marker="o", label="Active mean (P822+P521)")

    ax.set_title("FMT Theta Power Across BCI Runs (Z-scored, Run 1 excluded)", fontsize=13)
    ax.set_ylabel("Z-scored Theta Power")

    ax.set_xlabel("BCI Run")

    ax.set_xticks(range(2, 9))
    ax.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(BASE_DIR, "fmt_theta.png"), dpi=150)
    plt.show()