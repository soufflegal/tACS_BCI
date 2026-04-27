"""
EEG Entropy Analysis for tACS-BCI Study
ECE 374N - Neural Engineering, UT Austin

Computes Shannon and Sample entropy from EEG inter-trial baselines
to assess tACS-induced neural complexity changes (pre vs. post stimulation).
- testing dataset of Siyoung Kim
"""

import os
import glob
import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import butter, filtfilt, iirnotch
import pyxdf
import antropy as ant  # Shannon + Sample entropy

#
# CONFIG — adjust paths if needed
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "Data")

SUBJECTS_ACTIVE = [
    {
        "id": "P821",
        "pre": os.path.join(DATA_DIR, "sub-P821", "ses-S001", "eeg"),
        "post": os.path.join(DATA_DIR, "sub-P821", "ses-S005", "eeg"),
    },
    {
        "id": "P822",
        "pre": os.path.join(DATA_DIR, "sub-P822", "ses-S001", "eeg"),
        "post": os.path.join(DATA_DIR, "sub-P822", "ses-S005", "eeg"),
    },
    {
        "id": "P521",
        "pre": os.path.join(DATA_DIR, "sub-P521", "ses-S001", "eeg"),
        "post": os.path.join(DATA_DIR, "sub-P521", "ses-S005", "eeg"),
    },
]

SUBJECTS_SHAM = [
    {
        "id": "P522",
        "pre": os.path.join(DATA_DIR, "sub-P522", "ses-S001", "eeg"),
        "post": os.path.join(DATA_DIR, "sub-P522", "ses-S005", "eeg"),
    },
]

SFREQ = 500  # Hz
BASELINE_MS = 1500  # inter-trial baseline window (ms)
BASELINE_SAMPLES = int(BASELINE_MS / 1000 * SFREQ)  # 750 samples

# Frontal channels of interest (Fz = ch index 0-based, adjust if needed)
# Standard 32-ch layout: Fz ~ ch10, FCz ~ ch5  (verify with ch32Locations.mat)
CHANNELS_OF_INTEREST = [10, 5]  # Fz, FCz — 0-based index

# Marker values (from data explanation slides)
MARKER_TRIAL_START = 0



# STEP 1: LOAD XDF
def load_xdf_files(folder):
    """Load all xdf files from a folder, return list of (eeg_data, markers, sfreq)."""
    xdf_files = sorted(glob.glob(os.path.join(folder, "*.xdf")))
    if not xdf_files:
        raise FileNotFoundError(f"No .xdf files found in: {folder}")

    print(f"Found {len(xdf_files)} xdf files in {os.path.basename(folder)}")

    all_eeg = []
    all_markers = []

    for f in xdf_files:
        streams, _ = pyxdf.load_xdf(f)

        eeg_stream = None
        marker_stream = None

        for stream in streams:
            n_ch = int(stream['info']['channel_count'][0])
            if n_ch >= 32:
                eeg_stream = stream
            else:
                marker_stream = stream

        if eeg_stream is None:
            print(f"  Warning: no EEG stream in {os.path.basename(f)}, skipping.")
            continue

        eeg_data = np.array(eeg_stream['time_series']).T  # (n_channels, n_samples)
        eeg_data = eeg_data[:32, :]  # keep first 32 EEG channels

        markers = None
        if marker_stream is not None:
            markers = {
                'values': np.array(marker_stream['time_series']).flatten(),
                'timestamps': np.array(marker_stream['time_stamps'])
            }
            eeg_ts = np.array(eeg_stream['time_stamps'])
            all_eeg.append((eeg_data, eeg_ts))
            all_markers.append(markers)
        else:
            eeg_ts = np.array(eeg_stream['time_stamps'])
            all_eeg.append((eeg_data, eeg_ts))
            all_markers.append(None)

    return all_eeg, all_markers


# STEP 2: PREPROCESSING
def bandpass_filter(data, lowcut=1.0, highcut=50.0, fs=SFREQ, order=4):
    nyq = 0.5 * fs
    low = lowcut / nyq
    high = highcut / nyq
    b, a = butter(order, [low, high], btype='band')
    return filtfilt(b, a, data, axis=-1)


def notch_filter(data, freq=60.0, fs=SFREQ, quality=30):
    b, a = iirnotch(freq / (0.5 * fs), quality)
    return filtfilt(b, a, data, axis=-1)


def preprocess(eeg_data):
    eeg = bandpass_filter(eeg_data)
    eeg = notch_filter(eeg)
    return eeg


# STEP 3: EXTRACT BASELINE EPOCHS
def extract_baselines(eeg_data, eeg_ts, markers):
    """
    Extract 1500ms baseline windows before each trial start (marker = 0).
    Returns array of shape (n_trials, n_channels, n_samples).
    """
    if markers is None:
        return None

    trial_starts = np.where(markers['values'] == MARKER_TRIAL_START)[0]
    trial_starts = trial_starts[trial_starts < len(markers['timestamps'])]
    epochs = []

    for idx in trial_starts:
        t_start = markers['timestamps'][idx]
        # find corresponding EEG sample index
        eeg_idx = np.searchsorted(eeg_ts, t_start)

        start = eeg_idx - BASELINE_SAMPLES
        end = eeg_idx

        if start < 0 or end > eeg_data.shape[1]:
            continue

        epoch = eeg_data[:, start:end]  # (32, 750)
        epochs.append(epoch)

    if not epochs:
        return None

    return np.array(epochs)  # (n_trials, 32, 750)


# STEP 4: ENTROPY COMPUTATION

def shannon_entropy(signal, n_bins=50):
    """Shannon entropy of amplitude distribution."""
    counts, _ = np.histogram(signal, bins=n_bins)
    probs = counts / counts.sum()
    probs = probs[probs > 0]
    return -np.sum(probs * np.log(probs))


def compute_entropy_all_trials(epochs, ch_indices=CHANNELS_OF_INTEREST):
    """
    For each trial epoch, compute mean Shannon and Sample entropy
    across channels of interest.
    Returns arrays: shannon_vals, sample_vals (n_trials,)
    """
    shannon_vals = []
    sample_vals = []

    for epoch in epochs:  # epoch: (32, 750)
        sh_ch = []
        sa_ch = []
        for ch in ch_indices:
            sig = epoch[ch]
            sh_ch.append(shannon_entropy(sig))
            sa_ch.append(ant.sample_entropy(sig))
        shannon_vals.append(np.mean(sh_ch))
        sample_vals.append(np.mean(sa_ch))

    return np.array(shannon_vals), np.array(sample_vals)



# STEP 5: AGGREGATE ACROSS RUNS
def process_session(folder):
    """Load, preprocess, extract epochs, compute entropy for all runs in a session."""
    all_eeg, all_markers = load_xdf_files(folder)

    all_shannon = []
    all_sample = []

    for (eeg_data, eeg_ts), markers in zip(all_eeg, all_markers):
        eeg_clean = preprocess(eeg_data)
        epochs = extract_baselines(eeg_clean, eeg_ts, markers)

        if epochs is None or len(epochs) == 0:
            print("  No valid epochs found in this run, skipping.")
            continue

        sh, sa = compute_entropy_all_trials(epochs)
        all_shannon.extend(sh.tolist())
        all_sample.extend(sa.tolist())
        print(f"  Run processed: {len(sh)} trials, mean Shannon={np.mean(sh):.3f}, mean SampEn={np.mean(sa):.3f}")

    return np.array(all_shannon), np.array(all_sample)



# STEP 6: VISUALISE & SAVE
def plot_results(pre_sh, post_sh, pre_sa, post_sa):
    fig, axes = plt.subplots(1, 2, figsize=(10, 5))
    fig.suptitle("EEG Entropy: Pre vs Post tACS (Fz/FCz baseline windows)", fontsize=13)

    # Shannon Entropy
    ax = axes[0]
    ax.boxplot([pre_sh, post_sh], tick_labels=["Pre-tACS", "Post-tACS"])
    ax.set_title("Shannon Entropy")
    ax.set_ylabel("Entropy (nats)")
    ax.set_xlabel("Session")

    # Sample Entropy
    ax = axes[1]
    ax.boxplot([pre_sa, post_sa], tick_labels=["Pre-tACS", "Post-tACS"])
    ax.set_title("Sample Entropy")
    ax.set_ylabel("Sample Entropy")
    ax.set_xlabel("Session")

    plt.tight_layout()
    out_path = os.path.join(BASE_DIR, "entropy_results.png")
    plt.savefig(out_path, dpi=150)
    print(f"\nPlot saved: {out_path}")
    plt.show()


def print_summary(pre_sh, post_sh, pre_sa, post_sa):
    print("\n" + "=" * 50)
    print("RESULTS SUMMARY")
    print("=" * 50)
    print(f"Trials — Pre: {len(pre_sh)}, Post: {len(post_sh)}")
    print(f"\nShannon Entropy")
    print(f"  Pre:  mean={np.mean(pre_sh):.4f}  std={np.std(pre_sh):.4f}")
    print(f"  Post: mean={np.mean(post_sh):.4f}  std={np.std(post_sh):.4f}")
    print(f"  Delta (post - pre): {np.mean(post_sh) - np.mean(pre_sh):.4f}")
    print(f"\nSample Entropy")
    print(f"  Pre:  mean={np.mean(pre_sa):.4f}  std={np.std(pre_sa):.4f}")
    print(f"  Post: mean={np.mean(post_sa):.4f}  std={np.std(post_sa):.4f}")
    print(f"  Delta (post - pre): {np.mean(post_sa) - np.mean(pre_sa):.4f}")
    print("=" * 50)


# MAIN
if __name__ == "__main__":

    # active group processing.
    active_delta_sh, active_delta_sa = [], []
    for subj in SUBJECTS_ACTIVE:
        print(f"\n--- Active Subject {subj['id']} ---")
        pre_sh, pre_sa = process_session(subj["pre"])
        post_sh, post_sa = process_session(subj["post"])
        active_delta_sh.append(np.mean(post_sh) - np.mean(pre_sh))
        active_delta_sa.append(np.mean(post_sa) - np.mean(pre_sa))

    # sham group processing
    sham_delta_sh, sham_delta_sa = [], []
    for subj in SUBJECTS_SHAM:
        print(f"\n--- Sham Subject {subj['id']} ---")
        pre_sh, pre_sa = process_session(subj["pre"])
        post_sh, post_sa = process_session(subj["post"])
        sham_delta_sh.append(np.mean(post_sh) - np.mean(pre_sh))
        sham_delta_sa.append(np.mean(post_sa) - np.mean(pre_sa))

    # Print out the results
    print("\n" + "=" * 50)
    print("DELTA ENTROPY SUMMARY (post - pre)")
    print("=" * 50)
    print(f"Active — Shannon: {active_delta_sh}, mean={np.mean(active_delta_sh):.4f}")
    print(f"Sham   — Shannon: {sham_delta_sh}, mean={np.mean(sham_delta_sh):.4f}")
    print(f"Active — SampEn:  {active_delta_sa}, mean={np.mean(active_delta_sa):.4f}")
    print(f"Sham   — SampEn:  {sham_delta_sa}, mean={np.mean(sham_delta_sa):.4f}")

    # Visualisation
    # Visualisation
    fig, axes = plt.subplots(1, 2, figsize=(10, 5))
    fig.suptitle("Δ EEG Entropy (post - pre tACS): Active vs Sham", fontsize=13)

    active_ids = [s["id"] for s in SUBJECTS_ACTIVE]
    sham_ids = [s["id"] for s in SUBJECTS_SHAM]

    for ax, title, active_vals, sham_vals in zip(
            axes,
            ["Shannon Entropy", "Sample Entropy"],
            [active_delta_sh, active_delta_sa],
            [sham_delta_sh, sham_delta_sa]
    ):
        # mean bars
        ax.bar(["Active tACS", "Sham"],
               [np.mean(active_vals), np.mean(sham_vals)],
               color=["#ff6f61", "#aebdee"],
               alpha=0.5,
               width=0.5)

        # individual dots - active
        for i, (val, sid) in enumerate(zip(active_vals, active_ids)):
            ax.scatter(0, val, color="black", zorder=5, s=60)
            ax.annotate(sid, (0, val), textcoords="offset points",
                        xytext=(10, 0), fontsize=8)

        # individual dots - sham
        for i, (val, sid) in enumerate(zip(sham_vals, sham_ids)):
            ax.scatter(1, val, color="black", zorder=5, s=60)
            ax.annotate(sid, (1, val), textcoords="offset points",
                        xytext=(10, 0), fontsize=8)

        ax.set_title(title)
        ax.set_ylabel("Δ Entropy (post - pre)")
        ax.axhline(0, color='black', linewidth=0.8, linestyle='--')
        ax.set_ylim(-0.05, 0.03)

    plt.tight_layout()
    plt.savefig(os.path.join(BASE_DIR, "delta_entropy_results.png"), dpi=150)
    plt.show()