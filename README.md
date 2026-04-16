# EEG Entropy Analysis — tACS-BCI Study

**ECE 374N Neural Engineering, UT Austin**

Analyzes EEG signal complexity changes induced by transcranial alternating current stimulation (tACS) using entropy-based metrics on inter-trial baseline windows.

## Hypothesis
Active tACS at individualized theta frequency will increase EEG signal complexity (entropy) in post-stimulation baselines compared to pre-stimulation, reflecting neural state transitions predicted by Dynamic Network Biomarker (DNB) theory.

## Method
- **Preprocessing**: 1–50 Hz bandpass + 60 Hz notch filter
- **Epochs**: 1500 ms inter-trial baseline windows (pre-stimulus fixation)
- **Channels**: Fz, FCz (frontal midline — maximal FMT)
- **Metrics**: Shannon entropy + Sample entropy
- **Comparison**: Pre-tACS vs. Post-tACS sessions

## Data Structure (not included)
```
Data/
├── ses-S001N2pre/eeg/    ← N-back pre-tACS (.xdf files)
└── ses-S001N2post/eeg/   ← N-back post-tACS (.xdf files)
```

## Usage
```bash
pip install -r requirements.txt
python main.py
```

## Output
- Console summary: mean Shannon/Sample entropy pre vs. post, delta
- `entropy_results.png`: boxplot comparison

## References
- Tian et al. (2017) — DNB theory and EEG entropy
- Chen et al. (2012) — Sample entropy in EEG
- Zeng et al. (2022) — tACS and working memory
