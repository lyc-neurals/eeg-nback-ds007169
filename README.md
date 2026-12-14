# EEG during an n-back task

I started this project to see whether I could decode working memory load from
EEG using [OpenNeuro ds007169](https://doi.org/10.18112/openneuro.ds007169.v1.0.5).
When I checked the event files, I found that all 18 participants had done
the task in the same order, from 1-back to 4-back, with just one block of
100 trials at each level.

For any given participant, holding out the 3-back block for testing would
leave me with no 3-back trials to train on. I could split each block into
training and test windows, but then a classifier could use electrode drift
or other changes over time to tell the blocks apart.

That's why I decided against training a four-class decoder. I focused on
how spectral power and event-related potentials (ERPs) varied across blocks
within a recording.

![Frontal-midline theta and posterior alpha power across the four blocks in sub-001](examples/sub001_roi_bandpower.png)

*Each dot represents a 4 s window from `sub-001`. Median relative posterior
alpha power fell from 14.8% in the first block to 8.9% in the last.
The fixed order makes it hard to separate the effects of difficulty and time
on task.*

## Why I used the original XDF recordings

When I compared the EEG samples for `sub-001`, the numbers stored in the
BrainVision binary were about 10⁷ times the corresponding values in the XDF
file. The [conversion script](https://github.com/LMBooth/QT-nback_study/blob/11e44a47b1f0bdc099e3d20b829969118b1f50af/conversion_package/scripts/convert_xdf_to_bids_eeg.py#L96-L111)
passed EEG values in microvolts directly to MNE, which expects volts.
That accounts for a factor of 10⁶. The BrainVision header specifies
0.1 µV per count, which accounts for the remaining factor of ten.

I wrote to one of the dataset authors, who confirmed on 9 September 2026
that the export had skipped the conversion from microvolts to volts.

The pipeline reads EEG from XDF, checks the channel units, subtracts each
channel's median and multiplies by `1e-6` to get volts. It stops if the
XDF units differ from `microvolts`. If you also supply the BrainVision
files, you can inspect the comparison in `unit_validation.csv`.

## Running the analysis

I used Python 3.12.13, MNE 1.12.1 and pyxdf 1.17.5 for the original analysis.
From the repository root, create a virtual environment with Python 3.11 or 3.12.

```bash
python -m venv .venv
```

Activate it with `.\.venv\Scripts\Activate.ps1` in Windows PowerShell or
`source .venv/bin/activate` on macOS or Linux. Then install the dependencies.

```bash
python -m pip install -r requirements.txt
```

Follow the [data guide](data/README.md) to download the XDF recording and
the matching BIDS event and channel tables from [version 1.0.5](https://openneuro.org/datasets/ds007169/versions/1.0.5).
Then run the analysis for `sub-001`.

```bash
python scripts/run_subject.py --subject sub-001 --data-root data/ds007169
```

The results go to `results/sub-001/`. With the [default settings](config/default.yaml),
I get 400 formal trials, one flagged channel (F7) and 36, 31, 37 and 33
retained spectral windows across the four blocks. Start with
`analysis_summary.json` for the counts and `spectral_summary.csv` for the
block medians and quartiles.

Change `--subject` for another participant. Use `--output-root` to keep runs
separate and `--no-figures` to skip plotting. If you change frequency bands
with `--config`, the ROI plot titles still show the default bands.

For an interactive walkthrough, install JupyterLab and IPython with
`python -m pip install jupyterlab ipython` and open the
[demo notebook](notebooks/sub001_demo.ipynb) from within the repository.
If the kernel starts elsewhere, set `EEG_PIPELINE_ROOT` to the repository root.

The [example figures](examples/) come from my original `sub-001` notebook.
The demo and [command-line script](scripts/run_subject.py) now share the
same [analysis code](src/eeg_pipeline/).

## Checking the behavioural labels

For `sub-001`, the `response_accuracy` column gives 62% accuracy in 2-back.
But the participant pressed the key on just 4 of 19 trials marked as targets
and 23 of 81 marked as non-targets. That works out to a balanced accuracy
of 46.3%.

I checked `matched` against `key_press` across all 18 participants. In both
1-back and 2-back, everyone had a balanced accuracy below 50% and a negative
d′ after log-linear correction.

I wondered whether the labels might be one trial out of step. Within each
block, I compared the same 99 labels (trials 2–100) with responses from
trials 2–100 and then from trials 1–99.

| Block | Participants with higher balanced accuracy using the previous response |
| --- | ---: |
| 1-back | 18/18 |
| 2-back | 18/18 |
| 3-back | 14/18 |
| 4-back | 2/18 |

I couldn't verify the true targets from the event files, so I kept the
original pairings. The scores in `behaviour_by_level.csv` and the behaviour
plot tell us how closely responses agree with the recorded labels. I wouldn't
use them to assess memory performance.

<details>
<summary>Repeat this check with the 18 event tables</summary>

Run this from the repository root with all 18 event tables under
`data/ds007169/`. This check uses only the TSV files.

```python
from pathlib import Path
import sys

import pandas as pd

sys.path.insert(0, str(Path("src").resolve()))
from eeg_pipeline.behavior import behaviour_row, formal_trials

files = sorted(Path("data/ds007169").glob("sub-*/eeg/*_task-nback_events.tsv"))
if len(files) != 18:
    raise ValueError(f"Expected 18 event tables, found {len(files)}")

rows = []
for path in files:
    trials = formal_trials(pd.read_csv(path, sep="\t")).sort_values("onset")
    levels = trials["level"]
    if levels[levels.ne(levels.shift())].tolist() != [1, 2, 3, 4]:
        raise ValueError(f"Unexpected block order in {path}")
    for level, block in trials.groupby("level"):
        if len(block) != 100:
            raise ValueError(f"Unexpected trial count in {path} at level {level}")
        full = behaviour_row(block)
        same = block.iloc[1:].copy()
        previous = same.assign(key_press_bool=block["key_press_bool"].to_numpy()[:-1])
        rows.append({
            "level": level,
            "balanced_accuracy_below_half": full["balanced_accuracy"] < 0.5,
            "negative_d_prime": full["d_prime"] < 0,
            "higher_with_previous": (
                behaviour_row(previous)["balanced_accuracy"]
                > behaviour_row(same)["balanced_accuracy"]
            ),
        })

print(pd.DataFrame(rows).groupby("level").sum().to_string())
```

</details>

## EEG processing

After [filtering](src/eeg_pipeline/preprocessing.py) the 19 EEG channels
at 0.5–40 Hz (FIR), I calculated each channel's 1st-to-99th percentile
amplitude range. I excluded channels with a robust z-score above 4 from the
average reference, then interpolated them using spherical splines.

**Spectral power.** I used non-overlapping 4 s windows and estimated power
with Welch's method (2 s Hamming segments, 50% overlap). Each channel's
band power was divided by its 1–40 Hz power before averaging across Fz and
Cz for theta (4–7 Hz) and P3, Pz, P4, O1 and O2 for alpha (8–13 Hz).
I excluded windows with more than five reported dropped samples or a
peak-to-peak amplitude above 600 µV in any channel.

**ERPs.** The [task code](https://github.com/LMBooth/QT-nback_study/blob/2cced0b5f50366e95a66774a5d7e817d88814bef/n-back/mainExperiment.py#L141-L186)
sends the marker when the letter disappears, so I estimated onset by
subtracting 1 s from the marker time. Epochs run from −0.2 to 1.0 s, with
the 200 ms before onset as baseline. I excluded epochs with more than
three reported dropped samples in the 1.2 s before the marker or a
peak-to-peak amplitude above 400 µV in any channel.

**Timing limitation.** The [ERP code](src/eeg_pipeline/erp.py) uses the
nominal sampling rate of 250 Hz to locate each onset. In `sub-002`, the
selected samples were 40–161 ms late relative to the estimated onsets on
the de-jittered XDF time axis. The discrepancy grew across blocks, so I'd
avoid comparing ERP peak latencies until the alignment is corrected. The
dataset also lacks photodiode measurements of the actual display onset.

---

Yuchen Liang · [MIT license](LICENSE) · [Dataset and citation](https://doi.org/10.18112/openneuro.ds007169.v1.0.5)

