# Timing Priority Label Verification for Gradient Estimation in Data Streams

This repository contains the experiment code for *Timing Priority Label
Verification for Gradient Estimation in Data Streams*. The experiments compare
early and delayed dispatch of priority checks when routine verification may
return labels after an online update deadline.

## Repository structure

| Path | Contents |
| --- | --- |
| `datasets/` | Four input CSVs and data credits. |
| `experiments/common/` | Data loading, preprocessing, and chronological windows. |
| `experiments/fixed_list/` and `experiments/capacity/` | Randomized fixed-list replay and enumeration of completion-capacity conditions. |
| `experiments/frozen_reference/` | Replay with a fixed reference model. |
| `experiments/queue/` | Priority-service clock, queue replay, and paired summaries. |
| `experiments/sensitivity/` | Cancellation and service-time comparisons, forecast sensitivity, and related summaries. |
| `experiments/extensions/` | Estimator and classifier comparisons, score ablations, and switching-service experiments. |

## Environment

Use Python 3.11 with NumPy 1.26.4 and SciPy 1.14.1. From the repository root,
create an environment and install the dependencies.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install numpy==1.26.4 scipy==1.14.1
```

On Windows, activate the environment with `.venv\Scripts\Activate.ps1`
in PowerShell. The full command sequence below uses Bash.

## Datasets

All four input CSVs are included in `datasets/`. Bank Marketing, Bike Sharing,
and Appliances Energy Prediction are unmodified UCI files under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
To replace a local copy, use the matching file and keep its original name,
row order, and header. The included `Spam.csv` is the experiment input. See the
[dataset credits](datasets/README.md) for its benchmark reference. Set `VERIFICATION_DATA_DIR` to use
a different directory containing the input files.

| CSV file | Source and selection | Rows |
| --- | --- | ---: |
| `bank-additional-full.csv` | [UCI Bank Marketing](https://doi.org/10.24432/C5K306). Use the full CSV inside the nested `bank-additional.zip`. | 41,188 |
| `hour.csv` | [UCI Bike Sharing](https://doi.org/10.24432/C5W894). Use the hourly file. | 17,379 |
| `energydata_complete.csv` | [UCI Appliances Energy Prediction](https://doi.org/10.24432/C5VC8G). | 19,735 |
| `Spam.csv` | Binary email classification dataset included in the [imbalanced-streams](https://github.com/canoalberto/imbalanced-streams/) benchmark collection. | 9,324 |

## Quick start

Run the ample-service Bike queue with a start budget of six and one seed.
The replay writes a compressed CSV under `experiments/queue/example/results/`.
The second command summarizes the results in that directory.

```bash
python experiments/queue/replay_queue.py --stream bike --fold final --seeds 1 --seed-start 16801 --case ample --budget 6 --output experiments/queue/example/results
python experiments/queue/summarize_queue.py --fold final --input experiments/queue/example/results
```

Run the following commands from the repository root to use the complete paper
settings, including the reported seed ranges.

## Paper experiments

### Queue, fixed-reference, and sensitivity replays

The main queue cancels a priority check when routine verification returns its
label. The no-cancellation comparison writes to a separate results directory.
The `earlier` fold scores complete windows in the first 68% of post-prefix
observations. The `final` fold scores the remaining complete windows and
replays the earlier windows to carry forward model and policy state.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p experiments/sensitivity/results experiments/extensions/results

for stream in bank bike energy; do
    for fold in earlier final; do
        if [ "$fold" = earlier ]; then
            seeds=8
            queue_seed=16701
            frozen_seed=16501
        else
            seeds=12
            queue_seed=16801
            frozen_seed=16601
        fi
        python experiments/queue/replay_queue.py --stream "$stream" --fold "$fold" --seeds "$seeds" --seed-start "$queue_seed"
        python experiments/frozen_reference/run.py --stream "$stream" --fold "$fold" --seeds "$seeds" --seed-start "$frozen_seed"
        python experiments/frozen_reference/run.py --stream "$stream" --fold "$fold" --seeds "$seeds" --seed-start "$frozen_seed" --estimator observed --scenario ample medium tight
    done
    python experiments/queue/replay_queue.py --stream "$stream" --fold final --seeds 12 --seed-start 16801 --case ample medium tight --budget 6 --no-cancel --output experiments/no_cancellation/results
    python experiments/sensitivity/replay_sensitivity.py "$stream"
    python experiments/sensitivity/replay_sensitivity.py "$stream" --bridge
done

python experiments/queue/summarize_queue.py
python experiments/queue/summarize_queue.py --fold earlier --name earlier_summary
python experiments/frozen_reference/summarize.py
python experiments/frozen_reference/summarize.py --fold earlier --prefix earlier_summary
python experiments/sensitivity/forecast_check.py
```

### Randomized fixed lists

The `stress` fold evaluates up to 30 complete windows within the earlier period
after skipping its first two windows.

```bash
for stream in bank bike energy; do
    python experiments/fixed_list/run.py --stream "$stream" --fold earlier --seeds 16 --seed-start 16201 --output experiments/fixed_earlier/results
    python experiments/fixed_list/run.py --stream "$stream" --fold final --seeds 12 --seed-start 16401 --output experiments/fixed_final/results
done

for stream in bank bike; do
    for slack in 1 0.666666667 0.333333334; do
        python experiments/fixed_list/run.py --stream "$stream" --seeds 8 --seed-start 16301 --fold stress --output experiments/fixed_stress/results --slack "$slack"
    done
    for rule in flat feature reversed; do
        python experiments/fixed_list/run.py --stream "$stream" --seeds 8 --seed-start 16301 --fold stress --output experiments/fixed_stress/results --rule "$rule"
    done
    for budget in 4 8; do
        python experiments/fixed_list/run.py --stream "$stream" --seeds 8 --seed-start 16301 --fold stress --output experiments/fixed_stress/results --budget "$budget" --proxy 0.80
    done
done

python experiments/summary.py experiments/fixed_earlier/results
python experiments/summary.py experiments/fixed_stress/results
python experiments/summary.py experiments/fixed_final/results
python experiments/sensitivity/summarize_results.py
```

### Estimators, classifiers, and service-time stress experiments

Run these commands after the queue and sensitivity replays.

```bash
for stream in bank bike energy spam; do
    python experiments/extensions/replay.py "$stream"
done
for stream in bank bike energy; do
    python experiments/extensions/stress.py "$stream"
done
python experiments/extensions/summarize.py

python experiments/capacity/verify.py
python experiments/sensitivity/check_capacity.py
python experiments/extensions/validate.py
```

### Result files

| Comparison | Result location |
| --- | --- |
| Main queue, prediction loss, and history-rule decisions | `experiments/queue/results/summary.csv` and the window-level CSVs in the same directory |
| Workload with cancellation disabled | `experiments/no_cancellation/results/` |
| Fixed-reference replay | `experiments/frozen_reference/results/` |
| Randomized lists | `experiments/fixed_final/results/`, `experiments/fixed_earlier/results/`, and `experiments/fixed_stress/results/` |
| Label composition, fixed-list to queue comparison, and forecast sensitivity | `experiments/sensitivity/results/` |
| Weighting, classifier comparisons, ablations, and service-time stress | `experiments/extensions/results/` |

Positive relative MSE reductions favor waiting over the corresponding early
policy. Queue intervals use paired time blocks. The 48-seed comparisons
resample paired seed trajectories at fixed case sequences.

## Citation and license

If you use the experiment code, please cite *Timing Priority Label
Verification for Gradient Estimation in Data Streams*. The code is available
under the [MIT License](LICENSE). Refer to the dataset providers for data
credits and terms.
