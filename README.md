# What Do Robot Failure Detectors Learn?

**From Task Difficulty and Scene Differences to Multimodal Information**

Guan-Chen Lin, Pin-Yen Chiu, Cheng-en Tsai · [Report (PDF)](report/report.pdf) · [Poster (PDF)](poster/poster.pdf) · [All result tables](results/README.md)

Failure detectors for robot policies report high scores, but a high score does not show whether a detector understands
the current attempt or benefits from shortcuts. We keep the detectors fixed and control three shortcuts one after another.
Then we ask whether vision fills the gap that remains.

![Overview of the study](results/figures/overview.png)

| Question | Finding |
|---|---|
| **RQ1** Task difficulty | A lookup table that never observes the robot comes within 3.6 AUROC points of ActProbe in four of five settings. |
| **RQ2** Initial scene | Three detectors lose 7 to 12 points when both attempts start from the same scene. |
| **RQ3** Arm motion | On same-scene pairs with similar motion they lose a further 56 to 62 % of their advantage over chance. |
| **RQ4** Vision | Images alone predict failure, but adding them to action and proprioception brings no measurable gain. |

## Check the results (CPU, about a minute)

```
pip install -r requirements.txt
python reproduce/reproduce_report.py    # recompute the numbers of the report
python reproduce/make_tables.py         # write results/*.csv and results/README.md
python reproduce/make_figures.py        # write results/figures
```

`reproduce_report.py` marks the source of every number it prints:

- `[pairs]`: recomputed from the stored score of every failure–success pair, including the 95 % interval (2,000 resamples
  of the initial scenes within each task).
- `[table]`: read from a result table of the full pipeline in `reproduce/data/`. Recomputing it needs the rollouts or the
  released checkpoints.

The poster gives the gap between ActProbe and the lookup table as a difference of training-seed means, the report as that
of the seed ensemble with an interval, so these values differ slightly (for example −0.2 and +0.3 for π0).

Not covered: the shuffled-label controls other than for gated fusion, and the fusion of two detectors in Appendix D.

## Where to start reading

| File | Content |
|---|---|
| [`reproduce/reproduce_report.py`](reproduce/reproduce_report.py) | AUROC on restricted pairs, confidence intervals, all comparisons |
| [`complementarity/src/comp/rq3_models.py`](complementarity/src/comp/rq3_models.py) | Our LSTM detectors M1–M7 |
| [`complementarity/src/comp/gf.py`](complementarity/src/comp/gf.py) | Gated fusion GF4, GF6 and GF7 |
| [`complementarity/src/comp/rq3_train.py`](complementarity/src/comp/rq3_train.py) | Training and model selection |
| [`complementarity/src/comp/pairs.py`](complementarity/src/comp/pairs.py) | Construction of the same-scene pairs |
| [`complementarity/src/comp/v3_progress.py`](complementarity/src/comp/v3_progress.py) | Arm motion and motion-matched pairs |
| [`audit/src/aprollout/rollout_nominal.py`](audit/src/aprollout/rollout_nominal.py) | Repeated attempts from exactly restored scenes |

## Structure

```
report/            the report
poster/            the poster as presented in the course
results/           result tables and figures of the report
reproduce/         scripts and data that generate results/
audit/             RQ1 and RQ2: rollouts, existing detectors, same-task and same-scene evaluation
complementarity/   RQ3 and RQ4: arm motion, image features, our multimodal detectors
docs/plan/         comparisons and rules fixed before the fusion and vision results (in Chinese)
docs/experiments/  how the external detector ReAP was adapted (in Chinese)
```

<details>
<summary><b>Code behind each result</b></summary>

`A` = `audit/scripts`, `C` = `complementarity/scripts`.

| Report | Code |
|---|---|
| RQ1, Table 1 (lookup table vs. ActProbe) | `A/launch_table1_train.sh`, `A/cv_folds.py`, `A/cv_launch.py`, `A/cv_train.py`, `A/cv_baselines.py`, `A/cv_metrics.py`, `A/cv_bootstrap.py`, `A/review_tables_t1.py` |
| RQ1, Table 2 (SAFE data) | `A/safeown_safe_train.py`, `A/safeown_splits_metrics.py`, `A/v3_safe_by_task.py`; patched SAFE files in `audit/src/safe_patched` |
| Repeated attempts from the same scene | `audit/src/aprollout`: `campaign.sh`, `rollout_nominal.py`; `campaign_pi05.sh`, `rollout_pi05.py` for π0.5 |
| RQ2, Table 3 and Figure 3 (same scene) | `A/rep_pipeline.sh`, `A/rep_probes.sh`, `A/rep_decomp.sh` |
| RQ2, Table 4 (displaced objects) | `audit/src/aprollout/rollout_perturb.py`, `A/perturb_pipeline.sh` |
| RQ3, Table 5 (similar motion) | `C/v3_progress.py` |
| RQ4, images and DINOv3 features | `C/render_frames.py`, `C/extract_features.py` |
| RQ4, detectors M1–M7 and frame swap | `C/rq3_build_dataset.py`, `C/rq3_run.py`, `C/rq3_eval.py`, `C/b1_pairing.py` |
| RQ4, gated fusion | `complementarity/tools/gf_driver.sh`, `C/gf_run.py`, `C/gf_eval.py` |
| RQ4 and Appendix C, training length and data amount | `complementarity/tools/gf_learning_driver.sh`, `C/gf_learning.py`, `C/gf_learning_eval.py` |
| RQ4 and Appendix D, ReAP | `C/v4_reap_*.py` (adapter; the official code is not included) |
| RQ4, π0.5 | `C/p5_*.py` |
| RQ4, lifted object | `C/positive_control.py` |
| Appendix D, fusing two detectors | `C/rescore_folds.py`, `C/rq2_fusion.py` |

File names keep the numbering used during the project: `rq3_*` belongs to RQ4 of the report and `rq2_fusion.py` to
Appendix D. Unit tests: `C/test_pairs.py`, `C/test_pairing.py`, `C/rq3_selftest.py`, `C/gf_tests.py`,
`C/gf_learning_tests.py`, `C/v3_progress_tests.py`; most need the rollout data.

</details>

<details>
<summary><b>Running the full pipeline (Linux, GPU)</b></summary>

Rollouts, model weights, image features and trained detectors are too large for this repository. This is a selection of
the project repository, https://github.com/gclinian/actprobe-revisited; use that one to run everything, because several
evaluation scripts also compare with earlier result tables and refer to plans stored there.

1. Rollouts: `bash audit/src/aprollout/build_env.sh` builds the environment (Python 3.12, LeRobot 0.7.0, PyTorch 2.10.0,
   MuJoCo 3.8.1), then `source audit/env_rollout.sh`. LIBERO task files are read from `audit/third_party/VLA-CF`.
2. Released data: place ActProbe (commit `bcdd52d`) and SAFE (commit `b8e31df`) in `audit/third_party/`, then
   `source audit/env.sh`.
3. RQ3 and RQ4: set `ACTPROBE_AUDIT_ROOT` in `complementarity/local/paths.env`, then `source complementarity/env.sh`.

The docstring of each script lists its commands, inputs and outputs.

</details>

## Acknowledgements and license

We build on the released code and data of [ActProbe](https://github.com/air-embodied-brain/actprobe) and
[SAFE](https://github.com/vla-safe/SAFE). Our code is under the MIT License ([`LICENSE`](LICENSE)); files adapted from other
projects are listed in [`NOTICE.md`](NOTICE.md).
