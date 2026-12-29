# Third-party notices

Our own code in this repository is released under the MIT License (`LICENSE`). The files listed below derive from
third-party projects and stay under the licenses of those projects. Projects that the code only imports or calls
(for example LIBERO, LeRobot, robosuite, MuJoCo, the policy checkpoints) are not redistributed here and are not
listed; install or download them from their own sources.

## ActProbe — Apache License 2.0

Full license text: `LICENSES/Apache-2.0.txt`.

Source: https://github.com/air-embodied-brain/actprobe, commit `bcdd52d201527100e0c337addfbc7d8be4a38e38`.
Paper: "ActProbe: Action-Space Probe for Early Failure Detection of Generative Robot Policies", arXiv:2606.08508.

- These files contain portions adapted from ActProbe's `scripts/reproduce_table1.py`, `scripts/_table1_core.py` and
  `benchmarks/pi0_libero/code/eval/eval_alpha_sweep.py` (data loading and partition construction, dataset tensors,
  the training recipe, a list of constants). They were modified by us; their docstrings describe the changes.
  - `audit/scripts/cv_common.py`
  - `audit/scripts/cv_train.py`

Other scripts import ActProbe's modules from a separate checkout at run time and do not contain its code.

## SAFE — MIT License

Source: https://github.com/vla-safe/SAFE, commit `b8e31df`. Paper: arXiv:2506.09937.
Copyright (c) 2026 SAFE contributors

- `audit/src/safe_patched/conf.py` — patched copy of `failure_prob/conf/__init__.py`
- `audit/src/safe_patched/train.py` — patched copy of `failure_prob/train.py`

Our changes are marked `# PATCH(actprobe)` in the files.

## LIBERO-CF (VLA-CF) — MIT License

Source: https://github.com/yuffish/VLA-CF, commit `8280a500a01f7f7d45efe202cb416ca362aa8c1a`.
Copyright (c) 2026 LIBERO-CF

- `audit/src/cf_task_map.json` — task file names, instructions and goal predicates derived from the LIBERO-CF task
  definitions.

## Not third-party

`audit/src/vlafd/` and `audit/src/paraphrases_v2.json` come from an earlier project of the same authors and are covered
by `LICENSE`.

---

## MIT License (text; applies to the MIT-licensed files above with the copyright lines given there)

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
