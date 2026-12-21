"""DEAP, labelled calibration with a stratified per-trial split: [LGC] + [UDN] + TSA-LR, leave-one-subject-out.

Decisions that belong to the scientist, made explicit here:

1. Segments = the trial index of the file (acquisition metadata), never computed from labels.
2. The calibration/test split, per subject and task, built ONCE before any evaluation (benchmark construction): per
   class, ceil(n_c / 4) trials go to test, drawn with ``np.random.default_rng(split_seed)``; the rest calibrate.
   Stratifying uses the per-trial labels of the target, test trials included: a declared design decision of the
   benchmark, made outside the predictive function, which never receives test labels. The split is then FROZEN (an
   invariance test must not recompute it when it injects fake labels). ``split_seed`` is not the LGC seed and not the
   TSA fit seed. Subjects with fewer than two trials of a class are left out of the task (reported).
3. LGC scope. Sources: LGC over the whole subject. Target (``--target-lgc-scope partition``, default, as in the
   reference runs): LGC applied SEPARATELY to its calibration trials and to its test trials, so that no neighbourhood
   or random stream mixes calibration with test. LGC of the test part uses test covariances of the same trial:
   offline preprocessing, not a fit.

The panel (``--configs``, default all): MDM without domain adaptation (reference, sources only, same test windows) and
TSA-LR without LGC, with symmetric LGC and with random LGC (one run per ``--seeds``), each without and with UDN
(UDN -> TSA -> LR). Data: see ``_deap_data.py``.

    python examples/deap_tsa_lr_calibrated.py --data /path/to/data_preprocessed_matlab --task valence
    python examples/deap_tsa_lr_calibrated.py --data ... --task arousal --configs TSA-LR LGC-rand+UDN+TSA-LR
"""
import argparse

from _deap_data import BAND, SPLIT_SEED, TASKS, load_dataset
from _recipes import CALIBRATED_CONFIGS, add_panel_arguments, finish, run_panel


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data", required=True, help="folder with DEAP s01.mat ... s32.mat")
    ap.add_argument("--task", choices=list(TASKS), default="valence")
    ap.add_argument("--band", nargs=2, type=float, default=list(BAND), help="band-pass in Hz (default 15 36)")
    ap.add_argument("--split-seed", type=int, default=SPLIT_SEED, help="seed of the calibration/test split")
    ap.add_argument("--window-sec", type=float, default=4.0, help="window length in seconds (validated: 4)")
    ap.add_argument("--step-sec", type=float, default=2.0, help="window step in seconds (validated: 2, i.e. 50%% overlap)")
    ap.add_argument("--target-lgc-scope", choices=["subject", "partition"], default="partition")
    ap.add_argument("--targets", nargs="+", type=int, help="target subject numbers (default: all of the task)")
    add_panel_arguments(ap, CALIBRATED_CONFIGS)
    a = ap.parse_args()

    data = load_dataset(a.data, a.task, split=True, split_seed=a.split_seed, band=tuple(a.band),
                        window_sec=a.window_sec, step_sec=a.step_sec)          # benchmark built once, then frozen
    targets = None if a.targets is None else [f"subject_{t:02d}" for t in a.targets]
    configs = {k: CALIBRATED_CONFIGS[k] for k in a.configs}
    pred = run_panel("calibrated", configs, data, half_window=a.half_window, seeds=a.seeds, targets=targets,
                     target_scope=a.target_lgc_scope)
    print(f"DEAP {a.task}")
    finish(pred, a.out)


if __name__ == "__main__":
    main()
