"""DEAP, target without labels: [LGC] + RCT + [UDN] + MDM, leave-one-subject-out.

Data access: the target's covariances enter the unsupervised re-centring (RCT) without labels; MDM is fitted on the
labelled sources only; the evaluator alone holds the target labels. Segments = the trial index of the file. Windows of
every subject enter the fit in file order (``fit_order="as_given"``), as in the reference runs.

Two evaluations (``--evaluation``):

- ``all-trials`` (default): all 40 trials of the target are re-centred and predicted;
- ``adaptation-test``: the target centre is learnt, without labels, from the calibration trials of the frozen
  stratified split (see ``deap_tsa_lr_calibrated.py``; the split uses the target's trial labels as a benchmark
  construction, outside the predictive function) and applied to the held-out test trials, which enter no fit. The
  adaptation labels never reach the pipeline. Random LGC of the target is applied separately to each part
  (``--target-lgc-scope partition``, default). This evaluation runs step by step (``WhiteningRCTMDM`` in
  ``_recipes.py``): sources re-centred by their own whitening, target whitening fitted on the adaptation part, MDM on
  the sources only; in the fit, sources come first and the adaptation part follows.

The panel (``--configs``, default all): MDM without domain adaptation (reference) and RCT + MDM without LGC, with
symmetric LGC and with random LGC (one run per ``--seeds``), each without and with UDN (RCT -> UDN -> MDM). Data: see
``_deap_data.py``.

    python examples/deap_rct_mdm_unlabelled_target.py --data /path/to/data_preprocessed_matlab --task valence
    python examples/deap_rct_mdm_unlabelled_target.py --data ... --task arousal --evaluation adaptation-test
"""
import argparse

from _deap_data import BAND, SPLIT_SEED, TASKS, load_dataset
from _recipes import UNLABELLED_CONFIGS, add_panel_arguments, finish, run_panel


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data", required=True, help="folder with DEAP s01.mat ... s32.mat")
    ap.add_argument("--task", choices=list(TASKS), default="valence")
    ap.add_argument("--band", nargs=2, type=float, default=list(BAND), help="band-pass in Hz (default 15 36)")
    ap.add_argument("--evaluation", choices=["all-trials", "adaptation-test"], default="all-trials")
    ap.add_argument("--split-seed", type=int, default=SPLIT_SEED, help="adaptation-test: seed of the split")
    ap.add_argument("--target-lgc-scope", choices=["subject", "partition"], default="partition")
    ap.add_argument("--window-sec", type=float, default=4.0, help="window length in seconds (validated: 4)")
    ap.add_argument("--step-sec", type=float, default=2.0, help="window step in seconds (validated: 2, i.e. 50%% overlap)")
    ap.add_argument("--targets", nargs="+", type=int, help="target subject numbers (default: all)")
    add_panel_arguments(ap, UNLABELLED_CONFIGS)
    a = ap.parse_args()

    split = a.evaluation == "adaptation-test"
    data = load_dataset(a.data, a.task, split=split, split_seed=a.split_seed, band=tuple(a.band),
                        window_sec=a.window_sec, step_sec=a.step_sec)
    targets = None if a.targets is None else [f"subject_{t:02d}" for t in a.targets]
    configs = {k: UNLABELLED_CONFIGS[k] for k in a.configs}
    pred = run_panel("adaptation-test" if split else "unlabelled", configs, data, half_window=a.half_window,
                     seeds=a.seeds, targets=targets, fit_order="as_given", target_scope=a.target_lgc_scope,
                     adapter="whitening")
    print(f"DEAP {a.task}, {a.evaluation}")
    finish(pred, a.out)


if __name__ == "__main__":
    main()
