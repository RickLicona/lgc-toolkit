"""Team Metrics, target without labels: [LGC] + RCT + [UDN] + MDM, leave-one-subject-out.

Data access: the target's covariances enter the unsupervised re-centring (RCT) without labels; MDM is fitted on the
labelled sources only; the evaluator alone holds the target labels and scores the predictions. Symmetric and random LGC
use neighbouring windows of the same recorded block, future ones included: results are offline.

Two evaluations (``--evaluation``):

- ``all-windows`` (default): every target window is re-centred and predicted;
- ``adaptation-test``: the target centre is learnt, without labels, from the adaptation blocks (default 1-6) and
  applied to the remaining test blocks (7-8), which enter no fit; the adaptation labels never reach the pipeline.

The panel (``--configs``, default all): MDM without domain adaptation (reference, sources only) and RCT + MDM without
LGC, with symmetric LGC and with random LGC (one run per ``--seeds``), each without and with UDN (RCT -> UDN -> MDM).
The summary averages metrics over seeds, then reports mean and sample SD across subjects. ``--target-lgc-scope
subject`` (default) applies random LGC to the whole target subject, as in the reference runs.

    python examples/team_metrics_rct_mdm_unlabelled_target.py --data /path/to/team_metrics.csv
    python examples/team_metrics_rct_mdm_unlabelled_target.py --data ... --configs RCT+MDM LGC-rand+RCT+UDN+MDM
    python examples/team_metrics_rct_mdm_unlabelled_target.py --data ... --evaluation adaptation-test --out results/
"""
import argparse

import numpy as np

from _recipes import UNLABELLED_CONFIGS, add_panel_arguments, finish, run_panel
from _team_metrics_preprocessing import BANDS, features, load


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data", required=True, help="Team Metrics CSV (private dataset)")
    ap.add_argument("--band", choices=list(BANDS), default="alpha")
    ap.add_argument("--window-sec", type=float, default=4.0, help="window length in seconds (validated: 4)")
    ap.add_argument("--step-sec", type=float, default=2.0, help="window step in seconds (validated: 2, i.e. 50%% overlap)")
    ap.add_argument("--evaluation", choices=["all-windows", "adaptation-test"], default="all-windows")
    ap.add_argument("--adaptation-blocks", nargs="+", type=int, default=[1, 2, 3, 4, 5, 6],
                    help="adaptation-test: recorded blocks of the target used (unlabelled) for its centre")
    ap.add_argument("--target-lgc-scope", choices=["subject", "partition"], default="subject",
                    help="adaptation-test: random LGC of the target over the whole subject or per part")
    ap.add_argument("--targets", nargs="+", type=int, help="target subject numbers (default: all)")
    add_panel_arguments(ap, UNLABELLED_CONFIGS)
    a = ap.parse_args()

    covs, meta = features(load(a.data), a.band, window_sec=a.window_sec, step_sec=a.step_sec)
    data = dict(covs=covs, subj=meta["subject"].to_numpy(), seg=meta["block"].to_numpy(),
                pos=meta["window_in_block"].to_numpy(), y=meta["y"].to_numpy(),
                ids=(meta["subject"] + "|" + meta["window_id"]).to_numpy())
    route = "unlabelled"
    if a.evaluation == "adaptation-test":                          # partition from acquisition metadata only
        route = "adaptation-test"
        data["partition"] = np.where(np.isin(data["seg"], a.adaptation_blocks), "calibration", "test")
    targets = None if a.targets is None else [f"subject_{t:02d}" for t in a.targets]
    configs = {k: UNLABELLED_CONFIGS[k] for k in a.configs}
    pred = run_panel(route, configs, data, half_window=a.half_window, seeds=a.seeds, targets=targets,
                     target_scope=a.target_lgc_scope)
    finish(pred, a.out)


if __name__ == "__main__":
    main()
