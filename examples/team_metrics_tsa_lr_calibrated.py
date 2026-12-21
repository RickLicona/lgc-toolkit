"""Team Metrics, labelled calibration: [LGC] + [UDN] + TSA-LR, leave-one-subject-out.

The partition comes from ACQUISITION METADATA, never from labels: recorded blocks 1-6 of the target calibrate (their
labels enter the fit), blocks 7-8 are the test (predicted without labels and scored by the evaluator). The sources are
all other subjects, every block, with labels. Test covariances enter no fitted stage of TSA-LR; with UDN they are only
normalised, matrix by matrix (UDN -> TSA -> LR).

The panel (``--configs``, default all): MDM without domain adaptation (reference, sources only, same test windows) and
TSA-LR without LGC, with symmetric LGC and with random LGC (one run per ``--seeds``), each without and with UDN.

LGC of the sources covers the whole subject. For the target, ``--target-lgc-scope subject`` (default, as in the
reference runs) uses the same whole-subject LGC; ``partition`` applies it separately to the calibration and test parts.
Symmetric LGC gives the same result either way (neighbourhoods never leave a block); random LGC draws differently. LGC
of the test part uses test covariances of the same block: offline preprocessing, not a fit.

    python examples/team_metrics_tsa_lr_calibrated.py --data /path/to/team_metrics.csv
    python examples/team_metrics_tsa_lr_calibrated.py --data ... --configs TSA-LR UDN+TSA-LR --out results/
    python examples/team_metrics_tsa_lr_calibrated.py --data ... --calibration-blocks 1 2 3 4 5 6
"""
import argparse

import numpy as np

from _recipes import CALIBRATED_CONFIGS, add_panel_arguments, finish, run_panel
from _team_metrics_preprocessing import BANDS, features, load


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data", required=True, help="Team Metrics CSV (private dataset)")
    ap.add_argument("--band", choices=list(BANDS), default="alpha")
    ap.add_argument("--window-sec", type=float, default=4.0, help="window length in seconds (validated: 4)")
    ap.add_argument("--step-sec", type=float, default=2.0, help="window step in seconds (validated: 2, i.e. 50%% overlap)")
    ap.add_argument("--calibration-blocks", nargs="+", type=int, default=[1, 2, 3, 4, 5, 6],
                    help="recorded blocks of the target used for calibration; the others are the test")
    ap.add_argument("--target-lgc-scope", choices=["subject", "partition"], default="subject")
    ap.add_argument("--targets", nargs="+", type=int)
    add_panel_arguments(ap, CALIBRATED_CONFIGS)
    a = ap.parse_args()

    covs, meta = features(load(a.data), a.band, window_sec=a.window_sec, step_sec=a.step_sec)
    seg = meta["block"].to_numpy()
    data = dict(covs=covs, subj=meta["subject"].to_numpy(), seg=seg, pos=meta["window_in_block"].to_numpy(),
                y=meta["y"].to_numpy(), ids=meta["window_id"].to_numpy(),
                partition=np.where(np.isin(seg, a.calibration_blocks), "calibration", "test"))   # metadata only
    targets = None if a.targets is None else [f"subject_{t:02d}" for t in a.targets]
    configs = {k: CALIBRATED_CONFIGS[k] for k in a.configs}
    pred = run_panel("calibrated", configs, data, half_window=a.half_window, seeds=a.seeds, targets=targets,
                     target_scope=a.target_lgc_scope)
    finish(pred, a.out)


if __name__ == "__main__":
    main()
