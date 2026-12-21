"""COG-BCI (2021 competition preparation), target without labels: [random LGC] + RCT + [UDN] + MDM, by person.

Leave-one-subject-out with one alignment domain per session.

Folds are by person: all sessions of the target person leave the sources. Each session of the target is re-centred on
its own, without labels (``domain_ids`` = person x session); the other sessions of the target never enter that fit. MDM
is fitted on the labelled sources. Only the evaluator holds the target labels.

No physical continuity between the exported epochs is assumed, so symmetric LGC is not offered: random LGC draws its
neighbours inside the same block (file), one call per block with a seed derived from (person, session, block, seed).

The panel (``--configs``): MDM without domain adaptation (reference), RCT + MDM, random LGC + RCT + MDM and random LGC
+ RCT + UDN + MDM, with seeds 42/43/44 (``RCT+UDN+MDM`` is also available, as a configuration of general use without
a reference run in this release). The summary averages metrics over seeds within each session, then over the
sessions of each person, and reports mean and sample SD across persons. The default cohort (15 persons, sessions 1-2,
29 sessions) is the reference sensitivity cohort; ``--persons`` / ``--exclude`` select others, which do
not inherit its figures. Data: see ``_cogbci_data.py``. This preparation differs from the authors' raw recordings; the
example does not reproduce any other preprocessing.

    python examples/cogbci_rct_mdm_unlabelled_target.py --data /path/to/competition2021_zenodo5055046
    python examples/cogbci_rct_mdm_unlabelled_target.py --data ... --configs RCT+MDM LGC-rand+RCT+UDN+MDM --out res/
    python examples/cogbci_rct_mdm_unlabelled_target.py --data ... --exclude            # all 30 sessions
"""
import argparse

from _cogbci_data import SENSITIVITY_EXCLUDED, PERSONS, load_dataset, segment_seed, sessions
from _recipes import UNLABELLED_CONFIGS, add_panel_arguments, finish, run_panel

COG_CONFIGS = {k: UNLABELLED_CONFIGS[k] for k in
               ("MDM", "RCT+MDM", "RCT+UDN+MDM", "LGC-rand+RCT+MDM", "LGC-rand+RCT+UDN+MDM")}
DEFAULT = ["MDM", "RCT+MDM", "LGC-rand+RCT+MDM", "LGC-rand+RCT+UDN+MDM"]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data", required=True, help="folder with the competition archives P01.zip ... P15.zip")
    ap.add_argument("--persons", nargs="+", default=PERSONS, help="persons to include (default: sub-01 ... sub-15)")
    ap.add_argument("--exclude", nargs="*", default=list(SENSITIVITY_EXCLUDED),
                    help="sessions left out, as sub-XX/ses-SY (default: sub-13/ses-S2; give none to keep all)")
    ap.add_argument("--targets", nargs="+", help="target persons, e.g. sub-01 (default: all; the others stay sources)")
    add_panel_arguments(ap, COG_CONFIGS)
    ap.set_defaults(configs=DEFAULT)
    a = ap.parse_args()

    data = load_dataset(a.data, sessions(a.persons, exclude=tuple(a.exclude)))
    configs = {k: COG_CONFIGS[k] for k in a.configs}
    pred = run_panel("unlabelled", configs, data, half_window=a.half_window, seeds=a.seeds, targets=a.targets,
                     fit_order="sources_then_target", segment_seed=segment_seed)
    finish(pred, a.out)


if __name__ == "__main__":
    main()
