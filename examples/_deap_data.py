"""DEAP reading, covariances and the stratified calibration/test split shared by the DEAP examples (not part of the
package API).

Input: the authors' preprocessed MATLAB release (``data_preprocessed_matlab``: ``s01.mat`` ... ``s32.mat``; ``data``
40 trials x 40 channels x 8064 samples at 128 Hz, the first 32 channels EEG; ``labels`` 40 x 4 ratings), requested from
the DEAP authors and kept on your machine. Nothing of it is redistributed here.

Per trial (a trial is a recorded segment; the whole 63 s array as released, 3 s pre-trial baseline included):
zero-phase Butterworth band-pass of order 4 (default 15-36 Hz), 4 s windows every 2 s inside the trial, Ledoit-Wolf
covariances. Labels: rating >= 5 is class 1, per task (valence or arousal), constant within a trial.
"""
import math
from pathlib import Path

import numpy as np
import scipy.io

from lgctk.preprocessing import bandpass, lw_covariances, sliding_windows

BAND, FS, WINDOW_SEC, STEP_SEC = (15, 36), 128, 4, 2
N_TRIALS, N_EEG, N_SAMPLES = 40, 32, 8064
TASKS = {"valence": 0, "arousal": 1}
THRESHOLD = 5.0
SPLIT_SEED = 20261012


def subject_files(folder):
    files = sorted(Path(folder).glob("s*.mat"))
    if not files:
        raise SystemExit(f"no s*.mat files in {folder}")
    return files


def domain(path):
    return f"subject_{int(Path(path).stem[1:]):02d}"


def load_subject(path):
    mat = scipy.io.loadmat(str(path))
    X, ratings = np.array(mat["data"])[:, :N_EEG, :], np.array(mat["labels"])
    if X.shape != (N_TRIALS, N_EEG, N_SAMPLES) or ratings.shape != (N_TRIALS, 4):
        raise SystemExit(f"{Path(path).name}: unexpected shapes {X.shape}, {ratings.shape}")
    return X, ratings


def trial_labels(ratings, task):
    return (np.asarray(ratings)[:, TASKS[task]] >= THRESHOLD).astype(int)


def subject_features(X, band=BAND, window_sec=WINDOW_SEC, step_sec=STEP_SEC):
    """Covariances of one subject's windows, with the trial index (segment) and the window position in the trial."""
    win, step = int(round(window_sec * FS)), int(round(step_sec * FS))
    covs, trial, pos = [], [], []
    for t in range(N_TRIALS):
        w, _ = sliding_windows(bandpass(X[t], band[0], band[1], fs=FS, axis=1), win, step)
        covs.append(lw_covariances(w))
        trial += [t] * len(w)
        pos += list(range(len(w)))
    return np.concatenate(covs), np.array(trial), np.array(pos)


def stratified_split(y_trials, split_seed=SPLIT_SEED):
    """Benchmark construction (the scientist's choice), built once and then frozen: per class, ceil(n_c / 4) trials
    to test. Returns the test trials, or None when a class has fewer than two trials (the subject is then not
    evaluable with this design). It uses the per-trial labels of the target, test trials included, OUTSIDE the
    predictive function, which never receives test labels."""
    rng = np.random.default_rng(split_seed)
    test = []
    for c in (0, 1):
        ids = np.sort(np.flatnonzero(np.asarray(y_trials) == c))
        if len(ids) < 2:
            return None
        test += rng.permutation(ids)[:math.ceil(len(ids) / 4)].tolist()
    return np.array(sorted(test), dtype=int)


def load_dataset(folder, task, *, split=False, split_seed=SPLIT_SEED, band=BAND, window_sec=WINDOW_SEC,
                 step_sec=STEP_SEC, log=print):
    """Covariances and metadata of every subject, in file order. With ``split``, subjects whose split is impossible
    are left out (reported) and ``partition`` gives "calibration" or "test" per window, from whole trials."""
    covs, subj, seg, pos, y, partition = [], [], [], [], [], []
    for f in subject_files(folder):
        X, ratings = load_subject(f)
        y_trials = trial_labels(ratings, task)
        test_trials = stratified_split(y_trials, split_seed) if split else None
        if split and test_trials is None:
            log(f"  {f.stem}: left out for {task} (a class has fewer than two trials)")
            continue
        C, tr, ps = subject_features(X, band, window_sec, step_sec)
        covs.append(C)
        subj += [domain(f)] * len(tr)
        seg.append(tr)
        pos.append(ps)
        y.append(y_trials[tr])
        if split:
            partition.append(np.where(np.isin(tr, test_trials), "test", "calibration"))
        log(f"  covariances {f.stem}")
    out = dict(covs=np.concatenate(covs), subj=np.array(subj), seg=np.concatenate(seg), pos=np.concatenate(pos),
               y=np.concatenate(y))
    out["ids"] = np.array([f"{s}|t{t:02d}_w{p:02d}" for s, t, p in zip(out["subj"], out["seg"], out["pos"])])
    if split:
        out["partition"] = np.concatenate(partition)
    return out
