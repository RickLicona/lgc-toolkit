"""COG-BCI, 2021 competition preparation: reading and covariances (not part of the package API).

Data: the pBCI competition 2021 release of COG-BCI prepared by the dataset authors (Zenodo record 5055046, version 2,
CC BY-SA 4.0; https://doi.org/10.5281/zenodo.5055046), downloaded by you: keep the archives ``P01.zip`` ...
``P15.zip`` in one folder. Nothing of it is redistributed here. The files are read inside the archives.

One EEGLAB set per person, session and condition: 149 epochs of 2 s at 250 Hz, 61 channels, average reference as
exported. Conditions: MATBeasy (class 0) and MATBdiff (class 1); other conditions and session 3 are not used. The 31
channels of the Team Metrics montage without Cz are selected BY NAME; no new reference is applied.

Per epoch (epochs are never concatenated; no physical continuity between epochs is assumed): zero-phase Butterworth
band-pass of order 4, 8-13 Hz at 250 Hz (no resampling), then Ledoit-Wolf covariances. Each file is one recorded
segment (block); its identifier is unique per person across sessions (session 1: blocks 1-2, session 2: blocks 3-4).
Domains = person x session. Labels come from the file name and every epoch's event type must agree with it; they are
attached after the covariances and only the evaluator uses them.
"""
import hashlib
import io
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.io

from lgctk.preprocessing import bandpass, lw_covariances

TM31 = ["Fp1", "AF3", "F7", "F3", "FC1", "FC5", "T7", "C3", "CP1", "CP5", "P7", "P3", "Pz", "PO3", "O1", "Oz", "O2",
        "PO4", "P4", "P8", "CP6", "CP2", "C4", "T8", "FC6", "FC2", "F4", "F8", "AF4", "Fp2", "Fz"]
FILES = {"MATBeasy": 0, "MATBdiff": 1}
FS, BAND, N_EPOCHS, EPOCH_SAMPLES, N_CHANNELS = 250, (8, 13), 149, 500, 61
UNIT_RANGE_UV = (0.1, 1000.0)          # loose sanity bound on the median |x| per file, in microvolts
PERSONS = [f"sub-{p:02d}" for p in range(1, 16)]
# Reference sensitivity cohort: 15 persons, sessions 1-2, without sub-13/ses-S2 (left out there to pair
# the sessions with another preparation, not because of its quality): 29 sessions.
SENSITIVITY_EXCLUDED = ("sub-13/ses-S2",)


def sessions(persons=PERSONS, session_numbers=(1, 2), exclude=SENSITIVITY_EXCLUDED):
    return [f"{p}/ses-S{s}" for p in persons for s in session_numbers if f"{p}/ses-S{s}" not in exclude]


def member(person, session, cond):
    p, s = int(person[4:]), int(session[-1])
    return f"P{p:02d}.zip", f"P{p:02d}/S{s}/eeg/alldata_sbj{p:02d}_sess{s}_{cond}.set"


def read_set(folder, person, session, cond):
    zname, inner = member(person, session, cond)
    with zipfile.ZipFile(Path(folder) / zname) as z:
        raw = z.read(inner)
    return scipy.io.loadmat(io.BytesIO(raw), squeeze_me=True, struct_as_record=False)


def epochs(m, where):
    """Checked epochs of one set, TM31 by name: (149, 31, 500) float64."""
    d = np.asarray(m["data"])
    chans = [c.labels for c in np.atleast_1d(m["chanlocs"])]
    if len(set(chans)) != len(chans) or len(chans) != N_CHANNELS:
        raise SystemExit(f"{where}: {len(chans)} channels or repeated channel names")
    if d.shape != (N_CHANNELS, EPOCH_SAMPLES, N_EPOCHS) or float(m["srate"]) != FS or str(m["ref"]) != "average":
        raise SystemExit(f"{where}: shape {d.shape}, srate {m['srate']}, ref {m['ref']}")
    if not np.all(np.isfinite(d)):
        raise SystemExit(f"{where}: non-finite values")
    missing = [c for c in TM31 if c not in chans]
    if missing:
        raise SystemExit(f"{where}: missing channels {missing}")
    med = float(np.median(np.abs(d)))
    if not UNIT_RANGE_UV[0] <= med <= UNIT_RANGE_UV[1]:
        raise SystemExit(f"{where}: median |x| = {med:.3g}, outside the declared microvolt range {UNIT_RANGE_UV}")
    return np.transpose(d[[chans.index(c) for c in TM31]].astype(np.float64), (2, 0, 1))


def block_id(session, cond):
    """Block identifier unique per person across sessions: session 1 -> 1/2, session 2 -> 3/4 (file order)."""
    return 2 * (int(session[-1]) - 1) + 1 + sorted(FILES).index(cond)


def segment_seed(person, block, seed):
    """Seed of random LGC for one block, derived from (person, session, block, seed) with SHA-256: it does not depend
    on the order of execution. Used with one random LGC call per block."""
    session = f"S{(int(block) + 1) // 2}"
    h = hashlib.sha256(f"{person}|{session}|{int(block)}|{seed}".encode()).digest()
    return int.from_bytes(h[:8], "big") % (2 ** 63)


def load_dataset(folder, session_keys, band=BAND, log=print):
    """Covariances, metadata and labels of the given sessions ("sub-XX/ses-SY"), in that order."""
    covs, rows, y = [], [], []
    for key in session_keys:
        person, ses = key.split("/")
        session = ses.replace("ses-", "")
        for cond in sorted(FILES):
            m = read_set(folder, person, session, cond)
            x = epochs(m, f"{key}/{cond}")
            xf = bandpass(x, band[0], band[1], fs=FS, axis=-1).astype(np.float32)     # per epoch, never across
            covs.append(lw_covariances(xf))
            records = np.atleast_1d(m["epoch"])                    # one record per epoch, each of the file's type
            if not len(records) == N_EPOCHS == len(x):
                raise SystemExit(f"{key}/{cond}: {len(records)} epoch records for {len(x)} epochs "
                                 f"(expected {N_EPOCHS})")
            types = {str(e.eventtype) for e in records}
            if types != {cond}:
                raise SystemExit(f"{key}/{cond}: event types {sorted(types)} differ from the file name")
            b = block_id(session, cond)
            rows += [(person, session, f"{person}_{session}", b, k, f"{person}|{session}|b{b}|e{k:03d}")
                     for k in range(len(x))]
            y += [FILES[cond]] * len(x)
        log(f"  covariances {key}")
    meta = pd.DataFrame(rows, columns=["person", "session", "domain", "block", "window_index", "window_id"])
    return dict(covs=np.concatenate(covs), subj=meta["person"].to_numpy(), seg=meta["block"].to_numpy(),
                pos=meta["window_index"].to_numpy(), y=np.array(y, dtype=int), ids=meta["window_id"].to_numpy(),
                domains=meta["domain"].to_numpy())
