#!/usr/bin/env python
import argparse
import re
from pathlib import Path

import numpy as np
from scipy.signal import resample_poly

try:
    import mne
except Exception:
    mne = None


STAGE_MAP = {
    "W": 0,
    "S0": 0,
    "SLEEP-S0": 0,

    "1": 1,
    "S1": 1,
    "N1": 1,
    "SLEEP-S1": 1,

    "2": 2,
    "S2": 2,
    "N2": 2,
    "SLEEP-S2": 2,

    "3": 3,
    "S3": 3,
    "N3": 3,
    "SLEEP-S3": 3,

    "4": 3,
    "S4": 3,
    "SLEEP-S4": 3,

    "R": 4,
    "REM": 4,
    "SLEEP-REM": 4,
}

CANON = ["EEG", "EOG", "EMG"]

CHANNELS = {
    "sleepedf": {
        "EEG": [
            "EEG Fpz-Cz",
            "Fpz-Cz",
        ],
        "EOG": [
            "EOG horizontal",
            "EOG Horizontal",
            "EOG",
        ],
        "EMG": [
            "EMG submental",
            "EMG Submental",
            "EMG",
        ],
    },
    "isruc": {
        "EEG": [
            "C3-M2",
            "C4-M1",
            "F3-M2",
            "F4-M1",
            "O1-M2",
            "O2-M1",
        ],
        "EOG": [
            "E1-M2",
            "E2-M1",
            "LOC-A2",
            "ROC-A1",
            "EOG",
        ],
        "EMG": [
            "X1",
            "X2",
            "EMG",
            "Chin",
            "24",
            "25",
        ],
    },
    "cap": {
        "EEG": [
            "C3-A2",
            "C4-A1",
            "C4-P4",
            "F4-C4",
            "P4-O2",
            "Fp2-F4",
            "C3-P3",
            "F3-C3",
        ],
        "EOG": [
            "ROC-LOC",
            "LOC-ROC",
            "LOC-A1",
            "ROC-A2",
            "EOG",
        ],
        "EMG": [
            "EMG1-EMG2",
            "EMG-EMG",
            "EMG",
            "Chin",
        ],
    },
}


def split_name(i, n):
    if i < int(0.7 * n):
        return "train"
    if i < int(0.8 * n):
        return "val"
    return "test"


def norm(s):
    return re.sub(r"[^a-z0-9]+", "", str(s).lower())


def read_raw(fp):
    if mne is None:
        raise RuntimeError("mne required: pip install mne")
    return mne.io.read_raw_edf(
        str(fp),
        preload=True,
        stim_channel=None,
        verbose="ERROR",
    )


def read_raw_no_preload(fp):
    if mne is None:
        raise RuntimeError("mne required: pip install mne")
    return mne.io.read_raw_edf(
        str(fp),
        preload=False,
        stim_channel=None,
        verbose="ERROR",
    )


def find_channel(raw, names):
    mp = {norm(c): c for c in raw.ch_names}

    for n in names:
        nn = norm(n)
        if nn in mp:
            return mp[nn]

    for c in raw.ch_names:
        cn = norm(c)
        for n in names:
            nn = norm(n)
            if nn in cn or cn in nn:
                return c

    return None


def resample_to(sig, orig, target):
    if abs(orig - target) < 1e-6:
        return sig

    from math import gcd

    a = int(target)
    b = int(round(orig))
    g = gcd(a, b)

    return resample_poly(sig, a // g, b // g)


def pick_canonical(raw, dataset, target_fs):
    fs = float(raw.info["sfreq"])

    xs = []
    mask = []
    selected_channels = []

    for mod in CANON:
        ch = find_channel(raw, CHANNELS[dataset][mod])

        if ch is None:
            xs.append(None)
            mask.append(0.0)
            selected_channels.append("")
        else:
            x = raw.get_data(picks=[ch])[0].astype("float32")
            x = resample_to(x, fs, target_fs).astype("float32")
            xs.append(x)
            mask.append(1.0)
            selected_channels.append(ch)

    valid = [x for x in xs if x is not None]

    if not valid:
        raise RuntimeError(
            f"No canonical channel found. Available channels: {raw.ch_names}"
        )

    max_len = max(len(x) for x in valid)

    out = []

    for x in xs:
        if x is None:
            out.append(np.zeros(max_len, dtype="float32"))
        else:
            if len(x) < max_len:
                x = np.pad(x, (0, max_len - len(x)))
            out.append(x[:max_len])

    return (
        np.stack(out),
        np.array(mask, dtype="float32"),
        selected_channels,
    )


def normalize_epochs(x, mask, eps=1e-6, clip=10.0):
    """Per-epoch, per-channel z-score normalization.

    This removes cross-dataset unit/scale differences (for example volts vs
    microvolts). Missing modalities remain exactly zero according to ``mask``.
    """
    x = np.asarray(x, dtype="float32")
    mask = np.asarray(mask, dtype="float32")

    mean = x.mean(axis=-1, keepdims=True)
    std = x.std(axis=-1, keepdims=True)
    x = (x - mean) / np.maximum(std, eps)
    x = np.clip(x, -clip, clip)
    x = np.nan_to_num(x, nan=0.0, posinf=clip, neginf=-clip)

    # x: [N, C, T], mask: [N, C]
    x *= mask[..., None]
    return x.astype("float32")


def epochs_from_signal(x, mask, y, target_fs, do_normalize=True):
    ep = int(30 * target_fs)

    n_signal = x.shape[1] // ep
    n_label = len(y)
    n = min(n_signal, n_label)

    if n <= 0:
        return None

    xx = x[:, : n * ep].reshape(3, n, ep).transpose(1, 0, 2)
    yy = np.asarray(y[:n], dtype="int64")
    mm = np.tile(mask[None, :], (n, 1))

    keep = (yy >= 0) & (yy < 5)

    if keep.sum() == 0:
        return None

    xx = xx[keep]
    yy = yy[keep]
    mm = mm[keep]

    if do_normalize:
        xx = normalize_epochs(xx, mm)

    return xx, yy, mm


def trim_wake(x, y, mask, margin=60):
    idx = np.where(y != 0)[0]

    if len(idx) == 0:
        return x, y, mask

    s = max(0, idx[0] - margin)
    e = min(len(y), idx[-1] + margin + 1)

    return x[s:e], y[s:e], mask[s:e]


def parse_cap_labels(txt):
    labels = []

    for line in Path(txt).read_text(errors="ignore").splitlines():
        if "SLEEP-" not in line:
            continue

        parts = re.split(r"\t+", line.strip())

        if len(parts) < 4:
            parts = line.strip().split()

        stage = parts[0]
        event = next((p for p in parts if p.startswith("SLEEP-")), "")

        key = event if event else stage

        if key in STAGE_MAP:
            labels.append(STAGE_MAP[key])

    return np.array(labels, dtype="int64") if labels else None


def map_sleepedf_stage(desc):
    d = str(desc).replace("Sleep stage", "").strip()
    d = d.replace("Sleep", "").strip()

    if d in ["?", "Movement time", "MT"]:
        return -1

    if d == "W":
        return 0

    if d == "1":
        return 1

    if d == "2":
        return 2

    if d in ["3", "4"]:
        return 3

    if d == "R":
        return 4

    return STAGE_MAP.get(d, -1)


def parse_sleepedf_hyp(fp, verbose=True):
    """
    Sleep-EDF Hypnogram EDF contains annotations.

    Prefer mne.read_annotations().
    Fallback to raw.annotations if needed.
    """
    fp = Path(fp)

    labels = []

    try:
        ann = mne.read_annotations(str(fp))
    except Exception:
        raw_hyp = read_raw_no_preload(fp)
        ann = raw_hyp.annotations

    if verbose:
        print(f"[sleepedf] hyp={fp.name} annotations={len(ann)}")

    for desc, dur in zip(ann.description, ann.duration):
        lab = map_sleepedf_stage(desc)

        n_epoch = int(round(float(dur) / 30.0))

        if n_epoch <= 0:
            continue

        labels.extend([lab] * n_epoch)

    if verbose:
        uniq, cnt = np.unique(labels, return_counts=True) if labels else ([], [])
        dist = {int(k): int(v) for k, v in zip(uniq, cnt)}
        print(f"[sleepedf] label_epochs={len(labels)} label_dist={dist}")

    return np.asarray(labels, dtype="int64")



def parse_isruc_labels(folder, scorer=1, verbose=True):
    """
    Parse ISRUC sleep-stage labels.

    ISRUC numeric labels:
      0 -> W
      1 -> N1
      2 -> N2
      3 -> N3
      4 -> N3  (legacy N4 merged into N3)
      5 -> REM
    """
    folder = Path(folder)

    isruc_map = {
        "0": 0,
        "1": 1,
        "2": 2,
        "3": 3,
        "4": 3,
        "5": 4,
        "W": 0,
        "N1": 1,
        "N2": 2,
        "N3": 3,
        "N4": 3,
        "R": 4,
        "REM": 4,
    }

    # Prefer the exact scorer file, e.g. 10_1.txt.
    preferred = sorted(folder.glob(f"*_{scorer}.txt"))

    # Compatibility fallback for unusual names.
    secondary = sorted(folder.glob(f"*{scorer}.txt"))

    cands = []
    seen = set()
    for fp in preferred + secondary:
        key = str(fp.resolve())
        if key not in seen:
            cands.append(fp)
            seen.add(key)

    if not cands:
        cands = sorted(folder.glob("*.txt"))

    for fp in cands:
        vals = []

        for line in fp.read_text(errors="ignore").splitlines():
            s = line.strip()

            if not s or s.startswith("#"):
                continue

            tok = re.split(r"[\s,;\t]+", s)[0].strip().upper()

            # Accept values such as 0.0, 1.0, 5.0.
            try:
                number = float(tok)
                if number.is_integer():
                    tok = str(int(number))
            except ValueError:
                pass

            vals.append(isruc_map.get(tok, -1))

        if vals:
            y = np.asarray(vals, dtype="int64")

            if verbose:
                uniq, cnt = np.unique(y, return_counts=True)
                dist = {int(k): int(v) for k, v in zip(uniq, cnt)}
                print(
                    f"[isruc] labels={fp.name} "
                    f"epochs={len(y)} dist={dist}"
                )

            return y

    return None


def save_npz(base, split, name, x, y, mask, channels=None, fs=None, dataset=None):
    out = Path(base) / split
    out.mkdir(parents=True, exist_ok=True)

    payload = {
        "x": x.astype("float32"),
        "y": y.astype("int64"),
        "mask": mask.astype("float32"),
    }
    if channels is not None:
        payload["channels"] = np.asarray(channels, dtype=str)
    if fs is not None:
        payload["fs"] = np.asarray(float(fs), dtype="float32")
    if dataset is not None:
        payload["dataset"] = np.asarray(str(dataset))

    np.savez_compressed(out / f"{name}.npz", **payload)


def ensure_dataset_dirs(base):
    base = Path(base)

    for split in ["train", "val", "test"]:
        (base / split).mkdir(parents=True, exist_ok=True)


def sleepedf_subject_key(fp):
    """
    Examples:
      SC4001E0-PSG.edf        -> SC4001
      SC4001EC-Hypnogram.edf -> SC4001
      ST7011J0-PSG.edf        -> ST7011
      ST7011JP-Hypnogram.edf -> ST7011
    """
    return fp.name[:6]


def find_sleepedf_pairs(root):
    root = Path(root)

    psg_files = sorted(root.rglob("*PSG.edf"))
    hyp_files = sorted(root.rglob("*Hypnogram.edf"))

    hyp_map = {}

    for hyp in hyp_files:
        key = sleepedf_subject_key(hyp)
        hyp_map.setdefault(key, []).append(hyp)

    pairs = []

    for psg in psg_files:
        key = sleepedf_subject_key(psg)

        if key not in hyp_map:
            print(f"[sleepedf][WARN] missing hypnogram for {psg.name}")
            continue

        pairs.append((psg, hyp_map[key][0]))

    return pairs


def preprocess_sleepedf(raw_root, out_root, target_fs, do_trim):
    root = Path(raw_root)
    sleepedf_out = Path(out_root) / "sleepedf"

    ensure_dataset_dirs(sleepedf_out)

    pairs = find_sleepedf_pairs(root)

    print(f"sleepedf root: {root}")
    print(f"sleepedf subjects: {len(pairs)}")
    print(f"sleepedf output: {sleepedf_out}")

    if len(pairs) == 0:
        print("[sleepedf][WARN] no PSG/Hypnogram pairs found.")
        print("[sleepedf][WARN] expected:")
        print("  sleep-edfx/1.0.0/sleep-cassette/*PSG.edf")
        print("  sleep-edfx/1.0.0/sleep-telemetry/*PSG.edf")
        return

    ok = 0
    failed = 0
    empty = 0

    for i, (psg, hyp) in enumerate(pairs):
        try:
            print(f"[sleepedf] {i + 1}/{len(pairs)} {psg.name} + {hyp.name}")

            raw = read_raw(psg)

            x0, m0, selected = pick_canonical(
                raw,
                "sleepedf",
                target_fs,
            )

            signal_epochs = x0.shape[1] // int(30 * target_fs)

            print(
                f"[sleepedf] mask={m0.tolist()} selected={selected} "
                f"available={raw.ch_names}"
            )
            print(f"[sleepedf] signal_epochs={signal_epochs}")

            y0 = parse_sleepedf_hyp(hyp, verbose=True)

            res = epochs_from_signal(
                x0,
                m0,
                y0,
                target_fs,
            )

            if res is None:
                empty += 1
                print(f"[sleepedf][WARN] no valid epochs: {psg.name}")
                continue

            x, y, mask = res

            if do_trim:
                x, y, mask = trim_wake(x, y, mask)

            if len(y) == 0:
                empty += 1
                print(f"[sleepedf][WARN] empty after trim: {psg.name}")
                continue

            split = split_name(i, len(pairs))
            name = psg.stem.replace("-PSG", "")

            save_npz(
                sleepedf_out,
                split,
                name,
                x,
                y,
                mask,
                channels=selected,
                fs=target_fs,
                dataset="sleepedf",
            )

            ok += 1

            print(f"[sleepedf] saved {split}/{name}.npz epochs={len(y)}")

        except Exception as e:
            failed += 1
            print(f"[sleepedf][WARN] failed {psg}: {repr(e)}")

    print(f"[sleepedf] done. saved={ok}, empty={empty}, failed={failed}")
    print(f"[sleepedf] output directory: {sleepedf_out}")


def preprocess_cap(raw_root, out_root, target_fs):
    cap_out = Path(out_root) / "cap"

    ensure_dataset_dirs(cap_out)

    edfs = sorted(Path(raw_root).rglob("*.edf"))

    print(f"cap root: {raw_root}")
    print(f"cap records: {len(edfs)}")
    print(f"cap output: {cap_out}")

    ok = 0
    failed = 0

    for i, edf in enumerate(edfs):
        try:
            txt = edf.with_suffix(".txt")

            if not txt.exists():
                print(f"[cap][WARN] missing label: {edf}")
                continue

            y0 = parse_cap_labels(txt)

            if y0 is None:
                print(f"[cap][WARN] failed to parse label: {txt}")
                continue

            raw = read_raw(edf)
            x0, m0, selected = pick_canonical(
                raw,
                "cap",
                target_fs,
            )

            res = epochs_from_signal(
                x0,
                m0,
                y0,
                target_fs,
            )

            if res is None:
                continue

            x, y, mask = res

            split = split_name(i, len(edfs))

            save_npz(
                cap_out,
                split,
                edf.stem,
                x,
                y,
                mask,
                channels=selected,
                fs=target_fs,
                dataset="cap",
            )

            ok += 1

        except Exception as e:
            failed += 1
            print(f"[cap][WARN] {edf}: {repr(e)}")

    print(f"[cap] done. saved={ok}, failed={failed}")



def isruc_record_name(fp):
    fp = Path(fp)

    if fp.name.lower().endswith(".rec.edf"):
        subject = fp.name[:-8]
    else:
        subject = fp.stem

    subgroup = next(
        (
            p.name
            for p in fp.parents
            if p.name.lower().startswith("subgroup")
        ),
        "unknown",
    )

    return f"{subgroup}_{subject}"


def find_isruc_records(raw_root):
    """
    Find one readable signal file per ISRUC subject.

    Priority:
      1. *.rec.edf soft links / EDF copies
      2. native *.edf files

    Raw *.rec files are skipped because recent MNE versions reject the
    .rec extension even when the content is EDF-compatible.
    """
    root = Path(raw_root)

    edf_files = sorted(root.rglob("*.edf"))

    # Deduplicate by resolved path and by subject directory/name.
    records = []
    seen = set()

    for fp in edf_files:
        subject_name = isruc_record_name(fp)
        key = (str(fp.parent.resolve()), subject_name)

        if key in seen:
            continue

        seen.add(key)
        records.append(fp)

    # Warn about raw .rec files lacking a readable EDF alias.
    for rec in sorted(root.rglob("*.rec")):
        alias = Path(str(rec) + ".edf")

        if not alias.exists():
            print(
                f"[isruc][WARN] unreadable raw REC without EDF alias: {rec}; "
                f"create link with: ln -s {rec.name} {alias.name}"
            )

    return records


def preprocess_isruc(raw_root, out_root, target_fs, scorer, do_trim):
    isruc_out = Path(out_root) / "isruc"
    ensure_dataset_dirs(isruc_out)

    recs = find_isruc_records(raw_root)

    print(f"isruc root: {raw_root}")
    print(f"isruc records: {len(recs)}")
    print(f"isruc output: {isruc_out}")

    if not recs:
        print("[isruc][WARN] no readable *.edf or *.rec.edf records found")
        return

    ok = 0
    failed = 0
    missing_label = 0
    empty = 0
    split_labels = {"train": [], "val": [], "test": []}

    for i, rec in enumerate(recs):
        try:
            print(f"[isruc] {i + 1}/{len(recs)} {rec}")

            y0 = parse_isruc_labels(
                rec.parent,
                scorer=scorer,
                verbose=True,
            )

            if y0 is None:
                missing_label += 1
                print(f"[isruc][WARN] missing labels: {rec}")
                continue

            raw = read_raw(rec)

            x0, m0, selected = pick_canonical(
                raw,
                "isruc",
                target_fs,
            )

            signal_epochs = x0.shape[1] // int(30 * target_fs)

            print(
                f"[isruc] mask={m0.tolist()} selected={selected} "
                f"available={raw.ch_names}"
            )
            print(
                f"[isruc] signal_epochs={signal_epochs} "
                f"label_epochs={len(y0)}"
            )

            res = epochs_from_signal(
                x0,
                m0,
                y0,
                target_fs,
            )

            if res is None:
                empty += 1
                print(f"[isruc][WARN] no valid epochs: {rec}")
                continue

            x, y, mask = res

            if do_trim:
                x, y, mask = trim_wake(x, y, mask)

            if len(y) == 0:
                empty += 1
                print(f"[isruc][WARN] empty after trim: {rec}")
                continue

            split = split_name(i, len(recs))
            name = isruc_record_name(rec)

            save_npz(
                isruc_out,
                split,
                name,
                x,
                y,
                mask,
                channels=selected,
                fs=target_fs,
                dataset="isruc",
            )

            uniq, cnt = np.unique(y, return_counts=True)
            dist = {int(k): int(v) for k, v in zip(uniq, cnt)}

            split_labels[split].append(y)
            ok += 1

            print(
                f"[isruc] saved {split}/{name}.npz "
                f"epochs={len(y)} dist={dist}"
            )

        except Exception as e:
            failed += 1
            print(f"[isruc][WARN] {rec}: {repr(e)}")

    for split, arrays in split_labels.items():
        if arrays:
            ys = np.concatenate(arrays)
            counts = np.bincount(ys, minlength=5)
            print(
                f"[isruc] split={split} label_counts={counts.tolist()} "
                f"total={int(counts.sum())}"
            )
            if counts[3] == 0:
                print(
                    f"[isruc][WARN] split={split} contains no N3 epochs; "
                    "verify scorer files and subject split."
                )

    print(
        f"[isruc] done. saved={ok}, missing_label={missing_label}, "
        f"empty={empty}, failed={failed}"
    )
    print(f"[isruc] output directory: {isruc_out}")


def first_existing(paths):
    for p in paths:
        if p.exists():
            return p

    return paths[0]


def main():
    ap = argparse.ArgumentParser()

    ap.add_argument("--raw_root", required=True)
    ap.add_argument("--processed_root", default=".data/processed")

    ap.add_argument(
        "--datasets",
        nargs="+",
        default=["sleepedf", "isruc", "cap"],
    )

    ap.add_argument("--resample_hz", type=int, default=100)
    ap.add_argument("--isruc_scorer", type=int, default=1)
    ap.add_argument("--trim_wake", action="store_true")

    a = ap.parse_args()

    raw = Path(a.raw_root)

    Path(a.processed_root).mkdir(parents=True, exist_ok=True)

    if "sleepedf" in a.datasets:
        sleepedf_root = first_existing(
            [
                raw / "sleep-edfx" / "1.0.0",
                raw / "physionet.org" / "files" / "sleep-edfx" / "1.0.0",
                raw / "sleep-edfx",
            ]
        )

        preprocess_sleepedf(
            sleepedf_root,
            a.processed_root,
            a.resample_hz,
            a.trim_wake,
        )

    if "isruc" in a.datasets:
        isruc_root = first_existing(
            [
                raw / "ISRUC-Sleep",
                raw / "isruc",
                raw / "ISRUC",
            ]
        )

        preprocess_isruc(
            isruc_root,
            a.processed_root,
            a.resample_hz,
            a.isruc_scorer,
            a.trim_wake,
        )

    if "cap" in a.datasets:
        cap_root = first_existing(
            [
                raw / "capslpdb" / "1.0.0",
                raw / "physionet.org" / "files" / "capslpdb" / "1.0.0",
                raw / "capslpdb",
            ]
        )

        preprocess_cap(
            cap_root,
            a.processed_root,
            a.resample_hz,
        )


if __name__ == "__main__":
    main()