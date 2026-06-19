#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Download ISRUC-Sleep Dataset with wget.

Python version: compatible with Python 3.8
Feature: resume download with wget -c

Official page:
https://sleeptight.isr.uc.pt/?page_id=48
"""

import argparse
import subprocess
import time
from pathlib import Path


BASE_URL = "https://dataset.isr.uc.pt/ISRUC_Sleep"

COHORTS = {
    "subgroupI": 100,
    "subgroupII": 8,
    "subgroupIII": 10,
}


def check_wget():
    try:
        subprocess.run(
            ["wget", "--version"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=True,
        )
    except Exception:
        print("[ERROR] wget is not installed.")
        print("Install it with:")
        print("  sudo apt update")
        print("  sudo apt install -y wget")
        raise SystemExit(1)


def run_wget(url, out_path, retries=5, timeout=60):
    out_path.parent.mkdir(parents=True, exist_ok=True)

    cmd = [
        "wget",
        "-c",                         # continue / resume
        "--tries={}".format(retries),
        "--timeout={}".format(timeout),
        "--read-timeout={}".format(timeout),
        "--waitretry=5",
        "--show-progress",
        "-O",
        str(out_path),
        url,
    ]

    print("[WGET] {}".format(url))
    print("[OUT ] {}".format(out_path))

    for attempt in range(1, retries + 1):
        ret = subprocess.run(cmd)

        if ret.returncode == 0:
            print("[OK] {}".format(out_path))
            return True

        print("[WARN] wget failed, attempt {}/{}".format(attempt, retries))
        time.sleep(5 * attempt)

    print("[FAILED] {}".format(url))
    return False


def download_isruc(root, cohorts, retries, timeout):
    failed = []

    for cohort in cohorts:
        if cohort not in COHORTS:
            raise ValueError("Unknown cohort: {}".format(cohort))

        n_subjects = COHORTS[cohort]
        cohort_dir = root / cohort

        print("=" * 80)
        print("Downloading {}: {} subjects".format(cohort, n_subjects))
        print("=" * 80)

        for subject_id in range(1, n_subjects + 1):
            url = "{}/{}/{}.rar".format(BASE_URL, cohort, subject_id)
            out_path = cohort_dir / "{}.rar".format(subject_id)

            ok = run_wget(
                url=url,
                out_path=out_path,
                retries=retries,
                timeout=timeout,
            )

            if not ok:
                failed.append(url)

    if failed:
        failed_file = root / "failed_downloads.txt"
        with open(failed_file, "w", encoding="utf-8") as f:
            for url in failed:
                f.write(url + "\n")

        print()
        print("[DONE WITH ERRORS] Failed URLs saved to:")
        print(failed_file)
    else:
        print()
        print("[DONE] All downloads completed successfully.")


def main():
    parser = argparse.ArgumentParser(
        description="Download ISRUC-Sleep Dataset using wget -c."
    )

    parser.add_argument(
        "--root",
        type=str,
        default="./data/raw/isruc",
        help="Output directory for ISRUC-Sleep raw files.",
    )

    parser.add_argument(
        "--cohorts",
        nargs="+",
        default=["subgroupI", "subgroupII", "subgroupIII"],
        choices=["subgroupI", "subgroupII", "subgroupIII"],
        help="Cohorts/subgroups to download.",
    )

    parser.add_argument(
        "--retries",
        type=int,
        default=10,
        help="Retry times for each file.",
    )

    parser.add_argument(
        "--timeout",
        type=int,
        default=120,
        help="Timeout seconds for wget.",
    )

    args = parser.parse_args()

    check_wget()

    root = Path(args.root)
    root.mkdir(parents=True, exist_ok=True)

    download_isruc(
        root=root,
        cohorts=args.cohorts,
        retries=args.retries,
        timeout=args.timeout,
    )


if __name__ == "__main__":
    main()