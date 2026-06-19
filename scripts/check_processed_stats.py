#!/usr/bin/env python
import argparse
from pathlib import Path
import numpy as np
NAMES=["W","N1","N2","N3","REM"]
def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--root",default=".data/processed"); args=ap.parse_args()
    for ds in sorted([p for p in Path(args.root).iterdir() if p.is_dir()]):
        print(f"\n[{ds.name}]")
        for split in ["train","val","test"]:
            files=sorted((ds/split).glob("*.npz")); counts=np.zeros(5,dtype=np.int64); total=0
            for fp in files:
                with np.load(fp) as z: y=z["y"]
                total+=len(y); counts+=np.bincount(y,minlength=5)[:5]
            print(f"  {split}: files={len(files)}, epochs={total}")
            for i,n in enumerate(counts): print(f"    {i}: {NAMES[i]:>3} {n:8d} ({100*n/max(1,total):5.2f}%)")
if __name__=="__main__": main()
