#!/usr/bin/env python
import argparse,json
from pathlib import Path
def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--runs",default="runs"); args=ap.parse_args()
    print("run,acc,macro_f1,kappa")
    for fp in sorted(Path(args.runs).glob("*/result.json")):
        z=json.loads(fp.read_text(encoding="utf-8")); t=z["test"]
        print(f"{fp.parent.name},{t.get('acc')},{t.get('macro_f1')},{t.get('kappa')}")
if __name__=="__main__": main()
