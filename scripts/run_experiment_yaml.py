#!/usr/bin/env python
import argparse,copy,subprocess,sys,tempfile
from pathlib import Path
import yaml
def main():
    ap=argparse.ArgumentParser(); ap.add_argument("yaml_file"); args=ap.parse_args()
    cfg=yaml.safe_load(open(args.yaml_file,encoding="utf-8"))
    if "experiments" not in cfg:
        subprocess.check_call([sys.executable,"scripts/train.py","--config",args.yaml_file]); return
    for exp in cfg["experiments"]:
        one={k:copy.deepcopy(v) for k,v in cfg.items() if k!="experiments"}
        one["data"]=exp["data"]; one["out_dir"]=exp.get("out_dir",f"runs/{cfg.get('method','model')}_{exp['name']}")
        Path(one["out_dir"]).mkdir(parents=True,exist_ok=True)
        tmp=tempfile.NamedTemporaryFile("w",suffix=".yaml",delete=False,encoding="utf-8")
        yaml.safe_dump(one,tmp,sort_keys=False,allow_unicode=True); tmp.close()
        print(f"[RUN] {exp['name']} -> {one['out_dir']}")
        subprocess.check_call([sys.executable,"scripts/train.py","--config",tmp.name])
if __name__=="__main__": main()
