# HeteroSleep-Bench

CPU-friendly benchmark for heterogeneous PSG sleep staging across Sleep-EDF, ISRUC-Sleep and CAP.

## Download

```bash
bash scripts/download_sleepedf_aws.sh /path/to/DATA_ROOT
bash scripts/download_cap_aws.sh /path/to/DATA_ROOT
python3 scripts/download_isruc.py /path/to/DATA_ROOT
```

Expected layout:

```text
DATA_ROOT/
  sleep-edfx/1.0.0/
  capslpdb/1.0.0/
  ISRUC-Sleep/
```

## Preprocess

```bash
python3 scripts/preprocess_public_masked.py \
  --raw_root /path/to/DATA_ROOT \
  --processed_root .data/processed \
  --datasets sleepedf isruc cap \
  --resample_hz 100 \
  --isruc_scorer 1 \
  --trim_wake
```

## Run

```bash
python3 scripts/run_experiment_yaml.py configs/cpu/heterosleepnet_all_experiments.yaml
bash scripts/run_all_cpu.sh
python3 scripts/collect_results.py --runs runs
```
