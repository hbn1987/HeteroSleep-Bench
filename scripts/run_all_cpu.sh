#!/usr/bin/env bash
set -e
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4}
export MKL_NUM_THREADS=${MKL_NUM_THREADS:-4}
python3 scripts/run_experiment_yaml.py configs/cpu/heterosleepnet_all_experiments.yaml
python3 scripts/run_experiment_yaml.py configs/cpu/deepsleepnet_all_experiments.yaml
python3 scripts/run_experiment_yaml.py configs/cpu/seqsleepnet_all_experiments.yaml
python3 scripts/run_experiment_yaml.py configs/cpu/sleeptransformer_all_experiments.yaml
python3 scripts/run_experiment_yaml.py configs/cpu/multichannel_sleepnet_all_experiments.yaml
python3 scripts/run_experiment_yaml.py configs/cpu/cimsleepnet_all_experiments.yaml
python3 scripts/run_experiment_yaml.py configs/cpu/sleepdg_all_experiments.yaml
python3 scripts/run_experiment_yaml.py configs/cpu/usleep_all_experiments.yaml
