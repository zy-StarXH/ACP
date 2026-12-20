#!/bin/bash
set -eu
pwd -P
hostname
df -hT . /
findmnt -T . -o TARGET,SOURCE,FSTYPE
lsblk -o NAME,SIZE,TYPE,MOUNTPOINT
nvidia-smi --query-gpu=name,memory.total,driver_version,memory.used --format=csv
nvcc --version
nproc
free -h
cat /sys/fs/cgroup/{cpu.max,memory.max}
conda --version
conda env list
which python pip
python -V
