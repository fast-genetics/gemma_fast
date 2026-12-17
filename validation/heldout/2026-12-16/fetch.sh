#!/bin/sh
set -eu
mkdir -p recipe data
curl -fLsS https://github.com/genetics-statistics/GEMMA/releases/download/v0.98.5/gemma-0.98.5-linux-static-AMD64.gz -o recipe/gemma-0.98.5.gz
gzip -dc recipe/gemma-0.98.5.gz >recipe/gemma-0.98.5
echo 'ad3f3f43a2f8a1c00e71fae8f43676614170e06c99fc766a947acfe45605969b  recipe/gemma-0.98.5' | sha256sum -c -
curl -fLsS https://github.com/fast-genetics/gemma_fast/releases/download/v0.1.0/gemma_fast-x86_64-linux -o gemma_fast
echo 'f46372a0e0fee00a60aa959b573605c6481f483ae0fc4a7facbfe0fd652350d3  gemma_fast' | sha256sum -c -
chmod +x gemma_fast recipe/gemma-0.98.5
curl -fLsS https://raw.githubusercontent.com/fast-genetics/skills/2591958169ec48389640c8b228c36de8657770cd/plugins/fast-genetics/skills/port-tool/references/simulate.py -o simulate.py
echo '698c9acb1757472b83fa4b7812b90bfa4196ebb4fa88fd0420f860958fc3c204  simulate.py' | sha256sum -c -
for f in mdp_genotype_test.hmp.txt mdp_traits.txt; do
  curl -fLsS "https://raw.githubusercontent.com/jiabowang/GAPIT/ddf839ada45b668d821a8e324d477f7fc54a6e71/Documents/$f" -o "data/$f"
done
docker --host=unix:///var/run/docker.sock build --network=none -t gemma-holdout:0.98.5 recipe
