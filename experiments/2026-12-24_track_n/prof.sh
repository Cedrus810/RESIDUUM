cd /path/to/residuum; [ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ] || { echo "GPU in use"; exit 1; }
E=/path/to/miniforge3/envs/pyscf-env P=$E/lib/python3.12/site-packages R=$PWD/build_sk/abi; D=experiments/2026-12-24_track_n/raw; mkdir -p $D
timeout 420 nsys profile -t cuda --sample=none --cpuctxsw=none --force-overwrite=true --export=sqlite -o $D/mp2_16w \
  env PYTHONDONTWRITEBYTECODE=1 LD_LIBRARY_PATH=$P/nvidia/cu13/lib:$P/cutensor/lib LD_PRELOAD=$R/libresiduum_interpose.so RESIDUUM_INTERPOSE=1 RESIDUUM_TUNING=$PWD/tools/autotune/data/rtx5090.txt \
  $E/bin/python -B benchmarks/application/df_scf.py 16 mp2 def2-tzvpp > $D/mp2_16w.log 2>&1; echo "rc=$?"
grep -E "contraction|^first|^second|rror" $D/mp2_16w.log | cut -c1-160; ls -la $D
