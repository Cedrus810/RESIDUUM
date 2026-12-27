bash experiments/2026-12-22_phi2_bound/verify.sh bench 8192 4096 2048
LD_LIBRARY_PATH=/usr/local/cuda-13.4/lib64 build_probe/probe_strassen_fused 16384 0.6 2>&1
echo QUEUE DONE
