#!/usr/bin/env python3
"""split_tasks.py UPSTREAM_LIB K_DIR GRAD_DIR J_DIR OUT, or split_tasks.py UPSTREAM_LIB native OUT for upstream's double kernels

Smaller tasks for the integral kernels, so that classes with few ij pairs keep every SM busy. The arithmetic
is not touched. A task of the K and gradient kernels is one ij pair with a batch of kl pairs; upstream's batch is
always QUEUE_DEPTH-512, here it is BoundsInfo::kl_batch; with very few pairs the primitives are divided as well. The J kernels get fewer pairs per block.
The generated files are changed, and copies of upstream's vhf.cuh and create_tasks.cu; an unexpected count is an error."""
import os
import re
import shutil
import sys

if sys.argv[2] == "native":
    lib, out = sys.argv[1], sys.argv[3]
    kdir, gdir, jdir, suffix, gradients = lib + "/gvhf-rys", lib + "/gvhf-rys", lib + "/gvhf-md", ".cu", 18
else:
    lib, kdir, gdir, jdir, out = sys.argv[1:]
    suffix, gradients = "_df64.cu", 10  # unrolled gradient kernels
os.makedirs(out + "/gvhf-rys", exist_ok=True)
for f in os.listdir(lib + "/gvhf-rys"):  # all of them: they include each other from their own directory
    if f.endswith((".cu", ".cuh")):
        shutil.copy(lib + "/gvhf-rys/" + f, out + "/gvhf-rys")


def convert(src, dst, *rules):
    s = open(src).read()
    for old, new, count in rules:
        assert s.count(old) == count, (src, old, s.count(old))
        s = s.replace(old, new)
    open(out + "/" + dst, "w").write(s)


BATCH = "batch_kl * (QUEUE_DEPTH - 512)"
HOST = '''
// About `tasks` tasks for each worker: first smaller batches of kl pairs, never more than the queue holds. If there
// are still fewer than `prims` for each, the primitives of a quartet are divided too; their contributions add up.
// tasks, prims <= 0: upstream's.
static inline void split_tasks(BoundsInfo &b, int workers, int tasks, int prims)
{
    b.kl_batch = QUEUE_DEPTH - 512;
    b.ij_parts = b.kl_parts = 1;
    if (tasks > 0) {
        const int batches = (tasks * workers + b.npairs_ij - 1) / b.npairs_ij;
        const int n = ((b.npairs_kl + batches - 1) / batches + 31) / 32 * 32;
        if (n < b.kl_batch) b.kl_batch = n;
    }
    if (prims > 0) {
        const long have = (long)b.npairs_ij * ((b.npairs_kl + b.kl_batch - 1) / b.kl_batch);
        const long need = (prims * (long)workers + have - 1) / have;
        const int ij = b.iprim * b.jprim, kl = b.kprim * b.lprim;
        b.ij_parts = need < ij ? need : ij;
        const long rest = (need + b.ij_parts - 1) / b.ij_parts;
        b.kl_parts = rest < kl ? rest : kl;
    }
}
__host__ __device__ static inline int part_begin(int n, int part, int parts) { return n * part / parts; }
'''
WORKERS = "    int workers = prop.multiProcessorCount;\n"
TASK = "        int task_id = atomicAdd(head, 1);\n"


def loops(n):
    """The rules for n kernels."""
    return [(BATCH, "batch_kl * bounds.kl_batch", n),
            ("\nwhile (1) {\n", "\n    __shared__ int prim_part;\nwhile (1) {\n", n),
            (TASK, TASK + "        prim_part = task_id % (bounds.ij_parts * bounds.kl_parts);\n"
             "        task_id /= bounds.ij_parts * bounds.kl_parts;\n", n),
            ("for (int klp = 0; klp < kprim*lprim; ++klp)",
             "for (int klp = part_begin(kprim*lprim, prim_part / bounds.ij_parts, bounds.kl_parts),\n"
             "             klp1 = part_begin(kprim*lprim, prim_part / bounds.ij_parts + 1, bounds.kl_parts); klp < klp1; ++klp)", n),
            ("for (int ijp = 0; ijp < iprim*jprim; ++ijp)",
             "for (int ijp = part_begin(iprim*jprim, prim_part % bounds.ij_parts, bounds.ij_parts),\n"
             "                 ijp1 = part_begin(iprim*jprim, prim_part % bounds.ij_parts + 1, bounds.ij_parts); ijp < ijp1; ++ijp)", n)]


convert(lib + "/gvhf-rys/vhf.cuh", "gvhf-rys/vhf.cuh",
        ("    int ntiles_l;\n} BoundsInfo;\n",
         "    int ntiles_l;\n    int kl_batch;\n    int ij_parts;\n    int kl_parts;\n} BoundsInfo;\n" + HOST, 1))
convert(lib + "/gvhf-rys/create_tasks.cu", "gvhf-rys/create_tasks.cu",
        ("min(pair_kl0 + (QUEUE_DEPTH - 512), bounds.npairs_kl)", "min(pair_kl0 + bounds.kl_batch, bounds.npairs_kl)", 10))
for d, unrolled, n, general, m, var in ((kdir, "unrolled_rys_k", 25, "rys_contract_k", 1, "rys_k"),
                                        (gdir, "unrolled_ejk_ip1", gradients, "rys_contract_jk_ip1", 4, "rys_ip1")):
    convert(d + "/" + unrolled + suffix, unrolled + suffix, *loops(n))
    convert(d + "/" + general + suffix, general + suffix, *loops(m),
            (WORKERS, WORKERS + "    split_tasks(bounds, workers, %s_tasks, %s_prims);\n" % (var, var), m),
            ('\nextern "C" {\n', '\nextern "C" {\nint %s_tasks = @%s_tasks@, %s_prims = @%s_prims@;\n' % ((var,) * 4), 1))
TILES = "    int bsizex = threads_ij * tilex;\n    int bsizey = threads_kl * tiley;\n    int nsq_per_block"
convert(jdir + "/md_contract_j" + suffix, "md_contract_j" + suffix,
        (TILES, '''    if (md_j_blocks > 0) { // about this many blocks for each SM
        cudaDeviceProp prop;
        cudaGetDeviceProperties(&prop, 0);
        const long target = (long)md_j_blocks * prop.multiProcessorCount;
        while (tilex * tiley > 1) {
            const long x = (npairs_ij + threads_ij * tilex - 1) / (threads_ij * tilex);
            const long y = (npairs_kl + threads_kl * tiley - 1) / (threads_kl * tiley);
            if (x * y >= target) break;
            if (tilex >= tiley) tilex /= 2;
            else tiley /= 2;
        }
    }
''' + TILES, 1),
        ('\nextern "C" {\n', '\nextern "C" {\nint md_j_blocks = @md_j_blocks@;\n', 1))
# The unrolled J kernels: the number of ij batches in a block, fixed in upstream, becomes MDBoundsInfo::tilex.
os.makedirs(out + "/gvhf-md", exist_ok=True)
convert(lib + "/gvhf-md/md_j.cuh", "gvhf-md/md_j.cuh", ("} MDBoundsInfo;\n", "    int tilex;\n} MDBoundsInfo;\n", 1))
s = open(jdir + "/unrolled_md_j" + suffix).read()
for p, r, count in ((r"block_x \* \d+;", "block_x * 16 * bounds.tilex;", 12),
                    (r"batch_ij < \d+;", "batch_ij < bounds.tilex;", 12),
                    (r"blockIdx\.x \* \d+ \+ batch_ij \* 16;", "(blockIdx.x * bounds.tilex + batch_ij) * 16;", 12),
                    (r"qd_ij_max\[batch_ij\+blockIdx\.x\*\d+\]", "qd_ij_max[batch_ij+blockIdx.x*bounds.tilex]", 12),
                    (r"task_ij0\+(?!16 )\d+ <= task_kl0", "task_ij0+16*bounds.tilex <= task_kl0", 3),
                    (r"dim3 blocks\(\(npairs_ij \+ \d+\) / (\d+), (\(npairs_kl \+ \d+\) / \d+), 1\);",
                     r"const int blocks_kl = \2;\n        bounds->tilex = split_tilex(\1 / 16, npairs_ij, blocks_kl);\n"
                     r"        dim3 blocks((npairs_ij + 16 * bounds->tilex - 1) / (16 * bounds->tilex), blocks_kl, 1);", 12),
                    (r"^int md_j_unrolled\(", '''extern "C" { int md_j_unrolled_blocks = @md_j_unrolled_blocks@; }
// Batches of 16 ij pairs per block: halved until there are about md_j_unrolled_blocks blocks for each SM.
static int split_tilex(int tilex, int npairs_ij, int blocks_kl)
{
    cudaDeviceProp prop;
    cudaGetDeviceProperties(&prop, 0);
    const long target = (long)md_j_unrolled_blocks * prop.multiProcessorCount;
    while (tilex > 1 && (long)blocks_kl * ((npairs_ij + 16 * tilex - 1) / (16 * tilex)) < target) tilex /= 2;
    return tilex;
}

int md_j_unrolled(''', 1)):
    s, c = re.subn(p, r, s, flags=re.M)
    assert c == count, (p, c)
open(out + "/unrolled_md_j" + suffix, "w").write(s)
# Tasks for each SM, measured on an RTX 5090 with probe.py. 0: upstream's sizes.
DEFAULT = {"rys_k_tasks": 4, "rys_k_prims": 2, "rys_ip1_tasks": 8, "rys_ip1_prims": 2,
           "md_j_blocks": 16, "md_j_unrolled_blocks": 16}
for f in ("rys_contract_k", "rys_contract_jk_ip1", "md_contract_j", "unrolled_md_j"):
    f += suffix
    s = open(out + "/" + f).read()
    open(out + "/" + f, "w").write(re.sub(r"@(\w+)@", lambda m: str(DEFAULT[m[1]]), s))
