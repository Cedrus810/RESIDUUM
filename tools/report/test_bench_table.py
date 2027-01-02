import csv
import pathlib
import tempfile
import unittest

import bench_table as b

HEAD = ("process,dist,n,method,moduli,fast,status,contract_ratio,max_ulp,max_e_elem,"
        "workspace_bytes,note,ms").split(",")


def line(process, method, ms, moduli=0, fast=0, status="ok", ratio=.5, ulp=.5, elem=1e-17):
    return [process, "uniform", 4096, method, moduli, fast, status, ratio, ulp, elem, 2**30, "",
            " ".join(map(str, ms))]


def points(lines):
    with tempfile.TemporaryDirectory() as d:
        path = pathlib.Path(d) / "r.csv"
        with open(path, "w", newline="") as f:
            csv.writer(f).writerows([HEAD] + lines)
        return b.load(path)


class BenchTable(unittest.TestCase):
    def test_processes_are_pooled(self):
        p, = points([line(0, "residuum", [1, 2, 3]), line(1, "residuum", [4, 5, 6])])["uniform", 4096]
        self.assertEqual((p.median, p.p10, p.p90, p.by_process, p.processes), (3.5, 2, 6, [2, 5], 2))

    def test_overlap_is_undecided(self):
        ours, near, far = (b.Point([dict(zip(HEAD, map(str, line(0, "x", ms))))])
                           for ms in ([10, 11, 12], [11, 12, 13], [20, 22, 24]))
        self.assertEqual(b.verdict(ours, near), "未分出胜负")
        self.assertEqual(b.verdict(ours, far), "+100.0%")
        self.assertEqual(b.verdict(far, ours), "-50.0%")

    def test_contract_decides_who_is_comparable(self):
        rows = dict(b.rows_for(points([
            line(0, "residuum", [10] * 3),
            line(0, "gemmul8_int8", [5] * 3, 14, 1, ratio=3, ulp=5e3),           # fast but wrong
            line(0, "gemmul8_int8", [8] * 3, 15, 1, ratio=.9, ulp=400),  # keeps the bound
            line(0, "gemmul8_int8", [12] * 3, 16, 1),                    # as good as ours
        ])["uniform", 4096]))
        self.assertEqual(rows["GEMMul8 事后最优，满足契约界"].moduli, 15)
        self.assertEqual(rows["GEMMul8 事后最优，不比我们实际误差差"].moduli, 16)
        self.assertEqual(rows["GEMMul8 固定 INT8 15 模 fast"].moduli, 15)

    def test_complex(self):
        found = points([line(0, "residuum", [10] * 3), line(0, "residuum_4m", [16] * 3),
                        line(0, "gemmul8_int8", [8] * 3, 15, 1), line(0, "gemmul8_int8", [9] * 3, 16, 1)])
        rows = dict(b.rows_for(found["uniform", 4096], 16))
        self.assertEqual(rows["GEMMul8 固定 INT8 16 模 fast"].median, 9)
        self.assertEqual(rows["RESIDUUM 只用 4M"].median, 16)
        ours, = [r for r in b.table(found, True).splitlines() if "| RESIDUUM |" in r]
        self.assertIn(f"{8e-9 * 4096**3 / 10:.2f}", ours)

    def test_types_in_one_file_stay_apart(self):
        with tempfile.TemporaryDirectory() as d:
            path = pathlib.Path(d) / "r.csv"
            with open(path, "w", newline="") as f:
                csv.writer(f).writerows([HEAD + ["type"], line(0, "residuum", [1] * 3) + ["d"],
                                         line(0, "residuum", [9] * 3) + ["z"]])
            for complex_, ms in ((False, 1), (True, 9)):
                p, = b.load(path, complex_)["uniform", 4096]
                self.assertEqual((p.processes, p.median), (1, ms))

    def test_one_bad_process_disqualifies(self):
        rows = dict(b.rows_for(points([
            line(0, "residuum", [10] * 3), line(1, "residuum", [10] * 3),
            line(0, "gemmul8_int8", [8] * 3, 15, 1, ratio=.9),
            line(1, "gemmul8_int8", [8] * 3, 15, 1, ratio=1.1),
        ])["uniform", 4096]))
        self.assertIsNone(rows["GEMMul8 事后最优，满足契约界"])

    def test_failures_and_wrong_results_stay_visible(self):
        text = b.table(points([
            line(0, "residuum", [10] * 3),
            line(0, "cublas_emulated", [], status="failed rc=2", ratio=0),
            line(0, "gemmul8_int8", [5] * 3, 15, 1, ratio=float("inf")),
        ]))
        self.assertIn("失败：failed rc=2", text)
        self.assertIn("inf（不满足）", text)
        widths = {l.count("|") for l in text.splitlines()}
        self.assertEqual(len(widths), 1, text)

    def test_ratio_just_above_one_fails_contract(self):
        pts = points([
            line(0, "residuum", [10] * 3),
            line(0, "gemmul8_int8", [5] * 3, 15, 1, ratio=1.00004),
            line(0, "gemmul8_int8", [6] * 3, 16, 1, ratio=1.0000001),
        ])
        rows = dict(b.rows_for(pts["uniform", 4096]))
        self.assertIsNone(rows["GEMMul8 事后最优，满足契约界"])
        text = b.table(pts)
        self.assertIn("1.00004（不满足）", text)
        self.assertNotIn(" 1（不满足）", text)


if __name__ == "__main__":
    unittest.main()
