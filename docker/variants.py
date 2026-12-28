#!/usr/bin/env python3
"""Effect of two changes to the scout node on recorded scans: where the inducing points start, and a longer optimisation.

The released files are not touched: evaluate.py loads a temporary copy of vsgp_scout.py in which only the line that picks
the starting points is replaced. The base node and the error measures are those of evaluate.py.

With the results of the demo in <out> (see the Dockerfile):

    docker run --rm --cpus=2 --memory=16g -v <out>:/out osrr/mahmoud-a-ali__vsgp_pcl:demo bash -c
        "source devel/setup.bash && python3 docker/variants.py --scans /out/scans --csv /out/variants.csv"
"""
import argparse
import csv
import glob
import os
import sys
import time

import gpflow
import numpy as np
from scipy.spatial import cKDTree

import evaluate as E

LINES = r"num_inducing_pts = 500 \n\s+initial_pts = range\(.*\n"
PAD = "\n        "
STEP = "step = int(self.dwnsmpld_pcl_size/num_inducing_pts)"
PICK = {
    "released": "initial_pts = range(0, self.dwnsmpld_pcl_size, int(self.dwnsmpld_pcl_size/num_inducing_pts) )",
    "odd": STEP + " | 1" + PAD + "initial_pts = range(0, self.dwnsmpld_pcl_size, step)",
    "jitter": STEP + PAD + "initial_pts = [i + np.random.randint(step) for i in range(0, self.dwnsmpld_pcl_size - step + 1, step)]",
    "lattice": "initial_pts = lattice(d_in, num_inducing_pts)",
}
# name: (starting points, L-BFGS iterations; 0 = the released single Adam step)
VARIANTS = {"released": ("released", 0), "odd": ("odd", 0), "jitter": ("jitter", 0), "lattice": ("lattice", 0),
            "released+lbfgs": ("released", 30), "lattice+lbfgs": ("lattice", 30)}


def lattice(d, m):
    """Indices of the input points nearest to a golden-ratio lattice over azimuth and elevation."""
    k = np.arange(m)
    az = -np.pi + 2 * np.pi * (k + 0.5) / m
    el = np.pi / 2 + np.radians(-16 + 32 * ((k * 0.6180339887) % 1))
    scale = np.array([0.09, 0.11])
    return np.unique(cKDTree(d / scale).query(np.stack([az, el], 1) / scale)[1])


def make_scout(pick, m, iters):
    scout = E.load_node("vsgp_scout", "VSGPScout", (LINES, "num_inducing_pts = %d%s%s\n" % (m, PAD, PICK[pick])))
    type(scout).sph_pcl_cb.__globals__["lattice"] = lattice
    if iters:
        def optimize():
            t0 = time.time()
            gpflow.optimizers.Scipy().minimize(scout.sgp_model.training_loss, scout.sgp_model.trainable_variables,
                                               options=dict(maxiter=iters))
            scout.sgp_trng_t = time.time() - t0
        scout.optimize_param = optimize
    return scout


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scans", required=True)
    ap.add_argument("--csv", required=True)
    ap.add_argument("--stamps", nargs="+", help="time stamps to use instead of --n-scans evenly spaced ones")
    ap.add_argument("--n-scans", type=int, default=42)
    ap.add_argument("--part", default="0/1", help="i/n: every n-th of the chosen scans, starting at i")
    ap.add_argument("--variants", nargs="+", default=list(VARIANTS), choices=list(VARIANTS))
    ap.add_argument("--inducing", type=int, nargs="+", default=[300, 500])
    args = ap.parse_args()
    files = {int(os.path.basename(f).split("_")[0]): f for f in glob.glob(os.path.join(args.scans, "*_sph.npy"))}
    stamps = sorted(files)
    if args.stamps:
        stamps = [int(s) for s in args.stamps]
    else:
        stamps = [stamps[i] for i in sorted(set(np.linspace(0, len(stamps) - 1, min(args.n_scans, len(stamps))).astype(int)))]
    i, n = (int(v) for v in args.part.split("/"))
    base = E.load_node("vsgp_base", "VSGPBase")
    base.smpld_pcl = base.oc_srfc_viz = lambda: None
    with open(args.csv, "w", newline="") as f:
        out = csv.writer(f)
        out.writerow(["stamp_ns", "variant", "inducing_setting", "inducing_sent", "downsampled", "step", "points", "rmsd", "sum_abs", "sum_sq",
                      "kept", "kept_sum_abs", "kept_sum_sq", "msg_bytes", "train_s"])
        for m in args.inducing:
            for name in args.variants:
                pick, iters = VARIANTS[name]
                scout = make_scout(pick, m, iters)
                t0, vals = time.time(), []
                for stamp in stamps[i::n]:
                    pts = np.load(files[stamp])
                    msg, t_train = E.scout_message(scout, pts)
                    p = E.base_predict(base, msg, pts[:, :2])
                    inside = pts[:, 2] < E.R_OC
                    err = np.abs(pts[:, 2].astype(float) - p["r"])[inside]
                    kept = ((p["var"] < p["thr"]) & (p["r"] > 0.4) & (p["r"] < E.R_OC))[inside]
                    size = scout.dwnsmpld_pcl_size
                    vals.append(float(np.sqrt(np.mean(err ** 2))))
                    out.writerow([stamp, name, m, len(msg.inducing_points) // 3, size, size // m, err.size, vals[-1], err.sum(),
                                  (err ** 2).sum(), kept.sum(), err[kept].sum(), (err[kept] ** 2).sum(), E.size_of(msg), t_train])
                    f.flush()
                print("[var] %3d %-15s %d scans, mean RMSD %.1f cm, %.0f s" % (m, name, len(vals), 100 * np.mean(vals),
                                                                               time.time() - t0), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
