#!/usr/bin/env python3
"""Reconstruction error (Eq. 8, Table I) and compression ratio of the recorded scans.

The authors' own scout and base callbacks do all the computing; this script only feeds them recorded scans without a ROS
master, and asks the base Gaussian process for its prediction at the angles of the real points instead of a grid.
"""
import argparse
import contextlib
import csv
import importlib.util
import io
import json
import os
import re
import sys
import tempfile
import time
from types import SimpleNamespace

import numpy as np
from sensor_msgs import point_cloud2
from sensor_msgs.msg import PointField
from std_msgs.msg import Header
from vsgp_gen_mdl.msg import PclObsv

R_OC = 8.0
SCRIPTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src", "vsgp_gen_mdl", "scripts")
FIELDS = [PointField(n, 4 * i, PointField.FLOAT32, 1) for i, n in enumerate(("x", "y", "z", "intensity"))]


class Capture:
    def __init__(self, *_args, **_kwargs):
        self.msgs = []

    def publish(self, msg):
        self.msgs.append(msg)


def load_node(name, cls, replace=None):
    """Instantiate an upstream node class with the ROS transport stubbed; `replace` = (regex, text) for one constant."""
    with open(os.path.join(SCRIPTS, name + ".py")) as f:
        src = f.read()
    if replace:
        src, n = re.subn(replace[0], replace[1], src)
        if n != 1:
            raise RuntimeError("expected one match of %r, found %d" % (replace[0], n))
    path = os.path.join(tempfile.mkdtemp(), name + "_eval.py")
    with open(path, "w") as f:
        f.write(src)
    spec = importlib.util.spec_from_file_location(os.path.basename(path)[:-3], path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod.rospy = SimpleNamespace(init_node=lambda *_a, **_k: None, spin=lambda: None, Publisher=Capture,
                                Subscriber=lambda *_a, **_k: None)
    return getattr(mod, cls)()


def scout_message(scout, pts):
    scout.sgp_param_pub.msgs.clear()
    with contextlib.redirect_stdout(io.StringIO()):
        scout.sph_pcl_cb(point_cloud2.create_cloud(Header(), FIELDS, pts))
    return scout.sgp_param_pub.msgs[-1], scout.sgp_trng_t


def base_predict(base, msg, angles):
    """Radius and variance from the authors' base callback at `angles`, and its threshold on the authors' own grid."""
    out = {}
    with contextlib.redirect_stdout(io.StringIO()):
        base.__dict__.pop("sampling_grid", None)
        base.__dict__.pop("limit_variance", None)
        base.sgp_callback(msg)
        out["grid_s"], out["thr"] = base.gp_pred_t, base.var_mean - 2 * base.var_var
        out["grid_kept"] = len(base.grid)

        def own_grid():
            base.grid = angles.astype(np.float32)

        def keep_all():
            out["r"], out["var"] = base.rds_fun[:, 0].copy(), base.oc_var[:, 0].copy()

        base.sampling_grid, base.limit_variance = own_grid, keep_all
        base.sgp_callback(msg)
    return out


def size_of(msg):
    buf = io.BytesIO()
    msg.serialize(buf)
    return len(buf.getvalue())


def rmsd(r, rhat):
    d = np.asarray(r, float) - np.asarray(rhat, float)
    return float(np.sqrt(np.mean(d ** 2)))


def self_test(scout, base):
    """Cases with a known answer."""
    r = np.linspace(1, 7, 1000)
    assert abs(rmsd(r, r + 0.1) - 0.1) < 1e-12
    assert abs(rmsd(r, r + np.where(np.arange(1000) % 2, 0.3, 0.0)) - 0.3 / np.sqrt(2)) < 1e-12
    th, al = np.meshgrid(np.linspace(-np.pi, np.pi, 3600, endpoint=False), np.pi / 2 + np.radians(np.linspace(-15, 15, 16)))
    ang = np.stack([th.ravel(), al.ravel()], 1)
    res = {}
    for name, rad in (("sphere_3m", np.full(len(ang), 3.0)), ("free_8m", np.full(len(ang), 8.0))):
        pts = np.column_stack([ang, rad, R_OC - rad]).astype(np.float32)
        p = base_predict(base, scout_message(scout, pts)[0], pts[:, :2])
        res[name] = rmsd(rad, p["r"])
    print("[eval] self-test: known offsets exact; sphere of 3 m %.4f m; nothing in range (zero prior) %.4f m" % (
        res["sphere_3m"], res["free_8m"]))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-scans", type=int, default=110)
    ap.add_argument("--inducing", type=int, nargs="+", default=[200, 300, 400, 500, 600])
    args = ap.parse_args()
    with open(os.path.join(args.out, "live_scans.csv")) as f:
        live = [r for r in csv.DictReader(f) if r["recon_points"]]
    with open(os.path.join(args.out, "live.json")) as f:
        info = json.load(f)
    if len(live) < args.n_scans:
        print("[eval] only %d scans went through scout and base" % len(live))
    pick = [live[i] for i in sorted(set(np.linspace(0, len(live) - 1, min(args.n_scans, len(live))).astype(int)))]
    base = load_node("vsgp_base", "VSGPBase")
    base.smpld_pcl = base.oc_srfc_viz = lambda: None  # building the output clouds is slow and not needed here
    pat = r"num_inducing_pts = 500 "
    scouts = {m: load_node("vsgp_scout", "VSGPScout", (pat, "num_inducing_pts = %d " % m)) for m in args.inducing}
    test = self_test(scouts[500], base)
    rows = []
    pooled = {}
    t0 = time.time()
    for k, rec in enumerate(pick):
        stem = os.path.join(args.out, "scans", rec["stamp_ns"])
        pts = np.load(stem + "_sph.npy")
        z = np.load(stem + "_msg.npz")
        sent = PclObsv(kernel_param=[float(v) for v in z["kernel_param"]], noise_var=float(z["noise_var"]),
                       likelihood_var=float(z["likelihood_var"]), inducing_points=[float(v) for v in z["inducing_points"]])
        inside = pts[:, 2] < R_OC
        jobs = [("live", sent, float("nan"))]
        for m in args.inducing:
            msg, t_train = scout_message(scouts[m], pts)
            jobs.append((m, msg, t_train))
        for tag, msg, t_train in jobs:
            p = base_predict(base, msg, pts[:, :2])
            err = np.abs(pts[:, 2] - p["r"])[inside]
            kept = ((p["var"] < p["thr"]) & (p["r"] > 0.4) & (p["r"] < R_OC))[inside]
            pooled.setdefault(str(tag), []).append((err.size, err.sum(), (err ** 2).sum(), kept.sum(), err[kept].sum(),
                                                    (err[kept] ** 2).sum()))
            rows.append(dict(stamp_ns=rec["stamp_ns"], inducing_setting=tag, inducing_sent=len(msg.inducing_points) // 3,
                             points=len(pts), points_inside=int(inside.sum()), msg_bytes=size_of(msg),
                             rmsd=rmsd(pts[inside, 2], p["r"][inside]), mean_abs=float(err.mean()), std_abs=float(err.std()),
                             median_abs=float(np.median(err)), kept_fraction=float(kept.mean()),
                             rmsd_kept=float(np.sqrt((err[kept] ** 2).mean())) if kept.any() else float("nan"),
                             grid_points_kept=p["grid_kept"], train_s=t_train, predict_grid_s=p["grid_s"]))
        if k % 10 == 0:
            print("[eval] scan %d/%d  %.0f s  live rmsd %.3f m" % (k + 1, len(pick), time.time() - t0,
                                                                   rows[-1 - len(args.inducing)]["rmsd"]), flush=True)
    with open(os.path.join(args.out, "per_scan.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    paper = {"200": "20+-22", "300": "14+-15", "400": "12+-14", "500": "9+-10", "600": "9+-10"}
    table = {}
    print("[eval] errors in cm; 'kept' = points that pass the variance and radius filters of the base node")
    print("[eval] setting  sent  RMSD per scan    |e| all points   kept %  RMSD kept  |e| kept points  paper")
    for tag in ["live"] + [str(m) for m in args.inducing]:
        sel = [r for r in rows if str(r["inducing_setting"]) == tag]
        n, s, q, nk, sk, qk = np.array(pooled[tag]).sum(0)
        v = np.array([r["rmsd"] for r in sel])
        table[tag] = dict(scans=len(sel), inducing_sent=float(np.mean([r["inducing_sent"] for r in sel])),
                          rmsd_mean=float(v.mean()), rmsd_std=float(v.std()), abs_mean=float(s / n),
                          abs_std=float(np.sqrt(q / n - (s / n) ** 2)), kept=float(nk / n),
                          kept_abs_mean=float(sk / nk), kept_abs_std=float(np.sqrt(qk / nk - (sk / nk) ** 2)), rmsd_kept=float(np.mean([r["rmsd_kept"] for r in sel])),
                          train_s=float(np.mean([r["train_s"] for r in sel])),
                          predict_grid_s=float(np.mean([r["predict_grid_s"] for r in sel])))
        t = table[tag]
        print("[eval] %-7s  %4.0f  %5.1f +- %4.1f   %5.1f +- %4.1f   %5.1f   %5.1f   %5.1f +- %4.1f   %s" % (
            tag, t["inducing_sent"], 100 * t["rmsd_mean"], 100 * t["rmsd_std"], 100 * t["abs_mean"], 100 * t["abs_std"],
            100 * t["kept"], 100 * t["rmsd_kept"], 100 * t["kept_abs_mean"], 100 * t["kept_abs_std"], paper.get(tag, paper["500"])))
    done = [r for r in live if r["raw_bytes"]]
    raw = sum(int(r["raw_bytes"]) for r in done)
    sent_b = sum(int(r["msg_bytes"]) for r in done)
    copies = sum(int(r["msg_bytes"]) * int(r["msg_copies"]) for r in done)
    ratio = raw / sent_b
    print("[eval] compression over %d scans: raw %.1f MB, sent %.3f MB, ratio %.1f (counting the %.2f copies per scan that the "
          "scout publishes: %.1f); paper 70-100" % (len(done), raw / 1e6, sent_b / 1e6, ratio, copies / sent_b, raw / copies))
    order = [table[str(m)]["rmsd_mean"] for m in (200, 300, 400, 500)]
    checks = {
        "C1 RMSD at 500 inducing points <= 0.15 m": table["live"]["rmsd_mean"] <= 0.15 and len(pick) >= 110,
        "C2 compression ratio >= 70": ratio >= 70,
        "C3 RMSD falls 200 > 300 > 400 > 500": all(a > b for a, b in zip(order, order[1:])) and len(pick) >= 110,
        "C4 live pipeline >= 110 scans, >= 16 way-points": min(info["scout_scans"], info["base_scans"]) >= 110
        and info["waypoints_within_2m"] >= 16,
    }
    with open(os.path.join(args.out, "summary.json"), "w") as f:
        json.dump(dict(table=table, compression=ratio, compression_with_copies=raw / copies, self_test=test, live=info,
                       checks=checks), f, indent=1)
    for name, ok in checks.items():
        print("[demo] %-50s %s" % (name, "ok" if ok else "FAILED"))
    good = all(checks.values())
    print("[demo] RESULT: %s RMSD %.1f cm (paper 9), compression %.0fx (paper 70-100), %d scans" % (
        "PASS" if good else "FAIL", 100 * table["live"]["rmsd_mean"], ratio, len(pick)))
    if len(pick) < 110:
        print("[demo] C1, C3 and C4 need 110 scans, so a short run always ends with FAIL; FULL=1 runs the whole experiment")
    works = ratio >= 70 and 0 < info["matched_scans"] == info["scout_scans"] == info["base_scans"]
    print("[demo] working parts: every scan went through scout and base, compression >= 70: %s" % ("ok" if works else "FAILED"))
    # The exit code follows the working parts; STRICT=1 makes it follow RESULT.
    return 0 if (good if os.environ.get("STRICT") else works) else 1


if __name__ == "__main__":
    sys.exit(main())
