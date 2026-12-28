#!/usr/bin/env python3
"""Record every scan of the live run: scan, transmitted message, reconstructed cloud, pose and timing."""
import argparse
import csv
import glob
import io
import json
import math
import os
import threading
import time

import numpy as np
import ros_numpy
import rospy
import yaml
from nav_msgs.msg import Odometry
from sensor_msgs.msg import PointCloud2
from std_srvs.srv import Empty
from vsgp_gen_mdl.msg import PclObsv


def size_of(msg):
    buf = io.BytesIO()
    msg.serialize(buf)
    return len(buf.getvalue())


class Recorder:
    def __init__(self, out, waypoints):
        self.out = out
        self.lock = threading.Lock()
        self.wp = waypoints
        self.wp_dist = np.full(len(waypoints), np.inf)
        self.pose = None
        self.path = []
        self.raw = {}      # stamp -> (bytes, points)
        self.sph = {}      # stamp -> (points, wall time, x, y)
        self.param = {}    # stamp -> [bytes, copies, wall time, inducing points]
        self.recon = {}    # stamp -> [points, copies, wall time]
        os.makedirs(os.path.join(out, "scans"), exist_ok=True)
        rospy.Subscriber("/ground_truth/state", Odometry, self.on_pose, queue_size=50)
        rospy.Subscriber("/mid/points", PointCloud2, self.on_raw, queue_size=50, buff_size=2 ** 26)
        rospy.Subscriber("/lfrq_sph_pcl", PointCloud2, self.on_sph, queue_size=100, buff_size=2 ** 26)
        rospy.Subscriber("/sgp_param", PclObsv, self.on_param, queue_size=1000)
        rospy.Subscriber("/sgp_smpld_pcl", PointCloud2, self.on_recon, queue_size=100, buff_size=2 ** 26)

    def on_pose(self, msg):
        p = msg.pose.pose.position
        now = msg.header.stamp.to_sec()
        with self.lock:
            self.pose = (now, p.x, p.y, p.z)
            self.wp_dist = np.minimum(self.wp_dist, np.hypot(self.wp[:, 0] - p.x, self.wp[:, 1] - p.y))
            if not self.path or now - self.path[-1][0] >= 0.5:
                self.path.append(self.pose)

    def on_raw(self, msg):
        self.raw[msg.header.stamp.to_nsec()] = (size_of(msg), msg.width * msg.height)

    def on_sph(self, msg):
        t = msg.header.stamp.to_nsec()
        a = ros_numpy.point_cloud2.pointcloud2_to_array(msg, squeeze=True)
        pts = np.stack([a["x"], a["y"], a["z"], a["intensity"]], 1).astype(np.float32)
        np.save(os.path.join(self.out, "scans", "%d_sph.npy" % t), pts)
        pose = self.pose or (0, math.nan, math.nan, math.nan)
        self.sph[t] = (len(pts), time.time(), pose[1], pose[2])

    def on_param(self, msg):
        t = msg.header.stamp.to_nsec()
        if t in self.param:
            self.param[t][1] += 1
            return
        self.param[t] = [size_of(msg), 1, time.time(), len(msg.inducing_points) // 3]
        np.savez(os.path.join(self.out, "scans", "%d_msg.npz" % t), kernel_param=np.array(msg.kernel_param),
                 noise_var=msg.noise_var, likelihood_var=msg.likelihood_var,
                 inducing_points=np.array(msg.inducing_points, dtype=np.float32))

    def on_recon(self, msg):
        t = msg.header.stamp.to_nsec()
        if t in self.recon:
            self.recon[t][1] += 1
            return
        self.recon[t] = [msg.width * msg.height, 1, time.time()]

    def write(self, sim, wall):
        with open(os.path.join(self.out, "live_scans.csv"), "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["stamp_ns", "x", "y", "points", "raw_bytes", "msg_bytes", "msg_copies", "inducing",
                        "recon_points", "recon_copies", "scout_latency_s", "base_latency_s"])
            for t in sorted(self.sph):
                n, t0, x, y = self.sph[t]
                m = self.param.get(t)
                r = self.recon.get(t)
                w.writerow([t, "%.3f" % x, "%.3f" % y, n, self.raw.get(t, ("",))[0]] +
                           ([m[0], m[1], m[3]] if m else ["", 0, ""]) + ([r[0], r[1]] if r else ["", 0]) +
                           ["%.3f" % (m[2] - t0) if m else "", "%.3f" % (r[2] - m[2]) if r and m else ""])
        with open(os.path.join(self.out, "path.csv"), "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["t", "x", "y", "z"])
            w.writerows(self.path)
        xy = np.array(self.path)[:, 1:3]
        info = dict(sim_s=sim, wall_s=wall, real_time_factor=sim / wall, raw_scans=len(self.raw),
                    raw_bytes_all=sum(v[0] for v in self.raw.values()), matched_scans=len(self.sph),
                    scout_scans=len(self.param), base_scans=len(self.recon),
                    path_m=float(np.linalg.norm(np.diff(xy, axis=0), axis=1).sum()),
                    waypoint_min_dist=[round(float(d), 3) for d in self.wp_dist],
                    waypoints_within_2m=int((self.wp_dist < 2.0).sum()))
        with open(os.path.join(self.out, "live.json"), "w") as f:
            json.dump(info, f, indent=1)
        return info


def stalled(path, seconds=8.0, metres=0.3):
    """The robot has not moved: way-points used up, or stopped by a wall."""
    recent = np.array([p for p in path[-60:] if p[0] >= path[-1][0] - seconds])
    if path[-1][0] - path[0][0] < 20 or recent[-1, 0] - recent[0, 0] < 0.8 * seconds:
        return False
    return np.ptp(recent[:, 1]) < metres and np.ptp(recent[:, 2]) < metres


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--waypoints", required=True)
    ap.add_argument("--sim-limit", type=float, default=420)
    ap.add_argument("--wall-limit", type=float, default=5400)
    ap.add_argument("--drain", type=float, default=3600, help="wall seconds to let the nodes finish their queues")
    args = ap.parse_args()
    wps = []
    for i in range(1, len(glob.glob(os.path.join(args.waypoints, "pose*.yaml"))) + 1):
        with open(os.path.join(args.waypoints, "pose%d.yaml" % i)) as f:
            p = yaml.safe_load(f)["position"]
        wps.append((p["x"], p["y"]))
    rospy.init_node("scan_recorder", disable_signals=True)
    rec = Recorder(args.out, np.array(wps))
    begin = time.time()
    while rec.pose is None and time.time() - begin < 300:
        time.sleep(0.5)
    if rec.pose is None:
        raise SystemExit("[rec] no robot pose after 300 s")
    wall0, sim0 = time.time(), rec.pose[0]
    last = 0
    while True:
        time.sleep(1.0)
        sim, wall = rec.pose[0] - sim0, time.time() - wall0
        if wall - last > 30:
            last = wall
            print("[rec] wall %.0f s sim %.1f s RTF %.3f pos (%.1f, %.1f) wp<2m %d raw %d matched %d scout %d base %d" % (
                wall, sim, sim / wall, rec.pose[1], rec.pose[2], (rec.wp_dist < 2).sum(), len(rec.raw), len(rec.sph),
                len(rec.param), len(rec.recon)), flush=True)
        with rec.lock:
            path = list(rec.path)
        at_end = np.hypot(*(rec.wp[-1] - rec.pose[1:3])) < 0.6 and (rec.wp_dist < 2).sum() >= 0.9 * len(wps)
        reason = ("simulated time limit" if sim > args.sim_limit else "wall time limit" if wall > args.wall_limit else
                  "last way-point reached" if at_end else "robot stopped moving" if stalled(path) else "")
        if reason:
            break
    rospy.ServiceProxy("/gazebo/pause_physics", Empty)()
    rec.write(sim, wall)
    print("[rec] drive finished (%s), simulation paused; waiting for the scout and base queues" % reason, flush=True)
    stop = time.time() + args.drain
    while time.time() < stop and len(rec.recon) < len(rec.sph):
        time.sleep(1.0)
    info = rec.write(sim, wall)
    print("[rec] " + json.dumps({k: v for k, v in info.items() if k != "waypoint_min_dist"}), flush=True)
    os._exit(0)


if __name__ == "__main__":
    main()
