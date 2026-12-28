---
venue: ICRA
year: 2023
repo: mahmoud-a-ali__vsgp_pcl
url: https://github.com/mahmoud-a-ali/vsgp_pcl
commit: 775f1ab
paper: "Light-Weight Pointcloud Representation with Sparse Gaussian Process"
languages: Python (GPflow, TensorFlow), C++
ros: ROS 1 Noetic
upstream_docker: none
replication_files: Dockerfile, .dockerignore, docker/ (demo.launch, record_scans.py, evaluate.py, run_demo.sh, variants.py)
base_image: "osrf/ros:noetic-desktop-full"
gpu_required: optional
data: "bundled: the simulated mine tunnel (ClearPath inspection world), robot, LiDAR and way-points are in the repository"
demo: "drives the simulated Jackal through the mine tunnel with the authors' scout and base nodes live, then measures the reconstruction error (Eq. 8, Table I) and the compression ratio"
run_command: "docker build -t osrr/mahmoud-a-ali__vsgp_pcl:demo . && docker run --rm --cpus=2 --memory=24g osrr/mahmoud-a-ali__vsgp_pcl:demo"
result: partial
result_detail: "Whole tunnel driven, 140 scans through both nodes. Compression 170x per scan, 85x as published because each message is sent twice (paper 70-100x). RMSD at 500 inducing points 28.3 cm over all points (own criterion 15 cm: FAIL); mean error of the points the base node keeps 12.4 +- 15.2 cm (paper 9 +- 10). Table I trend not reproduced with the released point selection (300 worse than 200, 600 worse than 500); with evenly spread points it is (20, 14, 13, 12, 12 cm; paper 20, 14, 12, 9, 9)"
fixes: "jackal_base left out of the build (real robot drivers); TensorFlow 2.4.4 and GPflow 2.2.1 pinned; ROS apt source replaced; launch without Gazebo GUI and RViz; way-point requests throttled to 1 Hz because way-points were skipped; author's home path linked"
image_size: 5.5 GB
build_minutes: 4
work_minutes: 220
date: "2026-12-28"
---

## Summary

The paper compresses each LiDAR scan into about 500 inducing points of a sparse Gaussian process and rebuilds the scan at the
receiver. The repository holds the whole experiment: simulated mine tunnel, robot, LiDAR, way-points and both nodes. It has no
evaluation code, so the metric is ours, written from Eq. 8.

Everything ran live and headless. The robot drove the whole tunnel and all 140 synchronised scans went through both nodes.
The compression claim holds. The accuracy does not reach our criterion: 28.3 cm RMSD over all points against a limit of 15 cm
(paper 9 cm). Measured only on the points that the base node keeps, as mean absolute error, it is 12.4 +- 15.2 cm, near the
paper's 9 +- 10 cm.

## Repository

- `src/vsgp_gen_mdl`: `oc_srfc_proj.cpp` (scan to occupancy surface), `vsgp_scout.py` (sparse GP, sends the message),
  `vsgp_base.py` (rebuilds the scan)
- `src/waypts_nav_pid`: 32 way-points of the tunnel and a PID follower
- `src/cpr_gazebo`, `src/jackal_pkgs`: inspection world, Jackal and VLP-16 simulation
- No issues. Branch `dev` differs only in `.gitignore`; branch `no_comm` adds a single-node version with 400 inducing points.
  Neither has data, a metric or the GMM baseline.

## Steps

1. **Target.** Table I / Fig. 5a (RMSD against the number of inducing points) and the compression ratio (70 to 100 times; 96 in
   simulation). Criterion written before the first build and not changed since:
   - C1: 500 inducing points, at least 110 tunnel scans, mean per-scan RMSD over all points at most 15 cm (the paper says 500
     points were chosen to keep the deviation under 15 cm)
   - C2: raw bytes / message bytes at least 70
   - C3: RMSD falls strictly over 200 > 300 > 400 > 500 inducing points
   - C4: at least 110 scans through both live nodes, at least 16 of 32 way-points passed within 2 m
2. **Build.** At most 2 jobs. The full workspace stops at `jackal_base`, which wants `nmea_msgs` and other real-robot packages;
   only the simulation packages are built. pip needed `tensorboard==2.4.1` and `google-auth<2`: newer ones pull a `cryptography`
   that breaks Ubuntu 20.04's pip.
3. **Live run.** A 20 s trial worked at the first attempt. Three longer runs were stopped before any evaluation:
   - first: stopped because the 20 min allowed for the base node's queue was too short (it needs about 6 to 9 s per message on
     two shared cores, and gets every message twice). Its 122 scans were later used as a second drive;
   - second: the robot missed the last way-points and stood still against a wall; a standstill check was added;
   - third: way-points 7 to 11 were sent within one instant and the robot drove into a wall. The follower asks for a way-point on
     every odometry message, and `send_waypts.py` answers each request until the first goal arrives. The demo passes these
     requests at 1 Hz; both scripts are unmodified.
4. **Metric check.** Constant offsets give the exact RMSD. Rerunning the authors' scout class offline on 87 recorded scans of two
   drives gives messages identical to the live ones (difference 0.0), so the offline evaluation is the live method.
5. **Diagnostics after the FAIL**, none of which changes the criterion: second drive, scout posterior, a nearest-neighbour
   baseline, longer optimisation, evenly spread inducing points.

## Result

```
[rec] drive finished (last way-point reached), simulation paused; waiting for the scout and base queues
[eval] setting  sent  RMSD per scan    |e| all points   kept %  RMSD kept  |e| kept points  paper
[eval] live      532   28.3 +-  3.6    17.4 +- 22.6    78.8    19.5    12.4 +- 15.2   9+-10
[eval] 200       204   66.6 +- 26.5    42.9 +- 57.1    55.6    35.5    25.8 +- 25.2   20+-22
[eval] 300       310  129.5 +- 89.7    84.0 +- 131.9    55.7    40.8    28.8 +- 30.9   14+-15
[eval] 400       417   37.9 +-  9.9    22.2 +- 32.5    71.2    21.1    14.0 +- 16.1   12+-14
[eval] 500       532   28.3 +-  3.6    17.4 +- 22.6    78.8    19.5    12.4 +- 15.2   9+-10
[eval] 600       634   43.9 +- 14.1    27.3 +- 37.4    71.5    25.2    16.6 +- 19.0   9+-10
[eval] compression over 140 scans: raw 154.8 MB, sent 0.909 MB, ratio 170.3 (counting the 2.00 copies per scan that the scout publishes: 85.2); paper 70-100
[demo] C1 RMSD at 500 inducing points <= 0.15 m           FAILED
[demo] C2 compression ratio >= 70                         ok
[demo] C3 RMSD falls 200 > 300 > 400 > 500                FAILED
[demo] C4 live pipeline >= 110 scans, >= 16 way-points    ok
[demo] RESULT: FAIL RMSD 28.3 cm (paper 9), compression 170x (paper 70-100), 110 scans
```

(errors in cm; "kept" = points passing the base node's variance and radius filters)

| Quantity | Paper | Ours |
| --- | --- | --- |
| Error, 500 inducing points | 9 +- 10 cm (Table I) | RMSD 28.3 cm all points; mean error 12.4 +- 15.2 cm kept points |
| Raw scan / message | about 750 KB / 6 KB (Fig. 2) | 1106 KB / 6.5 KB (mean) |
| Compression | 96x simulation, 70x real robot | 170x per scan; 85x with the double sending |
| Path in the tunnel | about 135 m | 144 m, 32 of 32 way-points (largest miss 0.34 m) |
| Training time, 500 points | about 70 ms (GPU, Fig. 5c) | 405 ms median (2 shared CPU cores) |
| Prediction time | about 43 ms for 57,600 points (GPU, Fig. 5d) | 6.2 s median for the code's 191,000-point grid (CPU) |

The simulation ran at 0.21 times real time (147.9 s in 695 s).

**Second drive** (40 of its 122 scans): RMSD 28.1 cm over all points, kept points 12.6 +- 15.0 cm. The result is repeatable.

**The method does add something.** Taking the range of the nearest of the same raw points, without a GP, gives 41.7 cm RMSD where
the GP gives 28.3 cm (47 scans).

**What "RMSD 9 +- 10" means is not stated.** A spread larger than the mean suggests a mean over points of the absolute
deviation, not a mean of per-scan RMSD, and the rebuilt cloud contains only the kept points. That reading brings our number
closest, but it was chosen after seeing the results.

**Why Table I's trend fails with the released code.** The scout takes every `int(N / M)`-th point of a list sorted by azimuth, with
16 rings per azimuth (`vsgp_scout.py:155`). When that step is 8, 16 or 24 the points clump on a few rings at a time and leave gaps:

| Inducing points | Step | Scans | RMSD |
| --- | --- | --- | --- |
| 300 | 16 | 50 | 223 cm |
| 300 | 15, 17, 18 | 56 | 37 to 61 cm |
| 600 | 8 | 78 | 50 cm |
| 600 | 6, 7, 9 | 32 | 27 to 29 cm |

The paper asks for "evenly distributed locations". With raw points picked close to an even lattice (our change, 14 scans) the
kept-point error follows Table I:

| Inducing points | Paper | Even lattice, kept points | Even lattice, RMSD all points |
| --- | --- | --- | --- |
| 200 | 20 +- 22 cm | 20.4 +- 20.1 cm | 41.2 cm |
| 300 | 14 +- 15 cm | 14.0 +- 16.3 cm | 29.5 cm |
| 400 | 12 +- 14 cm | 12.7 +- 15.7 cm | 26.4 cm |
| 500 | 9 +- 10 cm | 12.2 +- 15.3 cm | 25.4 cm |
| 600 | 9 +- 10 cm | 12.0 +- 15.4 cm | 24.5 cm |

At the released setting of 500 points none of our 110 scans hit a bad step. Scans of about 40,000 to 45,000 points would (step 8); one
of the 140 recorded scans is of this size, but it is not among the 110 (see "Test of this branch").

**The optimisation is a single Adam step.** It moves no inducing point by more than 0.001 rad. With 30 L-BFGS iterations
instead (our change, 10 scans) the RMSD over all points falls from 29.0 to 20.6 cm and the kept-point mean from 12.6 to 9.1 cm
(spread 17.4 cm). Whether the paper's numbers used more iterations is not known; its 70 ms training time suggests few.

## How to reproduce

```
git clone -b osrr-replication https://github.com/OpenSourceRoboticsRepos/mahmoud-a-ali__vsgp_pcl.git
cd mahmoud-a-ali__vsgp_pcl
docker build -t osrr/mahmoud-a-ali__vsgp_pcl:demo .
docker run --rm --cpus=2 --memory=24g -v <out>:/out -e VSGP_OUT=/out osrr/mahmoud-a-ali__vsgp_pcl:demo
```

In this branch the default is a short run; add `-e FULL=1` for the run described here.

`<out>` must be writable by uid 1000. It receives `live_scans.csv`, `per_scan.csv`, `path.csv`, `summary.json` and the scans. The
full run takes about two hours on two shared cores. `-e SKIP_LIVE=1` repeats only the evaluation.

## Limitations / notes

- The LiDAR range in the repository is 8 m; the paper says 10 m. The repository's value was used.
- The metric script is ours; the authors published none. The GMM baseline is not in the repository and was not compared.
- Only 140 of 933 scans reached the scout: the projection node needs scan and pose with exactly equal time stamps. No scan that
  reached the scout was lost.
- `pub_sgp_param()` is called twice per scan (`vsgp_scout.py:178` and `:186`), so the link carries double the data and the base
  does its work twice.
- The paper's variance threshold uses the standard deviation; the code uses the variance (`vsgp_base.py:241`, with the square
  root commented out).
- GPU timing was not tried. Simulation only; the real-robot experiment has no published data.
- Containers ran with 2 CPUs, 24 GB and no GPU on a shared host, so timings are indicative.
- The final image was checked as shipped with a 12 s drive and 2 scans: it runs to the end (and prints FAIL, as it must with fewer than 110 scans).

## Reviewer note (2026-12-28)

- The rebuilt scans were computed again from the 110 stored messages with a separate implementation of the Gaussian process (numpy, no code of the repository). On 15 scans with all points the RMSD differs by less than 0.01 cm; on all 110 scans with every seventh point it is 28.3 +- 3.7 cm. The compression (170x per scan, 85x with the double sending, 140 scans) agrees too.
- The effect of the point selection is confirmed from the scans: with 300 points the 50 scans with step 16 have 223 cm, those with other steps 37 to 61 cm; with 600 points the 78 scans with step 8 have 50 cm, the others 27 to 29 cm; with the released 500 points no scan has step 8 or 16.
- `partial` stays: C1 and C3 of the preset criterion are missed. The even point lattice and the longer optimisation are changed code, on 14 and 10 scans.

## Test of this branch

Same computer as above, on the same day (2 CPU cores, 16 GB, no GPU, shared with other jobs).

**Changes to the files of the replication.** `run_demo.sh` now makes a short run by default; `-e FULL=1` gives the full one. The
exit code follows the working parts (every scan goes through both nodes, compression at least 70); `-e STRICT=1` makes it follow the
criterion. The criterion and its printed lines are unchanged. `docker/variants.py` is new.

Both commands were run completely, with the image built from a fresh clone of the branch (afterwards only comments and this log changed):

| | Short run (default) | `FULL=1` |
| --- | --- | --- |
| Time | 18.5 min | 1 h 45 min |
| Scans through both nodes / evaluated | 37 / 10 | 126 / 110 |
| Way-points within 2 m | 10 | 32 of 32 |
| RMSD at 500 points, all points | 35.1 +- 21.0 cm | 27.7 +- 3.4 cm |
| Kept points at 200, 300, 400, 500, 600 | 26.4, 28.9, 14.5, 14.1, 17.8 cm | 25.9, 31.5, 14.1, 12.5, 17.1 cm |
| Compression, one / two messages per scan | 163x / 82x | 169x / 84x |
| Criterion | FAIL (needs 110 scans) | FAIL (C1 and C3, as before) |
| Exit code (working parts) | 0 | 0 |

The full run is a new drive and repeats the results above. The large spread of the short run comes from few scans and an outlier; its
scans were not kept, so the cause was not checked.

### Other choices of the inducing points, and a longer optimisation

The two diagnostics above had 14 and 10 scans. They were repeated with their combination on 42 scans, evenly spaced over the 140 stored
ones. Variants, scans and decision rules were written before the first run. Eight of the 42 scans had been used before; without them
no value below changes by more than 1 cm, except the released code at 300 points (127.3 instead of 119.3 cm). Everything except
"released" is our change. Errors in cm; "kept" is the mean absolute error of the points that the base node keeps.

| Points | Variant | RMSD, all points | Kept | Paper |
| --- | --- | --- | --- | --- |
| 300 | released | 119.3 | 28.7 +- 32.1 | 14 +- 15 |
| 300 | odd step | 54.5 | 19.2 +- 20.2 | |
| 300 | one random point per step | 44.1 | 17.0 +- 18.8 | |
| 300 | even lattice | 30.1 | 14.1 +- 17.4 | |
| 300 | released, 30 L-BFGS iterations | 23.4 | 10.7 +- 17.2 | |
| 300 | even lattice, 30 L-BFGS iterations | 23.8 | 12.0 +- 18.7 | |
| 500 | released | 28.3 | 12.6 +- 15.5 | 9 +- 10 |
| 500 | odd step | 28.8 | 12.8 +- 15.8 | |
| 500 | one random point per step | 30.4 | 13.2 +- 15.8 | |
| 500 | even lattice | 26.0 | 12.4 +- 16.2 | |
| 500 | released, 30 L-BFGS iterations | 19.6 | 9.0 +- 16.5 | |
| 500 | even lattice, 30 L-BFGS iterations | 19.9 | 9.8 +- 17.0 | |

- **Even lattice at all five sizes**, kept points: 20.7, 14.1, 12.8, 12.4, 12.2 cm (paper 20, 14, 12, 9, 9). It is within 2 cm of the paper at 200,
  300 and 400 points, and not at 500 and 600. The lattice sends about 4 % fewer points than asked at 500 (482), because equal ones are merged.
- **30 L-BFGS iterations** lower the RMSD on all 42 scans, at 300 and at 500 points, from both starts. The even start brings nothing more then.
  The price is time: a median of 10.8 s per scan instead of 0.4 s at 500 points (one CPU thread).
- **No variant reaches our limit of 15 cm RMSD over all points** as a mean. The released code still fails the criterion.

### Step 8 at the released 500 points

One scan of the 140 has 43,234 points, so step 8 (it was not among the 110 evaluated). Three other stored drives, all stopped early, have one
such scan each. The drive of the
full run above has one too; it was tested afterwards. A sixth stored drive has none. All five are close to the start of the path, so this is one place and not five
independent ones.

| Scan | Raw points | Released | Odd step | Even lattice | Released, scan before / after |
| --- | --- | --- | --- | --- | --- |
| drive of the replication | 43,234 | 55.5 | 33.5 | 28.6 | 32.0 / 26.2 |
| stopped drive 1 | 43,337 | 53.6 | 30.6 | 28.3 | 31.1 / 25.0 |
| stopped drive 2 | 42,053 | 67.6 | 32.6 | 30.8 | 29.1 / 27.0 |
| 20 s trial | 42,435 | 63.6 | 31.4 | 30.6 | 29.2 / 25.1 |
| full run of this branch | 42,833 | 42.6 | 32.7 | 30.3 | 31.0 / 33.1 |

(RMSD over all points in cm.) The node keeps one of ten azimuths and then uses `int(N / 500)` as the step, so step 8 means 40,000 to 44,999 raw points.

The smallest change that passed our rules is to make the step odd (`| 1` after the `int(...)` of line 155). At 300 points it brings the 17
scans with step 16 from 217.7 to 57.4 cm. At 500 points it costs 0.4 cm on average, because step 10 becomes 11 and fewer points are sent
(509 instead of 533). One random point per step was better at 300, but 2 cm worse at 500.

### Variance threshold

The code uses `mean - 2 * variance` and the paper names the standard deviation. On 10 scans the released rule keeps
63 to 78 % of the grid, near the share of real returns (67 to 95 % of the 57,600 beams), and `mean - 2 * std` would keep nothing. So the released factor fits the variance, and
this is not a problem of the code.

Addition to "Why Table I's trend fails" above: the clumping matters with the released single optimiser step. With 30 L-BFGS iterations the
same starts give good results (300 points, step 16: 23.2 cm).
