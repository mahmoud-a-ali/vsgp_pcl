# vsgp_pcl (Ali and Liu, "Light-Weight Pointcloud Representation with Sparse Gaussian Process", ICRA 2023)
# on ROS 1 Noetic / Ubuntu 20.04 / Gazebo 11, CPU only, headless.
#
# Build:   docker build -t osrr/mahmoud-a-ali__vsgp_pcl:demo .
#
# Demo:    drives the simulated Jackal with its VLP-16 into the mine tunnel of the cpr_inspection world along the
#          authors' way-points, with the authors' occupancy-surface, scout and base nodes running live, records every
#          scan, then evaluates the reconstruction error (Eq. 8, Table I) and the compression ratio.
#              docker run --rm --cpus=2 --memory=16g osrr/mahmoud-a-ali__vsgp_pcl:demo
#          By default 30 s of simulated time and 10 scans (about 20 minutes). The criterion needs 110 scans, so this prints "RESULT: FAIL";
#          the exit code is 0 if every scan went through both nodes and the compression is at least 70.
#          -e FULL=1            the whole tunnel and 110 scans (about two hours on two cores)
#          -e STRICT=1          exit code 0 only with "RESULT: PASS"
#          -v <out>:/out -e VSGP_OUT=/out   keep the results (<out> must be writable by uid 1000)
#          -e SKIP_LIVE=1       evaluate the scans already in VSGP_OUT
#          other: SIM_LIMIT (s of simulated time), N_SCANS, WALL_LIMIT (s of wall time for the drive, default 5400)
#          docker/variants.py compares other choices of the inducing points on recorded scans (see its header).

FROM osrf/ros:noetic-desktop-full

ENV DEBIAN_FRONTEND=noninteractive

# The image's ROS apt source may be snapshots.ros.org, which answers 403: use packages.ros.org with the current key.
RUN rm -f /etc/apt/sources.list.d/ros1-snapshots.list /etc/apt/sources.list.d/ros1-latest.list \
    && apt-get update && apt-get install -y --no-install-recommends curl ca-certificates \
    && curl -fsSL https://raw.githubusercontent.com/ros/rosdistro/master/ros.key \
       -o /usr/share/keyrings/ros-archive-keyring.gpg \
    && echo "deb [signed-by=/usr/share/keyrings/ros-archive-keyring.gpg] http://packages.ros.org/ros/ubuntu focal main" \
       > /etc/apt/sources.list.d/ros1-latest.list \
    && apt-get update && apt-get install -y --no-install-recommends \
        python3-catkin-tools python3-pip python3-pcl \
        ros-noetic-ros-numpy ros-noetic-message-to-tf ros-noetic-hector-gazebo-plugins \
        ros-noetic-gazebo-ros-control ros-noetic-diff-drive-controller ros-noetic-joint-state-controller \
        ros-noetic-twist-mux ros-noetic-interactive-marker-twist-server ros-noetic-lms1xx \
        ros-noetic-pointgrey-camera-description ros-noetic-robot-localization ros-noetic-teleop-twist-joy \
    && rm -rf /var/lib/apt/lists/*

# The paper names TensorFlow 2.4 and GPflow 2; --no-deps keeps GPflow from pulling the GPU build of TensorFlow.
RUN pip3 install --no-cache-dir numpy==1.19.5 scipy==1.5.4 tensorflow-cpu==2.4.4 tensorboard==2.4.1 "google-auth<2" "protobuf<3.21" \
        tensorflow-probability==0.12.2 tabulate==0.8.9 multipledispatch==0.6.0 deprecated==1.2.13 packaging==21.3 \
    && pip3 install --no-cache-dir --no-deps gpflow==2.2.1

COPY . /ws
WORKDIR /ws
# Only what the simulation needs: jackal_base and jackal_bringup want the drivers of the real robot.
RUN . /opt/ros/noetic/setup.sh \
    && catkin config --extend /opt/ros/noetic --cmake-args -DCMAKE_BUILD_TYPE=Release \
    && MAKEFLAGS=-j2 catkin build -j2 -p1 --no-status \
        vsgp_gen_mdl waypts_nav_pid cpr_inspection_gazebo jackal_gazebo jackal_control jackal_description jackal_viz \
        velodyne_description velodyne_gazebo_plugins

# send_waypts.py reads the way-points from the author's home directory.
RUN useradd -m -u 1000 vsgp \
    && mkdir -p /home/vail/Mahmoud_ws/vsgp_pcl_ws && ln -s /ws/src /home/vail/Mahmoud_ws/vsgp_pcl_ws/src

ENV ROSCONSOLE_STDOUT_LINE_BUFFERED=1 PYTHONUNBUFFERED=1 TF_CPP_MIN_LOG_LEVEL=2 MPLBACKEND=Agg \
    GAZEBO_MODEL_DATABASE_URI=
USER vsgp
CMD ["bash", "/ws/docker/run_demo.sh"]
