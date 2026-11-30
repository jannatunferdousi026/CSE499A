"""Talk to Gazebo through ROS 2 (ros_gz_bridge):
 - move the robot with the /world/nsu_maze/set_pose service
 - read the robot camera from the /robot_cam topic
Requires: source /opt/ros/jazzy/setup.bash, and ./start_sim.sh running."""
import math
import time
import numpy as np
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
from ros_gz_interfaces.msg import Entity
from ros_gz_interfaces.srv import SetEntityPose
from maze import cell_to_xy

WORLD = "nsu_maze"


class GazeboRobot(Node):
    def __init__(self, cam_topic="/robot_cam", world=WORLD, settle_frames=3, timeout=5.0):
        if not rclpy.ok():
            rclpy.init()
        super().__init__("nsu_bro_bridge")
        self.frame, self.count = None, 0
        self.settle_frames, self.timeout = settle_frames, timeout
        self.create_subscription(Image, cam_topic, self._on_image, 10)
        self.cli = self.create_client(SetEntityPose, f"/world/{world}/set_pose")
        if not self.cli.wait_for_service(timeout_sec=timeout):
            raise RuntimeError(f"/world/{world}/set_pose not found - is ./start_sim.sh running?")
        self.get_frame()  # make sure the camera works before we start

    def _on_image(self, msg):
        h, w = msg.height, msg.width
        buf = np.frombuffer(bytes(msg.data), np.uint8).reshape(h, msg.step)[:, : w * 3]
        self.frame = buf.reshape(h, w, 3).copy()
        self.count += 1

    def set_pose(self, x, y, yaw):
        req = SetEntityPose.Request()
        req.entity.name = "robot"
        req.entity.type = Entity.MODEL
        req.pose.position.x, req.pose.position.y, req.pose.position.z = float(x), float(y), 0.0
        req.pose.orientation.z, req.pose.orientation.w = math.sin(yaw / 2), math.cos(yaw / 2)
        fut = self.cli.call_async(req)
        rclpy.spin_until_future_complete(self, fut, timeout_sec=self.timeout)
        if not fut.done() or not fut.result().success:
            raise RuntimeError("set_pose failed")

    def set_state(self, r, c, h):
        x, y = cell_to_xy(r, c)
        self.set_pose(x, y, h * math.pi / 2)

    def get_frame(self):
        """Wait for a few NEW camera frames so the image shows the new pose."""
        start, t0 = self.count, time.time()
        while self.count < start + self.settle_frames:
            rclpy.spin_once(self, timeout_sec=0.05)
            if time.time() - t0 > self.timeout:
                raise RuntimeError("no image on /robot_cam - is the camera bridge running? "
                                   "Is the simulation playing (not paused)?")
        return self.frame

    def close(self):
        self.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
