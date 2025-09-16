
from scipy.spatial.transform import Rotation as R
import pickle


from interbotix_xs_modules.xs_robot.arm import InterbotixManipulatorXS
from interbotix_common_modules.common_robot.robot import robot_shutdown, robot_startup
import numpy as np
from pen3 import main
import scipy

robot = InterbotixManipulatorXS("px100", "arm", "gripper")

with open("rotator.pkl", "rb") as f:
    Rot = pickle.load(f)

t = np.load("t.npy")    

print("\n\nposition the pen for robot to grip it")

cords_camera_frame = main(10.0)

print("camera coordinates are \n" , cords_camera_frame)


cords_robot_frame = Rot.apply(cords_camera_frame) + t

cords_robot_frame = cords_robot_frame.tolist()

cords_robot_frame = cords_robot_frame[0]

print("cords_robot_frame \n" , cords_robot_frame)


robot_startup()

robot.arm.go_to_sleep_pose()
robot.gripper.release()


robot.arm.set_ee_pose_components( x= cords_robot_frame[0], y = cords_robot_frame[1], z = cords_robot_frame[2] )
robot.gripper.grasp()
