from interbotix_xs_modules.xs_robot.arm import InterbotixManipulatorXS
from interbotix_common_modules.common_robot.robot import robot_shutdown, robot_startup
import numpy as np
# The robot object is what you use to control the robot
robot = InterbotixManipulatorXS("px100", "arm", "gripper")

robot_startup()
mode = 'h'
# Let the user select the position
while mode != 'q':
    mode=input("[h]ome, [s]leep, [q]uit [a]toAdesiredPos")
    if mode == "h":
        robot.arm.go_to_home_pose()
    elif mode == "s":
        robot.arm.go_to_sleep_pose()
    elif mode == "g":
        robot.gripper.grasp()
    elif mode == "r":
        robot.gripper.release()
    elif mode == "b":
        robot.arm.set_single_joint_position("waist",np.pi/2.0)
    elif mode == "m":
        robot.arm.set_ee_cartesian_trajectory(x = 0.001, moving_time = 2)

    elif mode == "w":
        robot.arm.set_ee_pose_components(x= 0.2, z = 0.2)
        robot.arm.set_ee_pose_components(x= 0.2, z = 0.04, pitch = 1.5)
        print(robot.arm.get_ee_pose())
        robot.gripper.grasp()
        robot.arm.go_to_sleep_pose()
        print(robot.arm.get_ee_pose())
        robot.gripper.release()    
    elif mode == "t":
        robot.arm.set_ee_pose_components(x= 0.2, y = 0, z = 0.2)
        robot.arm.set_ee_pose_components(x= 0.1, y = -0.1, z = 0.2)
        robot.arm.set_ee_pose_components(x= 0.1, y = 0.1, z = 0.2)

robot_shutdown()

