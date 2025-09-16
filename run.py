from dataclasses import dataclass
from typing import Union, Tuple
import gzip
import pickle
import numpy as np
from scipy.spatial.transform import Rotation as R

from interbotix_xs_modules.xs_robot.arm import InterbotixManipulatorXS
from interbotix_common_modules.common_robot.robot import robot_shutdown, robot_startup
import numpy as np
from pen3 import main
import scipy
# The robot object is what you use to control the robot
robot = InterbotixManipulatorXS("px100", "arm", "gripper")

Q = [[0.19, 0, 0.15],
      [.22, 0.08, 0.14],
      [0.22, -0.05, 0.14],
      [0.12, -0.03, 0.22],
      [.11, 0, 0.2]
      ]



# Let the user select the position

P = []

robot_startup()
robot.arm.go_to_sleep_pose()
for i in range(len(Q)):
    
    
    robot.arm.set_ee_pose_components(x= Q[i][0], y = Q[i][1], z = Q[i][2])
    cords_camera_frame = main(10.0)
    print("camera coordiante = ", cords_camera_frame)
    print("robot coordinate = ", Q[i])
    P.append((cords_camera_frame))

print(P)

robot.gripper.release()
#robot_shutdown()

from Callibration import callibration
from scipy.spatial.transform import Rotation as R

print("the Camera co-ordinate matrix is :",P)
print(" the robot co-ordinate matrix is :",Q)

print(Q)

c = callibration(P,Q)

c.callibrate()

c.saveCallibration()











