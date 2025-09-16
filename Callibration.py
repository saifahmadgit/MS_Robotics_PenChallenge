
from scipy.spatial.transform import Rotation as R
import pickle

import numpy as np
import scipy
from scipy.spatial.transform import Rotation as R

# Q = [[0.2, 0, 0.2],
#       [.1, -.1, .2],
#       [.1, .1, .2],
#       [1, .2, .1],
#       [.25, 0, .1]
#       ]

# P = [
#   [0.478344553, -0.021859705, 0.317718498],
#   [0.448165841, -0.150456030, 0.267198892],
#   [0.340368732,  0.003494196, 0.335602921],
#   [1.038070564,  0.582611281, 0.424121598],
#   [0.515288176,  0.041501965, 0.233335636],
# ]



class callibration:

    def __init__ (self, P, Q):
        self.P = P
        self.Q = Q

    def callibrate(self):

        Q_centroid =  np.mean(self.Q, axis = 0)
        P_centroid = np.mean(self.P, axis =0)

        Q_hat = self.Q - Q_centroid
        P_hat = self.P - P_centroid

        

        self.Rot, rssd, sens = R.align_vectors(Q_hat, P_hat, return_sensitivity=True)

        self.t = self.Q - self.Rot.apply(self.P)

        return 


    def saveCallibration(self):

      with open("rotator.pkl", "wb") as f:
        pickle.dump(self.Rot, f)
      np.save("t.npy", self.t)



# a = callibration(P,Q) 

# Rot,t = a.callibrate()


# print("this is the scipy rotation matrix \n", R)
# print("this is the translation matrix \n", t)

# P_new = [[0.019,  0.028, 0.288]]

# Q_new = Rot.apply(P_new) + t[0]

# print(" \n the new robot position is \n", Q_new)

# with open("rotator.pkl", "wb") as f:
#     pickle.dump(Rot, f)

# np.save("t.npy", t)