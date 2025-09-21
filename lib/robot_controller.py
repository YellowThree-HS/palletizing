from rtde_control import RTDEControlInterface
from rtde_receive import RTDEReceiveInterface
import numpy as np
import cv2
from scipy.spatial.transform import Rotation as R


class URRobot(object):
    def __init__(self, ip="192.168.1.100"):
        self.rtde_control = RTDEControlInterface(ip)
        self.rtde_receive = RTDEReceiveInterface(ip)
        print("Load robot success!")

    @ staticmethod
    # 齐次矩阵转轴角
    def tcp_to_pv(tcp):
        p = tcp[:3, 3]
        r = tcp[:3, :3]
        v = cv2.Rodrigues(r)[0]
        pv = np.zeros(6)
        pv[:3] = p
        pv[3:] = v.T
        return pv

    @ staticmethod
    # 轴角转齐次矩阵
    def pv_to_tcp(pv):
        if isinstance(pv, list):
            pv = np.array(pv)

        tcp = np.eye(4)
        tcp[:3, 3] = pv[:3]
        r = cv2.Rodrigues(pv[3:])[0]
        tcp[:3, :3] = r
        return tcp

    # 获得笛卡尔空间的位姿，输出：齐次矩阵
    def get_pose_matrix(self):
        pose = self.rtde_receive.getActualTCPPose()
        pose = self.pv_to_tcp(pose)
        return pose


    # 获得笛卡尔空间的位姿，输出：轴角
    def get_pose_axis(self):
        pose = self.rtde_receive.getActualTCPPose()
        pose = np.array(pose)
        return pose


    # 获得关节空间的角度
    def get_joint(self):
        joints = self.rtde_receive.getActualQ()
        joints = np.array(joints)
        return joints


    # 笛卡尔空间运动到指定位姿，输入：齐次矩阵
    def moveto_matrix(self, pose, v=0.05, a=0.1, asynchronous=False):
        pose = self.tcp_to_pv(pose)
        self.rtde_control.moveL(pose, speed=v, acceleration=a, asynchronous=asynchronous)


    # 笛卡尔空间运动到指定位姿，输入：轴角
    def moveto_axis(self, pose, v=0.05, a=0.1, asynchronous=False):
        self.rtde_control.moveL(pose, speed=v, acceleration=a, asynchronous=asynchronous)


    # 关节空间运动到指定位姿，输入：关节角
    def moveto_joints(self, joints, v=0.8, a=0.1, asynchronous=False):
        self.rtde_control.moveJ(joints, speed=v, acceleration=a, asynchronous=asynchronous)



if __name__ == "__main__":
    robot = URRobot()
    # target pose (represented by axis)
    target_pos = np.array([-293.53, 120.22, 77.00+400]) * 1e-3
    target_angle = np.array([2.887, 1.395, -0.178])
    target_pose = np.concatenate([target_pos, target_angle], axis=0)

    # 运动到目标位姿
    print("Reach to target pose.")
    robot.moveto_axis(target_pose)

    # 输出当前位姿
    pose = robot.get_pose_matrix()
    print("Current pose:\n", pose)