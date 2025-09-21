
import pupil_apriltags as apriltag
import cv2
import transforms3d as tfs
import math
import numpy as np
from lib.OrbbecCamera import OrbbecCamera
from lib.robot_controller import URRobot
import time

def rotation_matrix_to_euler_angles(R):
    """
    Convert a rotation matrix to Euler angles.
    Args:
    R: A 3x3 rotation matrix.

    Returns:
    A tuple of Euler angles (phi, theta, psi).
    """
    sy = math.sqrt(R[0, 0] * R[0, 0] + R[1, 0] * R[1, 0])
    singular = sy < 1e-6

    if not singular:
        x = math.atan2(R[2, 1], R[2, 2])
        y = math.atan2(-R[2, 0], sy)
        z = math.atan2(R[1, 0], R[0, 0])
    else:
        x = math.atan2(-R[1, 2], R[1, 1])
        y = math.atan2(-R[2, 0], sy)
        z = 0

    return np.array([x, y, z])

def convert_euler_to_rotation_matrix(x, y, z, rx, ry, rz):
    """
    Convert Euler angles to a rotation matrix.
    Args:
    x, y, z: Translation coordinates.
    rx, ry, rz: Rotation angles in radians.

    Returns:
    A 4x4 rotation matrix.
    """
    rx = rx / math.pi * 180
    ry = ry / math.pi * 180
    rz = rz / math.pi * 180
    rmat = tfs.euler.euler2mat(math.radians(rx), math.radians(ry), math.radians(rz))
    rotation_matrix = tfs.affines.compose(np.squeeze(np.asarray((x, y, z))), rmat, [1, 1, 1])
    return rotation_matrix

def tagPose(color_data, T_cam2base, intr_matrix):
    """
    检测图像中的AprilTag并计算其在机器人基坐标系中的位姿
    
    参数:
        color_data (numpy.ndarray): RGB彩色图像数据，形状为(H, W, 3)
        T_cam2base (numpy.ndarray): 4x4齐次变换矩阵，表示相机坐标系到机器人基坐标系的变换
        intr_matrix (numpy.ndarray): 3x3相机内参矩阵
    
    返回:
        numpy.ndarray: 4x4齐次变换矩阵，表示AprilTag坐标系到机器人基坐标系的变换
    
    处理流程:
        1. 创建AprilTag检测器
        2. 将彩色图像转换为灰度图像
        3. 检测图像中的AprilTag
        4. 提取检测到的AprilTag的位姿信息
        5. 将旋转矩阵转换为欧拉角
        6. 构建AprilTag到相机坐标系的变换矩阵
        7. 计算AprilTag到机器人基坐标系的变换矩阵
    """
    # 1. 创建AprilTag检测器
    # 使用tag36h11标签族，这是最常用的AprilTag类型
    apriltag_detector = apriltag.Detector(families='tag36h11')
    
    # 2. 将彩色图像转换为灰度图像
    # AprilTag检测需要灰度图像作为输入
    gray_image = cv2.cvtColor(color_data, cv2.COLOR_BGR2GRAY)
    
    # 3. 检测图像中的AprilTag
    # camera_params: [fx, fy, cx, cy] - 相机内参
    # tag_size: AprilTag的实际物理尺寸（单位：米）
    tags = apriltag_detector.detect(
        gray_image, 
        True, 
        camera_params=[intr_matrix[0,0], intr_matrix[1,1], intr_matrix[0,2], intr_matrix[1,2]], 
        tag_size=0.16
    )
    
    if len(tags) == 0:
        print("未检测到AprilTag")
        return None
    # 4. 提取检测到的AprilTag的位姿信息
    # 注意：这里只处理最后一个检测到的标签
    # 在实际应用中，可能需要处理所有检测到的标签或选择特定的标签
    for tag in tags:
        # 获取标签相对于相机坐标系的旋转矩阵和平移向量
        rvec, tvec = tag.pose_R, tag.pose_t
    
    # 5. 将旋转矩阵转换为欧拉角
    # 输入：3x3旋转矩阵
    # 输出：欧拉角（roll, pitch, yaw）
    euler_angles = rotation_matrix_to_euler_angles(rvec)
    
    # 6. 构建AprilTag到相机坐标系的变换矩阵
    # 组合平移向量和欧拉角为位姿表示 [x, y, z, roll, pitch, yaw]
    cam_pose = tvec.flatten().tolist() + euler_angles.flatten().tolist()
    
    # 将位姿转换为4x4齐次变换矩阵
    M_tag2cam = convert_euler_to_rotation_matrix(*cam_pose)
    
    # 7. 计算AprilTag到机器人基坐标系的变换矩阵
    # 通过相机坐标系到基坐标系的变换矩阵进行坐标转换
    M_tag2base = T_cam2base @ M_tag2cam
    
    return M_tag2base
if __name__ == '__main__':
    camera = OrbbecCamera(1)
    T_cam2end = np.loadtxt("config/T_camera2end.txt")
    intr_matrix = camera.intr_matrix
    robot = URRobot()
    while True:
        try:
            color_image, depth_image = camera.get_frame()
        except Exception as e:
            print(e)
            continue

        

        T_cam2base=robot.get_pose_matrix()@T_cam2end
        M_tag2base = tagPose(color_image, T_cam2base, intr_matrix)
        if M_tag2base is None:
            continue
        print(M_tag2base)


        cv2.imshow("color", color_image)
        key=cv2.waitKey(100)
        if key&0xFF == ord("q"):  # quit
            break
        elif key&0xFF == ord("s"):  # save
            np.savetxt("config/T_tag2base.txt", M_tag2base, fmt='%.6f')
            print("T_tag2base.txt saved")

        # apriltag_detector = apriltag.Detector(families='tag36h11')
        # gray_image = cv2.cvtColor(color_image, cv2.COLOR_BGR2GRAY)
        # tags = apriltag_detector.detect(
        #     gray_image, 
        #     True, 
        #     camera_params=[intr_matrix[0,0], intr_matrix[1,1], intr_matrix[0,2], intr_matrix[1,2]], 
        #     tag_size=0.16
        # )
        # print(tags)
            