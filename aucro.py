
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

def draw_3d_axes(image, tag_pose, camera_matrix, tag_size=0.16):
    """
    在AprilTag上绘制3D坐标轴
    
    参数:
        image (numpy.ndarray): 输入图像
        tag_pose (numpy.ndarray): AprilTag在相机坐标系中的位姿 [x, y, z, rx, ry, rz]
        camera_matrix (numpy.ndarray): 相机内参矩阵
        tag_size (float): AprilTag的实际尺寸
    
    返回:
        numpy.ndarray: 绘制了坐标轴的图像
    """
    # 定义3D坐标轴点（在AprilTag坐标系中）
    # X轴 - 红色，Y轴 - 绿色，Z轴 - 蓝色
    axis_length = tag_size * 0.5  # 轴长度为tag尺寸的一半
    
    # 定义坐标轴端点
    axis_points = np.array([
        [0, 0, 0],                    # 原点
        [axis_length, 0, 0],          # X轴端点
        [0, axis_length, 0],          # Y轴端点
        [0, 0, axis_length]           # Z轴端点
    ], dtype=np.float32)
    
    # 获取AprilTag的旋转和平移
    tvec = tag_pose[:3].reshape(3, 1)
    rvec = tag_pose[3:6]
    
    # 将旋转向量转换为旋转矩阵
    rotation_matrix, _ = cv2.Rodrigues(rvec)
    
    # 变换坐标轴点到相机坐标系
    axis_points_cam = np.dot(axis_points, rotation_matrix.T) + tvec.T
    
    # 投影到图像平面
    image_points, _ = cv2.projectPoints(
        axis_points_cam.reshape(-1, 1, 3),
        np.zeros((3, 1)),  # 无额外旋转
        np.zeros((3, 1)),  # 无额外平移
        camera_matrix,
        np.zeros(5)  # 无畸变
    )
    
    image_points = image_points.reshape(-1, 2).astype(int)
    
    # 绘制坐标轴
    origin = tuple(image_points[0])
    
    # X轴 - 红色
    cv2.line(image, origin, tuple(image_points[1]), (0, 0, 255), 3)
    cv2.putText(image, 'X', tuple(image_points[1]), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)
    
    # Y轴 - 绿色
    cv2.line(image, origin, tuple(image_points[2]), (0, 255, 0), 3)
    cv2.putText(image, 'Y', tuple(image_points[2]), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
    
    # Z轴 - 蓝色
    cv2.line(image, origin, tuple(image_points[3]), (255, 0, 0), 3)
    cv2.putText(image, 'Z', tuple(image_points[3]), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 2)
    
    return image

def draw_pose_info(image, x, y, z, rx, ry, rz):
    """
    在图像上绘制位姿信息
    
    参数:
        image (numpy.ndarray): 输入图像
        x, y, z (float): 位置坐标
        rx, ry, rz (float): 旋转角度（弧度）
    
    返回:
        numpy.ndarray: 绘制了位姿信息的图像
    """
    # 转换为度
    rx_deg = np.degrees(rx)
    ry_deg = np.degrees(ry)
    rz_deg = np.degrees(rz)
    
    # 创建显示文本
    position_text = f"Position: X={x:.3f}, Y={y:.3f}, Z={z:.3f}"
    rotation_text = f"Rotation: Rx={rx_deg:.1f}°, Ry={ry_deg:.1f}°, Rz={rz_deg:.1f}°"
    
    # 设置文本参数
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.6
    color = (0, 255, 0)  # 绿色
    thickness = 2
    
    # 获取文本尺寸
    (text_width1, text_height1), _ = cv2.getTextSize(position_text, font, font_scale, thickness)
    (text_width2, text_height2), _ = cv2.getTextSize(rotation_text, font, font_scale, thickness)
    
    # 计算背景矩形位置
    padding = 10
    rect_x = 10
    rect_y = 10
    rect_width = max(text_width1, text_width2) + 2 * padding
    rect_height = text_height1 + text_height2 + 3 * padding
    
    # 绘制半透明背景
    overlay = image.copy()
    cv2.rectangle(overlay, (rect_x, rect_y), (rect_x + rect_width, rect_y + rect_height), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.7, image, 0.3, 0, image)
    
    # 绘制文本
    cv2.putText(image, position_text, (rect_x + padding, rect_y + text_height1 + padding), 
                font, font_scale, color, thickness)
    cv2.putText(image, rotation_text, (rect_x + padding, rect_y + text_height1 + text_height2 + 2 * padding), 
                font, font_scale, color, thickness)
    
    return image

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
    
    # 8. 提取位姿信息
    x, y, z = M_tag2base[0, 3], M_tag2base[1, 3], M_tag2base[2, 3]
    R = M_tag2base[:3, :3]
    rx, ry, rz = rotation_matrix_to_euler_angles(R)
    
    return M_tag2base, x, y, z, rx, ry, rz, cam_pose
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
        result = tagPose(color_image, T_cam2base, intr_matrix)
        if result is None:
            continue
        
        M_tag2base, x, y, z, rx, ry, rz, cam_pose = result
        
        # 在图像上绘制3D坐标轴
        display_image = draw_3d_axes(color_image.copy(), np.array(cam_pose), intr_matrix)
        
        # 在图像上绘制位姿信息
        display_image = draw_pose_info(display_image, x, y, z, rx, ry, rz)
        
        # 打印位姿信息到控制台
        print(f"AprilTag Pose - Position: X={x:.3f}, Y={y:.3f}, Z={z:.3f}")
        print(f"AprilTag Pose - Rotation: Rx={np.degrees(rx):.1f}°, Ry={np.degrees(ry):.1f}°, Rz={np.degrees(rz):.1f}°")
        print("-" * 50)

        cv2.imshow("color", display_image)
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
            