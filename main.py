import numpy as np
import cv2
from lib.OrbbecCamera import OrbbecCamera
from lib.robot_controller import URRobot
from lib.yolo_and_sam import YoloAndSam
from lib.box_pose import get_pose, get_box_length_width, pixel_in_camera, extract_dual_peaks_height
from lib.container_packer import pack_one_box
from scipy.spatial.transform import Rotation as R
import open3d as o3d
import tqdm
import json
import time
import rtde_io

def get_box_size(color_image, depth_image, box_mask, bbox_mask, intr_matrix, display=False):
    # 生成box_mask和bbox_mask的点云，convert_from_uvd
    h, w = box_mask.shape
    x_list = []
    y_list = []
    z_list = []
    for v in range(0, h, 4):  # 针对掩码中的每个像素
        for u in range(0, w, 4):
            if box_mask[v, u] > 0:
                z = depth_image[v, u]  # m
                if z <= 0 or z > 3.5:
                    continue
                point = pixel_in_camera(
                    u, v, z, intr_matrix
                )  # m, 针对每个世界点
                if point is not None:
                    x_list.append(point[0])
                    y_list.append(point[1])
                    z_list.append(point[2])
    # 使用o3d对xyz点云进行可视化
    point_cloud = o3d.geometry.PointCloud()
    point_cloud.points = o3d.utility.Vector3dVector(np.array([x_list, y_list, z_list]).T)
    if display:
        o3d.visualization.draw_geometries([point_cloud])
    box_length, box_width = get_box_length_width(point_cloud)
    
    h, w = bbox_mask.shape
    xb_list = []
    yb_list = []
    zb_list = []
    for v in range(0, h, 4):  # 针对掩码中的每个像素
        for u in range(0, w, 4):
            if bbox_mask[v, u] > 0:
                z = depth_image[v, u]  # m
                # z = z / 1000.0
                if z <= 0 or z > 3.5:
                    continue
                point = pixel_in_camera(
                    u, v, z, intr_matrix
                )  # m, 针对每个世界点
                if point is not None:
                    xb_list.append(point[0])
                    yb_list.append(point[1])
                    zb_list.append(point[2])
    # 使用o3d对xyz点云进行可视化
    point_cloud_with_background = o3d.geometry.PointCloud()
    point_cloud_with_background.points = o3d.utility.Vector3dVector(np.array([xb_list, yb_list, zb_list]).T)
    if display:
        o3d.visualization.draw_geometries([point_cloud_with_background])
    box_height = extract_dual_peaks_height(zb_list)
    return box_length, box_width, box_height

def main():
    # 初始化
    try:
        # breakpoint()
        yolo_sam = YoloAndSam(yolo_model_path="weights/best0919.pt", sam_model_path="sam2.1_b.pt")
        yolo_sam.initialize_models()
        camera = OrbbecCamera(device_index=0)
        ur_robot = URRobot(ip="192.168.1.100")
        ur_robot_io = rtde_io.RTDEIOInterface("192.168.1.100")
        T_cam2end = np.loadtxt("config/T_camera2end.txt")
        T_tag2base = np.loadtxt("config/T_tag2base.txt")
        key_poses = json.load(open("config/key_poses.json"))
        container_params = json.load(open("config/container_params.json"))
    except Exception as e:
        print(f"初始化失败: {e}")
        return False

    # 获取相机内参
    camera_params = camera.rgb_intrinsic
    intr_matrix = np.array([[camera_params.fx, 0, camera_params.cx],
                           [0, camera_params.fy, camera_params.cy],
                           [0, 0, 1]], dtype=np.float64)
    try:
        start_x, start_y, start_z = key_poses["start_pose"]["xyz"]
        start_roll, start_pitch, start_yaw = key_poses["start_pose"]["rxyz"]
        ur_robot.moveto_axis([start_x, start_y, start_z, start_roll, start_pitch, start_yaw])
    except Exception as e:
        print(f"移动到start位姿失败: {e}")
        return False

    print(">>>>>> 系统初始化完成，开始自动循环执行 >>>>>")
    
    last_yolo_sam_info = {"cls_name": None, "conf": None, "bbox": None, "box_mask": None, "box_length": 0.137, "box_width": 0.134, "box_height": 0.055}
    last_drop_target_T = None
    cycle_count = 0

    try:
        start_x, start_y, start_z = key_poses["start_pose"]["xyz"]
        start_roll, start_pitch, start_yaw = key_poses["start_pose"]["rxyz"]
        ur_robot.moveto_axis([start_x, start_y, start_z, start_roll, start_pitch, start_yaw])
    except Exception as e:
        print(f"移动到start位姿失败: {e}")
        return False
    
    while True:

        # print(f"\n========== 开始第 {cycle_count} 次循环 ==========")

        # 默认打卡吸盘
        ur_robot_io.setStandardDigitalOut(0, False)
        time.sleep(0.01)
        try:
            color_image, depth_image = camera.get_frame()
        except Exception as e:
            print(f"获取图像失败: {e}")
            time.sleep(1)
            continue
        
        # 显示图像
        display_image = color_image.copy()
        display_cls_name = "None" if last_yolo_sam_info["cls_name"] is None else last_yolo_sam_info["cls_name"]
        display_conf = "None" if last_yolo_sam_info["conf"] is None else last_yolo_sam_info["conf"]
        cv2.putText(display_image, f"last_yolo_sam_info: cls_name={display_cls_name} conf={display_conf}", 
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        if last_yolo_sam_info["bbox"] is not None:
            cv2.rectangle(display_image, (last_yolo_sam_info["bbox"][0], last_yolo_sam_info["bbox"][1]), (last_yolo_sam_info["bbox"][2], last_yolo_sam_info["bbox"][3]), (0, 255, 0), 2)
        cv2.imshow("display_image", display_image)
        cv2.waitKey(1)

        
        try:
            start_x, start_y, start_z = key_poses["start_pose"]["xyz"]
            start_roll, start_pitch, start_yaw = key_poses["start_pose"]["rxyz"]
            ur_robot.moveto_axis([start_x, start_y, start_z, start_roll, start_pitch, start_yaw])
        except Exception as e:
            print(f"移动到start位姿失败: {e}")
            return False
        # breakpoint()
        # 自动执行工作流程
        try:
            # 步骤1: 检测纸箱
            print("步骤1: 检测纸箱...")
            success, box_mask, detection_info = yolo_sam.process_rgbd_image(
                color_image, 
                depth_image, 
                target_classes= ['box', 'carton', 'package', 'cardboard box', 'container', 'book'],
                confidence_threshold=0.2
            )
            if not success or box_mask is None:
                print("未检测到任何物体，等待3秒后重试...")
                time.sleep(3)
                continue
            
            last_yolo_sam_info["cls_name"] = detection_info["class_name"]
            last_yolo_sam_info["conf"] = detection_info["confidence"]
            last_yolo_sam_info["bbox"] = detection_info["bbox"]
            last_yolo_sam_info["box_mask"] = box_mask
            bbox_mask = np.zeros_like(box_mask)
            bbox_mask[last_yolo_sam_info["bbox"][1]:last_yolo_sam_info["bbox"][3], last_yolo_sam_info["bbox"][0]:last_yolo_sam_info["bbox"][2]] = 1
            box_length, box_width, box_height = get_box_size(color_image, depth_image, box_mask, bbox_mask, intr_matrix, display=False)
            print(f"纸箱尺寸: {box_length:.3f}m, {box_width:.3f}m, {box_height:.3f}m")
            last_yolo_sam_info["box_length"] = box_length
            last_yolo_sam_info["box_width"] = box_width
            last_yolo_sam_info["box_height"] = box_height
            
            # 步骤2: 计算纸箱相对于机械臂基座的位姿
            print("步骤2: 计算纸箱位姿...")
            box_length = last_yolo_sam_info["box_length"]
            box_width = last_yolo_sam_info["box_width"]
            box_height = last_yolo_sam_info["box_height"]
            result = pack_one_box(box_length,box_width,box_height, reset=False, container=(container_params["length"]*100,container_params["width"]*100,container_params["height"]*100), html_path="outputs/layout_interactive.html")
            T_tar2tag = np.eye(4)
            T_tar2tag[0, 3] = container_params["length"]/2 - 0.5*box_length - result["pos"][0] - 0.10 * cycle_count
            T_tar2tag[1, 3] = container_params["width"]/2 - 0.5*box_width - result["pos"][1]
            T_tar2tag[2, 3] = box_height
            target_T = T_tag2base @ T_tar2tag  # 纸箱相对于机械臂基座的位姿
            print(f"纸箱位姿: {target_T}")
            last_drop_target_T = target_T
            
            # 步骤3: 运动到检测到的纸箱
            print("步骤3: 运动到纸箱...")
            current_pose = ur_robot.get_pose_matrix()
            T_cam2base = current_pose @ T_cam2end
            # 计算纸箱在机器人基坐标系中的位姿
            box_T, _ = get_pose(color_image, depth_image, last_yolo_sam_info["box_mask"], T_cam2base, intr_matrix)
            print(f"纸箱位姿: {box_T}")
            if box_T is None:
                print("位姿计算失败，等待3秒后重试...")
                time.sleep(3)
                continue
            target_T = np.eye(4)
            target_position = box_T[:3, 3]
            target_position[2] += 0.08  # move up 10cm
            target_rotation_rxyz = [0.0, 3.1415, 0.0]  # keep bump parallel to the ground
            target_rotation_R = R.from_euler('xyz', target_rotation_rxyz, degrees=False).as_matrix()
            target_T[:3, :3] = target_rotation_R
            target_T[:3, 3] = target_position
            print(f"目标位姿: {target_T}")                
            try:
                print("正在发送移动命令...")
                ur_robot.moveto_matrix(target_T)
                new_T = ur_robot.get_pose_matrix()
                print(f"移动后机械臂位姿:\n{new_T}")
            except Exception as e:
                print(f"移动过程中出错: {e}")
                time.sleep(2)
                continue
            
            # 步骤4: 开启吸盘
            print("步骤4: 开启吸盘...")
            # 这里可以添加吸盘控制代码
            time.sleep(1)
            
            # 步骤5: 运动到预备摆放位置
            print("步骤5: 运动到预备摆放位置...")
            poses_seq = [key_poses["start_pose"], key_poses["grasp_to_drop_1"], key_poses["grasp_to_drop_2"], key_poses["end_pose"]]
            for pose in tqdm.tqdm(poses_seq):
                print(f"正在移动到{pose}...")
                x, y, z = pose["xyz"]
                roll, pitch, yaw = pose["rxyz"]
                ur_robot.moveto_axis([x, y, z, roll, pitch, yaw])
            

            time.sleep(1)
            
            # 步骤7: 运动到最终摆放位置
            if last_drop_target_T is not None:
                cycle_count += 1
                print("步骤7: 运动到最终摆放位置...")
                cur_end_T = ur_robot.get_pose_matrix()
                target_T = cur_end_T
                target_T[:3, 3] = last_drop_target_T[:3, 3]
                target_T[2, 3] += 0.3


                
                print(f"当前end位姿: {cur_end_T}")
                print(f"最终目标位姿: {target_T}")
                ur_robot.moveto_matrix(target_T)
                # 步骤6: 关闭吸盘
                print("步骤6: 关闭吸盘...")
                ur_robot_io.setStandardDigitalOut(0, True)
            

            # 步骤8: 回到初始位置
            print("步骤8: 回到初始位置...")
            poses_seq = [key_poses["end_pose"], key_poses["grasp_to_drop_2"],  key_poses["grasp_to_drop_1"], key_poses["start_pose"]]
            for pose in tqdm.tqdm(poses_seq):
                print(f"正在移动到{pose}...")
                x, y, z = pose["xyz"]
                roll, pitch, yaw = pose["rxyz"]
                ur_robot.moveto_axis([x, y, z, roll, pitch, yaw])

            print(f"========== 第 {cycle_count} 次循环完成 ==========")
            time.sleep(2)  # 循环间隔
            
        except Exception as e:
            print(f"执行过程中出错: {e}")
            time.sleep(3)
            continue

                
if __name__ == "__main__":
    main()
