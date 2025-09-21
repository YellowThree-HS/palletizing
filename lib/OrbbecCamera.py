# 定义一个OrbbecCamera相机类
import pyorbbecsdk as ob
from .utils import frame_to_bgr_image
import numpy as np
import cv2
import time
class OrbbecCamera(object):
    def __init__(self,device_index=0):
        """
        初始化相机配置，包括分辨率和帧率。
        """
        # self.ctx = ob.Context()  # 创建上下文对象，用于管理所有设备
        # self.device_list = self.ctx.query_devices()  # 查询所有可用的设备
        # if self.device_list.get_count() != 2:
        #     print("No camera connected")
        #     return
        
        # self.device = self.device_list.get_device_by_index(device_index)
        # self.pipeline = ob.Pipeline(self.device)
        self.pipeline = ob.Pipeline()
        self.config = ob.Config()
        self.profile_list = self.pipeline.get_stream_profile_list(ob.OBSensorType.COLOR_SENSOR)
        # 彩色帧格式为RGB，分辨率为1280x800，帧率为10
        self.color_profile = self.profile_list.get_video_stream_profile(1280, 800, ob.OBFormat.RGB, 10)
        self.config.enable_stream(self.color_profile)

        self.profile_list = self.pipeline.get_stream_profile_list(ob.OBSensorType.DEPTH_SENSOR)
        # 深度帧格式为Y16，分辨率为1280x800，帧率为10
        self.depth_profile = self.profile_list.get_video_stream_profile(1280, 800, ob.OBFormat.Y16, 10)
        self.config.enable_stream(self.depth_profile)
        self.pipeline.enable_frame_sync()# 配置帧同步
        self.pipeline.start(self.config)
        # 初始化对齐滤波器，将深度帧对齐到色彩帧
        self.align_filter = ob.AlignFilter(align_to_stream=ob.OBStreamType.COLOR_STREAM)
        self.camera_param = self.pipeline.get_camera_param()
        self.rgb_intrinsic = self.camera_param.rgb_intrinsic
        print(self.rgb_intrinsic)
        self.rgb_distortion = self.camera_param.rgb_distortion
        # 创建内参矩阵
        self.intr_matrix = np.array([
            [self.rgb_intrinsic.fx, 0, self.rgb_intrinsic.cx],
            [0, self.rgb_intrinsic.fy, self.rgb_intrinsic.cy],
            [0, 0, 1]
        ])
    def get_frame(self):
        """
        获取一帧彩色和深度图像，并对其进行对齐处理。
        """
        # 等待帧数据，超时时间为 100 毫秒
        frames = self.pipeline.wait_for_frames(1000)
        frames = self.align_filter.process(frames)
        frames  = frames.as_frame_set()
        color_frame = frames.get_color_frame()
        depth_frame = frames.get_depth_frame()
        depth_data = np.frombuffer(depth_frame.get_data(), dtype=np.uint16).copy().reshape(
                (depth_frame.get_height(), depth_frame.get_width())).astype('float64') / 1000 
        color_data = frame_to_bgr_image(color_frame)
        return color_data,depth_data
    def __del__(self):
        """
        释放相机资源。
        """
        self.pipeline.stop()
if __name__ == '__main__':
    camera = OrbbecCamera(1)
    time.sleep(3)
    while True:
        # try:
        #     color_image, depth_image = camera.get_frame()
        # except Exception as e:
        #     print(e)
        #     continue
        
        color_image, depth_image = camera.get_frame()
        cv2.imshow("color", color_image)
        key=cv2.waitKey(1)
        if key==32:  # 空格键
            break