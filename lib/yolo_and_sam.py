"""
YOLO和SAM模型集成模块

该模块提供了YOLO目标检测和SAM分割功能的封装类，
用于机器人视觉系统中的目标检测和精确分割。
"""

from ultralytics import YOLO, SAM
import numpy as np
import cv2
from PIL import Image
from typing import Optional, List, Tuple, Dict, Union


class YoloAndSam:
    """
    YOLO检测和SAM分割的集成类
    
    该类封装了YOLO目标检测和SAM分割的功能，
    提供统一的接口进行目标检测和精确分割。
    """
    
    def __init__(self, yolo_model_path: str = "weights/best0919.pt", 
                 sam_model_path: str = "sam2.1_b.pt"):
        """
        初始化YoloAndSam类
        
        Args:
            yolo_model_path (str): YOLO模型文件路径，默认为"weights/best0919.pt"
            sam_model_path (str): SAM模型文件路径，默认为"sam2.1_b.pt"
        """
        self.yolo_model_path = yolo_model_path
        self.sam_model_path = sam_model_path
        self.det_model = None
        self.sam_model = None
        self._initialized = False
    
    def initialize_models(self) -> None:
        """
        初始化YOLO和SAM模型
        
        该方法会加载YOLO检测模型和SAM分割模型到内存中。
        如果模型已经初始化，则不会重复加载。
        
        Returns:
            None
        """
        if self.det_model is None:
            print("正在初始化YOLO模型...")
            self.det_model = YOLO(self.yolo_model_path)
            print("YOLO模型加载完成")
        
        if self.sam_model is None:
            print("正在初始化SAM模型...")
            self.sam_model = SAM(self.sam_model_path)
            print("SAM模型加载完成")
        
        self._initialized = True

    def detect_and_segment(self, color_image: np.ndarray, 
                          target_classes: Optional[List[str]] = None, 
                          confidence_threshold: float = 0.5) -> Tuple[bool, Optional[np.ndarray], Optional[Dict]]:
        """
        使用YOLO检测和SAM分割，返回掩码
        
        Args:
            color_image (np.ndarray): RGB图像，形状为(H, W, 3)，数据类型为uint8
            target_classes (Optional[List[str]]): 目标类别列表，如['box', 'carton', 'package']，
                                                None表示检测所有类别
            confidence_threshold (float): 置信度阈值，默认0.5
        
        Returns:
            Tuple[bool, Optional[np.ndarray], Optional[Dict]]: 
                - success (bool): 是否成功检测和分割
                - mask (Optional[np.ndarray]): 分割掩码，形状为(H, W)，值为0或1，失败时为None
                - detection_info (Optional[Dict]): 检测信息字典，包含以下键值：
                    - 'class_name' (str): 检测到的类别名称
                    - 'confidence' (float): 检测置信度
                    - 'bbox' (List[int]): 边界框坐标 [xmin, ymin, xmax, ymax]
                    - 'center' (List[float]): 对象中心坐标 [x_center, y_center]
                    - 'size' (List[float]): 对象尺寸 [width, height]
                  失败时为None
        """
        # 确保模型已初始化
        if not self._initialized:
            self.initialize_models()
        
        try:
            # YOLO检测
            det_results = self.det_model(color_image, save=False, verbose=False)
            
            # 检查是否检测到对象
            if len(det_results[0].boxes) == 0:
                print("未检测到任何对象")
                return False, None, None
            
            # 获取检测结果
            det_boxes = det_results[0].boxes.xywh.cpu().numpy()  # [x_center, y_center, width, height]
            scores = det_results[0].boxes.conf.cpu().numpy()  # 置信度分数
            labels = det_results[0].boxes.cls.cpu().numpy()  # 类别标签
            
            # 过滤低置信度检测
            valid_indices = scores >= confidence_threshold
            if not np.any(valid_indices):
                print(f"没有检测结果满足置信度阈值 {confidence_threshold}")
                return False, None, None
            
            det_boxes = det_boxes[valid_indices]
            scores = scores[valid_indices]
            labels = labels[valid_indices]
            
            print(f"置信度过滤后剩余 {len(det_boxes)} 个检测结果")
            
            print(f"检测到 {len(det_boxes)} 个有效对象:")
            for j, (box, score, label) in enumerate(zip(det_boxes, scores, labels)):
                class_name = self.det_model.names[int(label)]
                print(f"  对象 {j+1}: {class_name} (置信度: {score:.3f})")
            
            # 如果没有指定目标类别，选择置信度最高的检测结果
            if target_classes is None:
                max_index = np.argmax(scores)
            else:
                # 如果指定了目标类别，优先选择目标类别中的对象
                target_indices = []
                for i, label in enumerate(labels):
                    class_name = self.det_model.names[int(label)]
                    if class_name.lower() in [cls.lower() for cls in target_classes]:
                        target_indices.append(i)
                
                if target_indices:
                    # 在目标类别中选择置信度最高的
                    target_scores = scores[target_indices]
                    best_target_idx = target_indices[np.argmax(target_scores)]
                    max_index = best_target_idx
                    print(f"在目标类别中找到 {len(target_indices)} 个对象")
                else:
                    # 如果没有找到目标类别，选择置信度最高的
                    max_index = np.argmax(scores)
                    print("未找到目标类别对象，选择置信度最高的对象")
            
            max_box = det_boxes[max_index]
            x_center, y_center, width, height = max_box
            
            # 转换边界框格式
            xmin = int(max(x_center - width / 2, 0))
            ymin = int(max(y_center - height / 2, 0))
            xmax = int(min(x_center + width / 2, color_image.shape[1]))
            ymax = int(min(y_center + height / 2, color_image.shape[0]))
            
            best_class = self.det_model.names[int(labels[max_index])]
            best_score = scores[max_index]
            
            print(f"选择对象: {best_class} (置信度: {best_score:.3f})")
            print(f"边界框坐标: ({xmin}, {ymin}, {xmax}, {ymax})")
            
            # SAM分割
            sam_results = self.sam_model(color_image, bboxes=[[xmin, ymin, xmax, ymax]])
            
            # 获取分割掩码
            if hasattr(sam_results[0], 'masks') and sam_results[0].masks is not None:
                masks = sam_results[0].masks.data.cpu().numpy()  # 形状: [num_masks, height, width]
                
                # 取第一个掩码（通常SAM只返回一个掩码）
                mask = masks[0].astype(np.uint8)
                
                # 准备检测信息
                detection_info = {
                    'class_name': best_class,
                    'confidence': float(best_score),
                    'bbox': [xmin, ymin, xmax, ymax],
                    'center': [float(x_center), float(y_center)],
                    'size': [float(width), float(height)]
                }
                
                print(f"成功生成分割掩码，掩码形状: {mask.shape}")
                return True, mask, detection_info
            else:
                print("SAM未生成有效的分割掩码")
                return False, None, None
                
        except Exception as e:
            print(f"检测和分割过程中出错: {str(e)}")
            return False, None, None

    def process_rgbd_image(self, color_image: np.ndarray, 
                          depth_image: Optional[np.ndarray] = None,
                          target_classes: Optional[List[str]] = None, 
                          confidence_threshold: float = 0.5) -> Tuple[bool, Optional[np.ndarray], Optional[Dict]]:
        """
        处理RGB-D图像，返回分割掩码和相关信息
        
        Args:
            color_image (np.ndarray): RGB图像，形状为(H, W, 3)，数据类型为uint8
            depth_image (Optional[np.ndarray]): 深度图像，形状为(H, W)，可选参数
            target_classes (Optional[List[str]]): 目标类别列表，如['box', 'carton', 'package']，
                                                None表示检测所有类别
            confidence_threshold (float): 置信度阈值，默认0.5
        
        Returns:
            Tuple[bool, Optional[np.ndarray], Optional[Dict]]: 
                - success (bool): 是否成功检测和分割
                - mask (Optional[np.ndarray]): 分割掩码，形状为(H, W)，值为0或1，失败时为None
                - detection_info (Optional[Dict]): 检测信息字典，包含以下键值：
                    - 'class_name' (str): 检测到的类别名称
                    - 'confidence' (float): 检测置信度
                    - 'bbox' (List[int]): 边界框坐标 [xmin, ymin, xmax, ymax]
                    - 'center' (List[float]): 对象中心坐标 [x_center, y_center]
                    - 'size' (List[float]): 对象尺寸 [width, height]
                  失败时为None
        
        Raises:
            ValueError: 当color_image格式不正确时抛出
        """
        # 确保输入图像格式正确
        if len(color_image.shape) != 3 or color_image.shape[2] != 3:
            raise ValueError("color_image必须是形状为(H, W, 3)的RGB图像")
        
        # 确保图像数据类型为uint8
        if color_image.dtype != np.uint8:
            color_image = (color_image * 255).astype(np.uint8) if color_image.max() <= 1.0 else color_image.astype(np.uint8)
        
        # 调用检测和分割函数
        return self.detect_and_segment(color_image, target_classes, confidence_threshold)
# 测试函数（可选）
if __name__ == "__main__":
    # 这里可以添加测试代码
    print("YOLO和SAM模块已加载")
    print("使用方法:")
    print("1. 创建YoloAndSam实例: yolo_sam = YoloAndSam()")
    print("2. 初始化模型: yolo_sam.initialize_models()")
    print("3. 处理图像: success, mask, info = yolo_sam.process_rgbd_image(color_image)")
    print("\n或者使用全局函数接口（向后兼容）:")
    print("1. 调用 initialize_models() 初始化模型")
    print("2. 调用 process_rgbd_image(color_image, depth_image, target_classes) 处理图像")
