#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import cv2
import numpy as np


class PuzzlePiece:
    """拼图零片类"""

    def __init__(self, image, contour, piece_id):
        self.id = piece_id
        self.contour = contour
        self.edges = []  # 四条边缘
        self.edge_types = []  # 边缘类型: 'straight', 'tab', 'blank'

        # 提取零片图像
        self.extract_piece(image)

        # 分析边缘
        self.analyze_edges()

    def extract_piece(self, image):
        """从原图中提取零片，去除黑色背景"""
        x, y, w, h = cv2.boundingRect(self.contour)

        # 添加边距
        margin = 10
        x1 = max(0, x - margin)
        y1 = max(0, y - margin)
        x2 = min(image.shape[1], x + w + margin)
        y2 = min(image.shape[0], y + h + margin)

        # 提取区域
        self.image = image[y1:y2, x1:x2].copy()
        self.offset = (x1, y1)

        # 创建基于轮廓的基础掩码
        mask = np.zeros((y2 - y1, x2 - x1), dtype=np.uint8)
        adjusted_contour = self.contour - np.array([x1, y1])
        cv2.fillPoly(mask, [adjusted_contour], 255)

        # 排除黑色背景（像素值小于30的部分）
        gray = cv2.cvtColor(self.image, cv2.COLOR_BGR2GRAY)
        non_black_mask = gray > 30

        # 最终掩码：轮廓内且非黑色
        self.mask = mask & (non_black_mask.astype(np.uint8) * 255)

    def analyze_edges(self):
        """分析零片的四个边缘"""
        h, w = self.image.shape[:2]

        # 获取凸包和近似多边形
        hull = cv2.convexHull(self.contour)
        epsilon = 0.02 * cv2.arcLength(hull, True)
        approx = cv2.approxPolyDP(hull, epsilon, True)

        # 找到四个角点
        if len(approx) >= 4:
            # 使用最小外接矩形
            rect = cv2.minAreaRect(self.contour)
            box = cv2.boxPoints(rect)
            box = np.intp(box)

            # 按顺序排序四个角点 (左上、右上、右下、左下)
            corners = self.order_corners(box)
        else:
            # 使用边界框
            x, y, w, h = cv2.boundingRect(self.contour)
            corners = np.array([
                [x, y],
                [x + w, y],
                [x + w, y + h],
                [x, y + h]
            ])

        # 将角点转换为相对于提取图像的坐标
        self.corners = corners - np.array(self.offset)

        # 分析四条边
        edges_data = []
        for i in range(4):
            corner1 = self.corners[i]
            corner2 = self.corners[(i + 1) % 4]

            edge_curve = self.extract_edge_curve(corner1, corner2)
            edge_type = self.classify_edge(edge_curve, corner1, corner2)

            edges_data.append({
                'curve': edge_curve,
                'type': edge_type,
                'start': corner1,
                'end': corner2
            })

        self.edges = edges_data

    def order_corners(self, corners):
        """按顺序排序角点"""
        # 计算中心点
        center = np.mean(corners, axis=0)

        # 按角度排序
        angles = np.arctan2(corners[:, 1] - center[1], corners[:, 0] - center[0])
        sorted_indices = np.argsort(angles)

        return corners[sorted_indices]

    def extract_edge_curve(self, start, end):
        """提取两个角点之间的边缘曲线，排除黑色背景"""
        # 创建边缘线附近的感兴趣区域
        x1, y1 = start
        x2, y2 = end

        # 使用多边形近似获取边缘点
        edge_points = []

        # 获取轮廓点（转换为相对于提取图像的坐标）
        adjusted_contour = self.contour - np.array(self.offset)

        # 获取灰度图用于排除黑色背景
        gray = cv2.cvtColor(self.image, cv2.COLOR_BGR2GRAY)

        # 找到靠近边缘线且在掩码内且非黑色的点
        for pt in adjusted_contour:
            px, py = pt[0]  # 已经是相对于提取图像的坐标

            # 检查是否在图像范围内
            if 0 <= py < self.image.shape[0] and 0 <= px < self.image.shape[1]:
                # 排除黑色背景（灰度值小于30）
                if gray[py, px] < 30:
                    continue

            # 计算点到线段的距离（使用原始坐标）
            dist = self.point_to_line_distance(px, py, x1, y1, x2, y2)
            if dist < 10:  # 阈值
                edge_points.append([px, py])

        if len(edge_points) < 2:
            return np.array([[x1, y1], [x2, y2]])

        return np.array(edge_points)

    def point_to_line_distance(self, px, py, x1, y1, x2, y2):
        """计算点到线段的距离"""
        line_len = np.sqrt((x2 - x1) ** 2 + (y2 - y1) ** 2)
        if line_len == 0:
            return np.sqrt((px - x1) ** 2 + (py - y1) ** 2)

        t = max(0, min(1, ((px - x1) * (x2 - x1) + (py - y1) * (y2 - y1)) / (line_len ** 2)))
        proj_x = x1 + t * (x2 - x1)
        proj_y = y1 + t * (y2 - y1)

        return np.sqrt((px - proj_x) ** 2 + (py - proj_y) ** 2)

    def classify_edge(self, edge_curve, start, end):
        """分类边缘类型: straight(直线), tab(榫头/凸起), blank(卯眼/凹陷)"""
        if len(edge_curve) < 3:
            return 'straight'

        # 计算边缘与直线的偏差
        x1, y1 = start
        x2, y2 = end
        line_len = np.sqrt((x2 - x1) ** 2 + (y2 - y1) ** 2)

        if line_len == 0:
            return 'straight'

        # 计算所有点到直线的距离
        distances = []
        for pt in edge_curve:
            px, py = pt
            dist = self.point_to_line_distance(px, py, x1, y1, x2, y2)
            # 判断在直线的哪一侧
            cross = (x2 - x1) * (py - y1) - (y2 - y1) * (px - x1)
            if cross > 0:
                distances.append(dist)
            else:
                distances.append(-dist)

        max_dist = max(distances) if distances else 0
        min_dist = min(distances) if distances else 0
        print(edge_curve)
        # 计算直线度：拟合直线与边缘点的方差
        if len(edge_curve) >= 3:
            # 使用PCA分析边缘的直线度
            edge_array = np.array(edge_curve)
            mean = np.mean(edge_array, axis=0)
            centered = edge_array - mean
            cov = np.dot(centered.T, centered) / len(edge_array)
            print(cov)
            eigenvalues = np.linalg.eigvals(cov)
            print(eigenvalues)
            eigenvalues = np.sort(eigenvalues)[::-1]

            # 直线度 = 大特征值 / (小特征值 + 极小值)
            straightness = eigenvalues[0] / (eigenvalues[1] + 1e-10)

            # 判断边缘类型
            # 直线：直线度很高且最大偏差小
            if straightness > 50 and abs(max_dist) < 8 and abs(min_dist) < 8:
                return 'straight'
            elif max_dist > 8:
                return 'tab'  # 凸起
            else:
                return 'blank'  # 凹陷

        # 默认返回直线
        return 'straight'

    def get_thumbnail(self, width=150, height=150):
        """获取缩略图"""
        if self.image is None:
            return np.zeros((height, width, 3), dtype=np.uint8)

        # 保持比例缩放
        h, w = self.image.shape[:2]
        scale = min(width / w, height / h)
        new_w = int(w * scale)
        new_h = int(h * scale)

        resized = cv2.resize(self.image, (new_w, new_h))

        # 创建画布
        canvas = np.zeros((height, width, 3), dtype=np.uint8)
        y_offset = (height - new_h) // 2
        x_offset = (width - new_w) // 2

        # 应用掩码
        mask_resized = cv2.resize(self.mask, (new_w, new_h))
        for c in range(3):
            canvas[y_offset:y_offset+new_h, x_offset:x_offset+new_w, c] = \
                resized[:, :, c] * (mask_resized > 128)

        return canvas

    @staticmethod
    def detect_pieces(image):
        """检测图像中的所有拼图零片，返回标记后的图像和轮廓列表"""
        result = image.copy()

        # 转换为灰度图
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

        # 排除黑色背景：创建非黑色区域掩码
        # 假设黑色背景像素值小于30
        non_black_mask = gray > 30

        # 高斯模糊
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)

        # 边缘检测
        edges = cv2.Canny(blurred, 50, 150)

        # 排除黑色背景的边缘
        edges = edges & (non_black_mask.astype(np.uint8) * 255)

        # 形态学操作
        kernel = np.ones((5, 5), np.uint8)
        edges = cv2.dilate(edges, kernel, iterations=1)
        edges = cv2.erode(edges, kernel, iterations=1)

        # 查找轮廓
        contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        # 筛选拼图零片：排除黑色背景区域
        valid_contours = []
        for contour in contours:
            area = cv2.contourArea(contour)
            if area < 1000:  # 最小面积阈值
                continue

            # 创建该轮廓的掩码
            mask = np.zeros_like(gray)
            cv2.drawContours(mask, [contour], -1, 255, -1)

            # 检查轮廓内部的平均亮度（排除黑色背景）
            mean_brightness = cv2.mean(gray, mask=mask)[0]
            if mean_brightness < 30:  # 如果平均亮度太低，认为是黑色背景
                continue

            valid_contours.append(contour)

        # 用绿色线条绘制轮廓
        cv2.drawContours(result, valid_contours, -1, (0, 255, 0), 2)

        return result, valid_contours

    def get_edge_curve_for_comparison(self, edge_idx):
        """获取用于比对的边缘曲线"""
        if edge_idx < len(self.edges):
            return self.edges[edge_idx]['curve']
        return None

    def is_corner_piece(self):
        """判断是否为边角零片（只有两条边是直线）"""
        straight_count = sum(1 for edge in self.edges if edge['type'] == 'straight')
        return straight_count == 2
