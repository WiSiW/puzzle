#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import cv2
import numpy as np
from PyQt6.QtWidgets import (
    QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QPushButton, QLabel, QListWidget, QStackedWidget,
    QFileDialog, QMessageBox, QListWidgetItem
)
from PyQt6.QtCore import Qt, QTimer, QSize
from PyQt6.QtGui import QImage, QPixmap, QIcon

from .camera_view import CameraView
from .puzzle_piece import PuzzlePiece
from .puzzle_solver import PuzzleSolver


class MainWindow(QMainWindow):
    """主窗口"""

    def __init__(self):
        super().__init__()
        self.setWindowTitle("拼图")
        self.resize(1200, 800)

        self.pieces = []  # 存储拼图零片
        self.cap = None  # 摄像头对象
        self.timer = QTimer()
        self.timer.timeout.connect(self.update_camera)

        self.init_ui()

    def init_ui(self):
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        main_layout = QHBoxLayout(central_widget)

        # 左侧列表
        left_widget = QWidget()
        left_layout = QVBoxLayout(left_widget)
        left_layout.setContentsMargins(0, 0, 0, 0)

        self.pieces_list = QListWidget()
        self.pieces_list.setMaximumWidth(220)
        self.pieces_list.setIconSize(QSize(200, 280))  # 放大列表项尺寸
        left_layout.addWidget(QLabel("拼图零片列表:"))
        left_layout.addWidget(self.pieces_list)

        # 右侧内容区
        right_widget = QWidget()
        right_layout = QVBoxLayout(right_widget)
        right_layout.setContentsMargins(0, 0, 0, 0)

        # 堆叠窗口
        self.stacked_widget = QStackedWidget()

        # 页面1: 开始页面
        self.start_page = self.create_start_page()
        self.stacked_widget.addWidget(self.start_page)

        # 页面2: 摄像头页面
        self.camera_page = self.create_camera_page()
        self.stacked_widget.addWidget(self.camera_page)

        # 页面3: 显示保存的零片
        self.display_page = self.create_display_page()
        self.stacked_widget.addWidget(self.display_page)

        right_layout.addWidget(self.stacked_widget)

        # 拼图按钮
        self.solve_btn = QPushButton("进行拼图")
        self.solve_btn.setEnabled(False)
        self.solve_btn.clicked.connect(self.solve_puzzle)
        right_layout.addWidget(self.solve_btn)

        main_layout.addWidget(left_widget)
        main_layout.addWidget(right_widget, stretch=1)

    def create_start_page(self):
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setAlignment(Qt.AlignmentFlag.AlignCenter)

        start_btn = QPushButton("开始")
        start_btn.setFixedSize(150, 60)
        start_btn.clicked.connect(self.show_options)
        layout.addWidget(start_btn)

        return page

    def create_camera_page(self):
        page = QWidget()
        layout = QVBoxLayout(page)

        self.camera_label = CameraView()
        self.camera_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.camera_label.setStyleSheet("background-color: #333;")
        layout.addWidget(self.camera_label)

        btn_layout = QHBoxLayout()

        self.confirm_btn = QPushButton("添加零片")
        self.confirm_btn.setEnabled(False)
        self.confirm_btn.clicked.connect(self.save_piece)

        self.done_btn = QPushButton("完成添加")
        self.done_btn.clicked.connect(self.finish_adding)

        back_btn = QPushButton("返回")
        back_btn.clicked.connect(self.back_to_start)

        btn_layout.addWidget(self.confirm_btn)
        btn_layout.addWidget(self.done_btn)
        btn_layout.addWidget(back_btn)

        layout.addLayout(btn_layout)

        return page

    def create_display_page(self):
        page = QWidget()
        layout = QVBoxLayout(page)

        self.display_label = QLabel()
        self.display_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.display_label.setStyleSheet("background-color: #f0f0f0;")
        layout.addWidget(self.display_label)

        # 添加按钮区域
        btn_layout = QHBoxLayout()

        add_more_btn = QPushButton("继续添加")
        add_more_btn.clicked.connect(self.show_options)

        back_btn = QPushButton("返回开始")
        back_btn.clicked.connect(self.back_to_start)

        btn_layout.addWidget(add_more_btn)
        btn_layout.addWidget(back_btn)

        layout.addLayout(btn_layout)

        return page

    def show_options(self):
        from PyQt6.QtWidgets import QDialog, QDialogButtonBox

        dialog = QDialog(self)
        dialog.setWindowTitle("选择来源")
        dialog.setFixedSize(300, 150)

        layout = QVBoxLayout(dialog)

        btn_layout = QHBoxLayout()

        camera_btn = QPushButton("打开摄像头")
        camera_btn.clicked.connect(lambda: self.open_source("camera", dialog))

        file_btn = QPushButton("打开本地文件")
        file_btn.clicked.connect(lambda: self.open_source("file", dialog))

        btn_layout.addWidget(camera_btn)
        btn_layout.addWidget(file_btn)

        layout.addLayout(btn_layout)

        dialog.exec()

    def open_source(self, source_type, dialog):
        dialog.close()

        if source_type == "camera":
            self.open_camera()
        else:
            self.open_file()

    def open_camera(self):
        self.cap = cv2.VideoCapture(0)
        if not self.cap.isOpened():
            QMessageBox.critical(self, "错误", "无法打开摄像头")
            return

        self.timer.start(30)
        self.confirm_btn.setEnabled(True)
        self.stacked_widget.setCurrentIndex(1)

    def open_file(self):
        file_paths, _ = QFileDialog.getOpenFileNames(
            self, "选择图片", "", "Images (*.png *.jpg *.jpeg *.bmp)"
        )
        if file_paths:
            for file_path in file_paths:
                self.process_image(file_path)

    def update_camera(self):
        if self.cap and self.cap.isOpened():
            ret, frame = self.cap.read()
            if ret:
                # 检测拼图零片
                detected_frame, contours = PuzzlePiece.detect_pieces(frame)
                self.current_contours = contours
                self.current_frame = frame.copy()

                # 显示图像
                rgb_image = cv2.cvtColor(detected_frame, cv2.COLOR_BGR2RGB)
                h, w, ch = rgb_image.shape
                bytes_per_line = ch * w
                qt_image = QImage(rgb_image.data, w, h, bytes_per_line, QImage.Format.Format_RGB888)
                pixmap = QPixmap.fromImage(qt_image)
                self.camera_label.setPixmap(pixmap.scaled(
                    self.camera_label.size(),
                    Qt.AspectRatioMode.KeepAspectRatio,
                    Qt.TransformationMode.SmoothTransformation
                ))

    def save_piece(self):
        """保存零片并继续添加"""
        if hasattr(self, 'current_frame') and hasattr(self, 'current_contours'):
            added_count = 0
            for i, contour in enumerate(self.current_contours):
                piece = PuzzlePiece(self.current_frame, contour, len(self.pieces) + 1)
                # 只保留边角零片（两条直线边）
                if piece.is_corner_piece():
                    self.pieces.append(piece)
                    self.add_piece_to_list(piece)
                    added_count += 1

            if added_count > 0:
                self.solve_btn.setEnabled(True)
                QMessageBox.information(self, "提示", f"成功添加 {added_count} 个边角零片！\n可以继续添加或点击'完成添加'")
            else:
                QMessageBox.information(self, "提示", "未检测到边角零片（需要有两条直线的零片），请继续拍摄")

    def add_piece_to_list(self, piece):
        item = QListWidgetItem()

        # 创建组合图像：零片图片 + 名称 + 四个边缘分别显示
        combined_img = self.create_piece_preview(piece)

        h, w, ch = combined_img.shape
        bytes_per_line = ch * w
        qt_image = QImage(combined_img.data, w, h, bytes_per_line, QImage.Format.Format_RGB888)
        pixmap = QPixmap.fromImage(qt_image)

        item.setIcon(QIcon(pixmap))
        item.setSizeHint(QSize(200, 280))
        item.setText(f"零片 {piece.id}")

        self.pieces_list.addItem(item)

    def create_piece_preview(self, piece):
        """创建零片预览图：
        - 上方：零片图片（160x160）
        - 中间：零片名称
        - 下方：四个边缘分别显示（2x2网格，每个约45x45）
        """
        thumb_size = 160  # 放大两倍
        edge_size = 45    # 单个边缘显示尺寸
        padding = 10

        # 布局：
        # [   零片图片  (160x160)   ]
        # [   四个边缘网格 (100x100) ]
        total_width = thumb_size + padding * 2
        total_height = thumb_size + edge_size * 2 + padding * 4 + 30  # 30为名称区域

        # 创建画布（白色背景）
        canvas = np.ones((total_height, total_width, 3), dtype=np.uint8) * 255

        # 上方：零片缩略图（居中）
        thumb = piece.get_thumbnail(thumb_size, thumb_size)
        y_thumb = padding
        x_thumb = padding
        canvas[y_thumb:y_thumb+thumb_size, x_thumb:x_thumb+thumb_size] = thumb

        # 下方：四个边缘分别显示（2x2网格）
        edges_y = y_thumb + thumb_size + padding + 30  # 30为名称区域
        edges_x_start = (total_width - edge_size * 2 - padding) // 2

        # 四个边缘：左上、右上、左下、右下
        edge_positions = [
            (edges_x_start, edges_y),                           # 左上：边0（上）
            (edges_x_start + edge_size + padding, edges_y),     # 右上：边1（右）
            (edges_x_start, edges_y + edge_size + padding),     # 左下：边2（下）
            (edges_x_start + edge_size + padding, edges_y + edge_size + padding)  # 右下：边3（左）
        ]

        for i, (ex, ey) in enumerate(edge_positions):
            if i < len(piece.edges):
                edge_viz = self.create_single_edge_viz(piece, i, edge_size)
                canvas[ey:ey+edge_size, ex:ex+edge_size] = edge_viz

        return cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)

    def create_single_edge_viz(self, piece, edge_idx, size):
        """创建单个边缘的可视化（黑色背景，白色边缘）"""
        # 创建黑色背景
        viz = np.zeros((size, size, 3), dtype=np.uint8)

        if edge_idx >= len(piece.edges):
            return viz

        edge = piece.edges[edge_idx]
        curve = edge['curve']
        if len(curve) < 2:
            return viz

        # 计算边缘的边界框
        x_coords = [pt[0] for pt in curve]
        y_coords = [pt[1] for pt in curve]
        min_x, max_x = min(x_coords), max(x_coords)
        min_y, max_y = min(y_coords), max(y_coords)

        # 计算缩放比例
        w = max_x - min_x
        h = max_y - min_y
        if w == 0 or h == 0:
            return viz

        scale = min((size - 10) / w, (size - 10) / h)
        offset_x = (size - int(w * scale)) // 2 - int(min_x * scale)
        offset_y = (size - int(h * scale)) // 2 - int(min_y * scale)

        # 绘制边缘曲线（白色）
        scaled_points = []
        for pt in curve:
            x = int(pt[0] * scale) + offset_x
            y = int(pt[1] * scale) + offset_y
            if 0 <= x < size and 0 <= y < size:
                scaled_points.append([x, y])

        if len(scaled_points) >= 2:
            pts = np.array(scaled_points, np.int32).reshape((-1, 1, 2))
            cv2.polylines(viz, [pts], False, (255, 255, 255), 2)

        return viz

    def process_image(self, file_path):
        frame = cv2.imread(file_path)
        if frame is None:
            QMessageBox.critical(self, "错误", "无法读取图片")
            return

        # 检测拼图零片
        detected_frame, contours = PuzzlePiece.detect_pieces(frame)

        if not contours:
            QMessageBox.information(self, "提示", "未检测到拼图零片")
            return

        # 保存每个检测到的边角零片
        added_count = 0
        for i, contour in enumerate(contours):
            piece = PuzzlePiece(frame, contour, len(self.pieces) + 1)
            # 只保留边角零片（两条直线边）
            if piece.is_corner_piece():
                self.pieces.append(piece)
                self.add_piece_to_list(piece)
                added_count += 1

        if added_count > 0:
            self.solve_btn.setEnabled(True)
            self.display_pieces()
        else:
            QMessageBox.information(self, "提示", "未检测到边角零片（需要有两条直线的零片）")

    def display_pieces(self):
        # 创建一个画布显示所有零片
        if not self.pieces:
            return

        cols = 4
        rows = (len(self.pieces) + cols - 1) // cols

        piece_h, piece_w = 150, 150
        canvas_h = rows * piece_h + (rows + 1) * 10
        canvas_w = cols * piece_w + (cols + 1) * 10

        canvas = np.ones((canvas_h, canvas_w, 3), dtype=np.uint8) * 240

        for i, piece in enumerate(self.pieces):
            row = i // cols
            col = i % cols

            x = col * piece_w + (col + 1) * 10
            y = row * piece_h + (row + 1) * 10

            piece_img = piece.get_thumbnail(piece_w, piece_h)
            ph, pw = piece_img.shape[:2]

            canvas[y:y+ph, x:x+pw] = piece_img

            # 添加标号
            cv2.putText(canvas, str(piece.id), (x + 5, y + 20),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)

        # 显示
        rgb_image = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb_image.shape
        bytes_per_line = ch * w
        qt_image = QImage(rgb_image.data, w, h, bytes_per_line, QImage.Format.Format_RGB888)
        pixmap = QPixmap.fromImage(qt_image)
        self.display_label.setPixmap(pixmap)

        self.stacked_widget.setCurrentIndex(2)

    def finish_adding(self):
        """完成添加，显示所有零片"""
        self.close_camera()
        self.display_pieces()

    def back_to_start(self):
        self.close_camera()
        self.stacked_widget.setCurrentIndex(0)

    def close_camera(self):
        if self.timer.isActive():
            self.timer.stop()
        if self.cap:
            self.cap.release()
            self.cap = None

    def closeEvent(self, event):
        self.close_camera()
        event.accept()

    def solve_puzzle(self):
        if len(self.pieces) < 2:
            QMessageBox.information(self, "提示", "至少需要2个零片才能拼图")
            return

        solver = PuzzleSolver(self.pieces)
        result = solver.solve()

        if result:
            QMessageBox.information(self, "完成", f"拼图完成!\n路径: {' -> '.join(map(str, result))}")
        else:
            QMessageBox.information(self, "提示", "无法完成拼图")
