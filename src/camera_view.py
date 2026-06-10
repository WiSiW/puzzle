#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from PyQt6.QtWidgets import QLabel
from PyQt6.QtCore import Qt


class CameraView(QLabel):
    """摄像头显示视图"""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumSize(640, 480)
        self.setStyleSheet("background-color: #333;")

    def resizeEvent(self, event):
        super().resizeEvent(event)
