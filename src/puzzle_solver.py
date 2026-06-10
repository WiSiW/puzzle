#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import numpy as np
import cv2


class PuzzleSolver:
    """拼图求解器"""

    def __init__(self, pieces):
        self.pieces = pieces
        self.corners = []  # 四个角片
        self.solution = []  # 解决方案路径

    def solve(self):
        """主求解流程"""
        # 1. 找出四个角片
        self.find_corners()

        if len(self.corners) < 4:
            print("未能找到足够的角片")
            return None

        print(f"找到角片: {[p.id for p in self.corners]}")

        # 2. 从第一个角片开始拼图
        result = self.assemble_puzzle()

        return result

    def find_corners(self):
        """找出四个角片（有两条直边的零片）"""
        candidates = []

        for piece in self.pieces:
            straight_count = 0
            straight_indices = []

            for i, edge in enumerate(piece.edges):
                if edge['type'] == 'straight':
                    straight_count += 1
                    straight_indices.append(i)

            # 角片应该有两条直边
            if straight_count >= 2:
                candidates.append({
                    'piece': piece,
                    'straight_count': straight_count,
                    'straight_indices': straight_indices
                })

        # 选择4个最合适的作为角片
        candidates.sort(key=lambda x: abs(x['straight_count'] - 2))

        for i, c in enumerate(candidates[:4]):
            c['piece'].is_corner = True
            c['piece'].straight_edges = c['straight_indices']
            self.corners.append(c['piece'])

    def assemble_puzzle(self):
        """拼图组装"""
        # 使用回溯法组装拼图
        used_pieces = set()
        path = []

        # 从第一个角片开始
        success = self.backtrack_solve(
            self.corners[0],
            None,  # 没有前置边缘
            used_pieces,
            path
        )

        if success:
            print(f"拼图完成! 路径: {' -> '.join(map(str, path))}")
            return path
        else:
            print("无法完成拼图")
            return None

    def backtrack_solve(self, current_piece, prev_edge_idx, used_pieces, path):
        """回溯法求解拼图"""
        # 标记当前零片为已使用
        used_pieces.add(current_piece.id)
        path.append(current_piece.id)

        print(f"当前路径: {' -> '.join(map(str, path))}")

        # 检查是否所有零片都已使用
        if len(used_pieces) == len(self.pieces):
            return True

        # 获取当前零片中需要匹配的边缘
        available_edges = self.get_available_edges(current_piece, prev_edge_idx)

        for edge_idx in available_edges:
            edge = current_piece.edges[edge_idx]

            if edge['type'] == 'straight':
                # 直边不需要匹配
                continue

            # 找到匹配的零片
            candidates = self.find_matching_pieces(
                current_piece,
                edge_idx,
                used_pieces
            )

            print(f"  边缘 {edge_idx} 的候选: {[c['piece'].id for c in candidates]}")

            # 尝试每个候选
            for candidate in candidates:
                next_piece = candidate['piece']
                next_edge_idx = candidate['edge_idx']

                if next_piece.id in used_pieces:
                    continue

                # 递归尝试
                success = self.backtrack_solve(
                    next_piece,
                    next_edge_idx,
                    used_pieces.copy(),
                    path.copy()
                )

                if success:
                    return True

            # 如果所有候选都不行，当前路径错误
            if candidates:
                print(f"  分支错误，回溯...")
                return False

        # 如果没有可用边缘且还有剩余零片，说明错误
        if len(used_pieces) < len(self.pieces):
            print(f"  无可用边缘，剩余{len(self.pieces) - len(used_pieces)}个零片，回溯...")
            return False

        return True

    def get_available_edges(self, piece, prev_edge_idx):
        """获取可用于匹配的边缘索引"""
        available = []

        for i in range(4):
            # 跳过已连接的边缘（与上一片连接的边缘）
            if prev_edge_idx is not None:
                # 相对的边缘是已连接的边缘
                opposite = (prev_edge_idx + 2) % 4
                if i == opposite:
                    continue

            available.append(i)

        return available

    def find_matching_pieces(self, target_piece, target_edge_idx, used_pieces):
        """找到与目标边缘匹配的零片"""
        target_edge = target_piece.edges[target_edge_idx]
        target_curve = target_edge['curve']

        candidates = []

        for piece in self.pieces:
            if piece.id in used_pieces or piece.id == target_piece.id:
                continue

            # 检查所有边缘
            for edge_idx, edge in enumerate(piece.edges):
                if edge['type'] == 'straight':
                    continue

                # 类型必须相反 (tab <-> blank)
                if (target_edge['type'] == 'tab' and edge['type'] != 'blank') or \
                   (target_edge['type'] == 'blank' and edge['type'] != 'tab'):
                    continue

                # 对比曲线
                score = self.compare_curves(target_curve, edge['curve'])

                if score is not None and score < 1000:  # 阈值
                    candidates.append({
                        'piece': piece,
                        'edge_idx': edge_idx,
                        'score': score
                    })

        # 按匹配程度排序
        candidates.sort(key=lambda x: x['score'])

        return candidates

    def compare_curves(self, curve1, curve2):
        """比较两条曲线的匹配程度，返回分数（越小越好）"""
        if curve1 is None or curve2 is None:
            return None

        if len(curve1) < 2 or len(curve2) < 2:
            return None

        # 1. 长度检查
        len1 = self.curve_length(curve1)
        len2 = self.curve_length(curve2)

        if len1 == 0 or len2 == 0:
            return None

        length_ratio = max(len1, len2) / min(len1, len2)
        if length_ratio > 1.5:  # 长度差异太大
            return None

        # 2. 标准化曲线
        norm1 = self.normalize_curve(curve1)
        norm2 = self.normalize_curve(curve2)

        # 3. 尝试不同旋转角度
        best_score = float('inf')

        for rotation in range(4):  # 0, 90, 180, 270度
            angle = rotation * np.pi / 2

            # 旋转曲线2
            rotated = self.rotate_curve(norm2, angle)

            # 计算重叠面积
            score = self.compute_overlap_score(norm1, rotated)
            best_score = min(best_score, score)

        return best_score

    def curve_length(self, curve):
        """计算曲线长度"""
        length = 0
        for i in range(len(curve) - 1):
            dx = curve[i+1][0] - curve[i][0]
            dy = curve[i+1][1] - curve[i][1]
            length += np.sqrt(dx*dx + dy*dy)
        return length

    def normalize_curve(self, curve):
        """标准化曲线"""
        if len(curve) == 0:
            return curve

        # 平移到原点
        center = np.mean(curve, axis=0)
        normalized = curve - center

        # 缩放
        max_dist = np.max(np.sqrt(np.sum(normalized**2, axis=1)))
        if max_dist > 0:
            normalized = normalized / max_dist

        return normalized

    def rotate_curve(self, curve, angle):
        """旋转曲线"""
        cos_a = np.cos(angle)
        sin_a = np.sin(angle)

        rotated = np.zeros_like(curve)
        rotated[:, 0] = curve[:, 0] * cos_a - curve[:, 1] * sin_a
        rotated[:, 1] = curve[:, 0] * sin_a + curve[:, 1] * cos_a

        return rotated

    def compute_overlap_score(self, curve1, curve2):
        """计算两条曲线的重叠分数"""
        # 使用Hausdorff距离作为度量
        dist1 = self.hausdorff_distance(curve1, curve2)
        dist2 = self.hausdorff_distance(curve2, curve1)

        return max(dist1, dist2) * 100

    def hausdorff_distance(self, set1, set2):
        """计算Hausdorff距离"""
        max_dist = 0

        for p1 in set1:
            min_dist = float('inf')
            for p2 in set2:
                dist = np.sqrt((p1[0] - p2[0])**2 + (p1[1] - p2[1])**2)
                min_dist = min(min_dist, dist)
            max_dist = max(max_dist, min_dist)

        return max_dist
