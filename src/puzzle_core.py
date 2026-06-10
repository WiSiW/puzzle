import cv2
import numpy as np
from scipy.spatial.distance import directed_hausdorff

# ========= 基础 =========

def hausdorff(a, b):
    return max(
        directed_hausdorff(a, b)[0],
        directed_hausdorff(b, a)[0]
    )

def resample(points, n=100):
    d = np.cumsum(np.sqrt(np.sum(np.diff(points, axis=0)**2, axis=1)))
    d = np.insert(d, 0, 0)
    t = np.linspace(0, d[-1], n)

    new_points = []
    for i in t:
        idx = np.searchsorted(d, i)
        if idx == 0:
            new_points.append(points[0])
        else:
            ratio = (i - d[idx-1]) / (d[idx] - d[idx-1] + 1e-6)
            p = points[idx-1]*(1-ratio) + points[idx]*ratio
            new_points.append(p)

    return np.array(new_points)


# ========= 轮廓提取 =========

def extract_contour(path):
    img = cv2.imread(path)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_OTSU)

    if np.mean(binary) < 127:
        binary = cv2.bitwise_not(binary)

    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    print(contours)
    return max(contours, key=cv2.contourArea)


# ========= 边拆分 =========

def split_edges(cnt):
    pts = cnt.squeeze()

    rect = cv2.minAreaRect(cnt)
    box = cv2.boxPoints(rect)
    box = np.int32(box)

    indices = []
    for c in box:
        d = np.linalg.norm(pts - c, axis=1)
        indices.append(np.argmin(d))

    indices = sorted(indices)

    edges = []
    for i in range(4):
        s = indices[i]
        e = indices[(i+1)%4]

        if s < e:
            seg = pts[s:e]
        else:
            seg = np.concatenate([pts[s:], pts[:e]])

        edges.append(seg)

    return edges


# ========= 凹凸判断 =========

def is_convex(seg, center):
    mid = seg[len(seg)//2]
    v = mid - center

    p1, p2 = seg[0], seg[-1]
    edge_dir = p2 - p1
    normal = np.array([-edge_dir[1], edge_dir[0]])

    return np.dot(v, normal) > 0


# ========= 位姿计算 =========

def compute_transform(a, b):
    a = resample(a)
    b = resample(b)

    b[:,0] *= -1  # 镜像

    M, _ = cv2.estimateAffinePartial2D(b.astype(np.float32), a.astype(np.float32))
    return M


def decompose(M):
    dx = M[0,2]
    dy = M[1,2]
    angle = np.arctan2(M[1,0], M[0,0])
    return dx, dy, float(np.degrees(angle))


# ========= 主流程 =========

def process_images(paths):
    print(paths)
    pieces = []

    for p in paths:
        print(p)
        cnt = extract_contour(p)
        # print(len(cnt))
        edges = split_edges(cnt)
        # print(len(edges))
        center = cnt.squeeze().mean(axis=0)
        # print(center)
        
        for e in edges:
            print(is_convex(e, center))
        pieces.append({
            "path": p,
            "contour": cnt,
            "edges": [{
                "points": e,
                "convex": is_convex(e, center)
            } for e in edges]
        })

    results = []
    for i in range(len(pieces)):
        print(i)
        for j in range(i+1, len(pieces)):
            print(i, j)

            for idxA, eA in enumerate(pieces[i]["edges"]):
                for idxB, eB in enumerate(pieces[j]["edges"]):
                    # print(eA, eB)
                    if eA["convex"] == eB["convex"]:
                        continue

                    M = compute_transform(eA["points"], eB["points"])
                    dx, dy, angle = decompose(M)

                    results.append({
                        "pieceA": i,
                        "edgeA": idxA,
                        "pieceB": j,
                        "edgeB": idxB,
                        "transform": {
                            "translate": [dx, dy],
                            "rotate": angle
                        }
                    })

    return {
        "matches": results
    }