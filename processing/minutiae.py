import math
import numpy as np


def binarize_image(img_data, threshold=127):
    return (img_data > threshold).astype(np.uint8) * 255


def thin_image(bin_img):
    skeleton = (bin_img == 0).astype(np.uint8)
    changed = True
    height, width = skeleton.shape
    iteration = 0
    while changed and iteration < 15:
        changed = False
        to_delete = []
        for r in range(1, height - 1):
            for c in range(1, width - 1):
                if skeleton[r, c] == 1:
                    p2 = int(skeleton[r-1, c]);  p3 = int(skeleton[r-1, c+1])
                    p4 = int(skeleton[r,   c+1]); p5 = int(skeleton[r+1, c+1])
                    p6 = int(skeleton[r+1, c]);   p7 = int(skeleton[r+1, c-1])
                    p8 = int(skeleton[r,   c-1]); p9 = int(skeleton[r-1, c-1])
                    neighbors = [p2, p3, p4, p5, p6, p7, p8, p9]
                    n_sum = sum(neighbors)
                    transitions = sum(
                        1 for i in range(8)
                        if neighbors[i] == 0 and neighbors[(i+1) % 8] == 1
                    )
                    if 2 <= n_sum <= 6 and transitions == 1:
                        if (p2 * p4 * p6 == 0) and (p4 * p6 * p8 == 0):
                            to_delete.append((r, c))
                            changed = True
        for r, c in to_delete:
            skeleton[r, c] = 0
        iteration += 1
    return (1 - skeleton) * 255


def extract_minutiae(thinned_img, border_margin=15):
    height, width = thinned_img.shape
    skeleton = (thinned_img == 0).astype(np.uint8)
    endings = []
    bifurcations = []
    for r in range(border_margin, height - border_margin):
        for c in range(border_margin, width - border_margin):
            if skeleton[r, c] == 1:
                p2 = skeleton[r-1, c];  p3 = skeleton[r-1, c+1]
                p4 = skeleton[r,   c+1]; p5 = skeleton[r+1, c+1]
                p6 = skeleton[r+1, c];  p7 = skeleton[r+1, c-1]
                p8 = skeleton[r,   c-1]; p9 = skeleton[r-1, c-1]
                neighbors = [int(p2), int(p3), int(p4), int(p5),
                             int(p6), int(p7), int(p8), int(p9), int(p2)]
                cn = 0.5 * sum(abs(neighbors[i] - neighbors[i+1]) for i in range(8))
                dy = (r-1 if p2 else r+1 if p6 else r) - r
                dx = (c+1 if p4 else c-1 if p8 else c) - c
                angle = math.atan2(dy, dx)
                if cn == 1:
                    endings.append({"x": int(c), "y": int(r), "type": "ending", "angle": angle})
                elif cn == 3:
                    bifurcations.append({"x": int(c), "y": int(r), "type": "bifurcation", "angle": angle})
    return endings, bifurcations
