import math


def match_minutiae(pts_t, pts_q, translation_x=0, translation_y=0, rotation_deg=0):
    rotation_rad = math.radians(rotation_deg)
    transformed_q = []
    for pt in pts_q:
        rx = pt["x"] * math.cos(rotation_rad) - pt["y"] * math.sin(rotation_rad)
        ry = pt["x"] * math.sin(rotation_rad) + pt["y"] * math.cos(rotation_rad)
        transformed_q.append({
            "x": rx + translation_x,
            "y": ry + translation_y,
            "type": pt["type"],
            "angle": pt["angle"] + rotation_rad,
        })

    t_d = 12.0
    t_r = math.radians(30.0)
    matched_pairs = []
    matched_q_indices = set()

    for pt_t in pts_t:
        best_idx = -1
        min_dist = float("inf")
        for j, pt_q in enumerate(transformed_q):
            if j in matched_q_indices or pt_t["type"] != pt_q["type"]:
                continue
            dist = math.hypot(pt_t["x"] - pt_q["x"], pt_t["y"] - pt_q["y"])
            angle_diff = abs(pt_t["angle"] - pt_q["angle"]) % (2 * math.pi)
            angle_diff = min(angle_diff, 2 * math.pi - angle_diff)
            if dist < t_d and angle_diff < t_r and dist < min_dist:
                min_dist = dist
                best_idx = j
        if best_idx != -1:
            matched_q_indices.add(best_idx)
            matched_pairs.append({
                "template": pt_t,
                "query_orig": pts_q[best_idx],
                "query_trans": transformed_q[best_idx],
            })

    num_matches = len(matched_pairs)
    total_points = max(1, (len(pts_t) + len(pts_q)) / 2)
    score = (num_matches / total_points) * 100.0
    return matched_pairs, score
