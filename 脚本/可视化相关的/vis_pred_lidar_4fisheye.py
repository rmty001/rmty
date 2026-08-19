import argparse
import os
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np

cv2.setNumThreads(0)

CAMERA_NAMES = ("front", "right", "left", "back")
CAMERA_GRID_ORDER = ("front", "right", "left", "back")
IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")
CAMERA_TITLE = {
    "front": "FRONT",
    "right": "RIGHT",
    "left": "LEFT",
    "back": "BACK",
}
BOX_COLOR = (0, 255, 0)
GT_BOX_COLOR = (0, 0, 255)
TEXT_COLOR = (0, 255, 0)
GRID_COLOR = (127, 127, 127)


def parse_result_lidar_line(line):
    data = line.strip().split()
    if len(data) < 16:
        return None
    cls = data[0]
    h, w, l = map(float, data[8:11])
    x, y, z = map(float, data[11:14])
    yaw = float(data[14])
    score = float(data[15])
    return cls, [h, w, l], [x, y, z], yaw, score


def parse_kitti_label_line(line):
    data = line.strip().split()
    if len(data) < 15:
        return None
    cls = data[0]
    h, w, l = map(float, data[8:11])
    x, y, z = map(float, data[11:14])
    yaw = float(data[14])
    return cls, [h, w, l], [x, y, z], yaw


def get_3d_bbox_corners_lidar(center, size, yaw):
    h, w, l = size
    x_corners = [l / 2, l / 2, -l / 2, -l / 2, l / 2, l / 2, -l / 2, -l / 2]
    y_corners = [w / 2, -w / 2, -w / 2, w / 2, w / 2, -w / 2, -w / 2, w / 2]
    z_corners = [h / 2, h / 2, h / 2, h / 2, -h / 2, -h / 2, -h / 2, -h / 2]
    corners = np.vstack([x_corners, y_corners, z_corners])

    c_val, s_val = np.cos(yaw), np.sin(yaw)
    rot_z = np.array(
        [
            [c_val, -s_val, 0],
            [s_val, c_val, 0],
            [0, 0, 1],
        ],
        dtype=np.float32,
    )
    corners = rot_z @ corners
    return (corners.T + np.array(center, dtype=np.float32)).astype(np.float32)


def project_points_fisheye(points_3d, k_fisheye, dist, lidar2cam):
    if points_3d.size == 0:
        return np.empty((0, 2), dtype=np.float64)

    points_3d_h = np.hstack(
        [points_3d, np.ones((points_3d.shape[0], 1), dtype=np.float64)]
    )
    cam_points = (lidar2cam @ points_3d_h.T).T[:, :3].astype(np.float64)

    k_fisheye = np.array(k_fisheye, dtype=np.float64)
    dist = np.array(dist, dtype=np.float64).flatten()

    x_coord = cam_points[:, 0]
    y_coord = cam_points[:, 1]
    z_coord = cam_points[:, 2]

    eps = 1e-6
    r_xy = np.sqrt(x_coord**2 + y_coord**2)
    theta = np.arctan2(r_xy, z_coord + eps)
    phi = np.arctan2(y_coord, x_coord)

    k1, k2, k3, k4 = dist
    theta2 = theta * theta
    theta_d = theta * (
        1
        + k1 * theta2
        + k2 * theta2**2
        + k3 * theta2**3
        + k4 * theta2**4
    )

    fx, fy = k_fisheye[0, 0], k_fisheye[1, 1]
    cx, cy = k_fisheye[0, 2], k_fisheye[1, 2]

    u_coord = cx + fx * theta_d * np.cos(phi)
    v_coord = cy + fy * theta_d * np.sin(phi)

    return np.stack([u_coord, v_coord], axis=-1)


def draw_bbox_simple(img, corners_2d, color=BOX_COLOR, thickness=2):
    if len(corners_2d) < 8:
        return img

    corners_2d = corners_2d.astype(int)
    edges = [
        (0, 1), (1, 2), (2, 3), (3, 0),
        (4, 5), (5, 6), (6, 7), (7, 4),
        (0, 4), (1, 5), (2, 6), (3, 7),
    ]
    for i_val, j_val in edges:
        cv2.line(img, tuple(corners_2d[i_val]), tuple(corners_2d[j_val]), color, thickness, cv2.LINE_AA)
    return img


def read_fisheye_calib(calib_path):
    calib = {}
    with open(calib_path, "r", encoding="utf-8") as file:
        for line in file:
            if ":" not in line:
                continue
            key, value = line.strip().split(":", 1)
            calib[key] = np.array(
                [float(item) for item in value.strip().split()],
                dtype=np.float64,
            )

    if "P0" not in calib or "Tr_velo_to_cam" not in calib or "dist" not in calib:
        raise ValueError(f"Missing required calibration fields in: {calib_path}")

    p0 = calib["P0"]
    if p0.size == 12:
        k_fisheye = p0.reshape(3, 4)[:, :3]
    elif p0.size == 9:
        k_fisheye = p0.reshape(3, 3)
    else:
        raise ValueError(f"Unsupported P0 size in: {calib_path}")

    dist = calib["dist"].flatten()
    lidar2cam = calib["Tr_velo_to_cam"].reshape(3, 4)
    return k_fisheye, dist, lidar2cam


def find_frame_file(directory, frame_id, exts=None):
    directory = Path(directory)
    if not directory.exists():
        return None

    if exts is None:
        matches = [path for path in directory.glob(f"{frame_id}.*") if path.is_file()]
    else:
        matches = []
        for ext in exts:
            path = directory / f"{frame_id}{ext}"
            if path.is_file():
                matches.append(path)

    if not matches:
        return None

    preferred_suffixes = list(exts) if exts is not None else list(IMAGE_EXTENSIONS) + [".txt"]
    for suffix in preferred_suffixes:
        for path in matches:
            if path.suffix.lower() == suffix.lower():
                return path
    return sorted(matches)[0]


def resolve_view_file(root_dir, camera_name, frame_id, file_kind):
    root_dir = Path(root_dir)
    if file_kind == "image":
        candidates = [
            root_dir / camera_name / "images",
            root_dir / f"image_{camera_name}",
            root_dir / camera_name,
            root_dir / {
                "front": "image0",
                "right": "image1",
                "left": "image2",
                "back": "image3",
            }[camera_name],
        ]
        return next(
            (
                file_path
                for candidate in candidates
                for file_path in [find_frame_file(candidate, frame_id, IMAGE_EXTENSIONS)]
                if file_path is not None
            ),
            None,
        )

    if file_kind == "label":
        candidates = [
            root_dir / f"label_{camera_name}",
            root_dir / camera_name / "labels",
            root_dir / camera_name,
        ]
        return next(
            (
                file_path
                for candidate in candidates
                for file_path in [find_frame_file(candidate, frame_id, (".txt",))]
                if file_path is not None
            ),
            None,
        )

    candidates = [
        root_dir / camera_name / "calibs",
        root_dir / f"calib_{camera_name}",
        root_dir / camera_name,
        root_dir / {
            "front": "calib_front",
            "right": "calib_right",
            "left": "calib_left",
            "back": "calib_back",
        }[camera_name],
    ]
    return next(
        (
            file_path
            for candidate in candidates
            for file_path in [find_frame_file(candidate, frame_id, (".txt",))]
            if file_path is not None
        ),
        None,
    )


def box_visible_in_image(corners_2d, image_shape, min_visible_points=2):
    if corners_2d is None or len(corners_2d) == 0:
        return False

    height, width = image_shape[:2]
    u_coord = corners_2d[:, 0]
    v_coord = corners_2d[:, 1]

    inside_mask = (
        np.isfinite(u_coord)
        & np.isfinite(v_coord)
        & (u_coord >= 0)
        & (u_coord < width)
        & (v_coord >= 0)
        & (v_coord < height)
    )
    return int(np.sum(inside_mask)) >= min_visible_points


def count_visible_points(corners_2d, image_shape):
    if corners_2d is None or len(corners_2d) == 0:
        return 0

    height, width = image_shape[:2]
    u_coord = corners_2d[:, 0]
    v_coord = corners_2d[:, 1]
    inside_mask = (
        np.isfinite(u_coord)
        & np.isfinite(v_coord)
        & (u_coord >= 0)
        & (u_coord < width)
        & (v_coord >= 0)
        & (v_coord < height)
    )
    return int(np.sum(inside_mask))


def camera_alignment_score(center, lidar2cam):
    center_h = np.array([center[0], center[1], center[2], 1.0], dtype=np.float64)
    center_cam = (lidar2cam @ center_h)[:3]
    norm = np.linalg.norm(center_cam)
    if norm < 1e-6:
        return -np.inf
    return float(center_cam[2] / norm)


def draw_label(img, text, anchor_xy, color=TEXT_COLOR):
    x_coord = int(round(anchor_xy[0]))
    y_coord = int(round(anchor_xy[1]))
    x_coord = max(0, x_coord)
    y_coord = max(20, y_coord)
    cv2.putText(
        img,
        text,
        (x_coord, y_coord),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        color,
        2,
        cv2.LINE_AA,
    )


def draw_view_title(img, camera_name):
    title = CAMERA_TITLE.get(camera_name, camera_name.upper())
    cv2.putText(
        img,
        title,
        (12, 28),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.9,
        (80, 127, 255),
        2,
        cv2.LINE_AA,
    )
    return img


def resize_to_height(image, target_height):
    src_h, src_w = image.shape[:2]
    if src_h == target_height:
        return image
    target_width = int(round(src_w * (target_height / max(src_h, 1))))
    return cv2.resize(image, (target_width, target_height), interpolation=cv2.INTER_LINEAR)


def resize_to_width(image, target_width):
    src_h, src_w = image.shape[:2]
    if src_w == target_width:
        return image
    target_height = int(round(src_h * (target_width / max(src_w, 1))))
    return cv2.resize(image, (target_width, target_height), interpolation=cv2.INTER_LINEAR)


def pad_to_size(image, target_height, target_width):
    src_h, src_w = image.shape[:2]
    canvas = np.zeros((target_height, target_width, 3), dtype=image.dtype)
    y_offset = max((target_height - src_h) // 2, 0)
    x_offset = max((target_width - src_w) // 2, 0)
    paste_h = min(src_h, target_height)
    paste_w = min(src_w, target_width)
    canvas[y_offset:y_offset + paste_h, x_offset:x_offset + paste_w] = image[:paste_h, :paste_w]
    return canvas


def assemble_camera_grid(view_images):
    heights = [img.shape[0] for img in view_images.values()]
    widths = [img.shape[1] for img in view_images.values()]
    cell_height = max(heights)
    cell_width = max(widths)

    ordered = [pad_to_size(view_images[name], cell_height, cell_width) for name in CAMERA_GRID_ORDER]
    top_row = np.concatenate([ordered[0], ordered[1]], axis=1)
    bottom_row = np.concatenate([ordered[2], ordered[3]], axis=1)
    return np.concatenate([top_row, bottom_row], axis=0)


def draw_bev_background(bev):
    bev_h, bev_w = bev.shape[:2]
    center = (bev_w // 2, bev_h // 2)
    bev_range = 115.0
    bev_resolution = bev_range / bev_h

    for cir in range(int(bev_range / 2 / 10)):
        radius = int((cir + 1) * 10 / bev_resolution)
        cv2.circle(bev, center, radius, GRID_COLOR, 1, cv2.LINE_AA)

    cv2.line(bev, (0, center[1]), (bev_w, center[1]), GRID_COLOR, 1, cv2.LINE_AA)
    cv2.line(bev, (center[0], 0), (center[0], bev_h), GRID_COLOR, 1, cv2.LINE_AA)

    cv2.putText(
        bev,
        "BEV",
        (12, 28),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.9,
        (80, 127, 255),
        2,
        cv2.LINE_AA,
    )
    return bev


def draw_single_box_on_bev(bev, center, size, yaw, color=BOX_COLOR, thickness=2, bev_range=115.0):
    bev_h, bev_w = bev.shape[:2]
    bev_resolution = bev_range / bev_h

    corners_3d = get_3d_bbox_corners_lidar(center, size, yaw)
    bev_corners = corners_3d[[0, 1, 2, 3], :2]

    xs = bev_corners[:, 0] / bev_resolution + bev_w / 2.0
    ys = -bev_corners[:, 1] / bev_resolution + bev_h / 2.0
    pts = np.stack([xs, ys], axis=1).astype(np.int32)

    edges = ((0, 1), (1, 2), (2, 3), (3, 0))
    for p1, p2 in edges:
        cv2.line(bev, tuple(pts[p1]), tuple(pts[p2]), color, thickness, cv2.LINE_AA)
    return bev


def load_gt_labels(label_path):
    if label_path is None or not Path(label_path).is_file():
        return []

    results = []
    with open(label_path, "r", encoding="utf-8") as file:
        for line in file:
            parsed = parse_kitti_label_line(line)
            if parsed is None:
                continue
            results.append(parsed)
    return results


def build_bev_canvas(pred_results, gt_results, target_height):
    bev = np.zeros((target_height, target_height, 3), dtype=np.uint8)
    bev = draw_bev_background(bev)
    for cls, size, center, yaw, score in pred_results:
        _ = cls
        _ = score
        bev = draw_single_box_on_bev(bev, center, size, yaw, color=BOX_COLOR, thickness=2)
    for cls, size, center, yaw in gt_results:
        _ = cls
        bev = draw_single_box_on_bev(bev, center, size, yaw, color=GT_BOX_COLOR, thickness=2)
    bev = np.rot90(bev, k=1).copy()
    return bev


def render_camera_view(image_path, calib_path, parsed_results, gt_results, camera_name):
    img = cv2.imread(str(image_path))
    if img is None:
        raise ValueError(f"failed to read image: {image_path}")

    k_fisheye, dist, lidar2cam = read_fisheye_calib(str(calib_path))
    img = draw_view_title(img, camera_name)

    for cls, size, center, yaw, score in parsed_results:
        corners_3d = get_3d_bbox_corners_lidar(center, size, yaw)
        corners_2d = project_points_fisheye(corners_3d, k_fisheye, dist, lidar2cam)
        if not box_visible_in_image(corners_2d, img.shape):
            continue

        img = draw_bbox_simple(img, corners_2d, color=BOX_COLOR, thickness=2)
        visible_points = corners_2d[
            (corners_2d[:, 0] >= 0)
            & (corners_2d[:, 0] < img.shape[1])
            & (corners_2d[:, 1] >= 0)
            & (corners_2d[:, 1] < img.shape[0])
        ]
        text_anchor = visible_points[0] if len(visible_points) > 0 else corners_2d[0]
        draw_label(img, f"{cls}:{score:.2f}", text_anchor, BOX_COLOR)

    for cls, size, center, yaw in gt_results:
        corners_3d = get_3d_bbox_corners_lidar(center, size, yaw)
        corners_2d = project_points_fisheye(corners_3d, k_fisheye, dist, lidar2cam)
        if not box_visible_in_image(corners_2d, img.shape):
            continue

        img = draw_bbox_simple(img, corners_2d, color=GT_BOX_COLOR, thickness=2)
        visible_points = corners_2d[
            (corners_2d[:, 0] >= 0)
            & (corners_2d[:, 0] < img.shape[1])
            & (corners_2d[:, 1] >= 0)
            & (corners_2d[:, 1] < img.shape[0])
        ]
        text_anchor = visible_points[0] if len(visible_points) > 0 else corners_2d[0]
        draw_label(img, cls, text_anchor, GT_BOX_COLOR)
    return img


def process_single_frame(result_name, result_dir, image_root_dir, calib_root_dir, save_dir, score_thresh):
    if not result_name.endswith(".txt"):
        return

    frame_id = os.path.splitext(result_name)[0]
    result_path = os.path.join(result_dir, result_name)
    if not os.path.exists(result_path):
        return

    parsed_results = []
    with open(result_path, "r", encoding="utf-8") as file:
        for line in file:
            parsed = parse_result_lidar_line(line)
            if parsed is None:
                continue
            cls, size, center, yaw, score = parsed
            if score < score_thresh:
                continue
            parsed_results.append((cls, size, center, yaw, score))

    gt_results = {}
    gt_bev_results = []
    for camera_name in CAMERA_GRID_ORDER:
        label_path = resolve_view_file(image_root_dir, camera_name, frame_id, "label")
        if label_path is None:
            label_path = resolve_view_file(calib_root_dir, camera_name, frame_id, "label")
        camera_gt = load_gt_labels(label_path)
        gt_results[camera_name] = camera_gt
        gt_bev_results.extend(camera_gt)

    camera_contexts = {}
    for camera_name in CAMERA_GRID_ORDER:
        image_path = resolve_view_file(image_root_dir, camera_name, frame_id, "image")
        calib_path = resolve_view_file(calib_root_dir, camera_name, frame_id, "calib")
        if image_path is None or calib_path is None:
            print(f"Skip {frame_id}: missing image or calib for {camera_name}")
            return

        img = cv2.imread(str(image_path))
        if img is None:
            print(f"Skip {frame_id}: failed to read image for {camera_name}")
            return

        try:
            k_fisheye, dist, lidar2cam = read_fisheye_calib(str(calib_path))
        except Exception as exc:
            print(f"Skip {frame_id}: calib error for {camera_name}: {exc}")
            return

        camera_contexts[camera_name] = {
            "image_path": image_path,
            "calib_path": calib_path,
            "image_shape": img.shape,
            "lidar2cam": lidar2cam,
            "k_fisheye": k_fisheye,
            "dist": dist,
        }

    assigned_results = {camera_name: [] for camera_name in CAMERA_GRID_ORDER}
    for cls, size, center, yaw, score in parsed_results:
        best_camera = None
        best_score = None
        for camera_name in CAMERA_GRID_ORDER:
            ctx = camera_contexts[camera_name]
            corners_3d = get_3d_bbox_corners_lidar(center, size, yaw)
            corners_2d = project_points_fisheye(
                corners_3d,
                ctx["k_fisheye"],
                ctx["dist"],
                ctx["lidar2cam"],
            )
            visible_count = count_visible_points(corners_2d, ctx["image_shape"])
            if visible_count == 0:
                continue

            # 先按“物体中心与相机光轴的夹角”分配，再用可见角点数打破平局
            assign_score = camera_alignment_score(center, ctx["lidar2cam"]) + visible_count * 1e-3
            if best_score is None or assign_score > best_score:
                best_score = assign_score
                best_camera = camera_name

        if best_camera is not None:
            assigned_results[best_camera].append((cls, size, center, yaw, score))

    view_images = {}
    for camera_name in CAMERA_GRID_ORDER:
        ctx = camera_contexts[camera_name]
        try:
            view_images[camera_name] = render_camera_view(
                ctx["image_path"],
                ctx["calib_path"],
                assigned_results[camera_name],
                gt_results[camera_name],
                camera_name,
            )
        except Exception as exc:
            print(f"Skip {frame_id}: failed on {camera_name}: {exc}")
            return

    mosaic = assemble_camera_grid(view_images)
    bev = build_bev_canvas(parsed_results, gt_bev_results, mosaic.shape[0])
    bev = resize_to_height(bev, mosaic.shape[0])

    final_image = np.concatenate([bev, mosaic], axis=1)

    os.makedirs(save_dir, exist_ok=True)
    save_path = Path(save_dir) / f"{frame_id}.jpg"
    cv2.imwrite(str(save_path), final_image)
    print(f"Saved: {save_path}")


def visualize(result_dir, image_root_dir, calib_root_dir, save_dir, score_thresh=0.1, num_workers=8):
    os.makedirs(save_dir, exist_ok=True)
    file_list = sorted([name for name in os.listdir(result_dir) if name.endswith(".txt")])
    args = [
        (name, result_dir, image_root_dir, calib_root_dir, save_dir, score_thresh)
        for name in file_list
    ]

    if num_workers <= 1:
        for arg in args:
            process_single_frame(*arg)
        return

    with Pool(num_workers) as pool:
        pool.starmap(process_single_frame, args)


def build_argparser():
    parser = argparse.ArgumentParser(
        description="Visualize each frame as one canvas: left BEV, right 2x2 fisheye views."
    )
    parser.add_argument("--result_dir", required=True, help="Directory of lidar prediction txt files.")
    parser.add_argument("--gt_root",default=None, help="Root directory that contains image_front/image_right/image_left/image_back and calib_front/... folders.")
    parser.add_argument("--save_dir", required=True, help="Directory to save one fused image per frame.")
    parser.add_argument("--score_thresh", type=float, default=0.1, help="Score threshold for drawing boxes.")
    parser.add_argument("--num_workers", type=int, default=8, help="Number of worker processes.")
    return parser


if __name__ == "__main__":
    args = build_argparser().parse_args()
    gt_root = args.gt_root
    visualize(
        result_dir=args.result_dir,
        image_root_dir=gt_root,
        calib_root_dir=gt_root,
        save_dir=args.save_dir,
        score_thresh=args.score_thresh,
        num_workers=args.num_workers,
    )