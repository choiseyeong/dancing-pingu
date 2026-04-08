"""
dancing_pingu.py
─────────────────────────────────────────────────────────────────────────────
Chessboard AR: image/pingu.gif 를 체스판 위 고정 위치에 춤추는 것처럼 오버레이.

Pipeline
  1. Camera calibration  (calibration_wideangle_chessboard.json 없으면 자동 실행)
  2. 왜곡 보정 맵 precompute → 매 프레임 undistort
  3. 체스판 코너 검출 (full-res + half-res fallback) + solvePnP → rvec, tvec
  4. 3D 빌보드 코너를 projectPoints 로 투영 (planar homography)
  5. getPerspectiveTransform + warpPerspective 로 GIF 프레임 왜곡
  6. Alpha-blend 합성 → 출력 저장
─────────────────────────────────────────────────────────────────────────────
"""

import cv2
import numpy as np
import json
import os
from PIL import Image


# ──────────────────────────── Calibration utils ──────────────────────────────

def fit_to_screen(img, max_w=1280, max_h=720):
    h, w = img.shape[:2]
    scale = min(max_w / w, max_h / h, 1.0)
    if scale < 1.0:
        img = cv2.resize(img, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
    return img


def save_calibration(result, path="calibration.json"):
    with open(path, "w") as f:
        json.dump(result, f, indent=4)
    print(f"[INFO] 캘리브레이션 결과 저장: {path}")


def load_calibration(path="calibration.json"):
    with open(path, "r") as f:
        data = json.load(f)
    K    = np.array(data["camera_matrix"], dtype=np.float64)
    dist = np.array(data["dist_coeffs"],   dtype=np.float64)
    image_size = tuple(data["image_size"])
    return K, dist, image_size


def calibrate_camera(video_path, board_size=(7, 5), square_size=0.025,
                     frame_interval=10, show_preview=True):
    obj_point = np.zeros((board_size[0] * board_size[1], 3), dtype=np.float32)
    obj_point[:, :2] = np.mgrid[0:board_size[0], 0:board_size[1]].T.reshape(-1, 2)
    obj_point *= square_size

    obj_points, img_points = [], []
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"[ERROR] 영상을 열 수 없습니다: {video_path}")
        return None

    frame_index   = 0
    success_count = 0
    image_size    = None
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 1e-3)
    found, corners_sub = False, None

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame_index += 1
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        if image_size is None:
            image_size = gray.shape[::-1]

        if frame_index % frame_interval == 0:
            scale = 0.5
            small = cv2.resize(gray, None, fx=scale, fy=scale)
            found, corners_small = cv2.findChessboardCorners(small, board_size, None)
            if found:
                corners_full = corners_small / scale
                corners_sub  = cv2.cornerSubPix(gray, corners_full, (11, 11), (-1, -1), criteria)
                obj_points.append(obj_point)
                img_points.append(corners_sub)
                success_count += 1
            else:
                corners_sub = None

        if show_preview:
            preview = frame.copy()
            if found and corners_sub is not None:
                cv2.drawChessboardCorners(preview, board_size, corners_sub, found)
            cv2.putText(preview, f"캡처: {success_count}", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            cv2.imshow("체스보드 검출 (ESC: 중단)", fit_to_screen(preview))
            if cv2.waitKey(1) == 27:
                break

    cap.release()
    cv2.destroyAllWindows()

    if success_count == 0:
        print("[ERROR] 체스보드 코너를 검출하지 못했습니다.")
        return None

    print(f"[INFO] {success_count}개 프레임으로 캘리브레이션 중 ...")
    rms, K, dist, _, _ = cv2.calibrateCamera(obj_points, img_points, image_size, None, None)
    print(f"[INFO] RMSE: {rms:.4f} px")
    return {
        "image_size":    list(image_size),
        "camera_matrix": K.tolist(),
        "dist_coeffs":   dist.tolist(),
        "rmse":          rms,
    }

# ─────────────────────────── Configuration ───────────────────────────────────
VIDEO_PATH   = "video/wideangle_chessboard.mp4"
GIF_PATH     = "image/pingu.gif"
IGLOO_PATH   = "image/igloo.png"
CALIB_JSON   = "result/calibration_wideangle_ex.json"
OUTPUT_PATH  = "result/output_dancing_pingu.mp4"

BOARD_SIZE  = (7, 5)    # 내부 코너 수 (cols × rows)  ← 보드에 맞게 조정
SQUARE_SIZE = 0.025     # 한 칸 크기 (미터)

# 체스판 위 핑구의 고정 위치 (월드 좌표, 미터)
# 보드 범위: x ∈ [0, (cols-1)*sq],  y ∈ [0, (rows-1)*sq]
PINGU_CX = 3.0 * SQUARE_SIZE   # 빌보드 중심 x
PINGU_CY = 3.0 * SQUARE_SIZE   # 빌보드 중심 y
PINGU_W  = 2.5 * SQUARE_SIZE   # 빌보드 가로
PINGU_H  = 5.0 * SQUARE_SIZE   # 빌보드 세로 (서 있는 높이)

# 이글루 배경 벽 설정 — 체스판 y=0 끝에 수직으로 세움
IGLOO_X0 = -1.0 * SQUARE_SIZE           # 벽 시작 x (보드 왼쪽 1칸 밖)
IGLOO_X1 =  7.0 * SQUARE_SIZE           # 벽 끝 x   (보드 오른쪽 1칸 밖) → 총 8칸
IGLOO_Y  = 0.0                          # 보드 위쪽 끝 (y=0 에지)
IGLOO_H  = 6.0 * SQUARE_SIZE            # 벽 높이

# 체스판 미검출 시 마지막 포즈 유지할 최대 검출시도 실패 횟수
MAX_POSE_AGE = 9999

# 체스판 검출을 N 프레임마다 한 번만 실행 (속도 향상)
DETECT_INTERVAL = 3


# ──────────────────────────── GIF helpers ────────────────────────────────────

def load_gif_frames(path: str):
    """GIF 의 모든 프레임을 RGBA uint8 ndarray 로 반환."""
    gif = Image.open(path)
    frames, durations = [], []
    try:
        while True:
            frames.append(np.array(gif.copy().convert("RGBA"), dtype=np.uint8))
            durations.append(gif.info.get("duration", 100))
            gif.seek(gif.tell() + 1)
    except EOFError:
        pass
    print(f"[GIF] {len(frames)} 프레임, "
          f"총 {sum(durations)} ms, "
          f"평균 {float(np.mean(durations)):.1f} ms/frame")
    return frames, durations


def gif_frame_at(gif_durations: list, video_ms: float) -> int:
    """video_ms 에 해당하는 GIF 프레임 인덱스 (무한 루프)."""
    total = sum(gif_durations)
    if total <= 0:
        return int(video_ms / 100) % len(gif_durations)
    t = video_ms % total
    acc = 0
    for i, d in enumerate(gif_durations):
        acc += d
        if t < acc:
            return i
    return len(gif_durations) - 1


# ────────────────────────── Chessboard detection ─────────────────────────────

_CB_FLAGS = (cv2.CALIB_CB_ADAPTIVE_THRESH |
             cv2.CALIB_CB_NORMALIZE_IMAGE  |
             cv2.CALIB_CB_FAST_CHECK)

_CRITERIA = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 1e-3)

_clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))


def detect_corners(gray: np.ndarray, board_size):
    """
    CLAHE 전처리 후 half-res 에서 검출 → 원본 좌표로 복원 후 SubPix 정밀화.
    성공 시 (True, refined_corners), 실패 시 (False, None).
    """
    enhanced = _clahe.apply(gray)
    small    = cv2.resize(enhanced, None, fx=0.5, fy=0.5)
    found, corners_s = cv2.findChessboardCorners(small, board_size, _CB_FLAGS)
    if found:
        corners = (corners_s / 0.5).astype(np.float32)
        corners = cv2.cornerSubPix(
            gray, corners, (11, 11), (-1, -1), _CRITERIA,
        )
        return True, corners
    return False, None


# ─────────────────────────────── AR overlay ──────────────────────────────────

def overlay_pingu(frame: np.ndarray,
                  gif_rgba: np.ndarray,
                  K: np.ndarray,
                  rvec: np.ndarray,
                  tvec: np.ndarray,
                  cx: float, cy: float,
                  width: float, height: float) -> np.ndarray:
    """gif_rgba 를 체스판 위 (cx, cy) 에 세워진 수직 빌보드로 합성."""
    hw = width / 2.0
    world_pts = np.array([
        [cx - hw, cy,  0      ],   # bottom-left  (발)
        [cx + hw, cy,  0      ],   # bottom-right (발)
        [cx + hw, cy, -height ],   # top-right    (머리)
        [cx - hw, cy, -height ],   # top-left     (머리)
    ], dtype=np.float64)

    R, _ = cv2.Rodrigues(rvec)
    cam_pts = (R @ world_pts.T + tvec).T
    if np.any(cam_pts[:, 2] <= 0):
        return frame

    img_pts, _ = cv2.projectPoints(world_pts, rvec, tvec, K, None)
    img_pts = img_pts.reshape(-1, 2).astype(np.float32)

    fh, fw = frame.shape[:2]
    if not np.all((img_pts[:, 0] > -fw) & (img_pts[:, 0] < 2 * fw) &
                  (img_pts[:, 1] > -fh) & (img_pts[:, 1] < 2 * fh)):
        return frame

    gh, gw = gif_rgba.shape[:2]
    src_pts = np.array([
        [0,  gh],
        [gw, gh],
        [gw,  0],
        [0,   0],
    ], dtype=np.float32)

    M = cv2.getPerspectiveTransform(src_pts, img_pts)
    warped = cv2.warpPerspective(
        gif_rgba, M, (fw, fh),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0, 0, 0, 0),
    )

    alpha   = warped[:, :, 3:4].astype(np.float32) / 255.0
    gif_bgr = cv2.cvtColor(warped[:, :, :3], cv2.COLOR_RGB2BGR).astype(np.float32)
    result  = frame.astype(np.float32) * (1.0 - alpha) + gif_bgr * alpha
    return result.astype(np.uint8)


def load_image_rgba(path: str) -> np.ndarray:
    """PNG/JPG를 RGBA ndarray로 로드. 알파채널 없으면 불투명 알파 추가."""
    img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if img is None:
        raise FileNotFoundError(f"이미지를 열 수 없습니다: {path}")
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    if img.shape[2] == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2BGRA)
        img[:, :, 3] = 255
    img = cv2.cvtColor(img, cv2.COLOR_BGRA2RGBA)
    return img


def overlay_wall(frame: np.ndarray,
                 img_rgba: np.ndarray,
                 K: np.ndarray,
                 rvec: np.ndarray,
                 tvec: np.ndarray,
                 x0: float, x1: float,
                 y: float, height: float) -> np.ndarray:
    """img_rgba 를 체스판 y=y 에지에 수직 배경 벽으로 합성."""
    world_pts = np.array([
        [x0, y,  0      ],   # bottom-left
        [x1, y,  0      ],   # bottom-right
        [x1, y, -height ],   # top-right
        [x0, y, -height ],   # top-left
    ], dtype=np.float64)

    R, _ = cv2.Rodrigues(rvec)
    cam_pts = (R @ world_pts.T + tvec).T
    if np.any(cam_pts[:, 2] <= 0):
        return frame

    img_pts, _ = cv2.projectPoints(world_pts, rvec, tvec, K, None)
    img_pts = img_pts.reshape(-1, 2).astype(np.float32)

    fh, fw = frame.shape[:2]
    if not np.all((img_pts[:, 0] > -fw) & (img_pts[:, 0] < 2 * fw) &
                  (img_pts[:, 1] > -fh) & (img_pts[:, 1] < 2 * fh)):
        return frame

    ih, iw = img_rgba.shape[:2]
    src_pts = np.array([
        [0,  ih],
        [iw, ih],
        [iw,  0],
        [0,   0],
    ], dtype=np.float32)

    M = cv2.getPerspectiveTransform(src_pts, img_pts)
    warped = cv2.warpPerspective(
        img_rgba, M, (fw, fh),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0, 0, 0, 0),
    )

    alpha   = warped[:, :, 3:4].astype(np.float32) / 255.0
    img_bgr = cv2.cvtColor(warped[:, :, :3], cv2.COLOR_RGB2BGR).astype(np.float32)
    result  = frame.astype(np.float32) * (1.0 - alpha) + img_bgr * alpha
    return result.astype(np.uint8)


# ─────────────────────────────── Main ────────────────────────────────────────

def main():
    # ── 1. 카메라 캘리브레이션 ────────────────────────────────────────────────
    if os.path.exists(CALIB_JSON):
        print(f"[INFO] 캘리브레이션 불러오기: {CALIB_JSON}")
        K, dist, image_size = load_calibration(CALIB_JSON)
    else:
        print("[INFO] 캘리브레이션 실행 중…  (ESC: 미리보기 창 닫기)")
        result = calibrate_camera(
            video_path     = VIDEO_PATH,
            board_size     = BOARD_SIZE,
            square_size    = SQUARE_SIZE,
            frame_interval = 10,
            show_preview   = True,
        )
        if result is None:
            print("[ERROR] 캘리브레이션 실패. BOARD_SIZE 를 확인하세요.")
            return
        save_calibration(result, CALIB_JSON)
        K          = np.array(result["camera_matrix"], dtype=np.float64)
        dist       = np.array(result["dist_coeffs"],   dtype=np.float64)
        image_size = tuple(result["image_size"])

    new_K, _ = cv2.getOptimalNewCameraMatrix(K, dist, image_size, 0, image_size)
    map1, map2 = cv2.initUndistortRectifyMap(K, dist, None, new_K, image_size, cv2.CV_16SC2)

    print(f"[INFO] 원본 K:\n{K}")
    print(f"[INFO] 보정 후 new_K:\n{new_K}")

    # ── 2. GIF 및 이글루 이미지 로드 ─────────────────────────────────────────
    gif_frames, gif_durations = load_gif_frames(GIF_PATH)
    igloo_rgba = load_image_rgba(IGLOO_PATH)
    print(f"[INFO] 이글루 이미지: {igloo_rgba.shape[1]}×{igloo_rgba.shape[0]}")

    # ── 3. 동영상 처리 ────────────────────────────────────────────────────────
    cap = cv2.VideoCapture(VIDEO_PATH)
    if not cap.isOpened():
        print(f"[ERROR] 영상 열기 실패: {VIDEO_PATH}")
        return

    fps   = cap.get(cv2.CAP_PROP_FPS) or 30.0
    vw    = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    vh    = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    n_tot = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    print(f"[INFO] 영상: {vw}×{vh} @ {fps:.1f} fps  ({n_tot} 프레임)")
    print(f"[INFO] 출력: {OUTPUT_PATH}")

    writer = cv2.VideoWriter(
        OUTPUT_PATH,
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps, (vw, vh),
    )

    obj_pts = np.zeros((BOARD_SIZE[0] * BOARD_SIZE[1], 3), dtype=np.float32)
    obj_pts[:, :2] = (
        np.mgrid[0:BOARD_SIZE[0], 0:BOARD_SIZE[1]].T.reshape(-1, 2)
    )
    obj_pts *= SQUARE_SIZE

    frame_idx   = 0
    detect_cnt  = 0
    pose_age    = MAX_POSE_AGE + 1
    rvec_last   = None
    tvec_last   = None

    print("[INFO] 처리 시작…  (ESC: 중단)")

    while True:
        ret, frame_raw = cap.read()
        if not ret:
            break

        frame = cv2.remap(frame_raw, map1, map2, cv2.INTER_LINEAR)
        gray  = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        if frame_idx % DETECT_INTERVAL == 0:
            found, corners = detect_corners(gray, BOARD_SIZE)
            if found:
                ok, rvec, tvec = cv2.solvePnP(
                    obj_pts, corners, new_K,
                    np.zeros((4, 1), dtype=np.float64),
                    rvec_last, tvec_last,
                    useExtrinsicGuess=(rvec_last is not None),
                )
                if ok:
                    if rvec_last is not None:
                        R_new, _ = cv2.Rodrigues(rvec)
                        R_old, _ = cv2.Rodrigues(rvec_last)
                        R_diff   = R_new @ R_old.T
                        cos_ang  = np.clip((np.trace(R_diff) - 1.0) / 2.0, -1.0, 1.0)
                        ang_diff = np.arccos(cos_ang)
                        if ang_diff <= np.pi / 2:
                            rvec_last, tvec_last = rvec, tvec
                            pose_age = 0
                            detect_cnt += 1
                    else:
                        rvec_last, tvec_last = rvec, tvec
                        pose_age = 0
                        detect_cnt += 1
            else:
                pose_age += 1

        # ── 이글루 배경 벽 (핑구보다 먼저 그려야 배경 역할) ──
        if pose_age <= MAX_POSE_AGE:
            frame = overlay_wall(
                frame, igloo_rgba, new_K,
                rvec_last, tvec_last,
                x0=IGLOO_X0, x1=IGLOO_X1,
                y=IGLOO_Y, height=IGLOO_H,
            )

        # ── GIF 오버레이 ──
        if pose_age <= MAX_POSE_AGE:
            video_ms = frame_idx * 1000.0 / fps
            gif_idx  = gif_frame_at(gif_durations, video_ms)
            frame    = overlay_pingu(
                frame, gif_frames[gif_idx], new_K,
                rvec_last, tvec_last,
                cx=PINGU_CX, cy=PINGU_CY,
                width=PINGU_W, height=PINGU_H,
            )

        writer.write(frame)
        cv2.imshow("Dancing Pingu AR  (ESC: 중단)", fit_to_screen(frame))
        if cv2.waitKey(1) == 27:
            break

        frame_idx += 1
        if frame_idx % 30 == 0:
            rate = detect_cnt / frame_idx * 100
            print(f"\r[INFO] {frame_idx}/{n_tot}  검출률 {rate:.1f}%", end="", flush=True)

    print(f"\n[INFO] 완료 — 총 {frame_idx} 프레임, 검출 {detect_cnt} ({detect_cnt/max(frame_idx,1)*100:.1f}%)")
    print(f"[INFO] 저장됨 → {OUTPUT_PATH}")

    cap.release()
    writer.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
