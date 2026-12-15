# scripts/common.py
# p2 / p3 / p4가 함께 쓰는 로딩 · 전처리 · 특징 · 윈도우 함수
# (학습과 예측이 반드시 같은 전처리를 쓰도록 한 곳에 모아 둠)

from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent

SEQ_LENGTH = 30      # 윈도우 길이 (프레임)
STRIDE = 15          # 윈도우 간격 (프레임)
TARGET_FPS = 30      # 리샘플링 목표 fps
MAX_GAP_SEC = 0.5    # 이보다 긴 검출 실패 구간은 보간하지 않고 윈도우에서 제외

# BlazePose 좌우 대응 관절 (좌우 반전 증강용)
LR_PAIRS = [(1, 4), (2, 5), (3, 6), (7, 8), (9, 10), (11, 12), (13, 14),
            (15, 16), (17, 18), (19, 20), (21, 22), (23, 24), (25, 26),
            (27, 28), (29, 30), (31, 32)]
MIRROR_PERM = np.arange(33)
for a, b in LR_PAIRS:
    MIRROR_PERM[a], MIRROR_PERM[b] = b, a

# 이미지 좌표 특징: 골반 중심 높이, 왼발목 높이, 오른발목 높이
IMG_FEATURES = ["hip_y", "l_ankle_y", "r_ankle_y"]


# ------------------------------------------------------------
# 로딩
# ------------------------------------------------------------
def _rows_to_array(rows):
    """(N, 6) [frame, landmark, x, y, z, vis] → frames (T,), pts (T, 33, 3)"""
    rows = np.asarray(rows, dtype=np.float64)
    frame = rows[:, 0].astype(int)
    lm = rows[:, 1].astype(int)
    frames = np.unique(frame)
    pts = np.full((len(frames), 33, 3), np.nan)
    pts[np.searchsorted(frames, frame), lm] = rows[:, 2:5]
    return frames, pts


def load_record(path):
    """p1이 만든 .npz 하나를 읽어 dict로 반환."""
    z = np.load(path, allow_pickle=True)
    frames, world = _rows_to_array(z["data"])
    img = None
    if "img" in z.files and len(z["img"]) > 0:
        img_frames, img = _rows_to_array(z["img"])
        if not np.array_equal(img_frames, frames):
            raise ValueError(f"world/img 프레임 불일치: {path}")
    fps = float(z["fps"]) if "fps" in z.files else 30.0
    n_frames = int(z["n_frames"]) if "n_frames" in z.files else int(frames[-1]) + 1
    n_used = int(z["n_used"]) if "n_used" in z.files else n_frames
    return {
        "name": Path(path).stem,
        "frames": frames,          # 검출된 원본 프레임 번호
        "world": world,            # (T, 33, 3) world 좌표 (골반 중심, m)
        "img": img,                # (T, 33, 3) 이미지 좌표 (0~1, 위=+) 또는 None
        "fps": fps,
        "n_frames": n_frames,       # 영상 전체 프레임 수
        "n_used": n_used,           # 구간 지정 시 실제 사용한 프레임 수
    }


# ------------------------------------------------------------
# 시간축 정리
# ------------------------------------------------------------
def timeline(rec, resample):
    """
    resample=False : 검출된 프레임을 그대로 이어 붙임 (베이스라인과 동일)
    resample=True  : 실제 시간 기준으로 TARGET_FPS 격자에 선형 보간,
                     MAX_GAP_SEC보다 긴 빈 구간은 invalid 처리
    return: times (T',), world (T',33,3), img (T',33,3)|None, valid (T',)
    """
    t = rec["frames"] / rec["fps"]
    if not resample or len(t) < 2:
        return t, rec["world"], rec["img"], np.ones(len(t), dtype=bool)

    grid = np.arange(t[0], t[-1] + 1e-9, 1.0 / TARGET_FPS)

    def interp(arr):
        flat = arr.reshape(len(t), -1)
        out = np.empty((len(grid), flat.shape[1]))
        for j in range(flat.shape[1]):
            out[:, j] = np.interp(grid, t, flat[:, j])
        return out.reshape(len(grid), 33, 3)

    left = np.clip(np.searchsorted(t, grid, side="right") - 1, 0, len(t) - 2)
    gap = t[left + 1] - t[left]
    valid = gap <= MAX_GAP_SEC + 1e-9

    img = interp(rec["img"]) if rec["img"] is not None else None
    return grid, interp(rec["world"]), img, valid


# ------------------------------------------------------------
# 특징
# ------------------------------------------------------------
def body_normalize(world):
    """
    골반 중심 원점 + 몸이 바라보는 방향(yaw) 정렬 + 몸통 길이로 크기 정규화.
    정면/측면 촬영, 체격 차이를 줄이기 위함.
    """
    hip = (world[:, 23] + world[:, 24]) / 2
    sh = (world[:, 11] + world[:, 12]) / 2
    x = world - hip[:, None, :]

    v = world[:, 23] - world[:, 24]                  # 오른골반 → 왼골반
    ang = np.arctan2(v[:, 2], v[:, 0])               # x-z 평면 각도
    c, s = np.cos(ang)[:, None], np.sin(ang)[:, None]
    xr = c * x[..., 0] + s * x[..., 2]
    zr = -s * x[..., 0] + c * x[..., 2]
    x = np.stack([xr, x[..., 1], zr], axis=-1)

    torso = np.median(np.linalg.norm(sh - hip, axis=1))
    return x / max(torso, 1e-6)


def img_height_features(img):
    """
    world 좌표는 골반이 항상 원점이라 '몸 전체가 뜨는 것'(점프)이 사라짐.
    이미지 좌표에서 골반·발목 높이를 화면 속 키로 나눠 보충.
    (윈도우마다 중앙값을 빼는 것은 make_windows에서 처리)
    """
    nose_y = img[:, 0, 1]
    ankle_y = (img[:, 27, 1] + img[:, 28, 1]) / 2
    height = np.median(nose_y - ankle_y)
    height = height if height > 1e-3 else 1.0
    hip_y = (img[:, 23, 1] + img[:, 24, 1]) / 2
    return np.stack([hip_y, img[:, 27, 1], img[:, 28, 1]], axis=1) / height


def _angle(a, b, c):
    """b를 꼭짓점으로 하는 a-b-c 각도 (0~1, 1 = 180°)."""
    v1, v2 = a - b, c - b
    cos = (v1 * v2).sum(-1) / (np.linalg.norm(v1, axis=-1) * np.linalg.norm(v2, axis=-1) + 1e-9)
    return np.degrees(np.arccos(np.clip(cos, -1, 1))) / 180.0


def angle_features(world):
    """
    촬영 방향(정면/측면)에 덜 민감한 특징: 관절 각도 + 몸통 길이로 나눈 수직 높이.
    각도는 카메라가 어느 쪽에 있든 같은 값이 되므로, 좌표를 그대로 쓰는 것보다
    '어느 방향에서 찍었나'라는 정보가 덜 들어감.
    return (T, 17)
    """
    w = world
    hip = (w[:, 23] + w[:, 24]) / 2
    sh = (w[:, 11] + w[:, 12]) / 2
    torso = max(np.median(np.linalg.norm(sh - hip, axis=1)), 1e-6)
    ang = [
        _angle(w[:, 23], w[:, 25], w[:, 27]), _angle(w[:, 24], w[:, 26], w[:, 28]),  # 무릎
        _angle(w[:, 11], w[:, 23], w[:, 25]), _angle(w[:, 12], w[:, 24], w[:, 26]),  # 골반(고관절)
        _angle(w[:, 11], w[:, 13], w[:, 15]), _angle(w[:, 12], w[:, 14], w[:, 16]),  # 팔꿈치
        _angle(w[:, 23], w[:, 11], w[:, 13]), _angle(w[:, 24], w[:, 12], w[:, 14]),  # 어깨
        _angle(w[:, 25], w[:, 27], w[:, 31]), _angle(w[:, 26], w[:, 28], w[:, 32]),  # 발목
    ]
    # 골반 기준 수직 높이 (무릎, 발목, 손목) / 몸통 길이
    height = [(w[:, j, 1] - hip[:, 1]) / torso for j in (25, 26, 27, 28, 15, 16)]
    feet_gap = np.linalg.norm(w[:, 27] - w[:, 28], axis=1) / torso
    return np.stack(ang + height + [feet_gap], axis=1)


def view_angle(world):
    """
    카메라 기준 몸 방향: 골반 좌우선이 화면과 이루는 각도 (0° = 정면, 90° = 완전 측면).
    MediaPipe 깊이(z) 추정이 작게 나오는 편이라 실제 측면도 40~60° 정도로 나옴.
    """
    v = world[:, 23] - world[:, 24]
    ang = np.degrees(np.arctan2(v[:, 2], v[:, 0]))
    return np.abs(((ang + 90) % 180) - 90)


def frame_features(rec, cfg):
    """
    cfg: dict(resample, norm, img)
    return: times (T,), feat (T, F), valid (T,), n_img (뒤쪽 이미지 특징 개수)
    """
    times, world, img, valid = timeline(rec, cfg["resample"])
    if cfg.get("angles"):
        feats = [angle_features(world)]
    else:
        w = body_normalize(world) if cfg["norm"] else world
        feats = [w.reshape(len(w), 99)]
    n_img = 0
    if cfg["img"]:
        if img is None:
            raise ValueError(
                f"{rec['name']}: 이미지 좌표가 없습니다. 새 p1로 다시 추출하세요."
            )
        feats.append(img_height_features(img))
        n_img = len(IMG_FEATURES)
    feat = np.concatenate(feats, axis=1).astype(np.float32)
    valid = valid & np.isfinite(feat).all(axis=1)
    return times, feat, valid, n_img


def make_windows(times, feat, valid, n_img):
    """
    (T, F) → X (N, SEQ_LENGTH, F), 윈도우 시작/끝 시간 (N, 2)
    invalid 프레임이 섞인 윈도우는 버림.
    """
    X, span = [], []
    for s in range(0, len(feat) - SEQ_LENGTH + 1, STRIDE):
        e = s + SEQ_LENGTH
        if not valid[s:e].all():
            continue
        if np.diff(times[s:e]).max() > MAX_GAP_SEC:   # 잘라 붙인 구간 경계를 넘는 윈도우 제외
            continue
        clip = feat[s:e].copy()
        if n_img:
            clip[:, -n_img:] -= np.median(clip[:, -n_img:], axis=0)
        X.append(clip)
        span.append((times[s], times[e - 1]))
    F = feat.shape[1]
    X = np.asarray(X, dtype=np.float32).reshape(-1, SEQ_LENGTH, F)
    return X, np.asarray(span, dtype=np.float64).reshape(-1, 2)


def mirror_windows(X, n_img):
    """좌우 반전: 왼/오른 관절 교환 + x 부호 반전 (왼발 킥 ↔ 오른발 킥)."""
    N, L, F = X.shape
    world = X[:, :, :99].reshape(N, L, 33, 3)[:, :, MIRROR_PERM].copy()
    world[..., 0] *= -1
    out = [world.reshape(N, L, 99)]
    if n_img:
        img = X[:, :, 99:].copy()
        img[:, :, [1, 2]] = img[:, :, [2, 1]]       # 왼발목 ↔ 오른발목
        out.append(img)
    return np.concatenate(out, axis=2).astype(np.float32)


def windows_for_record(rec, cfg):
    times, feat, valid, n_img = frame_features(rec, cfg)
    X, span = make_windows(times, feat, valid, n_img)
    return X, span, n_img
