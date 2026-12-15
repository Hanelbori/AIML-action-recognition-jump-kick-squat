# scripts/p1_create_raw_keypoints.py
# 환경: Python 3.11, mediapipe 0.10.21 (mp.solutions 필요)
# 유튜브(학습용) / 직접 촬영(테스트용) 영상에서 MediaPipe 키포인트 추출
#
# 저장 형식 (.npz) — 기존 p2/p4의 load_raw_keypoints와 그대로 호환
#   data : (N, 6)  frame, landmark, x, y, z, visibility   ← world 좌표 (골반 중심, m)
#   img  : (N, 6)  frame, landmark, x, y, z, visibility   ← 이미지 좌표 (0~1, 점프 높이 분석용)
#   fps  : 영상 fps (나중에 30fps로 맞출 때 사용)
#   n_frames : 영상 전체 프레임 수 (검출 실패 프레임 확인용)

import os
import cv2
import numpy as np
import pandas as pd
import mediapipe as mp
from pytubefix import YouTube

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW_VIDEO_DIR = os.path.join(ROOT, "data", "raw_videos")
RAW_KEYPOINT_DIR = os.path.join(ROOT, "data", "raw_keypoints")
EXTRA_KEYPOINT_DIR = os.path.join(ROOT, "data", "raw_keypoints_extra")   # 데이터셋 v2 추가분
TEST_VIDEO_DIR = os.path.join(ROOT, "data", "test_videos")      # 직접 찍은 영상 넣는 곳
TEST_KEYPOINT_DIR = os.path.join(ROOT, "data", "test_keypoints")

# ------------------------------------------------------------
# 학습 영상: 클래스별 유튜브 URL (클래스당 서로 다른 영상 5개 이상)
# 보고서 '데이터 출처'에 이 목록을 그대로 표로 넣으면 됨
#
# 쓰는 법 (둘 다 가능)
#   "URL"                                  → 영상 전체 사용
#   ("URL", [(3, 18), (40, 55.5)])         → 3~18초, 40~55.5초 구간만 사용 (초 단위)
# 구간 사이의 잘린 부분은 p2/p3에서 윈도우가 건너가지 않도록 자동 처리됨
# ------------------------------------------------------------
URLS = {
    "jump": [
        ("https://www.youtube.com/watch?v=iU-TKr4YesM", [(10, 9999)]),
        "https://www.youtube.com/shorts/mcXJoYQW08s",
        "https://www.youtube.com/shorts/SjHRwhGXBl8",
        "https://www.youtube.com/shorts/I4gYQwdablg",
        ("https://www.youtube.com/shorts/fODXh_Hm-Ak", [(8, 9999)]),
    ],
    "kick": [
        "https://www.youtube.com/shorts/O7NLRO6xHgI",
        "https://www.youtube.com/shorts/7cOeoj3Xmw0",
        ("https://www.youtube.com/watch?v=ZiJdpPJbqYg", [(0, 4)]),
        ("https://www.youtube.com/shorts/9k1llYgRstc", [(0, 6)]),
        "https://www.youtube.com/watch?v=LsVhpaX6GjM",
    ],
    "squat": [
        ("https://www.youtube.com/watch?v=zhGVm7IBPuY", [(31, 37)]),
        ("https://www.youtube.com/shorts/dVjfUlXK93k", [(11, 9999)]),
        "https://www.youtube.com/shorts/8voSXZyTp2A",
        ("https://www.youtube.com/watch?v=iiKn5FiVUjI", [(0, 5)]),
        "https://www.youtube.com/watch?v=i8oGQ03wqZc",
    ],
}


# ------------------------------------------------------------
# 데이터셋 v2 추가 영상 (실패 분석 후 보강)
# 정면 테스트(test1)에서 스쿼트를 못 맞힌 원인 = 학습 스쿼트 영상에 정면(20° 미만) 영상이 없음
# → 정면에서 찍은 스쿼트 영상을 추가. v1(위 15개)은 그대로 두고 별도 폴더에 저장
# ------------------------------------------------------------
EXTRA_URLS = {
    "squat": [
        "https://www.youtube.com/shorts/QPRoHdrXTYE",
        "https://www.youtube.com/watch?v=-sZF7jLTbcg",
        "https://www.youtube.com/shorts/k828805KDcA",
    ],
}


def safe_name(text):
    keep = "".join(c if c.isalnum() or c in "-_" else "_" for c in text)
    return keep[:80]


def download_youtube(url, out_dir):
    yt = YouTube(url)
    # 제목이 같은 영상이 있어도 덮어쓰지 않도록 영상 ID를 붙임
    name = f"{safe_name(yt.title)[:60]}_{yt.video_id}"
    path = os.path.join(out_dir, f"{name}.mp4")
    if os.path.exists(path):
        print(f"이미 있음 → {path}")
        return path, name
    stream = (
        yt.streams.filter(progressive=True, file_extension="mp4")
        .order_by("resolution").desc().first()
        or yt.streams.filter(file_extension="mp4").first()
    )
    stream.download(output_path=out_dir, filename=f"{name}.mp4")
    print(f"다운로드 → {path}")
    return path, name


def extract_keypoints(video_path, out_path, segments=None):
    # 영상마다 새 모델: 이전 영상의 추적 상태가 넘어오지 않게
    pose = mp.solutions.pose.Pose(
        static_image_mode=False,
        model_complexity=2,
        smooth_landmarks=True,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    )

    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    world_rows, img_rows = [], []
    frame_idx = 0
    used = 0

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        t = frame_idx / fps
        if segments and not any(a <= t < b for a, b in segments):
            frame_idx += 1
            continue
        used += 1
        res = pose.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))

        if res.pose_world_landmarks and res.pose_landmarks:
            for i, lm in enumerate(res.pose_world_landmarks.landmark):
                world_rows.append([frame_idx, i, lm.x, -lm.y, lm.z, lm.visibility])
            for i, lm in enumerate(res.pose_landmarks.landmark):
                # 이미지 y는 아래로 갈수록 커지므로 뒤집어서 '위 = +' 로 통일
                img_rows.append([frame_idx, i, lm.x, 1.0 - lm.y, lm.z, lm.visibility])
        frame_idx += 1

    cap.release()
    pose.close()

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    np.savez(
        out_path,
        data=np.asarray(world_rows, dtype=np.float64),
        img=np.asarray(img_rows, dtype=np.float64),
        fps=fps,
        n_frames=frame_idx,
        n_used=used,                                   # 구간 지정 시 사용한 프레임 수
        segments=np.asarray(segments or [], dtype=np.float64).reshape(-1, 2),
    )
    detected = len(world_rows) // 33
    print(f"저장 → {out_path}  | fps {fps:.1f} | 검출 {detected}/{used} 프레임")


def build_train(urls_by_class=None, kp_dir=RAW_KEYPOINT_DIR):
    for label, urls in (urls_by_class or URLS).items():
        video_dir = os.path.join(RAW_VIDEO_DIR, label)
        os.makedirs(video_dir, exist_ok=True)
        for item in urls:
            url, segments = (item, None) if isinstance(item, str) else item
            try:
                video_path, name = download_youtube(url, video_dir)
            except Exception as e:      # 영상 하나가 실패해도 나머지는 계속 진행
                print(f"[다운로드 실패] {url} → {type(e).__name__}: {e}")
                print("  → pip install -U pytubefix 후 다시 실행하거나, 다른 영상으로 교체")
                continue
            out = os.path.join(kp_dir, label, f"{name}.npz")
            if os.path.exists(out):
                print(f"이미 추출됨 (구간을 바꿨다면 이 파일을 지우고 다시 실행) → {out}")
                continue
            extract_keypoints(video_path, out, segments)


def build_test():
    # data/test_videos/ 아래의 mp4를 전부 처리
    # 예) data/test_videos/mixed_01.mp4 → data/test_keypoints/mixed_01.npz
    if not os.path.isdir(TEST_VIDEO_DIR):
        return
    for fname in sorted(os.listdir(TEST_VIDEO_DIR)):
        if fname.lower().endswith((".mp4", ".mov")):
            name = os.path.splitext(fname)[0]
            src = os.path.join(TEST_VIDEO_DIR, fname)
            out = os.path.join(TEST_KEYPOINT_DIR, f"{name}.npz")
            if os.path.exists(out) and os.path.getmtime(out) > os.path.getmtime(src):
                print(f"이미 추출됨 (영상이 더 최신이면 다시 추출) → {out}")
                continue
            extract_keypoints(
                os.path.join(TEST_VIDEO_DIR, fname),
                os.path.join(TEST_KEYPOINT_DIR, f"{name}.npz"),
            )


if __name__ == "__main__":
    build_train()
    build_train(EXTRA_URLS, EXTRA_KEYPOINT_DIR)
    build_test()
