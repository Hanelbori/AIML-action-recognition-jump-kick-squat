# scripts/trim_video.py
# 테스트 영상 앞뒤 자르기 + 소리 제거 + 해상도 축소 (OpenCV만 사용, ffmpeg 불필요)
#
#   python scripts/trim_video.py 원본.mp4 data/test_videos/test1.mp4 0:24 1:27
#   python scripts/trim_video.py 원본.MOV data/test_videos/test1.mp4 0:24 1:27 --rotate cw
#
# - 아이폰 세로 영상이 누워서 저장되면 --rotate cw (시계 방향 90°) / ccw / 180
# - 시간은 초(24) 또는 분:초(1:27) 형식
# - OpenCV는 영상만 저장하므로 소리는 자동으로 빠짐
# - 긴 변이 --max-side(기본 1280px)를 넘으면 비율 유지하며 축소 → 파일 크기 감소

import argparse
from pathlib import Path

import cv2


def to_sec(text):
    parts = [float(p) for p in str(text).split(":")]
    sec = 0.0
    for p in parts:
        sec = sec * 60 + p
    return sec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src", help="원본 영상")
    ap.add_argument("dst", help="저장할 파일 (예: data/test_videos/test1.mp4)")
    ap.add_argument("start", help="시작 시간 (초 또는 분:초)")
    ap.add_argument("end", help="끝 시간 (초 또는 분:초)")
    ap.add_argument("--max-side", type=int, default=1280, help="긴 변 최대 픽셀")
    ap.add_argument("--rotate", choices=["none", "cw", "ccw", "180"], default="none",
                    help="회전: cw=시계 방향 90°, ccw=반시계 90°, 180")
    args = ap.parse_args()

    start, end = to_sec(args.start), to_sec(args.end)
    cap = cv2.VideoCapture(args.src)
    if not cap.isOpened():
        raise SystemExit(f"영상을 열 수 없습니다: {args.src}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0

    rot = {"none": None, "cw": cv2.ROTATE_90_CLOCKWISE,
           "ccw": cv2.ROTATE_90_COUNTERCLOCKWISE, "180": cv2.ROTATE_180}[args.rotate]

    def rotate(img):
        return img if rot is None else cv2.rotate(img, rot)

    ok, frame = cap.read()
    if not ok:
        raise SystemExit("첫 프레임을 읽지 못했습니다.")
    h, w = rotate(frame).shape[:2]
    scale = min(1.0, args.max_side / max(h, w))
    size = (int(round(w * scale / 2)) * 2, int(round(h * scale / 2)) * 2)

    dst = Path(args.dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(dst), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)

    idx, written = 0, 0
    while ok:
        t = idx / fps
        if t >= end:
            break
        if t >= start:
            frame = rotate(frame)
            if scale < 1.0:
                frame = cv2.resize(frame, size, interpolation=cv2.INTER_AREA)
            writer.write(frame)
            written += 1
        ok, frame = cap.read()
        idx += 1

    cap.release()
    writer.release()
    print(f"저장: {dst} | {start:.1f}s ~ {end:.1f}s | {written}프레임, "
          f"{written / fps:.1f}초 | {fps:.2f}fps | {size[0]}x{size[1]} | 소리 없음")


if __name__ == "__main__":
    main()
