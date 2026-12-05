"""Desktop demo: real-time recognition in an OpenCV window, using the people already
registered through the web app (same database). Press Q to quit, A to toggle attendance.

    python scripts/webcam_demo.py --camera 0
"""
import argparse
import sys
import time
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from app.config import settings  # noqa: E402
from app.database import Database  # noqa: E402
from app.main import build_engine  # noqa: E402
from app.service import FaceService  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--attendance", action="store_true", help="mark attendance for recognised people")
    args = ap.parse_args()

    svc = FaceService(settings, build_engine(settings), Database(settings.db_path))
    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        sys.exit(f"Cannot open camera {args.camera}")
    mark, fps = args.attendance, 0.0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        t0 = time.perf_counter()
        result = svc.recognize(frame, mark_attendance=mark)
        fps = 0.9 * fps + 0.1 / max(time.perf_counter() - t0, 1e-6)
        for f in result["faces"]:
            x, y, w, h = f["bbox"]
            color = (113, 204, 46) if f["matched"] else (93, 93, 255)
            label = f"{f['name']} {f['similarity']:.2f}" if f["matched"] else "Unknown"
            cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
            cv2.rectangle(frame, (x, y - 24), (x + 10 + 11 * len(label), y), color, -1)
            cv2.putText(frame, label, (x + 5, y - 7), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (20, 20, 20), 2)
        cv2.putText(frame, f"{fps:.1f} FPS | attendance {'ON' if mark else 'OFF'} (A) | quit (Q)",
                    (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        cv2.imshow("FaceTrack", frame)
        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), 27):
            break
        if key == ord("a"):
            mark = not mark
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
