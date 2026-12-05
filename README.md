# FaceTrack: Face Recognition Attendance System

A full-stack, real-time face recognition system. You register people from a webcam or from photos. It then recognizes them live, logs attendance automatically, and lets you find known people in group photos. All of this runs from a web dashboard backed by a REST API.

![Python](https://img.shields.io/badge/Python-3.11-blue) ![FastAPI](https://img.shields.io/badge/FastAPI-REST-009688) ![OpenCV](https://img.shields.io/badge/OpenCV-DNN-5C3EE8) ![SQLite](https://img.shields.io/badge/SQLite-DB-003B57) ![Docker](https://img.shields.io/badge/Docker-ready-2496ED)

## Features

| | |
|---|---|
| **Live recognition** | The browser webcam streams frames to the API. The page draws bounding boxes, names and confidence over the video in real time. |
| **Automatic attendance** | Records one check-in per person per day, with first seen and last seen times. A cooldown stops duplicate entries. |
| **Enrollment** | Register a person with up to 20 photos, from the webcam (5-shot auto-capture) or from uploaded files. Each person can have several face samples. |
| **Duplicate protection** | A face that already belongs to someone else is refused, so one person cannot enroll under two IDs. |
| **Group photo search** | Upload any photo to detect, identify and label every face in it. |
| **Dashboard** | Shows headcount, attendance rate and a 7-day trend. You can browse attendance for any date and export it as CSV. |
| **REST API** | OpenAPI/Swagger docs are served at `/docs`. |
| **Measured accuracy** | **99.40%** on the LFW benchmark (standard 10-fold protocol), with scripts to reproduce it or test your own dataset. |
| **Engineering** | 18 automated tests, Docker image, GitHub Actions CI, settings through environment variables. |

## Architecture

```
 Browser (HTML/CSS/JS)                    FastAPI backend                         Storage
 ┌───────────────────┐  JPEG frames   ┌──────────────────────────────┐
 │ webcam / uploads  │ ─────────────► │ /api/recognize               │
 │ canvas overlay    │ ◄───────────── │   ├─ YuNet  → boxes + 5 pts  │
 │ dashboard, tables │   JSON faces   │   ├─ align  → 112×112 crop   │   ┌──────────────┐
 └───────────────────┘                │   ├─ SFace  → 128-d vector   │──►│ SQLite       │
                                      │   └─ FaceIndex (cosine, NumPy)│   │ persons      │
                                      │ /api/persons  /api/attendance │   │ embeddings   │
                                      └──────────────────────────────┘   │ attendance   │
                                                                          └──────────────┘
```

**How recognition works**
1. **Detection:** [YuNet](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet) is a lightweight CNN of about 0.2 MB. It finds each face and 5 landmarks: the eyes, the nose and the corners of the mouth.
2. **Alignment:** the landmarks are used to warp each face into a standard 112×112 position, so head tilt and scale matter much less.
3. **Embedding:** [SFace](https://github.com/opencv/opencv_zoo/tree/main/models/face_recognition_sface) uses a MobileFaceNet backbone trained with a margin-based softmax loss. It maps each face to a 128-dimensional vector. The vector is L2-normalized, so cosine similarity becomes a dot product.
4. **Matching:** a query is scored against every enrolled vector in one matrix multiply. Each person's best score counts, and the top person is accepted if their score is at least `MATCH_THRESHOLD` (0.40 by default). This pipeline scores 99.40% on LFW (see [Accuracy on LFW](#accuracy-on-lfw)).

Embeddings are stored instead of photos (one 512-byte vector per sample), so adding a new person needs **no retraining**.

## Quick start

```bash
python -m venv .venv
.venv\Scripts\activate            # Linux/macOS: source .venv/bin/activate
pip install -r requirements-dev.txt
python scripts/download_models.py # ~39 MB, also done automatically on first start
python run.py                     # open http://localhost:8000
```

1. Go to **Register**, start the camera, click **Auto-capture 5**, fill in the name and ID, then click **Register**.
2. Go to **Live Recognition** and start the camera. You are recognized and checked in.
3. Open **Dashboard** or **Attendance** to see the log, and export it as CSV.

**Docker**
```bash
docker build -t facetrack .
docker run -p 8000:8000 -v facetrack-data:/data facetrack
```

**Desktop demo (OpenCV window, no browser)**
```bash
python scripts/webcam_demo.py --attendance
```

## API

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/api/health` | Status, number of people and embeddings |
| `GET` | `/api/stats` | Headcount, present today, 7-day trend |
| `GET` | `/api/persons` | List registered people |
| `POST` | `/api/persons` | Register (multipart: `name`, `employee_id`, `department`, `files[]`) |
| `POST` | `/api/persons/{id}/photos` | Add more face samples |
| `DELETE` | `/api/persons/{id}` | Delete a person with their embeddings and attendance |
| `GET` | `/api/persons/{id}/avatar` | Face thumbnail |
| `POST` | `/api/recognize?mark_attendance=true` | Detect and identify every face in an image |
| `GET` | `/api/attendance?day=YYYY-MM-DD` | Attendance for one day |
| `GET` | `/api/attendance/export?day=YYYY-MM-DD` | CSV download |

```bash
curl -F file=@group.jpg "http://localhost:8000/api/recognize"
# {"faces":[{"bbox":[133,117,101,139],"similarity":0.66,"matched":true,"name":"Asha", ...}],"latency_ms":65.7}
```

## Accuracy on LFW

The full pipeline (detection, alignment, embedding, cosine match) was measured on [Labeled Faces in the Wild](http://vis-www.cs.umass.edu/lfw/) with the standard protocol: 6,000 official pairs in 10 folds. The threshold is chosen on 9 folds and tested on the 10th.

| Metric | Result |
|---|---|
| **10-fold accuracy** | **99.40% ± 0.31%** |
| ROC-AUC | 0.9988 |
| Equal error rate | 0.80% |
| True accept rate at 0.1% false accepts | 98.8% |
| At the app's threshold (0.40) | 98.8% accuracy, **0.03% false accepts** (1 in 3,000), 2.4% false rejects |
| Faces detected | 7,701 of 7,701 images |
| Speed per 250×250 image (CPU) | 2.9 ms detection + 17.1 ms alignment and embedding |

![LFW evaluation](docs/lfw_eval.png)

The app's threshold of 0.40 is stricter than the accuracy-optimal 0.31. Marking the wrong person present is worse than asking someone to look at the camera again, so the app trades a few extra false rejects for almost no false accepts. Full results are in [docs/lfw_results.json](docs/lfw_results.json).

To reproduce:
```bash
python -c "from sklearn.datasets import fetch_lfw_pairs as f; f(data_home='data/sklearn', download_if_missing=True)"
python scripts/evaluate_lfw.py
```

To evaluate on your own photos instead (one folder per person), run `python scripts/evaluate.py path/to/dataset --plot roc.png`.

## Configuration

Every setting can be changed through an environment variable with the `FACETRACK_` prefix (see `app/config.py`):

| Variable | Default | Meaning |
|---|---|---|
| `FACETRACK_MATCH_THRESHOLD` | `0.40` | Cosine similarity needed to accept a match. Raise it for stricter matching (fewer false accepts). |
| `FACETRACK_DETECTION_SCORE` | `0.85` | Minimum YuNet confidence for a face |
| `FACETRACK_MIN_FACE_SIZE` | `24` | Faces smaller than this many pixels are ignored |
| `FACETRACK_ATTENDANCE_COOLDOWN` | `60` | Seconds between attendance updates for the same person |
| `FACETRACK_DATA_DIR` | `./data` | Location of the SQLite database and avatars |

## Tests

```bash
pytest -q
```
The API and database tests swap in a fake face engine, so they are fast and deterministic. The model tests run against the real ONNX models whenever those models have been downloaded.

## Project structure

```
app/
  config.py        settings (env-overridable)
  face_engine.py   detection, alignment, embeddings, vector index
  database.py      SQLite schema & queries
  service.py       enrollment / recognition / attendance logic
  main.py          FastAPI routes
  models.py        model downloader
static/            dashboard (vanilla JS, no build step)
scripts/           download_models.py, evaluate.py, evaluate_lfw.py, webcam_demo.py
docs/              LFW results (JSON) and chart
tests/             pytest suite
```

## Limitations and future work

- **No liveness check:** a printed photo can fool the system. The next step is to add blink or motion liveness detection, or an anti-spoofing CNN.
- **Search scaling:** a brute-force NumPy search is fast for thousands of people. Beyond that, switch to FAISS or a vector database.
- **No authentication:** add login and roles before deploying on a network.
- **Privacy:** face embeddings are biometric data. Get consent and set a retention policy before using real people's faces.

## Credits
The models come from the [OpenCV Zoo](https://github.com/opencv/opencv_zoo) under the Apache-2.0 license. YuNet was created by Shiqi Yu et al. SFace is described in Zhong et al., *"SFace: Sigmoid-Constrained Hypersphere Loss for Robust Face Recognition"* (IEEE TIP 2021).
