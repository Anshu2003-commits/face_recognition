from conftest import make_jpeg

RED, BLUE, BLACK = (40, 40, 220), (220, 60, 30), (0, 0, 0)


def register(client, name="Ada", emp="E1", color=RED, n=2):
    files = [("files", (f"p{i}.jpg", make_jpeg(color), "image/jpeg")) for i in range(n)]
    return client.post("/api/persons", data={"name": name, "employee_id": emp, "department": "R&D"}, files=files)


def test_health(client):
    r = client.get("/api/health")
    assert r.status_code == 200 and r.json()["people"] == 0


def test_register_and_list(client):
    r = register(client)
    assert r.status_code == 201, r.text
    body = r.json()
    assert body["accepted"] == 2 and body["person"]["samples"] == 2
    people = client.get("/api/persons").json()
    assert [p["name"] for p in people] == ["Ada"]
    assert client.get(f"/api/persons/{people[0]['id']}/avatar").status_code == 200


def test_register_without_face_is_rejected_and_not_saved(client):
    r = register(client, color=BLACK)
    assert r.status_code == 422
    assert client.get("/api/persons").json() == []


def test_duplicate_employee_id(client):
    register(client)
    assert register(client, name="Other", color=BLUE).status_code == 409


def test_same_face_cannot_be_enrolled_as_someone_else(client):
    register(client)
    r = register(client, name="Impostor", emp="E2", color=RED)
    assert r.status_code == 422 and "already-enrolled Ada" in r.json()["detail"]


def test_recognize_and_attendance_flow(client):
    register(client)
    register(client, name="Bob", emp="E2", color=BLUE)

    r = client.post("/api/recognize?mark_attendance=true", files={"file": ("f.jpg", make_jpeg(RED), "image/jpeg")})
    assert r.status_code == 200
    [face] = r.json()["faces"]
    assert face["matched"] and face["name"] == "Ada" and face["attendance"] == "checked_in"

    r = client.post("/api/recognize?mark_attendance=true", files={"file": ("f.jpg", make_jpeg(RED), "image/jpeg")})
    assert r.json()["faces"][0]["attendance"] == "cooldown"

    unknown = client.post("/api/recognize", files={"file": ("f.jpg", make_jpeg((10, 200, 10)), "image/jpeg")})
    assert unknown.json()["faces"][0]["name"] == "Unknown"

    stats = client.get("/api/stats").json()
    assert stats["total_people"] == 2 and stats["present_today"] == 1 and stats["attendance_rate"] == 0.5

    rows = client.get("/api/attendance").json()
    assert [r["name"] for r in rows] == ["Ada"]
    csv = client.get("/api/attendance/export")
    assert csv.headers["content-type"].startswith("text/csv") and "Ada,E1,R&D" in csv.text


def test_add_photos_and_delete(client):
    pid = register(client, n=1).json()["person"]["id"]
    r = client.post(f"/api/persons/{pid}/photos", files=[("files", ("x.jpg", make_jpeg(RED), "image/jpeg"))])
    assert r.json()["person"]["samples"] == 2
    assert client.delete(f"/api/persons/{pid}").status_code == 204
    assert client.delete(f"/api/persons/{pid}").status_code == 404
    r = client.post("/api/recognize", files={"file": ("f.jpg", make_jpeg(RED), "image/jpeg")})
    assert not r.json()["faces"][0]["matched"]


def test_bad_uploads(client):
    r = client.post("/api/recognize", files={"file": ("x.jpg", b"not an image", "image/jpeg")})
    assert r.status_code == 400
    r = client.post("/api/recognize", files={"file": ("x.txt", b"hello", "text/plain")})
    assert r.status_code == 415


def test_ui_is_served(client):
    assert client.get("/ui/").status_code == 200
    assert client.get("/", follow_redirects=False).status_code in (302, 307)
