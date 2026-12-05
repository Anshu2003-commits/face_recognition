from datetime import date, datetime, timedelta

import numpy as np

from app.database import Database
from app.face_engine import FaceIndex, l2_normalize


def rand_vec(seed):
    return l2_normalize(np.random.default_rng(seed).standard_normal(128).astype(np.float32))


class TestFaceIndex:
    def test_empty_index_returns_no_match(self):
        idx = FaceIndex(threshold=0.4)
        [m] = idx.search(rand_vec(1))
        assert not m.matched

    def test_matches_best_person_above_threshold(self):
        idx = FaceIndex(threshold=0.4)
        a, b = rand_vec(1), rand_vec(2)
        idx.add(10, a)
        idx.add(20, b)
        noisy_a = a + 0.02 * rand_vec(3)
        matches = idx.search(np.stack([noisy_a, b, rand_vec(99)]))
        assert [m.person_id for m in matches] == [10, 20, None]
        assert matches[0].similarity > 0.9

    def test_multiple_samples_per_person_and_removal(self):
        idx = FaceIndex(threshold=0.4)
        idx.load([(1, rand_vec(1)), (1, rand_vec(2)), (2, rand_vec(3))])
        assert idx.search(rand_vec(2))[0].person_id == 1
        idx.remove_person(1)
        assert len(idx) == 1
        assert not idx.search(rand_vec(2))[0].matched


class TestDatabase:
    def test_person_crud_and_embeddings(self):
        db = Database(":memory:")
        pid = db.add_person("Ada Lovelace", "E1", "R&D")
        db.add_embedding(pid, rand_vec(1))
        db.add_embedding(pid, rand_vec(2))
        assert db.get_person(pid)["samples"] == 2
        [(owner, vec)] = db.all_embeddings()[:1]
        assert owner == pid and vec.shape == (128,)
        assert db.delete_person(pid)
        assert db.all_embeddings() == []  # cascade

    def test_attendance_cooldown_and_update(self):
        db = Database(":memory:")
        pid = db.add_person("Alan", "E2")
        t = datetime(2026, 1, 5, 9, 0, 0)
        assert db.mark_attendance(pid, 0.7, cooldown_s=60, when=t) == "checked_in"
        assert db.mark_attendance(pid, 0.8, cooldown_s=60, when=t + timedelta(seconds=30)) == "cooldown"
        assert db.mark_attendance(pid, 0.9, cooldown_s=60, when=t + timedelta(hours=8)) == "updated"
        [row] = db.attendance_for(date(2026, 1, 5))
        assert row["first_seen"].endswith("09:00:00") and row["last_seen"].endswith("17:00:00")
        assert row["confidence"] == 0.9
        assert db.mark_attendance(pid, 0.7, when=t + timedelta(days=1)) == "checked_in"

    def test_daily_counts_fills_missing_days(self):
        db = Database(":memory:")
        pid = db.add_person("Grace", "E3")
        db.mark_attendance(pid, 0.7, when=datetime(2026, 3, 10, 9))
        counts = db.daily_counts(3, today=date(2026, 3, 11))
        assert counts == [{"day": "2026-03-09", "count": 0}, {"day": "2026-03-10", "count": 1},
                          {"day": "2026-03-11", "count": 0}]
