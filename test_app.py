import errno
import fcntl
import json
import os
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from fastapi.testclient import TestClient

from app import app
from feeds import LEAGUES


class AppTests(unittest.TestCase):
    def setUp(self):
        self.state = Path(self.enterContext(TemporaryDirectory())) / "picker"
        self.enterContext(patch.dict("os.environ", {"SPORTS_PICKER_STATE_DIR": str(self.state)}))
        self.client = self.enterContext(TestClient(app))

    def test_index(self):
        response = self.client.get("/")
        self.assertEqual(response.status_code, 200)
        self.assertIn("text/html", response.headers["content-type"])
        self.assertIn("<h1>Sports Odds ML Picker</h1>", response.text)
        self.assertIn('<link rel="icon" href="data:image/svg+xml,', response.text)
        for league in LEAGUES:
            with self.subTest(league=league):
                self.assertIn(f'"{league}":', response.text)

    def test_index_serves_sportybet_booking_ui(self):
        html = self.client.get("/").text
        self.assertIn('id="sportybet-booking" aria-labelledby="sportybet-title"', html)
        self.assertIn('id="sportybet-title">SportyBet Booking Code</h3>', html)
        self.assertIn('<code id="sportybet-code"></code>', html)
        self.assertIn('<button type="button" id="copy-code">Copy code</button>', html)
        self.assertIn('id="copy-status" class="muted" aria-live="polite"', html)
        self.assertIn("SportyBet booking details", html)
        self.assertIn('["Decimal odds", booking.odds.toFixed(2)]', html)

    def test_index_serves_clipboard_copy_with_feedback_and_fallback(self):
        html = self.client.get("/").text
        self.assertIn("navigator.clipboard.writeText(code)", html)
        self.assertIn('element("textarea")', html)
        self.assertIn('document.execCommand("copy")', html)
        self.assertIn('"Copied!" : "Copy failed"', html)
        self.assertIn("clearTimeout(copyTimer)", html)
        self.assertIn("setTimeout(resetCopyFeedback, 2000)", html)

    def test_index_serves_sportybet_unavailable_messages(self):
        html = self.client.get("/").text
        self.assertIn('id="sportybet-unavailable"', html)
        self.assertIn("bookingUnavailableMessage(result)", html)
        self.assertIn("No qualifying pick was found, so no SportyBet booking code was generated.", html)
        self.assertIn(
            "Automatic SportyBet booking is unavailable on this web server. "
            "Use the pick details above to place the bet manually on SportyBet.",
            html,
        )
        self.assertIn("No SportyBet booking code is available.", html)
        self.assertIn("You can still place the pick manually on SportyBet.", html)
        self.assertIn('result.top_pick ? "Results ready." : "No qualifying picks found."', html)

    def test_health(self):
        response = self.client.get("/api/health")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), {"status": "ok"})

    def test_history_returns_recent_displayable_picks_newest_first(self):
        now = datetime.now(timezone.utc)
        picks = [
            {"key": f"basketball/nba:{i}:moneyline:home:None",
             "league": "basketball/nba", "home": "Home Team", "away": "Away Team",
             "pick": "Home Team moneyline", "odds": 1.1, "fair_odds": 1.12,
             "picked_at": (now - timedelta(hours=i)).isoformat()}
            for i in range(15)
        ]
        legacy = {"key": "legacy", "picked_at": now.isoformat()}
        expired = {**picks[0], "picked_at": (now - timedelta(days=31)).isoformat()}
        malformed = {**picks[0], "picked_at": "invalid"}
        self.state.mkdir()
        (self.state / "pick_history.json").write_text(json.dumps([*picks[::-1], legacy, expired, malformed]))

        response = self.client.get("/api/history")

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.headers["cache-control"], "no-store")
        expected = [
            {**pick, "event_id": str(i), "market": "moneyline", "side": "home", "line": None,
             "result": "pending", "score": None, "settled_at": None}
            for i, pick in enumerate(picks[:12])
        ]
        self.assertEqual(response.json(), {"history": expected, "record": {
            "won": 0, "lost": 0, "push": 0, "pending": 16, "settled": 0, "hit_rate": None,
        }})

    def test_history_without_picks(self):
        response = self.client.get("/api/history")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), {"history": [], "record": {
            "won": 0, "lost": 0, "push": 0, "pending": 0, "settled": 0, "hit_rate": None,
        }})
        self.assertFalse(self.state.exists())

    def test_check_history_settles_and_persists_under_picker_lock(self):
        entry = {"key": "basketball/nba:10:moneyline:home:None",
                 "picked_at": (datetime.now(timezone.utc) - timedelta(hours=4)).isoformat()}
        self.state.mkdir()
        path = self.state / "pick_history.json"
        path.write_text(json.dumps([entry]))

        def fetch(entries, now):
            with (self.state / ".picker.lock").open() as lock:
                with self.assertRaises(BlockingIOError):
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            self.assertEqual(entries[0]["event_id"], "10")
            return {"basketball/nba:10": {"league": "basketball/nba", "id": "10", "state": "post",
                                        "home": "Home Team", "away": "Away Team", "scores": [112, 104]}}

        with patch("picker.fetch_scores", side_effect=fetch) as scores:
            self.assertEqual(self.client.get("/api/history").json()["record"]["pending"], 1)
            scores.assert_not_called()
            checked = self.client.get("/api/history?check=true")
            self.assertEqual(checked.status_code, 200)
            self.assertEqual(checked.headers["cache-control"], "no-store")
            self.assertEqual(checked.json()["record"], {
                "won": 1, "lost": 0, "push": 0, "pending": 0, "settled": 1, "hit_rate": 1.0,
            })
            item = checked.json()["history"][0]
            self.assertEqual(item["result"], "won")
            self.assertEqual(item["score"], {"home": 112, "away": 104})
            self.assertIsNotNone(item["settled_at"])
            self.assertEqual(json.loads(path.read_text()), [item])
            self.assertEqual(self.client.get("/api/history?check=true").json(), checked.json())
            scores.assert_called_once()

    def test_history_unavailable(self):
        self.state.mkdir()
        (self.state / "pick_history.json").mkdir()
        response = self.client.get("/api/history")
        self.assertEqual(response.status_code, 503)
        self.assertEqual(response.json(), {"error": "Could not load pick history."})

    def test_pick_passes_arguments_and_holds_lock(self):
        result = {"status": "Quoted pick", "top_pick": {"odds": 1.12}, "runner_ups": [], "model": {}}

        def run(args, state, now):
            self.assertEqual(vars(args), {"target_odds": 1.12, "retrain": True, "no_sportybet": True})
            self.assertEqual(state, self.state)
            self.assertIs(now.tzinfo, timezone.utc)
            with (state / ".picker.lock").open("a") as lock, self.assertRaises(OSError) as error:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            self.assertIn(error.exception.errno, (errno.EACCES, errno.EAGAIN))
            return result

        with patch("picker.run", side_effect=run) as mock_run:
            response = self.client.get("/api/pick", params={"target_odds": "1.12", "retrain": "true"})
        mock_run.assert_called_once()
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), result)

    def test_pick_with_defaults_and_no_qualifying_pick(self):
        result = {"status": "No qualifying pick", "top_pick": None, "runner_ups": [], "model": {}}
        with patch("picker.run", return_value=result) as run:
            response = self.client.get("/api/pick")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), result)
        self.assertEqual(vars(run.call_args.args[0]),
                         {"target_odds": 1.10, "retrain": False, "no_sportybet": True})

    def test_pick_rejects_invalid_target_odds(self):
        with patch("picker.run") as run:
            for odds in ("1.05", "1.059", "1", "NaN", "inf", "-inf", "10.01", "99999"):
                with self.subTest(odds=odds):
                    response = self.client.get("/api/pick", params={"target_odds": odds})
                    self.assertEqual(response.status_code, 400)
                    self.assertEqual(response.json(), {"error": "Target odds must be between 1.06 and 10.00."})
        run.assert_not_called()

    def test_pick_accepts_target_odds_boundaries(self):
        with patch("picker.run", return_value={"status": "No qualifying pick"}) as run:
            for odds in (1.06, 10.00):
                with self.subTest(odds=odds):
                    response = self.client.get("/api/pick", params={"target_odds": odds})
                    self.assertEqual(response.status_code, 200)
                    self.assertEqual(run.call_args.args[0].target_odds, odds)

    def test_pick_uses_build_state_by_default(self):
        app_file = self.state.parent / "app.py"
        with patch.dict("os.environ"), patch("app.__file__", str(app_file)), patch("picker.run") as run:
            del os.environ["SPORTS_PICKER_STATE_DIR"]
            run.return_value = {"status": "No qualifying pick"}
            response = self.client.get("/api/pick")
        self.assertEqual(response.status_code, 200)
        state = app_file.parent / "state"
        self.assertEqual(run.call_args.args[1], state)
        self.assertTrue((state / ".picker.lock").is_file())

    def test_pick_reports_picker_errors(self):
        for error in (OSError("State unavailable"), ValueError("No ESPN scoreboard request succeeded")):
            with self.subTest(error=error), patch("picker.run", side_effect=error):
                response = self.client.get("/api/pick")
                self.assertEqual(response.status_code, 503)
                self.assertEqual(response.json(), {"error": str(error)})
