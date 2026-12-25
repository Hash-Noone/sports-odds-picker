import contextlib
import io
import json
import subprocess
import sys
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch

import feeds
import picker
import sportybet


NOW = datetime(2026, 12, 25, 10, tzinfo=timezone.utc)
LEAGUE = "basketball/nba"


def offer(kind="moneyline", home=1.11, away=7.0, *, line=None):
    return {"market": kind, "book": "Test Book", "source": "ESPN",
            "prices": {"home": home, "away": away},
            "lines": {"home": line, "away": -line} if line is not None else {}}


def game(i, start=NOW, *, scores=None, markets=None):
    return {"id": str(i), "league": LEAGUE, "start": start.isoformat(),
            "state": "post" if scores is not None else "pre", "home": "Home Team", "away": "Away Team",
            "home_id": "1", "away_id": "2", "scores": scores,
            "markets": markets if markets is not None else [offer(), offer("spread", 1.9, 1.9, line=-7.5)]}


class FeedTests(unittest.TestCase):
    def test_fetch_live_only_returns_upcoming_games_within_one_hour(self):
        now = NOW.replace(hour=23, minute=30)
        fixtures = [
            game(1, now - timedelta(seconds=1)),
            game(2, now),
            game(3, now + timedelta(hours=1)),
            game(4, now + timedelta(hours=1, seconds=1)),
            {**game(5, now), "state": "in"},
        ]

        def scoreboard(job):
            league, day = job
            return job, [g for g in fixtures if league == g["league"]
                         and feeds.parse_time(g["start"]).strftime("%Y%m%d") == day]

        with patch("feeds.scoreboard", side_effect=scoreboard), patch("feeds.fetch", return_value=[]):
            games, reachable = feeds.fetch_live(now, "test-key")
        self.assertGreater(reachable, 0)
        self.assertEqual([g["id"] for g in games], ["2", "3"])

    def test_implied_and_devig(self):
        self.assertAlmostEqual(feeds.american_decimal("-1000"), 1.10)
        self.assertEqual(feeds.american_decimal("+150"), 2.5)
        self.assertEqual(feeds.american_decimal("EVEN"), 2.0)
        for invalid in (None, "N/A", "NaN", "+25"):
            self.assertIsNone(feeds.american_decimal(invalid))
        fair = feeds.devig({"home": 1.10, "away": 7, "draw": 10})
        self.assertAlmostEqual(sum(fair.values()), 1)
        self.assertLess(fair["home"], 1 / 1.10)

    def test_espn_closing_markets_and_missing_draw(self):
        raw = {
            "moneyline": {"home": {"close": {"odds": "-1000"}, "open": {"odds": "-800"}},
                          "away": {"close": {"odds": "+600"}}},
            "pointSpread": {"home": {"close": {"line": "+5.5", "odds": "-120"}},
                            "away": {"close": {"line": "-5.5", "odds": "+100"}}},
            "total": {"over": {"close": {"line": "o220.5", "odds": "-110"}},
                      "under": {"close": {"line": "u220.5", "odds": "-110"}}},
        }
        ml, spread, total = feeds.espn_markets([None, raw], LEAGUE)
        self.assertAlmostEqual(ml["prices"]["home"], 1.1)
        self.assertEqual(spread["lines"], {"home": 5.5, "away": -5.5})
        self.assertEqual(total["lines"], {"over": 220.5, "under": 220.5})
        self.assertNotIn("moneyline", [o["market"] for o in feeds.espn_markets([raw], "soccer/eng.1")])

    def test_odds_api_live_needs_recent_price_after_kickoff(self):
        raw = {"home_team": "Home Team", "away_team": "Away Team", "bookmakers": [{
            "title": "Book",
            "markets": [{"key": "h2h", "last_update": (NOW - timedelta(minutes=2)).isoformat(),
                         "outcomes": [{"name": "Home Team", "price": 1.1},
                                      {"name": "Away Team", "price": 7.0}]}],
        }]}
        self.assertEqual(len(list(feeds.odds_api_markets(
            raw, LEAGUE, live_since=NOW - timedelta(hours=1), now=NOW))), 1)
        self.assertEqual(list(feeds.odds_api_markets(
            raw, LEAGUE, live_since=NOW - timedelta(minutes=1), now=NOW)), [])

    def test_sportybet_block_reason(self):
        page = Mock()
        page.evaluate.return_value = {"status": 403, "body": None}
        with self.assertRaisesRegex(sportybet.SportyBetUnavailable, "HTTP 403"):
            sportybet.browser_request(page, "factsCenter/event", {"eventId": "sr:match:1"})


class ResultTests(unittest.TestCase):
    def test_outcomes(self):
        cases = [
            ("moneyline", "home", None, [3, 1], "won"),
            ("moneyline", "home", None, [1, 1], "lost"),
            ("moneyline", "away", None, [1, 3], "won"),
            ("moneyline", "away", None, [3, 1], "lost"),
            ("moneyline", "draw", None, [1, 1], "won"),
            ("moneyline", "draw", None, [3, 1], "lost"),
            ("double chance", "away", None, [1, 1], "won"),
            ("double chance", "home", None, [3, 1], "won"),
            ("double chance", "away", None, [3, 1], "lost"),
            ("spread", "home", -7.5, [112, 104], "won"),
            ("spread", "home", -8.5, [112, 104], "lost"),
            ("spread", "away", 8, [112, 104], "push"),
            ("alternate spread", "away", 8.5, [112, 104], "won"),
            ("total", "over", 215.5, [112, 104], "won"),
            ("total", "over", 216.5, [112, 104], "lost"),
            ("total", "under", 216.5, [112, 104], "won"),
            ("total", "under", 215.5, [112, 104], "lost"),
            ("total", "under", 216, [112, 104], "push"),
            ("total", "over", None, [112, 104], "pending"),
        ]
        for market, side, line, scores, result in cases:
            with self.subTest(market=market, side=side, line=line, scores=scores):
                self.assertEqual(picker.pick_outcome(scores, dict(market=market, side=side, line=line)), result)

    def test_scoreboard_dates_and_missing_games(self):
        now = NOW + timedelta(days=1)
        started = {"league": LEAGUE, "event_id": "1", "kickoff_wat": "2026-12-26T00:15:00+01:00"}
        fallback = {"league": LEAGUE, "event_id": "2", "picked_at": NOW.isoformat()}
        future = {**started, "event_id": "3", "kickoff_wat": (now + timedelta(days=2)).isoformat()}
        final = game(1, scores=[110, 100])

        def scoreboard(job):
            return job, {
                "20261224": None,
                "20261225": [game(2), game(3, scores=[110, 100])],
                "20261226": [final, game(4, scores=[110, 100])],
            }[job[1]]

        with patch("feeds.scoreboard", side_effect=scoreboard) as boards:
            scores = feeds.fetch_scores([started, started, fallback, future], now)
        self.assertEqual(scores, {f"{LEAGUE}:1": final})
        self.assertCountEqual([call.args[0] for call in boards.call_args_list],
                              [(LEAGUE, day) for day in ("20261224", "20261225", "20261226")])

    def test_settlement_uses_cache_and_loaded_past_before_fetching(self):
        def legacy(event_id, market="moneyline", side="home", line="None"):
            return {"key": f"{LEAGUE}:{event_id}:{market}:{side}:{line}",
                    "picked_at": (NOW - timedelta(hours=4)).isoformat()}

        already = {**legacy(7), "result": "won", "score": {"home": 1, "away": 0},
                   "settled_at": (NOW - timedelta(hours=1)).isoformat()}
        with TemporaryDirectory() as directory, patch("picker.fetch_scores", return_value={
            f"{LEAGUE}:3": game(3, scores=[112, 104]), f"{LEAGUE}:4": game(4),
            f"{LEAGUE}:6": {**game(6), "state": "post"},
        }) as fetch:
            state = Path(directory)
            path = state / "pick_history.json"
            picker.save(path, [legacy(1), legacy(2, side="away"), legacy(3, "spread", "away", "8"),
                               legacy(4), legacy(5), legacy(6), already])
            picker.save(state / "training_data.json",
                        {"boards": {"board": [game(1, scores=[2, 1])]}, "odds": {}})
            history = picker.settle_history(state, NOW, [game(2, scores=[2, 1])])
            self.assertEqual(history, picker.read_json(path, []))
            self.assertEqual([item["event_id"] for item in fetch.call_args.args[0]], ["3", "4", "5", "6"])
            self.assertEqual(history[2]["line"], 8.0)
            self.assertEqual(history[2]["score"], {"home": 112, "away": 104})
            self.assertEqual(history[2]["settled_at"], NOW.isoformat())
            self.assertEqual(history[2]["pick"], "Away Team +8 (spread)")
            self.assertIsNone(history[3]["score"])
            self.assertIsNone(history[4]["settled_at"])
            self.assertEqual(history[6]["settled_at"], already["settled_at"])
            self.assertEqual(picker.summarize_history(history), {
                "won": 2, "lost": 1, "push": 1, "pending": 3, "settled": 4, "hit_rate": 2 / 3,
            })
            picker.save(path, [item for item in history if item["result"] != "pending"])
            fetch.reset_mock()
            picker.settle_history(state, NOW)
            fetch.assert_not_called()

    def test_run_with_no_live_games_and_results_only_cli(self):
        legacy = {"key": f"{LEAGUE}:1:moneyline:home:None",
                  "picked_at": (NOW - timedelta(hours=4)).isoformat()}
        final = game(1, scores=[112, 104])
        with TemporaryDirectory() as directory, patch.dict("os.environ", {"SPORTS_PICKER_STATE_DIR": directory}), \
                patch("picker.datetime", wraps=datetime) as clock, \
                patch("picker.fetch_live", return_value=([], 1)) as live, \
                patch("picker.get_model") as model, \
                patch("picker.fetch_scores", return_value={f"{LEAGUE}:1": final}) as scores:
            clock.now.return_value = NOW
            path = Path(directory) / "pick_history.json"
            picker.save(path, [legacy])
            with contextlib.redirect_stdout(io.StringIO()) as stdout:
                self.assertEqual(picker.main(["--json"]), 0)
            result = json.loads(stdout.getvalue())
            self.assertIsNone(result["top_pick"])
            self.assertEqual(result["history_summary"]["hit_rate"], 1)
            self.assertEqual(result["recent_results"][0]["result"], "won")
            live.reset_mock()
            picker.save(path, [legacy])
            with contextlib.redirect_stdout(io.StringIO()) as stdout:
                self.assertEqual(picker.main(["--check-results"]), 0)
            self.assertIn("Hit rate: 100.0% | 1 Won / 0 Lost / 0 Push / 0 Pending", stdout.getvalue())
            self.assertIn("Away Team 104 – 112 Home Team", stdout.getvalue())
            live.assert_not_called()
            model.assert_not_called()
            self.assertEqual(scores.call_count, 2)
        self.assertEqual(picker.summarize_history([]), {
            "won": 0, "lost": 0, "push": 0, "pending": 0, "settled": 0, "hit_rate": None,
        })
        self.assertIsNone(picker.summarize_history([{"result": "push"}])["hit_rate"])


class SportyBetTests(unittest.TestCase):
    def setUp(self):
        self.pick = {"league": LEAGUE, "home": "Home Team", "away": "Away Team",
                     "kickoff_wat": NOW.isoformat(), "market": "alternate spread"}
        self.selection = {"eventId": "sr:match:1", "marketId": "223",
                          "specifier": "hcp=-9.5", "outcomeId": "2"}
        self.event = {"eventId": "sr:match:1", "estimateStartTime": NOW.timestamp() * 1000,
                      "homeTeamName": "Home Team", "awayTeamName": "Away Team",
                      "markets": [{"id": "223", "specifier": "hcp=-9.5", "status": 0,
                                   "name": "Handicap (incl. overtime)", "desc": "Handicap (incl. overtime) -9.5",
                                   "outcomes": [{"id": "1", "odds": "7.15", "desc": "Home (-9.5)", "isActive": 1},
                                                {"id": "2", "odds": "1.14", "desc": "Away (+9.5)", "isActive": 1},
                                                {"id": "3", "odds": "1.10", "desc": "Inactive", "isActive": 0}]}]}

    def ticket(self):
        return {"shareCode": "ABC123", "userId": "", "unavailableOutcomes": [], "outcomes": [self.event],
                "ticket": {"selections": [self.selection]}}

    def test_match_requires_both_teams_in_order_and_close_kickoff(self):
        self.assertTrue(sportybet.event_matches(self.event, self.pick))
        self.assertFalse(sportybet.event_matches(self.event, {**self.pick, "home": "Away Team", "away": "Home Team"}))
        self.assertFalse(sportybet.event_matches(self.event, {
            **self.pick, "kickoff_wat": (NOW + timedelta(hours=1)).isoformat(),
        }))

    def test_quotes_skip_specials_unavailable_odds_and_closed_outcomes(self):
        self.event["markets"].append({
            "id": "999", "name": "Any team to lead by 12", "status": 0,
            "outcomes": [{"id": "100", "odds": "1.10", "desc": "Yes", "isActive": 1}],
        })
        self.assertEqual(sportybet.quotes(self.event, self.pick, 1.10), [self.selection])
        self.assertIsNone(sportybet.odds_in_band(float("nan"), 1.10))

    def test_confirm_booking_validates_guest_ticket_and_exact_quoted_market(self):
        booking = sportybet.confirmed_booking(self.ticket(), self.selection, 1.10)
        self.assertEqual(booking["code"], "ABC123")
        self.assertEqual(booking["selection"], "Away Team (+9.5)")
        self.assertEqual(booking["odds"], 1.14)
        self.assertIsNone(sportybet.confirmed_booking({**self.ticket(), "userId": "not-guest"}, self.selection, 1.10))
        self.assertIsNone(sportybet.confirmed_booking(self.ticket(), {**self.selection, "outcomeId": "different"}, 1.10))
        self.event["markets"][0]["outcomes"][1]["odds"] = "1.50"
        self.assertIsNone(sportybet.confirmed_booking(self.ticket(), self.selection, 1.10))

    def test_book_candidate_skips_unmatched_candidate_and_uses_only_share_route(self):
        unmatched = {**self.pick, "away": "Not the same team"}
        board = {"totalNum": 1, "tournaments": [{"events": [self.event]}]}
        with patch("sportybet.browser_request", side_effect=[board, self.event, self.ticket()]) as request:
            booking = sportybet.book_candidate(Mock(), [(0, "basketball", unmatched),
                                                         (1, "basketball", self.pick)], 1.10)
        self.assertEqual(booking["candidate_index"], 1)
        self.assertEqual([call.args[1] for call in request.call_args_list],
                         ["factsCenter/pcUpcomingEvents", "factsCenter/event", "orders/share"])
        self.assertEqual(request.call_args.kwargs["selection"], self.selection)

    def test_no_match_and_chrome_failure_do_not_raise(self):
        self.assertEqual(sportybet.book_sportybet([], 1.10), (None, "No qualifying picker match to look up"))
        with patch("sportybet.guest_page", side_effect=OSError("Chrome unavailable")):
            self.assertEqual(sportybet.book_sportybet([self.pick], 1.10), (None, "SportyBet browser booking unavailable"))
        with patch("sportybet.guest_page"), patch("sportybet.book_candidate", return_value=None):
            self.assertEqual(sportybet.book_sportybet([self.pick], 1.10),
                             (None, "No matching SportyBet quote in range could be booked"))


class ModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.past = [
            game(i * 8 + j, NOW - timedelta(days=24 - i, hours=1),
                 scores=[100 + (j * 9 if j else -10), 100])
            for i in range(24) for j in range(8)
        ]
        cls.model = picker.fit_model(cls.past, NOW)

    def test_feature_form_excludes_same_game_and_future_results(self):
        earlier = game(1, NOW - timedelta(days=1), scores=[110, 100])
        current = game(2, NOW, scores=[0, 100])
        later = game(3, NOW + timedelta(days=1), scores=[0, 100])
        results = picker.build_form([later, earlier, current])
        home = next(picker.options(current, results, False))["features"]
        self.assertEqual(home["home_away"], 1)
        self.assertAlmostEqual(home["strength"], .2)
        self.assertGreater(home["differential"], 0)
        self.assertGreater(home["implied_logit"], 0)

    def test_soccer_double_chance_uses_draw_and_true_outcome(self):
        fixture = {**game(7, scores=[2, 2]), "league": "soccer/eng.1",
                   "markets": [{**offer(), "prices": {"home": 1.5, "away": 7, "draw": 3}}]}
        selections = list(picker.options(fixture, {}, True))
        dc = next(s for s in selections if s["market"] == "double chance" and s["side"] == "home")
        self.assertIsNone(dc["odds"])
        self.assertGreater(dc["market_probability"], selections[0]["market_probability"])
        self.assertEqual(picker.settled_win(fixture, dc), 1)

    def test_model_ranking_deduplicates_and_breaks_history_ties(self):
        self.assertGreater(self.model["metadata"]["test_rows"], 0)
        self.assertLess(self.model["metadata"]["heldout_brier"], 1)
        games = [game(500 + i, NOW + timedelta(minutes=20 + i),
                      markets=[offer(), {**offer(), "book": "Second Book"}]) for i in range(2)]
        first = picker.rank(games, self.past, self.model, [], NOW, 1.10)
        self.assertEqual(len(first), 2)
        self.assertGreater(first[0]["p_model"], 0)
        self.assertLess(first[0]["p_model"], 1)
        self.assertAlmostEqual(first[0]["ev"], first[0]["odds"] * first[0]["p_model"] - 1)
        history = [{"key": first[0]["key"], "picked_at": NOW.isoformat()}]
        second = picker.rank(games, self.past, self.model, history, NOW, 1.10)
        self.assertEqual(second[0]["key"], first[1]["key"])
        self.assertTrue(second[1]["repeated"])

    def test_derived_only_has_no_quote_or_ev(self):
        fixture = game(1000, markets=[offer("spread", 1.9, 1.9, line=-7.5)])
        picks = picker.rank([fixture], self.past, self.model, [], NOW, 1.10)
        self.assertTrue(picks)
        self.assertEqual(picks[0]["quote_type"], "derived")
        self.assertIsNone(picks[0]["odds"])
        self.assertIsNone(picks[0]["ev"])

    def test_ranking_cannot_return_games_outside_the_rolling_hour(self):
        now = NOW.replace(minute=45)
        past = game(700, now - timedelta(seconds=1))
        later = game(701, now + timedelta(hours=1, seconds=1))
        start = game(702, now)
        deadline = game(703, now + timedelta(hours=1))
        games = [past, later, start, deadline]
        picks = picker.rank(games, self.past, self.model, [], now, 1.10)
        self.assertEqual({pick["key"].split(":")[1] for pick in picks}, {"702", "703"})
        self.assertEqual(picker.rank([past, later], self.past, self.model, [], now, 1.10), [])

    def test_run_preserves_legacy_repeat_ranking_and_records_only_top_pick(self):
        games = [game(1000 + i, NOW + timedelta(minutes=30 + i), markets=[offer()]) for i in range(4)]
        original_top = picker.rank(games, self.past, self.model, [], NOW, 1.10)[0]
        legacy = {"key": original_top["key"], "picked_at": (NOW - timedelta(minutes=1)).isoformat()}
        args = SimpleNamespace(target_odds=1.10, retrain=False, no_sportybet=True)
        with TemporaryDirectory() as directory, \
                patch("picker.get_model", return_value=(self.model, self.past)), \
                patch("picker.fetch_scores", return_value={}), \
                patch("picker.fetch_live", return_value=(games, 1)) as fetch:
            state = Path(directory)
            history_path = state / "pick_history.json"
            picker.save(history_path, [legacy])

            first = picker.run(args, state, NOW)
            top = first["top_pick"]
            self.assertNotEqual(top["key"], legacy["key"])
            self.assertEqual(len(first["runner_ups"]), 3)
            self.assertTrue(first["runner_ups"][-1]["repeated"])
            self.assertEqual(first["runner_ups"][-1]["key"], legacy["key"])
            snapshot = {"key": top["key"], "league": LEAGUE, "home": "Home Team", "away": "Away Team",
                        "pick": "Home Team moneyline", "odds": 1.11, "fair_odds": top["fair_odds"],
                        "picked_at": NOW.isoformat(), "kickoff_wat": top["kickoff_wat"],
                        "market": "moneyline", "side": "home", "line": None, "event_id": top["event_id"],
                        "result": "pending", "score": None, "settled_at": None}
            self.assertEqual(picker.read_json(history_path, []), [picker.normalize_history_entry(legacy), snapshot])

            second = picker.run(args, state, NOW + timedelta(minutes=1))
            self.assertNotEqual(second["top_pick"]["key"], top["key"])
            self.assertEqual([p["key"] for p in picker.recent_pick_history(state, NOW + timedelta(minutes=1))],
                             [second["top_pick"]["key"], top["key"]])

            fetch.return_value = ([], 1)
            empty = picker.run(args, state, NOW + timedelta(minutes=2))
            self.assertIsNone(empty["top_pick"])
            self.assertEqual(empty["runner_ups"], [])
            self.assertEqual(len(picker.read_json(history_path, [])), 3)

    def test_empty_data_and_insufficient_training(self):
        self.assertEqual(picker.rank([], self.past, self.model, [], NOW, 1.10), [])
        with self.assertRaisesRegex(ValueError, "Not enough days"):
            picker.fit_model([], NOW)

    def test_cli_output_and_network_failure(self):
        with TemporaryDirectory() as directory, patch.dict("os.environ", {"SPORTS_PICKER_STATE_DIR": directory}), \
                patch("picker.datetime", wraps=datetime) as clock, \
                patch("picker.book_sportybet", return_value=(None, "SportyBet Nigeria API returned HTTP 403")) as book, \
                patch("picker.get_model", return_value=(self.model, self.past)) as model, \
                patch("picker.fetch_scores", return_value={}), \
                patch("picker.fetch_live", return_value=([game(1000, NOW + timedelta(minutes=30))], 1)) as fetch:
            clock.now.return_value = NOW
            stdout = io.StringIO()
            with contextlib.redirect_stdout(stdout):
                self.assertEqual(picker.main(["--json", "--target-odds", "1.10"]), 0)
            result = json.loads(stdout.getvalue())
            self.assertEqual(result["top_pick"]["odds"], 1.11)
            self.assertIsNone(result["sportybet_code"])
            self.assertIn("HTTP 403", result["sportybet_code_reason"])
            self.assertIn("WAT", picker.render(result))
            self.assertTrue((Path(directory) / "pick_history.json").is_file())
            book.reset_mock()
            with contextlib.redirect_stdout(io.StringIO()) as disabled:
                self.assertEqual(picker.main(["--json", "--no-sportybet"]), 0)
            self.assertIn("Disabled", json.loads(disabled.getvalue())["sportybet_code_reason"])
            book.assert_not_called()
            fetch.return_value = ([], 1)
            model.reset_mock()
            with contextlib.redirect_stdout(io.StringIO()) as empty:
                self.assertEqual(picker.main([]), 0)
            self.assertIn("No qualifying pick", empty.getvalue())
            model.assert_not_called()
            book.assert_not_called()
            fetch.return_value = ([], 0)
            with contextlib.redirect_stdout(io.StringIO()) as error:
                self.assertEqual(picker.main(["--json"]), 1)
            self.assertEqual(json.loads(error.getvalue())["status"], "error")

    def test_cli_outputs_exact_sportybet_booking_with_fallback_candidate(self):
        games = [game(1000 + i, NOW + timedelta(minutes=30 + i)) for i in range(2)]
        booking = {"code": "ABC123", "market": "Handicap (incl. overtime) -9.5", "selection": "Away Team (+9.5)",
                   "odds": 1.14, "candidate_index": 1}
        with TemporaryDirectory() as directory, patch.dict("os.environ", {"SPORTS_PICKER_STATE_DIR": directory}), \
                patch("picker.book_sportybet", return_value=(booking, None)), \
                patch("picker.get_model", return_value=(self.model, self.past)), \
                patch("picker.fetch_live", return_value=(games, 1)):
            args = Mock(retrain=False, target_odds=1.10, no_sportybet=False)
            result = picker.run(args, Path(directory), NOW)
        self.assertEqual(result["sportybet_code"], "ABC123")
        self.assertEqual(result["sportybet"]["odds"], 1.14)
        self.assertNotEqual(result["top_pick"]["odds"], result["sportybet"]["odds"])
        self.assertIn("ABC123 | Away Team (+9.5) | Handicap (incl. overtime) -9.5 | 1.14 decimal", picker.render(result))
        self.assertIn(":1001:", result["top_pick"]["key"])

    def test_subprocess_entry_point(self):
        output = subprocess.run([sys.executable, str(Path(picker.__file__)), "--help"],
                                check=True, capture_output=True, text=True)
        self.assertIn("--retrain", output.stdout)
        self.assertIn("--no-sportybet", output.stdout)


if __name__ == "__main__":
    unittest.main()
