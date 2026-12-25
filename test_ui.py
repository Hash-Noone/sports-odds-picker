import shutil
import unittest
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

from fastapi.testclient import TestClient
from playwright.sync_api import expect, sync_playwright

from app import app


EMPTY_RESULT = {"status": "No qualifying pick", "top_pick": None, "runner_ups": [], "model": None}
PICK = {
    "odds": 1.12, "bookmaker": "Example Sports", "p_model": 0.92, "ev": 0.03,
    "league": "basketball/nba", "away": "Away Team", "home": "Home Team",
    "market": "moneyline", "side": "home",
    "kickoff_wat": "2026-03-15T20:00:00+01:00", "pick": "Home Team", "rationale": "Model pick",
}


class PickerUITests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        playwright = cls.enterClassContext(sync_playwright())
        chrome = shutil.which("google-chrome") or shutil.which("chromium")
        if Path(playwright.chromium.executable_path).is_file():
            cls.browser = playwright.chromium.launch(channel="chromium")
        elif chrome:
            cls.browser = playwright.chromium.launch(executable_path=chrome)
        else:
            raise unittest.SkipTest("Install a test browser with playwright install chromium.")
        cls.addClassCleanup(cls.browser.close)
        with TestClient(app) as client:
            cls.index = client.get("/").text

    def setUp(self):
        self.page = self.browser.new_page(viewport={"width": 360, "height": 800})
        self.addCleanup(self.page.close)
        self.requests = []
        self.page.route("http://picker.test/", lambda route: route.fulfill(
            content_type="text/html", body=self.index))
        self.page.route("**/api/pick?*", self.requests.append)
        self.page.route("**/api/history", lambda route: route.fulfill(json={
            "history": [], "record": {"won": 0, "lost": 0, "push": 0, "pending": 0, "settled": 0, "hit_rate": None},
        }))
        with self.page.expect_request("**/api/pick?*"):
            self.page.goto("http://picker.test/")
        self.target = self.page.get_by_label("Target Odds", exact=True)
        self.slider = self.page.get_by_role("slider", name="Target Odds Slider")
        self.get_pick = self.page.get_by_role("button", name="Get Top Pick")
        self.retrain = self.page.get_by_role("button", name="Retrain Model")
        self.progress = self.page.get_by_role("status")
        expect(self.get_pick).to_be_disabled()
        self.requests.pop(0).fulfill(json=EMPTY_RESULT)
        expect(self.progress).to_have_text("No qualifying picks found.")
        expect(self.page.locator("body")).to_be_focused()

    def test_invalid_target_stays_inline_and_clears_on_valid_input(self):
        expect(self.page.locator("form")).to_have_attribute("novalidate", "")
        hint = self.page.get_by_text("From 1.06 to 10.00, in steps of 0.01.")
        expect(hint).to_be_visible()
        for value, message in (
            ("", "Enter your target odds."),
            ("e", "Enter a number for target odds."),
            ("1.05", "Target odds must be at least 1.06."),
            ("10.01", "Target odds must be at most 10.00."),
            ("1.065", "Use increments of 0.01, such as 1.10."),
        ):
            with self.subTest(value=value):
                self.target.fill("")
                self.target.press_sequentially(value)
                self.get_pick.click()
                expect(self.target).to_be_focused()
                expect(self.target).to_have_attribute("aria-invalid", "true")
                expect(self.target).to_have_attribute("aria-describedby", "target-hint target-error")
                expect(self.page.locator("#target-error")).to_have_text(message)
                expect(hint).to_be_visible()
                expect(self.retrain).to_be_enabled()
                self.assertEqual(self.requests, [])
                if value == "10.01":
                    self.slider.press("Home")
                    expect(self.target).to_have_value("1.06")
                else:
                    self.target.fill("1.06")
                    expect(self.target).to_have_value("1.06")
                expect(self.target).not_to_have_attribute("aria-invalid", "true")
                expect(self.target).to_have_attribute("aria-describedby", "target-hint")
                expect(self.page.locator("#target-error")).to_be_empty()

    def test_get_pick_focus_and_stale_results(self):
        self.target.fill("1.12")
        self.get_pick.focus()
        self.get_pick.press("Enter")
        expect(self.progress).to_have_text("Fetching live odds...")
        expect(self.get_pick).to_be_disabled()
        request, = self.requests
        self.assertEqual(parse_qs(urlsplit(request.request.url).query),
                         {"target_odds": ["1.12"], "retrain": ["false"]})
        request.fulfill(json={**EMPTY_RESULT, "status": "Quoted pick", "top_pick": PICK,
                              "runner_ups": [PICK]})
        expect(self.page.get_by_role("heading", name="Top Pick")).to_be_focused()
        expect(self.page.get_by_role("heading", name="Runners-up")).to_be_visible()
        expect(self.page.get_by_text("WAT (West Africa Time)", exact=False)).to_be_visible()
        label = self.page.locator("#result-target")
        expect(label).to_have_text("Target odds: 1.12")
        expect(self.progress).to_have_text("Results ready.")

        self.target.fill("1.13")
        stale = self.page.locator("#stale-notice")
        expect(stale).to_have_text("Showing results for 1.12 — submit to update.")
        expect(stale).to_be_visible()
        expect(self.progress).not_to_have_text("Results ready.")
        self.target.fill("")
        expect(stale).to_contain_text("Showing results for 1.12")
        self.target.fill("1.120")
        expect(label).to_have_text("Target odds: 1.12")
        expect(stale).to_be_hidden()
        expect(self.progress).to_have_text("Results ready.")
        self.slider.press("ArrowRight")
        expect(stale).to_be_visible()

    def test_retrain_and_request_error_restore_button_focus(self):
        self.retrain.focus()
        self.retrain.press("Enter")
        expect(self.progress).to_contain_text("Retraining the model")
        request, = self.requests
        self.assertEqual(parse_qs(urlsplit(request.request.url).query)["retrain"], ["true"])
        request.fulfill(json=EMPTY_RESULT)
        expect(self.retrain).to_be_focused()
        expect(self.page.get_by_text("No picks for games starting within the next hour matched your target odds.", exact=False)).to_be_visible()
        expect(self.page.locator("#result-target")).to_have_text("Target odds: 1.10")
        self.assertFalse(self.page.locator("#runners").is_visible())

        self.get_pick.focus()
        self.get_pick.press("Enter")
        expect(self.get_pick).to_be_disabled()
        self.requests[-1].fulfill(status=503, json={"error": "Picker unavailable"})
        expect(self.page.get_by_text("Picker unavailable")).to_be_visible()
        expect(self.get_pick).to_be_focused()
        expect(self.page.locator("#results")).to_be_visible()

    def test_response_does_not_steal_focus(self):
        self.get_pick.click()
        expect(self.get_pick).to_be_disabled()
        help_control = self.page.get_by_text("How it works", exact=True)
        help_control.focus()
        self.requests[-1].fulfill(json=EMPTY_RESULT)
        expect(self.get_pick).to_be_enabled()
        expect(self.page.locator("#result-target")).to_have_text("Target odds: 1.10")
        expect(help_control).to_be_focused()
