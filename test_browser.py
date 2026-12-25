import shutil
import unittest
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

from playwright.sync_api import expect, sync_playwright


PAGE_URL = "http://picker.test/"
INDEX = Path(__file__).resolve().parent / "static" / "index.html"
PICK = {
    "league": "basketball/nba", "away": "Away", "home": "Home", "pick": "Home moneyline",
    "market": "moneyline", "side": "home",
    "kickoff_wat": "2026-01-01T15:00:00+01:00", "odds": 1.11, "bookmaker": "Example",
    "p_model": 0.91, "ev": 0.01, "rationale": "Quoted pick",
}


class BrowserTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        playwright = cls.enterClassContext(sync_playwright())
        chromium = playwright.chromium
        executable = chromium.executable_path
        if not Path(executable).is_file():
            executable = shutil.which("google-chrome") or shutil.which("chromium")
        if not executable:
            raise unittest.SkipTest("Install Chromium with python -m playwright install chromium")
        cls.browser = chromium.launch(executable_path=executable)
        cls.addClassCleanup(cls.browser.close)

    def setUp(self):
        self.page = self.browser.new_page()
        self.addCleanup(self.page.close)
        self.pending = []
        self.page.route(PAGE_URL, lambda route: route.fulfill(path=INDEX, content_type="text/html"))
        self.page.route("**/api/pick?*", self.pending.append)
        self.target = self.page.locator("#target")
        self.slider = self.page.get_by_role("slider", name="Target Odds Slider")
        self.submit = self.page.get_by_role("button", name="Get Top Pick")
        self.retrain = self.page.get_by_role("button", name="Retrain Model")
        self.progress = self.page.get_by_role("status")
        self.error = self.page.get_by_role("alert")
        self.results = self.page.locator("#results")
        self.result_target = self.page.locator("#result-target")

    def request(self, odds, retrain="false"):
        with self.page.expect_request("**/api/pick?*") as request:
            yield_action = {"initial": lambda: self.page.goto(PAGE_URL), "true": self.retrain.click}
            yield_action.get(retrain, self.submit.click)()
        self.assertEqual(parse_qs(urlsplit(request.value.url).query),
                         {"target_odds": [odds], "retrain": ["true" if retrain == "true" else "false"]})

    def fulfill(self, top_pick):
        self.pending.pop(0).fulfill(json={
            "status": "Quoted pick" if top_pick else "No qualifying pick",
            "top_pick": top_pick, "runner_ups": [], "model": None,
        })

    def test_initial_pick_and_target_controls(self):
        self.request("1.10", "initial")
        expect(self.progress).to_contain_text("longer if the model needs retraining.")
        expect(self.results).to_be_hidden()
        for control in (self.target, self.slider, self.submit, self.retrain):
            expect(control).to_be_disabled()
        self.fulfill(PICK)
        expect(self.progress).to_have_text("Results ready.")
        expect(self.result_target).to_have_text("Target odds: 1.10")
        expect(self.results.get_by_role("heading", name="Away at Home")).to_be_visible()

        self.target.fill("2.00")
        expect(self.slider).to_have_value("2")
        expect(self.progress).to_contain_text("Showing previous results")
        self.slider.press("ArrowRight")
        expect(self.target).to_have_value("2.01")
        self.slider.press("Home")
        expect(self.target).to_have_value("1.06")
        self.slider.press("End")
        expect(self.target).to_have_value("10.00")
        for invalid in ("", "99999", "1.061"):
            with self.subTest(invalid=invalid):
                self.target.fill(invalid)
                self.submit.click()
                self.assertFalse(self.target.evaluate("target => target.validity.valid"))
                self.assertFalse(self.pending)
                expect(self.slider).to_have_value("10")
                expect(self.progress).to_contain_text("Showing previous results")

        self.target.fill("1.10")
        expect(self.progress).to_have_text("Results ready.")
        self.target.fill("2.00")
        self.request("2.00")
        expect(self.progress).to_have_text("Updating your pick…")
        expect(self.results).to_have_attribute("aria-busy", "true")
        expect(self.result_target).to_have_text("Target odds: 1.10")
        self.fulfill(None)
        expect(self.progress).to_have_text("No qualifying picks found.")
        expect(self.result_target).to_have_text("Target odds: 2.00")
        expect(self.results.get_by_text("No picks met these odds.", exact=False)).to_be_visible()

    def test_errors_allow_retry_and_keep_previous_results(self):
        self.request("1.10", "initial")
        self.pending.pop(0).abort()
        expect(self.error).to_have_text("Could not load picks. Please try again.")
        expect(self.results).to_be_hidden()
        expect(self.submit).to_be_enabled()
        self.request("1.10")
        expect(self.error).to_be_hidden()
        self.fulfill(PICK)
        expect(self.progress).to_have_text("Results ready.")

        self.target.fill("2.00")
        self.request("2.00", "true")
        expect(self.progress).to_have_text("Retraining the model on the last 30 days of results… This can take 30 seconds or longer.")
        self.pending.pop(0).fulfill(status=503, json={"error": "No ESPN scoreboard request succeeded"})
        expect(self.error).to_have_text("No ESPN scoreboard request succeeded")
        expect(self.progress).to_contain_text("Showing previous results")
        expect(self.result_target).to_have_text("Target odds: 1.10")
        for control in (self.target, self.slider, self.submit, self.retrain):
            expect(control).to_be_enabled()
