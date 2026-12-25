import math
import re
import shutil
import unicodedata
from contextlib import contextmanager
from itertools import islice
from urllib.parse import urlencode, urlsplit

from feeds import parse_time


ORIGIN = "https://www.sportybet.com"
CDP = "http://localhost:29229"
SPORTS = {
    "soccer": (1, "1,18,10,29,11,26,36,14,60100"),
    "basketball": (2, "219,18,223,1,14,11"),
    "baseball": (3, "1,258"),
    "hockey": (4, "1,18,219,258"),
    "football": (16, "219,18,223,1"),
}
MARKETS = {
    "1X2": "moneyline",
    "Winner (incl. overtime)": "moneyline",
    "Winner (incl. OT and pen.)": "moneyline",
    "Moneyline": "moneyline",
    "Double Chance": "double chance",
    "Handicap": "spread",
    "Handicap (incl. overtime)": "spread",
    "Handicap 2 (incl. OT and pen.)": "spread",
    "Over/Under": "total",
    "Over/Under (incl. overtime)": "total",
    "Total (OT and P)": "total",
    "Total": "total",
}
MATCH_ID = re.compile(r"sr:(?:match|simple_match):[0-9]+")
BOOKING_CODE = re.compile(r"[A-Z0-9]{4,12}")


class SportyBetUnavailable(Exception):
    pass


def team_key(name):
    name = unicodedata.normalize("NFKD", name.casefold())
    name = "".join(char for char in name if not unicodedata.combining(char))
    return " ".join(word for word in re.findall(r"[a-z0-9]+", name) if word not in {"fc", "afc"})


def event_matches(event, pick):
    if not MATCH_ID.fullmatch(event.get("eventId", "")):
        return False
    return (
        team_key(event["homeTeamName"]) == team_key(pick["home"])
        and team_key(event["awayTeamName"]) == team_key(pick["away"])
        and abs(event["estimateStartTime"] / 1000 - parse_time(pick["kickoff_wat"]).timestamp()) <= 45 * 60
    )


def selection_label(outcome, event):
    return re.sub(r"\b(?:Home|Away)\b", lambda match: event[match.group().lower() + "TeamName"], outcome)


def odds_in_band(value, target):
    try:
        odds = float(value)
    except (TypeError, ValueError):
        return None
    if math.isfinite(odds) and target - .05 - 1e-9 <= odds <= target + .15 + 1e-9:
        return odds
    return None


def quotes(event, pick, target):
    ranked = []
    if event.get("banned"):
        return ranked
    preferred = "spread" if pick["market"] == "alternate spread" else pick["market"]
    for market in event.get("markets", []):
        kind = MARKETS.get(market.get("name"))
        if not kind or market.get("status") != 0 or market.get("banned") or not market.get("desc"):
            continue
        for outcome in market.get("outcomes", []):
            odds = odds_in_band(outcome.get("odds"), target)
            if odds is None or outcome.get("isActive") != 1 or not outcome.get("desc"):
                continue
            selection = {"eventId": event["eventId"], "marketId": market["id"],
                         "specifier": market.get("specifier") or "", "outcomeId": outcome["id"]}
            rank = (round(abs(odds - target), 6), kind != preferred, kind, market["desc"], outcome["desc"])
            ranked.append((rank, selection))
    return [selection for _, selection in sorted(ranked, key=lambda item: item[0])]


def confirmed_booking(data, selection, target):
    code = data.get("shareCode")
    if (not isinstance(code, str) or not BOOKING_CODE.fullmatch(code)
            or data.get("userId") != "" or data.get("unavailableOutcomes")):
        return None
    ticket = data.get("ticket") or {}
    selected = ticket.get("selections", [])
    if len(selected) != 1 or any(selected[0].get(key, "") != val for key, val in selection.items()):
        return None
    for event in data.get("outcomes", []):
        if event.get("eventId") != selection["eventId"]:
            continue
        for market in event.get("markets", []):
            if market.get("id") != selection["marketId"] or (market.get("specifier") or "") != selection["specifier"]:
                continue
            for outcome in market.get("outcomes", []):
                odds = odds_in_band(outcome.get("odds"), target)
                if outcome.get("id") != selection["outcomeId"] or outcome.get("isActive") != 1 or odds is None:
                    continue
                return {"code": code, "event_id": selection["eventId"], "market": market["desc"],
                        "selection": selection_label(outcome["desc"], event), "odds": odds,
                        "home": event["homeTeamName"], "away": event["awayTeamName"]}
    return None


@contextmanager
def guest_page(playwright):
    from playwright.sync_api import Error

    with playwright() as driver:
        try:
            browser = driver.chromium.connect_over_cdp(CDP, timeout=3000)
            launched = False
        except Error:
            executable = next((path for name in ("google-chrome", "chromium", "chromium-browser")
                               if (path := shutil.which(name))), None)
            browser = driver.chromium.launch(executable_path=executable, timeout=10000)
            launched = True
        try:
            context = browser.new_context()
            try:
                page = context.new_page()
                page.add_init_script("window.sportyBrowserFetch = window.fetch.bind(window)")
                response = page.goto(f"{ORIGIN}/ng/", wait_until="domcontentloaded", timeout=10000)
                if response is None or response.status != 200:
                    status = f"HTTP {response.status}" if response else "no response"
                    raise SportyBetUnavailable(f"SportyBet Nigeria page returned {status}")
                if urlsplit(page.url).netloc != urlsplit(ORIGIN).netloc or not page.url.startswith(f"{ORIGIN}/ng/"):
                    raise SportyBetUnavailable("SportyBet Nigeria redirected away from its booking site")
                yield page
            finally:
                context.close()
        finally:
            if launched:
                browser.close()


def browser_request(page, route, params=None, selection=None):
    url = f"/api/ng/{route}"
    if params:
        url += "?" + urlencode(params)
    reply = page.evaluate(
        """async ({url, selection, origin}) => {
            if (location.origin !== origin) return {status: 0};
            const signal = AbortSignal.timeout(6000);
            const opts = selection
                ? {method: "POST", credentials: "omit", redirect: "error", signal, headers: {"Content-Type": "application/json"},
                   body: JSON.stringify({selections: [selection]})}
                : {signal, cache: "no-store"};
            const response = await window.sportyBrowserFetch(url, opts);
            let body = null;
            try { body = await response.json(); } catch {}
            return {status: response.status, body};
        }""",
        {"url": url, "selection": selection, "origin": ORIGIN},
    )
    body = reply.get("body")
    if selection and (reply["status"] in (409, 422)
                      or reply["status"] == 200 and isinstance(body, dict) and body.get("bizCode") != 10000):
        return {}
    if reply["status"] != 200:
        raise SportyBetUnavailable(f"SportyBet Nigeria API returned HTTP {reply['status']}")
    if not isinstance(body, dict) or body.get("bizCode") != 10000:
        raise SportyBetUnavailable("SportyBet Nigeria API did not accept the request")
    return body.get("data") or {}


def matching_picks(picks):
    seen = set()
    for index, pick in enumerate(picks):
        sport = pick["league"].partition("/")[0]
        identity = (sport, pick["home"], pick["away"], pick["kickoff_wat"])
        if sport in SPORTS and identity not in seen:
            seen.add(identity)
            yield index, sport, pick


def lookup_events(page, sport, candidates):
    sport_id, market_ids = SPORTS[sport]
    found = {}
    page_size = 100
    for number in range(1, 11):
        board = browser_request(page, "factsCenter/pcUpcomingEvents", {
            "sportId": f"sr:sport:{sport_id}", "marketId": market_ids,
            "pageSize": page_size, "pageNum": number, "option": 1,
        })
        for group in board.get("tournaments", []):
            for event in group.get("events", []):
                for index, pick in candidates:
                    if index not in found and event_matches(event, pick):
                        found[index] = event["eventId"]
        if len(found) == len(candidates) or number * page_size >= (board.get("totalNum") or 0):
            break
    return found


def book_candidate(page, candidates, target):
    events_by_sport = {}
    for index, sport, pick in candidates:
        if sport not in events_by_sport:
            events_by_sport[sport] = lookup_events(page, sport, [
                (i, p) for i, league_sport, p in candidates if league_sport == sport
            ])
        event_id = events_by_sport[sport].get(index)
        if not event_id:
            continue
        event = browser_request(page, "factsCenter/event", {"eventId": event_id, "productId": 3})
        if not event_matches(event, pick):
            continue
        for selection in islice(quotes(event, pick, target), 2):
            data = browser_request(page, "orders/share", selection=selection)
            if booking := confirmed_booking(data, selection, target):
                return {**booking, "candidate_index": index}
    return None


def book_sportybet(picks, target):
    candidates = list(islice(matching_picks(picks), 8))
    if not candidates:
        return None, "No qualifying picker match to look up"
    try:
        from playwright.sync_api import Error, sync_playwright
    except ImportError:
        return None, "Browser booking unavailable: install Playwright"
    try:
        with guest_page(sync_playwright) as page:
            booking = book_candidate(page, candidates, target)
    except SportyBetUnavailable as exc:
        return None, str(exc)
    except (Error, OSError, TypeError, ValueError, KeyError):
        return None, "SportyBet browser booking unavailable"
    if not booking:
        return None, "No matching SportyBet quote in range could be booked"
    return booking, None
