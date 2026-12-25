import json
import math
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from urllib.error import HTTPError
from urllib.parse import urlencode
from urllib.request import Request, urlopen


ESPN = "https://site.api.espn.com/apis/site/v2/sports"
ODDS_API = "https://api.the-odds-api.com/v4/sports"
PICK_WINDOW = timedelta(hours=1)
LEAGUES = {
    "basketball/nba": "basketball_nba",
    "football/nfl": "americanfootball_nfl",
    "hockey/nhl": "icehockey_nhl",
    "baseball/mlb": "baseball_mlb",
    "basketball/mens-college-basketball": "basketball_ncaab",
    "football/college-football": "americanfootball_ncaaf",
    "soccer/eng.1": "soccer_epl",
    "soccer/esp.1": "soccer_spain_la_liga",
    "soccer/ita.1": "soccer_italy_serie_a",
    "soccer/ger.1": "soccer_germany_bundesliga",
    "soccer/fra.1": "soccer_france_ligue_one",
    "soccer/uefa.champions": "soccer_uefa_champs_league",
    "soccer/usa.1": "soccer_usa_mls",
}
MARKETS = {
    "moneyline": ("home", "away"),
    "spread": ("home", "away"),
    "total": ("over", "under"),
}


def fetch(url, **params):
    url += "?" + urlencode(params)
    try:
        request = Request(url, headers={"User-Agent": "Mozilla/5.0", "Accept": "application/json"})
        with urlopen(request, timeout=8) as response:
            return json.load(response)
    except HTTPError as exc:
        return None, f"HTTP {exc.code} {exc.reason}"
    except (OSError, ValueError) as exc:
        return None, f"{type(exc).__name__}: no usable response"


def american_decimal(value):
    try:
        if str(value).upper() in {"EVEN", "EVS"}:
            return 2.0
        odds = float(value)
        if not math.isfinite(odds) or abs(odds) < 100:
            return None
        return 1 + (odds / 100 if odds > 0 else 100 / -odds)
    except (TypeError, ValueError):
        return None


def point(value):
    try:
        line = float(str(value).lstrip("oOuU"))
        return line if math.isfinite(line) and (2 * line).is_integer() else None
    except (TypeError, ValueError):
        return None


def devig(prices):
    inverse = {side: 1 / price for side, price in prices.items()}
    total = sum(inverse.values())
    return {side: probability / total for side, probability in inverse.items()}


def market(kind, prices, lines, league, book, source):
    sides = MARKETS[kind] + (("draw",) if kind == "moneyline" and league.startswith("soccer/") else ())
    if not all(prices.get(side, 0) > 1 and math.isfinite(prices[side]) for side in sides):
        return None
    if kind != "moneyline":
        a, b = (lines.get(side) for side in sides)
        if a is None or b is None or a != (-b if kind == "spread" else b):
            return None
    return {"market": kind, "book": book, "source": source,
            "prices": {side: prices[side] for side in sides}, "lines": lines}


def espn_markets(offers, league):
    for offer in filter(None, offers or []):
        book = offer.get("provider", {}).get("name") or "ESPN sportsbook"
        for field, kind in (("moneyline", "moneyline"), ("pointSpread", "spread"), ("total", "total")):
            prices, lines = {}, {}
            for side, info in (offer.get(field) or {}).items():
                if not isinstance(info, dict):
                    continue
                quote = info.get("close") or {}
                price = american_decimal(quote.get("odds"))
                if price:
                    prices[side] = price
                lines[side] = point(quote.get("line"))
            normalized = market(kind, prices, lines, league, book, "ESPN")
            if normalized:
                yield normalized


def parse_time(value):
    return datetime.fromisoformat(value.replace("Z", "+00:00"))


def espn_event(raw, league):
    try:
        competition = raw["competitions"][0]
        status = competition["status"]["type"]
        if competition.get("timeValid") is False or status.get("name") in {
            "STATUS_POSTPONED", "STATUS_CANCELED", "STATUS_SUSPENDED", "STATUS_DELAYED",
        }:
            return None
        teams = {t["homeAway"]: t for t in competition["competitors"]}
        start = parse_time(competition.get("date") or raw["date"])
        state = status["state"]
        if state == "post" and not status.get("completed"):
            return None
        home, away = teams["home"], teams["away"]
        return {
            "id": raw["id"], "league": league, "start": start.isoformat(), "state": state,
            "home": home["team"]["displayName"], "away": away["team"]["displayName"],
            "home_id": home["team"]["id"], "away_id": away["team"]["id"],
            "scores": [float(t["score"]) for t in (home, away)] if state == "post" else None,
            "markets": list(espn_markets(competition.get("odds"), league)) if state != "in" else [],
        }
    except (KeyError, TypeError, ValueError, IndexError):
        return None


def scoreboard(job):
    league, day = job
    data = fetch(f"{ESPN}/{league}/scoreboard", dates=day, limit=500)
    if isinstance(data, tuple):
        return job, None
    games = [espn_event(raw, league) for raw in data.get("events", [])]
    return job, list(filter(None, games))


def fetch_scores(entries, now):
    event_days = {}
    today = now.astimezone(timezone.utc).date()
    for entry in entries:
        league, event_id = entry.get("league"), entry.get("event_id")
        if league not in LEAGUES or not event_id:
            continue
        try:
            start = parse_time(entry.get("kickoff_wat") or entry["picked_at"])
            if start > now:
                continue
            day = start.astimezone(timezone.utc).date()
        except (KeyError, ValueError, TypeError, AttributeError):
            continue
        event_days.setdefault((league, str(event_id)), set()).add(day)
    if not event_days:
        return {}
    results = {}
    boards = {}
    with ThreadPoolExecutor(max_workers=12) as pool:
        # ESPN can list late-night games on the previous US calendar day.
        for offset in (0, -1, 1):
            jobs = {}
            for (league, event_id), days in event_days.items():
                if f"{league}:{event_id}" in results:
                    continue
                for day in days:
                    date = day + timedelta(days=offset)
                    if date <= today:
                        jobs.setdefault((league, date.strftime("%Y%m%d")), set()).add(event_id)
            boards.update(pool.map(scoreboard, (job for job in jobs if job not in boards)))
            for job, event_ids in jobs.items():
                for game in boards[job] or []:
                    if game["state"] == "post" and str(game["id"]) in event_ids:
                        results[f'{job[0]}:{game["id"]}'] = game
    return results


def completed_odds(game):
    if game["markets"]:
        return game
    data = fetch(f'{ESPN}/{game["league"]}/summary', event=game["id"])
    if isinstance(data, tuple):
        return None
    offers = data.get("pickcenter") or data.get("odds")
    return {**game, "markets": list(espn_markets(offers, game["league"]))}


def refresh_training_data(cache, now):
    today = now.date()
    start = today - timedelta(days=29)
    days = [(start + timedelta(days=i)).strftime("%Y%m%d") for i in range(30)]
    boards = {k: v for k, v in cache.get("boards", {}).items() if k.rsplit(":", 1)[-1] in days}
    jobs = [(league, day) for league in LEAGUES for day in days
            if f"{league}:{day}" not in boards or day in days[-2:]]
    with ThreadPoolExecutor(max_workers=12) as pool:
        for (league, day), games in pool.map(scoreboard, jobs):
            if games is not None:
                boards[f"{league}:{day}"] = [g for g in games if g["state"] == "post"]
        games = {f'{g["league"]}:{g["id"]}': g for batch in boards.values() for g in batch}
        odds = {k: v for k, v in cache.get("odds", {}).items() if k in games}
        missing = [g for k, g in games.items() if k not in odds]
        for game in pool.map(completed_odds, missing):
            if game is not None:
                odds[f'{game["league"]}:{game["id"]}'] = game["markets"]
    return {"boards": boards, "odds": odds}, [
        {**game, "markets": odds.get(key, [])} for key, game in games.items()
    ]


def odds_api_markets(raw, league, *, live_since=None, now=None):
    sides = {raw["home_team"]: "home", raw["away_team"]: "away",
             "Draw": "draw", "Over": "over", "Under": "under"}
    for book in raw.get("bookmakers", []):
        for offer in book.get("markets", []):
            kind = {"h2h": "moneyline", "spreads": "spread", "totals": "total"}.get(offer["key"])
            if not kind:
                continue
            if live_since:
                try:
                    updated = parse_time(offer.get("last_update") or book["last_update"])
                except (KeyError, TypeError, ValueError):
                    continue
                if not max(live_since, now - timedelta(minutes=15)) < updated <= now:
                    continue
            prices = {sides[o["name"]]: o["price"] for o in offer["outcomes"] if o["name"] in sides}
            lines = {sides[o["name"]]: point(o.get("point")) for o in offer["outcomes"] if o["name"] in sides}
            normalized = market(kind, prices, lines, league, book["title"], "The Odds API")
            if normalized:
                yield normalized


def fetch_live(now, odds_key):
    deadline = now + PICK_WINDOW
    days = {day.strftime("%Y%m%d") for day in (now - timedelta(hours=6), now, deadline)}
    with ThreadPoolExecutor(max_workers=12) as pool:
        boards = list(pool.map(scoreboard, [(league, day) for league in LEAGUES for day in sorted(days)]))
        jobs = [(league, games) for league in LEAGUES if (games := {
            g["id"]: g for (key, _), batch in boards if key == league for g in (batch or [])
            if g["state"] == "pre" and now <= parse_time(g["start"]) <= deadline
        })]

        def supplement(job):
            league, games = job
            if not odds_key:
                return
            data = fetch(f"{ODDS_API}/{LEAGUES[league]}/odds", apiKey=odds_key, regions="us",
                         markets="h2h,spreads,totals", oddsFormat="decimal")
            if not isinstance(data, list):
                return
            index = {(g["home"].casefold(), g["away"].casefold()): g for g in games.values()}
            for event in data:
                match = index.get((event["home_team"].casefold(), event["away_team"].casefold()))
                if match and abs(parse_time(event["commence_time"]) - parse_time(match["start"])) <= timedelta(minutes=30):
                    match["markets"].extend(odds_api_markets(event, league))

        list(pool.map(supplement, jobs))
    return [g for _, games in jobs for g in games.values()], sum(batch is not None for _, batch in boards)
