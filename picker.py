import argparse
import fcntl
import json
import math
import os
import pickle
import sys
from bisect import bisect_left
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path
from tempfile import NamedTemporaryFile
from zoneinfo import ZoneInfo

import sklearn
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss
from sklearn.pipeline import make_pipeline

from feeds import devig, fetch_live, parse_time, refresh_training_data
from sportybet import book_sportybet


WAT = ZoneInfo("Africa/Lagos")
HISTORY_WINDOW = timedelta(hours=24)
HISTORY_RETENTION = timedelta(days=30)
HISTORY_LIMIT = 12
HISTORY_FIELDS = ("key", "league", "home", "away", "pick", "odds", "fair_odds")
VERSION = 1
SCALES = {"basketball": 8, "football": 8, "hockey": 1.3, "baseball": 2, "soccer": 0.9}


def logit(p):
    return math.log(p / (1 - p))


def sigmoid(x):
    return 1 / (1 + math.exp(-x))


def read_json(path, default):
    try:
        return json.loads(path.read_text())
    except (FileNotFoundError, ValueError):
        return default


def save(path, data, serializer=json.dumps):
    encoded = serializer(data)
    if isinstance(encoded, str):
        encoded = encoded.encode()
    with NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        try:
            tmp.write(encoded)
            tmp.close()
            Path(tmp.name).replace(path)
        finally:
            Path(tmp.name).unlink(missing_ok=True)


def load_pick_history(state, now):
    entries = read_json(state / "pick_history.json", [])
    if not isinstance(entries, list):
        return []
    history = []
    for entry in entries:
        if not isinstance(entry, dict) or not isinstance(entry.get("key"), str):
            continue
        try:
            if now - parse_time(entry["picked_at"]) < HISTORY_RETENTION:
                history.append(entry)
        except (KeyError, TypeError, ValueError, AttributeError):
            continue
    return history


def recent_pick_history(state, now):
    picks = (entry for entry in load_pick_history(state, now)
             if all(field in entry for field in HISTORY_FIELDS))
    return sorted(picks, key=lambda entry: parse_time(entry["picked_at"]), reverse=True)[:HISTORY_LIMIT]


def build_form(games):
    results = defaultdict(list)
    for game in sorted(games, key=lambda g: g["start"]):
        home, away = game["scores"]
        for side, diff in (("home", home - away), ("away", away - home)):
            results[game["league"], game[f"{side}_id"]].append((game["start"], diff))
    return results


def form(game, side, results):
    games = results.get((game["league"], game[f"{side}_id"]), [])
    cutoff = (parse_time(game["start"]) - timedelta(hours=5)).isoformat()
    past = games[:bisect_left(games, (cutoff, -math.inf))]
    n = len(past) + 4
    return ((2 + sum(1 if d > 0 else 0.5 if d == 0 else 0 for _, d in past)) / n,
            sum(d for _, d in past) / n)


def options(game, results, derived):
    sport = game["league"].split("/")[0]
    scale = SCALES[sport]
    home_win, home_diff = form(game, "home", results)
    away_win, away_diff = form(game, "away", results)

    def option(offer, kind, side, p, line=None, price=None, base=None):
        sign = 1 if side == "home" else -1 if side == "away" else 0
        features = {
            "implied_logit": logit(p), "home_away": sign, "strength": (home_win - away_win) * sign,
            "differential": (home_diff - away_diff) * sign / scale,
            "average_win_rate": (home_win + away_win) / 2,
            "sport": sport, "league": game["league"], "market": kind,
        }
        if sport == "soccer" and kind in {"moneyline", "double chance"}:
            features["outcome"] = "draw" if side == "draw" else "team"
        return {"market": kind, "side": side, "line": line, "odds": price,
                "quote_type": "bookmaker" if price is not None else "derived",
                "bookmaker": offer["book"] if price is not None else None,
                "source": offer["source"], "basis": base, "features": features, "market_probability": p}

    for offer in game["markets"]:
        kind = offer["market"]
        fair = devig(offer["prices"])
        for side, probability in fair.items():
            line = offer["lines"].get(side)
            yield option(offer, kind, side, probability, line, offer["prices"][side])
            if not derived:
                continue
            if sport == "soccer" and kind == "moneyline" and side in ("home", "away"):
                yield option(offer, "double chance", side, probability + fair["draw"], base=offer["book"])
            if sport != "soccer" and kind == "spread":
                for shift in (1.5, 2, 2.5, 3):
                    alternate = math.floor(line + scale * shift) + 0.5
                    if alternate > line:
                        p = sigmoid(logit(probability) + (alternate - line) / scale)
                        yield option(offer, "alternate spread", side, p, alternate, base=offer["book"])


def settled_win(game, candidate):
    home, away = game["scores"]
    side, kind, line = (candidate[k] for k in ("side", "market", "line"))
    margin = (home - away) * (-1 if side == "away" else 1)
    if kind == "moneyline":
        return int(margin == 0 if side == "draw" else margin > 0)
    if kind == "double chance":
        return int(margin >= 0)
    if kind in {"spread", "alternate spread"}:
        return int(margin + line > 0)
    return int(home + away > line if side == "over" else home + away < line)


def fit_model(games, now):
    results = build_form(games)
    dated = defaultdict(list)
    for game in games:
        distinct = {}
        for offer in game["markets"]:
            distinct.setdefault(offer["market"], offer)
        for candidate in options({**game, "markets": distinct.values()}, results, True):
            dated[game["start"][:10]].append((candidate["features"], settled_win(game, candidate)))
    days = sorted(dated)
    if len(days) < 8:
        raise ValueError("Not enough days with historical closing prices")
    train_end, calibration_end = int(len(days) * .7), int(len(days) * .85)

    def rows(part):
        return list(zip(*(row for day in part for row in dated[day])))

    x, y = rows(days[:train_end])
    cx, cy = rows(days[train_end:calibration_end])
    tx, ty = rows(days[calibration_end:])
    if len(x) < 100 or len(cx) < 30 or len(set(y)) != 2 or len(set(cy)) != 2:
        raise ValueError("Not enough settled historical markets to train and calibrate")
    estimator = make_pipeline(DictVectorizer(), LogisticRegression(max_iter=500))
    estimator.fit(x, y)
    calibration = LogisticRegression().fit(estimator.decision_function(cx).reshape(-1, 1), cy)
    test_prob = calibration.predict_proba(estimator.decision_function(tx).reshape(-1, 1))[:, 1]
    metadata = {
        "model": "Logistic regression with chronological sigmoid calibration",
        "version": VERSION, "sklearn": sklearn.__version__, "trained_at": now.isoformat(),
        "training_rows": len(x), "calibration_rows": len(cx), "test_rows": len(tx),
        "heldout_brier": round(brier_score_loss(ty, test_prob), 4),
        "source": "ESPN results and sportsbook closing prices",
        "markets": sorted({features["market"] for features in x}),
    }
    return {"estimators": (estimator, calibration), "metadata": metadata}


def get_model(state, now, retrain):
    model_path = state / "model.pkl"
    meta_path = state / "model_meta.json"
    cache_path = state / "training_data.json"
    cache = read_json(cache_path, {})
    existing = None
    if model_path.exists():
        try:
            if model_path.stat().st_uid == os.getuid() and model_path.stat().st_mode & 0o022 == 0:
                with model_path.open("rb") as stream:
                    loaded = pickle.load(stream)
                meta = loaded["metadata"]
                if meta["version"] == VERSION and meta["sklearn"] == sklearn.__version__:
                    existing = loaded
        except (OSError, ValueError, AttributeError, ImportError, EOFError, KeyError, pickle.UnpicklingError):
            pass
    age = now - parse_time(existing["metadata"]["trained_at"]) if existing else timedelta.max
    if not retrain and age < timedelta(hours=24) and cache:
        if read_json(meta_path, None) != existing["metadata"]:
            save(meta_path, existing["metadata"])
        return existing, cached_games(cache)
    cache, games = refresh_training_data(cache, now)
    save(cache_path, cache)
    try:
        model = fit_model(games, now)
    except ValueError:
        if retrain or not existing or age > timedelta(hours=72):
            raise
        return {**existing, "metadata": {**existing["metadata"], "stale": True}}, games
    save(model_path, model, pickle.dumps)
    save(meta_path, model["metadata"])
    return model, games


def cached_games(cache):
    games = {f'{g["league"]}:{g["id"]}': g for batch in cache["boards"].values() for g in batch}
    return [{**g, "markets": cache["odds"].get(key, [])} for key, g in games.items()]


def label(game, candidate):
    side, kind, line = (candidate[k] for k in ("side", "market", "line"))
    if side == "draw":
        return "Draw (moneyline)"
    if kind == "total":
        return f"{side.title()} {line:g} total"
    if kind == "double chance":
        return f'{game[side]} or draw (double chance)'
    if kind == "moneyline":
        return f'{game[side]} moneyline'
    return f'{game[side]} {line:+g} ({kind})'


def rank(games, past, model, history, now, target):
    results = build_form(past)
    start_hour = now.astimezone(WAT).replace(minute=0, second=0, microsecond=0)
    end_hour = start_hour + timedelta(hours=1)
    lo, hi = target - .05, target + .10
    candidates = []
    for game in games:
        start = parse_time(game["start"])
        for candidate in options(game, results, game["state"] != "in"):
            if candidate["market"] not in model["metadata"]["markets"]:
                continue
            price = candidate["odds"]
            if price is not None and not (lo - 1e-9 <= price <= hi + 1e-9):
                continue
            candidates.append((game, start, candidate))
    if not candidates:
        return []

    estimator, calibration = model["estimators"]
    logits = estimator.decision_function([c["features"] for _, _, c in candidates])
    probabilities = calibration.predict_proba(logits.reshape(-1, 1))[:, 1]
    seen = {p["key"] for p in history if now - parse_time(p["picked_at"]) < HISTORY_WINDOW}
    best = {}
    for (game, start, option), probability in zip(candidates, probabilities):
        p = float(probability)
        price = option["odds"]
        fair = 1 / p if p else math.inf
        if price is None and not lo <= fair <= hi:
            continue
        key = f'{game["league"]}:{game["id"]}:{option["market"]}:{option["side"]}:{option["line"]}'
        ev = p * price - 1 if price is not None else None
        timing = max(0, (start - now).total_seconds()) / 3600
        score = p + .35 * (ev or 0) - 1.4 * abs((price or fair) - target) - .006 * timing
        priority = 0 if price is None else 2 if option["market"] == "moneyline" else 1
        order = (key not in seen, priority, now <= start < end_hour, score, -timing, key)
        pick = {k: v for k, v in option.items() if k != "features"}
        if price is None:
            reason = "No bookmaker price was found for this bet, so its odds are a model estimate."
        elif game["state"] == "in":
            reason = "This game is in progress, but the model only uses information from before the start."
        else:
            reason = "Ranked using the bookmaker price, win probability, expected value and start time."
        if price is not None and option["line"] is not None and option["line"].is_integer():
            reason += " If the result lands exactly on the line, the bet is usually refunded; expected value counts that as not winning."
        pick.update(key=key, league=game["league"], home=game["home"], away=game["away"],
                    kickoff_wat=start.astimezone(WAT).isoformat(), pick=label(game, option),
                    p_model=p, ev=ev, fair_odds=fair, repeated=key in seen,
                    event_state=game["state"], rationale=reason)
        if key not in best or order > best[key][0]:
            best[key] = order, pick
    return [pick for _, pick in sorted(best.values(), key=lambda pair: pair[0], reverse=True)]


def render(result):
    pick = result["top_pick"]
    booking = result["sportybet"]
    code = result["sportybet_code_reason"]
    if booking:
        code = (f'{result["sportybet_code"]} | {booking["selection"]} | '
                f'{booking["market"]} | {booking["odds"]:.2f} decimal')
    if not pick:
        return f'{result["status"]}\nSportyBet code: {code}'
    kickoff = parse_time(pick["kickoff_wat"]).strftime("%a %d %b, %H:%M WAT")
    if pick["odds"] is None:
        price = f'{pick["fair_odds"]:.2f} model fair odds (not a quote)'
        ev = "unavailable"
    else:
        price = f'{pick["odds"]:.2f} decimal ({pick["bookmaker"]})'
        ev = f'{pick["ev"]:+.1%}'
    return "\n".join([
        f'{pick["league"]} | {pick["away"]} @ {pick["home"]} | {kickoff}',
        f'ML pick: {pick["pick"]} | {price}',
        f'ML win probability {pick["p_model"]:.1%} | EV {ev}',
        pick["rationale"],
        f'SportyBet code: {code}',
    ])


def run(args, state, now):
    result = {"top_pick": None, "runner_ups": [], "model": None, "sportybet_code": None,
              "sportybet": None, "sportybet_code_reason": "No qualifying picker match to look up",
              "status": "No qualifying pick"}
    games, reachable = fetch_live(now, os.getenv("THE_ODDS_API_KEY"))
    if not reachable:
        raise ValueError("No ESPN scoreboard request succeeded")
    model, past = get_model(state, now, args.retrain)
    result["model"] = model["metadata"]
    history = load_pick_history(state, now)
    picks = rank(games, past, model, history, now, args.target_odds)
    if args.no_sportybet:
        result["sportybet_code_reason"] = "Disabled (--no-sportybet)"
    elif picks:
        booking, reason = book_sportybet(picks, args.target_odds)
        result["sportybet_code_reason"] = reason
        if booking is not None:
            picks.insert(0, picks.pop(booking["candidate_index"]))
            result.update(sportybet_code=booking["code"],
                          sportybet={key: val for key, val in booking.items() if key != "candidate_index"})
    if picks:
        result.update(top_pick=picks[0], runner_ups=picks[1:4],
                      status=("SportyBet booking available" if result["sportybet_code"]
                              else "Quoted pick" if picks[0]["odds"] else "Derived projection only"))
        history.append({**{field: picks[0][field] for field in HISTORY_FIELDS},
                        "picked_at": now.isoformat()})
        save(state / "pick_history.json", history)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description="Rank near-target sportsbook quotes and fair-odds projections.")
    parser.add_argument("--json", action="store_true", help="emit JSON instead of the text summary")
    parser.add_argument("--retrain", action="store_true", help="refresh and retrain now")
    parser.add_argument("--target-odds", type=float, default=1.10)
    parser.add_argument("--no-sportybet", action="store_true", help="skip browser booking")
    args = parser.parse_args(argv)
    if not math.isfinite(args.target_odds) or args.target_odds <= 1.05:
        parser.error("--target-odds must be finite and greater than 1.05")
    state = Path(os.getenv("SPORTS_PICKER_STATE_DIR") or Path(__file__).resolve().parent)
    try:
        state.mkdir(parents=True, exist_ok=True)
        with (state / ".picker.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            result = run(args, state, datetime.now(timezone.utc))
    except (OSError, ValueError) as exc:
        if args.json:
            print(json.dumps({"status": "error", "error": str(exc), "top_pick": None,
                              "runner_ups": [], "model": None, "sportybet_code": None, "sportybet": None,
                              "sportybet_code_reason": "No pick available"}))
        else:
            print(f"Picker unavailable: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(result, allow_nan=False) if args.json else render(result))
    return 0


if __name__ == "__main__":
    sys.exit(main())
