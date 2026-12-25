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

from feeds import PICK_WINDOW, devig, fetch_live, fetch_scores, parse_time, refresh_training_data
from sportybet import book_sportybet


WAT = ZoneInfo("Africa/Lagos")
HISTORY_WINDOW = timedelta(hours=24)
HISTORY_RETENTION = timedelta(days=30)
HISTORY_LIMIT = 12
HISTORY_DISPLAY_FIELDS = ("key", "league", "home", "away", "pick", "odds", "fair_odds")
HISTORY_FIELDS = (*HISTORY_DISPLAY_FIELDS, "kickoff_wat", "market", "side", "line", "event_id")
PENDING_RESULT = {"result": "pending", "score": None, "settled_at": None}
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


def normalize_history_entry(entry):
    entry = {**PENDING_RESULT, **entry}
    if entry["result"] not in ("won", "lost", "push", "pending"):
        entry.update(PENDING_RESULT)
    parts = entry["key"].split(":")
    if len(parts) == 5:
        league, event_id, market, side, line = parts
        try:
            line = None if line == "None" else float(line)
        except ValueError:
            line = None
        if line is not None and not math.isfinite(line):
            line = None
        for key, value in (("league", league), ("event_id", event_id),
                           ("market", market), ("side", side), ("line", line)):
            entry.setdefault(key, value)
    return entry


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
                history.append(normalize_history_entry(entry))
        except (KeyError, TypeError, ValueError, AttributeError):
            continue
    return history


def recent_pick_history(state, now):
    return recent_history(load_pick_history(state, now))


def recent_history(history):
    picks = (entry for entry in history if all(field in entry for field in HISTORY_DISPLAY_FIELDS))
    return sorted(picks, key=lambda entry: parse_time(entry["picked_at"]), reverse=True)[:HISTORY_LIMIT]


def summarize_history(history):
    record = dict.fromkeys(("won", "lost", "push", "pending"), 0)
    for entry in history:
        record[entry.get("result", "pending")] += 1
    decided = record["won"] + record["lost"]
    return {**record, "settled": decided + record["push"],
            "hit_rate": record["won"] / decided if decided else None}


def final_score(game):
    scores = game.get("scores")
    if (game.get("state") == "post" and isinstance(scores, (list, tuple)) and len(scores) == 2
            and all(isinstance(value, (int, float)) and math.isfinite(value) for value in scores)):
        return scores
    return None


def settle_history(state, now, past=()):
    history = load_pick_history(state, now)
    pending = [entry for entry in history if entry["result"] == "pending"]
    if not pending:
        return history

    cache = read_json(state / "training_data.json", {})
    boards = cache.get("boards", {}) if isinstance(cache, dict) else {}
    games = {f'{game["league"]}:{game["id"]}': game
             for batch in (*boards.values(), past)
             for game in batch if final_score(game) is not None}
    missing = [entry for entry in pending if f'{entry.get("league")}:{entry.get("event_id")}' not in games]
    if missing:
        games.update(fetch_scores(missing, now))

    changed = False
    for entry in pending:
        game = games.get(f'{entry.get("league")}:{entry.get("event_id")}', {})
        scores = final_score(game)
        if scores is None:
            continue
        result = pick_outcome(scores, entry)
        if result == "pending":
            continue
        entry.update(result=result, score={"home": scores[0], "away": scores[1]}, settled_at=now.isoformat())
        if "home" in game and "away" in game:
            for field in ("home", "away"):
                entry.setdefault(field, game[field])
            entry.setdefault("pick", label(game, entry))
        for field in ("odds", "fair_odds"):
            entry.setdefault(field, None)
        changed = True
    if changed:
        save(state / "pick_history.json", history)
    return history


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


def pick_outcome(scores, candidate):
    home, away = scores
    side, kind, line = (candidate.get(k) for k in ("side", "market", "line"))
    margin = (home - away) * (-1 if side == "away" else 1)
    if kind == "moneyline" and side in ("home", "away", "draw"):
        return "won" if (margin == 0 if side == "draw" else margin > 0) else "lost"
    if kind == "double chance" and side in ("home", "away"):
        return "won" if margin >= 0 else "lost"
    if not isinstance(line, (float, int)) or not math.isfinite(line):
        return "pending"
    if kind in ("spread", "alternate spread") and side in ("home", "away"):
        adjusted = margin + line
    elif kind == "total" and side in ("over", "under"):
        adjusted = (home + away - line) * (-1 if side == "under" else 1)
    else:
        return "pending"
    return "won" if adjusted > 0 else "lost" if adjusted < 0 else "push"


def settled_win(game, candidate):
    return int(pick_outcome(game["scores"], candidate) == "won")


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
    deadline = now + PICK_WINDOW
    lo, hi = target - .05, target + .10
    candidates = []
    for game in games:
        start = parse_time(game["start"])
        if game["state"] != "pre" or not now <= start <= deadline:
            continue
        for candidate in options(game, results, True):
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
        timing = (start - now).total_seconds() / 3600
        score = p + .35 * (ev or 0) - 1.4 * abs((price or fair) - target) - .006 * timing
        priority = 0 if price is None else 2 if option["market"] == "moneyline" else 1
        order = (key not in seen, priority, score, -timing, key)
        pick = {k: v for k, v in option.items() if k != "features"}
        if price is None:
            reason = "No bookmaker price was found for this bet, so its odds are a model estimate."
        else:
            reason = "Ranked using the bookmaker price, win probability, expected value and start time."
        if price is not None and option["line"] is not None and option["line"].is_integer():
            reason += " If the result lands exactly on the line, the bet is usually refunded; expected value counts that as not winning."
        pick.update(key=key, event_id=game["id"], league=game["league"], home=game["home"], away=game["away"],
                    kickoff_wat=start.astimezone(WAT).isoformat(), pick=label(game, option),
                    p_model=p, ev=ev, fair_odds=fair, repeated=key in seen,
                    event_state=game["state"], rationale=reason)
        if key not in best or order > best[key][0]:
            best[key] = order, pick
    return [pick for _, pick in sorted(best.values(), key=lambda pair: pair[0], reverse=True)]


def render(result):
    record = result["history_summary"]
    results = []
    if record["settled"] or record["pending"]:
        rate = "—" if record["hit_rate"] is None else f'{record["hit_rate"]:.1%}'
        results.append(f'Hit rate: {rate} | {record["won"]} Won / {record["lost"]} Lost / '
                       f'{record["push"]} Push / {record["pending"]} Pending')
        latest = next((entry for entry in result["recent_results"] if entry["score"] is not None), None)
        if latest:
            score = latest["score"]
            results.append(f'Latest result: {latest["pick"]} — {latest["result"].title()} | '
                           f'{latest["away"]} {score["away"]:g} – {score["home"]:g} {latest["home"]}')
    pick = result["top_pick"]
    booking = result["sportybet"]
    code = result["sportybet_code_reason"]
    if booking:
        code = (f'{result["sportybet_code"]} | {booking["selection"]} | '
                f'{booking["market"]} | {booking["odds"]:.2f} decimal')
    if not pick:
        return "\n".join([result["status"], f"SportyBet code: {code}", *results])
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
        *results,
    ])


def run(args, state, now, *, check_results=False):
    result = {"top_pick": None, "runner_ups": [], "model": None, "sportybet_code": None,
              "sportybet": None, "sportybet_code_reason": "No qualifying picker match to look up",
              "status": "No qualifying pick for games starting within the next hour"}
    if args.no_sportybet:
        result["sportybet_code_reason"] = "Disabled (--no-sportybet)"
    if check_results:
        history = settle_history(state, now)
        return {**result, "status": "Pick results checked",
                "history_summary": summarize_history(history), "recent_results": recent_history(history)}

    past = []
    try:
        games, reachable = fetch_live(now, os.getenv("THE_ODDS_API_KEY"))
        if not reachable:
            raise ValueError("No ESPN scoreboard request succeeded")
        if games or args.retrain:
            model, past = get_model(state, now, args.retrain)
            result["model"] = model["metadata"]
    finally:
        history = settle_history(state, now, past)
    if not games and not args.retrain:
        result.update(history_summary=summarize_history(history), recent_results=recent_history(history))
        return result
    picks = rank(games, past, model, history, now, args.target_odds)
    if not args.no_sportybet and picks:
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
                        "picked_at": now.isoformat(), **PENDING_RESULT})
        save(state / "pick_history.json", history)
    result.update(history_summary=summarize_history(history), recent_results=recent_history(history))
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description="Rank near-target odds for games starting within the next hour.")
    parser.add_argument("--json", action="store_true", help="emit JSON instead of the text summary")
    parser.add_argument("--retrain", action="store_true", help="refresh and retrain now")
    parser.add_argument("--check-results", action="store_true", help="check recorded results without generating a new pick")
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
            result = run(args, state, datetime.now(timezone.utc), check_results=args.check_results)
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
