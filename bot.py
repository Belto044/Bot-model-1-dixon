"""
Football 1X2 Telegram Predictor (Dixon-Coles + PitchAPI Edition)
Fixtures/results: PitchAPI (https://api.pitchapi.dev)
Bookmaker odds: The Odds API
Timezone: Africa/Nairobi

Install:
    pip install numpy pandas scipy requests python-telegram-bot

Required environment variables:
    TELEGRAM_BOT_TOKEN
    TELEGRAM_CHAT_ID
    PITCHAPI_API_KEY
    ODDS_API_KEY (required for value-filtered predictions)

IMPORTANT:
- Never hardcode real API keys or bot tokens in this file.
- Predictions are statistical estimates, not guaranteed outcomes.
"""

import asyncio
import datetime as dt
import json
import logging
import math
import os
import re
import time
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import requests
from scipy.optimize import minimize
from scipy.stats import poisson
from telegram import Bot
from telegram.constants import ParseMode
from telegram.error import TelegramError


# =========================================================
# SETTINGS — LOADED FROM ENVIRONMENT VARIABLES
# =========================================================

TELEGRAM_BOT_TOKEN = os.environ.get("TELEGRAM_BOT_TOKEN", "8988617486:AAGTxn7v75bsDP5dTr6JGxta3Mf1qK_6YDg")
TELEGRAM_CHAT_ID = os.environ.get("TELEGRAM_CHAT_ID", "5227199300")
PITCHAPI_API_KEY = os.environ.get("PITCHAPI_API_KEY", "pk_live_wcK8B0-_2KyKysulmuZPb5nwYlz6KA3nz8xMyajPWDQ")
ODDS_API_KEY = os.environ.get("ODDS_API_KEY", "46c6239c5d07e57a976c9a1b3abf06fe")

ODDS_REGIONS = "uk,eu"

# =========================================================
# PREDICTION & VALUE-BETTING SELECTION CRITERIA
# =========================================================
HISTORY_LOOKBACK_DAYS = 180
DIXON_COLES_XI = 0.0065
MIN_LEAGUE_MATCHES = 30        # Minimum finished matches in a league to fit Dixon-Coles
MIN_TEAM_GAMES = 6             # Each team must have at least 6 recent matches

MODEL_BLEND_WEIGHT = 0.65      # Without H2H: 65% Dixon-Coles, 35% market consensus
H2H_MODEL_WEIGHT = 0.60        # With H2H: 60% Dixon-Coles, 30% market, 10% H2H
H2H_MARKET_WEIGHT = 0.30
H2H_MAX_WEIGHT = 0.10          # Old meetings must not overpower current team form
MIN_H2H_MATCHES = 3            # Too few meetings are not a reliable history signal

MIN_EV = 0.04                  # EV is a value filter, never a guarantee of winning
MAX_EV = 0.25                  # Cap at +25% EV (filters out noisy outliers)
MIN_ODDS = 1.40                # Avoid heavy low-return favorites
MAX_ODDS = 3.20                # Avoid high-variance longshots
MIN_PROBABILITY = 0.45         # Require a meaningful estimated win probability
MAX_DRAW_PROBABILITY = 0.28    # Skip the whole match when draw risk is above 28%
MIN_WIN_DRAW_GAP = 0.10        # Winner must be at least 10 points likelier than a draw
MAX_PICKS = 3                  # Maximum selections per daily slip
KELLY_FRACTION = 0.25          # Quarter-Kelly suggested stake (capped at 5%)
MAX_STAKE_PCT = 0.05

# Separate history: football-data.org numeric IDs cannot settle against PitchAPI IDs.
HISTORY_FILE = Path("bets_history_pitchapi.json")


# =========================================================
# LEAGUE MAPPING (PitchAPI league name -> The Odds API sport key)
# =========================================================

LEAGUE_SPORT_KEYS = {
    "premier league": "soccer_epl",
    "la liga": "soccer_spain_la_liga",
    "laliga": "soccer_spain_la_liga",
    "serie a": "soccer_italy_serie_a",
    "bundesliga": "soccer_germany_bundesliga",
    "ligue 1": "soccer_france_ligue_one",
    "eredivisie": "soccer_netherlands_eredivisie",
    "primeira liga": "soccer_portugal_primeira_liga",
    "championship": "soccer_efl_champ",
    "efl championship": "soccer_efl_champ",
}

PITCHAPI_BASE = "https://api.pitchapi.dev"
ODDS_BASE = "https://api.the-odds-api.com/v4"

UTC = dt.timezone.utc
EAT = ZoneInfo("Africa/Nairobi")

SESSION = requests.Session()
SESSION.headers.update({"User-Agent": "FootballPredictor/4.1-PitchAPI"})


# =========================================================
# GENERAL HELPERS
# =========================================================

def now_eat():
    return dt.datetime.now(EAT)


def parse_utc(value):
    if not value:
        return None
    try:
        parsed = dt.datetime.fromisoformat(str(value).replace("Z", "+00:00"))
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=UTC)
        return parsed
    except (ValueError, TypeError):
        return None


def api_get(url, headers=None, params=None, timeout=25):
    response = SESSION.get(url, headers=headers, params=params, timeout=timeout)
    response.raise_for_status()
    return response.json()


def normalize_name(name):
    name = (name or "").lower()
    name = re.sub(r"\b(fc|afc|cf|sc|club)\b", " ", name)
    return re.sub(r"[^a-z0-9]+", "", name)


def resolve_sport_key(league_name):
    key = (league_name or "").strip().lower()
    return LEAGUE_SPORT_KEYS.get(key)


# =========================================================
# HISTORY MANAGEMENT
# =========================================================

def load_history():
    default = {
        "slips": {},
        "stats": {"settled_slips": 0, "wins": 0, "losses": 0},
    }
    if not HISTORY_FILE.exists():
        return default
    try:
        data = json.loads(HISTORY_FILE.read_text(encoding="utf-8"))
        data.setdefault("slips", {})
        data.setdefault("stats", default["stats"].copy())
        return data
    except (OSError, json.JSONDecodeError):
        logging.exception("Could not read history file")
        return default


def save_history(history):
    temp_path = HISTORY_FILE.with_suffix(HISTORY_FILE.suffix + ".tmp")
    temp_path.write_text(json.dumps(history, indent=2), encoding="utf-8")
    temp_path.replace(HISTORY_FILE)


# =========================================================
# PITCHAPI FIXTURES AND RESULTS
# =========================================================

def fetch_pitchapi_matches(start_date, end_date, status="all"):
    """Fetch matches from PitchAPI (GET /v1/date/{YYYY-MM-DD}).

    status: 'played', 'upcoming', or 'all'
    """
    if not PITCHAPI_API_KEY:
        raise RuntimeError("Set PITCHAPI_API_KEY environment variable.")
    if end_date < start_date:
        return []

    if status not in {"played", "upcoming", "all"}:
        raise ValueError("PitchAPI status must be played, upcoming, or all.")
    headers = {"X-API-KEY": PITCHAPI_API_KEY.strip()}
    all_matches = []
    day = start_date

    while day <= end_date:
        url = f"{PITCHAPI_BASE}/v1/date/{day.isoformat()}"
        for attempt in range(4):
            response = SESSION.get(
                url, headers=headers, params={"status": status}, timeout=25,
            )
            if response.status_code == 429 or response.status_code >= 500:
                if attempt < 3:
                    try:
                        wait = min(120, max(1, float(response.headers.get("Retry-After", "10"))))
                    except ValueError:
                        wait = 10
                    time.sleep(wait)
                    continue
            if not response.ok:
                raise RuntimeError(
                    f"PitchAPI request failed [{response.status_code}] for {day}: "
                    f"{response.text[:1000]}"
                )
            payload = response.json()
            if payload.get("error"):
                raise RuntimeError(f"PitchAPI error for {day}: {payload['error']}")
            data = payload.get("data")
            if not isinstance(data, dict) or not isinstance(data.get("matches"), list):
                raise RuntimeError(f"Unexpected PitchAPI response for {day}")
            for m in data["matches"]:
                league = m.get("league") or {}
                if resolve_sport_key(league.get("name")):
                    all_matches.append(m)
            break
        day += dt.timedelta(days=1)

    unique = {m["id"]: m for m in all_matches if m.get("id") is not None}
    return list(unique.values())


def valid_finished_score(match):
    home = match.get("score_home")
    away = match.get("score_away")
    if type(home) is int and type(away) is int and home >= 0 and away >= 0:
        return home, away
    return None


def is_finished(match):
    status = str(match.get("status") or "").lower()
    return status == "finished" and (
        valid_finished_score(match) is not None
    )


def team_name(match, side):
    team = match.get(f"{side}_team") or {}
    return team.get("name") or "Unknown"


def league_info(match):
    league = match.get("league") or {}
    return league.get("id") or league.get("name") or "unknown", league.get("name") or "League"


# =========================================================
# FIXED DIXON-COLES MODEL (PER LEAGUE)
# =========================================================

def tau_correction(x, y, lam, mu, rho):
    """Dixon-Coles low-score adjustment factor."""
    if x == 0 and y == 0:
        return max(1e-6, 1.0 - (lam * mu * rho))
    elif x == 0 and y == 1:
        return max(1e-6, 1.0 + (lam * rho))
    elif x == 1 and y == 0:
        return max(1e-6, 1.0 + (mu * rho))
    elif x == 1 and y == 1:
        return max(1e-6, 1.0 - rho)
    return 1.0


def fit_dixon_coles(df, xi=DIXON_COLES_XI, l2_reg=0.01):
    """Fit Dixon-Coles parameters via time-weighted Maximum Likelihood."""
    teams = sorted(set(df["home_team"]).union(set(df["away_team"])))
    team_to_idx = {team: i for i, team in enumerate(teams)}
    n_teams = len(teams)

    home_idx = df["home_team"].map(team_to_idx).to_numpy()
    away_idx = df["away_team"].map(team_to_idx).to_numpy()
    x = df["home_goals"].to_numpy(dtype=int)
    y = df["away_goals"].to_numpy(dtype=int)
    weights = np.exp(-xi * df["days_ago"].to_numpy(dtype=float))

    team_games = {
        team: int(((df["home_team"] == team) | (df["away_team"] == team)).sum())
        for team in teams
    }

    def neg_log_likelihood(params):
        attack = params[:n_teams]
        defense = params[n_teams : 2 * n_teams]
        home_adv = params[2 * n_teams]
        rho = params[2 * n_teams + 1]

        lam = np.exp(np.clip(attack[home_idx] + defense[away_idx] + home_adv, -4.0, 2.5))
        mu = np.exp(np.clip(attack[away_idx] + defense[home_idx], -4.0, 2.5))

        tau = np.ones_like(lam)
        m00 = (x == 0) & (y == 0)
        m01 = (x == 0) & (y == 1)
        m10 = (x == 1) & (y == 0)
        m11 = (x == 1) & (y == 1)

        tau[m00] = 1.0 - (lam[m00] * mu[m00] * rho)
        tau[m01] = 1.0 + (lam[m01] * rho)
        tau[m10] = 1.0 + (mu[m10] * rho)
        tau[m11] = 1.0 - rho

        tau_safe = np.clip(tau, 1e-6, None)
        penalty = np.sum(np.where(tau <= 1e-6, 1e4 * (1e-6 - tau) ** 2 + 100.0, 0.0))

        log_lik = weights * (
            np.log(tau_safe) + poisson.logpmf(x, lam) + poisson.logpmf(y, mu)
        )
        reg = l2_reg * (np.sum(attack ** 2) + np.sum(defense ** 2))
        return float(-np.sum(log_lik) + penalty + reg)

    constraints = [{"type": "eq", "fun": lambda p: np.mean(p[:n_teams])}]
    init_params = np.zeros(2 * n_teams + 2)
    init_params[2 * n_teams] = 0.25
    init_params[2 * n_teams + 1] = -0.05
    bounds = [(-2.0, 2.0)] * (2 * n_teams) + [(-1.0, 1.5), (-0.5, 0.5)]

    res = minimize(
        neg_log_likelihood,
        init_params,
        method="SLSQP",
        bounds=bounds,
        constraints=constraints,
        options={"maxiter": 500, "ftol": 1e-7},
    )

    return {
        "attack": dict(zip(teams, res.x[:n_teams])),
        "defense": dict(zip(teams, res.x[n_teams : 2 * n_teams])),
        "home_adv": float(res.x[2 * n_teams]),
        "rho": float(res.x[2 * n_teams + 1]),
        "team_games": team_games,
        "converged": bool(res.success),
    }


def predict_match_dc(model, home_team, away_team, max_goals=8):
    """Compute exact scoreline matrix and 1X2 probabilities with Dixon-Coles."""
    if not model.get("converged"):
        return None
    if home_team not in model["attack"] or away_team not in model["attack"]:
        return None

    lam = float(
        np.exp(
            np.clip(
                model["attack"][home_team]
                + model["defense"][away_team]
                + model["home_adv"],
                -3.0,
                2.0,
            )
        )
    )
    mu = float(
        np.exp(
            np.clip(
                model["attack"][away_team] + model["defense"][home_team],
                -3.0,
                2.0,
            )
        )
    )
    rho = model["rho"]

    home_probs = poisson.pmf(np.arange(max_goals + 1), lam)
    away_probs = poisson.pmf(np.arange(max_goals + 1), mu)
    matrix = np.outer(home_probs, away_probs)

    for i in range(2):
        for j in range(2):
            matrix[i, j] *= tau_correction(i, j, lam, mu, rho)

    total = float(np.sum(matrix))
    if total <= 0:
        return None
    matrix /= total

    home_win = float(np.sum(np.tril(matrix, -1)))
    draw = float(np.sum(np.diag(matrix)))
    away_win = float(np.sum(np.triu(matrix, 1)))

    return {
        "home_xg": round(lam, 2),
        "away_xg": round(mu, 2),
        "probabilities": {
            "HOME": round(home_win, 4),
            "DRAW": round(draw, 4),
            "AWAY": round(away_win, 4),
        },
        "data_games_home": model["team_games"].get(home_team, 0),
        "data_games_away": model["team_games"].get(away_team, 0),
    }


def fit_league_models(historical_matches, reference_dt):
    """Fit a separate Dixon-Coles model for each league."""
    rows_by_league = {}
    for match in historical_matches:
        if not is_finished(match):
            continue
        score = valid_finished_score(match)
        if score is None:
            continue
        league_id, league_name = league_info(match)
        if not resolve_sport_key(league_name):
            continue
        kickoff = parse_utc(match.get("time_utc"))
        if not kickoff:
            continue
        home = team_name(match, "home")
        away = team_name(match, "away")
        if home == "Unknown" or away == "Unknown":
            continue

        days_ago = max(0.0, (reference_dt - kickoff).total_seconds() / 86400.0)
        rows_by_league.setdefault(league_id, []).append(
            {
                "home_team": home,
                "away_team": away,
                "home_goals": score[0],
                "away_goals": score[1],
                "days_ago": days_ago,
            }
        )

    models = {}
    for league_id, rows in rows_by_league.items():
        if len(rows) < MIN_LEAGUE_MATCHES:
            logging.warning("Skipping %s: only %d historical matches", league_id, len(rows))
            continue
        df = pd.DataFrame(rows)
        model = fit_dixon_coles(df)
        if model["converged"]:
            models[league_id] = model
            logging.info(
                "Fitted Dixon-Coles for %s (%d matches, home_adv=%.3f, rho=%.3f)",
                league_id,
                len(rows),
                model["home_adv"],
                model["rho"],
            )
        else:
            logging.warning("Dixon-Coles did not converge for %s", league_id)

    return models


# =========================================================
# THE ODDS API — BOOKMAKER ODDS & DE-VIGGING
# =========================================================

def fetch_odds_for_sport(sport_key):
    if not ODDS_API_KEY:
        return []
    data = api_get(
        f"{ODDS_BASE}/sports/{sport_key}/odds",
        params={
            "apiKey": ODDS_API_KEY,
            "regions": ODDS_REGIONS,
            "markets": "h2h",
            "oddsFormat": "decimal",
        },
    )
    return data if isinstance(data, list) else []


def get_market_odds(fixture, odds_events):
    """Return both best available odds and de-vigged consensus probabilities."""
    wanted_home = normalize_name(fixture["home"])
    wanted_away = normalize_name(fixture["away"])
    kickoff = parse_utc(fixture.get("kickoff"))

    for event in odds_events:
        event_home = normalize_name(event.get("home_team"))
        event_away = normalize_name(event.get("away_team"))
        if event_home != wanted_home or event_away != wanted_away:
            continue

        event_time = parse_utc(event.get("commence_time"))
        if kickoff and event_time and abs((kickoff - event_time).total_seconds()) > 4 * 3600:
            continue

        prices = {"HOME": [], "DRAW": [], "AWAY": []}
        for bookmaker in event.get("bookmakers", []):
            for market in bookmaker.get("markets", []):
                if market.get("key") != "h2h":
                    continue
                for item in market.get("outcomes", []):
                    name = item.get("name")
                    price = item.get("price")
                    if not isinstance(price, (int, float)) or price <= 1.0:
                        continue
                    if normalize_name(name) == wanted_home:
                        prices["HOME"].append(float(price))
                    elif normalize_name(name) == wanted_away:
                        prices["AWAY"].append(float(price))
                    elif str(name).lower() == "draw":
                        prices["DRAW"].append(float(price))

        if all(prices[k] for k in ("HOME", "DRAW", "AWAY")):
            avg_odds = {k: sum(v) / len(v) for k, v in prices.items()}
            best_odds = {k: max(v) for k, v in prices.items()}
            raw_implied = {k: 1.0 / avg_odds[k] for k in avg_odds}
            overround = sum(raw_implied.values())
            fair_probs = {k: raw_implied[k] / overround for k in raw_implied}
            return {
                "avg_odds": avg_odds,
                "best_odds": best_odds,
                "fair_probs": fair_probs,
            }

    return None


# =========================================================
# HEAD-TO-HEAD HISTORY & CONSERVATIVE MATCH FILTERING
# =========================================================

def fetch_head_to_head(match_id):
    """Fetch real meetings from PitchAPI; unplayed fixtures are ignored later."""
    if not match_id:
        return None
    response = SESSION.get(
        f"{PITCHAPI_BASE}/v1/matches/{match_id}/h2h",
        headers={"X-API-KEY": PITCHAPI_API_KEY.strip()},
        timeout=25,
    )
    response.raise_for_status()
    payload = response.json()
    if payload.get("error"):
        raise RuntimeError("PitchAPI head-to-head request failed")
    data = payload.get("data")
    return data if isinstance(data, dict) else None


def summarize_head_to_head(data, home_name, away_name):
    """Normalize aggregate H2H counts and calculate recent unbeaten runs."""
    if not isinstance(data, dict):
        return None

    def count(key):
        value = data.get(key, 0)
        return value if type(value) is int and value >= 0 else 0

    home_wins = count("home_wins")
    draws = count("draws")
    away_wins = count("away_wins")
    total = home_wins + draws + away_wins
    summary = {
        "home": home_name,
        "away": away_name,
        "home_wins": home_wins,
        "draws": draws,
        "away_wins": away_wins,
        "total_matches": total,
        "probabilities": None,
        "home_unbeaten": 0,
        "away_unbeaten": 0,
    }
    if total:
        summary["probabilities"] = {
            "HOME": home_wins / total,
            "DRAW": draws / total,
            "AWAY": away_wins / total,
        }

    home_team = data.get("home_team") or {}
    away_team = data.get("away_team") or {}
    home_id = home_team.get("id")
    away_id = away_team.get("id")
    recent = []
    for match in data.get("recent_matches") or []:
        if not isinstance(match, dict) or match.get("finished") is not True:
            continue
        score = valid_finished_score(match)
        kickoff = parse_utc(match.get("time_utc"))
        if score is None or not kickoff:
            continue
        recent.append((kickoff, match, score))
    recent.sort(key=lambda item: item[0], reverse=True)

    home_active = True
    away_active = True
    for _, match, (home_goals, away_goals) in recent[:10]:
        if home_goals == away_goals:
            winner = "DRAW"
        else:
            match_home = match.get("home") or {}
            match_away = match.get("away") or {}
            historical_winner = match_home if home_goals > away_goals else match_away
            winner_id = historical_winner.get("id")
            winner_name = normalize_name(historical_winner.get("name"))
            if home_id is not None and winner_id in {home_id, away_id}:
                winner = "HOME" if winner_id == home_id else "AWAY"
            elif winner_name == normalize_name(home_name):
                winner = "HOME"
            elif winner_name == normalize_name(away_name):
                winner = "AWAY"
            else:
                continue

        if winner == "HOME":
            away_active = False
        elif winner == "AWAY":
            home_active = False
        if home_active:
            summary["home_unbeaten"] += 1
        if away_active:
            summary["away_unbeaten"] += 1

    return summary


def blend_probabilities(dc_probs, market_probs, h2h):
    """Use H2H only with at least three meetings, capped at a 10% weight."""
    if h2h and h2h.get("total_matches", 0) >= MIN_H2H_MATCHES:
        h2h_probs = h2h.get("probabilities")
        if h2h_probs:
            return {
                outcome: (
                    H2H_MODEL_WEIGHT * dc_probs[outcome]
                    + H2H_MARKET_WEIGHT * market_probs[outcome]
                    + H2H_MAX_WEIGHT * h2h_probs[outcome]
                )
                for outcome in ("HOME", "DRAW", "AWAY")
            }
    return {
        outcome: (
            MODEL_BLEND_WEIGHT * dc_probs[outcome]
            + (1.0 - MODEL_BLEND_WEIGHT) * market_probs[outcome]
        )
        for outcome in ("HOME", "DRAW", "AWAY")
    }


def decisive_win_outcome(dc_probs, market_probs, blended_probs):
    """Return a home/away winner only when every signal rejects a draw lean."""
    outcomes = ("HOME", "DRAW", "AWAY")
    dc_pick = max(outcomes, key=lambda outcome: dc_probs[outcome])
    market_pick = max(outcomes, key=lambda outcome: market_probs[outcome])
    blended_pick = max(outcomes, key=lambda outcome: blended_probs[outcome])

    if "DRAW" in (dc_pick, market_pick, blended_pick):
        return None
    if blended_pick != dc_pick or blended_pick != market_pick:
        return None
    if blended_probs["DRAW"] > MAX_DRAW_PROBABILITY:
        return None
    if blended_probs[blended_pick] - blended_probs["DRAW"] < MIN_WIN_DRAW_GAP:
        return None
    if blended_probs[blended_pick] < MIN_PROBABILITY:
        return None
    return blended_pick


def format_h2h(h2h, outcome):
    if not h2h:
        return "H2H: unavailable; no history adjustment applied"
    if not h2h["total_matches"]:
        return "H2H: no finished meetings in the PitchAPI archive"
    text = (
        f"H2H: {h2h['home']} {h2h['home_wins']} wins | "
        f"Draws {h2h['draws']} | {h2h['away']} {h2h['away_wins']} wins "
        f"({h2h['total_matches']} meetings)"
    )
    streak = h2h["home_unbeaten"] if outcome == "HOME" else h2h["away_unbeaten"]
    if streak >= 2:
        selection = h2h["home"] if outcome == "HOME" else h2h["away"]
        text += f" | {selection} unbeaten in last {streak} H2H meetings"
    return text


# =========================================================
# SETTLE PREVIOUS PREDICTION SLIPS
# =========================================================

def settle_pending_slips(history):
    pending = [
        (date_key, slip)
        for date_key, slip in history["slips"].items()
        if slip.get("status") == "PENDING"
    ]
    reports = []

    for date_key, slip in pending:
        try:
            kickoff_dates = [
                kickoff.astimezone(UTC).date()
                for pick in slip.get("picks", [])
                if (kickoff := parse_utc(pick.get("kickoff"))) is not None
            ]
            if not kickoff_dates:
                continue
            matches = fetch_pitchapi_matches(min(kickoff_dates), max(kickoff_dates), status="played")
        except Exception as exc:
            logging.warning("Could not fetch results for %s (%s)", date_key, type(exc).__name__)
            continue

        by_id = {match.get("id"): match for match in matches}
        results = []
        all_finished = True
        slip_won = True

        for pick in slip.get("picks", []):
            match = by_id.get(pick.get("id"))
            if not match or not is_finished(match):
                all_finished = False
                break
            score = valid_finished_score(match)
            if score is None:
                all_finished = False
                break

            home_goals, away_goals = score
            if home_goals > away_goals:
                actual = "HOME"
            elif away_goals > home_goals:
                actual = "AWAY"
            else:
                actual = "DRAW"

            won = actual == pick.get("outcome")
            slip_won = slip_won and won
            results.append(
                {
                    "match": f"{pick.get('home')} vs {pick.get('away')}",
                    "score": f"{home_goals}-{away_goals}",
                    "won": won,
                    "selection": pick.get("selection"),
                }
            )

        if not all_finished:
            continue

        slip["status"] = "WON" if slip_won else "LOST"
        slip["results"] = results

        stats = history["stats"]
        stats["settled_slips"] = stats.get("settled_slips", 0) + 1
        stat_key = "wins" if slip_won else "losses"
        stats[stat_key] = stats.get(stat_key, 0) + 1

        lines = [
            f"• {r['match']}: {r['score']} — {'WON' if r['won'] else 'LOST'}"
            for r in results
        ]
        reports.append(
            f"📊 *SLIP RESULT ({date_key})*\n"
            f"Status: *{slip['status']}*\n"
            + "\n".join(lines)
            + f"\nRecord: {stats['wins']} wins / {stats['losses']} losses"
        )

    save_history(history)
    return reports


# =========================================================
# GENERATE DAILY PREDICTIONS
# =========================================================

def kelly_stake(prob, odds):
    b = odds - 1.0
    if b <= 0:
        return 0.0
    full_kelly = (prob * b - (1.0 - prob)) / b
    return round(min(MAX_STAKE_PCT, max(0.0, full_kelly * KELLY_FRACTION)), 4)


def build_daily_slip(history):
    today = now_eat().date()
    now = dt.datetime.now(UTC)
    utc_today = now.date()

    upcoming_matches = fetch_pitchapi_matches(utc_today, (now + dt.timedelta(hours=48)).date(), status="upcoming")
    historical = fetch_pitchapi_matches(
        utc_today - dt.timedelta(days=HISTORY_LOOKBACK_DAYS),
        utc_today - dt.timedelta(days=1),
        status="played",
    )

    league_models = fit_league_models(historical, now)

    horizon = now + dt.timedelta(hours=48)
    fixtures = []
    for match in upcoming_matches:
        kickoff = parse_utc(match.get("time_utc"))
        if str(match.get("status") or "").lower() != "not_started" or not kickoff:
            continue
        if now < kickoff <= horizon:
            fixtures.append(match)

    if not fixtures:
        return None, today.isoformat(), "No upcoming fixtures in the next 48 hours."

    odds_cache = {}
    qualified = []

    for match in fixtures:
        league_id, league_name = league_info(match)
        model = league_models.get(league_id)
        sport_key = resolve_sport_key(league_name)
        if not model or not sport_key:
            continue

        home = team_name(match, "home")
        away = team_name(match, "away")
        dc = predict_match_dc(model, home, away)
        if not dc:
            continue

        if dc["data_games_home"] < MIN_TEAM_GAMES or dc["data_games_away"] < MIN_TEAM_GAMES:
            continue

        fixture_info = {
            "id": match.get("id"),
            "competition": league_name,
            "home": home,
            "away": away,
            "kickoff": match.get("time_utc"),
            "home_xg": dc["home_xg"],
            "away_xg": dc["away_xg"],
            "dc_probabilities": dc["probabilities"],
            "data_games_home": dc["data_games_home"],
            "data_games_away": dc["data_games_away"],
        }

        if not ODDS_API_KEY:
            continue

        if sport_key not in odds_cache:
            try:
                odds_cache[sport_key] = fetch_odds_for_sport(sport_key)
            except Exception as exc:
                logging.warning("Odds fetch failed for %s (%s)", sport_key, type(exc).__name__)
                odds_cache[sport_key] = []

        market = get_market_odds(fixture_info, odds_cache[sport_key])
        if not market:
            continue

        try:
            h2h = summarize_head_to_head(fetch_head_to_head(match.get("id")), home, away)
        except Exception as exc:
            logging.warning("H2H fetch failed for %s vs %s (%s)", home, away, type(exc).__name__)
            h2h = None

        dc_probs = dc["probabilities"]
        market_probs = market["fair_probs"]
        blended_probs = blend_probabilities(dc_probs, market_probs, h2h)
        outcome = decisive_win_outcome(dc_probs, market_probs, blended_probs)
        if outcome not in ("HOME", "AWAY"):
            continue

        odds = market["best_odds"][outcome]
        if not (MIN_ODDS <= odds <= MAX_ODDS):
            continue
        blended_prob = blended_probs[outcome]
        ev = (blended_prob * odds) - 1.0
        if not (MIN_EV <= ev <= MAX_EV):
            continue

        selection_names = {"HOME": home, "AWAY": away}
        qualified.append(
            {
                **fixture_info,
                "outcome": outcome,
                "selection": selection_names[outcome],
                "dc_probability": round(dc_probs[outcome], 4),
                "market_fair_probability": round(market_probs[outcome], 4),
                "draw_probability": round(blended_probs["DRAW"], 4),
                "probability": round(blended_prob, 4),
                "market_odds": round(odds, 2),
                "ev": round(ev, 4),
                "kelly_stake_pct": kelly_stake(blended_prob, odds),
                "h2h": h2h,
            }
        )

    qualified.sort(key=lambda item: item["ev"], reverse=True)
    chosen = qualified[:MAX_PICKS]

    if not chosen:
        return (
            None,
            today.isoformat(),
            "No decisive home/away picks passed the model, market, draw-risk, H2H and value filters.",
        )

    combined_odds = math.prod(pick["market_odds"] for pick in chosen)
    combined_prob = math.prod(pick["probability"] for pick in chosen)

    slip = {
        "date": today.isoformat(),
        "picks": chosen,
        "total_odds": round(combined_odds, 2),
        "estimated_all_win_probability": round(combined_prob, 4),
        "status": "PENDING",
        "note": "Dixon-Coles + market-blended estimates via PitchAPI; singles recommended.",
    }

    history["slips"].setdefault(today.isoformat(), slip)
    save_history(history)
    return history["slips"][today.isoformat()], today.isoformat(), None


# =========================================================
# FORMAT TELEGRAM MESSAGE
# =========================================================

def format_prediction(slip, target_date, notice=None):
    if notice:
        return (
            f"🤖 *FOOTBALL PREDICTOR ({target_date})*\n\n"
            f"ℹ️ {notice}\n\n"
            "_No bet is guaranteed._"
        )

    if not slip or not slip.get("picks"):
        return f"🤖 *FOOTBALL PREDICTOR ({target_date})*\nNo suitable picks found."

    lines = [
        f"🤖 *DIXON-COLES PREDICTIONS ({target_date})*",
        "───────────────────",
    ]
    for number, pick in enumerate(slip["picks"], 1):
        kickoff = parse_utc(pick.get("kickoff"))
        kickoff_text = (
            kickoff.astimezone(EAT).strftime("%Y-%m-%d %H:%M EAT")
            if kickoff
            else "time TBD"
        )
        lines.extend(
            [
                f"*Match {number}:* {pick['home']} vs {pick['away']}",
                f"Competition: {pick['competition']} • {kickoff_text}",
                f"Pick: *{pick['selection']}* ({pick['probability'] * 100:.1f}% blended prob | DC: {pick['dc_probability'] * 100:.1f}%)",
                f"Expected goals: {pick['home_xg']} - {pick['away_xg']}",
                f"Draw risk: `{pick.get('draw_probability', 0) * 100:.1f}%` • {format_h2h(pick.get('h2h'), pick['outcome'])}",
                f"Best odds: `{pick['market_odds']}` • Estimated value: `+{pick['ev'] * 100:.1f}%` • ¼-Kelly: `{pick['kelly_stake_pct'] * 100:.1f}%`",
                "───────────────────",
            ]
        )

    lines.append(f"Combined odds (if parlay): `{slip['total_odds']}`")
    lines.append(
        f"Est. all-win prob: `{slip['estimated_all_win_probability'] * 100:.1f}%`"
    )
    lines.append("_Singles recommended. Positive EV is only an estimated long-term value signal, not a guaranteed win._")
    return "\n".join(lines)


# =========================================================
# MAIN TELEGRAM BOT
# =========================================================

async def main():
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
    )
    # HTTP request URLs can contain the Telegram token.
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("httpcore").setLevel(logging.WARNING)

    missing = [
        name
        for name, value in {
            "TELEGRAM_BOT_TOKEN": TELEGRAM_BOT_TOKEN,
            "TELEGRAM_CHAT_ID": TELEGRAM_CHAT_ID,
            "PITCHAPI_API_KEY": PITCHAPI_API_KEY,
            "ODDS_API_KEY": ODDS_API_KEY,
        }.items()
        if not value
    ]
    if missing:
        raise RuntimeError(
            "Set these environment variables before running: " + ", ".join(missing)
        )

    history = load_history()
    date_key = now_eat().date().isoformat()
    delivery_failed = False

    async with Bot(token=TELEGRAM_BOT_TOKEN) as bot:
        for report in settle_pending_slips(history):
            try:
                await bot.send_message(
                    chat_id=TELEGRAM_CHAT_ID,
                    text=report,
                    parse_mode=ParseMode.MARKDOWN,
                )
            except TelegramError:
                logging.error("Could not send result report; check Telegram access")
                delivery_failed = True

        if date_key in history.get("daily_deliveries", {}):
            logging.info("Daily predictions already delivered for %s; skipping", date_key)
            if delivery_failed:
                raise RuntimeError("Telegram result delivery failed")
            return

        prediction_error = None
        try:
            slip, target_date, notice = build_daily_slip(history)
            message = format_prediction(slip, target_date, notice)
        except Exception as exc:
            prediction_error = exc
            # Avoid logging exception URLs, which can contain API credentials.
            logging.error("Prediction generation failed (%s)", type(exc).__name__)
            message = (
                f"🤖 *FOOTBALL PREDICTOR ({date_key})*\n"
                "⚠️ Prediction generation failed. Check API access and settings."
            )

        try:
            await bot.send_message(
                chat_id=TELEGRAM_CHAT_ID,
                text=message,
                parse_mode=ParseMode.MARKDOWN,
            )
        except TelegramError:
            raise RuntimeError("Telegram prediction delivery failed; check bot/chat access") from None

        if prediction_error is not None:
            raise RuntimeError("Prediction generation failed; daily run was not completed") from None

        history.setdefault("daily_deliveries", {})[date_key] = dt.datetime.now(UTC).isoformat()
        save_history(history)
        logging.info("Telegram prediction message sent for %s", date_key)
        if delivery_failed:
            raise RuntimeError("Telegram result delivery failed")


if __name__ == "__main__":
    asyncio.run(main())
