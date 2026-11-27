"""Team ratings set by today's betting markets.

Blends near-term game lines with season win totals, playoff, division, conference and
Super Bowl futures, all from VegasInsider. Each team gets one rating r (points better than an
average team on a neutral field), and a game's home win chance is Phi((r_home - r_away + h) / 13.5).
Each team starts from its season rating (fit to this season's closing spreads) and is leashed
to it; today's prices then move it, as far as they can justify against the leash (ANCHOR_SD).
The ratings minimize the weighted misses plus that leash (least squares, Gauss-Newton):

* game lines and win totals have exact formulas, so their slopes come from finite differences;
* playoff / division / conference / Super Bowl odds need the full season simulation (official
  tiebreakers and bracket), and their slopes come from the same simulated seasons via the
  score-function (likelihood-ratio) estimator. The same random numbers are reused on every
  iteration, so the fit can't wobble from simulation luck.
"""
from __future__ import annotations

import datetime as dt
import math
import re
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import numpy as np
import pandas as pd
import requests

import nfl_engine as E
from odds_and_schedule import BROWSER_UA, MARGIN_SD, VI_TO_NFLVERSE, Ratings

VI = "https://www.vegasinsider.com/nfl/odds/"
DIV_PAGES = {f"{c} {d}": f"{c.lower()}-{d.lower()}" for c in ("AFC", "NFC")
             for d in ("East", "North", "South", "West")}
PAGES = {"wins": "win-totals", "playoffs": "playoff-prop", "conf_AFC": "afc-championship",
         "conf_NFC": "nfc-championship", "sb": "futures",
         **{f"div_{k}": v for k, v in DIV_PAGES.items()}}

# How far off each kind of market price can be (log-odds; points for game lines). Each
# squared miss is divided by this squared, which is what weights the markets against each other.
SIGMA = {"line": 1.5, "wins": 0.35, "playoffs": 0.35, "div": 0.45, "conf": 0.6, "sb": 0.7}
TWO_WAY_MARGIN = 0.045      # assumed book margin on an over/under when only the over is listed
P_MIN = 0.01                # prices below 1% (or above 99%) are too small for the simulation to measure
ANCHOR_SD = 3.0             # leash to each team's season rating (from closing spreads), points
FIT_SIMS = 2500              # quick fit (the app's backup when the nightly file is missing)
NIGHTLY_SIMS = 20000         # the nightly job: enough seasons to measure playoff odds under 1%
FIT_ITERS = 6
NIGHTLY_ITERS = 12
MAX_PULL = 3.0              # cap on any one price's miss, in sigmas (Huber-style), so a
                            # huge miss on a tiny, noisily-simulated price can't swamp the fit


# ---------------------------------------------------------------- odds math
def american_to_prob(odds: float) -> float:
    return 100 / (odds + 100) if odds > 0 else -odds / (-odds + 100)


def power_devig(q, total: float = 1.0) -> np.ndarray:
    """Remove the sportsbook margin with the power method: raise every implied probability to the
    same power k (> 1), chosen so the board adds up to what it must (1 per division, 14 playoff
    spots, ...). A small number shrinks proportionally more than a big one when raised to a
    power, so long shots lose more of their price than favorites - correcting the
    favorite-longshot bias (bettors overpay for long shots, so books overprice them)."""
    q = np.clip(np.asarray(q, float), 1e-6, 1 - 1e-6)
    if q.sum() <= total:                 # no margin to remove (or a thin board): scale up evenly
        return np.clip(q * total / q.sum(), 1e-6, 1 - 1e-6) if q.sum() > 0 else q
    lo, hi = 1.0, 50.0                   # sum(q ** k) falls as k rises: bisect for the k that hits it
    for _ in range(80):
        k = (lo + hi) / 2
        lo, hi = (k, hi) if (q ** k).sum() > total else (lo, k)
    return q ** ((lo + hi) / 2)


def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


# ---------------------------------------------------------------- VegasInsider futures
def _team(abbr: str) -> str:
    return VI_TO_NFLVERSE.get(abbr, abbr)


def parse_odds_table(html: str) -> tuple[list[str], list[tuple[str, list[list[str]]]]]:
    """First odds table on a VegasInsider futures page: book names, then (team, cells) rows,
    where each cell is the list of values shown (e.g. ['o5.5', '-140'] or ['+450'])."""
    t = html[html.find('<table id="'):]
    t = t[:t.find("</table>")]
    books = [b for b in re.findall(r'<span class="hidden">([^<]+)</span></th>', t) if b != "Time"]
    first = t.find('id="see-all')                     # a second, different market follows here
    rows = []
    for m in re.finditer(r'<tr[^>]*data-name="[^"]+"[^>]*>(.*?)</tr>', t, re.S):
        ab =re.search(r'data-abbr="(\w+)"', m.group(1))
        if not ab:
            continue
        cells = re.findall(r'<td class="game-odds[^"]*">(.*?)</td>', m.group(1), re.S)
        vals = [re.findall(r'data-value">\s*([^<]*?)\s*<', c) for c in cells]
        rows.append((_team(ab.group(1)), vals[:len(books)], m.start()))
    return books, rows, first


def fetch_vi_futures() -> tuple[pd.DataFrame, str]:
    """Long table of fair (margin-removed) market probabilities:
    market, team, line (win totals only), book, p."""
    def get(page):
        try:
            r = requests.get(VI + page + "/", headers={"User-Agent": BROWSER_UA}, timeout=20)
            r.raise_for_status()
            return r.text
        except Exception:
            return None

    with ThreadPoolExecutor(6) as ex:
        html = dict(zip(PAGES, ex.map(get, PAGES.values())))
    out, missing = [], [k for k, v in html.items() if not v]

    for key, page in html.items():
        if not page:
            continue
        books, rows, second = parse_odds_table(page)
        if key == "wins":
            # over prices only: assume a standard two-way margin, then the power method on the pair
            for team, cells, _ in rows:
                for book, cell in zip(books, cells):
                    if len(cell) == 2 and cell[0][:1] in "ou":
                        line, q = float(cell[0][1:]), american_to_prob(float(cell[1]))
                        q_over = q if cell[0][0] == "o" else 1 + TWO_WAY_MARGIN - q
                        p = power_devig([q_over, 1 + TWO_WAY_MARGIN - q_over])[0]
                        out.append(("wins", team, line, book, p))
            continue
        market = key.split("_")[0]
        for b, book in enumerate(books):
            teams, qs = [], []
            for team, cells, _ in rows:
                if b < len(cells) and len(cells[b]) == 1 and re.fullmatch(r"[+-]\d+", cells[b][0]):
                    teams.append(team); qs.append(american_to_prob(float(cells[b][0])))
            if len(teams) < 2:
                continue
            total = 1.0
            if market == "playoffs":     # 14 spots; teams off the board are locks or out
                total = 14.0 - (32 - len(teams)) * 0.5   # refined below with records
            out.append(("_list", key, book, tuple(teams), tuple(qs), total))

    df_rows, lists = [], []
    for r in out:
        (lists if r[0] == "_list" else df_rows).append(r)
    fut = pd.DataFrame(df_rows, columns=["market", "team", "line", "book", "p"])
    fut.attrs["lists"] = lists
    pulled = dt.datetime.now().strftime("%b %d, %I:%M %p")
    msg = (f"VegasInsider futures pulled {pulled}" + (f" · missing: {', '.join(missing)}" if missing else ""))
    return fut, msg


def _board_teams(key: str) -> list[str]:
    """Teams a board covers: 'div_AFC East' -> that division, 'conf_AFC' -> the AFC, else all."""
    kind, _, rest = key.partition("_")
    if kind == "div":
        return [t for t in E.TEAMS if E.DIV[E.IDX[t]] == rest]
    if kind == "conf":
        return [t for t in E.TEAMS if E.CONF[E.IDX[t]] == rest]
    return list(E.TEAMS)


def fair_futures(fut: pd.DataFrame, records: pd.DataFrame) -> pd.DataFrame:
    """Finish removing the margin on the one-price-per-team lists and collapse books to one
    number per team and market (median across books). Win totals keep every book's line,
    dropping books whose boards are stale (most lines a win or more off the others) and any
    line more than 1.5 wins from the team's median."""
    rows = []
    wp = records.set_index("team").win_pct
    all_lists = fut.attrs.get("lists", [])
    # each team's typical raw price on each board, across books
    typical: dict[tuple[str, str], float] = {}
    for _, key, _, teams, qs, _ in all_lists:
        for t, q in zip(teams, qs):
            typical.setdefault((key, t), []).append(q)
    typical = {k: float(np.median(v)) for k, v in typical.items()}
    for _, key, book, teams, qs, total in all_lists:
        market = key.split("_")[0]
        # a book that leaves off a real contender (2%+ elsewhere) would inflate everyone else
        # when its list is scaled to 100%, so that book is skipped for this board. Leaving off a
        # near-lock (95%+ elsewhere) is fine: books often pull teams that are basically in.
        if any(k == key and t not in teams and 0.02 <= q < 0.95 for (k, t), q in typical.items()):
            continue
        # teams off this book's board are near-locks (95%+ at other books) or out; the listed
        # teams share what's left. For the playoffs, a team with no price anywhere and a
        # winning record counts as a lock too.
        board = _board_teams(key)
        off = [t for t in board if t not in teams]
        lock = [typical.get((key, t), 1.0 if market == "playoffs" and wp.get(t, 0) >= 0.5 else 0.0)
                for t in off]
        total = (14.0 if market == "playoffs" else 1.0) - sum(q for q in lock if q >= 0.95)
        p = power_devig(qs, total)
        rows += [(market, t, np.nan, book, pi) for t, pi in zip(teams, p)]
    lists = pd.DataFrame(rows, columns=["market", "team", "line", "book", "p"])
    if len(lists):
        lists = lists.groupby(["market", "team"], as_index=False).agg(p=("p", "median"), books=("p", "size"))
        lists["line"] = np.nan
    wins = fut[fut.market == "wins"].copy()
    if len(wins):
        # a book whose lines mostly disagree with the others' by a win or more is a stale board
        med = wins.groupby("team").line.transform("median")
        off_rate = (wins.line - med).abs().ge(1).groupby(wins.book).mean()
        wins = wins[wins.book.map(off_rate) <= 0.3]
        med = wins.groupby("team").line.transform("median")
        wins = wins[(wins.line - med).abs() <= 1.5]
        wins = wins.groupby(["team", "line"], as_index=False).agg(p=("p", "median"), books=("p", "size"))
        wins["market"] = "wins"
    return pd.concat([lists, wins], ignore_index=True)[["market", "team", "line", "p", "books"]]


# ---------------------------------------------------------------- the fit
@dataclass
class MarketFit:
    ratings: Ratings
    table: pd.DataFrame          # per team: rating, model odds, market odds
    markets: pd.DataFrame        # every market price used, with the model's fitted value
    n_obs: int
    msg: str
    n_sims: int = FIT_SIMS


def _win_dist(p: np.ndarray) -> np.ndarray:
    """Exact distribution of the number of wins from independent games (Poisson-binomial)."""
    d = np.zeros(len(p) + 1); d[0] = 1.0
    for x in p:
        d[1:] = d[1:] * (1 - x) + d[:-1] * x
        d[0] *= 1 - x
    return d


def fit_market_ratings(sched: pd.DataFrame, probs: pd.DataFrame, base: Ratings,
                       fair: pd.DataFrame, records: pd.DataFrame, seed: int = 7,
                       sims: int = FIT_SIMS, playoff_floor: float = P_MIN,
                       iters: int = FIT_ITERS, verbose: bool = False) -> MarketFit:
    """probs: remaining_game_probs output (p_home and source per unplayed game)."""
    reg = sched[sched.game_type == "REG"].reset_index(drop=True)
    open_ = reg.result.isna().to_numpy()
    home = reg.home_team.map(E.IDX).to_numpy()
    away = reg.away_team.map(E.IDX).to_numpy()
    neutral = (reg.location.fillna("Home") == "Neutral").to_numpy()
    hfa = base.hfa
    # games with a market line keep the market's chance; the rest come from the ratings
    src = dict(zip(probs.game_id, probs.source))
    p_mkt = dict(zip(probs.game_id, probs.p_home))
    lined = np.array([open_[i] and src.get(g, "Rating model") != "Rating model"
                      for i, g in enumerate(reg.game_id)])
    p_line = np.array([p_mkt.get(g, np.nan) for g in reg.game_id])
    free = open_ & ~lined                               # games the ratings decide
    fixed = np.sign(reg.result.fillna(0).to_numpy(float))
    played_out = np.where(fixed > 0, 1.0, np.where(fixed < 0, 0.0, 0.5))

    def game_p(r):
        z = (r[home] - r[away] + np.where(neutral, 0, hfa)) / MARGIN_SD
        return np.where(lined, p_line, E._phi(z)), z

    # ---- observations
    line_obs = [(i, MARGIN_SD * _ppf(p_line[i])) for i in np.where(lined)[0]]
    wins_obs = fair[(fair.market == "wins") & fair.p.between(P_MIN, 1 - P_MIN)]
    # playoff prices under 1% are used too when there are enough simulated seasons to measure them
    floor = np.where(fair.market == "playoffs", playoff_floor, P_MIN)
    sim_obs = fair[fair.market.isin(["playoffs", "div", "conf", "sb"])
                   & (fair.p >= floor) & (fair.p <= 1 - P_MIN)]
    wins_now = records.set_index("team").wins
    team_games = [np.where(open_ & ((home == t) | (away == t)))[0] for t in range(E.N)]

    def exact_part(r):
        """Model values for game lines (points) and win totals (log-odds)."""
        p, _ = game_p(r)
        vals = [r[home[i]] - r[away[i]] + (0 if neutral[i] else hfa) for i, _ in line_obs]
        for o in wins_obs.itertuples():
            t = E.IDX[o.team]
            gi = team_games[t]
            pw = np.where(home[gi] == t, p[gi], 1 - p[gi])
            d = _win_dist(pw)
            k = np.arange(len(d)) + wins_now[o.team]
            over = d[k > o.line].sum()
            push = d[k == o.line].sum()
            vals.append(logit(over / max(1 - push, 1e-9)))
        return np.array(vals, float)

    y_exact = np.r_[[v for _, v in line_obs], logit(wins_obs.p.to_numpy())]
    s_exact = np.r_[[SIGMA["line"]] * len(line_obs), [SIGMA["wins"]] * len(wins_obs)]

    # ---- simulation with fixed random numbers
    rng0 = np.random.default_rng(seed)
    S = sims
    U = rng0.random((S, len(reg)))
    sim_idx = {"playoffs": 0, "div": 1, "conf": 2, "sb": 3}

    def simulate(r):
        p, z = game_p(r)
        out = np.tile(played_out, (S, 1))
        draws = (U < p[None, :]).astype(float)
        out[:, open_] = draws[:, open_]
        # score: d log P(outcome) / d r for every free game, summed per team
        dens = np.exp(-0.5 * z ** 2) / math.sqrt(2 * math.pi) / MARGIN_SD
        pf = np.clip(p, 1e-9, 1 - 1e-9)
        g = (draws[:, free] - pf[free]) * (dens[free] / (pf[free] * (1 - pf[free])))
        score = np.zeros((S, E.N))
        for j, gi in enumerate(np.where(free)[0]):
            score[:, home[gi]] += g[:, j]
            score[:, away[gi]] -= g[:, j]
        se = E.build_season(home, away, out)
        rng = np.random.default_rng(seed + 1)
        div = np.zeros((S, E.N), int); conf = np.zeros((S, E.N), int)
        for s in range(S):
            div[s] = E.division_ranks(s, se, rng)
            conf[s] = E.conference_ranks(s, se, div[s], rng)
        log = []
        exit_ = E.play_playoffs(conf, r, hfa, MARGIN_SD, rng, log=log)
        for rc, h, a, res in log:                      # playoff games depend on r too
            zz = (r[h] - r[a] + (0 if rc == 4 else hfa)) / MARGIN_SD
            pp = np.clip(E._phi(zz), 1e-9, 1 - 1e-9)
            gg = ((res > 0) - pp) * (np.exp(-0.5 * zz ** 2) / math.sqrt(2 * math.pi) / MARGIN_SD
                                      / (pp * (1 - pp)))
            np.add.at(score, (np.arange(S), h), gg)
            np.add.at(score, (np.arange(S), a), -gg)
        ind = np.stack([conf <= 7, div == 1, exit_ >= 4, exit_ == 5], 0).astype(float)  # [4, S, N]
        return ind, score, se, conf, exit_

    def sim_part(r, need_jac=True):
        ind, score, *_ = simulate(r)
        P = (ind.sum(1) + 0.5) / (S + 1)                  # [4, N], smoothed
        vals, jac = [], []
        sc = score - score.mean(0)
        for o in sim_obs.itertuples():
            m, t = sim_idx[o.market], E.IDX[o.team]
            pm = P[m, t]
            vals.append(logit(pm))
            if need_jac:
                dP = (ind[m, :, t][:, None] * sc).mean(0)   # covariance with the score
                jac.append(dP / (pm * (1 - pm)))
        return np.array(vals), (np.array(jac) if need_jac else None), P

    y_sim = logit(sim_obs.p.to_numpy())
    s_sim = sim_obs.market.map(SIGMA).to_numpy(float)

    # start at, and stay leashed to, each team's season rating from this season's closing spreads
    r0 = np.array([base.team[t] for t in E.TEAMS], float)
    r0 -= r0.mean()
    r = r0.copy()
    eps = 0.05
    history = []
    for it in range(iters):
        f0 = exact_part(r)
        Je = np.stack([(exact_part(r + eps * np.eye(E.N)[j]) - f0) / eps for j in range(E.N)], 1)
        fs, Js, _ = sim_part(r)
        f = np.r_[f0, fs]
        J = np.vstack([Je, Js.reshape(-1, E.N)]) if len(fs) else Je
        sig = np.r_[s_exact, s_sim]
        Jw = J / sig[:, None]
        resid = np.clip((np.r_[y_exact, y_sim] - f) / sig, -MAX_PULL, MAX_PULL)
        A = Jw.T @ Jw + np.eye(E.N) / ANCHOR_SD ** 2
        A += 0.1 * np.diag(np.diag(A))                     # Levenberg-Marquardt damping
        step = np.linalg.solve(A, Jw.T @ resid - (r - r0) / ANCHOR_SD ** 2)
        step = np.clip(step, -3, 3)
        r = r + step
        r -= r.mean()
        history.append(r.copy())
        if verbose:
            print(f"  round {it + 1}: biggest move {np.abs(step).max():.2f} pts")
        if np.abs(step).max() < 0.05:
            break
    # noisy slopes on tiny simulated prices can leave the last rounds bouncing around the answer;
    # averaging the last few rounds (Polyak averaging) cancels the back-and-forth
    if len(history) >= 8:
        r = np.mean(history[len(history) // 2:], axis=0)
        r -= r.mean()
        if verbose:
            print(f"  averaged rounds {len(history) // 2 + 1}-{len(history)}")

    # ---- final model values for the table
    fs, _, P = sim_part(r, need_jac=False)
    f0 = exact_part(r)
    ind, score, se, conf, exit_ = simulate(r)
    used = pd.concat([
        pd.DataFrame({"market": "line", "team": [f"{E.TEAMS[away[i]]} @ {E.TEAMS[home[i]]}" for i, _ in line_obs],
                      "line": np.nan, "p": [p_line[i] for i, _ in line_obs],
                      "model": [E._phi(v / MARGIN_SD) for v in f0[:len(line_obs)]]}),
        wins_obs.assign(model=1 / (1 + np.exp(-f0[len(line_obs):]))),
        sim_obs.assign(model=1 / (1 + np.exp(-fs))),
    ], ignore_index=True)

    p_all, _ = game_p(r)
    exp_wins = wins_now.reindex(E.TEAMS).to_numpy(float).copy()
    for t in range(E.N):
        gi = team_games[t]
        exp_wins[t] += np.where(home[gi] == t, p_all[gi], 1 - p_all[gi]).sum()
    sched_str = np.array([np.mean([r[away[g]] if home[g] == t else r[home[g]] for g in team_games[t]])
                          if len(team_games[t]) else np.nan for t in range(E.N)])
    mk = fair.pivot_table(index="team", columns="market", values="p", aggfunc="first") \
        if len(fair) else pd.DataFrame()
    table = pd.DataFrame({
        "team": E.TEAMS, "rating": r, "rating_pct": E._phi(r / MARGIN_SD),
        "spread_rating": [base.team[t] for t in E.TEAMS],
        "sched": E._phi(sched_str / MARGIN_SD), "exp_wins": exp_wins,
        "playoffs": P[0], "div": P[1], "seed1": ((conf == 1).sum(0) + 0.5) / (S + 1),
        "conf": P[2], "sb": P[3],
    })
    for m in ("playoffs", "div", "conf", "sb"):
        table[f"mkt_{m}"] = table.team.map(mk[m]) if m in mk else np.nan
    wl = fair[fair.market == "wins"].sort_values("p").groupby("team").first()  # one line per team
    table["mkt_wins_line"] = table.team.map(wl.line) if len(wl) else np.nan
    table["mkt_wins_over"] = table.team.map(wl.p) if len(wl) else np.nan
    table = table.sort_values("rating", ascending=False).reset_index(drop=True)
    ratings = Ratings(team=dict(zip(E.TEAMS, np.round(r, 2))), hfa=hfa, n_games=len(used),
                      seasons_used=base.seasons_used)
    return MarketFit(ratings=ratings, table=table, markets=used, n_obs=len(used), n_sims=S,
                     msg=f"{len(line_obs)} game lines, {len(wins_obs)} win-total lines, "
                         f"{len(sim_obs)} playoff/division/conference/Super Bowl prices")


def _ppf(p: float) -> float:
    """Inverse of the standard normal CDF (Acklam's approximation, |error| < 1e-9 after one
    Newton step)."""
    p = min(max(p, 1e-9), 1 - 1e-9)
    a = [-3.969683028665376e+01, 2.209460984245205e+02, -2.759285104469687e+02,
         1.383577518672690e+02, -3.066479806614716e+01, 2.506628277459239e+00]
    b = [-5.447609879822406e+01, 1.615858368580409e+02, -1.556989798598866e+02,
         6.680131188771972e+01, -1.328068155211027e+01]
    c = [-7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e+00,
         -2.549732539343734e+00, 4.374664141464968e+00, 2.938163982698783e+00]
    d = [7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e+00, 3.754408661907416e+00]
    if p < 0.02425:
        q = math.sqrt(-2 * math.log(p))
        x = (((((c[0]*q+c[1])*q+c[2])*q+c[3])*q+c[4])*q+c[5]) / ((((d[0]*q+d[1])*q+d[2])*q+d[3])*q+1)
    elif p > 1 - 0.02425:
        q = math.sqrt(-2 * math.log(1 - p))
        x = -(((((c[0]*q+c[1])*q+c[2])*q+c[3])*q+c[4])*q+c[5]) / ((((d[0]*q+d[1])*q+d[2])*q+d[3])*q+1)
    else:
        q = p - 0.5; rr = q * q
        x = (((((a[0]*rr+a[1])*rr+a[2])*rr+a[3])*rr+a[4])*rr+a[5])*q / \
            (((((b[0]*rr+b[1])*rr+b[2])*rr+b[3])*rr+b[4])*rr+1)
    e = 0.5 * math.erfc(-x / math.sqrt(2)) - p
    return x - e * math.sqrt(2 * math.pi) * math.exp(x * x / 2)


# ---------------------------------------------------------------- run, save, load
def build_market_fit(sched: pd.DataFrame, spread_ratings: Ratings, vi_lines: pd.DataFrame,
                     records: pd.DataFrame, sims: int = FIT_SIMS,
                     playoff_floor: float = P_MIN, iters: int = FIT_ITERS,
                     verbose: bool = False) -> MarketFit:
    """Pull the futures and fit. vi_lines: this week's VegasInsider game lines, already matched
    to the schedule (odds.match_to_schedule). Raises if no futures prices could be read."""
    from odds_and_schedule import remaining_game_probs
    fut, fut_msg = fetch_vi_futures()
    fair = fair_futures(fut, records)
    if fair.empty:
        raise ValueError("no futures prices found")
    line_probs = remaining_game_probs(sched, spread_ratings, vi_lines)
    fit = fit_market_ratings(sched, line_probs, spread_ratings, fair, records, sims=sims,
                             playoff_floor=playoff_floor, iters=iters, verbose=verbose)
    fit.msg = f"{fut_msg} · fit to {fit.msg}"
    return fit


def save_fit(fit: MarketFit, path) -> None:
    """Write the fit as JSON (what the scheduled GitHub job commits to the repo)."""
    import json
    from pathlib import Path
    r = fit.ratings
    doc = {
        "fitted_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "ratings": {"team": {k: float(v) for k, v in r.team.items()}, "hfa": float(r.hfa),
                    "n_games": int(r.n_games), "seasons_used": [int(x) for x in r.seasons_used]},
        "n_obs": int(fit.n_obs), "n_sims": int(fit.n_sims), "msg": fit.msg,
        "table": json.loads(fit.table.to_json(orient="records")),
        "markets": json.loads(fit.markets.to_json(orient="records")),
    }
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(doc, indent=1))


def load_fit(path, max_age_hours: float = 6.0) -> tuple[MarketFit, dt.datetime] | None:
    """The saved fit and when it was made, or None if there's no file or it's too old to trust."""
    import json
    from pathlib import Path
    p = Path(path)
    if not p.exists():
        return None
    try:
        doc = json.loads(p.read_text())
        at = dt.datetime.fromisoformat(doc["fitted_at_utc"])
        if dt.datetime.now(dt.timezone.utc) - at > dt.timedelta(hours=max_age_hours):
            return None
        r = doc["ratings"]
        fit = MarketFit(ratings=Ratings(team=r["team"], hfa=r["hfa"], n_games=r["n_games"],
                                        seasons_used=r["seasons_used"]),
                        table=pd.DataFrame(doc["table"]), markets=pd.DataFrame(doc["markets"]),
                        n_obs=doc["n_obs"], msg=doc["msg"], n_sims=doc.get("n_sims", FIT_SIMS))
        return fit, at
    except Exception:
        return None
