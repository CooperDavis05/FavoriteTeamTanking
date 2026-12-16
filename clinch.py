"""What is already certain, so the app shows 100% / 0% only for results that can't change.

Simulations alone can't tell "happened in every simulated season" from "certain": a team can make
the playoffs in all 20,000 runs without having clinched. Here a result counts as certain only if
it holds however every undecided game turns out (the user's picks count as played):

* Playoff spot clinched / eliminated: ESPN's official flags (they stay true whatever the user
  picks, since picks only narrow the outcomes), or our own worst-case check, which also sees the
  user's picks. The check gives the team its worst finish and every rival its best one; a tie
  at the end counts against the team, so it never claims a lock that rests on a tiebreaker. It
  can miss a clinch that only a tiebreaker or the rivals' games against each other decide;
  then the app says >99.9% instead of 100%, never the other way round.
* Draft picks: the earliest and latest pick each team can still end up with. A team can't pick
  ahead of an eliminated team that is sure to finish with a worse record, and a team that is out
  of the playoffs can't pick behind a playoff team or a team sure to finish with a better record.
"""
from __future__ import annotations

import pandas as pd

import odds_and_schedule as odds

N_PICKS = 32
NON_PLAYOFF = 18            # picks 1-18 go to the teams that miss the playoffs


def _bounds(reg: pd.DataFrame) -> pd.DataFrame:
    """Per team: standings points (win = 1, tie = 0.5) now, and the fewest and most it can end
    with. reg is the regular season with the user's picks filled in as results."""
    rows = []
    for side, sign in (("home_team", 1), ("away_team", -1)):
        r = pd.DataFrame({"team": reg[side], "margin": reg.result * sign})
        rows.append(r)
    g = pd.concat(rows, ignore_index=True)
    pts = (g.margin > 0).astype(float) + 0.5 * (g.margin == 0)
    out = pd.DataFrame({
        "lo": pts.groupby(g.team).sum(),                       # undecided games add nothing
        "left": g.margin.isna().groupby(g.team).sum(),
    }).reindex(odds.TEAMS, fill_value=0)
    out["hi"] = out.lo + out.left
    out["div"] = out.index.map(odds.TEAM_DIV)
    out["conf"] = out["div"].str[:3]
    return out


def _clinched(t: str, b: pd.DataFrame) -> bool:
    """Even if t loses every game left and its rivals win every game left, t is in."""
    me, others = b.loc[t], b[(b.conf == b.loc[t].conf) & (b.index != t)]
    # teams that could finish level with or ahead of t (a tie counts against t)
    threats = others[others.hi >= me.lo]
    if not (threats["div"] == me["div"]).any():
        return True                                            # wins its division outright
    # t misses only if 3 wild-card teams finish ahead of it. A division can supply at most
    # (its threats - 1) of them, since its winner is a threat too and takes the division.
    wild_cards_ahead = (threats.groupby("div").size() - 1).clip(lower=0).sum()
    return wild_cards_ahead <= 2


def _eliminated(t: str, b: pd.DataFrame) -> bool:
    """Even if t wins every game left and its rivals lose every game left, t is out."""
    me, others = b.loc[t], b[(b.conf == b.loc[t].conf) & (b.index != t)]
    ahead = others[others.lo > me.hi]                          # strictly ahead no matter what
    if not (ahead["div"] == me["div"]).any():
        return False                                           # could still win its division
    # of the teams surely ahead in a division, at least all but one are wild cards
    return (ahead.groupby("div").size() - 1).clip(lower=0).sum() >= 3


def certainty(sched: pd.DataFrame, picks: dict[str, str], official: dict[str, str] | None = None,
              seeds: pd.DataFrame | None = None) -> pd.DataFrame:
    """Per team: clinched (playoff spot certain), eliminated (certain to miss), best_pick and
    worst_pick (earliest and latest pick still possible). official: ESPN flags from
    odds.fetch_espn_clinches. seeds: current conference ranks (team, conf_rank), used only once
    every regular-season game is decided, when the field is settled."""
    official = official or {}
    reg = sched[sched["game_type"] == "REG"].reset_index(drop=True).copy()
    forced = reg["game_id"].map(picks)
    is_forced = forced.notna() & reg["result"].isna()
    reg.loc[is_forced, "result"] = (forced[is_forced] == reg.loc[is_forced, "home_team"]).map({True: 1, False: -1})
    b = _bounds(reg)

    if b.left.sum() == 0 and seeds is not None and len(seeds):
        in_field = set(seeds.loc[seeds.conf_rank <= 7, "team"])
        b["clinched"] = b.index.isin(in_field)
        b["eliminated"] = ~b.clinched
    else:
        b["clinched"] = [official.get(t, "") in ("x", "y", "z", "*") or _clinched(t, b) for t in b.index]
        b["eliminated"] = [official.get(t, "") == "e" or _eliminated(t, b) for t in b.index]

    best, worst = [], []
    for t, me in b.iterrows():
        if me.clinched:
            best.append(NON_PLAYOFF + 1)
        else:   # eliminated teams sure to finish below t always pick ahead of it
            best.append(1 + int(((b.index != t) & b.eliminated & (b.hi < me.lo)).sum()))
        if me.eliminated:   # playoff teams and teams sure to finish above t always pick after it
            after = ((b.index != t) & (b.clinched | (b.lo > me.hi))).sum()
            worst.append(min(NON_PLAYOFF, N_PICKS - int(after)))
        else:
            worst.append(N_PICKS)
    b["best_pick"], b["worst_pick"] = best, worst
    return b[["clinched", "eliminated", "best_pick", "worst_pick"]].rename_axis("team").reset_index()


def sure_share(cert: pd.DataFrame, team: str, lo: int, hi: int, share: float) -> bool:
    """Whether a simulated share of 0 or 1 for "team picks somewhere in lo..hi" is certain."""
    c = cert.set_index("team").loc[team]
    if share <= 0:
        return c.best_pick > hi or c.worst_pick < lo
    if share >= 1:
        return lo <= c.best_pick and c.worst_pick <= hi
    return False
