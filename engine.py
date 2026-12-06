"""Game mechanics: random traders, the player's private signal, trading, settlement,
and the house's PnL split. The house is the market-making bot (like the house in blackjack).
No house logic lives here; it all goes through bot.py.

One hand = one delivery hour, played in three betting rounds ("streets"):

  FLOP   reveals the day-ahead info: day-ahead price, wind forecast at the 10 AM
         deadline, load forecast.            Public fair = day-ahead price.
  TURN   reveals the latest wind forecast.   Public fair += $4 per GW of wind shortfall
                                             (less wind than the day-ahead market expected
                                             pushes prices up).
  RIVER  reveals last hour's real-time price. Public fair += half of last hour's
                                             real-time vs day-ahead gap (prices are sticky
                                             hour to hour).
  SHOWDOWN reveals this hour's real-time price, and every trade settles against it.

Each street:
  1. The house hears the street's new public info. If the house's class has an
     on_news(v_low, v_high, prior_high) method (BOT_SPEC Part 4), it updates in place and
     keeps what it learned from order flow earlier in the hand. If not, a fresh house bot is
     created from the new public info (order-flow learning resets each street).
  2. Random traders act in random order around the table; the player gets a slot.
  3. Every unit traded is a separate trade, so the house re-quotes after each one.
After the river, every trade from all three streets settles at the real-time price,
and the suspicion tracker learns, per trader, whether their trading made money.

Your hand (the private signal) unfolds too: one private card per street. Each is a noisy
read on this hour's real-time price, and each is sharper than the last (STREET_NOISE). The
reads are nested: the river read is the truth plus a small error, the turn read adds more
error on top of that, and the flop read adds more again. The cards also show your desk's
real weather data (actual wind on the flop, actual demand on the turn).
"""

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

import bot as botlib
from build_game_data import (HIGH_GAP_FRAC, HIGH_GAP_MIN, LOW_GAP_FRAC, LOW_GAP_MIN,
                             PRICE_PER_GW_SHORTFALL)

STREETS = ["flop", "turn", "river"]
RIVER_MOMENTUM = 0.5  # share of last hour's RT-DA gap that carries into this hour's fair value
STREET_NOISE = {"flop": 1.6, "turn": 1.0, "river": 0.5}  # read error, as a multiple of the base noise


@dataclass
class Trade:
    hour: int
    trader: str
    side: str  # "buy" / "sell" from the trader's view
    price: float
    refused: bool = False
    street: str = "flop"


@dataclass
class HourResult:
    hour: int
    trades: list = field(default_factory=list)
    rt_price: float = float("nan")
    open_bid: float = float("nan")
    open_ask: float = float("nan")
    close_bid: float = float("nan")
    close_ask: float = float("nan")
    player_pnl: float = 0.0
    bot_pnl_vs_random: float = 0.0
    bot_pnl_vs_player: float = 0.0
    fair_by_street: dict = field(default_factory=dict)

# Determines what your profit/loss is for that day.
def trade_pnl(side, price, settle):
    """PnL for the TRADER of one unit. The house gets the negative."""
    return (settle - price) if side == "buy" else (price - settle)

# Given the fair price, how should we create our bid/ask price for the next round.
def scenarios(fair):
    """The two price scenarios the house reasons over, built around a public fair value.
    Returns (v_low, v_high, prior_high) with prior_high*v_high + (1-prior_high)*v_low == fair."""
    low_gap = max(LOW_GAP_MIN, LOW_GAP_FRAC * abs(fair))
    high_gap = max(HIGH_GAP_MIN, HIGH_GAP_FRAC * abs(fair))
    return fair - low_gap, fair + high_gap, low_gap / (low_gap + high_gap)

# Game constructor.
class Game:
    def __init__(self, hours: pd.DataFrame, maker_name="Naive bot", informed_share=0.15,
                 n_random=5, trade_prob=0.5, signal_noise=0.25, seed=1):
        self.hours = hours.reset_index(drop=True)
        self.maker_name = maker_name
        self.maker_cls = botlib.MAKERS[maker_name]
        self.mu = informed_share
        self.n_random = n_random
        self.trade_prob = trade_prob  # chance each random trader acts on each street
        self.signal_noise = signal_noise
        self.rng = np.random.default_rng(seed)
        self.tracker = botlib.SuspicionTracker()

        n = n_random + 1
        ids = [f"T{i}" for i in range(1, n + 1)]
        self.player_id = ids[int(self.rng.integers(n))]
        self.trader_ids = ids
        self.random_ids = [t for t in ids if t != self.player_id]

        self.idx = 0
        self.results: list[HourResult] = []
        self.notes: list[str] = []  # warnings to show in the UI (e.g. fallback)
        self.cur: HourResult | None = None
        self.maker = None
        self.street = None
        self._queue_before: list = []
        self._queue_after: list = []
        self.sitting_out: list = []
        self.signals = {}  # street -> your private price read on that street

    # ---- helpers ---------------------------------------------------------
    @property
    def done(self):
        return self.idx >= len(self.hours)

    @property
    def row(self):
        return self.hours.iloc[self.idx]

    @property
    def signal(self):
        """Your sharpest private read so far (this street's card)."""
        if not self.signals:
            return float("nan")
        return self.signals.get(self.street or "river", self.signals["river"])

    def signal_sd(self, street=None):
        """How fuzzy a read is, as the player would estimate it (uses the read itself in
        place of the unknown real price)."""
        street = street or self.street or "river"
        s = self.signals.get(street, self.signal)
        return (self.signal_noise * abs(s) + 10.0) * STREET_NOISE[street]

    @property
    def last_street(self):
        return self.street == STREETS[-1]

    def public_fair(self, r, street):
        fair = float(r.da_price)
        if street in ("turn", "river"):
            shortfall_gw = (r.wind_fcst_dam - r.wind_fcst_latest) / 1000.0
            if not np.isnan(shortfall_gw):
                fair += PRICE_PER_GW_SHORTFALL * shortfall_gw
        if street == "river":
            prev = self.hours[self.hours.hour == int(r.hour) - 1]
            if len(prev):
                fair += RIVER_MOMENTUM * float(prev.rt_price.iloc[0] - prev.da_price.iloc[0])
        return fair

    def _new_maker(self, fair):
        args = scenarios(fair) + (self.mu,)
        try:
            return self.maker_cls(*args)
        except NotImplementedError:
            msg = f"{self.maker_name} isn't written yet, so the Naive bot is playing the house."
            if msg not in self.notes:
                self.notes.append(msg)
            return botlib.NaiveMaker(*args)

    def _news(self, fair):
        """New street, same hand: let the house update in place if it knows how
        (on_news, BOT_SPEC Part 4). Otherwise start a fresh house bot from the new info."""
        on_news = getattr(self.maker, "on_news", None)
        if on_news is not None:
            try:
                on_news(*scenarios(fair))
                return self.maker
            except NotImplementedError:
                pass
        return self._new_maker(fair)

    def quote_for(self, trader):
        # The quote ONE trader sees: the house prices them using their personal informed
        # share (from suspicion, never below the house's base mu), then may refuse them.
        p = self.tracker.prob(trader)
        bid, ask = self.maker.quotes(botlib.mu_from_suspicion(p, floor=self.mu))
        return botlib.widen_for_suspicion(bid, ask, p)

    def _execute(self, trader, side):
        q = self.quote_for(trader)
        if q is None:
            t = Trade(self.cur.hour, trader, side, float("nan"), refused=True, street=self.street)
        else:
            bid, ask = q
            t = Trade(self.cur.hour, trader, side, ask if side == "buy" else bid, street=self.street)
            # The house learns from the trade, weighting it by how informed it thinks this
            # trader is: a suspected shark's buy moves the price more than a coin-flipper's.
            mu_i = botlib.mu_from_suspicion(self.tracker.prob(trader), floor=self.mu)
            self.maker.on_trade(side, mu_i)
        self.cur.trades.append(t)
        return t

    # ---- hand flow ---------------------------------------------------------
    def start_hour(self):
        r = self.row
        self.cur = HourResult(hour=int(r.hour))
        # Your hand: nested noisy reads on the real price, sharper each street
        sigma = self.signal_noise * abs(r.rt_price) + 10.0
        m = STREET_NOISE
        e_river = self.rng.normal(0, sigma * m["river"])
        e_turn = e_river + self.rng.normal(0, sigma * np.sqrt(m["turn"] ** 2 - m["river"] ** 2))
        e_flop = e_turn + self.rng.normal(0, sigma * np.sqrt(m["flop"] ** 2 - m["turn"] ** 2))
        rt = float(r.rt_price)
        self.signals = {"flop": rt + e_flop, "turn": rt + e_turn, "river": rt + e_river}
        self.street = None
        self.next_street()
        self.cur.open_bid, self.cur.open_ask = self.maker.quotes()

    def next_street(self):
        """Deal the next street: new public info for the house, new betting order.
        Returns the street name, or None if the river is already done."""
        i = -1 if self.street is None else STREETS.index(self.street)
        if i + 1 >= len(STREETS):
            return None
        self.street = STREETS[i + 1]
        fair = self.public_fair(self.row, self.street)
        self.cur.fair_by_street[self.street] = fair
        self.maker = self._news(fair) if self.maker is not None and self.street != STREETS[0] \
            else self._new_maker(fair)

        arrivals = [(tid, "buy" if self.rng.random() < 0.5 else "sell")
                    for tid in self.random_ids if self.rng.random() < self.trade_prob]
        self.rng.shuffle(arrivals)
        slot = int(self.rng.integers(len(arrivals) + 1))
        acting = {tid for tid, _ in arrivals}
        self.sitting_out = [tid for tid in self.random_ids if tid not in acting]
        self._queue_before = arrivals[:slot]
        self._queue_after = arrivals[slot:]
        return self.street

    # ---- turn-by-turn within a street ----------------------------------------
    def pending_before(self):
        return len(self._queue_before)

    def pending_after(self):
        return len(self._queue_after)

    def step(self):
        """Next random trader acts (before the player's turn, then after it).
        Returns the Trade, or None if nobody is left to act on this street."""
        queue = self._queue_before if self._queue_before else self._queue_after
        if not queue:
            return None
        tid, side = queue.pop(0)
        return self._execute(tid, side)

    def _run_before(self):
        while self._queue_before:
            self.step()

    def player_quote(self):
        self._run_before()
        return self.quote_for(self.player_id)

    def player_act(self, side=None, size=1):
        self._run_before()
        if side in ("buy", "sell"):
            for _ in range(int(size)):
                self._execute(self.player_id, side)

    def finish_street(self):
        while self.step():
            pass

    def finish_hour(self):
        """Play out whatever is left (the player checks), then settle at showdown."""
        while True:
            self.finish_street()
            if self.next_street() is None:
                break
        r = self.row
        self.cur.rt_price = float(r.rt_price)
        self.cur.close_bid, self.cur.close_ask = self.maker.quotes()

        per_trader = {}
        per_street = {}  # (trader, street) -> pnl, what the suspicion tracker learns from
        for t in self.cur.trades:
            if t.refused:
                continue
            p = trade_pnl(t.side, t.price, r.rt_price)
            per_trader[t.trader] = per_trader.get(t.trader, 0.0) + p
            per_street[(t.trader, t.street)] = per_street.get((t.trader, t.street), 0.0) + p
            if t.trader == self.player_id:
                self.cur.player_pnl += p
                self.cur.bot_pnl_vs_player -= p
            else:
                self.cur.bot_pnl_vs_random -= p

        # Suspicion learns once per trader per STREET they traded on: did that street's
        # trading make money? Up to three looks per hand, so a trader who wins on every
        # street gets noticed in a couple of hands. (Random traders lose to the spread on
        # average, so their suspicion drifts down.)
        for (trader, _street), pnl in per_street.items():
            self.tracker.update(trader, pnl > 0)

        self.results.append(self.cur)
        self.idx += 1
        return self.cur

    # ---- summaries ---------------------------------------------------------
    def history(self) -> pd.DataFrame:
        rows = []
        for res in self.results:
            r = self.hours[self.hours.hour == res.hour].iloc[0]
            rows.append({
                "hour": res.hour,
                "day-ahead": r.da_price,
                "public fair": res.fair_by_street.get("river", r.public_fair),
                "real-time": res.rt_price,
                "house bid (close)": res.close_bid,
                "house ask (close)": res.close_ask,
                "your PnL": res.player_pnl,
                "house PnL vs random": res.bot_pnl_vs_random,
                "house PnL vs you": res.bot_pnl_vs_player,
            })
        return pd.DataFrame(rows)

    def totals(self):
        h = self.history()
        if h.empty:
            return {"player": 0.0, "bot": 0.0, "bot_vs_random": 0.0, "bot_vs_player": 0.0}
        return {
            "player": h["your PnL"].sum(),
            "bot": h["house PnL vs random"].sum() + h["house PnL vs you"].sum(),
            "bot_vs_random": h["house PnL vs random"].sum(),
            "bot_vs_player": h["house PnL vs you"].sum(),
        }

    def explain(self, res: HourResult) -> str:
        """One-line 'what just happened' after an hour."""
        mine = [t for t in res.trades if t.trader == self.player_id and not t.refused]
        refused = any(t.trader == self.player_id and t.refused for t in res.trades)
        parts = [f"Showdown: real-time settled at ${res.rt_price:,.2f}."]
        f = res.fair_by_street
        if f:
            parts.append("The house's public price went " + " → ".join(
                f"{s} ${f[s]:,.0f}" for s in STREETS if s in f) + ".")
        if refused:
            parts.append("The house refused to deal you in at least once. It thinks you're informed.")
        if mine:
            buys = sum(t.side == "buy" for t in mine)
            sells = len(mine) - buys
            did = " and ".join(x for x in [f"bought {buys}" if buys else "", f"sold {sells}" if sells else ""] if x)
            parts.append(f"You {did} unit(s) and made ${res.player_pnl:,.2f}.")
        else:
            parts.append("You checked every street.")
        parts.append(f"The house earned ${res.bot_pnl_vs_random:,.2f} from random traders "
                     f"and ${res.bot_pnl_vs_player:,.2f} from you.")
        return " ".join(parts)