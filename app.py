"""Streamlit game shell.  Run:  streamlit run app.py"""

import glob
import os
import time

import pandas as pd
import streamlit as st

import bot as botlib
import commentator as comm
import narrator
import table
from engine import Game

GAME_DIR = os.path.join("data", "game")
DAY_LABELS = {
    "20250406": "Apr 6, 2025: calm, windy",
    "20250407": "Apr 7, 2025: wind collapses overnight",
    "20260823": "Aug 23, 2026: wind misses forecast",
}

HOW_TO = """
**The goal.** Make money trading against the house. The house is a market-making bot, like the house in
blackjack. Every player at the table trades with the house, never with each other.

**What you're betting on.** Each hand is one real hour of Texas electricity, from the ERCOT grid. At the end
of the hand, that hour's real price is revealed (the showdown), and every trade settles against it.

**The house's quote.** The house always offers two prices:
- **Ask:** what you pay to buy. If you buy, you win when the real price ends up above the ask.
- **Bid:** what you get when you sell. If you sell, you win when the real price ends up below the bid.

**Your hand.** Your weather desk deals you a private card every street: actual wind on the flop, actual
demand on the turn, and a final call on the river. Each card carries a price read, and each read is sharper
than the last (the ± tells you how fuzzy it is). Nobody else sees them, including the house. That's your edge.
Bet early while the house hasn't moved, or wait for a sharper read: that's your call.

**How a hand plays.**
1. **Flop:** three public cards: the day-ahead price, the wind forecast, and the load forecast. The house sees
   them too and sets its price.
2. **Turn:** the latest wind forecast. Less wind than expected usually means higher prices.
3. **River:** last hour's real price. Prices tend to stick from one hour to the next.
4. **Showdown:** the real price is revealed. Every trade from the hand settles.

On each street, the other players act one at a time around the table. Then it's your turn:
- **Buy** if your read is above the ask.
- **Sell** if your read is below the bid.
- **Check** if it's in between.

You can bet 1 to 3 units.

**The house is watching.** The other seats are random traders who buy and sell on a coin flip. The house
learns from every trade. A buy makes it think the price is heading higher, so it raises its quotes. It also
tracks who keeps winning. Win too obviously and your seat's suspicion meter climbs. The house then gives you
worse prices and, eventually, won't deal you in.

**How to win.** Trade when your edge is big and check when it's small. Size up only when you're confident.
Blend in with the random traders so the house doesn't catch on. The best players make money without ever
looking like they know something.

**Scorecard.** After all the hands, you see your profit, the house's profit, and how suspicious the house was
of you.
"""

st.set_page_config(page_title="Informed Trader", page_icon="♠", layout="wide")
st.markdown(table.CSS, unsafe_allow_html=True)
st.markdown("<style>.block-container{padding-top:1.6rem;padding-bottom:1rem}"
            "h1{font-size:1.9rem !important;padding:0 !important}</style>", unsafe_allow_html=True)


@st.cache_data
def load_day(tag):
    return pd.read_csv(os.path.join(GAME_DIR, f"{tag}.csv"))


days = sorted(os.path.basename(p)[:-4] for p in glob.glob(os.path.join(GAME_DIR, "*.csv")))
if not days:
    st.error("No game data yet. Run `python build_game_data.py` first.")
    st.stop()

# ---- sidebar: setup ------------------------------------------------------------
# Creates the leftside bar setting mechanics for the player to adjust.
with st.sidebar:
    st.header("Setup")
    day = st.selectbox("Day", days, format_func=lambda d: DAY_LABELS.get(d, d))
    seed = st.number_input("Seed", 0, 10_000, 7)
    maker_name = st.radio("The house plays", list(botlib.MAKERS), format_func=lambda n: n.replace(" bot", "").replace(" (yours)", ""))
    mu = st.slider("Initial share of informed traders the house assumes", 0.05, 0.5, 0.15, 0.05)
    n_random = st.slider("Random traders per hour", 2, 10, 5, 1)
    noise = st.slider("Your signal noise", 0.0, 1.0, 0.25, 0.05,
                      help="0 = you see the real price exactly. Higher = fuzzier.")
    fast = st.toggle("Fast deal", value=False, help="Speed up the other players' turns.")
    comm_mode = st.radio("Commentator", comm.MODES, horizontal=True,
                         help="Teach: explains every card and price move. Hints: only your turn and "
                              "the showdown. Off: silent.")
    narrate_on = st.toggle("Voice (ElevenLabs)", value=False,
                           disabled=not narrator.available(),
                           help="Reads the commentator out loud on your turn and at the showdown. "
                                "Needs ELEVENLABS_API_KEY in .env.")
    if st.button("New game", type="primary") or "game" not in st.session_state:
        st.session_state.game = Game(load_day(day), maker_name, mu, n_random,
                                     signal_noise=noise, seed=int(seed))
        st.session_state.phase = "intro"
        st.session_state.last = None
        st.session_state.comments = []
    
g: Game = st.session_state.game

st.title("♠ Informed Trader")
st.caption("Texas Hold'em, on Texas power. You vs the house, a market-making bot. Real ERCOT prices (HB_NORTH).")
with st.expander("📖 How to play!", expanded=st.session_state.phase == "intro"):
    st.markdown(HOW_TO)
for note in g.notes:
    st.info(note)
# ---- end of game ------------------------------------------------------------------
if g.done and st.session_state.phase != "reveal":
    t = g.totals()
    st.subheader("Final scorecard")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Your PnL", f"${t['player']:,.0f}")
    c2.metric("House total PnL", f"${t['bot']:,.0f}")
    c3.metric("House earned from random traders", f"${t['bot_vs_random']:,.0f}")
    c4.metric("House lost to you (informed)", f"${-t['bot_vs_player']:,.0f}")
    st.write(f"You were **{g.player_id}**. The house's final suspicion of you: "
             f"**{g.tracker.prob(g.player_id):.0%}**.")
    st.dataframe(g.history(), hide_index=True, width="stretch")
    st.stop()

# ---- helpers -------------------------------------------------------------------------
def current_row():
    if st.session_state.phase == "reveal" and st.session_state.last is not None:
        return g.hours[g.hours.hour == st.session_state.last.hour].iloc[0], g.idx - 1
    return g.row, g.idx

# The seats function tells you what each random trader did for this particular hour, movement is purely arbitrary around the table.
def seats(active=None):
    """Seat info for every trader, player first, from this hour's trades so far."""
    phase = st.session_state.phase
    out = []
    order = [g.player_id] + [t for t in g.trader_ids if t != g.player_id]
    trades = g.cur.trades if g.cur else []
    if phase != "reveal":
        trades = [t for t in trades if t.street == g.street]  # bubbles show this street only
    for tid in order:
        mine = [t for t in trades if t.trader == tid]
        you = tid == g.player_id
        if mine and mine[-1].refused:
            kind, text = "refused", "refused by the house"
        elif mine:
            t = mine[-1]
            n = len(mine)
            kind = t.side
            text = f"{'BUY' if t.side == 'buy' else 'SELL'}{f' x{n}' if n > 1 else ''} @ ${t.price:,.2f}"
        elif you and phase == "trade":
            kind, text = "turn", "your turn"
        elif you and phase in ("closing", "reveal"):
            kind, text = "out", "checked"
        elif tid in g.sitting_out:
            kind, text = "out", "sits out"
        else:
            kind, text = "wait", "waiting"
        out.append({"id": tid, "you": you, "p": g.tracker.prob(tid), "kind": kind,
                    "text": text, "active": tid == active})
    return out

# The render function loads in our cards and table!
def render(slot, active=None, show_quote=True):
    r, idx = current_row()
    prev = g.hours[g.hours.hour == int(r.hour) - 1]
    prev_rt = float(prev.rt_price.iloc[0]) if len(prev) else None
    reveal = st.session_state.phase == "reveal"
    revealed = float(r.rt_price) if reveal else None
    quote = g.maker.quotes() if (show_quote and g.maker is not None) else None
    street = None if reveal else g.street
    fair = g.cur.fair_by_street.get(g.street) if (g.cur and not reveal) else None
    label = f"Hour {int(r.hour):02d}:00 · hand {idx + 1} of {len(g.hours)}"
    slot.markdown(table.poker_table_html(r, prev_rt, revealed, quote, seats(active), label, g.totals(),
                                         street=street, fair=fair),
                  unsafe_allow_html=True)


delay = 0.35 if fast else 0.9

# ---- round flow ------------------------------------------------------------------------
if st.session_state.phase == "intro":
    if comm_mode == "Off":
        st.session_state.phase = "start"
    else:
        st.markdown(table.commentary_html([comm.INTRO]), unsafe_allow_html=True)
        if narrate_on:
            clip = narrator.narrate(comm.INTRO)
            if clip:
                st.audio(clip, format="audio/mp3", autoplay=True)
        if st.button("Deal the first hand ▶", type="primary"):
            st.session_state.phase = "start"
            st.rerun()
        st.stop()

if st.session_state.phase == "start":
    g.start_hour()
    st.session_state.phase = "dealing"

table_col, side_col = st.columns([5, 3], gap="medium")
table_slot = table_col.empty()
comment_slot = side_col.empty()

def show_comments():
    comment_slot.markdown(table.commentary_html(st.session_state.get("comments", [])), unsafe_allow_html=True)

# Dealing state, what the program runs while dealing cards.
if st.session_state.phase == "dealing":
    render(table_slot)
    r = g.row
    fair = g.cur.fair_by_street.get(g.street)
    i = ["flop", "turn", "river"].index(g.street)
    prev_fair = g.cur.fair_by_street.get(["flop", "turn", "river"][i - 1]) if i > 0 else None
    prev_row = g.hours[g.hours.hour == int(r.hour) - 1]
    st.session_state.comments = []
    if comm_mode == "Teach":
        st.session_state.comments.append(comm.street_line(
            g.street, r, fair, prev_fair, prev_row.iloc[0] if len(prev_row) else None))
        show_comments()
        time.sleep(delay * 2)  # time to read the card's explanation
    q_before = g.maker.quotes()
    street_line = list(st.session_state.comments)
    time.sleep(delay)  # let the newly dealt card land before anyone acts
    while g.pending_before():
        time.sleep(delay)
        p0, q0 = getattr(g.maker, "p", None), g.maker.quotes()
        t = g.step()
        render(table_slot, active=t.trader)
        if comm_mode == "Teach":  # the house thinking out loud, one trade at a time
            st.session_state.comments = street_line + [comm.trade_line(
                t, p0, getattr(g.maker, "p", None), q0, g.maker.quotes(), g.tracker.prob(t.trader))]
            show_comments()
            time.sleep(delay * 1.5)
    if comm_mode == "Teach":
        street_trades = [t for t in g.cur.trades if t.street == g.street]
        st.session_state.comments = street_line + [comm.flow_line(street_trades, q_before, g.maker.quotes())]
    if comm_mode != "Off":
        st.session_state.comments.append(comm.hint_line(
            g.signal, g.quote_for(g.player_id), g.signal_sd(), g.tracker.prob(g.player_id), g.street))
    show_comments()
    time.sleep(delay / 2)
    st.session_state.phase = "trade"
    st.rerun()

# Closing state. This helps prepare for the next hour.
if st.session_state.phase == "closing":
    render(table_slot)
    show_comments()
    mine = list(st.session_state.get("comments", []))
    while g.pending_after():
        time.sleep(delay)
        p0, q0 = getattr(g.maker, "p", None), g.maker.quotes()
        t = g.step()
        render(table_slot, active=t.trader)
        if comm_mode == "Teach":
            st.session_state.comments = mine + [comm.trade_line(
                t, p0, getattr(g.maker, "p", None), q0, g.maker.quotes(), g.tracker.prob(t.trader))]
            show_comments()
            time.sleep(delay * 1.5)
    time.sleep(delay)
    if g.last_street:
        susp_before = g.tracker.prob(g.player_id)
        st.session_state.last = g.finish_hour()
        st.session_state.phase = "reveal"
        res = st.session_state.last
        traded = any(t.trader == g.player_id and not t.refused for t in res.trades)
        lines = [comm.showdown_line(res, g.player_id)]
        if comm_mode == "Teach":
            lines.append(comm.suspicion_line(susp_before, g.tracker.prob(g.player_id), traded))
        st.session_state.comments = [l for l in lines if l] if comm_mode != "Off" else []
    else:
        g.next_street()  # deal the turn / river: new public info for the house
        st.session_state.phase = "dealing"
    st.rerun()

render(table_slot, active=g.player_id if st.session_state.phase == "trade" else None)
if st.session_state.phase == "trade" or (st.session_state.phase == "reveal" and comm_mode != "Off"):
    show_comments()
if narrate_on and st.session_state.phase == "trade" and st.session_state.get("comments"):
    clip = narrator.narrate(" ".join(st.session_state.comments))
    if clip:
        side_col.audio(clip, format="audio/mp3", autoplay=True)

# ---- your seat: hand + actions (right column) -----------------------------------------------
_r, _ = current_row()
_shown = 3 if st.session_state.phase == "reveal" else ["flop", "turn", "river"].index(g.street) + 1
side_col.markdown(table.hand_html(_r, g.signals, {s: g.signal_sd(s) for s in g.signals}, _shown),
                  unsafe_allow_html=True)
act_col = side_col

with act_col:
    if st.session_state.phase == "trade":
        q = g.player_quote()
        if q is None:
            st.error("The house won't deal you in this hand. It has you pegged as a shark.")
            if st.button("Continue", type="primary"):
                g.player_act(None)
                st.session_state.phase = "closing"
                st.rerun()
        else:
            bid, ask = q
            st.markdown(f"**Your turn on the {g.street}.** The house quotes you **${bid:,.2f}** / **${ask:,.2f}**")
            size = st.select_slider("Bet size (units)", [1, 2, 3], value=1)
            b1, b2, b3 = st.columns(3)
            action = None
            if b1.button(f"BUY ${ask:,.2f}", width="stretch"):
                action = "buy"
            if b2.button(f"SELL ${bid:,.2f}", width="stretch"):
                action = "sell"
            if b3.button("Check", width="stretch"):
                action = "pass"
            if action:
                side = None if action == "pass" else action
                p0, q0 = getattr(g.maker, "p", None), g.maker.quotes()
                g.player_act(side, size)
                if comm_mode == "Teach":
                    st.session_state.comments = [comm.player_trade_line(
                        side, size, p0, getattr(g.maker, "p", None), q0, g.maker.quotes(),
                        g.tracker.prob(g.player_id))]
                st.session_state.phase = "closing"
                st.rerun()

    elif st.session_state.phase == "reveal":
        res = st.session_state.last
        recap = g.explain(res)
        st.success(recap)
        if narrate_on:
            audio = narrator.narrate(" ".join(st.session_state.get("comments", []) + [recap]))
            if audio:
                st.audio(audio, format="audio/mp3", autoplay=True)
            else:
                st.caption("Narrator couldn't reach ElevenLabs, so no audio this hour.")
        if st.button("Deal next hand ▶", type="primary"):
            st.session_state.phase = "start"
            st.rerun()
    else: 
        st.error(f"Unexpected phase: {st.session_state.phase}")

hist = g.history()
if len(hist) > 0:
    with st.expander("Price history so far"):
        st.line_chart(hist.set_index("hour")[["day-ahead", "public fair", "real-time"]])