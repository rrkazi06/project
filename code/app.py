"""Streamlit app: what each person or company earns from the fictional album.

Run from the project root: streamlit run code/app.py
"""

# --- Imports ---
import json
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# --- Constants ---
DATA = Path("data")
CACHE = Path("cache")
ARTIST_ID = "1001"
LABEL_ID = "5001"


# --- Loading ---
@st.cache_data
def load():
    """Read the album, deal terms, and pipeline output tables."""
    album = json.loads((DATA / "album.json").read_text())
    deal = json.loads((DATA / "deal_terms.json").read_text())
    days = pd.read_csv(CACHE / "gross_by_song_day.csv", parse_dates=["date"], dtype={"song_id": str})
    payouts = pd.read_csv(CACHE / "payouts.csv", parse_dates=["date"],
                          dtype={"song_id": str, "person_id": str}).fillna({"song_id": ""})
    artist_acct = pd.read_csv(CACHE / "artist_account.csv", parse_dates=["date"])
    writer_acct = pd.read_csv(CACHE / "writer_account.csv", parse_dates=["date"],
                              dtype={"writer_id": str})
    return album, deal, days, payouts, artist_acct, writer_acct


# --- Helpers ---
def monthly(df, by=None):
    """Sum amounts by month, optionally split by a column."""
    df = df.assign(month=df["date"].dt.to_period("M").dt.to_timestamp())
    keys = ["month"] + ([by] if by else [])
    return df.groupby(keys, as_index=False)["amount"].sum()


def cumulative(df, col):
    """Running total of one column by date."""
    s = df.groupby("date", as_index=False)[col].sum()
    s[col] = s[col].cumsum()
    return s


def scope_days(days, song_id, as_of):
    """Daily rows up to the chosen date, for one song or the whole album."""
    d = days[days["date"] <= as_of]
    return d if song_id is None else d[d["song_id"] == song_id]


def scope_pay(payouts, song_id, as_of, person_id, streams):
    """Payout lines for one person and the chosen income streams, up to the date."""
    p = payouts[(payouts["date"] <= as_of) & (payouts["person_id"] == person_id)
                & payouts["income_stream"].isin(streams)]
    return p if song_id is None else p[p["song_id"] == song_id]


# --- Setup ---
album, deal, days, payouts, artist_acct, writer_acct = load()
PUB_ID = next(iter(deal["publisher"]))
advance = deal["artist"][ARTIST_ID]["advance"]


# --- Lookups ---
names = {p["id"]: p["name"] for p in album["people"]}
names[PUB_ID] = next(p["name"] for p in album["publishers"] if p["id"] == PUB_ID)
names[album["label"]["id"]] = album["label"]["name"]
songs = {str(s["id"]): s["title"] for s in album["songs"]}


# --- Unlock date ---
unlock_dates = artist_acct.loc[artist_acct["cumulative_net"] >= advance, "date"]
unlock = unlock_dates.min() if not unlock_dates.empty else pd.NaT


# --- Dropdown entities ---
entities = {f"{names[ARTIST_ID]} — artist": ("artist", ARTIST_ID)}
for wid in sorted({w["id"] for s in album["songs"] for w in s["writers"]}):
    entities[f"{names[wid]} — writer"] = ("writer", wid)
for pid in sorted({str(s["producer"]) for s in album["songs"]}):
    entities[f"{names[pid]} — producer"] = ("producer", pid)
entities[f"{names[PUB_ID]} — publisher"] = ("publisher", PUB_ID)
entities[f"{names[LABEL_ID]} — label"] = ("label", LABEL_ID)


# --- Metrics (numbers) ---
def numbers(role, pid, song_id, as_of):
    """Return (gross, costs, profit) for the selected entity."""
    d = scope_days(days, song_id, as_of)

    if role == "artist":
        gross = d["artist_royalty"].sum()
        if song_id is None:
            a = artist_acct[artist_acct["date"] <= as_of]
            if a.empty:
                return 0, 0, 0
            row = a.iloc[-1]
            recouped = min(row["recoupable_debt"], row["cumulative_net"])
            return gross, d["producer_points"].sum() + recouped, row["check_to_date"]
        return gross, d["producer_points"].sum(), d["artist_net"].sum()

    if role == "writer":
        perf = scope_pay(payouts, song_id, as_of, pid, ["performance_direct"])["amount"].sum()
        if song_id is None:
            w = writer_acct[(writer_acct["writer_id"] == pid) & (writer_acct["date"] <= as_of)]
            if w.empty:
                return 0, 0, 0
            row = w.iloc[-1]
            applied = min(row["advance"], row["credit_to_date"])
            return perf + row["credit_to_date"], applied, perf + row["paid_to_date"]
        song = next(s for s in album["songs"] if str(s["id"]) == song_id)
        share = next((w["split"] / 100 for w in song["writers"] if w["id"] == pid), 0)
        rate = deal["publisher"][deal["writers"][pid]["publisher"]]["mechanical_writer_credit_rate"]
        gross = perf + d["mechanical_pool"].sum() * rate * share
        return gross, 0, gross

    if role == "producer":
        songs_of = [str(s["id"]) for s in album["songs"] if str(s["producer"]) == pid]
        earned = d[d["song_id"].isin(songs_of)]["producer_points"].sum()
        paid = scope_pay(payouts, song_id, as_of, pid, ["producer_points"])["amount"].sum()
        return earned, earned - paid, paid

    if role == "publisher":
        kept = scope_pay(payouts, song_id, as_of, pid,
                         ["publisher_performance", "publisher_mechanical"])["amount"].sum()
        return kept, 0, kept

    gross = d["label_pool"].sum()
    costs = d["artist_royalty"].sum() + d["producer_points"].sum()
    return gross, costs, gross - costs


# --- Deal card ---
def deal_text(role, pid):
    """Return a one-paragraph description of the deal for this entity."""
    if role == "artist":
        a = deal["artist"][pid]
        rec = ", ".join(f"{k} {v:.0%}" for k, v in a["recoupable"].items())
        return (f"Traditional royalty deal: {a['royalty_rate']:.0%} of label receipts, minus producer "
                f"points. ${a['advance']:,} advance, recouped from royalties. Recoupable: {rec}.")
    if role == "writer":
        w = deal["writers"][pid]
        p = deal["publisher"][w["publisher"]]
        return (f"Traditional publishing deal: {p['performance_writer_direct_share']:.0%} of performance "
                f"money is paid directly. {p['mechanical_writer_credit_rate']:.0%} of mechanical money is "
                f"credited to the writer's account, which repays their ${w['advance']:,} advance first.")
    if role == "producer":
        pts = deal["producers"][pid]["points"]
        when = "not yet unlocked" if pd.isna(unlock) else f"unlocks {unlock:%B %d, %Y}"
        return (f"Producer points: {pts:.0%} of label receipts on the songs they produced, held back "
                f"until the artist's royalties cover the advance ({when}).")
    if role == "publisher":
        p = deal["publisher"][pid]
        return ("Publisher: keeps the share of performance and mechanical money not credited to writers "
                f"({1 - p['performance_writer_direct_share']:.0%} of performance, "
                f"{1 - p['mechanical_writer_credit_rate']:.0%} of mechanical).")
    share = deal["streaming"]["label_share_of_pool"]
    return (f"Label: receives {share:.0%} of streaming receipts, and pays artist royalties and "
            "producer points out of that.")


# --- Per-song bar ---
def per_song_bar(role, pid, as_of):
    """Stacked bar per song: advance, music video, producer royalties, and profit or shortfall."""
    video_total = json.loads((DATA / "costs.json").read_text())["music_video_spent"]
    video_share = deal["artist"][ARTIST_ID]["recoupable"]["music_video"] * video_total
    advance_share = advance / len(songs)
    rows = []
    for sid, title in songs.items():
        gross, costs, profit = numbers(role, pid, sid, as_of)
        if role == "artist":
            video = video_share if "Bothered" in title else 0
            net = profit - advance_share - video
            rows.append({"song": title, "Advance": advance_share, "Music video": video,
                         "Producer royalties": costs, "Profit": max(net, 0),
                         "Shortfall": max(-net, 0)})
        else:
            rows.append({"song": title, "Costs taken out": costs, "Profit": profit})
    df = pd.DataFrame(rows).melt(id_vars="song", var_name="part", value_name="amount")
    return px.bar(df, x="song", y="amount", color="part", barmode="stack",
                  title="Revenue split into costs and profit, by song")


# --- Waterfall ---
def waterfall_steps(role, pid, song_id, as_of):
    """Gross revenue, each cost taken out, and profit, plus the break-even date if there is one."""
    d = scope_days(days, song_id, as_of)
    gross, costs, profit = numbers(role, pid, song_id, as_of)
    steps = [("Gross revenue", gross, "absolute")]
    breakeven = None
    album = song_id is None

    if role == "artist":
        points = d["producer_points"].sum()
        steps.append(("Producer points", -points, "relative"))
        if album:
            steps.append(("Advance and recoupable costs", -(costs - points), "relative"))
            a = artist_acct[(artist_acct["date"] <= as_of)
                            & (artist_acct["cumulative_net"] >= artist_acct["recoupable_debt"])]
            breakeven = a["date"].min() if not a.empty else None
    elif role == "writer":
        if album:
            steps.append(("Applied to advance", -costs, "relative"))
            w = writer_acct[(writer_acct["writer_id"] == pid) & (writer_acct["date"] <= as_of)
                            & (writer_acct["credit_to_date"] >= writer_acct["advance"])]
            breakeven = w["date"].min() if not w.empty else None
    elif role == "producer":
        steps.append(("Held back", -costs, "relative"))
        if not pd.isna(unlock) and unlock <= as_of:
            breakeven = unlock
    elif role == "label":
        artist_royalty = d["artist_royalty"].sum()
        steps.append(("Artist royalties", -artist_royalty, "relative"))
        steps.append(("Producer points", -(costs - artist_royalty), "relative"))

    steps.append(("Profit", profit, "total"))
    return steps, breakeven


def waterfall(role, pid, song_id, as_of):
    """Waterfall from gross revenue to profit, with the break-even date in the title."""
    steps, breakeven = waterfall_steps(role, pid, song_id, as_of)
    labels = [s[0] for s in steps]
    values = [s[1] for s in steps]
    measures = [s[2] for s in steps]
    text = [f"{'-' if v < 0 else ''}${abs(v):,.0f}" for v in values]
    fig = go.Figure(go.Waterfall(x=labels, y=values, measure=measures, text=text, textposition="outside"))
    title = "Gross to profit"
    if breakeven is not None:
        title += f" · broke even {pd.Timestamp(breakeven):%b %d, %Y}"
    elif song_id is None and role in ("artist", "writer", "producer"):
        title += " · not yet broken even"
    fig.update_layout(title=title, showlegend=False)
    return fig


# --- Scatter ---
def song_scatter(song_id, as_of):
    """Daily streams against each involved person's daily money for one song."""
    song = next(s for s in album["songs"] if str(s["id"]) == song_id)
    d = days[(days["song_id"] == song_id) & (days["date"] <= as_of)]
    s = pd.read_csv(CACHE / "streams.csv", parse_dates=["date"], dtype={"song_id": str})
    s = s[(s["song_id"] == song_id) & (s["date"] <= as_of)]
    d = d.drop(columns=["streams"], errors="ignore").merge(s[["date", "streams"]], on="date")

    rates = deal["publisher"][PUB_ID]
    direct = rates["performance_writer_direct_share"]
    credit = rates["mechanical_writer_credit_rate"]
    people = [(f"{names[ARTIST_ID]} (artist)", d["artist_net"])]
    for w in song["writers"]:
        share = w["split"] / 100
        pay = d["performance_pool"] * direct * share + d["mechanical_pool"] * credit * share
        people.append((f"{names[w['id']]} (writer)", pay))
    people.append((f"{names[str(song['producer'])]} (producer)", d["producer_points"]))
    people.append((f"{names[PUB_ID]} (publisher)",
                   d["performance_pool"] * (1 - direct) + d["mechanical_pool"] * (1 - credit)))
    people.append((f"{names[LABEL_ID]} (label)",
                   d["label_pool"] - d["artist_royalty"] - d["producer_points"]))

    frames = [pd.DataFrame({"streams": d["streams"], "amount": amt, "who": who}) for who, amt in people]
    return px.scatter(pd.concat(frames), x="streams", y="amount", color="who",
                      title="Daily streams vs. daily money")


# --- Page layout ---
st.title("Spider: who gets paid, and how much")
st.write("Pick a song and a person or company to see the money, the deal, and the charts.")

first, last = payouts["date"].min().date(), payouts["date"].max().date()
as_of = pd.Timestamp(st.sidebar.date_input("As of", value=last, min_value=first, max_value=last))

col1, col2 = st.columns(2)
scope = col1.selectbox("Song", ["Whole album"] + list(songs.values()))
song_id = next((k for k, v in songs.items() if v == scope), None)
label = col2.selectbox("Person or company", list(entities))
role, pid = entities[label]

gross, costs, profit = numbers(role, pid, song_id, as_of)
m1, m2, m3 = st.columns(3)
m1.metric("Gross revenue", f"${gross:,.2f}")
m2.metric("Costs / subtracted", f"${costs:,.2f}")
m3.metric("Profit", f"${profit:,.2f}")

if song_id is not None and role in ("artist", "writer"):
    st.caption("Recoupment is shown for the whole album only.")

st.info(deal_text(role, pid))

if song_id is not None:
    sc = song_scatter(song_id, as_of)
    sc.update_layout(height=480)
    st.plotly_chart(sc, width="stretch")
else:
    st.info("Pick a song to see the streams scatter.")

wf = waterfall(role, pid, song_id, as_of)
wf.update_layout(height=480)
st.plotly_chart(wf, width="stretch")

ps = per_song_bar(role, pid, as_of)
ps.update_layout(height=480)
st.plotly_chart(ps, width="stretch")