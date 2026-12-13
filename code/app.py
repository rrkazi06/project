"""Streamlit app: what each person or company earns from the fictional album."""

# imports
import json
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# constants
DATA = Path("data")
CACHE = Path("cache")
ARTIST_ID = "1001"
LABEL_ID = "5001"


"""Loading: reads and caches all the input files."""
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


# helpers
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


def month_axis(fig, window=12):
    """Label every month and add a slider to scroll through them, 12 at a time."""
    months = sorted({t for trace in fig.data for t in trace.x})
    if not months:
        return fig
    end = pd.Timestamp(months[min(window, len(months)) - 1]) + pd.Timedelta(days=15)
    fig.update_xaxes(dtick="M1", tickformat="%b %Y", tickangle=-45,
                     range=[months[0], end], rangeslider_visible=True)
    return fig


# setup
album, deal, days, payouts, artist_acct, writer_acct = load()
PUB_ID = next(iter(deal["publisher"]))
advance = deal["artist"][ARTIST_ID]["advance"]


# lookups
names = {p["id"]: p["name"] for p in album["people"]}
names[PUB_ID] = next(p["name"] for p in album["publishers"] if p["id"] == PUB_ID)
names[album["label"]["id"]] = album["label"]["name"]
songs = {str(s["id"]): s["title"] for s in album["songs"]}


# Unlock date: the first date the artist's royalties cover the advance
unlock_dates = artist_acct.loc[artist_acct["cumulative_net"] >= advance, "date"]
unlock = unlock_dates.min() if not unlock_dates.empty else pd.NaT


#Dropdown entities: the artist, writers, producers, publisher, and label
entities = {f"{names[ARTIST_ID]} — artist": ("artist", ARTIST_ID)}
for wid in sorted({w["id"] for s in album["songs"] for w in s["writers"]}):
    entities[f"{names[wid]} — writer"] = ("writer", wid)
for pid in sorted({str(s["producer"]) for s in album["songs"]}):
    entities[f"{names[pid]} — producer"] = ("producer", pid)
entities[f"{names[PUB_ID]} — publisher"] = ("publisher", PUB_ID)
entities[f"{names[LABEL_ID]} — label"] = ("label", LABEL_ID)


# Metrics (numbers): gross revenue, costs subtracted, and profit for the selected entity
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


# Deal card (deal_text): plain-language deal summary for each role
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


# Charts (role_charts): two charts for each role
def role_charts(role, pid, song_id, as_of):
    """Return (bar chart, line chart) for the selected entity."""
    d = scope_days(days, song_id, as_of)

    if role == "artist":
        bar = px.bar(monthly(scope_pay(payouts, song_id, as_of, pid, ["artist_royalty"])),
                     x="month", y="amount", title="Net royalties by month")
        if song_id is None:
            a = artist_acct[artist_acct["date"] <= as_of]
            line = go.Figure([
                go.Scatter(x=a["date"], y=a["cumulative_net"], name="Net royalties"),
                go.Scatter(x=a["date"], y=a["recoupable_debt"], name="Recoupable debt"),
            ])
            line.update_layout(title="Royalties against recoupable debt")
        else:
            line = px.line(cumulative(d, "artist_net"), x="date", y="artist_net",
                           title="Net royalties to date")
        return bar, line

    if role == "writer":
        p = scope_pay(payouts, song_id, as_of, pid, ["performance_direct", "mechanical_paid"])
        bar = px.bar(monthly(p, by="income_stream"), x="month", y="amount",
                     color="income_stream", title="Income by month")
        if song_id is None:
            w = writer_acct[(writer_acct["writer_id"] == pid) & (writer_acct["date"] <= as_of)]
            line = go.Figure([
                go.Scatter(x=w["date"], y=w["credit_to_date"], name="Mechanical credit"),
                go.Scatter(x=w["date"], y=w["advance"], name="Advance"),
            ])
            line.update_layout(title="Mechanical credit against advance")
        else:
            line = px.line(cumulative(p, "amount"), x="date", y="amount", title="Income to date")
        return bar, line

    if role == "producer":
        songs_of = [str(s["id"]) for s in album["songs"] if str(s["producer"]) == pid]
        earned = cumulative(d[d["song_id"].isin(songs_of)], "producer_points")
        paid_lines = scope_pay(payouts, song_id, as_of, pid, ["producer_points"])
        paid = cumulative(paid_lines, "amount")
        bar = px.bar(monthly(paid_lines), x="month", y="amount", title="Points paid by month")
        line = go.Figure([
            go.Scatter(x=earned["date"], y=earned["producer_points"], name="Points earned"),
            go.Scatter(x=paid["date"], y=paid["amount"], name="Points paid"),
        ])
        line.update_layout(title="Points earned and paid")
        if not pd.isna(unlock):
            line.add_vline(x=unlock, line_dash="dash")
        return bar, line

    if role == "publisher":
        p = scope_pay(payouts, song_id, as_of, pid,
                      ["publisher_performance", "publisher_mechanical"])
        bar = px.bar(monthly(p, by="income_stream"), x="month", y="amount",
                     color="income_stream", title="Retained income by month")
        line = px.line(cumulative(p, "amount"), x="date", y="amount",
                       title="Retained income to date")
        return bar, line

    d = d.assign(profit=d["label_pool"] - d["artist_royalty"] - d["producer_points"])
    bar = px.bar(monthly(scope_pay(payouts, song_id, as_of, pid, ["label_receipts"])),
                 x="month", y="amount", title="Receipts by month")
    line = px.line(cumulative(d, "profit"), x="date", y="profit", title="Profit to date")
    return bar, line


# Page layout: title, sidebar date, dropdowns, metric row, deal card, and charts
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

# Page layout: charts stacked vertically, full width and taller
chart_bar, chart_line = role_charts(role, pid, song_id, as_of)
chart_bar = month_axis(chart_bar)
for fig in (chart_bar, chart_line):
    fig.update_layout(height=520)
    st.plotly_chart(fig, width="stretch")