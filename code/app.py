"""Spider royalty dashboard. Every number is computed here from data/ and cache/.

Expected files (paths relative to the project root):
    data/album.json, data/deal_terms.json, data/costs.json, cache/streams.csv
Run with:  streamlit run code/app.py
"""

import json
import re
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
CACHE = ROOT / "cache"

ARTIST_ID = "1001"
LABEL_ID = "5001"
PUBLISHER_ID = "3001"
VIDEO_SONG_KEY = "Bothered"  # the song the music video is charged to

TEAL, TAN, BROWN, DARK, RUST, RED = "#385759", "#dcbc88", "#80513e", "#223b40", "#5d3125", "#a32d2d"
SEQ = ["#f4ead8", "#dcbc88", "#80513e", "#385759", "#223b40"]
WRITER_COLORS = {"1001": RUST, "1002": TAN, "1003": BROWN}

NAMES = {
    "1001": "Audrey Bram",
    "1002": "Songwriter A",
    "1003": "Songwriter B",
    "2001": "Producer X",
    "2002": "Producer Y",
}

# Person dropdown: label -> (role, id). Audrey Bram appears as artist and as songwriter.
PEOPLE = {
    "Overview": ("overview", None),
    "Audrey Bram (artist)": ("artist", ARTIST_ID),
    "Audrey Bram (songwriter)": ("songwriter", "1001"),
    "Songwriter A": ("songwriter", "1002"),
    "Songwriter B": ("songwriter", "1003"),
    "Producer X": ("producer", "2001"),
    "Producer Y": ("producer", "2002"),
    "Nuit Entertainment (label)": ("label", LABEL_ID),
    "Global Publishing (publisher)": ("publisher", PUBLISHER_ID),
}


# --- Formatting helpers ---
def money(v):
    return ("-" if v < 0 else "") + f"${abs(v):,.0f}"


def pct(v):
    return f"{v:+,.0f}%"


def headline(items):
    cols = st.columns(len(items))
    for col, (label, value) in zip(cols, items):
        col.metric(label, value)


# --- Loading and terms (all values come from the data files) ---
def person_id(x):
    """Accepts {"id": ...}, a list of those, or a bare id."""
    if isinstance(x, list):
        x = x[0]
    if isinstance(x, dict):
        x = x["id"]
    return str(x)


@st.cache_data
def load_inputs():
    album = json.loads((DATA / "album.json").read_text(encoding="utf-8"))
    deal = json.loads((DATA / "deal_terms.json").read_text(encoding="utf-8"))
    costs = json.loads((DATA / "costs.json").read_text(encoding="utf-8"))
    streams = pd.read_csv(CACHE / "streams.csv", parse_dates=["date"])
    streams["song_id"] = streams["song_id"].astype(str)
    return album, deal, costs, streams


def build_terms(deal, costs):
    s, c = deal["streaming"], deal["composition"]
    artist = deal["artist"][ARTIST_ID]
    publisher = deal["publisher"][PUBLISHER_ID]
    return {
        "rate": s["per_stream_rate"],
        "label_share": s["label_share_of_pool"],
        "perf_share": c["performance_share"],
        "mech_share": c["mechanical_share"],
        "perf_direct": publisher["performance_writer_direct_share"],
        "mech_credit": publisher["mechanical_writer_credit_rate"],
        "artist_royalty": artist["royalty_rate"],
        "artist_advance": artist["advance"],
        "video_charged": costs["music_video_spent"] * artist["recoupable"]["music_video"],
        "writer_advance": {k: v["advance"] for k, v in deal["writers"].items()},
        "points": {k: v["points"] for k, v in deal["producers"].items()},
    }


def song_list(album):
    return [
        {
            "sid": str(s["id"]),
            "title": s["title"],
            "writers": [str(w["id"]) for w in s["writers"]],
            "producer": person_id(s["producer"]),
        }
        for s in album["songs"]
    ]


def writer_slices(songs, t):
    """Each writer's advance split evenly across the songs they wrote on."""
    counts = Counter(w for s in songs for w in s["writers"])
    return {
        s["sid"]: {w: t["writer_advance"][w] / counts[w] for w in s["writers"]}
        for s in songs
    }


def video_sid(songs):
    return next((s["sid"] for s in songs if VIDEO_SONG_KEY in s["title"]), None)


# --- Calculations ---
def daily_frame(streams, songs, t, as_of):
    s = streams[streams["date"] <= pd.Timestamp(as_of)]
    d = s.groupby(["song_id", "date"], as_index=False)["streams"].sum()
    d = d.rename(columns={"song_id": "sid"})

    n_writers = {x["sid"]: len(x["writers"]) for x in songs}
    points = {x["sid"]: t["points"][x["producer"]] for x in songs}
    titles = {x["sid"]: x["title"] for x in songs}

    d["title"] = d["sid"].map(titles)
    d["gross"] = d["streams"] * t["rate"]
    d["label_pool"] = d["gross"] * t["label_share"]
    d["artist_royalty"] = d["label_pool"] * t["artist_royalty"]
    d["producer_points"] = d["label_pool"] * d["sid"].map(points)
    d["artist_net"] = d["artist_royalty"] - d["producer_points"]
    d["label_kept"] = d["label_pool"] - d["artist_royalty"] - d["producer_points"]

    d["perf_pool"] = d["gross"] * t["perf_share"]
    d["mech_pool"] = d["gross"] * t["mech_share"]
    d["writer_pro_total"] = d["perf_pool"] * t["perf_direct"]
    d["writer_mech_total"] = d["mech_pool"] * t["mech_credit"]
    d["publisher_kept"] = (d["perf_pool"] - d["writer_pro_total"]) + (d["mech_pool"] - d["writer_mech_total"])

    n = d["sid"].map(n_writers)
    d["writer_pro_each"] = d["writer_pro_total"] / n
    d["writer_mech_each"] = d["writer_mech_total"] / n
    d["writer_income_each"] = d["writer_pro_each"] + d["writer_mech_each"]

    d["month"] = d["date"].dt.to_period("M").dt.to_timestamp()
    return d.sort_values(["sid", "date"]).reset_index(drop=True)


def song_summary(songs, t, d):
    vid = video_sid(songs)
    slices = writer_slices(songs, t)
    artist_slice = t["artist_advance"] / len(songs)
    agg = d.groupby("sid")[[
        "streams", "gross", "artist_royalty", "artist_net", "producer_points",
        "label_kept", "publisher_kept", "writer_income_each",
    ]].sum()

    rows = []
    for s in songs:
        sid = s["sid"]
        if sid not in agg.index:
            continue
        a = agg.loc[sid]
        video = t["video_charged"] if sid == vid else 0.0
        writer_spend = sum(slices[sid].values())
        label_spend = artist_slice + video
        costs_total = label_spend + writer_spend
        label_profit = a["label_kept"] - label_spend
        publisher_profit = a["publisher_kept"] - writer_spend
        song_profit = a["gross"] - costs_total
        artist_profit = a["artist_net"] - label_spend
        rows.append({
            "sid": sid,
            "title": s["title"],
            "producer": s["producer"],
            "writers": s["writers"],
            "writer_slices": slices[sid],
            "streams": a["streams"],
            "gross": a["gross"],
            "artist_royalty": a["artist_royalty"],
            "artist_net": a["artist_net"],
            "producer_points": a["producer_points"],
            "artist_slice": artist_slice,
            "video": video,
            "artist_profit": artist_profit,
            "writer_spend": writer_spend,
            "writer_income_each": a["writer_income_each"],
            "label_kept": a["label_kept"],
            "label_spend": label_spend,
            "label_profit": label_profit,
            "label_return": label_profit / label_spend * 100,
            "publisher_kept": a["publisher_kept"],
            "publisher_profit": publisher_profit,
            "publisher_return": publisher_profit / writer_spend * 100,
            "song_costs": costs_total,
            "song_profit": song_profit,
            "song_return": song_profit / costs_total * 100,
        })
    return pd.DataFrame(rows)


def writer_totals(S):
    totals = {}
    for r in S.itertuples():
        for w in r.writers:
            totals[w] = totals.get(w, 0) + r.writer_income_each - r.writer_slices[w]
    return totals


@st.cache_data
def model(as_of):
    album, deal, costs, streams = load_inputs()
    t = build_terms(deal, costs)
    songs = song_list(album)
    d = daily_frame(streams, songs, t, as_of)
    S = song_summary(songs, t, d)
    return t, songs, d, S


# --- Chart helpers ---
def waterfall(labels, values, measures, title):
    fig = go.Figure(go.Waterfall(
        x=labels, y=values, measure=measures,
        text=[money(v) for v in values], textposition="outside",
        increasing={"marker": {"color": TEAL}},
        decreasing={"marker": {"color": BROWN}},
        totals={"marker": {"color": DARK}},
        connector={"line": {"color": "#c2c2c2"}},
    ))
    fig.update_layout(title=title, height=380, showlegend=False, margin=dict(l=10, r=10, t=50, b=10))
    return fig


def hbar(df, x, y, title, colors=None, height=None):
    df = df.sort_values(x)
    fig = px.bar(df, x=x, y=y, orientation="h", title=title)
    if colors is not None:
        fig.update_traces(marker_color=[colors(v) for v in df[x]])
    fig.update_layout(height=height or (120 + 40 * len(df)), margin=dict(l=10, r=10, t=50, b=10))
    return fig


def heatmap(d, sids, col, title):
    x = d[d["sid"].isin(list(sids))]
    if x.empty:
        st.info("No data yet for this selection.")
        return
    p = x.pivot_table(index="title", columns="month", values=col, aggfunc="sum", fill_value=0)
    p.columns = [c.strftime("%b %Y") for c in p.columns]
    fig = px.imshow(p, color_continuous_scale=SEQ, aspect="auto", title=title,
                    labels={"color": "$", "x": "Month", "y": ""})
    fig.update_layout(height=140 + 40 * len(p), margin=dict(l=10, r=10, t=50, b=10))
    st.plotly_chart(fig, use_container_width=True)


def monthly(d, sid, cols):
    return d[d["sid"] == sid].groupby("month")[cols].sum().reset_index()


def writer_monthly(d, sid, slice_amt):
    m = monthly(d, sid, ["writer_pro_each", "writer_mech_each"])
    cum_before = m["writer_mech_each"].cumsum().shift(fill_value=0)
    m["mech_applied"] = np.minimum(m["writer_mech_each"], np.maximum(0, slice_amt - cum_before))
    m["mech_cum"] = m["writer_mech_each"].cumsum()
    return m


def insight(text, kind="insight"):
    """One card style for notes and key insights. st.html is used so $ is not read as math."""
    accent = DARK if kind == "insight" else BROWN
    label = "Key insight" if kind == "insight" else "Notes"
    body = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", text)
    st.html(
        f'<div style="background:#f5f1e8;border-left:4px solid {accent};border-radius:8px;'
        f'padding:20px 26px;margin:22px 0;color:{DARK};">'
        f'<div style="font-size:14px;color:{BROWN};margin-bottom:6px;">{label}</div>'
        f'<div style="font-size:19px;line-height:1.55;">{body}</div></div>'
    )


def pill(text, bg, fg="#ffffff"):
    return (f'<span style="display:inline-block;background:{bg};color:{fg};border-radius:999px;'
            f'padding:5px 13px;font-size:14px;margin:3px 6px 3px 0;">{text}</span>')


def high_tag(ret, is_top):
    if ret <= 100:
        return "Not a high earner"
    return "Highest earner" if is_top else "High earner"


def hero_card(value, caption, tag, positive, details=()):
    """Dark panel: big number, status pill, and supporting bullets."""
    tag_bg, tag_fg = (TAN, DARK) if positive else (RED, "#ffffff")
    bullets = "".join(f'<li style="margin:4px 0;">{d}</li>' for d in details)
    st.html(
        f'<div style="background:{DARK};color:#f5f1e8;border-radius:14px;padding:24px 28px;margin:22px 0;">'
        f'<div style="font-size:15px;color:{TAN};letter-spacing:0.06em;">Key insight</div>'
        f'<div style="font-size:60px;font-weight:700;line-height:1.1;margin:8px 0;">{value}</div>'
        f'<div style="font-size:20px;margin-bottom:12px;">{caption}</div>'
        f'{pill(tag, tag_bg, tag_fg)}'
        f'<ul style="margin:14px 0 0 20px;padding:0;font-size:18px;">{bullets}</ul></div>'
    )


def top3_cards(rows):
    """Ranked cards: #1 gets the tan accent, then brown, then teal."""
    accents = [TAN, BROWN, TEAL]
    cards = ""
    for i, row in enumerate(rows):
        chips = "".join(pill(p, TEAL) for p in row["people"])
        cards += (
            f'<div style="flex:1;min-width:260px;background:#f5f1e8;border-radius:14px;padding:20px 22px;'
            f'border-top:5px solid {accents[i]};">'
            f'<div style="font-size:15px;color:{BROWN};">#{i + 1}</div>'
            f'<div style="font-size:22px;font-weight:600;color:{DARK};">{row["title"]}</div>'
            f'<div style="font-size:34px;font-weight:700;color:{DARK};margin:6px 0 10px;">{row["value"]}</div>'
            f'<div>{chips}</div></div>'
        )
    st.html(f'<div style="display:flex;gap:18px;flex-wrap:wrap;margin:22px 0;">{cards}</div>')


def tier(ret, is_top):
    """Over +100% is a high earner; the top song on return is the highest earner."""
    if ret <= 100:
        return "not a high earner (return is not over +100%)"
    if is_top:
        return "a high earner and the highest earner of the songs"
    return "a high earner"


# --- Whole album views ---
def album_overview(t, S):
    gross = S["gross"].sum()
    writer_adv = sum(t["writer_advance"].values())
    costs = t["artist_advance"] + writer_adv + t["video_charged"]
    profit = gross - costs
    headline([
        ("Total streams", f"{S['streams'].sum():,.0f}"),
        ("Gross revenue", money(gross)),
        ("Costs (advances + video)", money(costs)),
        ("Profit", money(profit)),
    ])
    insight(
        f"{len(S)} songs on 1 album. 2 songwriters + 1 producer per song. "
        f"Songwriters are on a 50/50 traditional deal with a {money(writer_adv / len(t['writer_advance']))} advance each. "
        f"Producers have no advance. Artist has a traditional record deal with a {money(t['artist_advance'])} advance. "
        f"Music video costs $50,000, 50% recoupable, so {money(t['video_charged'])} is charged to the album.",
        kind="note",
    )
    st.plotly_chart(waterfall(
        ["Gross revenue", "Artist advance", "Writer advances", "Music video", "Profit"],
        [gross, -t["artist_advance"], -writer_adv, -t["video_charged"], profit],
        ["absolute", "relative", "relative", "relative", "total"],
        "Album: revenue, costs, profit",
    ), use_container_width=True)
    S2 = S.sort_values("song_profit")
    fig = px.bar(S2, x="song_profit", y="title", orientation="h",
                 title="Profit by song (teal made money, red lost money)")
    fig.update_traces(marker_color=[TEAL if v >= 0 else RED for v in S2["song_profit"]])
    fig.update_layout(height=120 + 40 * len(S2), margin=dict(l=10, r=10, t=50, b=10))
    st.plotly_chart(fig, use_container_width=True)
    made = int((S["song_profit"] > 0).sum())
    best = S.loc[S["song_profit"].idxmax()]
    hero_card(f"{made} of {len(S)}", "Songs that made money", "Profitable" if made else "No profit", made > 0, [
        f"Biggest earner: {best['title']} ({money(best['song_profit'])})",
        f"Total album profit: {money(profit)}",
    ])


def album_artist(d, S):
    headline([
        ("Total streams", f"{S['streams'].sum():,.0f}"),
        ("Artist royalties (net of points)", money(S["artist_net"].sum())),
        ("Artist profit", money(S["artist_profit"].sum())),
    ])
    S2 = S.assign(
        profit_pos=S["artist_profit"].clip(lower=0),
        shortfall=(-S["artist_profit"]).clip(lower=0),
    ).sort_values("artist_profit")
    fig = go.Figure()
    for col, name, color in [
        ("artist_slice", "Advance slice", TAN),
        ("video", "Music video", RUST),
        ("producer_points", "Producer royalties", BROWN),
        ("profit_pos", "Profit", DARK),
        ("shortfall", "Shortfall", RED),
    ]:
        fig.add_bar(y=S2["title"], x=S2[col], name=name, orientation="h", marker_color=color)
    fig.update_layout(barmode="stack", title="Artist: where each song's royalties went",
                      height=140 + 40 * len(S2), margin=dict(l=10, r=10, t=50, b=10))
    st.plotly_chart(fig, use_container_width=True)
    top = S.loc[S["artist_profit"].idxmax()]
    profitable = int((S["artist_profit"] > 0).sum())
    hero_card(money(top["artist_profit"]), f"Top song for the artist: {top['title']}",
              f"{profitable} of {len(S)} profitable", profitable > 0, [
                  f"Total artist profit: {money(S['artist_profit'].sum())}",
                  f"Songs that were profitable for the artist: {profitable}",
              ])
    heatmap(d, S["sid"], "artist_net", "Artist royalties by song and month")


def album_songwriter(wid, d, S):
    mine = S[S["writers"].apply(lambda w: wid in w)].copy()
    mine["writer_profit"] = [r.writer_income_each - r.writer_slices[wid] for r in mine.itertuples()]
    headline([
        ("Total streams (their songs)", f"{mine['streams'].sum():,.0f}"),
        ("Income from their songs", money(mine["writer_income_each"].sum())),
        ("Profit after advance", money(mine["writer_profit"].sum())),
    ])
    st.plotly_chart(hbar(mine, "writer_profit", "title", f"{NAMES[wid]}: profit per song",
                         colors=lambda v: TEAL if v >= 0 else RED), use_container_width=True)
    heatmap(d, mine["sid"], "writer_income_each", f"{NAMES[wid]}: income by song and month")
    ranked = sorted(writer_totals(S), key=writer_totals(S).get, reverse=True)
    if wid == ranked[0]:
        verdict = "the highest earner of all the songwriters"
    elif wid == ranked[-1]:
        verdict = "the lowest earner of all the songwriters"
    else:
        verdict = "in the middle among the songwriters"
    profitable = int((mine["writer_profit"] > 0).sum())
    hero_card(money(writer_totals(S)[wid]), f"{NAMES[wid]}'s profit across their songs",
              verdict.capitalize(), wid != ranked[-1], [
                  f"{profitable} of {len(mine)} songs were profitable for this writer",
                  f"Verdict: {verdict}",
              ])


def album_producer(pid, d, S):
    mine = S[S["producer"] == pid]
    totals = S.groupby("producer")["producer_points"].sum().sort_values(ascending=False)
    headline([
        ("Total streams (their songs)", f"{mine['streams'].sum():,.0f}"),
        ("Total producer points", money(mine["producer_points"].sum())),
    ])
    st.plotly_chart(hbar(mine, "producer_points", "title", f"{NAMES[pid]}: profit per song"),
                    use_container_width=True)
    heatmap(d, mine["sid"], "producer_points", f"{NAMES[pid]}: points by song and month")
    verdict = ("the highest earner of the producers" if totals.index[0] == pid else
               "the lowest earner of the producers" if totals.index[-1] == pid else
               "in the middle among the producers")
    top = mine.loc[mine["producer_points"].idxmax()]
    hero_card(money(mine["producer_points"].sum()), f"{NAMES[pid]}'s total producer points",
              "Highest earner" if totals.index[0] == pid else
              "Lowest earner" if totals.index[-1] == pid else "Middle of the pack",
              totals.index[-1] != pid, [
                  f"Most profitable song: {top['title']}",
                  f"{int((mine['producer_points'] > 0).sum())} of {len(mine)} songs were profitable",
              ])


def album_label(d, S):
    pool = d["label_pool"].sum()
    royalties = d["artist_royalty"].sum()
    points = d["producer_points"].sum()
    kept = d["label_kept"].sum()
    headline([
        ("Total streams", f"{S['streams'].sum():,.0f}"),
        ("Label receipts", money(pool)),
        ("Label keeps", money(kept)),
    ])
    st.plotly_chart(waterfall(
        ["Label receipts", "Artist royalties", "Producer points", "Label keeps"],
        [pool, -royalties, -points, kept], ["absolute", "relative", "relative", "total"],
        "Album: label receipts to what the label keeps"), use_container_width=True)
    st.plotly_chart(hbar(S, "label_profit", "title", "Label profit per song",
                         colors=lambda v: TEAL if v >= 0 else RED), use_container_width=True)
    top3 = S.nlargest(3, "label_profit")
    producers = ", ".join(sorted({NAMES[p] for p in top3["producer"]}))
    writers = ", ".join(sorted({NAMES[w] for ws in top3["writers"] for w in ws}))
    top3_cards([
        {"title": r.title, "value": money(r.label_profit),
         "people": [NAMES[r.producer]] + [NAMES[w] for w in r.writers]}
        for r in top3.itertuples()
    ])


def album_publisher(d, S):
    pools = d["perf_pool"].sum() + d["mech_pool"].sum()
    pro = d["writer_pro_total"].sum()
    mech = d["writer_mech_total"].sum()
    kept = d["publisher_kept"].sum()
    headline([
        ("Total streams", f"{S['streams'].sum():,.0f}"),
        ("Publishing pools", money(pools)),
        ("Publisher keeps", money(kept)),
    ])
    st.plotly_chart(waterfall(
        ["Performance + mechanical pools", "Writers' direct PRO", "Writers' credited mechanical", "Publisher keeps"],
        [pools, -pro, -mech, kept], ["absolute", "relative", "relative", "total"],
        "Album: publishing pools to what the publisher keeps"), use_container_width=True)
    st.plotly_chart(hbar(S, "publisher_profit", "title", "Publisher profit per song",
                         colors=lambda v: TEAL if v >= 0 else RED), use_container_width=True)
    top3 = S.nlargest(3, "publisher_profit")
    writers = ", ".join(sorted({NAMES[w] for ws in top3["writers"] for w in ws}))
    top3_cards([
        {"title": r.title, "value": money(r.publisher_profit),
         "people": [NAMES[w] for w in r.writers]}
        for r in top3.itertuples()
    ])


# --- Single song views ---
def song_overview(r):
    profit = r["song_profit"]
    costs = r["song_costs"]
    headline([
        ("Total streams", f"{r['streams']:,.0f}"),
        ("Gross revenue", money(r["gross"])),
        ("Costs", money(costs)),
        ("Profit", money(profit)),
    ])
    fig = px.pie(
        names=["Music video", "Advances", "Profit"],
        values=[r["video"], r["artist_slice"] + r["writer_spend"], max(profit, 0)],
        hole=0.4, title=f"{r['title']}: where the revenue goes",
        color_discrete_sequence=[RUST, TAN, DARK],
    )
    st.plotly_chart(fig, use_container_width=True)
    hero_card(pct(r["song_return"]), "Profit over costs",
              "Made money" if profit >= 0 else "Lost money", profit >= 0, [
                  f"Profit: {money(profit)}",
                  f"Costs: {money(costs)}",
                  f"Gross revenue: {money(r['gross'])}",
              ])


def song_artist(r, d):
    slice_ = r["artist_slice"]
    cum = d[d["sid"] == r["sid"]][["date", "artist_net"]].copy()
    cum["cum_net"] = cum["artist_net"].cumsum()
    headline([
        ("Total streams", f"{r['streams']:,.0f}"),
        ("Artist royalties (net of points)", money(r["artist_net"])),
        ("Advance slice", money(slice_)),
    ])
    fig = px.line(cum, x="date", y="cum_net", title=f"{r['title']}: artist royalties vs. advance slice")
    fig.add_hline(y=slice_, line_dash="dash", line_color=DARK, annotation_text="Advance slice")
    st.plotly_chart(fig, use_container_width=True)

    net = r["artist_net"] - slice_
    if net < 0:
        fig2 = go.Figure(go.Bar(
            x=["Artist royalty", "Producer points", "Advance slice", "Shortfall"],
            y=[r["artist_royalty"], -r["producer_points"], -slice_, net],
            marker_color=[TEAL, BROWN, TAN, RED],
        ))
        fig2.update_layout(title="Shortfall: royalties do not cover the advance slice", height=380)
    else:
        fig2 = waterfall(["Artist royalty", "Producer points", "Advance slice", "Profit"],
                         [r["artist_royalty"], -r["producer_points"], -slice_, net],
                         ["absolute", "relative", "relative", "total"],
                         "Artist: royalty to profit")
    st.plotly_chart(fig2, use_container_width=True)

    hit = cum[cum["cum_net"] >= slice_]
    if hit.empty:
        when = "The song has not yet covered its advance slice."
    else:
        when = f"The song covered its advance slice on {hit['date'].iloc[0]:%b %d, %Y}."
    ret = net / slice_ * 100
    hero_card(pct(ret), "Return on the advance slice",
              "Paid back" if not hit.empty else "Still short", not hit.empty, [
                  when,
                  f"Artist net after points: {money(r['artist_net'])}",
                  f"Advance slice: {money(slice_)}",
              ])


def song_songwriter(r, wid, d):
    slice_ = r["writer_slices"][wid]
    m = writer_monthly(d, r["sid"], slice_)
    fig = go.Figure()
    fig.add_bar(x=m["month"], y=m["writer_pro_each"], name="PRO income", marker_color=TEAL)
    fig.add_bar(x=m["month"], y=m["writer_mech_each"], name="Mechanical credit (dark = applied to advance, tan = repaid)",
                marker_color=[DARK if a > 0 else TAN for a in m["mech_applied"]])
    fig.update_layout(barmode="group", title=f"{NAMES[wid]} on {r['title']}: monthly income", height=380)
    st.plotly_chart(fig, use_container_width=True)

    income = m["writer_pro_each"].sum() + m["writer_mech_each"].sum()
    profit = income - slice_
    if profit >= 0:
        st.plotly_chart(waterfall(["Writer income", "Advance slice", "Profit"],
                                  [income, -slice_, profit], ["absolute", "relative", "total"],
                                  "Writer: income to profit"), use_container_width=True)
    else:
        fig2 = go.Figure(go.Bar(x=["Writer income", "Advance slice", "Shortfall"],
                                y=[income, -slice_, profit], marker_color=[TEAL, TAN, RED]))
        fig2.update_layout(title="Writer: shortfall below zero", height=380)
        st.plotly_chart(fig2, use_container_width=True)

    hit = m[m["mech_cum"] >= slice_]
    when = (f"Mechanical credit repaid the advance slice in {hit['month'].iloc[0]:%B %Y}."
            if not hit.empty else "Mechanical credit has not yet repaid the advance slice.")
    hero_card(money(profit), "Profit after the advance slice",
              "Paid back" if not hit.empty else "Still short", not hit.empty, [
                  when,
                  f"Writer income on this song: {money(income)}",
                  f"Advance slice: {money(slice_)}",
              ])


def song_producer(r, d, S):
    m = monthly(d, r["sid"], ["producer_points"])
    fig = px.bar(m, x="month", y="producer_points", title=f"{r['title']}: producer points by month")
    fig.update_traces(marker_color=BROWN)
    st.plotly_chart(fig, use_container_width=True)
    avg = S["producer_points"].mean()
    tier_word = "above" if r["producer_points"] >= avg else "below"
    hero_card(money(r["producer_points"]), "Producer points on this song",
              "High earner" if r["producer_points"] >= avg else "Not a high earner",
              r["producer_points"] >= avg, [
                  f"Album average per song: {money(avg)}",
                  "Letter of Direction: the producer is paid regardless",
              ])


def song_label(r, S):
    fig = go.Figure(go.Bar(y=[r["title"]], x=[r["label_profit"]], orientation="h", marker_color=TEAL))
    fig.add_vline(x=r["label_spend"], line_dash="dash", line_color=DARK, annotation_text="Label spend")
    fig.update_layout(title=f"{r['title']}: label profit vs. spend", height=220,
                      margin=dict(l=10, r=10, t=50, b=10))
    st.plotly_chart(fig, use_container_width=True)
    ret = r["label_return"]
    is_top = ret >= S["label_return"].max()
    hero_card(pct(ret), "Return on the label's spend", high_tag(ret, is_top), ret > 100, [
        f"Label spent {money(r['label_spend'])} on this song",
        f"Label kept {money(r['label_kept'])}",
        f"Profit: {money(r['label_profit'])}",
    ])


def song_publisher(r):
    fig = go.Figure()
    for wid, amt in r["writer_slices"].items():
        fig.add_bar(y=["Spend"], x=[amt], name=NAMES[wid], orientation="h", marker_color=WRITER_COLORS[wid])
    fig.add_bar(y=["Profit"], x=[r["publisher_profit"]], name="Publisher profit",
                orientation="h", marker_color=DARK)
    fig.update_layout(barmode="stack", title=f"{r['title']}: publisher spend vs. profit", height=260,
                      margin=dict(l=10, r=10, t=50, b=10))
    st.plotly_chart(fig, use_container_width=True)
    ret = r["publisher_return"]
    hero_card(pct(ret), "Return on the publisher's spend", high_tag(ret, False), ret > 100, [
        f"Writer advances spent: {money(r['writer_spend'])}",
        f"Publisher kept: {money(r['publisher_kept'])}",
        f"Profit: {money(r['publisher_profit'])}",
    ])


# --- Page ---
st.set_page_config(page_title="Spider royalties", layout="wide")
st.title("Spider: who earned what")

_, _, _, _streams = load_inputs()
first_day = _streams["date"].min().date()
last_day = _streams["date"].max().date()

as_of = st.sidebar.date_input("Earnings as of", value=last_day, min_value=first_day, max_value=last_day)
t, songs, d, S = model(str(as_of))

song_choice = st.selectbox("Song", ["Whole album"] + list(S["title"]))
person_choice = st.selectbox("Person or company", list(PEOPLE))
role, pid = PEOPLE[person_choice]

if song_choice == "Whole album":
    if role == "overview":
        album_overview(t, S)
    elif role == "artist":
        album_artist(d, S)
    elif role == "songwriter":
        album_songwriter(pid, d, S)
    elif role == "producer":
        album_producer(pid, d, S)
    elif role == "label":
        album_label(d, S)
    elif role == "publisher":
        album_publisher(d, S)
else:
    r = S[S["title"] == song_choice].iloc[0]
    if role == "overview":
        song_overview(r)
    elif role == "artist":
        song_artist(r, d)
    elif role == "songwriter":
        if pid in r["writers"]:
            song_songwriter(r, pid, d)
        else:
            st.info(f"{NAMES[pid]} did not write {r['title']}.")
    elif role == "producer":
        if pid == r["producer"]:
            song_producer(r, d, S)
        else:
            st.info(f"{NAMES[pid]} did not produce {r['title']}.")
    elif role == "label":
        song_label(r, S)
    elif role == "publisher":
        song_publisher(r)