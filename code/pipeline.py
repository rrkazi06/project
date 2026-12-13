"""Turn the synthetic streams into dollars for the fictional album.

Writes these files to cache/:
  gross_by_song_day.csv  gross revenue and its pools, per song per day
  payouts.csv            one line per person, song, day, and income stream
  artist_account.csv     the artist's recoupment balance and check, per day
  writer_account.csv     each writer's mechanical credit, advance, and paid amount, per day

Run after generate_streams.py: python code/pipeline.py
"""
import json
from pathlib import Path

import pandas as pd

DATA = Path("data")
CACHE = Path("cache")
ARTIST_ID = "1001"
LABEL_ID = "5001"
RELEASE = "2025-12-07"


def load_inputs():
    album = json.loads((DATA / "album.json").read_text())
    deal = json.loads((DATA / "deal_terms.json").read_text())
    costs = json.loads((DATA / "costs.json").read_text())
    streams = pd.read_csv(CACHE / "streams.csv", parse_dates=["date"])
    streams["song_id"] = streams["song_id"].astype(str)
    return album, deal, costs, streams


def gross_by_song_day(streams, deal):
    """Gross DSP revenue and its pools, for each song and day."""
    s, comp = deal["streaming"], deal["composition"]
    df = streams.copy()
    df["gross"] = df["streams"] * s["per_stream_rate"]
    df["label_pool"] = df["gross"] * s["label_share_of_pool"]
    df["mechanical_pool"] = df["gross"] * comp["mechanical_share"]
    df["performance_pool"] = df["gross"] * comp["performance_share"]
    return df


def artist_and_producer_money(df, album, deal):
    """Artist royalty, producer points, and the artist's net after producer points."""
    producer_of = {str(s["id"]): str(s["producer"]) for s in album["songs"]}
    points = df["song_id"].map(producer_of).map(lambda p: deal["producers"][p]["points"])
    rate = deal["artist"][ARTIST_ID]["royalty_rate"]
    df["artist_royalty"] = df["label_pool"] * rate
    df["producer_points"] = df["label_pool"] * points
    df["artist_net"] = df["artist_royalty"] - df["producer_points"]
    return df


def recoupable_debt(artist, costs):
    """The advance (100% recoupable) plus each cost in costs.json times its share.
    Recording has no entry in costs.json because the advance covers it, so it adds 0."""
    debt = artist["advance"]
    for item, share in artist["recoupable"].items():
        debt += costs.get(f"{item}_spent", 0) * share
    return debt


def artist_account(days, artist, costs):
    """Cumulative net royalties, what is recoupable, the balance, and the check to date."""
    cumulative = days.groupby("date")["artist_net"].sum().cumsum()
    debt = recoupable_debt(artist, costs)
    account = pd.DataFrame({"cumulative_net": cumulative})
    account["recoupable_debt"] = debt
    account["balance"] = debt - account["cumulative_net"]  # positive means the artist still owes
    account["check_to_date"] = (account["cumulative_net"] - debt).clip(lower=0)
    return account


def producer_unlock_date(account, advance):
    """Producer points unlock once the artist's net royalties cover the advance."""
    unlocked = account.index[account["cumulative_net"] >= advance]
    return unlocked[0] if len(unlocked) else None


def recoup_writer_credit(credit, advance):
    """Mechanical credit pays down the writer's advance first. Only the rest is paid out.
    credit: a daily series of one writer's mechanical credit, in date order."""
    paid_to_date = (credit.cumsum() - advance).clip(lower=0)
    return paid_to_date.diff().fillna(paid_to_date)


def label_publisher_producer_lines(days, album, deal, unlock):
    """Artist, label, publisher, and producer lines. Writer lines are built separately."""
    frames = []

    def add(frame, person, stream, amount):
        frames.append(pd.DataFrame({
            "date": frame["date"],
            "song_id": frame["song_id"],
            "person_id": person,
            "income_stream": stream,
            "amount": amount,
        }))

    add(days, ARTIST_ID, "artist_royalty", days["artist_net"])
    add(days, LABEL_ID, "label_receipts", days["label_pool"])

    for song in album["songs"]:
        sid = str(song["id"])
        day = days[days["song_id"] == sid]

        for pub_id in {deal["writers"][w["id"]]["publisher"] for w in song["writers"]}:
            pub = deal["publisher"][pub_id]
            add(day, pub_id, "publisher_performance",
                day["performance_pool"] * (1 - pub["performance_writer_direct_share"]))
            add(day, pub_id, "publisher_mechanical",
                day["mechanical_pool"] * (1 - pub["mechanical_writer_credit_rate"]))

        producer = str(song["producer"])
        pts = day["label_pool"] * deal["producers"][producer]["points"]
        if unlock is not None:
            pts = pts.where(day["date"] >= unlock, 0)
        else:
            pts = pts * 0
        add(day, producer, "producer_points", pts)

    return pd.concat(frames, ignore_index=True)


def writer_accounts(days, album, deal):
    """Per writer: performance goes straight out, and mechanical credit pays down the advance first.
    Returns the writer payout lines and the writer account by date."""
    perf, credit = [], {}
    for song in album["songs"]:
        sid = str(song["id"])
        day = days[days["song_id"] == sid]
        for w in song["writers"]:
            pub = deal["publisher"][deal["writers"][w["id"]]["publisher"]]
            share = w["split"] / 100
            perf.append(pd.DataFrame({
                "date": day["date"],
                "song_id": sid,
                "person_id": w["id"],
                "income_stream": "performance_direct",
                "amount": day["performance_pool"] * pub["performance_writer_direct_share"] * share,
            }))
            mech = day["mechanical_pool"] * pub["mechanical_writer_credit_rate"] * share
            credit.setdefault(w["id"], []).append(pd.DataFrame({"date": day["date"], "credit": mech}))

    paid_lines, accounts = [], []
    for writer_id, parts in credit.items():
        daily = pd.concat(parts).groupby("date")["credit"].sum()
        advance = deal["writers"][writer_id]["advance"]
        paid = recoup_writer_credit(daily, advance)
        paid_lines.append(pd.DataFrame({
            "date": paid.index,
            "song_id": "",
            "person_id": writer_id,
            "income_stream": "mechanical_paid",
            "amount": paid.values,
        }))
        accounts.append(pd.DataFrame({
            "date": daily.index,
            "writer_id": writer_id,
            "credit_to_date": daily.cumsum().values,
            "advance": advance,
            "paid_to_date": paid.cumsum().values,
        }))

    lines = pd.concat(perf + paid_lines, ignore_index=True)
    return lines, pd.concat(accounts, ignore_index=True)


def advance_lines(artist, deal):
    """Advances paid out on the release date. These are money out, not earnings."""
    rows = [{"date": pd.Timestamp(RELEASE), "song_id": "", "person_id": ARTIST_ID,
             "income_stream": "advance_paid", "amount": artist["advance"]}]
    rows += [{"date": pd.Timestamp(RELEASE), "song_id": "", "person_id": wid,
              "income_stream": "advance_paid", "amount": w["advance"]}
             for wid, w in deal["writers"].items()]
    return pd.DataFrame(rows)


def main():
    album, deal, costs, streams = load_inputs()
    CACHE.mkdir(exist_ok=True)

    days = artist_and_producer_money(gross_by_song_day(streams, deal), album, deal)
    days.to_csv(CACHE / "gross_by_song_day.csv", index=False)

    artist = deal["artist"][ARTIST_ID]
    account = artist_account(days, artist, costs)
    account.to_csv(CACHE / "artist_account.csv")
    unlock = producer_unlock_date(account, artist["advance"])

    main_lines = label_publisher_producer_lines(days, album, deal, unlock)
    writer_lines, writer_account = writer_accounts(days, album, deal)
    writer_account.to_csv(CACHE / "writer_account.csv", index=False)

    payouts = pd.concat([main_lines, writer_lines, advance_lines(artist, deal)], ignore_index=True)
    payouts["amount"] = payouts["amount"].round(2)
    payouts.to_csv(CACHE / "payouts.csv", index=False)

    print("Producer points unlock on:", unlock)
    print("Artist check to date at end of period:", round(account["check_to_date"].iloc[-1], 2))
    print("Artist balance at end of period:", round(account["balance"].iloc[-1], 2))
    print(writer_account.groupby("writer_id")[["credit_to_date", "paid_to_date"]].last().round(2))


if __name__ == "__main__":
    main()