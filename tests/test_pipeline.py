import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))
import pipeline  # noqa: E402


def test_recoupable_debt_uses_share_of_each_cost():
    artist = {"advance": 150000, "recoupable": {"recording": 1.0, "music_video": 0.5}}
    costs = {"music_video_spent": 50000}
    # recording has no spend in costs, so it adds nothing; video adds half of 50,000
    assert pipeline.recoupable_debt(artist, costs) == 175000


def test_artist_balance_and_check():
    days = pd.DataFrame({
        "date": pd.to_datetime(["2026-01-01", "2026-01-02"]),
        "artist_net": [100000.0, 100000.0],
    })
    artist = {"advance": 150000, "recoupable": {}}
    account = pipeline.artist_account(days, artist, costs={})
    # debt is 150,000; cumulative net is 100,000, then 200,000
    assert account["balance"].iloc[0] == 50000
    assert account["check_to_date"].iloc[0] == 0
    assert account["balance"].iloc[1] == -50000
    assert account["check_to_date"].iloc[1] == 50000


def test_producer_unlocks_when_net_covers_advance():
    account = pd.DataFrame(
        {"cumulative_net": [90000, 150000, 160000]},
        index=pd.date_range("2026-01-01", periods=3, name="date"),
    )
    assert pipeline.producer_unlock_date(account, advance=150000) == pd.Timestamp("2026-01-02")


def test_producer_never_unlocks_if_net_stays_short():
    account = pd.DataFrame(
        {"cumulative_net": [90000, 120000]},
        index=pd.date_range("2026-01-01", periods=2, name="date"),
    )
    assert pipeline.producer_unlock_date(account, advance=150000) is None


def test_writer_credit_pays_advance_first():
    credit = pd.Series([4000.0, 4000.0, 4000.0, 4000.0],
                       index=pd.date_range("2026-01-01", periods=4))
    paid = pipeline.recoup_writer_credit(credit, advance=10000)
    # cumulative credit: 4k, 8k, 12k, 16k. Only the part above 10k is paid.
    assert list(paid) == [0, 0, 2000, 4000]


def test_writer_credit_after_advance_cleared():
    credit = pd.Series([12000.0, 3000.0], index=pd.date_range("2026-01-01", periods=2))
    paid = pipeline.recoup_writer_credit(credit, advance=10000)
    assert list(paid) == [2000, 3000]


def test_pipeline_runs_end_to_end():
    # Run from the project root, after generate_streams.py has created cache/streams.csv
    pipeline.main()
    payouts = pd.read_csv(Path("cache/payouts.csv"))
    assert not payouts["amount"].isna().any()
    assert (payouts["amount"] >= 0).all()