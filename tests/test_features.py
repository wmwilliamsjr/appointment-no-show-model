"""Run with:  pytest -q"""
import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from features import add_history, build_features, load_clean, time_split  # noqa: E402

RAW = """PatientId,AppointmentID,Gender,ScheduledDay,AppointmentDay,Age,Neighbourhood,Scholarship,Hipertension,Diabetes,Alcoholism,Handcap,SMS_received,No-show
1,101,F,2016-04-20T08:00:00Z,2016-05-02T00:00:00Z,30,A,0,0,0,0,0,1,Yes
1,102,F,2016-05-02T09:00:00Z,2016-05-09T00:00:00Z,30,A,0,0,0,0,0,0,No
1,103,F,2016-05-09T10:00:00Z,2016-05-16T00:00:00Z,30,A,0,0,0,0,0,1,Yes
2,201,M,2016-05-31T07:00:00Z,2016-05-31T00:00:00Z,45,B,0,1,0,0,0,0,No
3,301,M,2016-05-10T07:00:00Z,2016-05-04T00:00:00Z,50,B,0,0,0,0,0,0,No
4,401,F,2016-05-01T07:00:00Z,2016-05-03T00:00:00Z,-1,C,0,0,0,0,0,0,No
"""


@pytest.fixture
def df(tmp_path):
    f = tmp_path / "raw.csv"
    f.write_text(RAW)
    return load_clean(f)


def test_cleaning_drops_impossible_rows(df):
    assert len(df) == 4                                   # negative lead time and age -1 removed
    assert set(df["appointment_id"]) == {101, 102, 103, 201}


def test_no_show_is_one_for_yes(df):
    assert df.set_index("appointment_id")["no_show"].to_dict() == {101: 1, 102: 0, 103: 1, 201: 0}


def test_lead_days_counts_calendar_days(df):
    lead = df.set_index("appointment_id")["lead_days"]
    assert lead[101] == 12 and lead[201] == 0             # same-day booking = 0

def test_history_uses_only_earlier_appointments(df):
    h = add_history(df).set_index("appointment_id")
    assert h.loc[101, ["prior_appts", "prior_no_shows"]].tolist() == [0, 0]
    assert h.loc[102, ["prior_appts", "prior_no_shows"]].tolist() == [1, 1]
    assert h.loc[103, ["prior_appts", "prior_no_shows"]].tolist() == [2, 1]   # its own no-show is NOT counted


def test_build_features_and_time_split(df):
    full = build_features(df)
    assert full.set_index("appointment_id").loc[201, "same_day"] == 1
    train, test = time_split(full, "2016-05-30")
    assert set(test["appointment_id"]) == {201}
    assert train["appointment_day"].max() < pd.Timestamp("2016-05-30")