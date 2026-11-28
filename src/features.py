"""Load, clean and build features for the Kaggle Medical Appointment No Shows data."""
from pathlib import Path

import numpy as np
import pandas as pd

RENAME = {
    "PatientId": "patient_id", "AppointmentID": "appointment_id", "Gender": "gender",
    "ScheduledDay": "scheduled_day", "AppointmentDay": "appointment_day", "Age": "age",
    "Neighbourhood": "neighbourhood", "Scholarship": "scholarship", "Hipertension": "hypertension",
    "Diabetes": "diabetes", "Alcoholism": "alcoholism", "Handcap": "handicap",
    "SMS_received": "sms_received", "No-show": "no_show",
}

FEATURES = ["lead_days", "same_day", "age", "female", "scholarship", "hypertension", "diabetes",
            "alcoholism", "handicap", "sms_received", "prior_appts", "prior_no_shows",
            "weekday_Tue", "weekday_Wed", "weekday_Thu", "weekday_Fri", "weekday_Sat"]


def load_clean(path) -> pd.DataFrame:
    """Read the raw CSV, fix names and types, and drop impossible rows."""
    # Read IDs as text: 5 IDs contain decimals, which would turn the whole column into floats
    df = pd.read_csv(path, dtype={"PatientId": str}).rename(columns=RENAME)
    df["scheduled_day"] = pd.to_datetime(df["scheduled_day"]).dt.tz_localize(None)
    df["appointment_day"] = pd.to_datetime(df["appointment_day"]).dt.tz_localize(None)
    df["no_show"] = (df["no_show"] == "Yes").astype(int)   # 1 = patient did NOT come
    df["lead_days"] = (df["appointment_day"] - df["scheduled_day"].dt.normalize()).dt.days
    # Drop impossible rows: 1 negative age, 5 booked "after" the appointment
    bad = (df["age"] < 0) | (df["lead_days"] < 0)
    return df.loc[~bad].reset_index(drop=True)

def add_history(df: pd.DataFrame) -> pd.DataFrame:
    """Count each patient's EARLIER appointments and no-shows.
    Only days before the appointment count, so the model never sees today's answer (no leakage)."""
    daily = (df.groupby(["patient_id", "appointment_day"])
               .agg(n=("no_show", "size"), ns=("no_show", "sum"))
               .reset_index()
               .sort_values(["patient_id", "appointment_day"]))
    grp = daily.groupby("patient_id")
    daily["prior_appts"] = grp["n"].cumsum() - daily["n"]
    daily["prior_no_shows"] = grp["ns"].cumsum() - daily["ns"]
    return df.merge(daily[["patient_id", "appointment_day", "prior_appts", "prior_no_shows"]],
                    on=["patient_id", "appointment_day"], how="left")


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add model-ready columns. Everything here is known when the appointment is booked."""
    df = add_history(df)
    df["same_day"] = (df["lead_days"] == 0).astype(int)
    df["female"] = (df["gender"] == "F").astype(int)
    df["weekday"] = df["appointment_day"].dt.day_name().str[:3]
    for day in ["Tue", "Wed", "Thu", "Fri", "Sat"]:                 # Monday is the baseline
        df[f"weekday_{day}"] = (df["weekday"] == day).astype(int)
    return df


def time_split(df: pd.DataFrame, cutoff: str = "2016-05-30"):
    """Train on earlier appointments, test on later ones, like using the model on next month's schedule."""
    cut = pd.Timestamp(cutoff)
    return df[df["appointment_day"] < cut].copy(), df[df["appointment_day"] >= cut].copy()