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