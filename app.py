
import streamlit as st
import biathlonresults

import pandas as pd

from datetime import datetime, timezone

from predictor import predict_race, current_season_start


# =====================================
# AUTHENTICATION
# =====================================

def check_password():

    def login_form():
        with st.form("login_form"):
            st.subheader("🔐 Biathlon Predictor Login")

            password = st.text_input(
                "Passwort",
                type="password"
            )

            submitted = st.form_submit_button(
                "Log in",
                use_container_width=True
            )

            if submitted:
                if password == st.secrets["APP_PASSWORD"]:
                    st.session_state["authenticated"] = True
                    st.rerun()
                else:
                    st.error("Incorrect password.")

    if st.session_state.get("authenticated", False):
        return True

    login_form()
    return False


st.set_page_config(
    page_title="Biathlon Predictor",
    page_icon="🏆",
    layout="centered",
)

st.markdown(
    """
    <style>
    .stApp {
        background-color: #85B6ED;
    }
    </style>
    """,
    unsafe_allow_html=True
)

if not check_password():
    st.stop()


@st.cache_data(ttl=900)
def get_upcoming_races():
    """Retrieve upcoming races in the current World Cup season."""

    _, year = current_season_start()

    season_id = (
        f"{year % 100:02d}"
        f"{(year + 1) % 100:02d}"
    )

    events = biathlonresults.events(
        season_id,
        level=biathlonresults.consts.LevelType.BMW_IBU_WC
    )

    upcoming = []

    now = datetime.now(timezone.utc)

    for event in events:

        races = biathlonresults.competitions(
            event["EventId"]
        )

        for race in races:

            start_time = race.get("StartTime")

            if not start_time:
                continue

            date = datetime.fromisoformat(
                start_time.replace("Z", "+00:00")
            )

            if date > now: # <= now:
                continue

            upcoming.append({
                "event": event,
                "race": race,
                "date": date,
            })

    upcoming.sort(key=lambda x: x["date"])

    return upcoming


# =====================================
# WEBSITE DESIGN
# =====================================

st.title("🏆 Biathlon Predictor")

st.caption(
    "Zum Gewinnen des Tippspiels"
)

st.image("https://www.xc-ski.de/wp-content/uploads/2025/12/Preuss230325la11277-985x468.jpg", width=400)

if st.button("Log out"):
    st.session_state["authenticated"] = False
    st.rerun()

st.divider()

st.subheader("1. Select competition")

try:
    upcoming = get_upcoming_races()

except Exception as e:
    st.error(
        f"Could not retrieve the World Cup schedule: {e}"
    )
    st.stop()


if not upcoming:
    st.warning(
        "No upcoming World Cup races were found "
        "in the current season."
    )
    st.stop()


# Create event selection.
event_options = {}

for item in upcoming:

    event = item["event"]

    event_id = event["EventId"]

    event_name = event["ShortDescription"]

    event_options[event_name] = event_id


selected_event_name = st.selectbox(
    "Choose World Cup event",
    list(event_options.keys()),
)

selected_event_id = event_options[
    selected_event_name
]


# Filter races belonging to selected event.
event_races = [
    item for item in upcoming
    if item["event"]["EventId"] == selected_event_id
]


race_options = {}

for item in event_races:

    race = item["race"]

    date = item["date"].astimezone()

    description = race.get(
        "ShortDescription",
        race.get("DisciplineId", "Race")
    )

    category = race.get("catId", "")

    label = (
        f"{date.strftime('%d.%m.%Y %H:%M')} "
        f"– {description} ({category})"
    )

    race_options[label] = item


selected_race_label = st.selectbox(
    "Choose race",
    list(race_options.keys()),
)

selected_item = race_options[selected_race_label]

selected_race = selected_item["race"]
selected_event = selected_item["event"]


st.info(
    f"**Selected:** {selected_event_name} – "
    f"{selected_race_label}"
)


# =====================================
# PREDICTION
# =====================================

st.divider()

st.subheader("2. Run prediction")

st.write(
    "The predictor downloads the latest historical "
    "results, trains a new XGBoost model and calculates "
    "the predicted race ranking."
)

if st.button(
    "🚀 Run prediction",
    type="primary",
    use_container_width=True,
):

    status = st.empty()

    try:

        with st.spinner(
            "Running biathlon predictor..."
        ):

            def update_status(message):
                status.info(f"⏳ {message}")

            results, training_rows = predict_race(
                selected_race,
                selected_event,
                progress=update_status,
            )

        status.success("Prediction completed successfully!")

        st.divider()

        st.subheader("🥇 Predicted race ranking")

        st.caption(
            f"Training observations: {training_rows:,} "
            f"| Predicted athletes: {len(results)}"
        )

        display = results[
            [
                "Predicted_Rank",
                "athlete",
                "nat",
                "Score",
            ]
        ].copy()

        display.columns = [
            "Rank",
            "Athlete",
            "Country",
            "Score",
        ]

        display["Score"] = display["Score"].round(3)

        st.dataframe(
            display,
            use_container_width=True,
            hide_index=True,
            height=600,
        )

        # Download prediction as CSV.
        csv = display.to_csv(index=False).encode("utf-8")

        st.download_button(
            "📥 Download predictions (CSV)",
            data=csv,
            file_name="biathlon_prediction.csv",
            mime="text/csv",
            use_container_width=True,
        )

    except Exception as e:

        status.error(
            f"Prediction failed: {e}"
        )

        st.exception(e)


st.divider()

st.caption(
    "Biathlon Predictor | Data: biathlonresults.com "
    "| Model: XGBRanker"
)
