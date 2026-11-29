"""Collect household details and request a forecast from the MP225 API."""

import math
import os

import httpx
import streamlit as st


def estimate_usage(household):
    base_url = os.getenv("MP225_API_URL", "http://127.0.0.1:8000").rstrip("/")
    response = httpx.post(f"{base_url}/predict", json=household, timeout=8.0)
    response.raise_for_status()
    result = response.json()
    value = result.get("prediction") if isinstance(result, dict) else None
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError("The prediction service did not return a finite number.")
    return value


def show_estimate(household):
    with st.spinner("Estimating electricity use…"):
        try:
            prediction = estimate_usage(household)
        except httpx.TimeoutException:
            st.error("The prediction service took too long to respond. Try again.")
            return
        except httpx.RequestError:
            st.error("Can't reach the prediction service. Start the API and try again.")
            return
        except httpx.HTTPStatusError as error:
            if error.response.status_code == 422:
                st.error("The service rejected some details. Check the inputs and try again.")
            else:
                st.error("The prediction service is unavailable. Try again once it's ready.")
            return
        except ValueError:
            st.error("The service returned an invalid estimate. Try again.")
            return

    st.metric(
        "Estimated electricity use this month", f"{prediction:,.1f} kWh",
        label_visibility="collapsed",
    )


st.set_page_config(page_title="Guwahati electricity forecast", layout="wide")
st.html("""
<style>
.stMainBlockContainer {
    max-width: 70rem;
}
[data-testid="stCaptionContainer"] {
    color: #4f655b;
    opacity: 1;
}
@media (max-width: 40rem) {
    .stMainBlockContainer {
        padding-top: 4.5rem;
    }
    .stMainBlockContainer h1 {
        font-size: 2rem;
        line-height: 1.2;
    }
}
</style>
""")

st.title("Guwahati electricity forecast")
st.markdown("Estimate a household’s electricity use for the full month.")

details, result = st.columns([3, 2], gap="large")
with details, st.form("household"):
    st.subheader("Household details")
    st.caption("The form starts with example values. Edit them to match your household.")
    home, energy = st.columns(2, gap="medium")
    with home:
        rooms = st.number_input("Rooms", min_value=1, value=3, step=1)
        members = st.number_input("Residents", min_value=1, value=4, step=1)
        area = st.number_input("Floor area (sq ft)", min_value=1, value=900, step=50)
        connection = st.selectbox(
            "Connection type",
            options=["domestic", "domestic_plus", "shop_cum_home"],
            format_func={
                "domestic": "Domestic",
                "domestic_plus": "Domestic plus",
                "shop_cum_home": "Shop and home",
            }.__getitem__,
        )
    with energy:
        ac_hours = st.number_input(
            "AC hours per day", min_value=0.0, max_value=24.0, value=4.5, step=0.5
        )
        temperature = st.number_input(
            "Average monthly temperature (°C)", value=28.5, step=0.5
        )
        solar = st.number_input(
            "Rooftop solar (kW)", min_value=0.0, max_value=8.5, value=2.0, step=0.1
        )
        feeder = st.selectbox("Power feeder", options=["Feeder-1", "Feeder-2", "Feeder-3"])
    submitted = st.form_submit_button("Estimate electricity use", type="primary", width="stretch")

with result, st.container(border=True):
    st.subheader("Monthly estimate")
    if submitted:
        show_estimate({
            "rooms": rooms,
            "members": members,
            "ac_hours_per_day": ac_hours,
            "avg_temp_c": temperature,
            "house_area_sqft": area,
            "solar_kw": solar,
            "connection": connection,
            "feeder": feeder,
        })
    else:
        st.markdown("Submit the household details to see the estimated usage in kWh.")
