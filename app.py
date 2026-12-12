from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Hotel Cancellation Risk", page_icon="🏨", layout="centered")

st.markdown("""
<style>
.block-container {padding-top: 2rem; max-width: 900px;}
.result-card {border-radius: 14px; padding: 22px 26px; margin: 10px 0 18px 0; color: #1f2937;}
.result-card h2 {margin: 0 0 4px 0; font-size: 1.7rem;}
.result-card p {margin: 4px 0; font-size: 1.02rem;}
.low {background: #e7f6ec; border-left: 8px solid #2e9e5b;}
.medium {background: #fff6e0; border-left: 8px solid #e0a100;}
.high {background: #fde8e8; border-left: 8px solid #d64545;}
</style>
""", unsafe_allow_html=True)

# ---------- load the saved pipeline ----------
model_path = Path(__file__).parent / "models" / "hotel_model.joblib"
if not model_path.exists():
    st.error("Model file models/hotel_model.joblib not found. Run Hotel_Cancellation_Project.ipynb first.")
    st.stop()
saved = joblib.load(model_path)
model, meta = saved["classification"], saved["metadata"]
cats, bounds, ref = meta["categories"], meta["bounds"], meta["reference"]

# friendly names for the explanation
names = {"lead_time": "Days booked in advance", "stays_in_weekend_nights": "Weekend nights", "stays_in_week_nights": "Week nights",
         "adults": "Adults", "children": "Children", "babies": "Babies", "previous_cancellations": "Previous cancellations",
         "previous_bookings_not_canceled": "Previous completed stays", "days_in_waiting_list": "Days on waiting list",
         "adr": "Price per night", "required_car_parking_spaces": "Parking spaces", "total_of_special_requests": "Special requests",
         "is_repeated_guest": "Repeat guest", "has_agent": "Booked via travel agent", "has_company": "Booked by a company",
         "hotel": "Hotel", "arrival_date_month": "Arrival month", "meal": "Meal plan", "market_segment": "How it was booked",
         "distribution_channel": "Sales channel", "reserved_room_type": "Room type", "deposit_type": "Deposit",
         "customer_type": "Customer type", "total_nights": "Total nights", "total_guests": "Total guests"}

# ---------- example bookings (fill the form with one click) ----------
months = ["January", "February", "March", "April", "May", "June", "July", "August",
          "September", "October", "November", "December"]
defaults = {"hotel": ref["hotel"], "month": ref["arrival_date_month"], "lead_time": None, "adr": None, "weekend": 1, "week": 2,
            "adults": 2, "children": 0, "babies": 0, "deposit": ref["deposit_type"], "segment": ref["market_segment"],
            "requests": 0, "parking": 0, "channel": ref["distribution_channel"], "customer": ref["customer_type"],
            "meal": ref["meal"], "room": ref["reserved_room_type"], "repeated": False, "prev_cancel": 0, "prev_ok": 0,
            "waiting": 0, "agent": True, "company": False}
risky = {**defaults, "hotel": "City Hotel", "lead_time": 200, "adr": 90.0, "deposit": "Non Refund", "segment": "Groups"}
safe = {**defaults, "hotel": "Resort Hotel", "lead_time": 5, "adr": 120.0, "segment": "Direct", "channel": "Direct",
        "agent": False, "parking": 1, "requests": 2}
for k, v in defaults.items():
    st.session_state.setdefault(k, v)

def fill(example):
    st.session_state.update(example)

# ---------- header ----------
st.title("🏨 Will this booking be cancelled?")
st.write("Enter a hotel booking and the model estimates its **cancellation risk** and explains **why**. "
         "Use it to decide which guests to remind or how many extra rooms to sell.")

tab_predict, tab_model = st.tabs(["🔮 Predict", "📊 About the model"])

# drawn first so it still shows when the prediction tab stops on an input error
with tab_model:
    st.subheader("How good is the model?")
    st.write(f"Model: **{meta['model_name']}** (tuned), tested on 17,445 bookings it never saw during training.")
    m = meta["metrics"]
    c1, c2, c3 = st.columns(3)
    c1.metric("Cancellations caught (recall)", f"{m['Recall']:.0%}")
    c2.metric("Alarms that were correct (precision)", f"{m['Precision']:.0%}")
    c3.metric("Ranking quality (ROC-AUC)", f"{m['ROC AUC']:.2f}")
    c1.metric("F1 score", f"{m['F1']:.2f}")
    c2.metric("Accuracy", f"{m['Accuracy']:.0%}")

    st.subheader("What matters most overall?")
    imp = meta["importance"].sort_values().tail(10)
    imp.index = [names[f] for f in imp.index]
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.barh(imp.index, imp.values, color="#3b6fb6")
    ax.set_xlabel("Drop in F1 when this detail is shuffled (permutation importance)")
    ax.spines[["top", "right"]].set_visible(False)
    plt.tight_layout()
    st.pyplot(fig)

    st.subheader("Limitations")
    st.markdown("- Trained on **two hotels in Portugal (2015–2017)**; other hotels may behave differently.\n"
                "- *Non Refund* deposits are cancelled very often here because of tour-operator group bookings — specific to these hotels.\n"
                "- Decision support only: use it for reminders and overbooking, **never** to refuse or penalise guests.")


with tab_predict:
    st.caption("Try an example, or fill in your own booking:")
    b1, b2, b3 = st.columns(3)
    b1.button("🔴 Risky example", on_click=fill, args=(risky,), use_container_width=True)
    b2.button("🟢 Safe example", on_click=fill, args=(safe,), use_container_width=True)
    b3.button("↺ Clear form", on_click=fill, args=(defaults,), use_container_width=True)

    with st.form("booking"):
        st.markdown("##### 1️⃣ The stay")
        c1, c2 = st.columns(2)
        c1.selectbox("Hotel", cats["hotel"], key="hotel")
        c2.selectbox("Arrival month", [m for m in months if m in cats["arrival_date_month"]], key="month")
        c1.number_input("Days booked in advance *", min_value=0, max_value=1000, step=1, key="lead_time",
                        placeholder="e.g. 30", help="Number of days between making the booking and arriving.")
        c2.number_input("Price per night (EUR) *", min_value=0.0, max_value=1000.0, step=5.0, key="adr", placeholder="e.g. 100")
        c1.number_input("Weekend nights (Sat/Sun)", min_value=0, max_value=30, key="weekend")
        c2.number_input("Week nights (Mon–Fri)", min_value=0, max_value=60, key="week")

        st.markdown("##### 2️⃣ The guests")
        c1, c2, c3 = st.columns(3)
        c1.number_input("Adults", min_value=0, max_value=20, key="adults")
        c2.number_input("Children", min_value=0, max_value=10, key="children")
        c3.number_input("Babies", min_value=0, max_value=10, key="babies")

        st.markdown("##### 3️⃣ The booking")
        c1, c2 = st.columns(2)
        c1.selectbox("Deposit", cats["deposit_type"], key="deposit",
                     help="Non Refund = the guest paid and cannot get the money back.")
        c2.selectbox("How it was booked", cats["market_segment"], key="segment",
                     help="Online TA = booking website, Offline TA/TO = travel agency / tour operator, Direct = with the hotel.")
        c1.number_input("Special requests (e.g. high floor, extra bed)", min_value=0, max_value=10, key="requests")
        c2.number_input("Parking spaces needed", min_value=0, max_value=10, key="parking")

        with st.expander("More details (optional — typical values are already filled in)"):
            c1, c2 = st.columns(2)
            c1.selectbox("Sales channel", cats["distribution_channel"], key="channel")
            c2.selectbox("Customer type", cats["customer_type"], key="customer",
                         help="Transient = individual, Transient-Party = linked to other bookings, Group, Contract.")
            c1.selectbox("Meal plan", cats["meal"], key="meal", help="BB breakfast, HB half board, FB full board, SC none.")
            c2.selectbox("Room type (code)", cats["reserved_room_type"], key="room")
            c1.number_input("Guest's previous cancellations", min_value=0, max_value=100, key="prev_cancel")
            c2.number_input("Guest's previous completed stays", min_value=0, max_value=100, key="prev_ok")
            c1.number_input("Days on waiting list", min_value=0, max_value=500, key="waiting")
            c2.checkbox("Repeat guest", key="repeated")
            c2.checkbox("Booked through a travel agent", key="agent")
            c2.checkbox("Booked by a company", key="company")

        submitted = st.form_submit_button("Check cancellation risk", type="primary", use_container_width=True)

    if submitted:
        s = st.session_state
        row = {"lead_time": s.lead_time, "stays_in_weekend_nights": s.weekend, "stays_in_week_nights": s.week,
               "adults": s.adults, "children": s.children, "babies": s.babies, "previous_cancellations": s.prev_cancel,
               "previous_bookings_not_canceled": s.prev_ok, "days_in_waiting_list": s.waiting, "adr": s.adr,
               "required_car_parking_spaces": s.parking, "total_of_special_requests": s.requests,
               "is_repeated_guest": int(s.repeated), "has_agent": int(s.agent), "has_company": int(s.company),
               "hotel": s.hotel, "arrival_date_month": s.month, "meal": s.meal, "market_segment": s.segment,
               "distribution_channel": s.channel, "reserved_room_type": s.room, "deposit_type": s.deposit,
               "customer_type": s.customer}

        # ---------- validation ----------
        errors, warnings = [], []
        for name, value in row.items():
            if value is None:
                errors.append(f"**{names[name]}** is required.")
        for name in meta["numeric"]:
            value = row[name]
            if value is not None and value < 0:
                errors.append(f"**{names[name]}** cannot be negative.")
            elif value is not None and not bounds[name][0] <= value <= bounds[name][1]:
                warnings.append(f"{names[name]} = {value:g} is outside the training range "
                                f"({bounds[name][0]:g}–{bounds[name][1]:g}), so the result is less reliable.")
        for name, allowed in cats.items():
            if row[name] not in allowed:
                errors.append(f"**{names[name]}** has an unknown value '{row[name]}'.")
        if s.adults + s.children + s.babies == 0:
            errors.append("A booking needs **at least one guest**.")
        if s.adults == 0 and s.children + s.babies > 0:
            warnings.append("Children/babies without adults is unusual — please check.")
        if errors:
            st.error("Please fix the following:\n\n" + "\n".join(f"- {e}" for e in errors))
            st.stop()

        # same engineered features as the notebook
        row["total_nights"] = s.weekend + s.week
        row["total_guests"] = s.adults + s.children + s.babies
        X = pd.DataFrame([row])
        missing_cols = [f for f in meta["features"] if f not in X.columns]
        if missing_cols:
            st.error(f"Input does not match the trained feature schema: missing {missing_cols}")
            st.stop()
        X = X[meta["features"]]   # identical column order to training

        try:
            score = model.predict_proba(X)[0, 1]
        except Exception as exc:
            st.error(f"Prediction failed: {exc}")
            st.stop()

        for w in warnings:
            st.warning(w)

        # ---------- result card ----------
        if score >= .5:
            level, css, action = "HIGH risk", "high", "Likely to cancel → send a reminder / ask for confirmation, and count this room in the overbooking buffer."
        elif score >= .3:
            level, css, action = "MEDIUM risk", "medium", "Could go either way → a friendly reminder a few days before arrival is a good idea."
        else:
            level, css, action = "LOW risk", "low", "Likely to arrive → no action needed."
        st.markdown(f"""<div class="result-card {css}"><h2>{level} &nbsp;·&nbsp; score {score:.2f}</h2>
                    <p>{action}</p></div>""", unsafe_allow_html=True)
        st.progress(float(score))
        st.caption("Score from 0 (will arrive) to 1 (will cancel). It ranks bookings well, but it is a model score, not an exact probability.")

        # ---------- local explanation: one-feature replacement ----------
        changes = {}
        for f in meta["features"]:
            changed = X.copy()
            changed[f] = ref[f]
            changes[f] = score - model.predict_proba(changed)[0, 1]
        changes = pd.Series(changes)
        top = changes[changes.abs().sort_values(ascending=False).index[:6]]
        top = top[top.abs() > .005]

        st.subheader("Why this result?")
        units = {"lead_time": " days", "adr": " EUR", "stays_in_weekend_nights": " nights", "stays_in_week_nights": " nights",
                 "total_nights": " nights", "days_in_waiting_list": " days"}
        yes_no = {"is_repeated_guest": ("The guest has stayed here before", "The guest is new"),
                  "has_agent": ("Booked through a travel agent", "Not booked through a travel agent"),
                  "has_company": ("Booked by a company", "Not booked by a company")}

        def say(f, value):   # turn a feature value into a short sentence
            if f in yes_no:
                return yes_no[f][0] if value == 1 else yes_no[f][1]
            return f"{names[f]}: {value if isinstance(value, str) else f'{value:g}'}{units.get(f, '')}"

        def usual(f):   # the most common value, as a short text
            if f in yes_no:
                return "Yes" if ref[f] == 1 else "No"
            return ref[f] if isinstance(ref[f], str) else f"{ref[f]:g}{units.get(f, '')}"

        reasons = top[top.abs() >= .01]
        if reasons.empty:
            st.info("This booking looks like a normal booking. No single detail changes the risk much.")
        else:
            main = reasons[reasons > 0].index[0] if score >= .5 and (reasons > 0).any() else \
                   reasons[reasons < 0].index[0] if score < .5 and (reasons < 0).any() else reasons.index[0]
            st.markdown(f"**Main reason for {level}:** {say(main, X.iloc[0][main])}")
        groups = [(reasons[reasons > 0], "⚠️ What makes it **more** likely to cancel", "#d64545"),
                  (reasons[reasons < 0], "✅ What makes it **less** likely to cancel", "#2e9e5b")]
        if score < .5:   # show first the reasons that explain the result
            groups = groups[::-1]
        for group, title, color in groups:
            if group.empty:
                continue
            st.markdown(f"##### {title}")
            for f, v in group.items():
                effect = "Big effect" if abs(v) >= .10 else "Medium effect" if abs(v) >= .03 else "Small effect"
                direction = "go down" if v > 0 else "go up"
                width = min(100, abs(v) / reasons.abs().max() * 100)
                st.markdown(f"""<div style="border:1px solid #e5e7eb;border-left:6px solid {color};border-radius:10px;padding:12px 16px;margin-bottom:10px;">
<div style="display:flex;justify-content:space-between;align-items:center;">
<span style="font-size:1.05rem;font-weight:600;">{say(f, X.iloc[0][f])}</span>
<span style="background:{color}1a;color:{color};border-radius:20px;padding:2px 10px;font-size:.85rem;font-weight:600;">{effect}</span></div>
<div style="color:#4b5563;font-size:.93rem;margin:6px 0 8px 0;">If it were the usual <b>{usual(f)}</b>, the risk would
{direction} from <b>{score:.2f}</b> to <b>{score - v:.2f}</b>.</div>
<div style="background:#f1f3f6;border-radius:6px;height:8px;"><div style="background:{color};width:{width:.0f}%;height:8px;border-radius:6px;"></div></div>
</div>""", unsafe_allow_html=True)
        st.caption("How this works: we change one detail at a time to its most common value and see how the risk changes. "
                   "This shows what the model pays attention to, not cause and effect.")
