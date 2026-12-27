"""A320 mini FMC. Educational project only, NOT for real flight."""
import numpy as np
import streamlit as st

# Aircraft data. MTOW/MZFW: Airbus weight variant WV000.
# Other values are typical or simplified: cite or replace them in your research.
A320 = {
    "oew": 42600, "mtow": 73500, "mzfw": 60500,
    "max_pax": 180, "pax_kg": 84, "max_cargo": 9400, "max_fuel": 18700,
    # Simplified temperature limit
    "ref_temp": 30, "kg_lost_per_deg": 200,
    # APPROXIMATE speeds (knots) at each weight, not Airbus performance data
    "weights": [45000, 55000, 65000, 75000],
    "speeds": {
        "1+F": {"V1": [115, 128, 138, 149], "VR": [116, 129, 140, 152], "V2": [122, 134, 144, 155]},
        "2":   {"V1": [112, 124, 134, 145], "VR": [113, 125, 136, 148], "V2": [119, 130, 140, 151]},
        "3":   {"V1": [110, 121, 131, 142], "VR": [111, 122, 133, 145], "V2": [117, 127, 137, 148]},
    },
}
DEFAULTS = {"pax": 150, "cargo": 2000, "fuel": 6000, "flaps": "1+F", "oat": 15}


# ---------- 2. Calculations ----------
def max_takeoff_weight(oat):
    hot = max(0, oat - A320["ref_temp"])
    return A320["mtow"] - hot * A320["kg_lost_per_deg"]


def weights(pax, cargo, fuel):
    zfw = A320["oew"] + pax * A320["pax_kg"] + cargo
    return zfw, zfw + fuel


def v_speeds(ttw, flaps):
    return {name: round(float(np.interp(ttw, A320["weights"], values)))
            for name, values in A320["speeds"][flaps].items()}


def reset():
    st.session_state.update(DEFAULTS)


st.set_page_config(page_title="A320 Mini FMC", page_icon="✈️")
for key, value in DEFAULTS.items():
    st.session_state.setdefault(key, value)

st.title("A320 Mini FMC")
st.caption("School project. Not for real flight planning.")

# ---------- 1. Inputs ----------
left, right = st.columns(2)
left.number_input("Passengers", 0, A320["max_pax"], step=1, key="pax")
left.number_input("Cargo (kg)", 0, A320["max_cargo"], step=100, key="cargo")
left.number_input("Fuel (kg)", 0, A320["max_fuel"], step=100, key="fuel")
right.selectbox("Flap setting", list(A320["speeds"]), key="flaps")
right.number_input("Outside air temperature (°C)", -40, 55, step=1, key="oat")

zfw, ttw = weights(st.session_state.pax, st.session_state.cargo, st.session_state.fuel)
mtow = max_takeoff_weight(st.session_state.oat)

# ---------- 3. Feedback ----------
a, b, c = st.columns(3)
a.metric("TTW", f"{ttw:,} kg")
b.metric("MTOW", f"{mtow:,} kg")
c.metric("Margin", f"{mtow - ttw:,} kg")

ratio = ttw / mtow
colour = "#d62728" if ratio > 1 else "#f0a000" if ratio > 0.9 else "#2ca02c"
st.markdown(
    f'<div style="background:#8884;border-radius:6px;height:22px">'
    f'<div style="width:{min(ratio, 1):.1%};background:{colour};height:22px;'
    f'border-radius:6px"></div></div><p>{ratio:.1%} of MTOW</p>',
    unsafe_allow_html=True,
)

problems = []
if ttw > mtow:
    problems.append(f"OVERWEIGHT: TTW is {ttw - mtow:,} kg above MTOW.")
if zfw > A320["mzfw"]:
    problems.append(f"ZERO FUEL WEIGHT: {zfw - A320['mzfw']:,} kg above MZFW.")

st.subheader("V-speeds")
speeds = {} if problems else v_speeds(ttw, st.session_state.flaps)
for column, name in zip(st.columns(3), ["V1", "VR", "V2"]):
    column.metric(name, f"{speeds[name]} kt" if speeds else "---")

for message in problems:
    st.error(message)
if not problems:
    st.success("Within weight limits.")

# ---------- 4. User interface ----------
st.button("Reset", on_click=reset, use_container_width=True)
