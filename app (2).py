"""A320 Mini FMC"""
import base64, math, os
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

A320 = {
    "oew": 42600, "mtow": 73500, "mzfw": 60500,   # Airbus WV000 limits
    "max_pax": 180, "pax_kg": 84, "max_cargo": 9400, "max_fuel": 18700,
    "ref_temp": 30, "kg_lost_per_deg": 200,
    # Approximate fuel planning values
    "cruise_kt": 450, "burn_kg_h": 2500, "climb_extra_h": 0.25,
    "contingency": 0.05, "alternate": 1100, "reserve": 1200,
    # Approximate speeds (knots) at each weight
    "weights": [45000, 55000, 65000, 75000],
    "speeds": {
        "1+F": {"V1": [115, 128, 138, 149], "VR": [116, 129, 140, 152], "V2": [122, 134, 144, 155]},
        "2":   {"V1": [112, 124, 134, 145], "VR": [113, 125, 136, 148], "V2": [119, 130, 140, 151]},
        "3":   {"V1": [110, 121, 131, 142], "VR": [111, 122, 133, 145], "V2": [117, 127, 137, 148]},
    },
}
AIRPORTS = {  # latitude, longitude
    "Toronto (YYZ)": (43.68, -79.63), "Montreal (YUL)": (45.47, -73.74),
    "New York (JFK)": (40.64, -73.78), "Vancouver (YVR)": (49.19, -123.18),
    "Miami (MIA)": (25.80, -80.29), "Cancun (CUN)": (21.04, -86.87),
    "London (LHR)": (51.47, -0.45),
}
DEFAULTS = {"pax": 150, "cargo": 2000, "fuel": 6000, "flaps": "1+F", "oat": 15,
            "origin": "Toronto (YYZ)", "dest": "New York (JFK)"}


def max_takeoff_weight(oat):
    return A320["mtow"] - max(0, oat - A320["ref_temp"]) * A320["kg_lost_per_deg"]


def v_speeds(ttw, flaps):
    return {n: round(float(np.interp(ttw, A320["weights"], v)))
            for n, v in A320["speeds"][flaps].items()}


def distance_nm(a, b):
    """Great-circle distance between two airports."""
    lat1, lon1 = map(math.radians, AIRPORTS[a])
    lat2, lon2 = map(math.radians, AIRPORTS[b])
    h = (math.sin((lat2 - lat1) / 2) ** 2
         + math.cos(lat1) * math.cos(lat2) * math.sin((lon2 - lon1) / 2) ** 2)
    return 2 * 3440 * math.asin(math.sqrt(h))


def fuel_plan(dist):
    hours = dist / A320["cruise_kt"] + A320["climb_extra_h"]
    trip = hours * A320["burn_kg_h"]
    total = trip * (1 + A320["contingency"]) + A320["alternate"] + A320["reserve"]
    return hours, round(trip), math.ceil(total / 100) * 100


DATA = "https://davidmegginson.github.io/ourairports-data/"
MIN_RUNWAY_FT, MIN_WIDTH_FT = 5900, 98   # simplified A320 landing requirement
R_NM = 3440


@st.cache_data(ttl=86400, show_spinner="Loading world airports...")
def load_airports():
    """Open airports with a long, wide, paved runway (OurAirports data)."""
    runways = pd.read_csv(DATA + "runways.csv")
    ok = runways[(runways.closed == 0) & (runways.length_ft >= MIN_RUNWAY_FT)
                 & (runways.width_ft.fillna(150) >= MIN_WIDTH_FT)
                 & runways.surface.str.contains("ASP|CON|BIT|PEM|PAV", case=False, na=False)]
    longest = ok.groupby("airport_ident").length_ft.max()
    airports = pd.read_csv(DATA + "airports.csv")
    airports = airports[airports.ident.isin(longest.index)
                        & airports.type.isin(["large_airport", "medium_airport", "small_airport"])]
    return airports.assign(runway_ft=airports.ident.map(longest))


def max_range(fuel):
    """The fuel plan formula, solved for distance."""
    trip = (fuel - A320["alternate"] - A320["reserve"]) / (1 + A320["contingency"])
    return max(0, (trip / A320["burn_kg_h"] - A320["climb_extra_h"]) * A320["cruise_kt"])


def distances(origin, lats, lons):
    lat1, lon1 = np.radians(AIRPORTS[origin])
    lat2, lon2 = np.radians(lats), np.radians(lons)
    h = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 2 * R_NM * np.arcsin(np.sqrt(h))


def circle(origin, radius):
    """Points that are all `radius` nautical miles from the origin."""
    lat1, lon1 = np.radians(AIRPORTS[origin])
    angle, b = radius / R_NM, np.radians(np.arange(0, 361, 2))
    lat2 = np.arcsin(np.sin(lat1) * np.cos(angle) + np.cos(lat1) * np.sin(angle) * np.cos(b))
    lon2 = lon1 + np.arctan2(np.sin(b) * np.sin(angle) * np.cos(lat1),
                             np.cos(angle) - np.sin(lat1) * np.sin(lat2))
    return np.degrees(lat2), (np.degrees(lon2) + 180) % 360 - 180


def globe(origin, dest, radius):
    fig = go.Figure()
    try:
        ap = load_airports()
        ap = ap.assign(nm=distances(origin, ap.latitude_deg, ap.longitude_deg))
        ap = ap[ap.nm <= radius]
        fig.add_scattergeo(lat=ap.latitude_deg, lon=ap.longitude_deg, mode="markers",
                           marker=dict(size=4, color="#5dff9b"), name="Landing options",
                           text=ap.name + " (" + ap.ident + ")<br>" + ap.nm.round().astype(int).astype(str)
                           + " nm, runway " + ap.runway_ft.astype(int).astype(str) + " ft",
                           hoverinfo="text")
        note = f"{len(ap):,} possible landing airports in range"
    except Exception:
        note = "Airport data could not be loaded. Refresh to try again."
    lat, lon = circle(origin, radius)
    fig.add_scattergeo(lat=lat, lon=lon, mode="lines", line=dict(color="#ffb703", width=3),
                       name="Max range", hoverinfo="skip")
    ends = [AIRPORTS[origin], AIRPORTS[dest]]
    fig.add_scattergeo(lat=[e[0] for e in ends], lon=[e[1] for e in ends], mode="lines+markers+text",
                       line=dict(color="#ff4d6d", width=3), marker=dict(size=9),
                       text=[origin, dest], textposition="top center",
                       textfont=dict(color="#fff"), name="Route", hoverinfo="text")
    fig.update_geos(projection_type="orthographic",
                    projection_rotation=dict(lat=ends[0][0], lon=ends[0][1]),
                    showland=True, landcolor="#1f4d3a", showocean=True, oceancolor="#0b2545",
                    showcountries=True, countrycolor="#6f8f9f", bgcolor="rgba(0,0,0,0)")
    fig.update_layout(height=460, margin=dict(l=0, r=0, t=0, b=0), showlegend=False,
                      paper_bgcolor="rgba(0,0,0,0)")
    return fig, note


def background():
    """Use background.jpg if it is in the repo, otherwise draw a sky and jet."""
    if os.path.exists("background.jpg"):
        with open("background.jpg", "rb") as f:
            return "data:image/jpeg;base64," + base64.b64encode(f.read()).decode()
    svg = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 800 1200" preserveAspectRatio="xMidYMid slice">'
        '<defs><linearGradient id="s" x1="0" y1="0" x2="0" y2="1">'
        '<stop offset="0" stop-color="#0b1f4a"/><stop offset=".6" stop-color="#3f6fb5"/>'
        '<stop offset="1" stop-color="#f4a261"/></linearGradient></defs>'
        '<rect width="800" height="1200" fill="url(#s)"/>'
        '<g fill="#fff" transform="translate(600 170) rotate(40) scale(1.3)">'
        '<path d="M0-120C9-120 13-105 13-90V-30L115 30V50L13 20V70L45 95V108L0 96'
        'L-45 108V95L-13 70V20L-115 50V30L-13-30V-90C-13-105-9-120 0-120Z"/></g>'
        '<path d="M520 265L60 800M575 300L150 830" stroke="#fff" stroke-width="7" opacity=".25"/>'
        '</svg>'
    )
    return "data:image/svg+xml;base64," + base64.b64encode(svg.encode()).decode()


def tiles(items):
    cells = "".join(f'<div class="tile"><small>{k}</small><b>{v}</b></div>' for k, v in items)
    st.markdown(f'<div class="row">{cells}</div>', unsafe_allow_html=True)


def banner(text, colour):
    st.markdown(f'<div class="banner" style="background:{colour}">{text}</div>', unsafe_allow_html=True)


def reset():
    st.session_state.update(DEFAULTS)


def load_fuel(amount):
    st.session_state.fuel = min(amount, A320["max_fuel"])


st.set_page_config(page_title="A320 Mini FMC", page_icon="✈️")
for key, value in DEFAULTS.items():
    st.session_state.setdefault(key, value)

CSS = """<style>
.stApp{background:url("BG") center/cover fixed}
[data-testid="stHeader"]{background:transparent}
.block-container{background:rgba(6,16,34,.88);border:1px solid #5fd4ff55;border-radius:18px;padding:2rem 1.2rem;margin-top:3.5rem}
.stApp h1,.stApp h3{color:#5fd4ff}
.stApp label p,[data-testid="stCaptionContainer"] p{color:#fff}
.row{display:flex;gap:8px;margin:8px 0}
.tile{flex:1;background:#020a16;border:1px solid #2b4a70;border-radius:10px;padding:10px;text-align:center}
.tile small{display:block;color:#b8c7dc}
.tile b{font:700 1.3rem monospace;color:#5dff9b}
.banner{color:#fff;font-weight:700;padding:10px;border-radius:8px;margin:8px 0;text-align:center}
.stButton button{background:#ffb703;border:0;width:100%}
.stButton button p{color:#111}
</style>"""
st.markdown(CSS.replace("BG", background()), unsafe_allow_html=True)
st.title("✈️ A320 Mini FMC")
s = st.session_state

st.subheader("Route")
left, right = st.columns(2)
left.selectbox("From", list(AIRPORTS), key="origin")
right.selectbox("To", list(AIRPORTS), key="dest")

st.subheader("Load and conditions")
left, right = st.columns(2)
left.number_input("Passengers", 0, A320["max_pax"], step=1, key="pax")
left.number_input("Cargo (kg)", 0, A320["max_cargo"], step=100, key="cargo")
left.number_input("Fuel at takeoff (kg)", 0, A320["max_fuel"], step=100, key="fuel")
right.selectbox("Flap setting", ["0", "1+F", "2", "3"], key="flaps")
right.number_input("Outside air temperature (°C)", -40, 55, step=1, key="oat")

dist = distance_nm(s.origin, s.dest)
hours, trip, required = fuel_plan(dist)
zfw = A320["oew"] + s.pax * A320["pax_kg"] + s.cargo
ttw = zfw + s.fuel
mtow = max_takeoff_weight(s.oat)

st.subheader("Fuel plan")
problems, fuel_problem = [], None
if s.origin == s.dest:
    fuel_problem = "Choose a destination different from your departure."
else:
    minutes = round(hours * 60)
    tiles([("Distance", f"{dist:,.0f} nm"), ("Time", f"{minutes // 60}h {minutes % 60:02d}m"),
           ("Trip fuel", f"{trip:,} kg"), ("Required", f"{required:,} kg")])
    if required > A320["max_fuel"]:
        fuel_problem = "OUT OF RANGE: required fuel is more than the tanks hold."
    else:
        st.button("Load required fuel", on_click=load_fuel, args=(required,))
        if s.fuel < required:
            fuel_problem = f"INSUFFICIENT FUEL: add {required - s.fuel:,} kg."

st.subheader("Range globe")
range_fuel = max(0, min(A320["max_fuel"], mtow - zfw))
radius = max_range(range_fuel)
fig, note = globe(s.origin, s.dest, radius)
tiles([("Max range", f"{radius:,.0f} nm"), ("Fuel used for range", f"{range_fuel:,} kg")])
st.plotly_chart(fig, theme=None)
st.caption(note + ". Drag to spin, tap a dot for details.")

st.subheader("Takeoff weight")
tiles([("TTW", f"{ttw:,} kg"), ("MTOW", f"{mtow:,} kg"), ("Margin", f"{mtow - ttw:,} kg")])
ratio = ttw / mtow
colour = "#e63946" if ratio > 1 else "#f0a000" if ratio > 0.9 else "#2ca02c"
st.markdown(
    f'<div style="background:#ffffff33;border-radius:8px"><div style="width:{min(ratio, 1):.1%};'
    f'background:{colour};height:20px;border-radius:8px"></div></div>'
    f'<div style="color:#fff;text-align:right">{ratio:.1%} of MTOW</div>',
    unsafe_allow_html=True,
)

if ttw > mtow:
    problems.append(f"OVERWEIGHT: {ttw - mtow:,} kg above MTOW.")
if zfw > A320["mzfw"]:
    problems.append(f"ZERO FUEL WEIGHT: {zfw - A320['mzfw']:,} kg above MZFW.")
if s.flaps == "0":
    problems.append("CONFIG: flaps 0 is not allowed for takeoff.")

st.subheader("V-speeds")
speeds = {} if problems else v_speeds(ttw, s.flaps)
tiles([(n, f"{speeds[n]} kt" if speeds else "---") for n in ["V1", "VR", "V2"]])

for message in problems + ([fuel_problem] if fuel_problem else []):
    banner(message, "#c1121f")
if not problems and not fuel_problem:
    banner("Ready for takeoff", "#1b7f3b")

st.button("Reset", on_click=reset)
