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
DEFAULTS = {"pax": 150, "cargo": 2000, "fuel": 6000, "flaps": "1+F", "oat": 15,
            "origin": "CYYZ", "dest": "KJFK"}


def max_takeoff_weight(oat):
    return A320["mtow"] - max(0, oat - A320["ref_temp"]) * A320["kg_lost_per_deg"]


def v_speeds(ttw, flaps):
    return {n: round(float(np.interp(ttw, A320["weights"], v)))
            for n, v in A320["speeds"][flaps].items()}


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
    # Keep it fast: only airports with airline service and an IATA code
    usable = airports[airports.ident.isin(longest.index) & (airports.scheduled_service == "yes")
                      & airports.iata_code.notna()]
    large = usable[usable.type == "large_airport"]
    # Countries with no large airport get their medium airport with the longest runway
    others = usable[(usable.type == "medium_airport") & ~usable.iso_country.isin(large.iso_country)]
    others = others.assign(runway=others.ident.map(longest)).sort_values("runway", ascending=False)
    airports = pd.concat([large, others.drop_duplicates("iso_country")])
    return airports[["ident", "name", "latitude_deg", "longitude_deg"]]


def max_range(fuel):
    """The fuel plan formula, solved for distance."""
    trip = (fuel - A320["alternate"] - A320["reserve"]) / (1 + A320["contingency"])
    return max(0, (trip / A320["burn_kg_h"] - A320["climb_extra_h"]) * A320["cruise_kt"])


def distances(start, lats, lons):
    """Great-circle distance in nautical miles from start (lat, lon)."""
    lat1, lon1 = np.radians(start)
    lat2, lon2 = np.radians(lats), np.radians(lons)
    h = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 2 * R_NM * np.arcsin(np.sqrt(h))


def circle(start, radius):
    """Points that are all `radius` nautical miles from start."""
    lat1, lon1 = np.radians(start)
    angle, b = radius / R_NM, np.radians(np.arange(0, 361, 2))
    lat2 = np.arcsin(np.sin(lat1) * np.cos(angle) + np.cos(lat1) * np.sin(angle) * np.cos(b))
    lon2 = lon1 + np.arctan2(np.sin(b) * np.sin(angle) * np.cos(lat1),
                             np.cos(angle) - np.sin(lat1) * np.sin(lat2))
    return np.degrees(lat2), (np.degrees(lon2) + 180) % 360 - 180


def globe(start, reach, far, radius, end):
    fig = go.Figure()
    fig.add_scattergeo(lat=far.latitude_deg, lon=far.longitude_deg, mode="markers",
                       marker=dict(size=4, color="#9aa8bc"), text=far.label + "<br>Out of range",
                       hoverinfo="text")
    fig.add_scattergeo(lat=reach.latitude_deg, lon=reach.longitude_deg, mode="markers",
                       marker=dict(size=6, color="#5dff9b"), customdata=reach.ident,
                       text=reach.label + "<br>" + reach.nm.round().astype(int).astype(str) + " nm",
                       hoverinfo="text")
    lat, lon = circle(start, radius)
    fig.add_scattergeo(lat=lat, lon=lon, mode="lines", line=dict(color="#ffb703", width=3), hoverinfo="skip")
    points = [start] if end is None else [start, end]
    fig.add_scattergeo(lat=[x[0] for x in points], lon=[x[1] for x in points], mode="lines+markers",
                       line=dict(color="#ff4d6d", width=3), marker=dict(size=12, color="#ff4d6d"),
                       hoverinfo="skip")
    fig.update_geos(projection_type="orthographic", projection_rotation=dict(lat=start[0], lon=start[1]),
                    showland=True, landcolor="#1f4d3a", showocean=True, oceancolor="#0b2545",
                    showcountries=True, countrycolor="#6f8f9f", bgcolor="rgba(0,0,0,0)")
    fig.update_layout(height=480, margin=dict(l=0, r=0, t=0, b=0), showlegend=False,
                      clickmode="event+select", paper_bgcolor="rgba(0,0,0,0)")
    return fig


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


JET = ('<svg xmlns="http://www.w3.org/2000/svg" viewBox="-125 -125 250 250"><path transform="rotate(90)" fill="#fff" '
       'd="M0-120C9-120 13-105 13-90V-30L115 30V50L13 20V70L45 95V108L0 96L-45 108V95L-13 70V20'
       'L-115 50V30L-13-30V-90C-13-105-9-120 0-120Z"/></svg>')
JET_SRC = "data:image/svg+xml;base64," + base64.b64encode(JET.encode()).decode()


def stars():
    """Twinkling stars and two distant jets behind the whole page."""
    dots = "".join(f'<i class="star" style="left:{i * 37 % 100}%;top:{i * 53 % 97}%;'
                   f'animation-delay:{i % 7 * 0.4}s"></i>' for i in range(45))
    jets = "".join(f'<img class="far" src="{JET_SRC}" style="top:{top}%;animation-duration:{sec}s">'
                   for top, sec in ((12, 70), (64, 110)))
    return f'<div class="space">{dots}{jets}</div>'


def hero(oat, ready):
    """Animated window: weather follows temperature, the jet follows your checks."""
    sky = "#1b2a4a,#a9c9ea" if oat <= 0 else "#5a1e3c,#ffb703" if oat > 30 else "#0b1f4a,#f4a261"
    clouds = "".join(f'<i class="cloud" style="top:{top}px;animation-duration:{sec}s;animation-delay:-{d}s"></i>'
                     for top, sec, d in ((18, 34, 5), (55, 52, 30), (90, 42, 18)))
    snow = "".join(f'<i class="flake" style="left:{i * 41 % 100}%;animation-delay:-{i % 9 * 1.1}s"></i>'
                   for i in range(30)) if oat <= 0 else ""
    state, label = ("go", "Cleared for takeoff") if ready else ("hold", "Hold position")
    return (f'<div class="hero {state}" style="background:linear-gradient({sky})">{clouds}{snow}'
            f'<div class="runway"></div><img class="jet" src="{JET_SRC}"><span>{label}</span></div>')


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
.block-container{background:rgba(6,16,34,.74);border:1px solid #5fd4ff55;border-radius:18px;padding:2rem 1.2rem;margin-top:3.5rem}
.stApp h1,.stApp h3{color:#5fd4ff}
.stApp label p,[data-testid="stCaptionContainer"] p{color:#fff}
.row{display:flex;gap:8px;margin:8px 0}
.tile{flex:1;background:#020a16;border:1px solid #2b4a70;border-radius:10px;padding:10px;text-align:center}
.tile small{display:block;color:#b8c7dc}
.tile b{font:700 1.3rem monospace;color:#5dff9b}
.banner{color:#fff;font-weight:700;padding:10px;border-radius:8px;margin:8px 0;text-align:center}
.stButton button{background:#ffb703;border:0;width:100%}
.stButton button p{color:#111}
.stApp{isolation:isolate}
.space{position:fixed;inset:0;z-index:-1;pointer-events:none;overflow:hidden}
.star{position:absolute;width:3px;height:3px;border-radius:50%;background:#fff;animation:twinkle 6s infinite}
.far{position:absolute;width:34px;left:-40px;opacity:.7;animation:cross linear infinite}
.hero{position:relative;height:180px;overflow:hidden;border-radius:14px;margin-bottom:8px}
.hero span{position:absolute;top:10px;left:12px;color:#fff;font:700 .9rem monospace;background:#000a;padding:4px 8px;border-radius:6px}
.cloud{position:absolute;width:90px;height:24px;border-radius:30px;background:#ffffffa0;animation:drift linear infinite}
.flake{position:absolute;top:-6px;width:5px;height:5px;border-radius:50%;background:#fff;animation:fall 10s linear infinite}
.runway{position:absolute;bottom:0;width:100%;height:22px;background:repeating-linear-gradient(90deg,#fff 0 30px,#0000 30px 60px) 0 10px/60px 3px repeat-x #222;animation:roll 1.6s linear infinite}
.jet{position:absolute;width:76px;left:8%;bottom:2px}
.go .jet{animation:takeoff 16s linear infinite}
.hold .runway{animation:none}
.hold span{background:#c1121f;animation:blink 2.5s infinite}
@keyframes twinkle{50%{opacity:.15}}
@keyframes cross{to{left:110%}}
@keyframes drift{from{left:100%}to{left:-100px}}
@keyframes fall{to{top:180px}}
@keyframes roll{to{background-position:-60px 10px}}
@keyframes blink{50%{opacity:.3}}
@keyframes takeoff{0%{left:-80px;bottom:2px;transform:rotate(0)}20%{left:4%}40%{left:24%;bottom:2px;transform:rotate(0)}55%{left:44%;bottom:14px;transform:rotate(-10deg)}75%{left:70%;bottom:60px;transform:rotate(-14deg)}100%{left:108%;bottom:150px;transform:rotate(-14deg)}}
@media (prefers-reduced-motion:reduce){.space *,.hero *{animation:none!important}}
</style>"""
st.markdown(CSS.replace("BG", background()), unsafe_allow_html=True)
st.markdown(stars(), unsafe_allow_html=True)
st.title("✈️ A320 Mini FMC")
window = st.empty()
s = st.session_state

st.subheader("Route")
try:
    ap = load_airports()
except Exception:
    banner("Airport data could not be loaded. Refresh to try again.", "#c1121f")
    st.stop()
ap = ap.assign(label=ap.name + " (" + ap.ident + ")").set_index("ident", drop=False)
names = ap.label.to_dict()

# Range uses the most fuel this load allows, rounded down to 100 kg
zfw = A320["oew"] + s.pax * A320["pax_kg"] + s.cargo
mtow = max_takeoff_weight(s.oat)
range_fuel = max(0, min(A320["max_fuel"], mtow - zfw)) // 100 * 100
radius = max_range(range_fuel)


def position(ident):
    return float(ap.latitude_deg[ident]), float(ap.longitude_deg[ident])


def load_for_destination():
    """Load the fuel needed for the chosen flight."""
    if s.dest:
        dist = float(distances(position(s.origin), *position(s.dest)))
        s.fuel = min(fuel_plan(dist)[2], A320["max_fuel"])


st.selectbox("1. Takeoff airport (type to search)", list(names), format_func=names.get, key="origin")
start = position(s.origin)
reach = ap.assign(nm=distances(start, ap.latitude_deg, ap.longitude_deg))
reach = reach[(reach.nm <= radius) & (reach.ident != s.origin)].sort_values("nm")
if s.dest not in reach.index:
    s.dest = None
chart_key = "globe_" + s.origin


def tap_airport():
    points = s[chart_key]["selection"]["points"]
    if points and points[0].get("customdata"):
        picked = points[0]["customdata"]
        picked = picked[0] if isinstance(picked, list) else picked
        if picked in reach.index:
            s.dest = picked
            load_for_destination()


far = ap[~ap.ident.isin(reach.ident)]
st.caption(f"2. Tap a green dot to land there. {len(reach):,} of {len(ap):,} major airports are within {radius:,.0f} nm.")
fig = globe(start, reach, far, radius, position(s.dest) if s.dest else None)
st.plotly_chart(fig, theme=None, key=chart_key, on_select=tap_airport, selection_mode="points")
st.selectbox("Landing airport", list(reach.index), format_func=names.get, key="dest",
             placeholder="Tap the globe or search here", on_change=load_for_destination)

st.subheader("Load and conditions")
left, right = st.columns(2)
left.number_input("Passengers", 0, A320["max_pax"], step=1, key="pax")
left.number_input("Cargo (kg)", 0, A320["max_cargo"], step=100, key="cargo")
left.number_input("Fuel at takeoff (kg)", 0, A320["max_fuel"], step=100, key="fuel")
right.selectbox("Flap setting", ["0", "1+F", "2", "3"], key="flaps")
right.number_input("Outside air temperature (°C)", -40, 55, step=1, key="oat")

ttw = zfw + s.fuel
problems, fuel_problem = [], None
if s.dest is None:
    fuel_problem = "Choose a landing airport inside the ring."
else:
    dist = float(distances(start, *position(s.dest)))
    hours, trip, required = fuel_plan(dist)
    minutes = round(hours * 60)
    tiles([("Distance", f"{dist:,.0f} nm"), ("Time", f"{minutes // 60}h {minutes % 60:02d}m"),
           ("Trip fuel", f"{trip:,} kg"), ("Required", f"{required:,} kg")])
    if s.fuel < required:
        st.button("Load required fuel", on_click=load_fuel, args=(required,))
        fuel_problem = f"INSUFFICIENT FUEL: add {required - s.fuel:,} kg."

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

window.markdown(hero(s.oat, not problems and not fuel_problem), unsafe_allow_html=True)
st.button("Reset", on_click=reset)
