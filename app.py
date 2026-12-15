import os
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import OneHotEncoder

# ---------------------------------------------------------
# 1. PAGE CONFIG & MAKEMYTRIP HIGH-CONTRAST CSS
# ---------------------------------------------------------
st.set_page_config(
    page_title="My Travel Planner | Smart Tourism & Trip Engine",
    page_icon="✈️",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.markdown(
    """
<style>
    .stApp {
        background-color: #F2F4F7;
        color: #111827 !important;
    }
    p, span, label, div, li {
        color: #111827;
    }
    .mmt-hero {
        background: linear-gradient(135deg, #041422 0%, #0A2540 60%, #00529B 100%);
        padding: 2rem 2.5rem;
        border-radius: 16px;
        margin-bottom: 1.5rem;
        box-shadow: 0 10px 25px rgba(4, 20, 34, 0.18);
    }
    .mmt-hero h1, .mmt-hero p, .mmt-hero span {
        color: #FFFFFF !important;
    }
    .mmt-badge {
        background-color: #008CFF;
        color: #FFFFFF !important;
        padding: 4px 12px;
        border-radius: 20px;
        font-size: 0.8rem;
        font-weight: 700;
        letter-spacing: 0.5px;
        text-transform: uppercase;
    }
    .mmt-card {
        background-color: #FFFFFF;
        border-radius: 14px;
        border: 1px solid #E5E7EB;
        overflow: hidden;
        box-shadow: 0 4px 14px rgba(0, 0, 0, 0.06);
        margin-bottom: 1.25rem;
        transition: transform 0.2s ease;
    }
    .mmt-card:hover {
        transform: translateY(-3px);
        box-shadow: 0 10px 24px rgba(0, 140, 255, 0.15);
    }
    .mmt-card-img {
        width: 100%;
        height: 190px;
        object-fit: cover;
        display: block;
    }
    .mmt-card-body {
        padding: 1.2rem;
    }
    .mmt-card-title {
        font-size: 1.15rem;
        font-weight: 800;
        color: #041422 !important;
        margin-bottom: 0.25rem;
    }
    .mmt-card-sub {
        font-size: 0.88rem;
        color: #4B5563 !important;
        margin-bottom: 0.75rem;
    }
    .mmt-pill {
        display: inline-block;
        background-color: #EFF6FF;
        color: #00529B !important;
        border: 1px solid #BFDBFE;
        font-size: 0.78rem;
        font-weight: 700;
        padding: 3px 10px;
        border-radius: 6px;
        margin-right: 6px;
        margin-bottom: 6px;
    }
    .mmt-price-box {
        background-color: #F8FAFC;
        border-top: 1px solid #E5E7EB;
        padding: 0.9rem 1.2rem;
        display: flex;
        justify-content: space-between;
        align-items: center;
    }
    .mmt-price {
        font-size: 1.25rem;
        font-weight: 800;
        color: #041422 !important;
    }
    .stButton > button {
        background: linear-gradient(90deg, #008CFF 0%, #0066CC 100%) !important;
        color: #FFFFFF !important;
        font-weight: 700 !important;
        border: none !important;
        border-radius: 8px !important;
        padding: 0.55rem 1.2rem !important;
    }
    .stButton > button p {
        color: #FFFFFF !important;
    }
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
        background-color: #FFFFFF;
        padding: 8px;
        border-radius: 12px;
        border: 1px solid #E5E7EB;
    }
    .stTabs [data-baseweb="tab"] {
        color: #111827 !important;
        font-weight: 700 !important;
        border-radius: 8px;
    }
    .stTabs [aria-selected="true"] {
        background-color: #008CFF !important;
        color: #FFFFFF !important;
    }
    .stTabs [aria-selected="true"] p {
        color: #FFFFFF !important;
    }
</style>
""",
    unsafe_allow_html=True,
)

# ---------------------------------------------------------
# 2. CASE-INSENSITIVE MAIN-FOLDER & RECURSIVE CSV LOADER
# ---------------------------------------------------------
REQUIRED_TABLES = [
    "city",
    "continent",
    "country",
    "item",
    "mode",
    "region",
    "transaction",
    "type",
    "user",
]


def read_csv_safe(file_or_path):
    for enc in ("utf-8", "latin1", "cp1252"):
        try:
            if hasattr(file_or_path, "seek"):
                file_or_path.seek(0)
            df = pd.read_csv(file_or_path, encoding=enc)
            df.columns = [c.strip() for c in df.columns]
            return df
        except UnicodeDecodeError:
            continue
    if hasattr(file_or_path, "seek"):
        file_or_path.seek(0)
    return pd.read_csv(file_or_path, encoding="latin1", errors="replace")


def discover_csv_files():
    """Checks main root folder first, then searches subdirectories case-insensitively."""
    app_dir = os.path.dirname(os.path.abspath(__file__))
    cwd_dir = os.getcwd()
    found = {}

    # Priority 1: Check main root directory directly
    for root_dir in [app_dir, cwd_dir]:
        if os.path.isdir(root_dir):
            for fname in os.listdir(root_dir):
                if fname.lower().endswith(".csv"):
                    stem = os.path.splitext(fname)[0].lower().strip()
                    if stem in REQUIRED_TABLES and stem not in found:
                        found[stem] = os.path.join(root_dir, fname)

    # Priority 2: Search subdirectories if any table is still missing
    if len(found) < len(REQUIRED_TABLES):
        for root_dir in [app_dir, cwd_dir]:
            for dirpath, _, filenames in os.walk(root_dir):
                if any(skip in dirpath for skip in [".git", "venv", "__pycache__"]):
                    continue
                for fname in filenames:
                    if fname.lower().endswith(".csv"):
                        stem = os.path.splitext(fname)[0].lower().strip()
                        if stem in REQUIRED_TABLES and stem not in found:
                            found[stem] = os.path.join(dirpath, fname)
    return found


def find_col(df, candidates):
    lower_map = {c.lower(): c for c in df.columns}
    for cand in candidates:
        if cand.lower() in lower_map:
            return lower_map[cand.lower()]
    return None


@st.cache_data
def build_merged_dataset(tables):
    tx = tables["transaction"].copy()
    item = tables["item"].copy()
    user = tables["user"].copy()
    city = tables["city"].copy()
    country = tables["country"].copy()
    region = tables["region"].copy()
    continent = tables["continent"].copy()
    mode = tables["mode"].copy()
    atype = tables["type"].copy()

    tx_user_col = find_col(tx, ["UserId", "user_id", "User_Id"])
    user_id_col = find_col(user, ["UserId", "user_id", "User_Id"])

    tx_item_col = find_col(tx, ["AttractionId", "ItemId", "item_id", "Attraction_Id"])
    item_id_col = find_col(item, ["AttractionId", "ItemId", "item_id", "Attraction_Id"])

    tx_mode_col = find_col(tx, ["VisitMode", "ModeId", "mode_id", "VisitModeId"])
    mode_id_col = find_col(mode, ["VisitModeId", "ModeId", "mode_id", "VisitMode"])
    mode_name_col = find_col(mode, ["VisitMode", "ModeName", "Mode", "name"])

    item_type_col = find_col(item, ["AttractionTypeId", "TypeId", "type_id"])
    type_id_col = find_col(atype, ["AttractionTypeId", "TypeId", "type_id"])
    type_name_col = find_col(atype, ["AttractionType", "TypeName", "Type", "name"])

    item_city_col = find_col(item, ["AttractionCityId", "CityId", "city_id"])
    city_id_col = find_col(city, ["CityId", "city_id"])
    city_name_col = find_col(city, ["CityName", "City", "name"])

    city_country_col = find_col(city, ["CountryId", "country_id"])
    country_id_col = find_col(country, ["CountryId", "country_id"])
    country_name_col = find_col(country, ["Country", "CountryName", "name"])

    country_reg_col = find_col(country, ["RegionId", "region_id"])
    reg_id_col = find_col(region, ["RegionId", "region_id"])
    reg_name_col = find_col(region, ["Region", "RegionName", "name"])

    reg_cont_col = find_col(region, ["ContinentId", "continent_id"])
    cont_id_col = find_col(continent, ["ContinentId", "continent_id"])
    cont_name_col = find_col(continent, ["Continent", "ContinentName", "name"])

    geo = city.copy()
    if city_country_col and country_id_col:
        geo = geo.merge(
            country,
            left_on=city_country_col,
            right_on=country_id_col,
            how="left",
            suffixes=("", "_country"),
        )
    if country_reg_col and reg_id_col and country_reg_col in geo.columns:
        geo = geo.merge(
            region,
            left_on=country_reg_col,
            right_on=reg_id_col,
            how="left",
            suffixes=("", "_region"),
        )
    if reg_cont_col and cont_id_col and reg_cont_col in geo.columns:
        geo = geo.merge(
            continent,
            left_on=reg_cont_col,
            right_on=cont_id_col,
            how="left",
            suffixes=("", "_continent"),
        )

    item_full = item.copy()
    if item_type_col and type_id_col:
        item_full = item_full.merge(
            atype[[type_id_col, type_name_col]].drop_duplicates(),
            left_on=item_type_col,
            right_on=type_id_col,
            how="left",
        )
    if item_city_col and city_id_col:
        keep_geo = [
            c
            for c in [city_id_col, city_name_col, country_name_col, reg_name_col, cont_name_col]
            if c and c in geo.columns
        ]
        item_full = item_full.merge(
            geo[keep_geo].drop_duplicates(subset=[city_id_col]),
            left_on=item_city_col,
            right_on=city_id_col,
            how="left",
        )

    df = tx.merge(item_full, left_on=tx_item_col, right_on=item_id_col, how="left")
    if tx_user_col and user_id_col:
        df = df.merge(
            user, left_on=tx_user_col, right_on=user_id_col, how="left", suffixes=("", "_user")
        )
    if tx_mode_col and mode_id_col and mode_name_col and mode_id_col != mode_name_col:
        df = df.merge(
            mode[[mode_id_col, mode_name_col]].drop_duplicates(),
            left_on=tx_mode_col,
            right_on=mode_id_col,
            how="left",
        )

    col_map = {
        "AttractionName": find_col(df, ["Attraction", "AttractionName", "ItemName", "Title"]),
        "AttractionType": type_name_col if (type_name_col and type_name_col in df.columns) else find_col(df, ["AttractionType", "Type"]),
        "City": city_name_col if (city_name_col and city_name_col in df.columns) else find_col(df, ["CityName", "City"]),
        "Country": country_name_col if (country_name_col and country_name_col in df.columns) else find_col(df, ["Country", "CountryName"]),
        "Continent": cont_name_col if (cont_name_col and cont_name_col in df.columns) else find_col(df, ["Continent"]),
        "VisitMode": mode_name_col if (mode_name_col and mode_name_col in df.columns) else find_col(df, ["VisitMode", "ModeName"]),
        "Rating": find_col(df, ["Rating", "UserRating", "Score"]),
        "VisitYear": find_col(df, ["VisitYear", "Year"]),
        "VisitMonth": find_col(df, ["VisitMonth", "Month"]),
        "UserId": tx_user_col,
        "ItemId": tx_item_col,
    }

    clean = pd.DataFrame()
    for std_name, actual_col in col_map.items():
        if actual_col and actual_col in df.columns:
            clean[std_name] = df[actual_col]
        else:
            clean[std_name] = "Unknown" if std_name not in ["Rating", "VisitYear", "VisitMonth"] else 4.0

    clean["Rating"] = pd.to_numeric(clean["Rating"], errors="coerce").fillna(4.2).clip(1.0, 5.0)
    clean["VisitYear"] = pd.to_numeric(clean["VisitYear"], errors="coerce").fillna(2024).astype(int)
    clean["VisitMonth"] = pd.to_numeric(clean["VisitMonth"], errors="coerce").fillna(6).astype(int)
    for txt_col in ["AttractionName", "AttractionType", "City", "Country", "Continent", "VisitMode"]:
        clean[txt_col] = clean[txt_col].fillna("General").astype(str).str.strip()

    return clean


# ---------------------------------------------------------
# 3. REAL-WORLD DESTINATION IMAGERY & PACKAGE ENGINE
# ---------------------------------------------------------
CATEGORY_IMAGES = {
    "beach": "https://images.unsplash.com/photo-1507525428034-b723cf961d3e?auto=format&fit=crop&w=800&q=80",
    "museum": "https://images.unsplash.com/photo-1554907984-15263bfd63bd?auto=format&fit=crop&w=800&q=80",
    "temple": "https://images.unsplash.com/photo-1548013146-72479768bada?auto=format&fit=crop&w=800&q=80",
    "religious": "https://images.unsplash.com/photo-1548013146-72479768bada?auto=format&fit=crop&w=800&q=80",
    "nature": "https://images.unsplash.com/photo-1464822759023-fed622ff2c3b?auto=format&fit=crop&w=800&q=80",
    "park": "https://images.unsplash.com/photo-1441974231531-c6227db76b6e?auto=format&fit=crop&w=800&q=80",
    "water": "https://images.unsplash.com/photo-1544551763-46a013bb70d5?auto=format&fit=crop&w=800&q=80",
    "historic": "https://images.unsplash.com/photo-1552832230-c0197dd311b5?auto=format&fit=crop&w=800&q=80",
    "monument": "https://images.unsplash.com/photo-1524492412937-b28074a5d7da?auto=format&fit=crop&w=800&q=80",
    "shopping": "https://images.unsplash.com/photo-1555529669-e69e7aa0ba9a?auto=format&fit=crop&w=800&q=80",
    "zoo": "https://images.unsplash.com/photo-1534567153574-2b12153a87f0?auto=format&fit=crop&w=800&q=80",
    "default": "https://images.unsplash.com/photo-1476514525535-07fb3b4ae5f1?auto=format&fit=crop&w=800&q=80",
}


def get_real_world_image(attraction_type: str, attraction_name: str) -> str:
    combined = f"{attraction_type} {attraction_name}".lower()
    for key, url in CATEGORY_IMAGES.items():
        if key in combined:
            return url
    return CATEGORY_IMAGES["default"]


def build_travel_package(row, travel_mode: str):
    rating = float(row["AvgRating"])
    atype = str(row["AttractionType"]).lower()

    if "beach" in atype or "resort" in atype or "water" in atype:
        pkg_name = "4N/5D Coastal Bliss & Island Hopper"
        base_price = 34999
        inclusions = "4-Star Beachfront Resort • Airport Transfers • Sunset Cruise • Breakfast"
    elif "historic" in atype or "museum" in atype or "monument" in atype or "temple" in atype:
        pkg_name = "3N/4D Heritage & Cultural Immersion"
        base_price = 24499
        inclusions = "Boutique Heritage Stay • Guided Monument Pass • Local Cuisine Walk"
    elif "nature" in atype or "park" in atype or "mountain" in atype:
        pkg_name = "5N/6D Scenic Retreat & Eco-Adventure"
        base_price = 39999
        inclusions = "Hillside Eco-Lodge • Private SUV Sightseeing • Guided Nature Trails"
    else:
        pkg_name = "3N/4D City Explorer & Signature Highlights"
        base_price = 27999
        inclusions = "Central 4-Star Hotel • Hop-On City Pass • Express Attraction Entry"

    final_price = int(base_price + (rating - 3.5) * 3200)

    mode_lower = travel_mode.lower()
    if "family" in mode_lower:
        transport = "✈️ Direct Flight + Private Chauffeur SUV (Best for Family Comfort)"
    elif "couple" in mode_lower:
        transport = "✈️ Business/Premium Flight + Scenic Rail or Private Sedan"
    elif "business" in mode_lower:
        transport = "✈️ Non-Stop Express Flight + Airport Lounge & Metro/Cab"
    elif "friend" in mode_lower:
        transport = "🚆 Scenic Intercity Express Train / Budget Flight + Bike/Cab Rental"
    else:
        transport = "🚆 High-Speed Rail + Local Metro & Guided Walking Shuttle"

    return pkg_name, final_price, inclusions, transport


# ---------------------------------------------------------
# 4. ML MODELS (REGRESSION, CLASSIFICATION, RECOMMENDATION)
# ---------------------------------------------------------
@st.cache_resource
def train_ml_models(df: pd.DataFrame):
    sample_df = df.sample(n=min(len(df), 12000), random_state=42).copy()

    reg_features = ["Continent", "Country", "AttractionType", "VisitMode", "VisitMonth"]
    enc_reg = OneHotEncoder(handle_unknown="ignore")
    X_reg = enc_reg.fit_transform(sample_df[reg_features].astype(str))
    y_reg = sample_df["Rating"].values

    reg_model = RandomForestRegressor(n_estimators=60, max_depth=10, random_state=42, n_jobs=-1)
    reg_model.fit(X_reg, y_reg)

    clf_features = ["Continent", "Country", "AttractionType", "VisitMonth", "Rating"]
    enc_clf = OneHotEncoder(handle_unknown="ignore")
    X_clf = enc_clf.fit_transform(sample_df[clf_features].astype(str))
    y_clf = sample_df["VisitMode"].astype(str).values

    clf_model = RandomForestClassifier(n_estimators=60, max_depth=10, random_state=42, n_jobs=-1)
    clf_model.fit(X_clf, y_clf)

    catalog = (
        df.groupby(["ItemId", "AttractionName", "AttractionType", "City", "Country", "Continent"], as_index=False)
        .agg(
            AvgRating=("Rating", "mean"),
            TotalVisits=("Rating", "count"),
            TopMode=("VisitMode", lambda x: x.mode().iloc[0] if not x.mode().empty else "Family"),
        )
    )
    max_visits = max(1, catalog["TotalVisits"].max())
    catalog["PopularityScore"] = (
        catalog["AvgRating"] * 0.7
        + (np.log1p(catalog["TotalVisits"]) / np.log1p(max_visits)) * 1.5
    )

    rec_enc = OneHotEncoder(handle_unknown="ignore")
    item_matrix = rec_enc.fit_transform(catalog[["Continent", "Country", "AttractionType", "TopMode"]])

    return reg_model, enc_reg, clf_model, enc_clf, catalog, rec_enc, item_matrix


# ---------------------------------------------------------
# 5. MAIN UI: MY TRAVEL PLANNER
# ---------------------------------------------------------
st.markdown(
    """
    <div class="mmt-hero">
        <span class="mmt-badge">AI-Powered Holiday &amp; Route Engine</span>
        <h1 style="margin: 10px 0 6px 0; font-size: 2.3rem;">✈️ My Travel Planner</h1>
        <p style="margin: 0; font-size: 1.05rem; opacity: 0.92;">
            Explore curated holiday packages, smart route recommendations, and ML-powered trip predictions.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

discovered_paths = discover_csv_files()
tables = {name: read_csv_safe(path) for name, path in discovered_paths.items()}
missing_tables = [t for t in REQUIRED_TABLES if t not in tables]

if missing_tables:
    st.warning(
        f"⚠️ Missing CSV files in the main folder: **{', '.join(m + '.csv' for m in missing_tables)}**."
    )
    st.info(
        "Upload all 9 CSV files directly into your GitHub main folder next to `app.py`, OR select and upload them below right now:"
    )
    uploaded_files = st.file_uploader(
        "📂 Select and upload your 9 CSV files (city, continent, country, item, mode, region, transaction, type, user)",
        type=["csv"],
        accept_multiple_files=True,
    )
    if uploaded_files:
        for uf in uploaded_files:
            stem = os.path.splitext(uf.name)[0].lower().strip()
            if stem in REQUIRED_TABLES:
                tables[stem] = read_csv_safe(uf)

    still_missing = [t for t in REQUIRED_TABLES if t not in tables]
    if still_missing:
        st.stop()

df = build_merged_dataset(tables)
reg_model, enc_reg, clf_model, enc_clf, catalog, rec_enc, item_matrix = train_ml_models(df)

c1, c2, c3, c4, c5 = st.columns(5)

with c1:
    continents = ["All Continents"] + sorted(catalog["Continent"].unique().tolist())
    sel_continent = st.selectbox("🌍 Region / Continent", continents)

with c2:
    if sel_continent != "All Continents":
        avail_countries = ["All Countries"] + sorted(
            catalog[catalog["Continent"] == sel_continent]["Country"].unique().tolist()
        )
    else:
        avail_countries = ["All Countries"] + sorted(catalog["Country"].unique().tolist())
    sel_country = st.selectbox("📍 Destination Country", avail_countries)

with c3:
    types = ["All Categories"] + sorted(catalog["AttractionType"].unique().tolist())
    sel_type = st.selectbox("🏛️ Holiday Theme", types)

with c4:
    modes = sorted(df["VisitMode"].unique().tolist())
    sel_mode = st.selectbox("🧳 Traveler Type", modes)

with c5:
    min_rating = st.slider("⭐ Min Rating", 1.0, 5.0, 3.5, 0.1)

search_kw = st.text_input(
    "🔍 Search Destination, City, or Landmark",
    placeholder="Try typing beach, museum, temple, park, or a city name...",
)

tab_rec, tab_reg, tab_clf = st.tabs(
    [
        "🏨 Recommended Packages & Routes",
        "📈 Trip Satisfaction Predictor (Regression)",
        "🧭 Traveler Persona & Mode Matcher (Classification)",
    ]
)

# ---------------------------------------------------------
# TAB 1: RECOMMENDATION ENGINE + PACKAGES + REAL IMAGES
# ---------------------------------------------------------
with tab_rec:
    q_continent = sel_continent if sel_continent != "All Continents" else catalog["Continent"].mode().iloc[0]
    q_country = sel_country if sel_country != "All Countries" else catalog["Country"].mode().iloc[0]
    q_type = sel_type if sel_type != "All Categories" else catalog["AttractionType"].mode().iloc[0]

    query_df = pd.DataFrame(
        [
            {
                "Continent": q_continent,
                "Country": q_country,
                "AttractionType": q_type,
                "TopMode": sel_mode,
            }
        ]
    )
    query_vec = rec_enc.transform(query_df)
    sim_scores = cosine_similarity(query_vec, item_matrix).flatten()

    scored_catalog = catalog.copy()
    max_pop = max(1e-6, scored_catalog["PopularityScore"].max())
    scored_catalog["MatchScore"] = (sim_scores * 0.65) + (
        scored_catalog["PopularityScore"] / max_pop * 0.35
    )

    filtered = scored_catalog[scored_catalog["AvgRating"] >= min_rating].copy()
    if sel_continent != "All Continents":
        filtered = filtered[filtered["Continent"] == sel_continent]
    if sel_country != "All Countries":
        filtered = filtered[filtered["Country"] == sel_country]
    if sel_type != "All Categories":
        filtered = filtered[filtered["AttractionType"] == sel_type]
    if search_kw.strip():
        kw = search_kw.strip().lower()
        filtered = filtered[
            filtered["AttractionName"].str.lower().str.contains(kw)
            | filtered["City"].str.lower().str.contains(kw)
            | filtered["Country"].str.lower().str.contains(kw)
            | filtered["AttractionType"].str.lower().str.contains(kw)
        ]

    top_picks = filtered.sort_values(by=["MatchScore", "AvgRating"], ascending=False).head(9)

    st.subheader(f"✨ Top Recommended Holiday Packages ({len(filtered)} matches found)")

    if top_picks.empty:
        st.warning("No destinations matched your exact filter combination. Try widening your Country or Rating filter.")
    else:
        cols = st.columns(3)
        for idx, (_, row) in enumerate(top_picks.iterrows()):
            img_url = get_real_world_image(row["AttractionType"], row["AttractionName"])
            pkg_name, final_price, inclusions, transport = build_travel_package(row, sel_mode)
            match_pct = int(min(99, max(72, row["MatchScore"] * 100)))

            with cols[idx % 3]:
                st.markdown(
                    f"""
                    <div class="mmt-card">
                        <img src="{img_url}" class="mmt-card-img" alt="{row['AttractionName']}" />
                        <div class="mmt-card-body">
                            <div>
                                <span class="mmt-pill">{match_pct}% AI Match</span>
                                <span class="mmt-pill">⭐ {row['AvgRating']:.1f}/5 ({row['TotalVisits']} reviews)</span>
                            </div>
                            <div class="mmt-card-title">{row['AttractionName']}</div>
                            <div class="mmt-card-sub">📍 {row['City']}, {row['Country']} • {row['AttractionType']}</div>
                            <div style="font-size: 0.9rem; font-weight: 700; color: #00529B !important; margin-bottom: 4px;">
                                🎁 {pkg_name}
                            </div>
                            <div style="font-size: 0.82rem; color: #374151 !important; margin-bottom: 8px;">
                                {inclusions}
                            </div>
                            <div style="font-size: 0.83rem; font-weight: 600; color: #041422 !important; background: #F1F5F9; padding: 6px 10px; border-radius: 6px;">
                                {transport}
                            </div>
                        </div>
                        <div class="mmt-price-box">
                            <div>
                                <div style="font-size: 0.72rem; color: #6B7280 !important; text-transform: uppercase;">Starting Package</div>
                                <div class="mmt-price">₹{final_price:,} <span style="font-size: 0.78rem; font-weight: 500; color: #4B5563 !important;">/ person</span></div>
                            </div>
                            <div style="background: #008CFF; color: #FFFFFF !important; padding: 6px 12px; border-radius: 6px; font-weight: 700; font-size: 0.82rem;">
                                Select Plan →
                            </div>
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

# ---------------------------------------------------------
# TAB 2: REGRESSION MODEL (SATISFACTION RATING PREDICTION)
# ---------------------------------------------------------
with tab_reg:
    st.subheader("📈 Predict Expected Trip Satisfaction (Random Forest Regressor)")
    st.write("Estimate how satisfied travelers will be for a planned destination, category, and travel month.")

    r1, r2, r3, r4 = st.columns(4)
    with r1:
        reg_cont = st.selectbox("Continent", sorted(df["Continent"].unique()), key="reg_c")
    with r2:
        reg_countries = sorted(df[df["Continent"] == reg_cont]["Country"].unique())
        reg_country = st.selectbox("Country", reg_countries, key="reg_co")
    with r3:
        reg_type = st.selectbox("Attraction Category", sorted(df["AttractionType"].unique()), key="reg_t")
    with r4:
        reg_month = st.slider("Travel Month (1 = Jan, 12 = Dec)", 1, 12, 5, key="reg_m")

    reg_mode = st.selectbox("Companion / Visit Mode", sorted(df["VisitMode"].unique()), key="reg_mo")

    if st.button("Predict Trip Satisfaction Score", key="btn_reg"):
        inp = pd.DataFrame(
            [
                {
                    "Continent": reg_cont,
                    "Country": reg_country,
                    "AttractionType": reg_type,
                    "VisitMode": reg_mode,
                    "VisitMonth": str(reg_month),
                }
            ]
        )
        pred_rating = float(reg_model.predict(enc_reg.transform(inp))[0])
        st.success(f"### Predicted Traveler Rating: ⭐ {pred_rating:.2f} / 5.00")
        if pred_rating >= 4.2:
            st.info("High satisfaction forecast! Peak experience expected for this companion style and season.")
        else:
            st.warning("Moderate rating forecast. Consider switching travel month or adding guided package add-ons.")

# ---------------------------------------------------------
# TAB 3: CLASSIFICATION MODEL (VISIT MODE PREDICTION)
# ---------------------------------------------------------
with tab_clf:
    st.subheader("🧭 Predict Ideal Travel Companion & Mode (Random Forest Classifier)")
    st.write("Discover which traveler segment (Family, Couples, Friends, Business, Solo) best fits a destination.")

    cl1, cl2, cl3, cl4 = st.columns(4)
    with cl1:
        clf_cont = st.selectbox("Target Continent", sorted(df["Continent"].unique()), key="clf_c")
    with cl2:
        clf_countries = sorted(df[df["Continent"] == clf_cont]["Country"].unique())
        clf_country = st.selectbox("Target Country", clf_countries, key="clf_co")
    with cl3:
        clf_type = st.selectbox("Experience Type", sorted(df["AttractionType"].unique()), key="clf_t")
    with cl4:
        clf_month = st.slider("Planned Month", 1, 12, 10, key="clf_m")

    if st.button("Classify Best Traveler Segment", key="btn_clf"):
        inp_clf = pd.DataFrame(
            [
                {
                    "Continent": clf_cont,
                    "Country": clf_country,
                    "AttractionType": clf_type,
                    "VisitMonth": str(clf_month),
                    "Rating": "4.5",
                }
            ]
        )
        X_in = enc_clf.transform(inp_clf)
        pred_mode = clf_model.predict(X_in)[0]
        probs = clf_model.predict_proba(X_in)[0]
        prob_df = pd.DataFrame({"Traveler Segment": clf_model.classes_, "Confidence": probs}).sort_values(
            by="Confidence", ascending=False
        )

        st.success(f"### Recommended Travel Group Profile: 🧳 {pred_mode}")
        st.dataframe(
            prob_df.style.format({"Confidence": "{:.1%}"}),
            use_container_width=True,
            hide_index=True,
        )
