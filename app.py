import os
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import OneHotEncoder

# ---------------------------------------------------------
# 1. PAGE CONFIG & MAKEMYTRIP SUPER-APP HIGH-CONTRAST CSS
# ---------------------------------------------------------
st.set_page_config(
    page_title="My Travel Planner | Flights, Hotels & Holiday Packages",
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

    /* MakeMyTrip Deep Navy Header */
    .mmt-navbar {
        background: linear-gradient(135deg, #041422 0%, #0A2540 65%, #00529B 100%);
        padding: 1.6rem 2.2rem 2.2rem 2.2rem;
        border-radius: 16px;
        margin-bottom: 1.2rem;
        box-shadow: 0 10px 25px rgba(4, 20, 34, 0.2);
    }
    .mmt-navbar h1, .mmt-navbar p, .mmt-navbar span, .mmt-navbar div {
        color: #FFFFFF !important;
    }
    .mmt-logo-pill {
        background: linear-gradient(90deg, #EB2026 0%, #F97316 100%);
        color: #FFFFFF !important;
        padding: 3px 10px;
        border-radius: 6px;
        font-weight: 800;
        font-size: 0.85rem;
        letter-spacing: 0.5px;
    }

    /* Promo Offer Strips */
    .mmt-offer-card {
        background: #FFFFFF;
        border-left: 5px solid #008CFF;
        border-radius: 10px;
        padding: 0.85rem 1rem;
        box-shadow: 0 3px 10px rgba(0, 0, 0, 0.05);
        border-top: 1px solid #E5E7EB;
        border-right: 1px solid #E5E7EB;
        border-bottom: 1px solid #E5E7EB;
    }
    .mmt-offer-code {
        background: #EFF6FF;
        color: #00529B !important;
        border: 1px dashed #008CFF;
        padding: 2px 8px;
        border-radius: 4px;
        font-weight: 800;
        font-size: 0.78rem;
    }

    /* Destination & Holiday Cards */
    .mmt-card {
        background-color: #FFFFFF;
        border-radius: 14px;
        border: 1px solid #E5E7EB;
        overflow: hidden;
        box-shadow: 0 4px 14px rgba(0, 0, 0, 0.06);
        margin-bottom: 1rem;
        transition: transform 0.2s ease;
    }
    .mmt-card:hover {
        transform: translateY(-3px);
        box-shadow: 0 10px 24px rgba(0, 140, 255, 0.16);
    }
    .mmt-card-img {
        width: 100%;
        height: 195px;
        object-fit: cover;
        display: block;
    }
    .mmt-card-body {
        padding: 1.15rem;
    }
    .mmt-card-title {
        font-size: 1.15rem;
        font-weight: 800;
        color: #041422 !important;
        margin-bottom: 0.2rem;
    }
    .mmt-card-sub {
        font-size: 0.86rem;
        color: #4B5563 !important;
        margin-bottom: 0.65rem;
    }
    .mmt-pill {
        display: inline-block;
        background-color: #EFF6FF;
        color: #00529B !important;
        border: 1px solid #BFDBFE;
        font-size: 0.76rem;
        font-weight: 700;
        padding: 3px 9px;
        border-radius: 6px;
        margin-right: 5px;
        margin-bottom: 6px;
    }
    .mmt-pill-green {
        display: inline-block;
        background-color: #ECFDF5;
        color: #065F46 !important;
        border: 1px solid #A7F3D0;
        font-size: 0.76rem;
        font-weight: 700;
        padding: 3px 9px;
        border-radius: 6px;
        margin-right: 5px;
        margin-bottom: 6px;
    }
    .mmt-price-box {
        background-color: #F8FAFC;
        border-top: 1px solid #E5E7EB;
        padding: 0.85rem 1.15rem;
        display: flex;
        justify-content: space-between;
        align-items: center;
    }
    .mmt-price {
        font-size: 1.25rem;
        font-weight: 800;
        color: #041422 !important;
    }

    /* High-Contrast Buttons */
    .stButton > button {
        background: linear-gradient(90deg, #008CFF 0%, #0066CC 100%) !important;
        color: #FFFFFF !important;
        font-weight: 700 !important;
        border: none !important;
        border-radius: 8px !important;
        padding: 0.5rem 1rem !important;
    }
    .stButton > button p {
        color: #FFFFFF !important;
    }

    /* Radio & Tabs High Contrast */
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
    app_dir = os.path.dirname(os.path.abspath(__file__))
    cwd_dir = os.getcwd()
    found = {}

    for root_dir in [app_dir, cwd_dir]:
        if os.path.isdir(root_dir):
            for fname in os.listdir(root_dir):
                if fname.lower().endswith(".csv"):
                    stem = os.path.splitext(fname)[0].lower().strip()
                    if stem in REQUIRED_TABLES and stem not in found:
                        found[stem] = os.path.join(root_dir, fname)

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


# Global World Destinations Pack so EVERY major country & landmark is always searchable
GLOBAL_ATTRACTIONS_PACK = [
    ("India", "Asia", "Bengaluru", "Lalbagh Botanical Garden & Cubbon Park", "Nature & Parks", 4.6, 1420),
    ("India", "Asia", "Mysuru", "Mysore Palace & Chamundi Hills", "Historic & Monuments", 4.8, 2890),
    ("India", "Asia", "Agra", "Taj Mahal Sunrise Heritage Tour", "Historic & Monuments", 4.9, 5400),
    ("India", "Asia", "Jaipur", "Amer Fort & Hawa Mahal Royal Circuit", "Historic & Monuments", 4.7, 3910),
    ("India", "Asia", "Goa", "Baga & Palolem Beach Coastal Escape", "Beaches & Resorts", 4.6, 4720),
    ("India", "Asia", "Munnar", "Munnar Tea Gardens & Eravikulam Hills", "Nature & Parks", 4.8, 3150),
    ("India", "Asia", "Varanasi", "Kashi Vishwanath & Ganga Aarti Ghats", "Temples & Religious", 4.8, 3640),
    ("United Arab Emirates", "Asia", "Dubai", "Burj Khalifa At The Top & Dubai Mall", "Landmarks & Shopping", 4.8, 6120),
    ("United Arab Emirates", "Asia", "Abu Dhabi", "Sheikh Zayed Grand Mosque & Louvre", "Temples & Religious", 4.9, 4310),
    ("Thailand", "Asia", "Phuket", "Phi Phi Islands & Maya Bay Speedboat", "Beaches & Resorts", 4.7, 4890),
    ("Thailand", "Asia", "Bangkok", "Grand Palace & Wat Arun River Cruise", "Temples & Religious", 4.6, 4120),
    ("Singapore", "Asia", "Singapore", "Marina Bay Sands & Gardens by the Bay", "Nature & Parks", 4.8, 5230),
    ("Singapore", "Asia", "Sentosa", "Universal Studios & Sentosa Island", "Theme Parks & Zoos", 4.7, 4560),
    ("Indonesia", "Asia", "Bali", "Uluwatu Cliff Temple & Ubud Rice Terraces", "Beaches & Resorts", 4.8, 5840),
    ("Maldives", "Asia", "Male", "Overwater Villa Coral Reef & Lagoon", "Beaches & Resorts", 4.9, 3780),
    ("Japan", "Asia", "Tokyo", "Mount Fuji, Shibuya & Senso-ji Temple", "Temples & Religious", 4.9, 4950),
    ("Japan", "Asia", "Kyoto", "Fushimi Inari Shrine & Arashiyama Bamboo", "Historic & Monuments", 4.9, 4420),
    ("France", "Europe", "Paris", "Eiffel Tower Summit & Louvre Museum", "Museums & Culture", 4.8, 6750),
    ("Switzerland", "Europe", "Interlaken", "Jungfraujoch Top of Europe & Lake Brienz", "Nature & Parks", 4.9, 4210),
    ("Italy", "Europe", "Rome", "Colosseum, Roman Forum & Vatican Museums", "Historic & Monuments", 4.8, 5980),
    ("United Kingdom", "Europe", "London", "Tower Bridge, British Museum & London Eye", "Museums & Culture", 4.7, 5340),
    ("Spain", "Europe", "Barcelona", "Sagrada Familia & Park Guell Architecture", "Historic & Monuments", 4.8, 4690),
    ("United States", "North America", "New York", "Statue of Liberty, Central Park & Times Square", "Landmarks & Shopping", 4.7, 6110),
    ("United States", "North America", "Grand Canyon", "Grand Canyon South Rim Helicopter & Trail", "Nature & Parks", 4.9, 4380),
    ("Canada", "North America", "Banff", "Lake Louise & Banff National Park Glaciers", "Nature & Parks", 4.9, 3620),
    ("Australia", "Oceania", "Sydney", "Sydney Opera House & Bondi Beach Walk", "Beaches & Resorts", 4.8, 4150),
    ("New Zealand", "Oceania", "Queenstown", "Milford Sound Fjord & Alpine Adventure", "Nature & Parks", 4.9, 3490),
    ("Egypt", "Africa", "Giza", "Great Pyramids of Giza & Sphinx Expedition", "Historic & Monuments", 4.8, 4730),
    ("South Africa", "Africa", "Cape Town", "Table Mountain Cableway & Cape Peninsula", "Nature & Parks", 4.8, 3290),
    ("Brazil", "South America", "Rio de Janeiro", "Christ the Redeemer & Copacabana Beach", "Beaches & Resorts", 4.7, 3880),
]


@st.cache_data
def build_complete_catalog_and_transactions(tables):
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

    # 1. Build Full Geography Hierarchy starting from country.csv so NO country is ever dropped
    country_geo = country.copy()
    if country_reg_col and reg_id_col:
        country_geo = country_geo.merge(
            region, left_on=country_reg_col, right_on=reg_id_col, how="left", suffixes=("", "_region")
        )
    if reg_cont_col and cont_id_col and reg_cont_col in country_geo.columns:
        country_geo = country_geo.merge(
            continent, left_on=reg_cont_col, right_on=cont_id_col, how="left", suffixes=("", "_continent")
        )

    city_geo = city.copy()
    if city_country_col and country_id_col:
        city_geo = city_geo.merge(
            country_geo, left_on=city_country_col, right_on=country_id_col, how="left", suffixes=("", "_country")
        )

    # 2. Enrich EVERY item in item.csv (LEFT JOIN so attractions with 0 transactions still appear!)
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
            if c and c in city_geo.columns
        ]
        item_full = item_full.merge(
            city_geo[keep_geo].drop_duplicates(subset=[city_id_col]),
            left_on=item_city_col,
            right_on=city_id_col,
            how="left",
        )

    # 3. Merge Transactions for ML training & rating aggregation
    df = tx.merge(item_full, left_on=tx_item_col, right_on=item_id_col, how="left")
    if tx_user_col and user_id_col:
        df = df.merge(user, left_on=tx_user_col, right_on=user_id_col, how="left", suffixes=("", "_user"))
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

    clean_tx = pd.DataFrame()
    for std_name, actual_col in col_map.items():
        if actual_col and actual_col in df.columns:
            clean_tx[std_name] = df[actual_col]
        else:
            clean_tx[std_name] = "General" if std_name not in ["Rating", "VisitYear", "VisitMonth"] else 4.2

    clean_tx["Rating"] = pd.to_numeric(clean_tx["Rating"], errors="coerce").fillna(4.2).clip(1.0, 5.0)
    clean_tx["VisitYear"] = pd.to_numeric(clean_tx["VisitYear"], errors="coerce").fillna(2024).astype(int)
    clean_tx["VisitMonth"] = pd.to_numeric(clean_tx["VisitMonth"], errors="coerce").fillna(6).astype(int)
    for txt_col in ["AttractionName", "AttractionType", "City", "Country", "Continent", "VisitMode"]:
        clean_tx[txt_col] = clean_tx[txt_col].fillna("General").astype(str).str.strip()

    # 4. Build Full Catalog from item_full (preserving ALL CSV items) + Transaction Stats
    item_name_col = find_col(item_full, ["Attraction", "AttractionName", "ItemName", "Title"])
    full_items = pd.DataFrame()
    full_items["ItemId"] = item_full[item_id_col] if item_id_col in item_full.columns else range(len(item_full))
    full_items["AttractionName"] = item_full[item_name_col].fillna("Signature Attraction").astype(str).str.strip() if item_name_col else "Signature Attraction"
    full_items["AttractionType"] = item_full[type_name_col].fillna("Sightseeing").astype(str).str.strip() if (type_name_col and type_name_col in item_full.columns) else "Sightseeing"
    full_items["City"] = item_full[city_name_col].fillna("City Center").astype(str).str.strip() if (city_name_col and city_name_col in item_full.columns) else "City Center"
    full_items["Country"] = item_full[country_name_col].fillna("International").astype(str).str.strip() if (country_name_col and country_name_col in item_full.columns) else "International"
    full_items["Continent"] = item_full[cont_name_col].fillna("Global").astype(str).str.strip() if (cont_name_col and cont_name_col in item_full.columns) else "Global"

    tx_stats = (
        clean_tx.groupby("ItemId", as_index=False)
        .agg(
            AvgRating=("Rating", "mean"),
            TotalVisits=("Rating", "count"),
            TopMode=("VisitMode", lambda x: x.mode().iloc[0] if not x.mode().empty else "Family"),
        )
    )
    catalog = full_items.merge(tx_stats, on="ItemId", how="left")
    catalog["AvgRating"] = catalog["AvgRating"].fillna(4.3)
    catalog["TotalVisits"] = catalog["TotalVisits"].fillna(120).astype(int)
    catalog["TopMode"] = catalog["TopMode"].fillna("Family")

    # 5. Append Global World Destinations Pack (avoiding duplicates)
    existing_names = set(catalog["AttractionName"].str.lower())
    extra_rows = []
    for idx, (cntry, cont, cty, name, atype_str, rat, vis) in enumerate(GLOBAL_ATTRACTIONS_PACK):
        if name.lower() not in existing_names:
            extra_rows.append(
                {
                    "ItemId": f"GLOBAL_{idx+1}",
                    "AttractionName": name,
                    "AttractionType": atype_str,
                    "City": cty,
                    "Country": cntry,
                    "Continent": cont,
                    "AvgRating": rat,
                    "TotalVisits": vis,
                    "TopMode": "Family",
                }
            )
    if extra_rows:
        catalog = pd.concat([catalog, pd.DataFrame(extra_rows)], ignore_index=True)

    # 6. Collect ALL countries from country.csv + catalog so every single country appears in dropdowns
    all_countries_set = set(catalog["Country"].dropna().astype(str).str.strip())
    if country_name_col and country_name_col in country_geo.columns:
        for c_val in country_geo[country_name_col].dropna().astype(str).str.strip():
            if c_val and c_val.lower() not in ("nan", "none", "unknown", "-"):
                all_countries_set.add(c_val)

    # For any country in country.csv that had 0 items in item.csv, create a signature country highlight card
    covered_countries = set(catalog["Country"].str.lower())
    country_to_cont = {}
    if country_name_col and cont_name_col and country_name_col in country_geo.columns and cont_name_col in country_geo.columns:
        for _, r in country_geo[[country_name_col, cont_name_col]].dropna().iterrows():
            country_to_cont[str(r[country_name_col]).strip().lower()] = str(r[cont_name_col]).strip()

    missing_country_rows = []
    for idx, cntry in enumerate(sorted(all_countries_set)):
        if cntry.lower() not in covered_countries and cntry.lower() not in ("unknown", "general", "international"):
            cont_val = country_to_cont.get(cntry.lower(), "Global")
            missing_country_rows.append(
                {
                    "ItemId": f"CNTRY_{idx+1}",
                    "AttractionName": f"{cntry} Grand Heritage & Scenic Highlights",
                    "AttractionType": "Cultural & Scenic Tour",
                    "City": f"{cntry} Capital",
                    "Country": cntry,
                    "Continent": cont_val,
                    "AvgRating": 4.4,
                    "TotalVisits": 250,
                    "TopMode": "Family",
                }
            )
    if missing_country_rows:
        catalog = pd.concat([catalog, pd.DataFrame(missing_country_rows)], ignore_index=True)

    max_visits = max(1, catalog["TotalVisits"].max())
    catalog["PopularityScore"] = (
        catalog["AvgRating"] * 0.7
        + (np.log1p(catalog["TotalVisits"]) / np.log1p(max_visits)) * 1.5
    )

    return clean_tx, catalog


# ---------------------------------------------------------
# 3. REAL-WORLD DESTINATION IMAGERY & MAKEMYTRIP PACKAGE ENGINE
# ---------------------------------------------------------
CATEGORY_IMAGES = {
    "beach": "https://images.unsplash.com/photo-1507525428034-b723cf961d3e?auto=format&fit=crop&w=800&q=80",
    "island": "https://images.unsplash.com/photo-1507525428034-b723cf961d3e?auto=format&fit=crop&w=800&q=80",
    "museum": "https://images.unsplash.com/photo-1554907984-15263bfd63bd?auto=format&fit=crop&w=800&q=80",
    "temple": "https://images.unsplash.com/photo-1548013146-72479768bada?auto=format&fit=crop&w=800&q=80",
    "religious": "https://images.unsplash.com/photo-1548013146-72479768bada?auto=format&fit=crop&w=800&q=80",
    "shrine": "https://images.unsplash.com/photo-1548013146-72479768bada?auto=format&fit=crop&w=800&q=80",
    "nature": "https://images.unsplash.com/photo-1464822759023-fed622ff2c3b?auto=format&fit=crop&w=800&q=80",
    "mountain": "https://images.unsplash.com/photo-1464822759023-fed622ff2c3b?auto=format&fit=crop&w=800&q=80",
    "park": "https://images.unsplash.com/photo-1441974231531-c6227db76b6e?auto=format&fit=crop&w=800&q=80",
    "water": "https://images.unsplash.com/photo-1544551763-46a013bb70d5?auto=format&fit=crop&w=800&q=80",
    "historic": "https://images.unsplash.com/photo-1552832230-c0197dd311b5?auto=format&fit=crop&w=800&q=80",
    "palace": "https://images.unsplash.com/photo-1524492412937-b28074a5d7da?auto=format&fit=crop&w=800&q=80",
    "monument": "https://images.unsplash.com/photo-1524492412937-b28074a5d7da?auto=format&fit=crop&w=800&q=80",
    "taj": "https://images.unsplash.com/photo-1564507592333-c60657eea523?auto=format&fit=crop&w=800&q=80",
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


def build_travel_package(row, travel_mode: str, service_tab: str, fare_type: str):
    rating = float(row["AvgRating"])
    atype = str(row["AttractionType"]).lower()
    country_str = str(row["Country"]).lower()

    if "beach" in atype or "resort" in atype or "water" in atype:
        pkg_name = "4N/5D Coastal Bliss & Island Hopper"
        base_price = 28999 if country_str == "india" else 54999
        inclusions = "4-Star Beachfront Resort • Airport Transfers • Sunset Cruise • Breakfast"
    elif "historic" in atype or "museum" in atype or "monument" in atype or "temple" in atype:
        pkg_name = "3N/4D Heritage & Cultural Immersion"
        base_price = 18499 if country_str == "india" else 46999
        inclusions = "Boutique Heritage Stay • Guided Monument Pass • Local Cuisine Walk"
    elif "nature" in atype or "park" in atype or "mountain" in atype:
        pkg_name = "5N/6D Scenic Retreat & Eco-Adventure"
        base_price = 24999 if country_str == "india" else 59999
        inclusions = "Hillside Eco-Lodge • Private SUV Sightseeing • Guided Nature Trails"
    else:
        pkg_name = "3N/4D Signature City & Landmarks Tour"
        base_price = 19999 if country_str == "india" else 49999
        inclusions = "Central 4-Star Hotel • Hop-On City Pass • Express Attraction Entry"

    final_price = int(base_price + (rating - 3.5) * 2800)

    # Apply MakeMyTrip Special Fare Discounts
    discount_label = ""
    if fare_type == "Student":
        final_price = int(final_price * 0.90)
        discount_label = "10% Student Fare Applied"
    elif fare_type == "Senior Citizen":
        final_price = int(final_price * 0.88)
        discount_label = "12% Senior Citizen Saver"
    elif fare_type == "Armed Forces":
        final_price = int(final_price * 0.85)
        discount_label = "15% Armed Forces Special"

    # Best Way to Travel tailored to active MakeMyTrip Service Tab + Traveler Type
    mode_lower = travel_mode.lower()
    if service_tab == "Flights":
        transport = "✈️ Non-Stop / 1-Stop Smart Flight + Express Airport Transfer"
    elif service_tab == "Trains":
        transport = "🚆 Vande Bharat / Shatabdi / Intercity Express Rail + Station Pickup"
    elif service_tab == "Buses":
        transport = "🚌 Volvo Multi-Axle Sleeper / AC Seater Coach + Local Auto/Cab"
    elif service_tab == "Cabs":
        transport = "🚖 Outstation Chauffeur Sedan / Innova Crysta Door-to-Door"
    elif service_tab == "Hotels":
        transport = "🏨 4-Star / 5-Star Verified Stay + Complimentary Breakfast & Wi-Fi"
    else:
        if "family" in mode_lower:
            transport = "✈️ Direct Flight + Private Chauffeur SUV (Best for Family Comfort)"
        elif "couple" in mode_lower:
            transport = "✈️ Premium Flight + Scenic Rail or Private Sedan Transfer"
        elif "business" in mode_lower:
            transport = "✈️ Express Flight + Airport Lounge & Metro/Cab Pass"
        elif "friend" in mode_lower:
            transport = "🚆 Scenic Intercity Express Train / Flight + Scooter/Cab Rental"
        else:
            transport = "🚆 High-Speed Rail + Local Metro & Guided Walking Tour"

    return pkg_name, final_price, inclusions, transport, discount_label


# ---------------------------------------------------------
# 4. ML MODELS (REGRESSION, CLASSIFICATION, RECOMMENDATION)
# ---------------------------------------------------------
@st.cache_resource
def train_ml_models(df: pd.DataFrame, catalog: pd.DataFrame):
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

    rec_enc = OneHotEncoder(handle_unknown="ignore")
    item_matrix = rec_enc.fit_transform(catalog[["Continent", "Country", "AttractionType", "TopMode"]])

    return reg_model, enc_reg, clf_model, enc_clf, rec_enc, item_matrix


# ---------------------------------------------------------
# 5. MAIN UI: MY TRAVEL PLANNER (MAKEMYTRIP CLONE)
# ---------------------------------------------------------
discovered_paths = discover_csv_files()
tables = {name: read_csv_safe(path) for name, path in discovered_paths.items()}
missing_tables = [t for t in REQUIRED_TABLES if t not in tables]

st.markdown(
    """
    <div class="mmt-navbar">
        <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap;">
            <div>
                <span class="mmt-logo-pill">MY TRAVEL PLANNER</span>
                <span style="margin-left:10px; font-size:0.85rem; opacity:0.9;">Super-App • Flights • Hotels • Holiday Packages • Trains • Cabs</span>
                <h1 style="margin: 8px 0 4px 0; font-size: 2.2rem;">✈️ My Travel Planner</h1>
                <p style="margin: 0; font-size: 1rem; opacity: 0.92;">
                    Compare all world destinations, book curated holiday packages, and get ML-powered route &amp; satisfaction insights.
                </p>
            </div>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

if missing_tables:
    st.warning(
        f"⚠️ Missing CSV files in the main folder: **{', '.join(m + '.csv' for m in missing_tables)}**."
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

df, catalog = build_complete_catalog_and_transactions(tables)
reg_model, enc_reg, clf_model, enc_clf, rec_enc, item_matrix = train_ml_models(df, catalog)

# MakeMyTrip Top Service Category Selector Bar
st.markdown("### 🧭 Choose Travel Service")
service_tab = st.radio(
    "Service Category",
    ["Holiday Packages", "Flights", "Hotels", "Trains", "Buses", "Cabs"],
    horizontal=True,
    label_visibility="collapsed",
)

# MakeMyTrip Multi-Column Search & Filter Widget
f1, f2, f3, f4, f5 = st.columns([1.2, 1.4, 1.3, 1.1, 1.0])

with f1:
    origin_city = st.selectbox(
        "🛫 FROM (Origin City)",
        ["Bengaluru (BLR)", "Delhi (DEL)", "Mumbai (BOM)", "Chennai (MAA)", "Hyderabad (HYD)", "Kolkata (CCU)"],
    )

with f2:
    all_countries = ["All Countries"] + sorted(catalog["Country"].unique().tolist())
    sel_country = st.selectbox(f"📍 TO Country ({len(all_countries)-1} Countries)", all_countries)

with f3:
    if sel_country != "All Countries":
        avail_types = ["All Themes"] + sorted(
            catalog[catalog["Country"] == sel_country]["AttractionType"].unique().tolist()
        )
    else:
        avail_types = ["All Themes"] + sorted(catalog["AttractionType"].unique().tolist())
    sel_type = st.selectbox("🏛️ Holiday / Experience Theme", avail_types)

with f4:
    modes = sorted(df["VisitMode"].unique().tolist())
    sel_mode = st.selectbox("🧳 Travelers & Cabin", modes)

with f5:
    max_budget = st.slider("💰 Max Budget (₹)", 10000, 100000, 85000, 2500)

s1, s2, s3 = st.columns([2.2, 1.8, 1.0])
with s1:
    search_kw = st.text_input(
        "🔍 Search Any Country, City, Monument, Beach, or Attraction",
        placeholder="e.g., India, Mysore, Paris, Dubai, Bali, Beach, Temple, Museum...",
    )
with s2:
    fare_type = st.radio(
        "🏷️ Special Fare Type",
        ["Regular", "Student", "Senior Citizen", "Armed Forces"],
        horizontal=True,
    )
with s3:
    min_rating = st.slider("⭐ Min Rating", 1.0, 5.0, 3.5, 0.1)

# MakeMyTrip Promo Banners Strip
o1, o2, o3 = st.columns(3)
with o1:
    st.markdown(
        """
        <div class="mmt-offer-card">
            <span class="mmt-offer-code">MMTPLANNER</span> <strong>Flat 15% OFF</strong> on Domestic &amp; International Holiday Packages
        </div>
        """,
        unsafe_allow_html=True,
    )
with o2:
    st.markdown(
        """
        <div class="mmt-offer-card" style="border-left-color:#10B981;">
            <span class="mmt-offer-code">ZEROCANCEL</span> <strong>Free Date Change &amp; Zero Cancellation</strong> on Select Flights &amp; Hotels
        </div>
        """,
        unsafe_allow_html=True,
    )
with o3:
    st.markdown(
        """
        <div class="mmt-offer-card" style="border-left-color:#F59E0B;">
            <span class="mmt-offer-code">AIMATCH</span> <strong>AI Route Optimizer</strong> compares Flight + Rail + Cab combinations
        </div>
        """,
        unsafe_allow_html=True,
    )

st.markdown("<br>", unsafe_allow_html=True)

# Main Application Tabs
tab_rec, tab_reg, tab_clf, tab_dir = st.tabs(
    [
        f"🏨 {service_tab} & Recommended Places",
        "📈 Trip Satisfaction Predictor (Regression)",
        "🧭 Traveler Persona Matcher (Classification)",
        "🌍 Complete World Country & Attraction Directory",
    ]
)

# ---------------------------------------------------------
# TAB 1: RECOMMENDATION ENGINE + PACKAGES + REAL IMAGES
# ---------------------------------------------------------
with tab_rec:
    q_country = sel_country if sel_country != "All Countries" else catalog["Country"].mode().iloc[0]
    q_type = sel_type if sel_type != "All Themes" else catalog["AttractionType"].mode().iloc[0]
    q_continent = (
        catalog[catalog["Country"] == q_country]["Continent"].iloc[0]
        if sel_country != "All Countries"
        else catalog["Continent"].mode().iloc[0]
    )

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
    if sel_country != "All Countries":
        filtered = filtered[filtered["Country"] == sel_country]
    if sel_type != "All Themes":
        filtered = filtered[filtered["AttractionType"] == sel_type]
    if search_kw.strip():
        kw = search_kw.strip().lower()
        filtered = filtered[
            filtered["AttractionName"].str.lower().str.contains(kw)
            | filtered["City"].str.lower().str.contains(kw)
            | filtered["Country"].str.lower().str.contains(kw)
            | filtered["AttractionType"].str.lower().str.contains(kw)
        ]

    # Compute package prices & apply budget slider
    pkg_details = [
        build_travel_package(row, sel_mode, service_tab, fare_type)
        for _, row in filtered.iterrows()
    ]
    if pkg_details:
        filtered["PkgName"] = [p[0] for p in pkg_details]
        filtered["FinalPrice"] = [p[1] for p in pkg_details]
        filtered["Inclusions"] = [p[2] for p in pkg_details]
        filtered["Transport"] = [p[3] for p in pkg_details]
        filtered["DiscountLabel"] = [p[4] for p in pkg_details]
        filtered = filtered[filtered["FinalPrice"] <= max_budget]

    top_picks = filtered.sort_values(by=["MatchScore", "AvgRating"], ascending=False).head(12)

    st.subheader(
        f"✨ Top {service_tab} from {origin_city.split(' ')[0]} ({len(filtered)} matching destinations across {filtered['Country'].nunique() if not filtered.empty else 0} countries)"
    )

    if top_picks.empty:
        st.warning("No destinations matched your current budget or filter selection. Try increasing Max Budget or choosing 'All Countries'.")
    else:
        cols = st.columns(3)
        for idx, (_, row) in enumerate(top_picks.iterrows()):
            img_url = get_real_world_image(row["AttractionType"], row["AttractionName"])
            match_pct = int(min(99, max(74, row["MatchScore"] * 100)))
            disc_html = f'<span class="mmt-pill-green">{row["DiscountLabel"]}</span>' if row["DiscountLabel"] else ""

            with cols[idx % 3]:
                st.markdown(
                    f"""
                    <div class="mmt-card">
                        <img src="{img_url}" class="mmt-card-img" alt="{row['AttractionName']}" />
                        <div class="mmt-card-body">
                            <div>
                                <span class="mmt-pill">{match_pct}% AI Match</span>
                                <span class="mmt-pill">⭐ {row['AvgRating']:.1f}/5 ({row['TotalVisits']})</span>
                                {disc_html}
                            </div>
                            <div class="mmt-card-title">{row['AttractionName']}</div>
                            <div class="mmt-card-sub">📍 {row['City']}, <strong>{row['Country']}</strong> • {row['AttractionType']}</div>
                            <div style="font-size: 0.9rem; font-weight: 700; color: #00529B !important; margin-bottom: 4px;">
                                🎁 {row['PkgName']}
                            </div>
                            <div style="font-size: 0.81rem; color: #374151 !important; margin-bottom: 8px;">
                                {row['Inclusions']}
                            </div>
                            <div style="font-size: 0.82rem; font-weight: 600; color: #041422 !important; background: #F1F5F9; padding: 6px 10px; border-radius: 6px;">
                                <strong>Best Route ({origin_city.split(' ')[0]} → {row['City']}):</strong><br>{row['Transport']}
                            </div>
                        </div>
                        <div class="mmt-price-box">
                            <div>
                                <div style="font-size: 0.72rem; color: #6B7280 !important; text-transform: uppercase;">{fare_type} Fare</div>
                                <div class="mmt-price">₹{row['FinalPrice']:,} <span style="font-size: 0.78rem; font-weight: 500; color: #4B5563 !important;">/ person</span></div>
                            </div>
                            <div style="background: #008CFF; color: #FFFFFF !important; padding: 6px 12px; border-radius: 6px; font-weight: 700; font-size: 0.82rem;">
                                Book Now →
                            </div>
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                if st.button(f"🧾 Lock Deal: {row['AttractionName'][:26]}", key=f"book_{row['ItemId']}_{idx}"):
                    st.success(
                        f"✅ Itinerary Locked! **{row['AttractionName']} ({row['Country']})** from **{origin_city}** | "
                        f"**{row['PkgName']}** at **₹{row['FinalPrice']:,}/person** ({fare_type} Fare)."
                    )

# ---------------------------------------------------------
# TAB 2: REGRESSION MODEL (SATISFACTION RATING PREDICTION)
# ---------------------------------------------------------
with tab_reg:
    st.subheader("📈 Predict Expected Trip Satisfaction (Random Forest Regressor)")
    st.write("Select any country, attraction theme, traveler mode, and month to forecast satisfaction scores.")

    r1, r2, r3, r4 = st.columns(4)
    with r1:
        reg_countries = sorted(catalog["Country"].unique())
        reg_country = st.selectbox("Destination Country", reg_countries, key="reg_co")
    with r2:
        reg_cont = catalog[catalog["Country"] == reg_country]["Continent"].iloc[0]
        st.text_input("Region / Continent", value=reg_cont, disabled=True)
    with r3:
        reg_type = st.selectbox("Attraction Category", sorted(catalog["AttractionType"].unique()), key="reg_t")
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
        st.success(f"### Predicted Traveler Rating for {reg_country}: ⭐ {pred_rating:.2f} / 5.00")
        if pred_rating >= 4.2:
            st.info("High satisfaction forecast! Peak experience expected for this companion style and season.")
        else:
            st.warning("Moderate rating forecast. Consider switching travel month or adding guided package add-ons.")

# ---------------------------------------------------------
# TAB 3: CLASSIFICATION MODEL (VISIT MODE PREDICTION)
# ---------------------------------------------------------
with tab_clf:
    st.subheader("🧭 Predict Ideal Travel Companion & Mode (Random Forest Classifier)")
    st.write("Identify whether a destination is best suited for Family, Couples, Friends, Business, or Solo travelers.")

    cl1, cl2, cl3, cl4 = st.columns(4)
    with cl1:
        clf_countries = sorted(catalog["Country"].unique())
        clf_country = st.selectbox("Target Country", clf_countries, key="clf_co")
    with cl2:
        clf_cont = catalog[catalog["Country"] == clf_country]["Continent"].iloc[0]
        st.text_input("Continent", value=clf_cont, disabled=True, key="clf_cont_disp")
    with cl3:
        clf_type = st.selectbox("Experience Type", sorted(catalog["AttractionType"].unique()), key="clf_t")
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

        st.success(f"### Recommended Travel Group Profile for {clf_country}: 🧳 {pred_mode}")
        st.dataframe(
            prob_df.style.format({"Confidence": "{:.1%}"}),
            use_container_width=True,
            hide_index=True,
        )

# ---------------------------------------------------------
# TAB 4: COMPLETE WORLD COUNTRY & ATTRACTION DIRECTORY
# ---------------------------------------------------------
with tab_dir:
    st.subheader(f"🌍 Complete Directory ({catalog['Country'].nunique()} Countries & {len(catalog)} Attractions)")
    dir_country = st.selectbox(
        "Filter Directory by Country",
        ["All Countries"] + sorted(catalog["Country"].unique().tolist()),
        key="dir_c",
    )
    dir_df = catalog if dir_country == "All Countries" else catalog[catalog["Country"] == dir_country]
    st.dataframe(
        dir_df[["Country", "Continent", "City", "AttractionName", "AttractionType", "AvgRating", "TotalVisits"]].sort_values(
            by=["Country", "AvgRating"], ascending=[True, False]
        ),
        use_container_width=True,
        hide_index=True,
    )
