# My Travel Planner (MakeMyTrip Clone)

A full-featured MakeMyTrip-inspired travel super-app built with Streamlit and Scikit-Learn.

## Features
- **Complete Country & Attraction Catalog**: Loads every single country and attraction from `country.csv`, `city.csv`, and `item.csv` (even items with zero transactions), enriched with a curated global destination pack (India, UAE, Thailand, Singapore, Japan, France, Switzerland, Italy, UK, USA, Indonesia, Maldives, Australia, and more).
- **MakeMyTrip Super-App Navigation**: Top service strip (`Flights`, `Hotels`, `Holiday Packages`, `Trains`, `Buses`, `Cabs`, `Forex`), promo deal banners, fare type filters (`Regular`, `Student`, `Senior Citizen`, `Armed Forces`), budget range slider, real-world destination photography, and interactive trip booking drawer.
- **3 Machine Learning Models**:
  1. **Recommendation Engine** (Cosine Similarity + Popularity Hybrid)
  2. **Trip Satisfaction Predictor** (Random Forest Regressor)
  3. **Traveler Segment Classifier** (Random Forest Classifier)

## Deployment on Streamlit Community Cloud
1. Extract this archive into your main folder.
2. Place your 9 CSV files (`city.csv`, `continent.csv`, `country.csv`, `item.csv`, `mode.csv`, `region.csv`, `transaction.csv`, `type.csv`, `user.csv`) in the same main folder next to `app.py`.
3. Push to GitHub and deploy `app.py` on https://share.streamlit.io.
