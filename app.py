import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import matplotlib.pyplot as plt
import os
from PIL import Image

from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import RandomForestClassifier


# -------------------------
# 1️⃣ Page Config
# -------------------------
st.set_page_config(page_title="Advanced Fertilizer Recommendation", layout="wide")


# -------------------------
# 🎨 Small UI Styling (CSS)
# -------------------------
st.markdown("""
<style>
.big-title {
    font-size: 38px;
    font-weight: 800;
    color: #0B3D91;
}
.sub-title {
    font-size: 16px;
    color: #444;
    margin-top: -10px;
}
.card {
    background-color: #F6FAFF;
    padding: 18px;
    border-radius: 16px;
    border: 1px solid #E3EEFF;
}
.small-note {
    font-size: 13px;
    color: #666;
}
</style>
""", unsafe_allow_html=True)


# -------------------------
# 0️⃣ Login + Language
# -------------------------
if 'logged_in' not in st.session_state:
    st.session_state.logged_in = False

if not st.session_state.logged_in:
    st.title("🔒 Login")
    username = st.text_input("Username")
    password = st.text_input("Password", type="password")

    if st.button("Login"):
        if username == "farmer" and password == "1234":
            st.session_state.logged_in = True
            st.success("✅ Logged in successfully")
        else:
            st.error("❌ Invalid username or password")

    st.stop()


lang = st.sidebar.selectbox("Language / மொழி", ["English", "தமிழ்"])

translations = {
    "Select Crop": {"English": "Select Crop", "தமிழ்": "பயிரை தேர்ந்தெடு"},
    "Nitrogen (N)": {"English": "Nitrogen (N)", "தமிழ்": "நைட்ரஜன் (N)"},
    "Phosphorus (P)": {"English": "Phosphorus (P)", "தமிழ்": "பாஸ்பரஸ் (P)"},
    "Potassium (K)": {"English": "Potassium (K)", "தமிழ்": "பொட்டாசியம் (K)"},
    "Soil pH": {"English": "Soil pH", "தமிழ்": "மண்ணின் pH"},
    "Temperature (°C)": {"English": "Temperature (°C)", "தமிழ்": "வெயில் வெப்பநிலை (°C)"},
    "Rainfall (mm)": {"English": "Rainfall (mm)", "தமிழ்": "மழை (mm)"},
    "Get Recommendation": {"English": "Get Recommendation", "தமிழ்": "பரிந்துரை பெறுக"},
    "Auto-fill NPK for Crop": {"English": "Auto-fill NPK for Crop", "தமிழ்": "பயிருக்கான NPK தானாக நிரப்புக"},
    "Stage-wise Fertilizer Schedule": {"English": "Stage-wise Fertilizer Schedule", "தமிழ்": "கட்டங்களாக உர அளவு அட்டவணை"},
    "Soil Health Score": {"English": "Soil Health Score", "தமிழ்": "மண் ஆரோக்கிய மதிப்பெண்"},
    "Bags Conversion": {"English": "Bags Conversion", "தமிழ்": "பை (Bag) மாற்றம்"}
}

def t(key):
    return translations.get(key, {}).get(lang, key)


# -------------------------
# Title
# -------------------------
st.markdown("<div class='big-title'>🌱 Advanced Fertilizer Recommendation</div>", unsafe_allow_html=True)
st.markdown("<div class='sub-title'>AI + INO dosage + stage schedule + crop image + bags + soil score</div>", unsafe_allow_html=True)
st.write("")


# -------------------------
# 2️⃣ Dataset
# -------------------------
data = {
    "Crop": ["Rice", "Wheat", "Maize", "Sugarcane", "Cotton",
             "Tomato", "Potato", "Millets", "Barley", "Soybean",
             "Groundnut", "Cabbage", "Onion", "Chili", "Brinjal",
             "Cauliflower", "Carrot", "Mustard", "Tea", "Coffee"],
    "N": [40, 50, 45, 55, 50, 35, 40, 38, 48, 42, 41, 37, 39, 36, 38, 37, 35, 43, 50, 48],
    "P": [35, 40, 30, 45, 30, 28, 32, 25, 35, 30, 33, 29, 31, 27, 29, 28, 26, 30, 40, 38],
    "K": [30, 50, 40, 50, 35, 20, 25, 22, 30, 28, 27, 23, 26, 24, 25, 23, 21, 29, 45, 42],
    "Fertilizer": ["Urea+DAP+MOP", "DAP+MOP", "Urea+SSP", "Urea", "DAP", "NPK", "Urea+MOP",
                   "NPK", "DAP+MOP", "Urea+SSP", "NPK", "DAP", "Urea", "NPK", "DAP+MOP",
                   "NPK", "Urea", "DAP+MOP", "NPK", "Urea+MOP"]
}

df = pd.DataFrame(data)


# -------------------------
# 3️⃣ Encoding + Scaling
# -------------------------
le = LabelEncoder()
df["Crop_enc"] = le.fit_transform(df["Crop"])

scaler = StandardScaler()
X = df[["N", "P", "K", "Crop_enc"]]
X_scaled = scaler.fit_transform(X)


# -------------------------
# 4️⃣ Models
# -------------------------
kmeans = KMeans(n_clusters=5, random_state=42, n_init=10)
df["Cluster"] = kmeans.fit_predict(X_scaled)

rf = RandomForestClassifier(n_estimators=80, max_depth=6, random_state=42)
rf.fit(X_scaled, df["Fertilizer"])


# -------------------------
# 5️⃣ INO Algorithm
# -------------------------
crop_req = {
    "Rice": [100, 50, 50],
    "Wheat": [90, 40, 40],
    "Maize": [80, 35, 40],
    "Sugarcane": [120, 60, 60],
    "Cotton": [100, 50, 50],
    "Tomato": [50, 30, 30],
    "Potato": [60, 35, 30],
    "Millets": [50, 25, 30],
    "Barley": [80, 40, 35],
    "Soybean": [60, 30, 30],
    "Groundnut": [50, 30, 30],
    "Cabbage": [40, 25, 25],
    "Onion": [50, 30, 30],
    "Chili": [40, 25, 25],
    "Brinjal": [50, 30, 30],
    "Cauliflower": [40, 25, 25],
    "Carrot": [35, 20, 20],
    "Mustard": [50, 30, 30],
    "Tea": [70, 40, 40],
    "Coffee": [60, 35, 35]
}

def ino_recommend(N_soil, P_soil, K_soil, crop):
    req = crop_req.get(crop, [50, 30, 30])
    N_rec = max(req[0] - N_soil, 0)
    P_rec = max(req[1] - P_soil, 0)
    K_rec = max(req[2] - K_soil, 0)
    return N_rec, P_rec, K_rec


# -------------------------
# 6️⃣ Stage Split
# -------------------------
def split_dosage(N_rec, P_rec, K_rec):
    stages = {
        "Stage 1 - Basal (Planting)": (0.40, 0.60, 0.40),
        "Stage 2 - Vegetative (20–30 days)": (0.35, 0.25, 0.30),
        "Stage 3 - Flowering/Fruiting": (0.25, 0.15, 0.30)
    }

    schedule = []
    for stage, (n_ratio, p_ratio, k_ratio) in stages.items():
        schedule.append({
            "Stage": stage,
            "N (kg/acre)": round(N_rec * n_ratio, 1),
            "P (kg/acre)": round(P_rec * p_ratio, 1),
            "K (kg/acre)": round(K_rec * k_ratio, 1)
        })
    return pd.DataFrame(schedule)


# -------------------------
# 🧮 Bags Conversion (NEW)
# -------------------------
def kg_to_bags(kg, bag_size=50):
    if kg <= 0:
        return 0.0
    return round(kg / bag_size, 2)

def fertilizer_bag_conversion(rec_string, N_rec, P_rec, K_rec, bag_size=50):
    """
    Very simple conversion logic:
    - Urea provides N (46%)
    - DAP provides P (46% P2O5) + N (18%)  [we only use for P in this demo]
    - MOP provides K (60% K2O)
    - NPK assumed 17:17:17 (demo)
    """
    urea_kg = 0
    dap_kg = 0
    mop_kg = 0
    npk_kg = 0

    rec_string = rec_string.upper()

    # If recommendation says NPK, use 17:17:17
    if "NPK" in rec_string:
        # NPK for N,P,K requirement (approx)
        # Take max requirement / 0.17 as base
        base = max(N_rec/0.17 if N_rec else 0,
                   P_rec/0.17 if P_rec else 0,
                   K_rec/0.17 if K_rec else 0)
        npk_kg = base

    else:
        # Urea for N
        if "UREA" in rec_string:
            urea_kg = N_rec / 0.46 if N_rec else 0

        # DAP for P
        if "DAP" in rec_string:
            dap_kg = P_rec / 0.46 if P_rec else 0

        # MOP for K
        if "MOP" in rec_string:
            mop_kg = K_rec / 0.60 if K_rec else 0

    # Bags
    result = {
        "Urea (kg)": round(urea_kg, 1),
        "Urea (bags)": kg_to_bags(urea_kg, bag_size),
        "DAP (kg)": round(dap_kg, 1),
        "DAP (bags)": kg_to_bags(dap_kg, bag_size),
        "MOP (kg)": round(mop_kg, 1),
        "MOP (bags)": kg_to_bags(mop_kg, bag_size),
        "NPK 17:17:17 (kg)": round(npk_kg, 1),
        "NPK (bags)": kg_to_bags(npk_kg, bag_size),
    }
    return pd.DataFrame([result])


# -------------------------
# 🧠 Soil Health Score (NEW)
# -------------------------
def soil_health_score(N, P, K, pH, temp, rain):
    """
    Score out of 100
    - N,P,K adequacy based on thresholds
    - pH optimum 6.0 to 7.5
    - temp and rainfall moderate scoring
    """

    score = 100

    # NPK penalty
    if N < 30:
        score -= 15
    elif N < 50:
        score -= 7

    if P < 25:
        score -= 15
    elif P < 35:
        score -= 7

    if K < 25:
        score -= 15
    elif K < 35:
        score -= 7

    # pH penalty
    if pH < 5.5:
        score -= 15
    elif pH > 7.8:
        score -= 12
    elif pH < 6.0 or pH > 7.5:
        score -= 6

    # Climate penalty
    if temp > 38:
        score -= 8
    elif temp > 34:
        score -= 4

    if rain < 50:
        score -= 8
    elif rain < 100:
        score -= 4

    score = max(min(score, 100), 0)

    if score >= 85:
        label = "Excellent"
    elif score >= 70:
        label = "Good"
    elif score >= 55:
        label = "Moderate"
    else:
        label = "Poor"

    return score, label


# -------------------------
# 7️⃣ Recommendation Function
# -------------------------
def recommend_fertilizer(N, P, K, crop_enc, crop, pH, temp, rain):
    user = np.array([[N, P, K, crop_enc]])
    user_scaled = scaler.transform(user)

    cluster = kmeans.predict(user_scaled)[0]
    kmeans_rec = df[df["Cluster"] == cluster]["Fertilizer"].mode()[0]

    rf_probs = rf.predict_proba(user_scaled)[0]
    top3 = rf.classes_[np.argsort(rf_probs)[-3:][::-1]]
    rf_rec = top3[0]

    confidence = (rf_probs.max() + (rf_rec == kmeans_rec)) / 2 * 100
    rec = rf_rec

    # Soil pH adjustment
    if pH < 5.5:
        rec += " + Lime"
    elif pH > 7.5:
        rec += " + Sulfur"

    climate_msg = []
    if temp > 35:
        climate_msg.append("High temperature – irrigation required")
    if rain < 50:
        climate_msg.append("Low rainfall – water stress risk")

    # INO Dosage
    N_rec, P_rec, K_rec = ino_recommend(N, P, K, crop)
    schedule_df = split_dosage(N_rec, P_rec, K_rec)

    # Yield prediction
    yield_index = (N + P + K) * 0.5 + (N_rec + P_rec + K_rec) * 0.5

    return rec, top3, confidence, climate_msg, cluster, (N_rec, P_rec, K_rec), yield_index, schedule_df


# -------------------------
# Sidebar Inputs (NEW UI)
# -------------------------
st.sidebar.header("⚙️ Inputs")

crop = st.sidebar.selectbox(t("Select Crop"), df["Crop"])

if 'N' not in st.session_state:
    st.session_state.N = 45
if 'P' not in st.session_state:
    st.session_state.P = 30
if 'K' not in st.session_state:
    st.session_state.K = 30

if st.sidebar.button(t("Auto-fill NPK for Crop")):
    row = df[df["Crop"] == crop].iloc[0]
    st.session_state.N = int(row["N"])
    st.session_state.P = int(row["P"])
    st.session_state.K = int(row["K"])

N = st.sidebar.slider(t("Nitrogen (N)"), 0, 150, st.session_state.get("N", 45))
P = st.sidebar.slider(t("Phosphorus (P)"), 0, 150, st.session_state.get("P", 30))
K = st.sidebar.slider(t("Potassium (K)"), 0, 150, st.session_state.get("K", 30))
pH = st.sidebar.slider(t("Soil pH"), 4.0, 9.0, 6.5, 0.1)
temp = st.sidebar.slider(t("Temperature (°C)"), 0, 50, 28)
rain = st.sidebar.slider(t("Rainfall (mm)"), 0, 500, 120)

bag_size = st.sidebar.selectbox("🧺 Bag Size (kg)", [50, 45, 40, 25], index=0)

run_btn = st.sidebar.button("🚀 " + t("Get Recommendation"))


# -------------------------
# Main Layout (2 Columns)
# -------------------------
colA, colB = st.columns([1, 1])


# -------------------------
# Crop Image
# -------------------------
with colA:
    st.markdown("<div class='card'>", unsafe_allow_html=True)
    st.subheader("🌾 Crop Preview")

    crop_image_map = {
        "Rice": "rice.jpg",
        "Wheat": "wheat.jpg",
        "Maize": "maize.jpg",
        "Sugarcane": "sugarcane.jpg",
        "Cotton": "cotton.jpg",
        "Tomato": "tomato.jpg",
        "Potato": "potato.jpg",
        "Millets": "millets.jpg",
        "Barley": "barley.jpg",
        "Soybean": "soybean.jpg",
        "Groundnut": "groundnut.jpg",
        "Cabbage": "cabbage.jpg",
        "Onion": "onion.jpg",
        "Chili": "chili.jpg",
        "Brinjal": "brinjal.jpg",
        "Cauliflower": "cauliflower.jpg",
        "Carrot": "carrot.jpg",
        "Mustard": "mustard.jpg",
        "Tea": "tea.jpg",
        "Coffee": "coffee.jpg"
    }

    img_file = crop_image_map.get(crop)
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    img_path = os.path.join(BASE_DIR, "crop_images", img_file) if img_file else None

    if img_path and os.path.exists(img_path):
        img = Image.open(img_path)
        st.image(img, use_container_width=True)
    else:
        st.info("📷 Crop image not found. Add image inside crop_images folder.")
    st.markdown("</div>", unsafe_allow_html=True)


# -------------------------
# Output
# -------------------------
with colB:
    st.markdown("<div class='card'>", unsafe_allow_html=True)
    st.subheader("📌 Recommendation Output")

    if run_btn:
        crop_enc = le.transform([crop])[0]
        rec, top3, conf, climate_msg, clust, ino_dosage, yield_index, schedule_df = recommend_fertilizer(
            N, P, K, crop_enc, crop, pH, temp, rain
        )
        N_rec, P_rec, K_rec = ino_dosage

        # Soil health score
        shs, shs_label = soil_health_score(N, P, K, pH, temp, rain)

        # Metrics
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("📊 Confidence", f"{conf:.1f}%")
        m2.metric("🌿 Yield Index", f"{yield_index:.1f}")
        m3.metric("🧠 Cluster", str(clust))
        m4.metric("🧪 Soil Score", f"{shs}/100", shs_label)

        st.success(f"💊 Recommended Fertilizer: **{rec}**")
        st.write("🏆 Top 3 Options:", list(top3))

        # Alerts in expander
        with st.expander("🧪 Soil & Climate Alerts"):
            if N < 30:
                st.warning("⚠️ Nitrogen deficiency – apply Urea")
            if P < 25:
                st.warning("⚠️ Phosphorus deficiency – apply DAP")
            if K < 25:
                st.warning("⚠️ Potassium deficiency – apply MOP")
            for msg in climate_msg:
                st.error(f"🌡️ {msg}")

        # Tabs
        tab1, tab2, tab3, tab4, tab5 = st.tabs(
            ["📈 INO Dosage", "📅 Stage Schedule", "🧮 Bags + Soil Health", "📊 Graphs", "📄 Report"]
        )

        with tab1:
            st.write("### Recommended Dosage (INO)")
            c1, c2, c3 = st.columns(3)
            with c1:
                st.write("Nitrogen (N)")
                st.progress(min(N_rec / 150, 1.0))
                st.caption(f"{N_rec} kg/acre")
            with c2:
                st.write("Phosphorus (P)")
                st.progress(min(P_rec / 150, 1.0))
                st.caption(f"{P_rec} kg/acre")
            with c3:
                st.write("Potassium (K)")
                st.progress(min(K_rec / 150, 1.0))
                st.caption(f"{K_rec} kg/acre")

        with tab2:
            st.write("### 📅 Stage-wise Schedule (Advanced INO)")
            st.dataframe(schedule_df, use_container_width=True)

            st.download_button(
                "📅 Download Stage-wise Schedule",
                data=schedule_df.to_csv(index=False),
                file_name="fertilizer_stage_schedule.csv"
            )

        with tab5:
            report = pd.DataFrame({
                "Crop": [crop],
                "Soil N": [N], "Soil P": [P], "Soil K": [K],
                "Soil pH": [pH],
                "Temperature": [temp],
                "Rainfall": [rain],
                "Recommended Fertilizer": [rec],
                "Top 3": [str(top3)],
                "INO Dosage": [f"N:{N_rec} P:{P_rec} K:{K_rec}"],
                "Confidence": [conf],
                "Yield Index": [yield_index],
                "Soil Health Score": [f"{shs}/100 ({shs_label})"]
            })

            schedule_text = "\n".join(
                [f"{row['Stage']} => N:{row['N (kg/acre)']} P:{row['P (kg/acre)']} K:{row['K (kg/acre)']}"
                 for _, row in schedule_df.iterrows()]
            )
            report["Stage Schedule"] = [schedule_text]

            st.download_button(
                "📄 Download Full Recommendation Report",
                data=report.to_csv(index=False),
                file_name="fertilizer_report.csv"
            )

        with tab3:
            st.write(f"### 🧪 {t('Soil Health Score')}")
            st.progress(shs / 100)
            st.write(f"**Score:** {shs}/100  |  **Status:** {shs_label}")
            st.markdown("<div class='small-note'>Score is calculated using NPK levels, pH balance, and climate stress.</div>", unsafe_allow_html=True)

            st.write("")
            st.write(f"### 🧮 {t('Bags Conversion')}")
            bag_df = fertilizer_bag_conversion(rec, N_rec, P_rec, K_rec, bag_size=bag_size)
            st.dataframe(bag_df, use_container_width=True)

            st.download_button(
                "🧮 Download Bags Conversion",
                data=bag_df.to_csv(index=False),
                file_name="bags_conversion.csv"
            )

        with tab4:
            st.write("### 📊 NPK Comparison")
            fig, ax = plt.subplots()
            ax.bar(["N", "P", "K"], [N_rec, P_rec, K_rec], label="Recommended")
            ax.bar(["N", "P", "K"], [N, P, K], alpha=0.5, label="Current Soil")
            ax.set_ylabel("kg/acre")
            ax.legend()
            st.pyplot(fig)

            st.write("### 🌐 3D Cluster View")
            fig3d = px.scatter_3d(df, x="N", y="P", z="K", color="Cluster", title="NPK Clusters")
            fig3d.add_scatter3d(
                x=[N], y=[P], z=[K],
                mode="markers",
                marker=dict(size=10, color="red"),
                name="Your Soil"
            )
            st.plotly_chart(fig3d, use_container_width=True)

    else:
        st.info("👈 Sidebar la inputs set panni, **Get Recommendation** click pannunga.")

    st.markdown("</div>", unsafe_allow_html=True)
