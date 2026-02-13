import streamlit as st
import joblib
import numpy as np
import time

# ---------------- CONFIG ----------------
st.set_page_config(
    page_title="AI Resale Valuator",
    page_icon="👕",
    layout="centered"
)

# ---------------- CUSTOM CSS ----------------
st.markdown("""
<style>
    .stButton>button {
        width: 100%;
        border-radius: 10px;
        height: 3em;
        font-weight: bold;
    }
    .big-font {
        font-size: 20px !important;
        font-weight: 500;
        color: #333;
    }
    div[data-testid="stMetricValue"] {
        font-size: 42px;
        color: #00CC66;
    }
</style>
""", unsafe_allow_html=True)

# ---------------- LOAD MODEL ----------------

model = joblib.load("resale_model.pkl")

# ---------------- HERO SECTION ----------------
st.markdown("<h1 style='text-align: center;'>👕 AI Resale Valuator</h1>", unsafe_allow_html=True)
st.markdown("<p style='text-align: center; color: gray; margin-bottom: 20px;'>เช็กราคาขายต่อเสื้อผ้ามือสองของคุณ ได้ราคาดี ไม่โดนกดราคา</p>", unsafe_allow_html=True)

# --- How it works (Visual Guide) ---
st.markdown("---")
c1, c2, c3 = st.columns(3)
with c1:
    st.markdown("<div style='text-align: center;'>📝<br><b>1. กรอกข้อมูล</b><br><small>สภาพของและราคาซื้อ</small></div>", unsafe_allow_html=True)
with c2:
    st.markdown("<div style='text-align: center;'>🧠<br><b>2. AI วิเคราะห์</b><br><small>เปรียบเทียบข้อมูลตลาด</small></div>", unsafe_allow_html=True)
with c3:
    st.markdown("<div style='text-align: center;'>💰<br><b>3. รู้ราคาขาย</b><br><small>แนะนำราคาที่เหมาะสม</small></div>", unsafe_allow_html=True)
st.markdown("---")

# ---------------- STEP 1: INPUTS ----------------
st.subheader("🛍️ ข้อมูลสินค้า")

with st.container(border=True):
    col1, col2 = st.columns(2)

    with col1:
        purchase_price = st.number_input(
            "🏷️ ราคาตอนซื้อ (บาท)",
            min_value=0,
            step=100,
            help="ราคาป้าย หรือราคาที่คุณซื้อสินค้ามาจริง"
        )
        
        age_months = st.slider(
            "⏳ อายุการใช้งาน (เดือน)",
            1, 24, 6,
            help="ระยะเวลาตั้งแต่ซื้อมาจนถึงปัจจุบัน"
        )

    with col2:
        condition_map = {
            "1 - แย่มาก (มีตำหนิเยอะ)": 1,
            "2 - พอใช้ (มีร่องรอย)": 2,
            "3 - ปานกลาง (สภาพปกติ)": 3,
            "4 - ดีมาก (ใช้น้อย)": 4,
            "5 - เหมือนใหม่ (New)": 5
        }
        selected_condition = st.selectbox(
            "⭐ สภาพสินค้า",
            options=list(condition_map.keys()),
            index=2,
            help="ประเมินตามความเป็นจริง"
        )
        condition_val = condition_map[selected_condition]

        brand_map = {
            "1 - ไม่มีแบรนด์ / ทั่วไป": 1,
            "2 - แบรนด์ห้าง / Street": 2,
            "3 - แบรนด์เนม / Hi-End": 3
        }
        selected_brand = st.selectbox(
            "💎 ระดับแบรนด์",
            options=list(brand_map.keys()),
            help="ระดับความนิยมของแบรนด์"
        )
        brand_val = brand_map[selected_brand]

# ---------------- STEP 2: ACTION & RESULT ----------------
st.write("") # Spacer
analyze_btn = st.button("🔮 ประเมินราคาขายต่อ", type="primary", use_container_width=True)

if analyze_btn:
    if purchase_price == 0:
        st.error("⚠️ กรุณากรอกราคาตอนซื้อ เพื่อให้ระบบคำนวณส่วนต่างได้")
    else:
        with st.spinner("🤖 AI กำลังประมวลผล..."):
            time.sleep(1.2)

            # Prepare Data
            input_data = np.array([[age_months, condition_val, brand_val]])
            
            # Prediction
            ratio_pred = model.predict(input_data)[0]
            resale_price_pred = ratio_pred * purchase_price
            
            if resale_price_pred < 0: resale_price_pred = 0

            loss_percent = (1 - ratio_pred) * 100
            if loss_percent < 0: loss_percent = 0

        # --- RESULT SECTION ---
        st.markdown("---")
        st.subheader("ผลการประเมิน")
        
        with st.container(border=True):
            r_col1, r_col2 = st.columns([1.5, 1])
            
            with r_col1:
                st.metric(
                    label="💰 ราคาขายต่อที่แนะนำ",
                    value=f"{resale_price_pred:,.0f} บาท",
                    delta=f"-{loss_percent:.1f}% จากราคาป้าย", # ใส่เครื่องหมายลบ และเปลี่ยนสี
                    delta_color="inverse" # สีแดง เพื่อสื่อว่าราคามันลดลงนะ
                )
            
            with r_col2:
                # แสดงคำแนะนำ
                if ratio_pred > 0.7:
                    st.success("🔥 สินค้ายอดนิยม! สภาพดีมาก ราคาไม่ตก")
                elif ratio_pred > 0.4:
                    st.info("✅ ราคามาตรฐาน สามารถขายออกได้ง่าย")
                else:
                    st.warning("📉 ราคาตกลงเยอะ ควรเน้นขายไว")

        #ข้อความอธิบายเรื่องค่าเสื่อมราคา
        st.info(
            "**ทำไมราคาถึงลดลง?**\n\n"
            "เมื่อเปลี่ยนสถานะเป็น **'มือสอง'** แม้ไม่ผ่านการใช้งาน "
            "แต่มูลค่าตลาดจะต่างจากของใหม่ในช้อป ราคานี้จึงปรับเพื่อให้ดู **'คุ้มค่าและน่าซื้อ'**"
        )

        st.caption(f"*ราคาจริงอาจปรับเปลี่ยนได้ขึ้นอยู่กับความพึงพอใจของผู้ซื้อและผู้ขาย")

# ---------------- FOOTER / TECH SPECS ----------------
st.write("")
with st.expander("📊 ดูประสิทธิภาพโมเดล (Technical Info)"):
    colA, colB = st.columns(2)
    with colA:
        st.metric("Model Accuracy (R²)", "0.56", help="ความแม่นยำของโมเดลเทียบกับข้อมูลจริง")
    with colB:
        st.metric("Error Rate (MAE)", "±147 บาท", help="ราคาอาจคลาดเคลื่อนบวกลบไม่เกินนี้")
    st.caption("Model: Multiple Linear Regression | Trained on Real Market Data")