import streamlit as st
import streamlit.components.v1 as components
import pickle
import numpy as np
import pandas as pd
from PIL import Image
import ocr_module
import json
import os
import random
from datetime import datetime

# --- 1. CONFIGURATION & CLEAN NATIVE STYLING ---
st.set_page_config(page_title="Clinical Diagnostics", layout="wide", page_icon="🔬")

st.markdown("""
    <style>
    /* Clean, Minimalist Clinical Theme */
    .stButton>button { 
        width: 100%; 
        border-radius: 6px; 
        height: 3.2em; 
        background-color: #004080; 
        color: white; 
        font-weight: bold; 
        border: none;
        margin-top: 10px;
    }
    .stButton>button:hover { background-color: #00264d; color: white; }
    
    .med-card { 
        background-color: #ffffff; 
        padding: 15px; 
        border-radius: 8px; 
        border: 1px solid #d9e2ec;
        margin-bottom: 15px;
    }
    
    .prediction-box { padding: 15px; border-radius: 8px; border: 1px solid #d9e2ec; background-color: #f8f9fa; border-top: 5px solid #004080; }
    .primary-advice { padding: 15px; background-color: #e6f2ff; border-left: 5px solid #004080; margin-top: 15px; font-size: 14px; color: #003366; }
    .secondary-alert-box { padding: 15px; border-left: 5px solid #e67300; background-color: #fff2e6; margin-top: 15px; font-size: 14px; color: #804000; }
    .report-card { padding: 15px; border-left: 5px solid #004080; background-color: #ffffff; margin-bottom: 15px; border: 1px solid #d9e2ec; border-radius: 5px;}
    
    .ref-header { font-size: 14px; font-weight: bold; color: #004080; margin-top: 15px; margin-bottom: 5px; border-bottom: 1px solid #d9e2ec; padding-bottom: 3px;}
    .ref-text { font-size: 13px; color: #333333; margin: 0; line-height: 1.6;}
    </style>
    """, unsafe_allow_html=True)

# --- 2. DATABASE MANAGEMENT ---
DB_FILE = "patient_reports.json"

def load_reports():
    if os.path.exists(DB_FILE):
        with open(DB_FILE, 'r') as file: return json.load(file)
    return []

def save_reports(data):
    with open(DB_FILE, 'w') as file: json.dump(data, file, indent=4)

if 'view_report_id' not in st.session_state: st.session_state.view_report_id = None

# --- 3. LOAD MODEL ---
try:
    with open('model.pkl', 'rb') as file:
        model = pickle.load(file)
except FileNotFoundError:
    model = None
    st.error("⚠️ System Offline: model.pkl not found.")

# --- 4. SIDEBAR (REFERENCE VALUES ONLY) ---
with st.sidebar:
    st.image("https://cdn-icons-png.flaticon.com/512/2921/2921147.png", width=60) 
    st.markdown("<h2 style='color: #102a43; margin-top: 10px;'>Lab Reference</h2>", unsafe_allow_html=True)
    st.divider()
    
    st.markdown("<div class='ref-header'>White Blood Cells & Platelets</div>", unsafe_allow_html=True)
    st.markdown("<p class='ref-text'><b>WBC:</b> 4.5 - 11.5 x10³/μL<br><b>PLT:</b> 150 - 450 x10³/μL</p>", unsafe_allow_html=True)
    
    st.markdown("<div class='ref-header'>RBC Indices (Adult Male)</div>", unsafe_allow_html=True)
    st.markdown("<p class='ref-text'><b>Hb:</b> 13.0 - 17.0 g/dL<br><b>RBC:</b> 4.5 - 5.5 x10⁶/μL<br><b>HCT:</b> 40.0 - 52.0 %</p>", unsafe_allow_html=True)
    
    st.markdown("<div class='ref-header'>RBC Indices (Adult Female)</div>", unsafe_allow_html=True)
    st.markdown("<p class='ref-text'><b>Hb:</b> 12.0 - 15.0 g/dL<br><b>RBC:</b> 4.0 - 5.2 x10⁶/μL<br><b>HCT:</b> 36.0 - 46.0 %</p>", unsafe_allow_html=True)
    
    st.markdown("<div class='ref-header'>Morphology (Both Genders)</div>", unsafe_allow_html=True)
    st.markdown("<p class='ref-text'><b>MCV:</b> 80 - 100 fL<br><b>MCH:</b> 27 - 33 pg<br><b>MCHC:</b> 32 - 36 g/dL<br><b>RDW:</b> 11.5 - 14.5 %</p>", unsafe_allow_html=True)

# --- 5. EXPERT SYSTEM LOGIC ---
def check_if_normal(wbc, plt, hb, rbc, hct, mcv, mch, mchc, rdw, gender):
    # Safely ignores optional parameters if user leaves them at 0
    if wbc > 0 and not (4.5 <= wbc <= 11.5): return False
    if plt > 0 and not (150 <= plt <= 450): return False
    if mchc > 0 and not (32.0 <= mchc <= 36.0): return False

    if not (80.0 <= mcv <= 100.0): return False
    if not (27.0 <= mch <= 33.0): return False
    if not (11.5 <= rdw <= 14.5): return False
    
    if gender == "Male":
        if not (13.0 <= hb <= 17.0) or not (4.5 <= rbc <= 5.5): return False
        if hct > 0 and not (40.0 <= hct <= 52.0): return False
    else:
        if not (12.0 <= hb <= 15.0) or not (4.0 <= rbc <= 5.2): return False
        if hct > 0 and not (36.0 <= hct <= 46.0): return False
        
    return True

def get_secondary_alerts(wbc, plt, hb, rbc, hct, mcv, mch, mchc, rdw, gender):
    alerts = []
    hb_low, hb_high = (13.0, 17.0) if gender == "Male" else (12.0, 15.0)
    hct_low, hct_high = (40.0, 52.0) if gender == "Male" else (36.0, 46.0)
    
    if wbc > 0 and wbc < 4.5: alerts.append("🦠 **Low WBC (Leukopenia):** Recommend checking WBC differential.")
    elif wbc > 11.5: alerts.append("🦠 **High WBC (Leukocytosis):** Suggests active infection or inflammation.")

    if plt > 0 and plt < 150: alerts.append("🩸 **Low Platelets (Thrombocytopenia):** Risk of bleeding. Monitor closely.")
    elif plt > 450: alerts.append("🩸 **High Platelets (Thrombocytosis):** Often reactive to inflammation or iron deficiency.")

    if hct > 0 and hct < hct_low: alerts.append("💧 **Low HCT:** Indicates hemodilution or anemia.")
    elif hct > hct_high: alerts.append("🩸 **High HCT:** Correlates with dehydration or elevated red cell mass.")

    if mch > 0 and mch < 27.0: alerts.append("🎨 **Hypochromia (Low MCH):** Cells contain less hemoglobin and appear pale.")
    elif mch > 33.0: alerts.append("🎨 **High MCH:** Often associated with Macrocytosis.")

    if mchc > 0 and mchc < 32.0: alerts.append("🩸 **Low MCHC:** Confirms hypochromia.")
    elif mchc > 36.0: alerts.append("🩸 **High MCHC:** Suggests spherocytosis or autoagglutination.")

    if rdw > 14.5: alerts.append("⚠️ **High RDW (Anisocytosis):** Significant variation in RBC size. Often an early sign of nutritional deficiency.")

    # Flag macrocytic/normocytic anemias if MCV Gatekeeper blocked the AI
    if mcv >= 80.0 and hb < hb_low:
        if mcv > 100.0: alerts.append("🔴 **Macrocytic Anemia:** RBCs are abnormally large. BTT/IDA is unlikely; investigate B12/Folate deficiency.")
        else: alerts.append("⚖️ **Normocytic Anemia:** Anemia is present but cell size is normal. BTT/IDA is less likely; recommend Reticulocyte count.")

    if hb > hb_high: alerts.append("🔴 **High Hb (Polycythemia):** Elevated hemoglobin mass detected.")

    return alerts

# --- 6. CORE PREDICTION LOGIC ---
def run_analysis_and_save(name, age, gender, wbc, plt, hb, rbc, hct, mcv, mch, mchc, rdw):
    if rbc <= 0 or mcv <= 0 or hb <= 0:
        st.error("Error: Hb, RBC, and MCV values must be greater than 0 to run analysis.")
        return

    report_id = f"REP-{random.randint(10000, 99999)}"
    timestamp = datetime.now().strftime("%Y-%m-%d %I:%M %p")
    mentzer = mcv / rbc
    
    final_conclusion, primary_advice = "", ""
    secondary_alerts = []

    is_normal = check_if_normal(wbc, plt, hb, rbc, hct, mcv, mch, mchc, rdw, gender)
    st.markdown('<div class="med-card">', unsafe_allow_html=True) 

    # SCENARIO 1: COMPLETELY NORMAL
    if is_normal:
        st.success("✅ **Primary Conclusion: Normal CBC Profile Detected**")
        final_conclusion = "Normal CBC Profile"
        primary_advice = "All evaluated hematological parameters fall strictly within normal physiological reference ranges. Clinical screening for BTT or IDA is not indicated."
        st.markdown(f'<div class="primary-advice">{primary_advice}</div>', unsafe_allow_html=True)
    
    # SCENARIO 2: ABNORMAL BUT NOT MICROCYTIC (Gatekeeper Blocks AI from guessing BTT)
    elif mcv >= 80.0:
        st.warning(f"⚠️ **Primary Conclusion: Non-Microcytic Abnormality (MCV: {mcv:.1f} fL)**")
        final_conclusion = "Abnormal (Non-Microcytic)"
        primary_advice = "This system specifically evaluates Microcytic Anemias (BTT vs IDA). Because this patient's MCV is ≥ 80 fL, BTT/IDA screening is contraindicated. Please review the secondary alerts below for specific abnormalities."
        st.markdown(f'<div class="primary-advice" style="border-left-color: #e67300; background-color: #fff2e6; color: #804000;">{primary_advice}</div>', unsafe_allow_html=True)
            
    # SCENARIO 3: ABNORMAL AND MICROCYTIC (AI Safely Runs)
    else:
        input_df = pd.DataFrame([[hb, rbc, mcv, mch, rdw, hct, mentzer]], columns=['Hb', 'RBC', 'MCV', 'MCH', 'RDW', 'HCT', 'Mentzer'])
        if model is not None:
            prediction = model.predict(input_df)[0]
            probs = model.predict_proba(input_df)[0]
            conf = probs[prediction] * 100
            
            st.markdown("<h3 style='color: #102a43; margin-bottom: 15px;'>🧬 Primary Screening (BTT vs. IDA)</h3>", unsafe_allow_html=True)
            c1, c2, c3 = st.columns(3)
            c1.metric("Mentzer Index", f"{mentzer:.2f}")
            c2.metric("Confidence Level", f"{conf:.2f}%")
            
            if prediction == 1:
                c3.metric("Classification", "BTT", delta="High Risk", delta_color="inverse")
                final_conclusion = f"BTT Detected ({conf:.1f}%)"
                primary_advice = "🩸 **Action Required:** Profile strongly indicates **Beta Thalassemia Trait (BTT)**. Proceed with Hb Electrophoresis or HPLC for definitive confirmation."
                st.error(f"**DIAGNOSTIC RESULT:** Beta Thalassemia Trait (BTT)")
            else:
                c3.metric("Classification", "IDA", delta="High Risk", delta_color="inverse")
                final_conclusion = f"IDA Detected ({conf:.1f}%)"
                primary_advice = "📉 **Action Required:** Profile strongly indicates **Iron Deficiency Anemia (IDA)**. Recommend evaluating iron stores via Serum Ferritin, TIBC, and Serum Iron tests."
                st.success(f"**DIAGNOSTIC RESULT:** Iron Deficiency Anemia (IDA)")
            
            st.markdown(f'<div class="primary-advice">{primary_advice}</div>', unsafe_allow_html=True)
        
    # ALWAYS pull secondary alerts for any out-of-range parameters
    if not is_normal:
        secondary_alerts = get_secondary_alerts(wbc, plt, hb, rbc, hct, mcv, mch, mchc, rdw, gender)

        if secondary_alerts:
            st.markdown("<h3 style='color: #102a43; margin-top: 25px;'>⚠️ Secondary Parameter Alerts</h3>", unsafe_allow_html=True)
            st.markdown('<div class="secondary-alert-box">', unsafe_allow_html=True)
            for alert in secondary_alerts: st.markdown(f"- {alert}")
            st.markdown('</div>', unsafe_allow_html=True)
         
    st.markdown('</div>', unsafe_allow_html=True)

    report_data = {
        "id": report_id, "date": timestamp, "name": name if name.strip() != "" else "Anonymous",
        "age": age if age.strip() != "" else "Not Specified", "gender": gender,
        "conclusion": final_conclusion, "primary_advice": primary_advice, "secondary_alerts": secondary_alerts,
        "params": {"WBC": wbc, "PLT": plt, "Hb": hb, "RBC": rbc, "HCT": hct, "MCV": mcv, "MCH": mch, "MCHC": mchc, "RDW": rdw, "Mentzer": round(mentzer, 2)}
    }
    
    db = load_reports()
    db.insert(0, report_data) 
    save_reports(db)
    st.toast(f"Report Saved Successfully!", icon="✅")

# --- 7. POP-UP REPORT VIEWER ---
@st.dialog("🖨️ Official Clinical Report", width="large")
def show_report_popup(rep):
    if rep.get('secondary_alerts'):
        alerts_html = "".join([f"<li style='margin-bottom: 8px;'>{s}</li>" for s in rep['secondary_alerts']])
        secondary_section = f"""
        <h3 style="margin-top: 25px; color: #e67300; font-size: 16px; border-bottom: 1px solid #d9e2ec; padding-bottom: 5px;">Secondary Parameter Alerts</h3>
        <div class="alert-box"><ul style="margin: 0; padding-left: 20px;">{alerts_html}</ul></div>
        """
    else:
        secondary_section = ""
        
    html_content = f"""
    <html>
    <head>
    <style>
        body {{ font-family: Arial, sans-serif; padding: 20px; color: #102a43; background: white; }}
        .header {{ text-align: center; color: #004080; margin-bottom: 0px; font-size: 24px; text-transform: uppercase; letter-spacing: 1px; }}
        .sub-header {{ text-align: center; color: #627d98; margin-top: 5px; font-size: 14px; }}
        .patient-info {{ display: flex; justify-content: space-between; margin-top: 20px; background: #f8f9fa; padding: 15px; border-radius: 5px; border: 1px solid #d9e2ec; font-size: 14px; }}
        .table {{ width: 100%; border-collapse: collapse; margin-top: 25px; font-size: 14px; }}
        .table th, .table td {{ border-bottom: 1px solid #d9e2ec; padding: 10px 8px; text-align: left; }}
        .table th {{ background-color: #f0f4f8; color: #334e68; font-weight: bold; text-transform: uppercase; font-size: 12px; }}
        .print-btn {{ margin-top: 30px; padding: 12px 20px; background-color: #004080; color: white; border: none; border-radius: 5px; cursor: pointer; font-size: 16px; font-weight: bold; width: 100%; }}
        .conclusion-box {{ padding: 15px; background-color: #f8f9fa; border-left: 5px solid #004080; margin-top: 15px; font-size: 16px; font-weight: bold; color: #102a43; }}
        .primary-box {{ padding: 15px; background-color: #e6f2ff; border-left: 5px solid #004080; margin-top: 12px; font-size: 14px; color: #003366; }}
        .alert-box {{ padding: 15px; background-color: #fff2e6; border-left: 5px solid #e67300; margin-top: 12px; font-size: 13.5px; color: #804000; }}
        @media print {{ .print-btn {{ display: none; }} body {{ padding: 0; }} }}
    </style>
    </head>
    <body>
        <h2 class="header">FAISALABAD CLINICAL LABORATORY</h2>
        <p class="sub-header">Automated Hematology Screening Report</p>
        
        <div class="patient-info">
            <div>
                <p style="margin: 0 0 5px 0;"><strong>Patient Name:</strong> {rep['name']}</p>
                <p style="margin: 0;"><strong>Age / Gender:</strong> {rep.get('age', 'N/A')} / {rep['gender']}</p>
            </div>
            <div style="text-align: right;">
                <p style="margin: 0 0 5px 0;"><strong>Report ID:</strong> {rep['id']}</p>
                <p style="margin: 0;"><strong>Date:</strong> {rep['date']}</p>
            </div>
        </div>
        
        <table class="table">
            <tr><th>Parameter</th><th>Result</th><th>Units</th></tr>
            <tr><td>WBC</td><td><strong>{rep['params'].get('WBC', 'N/A')}</strong></td><td>10³/μL</td></tr>
            <tr><td>Platelets</td><td><strong>{rep['params'].get('PLT', 'N/A')}</strong></td><td>10³/μL</td></tr>
            <tr><td>Hemoglobin (Hb)</td><td><strong>{rep['params']['Hb']}</strong></td><td>g/dL</td></tr>
            <tr><td>RBC Count</td><td><strong>{rep['params']['RBC']}</strong></td><td>10⁶/μL</td></tr>
            <tr><td>Hematocrit (HCT)</td><td><strong>{rep['params']['HCT']}</strong></td><td>%</td></tr>
            <tr><td>MCV</td><td><strong>{rep['params']['MCV']}</strong></td><td>fL</td></tr>
            <tr><td>MCH</td><td><strong>{rep['params']['MCH']}</strong></td><td>pg</td></tr>
            <tr><td>MCHC</td><td><strong>{rep['params'].get('MCHC', 'N/A')}</strong></td><td>g/dL</td></tr>
            <tr><td>RDW-CV</td><td><strong>{rep['params']['RDW']}</strong></td><td>%</td></tr>
            <tr><td>Mentzer Index</td><td><strong>{rep['params']['Mentzer']}</strong></td><td>-</td></tr>
        </table>
        
        <h3 style="margin-top: 30px; color: #102a43; font-size: 18px; border-bottom: 2px solid #d9e2ec; padding-bottom: 5px;">Primary Diagnosis</h3>
        <div class="conclusion-box">{rep['conclusion']}</div>
        <div class="primary-box">{rep.get('primary_advice', '')}</div>

        {secondary_section}
        
        <p style="margin-top: 35px; font-size: 11px; color: #829ab1; text-align: center; border-top: 1px solid #d9e2ec; padding-top: 15px;">
            *Disclaimer: Generated via Clinical Decision Support System for research purposes. This does not replace official physician diagnosis.*
        </p>
        <button class="print-btn" onclick="window.print()">🖨️ Print Official Report</button>
    </body>
    </html>
    """
    components.html(html_content, height=850, scrolling=True)

# --- 8. CENTRAL NAVIGATION TABS ---
tab1, tab2, tab3 = st.tabs(["✍️ Manual Entry", "📸 Report Extraction (OCR)", "🗄️ Patient History"])

# ==========================================
# TAB 1: MANUAL ENTRY
# ==========================================
with tab1:
    col_main, col_right = st.columns([3, 1])
    
    with col_main:
        st.markdown("<p style='font-size: 16px; font-weight: bold; color: #004080; margin-bottom: 0px;'>Patient Gender (Required)</p>", unsafe_allow_html=True)
        p_gender = st.radio("Gender:", ["Male", "Female"], horizontal=True, key="man_gen", label_visibility="collapsed")
    
    with col_right:
        with st.expander("➕ Patient Details"):
            p_name = st.text_input("Name:", key="man_name")
            p_age = st.text_input("Age:", key="man_age")
            
    st.markdown("<div style='margin-bottom: 10px;'></div>", unsafe_allow_html=True)

    c1, c2, c3 = st.columns(3)
    wbc = c1.number_input("WBC (10³/μL)", 0.0, 50.0, format="%.1f")
    plt = c2.number_input("PLT (10³/μL)", 0, 2000, value=0)
    hb = c3.number_input("Hb (g/dL)", 0.0, 25.0, format="%.1f")
    
    c4, c5, c6 = st.columns(3)
    rbc = c4.number_input("RBC (10⁶/μL)", 0.0, 10.0, format="%.2f")
    hct = c5.number_input("HCT (%)", 0.0, 70.0, format="%.1f")
    mcv = c6.number_input("MCV (fL)", 0.0, 150.0, format="%.1f")
    
    c7, c8, c9 = st.columns(3)
    mch = c7.number_input("MCH (pg)", 0.0, 50.0, format="%.1f")
    mchc = c8.number_input("MCHC (g/dL)", 0.0, 50.0, format="%.1f")
    rdw = c9.number_input("RDW (%)", 0.0, 40.0, format="%.1f")

    if st.button("EXECUTE CLINICAL ANALYSIS"):
        run_analysis_and_save(p_name, p_age, p_gender, wbc, plt, hb, rbc, hct, mcv, mch, mchc, rdw)

# ==========================================
# TAB 2: AUTOMATED IMAGE OCR
# ==========================================
with tab2:
    col_main_ocr, col_right_ocr = st.columns([3, 1])
    with col_main_ocr:
        st.markdown("<p style='font-size: 16px; font-weight: bold; color: #004080; margin-bottom: 0px;'>Patient Gender (Required)</p>", unsafe_allow_html=True)
        p_gender_ocr = st.radio("Gender:", ["Male", "Female"], horizontal=True, key="ocr_gen", label_visibility="collapsed")
    with col_right_ocr:
        with st.expander("➕ Patient Details"):
            p_name_ocr = st.text_input("Name:", key="ocr_name")
            p_age_ocr = st.text_input("Age:", key="ocr_age")

    file = st.file_uploader("Upload Lab Report (JPG/PNG)", type=["jpg", "png", "jpeg"])
    
    if file:
        st.image(file, width=350)
        with st.spinner("Extracting Report Data..."):
            data, _ = ocr_module.extract_cbc_data(file)
            
        st.markdown("<h3 style='color: #102a43;'>Verify Extracted Parameters</h3>", unsafe_allow_html=True)
        
        e1, e2, e3 = st.columns(3)
        u_wbc = e1.number_input("WBC", value=data.get('WBC', 0.0))
        u_plt = e2.number_input("Platelets", value=int(data.get('PLT', 0)))
        u_hb = e3.number_input("Hb", value=data['Hb'])
        
        e4, e5, e6 = st.columns(3)
        u_rbc = e4.number_input("RBC", value=data['RBC'])
        u_hct = e5.number_input("HCT", value=data['HCT'])
        u_mcv = e6.number_input("MCV", value=data['MCV'])
        
        e7, e8, e9 = st.columns(3)
        u_mch = e7.number_input("MCH", value=data['MCH'])
        u_mchc = e8.number_input("MCHC", value=data.get('MCHC', 0.0))
        u_rdw = e9.number_input("RDW", value=data['RDW'])

        if st.button("VALIDATE & EXECUTE ANALYSIS"):
            run_analysis_and_save(p_name_ocr, p_age_ocr, p_gender_ocr, u_wbc, u_plt, u_hb, u_rbc, u_hct, u_mcv, u_mch, u_mchc, u_rdw)

# ==========================================
# TAB 3: PATIENT HISTORY
# ==========================================
with tab3:
    db = load_reports()
    if len(db) == 0:
        st.info("No clinical reports have been saved yet.")
    else:
        col_search, col_btn = st.columns([3, 1])
        with col_search: search_query = st.text_input("🔍 Search Database (Name or ID):", placeholder="Type here...")
        with col_btn:
            st.write(""); st.write("")
            if st.button("🗑️ Clear Database", type="secondary", use_container_width=True): save_reports([]); st.rerun() 

        filtered_db = [r for r in db if search_query.lower() in r['id'].lower() or search_query.lower() in r['name'].lower()] if search_query else db
        st.write(f"**Showing {len(filtered_db)} Clinical Records:**")
        st.divider()
        
        for rep in filtered_db:
            st.markdown(f'<div class="report-card">', unsafe_allow_html=True)
            col1, col2, col3 = st.columns([1.5, 2, 1])
            with col1:
                st.markdown(f"<p style='color: #627d98; font-size: 13px; margin-bottom: 0;'>ID: {rep['id']}</p>", unsafe_allow_html=True)
                st.markdown(f"<p style='color: #102a43; font-weight: bold;'>📅 {rep['date']}</p>", unsafe_allow_html=True)
            with col2:
                st.markdown(f"<p style='color: #102a43; font-weight: bold; margin-bottom: 2px;'>👤 {rep['name']} <span style='color: #627d98; font-weight: normal; font-size: 14px;'>(Age: {rep.get('age', 'N/A')}, {rep['gender']})</span></p>", unsafe_allow_html=True)
                
                conclusion_color = "#004080" 
                if "BTT" in rep['conclusion']: conclusion_color = "#cc0000" 
                elif "IDA" in rep['conclusion']: conclusion_color = "#00802b" 
                elif "Non-Microcytic" in rep['conclusion']: conclusion_color = "#e67300"
                
                st.markdown(f"<p style='color: {conclusion_color}; font-weight: bold; font-size: 15px;'>🔬 {rep['conclusion']}</p>", unsafe_allow_html=True)
            with col3:
                if st.button("📄 View & Print", key=f"view_{rep['id']}", use_container_width=True): show_report_popup(rep)
                if st.button("❌ Delete", key=f"del_{rep['id']}", use_container_width=True): new_db = [r for r in db if r['id'] != rep['id']]; save_reports(new_db); st.rerun() 
            st.markdown('</div>', unsafe_allow_html=True)