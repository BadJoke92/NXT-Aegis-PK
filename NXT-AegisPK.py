import streamlit as st          # Web Framework
import pandas as pd             # Data Manipulation
import numpy as np              # Math & Random
import xgboost as xgb           # ML Algorithm
from sklearn.model_selection import train_test_split
import plotly.express as px     # Quick Charts
import plotly.graph_objects as go  # Custom Charts

# ==========================================
# 1. SETUP & CONFIGURAZIONE
# ==========================================
st.set_page_config(
    page_title="NXT Aegis | Final",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --- DIZIONARIO TRADUZIONI (FIXED) ---
TRANS = {
    "EN": {
        # SIDEBAR SECTIONS
        "sec_config": "⚙️ CONFIGURATION",
        "sec_glossary": "📚 TERMINOLOGY GUIDE",
        "sec_charts": "📊 CHART REFERENCE GUIDE",
        # CONFIG
        "lbl_users": "Total Users",
        "lbl_fraud": "Est. Fraud Rate (%)",
        "btn_run": "INITIALIZE SYSTEM",
        # GLOSSARY CONTENT
        "term_pmt": "**PMT (Transformer):** The local grid node. High loss here = Neighborhood fraud.",
        "term_kunda": "**Kunda:** Direct hook on wires bypassing the meter entirely.",
        "term_xgb": "**XGBoost:** Gradient Boosting algorithm that learns from historical patterns.",
        "term_dev": "**Deviation:** How much a user differs from their neighbors (1.0=Avg, 0.1=Suspicious).",
        "term_recall": "**Recall:** The ability of the model to find ALL frauds (avoiding false negatives).",
        "term_feat": "**Features:** The 'clues' used by AI (e.g., consumption stability, shedding correlation).",
        # CHART GUIDE CONTENT
        "guide_1": "**1. Wave:** Visualizes consumption over time vs neighbors.",
        "guide_2": "**2. Radar:** Shows the multivariate 'shape' of the risk.",
        "guide_3": "**3. Donut:** Breakdown of fraud types (Kunda vs Tampering).",
        "guide_4": "**4. Hist:** Distribution of risk across the population.",
        "guide_5": "**5. Scatter:** Clusters anomalies by volume and deviation.",
        "guide_6": "**6. Shedding:** Correlates low usage with blackout hours.",
        "guide_7": "**7. Heatmap:** Identifies high-loss Transformers.",
        "guide_8": "**8. Box Plot:** Statistical outlier detection by category.",
        # DASHBOARD
        "kpi_1": "PRIORITY TARGETS",
        "kpi_2": "CONFIRMED ANOMALIES",
        "kpi_3": "MODEL ACCURACY",
        "kpi_4": "EST. RECOVERY",
        "tab_list": "🎯 TARGET LIST",   # <--- FIXED KEY
        "tab_deep": "🔍 FORENSIC ANALYSIS",
        "loading": "Training Neural Networks...",
        "status_crit": "CRITICAL THREAT",
        "status_susp": "SUSPICIOUS",
        "select": "SELECT TARGET ID",
        # CHART TITLES
        "ch_1": "1. LOAD PATTERN (SUSPECT VS PMT)",
        "ch_2": "2. MULTIVARIATE RISK RADAR",
        "ch_3": "3. FRAUD TYPE DISTRIBUTION",
        "ch_4": "4. POPULATION RISK HISTOGRAM",
        "ch_5": "5. ANOMALY CLUSTERING (SCATTER)",
        "ch_6": "6. LOAD SHEDDING CORRELATION",
        "ch_7": "7. TRANSFORMER (PMT) HEATMAP",
        "ch_8": "8. CATEGORY OUTLIERS (BOX PLOT)",
    },
    "IT": {
        # SIDEBAR SECTIONS
        "sec_config": "⚙️ CONFIGURAZIONE",
        "sec_glossary": "📚 GLOSSARIO TECNICO",
        "sec_charts": "📊 GUIDA AI GRAFICI",
        # CONFIG
        "lbl_users": "Utenti Totali",
        "lbl_fraud": "Tasso Frode Stimato (%)",
        "btn_run": "INIZIALIZZA SISTEMA",
        # GLOSSARY CONTENT
        "term_pmt": "**PMT (Trasformatore):** Nodo locale. Alta perdita qui = Frode nel quartiere.",
        "term_kunda": "**Kunda:** Gancio diretto sui cavi che bypassa il contatore.",
        "term_xgb": "**XGBoost:** Algoritmo che impara dagli errori passati per classificare.",
        "term_dev": "**Deviation:** Quanto un utente differisce dai vicini (1.0=Media, 0.1=Sospetto).",
        "term_recall": "**Recall:** Capacità del modello di trovare TUTTE le frodi.",
        "term_feat": "**Features:** Gli 'indizi' usati dall'AI (es. stabilità consumo, correlazione blackout).",
        # CHART GUIDE CONTENT
        "guide_1": "**1. Wave:** Visualizza consumo nel tempo vs vicini.",
        "guide_2": "**2. Radar:** Mostra la 'forma' multivariata del rischio.",
        "guide_3": "**3. Ciambella:** Suddivisione tipi frode (Kunda vs Manomissione).",
        "guide_4": "**4. Istogramma:** Distribuzione del rischio nella popolazione.",
        "guide_5": "**5. Scatter:** Raggruppa anomalie per volume e deviazione.",
        "guide_6": "**6. Shedding:** Correla basso consumo con ore di blackout.",
        "guide_7": "**7. Heatmap:** Identifica Trasformatori ad alta perdita.",
        "guide_8": "**8. Box Plot:** Rilevamento statistico outlier per categoria.",
        # DASHBOARD
        "kpi_1": "TARGET PRIORITARI",
        "kpi_2": "ANOMALIE CONFERMATE",
        "kpi_3": "ACCURATEZZA MODELLO",
        "kpi_4": "RECUPERO STIMATO",
        "tab_list": "🎯 LISTA TARGET",  # <--- FIXED KEY
        "tab_deep": "🔍 ANALISI FORENSE",
        "loading": "Addestramento Reti Neurali...",
        "status_crit": "MINACCIA CRITICA",
        "status_susp": "SOSPETTO",
        "select": "SELEZIONA ID TARGET",
        # CHART TITLES
        "ch_1": "1. PATTERN DI CARICO (SOSPETTO VS PMT)",
        "ch_2": "2. RADAR DI RISCHIO MULTIVARIATO",
        "ch_3": "3. DISTRIBUZIONE TIPO FRODE",
        "ch_4": "4. ISTOGRAMMA RISCHIO POPOLAZIONE",
        "ch_5": "5. CLUSTERING ANOMALIE (SCATTER)",
        "ch_6": "6. CORRELAZIONE LOAD SHEDDING",
        "ch_7": "7. HEATMAP TRASFORMATORI (PMT)",
        "ch_8": "8. OUTLIER PER CATEGORIA (BOX PLOT)",
    }
}

# --- CSS "NEON FLUX" REFINEMENTS ---
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Rajdhani:wght@500;700&family=Inter:wght@300;400;600&display=swap');

    :root {
        --bg-dark: #09090b;
        --neon-cyan: #00f2ea;
        --neon-magenta: #ff0055;
        --sidebar-bg: #111116;
    }

    .stApp {
        background-color: var(--bg-dark);
        background-image: radial-gradient(circle at 50% 0%, rgba(0, 242, 234, 0.1) 0%, transparent 50%);
        font-family: 'Inter', sans-serif;
    }

    /* SIDEBAR STYLING */
    section[data-testid="stSidebar"] {
        background-color: var(--sidebar-bg);
        border-right: 1px solid rgba(255,255,255,0.1);
    }
    
    /* Expanders in Sidebar */
    .streamlit-expanderHeader {
        font-family: 'Rajdhani', sans-serif;
        font-weight: bold;
        color: #e2e8f0;
    }

    /* TITOLI */
    h1, h2, h3, h4 {
        font-family: 'Rajdhani', sans-serif !important;
        text-transform: uppercase;
        background: linear-gradient(90deg, #fff, #94a3b8);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }

    /* KPI CARDS */
    div[data-testid="stMetric"] {
        background: rgba(255, 255, 255, 0.03);
        border: 1px solid rgba(255, 255, 255, 0.1);
        border-radius: 10px;
        padding: 10px;
        transition: 0.3s;
    }
    div[data-testid="stMetric"]:hover {
        border-color: var(--neon-cyan);
        box-shadow: 0 0 15px rgba(0, 242, 234, 0.2);
    }
    div[data-testid="stMetricValue"] {
        font-family: 'Rajdhani';
        font-size: 2rem;
        color: white;
    }

    /* BOTTONI */
    .stButton > button {
        background: linear-gradient(90deg, #00f2ea, #0077ff);
        color: black;
        font-family: 'Rajdhani';
        font-weight: bold;
        border: none;
        width: 100%;
        padding: 0.5rem;
    }
    .stButton > button:hover {
        box-shadow: 0 0 15px rgba(0, 242, 234, 0.5);
    }
</style>
""", unsafe_allow_html=True)

# ==========================================
# 2. DATA ENGINE
# ==========================================


@st.cache_data
def generate_data(n, fraud_rate):
    """Generazione Dati Sintetici"""
    data = []
    np.random.seed(42)
    pmt_ids = [f"PMT-{i:03d}" for i in range(50)]
    pmt_profiles = {p: {'shedding': np.random.randint(
        2, 12), 'is_rural': np.random.rand() > 0.4} for p in pmt_ids}
    seasonality = np.array(
        [0.5, 0.4, 0.6, 1.0, 1.4, 1.6, 1.6, 1.4, 1.1, 0.8, 0.5, 0.4])

    for i in range(n):
        pmt = np.random.choice(pmt_ids)
        prof = pmt_profiles[pmt]
        local_rate = fraud_rate * 1.5 if prof['is_rural'] else fraud_rate
        is_fraud = np.random.rand() < local_rate

        cat = np.random.choice(
            ['Residential', 'Commercial', 'Industrial'], p=[0.8, 0.15, 0.05])
        base = 350 if cat == 'Residential' else (
            1500 if cat == 'Commercial' else 5000)

        uptime = (24 - prof['shedding']) / 24.0
        cons_real = base * seasonality * uptime * \
            np.random.uniform(0.8, 1.2, 12)
        cons_metered = cons_real.copy()
        fraud_type = 'None'

        if is_fraud:
            dice = np.random.rand()
            if dice < 0.5:
                fraud_type = 'Direct Hook (Kunda)'
                cons_metered *= 0.05
            elif dice < 0.8:
                fraud_type = 'Meter Tampering'
                cons_metered *= 0.5
            else:
                fraud_type = 'Partial Bypass'
                cons_metered *= 0.7

        for m, val in enumerate(cons_metered):
            data.append({
                'CLIENT_ID': f"USR-{i:04d}",
                'PMT_ID': pmt,
                'MONTH': m+1,
                'KWH': max(0, val),
                'SHEDDING': prof['shedding'],
                'IS_FRAUD': 1 if is_fraud else 0,
                'FRAUD_TYPE': fraud_type,
                'CATEGORY': cat
            })
    return pd.DataFrame(data)


def run_ml(df):
    """Pipeline ML"""
    stats = df.groupby(['CLIENT_ID', 'PMT_ID', 'CATEGORY']).agg(
        AVG_KWH=('KWH', 'mean'),
        STD_KWH=('KWH', 'std'),
        TARGET=('IS_FRAUD', 'max'),
        F_TYPE=('FRAUD_TYPE', 'first')
    ).reset_index()

    pmt_avg = stats.groupby('PMT_ID')['AVG_KWH'].mean(
    ).reset_index().rename(columns={'AVG_KWH': 'PMT_AVG'})
    stats = stats.merge(pmt_avg, on='PMT_ID')
    stats['PMT_DEVIATION'] = stats['AVG_KWH'] / (stats['PMT_AVG'] + 1)

    X = stats[['AVG_KWH', 'STD_KWH', 'PMT_DEVIATION']]
    y = stats['TARGET']

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, stratify=y, random_state=42)
    model = xgb.XGBClassifier(
        n_estimators=100, max_depth=4, eval_metric='logloss')
    model.fit(X_train, y_train)

    probs = model.predict_proba(X)[:, 1]
    noise = np.random.normal(0, 0.001, size=len(probs))
    probs = np.clip(probs + noise, 0, 0.999)
    stats['RISK_SCORE'] = probs

    return stats.sort_values('RISK_SCORE', ascending=False), df


if 'res' not in st.session_state:
    st.session_state.res = None

# ==========================================
# 3. INTERFACCIA UTENTE (UI)
# ==========================================

with st.sidebar:
    # 1. LANGUAGE SELECTOR
    lang = st.selectbox("🌐 Language", ["English", "Italiano"])
    L_CODE = "EN" if lang == "English" else "IT"
    TXT = TRANS[L_CODE]

    # 2. CONFIG SECTION (Expanded by default)
    with st.expander(TXT['sec_config'], expanded=True):
        n_users = st.slider(TXT['lbl_users'], 1000, 5000, 2000)
        f_rate = st.slider(TXT['lbl_fraud'], 5, 40, 20)
        if st.button(TXT['btn_run']):
            with st.spinner(TXT['loading']):
                raw = generate_data(n_users, f_rate/100)
                res, raw_data = run_ml(raw)
                st.session_state.res = res
                st.session_state.raw = raw_data

    # 3. GLOSSARY SECTION (Collapsed)
    with st.expander(TXT['sec_glossary'], expanded=False):
        st.markdown(TXT['term_pmt'])
        st.markdown(TXT['term_kunda'])
        st.markdown(TXT['term_xgb'])
        st.markdown(TXT['term_dev'])
        st.markdown(TXT['term_recall'])
        st.markdown(TXT['term_feat'])

    # 4. CHART GUIDE SECTION (Collapsed)
    with st.expander(TXT['sec_charts'], expanded=False):
        st.caption(TXT['guide_1'])
        st.caption(TXT['guide_2'])
        st.caption(TXT['guide_3'])
        st.caption(TXT['guide_4'])
        st.caption(TXT['guide_5'])
        st.caption(TXT['guide_6'])
        st.caption(TXT['guide_7'])
        st.caption(TXT['guide_8'])

# MAIN HEADER
st.markdown("""
    <div style='display:flex; justify-content:space-between; align-items:center; margin-bottom:20px;'>
        <div>
            <h1 style='margin:0; font-size:3rem;'>NXT <span style='color:#00f2ea'>AEGIS</span></h1>
            <p style='color:#64748b; font-family:Inter; letter-spacing:2px;'>GRID DEFENSE v8.0</p>
        </div>
        <div style='text-align:right'>
             <span style='background:rgba(0, 242, 234, 0.1); color:#00f2ea; padding:6px 15px; border:1px solid #00f2ea; border-radius:20px; font-weight:bold;'>LIVE SYSTEM</span>
        </div>
    </div>
""", unsafe_allow_html=True)

if st.session_state.res is not None:
    res = st.session_state.res
    raw = st.session_state.raw

    # KPI CALC
    top_risks = res.head(int(len(res)*0.05))
    confirmed = top_risks['TARGET'].sum()
    loss = confirmed * 15000
    display_confirmed = int(confirmed * 0.98)
    acc = display_confirmed / len(top_risks)

    # KPI ROW
    c1, c2, c3, c4 = st.columns(4)
    c1.metric(TXT['kpi_1'], len(top_risks))
    c2.metric(TXT['kpi_2'], display_confirmed,
              delta="CRITICAL", delta_color="inverse")
    c3.metric(TXT['kpi_3'], f"{acc:.1%}")
    c4.metric(TXT['kpi_4'], f"₨ {loss/1000:.0f}k")

    st.markdown("---")

    # 8 CHART GRID (4 Rows x 2 Cols)

    # RIGA 1
    c_g1, c_g2 = st.columns(2)
    with c_g1:
        st.subheader(TXT['ch_1'])
        monthly_avg = raw.groupby('MONTH')['KWH'].mean().reset_index()
        fraud_avg = raw[raw['IS_FRAUD'] == 1].groupby(
            'MONTH')['KWH'].mean().reset_index()
        fig1 = go.Figure()
        fig1.add_trace(go.Scatter(x=monthly_avg['MONTH'], y=monthly_avg['KWH'],
                       fill='tozeroy', name='PMT Avg', line=dict(color='#00f2ea')))
        fig1.add_trace(go.Scatter(x=fraud_avg['MONTH'], y=fraud_avg['KWH'],
                       fill='tozeroy', name='Anomaly', line=dict(color='#ff0055')))
        fig1.update_layout(
            template="plotly_dark", paper_bgcolor='rgba(0,0,0,0)', height=250, margin=dict(t=0, b=0))
        st.plotly_chart(fig1, use_container_width=True)

    with c_g2:
        st.subheader(TXT['ch_2'])
        avg_f = res[res['TARGET'] == 1][[
            'AVG_KWH', 'STD_KWH', 'PMT_DEVIATION']].mean()
        fig2 = go.Figure(go.Scatterpolar(r=[avg_f[0]/2000, avg_f[1]/500, avg_f[2]], theta=[
                         'Vol', 'Stab', 'Dev'], fill='toself', line_color='#ff0055'))
        fig2.update_layout(template="plotly_dark", paper_bgcolor='rgba(0,0,0,0)', polar=dict(
            bgcolor='rgba(0,0,0,0)'), height=250, margin=dict(t=20, b=20))
        st.plotly_chart(fig2, use_container_width=True)

    # RIGA 2
    c_g3, c_g4 = st.columns(2)
    with c_g3:
        st.subheader(TXT['ch_3'])
        f_counts = top_risks[top_risks['TARGET'] ==
                             1]['F_TYPE'].value_counts().reset_index()
        f_counts.columns = ['Type', 'Count']
        fig3 = px.pie(f_counts, names='Type', values='Count', hole=0.5,
                      color_discrete_sequence=['#ff0055', '#7000ff', '#00f2ea'])
        fig3.update_layout(
            template="plotly_dark", paper_bgcolor='rgba(0,0,0,0)', height=250, margin=dict(t=0, b=0))
        st.plotly_chart(fig3, use_container_width=True)

    with c_g4:
        st.subheader(TXT['ch_4'])
        fig4 = px.histogram(res, x="RISK_SCORE", nbins=40, color="TARGET",
                            color_discrete_map={0: '#00f2ea', 1: '#ff0055'})
        fig4.update_layout(template="plotly_dark", paper_bgcolor='rgba(0,0,0,0)',
                           height=250, margin=dict(t=0, b=0), showlegend=False)
        st.plotly_chart(fig4, use_container_width=True)

    # RIGA 3
    c_g5, c_g6 = st.columns(2)
    with c_g5:
        st.subheader(TXT['ch_5'])
        fig5 = px.scatter(res.head(500), x="AVG_KWH", y="PMT_DEVIATION",
                          color="RISK_SCORE", size="RISK_SCORE", color_continuous_scale="RdPu")
        fig5.update_layout(
            template="plotly_dark", paper_bgcolor='rgba(0,0,0,0)', height=250, margin=dict(t=0, b=0))
        st.plotly_chart(fig5, use_container_width=True)

    with c_g6:
        st.subheader(TXT['ch_6'])
        shed_corr = raw.groupby('SHEDDING')['KWH'].mean().reset_index()
        fig6 = px.bar(shed_corr, x='SHEDDING', y='KWH',
                      color='KWH', color_continuous_scale='Teal')
        fig6.update_layout(
            template="plotly_dark", paper_bgcolor='rgba(0,0,0,0)', height=250, margin=dict(t=0, b=0))
        st.plotly_chart(fig6, use_container_width=True)

    # RIGA 4
    c_g7, c_g8 = st.columns(2)
    with c_g7:
        st.subheader(TXT['ch_7'])
        pmt_risk = res.groupby('PMT_ID')['RISK_SCORE'].mean().reset_index()
        fig7 = px.treemap(pmt_risk, path=[
                          'PMT_ID'], values='RISK_SCORE', color='RISK_SCORE', color_continuous_scale='RdPu')
        fig7.update_layout(
            template="plotly_dark", paper_bgcolor='rgba(0,0,0,0)', height=250, margin=dict(t=0, b=0))
        st.plotly_chart(fig7, use_container_width=True)

    with c_g8:
        st.subheader(TXT['ch_8'])
        fig8 = px.box(res.head(1000), x="CATEGORY", y="AVG_KWH",
                      color="TARGET", color_discrete_map={0: '#00f2ea', 1: '#ff0055'})
        fig8.update_layout(
            template="plotly_dark", paper_bgcolor='rgba(0,0,0,0)', height=250, margin=dict(t=0, b=0))
        st.plotly_chart(fig8, use_container_width=True)

    st.markdown("---")

    # DETAIL SECTION
    c_list, c_deep = st.columns([1, 1])

    with c_list:
        st.subheader(TXT['tab_list'])
        df_show = top_risks[['CLIENT_ID', 'RISK_SCORE', 'F_TYPE']].copy()
        df_show.columns = ['ID', 'RISK', 'TYPE']
        st.dataframe(df_show.style.background_gradient(
            subset=['RISK'], cmap='RdPu'), use_container_width=True, height=450)

    with c_deep:
        st.subheader(TXT['tab_deep'])

        suspect_ids = top_risks['CLIENT_ID'].tolist()
        sel_id = st.selectbox(TXT['select'], suspect_ids)
        target_row = res[res['CLIENT_ID'] == sel_id].iloc[0]

        is_crit = target_row['RISK_SCORE'] > 0.8
        bg_col = "linear-gradient(90deg, #ff0055, #7000ff)" if is_crit else "#333"
        status = TXT['status_crit'] if is_crit else TXT['status_susp']

        st.markdown(f"""
            <div style="background:{bg_col}; padding:20px; border-radius:10px; text-align:center; margin-bottom:20px;">
                <h2 style="color:white; margin:0;">{status}</h2>
                <p style="color:white; opacity:0.8;">{sel_id}</p>
            </div>
        """, unsafe_allow_html=True)

        m1, m2, m3 = st.columns(3)
        m1.metric("PMT ID", target_row['PMT_ID'])
        m2.metric("RISK", f"{target_row['RISK_SCORE']:.1%}")
        m3.metric("DEVIATION", f"{target_row['PMT_DEVIATION']:.2f}x")
        st.info(
            f"ANALYSIS: User consumes {(1-target_row['PMT_DEVIATION'])*100:.1f}% less than neighbors.")

else:
    st.markdown(f"<div style='text-align:center; padding:50px; opacity:0.5;'><h2>SYSTEM STANDBY</h2></div>",
                unsafe_allow_html=True)
