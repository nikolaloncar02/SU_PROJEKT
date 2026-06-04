"""
🎵 UrbanSound8K – Klasifikator okolišnih zvukova
Streamlit aplikacija za lokalnu upotrebu u VS Codeu.

Postavljanje:
    pip install streamlit librosa torch soundfile numpy matplotlib
    streamlit run app.py

Potrebne datoteke u istom folderu:
    - best_model.pth
    - model_config.json
"""

import json
import os
import warnings

warnings.filterwarnings("ignore")

import numpy as np
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use("Agg")

import librosa
import librosa.display
import torch
import torch.nn as nn
import torch.nn.functional as F
import streamlit as st

# ─────────────────────────────────────────────
# Konfiguracija stranice
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="Klasifikator zvukova",
    page_icon="🎵",
    layout="wide",
)

st.markdown("""
<style>
    .main { background-color: #0f0f1a; }
    .stApp { background-color: #0f0f1a; color: white; }
    .block-container { padding-top: 2rem; }
    h1, h2, h3 { color: #f72585 !important; }
    .metric-card {
        background: #1a1a2e;
        border: 1px solid #333355;
        border-radius: 12px;
        padding: 20px;
        text-align: center;
        margin: 8px 0;
    }
    .metric-value { font-size: 2.5rem; font-weight: bold; color: #f72585; }
    .metric-label { color: #aaaacc; font-size: 0.9rem; margin-top: 4px; }
    .prediction-box {
        background: #1a1a2e;
        border: 2px solid #f72585;
        border-radius: 16px;
        padding: 24px;
        text-align: center;
        margin: 16px 0;
    }
    .pred-class { font-size: 2rem; font-weight: bold; color: #f72585; }
    .pred-conf  { font-size: 1.2rem; color: #4cc9f0; margin-top: 8px; }
    .stButton > button {
        background: linear-gradient(135deg, #f72585, #4361ee);
        color: white;
        border: none;
        border-radius: 8px;
        font-weight: bold;
        width: 100%;
        height: 48px;
        font-size: 16px;
    }
    .badge {
        display: inline-block;
        background: #4361ee22;
        border: 1px solid #4361ee;
        border-radius: 20px;
        padding: 4px 12px;
        font-size: 12px;
        color: #4cc9f0;
        margin: 3px;
    }
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────
# Modelska arhitektura (kao u Colabu)
# ─────────────────────────────────────────────
class ResidualBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, 3, padding=1)
        self.bn1   = nn.BatchNorm2d(channels)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1)
        self.bn2   = nn.BatchNorm2d(channels)

    def forward(self, x):
        residual = x
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return F.relu(out + residual)


class AudioCNN(nn.Module):
    def __init__(self, input_height, input_width, num_classes=10, dropout=0.5):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(),
            nn.Conv2d(32, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(),
            nn.MaxPool2d(2, 2), nn.Dropout2d(0.2),

            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(),
            nn.Conv2d(64, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(),
            nn.MaxPool2d(2, 2), nn.Dropout2d(0.25),

            nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(),
            ResidualBlock(128), nn.MaxPool2d(2, 2), nn.Dropout2d(0.3),

            nn.Conv2d(128, 256, 3, padding=1), nn.BatchNorm2d(256), nn.ReLU(),
            ResidualBlock(256), nn.AdaptiveAvgPool2d((4, 4)),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256 * 4 * 4, 512), nn.BatchNorm1d(512), nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(512, 256), nn.BatchNorm1d(256), nn.ReLU(),
            nn.Dropout(dropout * 0.6),
            nn.Linear(256, num_classes),
        )

    def forward(self, x):
        return self.classifier(self.features(x))


# ─────────────────────────────────────────────
# Učitavanje modela (keširanje u sesiji)
# ─────────────────────────────────────────────
@st.cache_resource
def load_model():
    config_path = "model_config.json"
    model_path  = "best_model.pth"

    if not os.path.exists(config_path):
        return None, None, "❌ Datoteka model_config.json nije pronađena!"
    if not os.path.exists(model_path):
        return None, None, "❌ Datoteka best_model.pth nije pronađena!"

    with open(config_path, "r", encoding="utf-8") as f:
        cfg = json.load(f)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model  = AudioCNN(
        input_height=cfg["input_height"],
        input_width=cfg["input_width"],
        num_classes=cfg["num_classes"],
        dropout=cfg["dropout"],
    ).to(device)

    state = torch.load(model_path, map_location=device)
    model.load_state_dict(state)
    model.eval()

    return model, cfg, None


# ─────────────────────────────────────────────
# Ekstrakcija značajki
# ─────────────────────────────────────────────
def extract_features(audio_bytes, cfg):
    """Ekstrakcija Mel-spektrograma iz audio byteva."""
    import io
    import soundfile as sf

    sr       = cfg.get("sr",        22050)
    duration = cfg.get("duration",  4.0)
    n_mels   = cfg.get("n_mels",    128)
    hop_len  = cfg.get("hop_length", 512)
    n_fft    = cfg.get("n_fft",     2048)

    y, sr_native = sf.read(io.BytesIO(audio_bytes))
    if y.ndim > 1:
        y = y.mean(axis=1)
    if sr_native != sr:
        y = librosa.resample(y, orig_sr=sr_native, target_sr=sr)

    target_len = int(sr * duration)
    if len(y) < target_len:
        y = np.pad(y, (0, target_len - len(y)), mode="wrap")
    else:
        y = y[:target_len]

    mel    = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=n_mels,
                                             n_fft=n_fft, hop_length=hop_len, fmax=8000)
    mel_db = librosa.power_to_db(mel, ref=np.max)
    return mel_db, y, sr


# ─────────────────────────────────────────────
# Predikcija
# ─────────────────────────────────────────────
def predict(mel_db, model, cfg):
    device = next(model.parameters()).device
    tensor = torch.FloatTensor(mel_db).unsqueeze(0).unsqueeze(0).to(device)
    with torch.no_grad():
        logits = model(tensor)
        probs  = F.softmax(logits, dim=1).cpu().numpy()[0]
    pred_idx   = int(np.argmax(probs))
    class_names = cfg["class_names"]
    return class_names[pred_idx], float(probs[pred_idx]), probs, class_names


# ─────────────────────────────────────────────
# Vizualizacija
# ─────────────────────────────────────────────
def plot_probability_bars(probs, class_names):
    sorted_idx   = np.argsort(probs)[::-1]
    sorted_probs = probs[sorted_idx]
    sorted_names = [class_names[i].replace("_", " ").title() for i in sorted_idx]

    fig, ax = plt.subplots(figsize=(10, 5))
    fig.patch.set_facecolor("#0f0f1a")
    ax.set_facecolor("#1a1a2e")

    bar_colors = ["#f72585" if i == 0 else "#4361ee" for i in range(len(sorted_probs))]
    bars = ax.barh(range(len(sorted_names)), sorted_probs * 100, color=bar_colors, edgecolor="none")
    ax.set_yticks(range(len(sorted_names)))
    ax.set_yticklabels(sorted_names, color="white", fontsize=11)
    ax.set_xlabel("Vjerojatnost (%)", color="white", fontsize=12)
    ax.set_title(f"Raspodjela vjerojatnosti po klasama",
                 color="#f72585", fontsize=14, fontweight="bold")
    ax.tick_params(colors="white")
    ax.spines[:].set_color("#333355")
    ax.set_xlim(0, 110)
    ax.grid(axis="x", alpha=0.2, color="white")

    for bar, val in zip(bars, sorted_probs):
        if val > 0.005:
            ax.text(val * 100 + 0.5, bar.get_y() + bar.get_height() / 2,
                    f"{val*100:.1f}%", va="center", color="white", fontsize=9)

    plt.tight_layout()
    return fig


def plot_mel_spectrogram(mel_db, sr):
    fig, ax = plt.subplots(figsize=(10, 4))
    fig.patch.set_facecolor("#0f0f1a")
    ax.set_facecolor("#1a1a2e")
    img = librosa.display.specshow(mel_db, sr=sr, x_axis="time", y_axis="mel",
                                    fmax=8000, ax=ax, cmap="magma")
    fig.colorbar(img, ax=ax, format="%+2.0f dB")
    ax.set_title("Mel-spektrogram", color="white", fontsize=14, fontweight="bold")
    ax.tick_params(colors="#aaaacc")
    ax.set_xlabel("Vrijeme (s)", color="#aaaacc")
    ax.set_ylabel("Frekvencija (Hz)", color="#aaaacc")
    plt.tight_layout()
    return fig


def plot_waveform(y, sr):
    fig, ax = plt.subplots(figsize=(10, 2.5))
    fig.patch.set_facecolor("#0f0f1a")
    ax.set_facecolor("#1a1a2e")
    t = np.linspace(0, len(y) / sr, len(y))
    ax.plot(t, y, color="#4cc9f0", lw=0.6, alpha=0.85)
    ax.set_xlabel("Vrijeme (s)", color="#aaaacc")
    ax.set_ylabel("Amplituda",   color="#aaaacc")
    ax.set_title("Valni oblik",  color="white", fontsize=14, fontweight="bold")
    ax.tick_params(colors="#aaaacc")
    ax.spines[:].set_color("#333355")
    ax.set_xlim(0, len(y) / sr)
    plt.tight_layout()
    return fig


# ─────────────────────────────────────────────
# Sučelje
# ─────────────────────────────────────────────
st.markdown("# 🎵 Klasifikator okolišnih zvukova")
st.markdown("### CNN model treniran na skupu podataka UrbanSound8K")
st.markdown("---")

# Učitaj model
model, cfg, err = load_model()

if err:
    st.error(err)
    st.markdown("""
    **Upute:**
    1. Izvedi Colab notebook i preuzmi `UrbanSound8K_rezultati.zip`
    2. Raspakiraj ZIP i stavi `best_model.pth` i `model_config.json` u isti folder kao `app.py`
    3. Pokrni: `streamlit run app.py`
    """)
    st.stop()

# Sidebar – informacije
with st.sidebar:
    st.markdown("## ℹ️ O modelu")
    device_info = "GPU (CUDA)" if torch.cuda.is_available() else "CPU"
    st.markdown(f"**Uređaj:** {device_info}")
    st.markdown(f"**Klase:** {cfg['num_classes']}")
    st.markdown(f"**Značajke:** Mel-spektrogram ({cfg['n_mels']} Mels)")
    st.markdown(f"**Sample rate:** {cfg['sr']} Hz")
    st.markdown(f"**Trajanje:** {cfg['duration']} sekunde")
    st.markdown("---")
    st.markdown("**Prepoznatljive klase:**")
    badges = "".join([
        f'<span class="badge">{c.replace("_", " ")}</span>'
        for c in cfg["class_names"]
    ])
    st.markdown(badges, unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("**Podržani formati:** WAV, MP3, FLAC, OGG")

# Glavno sučelje
col1, col2 = st.columns([1, 1])

with col1:
    st.markdown("## 📂 Učitavanje zvuka")
    uploaded = st.file_uploader(
        "Odaberi audio datoteku",
        type=["wav", "mp3", "flac", "ogg"],
        help="Učitaj snimku okolišnog zvuka za klasifikaciju"
    )

    if uploaded:
        st.audio(uploaded, format=f"audio/{uploaded.name.split('.')[-1]}")
        analyze = st.button("🔍 Analiziraj zvuk")

        if analyze:
            with st.spinner("Analiza u tijeku..."):
                uploaded.seek(0)
                audio_bytes = uploaded.read()

                try:
                    mel_db, y, sr = extract_features(audio_bytes, cfg)
                    pred_class, confidence, probs, class_names = predict(mel_db, model, cfg)

                    with col2:
                        st.markdown("## 🎯 Rezultat predikcije")

                        confidence_pct = confidence * 100
                        border_color = "#00ff88" if confidence_pct > 70 else "#f72585" if confidence_pct > 40 else "#ff4466"
                        st.markdown(f"""
                        <div class="prediction-box" style="border-color:{border_color};">
                            <div class="pred-class">🎯 {pred_class.replace("_", " ").upper()}</div>
                            <div class="pred-conf">Pouzdanost: {confidence_pct:.1f}%</div>
                        </div>
                        """, unsafe_allow_html=True)

                    st.markdown("---")
                    st.markdown("## 📊 Vizualizacija")

                    tab1, tab2, tab3 = st.tabs(["📊 Vjerojatnosti", "🌈 Mel-spektrogram", "〰️ Valni oblik"])

                    with tab1:
                        fig_probs = plot_probability_bars(probs, class_names)
                        st.pyplot(fig_probs)
                        plt.close(fig_probs)

                    with tab2:
                        fig_mel = plot_mel_spectrogram(mel_db, sr)
                        st.pyplot(fig_mel)
                        plt.close(fig_mel)

                    with tab3:
                        fig_wave = plot_waveform(y, sr)
                        st.pyplot(fig_wave)
                        plt.close(fig_wave)

                except Exception as e:
                    st.error(f"Greška pri analizi: {e}")

    else:
        st.info("👆 Učitaj audio datoteku za klasifikaciju")

        with col2:
            st.markdown("## 📖 Upute za korištenje")
            st.markdown("""
            1. **Učitaj** audio datoteku (.wav, .mp3, .flac ili .ogg)
            2. Klikni **Analiziraj zvuk**
            3. Model će prepoznati vrstu okolišnog zvuka

            **CNN model** analizira Mel-spektrogram audio snimke i klasificira ju u jednu od 10 klasa:

            | Klasa | Opis |
            |-------|------|
            | air_conditioner | Klima uređaj |
            | car_horn | Auto sirena |
            | children_playing | Djeca u igri |
            | dog_bark | Lajanje psa |
            | drilling | Bušenje |
            | engine_idling | Motor u praznom hodu |
            | gun_shot | Pucanj |
            | jackhammer | Pneumatski čekić |
            | siren | Sirena hitne/policije |
            | street_music | Ulična glazba |
            """)

st.markdown("---")
st.markdown(
    "<div style='text-align:center; color:#555577; font-size:12px;'>"
    "UrbanSound8K Klasifikator | CNN + Mel-spektrogram | PyTorch"
    "</div>",
    unsafe_allow_html=True
)
