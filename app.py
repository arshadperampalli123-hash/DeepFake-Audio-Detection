
import streamlit as st
import numpy as np
import torch
import soundfile as sf
import io
import matplotlib.pyplot as plt

from scipy.signal import resample_poly, spectrogram
from math import gcd
from transformers import (
    AutoFeatureExtractor,
    AutoModelForAudioClassification
)

# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Deep Fake Audio Detection",
    page_icon="🎧",
    layout="wide"
)

# --------------------------------------------------
# CUSTOM CSS
# --------------------------------------------------

st.markdown("""
<style>
.stApp {
    background-color: #101010;
    color: white;
}

.main-title {
    font-size: 38px;
    font-weight: bold;
    color: white;
}

.subtitle {
    font-size: 16px;
    color: #cccccc;
}

.result-box {
    padding: 20px;
    border-radius: 12px;
    text-align: center;
    font-size: 24px;
    font-weight: bold;
}

.fake {
    background-color: #542020;
    color: #ff7777;
}

.real {
    background-color: #174b32;
    color: #65e69b;
}
</style>
""", unsafe_allow_html=True)


# --------------------------------------------------
# MODEL CONFIGURATION
# --------------------------------------------------

MODEL_ID = "ArshadPerampalli/best_model_wav2vec"

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# --------------------------------------------------
# LOAD MODEL FROM HUGGING FACE
# --------------------------------------------------

@st.cache_resource
def load_model():

    feature_extractor = AutoFeatureExtractor.from_pretrained(
        MODEL_ID
    )

    model = AutoModelForAudioClassification.from_pretrained(
        MODEL_ID
    )

    model.to(DEVICE)
    model.eval()

    return feature_extractor, model


# --------------------------------------------------
# AUDIO PROCESSING
# --------------------------------------------------

def process_audio(uploaded_file):

    audio_bytes = uploaded_file.getvalue()

    # Read audio file
    audio, sample_rate = sf.read(
        io.BytesIO(audio_bytes),
        dtype="float32"
    )

    # Convert stereo to mono
    if audio.ndim > 1:
        audio = np.mean(audio, axis=1)

    # Check empty audio
    if len(audio) == 0:
        raise ValueError("The uploaded audio file is empty.")

    if sample_rate <= 0:
        raise ValueError("Invalid audio sample rate.")

    # Resample to 16 kHz
    if sample_rate != 16000:

        common = gcd(int(sample_rate), 16000)

        audio = resample_poly(
            audio,
            16000 // common,
            int(sample_rate) // common
        ).astype(np.float32)

    # Match the original one-second model input
    target_length = 16000

    if len(audio) > target_length:
        audio = audio[:target_length]

    elif len(audio) < target_length:
        audio = np.pad(
            audio,
            (0, target_length - len(audio))
        )

    return audio


# --------------------------------------------------
# PLOT AUDIO SPECTROGRAM
# --------------------------------------------------

def show_spectrogram(audio):

    frequencies, times, power = spectrogram(
        audio,
        fs=16000,
        nperseg=512,
        noverlap=384
    )

    fig, ax = plt.subplots(figsize=(10, 3))

    ax.pcolormesh(
        times,
        frequencies,
        10 * np.log10(power + 1e-10),
        shading="auto"
    )

    ax.set_title("Audio Spectrogram")
    ax.set_xlabel("Time (seconds)")
    ax.set_ylabel("Frequency (Hz)")

    plt.tight_layout()

    st.pyplot(fig)
    plt.close(fig)


# --------------------------------------------------
# PREDICTION
# --------------------------------------------------

def predict_audio(audio, feature_extractor, model):

    inputs = feature_extractor(
        audio,
        sampling_rate=16000,
        return_tensors="pt",
        padding=True
    )

    inputs = {
        key: value.to(DEVICE)
        for key, value in inputs.items()
    }

    with torch.no_grad():

        outputs = model(**inputs)

        probabilities = torch.softmax(
            outputs.logits,
            dim=-1
        )[0]

    predicted_class = int(
        torch.argmax(probabilities).item()
    )

    confidence = float(
        probabilities[predicted_class].item()
    ) * 100

    # Label mapping based on your training setup
    labels = {
        0: "Fake",
        1: "Real"
    }

    prediction = labels.get(
        predicted_class,
        f"Class {predicted_class}"
    )

    return prediction, confidence, probabilities.cpu().numpy()


# --------------------------------------------------
# MAIN APPLICATION
# --------------------------------------------------

st.markdown(
    '<div class="main-title">🎧 Deep Fake Audio Detection</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">'
    'Upload a WAV audio file to identify whether the audio is '
    '<b>Real or Fake</b> using Wav2Vec2.'
    '</div>',
    unsafe_allow_html=True
)

st.divider()


# --------------------------------------------------
# LOAD MODEL
# --------------------------------------------------

try:

    with st.spinner("Loading Wav2Vec2 model..."):

        feature_extractor, model = load_model()

    st.success("Model loaded successfully!")

except Exception as e:

    st.error(f"Model loading failed: {e}")

    st.stop()



# --------------------------------------------------
# AUDIO INPUT: UPLOAD OR RECORD
# --------------------------------------------------

audio_option = st.radio(
    "Choose Audio Input",
    ["Upload Audio File", "Record Audio"],
    horizontal=True
)

uploaded_file = None

if audio_option == "Upload Audio File":

    uploaded_file = st.file_uploader(
        "Upload WAV Audio",
        type=["wav"]
    )

else:

    uploaded_file = st.audio_input(
        "Click to record your voice"
    )


# --------------------------------------------------
# AUDIO PROCESSING AND PREDICTION
# --------------------------------------------------

if uploaded_file is not None:

    st.subheader("Audio Preview")

    st.audio(uploaded_file)

    try:

        with st.spinner("Processing audio..."):

            audio = process_audio(uploaded_file)

        st.success("Audio processed successfully!")

        st.subheader("Audio Analysis")

        show_spectrogram(audio)

        with st.spinner("Detecting Fake or Real audio..."):

            prediction, confidence, probabilities = predict_audio(
                audio,
                feature_extractor,
                model
            )

        st.subheader("Detection Result")

        if prediction == "Fake":

            st.markdown(
                '<div class="result-box fake">'
                'FAKE AUDIO DETECTED'
                '</div>',
                unsafe_allow_html=True
            )

        elif prediction == "Real":

            st.markdown(
                '<div class="result-box real">'
                'REAL AUDIO DETECTED'
                '</div>',
                unsafe_allow_html=True
            )

        else:

            st.warning(f"Predicted class: {prediction}")

        st.metric(
            label="Prediction Confidence",
            value=f"{confidence:.2f}%"
        )

    except Exception as e:

        st.error(f"Audio processing failed: {e}")


        # ------------------------------------------
        # PREDICTION
        # ------------------------------------------

        with st.spinner("Detecting Fake or Real audio..."):

            prediction, confidence, probabilities = predict_audio(
                audio,
                feature_extractor,
                model
            )

        st.subheader("Detection Result")

        if prediction == "Fake":

            st.markdown(
                f'<div class="result-box fake">'
                f'FAKE AUDIO DETECTED'
                f'</div>',
                unsafe_allow_html=True
            )

        elif prediction == "Real":

            st.markdown(
                f'<div class="result-box real">'
                f'REAL AUDIO DETECTED'
                f'</div>',
                unsafe_allow_html=True
            )

        else:

            st.warning(f"Predicted class: {prediction}")

        st.metric(
            label="Prediction Confidence",
            value=f"{confidence:.2f}%"
        )

        

    except Exception as e:

        st.error(f"Audio processing failed: {e}")


# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.divider()

st.markdown(
    "<center>Deep Fake Audio Detection | "
    "Powered by Wav2Vec2 and PyTorch</center>",
    unsafe_allow_html=True
)
