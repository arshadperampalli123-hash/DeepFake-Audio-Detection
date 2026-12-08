
import os
import tempfile

import streamlit as st
import torch
import torchaudio
import matplotlib.pyplot as plt
import numpy as np

from transformers import (
    AutoModelForAudioClassification,
    AutoFeatureExtractor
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
# CUSTOM DARK THEME
# --------------------------------------------------

st.markdown(
    """
    <style>
    .stApp {
        background-color: #121212;
        color: white;
    }

    [data-testid="stHeader"] {
        background-color: #121212;
    }

    .block-container {
        padding: 2rem;
    }

    .stButton > button {
        background-color: #0a84ff;
        color: white;
        font-weight: bold;
        border-radius: 8px;
        border: none;
    }

    .stButton > button:hover {
        background-color: #0066cc;
        color: white;
    }

    h1, h2, h3, p, label {
        color: white !important;
    }
    </style>
    """,
    unsafe_allow_html=True
)

# --------------------------------------------------
# DEVICE CONFIGURATION
# --------------------------------------------------

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

# --------------------------------------------------
# HUGGING FACE MODEL CONFIGURATION
# --------------------------------------------------

# Replace with your actual Hugging Face username
MODEL_ID = "ArshadPerampalli/best_model_wav2vec2/best_model_wav2vec2"

# --------------------------------------------------
# LOAD MODEL AND FEATURE EXTRACTOR
# --------------------------------------------------

@st.cache_resource
def load_model_and_processor():

    model = AutoModelForAudioClassification.from_pretrained(
        MODEL_ID
    )

    processor = AutoFeatureExtractor.from_pretrained(
        MODEL_ID
    )

    model = model.to(device)
    model.eval()

    return model, processor


# --------------------------------------------------
# AUDIO CLASSIFICATION FUNCTION
# --------------------------------------------------

def classify_audio(audio_path, model, processor):

    waveform, original_sr = torchaudio.load(audio_path)

    # Convert stereo audio to mono
    if waveform.shape[0] > 1:
        waveform = waveform.mean(dim=0, keepdim=True)

    # Resample audio to 16000 Hz
    if original_sr != 16000:

        resampler = torchaudio.transforms.Resample(
            orig_freq=original_sr,
            new_freq=16000
        )

        waveform = resampler(waveform)

    waveform = waveform.squeeze(0)

    # Limit audio length to 1 second
    max_length = 16000

    if waveform.shape[0] > max_length:

        waveform = waveform[:max_length]

    else:

        waveform = torch.nn.functional.pad(
            waveform,
            (0, max_length - waveform.shape[0])
        )

    # Prepare model input
    inputs = processor(
        waveform.numpy(),
        sampling_rate=16000,
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=max_length
    )

    inputs = {
        key: value.to(device)
        for key, value in inputs.items()
    }

    # Model prediction
    with torch.no_grad():

        outputs = model(**inputs)

        probabilities = torch.softmax(
            outputs.logits,
            dim=-1
        )

        prediction = torch.argmax(
            probabilities,
            dim=-1
        ).item()

        confidence = probabilities[0][prediction].item() * 100

    # Labels
    label_map = {
        0: "Fake",
        1: "Real"
    }

    predicted_label = label_map[prediction]

    return predicted_label, confidence, waveform


# --------------------------------------------------
# GENERATE MEL SPECTROGRAM
# --------------------------------------------------

def generate_spectrogram(waveform):

    mel_transform = torchaudio.transforms.MelSpectrogram(
        sample_rate=16000,
        n_fft=1024,
        hop_length=256,
        n_mels=128
    )

    mel_spec = mel_transform(
        waveform.unsqueeze(0)
    )

    mel_spec_db = torchaudio.transforms.AmplitudeToDB()(
        mel_spec
    )

    fig, ax = plt.subplots(figsize=(10, 4))

    ax.imshow(
        mel_spec_db[0].cpu().numpy(),
        cmap="viridis",
        aspect="auto",
        origin="lower"
    )

    ax.set_title(
        "Mel Spectrogram",
        color="white"
    )

    ax.set_xlabel("Time Frames", color="white")
    ax.set_ylabel("Mel Frequency Bins", color="white")

    ax.tick_params(colors="white")

    fig.patch.set_facecolor("#121212")
    ax.set_facecolor("#121212")

    plt.tight_layout()

    return fig


# --------------------------------------------------
# MAIN APPLICATION
# --------------------------------------------------

st.title("🎧 Deep Fake Audio Detection")

st.write(
    "Upload a WAV audio file to identify whether "
    "the audio is **Real or Fake** using Wav2Vec2."
)

st.markdown("---")

# --------------------------------------------------
# MODEL LOADING
# --------------------------------------------------

try:

    with st.spinner("Loading Deepfake Detection Model..."):

        model, processor = load_model_and_processor()

    st.success("Model loaded successfully!")

except Exception as e:

    st.error(f"Model loading failed: {e}")

    st.stop()


# --------------------------------------------------
# AUDIO FILE UPLOAD
# --------------------------------------------------

uploaded_file = st.file_uploader(
    "Choose a WAV audio file",
    type=["wav"]
)


if uploaded_file is not None:

    st.markdown("---")

    st.subheader("Uploaded Audio")

    st.audio(
        uploaded_file,
        format="audio/wav"
    )

    # Save temporary audio file
    with tempfile.NamedTemporaryFile(
        delete=False,
        suffix=".wav"
    ) as temp_file:

        temp_file.write(uploaded_file.getvalue())

        temp_path = temp_file.name

    try:

        # --------------------------------------------------
        # PREDICTION
        # --------------------------------------------------

        with st.spinner("Analyzing Audio..."):

            prediction, confidence, waveform = classify_audio(
                temp_path,
                model,
                processor
            )

        st.markdown("---")

        st.subheader("Prediction Result")

        col1, col2 = st.columns(2)

        with col1:

            if prediction == "Real":

                st.success("Prediction: REAL AUDIO")

            else:

                st.error("Prediction: FAKE AUDIO")

        with col2:

            st.metric(
                "Confidence Score",
                f"{confidence:.2f}%"
            )

        # --------------------------------------------------
        # SPECTROGRAM
        # --------------------------------------------------

        st.markdown("---")

        st.subheader("Audio Mel Spectrogram")

        fig = generate_spectrogram(waveform)

        st.pyplot(fig)

        plt.close(fig)

        # --------------------------------------------------
        # MODEL PERFORMANCE
        # --------------------------------------------------

        st.markdown("---")

        st.subheader("Model Performance")

        st.metric(
            "Reported Model Accuracy",
            "88%"
        )

        st.caption(
            "This is the previously reported training "
            "performance, not a measurement of this uploaded file."
        )

        # --------------------------------------------------
        # MODEL VISUALIZATION
        # --------------------------------------------------

        st.markdown("---")

        st.subheader("Model Visualization")

        image_path = "https://github.com/arshad-perampalli/Deepfake_Audio_Detection/blob/ac5094fcafbb1f378bd8c9a14b51a8c7d8dd9dc4/Screenshot%202025-06-28%20152344.png"

        if os.path.exists(image_path):

            st.image(
                image_path,
                caption="Model Performance Visualization",
                use_container_width=True
            )

        else:

            st.info(
                "Model visualization image is not available."
            )

    except Exception as e:

        st.error(f"Audio processing failed: {e}")

    finally:

        if os.path.exists(temp_path):

            os.remove(temp_path)


# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.markdown("---")

st.markdown(
    """
    <div style="text-align:center; color:gray;">
        Deep Fake Audio Detection | Powered by Wav2Vec2
        <br>
        AI & Data Science Project
    </div>
    """,
    unsafe_allow_html=True
)
