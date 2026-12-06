# Entrenador de palabras de activación (microWakeWord → ESPHome micro_wake_word).
#
# Imagen aparte de la de Unsloth: microWakeWord entrena con TensorFlow y
# genera las muestras con Piper. Upstream: OHF-Voice/micro-wake-word
# (Apache-2.0) y rhasspy/piper-sample-generator (MIT). Ver
# docs/tasks/wakeword-training-plan.md.
FROM python:3.11-slim

ARG MWW_COMMIT=4665173cd35f1cff9a61e06fc427f124766c488e
ARG PSG_COMMIT=2971426
ARG AUDIO_METADATA_COMMIT=d4ebb238e6a401bb1a5aaaac60c9e2b3cb30929f

RUN apt-get update \
 && apt-get install -y --no-install-recommends ffmpeg git unzip ca-certificates \
 && rm -rf /var/lib/apt/lists/*

# torch solo lo usa el generador de muestras (.pt de LibriTTS): en CPU basta y
# no choca con las librerías CUDA que trae tensorflow[and-cuda].
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu \
        "torch==2.9.*" "torchaudio==2.9.*"

# webrtcvad (de piper-sample-generator) no trae wheel: se compila y se quita gcc.
RUN apt-get update && apt-get install -y --no-install-recommends gcc libc6-dev \
 && pip install --no-cache-dir \
        "tensorflow[and-cuda]==2.21.*" \
        "git+https://github.com/whatsnowplaying/audio-metadata@${AUDIO_METADATA_COMMIT}" \
        "piper-sample-generator==3.2.0" \
        pyarrow soundfile scipy huggingface_hub \
 && apt-get purge -y gcc libc6-dev && apt-get autoremove -y && rm -rf /var/lib/apt/lists/*

# datasets ≥4 decodifica el audio con torchcodec (usa el ffmpeg del sistema);
# Clips de microwakeword carga así las muestras.
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu "torchcodec==0.8.*"

# piper-sample-generator fija audiomentations==0.33.0, que no tiene
# AddColorNoise (lo usa el aumentado de microwakeword). Su propio aumentado no
# se usa aquí, así que se sube. tensorboard: microwakeword escribe métricas con
# tf.summary y TF 2.21 ya no lo instala.
RUN pip install --no-cache-dir "audiomentations>=0.40,<1" tensorboard

# microwakeword/layers y microwakeword/audio no tienen __init__.py: un
# `pip install` normal los deja fuera. Instalación editable desde el clon.
RUN git clone https://github.com/OHF-Voice/micro-wake-word /opt/micro-wake-word \
 && git -C /opt/micro-wake-word checkout -q ${MWW_COMMIT} \
 && pip install --no-cache-dir -e /opt/micro-wake-word

# TensorFlow no encuentra solo las librerías CUDA de los paquetes nvidia-*-cu12
# (sin esto, list_physical_devices('GPU') sale vacío).
# El generador de LibriTTS (.pt) se deserializa con las clases de piper_train,
# que el paquete de pip no incluye (y sin él ni siquiera importa el módulo).
RUN git clone https://github.com/rhasspy/piper-sample-generator /opt/piper-sample-generator \
 && git -C /opt/piper-sample-generator checkout -q ${PSG_COMMIT}

ENV PYTHONPATH=/opt/piper-sample-generator
ENV LD_LIBRARY_PATH=/usr/local/lib/python3.11/site-packages/nvidia/cublas/lib:/usr/local/lib/python3.11/site-packages/nvidia/cuda_cupti/lib:/usr/local/lib/python3.11/site-packages/nvidia/cuda_nvrtc/lib:/usr/local/lib/python3.11/site-packages/nvidia/cuda_runtime/lib:/usr/local/lib/python3.11/site-packages/nvidia/cudnn/lib:/usr/local/lib/python3.11/site-packages/nvidia/cufft/lib:/usr/local/lib/python3.11/site-packages/nvidia/curand/lib:/usr/local/lib/python3.11/site-packages/nvidia/cusolver/lib:/usr/local/lib/python3.11/site-packages/nvidia/cusparse/lib:/usr/local/lib/python3.11/site-packages/nvidia/nccl/lib:/usr/local/lib/python3.11/site-packages/nvidia/nvjitlink/lib \
    TF_CPP_MIN_LOG_LEVEL=2 \
    TF_FORCE_GPU_ALLOW_GROWTH=true \
    PYTHONUNBUFFERED=1

WORKDIR /work
