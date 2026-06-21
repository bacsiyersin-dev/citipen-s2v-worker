# S2V "nhân vật nói" — image NHÚNG SẴN model (~24GB) → KHÔNG cần Network Volume →
# serverless chạy được trên BẤT KỲ H100 rảnh nào (availability rộng, hết kẹt volume+80GB).
# RunPod build từ GitHub repo này. Image ~30GB (build ~15-25', pull cold-start ~1-3').
FROM runpod/pytorch:2.4.0-py3.11-cuda12.4.1-devel-ubuntu22.04
ENV DEBIAN_FRONTEND=noninteractive PYTHONUNBUFFERED=1

RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg git wget curl ca-certificates \
    && rm -rf /var/lib/apt/lists/*

# ── ComfyUI (pin commit đã test) + VideoHelperSuite ───────────────────────
RUN git clone https://github.com/comfyanonymous/ComfyUI /comfyui \
    && cd /comfyui && git checkout 0d8b751 \
    && pip install --no-cache-dir -r requirements.txt
RUN cd /comfyui/custom_nodes \
    && git clone --depth 1 https://github.com/Kosinkadink/ComfyUI-VideoHelperSuite \
    && pip install --no-cache-dir -r ComfyUI-VideoHelperSuite/requirements.txt opencv-python imageio-ffmpeg
RUN pip install --no-cache-dir runpod boto3

# ── NHÚNG model S2V (~24GB) vào image ─────────────────────────────────────
RUN mkdir -p /comfyui/models/diffusion_models /comfyui/models/text_encoders \
             /comfyui/models/audio_encoders /comfyui/models/vae /comfyui/models/loras
ARG W22=https://huggingface.co/Comfy-Org/Wan_2.2_ComfyUI_Repackaged/resolve/main/split_files
ARG W21=https://huggingface.co/Comfy-Org/Wan_2.1_ComfyUI_repackaged/resolve/main/split_files
RUN wget -q -O /comfyui/models/diffusion_models/wan2.2_s2v_14B_fp8_scaled.safetensors "$W22/diffusion_models/wan2.2_s2v_14B_fp8_scaled.safetensors"
RUN wget -q -O /comfyui/models/text_encoders/umt5_xxl_fp8_e4m3fn_scaled.safetensors "$W22/text_encoders/umt5_xxl_fp8_e4m3fn_scaled.safetensors"
RUN wget -q -O /comfyui/models/audio_encoders/wav2vec2_large_english_fp16.safetensors "$W22/audio_encoders/wav2vec2_large_english_fp16.safetensors"
RUN wget -q -O /comfyui/models/vae/wan_2.1_vae.safetensors "$W21/vae/wan_2.1_vae.safetensors"
RUN wget -q -O /comfyui/models/loras/wan_s2v_lightx2v_4step.safetensors "https://huggingface.co/lightx2v/Wan2.1-T2V-14B-StepDistill-CfgDistill-Lightx2v/resolve/main/loras/Wan21_T2V_14B_lightx2v_cfg_step_distill_lora_rank64.safetensors"

# ── Worker ─────────────────────────────────────────────────────────────────
ENV MODEL=s2v
COPY handler.py /handler.py
COPY start.sh /start.sh
RUN chmod +x /start.sh
CMD ["/start.sh"]
