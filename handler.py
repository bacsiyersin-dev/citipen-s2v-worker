"""
RunPod Serverless handler — Video open-source (Wan 2.2 / LTX) cho Citipen.

Contract (xem README.md):
  input : { prompt, image_base64?, duration_sec?, width?, height?, fps?, seed?, steps? }
  output: { video_url } | { video_base64 } | { error }

MODEL env: "wan" | "ltx" (mỗi endpoint 1 model). ComfyUI chạy sẵn trong container
(127.0.0.1:8188). R2_* env có → upload mp4 → trả video_url; không → video_base64.

Workflow Wan 2.2 TI2V-5B đã TEST THẬT trên RunPod RTX 4090 (T2V + I2V đều ra mp4 đúng).
LTX còn để verify khi có model (graph theo node native ComfyUI LTXV).
"""

import base64
import io
import json
import os
import time
import uuid
import urllib.request

import runpod

COMFY = os.environ.get("COMFY_URL", "http://127.0.0.1:8188")
MODEL = os.environ.get("MODEL", "wan").lower()  # "wan" | "ltx" | "s2v"
COMFY_INPUT = os.environ.get("COMFY_INPUT", "/comfyui/input")  # serverless: /runpod-volume/ComfyUI/input
CLIENT_ID = str(uuid.uuid4())


# ── ComfyUI API helpers ──────────────────────────────────────────────────
def _post(path, body):
    req = urllib.request.Request(
        f"{COMFY}{path}", data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    return json.loads(urllib.request.urlopen(req).read())


def _get(path):
    return json.loads(urllib.request.urlopen(f"{COMFY}{path}").read())


def upload_image_to_comfy(image_base64, name="citipen_start.png"):
    """Nạp ảnh đầu (img→video) vào ComfyUI input để node LoadImage dùng."""
    data = base64.b64decode(image_base64)
    boundary = uuid.uuid4().hex
    body = io.BytesIO()
    body.write(f"--{boundary}\r\n".encode())
    body.write(f'Content-Disposition: form-data; name="image"; filename="{name}"\r\n'.encode())
    body.write(b"Content-Type: image/png\r\n\r\n")
    body.write(data)
    body.write(f"\r\n--{boundary}--\r\n".encode())
    req = urllib.request.Request(
        f"{COMFY}/upload/image", data=body.getvalue(),
        headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
    )
    resp = json.loads(urllib.request.urlopen(req).read())
    # ComfyUI trả {name, subfolder, type}; LoadImage dùng "name" (kèm subfolder nếu có).
    sub = resp.get("subfolder", "")
    return f"{sub}/{resp['name']}" if sub else resp.get("name", name)


def save_audio_to_comfy(audio_base64, name="citipen_voice.mp3"):
    """Ghi file giọng (s2v) vào ComfyUI input để node LoadAudio dùng (cùng container)."""
    data = base64.b64decode(audio_base64)
    os.makedirs(COMFY_INPUT, exist_ok=True)
    with open(os.path.join(COMFY_INPUT, name), "wb") as f:
        f.write(data)
    return name


def run_comfy(workflow):
    """Queue workflow → poll history → trả path file video output trong container."""
    res = _post("/prompt", {"prompt": workflow, "client_id": CLIENT_ID})
    prompt_id = res["prompt_id"]
    for _ in range(600):  # ~20 phút cap
        time.sleep(2)
        hist = _get(f"/history/{prompt_id}")
        if prompt_id not in hist:
            continue
        entry = hist[prompt_id]
        status = entry.get("status", {})
        if status.get("status_str") == "error":
            raise RuntimeError(f"ComfyUI error: {json.dumps(status)[:1500]}")
        for node_out in entry.get("outputs", {}).values():
            for key in ("videos", "gifs", "images"):
                for item in node_out.get(key, []) or []:
                    fn = item.get("filename", "")
                    if fn.lower().endswith((".mp4", ".webm", ".mov")):
                        return item.get("fullpath") or _comfy_output_path(item)
        if status.get("completed"):
            raise RuntimeError("ComfyUI xong nhưng không thấy file video output")
    raise RuntimeError("ComfyUI timeout")


def _comfy_output_path(item):
    sub = item.get("subfolder", "")
    base = os.environ.get("COMFY_OUTPUT", "/comfyui/output")
    return os.path.join(base, sub, item["filename"]) if sub else os.path.join(base, item["filename"])


# ── tham số chung ─────────────────────────────────────────────────────────
def _snap_len(duration_sec, fps, mult=4, base=1):
    """Số frame video. Wan/LTX yêu cầu length = mult*k + base (Wan: 4k+1)."""
    n = max(1, round(float(duration_sec) * fps))
    n = ((n - base) // mult) * mult + base
    return max(base + mult, n)


def _snap_dim(x, default, mult=32):
    x = int(x or default)
    return max(256, (x // mult) * mult)


# ── Workflow builders ──────────────────────────────────────────────────────
def build_workflow_wan(inp, start_image_name):
    """Wan 2.2 TI2V-5B (native ComfyUI). T2V khi không có ảnh; I2V khi có start_image.
    ĐÃ TEST THẬT (RTX 4090): 1280x704, 24fps, uni_pc/simple, shift 8, cfg 5, 20 steps."""
    fps = int(inp.get("fps") or 24)
    width = _snap_dim(inp.get("width"), 1280)
    height = _snap_dim(inp.get("height"), 704)
    length = _snap_len(inp.get("duration_sec") or 5, fps, mult=4, base=1)
    seed = int(inp.get("seed") or 0)
    steps = int(inp.get("steps") or 20)
    pos = inp["prompt"]
    neg = inp.get("negative") or "blurry, low quality, distorted, watermark, text, deformed, ugly"

    wf = {
        "1": {"class_type": "UNETLoader", "inputs": {"unet_name": "wan2.2_ti2v_5B_fp16.safetensors", "weight_dtype": "default"}},
        "2": {"class_type": "CLIPLoader", "inputs": {"clip_name": "umt5_xxl_fp8_e4m3fn_scaled.safetensors", "type": "wan", "device": "default"}},
        "3": {"class_type": "VAELoader", "inputs": {"vae_name": "wan2.2_vae.safetensors"}},
        "4": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["2", 0], "text": pos}},
        "5": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["2", 0], "text": neg}},
        "6": {"class_type": "ModelSamplingSD3", "inputs": {"model": ["1", 0], "shift": 8.0}},
        "7": {"class_type": "Wan22ImageToVideoLatent", "inputs": {"vae": ["3", 0], "width": width, "height": height, "length": length, "batch_size": 1}},
        "8": {"class_type": "KSampler", "inputs": {"model": ["6", 0], "seed": seed, "steps": steps, "cfg": 5.0, "sampler_name": "uni_pc", "scheduler": "simple", "positive": ["4", 0], "negative": ["5", 0], "latent_image": ["7", 0], "denoise": 1.0}},
        "9": {"class_type": "VAEDecode", "inputs": {"samples": ["8", 0], "vae": ["3", 0]}},
        "10": {"class_type": "VHS_VideoCombine", "inputs": {"images": ["9", 0], "frame_rate": fps, "loop_count": 0, "filename_prefix": "citipen", "format": "video/h264-mp4", "pingpong": False, "save_output": True}},
    }
    if start_image_name:
        wf["11"] = {"class_type": "LoadImage", "inputs": {"image": start_image_name}}
        wf["7"]["inputs"]["start_image"] = ["11", 0]
    return wf


def build_workflow_ltx(inp, start_image_name):
    """LTX-Video 13B 0.9.8 distilled fp8 (native ComfyUI). Distilled → cfg 1, ít steps.
    ⚠️ Graph này CHỜ VERIFY trên endpoint (điền theo node LTXV native; tinh chỉnh khi test)."""
    fps = int(inp.get("fps") or 24)
    width = _snap_dim(inp.get("width"), 1216)
    height = _snap_dim(inp.get("height"), 704)
    length = _snap_len(inp.get("duration_sec") or 5, fps, mult=8, base=1)
    seed = int(inp.get("seed") or 0)
    steps = int(inp.get("steps") or 8)
    pos = inp["prompt"]
    neg = inp.get("negative") or "blurry, low quality, distorted, watermark, text, worst quality"

    wf = {
        "1": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": "ltxv-13b-0.9.8-distilled-fp8.safetensors"}},
        "2": {"class_type": "CLIPLoader", "inputs": {"clip_name": "t5xxl_fp8_e4m3fn_scaled.safetensors", "type": "ltxv", "device": "default"}},
        "4": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["2", 0], "text": pos}},
        "5": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["2", 0], "text": neg}},
        "6": {"class_type": "LTXVConditioning", "inputs": {"positive": ["4", 0], "negative": ["5", 0], "frame_rate": float(fps)}},
        "8": {"class_type": "KSamplerSelect", "inputs": {"sampler_name": "euler"}},
        "12": {"class_type": "VAEDecode", "inputs": {"samples": ["9", 0], "vae": ["1", 2]}},
        "13": {"class_type": "VHS_VideoCombine", "inputs": {"images": ["12", 0], "frame_rate": fps, "loop_count": 0, "filename_prefix": "citipen", "format": "video/h264-mp4", "pingpong": False, "save_output": True}},
    }
    if start_image_name:
        wf["7"] = {"class_type": "LoadImage", "inputs": {"image": start_image_name}}
        wf["10"] = {"class_type": "LTXVImgToVideo", "inputs": {"positive": ["6", 0], "negative": ["6", 1], "vae": ["1", 2], "image": ["7", 0], "width": width, "height": height, "length": length, "batch_size": 1, "strength": 1.0}}
        latent_ref, cond_pos, cond_neg = ["10", 2], ["10", 0], ["10", 1]
    else:
        wf["10"] = {"class_type": "EmptyLTXVLatentVideo", "inputs": {"width": width, "height": height, "length": length, "batch_size": 1}}
        latent_ref, cond_pos, cond_neg = ["10", 0], ["6", 0], ["6", 1]
    wf["11"] = {"class_type": "LTXVScheduler", "inputs": {"steps": steps, "max_shift": 2.05, "base_shift": 0.95, "stretch": True, "terminal": 0.1, "latent": latent_ref}}
    wf["9"] = {"class_type": "SamplerCustom", "inputs": {"model": ["1", 0], "add_noise": True, "noise_seed": seed, "cfg": 1.0, "positive": cond_pos, "negative": cond_neg, "sampler": ["8", 0], "sigmas": ["11", 0], "latent_image": latent_ref}}
    return wf


S2V_LORA = "wan_s2v_lightx2v_4step.safetensors"  # lightx2v 4-step distill (Wan2.1 14B rank64)


def build_workflow_s2v(inp, ref_image_name, audio_name):
    """Wan 2.2 S2V-14B (native ComfyUI) — NHÂN VẬT NÓI: ảnh chân dung + giọng → video
    khớp khẩu hình, audio muxed vào mp4. ĐÃ TEST THẬT (giọng Việt, khớp môi).
    Native 16fps; length theo độ dài giọng (cap để tránh OOM/time). VAE = wan_2.1_vae.
    PRODUCTION: LoRA lightx2v 4 bước (~1.5'/clip trên H100; cfg 1, euler). 14B fp8 + LoRA
    cần GPU 80GB (H100 — 4090 24GB OOM). steps/cfg override được qua input nếu muốn 20 bước."""
    fps = 16
    width = _snap_dim(inp.get("width"), 704)
    height = _snap_dim(inp.get("height"), 704)
    length = _snap_len(inp.get("duration_sec") or 5, fps, mult=4, base=1)
    length = min(length, int(inp.get("max_frames") or 161))  # cap ~10s @16fps
    seed = int(inp.get("seed") or 0)
    fast = inp.get("fast") if inp.get("fast") is not None else True
    steps = int(inp.get("steps") or (4 if fast else 20))
    cfg = float(inp.get("cfg") or (1.0 if fast else 6.0))
    sampler = "euler" if fast else "uni_pc"
    pos = inp.get("prompt") or "a person speaking to the camera, natural facial expression, talking head"
    neg = inp.get("negative") or "blurry, distorted, deformed face, bad teeth, low quality"
    wf = {
        "1": {"class_type": "UNETLoader", "inputs": {"unet_name": "wan2.2_s2v_14B_fp8_scaled.safetensors", "weight_dtype": "default"}},
        "2": {"class_type": "CLIPLoader", "inputs": {"clip_name": "umt5_xxl_fp8_e4m3fn_scaled.safetensors", "type": "wan", "device": "default"}},
        "3": {"class_type": "VAELoader", "inputs": {"vae_name": "wan_2.1_vae.safetensors"}},
        "4": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["2", 0], "text": pos}},
        "5": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["2", 0], "text": neg}},
        "14": {"class_type": "AudioEncoderLoader", "inputs": {"audio_encoder_name": "wav2vec2_large_english_fp16.safetensors"}},
        "15": {"class_type": "LoadAudio", "inputs": {"audio": audio_name}},
        "16": {"class_type": "AudioEncoderEncode", "inputs": {"audio_encoder": ["14", 0], "audio": ["15", 0]}},
        "11": {"class_type": "LoadImage", "inputs": {"image": ref_image_name}},
        "6": {"class_type": "ModelSamplingSD3", "inputs": {"model": ["20", 0] if fast else ["1", 0], "shift": 8.0}},
        "7": {"class_type": "WanSoundImageToVideo", "inputs": {"positive": ["4", 0], "negative": ["5", 0], "vae": ["3", 0], "width": width, "height": height, "length": length, "batch_size": 1, "audio_encoder_output": ["16", 0], "ref_image": ["11", 0]}},
        "8": {"class_type": "KSampler", "inputs": {"model": ["6", 0], "seed": seed, "steps": steps, "cfg": cfg, "sampler_name": sampler, "scheduler": "simple", "positive": ["7", 0], "negative": ["7", 1], "latent_image": ["7", 2], "denoise": 1.0}},
        "9": {"class_type": "VAEDecode", "inputs": {"samples": ["8", 0], "vae": ["3", 0]}},
        "10": {"class_type": "VHS_VideoCombine", "inputs": {"images": ["9", 0], "frame_rate": fps, "loop_count": 0, "filename_prefix": "citipen_s2v", "format": "video/h264-mp4", "pingpong": False, "save_output": True, "audio": ["15", 0]}},
    }
    if fast:
        wf["20"] = {"class_type": "LoraLoaderModelOnly", "inputs": {"model": ["1", 0], "lora_name": S2V_LORA, "strength_model": 1.0}}
    return wf


def build_workflow(inp, start_image_name):
    return build_workflow_wan(inp, start_image_name) if MODEL == "wan" else build_workflow_ltx(inp, start_image_name)


# ── Output: upload R2 → video_url, hoặc base64 ───────────────────────────
def deliver(path):
    if os.environ.get("R2_ACCOUNT_ID") and os.environ.get("R2_BUCKET"):
        try:
            return {"video_url": _upload_r2(path)}
        except Exception as e:  # noqa: BLE001
            print("[handler] R2 upload fail → base64:", e)
    with open(path, "rb") as f:
        return {"video_base64": base64.b64encode(f.read()).decode()}


def _upload_r2(path):
    import boto3
    s3 = boto3.client(
        "s3",
        endpoint_url=f"https://{os.environ['R2_ACCOUNT_ID']}.r2.cloudflarestorage.com",
        aws_access_key_id=os.environ["R2_ACCESS_KEY_ID"],
        aws_secret_access_key=os.environ["R2_SECRET_ACCESS_KEY"],
        region_name="auto",
    )
    key = f"video/{MODEL}/{uuid.uuid4().hex}.mp4"
    s3.upload_file(path, os.environ["R2_BUCKET"], key, ExtraArgs={"ContentType": "video/mp4"})
    pub = os.environ.get("R2_PUBLIC_BASE", "").rstrip("/")
    return f"{pub}/{key}" if pub else key


# ── Handler ──────────────────────────────────────────────────────────────
def handler(event):
    try:
        inp = event.get("input") or {}
        if MODEL == "s2v":
            # NHÂN VẬT NÓI: cần ảnh chân dung + giọng. prompt (mô tả cử động) tuỳ chọn.
            if not inp.get("image_base64"):
                return {"error": "s2v cần image_base64 (ảnh nhân vật)"}
            if not inp.get("audio_base64"):
                return {"error": "s2v cần audio_base64 (file giọng nói)"}
            ref = upload_image_to_comfy(inp["image_base64"], name="citipen_ref.png")
            aud = save_audio_to_comfy(inp["audio_base64"])
            workflow = build_workflow_s2v(inp, ref, aud)
            return deliver(run_comfy(workflow))
        if not inp.get("prompt"):
            return {"error": "missing prompt"}
        start_image_name = None
        if inp.get("image_base64"):
            start_image_name = upload_image_to_comfy(inp["image_base64"])
        workflow = build_workflow(inp, start_image_name)
        out_path = run_comfy(workflow)
        return deliver(out_path)
    except Exception as e:  # noqa: BLE001
        return {"error": str(e)}


if __name__ == "__main__":
    runpod.serverless.start({"handler": handler})
