# Triton + vLLM ROCm Build Instructions

These are the exact commands used to produce the custom images on this machine.

## 1. Build the Triton server base image

This uses AMD's builder script with ROCm 7.1, vLLM backend enabled, and the backends we care about (python, PyTorch, vLLM). Run this from the repo root:

```bash
sudo -E python3 build-vllm-docker.py \
  --no-container-pull \
  --no-container-interactive \
  --enable-logging \
  --enable-stats \
  --enable-tracing \
  --enable-rocm \
  --endpoint=grpc \
  --endpoint=http \
  --backend=python \
  --backend=vllm \
  --backend=pytorch \
  --image gpu-base,rocm/pytorch:rocm7.1_ubuntu22.04_py3.10_pytorch_release_2.6.0
```

When it completes, you will have `tritonserver:latest` locally.

## 2. Build the modular vLLM layer

With the base image in place, use the dedicated Dockerfile to layer the patched vLLM 0.11.1 ROCm install:

```bash
sudo docker build -t tritonserver:vllm -f docker/Dockerfile.vllm .
```

This Dockerfile installs CMake 3.29 from Kitware, upgrades pip/setuptools, installs AMD SMI tooling, applies the `docker/vllm_patch.py` fixes, and then builds vLLM 0.11.1 against ROCm 7.1.

## 3. Verify the image

Run a lightweight smoke test inside the freshly built image (OPT-125M works because its head width is supported by the ROCm attention kernels):

```bash
cat <<'PY' >/tmp/vllm_smoke.py
from vllm import LLM, SamplingParams
model = 'facebook/opt-125m'
llm = LLM(model=model,
          tokenizer=model,
          trust_remote_code=True,
          enforce_eager=True,
          max_model_len=64)
outputs = llm.generate(['Hello ROCm!'], SamplingParams(max_tokens=8, temperature=0.0))
for out in outputs:
    print('Generated:', repr(out.outputs[0].text))
PY

sudo docker run --rm --device=/dev/kfd --device=/dev/dri --group-add video --ipc=host \
  -v /tmp/vllm_smoke.py:/tmp/vllm_smoke.py \
  tritonserver:vllm bash -lc "python3 /tmp/vllm_smoke.py"
```

If you need to run toy models with head sizes smaller than 32, set `VLLM_ATTENTION_BACKEND=FLEX_ATTENTION` before launching vLLM so it uses the fallback backend.
