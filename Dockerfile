# KernelGuard AE Artifact Container (Section 6.1)
# Base: Official NVIDIA NGC PyTorch 25.10 (sm_80 optimized: PyTorch 2.9, Triton 3.4, FlashAttn, CUDA 13.0, nvcc, NVRTC, ptxas, compute-sanitizer, ncu)
FROM nvcr.io/nvidia/pytorch:25.10-py3

ARG HTTP_PROXY
ARG HTTPS_PROXY
ARG http_proxy
ARG https_proxy
ENV DEBIAN_FRONTEND=noninteractive \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

# Only install missing OS tools (cmake, ninja, numactl, build-essential already in NGC 25.10)
RUN apt-get update && apt-get install -y --no-install-recommends zstd \
    && rm -rf /var/lib/apt/lists/*

# Install missing Python packages while strictly pinning/preserving NGC's pre-built PyTorch, Triton & FlashAttn
RUN python3 -c "import torch, triton; print(f'torch=={torch.__version__}\ntriton=={triton.__version__}')" > /tmp/constraints.txt && \
    pip install --no-cache-dir -c /tmp/constraints.txt \
        cuda-python==13.5.1 \
        pandas==3.1.2 \
        transformers==5.27.0 \
        accelerate==1.16.0 \
        safetensors==0.8.0 \
        sentencepiece==0.2.3 \
        "huggingface-hub[cli]==2.6.0" \
        openai==3.66.0 \
        z3-solver==5.5.0.0

# Copy KernelGuard source + pinned third_party benchmarks (KernelBench & TritonBench)
WORKDIR /workspace/KernelGuard
COPY . /workspace/KernelGuard

# Build C++17 PTX/SACE Rewriter, CUDA VMM Runtime, LD_PRELOAD Interposition Hook, and pybind11 extension into /opt/kernelguard_build
RUN rm -rf /workspace/KernelGuard/build /workspace/KernelGuard/build_* && \
    cmake -S /workspace/KernelGuard -B /opt/kernelguard_build \
        -G Ninja \
        -DCMAKE_BUILD_TYPE=Release \
        -DKG_BUILD_PYTHON=ON && \
    cmake --build /opt/kernelguard_build -j$(nproc) && \
    ln -s /opt/kernelguard_build /workspace/KernelGuard/build && \
    pip install --no-cache-dir --no-build-isolation --no-deps -e /workspace/KernelGuard

ENV KERNELGUARD_HOME=/workspace/KernelGuard \
    KERNELGUARD_BUILD=/opt/kernelguard_build \
    KERNELGUARD_HOOK_SO=/opt/kernelguard_build/libkernelguard_hook.so \
    PYTHONPATH=/workspace/KernelGuard:/workspace/KernelGuard/python:/workspace/KernelGuard/third_party/KernelBench/src:/workspace/KernelGuard/third_party/TritonBench:${PYTHONPATH}

CMD ["/bin/bash"]
