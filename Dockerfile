# ─── Stage 1: build ──────────────────────────────────────────────────────────
# Use devel image to get nvcc, cuda headers, and nvtx.
FROM nvidia/cuda:12.3.2-devel-ubuntu22.04 AS builder

ARG CUDA_ARCH="70;75;80;86;90"
ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update && apt-get install -y --no-install-recommends \
        python3 python3-pip python3-dev \
        cmake build-essential git \
        libpython3-dev \
    && rm -rf /var/lib/apt/lists/*

# pybind11 must be on the cmake path
RUN pip3 install --no-cache-dir "pybind11[global]>=2.11" numpy

WORKDIR /build
COPY CMakeLists.txt .
COPY src/ src/

RUN cmake -B cmake_build \
        -DCMAKE_BUILD_TYPE=Release \
        -DCMAKE_CUDA_ARCHITECTURES="${CUDA_ARCH}" \
    && cmake --build cmake_build -j"$(nproc)" \
    && cmake --install cmake_build --prefix /install


# ─── Stage 2: runtime ────────────────────────────────────────────────────────
# Slim runtime image (no nvcc, no headers).
FROM nvidia/cuda:12.3.2-runtime-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update && apt-get install -y --no-install-recommends \
        python3 python3-pip \
        libgomp1 \
    && rm -rf /var/lib/apt/lists/*

RUN pip3 install --no-cache-dir numpy pandas

# Copy the compiled .so from the build stage
COPY --from=builder /install/ /usr/local/

# Project sources
WORKDIR /app
COPY python/ python/
COPY data/   data/

# Put the extension on the Python path
ENV PYTHONPATH=/usr/local/python:/app/python

# Smoke-test: verify the .so imports
RUN python3 -c "import gpu_mining_ext; print('gpu_mining_ext OK')"

# Default: run a quick sanity benchmark (override in Slurm/K8s commands)
ENTRYPOINT ["python3", "python/benchmark.py"]
CMD ["--data", "data/kosarak.dat", "--support", "0.004"]
