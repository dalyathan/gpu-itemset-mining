cmake_minimum_required(VERSION 3.18)
project(gpu_itemset_mining LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CUDA_STANDARD 17)

# ─── GPU architectures ───────────────────────────────────────────────────────
# V100=70  T4/RTX2000=75  A100/RTX3000=80  A10G/RTX3080=86  H100=90
# Override at configure time:  cmake .. -DCMAKE_CUDA_ARCHITECTURES="80;86"
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES 70 75 80 86 90)
endif()

# ─── Dependencies ────────────────────────────────────────────────────────────
find_package(CUDAToolkit REQUIRED)
find_package(Python 3.8 REQUIRED COMPONENTS Interpreter Development)
find_package(pybind11 CONFIG REQUIRED)

# ─── CUDA kernel library ─────────────────────────────────────────────────────
add_library(support_counter STATIC
    src/support_counter.cu
)
set_target_properties(support_counter PROPERTIES
    CUDA_SEPARABLE_COMPILATION ON
)
target_include_directories(support_counter PUBLIC src)
target_link_libraries(support_counter PUBLIC
    CUDA::cudart
    CUDA::nvToolsExt
)
target_compile_options(support_counter PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:
        --use_fast_math
        -O3
        --generate-line-info  # source-level profiling with Nsight
        -Xcompiler -fPIC
    >
)

# ─── Python extension ────────────────────────────────────────────────────────
pybind11_add_module(gpu_mining_ext
    src/bindings.cpp
)
target_link_libraries(gpu_mining_ext PRIVATE support_counter)

# Install alongside the Python sources
install(TARGETS gpu_mining_ext DESTINATION ${CMAKE_SOURCE_DIR}/python)

# ─── Convenience: print build info ───────────────────────────────────────────
message(STATUS "CUDA architectures : ${CMAKE_CUDA_ARCHITECTURES}")
message(STATUS "Python             : ${Python_EXECUTABLE}")
message(STATUS "pybind11           : ${pybind11_VERSION}")
