cmake_minimum_required(VERSION 3.24)

project(leaf_infer LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

find_package(CUDAToolkit 12.6 REQUIRED)

enable_testing()

add_executable(cuda_smoke tests/cuda_smoke.cu)
target_link_libraries(cuda_smoke PRIVATE CUDA::cudart CUDA::cublas)

add_test(NAME cuda_smoke COMMAND cuda_smoke)
set_tests_properties(cuda_smoke PROPERTIES LABELS "cuda;smoke")
