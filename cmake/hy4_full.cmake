# Full Tencent Hy4 has its own runtime; Flash follows upstream src/hy4.
if(MAYA_ENABLE_CUDA OR MAYA_ENABLE_HIP)
  add_executable(maya-hy4-full
    src/hy4_full/hy4_main.cpp src/hy4_full/hy4_model.cu
    src/hy4_full/hy4_vision.cu src/hy4_full/hy4_kernels.cu
    src/hy4_full/hy4_lane.cpp src/hy4_full/hy4_tp.cpp
    src/ds4/ds4_iq.cu src/ds4/ds4_iq_cpu.cpp src/ds4/ds4_gguf_cpu.cpp src/ds4/ds4_lt.cu
    src/kernels/cuda/glmd_volta_idx.cu)
  target_include_directories(maya-hy4-full PRIVATE ${_maya_gpu_include_directories}
    include src/hy4_full src/mm3 third_party/ggml)
  target_link_libraries(maya-hy4-full PRIVATE maya_kernels_cpu
    ${_maya_gpu_runtime_target} ${_maya_gpu_blas_target} Threads::Threads)
  target_compile_definitions(maya-hy4-full PRIVATE MAYA_DS4_IQ_ONLY DS4_IQ_MIN_FORMS MAYA_HY4_FULL)
  if(MAYA_ENABLE_HIP AND MAYA_HIPBLASLT_AVAILABLE)
    target_link_libraries(maya-hy4-full PRIVATE roc::hipblaslt)
  endif()
  file(GLOB _hy4_full_lane_src src/hy4_full/hy4_lane.* src/ds4/ds4_iq_cpu.*
    src/ds4/ds4_iq512_kern.inc src/kernels/cpu/iq*.cpp src/kernels/cpu/iq*.inc
    include/maya/kernels/cpu/iq*.hpp)
  list(SORT _hy4_full_lane_src)
  set(_hy4_full_lane_sum "")
  foreach(_f IN LISTS _hy4_full_lane_src)
    file(MD5 "${_f}" _h)
    string(APPEND _hy4_full_lane_sum "${_h}")
  endforeach()
  string(MD5 _hy4_full_lane_sum "${_hy4_full_lane_sum}")
  string(SUBSTRING "${_hy4_full_lane_sum}" 0 12 _hy4_full_lane_sum)
  set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS ${_hy4_full_lane_src})
  set_property(SOURCE src/hy4_full/hy4_lane.cpp APPEND PROPERTY
    COMPILE_DEFINITIONS HY4_LANE_KERNELS=k${_hy4_full_lane_sum})
  if(MAYA_BUILD_TESTS)
    add_executable(hy4_full_kernels_test tests/hy4_full_kernels_test.cu src/hy4_full/hy4_kernels.cu)
    target_include_directories(hy4_full_kernels_test PRIVATE ${_maya_gpu_include_directories} include src/hy4_full)
    target_link_libraries(hy4_full_kernels_test PRIVATE ${_maya_gpu_runtime_target})
    add_executable(hy4_full_experts_test tests/hy4_full_experts_test.cu
      src/hy4_full/hy4_kernels.cu src/hy4_full/hy4_lane.cpp
      src/ds4/ds4_iq.cu src/ds4/ds4_iq_cpu.cpp src/ds4/ds4_gguf_cpu.cpp)
    target_include_directories(hy4_full_experts_test PRIVATE ${_maya_gpu_include_directories}
      include src/hy4_full third_party/ggml)
    target_link_libraries(hy4_full_experts_test PRIVATE maya_kernels_cpu ${_maya_gpu_runtime_target})
    target_compile_definitions(hy4_full_experts_test PRIVATE MAYA_DS4_IQ_ONLY DS4_IQ_MIN_FORMS MAYA_HY4_FULL)
    add_executable(hy4_full_plan_test tests/hy4_full_plan_test.cpp)
    target_include_directories(hy4_full_plan_test PRIVATE include src/hy4_full)
    if(MAYA_NATIVE_EXPERTS)
      add_executable(hy4_full_hc_test tests/hy4_full_hc_test.cpp)
      target_compile_definitions(hy4_full_hc_test PRIVATE MAYA_NATIVE_EXPERTS=1)
      target_link_libraries(hy4_full_hc_test PRIVATE ggml-base)
      add_test(NAME hy4_full_hc_test COMMAND hy4_full_hc_test)
    endif()
    foreach(_t hy4_full_kernels_test hy4_full_experts_test hy4_full_plan_test)
      add_test(NAME ${_t} COMMAND ${_t})
      set_tests_properties(${_t} PROPERTIES TIMEOUT 300)
    endforeach()
  endif()
endif()
