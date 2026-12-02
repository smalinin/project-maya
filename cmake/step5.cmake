if(MAYA_ENABLE_CUDA AND TARGET maya_kernels_cpu)
  add_executable(maya-step5
    src/step5/step5_main.cpp
    src/step5/step5_pack.cpp
    src/step5/step5_model.cu
    src/ds4/ds4_iq.cu
    src/ds4/ds4_iq_cpu.cpp
    src/ds4/ds4_gguf_cpu.cpp)
  target_include_directories(maya-step5 PRIVATE include src/ds4 src/mm3 third_party/ggml)
  target_link_libraries(maya-step5 PRIVATE maya_kernels_cpu CUDA::cudart CUDA::cublas Threads::Threads)
  target_compile_definitions(maya-step5 PRIVATE MAYA_STEP5_CUDA MAYA_DS4_IQ_ONLY DS4_IQ_MIN_FORMS MAYA_LING_SWIGLU)
  set_target_properties(maya-step5 PROPERTIES CUDA_STANDARD 20 CUDA_STANDARD_REQUIRED YES)
endif()
if(MAYA_BUILD_TESTS)
  add_executable(step5_plan_test tests/step5_plan_test.cpp src/step5/step5_pack.cpp)
  target_include_directories(step5_plan_test PRIVATE include src/step5)
  add_test(NAME step5_plan_test COMMAND step5_plan_test)
endif()
if(MAYA_BUILD_TESTS AND MAYA_ENABLE_CUDA)
  add_executable(step5_csa_test tests/step5_csa_test.cu)
  target_include_directories(step5_csa_test PRIVATE src/step5)
  target_link_libraries(step5_csa_test PRIVATE CUDA::cudart)
  set_target_properties(step5_csa_test PROPERTIES CUDA_STANDARD 20 CUDA_STANDARD_REQUIRED YES)
  add_test(NAME step5_csa_test COMMAND step5_csa_test)
endif()
if(MAYA_BUILD_TESTS)
  add_executable(step5_adaptive_test tests/step5_adaptive_test.cpp)
  target_include_directories(step5_adaptive_test PRIVATE src/step5)
  add_test(NAME step5_adaptive_test COMMAND step5_adaptive_test)
endif()
