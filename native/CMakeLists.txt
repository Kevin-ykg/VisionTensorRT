# 可选原生构建入口；Visual Studio 主工程使用已签入的 vcxproj。
cmake_minimum_required(VERSION 3.25)
project(VisionNative VERSION 1.1 LANGUAGES CXX RC)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
find_package(CUDAToolkit 12 REQUIRED)
set(TENSORRT_INCLUDE "${CMAKE_CURRENT_SOURCE_DIR}/../deps/tensorrt/include"
    CACHE PATH "Matching TensorRT headers")

# 五类任务分别编译为静态库，公共基础设施放入 VisionCore，最终链接为统一 DLL。
add_library(VisionCore STATIC
    src/core/TensorRtEngine.cpp
    src/core/TaskData.cpp
    src/rendering/Canvas.cpp
    src/rendering/RenderValidation.cpp)
add_library(VisionDetection STATIC src/tasks/DetectionTask.cpp)
add_library(VisionClassification STATIC src/tasks/ClassificationTask.cpp)
add_library(VisionSegmentation STATIC src/tasks/SegmentationTask.cpp)
add_library(VisionPose STATIC src/tasks/PoseTask.cpp)
add_library(VisionObb STATIC src/tasks/ObbTask.cpp)
add_library(VisionNative SHARED src/vision.cpp resources/kernels.rc cuda/vision_kernels.cu)

# .cu 作为源码资源嵌入 DLL，初始化时由 NVRTC 编译；这里不通过 nvcc 编译成独立对象。
set_source_files_properties(cuda/vision_kernels.cu PROPERTIES HEADER_FILE_ONLY TRUE)
set_source_files_properties(resources/kernels.rc PROPERTIES
    OBJECT_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/cuda/vision_kernels.cu")
foreach(target VisionNative VisionCore VisionDetection VisionClassification VisionSegmentation VisionPose VisionObb)
    target_include_directories(${target}
        PRIVATE ${TENSORRT_INCLUDE} ${CMAKE_CURRENT_SOURCE_DIR}
        PUBLIC include ${CUDAToolkit_INCLUDE_DIRS})
    target_compile_definitions(${target} PRIVATE WIN32_LEAN_AND_MEAN NOMINMAX UNICODE _UNICODE)
    if(MSVC)
        target_compile_options(${target} PRIVATE $<$<COMPILE_LANGUAGE:CXX>:/W4;/EHsc;/utf-8;/FC;/Zi>)
    endif()
endforeach()

target_compile_definitions(VisionNative PRIVATE VisionNative_EXPORTS)
target_link_libraries(VisionNative PRIVATE
    VisionDetection VisionClassification VisionSegmentation VisionPose VisionObb VisionCore
    CUDA::cuda_driver CUDA::nvrtc gdiplus)
if(MSVC)
    target_link_options(VisionNative PRIVATE /DEBUG)
endif()

# DLL、导入库和 PDB 按配置成组输出，避免 Debug/Release 混用调试符号。
set(VISION_NATIVE_OUTPUT_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/bin/x64"
    CACHE PATH "Native DLL/LIB/PDB output root")
set_target_properties(VisionNative PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${VISION_NATIVE_OUTPUT_ROOT}/$<CONFIG>"
    ARCHIVE_OUTPUT_DIRECTORY "${VISION_NATIVE_OUTPUT_ROOT}/$<CONFIG>"
    PDB_OUTPUT_DIRECTORY "${VISION_NATIVE_OUTPUT_ROOT}/$<CONFIG>")
