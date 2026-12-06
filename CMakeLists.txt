cmake_minimum_required(VERSION 3.24)
project(AdaptiveClusterRendering LANGUAGES C CXX)

find_package(Vulkan 1.2 REQUIRED COMPONENTS glslc)

include(FetchContent)
set(FETCHCONTENT_QUIET OFF)
set(BUILD_TESTING OFF CACHE BOOL "" FORCE)
set(GLFW_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
set(GLFW_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(GLFW_BUILD_DOCS OFF CACHE BOOL "" FORCE)
set(GLFW_INSTALL OFF CACHE BOOL "" FORCE)
FetchContent_Declare(glfw
    URL https://github.com/glfw/glfw/archive/a74efa0d5628b74adc0426af4c5710e287fa7c2c.tar.gz # GLFW 3.4
)
set(GLM_BUILD_LIBRARY OFF CACHE BOOL "" FORCE)
FetchContent_Declare(glm
    URL https://github.com/g-truc/glm/archive/8d1fd52e5ab5590e2c81768ace50c72bae28f2ed.tar.gz # GLM 1.0.3
)
FetchContent_Declare(tinyobjloader
    URL https://github.com/tinyobjloader/tinyobjloader/archive/2945a967c5303b2c8c14174117c45f3302591150.tar.gz # v2.0.0rc13
)
FetchContent_Declare(imgui
    URL https://github.com/ocornut/imgui/archive/6d910d5487d11ca567b61c7824b0c78c569d62f0.tar.gz # v1.92.5
)
FetchContent_MakeAvailable(glfw glm tinyobjloader imgui)

add_library(imgui STATIC
    ${imgui_SOURCE_DIR}/imgui.cpp
    ${imgui_SOURCE_DIR}/imgui_draw.cpp
    ${imgui_SOURCE_DIR}/imgui_tables.cpp
    ${imgui_SOURCE_DIR}/imgui_widgets.cpp
    ${imgui_SOURCE_DIR}/backends/imgui_impl_glfw.cpp
    ${imgui_SOURCE_DIR}/backends/imgui_impl_vulkan.cpp
)
target_include_directories(imgui PUBLIC ${imgui_SOURCE_DIR} ${imgui_SOURCE_DIR}/backends)
target_compile_definitions(imgui PRIVATE GLFW_INCLUDE_NONE)
target_link_libraries(imgui PRIVATE glfw Vulkan::Vulkan)

set(SHADER_OUTPUT_DIR "${CMAKE_CURRENT_BINARY_DIR}/shaders/$<CONFIG>")
set(SHADER_INCLUDES
    shaders/lod_data.glsl shaders/shadow.glsl
    shaders/displacement.glsl shaders/hierarchy_visibility.glsl)
set(SHADER_SOURCES ${SHADER_INCLUDES})
foreach(shader IN ITEMS
    mesh.vert mesh.frag mesh.tesc mesh.tese
    lod_select.comp bounds.vert bounds.frag depth.vert
    wall.vert wall.frag hiz_reduce.comp hiz_cull.comp
    depth_view.vert depth_view.frag ground.vert)
    set(source "${CMAKE_CURRENT_SOURCE_DIR}/shaders/${shader}")
    set(output "${SHADER_OUTPUT_DIR}/${shader}.inc")
    add_custom_command(OUTPUT "${output}"
        COMMAND "${CMAKE_COMMAND}" -E make_directory "${SHADER_OUTPUT_DIR}"
        COMMAND Vulkan::glslc --target-env=vulkan1.2 -mfmt=num "${source}" -o "${output}"
        DEPENDS "${source}" ${SHADER_INCLUDES} Vulkan::glslc
        VERBATIM)
    list(APPEND COMPILED_SHADERS "${output}")
    list(APPEND SHADER_SOURCES "${source}")
endforeach()

file(GLOB PROJECT_HEADERS CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/src/*.h")
set_source_files_properties(${SHADER_SOURCES} PROPERTIES HEADER_FILE_ONLY TRUE)
source_group("Header Files" FILES ${PROJECT_HEADERS})
source_group("Shaders" FILES ${SHADER_SOURCES})
source_group("Shaders\\Generated" REGULAR_EXPRESSION "[.]inc$")

add_executable(AdaptiveClusterRendering
    benchmarks/part2/Measure.cpp
    src/ClusterBuilder.cpp
    src/GpuLodSelection.cpp
    src/HeightMap.cpp
    src/HiZOcclusion.cpp
    src/LodBuilder.cpp
    src/MeshSimplifier.cpp
    src/MeshSource.cpp
    src/ModelLoader.cpp
    src/OrbitCamera.cpp
    src/SceneData.cpp
    src/ShadowMap.cpp
    src/SceneBuilder.cpp
    src/ViewerPanel.cpp
    src/Viewer.cpp
    src/VulkanRenderer.cpp
    src/main.cpp
    src/tiny_gltf_v3.c
    ${PROJECT_HEADERS}
    ${SHADER_SOURCES}
    ${COMPILED_SHADERS}
)
target_include_directories(AdaptiveClusterRendering PRIVATE src benchmarks/part2 "${SHADER_OUTPUT_DIR}")
target_compile_features(AdaptiveClusterRendering PRIVATE cxx_std_17)
set_target_properties(AdaptiveClusterRendering PROPERTIES CXX_EXTENSIONS OFF)
target_compile_definitions(AdaptiveClusterRendering PRIVATE GLFW_INCLUDE_NONE TINYGLTF3_ENABLE_FS)
target_link_libraries(AdaptiveClusterRendering PRIVATE Vulkan::Vulkan glfw glm::glm tinyobjloader imgui)
if(WIN32)
    target_link_libraries(AdaptiveClusterRendering PRIVATE comdlg32 windowscodecs ole32)
endif()
if(MSVC)
    target_compile_options(AdaptiveClusterRendering PRIVATE /W4 /permissive- /utf-8)
else()
    target_compile_options(AdaptiveClusterRendering PRIVATE -Wall -Wextra -Wpedantic)
endif()
set_property(DIRECTORY PROPERTY VS_STARTUP_PROJECT AdaptiveClusterRendering)

add_custom_command(TARGET AdaptiveClusterRendering POST_BUILD
    COMMAND "${CMAKE_COMMAND}" -E copy_directory
        "${CMAKE_CURRENT_SOURCE_DIR}/assets" "$<TARGET_FILE_DIR:AdaptiveClusterRendering>/assets"
    VERBATIM)
