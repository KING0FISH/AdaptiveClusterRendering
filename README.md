# Adaptive Cluster Rendering

University of Pennsylvania  
CIS 5650: GPU Programming and Architecture  
Fall 2026 Final Project - Group 16

Yingxuan Hu, Qingyao Tian, Sau Lok Li

This project is a renderer written in C++ and Vulkan. We implemented cluster-based LOD, visibility culling, shadow mapping, tessellation and displacement.

## Features

- OBJ and glTF/GLB model loading.
- Saving and loading prebuilt LODs using ACR files.
- Triangle clustering, cluster grouping, QEM simplification and LOD hierarchy.
- Manual LOD, distance-based LOD and GPU local LOD based on screen-space error.
- Frustum culling, hierarchy culling and Hi-Z occlusion culling.
- Shadow mapping with independent LOD selection and light frustum culling.
- Tessellation and height-map displacement for both the main view and shadows.
- Multiple model instances in a grid.
- Cluster, group and LOD visualization, wireframe, visibility freezing and GPU timing.

## Presentations

- [Milestone 1](presentation/CIS5650_Milestone1.pptx)
- [Milestone 2](presentation/CIS5650_Milestone2.pptx)
- [Milestone 3](presentation/CIS5650_Milestone3.pptx)

## Build and Run

Requirements:

- Windows
- Visual Studio 2022 with Desktop development with C++
- CMake 3.24 or newer
- Vulkan SDK with glslc
- GPU and driver supporting Vulkan 1.2

Run the following commands in the project directory:

```powershell
cmake --preset windows-vs2022
cmake --build --preset release
.\build\Release\AdaptiveClusterRendering.exe
```

CMake will download the required libraries during the first build. If Vulkan cannot be found, set `VULKAN_SDK` to the SDK installation path.

You can also open `build/AdaptiveClusterRendering.sln` in Visual Studio and run the `AdaptiveClusterRendering` project. For a Debug build, use the `debug` preset.

The default model is Suzanne. Other models can be loaded through Open model / ACR or the demo presets.

Camera controls:

- Left mouse button: rotate
- Right mouse button: pan
- Mouse wheel: zoom

Rendering options are available in the Scene, LOD, Surface, Shadows and Stats tabs.

## Third-party Libraries and Assets

We used the following libraries:

- [GLFW 3.4](https://github.com/glfw/glfw) - window and input (zlib/libpng license)
- [GLM 1.0.3](https://github.com/g-truc/glm) - vector and matrix operations (MIT)
- [TinyObjLoader v2.0.0rc13](https://github.com/tinyobjloader/tinyobjloader) - OBJ loading (MIT)
- [Dear ImGui v1.92.5](https://github.com/ocornut/imgui) - user interface (MIT)
- [TinyGLTF v3](https://github.com/syoyo/tinygltf) - glTF/GLB loading (MIT, with bundled license notices retained)

We also used the [Vulkan SDK](https://vulkan.lunarg.com/) for Vulkan development and shader compilation.

The Suzanne model is from [Khronos glTF Sample Assets](https://github.com/KhronosGroup/glTF-Sample-Assets/tree/main/Models/Suzanne) (CC0).

The UV plane is based on [Adobe Lagrange test data](https://github.com/adobe/lagrange-test-data/blob/main/open/core/simple/plane-tri.obj) (CC0). See `assets/displacement_uv_plane.LICENSE.txt` for the source.

The sample height map was generated for this project.
