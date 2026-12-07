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

Download the PPTX files and view them in PowerPoint Slide Show mode to see the animated GIFs.

- [Pitch](presentation/CIS5650_Pitch.pptx)
- [Milestone 1](presentation/CIS5650_Milestone1.pptx)
- [Milestone 2](presentation/CIS5650_Milestone2.pptx)
- [Milestone 3](presentation/CIS5650_Milestone3.pptx)
- [Final Presentation](presentation/CIS5650_FianlPresentation.pptx)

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

The viewer starts with an Armadillo grid. The demo presets also include Sponza, Iceland terrain and an Armadillo shadow scene. Other models can be loaded through Open model / ACR.

Camera controls:

- Left mouse button: rotate
- Right mouse button: pan
- Mouse wheel: zoom

Rendering options are available in the Scene, LOD, Surface, Shadows and Stats tabs.

## Feature Demos

The demos below are animated GIFs and may take a moment to load.

### Distance and Local LOD

Distance LOD selects one level per model; local LOD selects detail for each region. Red indicates fine geometry and green indicates coarse geometry. The insets show the change on a single model.

![Distance and local LOD](img/Armadillo_Distance_vs_Local_LOD.gif)

### Visibility Culling

The left view shows the camera image. On the right, cyan geometry is retained, gold geometry is rejected by Hi-Z, and gray geometry is outside the camera frustum.

![Frustum and Hi-Z culling](img/Sponza_Visibility.gif)

### Tessellation and Displacement

The left view uses full-detail input; the right selects input geometry with LOD and visibility culling before tessellation and displacement. Both use the same surface settings. The insets show the geometry entering tessellation.

![LOD and visibility before tessellation](img/Iceland_Tessellation_LOD_Visibility.gif)

On an RTX 4070 Laptop GPU, the six-level Iceland terrain was ready to draw in 116 ms from ACR and 653 ms from OBJ, with identical rendered pixels. The Part 2 measurements also show how the same 128-triangle mesh gains surface relief and stays visible at the screen edge. [Demos, timings and reproduction steps](benchmarks/part2/README.md)

### Shadows

The shadow pass uses its own LOD selection and light frustum culling. The main view shows the resulting shadows; the upper inset shows the shadow map and the lower inset shows the selected shadow casters.

![Shadow LOD and light culling](img/Armadillo_Shadow_LOD_Culling.gif)

## Performance

Tests used an NVIDIA GeForce RTX 5070 Ti Laptop GPU, a Release build and a 1920 × 1080 window. Each comparison kept the camera fixed and changed only the listed options. Timings use Vulkan GPU timestamps.

### Geometry Reduction

25 Sponza instances, with an 8 px local LOD error. Submitted triangles fall from 6.56 million to 0.15 million with LOD, hierarchical frustum culling and Hi-Z. These counts cover the final color pass and exclude the Hi-Z depth prepass.

![Submitted triangles](img/Geometry_Reduction.png)

### Rendering Cost

The same Sponza setup reduces GPU frame time from 30.9 ms to 13.4 ms. Local LOD with hierarchical frustum culling reaches 11.8 ms; adding Hi-Z removes more geometry but adds 1.6 ms. Timing includes geometry selection and the depth prepass.

![GPU frame time](img/Rendering_Cost.png)

### Shadow Rendering Cost

25 Armadillo instances, a 2048 × 2048 shadow map and a 32 px shadow LOD error. With the main-view settings fixed, shadow LOD and light culling reduce shadow-pass time from 27.1 ms to 21.7 ms.

![Shadow pass GPU time](img/Shadow_Rendering_Cost.png)

### Tessellation Cost

Iceland terrain at tessellation levels 2 and 4, comparing full-detail input against local LOD at 48 px with hierarchical frustum culling and Hi-Z. Displacement and shadows are off for this test. At level 4, GPU frame time falls from 21.9 ms to 12.6 ms.

![Tessellation GPU frame time](img/Tessellation_Cost.png)

## Third-party Libraries and Assets

We used the following libraries:

- [GLFW 3.4](https://github.com/glfw/glfw) - window and input (zlib/libpng license)
- [GLM 1.0.3](https://github.com/g-truc/glm) - vector and matrix operations (MIT)
- [TinyObjLoader v2.0.0rc13](https://github.com/tinyobjloader/tinyobjloader) - OBJ loading (MIT)
- [Dear ImGui v1.92.5](https://github.com/ocornut/imgui) - user interface (MIT)
- [TinyGLTF v3](https://github.com/syoyo/tinygltf) - glTF/GLB loading (MIT, with bundled license notices retained)

We also used the [Vulkan SDK](https://vulkan.lunarg.com/) for Vulkan development and shader compilation.

The Suzanne model is from [Khronos glTF Sample Assets](https://github.com/KhronosGroup/glTF-Sample-Assets/tree/main/Models/Suzanne) (CC0).

Armadillo is from the [Stanford 3D Scanning Repository](https://graphics.stanford.edu/data/3Dscanrep/). Sponza is from [Khronos glTF Sample Assets](https://github.com/KhronosGroup/glTF-Sample-Assets/tree/main/Models/Sponza). The Iceland terrain and detail map were prepared from the [LearnOpenGL height-map example](https://learnopengl.com/Guest-Articles/2021/Tessellation/Height-map).

The UV plane is based on [Adobe Lagrange test data](https://github.com/adobe/lagrange-test-data/blob/main/open/core/simple/plane-tri.obj) (CC0). See `assets/displacement_uv_plane.LICENSE.txt` for the source.

The sample height map was generated for this project.
