# Part 2 · Scene storage and surface detail

## Loading a six-level terrain

Saving an ACR lets the viewer reuse the cluster and LOD hierarchy on its next load. We opened the same Iceland terrain both ways and measured the time from opening the file until the GPU scene was ready. The ACR took **116.0 ms** against **653.4 ms** for the OBJ rebuild, a **5.63× speedup** on this machine.

![Same Iceland view after rebuilding from OBJ and reloading ACR](../../img/Part2_ACR_Loading.png)

| Iceland source | File size | Read or build | Pack for GPU | Upload and setup | Total to GPU-ready |
| --- | ---: | ---: | ---: | ---: | ---: |
| OBJ, rebuild six LODs | 9.55 MiB | 641.27 ms | 3.20 ms | 8.59 ms | 653.43 ms |
| ACR, load six stored LODs | 10.90 MiB | 103.42 ms | 3.15 ms | 8.24 ms | 116.00 ms |

One warm-up per format preceded eight measured loads per format, alternating which ran first. Each column reports its own median. The OBJ path parses 98,304 source triangles, clusters them and builds six LODs. The larger ACR also stores the simplified geometry and hierarchy. Upload is CPU wall time for buffer setup and synchronized transfer. These totals exclude application startup, loading the shared height map, writing the cache and drawing the first frame. [Raw storage samples](results/storage.csv)

The freshly saved cache matched the shipped ACR byte for byte. We also compared the restored vertex attributes, indices, clusters and hierarchy. With the same height map, fixed Iceland camera, local LOD at 48 px and visibility culling, both routes selected 395 clusters and 19,931 input triangles. Both produced 478,344 triangles and identical 960 × 640 color frames. [Render counts](results/views.csv) · [Frame hashes](results/frames.csv)

## What tessellation and displacement each change

The flat mound starts with 128 triangles. Level 4 gives the height map 3,072 smaller triangles to work with. Turning on displacement moves their vertices, changing the surface profile while keeping the triangle count fixed. In the viewer, choose **Mound - wireframe**, raise the level from **1** to **4** in **Surface**, then turn on **Displacement**.

![Fixed input mesh at level 1, level 4, and level 4 with height-map displacement](../../img/Part2_Mound_Tessellation.gif)

| Fixed input at LOD 0 | Surface setting | Input triangles | Triangles after tessellation | GPU frame (ms) | Main draw (ms) |
| --- | --- | ---: | ---: | ---: | ---: |
| Iceland, shaded | Level 1 | 98,304 | 98,304 | 0.3691 | 0.1844 |
| Iceland, shaded | Level 4 | 98,304 | 2,359,296 | 0.5385 | 0.3565 |
| Iceland, shaded | Level 4 + height | 98,304 | 2,359,296 | 0.5681 | 0.3847 |
| Mound, wireframe | Level 1 | 128 | 128 | 0.0189 | 0.0115 |
| Mound, wireframe | Level 4 | 128 | 3,072 | 0.0240 | 0.0167 |
| Mound, wireframe | Level 4 + height | 128 | 3,072 | 0.0264 | 0.0186 |

Each row uses 12 warm-up frames and the median of 60 measured frames, rotating the three settings in each round. Within each scene the camera and height map stay fixed. Culling, shadows and the ground plane are off for this comparison. Output counts come from the main mesh draw's Vulkan clipping-invocations query, which counts triangles entering clipping after tessellation. GPU timestamps measure submitted rendering work. [All 360 GPU samples](results/surface.csv)

## Keeping visible relief at the screen edge

The **Mound - screen edge** preset puts the flat surface just outside the camera. Turning displacement on brings part of it into view. The renderer expands the bounds used for visibility tests by the possible displacement. With hierarchy and Hi-Z culling on, it kept two clusters and produced exactly the same pixels as drawing the raised surface with culling off. In the viewer, leave the preset camera in place and toggle **Displacement** in **Surface**. [Full-frame comparisons](results/frames.csv)

![Matched right-edge crops with displacement off, on without culling, and on with culling](../../img/Part2_Displaced_Screen_Edge.png)

## Reproduce the measurements

Recorded December 6, 2026 on Windows, Intel Core i7-14650HX and NVIDIA GeForce RTX 4070 Laptop GPU, driver 610.91. This run used the Release viewer at 960 × 640 with a hidden window and no control panel. The main README's 1080p RTX 5070 Ti results use a different workload and device. [Run record](results/run.txt)

From the repository root, use a new output directory for each run. The first command set measures time and saves the counts and raw samples. The last command captures the same eight reference frames separately with the Vulkan SDK screenshot layer. It checks identical pixels between OBJ and ACR, changes between the three wireframe settings, and agreement between the two raised screen-edge renders. It compares pairs captured on the same device.

```powershell
cmake --preset windows-vs2022
cmake --build --preset release
.\build\Release\AdaptiveClusterRendering.exe --measure-part2 .\build\part2-timing
.\benchmarks\part2\VerifyFrames.ps1 -OutDir .\build\part2-frames
```

Use a Vulkan GPU with hardware tessellation, wireframe, pipeline statistics and timestamp support. The capture script writes full-resolution PPM files, their SHA-256 hashes and a verified ACR to the specified directory.
