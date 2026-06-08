# SYSTEM SPECIFICATION: ULTRA-FAST TEMPORAL VIDEO SEGMENTATION (SAM 2)

## 1. SYSTEM OBJECTIVES & CONSTRAINTS
* **Primary Goal:** Segment a non-human target object from an active video stream, remove the background, and output a green-screen video (`Chroma Key`).
* **Dataset Scale:** Video sequence $\ge$ 500 frames.
* **Target Execution Time:** 60 to 120 seconds maximum (Total Pipeline).
* **Target Throughput:** $\ge$ 25 FPS (Frames Per Second) sustained processing speed.
* **Anti-Goal (Forbidden Pattern):** Do not apply frame-by-frame static evaluation loops (`predictor.predict()`). This triggers the heavy Visual Image Encoder on every single frame, degrading performance down to ~1 FPS (~9 minutes per 500 frames) and causing massive VRAM/CPU lag.

---

## 2. HARDWARE INFRASTRUCTURE REQUIREMENTS
Codex must enforce and verify the following hardware environment prior to triggering the memory allocation:

* **Compute Unit:** NVIDIA GPU (Architectures: Ampere, Ada Lovelace, or Hopper preferred for mixed-precision acceleration).
* **CUDA Support:** PyTorch Compiled with CUDA support enabled (`torch.cuda.is_available() == True`).
* **VRAM Allocation:** Minimum 8GB VRAM to hold the `sam2_hiera_large` spatial-temporal weights without swapping to system RAM.
* **Memory Precision:** FP16 (Half-Precision Float) or BF16 to double the tensor core processing speed.

---

## 3. ARCHITECTURAL BLUEPRINT (HOW TO ELIMINATE LAG)
To meet the 1-2 minute time constraint, Codex must restructure the execution pipeline into 3 logical phases:

### Phase 1: I/O Optimization & Frame Caching
* **Mechanism:** Convert the raw `.mp4` container into a sequence of uncompressed JPEG/PNG images stored inside a fast temporary SSD cache directory.
* **Reason:** Allows the SAM 2 native internal C++ asset loader to stream frames asynchronously into GPU memory, completely decoupling OpenCV I/O bottlenecks from the inference loop.

### Phase 2: Core Anchor Injection (Seed Prompt)
* **Mechanism:** Initialize a streaming state using `predictor.init_state()`. Map a coordinate vector `[[X, Y]]` with a positive label `[1]` exclusively on **Frame 0** (or the frame where the object appears first).
* **Reason:** Establishes the target object signature without calculating masks for the rest of the timeline yet.

### Phase 3: Spatial-Temporal Memory Propagation (The Speed Engine)
* **Mechanism:** Invoke the streaming execution query `predictor.propagate_in_video()`.
* **Reason:** This is the core speed hack. SAM 2 utilizes an internal **Memory Bank** (built with cross-attention layers). Instead of re-encoding every frame, it computes a lightweight motion delta vector from the previous frame's memory tokens. This processes features at **30+ FPS**, totally neutralizing system lag.

---

## 4. VECTORIZED POST-PROCESSING MASK (MATLAB/NUMPY OPTIMIZATION)
When rendering the final output video, Codex must completely avoid pixel-by-pixel `for` loops. 

* **Mandatory Approach:** Use NumPy **Vectorized Indexing** via `np.where()`.
* **Logic:** Broadcast the 1-channel boolean tracking mask into a 3-channel matrix shape `(Height, Width, 3)`. Apply a fast conditional bitwise copy: if the mask element is `True`, retain the source pixel; if `False`, override with Chroma Green `[0, 255, 0]`.
* **Performance:** Reduces post-processing overhead from 40ms per frame to less than 2ms per frame.

---

## 5. RECOVERY & EXCEPTION HANDLING SPECIFICATION
* **Tracking Drift:** If the target object changes shape drastically or gets occluded, causing the mask to break mid-video, Codex must allow injection of secondary correction anchors (e.g., adding another point prompt at Frame 150 or 300) without resetting the entire memory bank.
* **Storage Safety:** Once the output video file is written and finalized, Codex must execute an absolute storage purge