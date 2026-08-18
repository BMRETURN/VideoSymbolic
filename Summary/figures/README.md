# Publication Figures

## `fig_handoff_topology`

**Proposed caption.** Confirmed video-to-text causal handoff across Qwen3-VL scales and Qwen generations. (a) Decoder-depth locations independently confirmed for video-dominant partial restoration, neither-partial-but-joint coherence, and text-dominant partial restoration. Qwen3-VL-2B and 8B form a low-scale relative-depth plateau, whereas Qwen3-VL-32B shifts all three stages later; similarly sized Qwen2.5-VL-7B also transitions later than Qwen3-VL-8B. (b) Early video and late text dominance estimates on the independent confirmation sets; error bars are 95% paired-bootstrap confidence intervals. (c) Joint replacement gain over the per-sample best partial replacement at the coherence layer; labels give the number of samples for which neither partial but the joint intervention restores the original-order answer. Dashed lines show preregistered effect-size thresholds.

**Sources.** H5.3 Qwen3-VL-32B, H5.6 Qwen3-VL-8B, H5.8 Qwen3-VL-2B, and H5.10 Qwen2.5-VL-7B confirmatory JSON results under `Summary/experiments/H5_real_video/`.

**Artifacts.** `gen_fig_handoff_topology.py` regenerates the vector PDF and 300-DPI PNG from the result JSON files.
