# H1.2 - Easy-condition observability calibration

- Run ID: `research_h1_observability_easy_20260818_000459`
- Started: `2026-08-18 00:04:59`
- Run root: `/home/lthpc/student/xwb/VideoSymbolic/code/videosm/understanding/outputs/research_h1_observability_easy_20260818_000459`
- Hypothesis: The current task is observable to VideoLMs when temporal sampling is dense and nuisance factors are removed.
- Prediction: With 4 fps inference, static camera, no occlusion, linear motion, and a longer marker, at least Qwen2.5-VL-7B should exceed 70% and use both spatial labels.
- Classification: `exploratory`

## Process

Evaluate Qwen3-VL-2B-Instruct and Qwen2.5-VL-7B-Instruct on the same 16 balanced temporal-binding-v2 groups. Use a static camera, no occlusion, linear horizontal trajectories, four marker frames, late color reveal, and sample all four video frames per second. No mechanism probes are run.

## Results

| Model | Status | Controlled accuracy | Valid controlled | Intervention flip |
|---|---:|---:|---:|---:|
| qwen3_vl_2b_instruct | ok | 0.28125 | 32 | n/a |
| qwen2_5_vl | ok | 0.59375 | 32 | n/a |

## Integrity Checks

- Requested models: `qwen3_vl_2b_instruct, qwen2_5_vl`
- Completed summaries: `2/2`
- Failed models: `none`
- Config snapshot: `/home/lthpc/student/xwb/VideoSymbolic/code/videosm/understanding/outputs/research_h1_observability_easy_20260818_000459/run_meta.json`
- Raw aggregate: `/home/lthpc/student/xwb/VideoSymbolic/code/videosm/understanding/outputs/research_h1_observability_easy_20260818_000459/summary_all_models.json`

## Interpretation

If 7B is still below 70%, inspect processor frame selection and simplify the cue before any 32B mechanism scan.

## Post-run analysis

- The observability criterion failed. Qwen2.5-VL-7B remained at 19/32 (59.4%), identical in count to the hard pilot, with spatial 10/16 and attribute 9/16.
- Qwen3-VL-2B fell to 9/32 (28.1%): spatial stayed at 8/16 through a constant `right` answer, while attribute dropped to 1/16 with 8 unparseable outputs.
- Dense 4 fps sampling, a longer marker, static camera, no occlusion, and linear motion did not create the expected ceiling. The hard-pilot 7B advantage therefore cannot yet be attributed cleanly to capacity.
- The next necessary control keeps the black target ring visible through the final frame. This removes the memory/binding requirement and directly tests whether the models understand the visual cue and prompt.

Conclusion: task observability is not established. Do not run 32B mechanism scans yet.
