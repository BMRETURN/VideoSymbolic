# Data Requirements and Acquisition

## Current status

- No user-supplied dataset is required for the current phase.
- The controlled `temporal-binding-v2` dataset is generated locally, deterministically, and encoded losslessly.
- NarrativeTrack was acquired from its official Hugging Face repository under CC BY 4.0 on 2026-08-18.
- Local destination: `/home/lthpc/student/xwb/VideoSymbolic/data/NarrativeTrack`.
- Expected contents: 1,006 QA records over 406 clips; the video archive is approximately 2.92 GB.

## NarrativeTrack verification

- Archive size: 2,923,888,640 bytes.
- SHA-256: `ecb8542085650fc2dc9b5c8aa983d22387f8d7a27bf86920c607d89be7f535c4`.
- The digest exactly matches the Hugging Face local metadata.
- Tar audit: 406 entries, 406 MP4 files, zero absolute or parent-traversal paths.
- Metadata audit: 1,006 QA rows reference 406 unique videos; zero references are missing after extraction.
- Decode audit: all 406 videos successfully decoded a first frame with PyAV in the `vsm` environment.

## Intended use

NarrativeTrack is an external-validity set, not a replacement for controlled causal identification. We will use it to test whether controlled identity-pointer failures predict errors on natural videos across:

- entity appearance, disappearance, and reappearance;
- action, outfit, scene, ambiguity, and existence changes;
- real, synthetic, and mixed distractors;
- binary, multiple-choice, and temporal-order questions.

## Pending resources

- TOC-Bench was officially released in May 2026: 2,323 human-verified QA pairs over 1,951 videos, with code at `https://github.com/cjzcjz666/toc_bench` and media at `anonymous-video-benchmark/toc_bench` on Hugging Face.
- Full acquisition was started at dataset commit `da3065053d958c38151304e33a42e138b1899eaf`. Nine videos (20 MB) are currently present under `/home/lthpc/student/xwb/VideoSymbolic/data/TOC-Bench`; the resumable download is incomplete because the compute node cannot route to `huggingface.co` and `hf-mirror.com` timed out.
- This network failure does not block H5.1 because the complete, verified NarrativeTrack dataset is local. TOC-Bench remains the preferred second external benchmark once the mirror is reachable.
- Additional user action is needed only if a private/licensed Web-video corpus is later selected for broader WWW-specific validation.

## Storage policy

Downloaded videos and generated raw outputs are excluded from Git. Manifests, protocols, aggregate results, and code remain versioned.
