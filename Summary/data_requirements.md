# Data Requirements and Acquisition

## Current status

- No user-supplied dataset is required for the current phase.
- The controlled `temporal-binding-v2` dataset is generated locally, deterministically, and encoded losslessly.
- NarrativeTrack is being acquired from its official Hugging Face repository under CC BY 4.0.
- Local destination: `/home/lthpc/student/xwb/VideoSymbolic/data/NarrativeTrack`.
- Expected contents: 1,006 QA records over 406 clips; the video archive is approximately 2.92 GB.

## Intended use

NarrativeTrack is an external-validity set, not a replacement for controlled causal identification. We will use it to test whether controlled identity-pointer failures predict errors on natural videos across:

- entity appearance, disappearance, and reappearance;
- action, outfit, scene, ambiguity, and existence changes;
- real, synthetic, and mixed distractors;
- binary, multiple-choice, and temporal-order questions.

## Pending resources

- TOC-Bench is scientifically relevant, but an official downloadable resource has not yet been located. It remains optional until an authoritative release is available.
- Additional user action is needed only if a private/licensed Web-video corpus is later selected for broader WWW-specific validation.

## Storage policy

Downloaded videos and generated raw outputs are excluded from Git. Manifests, protocols, aggregate results, and code remain versioned.
