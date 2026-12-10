# Argus Overfitting Audit & Held-Out Sanity Baseline (`v0.6.0`)

> **IMPORTANT**: Every metric, entity count, fragmentation ratio, and sensitivity delta in this document is **INDICATIVE ONLY** (`14` un-annotated real clips split into `7 tune` and `7 held_out` via [evals/real_clips_split.yaml](../evals/real_clips_split.yaml)). No ground-truth MOT or object-detection accuracy claim is made. Held-out clips were frozen before any sensitivity sweep and were **NOT** used to tune any threshold.

## 1. Codebase Overfitting Audit (`file:line` Inventory)

| Area | Location (`file:line`) | Constant / Rule Audited | Overfitting Risk | Action Taken |
| :--- | :--- | :--- | :--- | :--- |
| Foliage / long-tail COCO floor | `platform/services/inference_worker/detectors.py:186-192` | `foliage_floor = 0.78`, `scene_object_floor = 0.35`, `conf_thresh = 0.18` | `0.78` suppresses genuine indoor/facility objects (`tv`, `keyboard`, `refrigerator`, `sink`, `potted plant`) solely to silence outdoor foliage/reflection false positives; `-20%` (`0.624`) shifted Dahua IR entities by `+50%` (`2 -> 3`, **UNSTABLE**). | Parameterized `scene_object_floor` and `foliage_floor` on `OnnxYoloxDetector` / `HybridCpuDetector` for sweep visibility; logged as unstable; left un-tuned pending multi-clip ground truth. |
| Night IR / low-res contrast preproc | `platform/services/inference_worker/detectors.py:26-65` | `is_ir_grayscale` (`diff <= 2`), CLAHE `(p95-p5) < 55.0`, `upscale_min_dim = 280` | Low-res / low-contrast threshold heuristic originally introduced for 360p night IR footage; generalizes across dark monochrome streams. | Audited & kept as general contrast guard (`upscale_min_dim=280` untouched on >280p frames). |
| Person glare filter | `platform/services/inference_worker/tracker.py:446-451, 504-511` | `person` starts tentative, requires `best_conf >= 0.55` and temporal persistence (`>= 8` obs or `>= 0.45s & >= 3` obs), while non-person objects auto-confirm at `0.45` and keep at `0.24`/`0.18`. | Comment explicitly targets vehicle windshield glare (`8MP-4K-Dahua`). Suppresses real blurry pedestrians `< 0.55` confidence in crowded/low-res clips. | Parameterized `person_glare_conf_floor = 0.55` for sensitivity testing (`+/-20%` caused `16.7%` shift on `bottle-detection.mp4` close-ups, `< 4%` mean overall). Kept and logged. |
| Motion threshold | `platform/services/inference_worker/tracker.py:238-248` | `_track_is_moving`: bbox center span `>= 0.055` normalized units across `>= 3` obs | Tuned on single walking person vs parked car at static camera scale; ignores radial depth motion and over-triggers on slight camera shake. | Audited & documented; sensitivity unchanged in pipeline sanity harness. |
| Tracklet merger gap/similarity | `platform/services/inference_worker/tracker.py:520-569` | `max_merge_gap_sec = 2.5`, `dist <= 0.22`, `app_sim >= 0.45` | Fails to merge static/re-detected same-class objects with lighting shifts (`tareno`, `factory`, `vtest` fragmentation `2.11–2.42`). | Audited; measured baseline fragmentation ratio (`raw_tracks / final_entities`); Item 2 adds same-class high-IoU non-overlapping tracklet merge. |
| Relationship proximity & kinematics | `platform/services/inference_worker/relationships.py:286, 336, 369, 414-417` | `NEAR` (`d_gap <= 0.10 or d_center <= 0.30`), `STAYS_NEAR >= 1.5s`, `OVERLAPS` (`iou >= 0.04 or min_ratio >= 0.12`), `MOVES_TOWARD/AWAY` (`rate <= -0.035 / >= 0.045`) | 2D normalized screen coordinates overestimate proximity on telephoto scenes and miss short glances `< 1.5s`. | Audited & documented as known geometry limit (`D-059`). |
| Clip-literal OOD prompts | `platform/services/inference_worker/domain_classifier.py:21-26` | Previous `OOD_DISTRACTOR_PROMPTS` literally named `"fireworks exploding in dark night sky"` (`VID00003`), `"single bottle or cup on plain white table"` (`bottle-detection.mp4`), `"outdoor trees blowing in wind"` (`tree.avi`). | Severe prompt leakage to specific `tune` (`VID00003`) and `held_out` (`bottle-detection`, `tree`) clips. | **Replaced** with generic non-facility scene descriptions (foliage/weather, isolated object on plain background, pyrotechnics/celebration, blank texture). |
| Driveway IR rule in classifier | `platform/services/inference_worker/domain_classifier.py:389-390, 521-526` | `persons <= 2 and lighting in ("night_ir_grayscale", "low_light_night")` awards `+0.16` to `home_residential`, plus `+0.04` night outdoor boost. | Specifically shaped for night-IR driveway clip (`parked car + 1 person in night IR`). | Audited & logged (`held_out` not touched). |
| Pose horizontal posture & HSV team cues | `platform/services/inference_worker/domain_agents.py:282, 625, 658, 706` | Horizontal torso `dx > dy * 1.15` or `ar >= 1.25`; jersey `sim >= 0.78 and abs(hue1-hue2) <= 24`; `cos < 0.72`. | Heuristic visual thresholds uncalibrated on multi-site ground truth. | Audited & documented (`indicative` signal only). |
| Single-clip exact test locks | `tests/e2e/test_dahua_ir_real_clip.py:67-68, 75, 138-139` | Previous `assert len(cars) == 1`, `len(nodes) <= 6`, `videoWidth == 640`, `videoHeight == 360`, direct `cars[0]`/`persons[0]` indexing. | Brittle lock to one clip's detector output & resolution. | **Refactored** to property/range checks (`1 <= len <= 3`, static vehicle property, moving person property, `2 <= len(nodes) <= 10`, connected-component degree sanity, `>= 320x240`). |

---

## 2. Indicative Baseline Pipeline Sanity (`tune` vs `held_out`)

Generated via `uv run python scripts/eval_pipeline_sanity.py --sensitivity` ([pipeline_sanity_report.json](../evals/pipeline_sanity_report.json)).
`Frag` (Track Fragmentation Ratio) = `tracks_created / final_entities`.

| Clip | Split | FPS | Sampled Frames | Nodes by Class (`final_entities`) | Edges | Tracks Created | Final Entities | Frag Ratio | Domain (`sub_type`) | Runtime (s) |
| :--- | :--- | ---: | ---: | :--- | ---: | ---: | ---: | ---: | :--- | ---: |
| `8MP-4K-Dahua-SnapYT.App.mp4` | `tune` | 15.0 | 89 | `car:1, person:1` | 6 | 4 | 2 | 2.00 | `home_residential` (`backyard`) | 26.1 |
| `tareno-media.mp4` | `tune` | 25.0 | 185 | `car:1, cell phone:1, chair:16, person:6` | 315 | 58 | 24 | 2.42 | `office_corporate` (`open_office`) | 49.3 |
| `vidssave.com ... Factory Floor ... 1080P.mp4` | `tune` | 6.0 | 102 | `car:1, person:7, suitcase:2, truck:9` | 258 | 40 | 19 | 2.11 | `general` (`indoor_mixed`) | 29.3 |
| `VID00003-20100701-2204.avi` | `tune` | 30.0 | 148 | `umbrella:2` | 2 | 6 | 2 | 3.00 | `general` (`outdoor_open`) | 32.1 |
| `nsf-basketball-game.webm` | `tune` | 30.0 | 180 | `backpack:4, bottle:2, person:27, sports ball:3` | 358 | 70 | 36 | 1.94 | `sports` (`court_sports`) | 87.1 |
| `car-detection.mp4` | `tune` | 12.5 | 189 | `car:3, cell phone:3` | 22 | 14 | 6 | 2.33 | `traffic_road` (`toll_checkpoint`) | 39.1 |
| `store-aisle-detection.mp4` | `tune` | 59.9 | 179 | `bowl:2, person:7` | 72 | 10 | 9 | 1.11 | `retail_store` (`stockroom`) | 41.3 |
| `highway-traffic.webm` | `held_out` | 30.0 | 181 | `car:16, truck:2` | 290 | 42 | 18 | 2.33 | `traffic_road` (`highway`) | 42.0 |
| `person-bicycle-car-detection.mp4` | `held_out` | 12.0 | 162 | `bicycle:2, car:2, person:4` | 28 | 12 | 8 | 1.50 | `traffic_road` (`intersection`) | 34.2 |
| `classroom.mp4` | `held_out` | 30.0 | 197 | `chair:13, dining table:5, person:4` | 316 | 30 | 22 | 1.36 | `general` (`indoor_mixed`) | 59.7 |
| `worker-zone-detection.mp4` | `held_out` | 59.9 | 182 | `person:6` | 33 | 9 | 6 | 1.50 | `sports` (`court_sports`) | 76.7 |
| `vtest.avi` | `held_out` | 10.0 | 199 | `bird:4, car:2, person:21, truck:1` | 607 | 65 | 28 | 2.32 | `traffic_road` (`intersection`) | 53.4 |
| `bottle-detection.mp4` | `held_out` | 29.8 | 170 | `bottle:7, person:5` | 72 | 17 | 12 | 1.42 | `general` (`general_scene`) | 32.7 |
| `tree.avi` | `held_out` | 15.0 | 34 | `{}` | 0 | 1 | 0 | 0.00 | `general` (`outdoor_open`) | 8.8 |

Notable wrong-class COCO-80 symptoms confirmed across splits (addressed without VLM in Item 2): `truck:9` & `suitcase:2` on Factory Floor (`vidssave`), `car:1` & `chair:16` in Open Office (`tareno`), `cell phone:3` in `car-detection`, `umbrella:2` in `VID00003`, `bird:4` in `vtest`.

---

## 3. Threshold Sensitivity (`+/-20%`, Indicative)

| Threshold | Default | Perturbation | Tested Value | `tune` Mean Entity Delta | `held_out` Mean Entity Delta | Max Clip Shift (Clip) | Status |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- | :--- |
| `detector_base_conf` | 0.18 | `-20%` | 0.144 | 0.0% | 0.0% | 0.0% | stable |
| `detector_base_conf` | 0.18 | `+20%` | 0.216 | 1.9% | 2.1% | 11.1% (`highway-traffic.webm`) | stable |
| `scene_object_floor` | 0.35 | `-20%` | 0.280 | 5.1% | 0.5% | 16.7% (`car-detection.mp4`) | stable |
| `scene_object_floor` | 0.35 | `+20%` | 0.420 | 9.9% | 3.8% | 50.0% (`VID00003-20100701-2204.avi`) | **UNSTABLE** |
| `foliage_longtail_floor` | 0.78 | `-20%` | 0.624 | 8.7% | 3.0% | 50.0% (`8MP-4K-Dahua-SnapYT.App.mp4`) | **UNSTABLE** |
| `foliage_longtail_floor` | 0.78 | `+20%` | 0.936 | 4.4% | 0.0% | 22.2% (`store-aisle-detection.mp4`) | stable |
| `tracker_high_thresh` | 0.32 | `-20%` | 0.256 | 0.8% | 2.3% | 10.7% (`vtest.avi`) | stable |
| `tracker_high_thresh` | 0.32 | `+20%` | 0.384 | 0.4% | 0.5% | 3.6% (`vtest.avi`) | stable |
| `tracker_low_thresh` | 0.18 | `-20%` | 0.144 | 0.0% | 0.0% | 0.0% | stable |
| `tracker_low_thresh` | 0.18 | `+20%` | 0.216 | 1.9% | 2.1% | 11.1% (`highway-traffic.webm`) | stable |
| `person_glare_conf_floor` | 0.55 | `-20%` | 0.440 | 2.3% | 3.5% | 16.7% (`bottle-detection.mp4`) | stable |
| `person_glare_conf_floor` | 0.55 | `+20%` | 0.660 | 3.1% | 2.4% | 16.7% (`bottle-detection.mp4`) | stable |

**Key takeaway**: Lowering `foliage_longtail_floor` (`0.78 -> 0.624`) immediately adds a false entity (`+50%`) on Dahua IR, confirming `0.78` was acting as a brittle noise wall for non-core COCO classes. Likewise, raising `scene_object_floor` (`0.35 -> 0.42`) drops 1 of 2 entities (`-50%`) on `VID00003`. Both thresholds stay unchanged in Item 1 (no `held_out` tuning) and are marked unstable for downstream crop-level verification in Item 2.

---

## 4. v0.9.0 Hybrid VLM Prompt & Threshold Overfitting Audit (`D-078..D-082`)

Evaluated across the exact same frozen `7 tune / 7 held_out` split (`evals/real_clips_split.yaml`) using live `llama-server` (`SmolVLM2-500M-Video-Instruct` Q8_0, `--device Vulkan1 -ngl 99`):

- **Strict `held_out` Isolation**: Initial diagnostic showed the strict-JSON `entity_crop_brief` prompt (`v1`) caused `SmolVLM2-500M` to emit 35+ word captions rejected by `over_word_limit` on `tune` clips (`1/2` Dahua, `1/12` `tareno-media`). `entity_crop_brief` was updated solely from `tune` diagnostics to natural concise phrasing (`max_tokens=22`, `max_words=14`) with zero visibility into or tuning against `held_out`. Similarly, unbiased `relation_frame_json` prompting was kept without injecting clip-specific example IDs or biased JSON templates.
- **No Precision Claims / Purely Indicative Agreement (`scripts/eval_vlm.py`)**:
  - `tune` (`7` clips, `54` crops): `27/54` (`50.0%` indicative)
  - `held_out` (`7` clips, `62` crops): `44/62` (`71.0%` indicative)
  - `relation_frame_json` (`48` frames across `12` clips): `0` accepted proposals, `48/48` rejected (`unparseable_json` because `SmolVLM2-500M` replied in free prose rather than JSON arrays), confirming strict closed-vocabulary/JSON rejection protects downstream graphs from ungrounded free text without cherry-picking.
