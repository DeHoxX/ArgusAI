# 08 — Agent Catalog (~200 Agents Across 10 Categories)

## 1. Category Taxonomy (10 Categories × ~20 Agents = 200)

| # | `category_id` | Focus | Target Count |
| :- | :--- | :--- | :-: |
| 1 | `fire-hazard-emergency` | Fire, smoke, thermal anomalies, leaks, sparks, emergency evacuation | 20 |
| 2 | `perimeter-access-security` | Intrusion, tailgating, loitering, fence breach, badge/gate control | 20 |
| 3 | `worker-safety-ppe` | Hardhats, vests, gloves, harnesses, falls, lockout/tagout, ergonomics | 20 |
| 4 | `vehicle-fleet-traffic` | Forklifts, trucks, dock bays, near-miss TTC, speeding, lane violations | 20 |
| 5 | `crowd-behavior-public` | Crowd density, physical altercations (posture/action), abandoned bags, queues | 20 |
| 6 | `operations-process-quality` | Line stoppage, conveyor jam, missing machine guard, spills, packaging defects | 20 |
| 7 | `asset-inventory-logistics` | Pallet counts, rack overhang, tampering, left-behind tools, dwell times | 20 |
| 8 | `gauges-meters-ocr` | Analog needles, 7-segment meters, license plates, container IDs, hazard placards | 20 |
| 9 | `healthcare-patient-care` | Patient falls, bed exits, wheelchair assistance, spill/sanitation, call-zone checks | 20 |
| 10 | `retail-banking-environment` | Queue wait times, shelf stockouts, ATM tampering, cash-zone rules, after-hours | 20 |

> **Guardrail Compliance**: Zero agents infer race, ethnicity, gender, or protected traits. Emotion/facial-expression agents are excluded; behavioral risk agents use **observable actions, posture, clothing/PPE, and spatial trajectories** only.

---

## 2. Phase 1 MVP — 10 Core Agents (Fully Specified)

| # | `agent_id` | Category | Model Type / ID | Tier | Supported Industries | Inputs | Outputs (`event_type`) | Trigger / Run Rule |
| :- | :--- | :--- | :--- | :-: | :--- | :--- | :--- | :--- |
| 1 | `person-tracker-core` | `perimeter-access-security` | Detector+Tracker (`yolo11n` / CPU `cpu-hog-motion` + ByteTrack) | 1 | `*` (Universal) | Tier 0 active frames | `person_detected`, `track_update` | Always-on when motion gate active (1–5 FPS) |
| 2 | `vehicle-tracker-core` | `vehicle-fleet-traffic` | Detector+Tracker (`yolo11n` + ByteTrack) | 1 | `warehousing-logistics`, `manufacturing`, `construction`, `transportation`, `*` | Tier 0 active frames | `vehicle_detected`, `track_update` | Always-on on vehicle-enabled feeds (1–5 FPS) |
| 3 | `ppe-helmet-vest-detector` | `worker-safety-ppe` | Detector (`yolo11s-ppe`) | 1 | `warehousing-logistics`, `manufacturing`, `construction` | Active frames + person crops | `ppe_violation`, `ppe_compliant` | Runs when `person-tracker-core` finds >=1 person in PPE zone |
| 4 | `fire-smoke-detector` | `fire-hazard-emergency` | Detector (`yolo11n-fire-smoke`) | 1 | `*` (Universal) | Sampled frames (incl. periodic heartbeat) | `fire_detected`, `smoke_detected` | Always-on priority 0 (runs even during FPS degrade) |
| 5 | `intrusion-zone-breach` | `perimeter-access-security` | Geometry Rule (`rule-zone-polygon`) | 1 | `*` (Universal) | `person-tracker-core` tracks + `zones_geojson` | `zone_intrusion` | Fires when track centroid enters restricted polygon during schedule |
| 6 | `abandoned-object-detector` | `crowd-behavior-public` | Detector+Rule (`yolo11n` + static-dwell) | 1 | `retail`, `transportation`, `banking-finance`, `warehousing-logistics` | Frames + person/bag tracks | `abandoned_object` | Bag/package stationary >60s & owner track distance >3m |
| 7 | `person-fall-posture` | `worker-safety-ppe` | Pose (`yolo11n-pose`) | 1 | `*` (Universal) | Frames + person crops | `person_fall` | Keypoint height-collapse + horizontal velocity drop >1.5s |
| 8 | `forklift-person-near-miss` | `vehicle-fleet-traffic` | Spatial TTC Rule (`rule-ttc-proximity`) | 1 | `warehousing-logistics`, `manufacturing`, `construction` | Person + forklift tracks | `near_miss` | Estimated TTC < 1.5s or normalized bbox proximity < threshold |
| 9 | `ocr-plate-badge-reader` | `gauges-meters-ocr` | OCR (`paddleocr`) | 2 | `warehousing-logistics`, `transportation`, `manufacturing` | Vehicle/gate crop + clip | `plate_read`, `trailer_id_read` | Triggered when `vehicle-tracker-core` enters `gate`/`dock` zone |
| 10 | `vlm-scene-incident-verifier` | `fire-hazard-emergency` | VLM (`qwen2.5-vl-7b` / API) | 2 | `*` (Universal) | 4–8 clip frames + Tier 1 alert context | `incident_verified`, `incident_dismissed`, `scene_summary` | Triggered on Tier 1 `high`/`critical` alerts (`conf >= 0.45`) + 15m summary |

---

## 3. Phase 3 Expansion — Next 50 Agents (Catalog Total: 60 Detailed)

| # | `agent_id` | Category | Model Type | Tier | Industries | Inputs | Outputs | Trigger Rule |
| :- | :--- | :--- | :--- | :-: | :--- | :--- | :--- | :--- |
| 11 | `spark-weld-flash-detector` | `fire-hazard-emergency` | Detector (`yolo11n-fire-smoke`) | 1 | `manufacturing`, `construction` | Frames | `unshielded_spark` | Outside designated weld zone |
| 12 | `fluid-leak-spill-detector` | `fire-hazard-emergency` | Seg/Classifier (`yolo11s-seg`) | 1 | `manufacturing`, `warehousing-logistics`, `healthcare` | Frames | `floor_spill` | Floor texture change + static pool >10s |
| 13 | `blocked-fire-exit` | `fire-hazard-emergency` | Geometry Rule + Detector | 1 | `*` | Object tracks + exit zone | `exit_obstructed` | Stationary object in `fire_exit` >30s |
| 14 | `steam-chemical-plume` | `fire-hazard-emergency` | VLM (`qwen2.5-vl-7b`) | 2 | `manufacturing`, `warehousing-logistics` | Clip on smoke trigger | `chemical_plume_risk` | Triggered by `fire-smoke-detector` near pipes/tanks |
| 15 | `emergency-egress-crowd` | `fire-hazard-emergency` | Tracker+Flow Rule | 1 | `*` | Person tracks | `rapid_evacuation_flow` | >5 tracks moving toward exit at >2x baseline speed |
| 16 | `loitering-dwell-detector` | `perimeter-access-security` | Tracker Rule | 1 | `*` | Person tracks + zones | `loitering_detected` | Track dwell in sensitive zone > `dwell_sec` (180s) |
| 17 | `tailgating-gate-detector` | `perimeter-access-security` | Tracker+Rule | 1 | `*` | Person/vehicle tracks at `gate` | `tailgating_detected` | >=2 entities cross gate line within single open cycle |
| 18 | `fence-climb-posture` | `perimeter-access-security` | Pose (`yolo11n-pose`) | 1 | `construction`, `warehousing-logistics`, `transportation` | Person tracks near perimeter | `perimeter_climb` | Elevated hip/wrist keypoints intersecting fence zone |
| 19 | `after-hours-presence` | `perimeter-access-security` | Schedule Rule + Tracker | 1 | `*` | Person/vehicle tracks + site schedule | `after_hours_entry` | Any track outside site operating hours |
| 20 | `vlm-perimeter-context` | `perimeter-access-security` | VLM (`qwen2.5-vl-7b`) | 2 | `*` | Triggered clip + time context | `security_context_note` | Triggered by intrusion/tailgating; checks uniform/escort |
| 21 | `ppe-gloves-goggles-detector` | `worker-safety-ppe` | Detector (`yolo11s-ppe`) | 1 | `manufacturing`, `healthcare`, `construction` | Hand/head crops | `ppe_missing_gloves_goggles` | Person active inside `lab`/`machining` zone |
| 22 | `ppe-harness-height-check` | `worker-safety-ppe` | Detector+Pose | 1 | `construction`, `warehousing-logistics` | Person crops in `elevated` zone | `missing_fall_harness` | Person in elevated zone without harness strap class |
| 23 | `machine-exclusion-zone` | `worker-safety-ppe` | Geometry Rule + Pose | 1 | `manufacturing` | Hand/person keypoints + zone | `machine_zone_breach` | Keypoint inside active machine guard polygon |
| 24 | `ergonomic-heavy-lift-posture` | `worker-safety-ppe` | Pose (`yolo11n-pose`) | 2 | `warehousing-logistics`, `manufacturing` | Person pose sequence (3s) | `unsafe_lift_posture` | Torso flexion >45 deg while holding box class |
| 25 | `vlm-ppe-exception-reviewer` | `worker-safety-ppe` | VLM (`qwen2.5-vl-7b`) | 2 | `manufacturing`, `warehousing-logistics`, `construction` | Clip on PPE violation | `ppe_violation_confirmed` | Verifies whether person is inside marked walkway/escort |
| 26 | `lone-worker-immobility` | `worker-safety-ppe` | Tracker+Pose | 1 | `manufacturing`, `warehousing-logistics` | Single person track | `worker_immobile` | Single occupant stationary in non-desk area >300s |
| 27 | `forklift-seatbelt-beacon` | `vehicle-fleet-traffic` | Detector+Classifier | 2 | `warehousing-logistics`, `manufacturing` | Forklift crop | `forklift_beacon_off` | Moving forklift without active strobe/headlight |
| 28 | `vehicle-speeding-homography` | `vehicle-fleet-traffic` | Tracker + Homography Rule | 1 | `warehousing-logistics`, `transportation`, `construction` | Vehicle tracks + `homography_matrix` | `speeding_vehicle` | Speed > zone limit (`km/h`) over 2s window |
| 29 | `dock-bay-occupancy` | `vehicle-fleet-traffic` | Detector+Zone Rule | 1 | `warehousing-logistics`, `transportation` | Trailer/truck tracks in `dock` | `dock_occupied`, `dock_vacated` | Periodic 0.5 FPS in dock zones |
| 30 | `pedestrian-walkway-deviation` | `vehicle-fleet-traffic` | Geometry Rule | 1 | `warehousing-logistics`, `manufacturing` | Person tracks + walkway polygons | `walkway_deviation` | Person outside marked pedestrian lane in forklift aisle |
| 31 | `vehicle-collision-detector` | `vehicle-fleet-traffic` | Tracker+Action | 1 | `transportation`, `warehousing-logistics` | Vehicle tracks | `vehicle_collision` | Sudden deceleration + overlapping bboxes |
| 32 | `wrong-way-aisle-driver` | `vehicle-fleet-traffic` | Tracker Vector Rule | 1 | `warehousing-logistics`, `transportation` | Vehicle velocity vector + lane dir | `wrong_way_vehicle` | Dot product < -0.7 vs configured lane vector >2s |
| 33 | `crowd-density-estimator` | `crowd-behavior-public` | Detector/Density (`yolo11n`) | 1 | `retail`, `transportation`, `healthcare` | Person count / zone area | `crowd_density_high` | Periodic 0.5 FPS; triggers if density > threshold |
| 34 | `aggression-fight-posture` | `crowd-behavior-public` | Action/Pose (`videomae` / pose) | 2 | `retail`, `transportation`, `banking-finance` | Multi-person proximity clip | `physical_altercation` | Triggered when >=2 person tracks overlap rapidly |
| 35 | `slip-fall-hazard` | `crowd-behavior-public` | Pose + Spill Join | 1 | `retail`, `healthcare`, `transportation` | Person fall + floor zone | `slip_fall` | Combines `person-fall-posture` + walkway/wet zone |
| 36 | `queue-length-wait-timer` | `crowd-behavior-public` | Tracker+Zone Rule | 1 | `retail`, `banking-finance`, `transportation` | Person tracks in `queue` zone | `queue_sla_breach` | Count > N or avg dwell > `max_wait_sec` |
| 37 | `conveyor-jam-stagnation` | `operations-process-quality` | Optical Flow + Object Track | 1 | `warehousing-logistics`, `manufacturing` | Conveyor zone ROI | `conveyor_jam` | Motion stops in active conveyor while items accumulate |
| 38 | `line-stoppage-monitor` | `operations-process-quality` | Tier 0 Flow + Classifier | 1 | `manufacturing` | Production line ROI | `production_line_stopped` | Zero belt/robot motion during active shift >60s |
| 39 | `machine-guard-open` | `operations-process-quality` | Classifier/VLM | 2 | `manufacturing` | Machine ROI crop | `machine_guard_open` | Triggered on person proximity to machine |
| 40 | `package-count-throughput` | `operations-process-quality` | Detector+LineCross (`yolo11n`) | 1 | `warehousing-logistics`, `manufacturing` | Box/parcel tracks + virtual line | `throughput_count` | Line-crossing counter emitted every 60s |
| 41 | `vlm-equipment-anomaly` | `operations-process-quality` | VLM (`qwen2.5-vl-7b`) | 2 | `manufacturing`, `construction` | Triggered/hourly ROI clip | `equipment_anomaly` | Compares current state vs baseline equipment prompt |
| 42 | `pallet-stack-overhang` | `asset-inventory-logistics` | Detector+Geometry | 1 | `warehousing-logistics` | Pallet/rack bboxes | `unstable_pallet_stack` | Pallet tilt or overhang >15% outside rack beam |
| 43 | `aisle-obstruction-pallet` | `asset-inventory-logistics` | Detector+Dwell | 1 | `warehousing-logistics`, `manufacturing` | Static box/pallet in `aisle` | `aisle_blocked` | Stationary pallet in vehicle lane >120s |
| 44 | `loading-verification-vlm` | `asset-inventory-logistics` | VLM (`qwen2.5-vl-7b`) | 2 | `warehousing-logistics`, `transportation` | Dock interior clip | `load_completeness_report` | Triggered when trailer door closes or dock vacates |
| 45 | `tool-left-behind-zone` | `asset-inventory-logistics` | Detector+Dwell | 1 | `manufacturing`, `construction` | Tool/equipment bbox after worker leaves | `unattended_tool` | Object remains in maintenance zone 5m after worker exit |
| 46 | `ocr-digital-meter-reader` | `gauges-meters-ocr` | OCR (`paddleocr`) | 2 | `manufacturing`, `warehousing-logistics` | Meter ROI crop | `meter_reading` | Periodic (60s) or on operator inspection |
| 47 | `analog-gauge-needle-reader` | `gauges-meters-ocr` | Keypoint+Geometry (`cv-gauge`) | 2 | `manufacturing`, `construction` | Dial ROI crop | `gauge_reading` | Periodic (60s); alerts if needle in red arc |
| 48 | `container-id-iso-ocr` | `gauges-meters-ocr` | OCR (`paddleocr`) | 2 | `transportation`, `warehousing-logistics` | Container crop | `container_id_read` | Triggered on container arrival in gate/yard |
| 49 | `hazmat-placard-detector` | `gauges-meters-ocr` | Classifier+OCR | 2 | `warehousing-logistics`, `transportation` | Truck/drum crop | `hazmat_placard_detected` | Triggered on vehicle/pallet entering dock |
| 50 | `bed-exit-monitor` | `healthcare-patient-care` | Pose+Zone (`yolo11n-pose`) | 1 | `healthcare` | Patient pose + `bed` zone | `unassisted_bed_exit` | Torso leaves bed polygon without second person track |
| 51 | `wheelchair-assist-needed` | `healthcare-patient-care` | Detector+Dwell | 1 | `healthcare`, `transportation` | Wheelchair + person tracks | `wheelchair_wait` | Stationary wheelchair in corridor/entrance >180s |
| 52 | `vlm-care-context-verifier` | `healthcare-patient-care` | VLM (`qwen2.5-vl-7b`) | 2 | `healthcare` | Privacy-masked clip | `care_alert_verified` | Verifies fall vs normal sitting/staff present |
| 53 | `sanitation-station-usage` | `healthcare-patient-care` | Action/Zone Rule | 1 | `healthcare`, `manufacturing` | Hand/person dwell at dispenser | `sanitation_event` | Track pauses >=2s at marked sanitizer zone |
| 54 | `shelf-stockout-detector` | `retail-banking-environment` | Detector/VLM | 2 | `retail` | Periodic aisle frames (15m) | `shelf_low_stock` | Low-FPS periodic scan when aisle unoccupied |
| 55 | `pos-cash-drawer-anomaly` | `retail-banking-environment` | Zone+State Rule | 1 | `retail`, `banking-finance` | Drawer open state + person count | `unattended_open_drawer` | Drawer open >30s with 0 staff tracks behind counter |
| 56 | `atm-tampering-dwell` | `retail-banking-environment` | Pose+Dwell | 1 | `banking-finance`, `retail` | Person hands/dwell at ATM ROI | `atm_tamper_risk` | Dwell >240s or crouched posture at card-reader bezel |
| 57 | `armored-escort-verification` | `retail-banking-environment` | Detector+Rule | 1 | `banking-finance` | Person+vehicle tracks at vault/curb | `cash_transit_window` | Tracks arrival/departure during scheduled pickup |
| 58 | `delivery-handover-tracker` | `retail-banking-environment` | Interaction Rule | 1 | `retail`, `warehousing-logistics` | Person+package+counter tracks | `package_handover` | Package transfers between courier and staff tracks |
| 59 | `cross-camera-reid-linker` | `perimeter-access-security` | Re-ID (`osnet-x0-25`) | 2 | `*` (Opt-in sites ONLY) | Cropped person/vehicle embeddings | `reid_match_candidate` | Disabled by default; runs only if `site.reid_opt_in=true` |
| 60 | `periodic-shift-summarizer` | `operations-process-quality` | VLM (`qwen2.5-vl-7b`) | 2 | `*` (Universal) | Keyframes + event digest | `shift_summary` | Scheduled every 15m / 1h / shift end |

---

## 4. Remaining ~140 Agents Outline (By Category, Post-Phase 3 Backlog)

Each category reaches ~20 agents using the exact same declarative schema:
1. **`fire-hazard-emergency` (+14)**: thermal-hotspot-ir, electrical-arc-flash, sprinkler-activation, extinguisher-missing, flammable-drum-ungrounded, smoke-hood-obstructed, kitchen-grease-flare, battery-thermal-runaway, crane-overload-sway, scaffold-collapse, water-ingress-flood, emergency-light-failure, evacuation-muster-count, ambulance-arrival-gate.
2. **`perimeter-access-security` (+13)**: propped-door-open, vehicle-gate-ramming, roof-hatch-access, camera-tampering-occlusion, camera-defocus-blur, badge-swipe-mismatch, unattended-reception-desk, night-flashlight-sweep, loading-door-left-open, restricted-server-room-entry, drone-low-altitude-sighting, perimeter-cut-wire, duplicate-entry-anomalies.
3. **`worker-safety-ppe` (+13)**: ear-protection-zone, respirator-mask-check, hi-vis-night-shift, welding-curtain-missing, overhead-crane-underload, ladder-three-point-contact, ladder-unfooted-angle, confined-space-attendant, chemical-eyewash-activation, repetitive-strain-posture, hot-surface-proximity, trench-shoring-check, lone-worker-check-in.
4. **`vehicle-fleet-traffic` (+12)**: blind-spot-corner-approach, trailer-wheel-chock-check, dock-leveler-misaligned, idle-engine-dwell, truck-overheight-clearance, forklift-load-obstruction, forklift-raised-mast-travel, pedestrian-gate-crosswalk, parking-fire-lane-block, loading-ramp-slip, yard-spotter-coupling, bicycle-micromobility-lane.
5. **`crowd-behavior-public` (+15)**: counter-flow-bottleneck, escalator-fall-stop, platform-edge-line-cross, turnstile-jump, group-congregation-zone, sudden-crowd-scatter, sitting-on-walkway-floor, wheelchair-fall-corridor, stroller-unattended, aggressive-gesture-posture (arms/lunge kinematics, no emotion), public-restroom-queue, entry-exit-footfall-count, bottleneck-heat-dwell, emergency-lane-crowd-block, flash-mob-surge.
6. **`operations-process-quality` (+15)**: label-missing-on-box, open-flap-carton, robotic-cell-cycle-time, forklift-battery-swap-bay, cleanroom-gowning-airlock, weld-spatter-consistency, paint-booth-overspray, pallet-wrap-integrity, sorter-divert-jam, barcode-orientation-check, spill-cleanup-verification, cold-storage-frost-buildup, door-seal-gap-check, waste-bin-overflow, shift-handover-station-active.
7. **`asset-inventory-logistics` (+16)**: empty-staging-lane, rack-impact-detection, high-value-cage-inventory, forklift-pallet-drop, gas-cylinder-unchained, drum-cap-open, damaged-carton-crush, return-staging-accumulation, cold-chain-pallet-dwell, crane-hook-parked, fleet-charger-occupancy, yard-trailer-seal-check, kitting-bin-empty, staging-zone-capacity, equipment-unauthorized-move, tool-crib-checkout.
8. **`gauges-meters-ocr` (+16)**: pressure-manometer-ocr, flowmeter-rotameter-level, thermostat-hvac-display, scale-weight-led-ocr, forklift-mast-id-ocr, hazardous-lot-code-ocr, vessel-sight-glass-level, status-led-tower-color (red/amber/green), breaker-panel-switch-state, valve-handle-open-closed, safety-signage-occluded, railcar-reporting-mark-ocr, pallet-barcode-presence, expiry-date-stamp-ocr, electrical-meter-kwh-ocr, tank-level-indicator.
9. **`healthcare-patient-care` (+16)**: iv-pole-entanglement-risk, stretcher-corridor-congestion, visitor-after-hours-ward, isolation-room-ppe-donning, pharmacy-vault-door-open, medical-cart-unattended, patient-wandering-exit-door, nurse-rounding-cadence, floor-cord-trip-hazard, oxygen-tank-unsecured, ambulance-bay-clear, linen-bin-overflow, wait-room-distress-slump (posture slump), imaging-room-door-interlock, sharps-container-overflow, mobility-aid-left-away.
10. **`retail-banking-environment` (+15)**: fitting-room-dwell-count, high-value-display-tamper, cart-exit-without-pos, spill-produce-aisle, freezer-door-ajar, loading-backdoor-prop, safe-room-two-person-rule, teller-counter-partition-breach, check-deposit-box-tamper, vestibule-overnight-occupancy, shopping-cart-lot-cluster, promo-endcap-compliance, curbside-pickup-wait, cleaning-crew-verification, store-opening-closing-sweep.
