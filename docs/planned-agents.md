# Planned VLM-Dependent Domain Agents (Deferred from Active Specs in v0.6.0)

In Argus v0.6.0, VLM providers, prompts, endpoints, and runtime flags were removed completely so the local-only CPU pipeline relies solely on verified ONNX object/pose detection, ByteTrack-style Kalman tracking, SigLIP zero-shot classification/crop relabeling, and geometric/kinematic relationship building.

The following **16** `needs_vlm` domain-agent definitions were moved out of `platform/registry/domain_agents/*.yaml` so active registry specs contain only deterministic real-detector/tracker/geometry agents (`real`) and future custom-weight agents (`needs_custom_model` / `planned`).

| ID | Domain(s) | Sub-types | Outputs (metrics) | Origin File |
| :--- | :--- | :--- | :--- | :--- |
| `banking-atm-tampering-vlm` | `banking_atm` | `*` | `vlm_atm_notes` | `banking_atm.yaml` |
| `construction-crane-swing-vlm` | `construction_site` | `*` | `vlm_construction_notes` | `construction_site.yaml` |
| `education-classroom-presentation-vlm` | `education_campus` | `*` | `vlm_campus_notes` | `education_campus.yaml` |
| `general-vlm-scene-narrative` | `general` | `*` | `vlm_narrative` | `general.yaml` |
| `home-visitor-context-vlm` | `home_residential` | `*` | `vlm_home_notes` | `home_residential.yaml` |
| `hospital-clinical-equipment-vlm` | `hospital_healthcare` | `*` | `clinical_room_layout` | `hospital_healthcare.yaml` |
| `hospitality-service-bottleneck-vlm` | `hospitality` | `*` | `vlm_hospitality_notes` | `hospitality.yaml` |
| `manufacturing-machine-state-vlm` | `manufacturing_industrial` | `*` | `vlm_machine_notes` | `manufacturing_industrial.yaml` |
| `office-meeting-occupancy-vlm` | `office_corporate` | `*` | `vlm_office_notes` | `office_corporate.yaml` |
| `parking-stall-violation-vlm` | `parking_lot` | `*` | `vlm_parking_notes` | `parking_lot.yaml` |
| `perimeter-fence-breach-vlm` | `perimeter_infrastructure` | `*` | `vlm_perimeter_notes` | `perimeter_infrastructure.yaml` |
| `transit-crowd-bottleneck-vlm` | `public_transport` | `*` | `vlm_transit_notes` | `public_transport.yaml` |
| `retail-pos-activity-vlm` | `retail_store` | `*` | `vlm_retail_summary` | `retail_store.yaml` |
| `sports-referee-action-vlm` | `sports` | `*` | `vlm_play_notes` | `sports.yaml` |
| `traffic-lane-violation-vlm` | `traffic_road` | `*` | `vlm_traffic_context` | `traffic_road.yaml` |
| `warehouse-pallet-inventory-vlm` | `warehouse_logistics` | `*` | `vlm_warehouse_notes` | `warehouse_logistics.yaml` |

## Full Declarative Specifications Preserved for Reference

### `banking-atm-tampering-vlm` (banking_atm.yaml)

```yaml
id: banking-atm-tampering-vlm
name: ATM Enclosure Context VLM
description: Inspects terminal surroundings and enclosure activity visually via active
  VLM.
domains:
- banking_atm
sub_types:
- '*'
requires:
  detector_classes: []
  pose: false
  tracker: true
  geometry: true
  vlm: true
  custom_model: null
outputs:
  node_attributes: []
  edge_types: []
  metrics:
  - vlm_atm_notes
maturity: needs_vlm
license: VLM-Provider
basis_template: semantic:vlm_kiosk_frame
guardrails:
  anonymous_tracks_only: true
  prohibited_trait_attestation: true
```

### `construction-crane-swing-vlm` (construction_site.yaml)

```yaml
id: construction-crane-swing-vlm
name: Crane & Excavation VLM
description: Describes heavy machinery/scaffolding activity via active VLM.
domains:
- construction_site
sub_types:
- '*'
requires:
  detector_classes: []
  pose: false
  tracker: true
  geometry: true
  vlm: true
  custom_model: null
outputs:
  node_attributes: []
  edge_types: []
  metrics:
  - vlm_construction_notes
maturity: needs_vlm
license: VLM-Provider
basis_template: semantic:vlm_site_scene
guardrails:
  anonymous_tracks_only: true
  prohibited_trait_attestation: true
```

### `education-classroom-presentation-vlm` (education_campus.yaml)

```yaml
id: education-classroom-presentation-vlm
name: Classroom Activity Context VLM
description: Describes room layout and whiteboard setup via active VLM.
domains:
- education_campus
sub_types:
- '*'
requires:
  detector_classes: []
  pose: false
  tracker: true
  geometry: true
  vlm: true
  custom_model: null
outputs:
  node_attributes: []
  edge_types: []
  metrics:
  - vlm_campus_notes
maturity: needs_vlm
license: VLM-Provider
basis_template: semantic:vlm_classroom_frame
guardrails:
  anonymous_tracks_only: true
  prohibited_trait_attestation: true
```

### `general-vlm-scene-narrative` (general.yaml)

```yaml
id: general-vlm-scene-narrative
name: VLM Scene Narrative
description: Generates natural-language scene synthesis when a real VLM is active.
domains:
- general
sub_types:
- '*'
requires:
  detector_classes: []
  pose: false
  tracker: false
  geometry: false
  vlm: true
  custom_model: null
outputs:
  node_attributes: []
  edge_types: []
  metrics:
  - vlm_narrative
maturity: needs_vlm
license: VLM-Provider
basis_template: semantic:vlm_keyframe_inference
guardrails:
  anonymous_tracks_only: true
  prohibited_trait_attestation: true
```

### `home-visitor-context-vlm` (home_residential.yaml)

```yaml
id: home-visitor-context-vlm
name: Residential Context VLM
description: Generates plain-English doorway/yard context when real VLM is active.
domains:
- home_residential
sub_types:
- '*'
requires:
  detector_classes: []
  pose: false
  tracker: true
  geometry: true
  vlm: true
  custom_model: null
outputs:
  node_attributes: []
  edge_types: []
  metrics:
  - vlm_home_notes
maturity: needs_vlm
license: VLM-Provider
basis_template: semantic:vlm_residential_frame
guardrails:
  anonymous_tracks_only: true
  prohibited_trait_attestation: true
```

### `hospital-clinical-equipment-vlm` (hospital_healthcare.yaml)

```yaml
id: hospital-clinical-equipment-vlm
name: Clinical Scene VLM Summary
description: Adds high-level spatial layout description via an active vision-language
  model.
domains:
- hospital_healthcare
sub_types:
- '*'
requires:
  detector_classes: []
  pose: false
  tracker: true
  geometry: true
  vlm: true
  custom_model: null
outputs:
  node_attributes: []
  edge_types: []
  metrics:
  - clinical_room_layout
maturity: needs_vlm
license: VLM-Provider
basis_template: semantic:vlm_non_diagnostic_layout
guardrails:
  anonymous_tracks_only: true
  prohibited_trait_attestation: true
```

### `hospitality-service-bottleneck-vlm` (hospitality.yaml)

```yaml
id: hospitality-service-bottleneck-vlm
name: Service Floor Bottleneck VLM
description: Summarizes dining/lobby queue layout when real VLM is active.
domains:
- hospitality
sub_types:
- '*'
requires:
  detector_classes: []
  pose: false
  tracker: true
  geometry: true
  vlm: true
  custom_model: null
outputs:
  node_attributes: []
  edge_types: []
  metrics:
  - vlm_hospitality_notes
maturity: needs_vlm
license: VLM-Provider
basis_template: semantic:vlm_dining_scene
guardrails:
  anonymous_tracks_only: true
  prohibited_trait_attestation: true
```

### `manufacturing-machine-state-vlm` (manufacturing_industrial.yaml)

```yaml
id: manufacturing-machine-state-vlm
name: Machine Cell State VLM
description: Interprets equipment status lights and line obstructions via active VLM.
domains:
- manufacturing_industrial
sub_types:
- '*'
requires:
  detector_classes: []
  pose: false
  tracker: true
  geometry: true
  vlm: true
  custom_model: null
outputs:
  node_attributes: []
  edge_types: []
  metrics:
  - vlm_machine_notes
maturity: needs_vlm
license: VLM-Provider
basis_template: semantic:vlm_machine_crop
guardrails:
  anonymous_tracks_only: true
  prohibited_trait_attestation: true
```

### `office-meeting-occupancy-vlm` (office_corporate.yaml)

```yaml
id: office-meeting-occupancy-vlm
name: Workspace Context VLM
description: Describes room usage (whiteboard/desk arrangement) via active VLM.
domains:
- office_corporate
sub_types:
- '*'
requires:
  detector_classes: []
  pose: false
  tracker: true
  geometry: true
  vlm: true
  custom_model: null
outputs:
  node_attributes: []
  edge_types: []
  metrics:
  - vlm_office_notes
maturity: needs_vlm
license: VLM-Provider
basis_template: semantic:vlm_workspace_frame
guardrails:
  anonymous_tracks_only: true
  prohibited_trait_attestation: true
```

### `parking-stall-violation-vlm` (parking_lot.yaml)

```yaml
id: parking-stall-violation-vlm
name: Stall Alignment Context VLM
description: Assesses painted bay alignment via active VLM.
domains:
- parking_lot
sub_types:
- '*'
requires:
  detector_classes: []
  pose: false
  tracker: true
  geometry: true
  vlm: true
  custom_model: null
outputs:
  node_attributes: []
  edge_types: []
  metrics:
  - vlm_parking_notes
maturity: needs_vlm
license: VLM-Provider
basis_template: semantic:vlm_parking_lot
guardrails:
  anonymous_tracks_only: true
  prohibited_trait_attestation: true
```

### `perimeter-fence-breach-vlm` (perimeter_infrastructure.yaml)

```yaml
id: perimeter-fence-breach-vlm
name: Perimeter Context VLM
description: Provides boundary condition summary via active VLM.
domains:
- perimeter_infrastructure
sub_types:
- '*'
requires:
  detector_classes: []
  pose: false
  tracker: true
  geometry: true
  vlm: true
  custom_model: null
outputs:
  node_attributes: []
  edge_types: []
  metrics:
  - vlm_perimeter_notes
maturity: needs_vlm
license: VLM-Provider
basis_template: semantic:vlm_perimeter_frame
guardrails:
  anonymous_tracks_only: true
  prohibited_trait_attestation: true
```

### `transit-crowd-bottleneck-vlm` (public_transport.yaml)

```yaml
id: transit-crowd-bottleneck-vlm
name: Terminal Crowd Context VLM
description: Describes terminal gate bottlenecks via active VLM.
domains:
- public_transport
sub_types:
- '*'
requires:
  detector_classes: []
  pose: false
  tracker: true
  geometry: true
  vlm: true
  custom_model: null
outputs:
  node_attributes: []
  edge_types: []
  metrics:
  - vlm_transit_notes
maturity: needs_vlm
license: VLM-Provider
basis_template: semantic:vlm_terminal_scene
guardrails:
  anonymous_tracks_only: true
  prohibited_trait_attestation: true
```

### `retail-pos-activity-vlm` (retail_store.yaml)

```yaml
id: retail-pos-activity-vlm
name: Point-of-Sale Context VLM
description: Summarizes register/shelf replenishment scene context via active VLM.
domains:
- retail_store
sub_types:
- '*'
requires:
  detector_classes: []
  pose: false
  tracker: true
  geometry: true
  vlm: true
  custom_model: null
outputs:
  node_attributes: []
  edge_types: []
  metrics:
  - vlm_retail_summary
maturity: needs_vlm
license: VLM-Provider
basis_template: semantic:vlm_store_scene
guardrails:
  anonymous_tracks_only: true
  prohibited_trait_attestation: true
```

### `sports-referee-action-vlm` (sports.yaml)

```yaml
id: sports-referee-action-vlm
name: Referee Gesture & Play VLM
description: Describes referee signals and play phase using an active vision-language
  model.
domains:
- sports
sub_types:
- '*'
requires:
  detector_classes:
  - person
  pose: false
  tracker: true
  geometry: true
  vlm: true
  custom_model: null
outputs:
  node_attributes: []
  edge_types: []
  metrics:
  - vlm_play_notes
maturity: needs_vlm
license: VLM-Provider
basis_template: semantic:vlm_sports_frame
guardrails:
  anonymous_tracks_only: true
  prohibited_trait_attestation: true
```

### `traffic-lane-violation-vlm` (traffic_road.yaml)

```yaml
id: traffic-lane-violation-vlm
name: Intersection Context VLM
description: Summarizes road lane geometry and traffic congestion context with active
  VLM.
domains:
- traffic_road
sub_types:
- '*'
requires:
  detector_classes: []
  pose: false
  tracker: true
  geometry: true
  vlm: true
  custom_model: null
outputs:
  node_attributes: []
  edge_types: []
  metrics:
  - vlm_traffic_context
maturity: needs_vlm
license: VLM-Provider
basis_template: semantic:vlm_road_layout
guardrails:
  anonymous_tracks_only: true
  prohibited_trait_attestation: true
```

### `warehouse-pallet-inventory-vlm` (warehouse_logistics.yaml)

```yaml
id: warehouse-pallet-inventory-vlm
name: Pallet & Carton Context VLM
description: Describes pallet stacking and loading bay status via active VLM.
domains:
- warehouse_logistics
sub_types:
- '*'
requires:
  detector_classes: []
  pose: false
  tracker: true
  geometry: true
  vlm: true
  custom_model: null
outputs:
  node_attributes: []
  edge_types: []
  metrics:
  - vlm_warehouse_notes
maturity: needs_vlm
license: VLM-Provider
basis_template: semantic:vlm_bay_scene
guardrails:
  anonymous_tracks_only: true
  prohibited_trait_attestation: true
```
