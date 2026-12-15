# RoboDeliver V2 — model handoff (AI-assisted reference)

Fictional data for team review; not a finished submission or a real hospital safety system.
Namespace: `http://example.org/hospital#`

## Graph counts

- 6 classes; 8 relations; 1 robot; 12 zones; 20 tasks.
- 30 schema triples; 140 stated instance triples; 170 total triples.

## Predicate contract

| Predicate | Domain | Range | World assumption | Reason |
|---|---|---|---|---|
| `locatedIn` | Robot | Zone | OWA | Robot position can be missing or stale. |
| `hasCapability` | Robot | Capability | OWA | Unrecorded capabilities are not established. |
| `requiresCapability` | DeliveryTask | Capability | CWA | The simulated task register records all required capabilities; one per task. |
| `destination` | DeliveryTask | Zone | CWA | Each simulated task has exactly one recorded destination. |
| `restrictedIn` | Robot | Zone | OWA | An unlisted restriction does not establish access permission. |
| `adjacentTo` | Zone | Zone | CWA | The fictional floor plan is assumed complete for this snapshot. |
| `hasPriority` | DeliveryTask | Priority | CWA | Every task in the simulated register has one priority. |
| `hasHumanStatus` | Zone | HumanPresenceStatus | OWA | Missing sensor readings mean unknown presence, never clear. |

## Integration notes

- Load `kb.ttl` with RDFLib in the combined notebook; keep inferred conclusions separate.
- `adjacentTo` explicitly contains both directions. It is not a reachability or permission relation.
- Priorities are `Urgent`, `Normal`, `Low`; the team defines how to order deliveries.
- `hasHumanStatus` uses `Present` or `Clear`. A null JSON reading has no RDF status triple. Clear only means no detection in this simulated snapshot.
- A matching capability is not clearance. Unknown restrictions are not permission under OWA; agree an explicit access policy before deriving eligibility.
- Replace old sensor-status triples if integrating a fresh snapshot; never merge contradictory snapshots as if simultaneous.
- No actual patient data, live sensor or hardware, route optimization, scheduling rules, proof traces or labelled query tests are included.

## Scenario coverage to review

| Task | Required capability | Destination | Priority | Explicit restriction | Sensor reading |
|---|---|---|---|---|---|
| Task01 | MedicineDelivery | Pharmacy | Normal | Not recorded | Clear |
| Task02 | MedicineDelivery | ICU | Urgent | Yes | Clear |
| Task03 | SampleDelivery | Laboratory | Normal | Not recorded | Unknown |
| Task04 | EquipmentDelivery | GeneralWard | Normal | Not recorded | Present |
| Task05 | SampleDelivery | Pharmacy | Low | Not recorded | Clear |
| Task06 | MedicineDelivery | EmergencyRoom | Urgent | Not recorded | Clear |
| Task07 | EquipmentDelivery | OperatingRoom | Urgent | Yes | Clear |
| Task08 | EquipmentDelivery | Storage | Low | Not recorded | Clear |
| Task09 | MedicineDelivery | GeneralWard | Urgent | Not recorded | Present |
| Task10 | SampleDelivery | Laboratory | Urgent | Not recorded | Unknown |
| Task11 | EquipmentDelivery | Reception | Normal | Not recorded | Present |
| Task12 | MedicineDelivery | Reception | Normal | Not recorded | Present |
| Task13 | EquipmentDelivery | EmergencyRoom | Urgent | Not recorded | Clear |
| Task14 | SampleDelivery | GeneralWard | Normal | Not recorded | Present |
| Task15 | EquipmentDelivery | Pharmacy | Low | Not recorded | Clear |
| Task16 | MedicineDelivery | Storage | Normal | Not recorded | Clear |
| Task17 | SampleDelivery | EmergencyRoom | Urgent | Not recorded | Clear |
| Task18 | EquipmentDelivery | ICU | Normal | Yes | Clear |
| Task19 | SampleDelivery | OperatingRoom | Normal | Yes | Clear |
| Task20 | MedicineDelivery | GeneralWard | Low | Not recorded | Present |

## AI usage log — complete before submission

Member: Lavish Mittal. Tool: ChatGPT. Record exact prompts (including the feedback screenshot and 'okay do it'), the code and sample data supplied, what you changed or rejected, and why. Do not present generated example data or explanations as solely your own work. The professor's brief permits guidance but prohibits copying AI solutions directly into assessed work.
