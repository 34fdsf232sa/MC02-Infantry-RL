# MC02-DS5-Remote — Design System Audit ("MATRIX // VOID" v3.0)

Source: `ui_redesign/mc02_ds5_remote_ref/android_app/app/src/main/java/com/mc02/balance/ui/` (Jetpack Compose).
Audited files: `theme/{Color,Shape,Type,Theme}.kt`, `components/{Panel,StatusBlock,MatrixGrid,InstrumentPrimitives,Keys,PixelGlyphs,SafetyTopBar}.kt`, `canvas/{ScopeGraticule,DwtBudgetGauge,AttitudeIndicator,Pose3dScene}.kt`, `screens/RlConsoleScreen.kt`, `shell/{AdaptiveScaffold,IndexedDock}.kt`, `README.md`. No screenshots ship in the repo — everything below is read from code.

## 1. Philosophy (read from code comments)
Three strictly separated layers, each named after a reference "Pin" the author used:
| Layer | Role | Implementation |
|---|---|---|
| **Void / Paper surface** (Pin 1) | Telemetry data sits on pure black (or white in sunlight mode). No gradients, no shadows. | `bg = #000000`, `surface = #000000` |
| **Exposed 1px matrix** (Pin 3) | Structure is drawn, not implied: hairline grid lines, 1 physical px (`hairlineDp()`). | `matrixLine #262626`, `matrixStrong #4D4D4D`, `matrixFaint #141414` |
| **Solid semantic blocks** (Pin 2) | Navigation + safety state are flat, saturated, knockout-ink blocks — readable at ≥12:1 in sunlight. | cobalt / lime / mint / amber / danger fills with **#000 ink** |

Hard rules: **0px radius everywhere** (`CutCornerShape(0.dp)` for every Material shape slot) — the *only* circle in the entire app is the ISO-13850 E-STOP actuator. No ripple (replaced by instant press-invert). Motion is reserved for data (heartbeat strip marching per received frame; freezes when stale > 500 ms).

## 2. Color tokens — VOID (dark) palette
| Token | Hex | Use |
|---|---|---|
| bg / surface | `#000000` | canvas |
| surfaceRaised | `#0D0D0D` | cells, keys, rows |
| matrixFaint | `#141414` | 8dp background grid in viewports |
| matrixLine | `#262626` | hairline borders, dividers |
| matrixStrong | `#4D4D4D` | fiducials, major ticks, zero datum |
| ink / ink2 / ink3 | `#FFFFFF` / `#B6B6B6` / `#7A7A7A` | value / label / tag |
| knockout / onKnockout | `#DEDDDF` / `#000000` | inverted LOCKED block, ACK strip |
| **cobalt** | `#0102FD` | primary block fill: index badges, selected keys, ADI sky |
| cobaltInk | `#6B76FF` | cobalt as *text/line* on black (legible) |
| **lime** | `#45FE01` | active top-bar on selected key, pixel numerals on cobalt |
| **mint** | `#01FC8C` | OK / ACTIVE / PASS, nominal fill |
| **amber** | `#FFB000` | ARMED / WAIT / caution, reference notch |
| **danger** | `#FF2B2B` | FAULT / FAIL |
| estopPlate | `#FFD400` | E-STOP square plate |
| magenta | `#FD41B3` | BLE link, FROZEN scope |
| violet | `#9104C5` | tertiary |
| trace1..4 | `#FFD400` `#01FC8C` `#FD41B3` `#6B76FF` | 4-channel scope traces (colourblind-safe + dash patterns) |
| cad1..5 | `#FFFFFF` `#01FC8C` `#B57BFF` `#FFB000` `#6B76FF` | wireframe layers |
| Tinted surfaces | Danger `#2B0505`, Amber `#291D00`, Mint `#032917`, Cyan `#070B3A`, Violet `#1D0229` | state wash behind blocks |

PAPER (sunlight) palette mirrors this: bg `#DEDDDF`, surface `#FFFFFF`, matrixLine `#B6B6B6`, matrixStrong `#000`, ink `#000/#3A3A3A/#5E5E5E`, mintInk `#00894A`, amberInk `#9A6400`, danger `#E00000`.

## 3. Geometry & spacing (`Mc02Dimens`)
`Unit 4dp · Module 8dp · Row 24dp · ContentInset 12dp · PanelGap 16dp · MinTouch 48dp · PrimaryKey 56dp · StrokeStrong 1dp · ActiveBar 3dp · TickStrip 4dp · Fiducial 4dp` — a strict 4/8 grid. All radii = 0.

## 4. Typography (`Type.kt`)
Two families, hard-split by role:
- **JetBrains Mono** (bundled TTF, `tnum`) for every number, protocol tag, index.
  `telemetryHero 32/36 Bold −0.5` · `telemetryLarge 20/24 Bold` · `metricValue 16/20 Bold −0.2` · `metricCompact 12/15 Bold` · `codeTag 11/14 Regular +0.4` · `microLabel 10/13 Regular +0.8`.
- **System sans (Noto Sans CJK SC)** for Chinese titles/prose: `titleModule 17/22 Bold` · `titlePanel 14/19 Bold` · `labelUi 12/16 SemiBold` · `bodyUi 13/18`.
- Rule: *always* put CJK label and tabular number in separate text nodes (no baseline wobble at 50 Hz).
- Tag grammar: `RL POLICY // TORQUE // DWT`, `500HZ // 2000µS BUDGET`, `STM32H723 // 0x09` — double-slash separated protocol tags, ink3.

## 5. Component inventory (what we borrow)
| Component | Anatomy | Borrow for RL HUD |
|---|---|---|
| `Panel` + `PanelHeader` | hairline top/bottom · 34dp header · **20×18 cobalt index badge with 2-digit mono index** · sans title · right-aligned mono tag (ink3) · optional slanted **accent shard** (28 % alpha parallelogram, 28dp + 12dp slant) at header right | Every dashboard module |
| `StatusBlock` | solid fill, black mono 10.5sp, 6×3 padding, optional 5dp square dot, optional 45° hazard stripes | LIVE / STALE / SIM / FAULT chips |
| `MachineStateBlock` | LOCKED (knockout) · ARMED (amber) · SOFT (mint striped) · ACTIVE (mint) · FAULT (danger) | Training state: WARMUP / TRAINING / EVAL / STALE |
| `LinkStatusBlock` | `UDP 50Hz` mint+dot · STALE amber striped · OFFLINE outline | `JSON 9Hz` stream link chip |
| `MatrixCell` | micro label left + unit right on top row, bold tabular value below, 8×6 padding | KPI cells in top matrix |
| `exposedMatrix` | single-pass N×M 1px grid over a container | Terrain pass-rate matrix, KPI strip |
| `hazardStripes` | 45° stripes, 4dp | stale / push-disturbance banner |
| `HeartbeatTickStrip` | 4dp alternating teeth, advances 1 tick per received frame, freezes grey when stale | Under top bar, driven by `frames[].seq` |
| `CalibrationTicks` | 4dp ruler, active segment cobalt | Session timer / progress ruler |
| `InstrumentViewport` | 8dp faint grid bg · 1dp frame · **4×4 solid corner fiducials** | 3D CAD viewport + MuJoCo iframe frames |
| `BidirectionalGauge` | 10dp bar, centre ink datum 2dp, quarter ticks, striped tolerance band, amber when out-of-band | 6-actuator torque bars (±26 / ±4.2 N·m) |
| `SegmentedKeyChip` | unselected raised/ink2; selected **solid cobalt + white text + 3dp lime top bar** | View mode (dual/native/cad) + camera chips |
| `HairlineFader` | recessed track, cobalt fill, graduations, amber reference notch, 12×26 ink cap | DR-scale indicator (read-only) |
| `DwtBudgetGauge` | **20-block pixel meter**, <25 % fill, 25–60 % amber, ≥60 % danger, amber peak-hold line | GPU util / VRAM meters |
| `ScopeGraticule` | Tek 1-2-5 autoscale, dashed traces, `matrixStrong` zero datum, **3dp solid NOW square**, FROZEN magenta block, tap cursor with knockout card | Training curves |
| `PixelGlyphs` | 5×7 dot-matrix numerals, 5×5 asterisk beacon, 8-segment stepped spinner, 3-col pixel arrow | Hero numerals (eval %), loading spinner |
| `SafetyTopBar` | 8-col × 48dp matrix, brand / link / counter / state / loop / torque, heartbeat strip, conditional 36dp red fault strip | Dashboard top bar |
| `IndexedDock` | pixel-numeral indices, active cell cobalt w/ lime numerals | (not needed; single screen) |
| `AttitudeIndicator` | **solid cobalt sky**, black ground, 5°/div ladder, lime sky pointer, amber reticle → red on tilt alarm | Pitch/roll ADI widget |
| `SelectorPad` | 62 % title/desc + 38 % solid band with spec tag & badge value | Terrain zone cards |
| `ChecklistRow` | 8dp status square · label · mono detail · PASS/WAIT/FAIL block | Terrain pass/fail rows |

## 6. What makes it distinctive (keep) vs. what to adapt
Keep: pure-black void, 1px exposed matrix, 0px geometry, cobalt-as-block / cobaltInk-as-line split, mint/amber/danger semantic triad with black ink, dot-matrix numerals, fiducials, `//` tag grammar, heartbeat strip that tells truth about data freshness.
Adapt for a desktop RL dashboard: phone 48dp touch rows shrink to 28–32px desktop rows; the E-STOP circle is irrelevant (no actuator) — we keep the "one circle only" rule by having **zero** circles; 50 Hz telemetry becomes ~9 Hz `live_stream.json` polling — heartbeat strip ticks per new `seq`.
