# A unified plan for ten minerals

**Status: proposed, and on hold. Step 0 is done; nothing else here is built.** The terrain
changed under this plan in December 2026, and several stand-ins below are no longer needed:

| Planned here | Now in the model |
|---|---|
| Step 0, belt widths in the scoring | Done: `plate_params` is a required argument, and the weights were re-tuned at n=785 |
| Old belts, belt-bounded cratons, past latitude (additions 1, 2) | `fossil.py`; fields `fossil_belt_dist_km`, `fossil_subduction`, `craton`, `paleolatitude_100myr_deg` |
| Ocean-side or collision belts (addition 3) | `subduction`, `overriding_plate` |
| Sediment fill as a rank (addition 5) | `sediment_m`, in metres |
| Inferred rock map (addition 6), limestone | `rock`; limestone is class 5, at 15% of land |
| Foreland band by distance | `foreland`, which also sinks the ground |
| Closed basins for nitrates | `salt_flat`: filled dry basins, 0.05 to 0.19% of land. Use it with the dry-climate rule |
| Bog iron from monthly rain | `wetland`, `wetness_index`, `soil` |

Still missing: back-arc stretching (addition 4) and `seafloor_copper` (addition 7). **Every
"measured" figure below comes from the old worlds. Re-run the prototype before building.**

Written 2026-12-13 against commit `b443bb6`,
and revised the same day after reading seven papers
([what changed](#what-the-seven-papers-changed)).
It covers copper, tin, iron, gold, silver, lead, mercury, flint, nitrates and coal. Copper,
iron and gold already ship; the other seven are new. It reopens the "copper, iron and gold"
decision in [mineral-distribution.md](mineral-distribution.md), which holds the research
behind the existing three and most of the coal and lead sources.

**Short answer**

- All ten can be given a field. None needs a change to the terrain, climate or plate stages,
  though the deepest gaps can only be truly fixed there.
- **The sim is pre-industrial** (your decision, 2026-12-13), so the shares reflect what hand
  miners could find and smelt, not modern tonnage. See
  [Pre-industrial shares](#pre-industrial-shares).
- The new rules need thirteen new deposit types, one each for iron and copper, and a set of new
  shared layers. All go in `terrain/minerals.py`, as a post-process on fields that worlds already save.
- **The biggest model gaps are reduced, not closed.** Eight additions give the minerals an invented
  past, old mountain belts and a rock map without touching the terrain. See
  [Reducing the biggest gaps](#reducing-the-biggest-gaps).
- The existing code has a defect to fix first: it scores every `continents` world with
  mountain belts a third of their real width. See [Step 0](#step-0-fix-the-belt-width).
- The weakest results will be flint, limestone-hosted lead, coal and nitrates. They depend on
  past seas and climates, which the model can now estimate but not know.

Labels used below: **sourced** (a paper says it), **measured** (run on saved worlds),
**estimated** (my arithmetic on a published table), **judgement** (my choice, no source),
**invented** (drawn from noise). A bare name such as *Lehmann* points to
[the papers read](#papers-read-in-full-or-searched).

---

## The idea: shared layers, then deposit types, then resources

Ten separate recipes would repeat each other. The geology reduces to a few questions about
each cell, and every mineral is a different combination of the answers.

| # | Shared layer | What it answers | Status |
|---|---|---|---|
| 1 | Boundary belts: `arc`, `axis`, `rift`, plus back-arc, foreland and fault bands | How far am I from which kind of plate edge? | First three exist; the rest are the same formula at another distance |
| 2 | Depth window: `shallow`, `mid`, `deep` | How much rock has been eroded off? | Exists |
| 3 | Ocean distance | Is this belt beside an ocean (Andes) or deep in a continent (Himalaya)? | **New.** Distance from the belt's boundary cell to oceanic crust |
| 4 | Cratons | Am I near old, thick crust? | Exists, invented |
| 5 | Limestone | Was this a shallow, clear sea? | **New.** Inferred; see below |
| 6 | Climate today | Wet, dry, warm? | Exists; bog iron also needs the monthly rain |
| 7 | River routing | What washed down from upstream? | Exists |

### The new limestone layer

Flint, limestone-hosted lead and some coal sit in rocks laid down when the sea was higher. The
model has no rock types and no sea-level history, so the layer is inferred: raise the sea over
today's land, keep what floods and is connected to the ocean, then drop ground that is being
uplifted, beside an active belt or near a big river's mud.

**How high to raise the sea is solved, not chosen.** Limestone covers
[15.2% of Earth's ice-free land](https://consensus.app/papers/details/w:f71f30d6-95a9-41d7-933c-cc6b9e86dbe9/?utm_source=claude_desktop)
(sourced), so the level is the one at which the layer's score, averaged over land, is 0.152.
Stage 1 already solves its sea level for a land target the same way. Measured on six worlds,
that level is 8 to 9 m and floods 18 to 20% of land. A fixed height in metres would not
carry over, because this world's relief is compressed.

**A warm-sea term uses the past latitude.** Limestone scores in full where the plate sat below 35°
100 million years ago, fading to 0.15 by 50°. With that term the solved level is 8 to 12 m and
floods 20 to 28% of land on the nine worlds.

**Today's temperature is not used.** The same source puts 28.2% of Earth's limestone in cold
climates and 8.6% in polar ones, because the plates have moved since it formed.

---

## Plan for each mineral

`slip` is the share of plate motion that runs along the boundary, `closing` and `opening` are
the rates across it, and distances are from the boundary at the production radius. "Share" is
how often the sim should pick that type in a pre-industrial world. All are judgements, except
tin's, which is sourced, and mercury's and silver's, which are estimated.

| Resource | Deposit type | Where it scores | Share |
|---|---|---|---|
| **Copper** | `supergene_copper`, `sediment_copper`, `porphyry`, `iocg` | As built, but arc types weaken in collisions and rift copper reads past latitude | 35 / 30 / 10 / 10 (now 20 / 23 / 40 / 17) |
| | **`seafloor_copper`** | Slivers of old sea floor along mountain-belt seams, such as Cyprus and Rio Tinto | 15 |
| **Gold** | `placer_gold`, `orogenic_gold`, `epithermal_ls`, `epithermal_hs` | As built, with old belts added to `orogenic_gold`; `porphyry` and `iocg` dropped | 50 / 30 / 12 / 8 (now 15 / 40 / 15 / 15, and 10 / 5) |
| **Iron** | **`bog_iron`** | Wet most months; nearly flat; cold to temperate, fading from 18 to 24 °C; not ice | 40 |
| | `enriched_iron`, `kiruna_iron`, `bif_iron`, `channel_iron` | As built, on the moved cratons | 35 / 10 / 10 / 5 (now 50 / 10 / 35 / 5) |
| **Tin** | **`tin_granite`** | Back-arc band, centred 4.6 km from the boundary, 3.1 km behind the arc; stronger far from the ocean and with more slip; mid depth. Present and old belts | 50 |
| | **`placer_tin`** | Rivers just below it, by the gold-placer routing with 0.3 of its reach (J) | 50; sourced, at least half of all tin mined |
| **Silver** | `epithermal_ls`, `epithermal_hs` | Existing types, split by stretching as well as sliding | 46 / 4 |
| | `vein_lead` | Silver from lead veins, replacements and skarns | 20 |
| | `tin_granite` | Tin-silver veins such as Potosí, in the same belt as tin | 10 |
| | `margin_lead`, `rift_lead`, `carbonate_lead` | Silver from the other lead types | 5 / 5 / 2 |
| | `sediment_copper` | Silver from copper ore; `porphyry` is left out | 4 |
| | `seafloor_copper` | Silver from sea-floor sulfides | 4 |
| **Lead** | **`margin_lead`** | Within about 2 km of a passive coast; near a craton edge; better at a past latitude where salts form; low uplift | 20 |
| | **`rift_lead`** | Rift at twice the copper width; near a craton edge; better at a past latitude where salts form | 15 |
| | **`carbonate_lead`** | Limestone layer × foreland band | 25 |
| | **`vein_lead`** | Outer arc, centred 2.3 km from the boundary; shallow and mid depth. Present and old belts | 40 |
| **Mercury** | **`hot_spring_mercury`** | Arc band favouring slip, or a rift at half strength; shallowest ground only (`shallow`²) | 40 |
| | **`silica_carbonate_mercury`** | Between the arc and the plate edge, where that edge is beside an ocean; plus sliding boundaries at a tenth of the strength; shallow | 60 |
| **Flint** | **`flint`** | Limestone layer, deeper half of the flood | 100 |
| **Nitrates** | **`nitrate`** | Rain under 15 mm/yr, full below 3; low uplift; 0.3 strength below 5 °C; not ice, lake or river | 100 |
| **Coal** | **`coal`** | In a wet belt at its past latitude; nearly flat; on the once-flooded coastal plain (0.6), in a foreland (1), in a rift (1) or on thick river sediment (0.5). Forelands of old belts count, at any slope | 100 |

### Pre-industrial shares

Modern output is dominated by huge, poor ore bodies that need explosives, steam and flotation.
Hand miners took ore that was rich, shallow and easy to smelt. I set the shares by that rule, with
this evidence for the direction of each change. **The exact numbers are judgements, except
silver's**, which come from a published table less the deposits that hand miners never worked.

| Resource | What changes | Evidence |
|---|---|---|
| Silver | Porphyry goes to zero; veins rise | Porphyry ore holds about 2 g/t silver and 0.5% copper (*Cox & Singer*). Before 1900, copper came from [high-grade veins](https://historytogo.utah.gov/copper-mining-oquirrh/); open-pit porphyry mining began about 1905 |
| | Lead veins outrank other lead | Most early silver was refined from lead, and galena typically carries [0.1 to 0.5% silver](https://consensus.app/papers/details/w:199dd368-ea6a-4946-89fd-027fb4ee7589/?utm_source=claude_desktop). By my arithmetic, veins and replacements give about 0.35 to 1%, and the clastic and limestone deposits that report silver about 0.13 to 0.14% |
| Gold | Placers lead; porphyry and iron oxide types drop out | Free gold needs no crushing, so placers [dominated early production](https://consensus.app/papers/details/w:f8f80186-f5e3-4e2b-9e68-672c6bb3081f/?utm_source=claude_desktop) in most Australian goldfields. Porphyry ore holds 0.1 g/t |
| Copper | Weathered and sediment-hosted ore lead | Bronze Age smelters in the Urals and Kazakhstan used [weathered ore and copper sandstone](https://consensus.app/papers/details/w:4113895f-cb62-4456-8c87-c9520ca54eda/?utm_source=claude_desktop) |
| | Sea-floor ore added | Such bodies have been worked [since prehistoric times](https://consensus.app/papers/details/w:a89972bf-e27f-48c7-ab7a-dbcf7530bc4d/?utm_source=claude_desktop). Its 15% is a judgement |
| Iron | Bog iron added; raw iron formation falls | Bog ore was widely worked in early [Central European](https://consensus.app/papers/details/w:82f3a092-c9ad-47e2-b7d6-dcd0151488ec/?utm_source=claude_desktop) smelting and reaches 45% iron. Raw iron formation is hard and poor (general knowledge, unsourced) |
| Lead | Veins and limestone rise over clastic | Coarse galena can be picked by hand; much clastic ore is too fine-grained (general knowledge, unsourced) |
| Nitrates | No change to the rule | Saltpetre from soil was the main source before Atacama mining began in the 1800s (general knowledge), so the sim's village source matters more than this field |

Tin, mercury, flint and coal keep their rules. Deep coal would be out of reach, but the model has
no depth for seams.

### Why, and how far to trust each

**Copper, iron, gold.** Keep the existing rules, fix the belt width, and re-tune to the
pre-industrial shares. `bog_iron` is the one new type. It makes iron depend partly on climate
and lowland instead of invented cratons, which is an improvement. Its share swings most between
worlds, because some have little wet lowland.

**Tin: fairly good confidence.** Over 99% of tin comes from late, highly evolved granites. In
the Andes the copper and tin belts lie about 300 km apart (*Lehmann*), which is 3.1 km here, and
the tin is on the inland side. South China and Southeast Asia show the same order. So tin is
the one metal here that should *not* sit with copper, though Cornwall and San Rafael in Peru have both. The
depth window is supported too: tin granites stop rising within a few kilometres of the surface,
and 90% of production comes from deposits younger than 350 million years, because shallow rocks
in rising belts erode away.

An earlier draft said tin needs old, weathered sediment as a source, which the model cannot
see. *Lehmann* argues that tin-enriched source rock has never been shown to be necessary: how
far the granite evolved matters more. Other authors disagree, so that gap matters less than I
first said.
What the belt does miss is patchiness: four regions gave about 85% of all tin. At least half
came from placers within a few kilometres of their source, which is less than one cell here, so
the reach is short on purpose.

**Silver: good confidence.** Silver is located partly like gold and partly not. It shares gold's
shallow volcanic veins, but not the deep mountain-belt lodes or the placers, and it adds lead,
copper and tin ores that carry little gold. Weathering mattered in only 30% of
[40 deposits](https://consensus.app/papers/details/w:be28b894-89c6-4ec0-a8c1-7c4cee820371/?utm_source=claude_desktop),
so there is no climate upgrade like copper's.

The shares come from *Arribas*, Figure 2: past production, reserves and resources by deposit type,
built mainly on Graybeal & Vikre (2010). I removed what hand miners could not have had, using the
giants marked in the figure.

| Arribas type | Silver, million oz | Removed | Left | Plan type |
|---|---|---|---|---|
| Intermediate-sulfidation epithermal | 17,121 | Peñasquito, 1,560 | 15,560 | `epithermal_ls` |
| Low-sulfidation epithermal | 1,967 | | 1,967 | `epithermal_ls` |
| High-sulfidation epithermal | 5,130 | | 1,470 | `epithermal_hs` |
| of which Cerro Rico (Potosí) | (3,660) | | 3,660 | `tin_granite` |
| Carbonate replacement and skarn | 5,040 | | 5,040 | `vein_lead` |
| Mesothermal veins | 2,180 | Coeur d'Alene, 1,210 | 970 | `vein_lead` |
| Silver-cobalt-nickel-arsenic veins | 1,744 | | 1,744 | `vein_lead` (J) |
| Sedimentary-exhalative lead-zinc | 5,613 | Broken Hill, 1,380 | 4,230 | `margin_lead`, `rift_lead` |
| Sediment-hosted copper | 6,277 | Lubin, 4,400 | 1,880 | `sediment_copper` |
| Porphyry copper | 2,630 | All | 0 | None |
| Volcanogenic massive sulfide | 3,954 | See below | | `seafloor_copper` |

Without the sulfides, that leaves 48% low- and intermediate-sulfidation, 4% high-sulfidation, 10%
Potosí, 21% lead veins, 12% clastic lead and 5% copper. Limestone-hosted lead is not in the figure,
so I gave it 2%, taken from clastic lead. Counted in full, the sulfides would be about 10%. I gave
them 4% (J), because much of that metal is in modern mines, and took it from the larger types.
Four cautions:

- Type totals are printed in the figure. Single-deposit sizes are my measurements of its bars,
  good to about 2%.
- That the removed deposits were opened only after about 1880 is general knowledge, not from the
  paper. Other modern mines remain in the totals, so clastic lead is probably still too high.
- *Arribas* calls Potosí high-sulfidation. I moved it because it lies in Bolivia's tin belt, so
  its silver should appear where the tin does.
- `epithermal_ls` already stands for both low- and intermediate-sulfidation veins in
  [mineral-distribution.md](mineral-distribution.md). The silver-rich ones form where an arc is
  [stretched, or behind it](https://consensus.app/papers/details/w:503ef652-e710-4ab2-885f-3f2649fc131b/?utm_source=claude_desktop).
  The type covers only the arc, with sliding as a stand-in for stretching. Addition 4
  [below](#reducing-the-biggest-gaps) fixes both.

My earlier estimate from the 1986 *Cox & Singer* tables put epithermal veins at 6 to 25% of modern
silver. *Arribas* gives 47%. That estimate was too low and is dropped. It multiplied average
tonnage by average grade, which probably missed the few giant districts that hold much of the silver.

**Lead: good for clastic and vein types, weak for limestone.** Most sediment-hosted lead is in
two families.

- *Clastic-hosted*, in old rifts and passive margins. Counting deposits and counting metal give
  opposite answers. In the
  [USGS compilation](https://consensus.app/papers/details/w:0d9fd160-3fc3-4730-9f42-a06a7c1af2d9/?utm_source=claude_desktop),
  74 of the 99 clastic deposits with a listed setting are on passive margins, 11 in rifts, 10
  in sag basins and 4 in back arcs. By contained lead (my sums from its Table A1) margins hold
  49 Mt, rifts 44 and sag basins 41, and one rift deposit, Broken Hill, holds 28 of that.
  The giant interior-rift deposits are also all Proterozoic (*Leach*). So the two
  should be close; the plan has 20 and 15. Sag basins have no match in
  the model, so `rift_lead` stands in for them.
  The dryness term is supported: over 85% of the younger clastic ores formed at
  latitudes where evaporation is high today (*Leach*). All giant sediment-hosted deposits lie
  [within 200 km of the edge of thick lithosphere](https://spiral.imperial.ac.uk/handle/10044/1/80518),
  hence the craton term, which is invented.
- *Limestone-hosted*, inland of mountain belts. It needs both the limestone layer and a
  foreland, and the model has only a stand-in for each. *Leach* confirms the setting, and that
  the kind of mountain belt does not matter much. Single deposits hold 48 Mt of lead, or
  roughly 65 to 75 with the districts reported only as totals, against about 140 to 160 for
  clastic. Veins, replacements and skarns add about a fifth of all lead in *Cox & Singer*.

Silver grade does not separate them much: the USGS table gives medians of 42 g/t for clastic
deposits (67 with data) and 33 g/t for limestone-hosted ones (35). Both feed silver.

**Mercury: moderate.** Mercury is the shallowest metal here, formed
[near 200 °C](https://consensus.app/papers/details/w:6fedb1d4-85b1-4609-9cb6-b7f6eaa349d8/?utm_source=claude_desktop)
and I place it above the silver veins (judgement), so it is the first to erode away. There are
[three deposit types](https://consensus.app/papers/details/w:d8d2ab0b-0444-4ce9-b844-bf71af08c5a0/?utm_source=claude_desktop):
hot-spring, silica-carbonate and Almadén. *Cox & Singer* changed how the first two are placed.

- *Hot-spring* mercury forms at the old water table along steep faults, where a continental margin is
  being stretched. The plan had only the arc, so a rift term is added.
- *Silica-carbonate* mercury forms where serpentinite meets sandstone above a subduction
  thrust. That is the strip between the arc and the trench. The plan had put it on sliding
  boundaries. California has both, so sliding boundaries stay at a tenth of the strength (J).

By contained metal, hot-spring deposits hold 18% of the two (medians) or 55% (means), from 20
and 28 deposits; hence 40 / 60. Almadén cannot be placed: it holds about a third of the world's
known mercury, sits inside a plate, and almost nothing resembles it. Hot-spring mercury and
`epithermal_ls` overlap strongly (0.78 to 0.87, where 1 is identical), so those two will usually
share ground.

**Flint: weak to moderate.** Nodular chert is most common in limestone laid down
[below the reach of ordinary waves](https://consensus.app/papers/details/w:b900f52d-0339-4450-9399-9a9a16d91da5/?utm_source=claude_desktop)
and rare in shallow, rough water (sourced), so flint takes the deeper half of the flood.
*Maliva & Siever* weaken that rule: they find chert nodules in limestone from tidal flats to the
deep ocean, with no limit set by environment. What matters is how many siliceous sponges lived
there. They call the evidence for a sponge source firm in all six limestones they studied, and
rate volcanic silica as minor. [Others disagree](https://consensus.app/papers/details/w:4466a97f-8855-41bf-bc36-8094c178f859/?utm_source=claude_desktop).
The model has no sponges, so the depth rule stays as the best stand-in. The paper gives no figure
for how much limestone carries chert, so flint's area remains a judgement.

**Nitrates: the rule is good, the map will look wrong.** Atacama nitrate fell from the air
onto ground that then stayed rainless: the signature is lost
[above about 15 mm of rain a year](https://consensus.app/papers/details/w:c7e05a54-f367-480c-8a57-d165295db3d0/?utm_source=claude_desktop)
(sourced). The ore itself needs less still. The mining districts get under 3 mm a year, and the
deposits began when rain fell below 1 to 4 mm (*Reich & Bao*), so the score now peaks at 3 mm
rather than 5. Ground that dry is 0.2 to 0.4% of land here. The districts lie in a lowland
between the coastal hills and the Andes. Mountain groundwater brought the iodine there, but the
nitrate itself came from the air. Whether the mountains also made the deposits richer is an open
question in the paper, so no mountain term is added yet. What the model cannot check is duration: the Atacama has been this dry for about 10 million years.

**Correction: the model does have a dry subtropical belt, only a weak one.** An earlier version of
this plan said it had none, following the README. On all nine saved worlds, median rain at 25–35°
is 43 to 80% of that at 35–45°. The *mean* still falls steadily from the equator, which is what the
README describes. But few places in the belt are dry enough: 18 to 73% of the ground under 15 mm
lies at 15–45°, and most of the rest is colder. Cold nitrate is not absurd, since Antarctic dry valleys have
[concentrations at least as high](https://consensus.app/papers/details/w:1b8a1687-2a34-408b-a3fd-3d61fc2e72f7/?utm_source=claude_desktop)
as the Atacama's. But the mined ore is in a warm desert, so ground below 5 °C now scores at 0.3 of
full strength (J, not yet tested). Small Atacamas then outrank the polar ground. The other historical
source, **saltpetre**, formed from [human and livestock waste](https://consensus.app/papers/details/w:30f3b227-0e28-4e0a-b844-01aed99df49a/?utm_source=claude_desktop)
around villages in warm, seasonally dry places. It depends on population, so it belongs in the
sim.

**Coal: moderate on setting, weak on history.** Wetness is essential and warmth is not
([mineral-distribution.md](mineral-distribution.md), refs 19 to 25). Thick peat needs ground
that sinks slowly, [0.1 to 0.2 mm a year and not over 0.5](https://consensus.app/papers/details/w:deae343b-baaf-49d2-ab23-c0accc991b15/?utm_source=claude_desktop),
which is typical of forelands. Sinking must nearly match peat growth: the limit is 1.18 times it
(*Bohacs & Suter*). Passive margins, forelands and rifts can all meet that. The same paper calls
coastal plains the most important coal-forming areas, and shows the sea controlling the water
table at least 40 km inland. So the once-flooded plain now scores 0.6, not 0.25. In the first
prototype it carried 89 to 96% of coal. With old belts added, their forelands carry 20 to 42%, so
inland coalfields now appear.
Earth's coal records where each plate sat 50 to 300 million years ago, so the rule now asks whether
the ground was wet *then* (additions 1 and 2 [below](#reducing-the-biggest-gaps)), not today.

---

## What the seven papers changed

| Paper | Change to the plan |
|---|---|
| *Lehmann* | Tin band moved from 4.1 to 4.6 km. Placer half confirmed. "Needs fertile sediment" withdrawn |
| *Arribas et al.* | Silver shares now rest on a published table. Potosí-type silver added to the tin belt |
| *Cox & Singer* | Mercury: rift term added, second type moved from sliding edges to the arc-to-trench strip |
| *Leach et al.* | Dryness term and foreland setting confirmed. With the USGS table, rift lead raised close to margin lead |
| *Reich & Bao* | Nitrate peak tightened from 5 to 3 mm. A mountain term stays an open question |
| *Bohacs & Suter* | Coastal-plain coal raised from 0.25 to 0.6 |
| *Maliva & Siever* | No rule changed. Sponge source favoured; confidence in the depth rule lowered |

The rules got better inputs. None of the papers removes a gap in the model itself; the additions
[below](#reducing-the-biggest-gaps) are for that.

---

## What the prototype measured

A throwaway script, [deposit_rules.py](spikes/minerals/deposit_rules.py), ran the rules on six production worlds (seeds 42, 1, 149, 999, 99, pi),
using each world's own belt widths. These figures come from before the gap additions, whose results
are in [the next section](#reducing-the-biggest-gaps).

| Type | Land scoring above 0.1 | Note |
|---|---|---|
| `tin_granite` | 7.9–12.7% | Overlaps gold lodes 0.14–0.19 and porphyry 0.42–0.50 |
| `placer_tin` | 0.3–0.6% | |
| `margin_lead` | 11.4–14.9% | Broad and weak; its peak is 0.34 |
| `rift_lead` | 2.1–4.2% | |
| `carbonate_lead` | 0.8–1.5% | |
| `vein_lead` | 16.1–24.4% | Broadest metal type; narrow the band if it looks smeared |
| `hot_spring_mercury` / `silica_carbonate_mercury` | 5.5–10.4% / 0.6–1.2% | A third to a half of the second comes from the arc-to-trench strip |
| Limestone layer / `flint` | 16.7–17.8% / 10.9–11.8% | |
| `coal` | 4.4–10.1% | Varies a lot between worlds |
| `nitrate` | 0.7–1.2% | 0.1–0.6% if cold ground is faded out below 10 °C |

Every type appeared on every world. One set of weights held the splits across all six, with no
type more than 3 points from its share for tin, 4 for mercury, 5 for gold and lead, and 6 for silver.
Copper strays by up to 12 points and iron by up to 22: bog iron covers 1.0 to 6.0% of land and
carries 21 to 62% of iron depending on the world.

**One byte is too coarse for some mixes.** Weights are set so that a small, rich type such as
placers can outscore a broad, weak one. The broad one is then squeezed into a few steps out of
255: `margin_lead` peaks at 2 in the silver byte, and `porphyry` at 4 in copper. Most of their
ground would round to zero. Store these fields in 16 bits, or export the deposit types separately.

---

## Reducing the biggest gaps

Eight additions, all computed after the world is built, from fields that saved worlds already
hold. I tested 1 to 7 on all nine saved worlds with
[gap_additions.py](spikes/minerals/gap_additions.py), but not yet their effect on the lead, flint, gold
and iron splits. They change where ore goes, not the terrain.

| # | Addition | Gaps | Basis | Used by |
|---|---|---|---|---|
| 1 | **Rewind the plates** for past latitude | 1, 3, 5 | Derived from each plate's motion | Coal, limestone, flint, rift copper, rift and margin lead |
| 2 | **Old mountain belts**, with cratons between them | 1, 6, 10 | **Invented** | Tin, `vein_lead`, orogenic gold, coal, iron |
| 3 | **Ocean-side or collision** belts | 7 | Derived from distance to ocean crust | Porphyry, epithermal, iron oxide types, tin, mercury |
| 4 | **Back-arc stretching** from plate motion | 8 | Derived | `epithermal_ls`, so silver |
| 5 | **River-borne sediment** | 4 | Derived from uplift and river routing | Coal |
| 6 | **Rock map** | 2 | Inferred; areas solved to Earth's | Limestone types; exported for the sim |
| 7 | **`seafloor_copper`** along belt seams | 16 | Follows 2 and 3 | Copper, silver |
| 8 | **Weaker cold-desert nitrate** | 5 | Judgement | Nitrates |

### 1. Rewind the plates

Each plate turns about a fixed pole at a fixed rate, and both can be rebuilt from the saved seed
and settings: rebuilt speeds matched the saved ones exactly on all nine worlds. Turning each cell
back gives its latitude 100 and 300 million years ago. Distances are scaled to Earth's, so a plate
crosses the same fraction of the globe as a real one would.

- **Coal** scores where past latitude was wet: below about 15°, or 40 to 75°. Coal older than
  250 million years formed [near 25 °C with 1,300 mm of rain](https://consensus.app/papers/details/w:25dec7f1-0ba7-45c1-95b8-f971f0109428/?utm_source=claude_desktop),
  and later coal at 0 to 21 °C with 900 mm. The latitude limits are my reading of that (J).
- **Salts**, which help rift copper and clastic lead, score at past latitudes of about 10 to 40°,
  [where they have formed for 300 million years](https://consensus.app/papers/details/w:929697aa-1d66-49d6-b44a-bb46525357fb/?utm_source=claude_desktop).
- **Limestone and flint** favour past latitudes below 35°, fading by 50° (J).

Measured: 29 to 70% of coal now lands on ground too dry for it today. Coal also becomes steadier
between worlds: its total varies by 10% instead of 31%. It covers more land, 14 to 18% above a
score of 0.1 instead of 5 to 12%, which may be too much; tighten it in the viewer check.

**Limit:** plates keep their present outlines and never change course, so this gives plausible
latitudes, not a history. Neighbouring plates can differ sharply at their shared edge.

### 2. Old mountain belts

Much of Earth's tin, lead and coal lies along belts that stopped moving long ago. I run
`build_plates` a second time with its own seed and keep only its closing boundaries on
continental crust, outside present belts.

- Old belts cover 9 to 18% of land beyond the present ones.
- They are deeply eroded, so they keep tin, lead veins, orogenic gold, sea-floor slivers and
  coal forelands, and get no epithermal, porphyry or mercury ore.
- Old ore scores 0.35 of present ore (J). It then carries 37 to 52% of tin and 36 to 51% of lead
  veins.
- **Cratons become the ground farthest from any old belt**, at the same 30% of continental crust.
  On Earth the old belts wrap around the cratons. Cratons drawn from noise overlap old belts by 12
  to 23%; these never do.

**Limit:** nothing shows in the terrain. Old ore can sit on flat ground, as it does in Cornwall.

### 3. Ocean-side or collision belts

**The plate edges ignore the coasts.** Continents are drawn from noise, so 97 to 98% of closing
boundary cells on continental crust have continent across the line as well. True Andes-type edges
are almost absent, and a strict rule would remove most copper and silver.

Instead, each stretch of boundary is ranked by its distance to ocean crust on either side: fully
ocean-side within 2 km (about 200 on Earth) and fully collision beyond 6. That makes 61 to 86% of
it ocean-side. Arc ores keep 20% of their strength in full collisions, which leaves porphyry with
66 to 86% of its former total. All four numbers are judgements; *Bird* (below) would check them.

### 4. Back-arc stretching

On Earth the crust behind an arc stretches where the upper plate
[moves away from the trench](https://consensus.app/papers/details/w:8caf722d-ec4d-4501-a2e5-59af367ab74e/?utm_source=claude_desktop),
and shortens where it advances. The model has that motion. The stretched share is added to the
sliding share that already splits `epithermal_ls` from `epithermal_hs`, and extends
`epithermal_ls` into the back-arc at half strength (J). About a quarter of boundary cells are
stretched (22 to 37%). The source warns that some real trenches break the rule.

### 5. River-borne sediment

The rock each river has picked up from rising ground is followed downstream with the placer
routine. Nearly flat land within about 1 km of a large river scores by how much arrives: 3 to 5% of
land scores above 0.5. Coal can use it at half weight. It ranks places and gives no thickness, so
coal grade stays out of reach.

### 6. Rock map

One class per cell, each cut so its area matches Earth's ice-free land, as the limestone layer
already is. Every class reached its target on every world.

| Class | Share | Placed by |
|---|---|---|
| Limestone | 15 (solved by score; covers 16–18) | Limestone layer |
| River sediment | 15.5 | Addition 5 |
| Old shield | 11.5 | Cratons |
| Granite | 7.4 | Deeply eroded belts, present and old |
| Volcanic | 6.7 | Arcs, where not deeply eroded |
| Metamorphic | 4.1 | Belt axes |
| Sea-floor slivers | 1 (J) | Addition 7 |
| Other sedimentary | The rest, 36–38 | Default |

Shares other than limestone and slivers come from a
[global rock map](https://consensus.app/papers/details/w:1f1b14cf-be2e-4352-82fb-0540067d267c/?utm_source=claude_desktop).
It is exported as `field_rock`, so the sim can also use it for building stone, clay and soil.
**It does not affect erosion**; that would mean regenerating and recalibrating the terrain.

### 7. Sea-floor copper

Sulfide bodies formed on the sea floor reach land when ocean crust is caught in a collision. The
type scores within about 0.5 km of a belt's seam, present collisions or old belts, and covers
about 2 to 4% of land above 0.1. Old belts carry 81 to 94% of it. Serpentinite occurs in the same
slivers, so `silica_carbonate_mercury` could favour them; that is untested and left out.

With additions 1 to 4 and 7, the worst copper type strays 15 points from its share on the nine
worlds, against 18 without them. Rift copper is the one that got *less* steady, because past
latitude varies more between worlds than today's rain. The worst silver type strays by 4 points,
on the six worlds that also have lead figures.

### What only a deeper change would fix

| Change | Would fix | Why not now |
|---|---|---|
| Plates simulated through time | Gap 1 fully, and the invented parts of 2, 3 and 10 | A different project |
| Plate edges drawn to coasts | Gap 7: real Andes-type margins | Moves every mountain range; regenerates all worlds |
| A second air layer in the climate | Gap 5: true hyper-arid deserts | Three cheaper tries [failed](terrain-algorithms.md) |
| Deposition in the erosion model | Gap 4: sediment thickness, coal grade | Disturbs the calibrated terrain |

If you ever regenerate the worlds, **drawing plate edges to coasts is the one I would do first**.

---

## Build order

### Step 0: fix the belt width — done

`generate_world.py` and `tune_mineral_weights.py` never pass the world's plate settings to the
scoring, so `deposit_scores` falls back on default widths. The `continents` preset widens
mountain belts and arcs threefold. That preset came a month after the weights were tuned, so
this looks like an oversight. Confirmed: re-scoring worlds 42 and 1 with default widths
reproduces their shipped fields exactly.

The effect is large. With the right widths the arc types cover two to three times more ground
(world 1: porphyry 6.7 → 17.7 score-area per 1,000 of land). The published splits have also
drifted (worlds 42, 1 and 149): rift copper now carries 28–49% of copper against a target of 23%, and
Kiruna iron 16–21% of iron against 10%.

1. Pass `plate_params` at both call sites; make the argument required so it cannot recur.
2. Have the tuner rebuild `PlateParams` from the world's saved `_params_json`.
3. Add a test that a world with wider belts scores a wider arc.
4. Leave the re-tune to Step 6, because Steps 1 to 4 change the same types. If the work stops
   here, re-tune copper, iron and gold now, to the pre-industrial shares.

**This changes the shipped copper, iron and gold maps.** Saved worlds can be re-scored without
regenerating them. Effort: small.

### Steps 1 to 6

| Step | Work | Effort | Done when |
|---|---|---|---|
| 1. Gap additions | Past latitude, old belts, belt-bounded cratons, ocean-side or collision, back-arc stretching, sediment fill | Medium | Rebuilt plate speeds match the saved ones exactly; no craton overlaps an old belt; a hand-made coast gives an ocean-side arc and an inland collision |
| 2. Other shared layers | Ocean distance, back-arc, arc-to-trench, foreland and fault bands; limestone with its solved level; rock map | Medium | Limestone averages 15.2 ± 0.5% and each rock class meets its target on every world |
| 3. Boundary metals | Tin (both), mercury (both), `vein_lead`, `seafloor_copper`; old belts added to `orogenic_gold` | Small | Tin peaks 3.1 km inland of porphyry; mercury is zero on high-uplift ground |
| 4. Sedimentary types | `rift_lead`, `margin_lead`, `carbonate_lead`, `flint`, `coal`, `bog_iron` | Medium | Flint and `carbonate_lead` never score off limestone; coal is zero at past latitudes of 15–40° and above 75° |
| 5. Nitrates and silver | `nitrate`; silver from existing and lead types | Small | Nitrate is zero above 15 mm and on ice |
| 6. Tune and export | One re-tune of all types; seven new `field_resource_*` fields at 16 bits, `field_rock`, weights, manifest, viewer check; README updated, including its desert-belt note | Medium | Each type within 10 points of its share averaged over the nine saved worlds; a world may still lack a resource |

New inputs to the scoring, all already in `world.npz`: `plate_id`, `elevation`, `margin_class`, `biome`,
`precipitation_monthly_mm` and `discharge_km3_per_yr`. Potential evaporation is recomputed by
`hydrology.potential_evapotranspiration`. Seven more fields at 16 bits add about 86 MB a
world before compression, and the rock map 6 MB.

---

## Gaps in the underlying model

None of these prevents a field. Each makes one worse, and they are ordered by how much.
The stand-ins in bold are the additions described [above](#reducing-the-biggest-gaps).

| # | Gap | Hurts | Plan's stand-in | What a real fix takes |
|---|---|---|---|---|
| 1 | **No plate history:** one snapshot, so no past latitude or climate, no old sutures, no crust age | Coal, limestone, flint, limestone lead, iron, nitrates | **Additions 1 and 2:** plates rewound for latitude; a second, invented set of old belts | Large: simulate plates through time |
| 2 | **No rock types** | Flint, limestone lead, mercury (serpentinite) | **Addition 6:** inferred rock map | Medium to large: carry a rock map through the stages |
| 3 | **No sea-level history** | Flint, limestone, coal | Solved highstand flood, **now with past latitude (1)** | Medium, but needs gap 1 to be meaningful |
| 4 | **No deposition** (`LemParams.G` is 0), so no sediment thickness or burial | Coal (seams and rank), placers, clastic lead | **Addition 5:** river-borne sediment, as a rank rather than a thickness | Large: would disturb the calibrated terrain |
| 5 | **Subtropical dry belt is weak**: present in the median rain, absent from the mean | Nitrates, rift copper, clastic lead | **Additions 1 and 8:** past latitude for ancient salts; cold ground at 0.3 for nitrates | Medium to large: climate circulation |
| 6 | **No foreland sinking.** Only rifts subside | Coal, limestone lead | Distance band 4 to 8 km from a closing boundary, **now on old belts too (2)** | Medium: flexure under mountain load |
| 7 | **Arc and collision belts are the same thing** | Tin, silver, porphyry copper | **Addition 3:** belts ranked by distance to ocean crust | Large: draw plate edges to the coasts |
| 8 | **No back-arc stretching** | Tin, silver, lead | **Addition 4:** the plate's own motion away from the trench | Medium, after gap 7 |
| 9 | **Belt width ignored in scoring** | Copper, iron, gold, then all arc types | None: fix it | **Small. Step 0** |
| 10 | **Cratons are invented** | Iron, rift copper, clastic lead | **Addition 2:** cratons placed between the old belts | Needs gap 1 |
| 11 | **No magma chemistry** (how evolved or oxidised the granite is) | Tin, gold against silver richness | None. Belts are more uniform than Earth's | Could be invented as a noise province |
| 12 | **No heat flow, hot springs or faults** | Mercury, silver veins | Plate edge stands in for the fault | Medium |
| 13 | **Almost no closed basins** (0 to 0.004% of land) | Nitrates, evaporites for lead and copper | Dry climate alone | Known limit, in the README |
| 14 | **No ocean life, so no sponge silica** | Flint | None | Medium |
| 15 | **Compressed relief:** depth is a rank, not metres | All depth-sorted types | Depth windows | By design |
| 16 | **No volcanic-hosted massive sulfide type** (Cyprus, Rio Tinto) | Copper, silver, gold | **Addition 7:** `seafloor_copper` | Medium: needs slivers of old sea floor on land |
| 17 | **No people, livestock or caves** | Saltpetre | Left to the sim | Belongs in the sim |

Three things stay unplaceable whatever is done short of gap 1: Almadén-type mercury, the
Witwatersrand gold basin, and the giant craton-edge iron oxide copper-gold bodies.

**Order of value: 9, then additions 1 and 2, then 3 and 4.** Gaps 11 to 15 and 17 are left alone:
each touches one or two minerals, is a deliberate limit, or belongs in the sim.

---

## Papers

### Papers read, in full or searched

You supplied these seven. I read *Reich & Bao* and *Lehmann* nearly in full, and searched the
other five for the passages that bear on the rules.

- **Arribas, A., Mathur, R.D., Megaw, P.K.M. & Arribas, I. (2020).** The isotopic composition of
  silver in ore minerals. *Geochemistry, Geophysics, Geosystems* 21(8), e2020GC009097.
  [doi:10.1029/2020GC009097](https://doi.org/10.1029/2020GC009097)
- **Bohacs, K. & Suter, J. (1997).** Sequence stratigraphic distribution of coaly rocks:
  Fundamental controls and paralic examples. *AAPG Bulletin* 81(10), 1612–1639.
  [doi:10.1306/3b05c3fc-172a-11d7-8645000102c1865d](https://doi.org/10.1306/3b05c3fc-172a-11d7-8645000102c1865d)
- **Cox, D.P. & Singer, D.A. (eds.) (1986).** *Mineral Deposit Models.* U.S. Geological Survey
  Bulletin 1693. [doi:10.3133/b1693](https://doi.org/10.3133/b1693)
- **Leach, D.L., Sangster, D.F., Kelley, K.D., Large, R.R., Garven, G., Allen, C.R., Gutzmer,
  J. & Walters, S. (2005).** Sediment-hosted lead-zinc deposits: A global perspective.
  *Economic Geology One Hundredth Anniversary Volume*, pp. 561–607.
  [doi:10.5382/av100.18](https://doi.org/10.5382/av100.18)
- **Lehmann, B. (2021).** Formation of tin ore deposits: A reassessment. *Lithos* 402–403,
  105756. [doi:10.1016/j.lithos.2020.105756](https://doi.org/10.1016/j.lithos.2020.105756)
- **Maliva, R.G. & Siever, R. (1989).** Nodular chert formation in carbonate rocks. *The
  Journal of Geology* 97(4), 421–433. [doi:10.1086/629320](https://doi.org/10.1086/629320)
- **Reich, M. & Bao, H. (2018).** Nitrate deposits of the Atacama Desert: A marker of
  long-term hyperaridity. *Elements* 14(4), 251–256.
  [doi:10.2138/gselements.14.4.251](https://doi.org/10.2138/gselements.14.4.251)

### Still missing

None of these would now change the plan's structure. I have not read any beyond an abstract.
Citations were checked against Crossref.

1. **Graybeal, F.T. & Vikre, P.G. (2010).** A review of silver-rich mineral deposits and their
   metallogeny. In *The Challenge of Finding New Mineral Resources: Global Metallogeny,
   Innovative Exploration, and New Discoveries*, Society of Economic Geologists Special
   Publication 15, v. 1, pp. 85–117. [doi:10.5382/sp.15.1.07](https://doi.org/10.5382/sp.15.1.07).
   *Paywalled.* **No longer needed:** *Arribas* reports its totals. It would add a list of single
   deposits, which would let more modern mines be removed.

2. **Rytuba, J.J. (2003).** Mercury from mineral deposits and potential environmental impact.
   *Environmental Geology* 43(3), 326–338.
   [doi:10.1007/s00254-002-0629-5](https://doi.org/10.1007/s00254-002-0629-5). Mercury by type.
3. **Romer, R.L. & Kroner, U. (2016).** Phanerozoic tin and tungsten mineralization—Tectonic
   controls on the distribution of enriched protoliths and heat sources for crustal melting.
   *Gondwana Research* 31, 60–95.
   [doi:10.1016/j.gr.2015.11.002](https://doi.org/10.1016/j.gr.2015.11.002). The
   opposing view to *Lehmann* on fertile source rock.
4. **Emsbo, P., Seal, R.R., Breit, G.N., Diehl, S.F. & Shah, A.K. (2016).** *Sedimentary
    exhalative (sedex) zinc-lead-silver deposit model.* USGS Scientific Investigations Report
    2010-5070-N. [doi:10.3133/sir20105070n](https://doi.org/10.3133/sir20105070n). *Free.*
    Basin size, latitude and dryness limits.
5. **Leach, D.L., Taylor, R.D., Fey, D.L., Diehl, S.F. & Saltus, R.W. (2010).** *A deposit
    model for Mississippi Valley-Type lead-zinc ores.* USGS Scientific Investigations Report
    2010-5070-A. [doi:10.3133/sir20105070a](https://doi.org/10.3133/sir20105070a). *Free.*
    Distance from the mountain front.
6. **John, D.A., Vikre, P.G., du Bray, E.A., Blakely, R.J., Fey, D.L., Rockwell, B.W., Mauk,
    J.L., Anderson, E.D. & Graybeal, F. (2018).** *Descriptive models for epithermal
    gold-silver deposits.* USGS Scientific Investigations Report 2010-5070-Q.
    [doi:10.3133/sir20105070q](https://doi.org/10.3133/sir20105070q). *Free.* Silver-rich
    against gold-rich settings.
7. **Sillitoe, R.H. (2009).** Supergene silver enrichment reassessed. In *Supergene
    Environments, Processes, and Products*, Society of Economic Geologists Special Publication
    14, pp. 15–32. [doi:10.5382/sp.14.02](https://doi.org/10.5382/sp.14.02). The 40 deposits by
    type.
8. **Hoggard, M.J., Czarnota, K., Richards, F.D., Huston, D.L., Jaques, A.L. & Ghelichkhan, S.
    (2020).** Global distribution of sediment-hosted metals controlled by craton edge stability.
    *Nature Geoscience* 13(7), 504–510.
    [doi:10.1038/s41561-020-0593-2](https://doi.org/10.1038/s41561-020-0593-2). *Free copy:*
    [Imperial repository](https://spiral.imperial.ac.uk/handle/10044/1/80518).
9. **Ericksen, G.E. (1981).** *Geology and origin of the Chilean nitrate deposits.* USGS
    Professional Paper 1188. [doi:10.3133/pp1188](https://doi.org/10.3133/pp1188). *Free.*
    Landscape position of the ore.
10. **Pérez-Fodich, A., Reich, M., Álvarez, F., Snyder, G.T., Schoenberg, R., Vargas, G.,
    Muramatsu, Y. & Fehn, U. (2014).** Climate change and tectonic uplift triggered the formation
    of the Atacama Desert's giant nitrate deposits. *Geology* 42(3), 251–254.
    [doi:10.1130/G34969.1](https://doi.org/10.1130/G34969.1). Whether
    mountain groundwater makes the deposits richer, which would add a mountain term.
11. **Lybrand, R.A., Bockheim, J.G., Ge, W., Graham, R.C., Hlohowskyj, S.R., Michalski, G.,
    Prellwitz, J.S., Rech, J.A., Wang, F. & Parker, D.R. (2016).** Nitrate, perchlorate, and iodate
    co-occur in coastal and inland deserts on Earth. *Chemical Geology* 442, 174–186.
    [doi:10.1016/j.chemgeo.2016.05.023](https://doi.org/10.1016/j.chemgeo.2016.05.023). Whether
    cold-desert nitrate is ever ore.
12. **McCabe, P.J. & Parrish, J.T. (1992).** Tectonic and climatic controls on the distribution
    and quality of Cretaceous coals. In *Controls on the Distribution and Quality of Cretaceous
    Coals*, Geological Society of America Special Paper 267, pp. 1–16.
    [doi:10.1130/spe267-p1](https://doi.org/10.1130/spe267-p1). Coal by basin type.
13. **Marcilly, C.M., Torsvik, T.H. & Conrad, C.P. (2022).** Global Phanerozoic sea levels from
    paleogeographic flooding maps. *Gondwana Research* 110, 128–142.
    [doi:10.1016/j.gr.2022.05.011](https://doi.org/10.1016/j.gr.2022.05.011); corrigendum (2024)
    129, 367–368, [doi:10.1016/j.gr.2024.01.006](https://doi.org/10.1016/j.gr.2024.01.006). How
    much land was flooded, to check the 18–20% here.
14. **Kiessling, W., Flügel, E. & Golonka, J. (2003).** Patterns of Phanerozoic carbonate platform
    sedimentation. *Lethaia* 36(3), 195–226.
    [doi:10.1080/00241160310004648](https://doi.org/10.1080/00241160310004648). Setting and
    latitude of limestone.
15. **Jurkowska, A. & Świerczewska-Gładysz, E. (2020).** Evolution of Late Cretaceous Si cycling
    reflected in the formation of siliceous nodules (flints and cherts). *Global and Planetary
    Change* 195, 103334.
    [doi:10.1016/j.gloplacha.2020.103334](https://doi.org/10.1016/j.gloplacha.2020.103334).
    Whether flint should favour volcanic regions.
16. **Cao, W., Williams, S., Flament, N., Zahirovic, S., Scotese, C. & Müller, R.D. (2019).**
    Palaeolatitudinal distribution of lithologic indicators of climate in a palaeogeographic
    framework. *Geological Magazine* 156(2), 331–354.
    [doi:10.1017/S0016756818000110](https://doi.org/10.1017/S0016756818000110). Would replace my
    latitude limits for coal and salt with fitted ones.
17. **Bird, P. (2003).** An updated digital model of plate boundaries. *Geochemistry, Geophysics,
    Geosystems* 4(3), 1027. [doi:10.1029/2001GC000252](https://doi.org/10.1029/2001GC000252).
    The lengths of subduction and collision boundaries on Earth, to set addition 3.

---

## Decisions for you

Each has a default I would build unless you say otherwise.

1. **Fix the belt width and re-tune, changing the existing copper, iron and gold maps?** The
   pre-industrial shares change them too, so one re-tune does both.
   Default: yes. Leaving it would spread the error to tin, silver, lead and mercury.
2. **Nitrates in cold deserts?** Default: yes, off the ice, but at 0.3 strength below 5 °C. Removing
   ground colder than 10 °C entirely would cut nitrates to between 0.1 and 0.6% of land.
3. **Saltpetre in the generator?** Default: no. The sim knows where people and animals are.
4. **Should tin cluster into a few rich provinces, as on Earth?** Default: no. It would need an
   invented noise layer. It is the most defensible next invention.
5. **Accept ore belts on flat ground?** Old belts bring tin, lead and coal to places with no
   mountains, as in Cornwall or the Ruhr. Default: yes. The alternative is to raise worn-down
   ranges in the terrain, which means regenerating every world.

## Evidence quality

Tin, mercury, nitrate, coal and lead settings now rest on papers I have read in part or in full.
The flint, limestone and existing copper, iron and gold rules still rest mostly on abstracts. Silver's
shares rest on a published table. The other pre-industrial shares are judgements: the sources
support the direction of each change, not its size. The gap additions rest mostly on abstracts,
and the old belts and cratons are invented. The
prototype shows that the rules cover sensible amounts of ground and can be balanced. It does not show that the maps look right: nobody has viewed them. The
prototype is kept in [spikes/minerals](spikes/minerals/common.py), with its results, so the figures
can be measured again if the terrain, plates or climate change.
