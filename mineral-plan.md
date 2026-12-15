# A unified plan for ten minerals

**Status: built. Steps 0 to 6 are done.** Every type below is scored by
`minerals.score_world`, and all ten minerals ship as `field_resource_*` at 16 bits, tuned to pre-industrial shares, with a factor for how much of each there is. Written 2026-12-13, revised for [seven papers](#what-the-seven-papers-changed), and
revised again 2026-12-14 for the terrain as it stands at commit `ba81c5f`. Every measured figure
was taken on three full-size worlds made that day, `world_42_v3`, `world_1_v3` and `world_149_v3`,
unless it says otherwise.

It covers copper, tin, iron, gold, silver, lead, mercury, flint, nitrates and coal. Copper,
iron and gold already ship; the other seven are new. It reopens the "copper, iron and gold"
decision in [mineral-distribution.md](mineral-distribution.md), which holds the research
behind the existing three and most of the coal and lead sources.

**Short answer**

- All ten can be given a field, and the work left is smaller than before. The terrain now has
  subduction, old mountain belts, rock types, forelands, river sediment, wetlands and past
  latitude, which were most of what this plan had to fake. See
  [What the new terrain supplies](#what-the-new-terrain-supplies).
- **The sim is pre-industrial** (your decision, 2026-12-13), so the shares reflect what hand
  miners could find and smelt, not modern tonnage. The shipped copper, iron and gold weights were
  re-tuned for the new terrain, but still to modern shares. See
  [Pre-industrial shares](#pre-industrial-shares).
- The rules need thirteen new deposit types, including one each for iron and copper.
  All go in `terrain/minerals.py`, as a post-process.
- The old `world_*_v` worlds lack the new fields, so they cannot carry the new minerals. Three new
  worlds are made and will be used for tuning. The terrain barely moved. Tin's figures changed because it is now
  clustered, and silver's, gold's and mercury's because of a [mistake](#2-back-arc-stretching) I fixed.
- The weakest results will be nitrates, coal, limestone-hosted lead and flint.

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
| 1 | Boundary belts: `arc`, `axis`, `rift`, plus back-arc, vein and fault bands | How far am I from which kind of plate edge? | Exists: `minerals.belts`. Arcs stand only on the upper plate |
| 2 | Depth window: `shallow`, `mid`, `deep` | How much rock has been eroded off? | Exists |
| 3 | Subduction or collision | Andes or Himalaya? | Exists: `subduction`, `overriding_plate` |
| 4 | Old belts, old rifts and cratons | Where were mountains and rifts long ago? | Exists, invented |
| 5 | Rock | Limestone, granite, sea-floor sliver, sediment? | Exists: `rock` |
| 6 | Foreland | Did mountains bend this ground down? | Exists for present belts: `foreland` |
| 7 | Climate today, and wet ground | Wet, dry, warm, marshy? | Exists; `wetland` is new |
| 8 | Past latitude | Was it wet or salty when the rock formed? | Exists: `plates.paleolatitude` |
| 9 | River routing | What washed down from upstream? | Exists |

### Limestone now comes from the rock map

The plan used to solve for a raised sea to find limestone. The generator now does much the same job
itself: low ground joined to the sea, at a past latitude below 35° and fading out by 50°, up to
[15.2% of land](https://consensus.app/papers/details/w:f71f30d6-95a9-41d7-933c-cc6b9e86dbe9/?utm_source=claude_desktop).
It comes out at 15.4 to 15.7%. My layer is dropped. `flint` and `carbonate_lead` use rock class 5, so
they always sit on ground the map shows as limestone.

---

## Plan for each mineral

`slip` is the share of plate motion that runs along the boundary, `closing` and `opening` are
the rates across it, and distances are from the boundary at the production radius. "Share" is
how often the sim should pick that type in a pre-industrial world. All are judgements, except
tin's, which is sourced, and mercury's and silver's, which are estimated.

| Resource | Deposit type | Where it scores | Share |
|---|---|---|---|
| **Copper** | `supergene_copper`, `sediment_copper`, `porphyry`, `iocg` | As built, but rift copper also uses old rifts, and reads past latitude instead of today's rain | 35 / 30 / 10 / 10 (now 20 / 23 / 40 / 17) |
| | **`seafloor_copper`** | Rock class `ophiolite`: slivers of old sea floor, as in Cyprus | 15 |
| **Gold** | `placer_gold`, `orogenic_gold`, `epithermal_ls`, `epithermal_hs` | As built, with old belts added to `orogenic_gold`; `porphyry` and `iocg` dropped | 55 / 35 / 8 / 2 (now 15 / 40 / 15 / 15, and 10 / 5); the 90 of rivers and belts together is sourced, the rest judgement |
| **Iron** | **`bog_iron`** | `wetland` ground, full from 3 to 18 °C, gone below −2 and above 24 | 40 |
| | `enriched_iron`, `kiruna_iron`, `bif_iron`, `channel_iron` | As built | 35 / 10 / 10 / 5 (now 50 / 10 / 35 / 5) |
| **Tin** | **`tin_granite`** | Back-arc band, centred 4.6 km from the boundary, 3.1 km behind the arc; stronger in collisions and with more slip; mid depth. Present and old belts. 0.3 strength off granite and metamorphic rock (J). Clustered into a few rich provinces (invented) | 50 |
| | **`placer_tin`** | Rivers just below it, by the gold-placer routing with 0.3 of its reach (J) | 50; sourced, at least half of all tin mined |
| **Silver** | `epithermal_ls`, `epithermal_hs` | Existing types, split by stretching as well as sliding | 46 / 4 |
| | `vein_lead` | Silver from lead veins, replacements and skarns | 20 |
| | `tin_granite` | Tin-silver veins such as Potosí, in the same belt as tin | 10 |
| | `margin_lead`, `rift_lead`, `carbonate_lead` | Silver from the other lead types | 5 / 5 / 2 |
| | `sediment_copper` | Silver from copper ore; `porphyry` is left out | 4 |
| | `seafloor_copper` | Silver from sea-floor sulfides | 4 |
| **Lead** | **`margin_lead`** | Within about 2 km of a passive coast; on sediment; near a craton edge, which it needs; 0.15 strength at a past latitude without salts; low uplift | 20 |
| | **`rift_lead`** | Present or old rift, at twice the copper width; near a craton edge; better at a past latitude where salts form | 15 |
| | **`carbonate_lead`** | Limestone × foreland, of present and old belts | 25 |
| | **`vein_lead`** | Outer arc, centred 2.3 km from the boundary, half the arc's width; shallow and mid depth. Present and old belts | 40 |
| **Mercury** | **`hot_spring_mercury`** | Arc band favouring slip, or a rift at half strength; shallowest ground only (`shallow`²) | 40 |
| | **`silica_carbonate_mercury`** | Upper plate of a subduction zone, between the arc and the plate edge; plus sliding boundaries at a tenth of the strength; shallow. 0.3 strength more than 1 km from `ophiolite` (J) | 60 |
| **Flint** | **`flint`** | Limestone, full on its lowest 30% and fading out by the 90th percentile of its height | 100 |
| **Nitrates** | **`nitrate`** | Rain under 15 mm/yr, full below 3; low uplift; 0.3 strength below 5 °C; not ice, lake or river | 100 |
| **Coal** | **`coal`** | On sediment, in a wet belt at its past latitude, and in a foreland of a present or old belt (1), a rift (1) or the once-flooded coastal plain (0.6) | 100 |

### Pre-industrial shares

Modern output is dominated by huge, poor ore bodies that need explosives, steam and flotation.
Hand miners took ore that was rich, shallow and easy to smelt. I set the shares by that rule, with
this evidence for the direction of each change. **The exact numbers are judgements, except
silver's**, which come from a published table less the deposits that hand miners never worked.

| Resource | What changes | Evidence |
|---|---|---|
| Silver | Porphyry goes to zero; veins rise | Porphyry ore holds about 2 g/t silver and 0.5% copper (*Cox & Singer*). Before 1900, copper came from [high-grade veins](https://historytogo.utah.gov/copper-mining-oquirrh/); open-pit porphyry mining began about 1905 |
| | Lead veins outrank other lead | Most early silver was refined from lead, and galena typically carries [0.1 to 0.5% silver](https://consensus.app/papers/details/w:199dd368-ea6a-4946-89fd-027fb4ee7589/?utm_source=claude_desktop). By my arithmetic, veins and replacements give about 0.35 to 1%, and the clastic and limestone deposits that report silver about 0.13 to 0.14% |
| Gold | Placers lead; porphyry and iron oxide types drop out | Placers gave 87 to 88% of the world's gold in 1848–75 (*De Launay*); see [Amounts between minerals](#amounts-between-minerals). Free gold needs no crushing, so placers [dominated early production](https://consensus.app/papers/details/w:f8f80186-f5e3-4e2b-9e68-672c6bb3081f/?utm_source=claude_desktop) in most Australian goldfields. Porphyry ore holds 0.1 g/t |
| Copper | Weathered and sediment-hosted ore lead | Bronze Age smelters in the Urals and Kazakhstan used [weathered ore and copper sandstone](https://consensus.app/papers/details/w:4113895f-cb62-4456-8c87-c9520ca54eda/?utm_source=claude_desktop) |
| | Sea-floor ore added | Such bodies have been worked [since prehistoric times](https://consensus.app/papers/details/w:a89972bf-e27f-48c7-ab7a-dbcf7530bc4d/?utm_source=claude_desktop). Its 15% is a judgement |
| Iron | Bog iron added; raw iron formation falls | Bog ore was widely worked in early [Central European](https://consensus.app/papers/details/w:82f3a092-c9ad-47e2-b7d6-dcd0151488ec/?utm_source=claude_desktop) smelting and reaches 45% iron. Raw iron formation is hard and poor (general knowledge, unsourced) |
| Lead | Veins and limestone rise over clastic | Coarse galena can be picked by hand; much clastic ore is too fine-grained (general knowledge, unsourced) |
| Nitrates | No change to the rule | Saltpetre from soil was the main source before Atacama mining began in the 1800s (general knowledge), so the sim's village source matters more than this field |

Tin, mercury, flint and coal keep their rules. Deep coal would be out of reach, but the model has
no depth for seams.

**Gold's shares rest on output figures.** Placers gave 87 to 88% of the world's gold in 1848–75
(*De Launay* 1908, p. 95, as cited by Spurr 1925). Most United States gold came from placers until
1873; California to 1965 was 64% placer (68.2 of 106.1 million ounces) and the Yukon basin about 98%
(*Koschmann & Bergendahl* 1968). Russia over its whole history is about 75% placer (*Kuznetsov et al.*
2022). Early miners worked mostly near the source, which the model scores as mountain-belt gold, so the
90% of placers is split 55 to rivers and 35 to belts. That split, and the 8 / 2 between the vein types,
is judgement.

### Amounts between minerals

Each `field_resource_*` is scaled on its own, so it says where a mineral is, not how much. The
minerals should also stand in set amounts to each other, held **on average across worlds**, so one
world can be rich in silver and another poor in gold. **Built in step 6:** one fixed factor per mineral,
`MineralParams.amount`, set on the three tuning worlds together and shipped in every world's manifest
(`resources.<name>.amount`); it is never rescaled per world. Summed over a world's land, each cell counted
as the fraction of land it is, field times factor is the output below on the average tuning world. On
single worlds gold comes to 15 to 23 t, silver 810 to 970 and iron 405,000 to 605,000. Iron uses 500,000
and coal 15 million (J, approved). Flint and nitrate have no factor (approved): their maps ship, and the
sim decides how much.

Pre-industrial output to base it on, tonnes a year. These are amounts mined, not what is in the ground:

| Mineral | Output | When, and source |
|---|---|---|
| Gold | about 18 | c. 1800 |
| Silver | about 880 | c. 1800. About 32 times gold by weight over 1493–1850 (Soetbeer's table, *Encyclopaedia Britannica*, 9th ed., vol. 16, p. 757); 22 to 50 times after 1740 |
| Mercury | about 1,150 | 1751–1800; 980 over 1801–50 (*Hylander & Meili* 2003, *Science of the Total Environment* 304, 13–27, Table 1). About 1.3 times silver and 60 times gold. China and Russia are unknown before the 1880s, so a minimum, probably close. Almadén gave 57%, Idrija 26% and Huancavelica 17%: three districts supplied the world. About 1.5 kg of mercury was used per kg of silver in Spanish American mining (1571–1660), which is why the two track each other |
| Tin | about 4,000 | c. 1800, from a weak secondary source |
| Copper | about 10,000 | Start of the Industrial Revolution (*Hong et al.* 1996) |
| Lead | about 100,000 | c. 1680 (*Settle & Patterson* 1980, *Science* 207, 1167, p. 1169); about 100 times silver |
| Iron | several hundred thousand | c. 1800; rough |
| Coal | 10 to 15 million | Britain alone, c. 1800 |
| Flint, nitrates | none found | |

These figures and the gold sources above came from a side chat. I have not checked them against the
originals.

### Why, and how far to trust each

**Copper, iron, gold.** Keep the existing rules and re-tune to the pre-industrial shares.
`bog_iron` is the one new iron type. It makes iron depend partly on climate and lowland instead
of invented iron provinces, which is an improvement. Using the new `wetland` field also steadied it:
it carries 35 to 46% of iron across the three worlds. Laterite is now mapped as a soil, on 16 to
18% of land, and was smelted in Africa and India (general knowledge, unsourced). I left it out
because ground that common would hide everything else.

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
The rock map now helps: 58 to 77% of tin's score falls on granite or metamorphic rock. On the `_cal`
worlds, before clustering, the rock term alone raised it from 21–28% to 47–56%.

What the belt does miss is patchiness: four regions gave about 85% of all tin. You chose to copy
that, so each world gets **four tin provinces holding 85% of its tin**:

- Smooth noise cuts the tin belts into patches, and the four richest keep their full strength.
  Letting the noise decide the number did not work: it left 8 to 24 patches, and the richest four
  held only 31 to 71%.
- Tin elsewhere is dimmed until the four hold 85%, which leaves it about a fiftieth of its
  strength. That is below the 0.1 mark everywhere, so most belts will look empty of tin.
- The four cover 3.1 to 5.5% of land, and the nearest two are 12 to 46 km apart. The richest
  holds 33 to 41% of the tin and the fourth 9 to 13%.
- I chose the patch size (J). Larger patches gave uneven worlds: at half this noise frequency,
  the four covered anything from 10 to 25% of land.

At least half of all tin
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
  The shipped type covers only the arc, with sliding as a stand-in for stretching.
  [Back-arc stretching](#2-back-arc-stretching) fixes both.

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
  hence the craton term. Those cratons rest on invented old belts.
- *Limestone-hosted*, inland of mountain belts. It needs both limestone and a
  foreland, and the model now has both. It covers 2.5 to 3.2% of land. *Leach* confirms the setting, and that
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
`epithermal_ls` overlap moderately (0.36 to 0.46, where 1 is identical), so those two will often
share ground. Serpentinite is part of the sea-floor slivers the rock map now shows, so the second type
favours them. Its share of mercury is the least steady split in the plan: 50 to 67%.

**Flint: weak to moderate.** Nodular chert is most common in limestone laid down
[below the reach of ordinary waves](https://consensus.app/papers/details/w:b900f52d-0339-4450-9399-9a9a16d91da5/?utm_source=claude_desktop)
and rare in shallow, rough water (sourced), so flint takes the lowest limestone,
as a stand-in for the deepest water.
*Maliva & Siever* weaken that rule: they find chert nodules in limestone from tidal flats to the
deep ocean, with no limit set by environment. What matters is how many siliceous sponges lived
there. They call the evidence for a sponge source firm in all six limestones they studied, and
rate volcanic silica as minor. [Others disagree](https://consensus.app/papers/details/w:4466a97f-8855-41bf-bc36-8094c178f859/?utm_source=claude_desktop).
The model has no sponges, so the depth rule stays as the best stand-in. The paper gives no figure
for how much limestone carries chert, so flint's area remains a judgement: 14% of land, or most of the limestone.

**Nitrates: the rule is good, the map will look wrong.** Atacama nitrate fell from the air
onto ground that then stayed rainless: the signature is lost
[above about 15 mm of rain a year](https://consensus.app/papers/details/w:c7e05a54-f367-480c-8a57-d165295db3d0/?utm_source=claude_desktop)
(sourced). The ore itself needs less still. The mining districts get under 3 mm a year, and the
deposits began when rain fell below 1 to 4 mm (*Reich & Bao*), so the score now peaks at 3 mm
rather than 5. Ground under 15 mm is 0.2 to 0.9% of land here. The districts lie in a lowland
between the coastal hills and the Andes. Mountain groundwater brought the iodine there, but the
nitrate itself came from the air. Whether the mountains also made the deposits richer is an open
question in the paper, so no mountain term is added yet. What the model cannot check is duration: the Atacama has been this dry for about 10 million years.

**Most of it is cold.** The subtropical dry belt is real but weak: median rain at 25–35° is 59 to 87%
of that at 35–45° on the three worlds. But only 10 to 14% of the ground under 15 mm is at or above 5 °C.
Cold nitrate is not absurd, since Antarctic dry valleys have
[concentrations at least as high](https://consensus.app/papers/details/w:1b8a1687-2a34-408b-a3fd-3d61fc2e72f7/?utm_source=claude_desktop)
as the Atacama's. But the mined ore is in a warm desert, so ground below 5 °C scores at 0.3 of
full strength (J). Warm ground then carries 13 to 34% of the score, so most nitrate will still be found
in cold deserts.

**The new salt flats do not help.** They looked like the missing closed basins, but on the three worlds none
of them gets under 15 mm of rain, so requiring one would leave no nitrate at all. They mark common
salt instead, which the sim can use directly. The other historical
source, **saltpetre**, formed from [human and livestock waste](https://consensus.app/papers/details/w:30f3b227-0e28-4e0a-b844-01aed99df49a/?utm_source=claude_desktop)
around villages in warm, seasonally dry places. It depends on population, so it belongs in the
sim.

**Coal: moderate on setting, weak on history.** Wetness is essential and warmth is not
([mineral-distribution.md](mineral-distribution.md), refs 19 to 25). Thick peat needs ground
that sinks slowly, [0.1 to 0.2 mm a year and not over 0.5](https://consensus.app/papers/details/w:deae343b-baaf-49d2-ab23-c0accc991b15/?utm_source=claude_desktop),
which is typical of forelands. Sinking must nearly match peat growth: the limit is 1.18 times it
(*Bohacs & Suter*). Passive margins, forelands and rifts can all meet that. The same paper calls
coastal plains the most important coal-forming areas, and shows the sea controlling the water
table at least 40 km inland. So the once-flooded plain scores 0.6. Forelands of old belts add 22 to 28% of
coal, so inland coalfields appear.
Earth's coal records where each plate sat 50 to 300 million years ago, so the rule asks whether
the ground was wet *then*, not today: 34 to 41% of coal lies on ground with under 500 mm of rain now.
It covers 14 to 15% of land, which may still be too much; tighten it in the viewer check. Peat, a separate
fuel, is now mapped in `soil`, on 1 to 3% of land.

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

None of the papers removes a gap in the model itself; the [new terrain](#what-the-new-terrain-supplies) is
what did that.

---

## What the prototype measured

A throwaway script, [deposit_rules.py](spikes/minerals/deposit_rules.py), runs every rule on the
three `_v3` worlds (seeds 42, 1 and 149, n=785). Its results are saved beside it. The version
that ran on the old worlds is at commit `cccfcdf`, and the results on the `_cal` worlds are at
`c7bb3aa`. The new terrain moved no type's coverage by more than about 0.02 points. Clustering moved
tin, and correcting back-arc stretching moved the epithermal types and hot-spring mercury.

| Type | Land scoring above 0.1 | Note |
|---|---|---|
| `tin_granite` / `placer_tin` | 0.4–0.7% / 0.03–0.06% | Before clustering, 5.1–5.9% and 0.1–0.3%. Placer tin is now only about 5 to 9 km² a world. Overlaps porphyry by only 0.01–0.04 |
| `vein_lead` | 15–16% | Broadest metal type, even after halving the band, which had covered 32–35% |
| `margin_lead` | 2.3–3.4% | Was 15–17% and outlined every passive coast. Now on sediment near a craton edge only, and mostly where salts formed |
| `rift_lead` | 0.8–1.3% | |
| `carbonate_lead` | 2.5–3.2% | |
| `epithermal_ls` / `epithermal_hs` | 1.7–2.2% / 2.6–5.9% | Before the stretching was corrected, 2.5–4.3% and 2.3–5.0% |
| `seafloor_copper` | 1.0% | The area is set by the rock map |
| `hot_spring_mercury` / `silica_carbonate_mercury` | 3.6–6.7% / 0.3–0.7% | |
| `bog_iron` | 1.3–2.4% | |
| `flint` | 13.6–13.8% | |
| `coal` | 14–15% | 18–19% before the drowned plain was held to exactly a fifth of the land and old belts were made patchy |
| `nitrate` | 0.1–0.8% | |

Every type appeared on every world. One set of weights per resource was fitted to all three, and
this is the furthest any type then strays from its share:

| Resource | Worst stray, points | Which |
|---|---|---|
| Lead | 4.5 | `carbonate_lead` |
| Tin | 6.1 | Both |
| Iron | 6.1 | `bog_iron` |
| Silver | 3.1 | `epithermal_ls` |
| Copper | 7.5 | `supergene_copper` |
| Gold | 4.7 | `placer_gold`, on the approved 55 / 35 / 8 / 2 |
| Mercury | 9.8 | Both; the limit is 10 |

Clustering tin barely touches silver: tin ore still carries 10% of it on each world. Three worlds are
few, so expect a wider spread on others.

**One byte is too coarse for some mixes.** Weights are set so that a small, rich type such as
placers can outscore a broad, weak one. The broad one is then squeezed into a few steps out of
255: the weakest type peaks at 1 in silver, under 1 in gold (`epithermal_hs`, at 2%) and 4 to 5 in copper
and iron. Most of their
ground would round to zero. **Done in step 6:** the fields are 16 bits. The weakest type, `epithermal_hs`
in gold, now peaks at 119 steps of 65,535. The ten fields add 11 MB to a 380 MB archive, compressed.

---

## What the new terrain supplies

Six of the eight additions this plan proposed are now in the generator, in whole or in part, and some
go further than the plan did, because they also shape the ground.

| Planned here | Now in the model | What it means for minerals |
|---|---|---|
| Belt widths in the scoring | `plate_params` is a required argument | The old maps' narrow belts are fixed |
| Past latitude | `plates.paleolatitude`; field for 100 million years ago | Coal, flint, limestone, salts |
| Old belts, and cratons between them | `fossil.py`: `fossil_belt_dist_km`, `fossil_subduction`, `craton` | Old belts cover 20 to 29% of land. They feed rocks and cratons, and now tin, lead veins and gold. Their upper side and the old rifts are exported too |
| Ocean-side or collision | `subduction`, `overriding_plate` | 70 to 77% of closing boundary on continents subducts. Arc ore stands on the upper plate only, and not in collisions |
| River-borne sediment | `sediment_m`, in metres | Basin fill is 3% of land, against 15.5% on Earth |
| Rock map | `rock`, which also sets how fast rivers cut | Limestone, granite and sea-floor slivers can host ore directly |
| Foreland, as a distance band | `foreland`, which also sinks the ground | Coal and limestone lead |
| Bog iron from monthly rain | `wetland`, on 4 to 9% of land | Bog iron |

**Subduction is still inferred.** Continents and plates are laid down independently, so 97 to 98% of
closing boundary has continent on both sides (measured on the old worlds). The model ranks each
boundary by its distance to ocean crust, with the 2 and 6 km limits this plan proposed. They are
judgements; *Bird* (below) would check them.

---

## What is still to build

### 1. Ore in old belts and old rifts

Much of Earth's tin, lead and coal lies along belts that stopped moving long ago. Old belts are
deeply worn, so they keep tin, lead veins, orogenic gold and coal forelands, and get no epithermal,
porphyry or mercury ore. Old rifts keep rift copper and rift lead.

Old tin and lead veins score 0.35 of present ones, and old gold half of that (J). Old belts then
carry 8 to 20% of tin, 22 to 33% of lead veins, and 52 to 56% of orogenic gold.

**An old belt is known only by where it ran,** so on distance alone a short one scored as a smooth oval
ringed by lead veins. Two pieces of invented noise now break that up (J):

- **A bend.** Each cell reads the old belts from a point about 1 km away (100 km on Earth), moving smoothly
  across the world. Rough noise, or a bend as wide as the belts, shredded the old rifts, which are under
  1 km wide. The ore then stands up to a bend away from the old belt's granite; that cost 1 to 3 points of
  the old ore lying on granite.
- **Strength along the belt,** half on average, gone in places and full in others, as rate does along a
  present belt. This is what cut old belts' share of gold from 67–73% to 52–56%.

**Built.** `minerals.belts` draws the old belts' axis, back-arc and vein bands and the old
rifts. New worlds export what it needs: `fossil_overriding` and `fossil_rift_dist_km`. The `_v3` worlds were made just
before, but both can be drawn again from the seed; everything that can be compared matches exactly.

**Limit:** nothing shows in the terrain. Old ore can sit on flat ground, as it does in Cornwall.

### 2. Back-arc stretching

On Earth the crust behind an arc stretches where the upper plate
[moves away from the trench](https://consensus.app/papers/details/w:8caf722d-ec4d-4501-a2e5-59af367ab74e/?utm_source=claude_desktop),
and shortens where it advances. The model has that motion. The stretched share is added to the
sliding share that already splits `epithermal_ls` from `epithermal_hs`, and extends
`epithermal_ls` into the back-arc at half strength (J). The source warns that some real trenches
break the rule.

**Built,** from `plates.plate_advance`, exported as `plate_advance`. Upper plates retreat along 19 to 24%
of subducting boundary, mostly slowly, so stretching affects 4 to 8% of arc ground.

**An earlier version of this plan said 28 to 30%, which was wrong.** The prototype averaged directions
across both sides of a boundary, which face opposite ways, and 44% of them ended up pointing back into
their own plate. Now the motions of the two plates add up to the closing rate, and a test checks it.

### 3. Past wet and salty belts

**Built,** from `plates.paleolatitude`. The poles the plates turn about are not exported, so scoring a saved
world draws its plates again from the seed, and refuses if the generator has since changed them.

- **Coal** scores where past latitude was wet: below about 15°, or 40 to 75°. Coal older than
  250 million years formed [near 25 °C with 1,300 mm of rain](https://consensus.app/papers/details/w:25dec7f1-0ba7-45c1-95b8-f971f0109428/?utm_source=claude_desktop),
  and later coal at 0 to 21 °C with 900 mm. The latitude limits are my reading of that (J). Old
  forelands use 300 million years ago, the rest 100.
- **Salts**, which help rift copper and clastic lead, score at past latitudes of about 10 to 40°,
  [where they have formed for 300 million years](https://consensus.app/papers/details/w:929697aa-1d66-49d6-b44a-bb46525357fb/?utm_source=claude_desktop).

**Limit:** plates keep their present outlines and never change course, so this gives plausible
latitudes, not a history.

### 4. Ore tied to the rock map

**Built.** `seafloor_copper` is the ophiolite class itself. Tin favours granite and metamorphic rock, and one
mercury type favours ophiolite. Other rocks keep 0.3 (J), because the rock map shows only what is at
the surface.

### What only a deeper change would fix

| Change | Would fix | Why not now |
|---|---|---|
| Plates simulated through time | Gap 1 fully, and the invented old belts and cratons | A different project |
| Plate edges drawn to coasts | Gap 2: real Andes-type margins | Moves every mountain range |
| A second air layer in the climate | Gap 3: warm deserts dry enough for nitrate | Three cheaper tries [failed](terrain-algorithms.md) |

**Drawing plate edges to coasts is the one I would do first.**

---

## Build order

Steps 0 (the belt width) to 6 are done.

| Step | Work | Effort | Done when |
|---|---|---|---|
| 1. New worlds | Generate three at n=785 with the current generator, one at a time. **Done 2026-12-14** | Machine time | The terrain is no worse than on the `_cal` worlds (below) |
| 2. Inputs | Pass the old belts' upper side, old rifts and upper-plate motion to the scoring, and export them; back-arc, vein and fault bands. **Done 2026-12-14** | Small | Values rebuilt from a saved seed match the exported ones |
| 3. Boundary metals | Tin (both) and its provinces, mercury (both), `vein_lead`, `seafloor_copper`, back-arc stretching; old belts added to `orogenic_gold`, and so to its placers. **Done 2026-12-14** | Medium | Tin peaks 3.1 km inland of porphyry; four provinces hold 85% of it; mercury is zero on high-uplift ground; nothing from an arc on the lower plate |
| 4. Sedimentary types | `rift_lead`, `margin_lead`, `carbonate_lead`, `flint`, `coal`, `bog_iron`; rift copper moved to past latitude and old rifts. **Done 2026-12-14** | Medium | Flint and `carbonate_lead` never score off limestone; coal is zero at past latitudes of 15–40° and above 75°; bog iron is zero off `wetland` |
| 5. Nitrates and silver | `nitrate`; silver from existing and lead types. **Done 2026-12-14** | Small | Nitrate is zero above 15 mm and on ice |
| 6. Tune and export | One re-tune of all types to the pre-industrial shares; seven new `field_resource_*` fields, all ten at 16 bits; one factor per mineral for the [amounts between them](#amounts-between-minerals); weights, manifest, viewer check, README. **Done 2026-12-14** | Medium | Each type within 10 points of its share on every tuning world |

**Step 3 on the three worlds:** four provinces hold 85% of the tin, mercury is zero where uplift is at its
maximum, and no arc ore stands on a lower plate. With uplift and rock held the same, tin peaks 3.1 km inland
of porphyry. On the worlds it averages 2.0 to 2.8 km, since uplift, rock and the provinces shape it too.

**Step 3 changed the shipped gold map,** and step 6 will change copper, iron and gold again. With the old
weights, old belts would have pushed orogenic gold to 58 to 67% of the map, so gold was re-tuned to the same
modern shares. The pre-industrial ones still wait for step 6.

**Step 4 on the three worlds** meets all its conditions, and the types cover what the prototype said they would.
It changed the shipped copper map: old rifts and past latitude raised rift copper to 32 to 47% of it, so
copper was re-tuned to its modern shares too. Rift copper is now steadier, at 17 to 27% of copper against 15 to 35%.

**First look at the maps.** Coal fills broad basins, lead follows rifts and coasts, and flint follows low
limestone. Old belts were drawn as smooth ovals, and are now bent and patchy ([above](#1-ore-in-old-belts-and-old-rifts));
gold and copper were re-tuned again for that. `margin_lead` outlined most of the world's passive coasts; that
was fixed after step 6 (below).

**Step 5 on the three worlds:** nitrate is zero wherever rain reaches 15 mm, and on ice, lakes and rivers.
It covers 0.1 to 0.8% of land, and warm ground holds 13 to 34% of it. Silver is a fourth resource in
`minerals.resources`, tuned to its shares: no type strays more than 3 points. It is not exported yet,
because `margin_lead` peaks under one step of a byte.

**Step 6 on the three worlds:** every type is within 8.3 points of its pre-industrial share on every
world; copper's rift and supergene ore stray most (7.6) and mercury was set by hand to get under 10. Porphyry
and iron oxide gold are gone from gold. The viewer has no resource modes, so the check was made on maps
drawn from the fields of `world_42_v3`.

**Lead along the coasts, fixed after step 6.** Weak `margin_lead` outlined most passive coasts: it scored
above 0.01 on half the land, because continents here are only tens of kilometres across. It now takes the
two limits the sources give outright, where rift lead takes them as shares. It needs a craton edge, since
every giant sediment-hosted deposit is within 200 km of thick lithosphere, and it keeps 0.15 without salts,
since over 85% of the younger clastic ores formed where evaporation is high (*Leach*). It must also be on
sediment. That leaves broken stretches of coast, on 16% of land above 0.01 and 2.3 to 3.4% above 0.1.
Lead and silver were re-tuned: lead strays at most 4.1 points, silver 3.0. What remains broad in the lead map
is the lead veins. Gathering coastal lead further into a few invented basins was tried and left out: it cut
it to 4% of land on noise alone.

**The new worlds are as good as the `_cal` ones, and miss the same targets.** They were made because
the `_cal` worlds predate the whole-run sinking limit, the savanna rule and the salt flats. They use
the same settings: `--preset continents --target-land-fraction 0.35 --continental-fraction 0.39
--crust-frequency 1.1`.

| | Target | `_cal` (42 / 1 / 149) | `_v3` (42 / 1 / 149) |
|---|---|---|---|
| Highest peak, m | 1,800–2,600 | 2,425 / 1,850 / **3,637** | 2,441 / 1,841 / **3,633** |
| River profile (per-basin θ) | 0.24–0.34 | 0.339 / 0.340 / **0.345** | 0.324 / **0.362** / **0.354** |
| River length against area (Hack *h*) | 0.50–0.60 | 0.561 / 0.575 / 0.543 | 0.559 / 0.563 / 0.545 |
| Ice, % of land | 8–16 | 8.7 / **7.8** / **16.4** | 8.7 / **7.8** / **16.4** |
| Lakes, % of land | 1–4 | **0.61** / **0.63** / **0.30** | **0.59** / **0.72** / **0.27** |
| Wetland, % of land | 4–8 | 4.4 / 4.6 / **8.7** | 4.4 / 4.6 / **8.8** |

Bold is outside the target. The only real change is the river profile on seed 1, which was right on the
limit and is now past it. No mineral rule reads it.

Two worlds made the same day, `world_42_v2` and `world_1_v2`, used the wrong land settings (29% land,
not 35%). Do not use them.

The scoring also needs these fields. All are in worlds made from now on, and the `_v3` worlds lack only
`fossil_overriding`, `fossil_rift_dist_km` and `plate_advance`, which step 6 can redraw from the seed: `rock`, `wetland`, `foreland`,
`fossil_belt_dist_km`, `fossil_subduction`, `fossil_overriding`, `fossil_rift_dist_km`, `plate_advance`, `boundary_type`, `margin_class`, `elevation`, `glacier` and `lake_mask`. Ten fields at 16 bits
come to 123 MB a world before compression, against 18 MB for today's three.

---

## Gaps in the underlying model

None of these prevents a field. Each makes one worse, and they are ordered by how much.

| # | Gap | Hurts | Plan's stand-in | What a real fix takes |
|---|---|---|---|---|
| 1 | **No plate history.** One snapshot plus one invented older set | Coal, limestone lead, iron, flint, nitrates | Past latitude and old belts | Large: simulate plates through time |
| 2 | **Plate edges ignore coasts,** so subduction is a ranking by distance | Tin, silver, copper, mercury | The model's `subduction` | Large: draw plate edges to the coasts |
| 3 | **Little warm, rainless ground.** The subtropical dry belt is weak | Nitrates | Cold ground at 0.3 | Medium to large: climate circulation |
| 4 | **Iron formation is invented,** from noise inside the cratons | Iron | Bog iron carries 40% | Needs gap 1 |
| 5 | **Little back-arc stretching,** since trenches stay put and only slow upper plates retreat | Silver, gold | [Plate motion](#2-back-arc-stretching) | Needs trenches that move |
| 6 | **No sea-level history** | Flint, coal | Low ground joined to the sea | Medium, but needs gap 1 to be meaningful |
| 7 | **Rocks have no depth.** The map shows the surface only | Coal (seams and rank), lead, tin | Rock as a preference, not a rule, for tin and mercury | Large: layered rock |
| 8 | **No magma chemistry** (how evolved or oxidised the granite is) | Tin, gold against silver richness | Invented provinces for tin; none for gold and silver | Melt source and chemistry along each belt |
| 9 | **No heat flow, hot springs or faults** | Mercury, silver veins | Plate edge stands in for the fault | Medium |
| 10 | **No closed-basin lakes,** and no salt flat in the driest ground | Nitrates | Dry climate alone | Known limit, in the README |
| 11 | **No ocean life, so no sponge silica** | Flint | None | Medium |
| 12 | **Compressed relief:** depth is a rank, not metres | All depth-sorted types | Depth windows | By design |
| 13 | **No people, livestock or caves** | Saltpetre | Left to the sim | Belongs in the sim |

Closed since the first version: belt width in the scoring, rock types, river deposition, foreland sinking, and
arc against collision belts. Sea-floor slivers now exist, so sea-floor copper can be built.

Three things stay unplaceable whatever is done short of gap 1: Almadén-type mercury, the
Witwatersrand gold basin, and the giant craton-edge iron oxide copper-gold bodies.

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
    much land was flooded, to check the fifth of land used for the coal plain.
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
    The lengths of subduction and collision boundaries on Earth, to check the model's 2 and 6 km limits.

---

## Decisions taken

All were yours, on 2026-12-14.

| # | Question | Decision |
|---|---|---|
| 1 | Re-tune copper, iron and gold to the pre-industrial shares, changing the maps that ship now? | Yes |
| 2 | Nitrates in cold deserts? | Yes, off the ice, at 0.3 strength below 5 °C |
| 3 | Saltpetre in the generator? | No. The sim places it, because it knows where people and animals are |
| 4 | Cluster tin into a few rich provinces, as on Earth? | **Yes**, against my default. The provinces are invented; their number and 85% share copy *Lehmann* |
| 5 | Accept ore belts on flat ground? | Yes. Old belts stay invisible in the terrain |
| 6 | When to make new worlds? | **Before building**, not after as I had proposed, one at a time |
| 7 | Gold shares | **55 / 35 / 8 / 2** for rivers, mountain belts, and the two vein types, approved in a side chat. They replace my 50 / 30 / 12 / 8 |
| 8 | Should the minerals have amounts relative to each other? | **Yes**, from research, holding on average across worlds, not exactly in each. The method is still to design: see [Amounts between minerals](#amounts-between-minerals) |

## Evidence quality

Tin, mercury, nitrate, coal and lead settings rest on papers I have read in part or in full.
The flint, limestone and existing copper, iron and gold rules still rest mostly on abstracts. Silver's
shares rest on a published table. The other pre-industrial shares are judgements: the sources
support the direction of each change, not its size. Old belts, and the cratons between them, are
invented, and so are the tin provinces. The strengths given to ore in old belts and off its host rock are judgements.

The prototype shows that the rules cover plausible amounts of ground and can be balanced on three
worlds. It does not show that the maps look right: nobody has viewed them. It is kept in [spikes/minerals](spikes/minerals/common.py)
with its results, so the figures can be measured again.
