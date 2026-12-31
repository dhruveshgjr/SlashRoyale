# Sim-to-Real Fidelity Audit

- Generated: 2026-12-31T21:22:47.193378+00:00
- Coverage source: `/Users/dhruveshgujar/Desktop/Slash_royale/artifacts/path_a/card_coverage/coverage.json` (regenerated=False)
- Engine data: `royalesim.EMBEDDED_CARDS_160635007_20261103_JSON` (cards=145, units=321, hero_forms=18, evolutions=45)
- Names.live available: True
- Bridge table sizes: {'FORM_ALIASES': 99, 'CARD_ALIASES': 23, 'ENTITY_CARD_ALIASES': 2}

## Overall: **PASS**

| Check | Result |
|---|---|
| `all_observed_cards_forms_resolvable` | **PASS** |
| `all_observed_hero_abilities_specified_or_unsupported` | **PASS** |
| `no_silent_unresolved` | **PASS** |

## Counts

| Scope | Distinct | Native | Alias | Variant stem | Unresolved | Engine present | Engine absent | Alias entries observed |
|---|---|---|---|---|---|---|---|---|
| Cards | 122 | 121 | 1 | 0 | 0 | 122 | 0 | 1 |
| Hero forms | 31 | 27 | 3 | 1 | 0 | 29 | 2 | 7 |
| Evo forms | 40 | 38 | 2 | 0 | 0 | 40 | 0 | 4 |

- Games scanned: 180
- Observed hero cards: 26 (with spec 25, explicitly unsupported 1, missing 0)
- Engine 16.635 abilities: 26 (specs 25, unsupported 1)
- Gaps: 15 {'high': 1, 'info': 2, 'low': 8, 'medium': 4}

## Key Flags / Defaults

| Component | Flag | Value | Gap? |
|---|---|---|---|
| live_pool_eval | hero_coding default | `off` | YES |
| live_pool_eval | snowstorm default | `off` | YES |
| live_pool_eval | opponent bridge enable_hero_abilities | `False` | YES |
| live_pool_eval | our legacy bridge enable_hero_abilities | `False` | no |
| firstlight_bridge_v2 | stage3_hero_coding default | `off` | YES |
| firstlight_bridge_v2 | snowstorm default | `off` | YES |
| firstlight_bridge_v2 | parent hero_coding forced | `['off']` | no |
| firstlight_bridge_v2 | parent enable_hero_abilities forced | `[False]` | no |
| firstlight_bridge | hero_coding default | `False` (normalized `off`) | YES |
| firstlight_bridge | enable_hero_abilities default | `False` | YES |

## Gaps

| Severity | Category | ID | Detail |
|---|---|---|---|
| medium | flag | `flag_live_pool_eval_hero_coding_off` | live_pool_eval hero_coding default is 'off'; corrected Stage-3 hero/evo coding only activates with --hero-coding on. |
| medium | flag | `flag_live_pool_eval_snowstorm_off` | live_pool_eval snowstorm default is 'off'; Snowstorm ability synthesis is opt-in via --snowstorm on. |
| high | flag | `opponent_bridge_enable_hero_abilities_disabled` | live_pool_eval constructs the opponent FirstLightBridge without enable_hero_abilities=True (default False), so opponent hero abilities are not modeled in sim while live opponents can cast them. |
| medium | flag | `flag_firstlight_bridge_v2_defaults_off` | firstlight_bridge_v2 defaults stage3_hero_coding='off', snowstorm='off'. |
| low | flag | `flag_firstlight_bridge_hero_coding_off` | FirstLightBridge constructor defaults hero_coding=False (normalized 'off') and enable_hero_abilities=False. |
| low | alias | `alias_card_MinionGiant` | Observed card 'MinionGiant' resolves via CARD_ALIASES -> 'LavaHound' (approximation, not a native FirstLight match). |
| low | alias | `variant_stem_hero_form_IceWizardHero` | Observed hero_form 'IceWizardHero' resolves implicitly via _variant_stems -> 'IceWizard' (no alias table entry). |
| low | alias | `alias_hero_form_IceWizardHeroFloatingCube` | Observed hero_form 'IceWizardHeroFloatingCube' resolves via FORM_ALIASES -> 'IceWizard' (approximation, not a native FirstLight match). |
| low | alias | `alias_hero_form_IceWizardHero_IceCube` | Observed hero_form 'IceWizardHero_IceCube' resolves via FORM_ALIASES -> 'Cannon' (approximation, not a native FirstLight match). |
| low | alias | `alias_hero_form_ElectroWizardHero` | Observed hero_form 'ElectroWizardHero' resolves via FORM_ALIASES -> 'ElectroWizard' (approximation, not a native FirstLight match). |
| low | alias | `alias_evo_form_ElectroGiant_EV1` | Observed evo_form 'ElectroGiant_EV1' resolves via FORM_ALIASES -> 'ElectroGiant' (approximation, not a native FirstLight match). |
| low | alias | `alias_evo_form_Giant_EV1` | Observed evo_form 'Giant_EV1' resolves via FORM_ALIASES -> 'Giant' (approximation, not a native FirstLight match). |
| info | engine_data | `engine_absent_TombstoneHero_broken_visual_dummy` | Observed 'TombstoneHero_broken_visual_dummy' is absent from embedded 16.635 card data and Names.live(); it is a live-only visual dummy prop filtered by _is_visual_dummy. |
| info | engine_data | `engine_absent_TombstoneHero_visual_dummy` | Observed 'TombstoneHero_visual_dummy' is absent from embedded 16.635 card data and Names.live(); it is a live-only visual dummy prop filtered by _is_visual_dummy. |
| medium | unsupported_ability | `unsupported_ability_GoldenKnight` | Observed hero card 'GoldenKnight' has an explicitly unsupported ability: held_until_dashing activation condition not representable by current spec fields |

## Hero Ability Coverage (observed)

| Hero card | Games | Status | Sources | Ability ID | Elixir | Unsupported reason | Forms |
|---|---|---|---|---|---|---|---|
| IceWizard | 107 | spec | hero_form, opponent_deck_card | IceWizardHero_ability | 2.0 |  | IceWizardHero, IceWizardHeroFloatingCube, IceWizardHero_IceCube |
| BarbLog | 46 | spec | hero_form, opponent_deck_card | BarbLogHeroAbility | 1.0 |  | BarbLogBarbarianHero |
| ElectroWizard | 45 | spec | hero_form, opponent_deck_card | ElectroWizardHero_Ability | 2.0 |  | ElectroWizardHero |
| Knight | 44 | spec | hero_form, opponent_deck_card | Knight_hero_Ability | 2.0 |  | KnightHero |
| MiniPekka | 37 | spec | hero_form, opponent_deck_card | MiniPekkHeroAbility | 1.0 |  | MiniPekkaHero |
| Tombstone | 34 | spec | hero_form, opponent_deck_card | Tombstone_hero_Ability | 5.0 |  | TombstoneHero, TombstoneHeroSkeleton, TombstoneHero_Monster_Passive, TombstoneHero_broken_visual_dummy, TombstoneHero_visual_dummy, TombstoneHero_Monster_Active |
| Bowler | 30 | spec | hero_form, opponent_deck_card | BowlerHeroAbility | 2.0 |  | BowlerHero |
| Valkyrie | 29 | spec | hero_form, opponent_deck_card | ValkyrieHero_Ability | 3.0 |  | ValkyrieHero |
| Balloon | 28 | spec | hero_form, opponent_deck_card | BalloonHero_Ability | 2.0 |  | BalloonHero, BalloonHero_Bomb |
| DarkPrince | 25 | spec | hero_form, opponent_deck_card | DarkPrinceHero_Ability | 3.0 |  | DarkPrinceHero, DarkPrinceHero_Mount, DarkPrinceHero_Walking |
| Wizard | 22 | spec | hero_form, opponent_deck_card | WizardHeroAbility | 1.0 |  | WizardHero, WizardHero_air |
| Musketeer | 17 | spec | hero_form, opponent_deck_card | Musketeer_hero_Ability | 3.0 |  | MusketeerHero, Musketeer_hero_DummyBuilding |
| MegaMinion | 16 | spec | hero_form, opponent_deck_card | MegaMinion_Teleport_Ability | 2.0 |  | MegaMinionHero |
| Giant | 15 | spec | hero_form, opponent_deck_card | GiantHero_Ability | 2.0 |  | GiantHero |
| Goblins | 12 | spec | hero_form, opponent_deck_card | GoblinHero_Ability | 1.0 |  | GoblinHero, GoblinHero_Flag_Building |
| ArcherQueen | 9 | spec | opponent_deck_card | ArcherQueenRapid | 1.0 |  |  |
| EliteArcher | 8 | spec | hero_form, opponent_deck_card | EliteArcherHero_Ability | 2.0 |  | EliteArcherHero |
| MightyMiner | 8 | spec | opponent_deck_card | MightyMinerLaneSwitch | 1.0 |  |  |
| IceGolemite | 7 | spec | hero_form, opponent_deck_card | IceGolemiteHero_Ability | 2.0 |  | IceGolemiteHero |
| Berserker | 6 | spec | hero_form, opponent_deck_card | BerserkerHeroAbility | 3.0 |  | BerserkerHero |
| LittlePrince | 6 | spec | opponent_deck_card | ChampGuardianAbility | 3.0 |  |  |
| SkeletonKing | 6 | spec | opponent_deck_card | SkeletonKing | 2.0 |  |  |
| GoldenKnight | 5 | unsupported | opponent_deck_card |  |  | held_until_dashing activation condition not representable by current spec fields |  |
| Monk | 4 | spec | opponent_deck_card | Deflect | 1.0 |  |  |
| BossBandit | 3 | spec | opponent_deck_card | BossBandit_ability | 1.0 |  |  |
| Goblinstein | 2 | spec | opponent_deck_card | goblinstein_ability | 2.0 |  |  |

Engine 16.635 ability cross-check: **PASS** (missing from specs/unsupported: [], unknown: [], field mismatches: 0)

## Alias Resolutions Used

### CARD_ALIASES

| Kind | Observed | Games | Resolution | Target | Mechanism |
|---|---|---|---|---|---|
| card | MinionGiant | 6 | alias | LavaHound | CARD_ALIASES |

### FORM_ALIASES

| Kind | Observed | Games | Resolution | Target | Mechanism |
|---|---|---|---|---|---|
| form | IceWizardHeroFloatingCube | 27 | alias | IceWizard | FORM_ALIASES |
| form | IceWizardHero_IceCube | 23 | alias | Cannon | FORM_ALIASES |
| form | ElectroWizardHero | 20 | alias | ElectroWizard | FORM_ALIASES |
| form | ElectroGiant_EV1 | 6 | alias | ElectroGiant | FORM_ALIASES |
| form | Giant_EV1 | 4 | alias | Giant | FORM_ALIASES |

### variant_stem

| Kind | Observed | Games | Resolution | Target | Mechanism |
|---|---|---|---|---|---|
| form | IceWizardHero | 27 | variant_stem | IceWizard | _variant_stems |

### All observed alias-table entries (even if exact native won)

- **CARD_ALIASES** (1): `MinionGiant` -> `LavaHound`
- **FORM_ALIASES** (11): `ElectroGiant_EV1` -> `ElectroGiant`, `ElectroWizardHero` -> `ElectroWizard`, `Furnace_EV1` -> `FirespiritHut`, `Giant_EV1` -> `Giant`, `IceWizardHeroFloatingCube` -> `IceWizard`, `IceWizardHero_IceCube` -> `Cannon`, `TombstoneHeroSkeleton` -> `Skeleton`, `TombstoneHero_Monster_Active` -> `Tombstone`, `TombstoneHero_Monster_Passive` -> `Tombstone`, `WizardHero_air` -> `Wizard`, `electro_dragon_ev1` -> `ElectroDragon`
- **ENTITY_CARD_ALIASES** (0): _none_

## Engine Data Absence (observed names not in embedded 16.635 / Names.live)

| Kind | Name | Games | Visual dummy | Bridge resolution | Target |
|---|---|---|---|---|---|
| form | TombstoneHero_broken_visual_dummy | 5 | True | native_exact | TombstoneHero_broken_visual_dummy |
| form | TombstoneHero_visual_dummy | 5 | True | native_exact | TombstoneHero_visual_dummy |

## Unresolved

- Cards: none
- Hero forms: none
- Evo forms: none
- Evo base cards: none

## Normalization / Mapping Rules

- **cards**: present in embedded 16.635 cards and/or Names.live(); bridge resolution native / alias (CARD_ALIASES) / unresolved.
- **forms**: present in embedded 16.635 name universe and/or Names.live(); bridge resolution native_exact / alias (FORM_ALIASES|ENTITY_CARD_ALIASES) / variant_stem (_variant_stems) / unresolved.
- **hero_abilities**: observed hero forms mapped to base card via live_pool_v2 tables, then HERO_ABILITY_SPECS or UNSUPPORTED_HERO_ABILITIES; engine ability blocks cross-checked field-by-field.

