# 04 — Configuring the agent population without code, and proving the metrics follow it

Written 2026-11-06. Investigation and design only: no project file was changed, no simulation was run and no cluster job was submitted. Two small CPU-only probes were run against the framework's profile-loading code (no LLM, no network); their results are quoted where used.

Conventions in this note:

- Paths without a prefix are relative to `examples/internet/`. `FW/` stands for `packages/agentsociety/agentsociety/` (AgentSociety 1.5.6, installed editable from this repository, so the source in the repo is the code that runs).
- **Read in the code** means I opened the file and the line numbers are current. **Proposed** means it does not exist yet.
- Three terms are used throughout. The **brief** is the plain-language markdown document a non-programmer writes. The **spec** is the strict, machine-checked population file a run actually consumes. The **sampler** is the CPU program that turns a spec into one row per agent.
- All numbers inside example briefs and specs are made up for illustration. They are not statistics about any real population.

---

## 1. Summary and recommendation

**How I read the goal.** A domain researcher describes a target population in a plain document. The system builds the agent population from it. For several such descriptions, the run's metrics are shown to match the statistics of the corresponding real population. That is the validity argument for the simulator. Two other readings are possible and the design below serves both, but they change what the "proof" is, so please confirm (open question 1):

- *Sample-versus-population reading:* a run with N agents drawn from a population description behaves like the whole described population, at any N. This fits the fact that the note sits under `scaling/`. Section D.5 covers it as the "scale ladder".
- *Hand-it-to-an-assistant reading:* "provide a .md file to the LLM" may mean literally giving the brief to an interactive assistant, which then writes the configuration. Section C.1 covers this as compile variant (b).

**What the code does today (section A).**

- Only six profile fields are sampled: name, gender, age, education, occupation, marriage status, each independently and uniformly from lists hard-coded in the framework (`FW/cityagent/memory_config.py:36-88`). Home and work are uniform over every area of the map. Income, consumption level, personality and city are constants ("unknown", 5000).
- Device ownership, website interests and the social graph are drawn inside Python with hard-coded probabilities (`utils/ict_devices.py:186-240`, `internetagent.py:980-991`, `utils/social_network.py:33-46`). Daily routines per occupation and age are prose inside the plan prompt (`utils/prompts.py:86-98`).
- Nothing is seeded except the social graph, so the same configuration gives a different population on every run.
- There is no per-agent LLM call to generate profiles. Profiles are sampled on CPU, which is what scaling needs. There is one LLM call per agent at start-up to set initial need levels (`FW/cityagent/blocks/needs_block.py:198-202`).
- The framework already has the right entry point: `AgentConfig.memory_from_file`, a JSON-lines file with one profile per agent. It has three traps that the probes confirmed (A.6).

**Recommendation.** Build one strict spec format (YAML, validated) and one deterministic sampler, and feed the framework through `memory_from_file`. Put the markdown brief and an LLM "compiler" in front of the spec as the non-coder entry point. This is option 3 from the task, with one firm condition: **the spec is the only thing a run reads, and the only thing a reviewer needs to audit**. The LLM is run once, offline, and its output is confirmed by the author in plain language before any run.

**Is the simpler option better? Partly, and the build order should reflect it.**

- For the *proof*, option 1 (edit the spec directly) is sufficient. The LLM compiler adds no evidence. It is a convenience layer worth about two days of work on top of roughly five days of core that every option needs.
- For the *usability requirement* as stated, hand-edited YAML is the option non-coders get wrong most often, and a deterministic markdown parser (option 2) turns into a private mini-language that breaks on the first "about a third". The LLM front-end is the right answer to that requirement.
- So: build the spec, validator, sampler and plain-language read-back first, and run the first validity experiments with hand-written specs. Add the LLM compiler last. If the non-coders turn out to be comfortable with spreadsheets, three CSV tables plus the same validator is a credible replacement for the compiler (open question 3).

**The proof (section D)** separates two claims that are easy to merge:

1. *Population conformance:* the generated agents match the spec. This is checked on CPU in seconds, before any LLM call, and with quota allocation it holds exactly up to rounding.
2. *Behavioural fidelity:* the simulated behaviour matches reference data for that population. This needs runs, several seeds, and reference data that only you can supply (open question 2).

Between them sits the experiment that needs no real data and is the most direct test of "metrics behave like their population": pure-group runs, mixed runs, and a dose-response series, with predictions written down before the runs.

---

## 2. A. How agents are configured today

### A.1 The path from configuration to an agent (read in the code)

1. `internet.py:61-108` builds a `Config` in Python. The citizen block is `AgentConfig(agent_class=InternetAgent, number=agent_count, memory_config_func=memory_config_internetagent, memory_distributions=copy.deepcopy(DEFAULT_DISTRIBUTIONS), blocks={...})` at `internet.py:76-89`.
2. At `engine.init()`, the framework adds two distributions for every citizen, `home_aoi_id` and `work_aoi_id`, each a uniform choice over all area ids of the map (`FW/simulation/simulationengine.py:832-843`, ids from `:366`).
3. For each agent it calls `memory_config_internetagent(distributions, class_config)` (`internet_memory_config.py:10-46`), which calls the framework's `memory_config_societyagent` (`FW/cityagent/memory_config.py:91-579`) and adds three fields: `has_internet`, `ict_devices`, `current_day_info`. Each call draws fresh values from the distributions (`FW/agent/memory_config_generator.py:487-510`, called at `simulationengine.py:877`).
4. `InternetAgent.__init__` draws interests and known websites (`internetagent.py:131-132`). On the first step it draws devices from age and occupation (`internetagent.py:426-436`).
5. After `engine.init()`, `internet.py:127-128` seeds a social graph with `seed=0`.

### A.2 Where each attribute comes from

| Attribute | Source today | Location | Kind |
|---|---|---|---|
| name | uniform over 26 English first names | `FW/cityagent/memory_config.py:37-66` | framework default, replaceable through `memory_distributions` |
| gender | uniform Male/Female | `memory_config.py:67` | same |
| age | uniform integer 18–65 | `memory_config.py:68` | same |
| education | uniform over 5 levels | `memory_config.py:69-71` | same |
| occupation | uniform over Student, Teacher, Doctor, Engineer, Manager, Businessman, Artist, Athlete, Other | `memory_config.py:72-84` | same |
| marriage_status | uniform over 4 values | `memory_config.py:85-87` | same |
| home, work | uniform over all map areas, independently | `simulationengine.py:832-843`; used at `memory_config.py:545-566` | hard-coded in the framework |
| income, currency | constants 5000 and 30000 | `memory_config.py:485-498` | hard-coded |
| consumption, personality, city, residence, race, religion, skill | constant `"unknown"` | `memory_config.py:450-526` | hard-coded |
| background_story | constant `"No background story"` | `memory_config.py:534-540` | hard-coded |
| work_skill | `random.choice` over a Pareto-derived list built at import | `memory_config.py:16-23`, `:202` | hard-coded |
| initial need levels | constants 0.9 / 0.9 / 0.4 / 0.6, then overwritten by one LLM call per agent | `memory_config.py:105-132`; `FW/cityagent/blocks/needs_block.py:181-224` | hard-coded plus LLM |
| devices owned | probabilities by age and occupation: smartphone 95% under 70, laptop 80% and desktop 30% for five "work" occupations, laptop 95% for students, tablet 40% for artists, desktop 80% if nothing else | `utils/ict_devices.py:205-238`, called at `internetagent.py:429-433` | hard-coded in the example |
| interests | 3–5 random website categories, each scored 0–10 | `internetagent.py:980-991` | hard-coded |
| known websites | random sites from the chosen categories | `internetagent.py:993-1016`, data in `utils/websites.py:1` (13 categories, mostly Polish sites) | hard-coded |
| social network | random graph, average 4 contacts, 55% friend / 15% family / 30% colleague | `utils/social_network.py:33-46`, built at `:65-105` | hard-coded, seeded with 0 from `internet.py:128` |
| weekday | day 0 is Monday | `internetagent.py:27`, used at `:216-222` | hard-coded |
| routine by occupation and age | prose in the plan prompt | `utils/prompts.py:86-98` | hard-coded prompt text |

The distribution types the framework supports are choice (with optional weights), uniform integer, uniform float, normal, and constant (`FW/agent/distribution.py:20-38`, `:41-68`). The "normal" type clamps values to its bounds instead of truncating, so probability mass piles up at the minimum and maximum (`distribution.py:304-310`).

### A.3 Which attributes actually reach the model

| Prompt or code path | Profile fields used | Location |
|---|---|---|
| Plan generation (every plan) | consumption, occupation, age, device text, internet status, weekday | `utils/prompts.py:64-66`, `:71-72`, `:82` |
| Guidance selection (every plan) | consumption, occupation, age | `FW/cityagent/blocks/plan_block.py:24-26`, `:196-198` |
| Initial need levels (once per agent) | gender, education, consumption, occupation, age, income | `FW/cityagent/blocks/needs_block.py:13-18` |
| Emotion and attitude updates | gender, age, race, religion, marriage status, residence, occupation, education, personality, consumption, income, skill | `FW/cityagent/blocks/cognition_block.py:125-129` |
| Chat reply decision | gender, occupation, personality | `utils/prompts.py:221-223`, filled at `internetagent.py:790-794` |
| Website choice for a device action | top three interests | `internetagent.py:503-507` |
| Which device is used | owned devices | `internetagent.py:449-483` |
| Movement between home and work | home and work area | `utils/mobility_block_custom.py:155-170`, `:202` |
| Who can be messaged | social network | `internetagent.py:774-778` |

So the attributes that drive behaviour are **age, occupation, devices, home, work, social contacts and interests**, plus the routine prose in the prompt. Gender and education matter weakly. Consumption, income and personality are read by several prompts but are always the same constant, so they carry no information today.

### A.4 Run-level parameters

| Parameter | Value | Location | Kind |
|---|---|---|---|
| Agent count | 100, overridable by `AGENT_COUNT` | `internet.py:48` | environment variable |
| Steps | 288 of 5 minutes, overridable by `N_STEPS` | `internet.py:49`, `:111`, loop at `:137-140` | environment variable; the `workflow` in `:94-101` is not what drives the loop |
| Start time | 06:00 | `internet.py:103` | hard-coded |
| Map | `agentsociety_data/beijing.pb`, a central-Beijing extract built by `generate_map.py` at the repo root | `internet.py:71-73` | hard-coded; it is the only map file present |
| Weather, temperature, workday flag | framework defaults ("sunny", "23C", workday) | `FW/environment/environment.py:52-62` | config field, not set by the example |
| LLM | PLGrid, Bielik-11B, concurrency 2000, timeout 60 | `internet.py:51-58` | hard-coded; `throughput_test.py` builds a vLLM variant |
| Sampling temperature | framework default 1; 0.7 for website choice; no seed is passed | `FW/llm/llm.py:121`; `internetagent.py:553` | hard-coded |
| Need decay rates and thresholds | 0.15 / 0.08 / 0.05 / 0.1 per hour; thresholds 0.2 / 0.2 / 0.2 / 0.3 | `FW/cityagent/blocks/needs_block.py:138-145` | constructor defaults, same for every agent |
| Antennas | grid over ±30 km, range 5 km | `utils/antennas.py:14-19`, `:253-300` | hard-coded |
| "At home" radius | 500 m | `utils/home_wifi.py:17` | hard-coded |
| Institutions (firms, banks, government) | none: `default()` only adds them when the class is the string `"citizen"` | `FW/cityagent/__init__.py:125-153`; `FW/cityagent/initial.py:92-94` skips binding | consequence of using a custom class |

### A.5 What the framework already offers, and where it stops

- **Typed configuration classes** (pydantic): `Config`, `AgentsConfig`, `AgentConfig`, `ExpConfig`, `EnvConfig`, `MapConfig`, `LLMConfig` (`FW/configs/__init__.py:36-84`, `FW/configs/agent.py:26-64`).
- **YAML or JSON configuration files** through the command line: `agentsociety check`, `agentsociety run`, `agentsociety ui` (`FW/cli/cli.py:80`, `:151`, `:242`). The repository root has a minimal `config.yaml`.
- **Per-agent profile files**: `memory_from_file` takes `.json` or `.jsonl`, one object per agent, with a required `id` (`FW/agent/memory_config_generator.py:537-581`; ids checked at `simulationengine.py:646-661`). `home` and `work` may be given as plain area ids, and `social_network` as a list of relations (`memory_config_generator.py:605-613`). CSV is a TODO in the source (`:577`).
- **Distribution-based profiles**: `memory_distributions`, a field name mapped to a distribution (`FW/configs/agent.py:61-64`).
- **Web UI**: upload and download of profile files, and "agent templates" with choice, uniform-integer and normal distributions per field (`docs/01-get-started/04-webui.md:106-155`; `FW/webapi/models/agent_template.py:14-40`, `:92`).
- **Upstream documentation** (read through Context7 for `agentsociety.readthedocs.io`) matches the repo's `docs/03-config/04-agent.md` and `docs/02-development-guide/02-profile.md`. It documents the profile file and `memory_from_file`, and gives no YAML example for `memory_distributions`.

Limits that matter here:

- **The YAML and web-UI routes cannot load this example.** Classes named in a file are resolved through the `agentsociety_community` package (`FW/cli/cli.py:296-323`; warning in `docs/03-config/04-agent.md`). `InternetAgent` and the four custom blocks are not registered there, which is why `internet.py` builds the config in Python.
- **There is no population generator.** The framework samples each field independently. It has no groups, no conditional distributions, no joint constraints, no seed, and no report of what was generated. The upstream answer to "realistic population" is a hand-built profile file (the docs point to downloadable examples on the project website, which I did not check).
- **Example-specific attributes are outside the framework entirely**: devices, interests and the social graph.

### A.6 Findings that shape the design

Numbered so later sections can refer to them.

1. **No seed.** Sampling uses the global `random` module (`FW/agent/distribution.py:220`, `:245`, `:305`; `utils/ict_devices.py:197`; `internetagent.py:985-990`). Probe: seeding `random` makes the framework's profile sampling repeatable, but device and interest draws happen later, interleaved with other random calls during the run, so seeding globally is not a dependable fix.
2. **Fields are independent.** The stored profiles of past runs contain combinations such as a 22-year-old married engineer with a college degree; nothing ties age to occupation. (Seen in the `as_<exp_id>_agent_profile` tables of `agentsociety_data/sqlite.db`.)
3. **The prompt and the population disagree.** The plan prompt has rules for "Retired", "Unemployed", "Self-employed" and "Elderly (65+)" (`utils/prompts.py:90-93`, `:98`). The occupation list contains none of those, and age stops at 65 (`memory_config.py:68`, `:72-84`). The `age >= 70` branch of device assignment is unreachable (`utils/ict_devices.py:208`). Conversely Athlete, Artist, Businessman and Other have no rhythm rule, which matches the skew recorded in `metrics/findings.md:70-103`.
4. **Interests do not reach the plan prompt.** The template writes `{{agent.interests}}`, `{{agent.known_websites}}` and `{{agent.is_browsing_internet}}` (`utils/prompts.py:73-75`). The formatter only substitutes `${profile.x}`, `${status.x}` and `${context.x}` (`FW/agent/prompt.py:164-200`), so these three lines reach the model as literal text. Read from the code; prompts are not logged, so I could not confirm it from a run. Interests do reach website selection (`internetagent.py:503-507`).
5. **The random-browsing path is dead code.** `_handle_website_browsing` (`internetagent.py:852-869`) is never called. All traffic comes from `device_usage` fields in plans and from chat messages.
6. **`memory_from_file` fails with this example's memory function.** Probe: with a profile file and no distributions, `generate()` raises `ValueError: No distribution configured for field: name`, because `memory_config_societyagent` samples every field before the file values are merged in (`memory_config.py:425-530`). The config validator forbids passing distributions together with a file (`FW/configs/agent.py:73-78`). The built-in `"citizen"` string avoids this by assigning distributions after validation (`FW/cityagent/__init__.py:64-70`). A custom class has to supply the fallback itself.
7. **Unknown keys in a profile file are dropped silently.** Probe: a row with an extra key `ict_devices_owned` loads without error and the key is absent from the agent's memory. Only attributes declared by the memory function survive the merge (`memory_config_generator.py:607-622`).
8. **A profile file without an explicit `number` yields one agent.** Probe: `AgentConfig(memory_from_file=...)` has `number == 1` by default (`FW/configs/agent.py:38`), and the generator truncates the file to that many rows (`memory_config_generator.py:456-461`). A three-row file produced one agent.
9. **Two quadratic costs block 100k–1M agents.** The from-file path calls `agent_data.index(agent_datum)` once per agent (`simulationengine.py:667`). Measured on this machine: 5.8 s for 20,000 rows, which extrapolates to about 2.4 minutes at 100,000 and about 4 hours at 1,000,000. `seed_social_network` loops over all agent pairs (`utils/social_network.py:72-73`), which is 5×10¹¹ iterations at one million.
10. **What a run records about its population is thin.** The framework stores name, gender, age, education, occupation and marriage status per agent in `as_<exp_id>_agent_profile`, and the configuration as YAML in `as_experiment.config` (`simulationengine.py:208-209`, `:917-948`). Devices, interests and home areas are not stored. The device, position and plan logs carry `agent_id` but no demographics, so no metric can be split by group today. `run_fullday.sh` writes no manifest; `throughput_test.py:145` writes a small `run_meta.json`.
11. **Geography and language are mixed.** The map is central Beijing, the website list is mostly Polish, the names are English, and the model is Polish. Any reference population has one geography. `metrics/evaluation_methods_research.md` §8 already says absolute location metrics are only comparable when geographies match.
12. **No agent can shop, because there are no institutions (added 2026-11-21).** With no bank agent (A.4, last row), the monthly economy plan raises `IndexError` at `bank_id = bank_id[0]` (`FW/cityagent/blocks/economy_block.py:443`) on every agent's first tick. `EconomyBlock.before_forward` catches it and logs `EconomyBlock MonthPlanBlock: list index out of range` (`:349-354`): 100 such lines in the 2026-10-10 run, 1,000 in each 1,000-agent run. The plan is what sets the monthly consumption budget (`:548`), so `to_consumption_currency` keeps its default 0.0 (`memory_config.py:248-251`) and `ConsumptionBlock` refuses every consumption step (`:206-220`) with "I have passed the monthly consumption limit". Counted: 712 of 792 failed steps in the day run, 890 of 951 and 1,208 of 1,799 in the two 1,000-agent runs. The refused step lasts 0 minutes instead of 20, and the refusal text enters the log that the needs evaluation reads. A population spec that sets income, or one that adds firms and a bank, has to deal with this; today every agent's economy is inert. Not verified: whether consumption works with a positive budget and an empty firm list. Evidence: `06_aga_review_and_call_audit.md` section 5.4.
13. **Routing ignores who the agent is (added 2026-11-21).** The top-level dispatcher's prompt contains the step's intention text and the block descriptions only: no profile, and not the planner's step type, which renders as `Don't know` (`FW/agent/prompt.py:101-104`). The same text gets the same block in 92–95% of calls whatever the agent. Any per-group difference in behaviour has to come through the plan, the durations, the places and the chat, not through routing. Evidence: `06` section 5.2.

---

## 3. B. Design options for a non-coder path

All four options need the same core: a spec schema, a validator with plain-language messages, a deterministic sampler, a plain-language read-back of what will be generated, and the wiring into the example. I estimate the core at about five working days (section 7). The options differ only in what the author touches.

**Scaling is a property of the sampler, not of the front-end.** In every option the population is drawn on CPU from the spec. Measured: one million agents with six attribute draws take 0.07 s in numpy. No option calls an LLM per agent. Today's code does not either (A.1).

| | 1. Edit the spec directly (YAML or CSV tables) | 2. Markdown with fixed headings and tables, parsed by code | 3. Free-form markdown compiled by an LLM into the spec | 4. Hybrid: recommended |
|---|---|---|---|---|
| What the author writes | the spec itself | a document that follows a template exactly | a document in their own words | a document from a template with tables for numbers and prose for the rest; or the spec directly |
| Extra build effort beyond the core | about 0.5 day (template, guide) | 2–3 days (parser, line-accurate errors, tests), then upkeep for every new phrasing | 1.5–2 days (prompt, schema-constrained output, grounding check) | same as 3 |
| Error risk for non-coders | high for YAML (indentation, quoting, colons); low for CSV in a spreadsheet | medium: any deviation from the convention is an error, and the fix is to learn the convention | low to write; the risk moves to *silent misreading* by the model | as 3, reduced by tables and the grounding check |
| Same input gives same population | yes: spec plus seed | yes | the brief-to-spec step is not repeatable; spec plus seed is | yes from the spec onward |
| Can a reviewer see the exact numbers used | yes, they are the file | yes, after reading the parser's rules | yes, in the compiled spec, provided runs never read the brief | yes |
| Handles "about a third", "mostly phones" | no | no | yes, but as an inference that must be confirmed | yes, flagged as inferred |
| Free-text routines and habits | awkward in YAML, impossible in CSV | yes, as a quoted block | yes | yes |

### Option 3 examined critically

What is right about it: it matches the stated requirement, it tolerates the way domain people actually write, and with a strict intermediate schema the LLM cannot affect a run except through a file a human has confirmed.

What is wrong with it, and what each weakness requires:

- **The model fills gaps with its own beliefs.** A brief that does not mention tablets will still get a tablet ownership rate unless the compiler is prevented from inventing one. Requirement: every value in the spec carries a status. `stated` means the brief says it and the spec quotes the passage. `default` means the brief is silent and a documented default was used. `inferred` means the model interpreted vague wording. Inferred values block a run until the author confirms them.
- **The model can misread or "correct" a number.** Requirement: a mechanical check, with no LLM involved, that every `stated` number appears in the passage it cites. This is cheap and catches the worst failure.
- **It is not repeatable.** Compiling the same brief twice can give two specs. Requirement: compile once, commit the spec, record the brief's hash, the model and the prompt version inside it, and never recompile silently. Reproducibility is promised from the spec onward and nowhere earlier.
- **It adds a dependency the proof does not need.** A reviewer of the validity claim reads the spec and the evidence report. The brief and the compiler are outside the evidence chain. This is a point in favour of the design, and also the reason not to build the compiler first.
- **Model choice.** The project's own code comments record Bielik-11B on PLGrid returning a bare `{}` and unrequested keys under schema-constrained output (`utils/needs_block_custom.py:82-84`, `:189-190`). A compile step should use a stronger model than the simulation does. It runs once per brief, so cost is irrelevant.
- **Confidentiality.** If a brief embeds unpublished reference data, sending it to an external model may not be allowed. Requirement: reference tables live in CSV files that the brief only names; the compiler never reads them.

### Recommendation

Option 4, built in this order: spec and validator, sampler and population report, wiring, hand-written specs for the first experiments, then the LLM compiler. Option 2's convention survives as advice in the brief template ("put numbers in tables"), because tables make the grounding check reliable, but nothing depends on the author following it.

Two cases where I would recommend the simpler option instead:

- If only you and one or two technical colleagues will ever write configurations, stop after the hand-written spec. The compiler would be unused.
- If the non-coders work in spreadsheets, replace the compiler with three CSV tables (groups, devices, reference figures) and a text file per group for the routine. That is option 1 without YAML, has no model in the loop, and costs about a day.

---

## 4. C. Concrete proposal

Everything in this section is proposed.

### C.1 Files and flow

```
populations/<name>/
  brief.md               written by the author (optional: a spec can be written by hand)
  spec.yaml              the population specification; the only input to a run
  review.md              plain-language read-back of spec.yaml, generated, signed off by the author
  reference/*.csv        reference curves and tables named by the spec
  profiles.jsonl         one row per agent, generated by the sampler
  population_report.md   conformance of profiles.jsonl to spec.yaml (claim 1 in section D)

brief.md --compile (LLM, once, offline)--> spec.yaml --validate--> review.md --author confirms-->
spec.yaml --sample (CPU, seeded)--> profiles.jsonl + population_report.md --run--> logs/<label>/
logs/<label>/ + spec.yaml + reference/ --evidence report--> logs/<label>/evidence/
```

The compile step has two interchangeable forms:

- (a) a script, `tools/population.py compile brief.md`, that calls a model with schema-constrained output;
- (b) no script: the author gives `brief.md` and a short instruction file to an interactive assistant, which writes `spec.yaml` and then runs the validator.

Both produce the same file and go through the same validator and read-back, so the choice can be made later.

### C.2 The spec schema

Top level:

| Field | Type | Rule |
|---|---|---|
| `spec_version` | integer | must be 1 |
| `name` | short identifier | letters, digits, underscore; used in paths |
| `description` | text | free |
| `population.size` | integer ≥ 1 | number of agents |
| `population.seed` | integer | fixes the sampled population |
| `population.allocation` | `quota` or `random` | `quota` (default) rounds shares to whole agents; `random` draws independently |
| `calendar.start_weekday` | monday … sunday | replaces `internetagent.py:27` |
| `calendar.start_time` | HH:MM | replaces `internet.py:103` |
| `calendar.days` | number > 0 | with 5-minute steps gives the step count |
| `geography.map` | name of an installed map | today only `beijing` exists |
| `geography.home_areas` | `uniform`, or a table of area group and weight | `uniform` is today's behaviour |
| `groups` | list, at least one | see below; shares must sum to 1 |
| `social` | block | contacts and mixing, see below |
| `reference` | list, may be empty | reference figures for section D |
| `provenance` | map from field path to status | written by the compiler; optional in a hand-written spec |
| `source` | block | brief file name and hash, compiler model, prompt version, date |

Each group:

| Field | Type | Rule |
|---|---|---|
| `id` | short identifier | unique |
| `label` | text | shown in reports |
| `share` | number in (0, 1] | all shares sum to 1 within ±0.005 |
| `attributes.age` | distribution | integers; result within 0–110 |
| `attributes.gender`, `education`, `occupation`, `marriage_status`, `consumption` | distribution over text values | categorical or constant |
| `attributes.income` | distribution | non-negative |
| `devices.smartphone`, `laptop`, `desktop`, `tablet` | probability 0–1 each | share of the group owning one; missing means 0 |
| `interests` | map from website category to score 0–10 | category must exist in `utils/websites.py` |
| `interest_noise` | integer 0–5 | per-agent variation added to scores; default 2 |
| `routine` | text, at most 600 characters | inserted verbatim into the plan prompt for this group's agents |

Allowed distributions, chosen so that each has an obvious plain-language reading:

| `dist` | Parameters | Constraint | Read-back wording |
|---|---|---|---|
| `constant` | `value` | — | "always X" |
| `categorical` | `values`: map from value to probability | probabilities sum to 1 within ±0.005, each in [0, 1] | "55% Female, 45% Male" |
| `uniform_int` | `min`, `max` | min ≤ max | "any age from 19 to 26, equally likely" |
| `bands` | list of `{min, max, share}` | bands do not overlap; shares sum to 1 | "20% aged 18–24, 35% aged 25–39, …" |
| `truncated_normal` | `mean`, `sd`, `min`, `max` | sd > 0; min < max | "around 42, most between 32 and 52, never outside 25–60" |

`bands` is there because age pyramids and income tables are published that way. `truncated_normal` truly truncates, unlike the framework's normal distribution (A.2).

The `social` block: `contacts_per_person` (default 4, today's value), `within_group_share` (share of a person's contacts drawn from their own group, default equal to random mixing), `kinds` (categorical over friend, family, colleague; default 0.55 / 0.15 / 0.30, today's values), `seed`.

Each `reference` entry: `id`, `metric` (a name from the metric registry in D.4), `scope` (`all` or a group id), one of `value` or `file`, `unit`, `source` (citation text), `sample_size` (if known), `role` (`tune` or `check`, explained in D.3), and optionally `tolerance`.

Deliberately left out of version 1: constraints across groups such as "52% women overall" (the read-back shows the implied overall figures instead; fitting to marginals by iterative proportional fitting is a later extension), joint device ownership, and anything under 18 (nothing in the prompts handles children).

### C.3 An example brief

This is what a non-coder would write. The template would ship with these headings, but none is mandatory.

```markdown
# Population brief: Kraków, term-time weekday, student-heavy

Author: A. Researcher, 2026-11-06
City: Kraków. One day, a Tuesday, starting at 06:00.
Number of people to simulate: 1000.

## Who lives here

| Group | Share | Age | Women | Occupation |
|---|---|---|---|---|
| Students | 35% | 19–26 | 55% | Student |
| Office workers | 30% | 25–60, most around 40 | 50% | Office worker |
| Shift workers | 10% | 20–60 | 40% | Healthcare / shift worker |
| Retirees | 20% | 65–85 | 60% | Retired |
| Not working | 5% | 20–60 | 50% | Unemployed |

## Devices they own

| Group | Smartphone | Laptop | Desktop | Tablet |
|---|---|---|---|---|
| Students | 98% | 90% | 10% | 15% |
| Office workers | 97% | 75% | 30% | 25% |
| Shift workers | 95% | 50% | 25% | 15% |
| Retirees | 70% | 20% | 30% | 15% |
| Not working | 90% | 45% | 25% | 10% |

## A normal weekday

- Students: classes from about 08:00 to 14:00, then free. Evenings out or studying. Bed after midnight.
- Office workers: leave home around 07:30, work 08:30–16:30 at the office, shopping on the way back.
- Shift workers: about a third work nights (22:00–06:00), the rest days.
- Retirees: up early, errands and a walk in the morning, home in the afternoon, bed by 21:30.
- Not working: no fixed hours; errands and job search during the day.

## What they do online

Students are mostly on social media and streaming. Office workers use work tools
during the day, news and shopping in the evening. Retirees read news and recipes,
a few garden. I have no information on the other two groups.

## Friends and contacts

About 4 regular contacts each. Students mostly know other students.

## Figures to compare against

| What | Who | Value | Source | Use |
|---|---|---|---|---|
| Share of people online in each hour | everyone | reference/online_by_hour.csv | operator dataset, Tuesdays | check |
| Trips per person per day | everyone | 2.1 | city travel survey | check |
| Share using the internet on a given day | Retirees | 45% | national ICT survey | tune |
```

### C.4 The compiled spec

Abridged: two groups shown in full, the other three follow the same pattern.

```yaml
spec_version: 1
name: krakow_weekday_student_heavy
description: Kraków, term-time Tuesday, student-heavy mix
source:
  brief: brief.md
  brief_sha256: 9c1f…            # filled by the compiler
  compiled_by: {tool: population.py 0.1, model: <model id>, prompt_version: 3, date: 2026-11-06}

population: {size: 1000, seed: 20261106, allocation: quota}
calendar:   {start_weekday: tuesday, start_time: "06:00", days: 1}
geography:  {map: beijing, home_areas: uniform}

groups:
  - id: students
    label: Students
    share: 0.35
    attributes:
      age:             {dist: uniform_int, min: 19, max: 26}
      gender:          {dist: categorical, values: {Female: 0.55, Male: 0.45}}
      occupation:      {dist: constant, value: Student}
      education:       {dist: constant, value: High School}
      marriage_status: {dist: constant, value: Not married}
    devices: {smartphone: 0.98, laptop: 0.90, desktop: 0.10, tablet: 0.15}
    interests: {social_media: 9, movies: 7, music: 7}
    routine: >
      Classes from about 08:00 to 14:00, then free. Evenings out or studying.
      Bed after midnight.

  - id: retirees
    label: Retirees
    share: 0.20
    attributes:
      age:             {dist: uniform_int, min: 65, max: 85}
      gender:          {dist: categorical, values: {Female: 0.60, Male: 0.40}}
      occupation:      {dist: constant, value: Retired}
      education:       {dist: constant, value: High School}
      marriage_status: {dist: categorical, values: {Married: 0.5, Widowed: 0.5}}
    devices: {smartphone: 0.70, laptop: 0.20, desktop: 0.30, tablet: 0.15}
    interests: {news: 8, food: 6, gardening: 3}
    routine: >
      Up early, errands and a walk in the morning, home in the afternoon,
      bed by 21:30.

  # office_workers, shift_workers_day, shift_workers_night, not_working: same shape.
  # A group has one routine text, so "about a third work nights" becomes two groups
  # (shares 0.067 and 0.033), and that split is listed for confirmation in review.md.

social:
  contacts_per_person: 4
  within_group_share: {students: 0.7}
  kinds: {friend: 0.55, family: 0.15, colleague: 0.30}
  seed: 20261106

reference:
  - {id: online_by_hour, metric: online_share_by_hour, scope: all,
     file: reference/online_by_hour.csv, unit: share of people,
     source: "operator dataset, Tuesdays", role: check}
  - {id: trips_per_day, metric: trips_per_agent_mean, scope: all, value: 2.1,
     unit: trips per person per day, source: "city travel survey", role: check}
  - {id: retirees_online_daily, metric: share_with_any_device_action, scope: retirees,
     value: 0.45, source: "national ICT survey", role: tune}

provenance:
  groups.students.share:            {status: stated,   line: 11, quote: "| Students | 35% | 19–26 | 55% | Student |"}
  groups.students.devices.laptop:   {status: stated,   line: 21, quote: "| Students | 98% | 90% | 10% | 15% |"}
  groups.students.interests:        {status: inferred, line: 39, quote: "Students are mostly on social media and streaming."}
  groups.students.attributes.education:       {status: default}
  groups.retirees.attributes.marriage_status: {status: inferred, note: "not in the brief"}
  groups.office_workers.attributes.age:       {status: inferred, line: 12, quote: "25–60, most around 40"}
  groups.shift_workers.interests:   {status: default,  note: "brief says no information"}
  geography.map:                    {status: default,  note: "no Kraków map is installed"}
```

### C.5 What the author sees back

`review.md` is generated from the spec by code, with no LLM, so it always says exactly what the sampler will do. Excerpt:

```
You asked for 1000 people on a Tuesday starting at 06:00, for one day.

  Students          350 people   aged 19–26, any age equally likely   193 women, 157 men
  Office workers    300 people   aged 25–60, most between 32 and 48   150 women, 150 men
  Shift, days        67 people   aged 20–60                            27 women,  40 men
  Shift, nights      33 people   aged 20–60                            13 women,  20 men
  Retirees          200 people   aged 65–85                           120 women,  80 men
  Not working        50 people   aged 20–60                            25 women,  25 men

Across everyone this gives 52.8% women and 91.4% smartphone owners.
Compare these two figures with what you know about the city.

PLEASE CONFIRM — these were interpreted from your wording, not stated as numbers:
  1. Students' online interests: social media 9/10, films 7/10, music 7/10
     (from: "Students are mostly on social media and streaming.")
  2. Office workers' age: bell-shaped around 40 with spread 8 (from: "25–60, most around 40")
  3. Shift workers: 33 of the 100 get the night routine (22:00–06:00) and 67 the day routine
     (from: "about a third work nights"). In the compiled file this is two groups.
  4. Retirees' marital status: half married, half widowed (your brief does not say)

NOT IN YOUR BRIEF — the standard value was used:
  - Education for all groups: High School
  - Online interests of shift workers and people not working: none set; they will pick sites at random
  - Map: no Kraków map is installed. The run will use the central-Beijing map.
    Distances and places cannot be compared with Kraków data; times of day and counts can.
```

### C.6 Validation rules and the messages a non-coder sees

Errors stop the pipeline. Warnings are listed in `review.md` and do not stop it. When the spec came from a brief, messages cite the brief's line.

| Rule | Level | Message |
|---|---|---|
| Group shares sum to 1 | error | "The group shares add up to 95%, not 100% (Students 35, Office workers 30, Shift workers 10, Retirees 20). Add the missing 5% to a group, or add another group." |
| Probabilities of a categorical sum to 1 | error | "For Retirees, gender adds up to 110% (Female 60%, Male 50%). These must add up to 100%." |
| Probability within 0–1 | error | "Students, laptop: 900% is not a possible share. Did you mean 90%?" |
| Range ordering | error | "Office workers, age: the lowest age (60) is above the highest (25). Swap them?" |
| Known attribute | error | "'Favourite colour' is not something the simulation uses. It can use: age, gender, education, occupation, marital status, income, consumption level, devices, interests, daily routine." |
| Known website category | error | "'Gaming' is not one of the site categories. Available: food, work tools, sport, e-commerce, art, fashion, social media, movies, books, travel, news, music, gardening." |
| Known map | warning | as in the read-back above |
| Group yields at least 30 agents | warning | "Not working is 5% of 100 people, which is 5 people. Results for this group alone will be mostly noise. Simulate at least 600 people, or merge it into another group." |
| Age under 18 | error | "Students, age 16–26: the simulation only models adults. Use 18 or above." |
| Occupation has a routine | warning | "Shift workers have no daily routine text. The model will guess one from the word 'Healthcare / shift worker'." |
| A group owns no devices | warning | "Nobody in 'Not working' owns a device, so this group will produce no internet traffic at all. Is that intended?" |
| `stated` number is in its quote | error | "The compiled file says 90% of students own a laptop and cites line 21, but that line does not contain 90. Check the compiled file against your brief." |
| No unconfirmed `inferred` values | error at run time | "4 values were interpreted from your wording and are not yet confirmed. See 'PLEASE CONFIRM' in review.md." |
| Reference entry names a known metric and group | error | "'Trips per person' is asked for the group 'Pensioners', but no group has that name. Did you mean 'Retirees'?" |
| Reference curve has the right shape | error | "reference/online_by_hour.csv has 23 rows; an hourly curve needs 24 (hours 0 to 23)." |

### C.7 The sampler

- **Input:** `spec.yaml`. **Output:** `profiles.jsonl` with one row per agent: `id` (1..N), `group`, the six framework profile fields, `consumption`, `income`, `home`, `work`, `owned_devices`, `interests`, `daily_routine`, and `social_network`.
- **Quota allocation (default).** Group sizes come from the shares by largest-remainder rounding. Within a group, each categorical attribute and each device is assigned to the rounded number of agents and then shuffled. The realised shares therefore equal the spec up to one agent per cell, at any N. This removes sampling noise from the comparison between configurations, which matters at 100 agents.
- **Random allocation (optional)** for when independent draws are wanted, for example to study sampling variance.
- **Seeding.** One generator per (group, attribute), derived from `population.seed` and the pair's names. Adding an attribute or a group does not change the values already drawn for the others. Same spec and seed give a byte-identical file; the file's SHA-256 is written to the report.
- **Social graph.** Each agent draws its contacts directly (a fixed number per agent, own group with probability `within_group_share`), which costs time proportional to N times contacts, in place of the all-pairs loop of finding 9.
- **Scale.** Drawing attributes for one million agents is well under a second in numpy (measured: 0.07 s for six attributes). Writing a million JSON lines should take tens of seconds; I did not measure it. The sampler is not the bottleneck at any size discussed. The framework's loader is (finding 9), and needs the one-line fix listed in C.8 above roughly 50,000 agents.

### C.8 Where it plugs in

| Change | Location | Why |
|---|---|---|
| `build_config` takes a population directory; `AgentConfig` gets `memory_from_file=<dir>/profiles.jsonl` and `number=<row count>`, and drops `memory_distributions` | `internet.py:61`, `:76-80` | findings 6 and 8: the row count must be passed explicitly |
| Agent count, start time and map come from the spec; `AGENT_COUNT` stays only as a guard that must equal the file's row count | `internet.py:48`, `:71-73`, `:103` | one source of truth |
| Remove `seed_social_network`, or keep it only when the file has no `social_network` | `internet.py:127-128`; `utils/social_network.py:49-105` | the graph comes from the file (the framework parses it at `memory_config_generator.py:612-613`) |
| Memory function falls back to the default distributions for fields the file will overwrite | `internet_memory_config.py:16` | finding 6 |
| Declare new attributes `group`, `owned_devices`, `interests`, `daily_routine` | `internet_memory_config.py:19-41` | finding 7: undeclared keys are dropped |
| Devices are read from `owned_devices`; the age-and-occupation rule remains only as a fallback for a file without the field | `internetagent.py:426-436`; `utils/ict_devices.py:186-240` | devices become data |
| Interests are read from memory during the lazy initialisation, not drawn in `__init__` | `internetagent.py:131-132`, `:145-146`, `:980-1016` | interests become data |
| Weekday offset comes from the spec | `internetagent.py:27` | calendar |
| The occupation and age rhythm block is replaced by `${profile.daily_routine}`; the general rhythm stays | `utils/prompts.py:86-98` | finding 3; routines become data |
| The three `{{agent.…}}` placeholders become `${profile.interests}` and are otherwise removed | `utils/prompts.py:73-75` | finding 4 |
| `run_fullday.sh` takes the population directory, copies `spec.yaml` and the hashes into the run directory, and writes the manifest | `run_fullday.sh:28-36`, `:47` | C.9 |
| Replace `agent_data.index(agent_datum)` with an enumerated index | `FW/simulation/simulationengine.py:646-671` | finding 9; a change to your fork of the framework, needed only for large runs |
| Optional: initial need levels sampled from the spec instead of one LLM call per agent | `FW/cityagent/blocks/needs_block.py:198-224`; the subclass is in `utils/needs_block_custom.py` | removes N LLM calls at step 1; behaviour change, so decide separately |
| New: `tools/population.py` (validate, review, sample, compile), `metrics/population_check.py`, `metrics/scorecard.py` | new files | sections C and D |

A `populations/legacy_default/spec.yaml` that reproduces today's distributions (A.2) should be the first spec written. It lets the wiring be checked against the 2026-10-10 run before anything about the population changes.

I tested the from-file path only at the level of `MemoryConfigGenerator`. Whether file ids become agent ids end to end, and whether `InternetAgent` initialises cleanly from a file, is read from the code (`simulationengine.py:646-671`) and needs a 10-agent smoke run to confirm.

### C.9 How a run records which configuration produced it

Proposed `run_manifest.json` in every run directory, written before the first step and completed at the end:

- run label, start and end time, completion status, steps completed;
- git commit and whether the tree had uncommitted changes (it has today), plus a hash of the diff;
- `spec.yaml` SHA-256, `profiles.jsonl` SHA-256, brief SHA-256, population seed;
- agent count, step count, seconds per step, start time, map file and its hash;
- LLM provider, model, base URL, temperature settings, never the key;
- framework version, and the experiment id that links to `as_experiment` and `as_<exp_id>_agent_profile` in the database;
- guardrail totals and LLM error totals at the end.

`spec.yaml`, `review.md` and `population_report.md` are copied next to it. `profiles.jsonl` is copied for runs up to about 10,000 agents and referenced by hash above that. Because `logs/` is ignored by git and runs are archived by copying (`.gitignore`), the copy is what keeps a run self-describing.

---

## 5. D. Proving that the metrics behave like the population

### D.1 Two claims, and a third that sits between them

1. **Population conformance.** The agents that were created match the spec. CPU only, seconds, checked before any LLM call. It says nothing about behaviour.
2. **Behavioural fidelity.** What the agents did matches reference data about the real population the spec describes. Needs complete runs, several seeds and reference data.
3. **Configuration response** (between the two). When the spec changes in a known way, the metrics change in the predicted direction and by roughly the predicted amount. Needs runs but no real data.

A simulator can pass 1 and fail 2 (correct people, wrong behaviour), and it can appear to pass 2 for one configuration by tuning while failing 3. Reporting them separately is what makes the argument checkable.

### D.2 Checking population conformance

`metrics/population_check.py` (proposed) writes `population_report.md`:

- group sizes against shares; every categorical attribute and device against its probability, per group;
- for numeric attributes, the realised minimum, maximum and quantiles against the distribution;
- the implied overall figures (share of women, device ownership, age bands);
- social graph: contacts per person, share within group, kinds;
- home areas: how many agents share an area (this determines who shares a home router, `utils/home_wifi.py`);
- the file hash, and a re-sample to show the same seed gives the same hash.

With quota allocation the expected deviation is at most one agent per cell, and the report states pass or fail on that. With random allocation it reports a chi-square goodness-of-fit per categorical attribute and a Kolmogorov–Smirnov statistic per numeric one, with multiple-comparison correction as in `metrics/evaluation_methods_research.md` §9 step 6.

One more check belongs here because of finding 7: after `engine.init()`, read the attributes back from the agents and compare them with `profiles.jsonl`. This proves that what the sampler wrote is what the agents hold, and it costs no LLM call.

### D.3 What reference data a spec should carry

The spec's `reference` list names figures about the real population. Each has a **role**:

- `tune`: you may look at it while adjusting prompts or routine texts. It is calibration data and is not evidence.
- `check`: it is not looked at during tuning. Only these count as evidence.

This split matters more here than usual because of one trap. The group's `routine` text goes into the prompt. If the brief says "office workers work 08:30–16:30" and the reference says the share of people at work peaks between 09:00 and 16:00, agreement shows that the model follows instructions, which is weaker than showing that it behaves like the population. Any reference figure whose content is also stated in a routine text must be marked `tune`. The evidence report should list, per `check` figure, whether a routine text mentions it.

What form the reference takes decides how strong claim 2 can be:

| Reference available | What can be claimed | Noise floor |
|---|---|---|
| Individual-level records (operator or panel data, with or without demographics) | distribution-level agreement, per the full protocol of the research file §9 | real-versus-real subsamples at the same N |
| Published aggregates with sample sizes (survey tables, hourly curves) | agreement of means, shares and curves within the survey's sampling error | sampling error from the stated sample size, plus spread across seeds |
| Published aggregates without sample sizes | directional and order-of-magnitude agreement only | spread across seeds only; the tolerance must be fixed in advance |
| Nothing | only claims 1 and 3 | spread across seeds |

Per-group checks require reference figures by group. If the real data has no demographics, which is common for operator data, only population-level checks are possible and the group structure can be validated only through claim 3.

### D.4 Which metric is compared with which reference, and how

"Exists" means the quantity is already computed by the metrics code; the distances are not. None of `metrics/*.py` computes a divergence or a test today; they produce plots and the headline table `cmp_summary.csv` (`metrics/compare_runs.py:236-268`, `:522-540`). The right-hand column points to the section of `metrics/evaluation_methods_research.md` that justifies the choice, so nothing is re-derived here.

| Metric name (registry) | Computed from | Exists | Reference it needs | Distance | Research file |
|---|---|---|---|---|---|
| `online_share_by_hour` | device log; `compare_runs.py:211` | yes | share of people or devices active per hour | Jensen–Shannon divergence and Wasserstein-1 on the 24-value curve, plus mean absolute difference in percentage points | §2: JSD alone misses a shifted peak |
| `actions_by_hour` per action type | device log; `compare_runs.py:182` | yes | usage by category and hour | same | §2, §3 |
| `trips_by_hour`, `movers_by_hour` | position log; `compare_runs.py:199`, `:205` | yes | departure-time profile | same | §2 |
| `trips_per_agent`, share who never move | position log; `compare_runs.py:217`, `:249` | yes | trips per person per day; share immobile | Kolmogorov–Smirnov and Wasserstein-1 on the per-person distribution; difference of proportions | §1 (DailyLoc) |
| `trip_distance` | position log; `compare_runs.py:227` | yes | trip-length distribution, same geography only | KS and Wasserstein-1 on log distance | §1; §8 geography row |
| `purpose_share` | plan target on position events; `compare_runs.py:230` | yes | trip purposes or time use | total variation or JSD | §1 (itdType) |
| `site_category_share`, distinct sites, per-agent entropy | device log `website`; `compare_runs.py:233` | partly | traffic share by category; per-user diversity | total variation on categories; KS on per-user entropy; diversity ratio | §3 |
| `device_type_share` | device log `device_type` | no | share of sessions by device | total variation | §3 |
| `chat_per_agent`, `chat_by_hour` | device log `metadata.event`; `compare_runs.py:192` | yes | messages or calls per person; hourly profile | KS and Wasserstein-1; curve distances | §4 |
| `sleep_by_hour` | plan log; `compare_runs.py:133-168` | yes | time-use survey | curve distances | §2 |
| `share_with_any_device_action` | device log | no | daily internet use rate | difference of proportions | §3 |

For every metric the report gives the value with a bootstrap interval over agents, the spread across seeds, the reference with its own uncertainty, and the normalised score from the research file §9 step 10: 0 means as close as two real samples are to each other, 1 means as far as a naive baseline. Results are grouped by family and never collapsed into one number (same step). The pass rule and the bins are fixed in a file before the reference is opened (§9 step 0).

Splitting any metric by group needs one join: `agent_id` in the logs to `id` and `group` in `profiles.jsonl`. With a profile file the ids are fixed by the file, so the same agent has the same id in every replicate, which also allows paired comparisons across seeds.

If the reference is operator data, the simulated logs must first be passed through the observation model of the research file §8, since real records are produced by phone activity and not by movement. If the reference is a survey, the definitions must be aligned: "used the internet in this hour" in a survey is not the same event as "a plan step carried a `device_usage` field".

### D.5 Structuring the experiment across configurations

Write the predictions down before running. Each bullet is a separate, falsifiable test.

**1. Pure groups and mixtures.** Run each group alone (100% students, 100% retirees, and so on) and then mixed populations (for example 70/30 and 30/70).

- *Group invariance:* a group's own metrics inside a mixed run equal its metrics in the pure run, within seed noise.
- *Mixture consistency:* a mixed run's per-person metrics equal the share-weighted average of the pure runs.

Where these fail, the cause is either interaction between agents (chat is the only coupling in this simulator) or behaviour that depends on something other than the profile. Both outcomes are informative, and this is the most direct reading of "metrics behave like their population".

**2. Dose-response.** Change one number in steps and hold the rest fixed. Examples: smartphone ownership 95%, 60%, 30%; student share 10%, 30%, 50%, 70%. Prediction: the related metric moves monotonically, and for shares, along the line between the pure-group values. The slope is the magnitude check that Larooij and Törnberg found missing from every paper they reviewed (research file §7).

**3. Directional contrasts between realistic configurations.** Three specs that differ in known ways, for example A general, B student-heavy, C retiree-heavy. Predictions such as: C has a lower share online in every hour, an earlier evening decline and fewer night trips than A; B has more activity after 22:00 and a higher share of social and streaming actions. Each prediction is a row in the report with its outcome.

**4. Negative controls.** Change something that should not matter: the list of first names, the group labels, the population seed under quota allocation. Prediction: all metrics stay within seed noise. A simulator that reacts to names is reacting to the wrong things.

**5. Scale ladder.** The same spec at 100, 1,000 and, when throughput allows, 10,000 agents. Prediction: per-person metrics agree within intervals that narrow with N. Known N-dependent mechanisms to watch: agents per home area and therefore shared home routers, and antenna address sharing. This covers the sample-versus-population reading from section 1.

**6. Held-out validation.** Tune prompts and routine wording on configurations A and B and on `tune` figures only. Evaluate C, and all `check` figures, once, afterwards.

**Replicates and variance.** At least five run seeds per configuration (research file §9 step 1). Two sources of variance should be separated: the population draw (population seed) and the model (run seed). With quota allocation the first is small, so the budget goes to run seeds. The current code passes no seed to the model and uses temperature 1 (A.4), so replicates are independent repeats, not reproducible runs. If the vLLM server is used, a per-request seed would make them reproducible; I did not check whether the PLGrid endpoint supports one.

**Cost.** The 100-agent full day of 2026-10-10 took 4.5 hours and 27.2 million input tokens (`metrics/current_changelog.md`, section "Full-day run"). Three configurations with five seeds is 15 such runs: about 68 hours and about 410 million input tokens at that throughput. Pure-group and dose-response runs come on top. This is the practical limit on the design, and the reason to start with 100 agents, a reduced set of contrasts, and the self-hosted model once it works (`02_run_and_measure.md` reports no completed vLLM run yet).

**Run health first.** A run with known defects cannot support a fidelity claim. The 2026-10-10 run still had 13 agents that never moved, an afternoon nap in 20–27 agents and night-time trips (`metrics/current_changelog.md`). Every evidence report should state these counts, and the pass rule should say in advance how many are tolerated.

### D.6 The pipeline from configuration to report

```
1. write brief.md                     author
2. compile  -> spec.yaml              LLM, once; or write spec.yaml by hand
3. validate -> review.md              code; author confirms the inferred values
4. freeze metrics, bins, pass rule    before the reference data is opened
5. sample   -> profiles.jsonl         CPU, seeded
6. population_check -> report         claim 1; stop here if it fails
7. run x seeds -> logs/<label>_s<k>/  each with run_manifest.json
8. post-init read-back                agents' attributes equal profiles.jsonl
9. scorecard per run, then across seeds   claim 2 against reference/, by family and by group
10. experiment report across configurations   claim 3
```

Steps 2 to 6 and 8 need no LLM for the simulation and can be run by the author alone. Steps 7, 9 and 10 need compute.

### D.7 What the evidence report for one configuration contains

1. **Identity.** Spec name and hash, brief hash, code commit, model, seeds, agent count, steps, dates. Copied from the manifests.
2. **Population conformance.** The table from D.2 and its pass or fail.
3. **Run health.** Steps completed, LLM errors, guardrail firings by type (`metrics/guardrail_analysis.py`), agents that never moved, agents with no device action.
4. **Scorecard.** One row per metric: simulated value with interval, spread across seeds, reference value with its uncertainty and source, distance, noise floor, naive-baseline value, normalised score, role (`tune` or `check`), pass flag. Grouped by family.
5. **By group.** The same rows for each group that has a reference figure; group shares of each headline metric otherwise.
6. **Plots.** The existing by-hour plots with the reference curve drawn on the same axes.
7. **Limitations.** Which figures were tuned on, which routine texts overlap with which checks, geography mismatch, observation-model status, anything inferred in the spec.

The experiment-level report adds the prediction table for D.5 with outcomes, the mixture-consistency plot and the dose-response plots.

### D.8 What this cannot show

- Agreement on the listed metrics does not establish that the data can replace real data for re-identification research. The research file §6 sets a stricter test (how identifiable users are, and whether linkage methods rank the same way), which is separate from this note.
- A population spec fixes who the agents are. It cannot repair behaviour the simulator gets wrong for everyone, such as the afternoon nap.
- With aggregate reference data only, "matches the population" means "matches the published means and curves within a stated tolerance". It should be worded that way.

---

## 6. E. Prior art

"Read" means I fetched the primary source during this investigation. "Not verified" means the statement rests on memory or on the project's own research file.

| Work | How the population is specified | How it is validated | Status |
|---|---|---|---|
| **AgentSociety** ([arXiv 2502.08691](https://arxiv.org/abs/2502.08691)) | Profile of demographics and personality per agent. In the hurricane experiment, 1,000 agents with profiles sampled from census block group data (gender, age, race, income, home block group). UBI experiment based on the demographic distribution of Texas cities. Social network "provided and loaded by users". | Hurricane: trends compared with SafeGraph mobility; similar trend, deviations at the peak, no formal error metric. UBI: described as similar to the Texas outcome, no numeric comparison. | Read (HTML v1, sections 3, 4, 7) |
| **AgentSociety framework** | Profile JSON file or per-field distributions; see A.5. | none built in | Read (repo source, repo docs, upstream docs via Context7) |
| **OASIS** ([arXiv 2411.11581](https://arxiv.org/abs/2411.11581)) | Small runs: real X profiles, follow links and past posts through the API. Large runs: age, MBTI personality and profession sampled as independent variables from published statistics, then an LLM writes name, bio and persona from them. That it is one model call per user is implied by the prompt template and not stated outright. | Information spread on 198 real cascades: normalised RMSE around 30% on scale, depth and breadth. No reported check of generated profiles against population distributions in the parts I read. | Read (HTML v5, sections 2–3 and appendix E) |
| **AgentTorch**, "On the limits of agency in agent-based models" ([arXiv 2409.10568](https://arxiv.org/abs/2409.10568)) | 8.4 million agents for New York City with attributes from the 2022 American Community Survey at census resolution, discretised into bins. Behaviour is queried once per *archetype* (a combination of attributes), about 400 model queries per decision for the whole population. | Calibration to case and unemployment time series; correlation with Bureau of Labor Statistics data per borough; forecast error; five runs averaged. | Read (HTML) |
| **Concordia** ([arXiv 2312.03664](https://arxiv.org/abs/2312.03664)) | Agents are assembled from components and act in natural language through a Game Master. That agents are usually specified by natural-language backstories is from memory. | Not a population-validation framework, as far as I know. | Abstract read; the rest not verified |
| **Silicon samples**, Argyle et al., Political Analysis 31(3):337-351, 2023 (doi 10.1017/pan.2023.2; [arXiv 2209.06899](https://arxiv.org/abs/2209.06899)) | GPT-3 conditioned on one first-person backstory per real respondent, built from survey answers (race, gender, age, ideology, party ID, political interest, church, discussing politics, patriotism, state). Surveys: ANES 2012/2016/2020 and Rothschild et al. "Pigeonholing Partisans". | Four "algorithmic fidelity" criteria (social-science Turing test, backward continuity, forward continuity, pattern correspondence). Vote choice: tetrachoric r 0.90/0.92/0.94 vs ANES, but pure independents only 0.31/0.41/0.02. Study 3: Cramér V matrix across 11 items, mean difference 0.026. Explicitly aggregate-level only, no individual-level match. No numeric thresholds proposed. | Read (full paper, 2026-11-14) |
| **Park et al.**, 1,000-person agents ([arXiv 2411.10109](https://arxiv.org/abs/2411.10109)) | One agent per real interviewee. | Survey answers compared with the same person's own answers, normalised by test-retest consistency. | Not re-read; figures are in the research file §7 |
| **Independent evaluation of AgentSociety-style simulators** ([arXiv 2606.13835](https://arxiv.org/abs/2606.13835)) | — | Finds activity types roughly right; trip lengths, flows and dwell times wrong; unstable diversity. | Not re-read; from the research file §7, which itself read it at abstract level |
| **Homogeneity critiques** ([arXiv 2402.01908](https://arxiv.org/abs/2402.01908)) | — | LLM personas flatten within-group variation. | Not re-read; from the research file §7 |
| **Population synthesis** in transport modelling (iterative proportional fitting) | Fits a synthetic population to published marginal tables. | Marginals reproduced by construction. | Not verified; background knowledge, named as the extension path for C.2 |

What this means for the design:

- Every system that scales draws attributes from distributions on CPU. OASIS adds a model call only to write prose, and AgentTorch avoids per-agent model calls even for behaviour. The sampler in C.7 is in line with this, and adding per-agent LLM-written backstories would be a step away from it.
- AgentTorch's archetypes are the same idea as the groups in C.2, used there to save model calls and here to give non-coders a unit they can describe.
- None of the sources I read reports a population-conformance check or a configuration-response experiment. Validation is by trend or by a single error figure. Claims 1 and 3 in section D are therefore where this project can go beyond the systems it builds on.

---

## 7. Implementation plan and open questions

### Plan

Effort is in working days for one person who knows this code. Steps 1–5 are the core every option needs.

| # | Step | Effort | Done when |
|---|---|---|---|
| 1 | Spec schema as pydantic models; validator; plain-language messages; `review.md` generator | 1.5–2 | the example spec in C.4 validates; each row of C.6 has a test |
| 2 | Sampler with quota and random allocation; `population_report.md`; determinism test | 1.5–2 | same spec and seed give the same file hash; conformance table passes |
| 3 | `legacy_default` spec that reproduces today's distributions | 0.5 | its report matches A.2 |
| 4 | Wiring: memory function, `build_config`, devices, interests, weekday, prompt placeholders | 1–1.5 | a 10-agent, 12-step smoke run completes from a profile file and the post-init read-back matches |
| 5 | `run_manifest.json`; `run_fullday.sh` takes a population directory | 0.5 | a run directory is self-describing |
| 6 | Group-aware metrics: join by agent id, registry of D.4, distances, bootstrap, aggregation over seeds, scorecard | 2–3 | scorecard produced for the archived 2026-10-10 run with an empty reference list |
| 7 | First experiment: pure groups, one mixture, one negative control, 100 agents, 5 seeds | compute-bound | prediction table filled in |
| 8 | Brief template, author guide, LLM compiler with status tracking and the number-in-quote check | 1.5–2 | the example brief in C.3 compiles to a spec that validates, with its inferred values listed |
| 9 | Large-run items: sparse social graph in the sampler, loader fix in the fork, optional need-level sampling | 1 | 100,000 profiles load in minutes |

Steps 1–6 come to roughly 7–10 days before any experiment; step 8 can wait until a non-coder actually needs it.

### Open questions for you

1. **Which reading of the goal is right?** Matching a real population (my reading), a sample of N agents representing the described population, or both. This sets which experiments in D.5 are mandatory.
2. **What reference data do you have or expect?** Individual records or published aggregates; which country and city; which day type; whether it carries demographics; whether it may be stored in the repository. D.3 shows how much this limits the claim.
3. **Who are the non-coders, and what would they use?** If they have an assistant such as a chat model available, compile variant (b) needs no script. If they live in spreadsheets, CSV tables may beat the LLM compiler. May a brief be sent to an external model at all?
4. **Is putting routine descriptions into the prompt acceptable?** It is the only way a brief can influence daily rhythm, and it turns the related reference figures into tuning data (D.3). The alternative is to give agents only demographics and treat rhythm as something the model must get right unaided, which is a stronger test and will fit worse.
5. **Which city should the map be?** The spec can name a map, but only central Beijing exists. A map of the target city can be built with `generate_map.py`; without it, distance and place metrics stay out of the comparison.
6. **Which attributes matter for the re-identification goal?** If the real telecom data has no demographics, groups serve only to create realistic heterogeneity, and effort is better spent on device, routine and contact structure than on fine demographic detail.
7. **How many runs can you afford?** D.5 gives the cost of the minimal design at current throughput.
8. **May the framework fork be patched?** The loader fix in C.8 is one line in `FW/`. The vectorstore is already patched (`internet.py:10-17`), so there is precedent, but it is your call.
9. **Should people under 18 or agent names in the target language be supported?** Both are small additions to the spec and neither is in version 1.
10. **Should initial need levels stop being an LLM call per agent?** It removes N calls at start-up, which matters at scale, but changes behaviour and would need its own before-and-after check.
