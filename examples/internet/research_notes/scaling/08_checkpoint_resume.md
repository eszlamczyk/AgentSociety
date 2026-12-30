# 08 — Checkpoint / resume for multi-week runs

Written 2026-12-29. Planning note: I read the code and the logs of `1000_7d_2026-12-20` and ran two micro-benchmarks of a few seconds each. No simulation was run and no project code was changed. Evidence tags as in `03_speedup_options.md`: **[CODE]** (with `file:line`), **[MEASURED]** (from existing run logs), **[BENCH]** (a micro-benchmark of a few seconds, local machine), **[EST]**, **[INFERRED]**. `pkg/` means `packages/agentsociety/agentsociety/`; other paths are relative to `examples/internet/`. "The 7-day run" means `~/thesis_runs/ares/1000_7d_2026-12-20/` (1000 agents, 2016 steps, completed).

## 0. Summary

- **Nothing in the framework saves or restores a running simulation.** The only usable piece is the economy service's `SaveEconomyEntities` / `LoadEconomyEntities` RPCs (§2).
- **All agent state lives in one Python process.** Agents are plain objects in `SimulationEngine._id2agent` (`pkg/simulation/simulationengine.py:206,909`). Ray actors hold only HTTP clients for LLM calls (`pkg/llm/llm.py:98-117,324`). There is no Ray actor layout to save, and a snapshot is a single-process problem plus the `agentsociety-sim-oss` subprocess.
- **The state is small.** Per-agent memory is capped: the stream deque keeps at most 1000 nodes (`pkg/memory/memory.py:311`). A full pickle at the cap is about 230 MB and takes about 1.4 s; zlib-1 brings it to 30–80 MB in another 1.7 s, which a thread can do in the background **[BENCH]**. With a checkpoint every 12 steps (1 sim hour, about 9 min of wall time) the pause costs well under 1% of wall time **[EST]**.
- **The hard part is the mobility simulator.** Its clock always starts at 0 (`pkg/environment/environment.py:734`). Persons have to be re-added and placed, and about 16 agents per boundary (1.6%) are mid-trip, 172 at most **[MEASURED]**.
- **Three existing behaviours would destroy data on a naive resume:**
  - `DatabaseWriter.init()` drops every table of the experiment (`pkg/storage/database.py:112`).
  - `throughput_test.py:210` sets `CLEAR_LOGS_ON_START=1`, which truncates all internet, plan and position logs on import.
  - `throughput_test.py:125,167,254` opens `requests.jsonl` and the metrics CSVs with `"w"`.
- **Side finding: stream-memory search never returns anything.** `StreamMemory.search` filters on `type == "stream"`, but no stream document carries a `type` field (`pkg/memory/memory.py:352-360,448`). I confirmed with an in-memory Qdrant: same point, no filter gives 1 hit, the `type` filter gives 0 **[BENCH]**. Every prompt that uses `stream.search` or `search_today` (for example `pkg/cityagent/blocks/cognition_block.py:136,218`) gets "Nothing". For checkpointing this means the stream vector index has no effect on behaviour, so it can be rebuilt or skipped. It is also a thesis-relevant bug on its own.
- **Recommended design:**
  1. At the step boundary, pickle a state dict built from plain data (no live handles). This is the only synchronous part.
  2. A writer thread compresses it, writes it, fsyncs it and rotates old checkpoints.
  3. Resume goes through a normal `engine.init()` with a restore hook, and then overwrites the state.
- **Effort:** about 10 working days (§6).

---

## 1. Inventory of mutable state at a step boundary

### 1.1 Where the boundary is

`SimulationEngine.step()` (`pkg/simulation/simulationengine.py:1519-1686`) runs in this order:

1. dispatch the messages received last step (`:1546`);
2. run every agent (`:1548`);
3. write statuses and the global prompt to sqlite (`:1601`);
4. move `pending` messages to `received` (`:1612,1643`);
5. `_total_steps += 1` and `environment.step(300)` (`:1681-1682`).

`internet.run()` then calls `metrics.record()` and `on_step()` (`internet.py:159-161`).

**The checkpoint point is after `on_step()` returns, before the next `engine.step()`** **[CODE]**. At that point:

- no agent coroutine is running;
- every sqlite write has committed, because each `write_*` commits on its own (`pkg/storage/database.py:703,737,821,887`);
- every jsonl writer has closed its file, because they all open-append-close per record (`utils/antennas.py`, `utils/device_logger.py:74,128`, `utils/plan_logger.py:117`, `utils/home_wifi.py:88-92`).

### 1.2 Per-agent memory

| State | Where | Notes |
|---|---|---|
| Status KV `_data` | `KVMemory._data` (`pkg/memory/memory.py:36,42-44`) | About 170 attributes (`pkg/cityagent/memory_config.py` plus `internet_memory_config.py`). They include non-JSON types: `deque(maxlen=3)` (`memory_config.py:285`), pydantic `SocialRelation` lists (`utils/social_network.py:80-85`), enums, and nested dicts (`current_plan`, `chat_histories`, `location_knowledge`). **Use pickle, not JSON** **[CODE]**. |
| Status vector index | `KVMemory._vectorstore` (Qdrant `:memory:`), `_key_to_doc_id` (`memory.py:37-38`) | One document per embedded key, always derived from `_data` (`memory.py:46-69,147-243`). Rebuild it with `initialize_embeddings()` after restore. Read only by surveys and interviews (`pkg/agent/agent.py:228,359`), not in the production loop **[CODE]**. |
| Stream nodes | `StreamMemory._memories` deque(maxlen=1000), `_memory_id_counter` (`memory.py:311-312`) | Append-only, except `add_cognition_to_memory` changes `cognition_id` in place (`memory.py:532-553`). About 600 nodes per agent per week (217k thoughts plus about 80k received chats in the 7-day sqlite, and about 77 plans × 3–5 steps per agent) **[MEASURED]/[EST]**, so the cap is reached after about 12 sim days. |
| Stream vector index | `StreamMemory._vectorstore` | **Never pruned when the deque evicts**, so it grows without bound. It has no effect on behaviour (search is dead, §0). Rebuild it from the deque or skip it. |
| Block memory | `Block._block_memory` (`pkg/agent/block.py:70-76`) | Only exists if a block's params carry `block_memory`. None of the blocks in `internet.py` do **[CODE]**. The walker (§4.2) should still pick it up. |

### 1.3 Agent and block Python attributes (not in memory)

| Object | Attributes | Source |
|---|---|---|
| `Agent` base | `context` (a `DotDict`, **aliased**: `needs_block.context` and `plan_block.context` are the same object), `gather_query`, `gather_results` | `pkg/agent/agent_base.py:150-156`, `pkg/cityagent/blocks/needs_block.py:148`, `plan_block.py:132` |
| `SocietyAgent` | `step_count`, `cognition_update` | `pkg/cityagent/societyagent.py:231-232` |
| `NeedsBlock` / `TimeAwareNeedsBlock` | `need_work`, `now_day`, `last_evaluation_time`, `trigger_time`, `token_consumption`, **`initialized`**, `_need_to_do`, `_need_to_do_checked` | `needs_block.py:152-173`. If `initialized` is lost, every agent re-runs need initialisation: step 0 of the 7-day run made 6509 calls and took 374 s **[MEASURED]**. |
| `CognitionBlock` | `last_check_day` | `cognition_block.py:79,296` |
| `PlanBlock` | `trigger_time`, `token_consumption` (and `guidance_options`, which is config) | `plan_block.py:137-139` |
| Mobility / Economy / Social / Other blocks | `trigger_time`, `token_consumption`, `forward_times`, `MonthEconomyPlanBlock.last_time_trigger` (monthly trigger, relevant for 4-week runs) | `mobility_block.py:542`, `economy_block.py:188,339,410`, `social_block.py:467`, `other_block.py:208` |
| `InternetAgent` | `interests`, `known_websites` (both drawn from **unseeded** `random` in `__init__`, `internetagent.py:155-156,1069-1101`), `recently_visited`, `last_xy_position`, `last_position`, `ict_devices`, `home_xy`, `home_leased_ips`, `current_website`, `website_start_time`, `browsing_duration`, `expected_duration`, and the references `connected_antenna` and `home_router` | `internetagent.py:148-163,1007-1057` |
| `ICTDevice` | `_site_browser_ids` {site: (uuid4, tick)}: **the browser IDs that feed the ID–IP–site graph** | `utils/ict_devices.py:66-86` |
| Not state (rebuilt by construction) | `params`, `FormatPrompt`s, dispatchers, the instrumented `dispatch` closure (`internetagent.py:137-146`), static-first prompts | constructed in `__init__` |

`interests`, `known_websites` and `ict_devices` are drawn at random at construction and on the first `forward` (`internetagent.py:225-226`). A resume that rebuilds agents **must** overwrite them, or every agent silently gets new interests and devices.

### 1.4 Shared internet-module state (module globals)

| State | Where | Restore |
|---|---|---|
| `ANTENNAS` grid | `utils/antennas.py:293-300` | Deterministic, built at import. |
| `Antenna.active_connections`, `connected_devices` | `utils/antennas.py` (`connect_agent` / `disconnect_agent`) | Save per antenna id and write back directly. **Do not call `connect_agent`**, because it logs a "connect" line. |
| `HOME_ROUTERS` {aoi: HomeRouter}, `_ip_pool` (a set), `_active_leases` | `utils/home_wifi.py:14-48` | Save the pool and the leases. `_lease_ip` uses `set.pop()`, whose order depends on string hashing (`PYTHONHASHSEED`), so a rebuilt pool would hand out different IPs **[CODE]/[INFERRED]**. |
| `guardrails._per_step`, `_cumulative` | `utils/guardrails.py:35-36` | Save `_cumulative`. It feeds the end-of-run totals. |

### 1.5 Engine, environment, messager, LLM

| State | Where | Notes |
|---|---|---|
| `_total_steps`, `_exp_info` (token totals, cur_day/t, status), `context`, `exp_id` | `simulationengine.py:196,226-240,1584-1587` | `exp_id` must stay the same across segments, because the sqlite table names contain it (`database.py:108`). |
| `environment._tick` | `environment.py:120,695-699` | Day and time come from it plus `start_tick` (`:338-360`). |
| `environment._aoi_message`, `_environment_prompt`, `_last_metric_tick` | `environment.py:112,122,598` | Small. Save them. |
| Messager `_received_messages` (**non-empty at the boundary**: the chats to deliver at the next step's start) and `_pending_messages` (empty) | `pkg/message/messager.py:62-63,103-120`, filled at `simulationengine.py:1643` | Pydantic `Message`, picklable. **If they are lost, every in-flight conversation drops one turn.** |
| LLM | `pkg/llm/llm.py:290-325` | No cross-step state: the log list is cleared every step and `_next_index` is only round-robin. Nothing to save. |
| RNG | `random` (global, unseeded; used in about 15 places, e.g. `internetagent.py:620,950`, `utils/ict_devices.py:206-233`, `utils/mobility_block_custom.py:350-354`), `np.random` (`pkg/cityagent/blocks/mobility_block.py:147,259`) | Save `random.getstate()` and `np.random.get_state()`. This gives continuity, not reproducibility: LLM sampling at T=1 without a seed and the order in which async calls complete are not deterministic anyway. |

### 1.6 The mobility simulator (`agentsociety-sim-oss`)

- **What the process is.**
  - A Go binary started fresh by `EnvironmentStarter.init()` (`environment.py:620-677`).
  - Stepped one tick at a time through a barrier-style syncer, 300 ticks per step (`environment.py:695-699`, `pkg/environment/syncer/syncer.py:81-96`).
  - Its clock comes from the generated config `control.step.start: 0` (`environment.py:730-738`).
  - It has no checkpoint feature: its `-h` lists only cache, config, job, listen, seed and syncer flags **[BENCH]**.
- **What it holds.**
  - Persons: base data (home, work, attributes, **schedules**) and runtime motion (status, position as aoi or lane+s, speed, ...).
  - Traffic-light state and running statistics (`GetGlobalStatistics`, `environment.py:701-728`).
  - The economy entities (currency, income, ...) of the `economy` extension.
- **What can be exported** **[CODE]** (pycityproto in `.venv`):
  - `GetPersons(person_ids, return_base=True)` returns `PersonRuntime{base, motion}` for everyone in one RPC.
  - `AddPerson`, `ResetPersonPosition(person_id, position)` and `SetSchedule(person_id, schedules)` exist and are already wrapped (`environment.py:369-518`).
  - Economy: `SaveEconomyEntities(file_path)` / `LoadEconomyEntities(file_path)` (`pkg/environment/economy/econ_client.py:806-856`). This is the only real save/load in the stack.
- **Re-creating person state:**
  - (a) Restore the status memory **before** `agent.init()`, so that `_bind_to_simulator` calls `AddPerson` with the original home, work and attributes (`pkg/agent/agent.py:89-120`).
  - (b) `ResetPersonPosition` to the saved boundary position. This is exact for persons standing in an AOI, which is about 98% at a typical boundary **[MEASURED]**.
  - (c) For mid-trip persons (`status == 2`, about 16 per boundary, at most 172 in the 7-day run, counted from `parent_id < 5e8` in `agent_status`) **[MEASURED]**: reset them to the saved lane and `s`, then `SetSchedule` the remaining trip with `departure_time = now`. The route is recomputed and the speed starts at 0. **Close, but not exact** **[INFERRED]**.
  - (d) Restart the binary with `control.step.start` equal to the saved simulator tick. Otherwise its clock restarts at 0 while `set_aoi_schedules` sends absolute departure times taken from the Python tick (`environment.py:422`). Persons would then wait for the whole length of the earlier segments before leaving **[INFERRED]**. The sim clock is one tick off the Python tick: init runs one syncer step without `_tick += 1` (`environment.py:666-667`), and then `engine.init` runs `step(1)` (`simulationengine.py:962`). The `step(1)` is why step 0 already shows `tick=21601` (06:00:01) **[MEASURED]**; the sim may be a further tick ahead because of the extra syncer step. The offset has to be checked, not assumed (open question Q1).

### 1.7 Files on disk

| File | Writer | Per-step key? | Reconcile on resume |
|---|---|---|---|
| `agentsociety_home/sqlite.db`: `agent_status`, `agent_dialog`, `global_prompt`, `metric`, `as_experiment` | `DatabaseWriter` | `day`, `t` = **start of the step** (env tick is fixed during a step); `metric.step` = tick | `DELETE ... WHERE day*86400+t >= boundary`. Check the row counts against the manifest. **Must not run `DROP TABLE`** (`database.py:112`). |
| `internet_logs/{device_usage_logs,antenna_device_connections}.jsonl`, `position_logs/position_logs.jsonl`, `plan_logs/plan_logs.jsonl` | append-open-close per record | `sim_time` in some files only; `antenna_device_connections` and home-WiFi records carry **wall-clock time only** | **Truncate each file to the byte offset recorded in the checkpoint.** This is the only method that works for every file. |
| `requests.jsonl` | `on_step` (`throughput_test.py:256-264`), flushed each step | `step` | Byte offset, then reopen with `"a"`. |
| `metrics_output/{steps,agents,guardrails}.csv` | `MetricsCollector` (append mode, header if empty; `metrics/collect.py`) | `step` = `_step_counter`, which starts at 0 per process | Byte offset, plus restore `_step_counter`. |
| `client_metrics.csv`, `vllm_metrics.csv` | samplers, opened with `"w"` | wall time | Open with `"a"` on resume (no truncation needed). |
| `run_meta.json` | rewritten at start and end | — | Add a `segments` list (job ids, start/end step, wall times). |

Sizes in the 7-day run **[MEASURED]**:

| Data | Size |
|---|---|
| sqlite | 420 MB |
| internet_logs | 156 MB |
| plan_logs | 81 MB |
| requests.jsonl | 178 MB |
| position_logs | 20 MB |
| main-process RSS | 0.4 → 8.0 GB over 7 days (Ray workers plus sim-oss flat at about 8.8 GB) |

The RSS growth is the agent state plus allocator overhead. The serialised state is far smaller (§3).

---

## 2. What already exists

| Feature | Usable? |
|---|---|
| `Agent.__getstate__` drops `_toolbox` (`pkg/agent/agent_base.py:183-187`) | No. Agents also hold `asyncio.Lock`s (memory, vectorstore), Qdrant clients, closures and Antenna/HomeRouter references. Pickling a whole agent is not viable without a custom pickler. |
| `KVMemory.export(keys)` (`memory.py:248-257`), `StreamMemory.get_all()` (`memory.py:555-574`) | Partly. Useful readers, but there is no import counterpart, and `get_all` drops nothing (fine). |
| `memory_from_file` in `AgentConfig` (`simulationengine.py:388-660`) | No. It seeds initial profiles only, not runtime state. |
| `EconomyClient.save/load` → `SaveEconomyEntities` / `LoadEconomyEntities` | **Yes.** The RPCs exist in the OSS binary (`strings` shows them) **[CODE]**. Not yet called anywhere. |
| `EconClient.__getstate__/__setstate__` (`econ_client.py:110-130`) | Only for moving the client between Ray processes. No state. |
| webapi "export experiment" (`pkg/webapi/api/experiment.py:319-400`) | No. It exports results (YAML/CSV), not state. |
| Engine "resume" / "restore" / "checkpoint" | None. `grep` over `pkg/` finds nothing **[CODE]**. |

---

## 3. Can a consistent snapshot be taken cheaply?

**Constraint.** Agents mutate their own objects as LLM responses arrive, interleaved on one event loop. A background thread serialising live objects while the next step runs would capture a torn state. The copy has to be taken at the boundary. Only compression and I/O can overlap the next step **[INFERRED]**.

| Option | Pause at boundary | Notes |
|---|---|---|
| **A. `pickle.dumps` of a plain state dict at the boundary; zlib/zstd + write + fsync in a thread** | ~0.8 s at 600 nodes per agent, **~1.4 s at the 1000-node cap** (148–233 MB) **[BENCH]**, plus building the dict (direct `_data` access, no per-key `await get()` deepcopies) and one `GetPersons` RPC | zlib level 1 takes 1.1–1.7 s in the thread and gives 32–49 MB. The synthetic text compresses better than real text, so expect 50–100 MB **[EST]**. zlib/zstd release the GIL on large buffers. `copy.deepcopy` is 5× slower (7 ms per agent, ~7 s in total) **[BENCH]**, so do not deep-copy. |
| B. `os.fork()` at the boundary; the child pickles and writes, then `os._exit` | ~0.1–0.3 s (page tables of an 8 GB process) **[EST]** | Copy-on-write memory is bounded by the pages the parent touches in a few seconds. Risks: forking a process with gRPC-aio and Ray threads. The child must touch no grpc, Ray or event loop, and Python 3.12+ warns. Keep it as the fallback if A's pause grows. |
| C. Incremental journal (dirty status keys hooked in `KVMemory.update`, new stream nodes since the last checkpoint), plus a periodic full snapshot | ~0.1 s per step | Allows a checkpoint every step, but needs the most code and has the most ways to miss a mutation (e.g. the in-place `cognition_id` edit). Not worth it at 43 s per step. |

**Recommendation: A, every K = 12 steps (1 sim hour ≈ 8.6 min wall).**

- Pause: about 2 s per 515 s, about 0.4% **[EST]**.
- At most 12 steps (about 9 min of LLM work) are lost on a crash.
- Before a planned job end, a final checkpoint is taken on a signal (§4.5).
- K is a flag. K=1 costs about 4% and is affordable if the director wants per-step crash safety.

**Restore time.** Load about 2 s **[BENCH]** + normal `engine.init()` about 32 s (7-day log: 12:34:56 → 12:35:28) **[MEASURED]** + re-embedding the status index (1000 × a handful of keys, BM25, seconds) + `AddPerson`/`ResetPersonPosition` for 1000 persons. **Under 2 minutes per resume** **[EST]**.

**Run length.** 7 sim days took 23.95 h wall (42.8 s per step) **[MEASURED]**, so 4 weeks is about 96 h: two 48 h segments, or three if we stay within Athena's 48 h with a margin **[EST]**.

---

## 4. Design

### 4.1 Layout

```
$SCRATCH/thesis_runs/<run>/
  checkpoints/
    step_000575/            # = number of completed steps; written as .tmp-step_000575, then renamed
      manifest.json         # written last; contains sha256 of every blob
      agents.pkl.zst        # {agent_id: AgentState}
      world.pkl.zst         # engine, environment, messager, antennas, routers, guardrails, metrics, RNG
      sim_persons.pb        # GetPersonsResponse bytes (base + motion for every person)
      economy.bin           # SaveEconomyEntities output
    latest -> step_000575   # symlink updated after rename
  (existing outputs unchanged)
```

**Retention:**

- keep the last N=3 checkpoints;
- also keep one per sim day (00:00 boundary) for analysis and for **branching interventions from a shared warm-up state**, which is a useful side benefit for the thesis;
- 28 daily × 50–100 MB is about 1.5–3 GB **[EST]**.

`$SCRATCH` is purged, so copy finished runs as today.

### 4.2 What goes into `AgentState`

- `status`: `KVMemory._data`, taken by reference and pickled at once, so no copy is needed.
- `stream`: a list of tuples `(id, topic, day, t, location, description, cognition_id)`, plus `_memory_id_counter`.
- `attrs`: a **generic walker** over the agent and every `Block` reachable from it (`blocks`, `needs_block`, `plan_block`, `cognition_block` and sub-blocks such as `move_block`, `place_selection_block`, `month_plan_block`, ...):
  - It records each `__dict__` entry whose value is plain data: builtins, containers, `deque`, `datetime`, dataclasses (`ICTDevice`), pydantic models, enums, `DotDict`.
  - It skips handles by type: `AgentToolbox`, `LLM`, `Environment`, `Messager`, `KVMemory`/`Memory`, `VectorStore`, `FormatPrompt`, `BlockDispatcher`, `Block` (recursed separately), callables, `asyncio.Lock`.
  - `Antenna` and `HomeRouter` references are stored as `("antenna", id)` and `("router", aoi_id)`.
  - Every skipped (path, type) pair goes to the manifest, so a new attribute added later shows up in the round-trip test (§5) instead of being lost silently.
  - Keys are paths such as `needs_block.initialized` and `blocks[0].move_block.trigger_time`.
- `context`: the agent `DotDict`. **Restore it in place** (`clear()` + `update()`) so that the aliases in `needs_block` and `plan_block` keep pointing at it.

### 4.3 What goes into `world`

| Owner | Saved state |
|---|---|
| Engine | `_total_steps`, `_exp_info`, `exp_id`, `context` |
| Environment | `_tick`, `_aoi_message`, `_environment_prompt`, `_last_metric_tick`, sim tick (Q1) |
| Messager | `_received_messages`, `_pending_messages` |
| Antennas | `{id: (active_connections, connected_devices)}` |
| Home routers | `{aoi: (_ip_pool, _active_leases)}` |
| Guardrails | `_cumulative` |
| Metrics | `MetricsCollector._step_counter` |
| RNG | `random` and `np.random` states |

**Manifest:**

- code commit and a hash of the dirty diff (resume refuses a mismatch unless `--force-code-change`, because pickles are tied to class paths);
- the run config;
- **byte offsets of every append-only file** (§1.7), taken after flushing `req_f`;
- sqlite row counts per table, and the boundary as `day*86400+t` of the next step;
- capture and write durations, so the overhead is logged.

### 4.4 Resume path (`throughput_test.py --resume <run_dir>`)

1. Pick `checkpoints/latest`. Verify `manifest.json` and the sha256 sums, and fall back to the previous checkpoint on failure. Refuse if the code hash differs.
2. **Before importing `internet`** (the log modules act at import):
   - do not set `CLEAR_LOGS_ON_START`;
   - `os.truncate` every logged file to its recorded offset;
   - open `requests.jsonl`, `client_metrics.csv` and `vllm_metrics.csv` with `"a"`;
   - append a segment to `run_meta.json`.
3. Build the config with the **saved `exp.id`**, the same agent count and `start_tick`, and `home_dir`.
4. `engine.init(restore=ckpt)`, through a small patch to the vendored engine:
   - `DatabaseWriter.init(drop=False)` → `create_all(checkfirst=True)`, then delete rows at or after the boundary in `agent_status`, `agent_dialog`, `global_prompt` and `metric`, and check the counts.
   - The simulator starts with `control.step.start = saved sim tick` (a new parameter for `_generate_yaml_config`, `environment.py:730`).
   - After agents are built (`simulationengine.py:909`) and **before `agent.init()`** (`:914`): load `status._data` into each memory, so that `AddPerson` and the economy `add_agents` use the original profile, home and currency.
   - Skip the extra `environment.step(1)` (`:962`), or run it and then set `_tick` back to the saved value.
5. After `init`:
   - restore the stream deques and counters;
   - re-run `status.initialize_embeddings()` to rebuild the index from `_data`;
   - rebuild the stream index from the deque (cheap), or skip it while search is dead;
   - restore the walker attributes and the context (in place);
   - re-link Antenna and HomeRouter references;
   - write the antenna and router state back;
   - `ResetPersonPosition` for everyone, and `SetSchedule` with the remaining trip for mid-trip persons (§1.6);
   - `LoadEconomyEntities(economy.bin)`;
   - restore the messager, engine counters, guardrails, metrics counter and RNG.
6. `internet.run()`:
   - skip `seed_social_network` (it is in the restored `status`);
   - loop from `step = completed` to `n_steps`, with the printed index offset.

### 4.5 Job ends and crashes

- **Planned end.**
  - `#SBATCH --signal=B:USR1@600` in `hpc/ares_sim.sbatch`.
  - The handler only sets a flag. After the current step, the loop writes a checkpoint synchronously, sets `run_meta.status="checkpointed"` and exits 0.
  - `launch_run.sh` then submits the next sim segment with `--dependency=afterany` and a fresh vLLM job. Athena's 48 h limit sets the segment length: one GPU job per sim segment, coordinated through the existing control dir.
- **Crash, or a kill without warning.** Resume from the last periodic checkpoint. The partial step is undone by truncation and the sqlite delete.
- **The background writer** writes into `.tmp-*`, fsyncs, renames, then updates `latest`. If the process dies during the write, the previous checkpoint remains valid.

---

## 5. Validation

1. **Round-trip identity (no LLM needed after the steps).**
   - Run 20 agents for 6 steps (mock LLM, below), then checkpoint C1.
   - In a new process, restore and immediately checkpoint C2 without stepping.
   - Diff C1 against C2 structurally, ignoring only uuid document ids and wall timestamps.
   - Also diff the walker's skipped-attribute list against an allowlist.
   - This catches incomplete restores.
2. **Continuous vs resumed, with a mock LLM.**
   - The mock patches `LLM.atext_request` to bypass Ray and returns a deterministic answer from a hash of (agent_id, prompt), valid for each call type (plan JSON, dispatch, chat JSON, website).
   - Fix `random.seed`, `np.random.seed`, `PYTHONHASHSEED=0` and `-rand.seed_offset`.
   - First run the continuous 0→12 twice to see whether the baseline is deterministic at all. gRPC completion order may reorder the global-`random` draws.
   - If it is deterministic, require resumed (0→6, SIGKILL, resume 6→12) == continuous on every log (minus wall timestamps) and on the final checkpoint.
   - If it is not, compare per-agent state and the log distributions with `metrics/compare_runs.py`, and use the noise floor from two continuous runs.
3. **Kill tests.** SIGKILL in the middle of a step and in the middle of a checkpoint write. Check that resume picks the last complete checkpoint, that the logs end exactly at its offsets, and that sqlite row counts per (day, t) are 1000 per step with no gaps or duplicates.
4. **Simulator alignment test** (no LLM, about a minute):
   - add one person, schedule a trip, checkpoint mid-trip;
   - restart the binary with `step.start = T` and restore;
   - check that it departs and arrives at about the same tick.
   - This answers Q1 and Q2 before anything else is built.
5. **Production-scale check** (the user launches it):
   - 1000 agents, a 4 h sim with K=6 and one forced resume;
   - compare step wall time, capture/write durations in the manifest, RSS, and `compare_runs.py` against `vllm_1000a_4h_nosummary`.

Real runs cannot be compared exactly: the LLM samples at T=1 and request completion order varies. The guarantee to claim in the thesis is "state-complete resume, validated by an exact match under a deterministic mock and statistical equivalence on the real model".

---

## 6. Work plan and effort [EST]

| # | Step | Effort |
|---|---|---|
| 0 | Simulator alignment probe (§5.4): `step.start`, `GetPersons` schedules, Reset/SetSchedule on a mid-trip person, economy Save/Load on the OSS binary | 0.5 d |
| 1 | Mock LLM and a small local harness (20 agents, a few steps), plus a determinism baseline | 1 d |
| 2 | `utils/checkpoint.py` capture: walker, AgentState, world, `GetPersons`, economy save, file offsets, sqlite counts, manifest, writer thread, atomic rename, retention | 2 d |
| 3 | Vendored patches: `init(restore=...)` hook before `agent.init()`, no-drop `DatabaseWriter`, `step.start` in `_generate_yaml_config`, skip the init tick | 1 d |
| 4 | Restore path and `--resume`: truncation, append modes, `run_meta` segments, skip seeding, relinking, person/schedule restore, step offset in the loop | 2 d |
| 5 | Validation 5.1–5.3 and fixes | 2 d |
| 6 | HPC: `--signal` handler, final checkpoint, `launch_run.sh --resume` with chained sim and vLLM jobs | 1–1.5 d |
| 7 | Production-scale check (5.5) and a short write-up | 0.5 d (plus about 4 h wall, launched by the user) |
| | **Total** | **≈ 10–10.5 working days** |

Step 0 comes first because it can change the design: if the simulator cannot be aligned, persons have to be restored by replaying their last schedules.

---

## 7. Risks

1. **Simulator clock and mid-trip persons.** There is no native export. The restore relies on `step.start` working as expected and on `GetPersons` returning the remaining schedules (Q1, Q2). The fallback is to place mid-trip persons at their destination. That affects at most 172 agents and about 16 on average **[MEASURED]**, but it changes travel times. Document it if used.
2. **Silently missed state.** A future attribute on an agent or block would be lost. The generic walker, the skipped-type report and the round-trip identity test mitigate this. Without them, this is the most likely way for a resumed run to differ quietly.
3. **Data loss on the first resume** if any of the three clobbering behaviours stays: `DROP TABLE` (`database.py:112`), `CLEAR_LOGS_ON_START=1` (`throughput_test.py:210`), and `"w"` opens (`throughput_test.py:125,167,254`). These must be fixed and tested before any real resume. Back up `sqlite.db` before the first one.
4. **Pickles are tied to code.** A bug fix in the middle of a run breaks unpickling if classes move or rename. The commit check makes this explicit. A mid-run code change also breaks the "same model" claim for the thesis.
5. **The capture pause grows** until the stream cap (about day 12). The benchmark puts it under 2 s at the cap, but on synthetic data on the local machine. Measure it in 5.5 and switch to fork (B) if it is well above 5 s.
6. **Wall-clock fields jump** between segments (`timestamp` in every jsonl, `requests.jsonl` `start`). Throughput and latency analyses must split by segment, using the `run_meta.json` segments.
7. **Stream-search bug (§0).** If it is fixed later, the stream index starts to matter. Restore would then have to rebuild it from the full history, not just the 1000-node deque. Today the index keeps documents the deque has evicted, so the two would differ. Decide which one is correct before fixing.
8. **Coordinating two clusters.** Each segment needs a fresh vLLM job on Athena and a tunnel. A failed GPU start leaves the sim job waiting; reuse the existing dead-backend abort (`internet.py:121-124,166-171`), which will now leave a resumable checkpoint.

## 8. Open questions

- **Q1.** Does `control.step.start` move the simulator clock as expected, and what is the exact offset between the sim tick and `environment._tick`? (§5.4)
- **Q2.** Does `GetPersons(return_base=True).base.schedules` hold the remaining part of a trip in progress, or only what was set? Does `ResetPersonPosition` onto a lane plus `SetSchedule` resume the trip?
- **Q3.** Does the economy extension change state in this configuration? No firm, bank or government agents are created, because `default()` only adds them for `agent_class == "citizen"` (`pkg/cityagent/__init__.py:125`) and the 7-day sqlite has exactly 1000 profiles **[MEASURED]**. If nothing changes, `economy.bin` is a no-op safety net.
- **Q4.** Checkpoint interval K: does the director's crash requirement mean "lose at most an hour of sim" (K=12) or "lose at most one step" (K=1, about 4% overhead)?
- **Q5.** Should resume tolerate code changes (a stable schema instead of pickles of project classes)? That costs about 1–2 extra days for explicit to/from-dict converters for `SocialRelation`, `ICTDevice` and the enums.
- **Q6.** Should daily checkpoints be kept as branch points for intervention experiments? If yes, add a `--fork-from <checkpoint>` that resumes with a new `exp_id` and new output dirs.

## Update 2026-12-29 (user decisions)

- **Planned job ends / chaining (`--signal=B:USR1@600`, chained sim + vLLM jobs): deferred.** Not part of the first implementation; resume is started by hand.
- **Trips in progress: record them on our side.** The mobility block already chooses each trip's destination, mode and departure time before handing it to the simulator. A small trip-intent module stores these for every moving agent at each checkpoint. On resume the agent is placed at the lane position the simulator reported at the checkpoint (`GetPersons`), and the trip to the same destination is started again. The simulator reroutes from there. The remaining inexactness is the rest of the route and the arrival time, not the destination or the purpose of the trip. This narrows open questions Q1 and Q2 to "does the simulator accept a person placed mid-lane with a new trip", which the one-minute probe answers.
