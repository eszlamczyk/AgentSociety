import asyncio
import logging
import random
import datetime
import math
import os
import re
import traceback

import json_repair

from agentsociety.agent import CitizenAgentBase, FormatPrompt
from agentsociety.cityagent import SocietyAgent
from agentsociety.cityagent.blocks.economy_block import EconomyBlock
from utils.antennas import ANTENNAS
from utils.home_wifi import get_or_create_home_router, HOME_AT_DISTANCE
from utils.websites import WEBSITE_DATABASE
from utils.prompts import (
    CUSTOM_DETAILED_PLAN_PROMPT,
    CUSTOM_BLOCK_DISPATCH_PROMPT,
    CUSTOM_BLOCK_DISPATCH_SYSTEM_PROMPT,
    CUSTOM_GUIDANCE_SELECTION_PROMPT,
    CUSTOM_GUIDANCE_SELECTION_SYSTEM_PROMPT,
    CUSTOM_INITIAL_NEEDS_PROMPT,
    CUSTOM_INITIAL_NEEDS_SYSTEM_PROMPT,
    CHAT_REPLY_PROMPT,
    CHAT_REPLY_SYSTEM_PROMPT,
    WEBSITE_SELECTION_SYSTEM_PROMPT,
    WORKTIME_ESTIMATE_PROMPT,
    WORKTIME_ESTIMATE_SYSTEM_PROMPT,
    detailed_plan_system_prompt,
)
from utils.ict_devices import assign_devices_to_agent, get_device_awareness_text, ICTDevice
from utils.device_logger import log_device_usage, log_internet_browsing, log_position_change
from utils.needs_block_custom import TimeAwareNeedsBlock
from utils import guardrails

DEVICE_SEED = int(os.environ.get("DEVICE_SEED", "0"))
from agentsociety.logger import get_logger

logger = logging.getLogger(__name__)

# Day 0 of the simulation corresponds to this weekday (0=Monday … 6=Sunday)
START_WEEKDAY = 0  # Monday

_WEEKDAY_NAMES = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]

# --- chat reply policy (see do_chat) -------------------------------------
# Opt-in transcript printing: LOG_CHAT_HISTORY=1 prints every conversation
# transcript + decision as $CHAT$ lines. Off by default — the vendored do_chat
# logged the FULL history at INFO on every received message, which was 12k+
# lines and most of a 61 MB run.log on the 2026-10-10 run.
LOG_CHAT_HISTORY = os.environ.get("LOG_CHAT_HISTORY", "0") == "1"
# SocietyAgent.status_summary() asks the LLM for a 1-2 sentence status line for
# every agent on every tick (51% of all LLM calls on the 2026-10-10 run). The
# text is only written to the status table, never read back by a prompt, so it
# is built from the same context fields instead. STATUS_SUMMARY_LLM=1 restores
# the LLM call.
STATUS_SUMMARY_LLM = os.environ.get("STATUS_SUMMARY_LLM", "0") == "1"
# No hard caps/cooldowns on purpose: every received message gets a real
# decision from the model (utils/prompts.py's CHAT_REPLY_PROMPT). Forcing a
# close or ignoring a peer isn't natural behaviour — something important can
# arrive mid-chat. If the model turns out not to end conversations on its
# own, revisit; don't re-add silent drops.
TRANSCRIPT_TURNS = 10                # how many recent turns the model sees
HISTORY_KEEP_TURNS = 40              # cap on the stored chat_histories string per peer

# Both the vendored do_chat ("，" full-width comma) and MessageBlock (", ")
# append to chat_histories[peer] as "<sep>me: ..." / "<sep>he/she: ...".
_CHAT_TURN_RE = re.compile(r"(?:^|[，,]\s*)(me|he/she): ")


def _split_chat_turns(history: str) -> list[tuple[str, str]]:
    """'me: hi，he/she: hello' -> [('me', 'hi'), ('them', 'hello')]"""
    if not history:
        return []
    marks = list(_CHAT_TURN_RE.finditer(history))
    turns = []
    for i, m in enumerate(marks):
        end = marks[i + 1].start() if i + 1 < len(marks) else len(history)
        who = "me" if m.group(1) == "me" else "them"
        turns.append((who, history[m.end():end].strip()))
    return turns


def _join_chat_turns(turns: list[tuple[str, str]]) -> str:
    return "，".join(f"{'me' if who == 'me' else 'he/she'}: {text}" for who, text in turns)


def _render_transcript(turns: list[tuple[str, str]], limit: int) -> str:
    recent = turns[-limit:]
    if not recent:
        return "(no earlier messages — this is the first one)"
    lines = [f"  {who}: {text}" for who, text in recent]
    if len(turns) > limit:
        lines.insert(0, f"  ... ({len(turns) - limit} earlier messages omitted)")
    return "\n".join(lines)

class InternetAgent(SocietyAgent):
    def __init__(self, id: int, name: str, toolbox, memory, agent_params=None, blocks=None):
        # Override the plan generation prompt with our custom one that includes device_usage
        if agent_params:
            agent_params.plan_generation_prompt = CUSTOM_DETAILED_PLAN_PROMPT
            agent_params.block_dispatch_prompt = CUSTOM_BLOCK_DISPATCH_PROMPT
            agent_params.need_initialization_prompt = CUSTOM_INITIAL_NEEDS_PROMPT

        super().__init__(
            id=id,
            name=name,
            toolbox=toolbox,
            memory=memory,
            agent_params=agent_params,
            blocks=blocks
        )

        # Swap in the time-aware satisfaction evaluator (see utils/needs_block_custom.py).
        # SocietyAgent.__init__ already constructed self.needs_block above; replace it
        # in place since NeedsBlock isn't exposed via agent_params like the plan/dispatch
        # prompts are.
        self.needs_block = TimeAwareNeedsBlock(
            toolbox=self._toolbox,
            agent_memory=self.memory,
            agent_context=self.context,
            initial_prompt=self.params.need_initialization_prompt,
        )

        self._install_static_first_prompts()

        # Debug-only: log which top-level block step_execution() (societyagent.py:692)
        # actually selects for each step. Investigating why MoveBlock (see
        # utils/mobility_block_custom.py) is getting zero calls on Bielik despite
        # plans containing mobility-typed steps — either the top-level dispatcher's
        # forced tool-calling (agent/dispatcher.py's BlockDispatcher.dispatch())
        # isn't reliable on this model, or CUSTOM_BLOCK_DISPATCH_PROMPT's "when in
        # doubt, choose otherblock" line is steering it away from mobilityblock.
        # Wraps rather than duplicates dispatch() so the vendored selection logic
        # stays untouched; only observes input/output. Not wired to any log file —
        # stdout only, same as the other $DEBUG$ prints in this file.
        _original_dispatch = self.dispatcher.dispatch

        async def _instrumented_dispatch(context, _orig=_original_dispatch, _agent_name=name):
            selected = await _orig(context)
            step_type = (context.get("current_step") or {}).get("type")
            intention = context.get("current_intention")
            print(f"$DEBUG$ - top-level dispatch for {_agent_name}: step_type={step_type!r} intention={intention!r} -> {selected.__class__.__name__ if selected else None}")
            return selected

        self.dispatcher.dispatch = _instrumented_dispatch

        self.last_position = None
        self.connected_antenna = None
        self.name = name
        self.current_website = None
        self.website_start_time = None
        self.browsing_duration = 0

        self.interests = self._assign_interests()
        self.known_websites = self._generate_initial_websites()
        self.recently_visited: list[str] = []  # Last N visited sites, used to force variety
        self.last_xy_position = None  # Track last position for comparison
        self.ict_devices: list[ICTDevice] = []  # Will be populated after memory is initialized

        self.home_router = None       # HomeRouter instance for this agent's home
        self.home_xy = None           # Captured on first connection (= starting/home position)
        self.home_leased_ips: dict[str, str] = {}  # device_id -> ip when on home WiFi

        print(f"$ANTENA$ - {self.name} initialized with interests: {self.interests} and {len(self.known_websites)} known websites.")

    def _install_static_first_prompts(self):
        """Attach the static system messages of the reordered prompts.

        research_notes/scaling/05_prompt_reordering.md: vLLM caches KV blocks
        by exact token prefix, so every prompt is laid out static text first
        (system message), then the stable per-agent profile, then the
        per-step fields. The vendored blocks build their FormatPrompt without
        a system prompt and some of them expose no parameter for one, so the
        instances are replaced here, after SocietyAgent.__init__ built them.
        Only the layout changes; the text, the variables and the LLM calls
        that use these prompts are the vendored ones.
        """
        # Top-level block dispatcher: selection rules -> system, task -> user.
        # (SocietyAgent.__init__ registered the user part from
        # params.block_dispatch_prompt without a system prompt.)
        self.dispatcher.register_dispatcher_prompt(
            CUSTOM_BLOCK_DISPATCH_PROMPT,
            system_prompt=CUSTOM_BLOCK_DISPATCH_SYSTEM_PROMPT,
        )
        # PlanBlock: detailed plan (params.plan_generation_prompt is the user
        # part; the step cap, previously ${context.max_plan_steps}, is fixed
        # per run and is baked into the system part once here) and the
        # guidance selection (vendored template, reordered copy).
        self.plan_block.detail_prompt = FormatPrompt(
            template=CUSTOM_DETAILED_PLAN_PROMPT,
            system_prompt=detailed_plan_system_prompt(self.params.max_plan_steps),
            memory=self.memory,
        )
        self.plan_block.guidance_prompt = FormatPrompt(
            template=CUSTOM_GUIDANCE_SELECTION_PROMPT,
            system_prompt=CUSTOM_GUIDANCE_SELECTION_SYSTEM_PROMPT,
        )
        # NeedsBlock: one-off satisfaction initialisation at step 0.
        self.needs_block.initial_prompt = FormatPrompt(
            template=CUSTOM_INITIAL_NEEDS_PROMPT,
            system_prompt=CUSTOM_INITIAL_NEEDS_SYSTEM_PROMPT,
            memory=self.memory,
        )
        # Vendored EconomyBlock -> WorkBlock time estimate.
        for block in self.blocks or []:
            if isinstance(block, EconomyBlock):
                block.work_block.guidance_prompt = FormatPrompt(
                    template=WORKTIME_ESTIMATE_PROMPT,
                    system_prompt=WORKTIME_ESTIMATE_SYSTEM_PROMPT,
                    memory=self.memory,
                )

    async def status_summary(self):
        if STATUS_SUMMARY_LLM:
            return await super().status_summary()
        ctx = self.context
        await self.memory.status.update(
            "status_summary",
            f"{ctx.current_intention} (need: {ctx.current_need}; plan: {ctx.plan_target}; feeling: {ctx.current_emotion})",
        )

    async def forward(self):
        # Initialize ICT devices on first run (after memory is available)
        if not self.ict_devices:
            await self._initialize_ict_devices()

        # Get current position before parent forward to check antenna connectivity
        current_position = await self.memory.status.get("position")
        current_xy = current_position.get("xy_position") if current_position else None

        # Check if position changed and update antenna connection BEFORE parent forward
        if current_xy:
            if self.last_xy_position is None:
                # First time setting position
                print(f"$ANTENA$ - {self.name} initial position set to ({current_xy['x']},{current_xy['y']})")
                await self.connect_to_nearest_antenna(current_xy)
                self.last_xy_position = {"x": current_xy["x"], "y": current_xy["y"]}
            elif self.last_xy_position['x'] != current_xy['x'] or self.last_xy_position['y'] != current_xy['y']:
                # Position changed
                old_x, old_y = self.last_xy_position['x'], self.last_xy_position['y']
                new_x, new_y = current_xy['x'], current_xy['y']
                dist = self._distance({"x": old_x, "y": old_y}, {"x": new_x, "y": new_y})
                print(f"$ANTENA$ - {self.name} position changed from ({old_x},{old_y}) to ({new_x},{new_y})")
                await self.connect_to_nearest_antenna(current_xy)
                self.last_xy_position = {"x": new_x, "y": new_y}

                connectivity = (
                    "home_wifi" if self.home_leased_ips
                    else "antenna" if self.connected_antenna
                    else "none"
                )
                sim_day, sim_time = self.environment.get_datetime(format_time=True)

                current_plan = await self.memory.status.get("current_plan")
                plan_target = None
                step_intention = None
                step_type = None
                if current_plan:
                    plan_target = current_plan.get("target")
                    steps = current_plan.get("steps", [])
                    idx = current_plan.get("index", 0)
                    if steps and idx < len(steps):
                        step_intention = steps[idx].get("intention")
                        step_type = steps[idx].get("type")

                emotion = await self.memory.status.get("emotion_types")
                need = await self.memory.status.get("current_need")

                log_position_change(
                    agent_id=self.id,
                    agent_name=self.name,
                    old_x=old_x,
                    old_y=old_y,
                    new_x=new_x,
                    new_y=new_y,
                    distance=dist,
                    connectivity=connectivity,
                    sim_time=f"day{sim_day} {sim_time}",
                    plan_target=plan_target,
                    step_intention=step_intention,
                    step_type=step_type,
                    emotion=emotion,
                    need=need,
                )

        # Update internet connectivity and device awareness in memory
        has_internet = self.connected_antenna is not None or bool(self.home_leased_ips)
        await self.memory.status.update("has_internet", has_internet)

        # Update device awareness text so agent knows what devices they have and can use
        device_awareness = get_device_awareness_text(self.ict_devices, has_internet)
        await self.memory.status.update("ict_devices", device_awareness)

        # Update current simulation day/time for use in the plan prompt
        sim_day, sim_time = self.environment.get_datetime(format_time=True)
        weekday_idx = (START_WEEKDAY + sim_day) % 7
        weekday_name = _WEEKDAY_NAMES[weekday_idx]
        day_type = "weekend" if weekday_idx >= 5 else "weekday"
        await self.memory.status.update(
            "current_day_info", f"{weekday_name} ({day_type}), {sim_time}"
        )

        duration = await super().forward()

        return duration

    async def step_execution(self):
        """Override step execution to handle device usage before executing the step"""
        current_plan = await self.memory.status.get("current_plan")
        if (
            current_plan is None
            or not current_plan
            or len(current_plan.get("steps", [])) == 0
        ):
            return  # No plan, no execution

        step_index = current_plan.get("index", 0)
        current_step = current_plan.get("steps", [])[step_index]

        # Debug: Log current step to see if device_usage is present
        if current_step:
            print(f"$DEBUG$ - {self.name} executing step: {current_step.get('intention', 'Unknown')}")
            if "device_usage" in current_step:
                print(f"$DEBUG$ - Device usage field present: {current_step['device_usage']}")
            else:
                print(f"$DEBUG$ - No device_usage field in step (intention={current_step.get('intention', 'Unknown')!r})")

        # Check if current step includes device usage
        if current_step and "device_usage" in current_step and current_step["device_usage"]:
            device_usage = current_step["device_usage"]

            # Log device usage if internet is available
            if self.connected_antenna or self.home_leased_ips:
                try:
                    action_type = device_usage.get("action_type", "browse")
                    if isinstance(action_type, list):
                        action_type = action_type[0] if action_type else None
                    if not isinstance(action_type, str):
                        action_type = None
                except Exception:
                    action_type = None

                if action_type:
                    await self.log_device_action(
                        task_type=action_type,
                        action_description=device_usage.get("device_action", "Use device for task"),
                        task_target=current_step.get("intention", "Unknown task"),
                        metadata={
                            "step_type": current_step.get("type", "other"),
                            "step_index": step_index,
                            "plan_target": current_plan.get("target", "Unknown")
                        }
                    )
                else:
                    print(f"$DEVICE$ - {self.name} skipping device action: unexpected action_type format: {device_usage.get('action_type')}")
            else:
                print(f"$DEVICE$ - {self.name} planned to use device for '{current_step.get('intention')}' but has no internet")

        # Call parent step execution to actually execute the step
        await super().step_execution()

    async def check_and_update_step(self):
        """Override: don't let one failed step abort every step still queued behind it.

        Vendored check_and_update_step() (societyagent.py) treats a step's
        evaluation["success"]=False as failing the *whole plan* — it sets
        current_plan["failed"]=True, which update_when_plan_completed() picks
        up on the very next check and nulls current_plan immediately,
        abandoning every remaining step. Traced via run.log: agent 20's
        "Contact with friends" plan (social, social, mobility, mobility) died
        right after step 0 ("Use smartphone for social interaction") got
        SocialBlock's silent `success: False, evaluation: "No target found in
        social network"` — the two mobility steps queued behind it were never
        attempted. Mobility steps tend to sit later in a plan (after
        prep/social steps), so they were disproportionately the ones losing
        out to this.

        Flipping success to True before delegating makes the vendored logic
        advance to the next step instead of ending the plan — the step's own
        `evaluation` text (e.g. "Failed to execute ...") is left untouched, so
        evaluate_and_adjust_needs still sees what actually happened when it
        scores the plan afterward.
        """
        current_plan = await self.memory.status.get("current_plan", False)
        if current_plan:
            step_index = current_plan.get("index", 0)
            steps = current_plan.get("steps", [])
            if not 0 <= step_index < len(steps):
                # PlanBlock accepts an LLM plan with "steps": [] (its validation
                # only loops over the steps). Vendored check_and_update_step then
                # raises IndexError on every tick before plan_generation can
                # replace the plan, freezing the agent for the rest of the run
                # (42 agents / 1.6% of agent-steps in 1000_7d_2026-12-20).
                # Drop the plan so a new one is generated this tick.
                print(f"$DEBUG$ - {self.name}: dropping unusable plan {current_plan.get('target')!r} (index {step_index}, {len(steps)} steps)")
                await self.memory.status.update("current_plan", None)
                return True
            if step_index < len(steps):
                evaluation = steps[step_index].get("evaluation")
                if evaluation and evaluation.get("success") is False:
                    print(f"$DEBUG$ - {self.name}: step {step_index} ({steps[step_index].get('intention')!r}) failed ({evaluation.get('evaluation')!r}) — skipping instead of aborting the plan")
                    evaluation["success"] = True
                    await self.memory.status.update("current_plan", current_plan)
        return await super().check_and_update_step()

    async def run(self):
        """Override: one agent's unhandled exception costs that agent one tick, not everyone the day.

        `simulationengine.py`'s `step()` runs every agent's `run()` inside a
        single `asyncio.gather(*tasks)` and re-raises any exception as a bare
        `RuntimeError`, which aborts the whole simulation. There is no
        per-agent isolation in the vendored engine. Weak models (Bielik-11B)
        produce malformed shapes often enough that any parse site without its
        own fallback is a run-killer, and the GetPerson RPC crash that ended
        the 2026-08-23 100-agent run at step 175/288 showed non-LLM failures
        do the same.

        Catches `Exception` only: `asyncio.CancelledError` is a `BaseException`
        and still propagates, so engine shutdown is unaffected. Returns 0.0
        (the vendored `run()` returns elapsed seconds, consumed only by
        `Logs.agent_time_log`). The traceback goes to the agentsociety logger
        at ERROR so it lands in `run.log` with a timestamp, and the firing is
        counted under `agent_tick_exception` in `guardrails.csv`.
        """
        try:
            return await super().run()
        except Exception:
            guardrails.bump("agent_tick_exception")
            get_logger().error(
                f"{self.name}: tick aborted by unhandled exception — skipping this agent for this step only\n"
                + traceback.format_exc()
            )
            return 0.0

    async def update_motion(self):
        """Override: don't let one bad GetPerson RPC response kill the entire run.

        Vendored `Agent.update_motion()` (agent.py) calls
        `self.environment.get_person(self.id)`, which round-trips through the
        city simulator's `GetPerson` RPC and `protobuf.py`'s `async_parse`.
        Confirmed via a 100-agent run's traceback (archived in
        `archive/100_agent_social_network_fix_validation_partial/run.log`):
        the RPC occasionally returns `None` for a given agent mid-tick, and
        `MessageToDict(None)` raises `AttributeError: 'NoneType' object has no
        attribute 'DESCRIPTOR'`. Every agent's `before_forward()` runs inside
        one shared `asyncio.gather(*tasks)` in `simulationengine.py`'s
        `step()`, so this one agent's bad RPC response was enough to kill the
        whole step (re-raised there as a bare `RuntimeError`) and abort the
        entire simulation — the run died at step 175/288, ~61% through the
        simulated day.

        Since the crash happens *inside* `environment.get_person()` before it
        returns, there's no return value to sanity-check — we just catch the
        failure and skip this tick's motion update for this agent only,
        leaving `self.status`'s existing position/motion fields as they were.
        A single missed motion refresh is a rounding error next to losing the
        rest of the simulated day.
        """
        if self.environment is None:
            raise ValueError("Environment is not initialized")
        try:
            resp = await self.environment.get_person(self.id)
        except Exception as e:
            guardrails.bump("get_person_rpc_failed")
            print(f"$DEBUG$ - {self.name}: update_motion() GetPerson call failed ({e!r}) — skipping this tick's motion update")
            return
        resp_dict = resp["person"]
        for k, v in resp_dict.get("motion", {}).items():
            await self.status.update(k, v, mode="replace")

    async def plan_generation(self):
        """Override to stash start-of-plan context onto the plan itself.

        We don't log here — logging a plan the moment it's generated meant the
        satisfaction delta shown was actually the *previous* plan's evaluation
        (evaluate_and_adjust_needs runs earlier in the same tick, right before
        a new plan is generated for the newly-selected need), which reads as
        if this new plan already had an effect it hasn't had yet. Instead we
        stash the plan's starting context onto current_plan itself, and
        TimeAwareNeedsBlock.evaluate_and_adjust_needs (utils/needs_block_custom.py)
        logs the plan exactly once, when its own outcome is actually known.

        The satisfaction/need snapshot itself must be fetched fresh right here,
        not cached from the top of the tick: needs_block.forward() (decay +
        update_when_plan_completed + determine_current_need) already ran
        earlier in this same forward() call, and can both finish the *previous*
        plan and select the need for *this* one in the same tick — a tick-start
        snapshot would predate the previous plan's own evaluation and mislabel
        this plan's true starting state (confirmed via run.log: a plan
        generated the instant its predecessor completed was logged with
        need_before/satisfaction_before from before that predecessor's
        evaluate_and_adjust_needs call, not the actual values in effect when
        this plan started).
        """
        cognition = await super().plan_generation()

        # cognition is non-None only when a fresh plan was just generated
        if cognition is not None:
            current_plan = await self.memory.status.get("current_plan")
            if current_plan and current_plan.get("target"):
                sim_day, sim_time = self.environment.get_datetime(format_time=True)
                current_plan["_sim_time_at_start"] = f"day{sim_day} {sim_time}"
                current_plan["_emotion_at_start"] = await self.memory.status.get("emotion_types")
                current_plan["_satisfaction_at_start"] = {
                    "hunger_satisfaction": await self.memory.status.get("hunger_satisfaction"),
                    "energy_satisfaction": await self.memory.status.get("energy_satisfaction"),
                    "safety_satisfaction": await self.memory.status.get("safety_satisfaction"),
                    "social_satisfaction": await self.memory.status.get("social_satisfaction"),
                    "current_need": await self.memory.status.get("current_need"),
                }
                await self.memory.status.update("current_plan", current_plan)

        return cognition

    async def _initialize_ict_devices(self):
        """Initialize ICT devices based on agent demographics"""
        # Get agent demographics from memory
        age = await self.memory.status.get("age", default_value=30)
        occupation = await self.memory.status.get("occupation", default_value="Other")

        # Assign devices based on demographics
        # Seeded per agent (string seeds hash deterministically) so every run
        # with the same population gets the same devices.
        self.ict_devices = assign_devices_to_agent(age, occupation, rng=random.Random(f"devices:{DEVICE_SEED}:{self.id}"))

        device_names = [d.name for d in self.ict_devices if d.device_type.value != "none"]
        print(f"$ANTENA$ - {self.name} owns ICT devices: {', '.join(device_names) if device_names else 'none'}")

        # Initialize home router based on home AOI
        try:
            home_data = await self.memory.status.get("home")
            if home_data:
                aoi_id = home_data.get("aoi_position", {}).get("aoi_id")
                if aoi_id is not None:
                    self.home_router = get_or_create_home_router(aoi_id)
                    print(f"$ANTENA$ - {self.name} home router: subnet {self.home_router.subnet_prefix}")
        except Exception as e:
            print(f"$ANTENA$ - {self.name} could not initialize home router: {e}")

    def _select_device_for_task(self, task_type: str) -> ICTDevice:
        """
        Select the most appropriate device for a given task type.

        Args:
            task_type: Type of task (browse, shop, work, stream, social, call)

        Returns:
            The selected device, or None device if no suitable device available
        """
        # Filter devices that can perform this task
        capable_devices = [d for d in self.ict_devices if d.can_perform_task(task_type)]

        if not capable_devices:
            return None

        # Task-specific preference order — work tasks prefer stationary devices,
        # portable tasks prefer smartphone, everything else prefers smartphone too.
        task_preferences = {
            "work":   ["desktop", "laptop", "tablet", "smartphone"],
            "stream": ["desktop", "laptop", "tablet", "smartphone"],
            "browse": ["smartphone", "laptop", "tablet", "desktop"],
            "shop":   ["smartphone", "laptop", "tablet", "desktop"],
            "social": ["smartphone", "tablet", "laptop", "desktop"],
            "call":   ["smartphone", "tablet", "laptop", "desktop"],
        }
        preference_order = task_preferences.get(task_type, ["smartphone", "laptop", "tablet", "desktop"])

        for device_type in preference_order:
            for device in capable_devices:
                if device.device_type.value == device_type:
                    return device

        # Fallback to first capable device
        return capable_devices[0]

    async def _select_website_for_task(self, task_type: str, action_description: str = "") -> str:
        """
        Use LLM to select an appropriate website based on task type and action description.

        Args:
            task_type: Type of task (browse, shop, work, stream, social, call)
            action_description: Specific description of what the agent is doing

        Returns:
            Website URL or generic fallback
        """
        # Build context from agent's known websites
        known_websites_context = ""
        if self.known_websites and len(self.known_websites) > 0:
            top_sites = sorted(self.known_websites, key=lambda x: x.get('score', 0), reverse=True)[:5]
            sites_list = [f"{w['website']} (visited {w.get('count', 1)} times)" for w in top_sites]
            known_websites_context = f"\n\nAgent's frequently visited websites:\n" + "\n".join(f"- {s}" for s in sites_list)

        # Build interests context (stable per agent, so it leads the user message)
        interests_context = ""
        if self.interests:
            top_interests = sorted(self.interests.items(), key=lambda x: x[1], reverse=True)[:3]
            interests_context = f"Agent's main interests: {', '.join(f'{k} ({v}/10)' for k, v in top_interests)}\n\n"

        # Pull candidate sites from the database for this action type
        action_type_pools = {
            "work":   WEBSITE_DATABASE.get("work_tools", []),
            "shop":   WEBSITE_DATABASE.get("e-commerce", []),
            "browse": (
                WEBSITE_DATABASE.get("news", []) +
                WEBSITE_DATABASE.get("food", []) +
                WEBSITE_DATABASE.get("travel", []) +
                WEBSITE_DATABASE.get("books", [])
            ),
            "stream": WEBSITE_DATABASE.get("movies", []) + WEBSITE_DATABASE.get("music", []),
            "social": WEBSITE_DATABASE.get("social_media", []),
            "call":   ["zoom.us", "meet.google.com", "teams.microsoft.com",
                       "skype.com", "whatsapp.com", "signal.org"],
        }
        pool = action_type_pools.get(task_type, [])
        # Merge with agent's known sites, exclude recently visited, deduplicate, sample 15
        candidates = list({s for s in pool + [w["website"] for w in self.known_websites]
                           if s not in self.recently_visited})
        if not candidates:  # all candidates were recently visited — reset and allow all
            candidates = list({s for s in pool + [w["website"] for w in self.known_websites]})
        random.shuffle(candidates)
        site_list = ", ".join(candidates[:15]) if candidates else "google.com"

        # Static rules -> system message; per-agent interests first in the user
        # message, per-call fields and the shuffled site list last
        # (research_notes/scaling/05_prompt_reordering.md).
        prompt = f"""{interests_context}Action type: {task_type}
Action description: {action_description}

Choose ONE website from this list that best matches the action description:
{site_list}

Website:"""

        try:
            # Use LLM to select website
            response = await self._toolbox.llm.atext_request(
                dialog=[
                    {"role": "system", "content": WEBSITE_SELECTION_SYSTEM_PROMPT},
                    {"role": "user", "content": prompt},
                ],
                max_tokens=50,
                temperature=0.7,  # Some randomness for variety
            )
            
            # Clean up the response
            website = response.strip().lower()
            # Remove common prefixes/suffixes
            website = website.replace('http://', '').replace('https://', '').replace('www.', '')
            # Take only the domain part (remove paths)
            if '/' in website:
                website = website.split('/')[0]
            # Remove any quotes or extra whitespace
            website = website.strip('"\'').strip()
            
            # Basic validation - should have a dot and be reasonable length
            if '.' in website and 3 < len(website) < 50 and ' ' not in website:
                self._record_visit(website)
                return website
            
        except Exception as e:
            print(f"$DEVICE$ - Failed to get LLM website selection: {e}")

        guardrails.bump("website_selection_fallback")
        # Fallback defaults — respect action_type first, then keywords
        type_fallbacks = {
            "work":   "outlook.com",
            "shop":   "allegro.pl",
            "stream": "youtube.com",
            "social": "facebook.com",
            "call":   "zoom.us",
            "browse": "google.com",
        }
        action_lower = action_description.lower()
        if task_type in type_fallbacks:
            site = type_fallbacks[task_type]
        elif 'email' in action_lower or 'mail' in action_lower:
            site = 'gmail.com'
        elif 'news' in action_lower or 'weather' in action_lower:
            site = 'news.google.com'
        elif 'video' in action_lower or 'movie' in action_lower:
            site = 'youtube.com'
        else:
            site = 'google.com'
        self._record_visit(site)
        return site

    def _record_visit(self, website: str, max_history: int = 10):
        """Track recently visited sites to prevent the same site being picked repeatedly."""
        if website in self.recently_visited:
            self.recently_visited.remove(website)
        self.recently_visited.append(website)
        if len(self.recently_visited) > max_history:
            self.recently_visited.pop(0)

    async def log_device_action(self, task_type: str, action_description: str, task_target: str = None, metadata: dict = None):
        """
        Log that the agent used a device to perform an action.

        Args:
            task_type: Type of task (browse, shop, work, stream, social, call)
            action_description: What the agent did
            task_target: What task was being solved
            metadata: Additional information
        """
        # Check if agent has internet (antenna or home WiFi)
        if not self.connected_antenna and not self.home_leased_ips:
            print(f"$DEVICE$ - {self.name} tried to use device but has no internet connection")
            return

        # Select appropriate device
        device = self._select_device_for_task(task_type)

        if not device or device.device_type.value == "none":
            print(f"$DEVICE$ - {self.name} has no device capable of task: {task_type}")
            return

        device_id = f"{self.id}_{device.device_type.value}"

        # Select an appropriate website for this task using LLM
        website = await self._select_website_for_task(task_type, action_description)

        # Get the stable per-site browser ID for this (device, site) pair
        browser_id = device.get_browser_id_for_site(website) if website else None

        # Resolve current IP and simulated time
        ip_address = self._get_current_ip(device_id)
        sim_day, sim_time = self.environment.get_datetime(format_time=True)

        # Add website to metadata
        enhanced_metadata = metadata.copy() if metadata else {}
        if website:
            enhanced_metadata["website_visited"] = website

        # Log the device usage with website information
        log_device_usage(
            agent_id=self.id,
            agent_name=self.name,
            device_id=device_id,
            device_type=device.device_type.value,
            device_name=device.name,
            browser_id=browser_id,
            action_type=task_type,
            action_description=action_description,
            task_target=task_target,
            success=True,
            metadata=enhanced_metadata,
            website=website,
            ip_address=ip_address,
            sim_time=f"day{sim_day} {sim_time}",
        )

        if website:
            print(f"$DEVICE$ - {self.name} used {device.name} to visit {website}: {action_description}")
        else:
            print(f"$DEVICE$ - {self.name} used {device.name} to: {action_description}")

    async def log_message_event(self, event: str, peer_id: int, action_description: str):
        """
        Log a network-layer event for an actual chat message send/receive.

        Unlike log_device_action, this fires on every real do_chat/MessageBlock
        exchange regardless of whether the planning LLM happened to attach a
        device_usage field to the step, and skips the LLM-based website
        selection (not meaningful for a peer-to-peer message) so it stays cheap
        at message volume. Mirrors a real call-detail record: own device/IP/
        antenna plus the peer's agent_id, no message content.
        """
        if not self.connected_antenna and not self.home_leased_ips:
            print(f"$DEVICE$ - {self.name} {event} with no internet connection (unlogged)")
            return

        device = self._select_device_for_task("call")
        if not device or device.device_type.value == "none":
            return

        device_id = f"{self.id}_{device.device_type.value}"
        ip_address = self._get_current_ip(device_id)
        sim_day, sim_time = self.environment.get_datetime(format_time=True)

        log_device_usage(
            agent_id=self.id,
            agent_name=self.name,
            device_id=device_id,
            device_type=device.device_type.value,
            device_name=device.name,
            browser_id=None,
            action_type="call",
            action_description=action_description,
            task_target=None,
            success=True,
            metadata={"event": event, "peer_id": peer_id},
            website=None,
            ip_address=ip_address,
            sim_time=f"day{sim_day} {sim_time}",
        )
        print(f"$DEVICE$ - {self.name} {event} (peer={peer_id}) via {device.name}")

    async def do_chat(self, message) -> str:
        """Replaces the vendored social-message branch of SocietyAgent.do_chat().

        Why: the vendored version showed the model 200 characters of history
        and no guidance on when a chat is over, so every plan-driven "send a
        message to a friend" step started a reply loop that ran for the rest
        of the simulated day (2026-10-10 run: 189 conversations, median 113
        turns; ~190 do_chat LLM calls per step, 60-66% of all tokens by
        mid-afternoon). See CHAT_REPLY_PROMPT in utils/prompts.py for the
        decision rules and data-derived examples.

        What changed vs. vendored:
        - The model sees the last TRANSCRIPT_TURNS turns as a transcript, the
          turn count, current sim time, what I'm doing, and explicit
          end-of-conversation rules with examples. It also returns
          `ends_conversation`, which is only logged — nothing is enforced.
          Every received message gets its own decision; there is no reply
          budget, cooldown or silent drop (deliberately — see module top).
        - Stored chat_histories[peer] is trimmed to HISTORY_KEEP_TURNS.
        - Transcript printing is opt-in via LOG_CHAT_HISTORY=1 (the vendored
          code logged the full history at INFO on every message).
        - Unparsable model output -> no reply this time (counted as
          `chat_decision_parse_fallback`); next message gets a fresh decision.
        Vendored behaviour kept: memory stream entry and cognition
        emotion_update on every received message; economic messages delegate
        to the vendored implementation.
        """
        payload = getattr(message, "payload", {}) or {}
        if payload.get("type", "social") != "social":
            return await super().do_chat(message)

        sender_id = message.from_id
        if not sender_id:
            return ""
        content = payload.get("content", "Hello, how are you?")
        if isinstance(content, dict):
            content = content.get("content", "Hello, how are you?")
        content = str(content)

        await self.log_message_event(
            event="message_received",
            peer_id=sender_id,
            action_description="Received a chat message",
        )

        description = f"You received a social message: {content}"
        await self.memory.stream.add(topic="social", description=description)
        if self.params.enable_cognition:
            try:
                await self.cognition_block.emotion_update(description)
            except Exception as e:
                guardrails.bump("vendored_emotion_update_failed")
                get_logger().warning(f"{self.name}: emotion_update on chat failed: {e!r}")

        chat_histories = await self.memory.status.get("chat_histories") or {}
        if not isinstance(chat_histories, dict):
            chat_histories = {}
        turns = _split_chat_turns(chat_histories.get(sender_id, ""))
        turns.append(("them", content))
        turns = turns[-HISTORY_KEEP_TURNS:]
        chat_histories[sender_id] = _join_chat_turns(turns)
        await self.memory.status.update("chat_histories", chat_histories)

        relationship_strength = 0.0
        relationship_type = "I don't know him/her"
        for relation in await self.memory.status.get("social_network", []) or []:
            if getattr(relation, "target_id", None) == sender_id:
                relationship_strength = getattr(relation, "strength", 0.0)
                relationship_type = getattr(relation, "kind", relationship_type)
                break

        current_intention = "I am doing nothing"
        current_plan = await self.memory.status.get("current_plan")
        if current_plan and current_plan.get("steps"):
            step_index = current_plan.get("index", 0)
            steps = current_plan["steps"]
            if 0 <= step_index < len(steps):
                current_intention = steps[step_index].get("intention", current_intention)

        my_replies = sum(1 for who, _ in turns if who == "me")
        sim_day, sim_time = self.environment.get_datetime(format_time=True)
        prompt = CHAT_REPLY_PROMPT.format(
            gender=await self.memory.status.get("gender", "unknown"),
            occupation=await self.memory.status.get("occupation", "unknown"),
            personality=await self.memory.status.get("personality", "unknown"),
            emotion=await self.memory.status.get("emotion_types", "unknown"),
            current_time=f"day{sim_day} {sim_time}",
            current_intention=current_intention,
            relationship_type=relationship_type,
            relationship_strength=relationship_strength,
            turn_count=len(turns),
            my_replies=my_replies,
            transcript=_render_transcript(turns[:-1], TRANSCRIPT_TURNS),
            content=content,
        )

        try:
            raw = await self.llm.atext_request(
                dialog=[
                    {"role": "system", "content": CHAT_REPLY_SYSTEM_PROMPT},
                    {"role": "user", "content": prompt},
                ],
                response_format={"type": "json_object"},
            )
            parsed = json_repair.loads(raw)
            if not isinstance(parsed, dict):
                raise ValueError(f"not a JSON object: {raw!r}")
        except Exception as e:
            guardrails.bump("chat_decision_parse_fallback")
            get_logger().warning(f"{self.name}: do_chat decision unusable ({e!r}); not replying to {sender_id} this time")
            return ""

        should_respond = str(parsed.get("should_respond", "NO")).strip().upper().startswith("Y")
        ends = parsed.get("ends_conversation", not should_respond)
        ends = (ends is True) or (isinstance(ends, str) and ends.strip().lower() in ("true", "yes"))
        reply = str(parsed.get("response_content") or "").strip()

        if LOG_CHAT_HISTORY:
            print(
                f"$CHAT$ - {self.name} <- {sender_id} (turn {len(turns)}, my replies {my_replies}, {sim_time}):\n"
                + _render_transcript(turns, TRANSCRIPT_TURNS)
                + f"\n  -> respond={should_respond} ends={ends} reply={reply!r}"
            )

        if not should_respond or not reply:
            return ""

        turns.append(("me", reply))
        chat_histories[sender_id] = _join_chat_turns(turns[-HISTORY_KEEP_TURNS:])
        await self.memory.status.update("chat_histories", chat_histories)
        await self.send_message_to_agent(sender_id, reply)
        return reply

    def _get_current_ip(self, device_id: str):
        """Return the current IP address for a device, or None if unavailable."""
        if device_id in self.home_leased_ips:
            return self.home_leased_ips[device_id]
        if self.connected_antenna:
            for conn in self.connected_antenna.connected_devices.get(self.id, []):
                if conn.get("device_id") == device_id:
                    return conn.get("ip_address")
        return None

    async def _handle_website_browsing(self, duration: int):
        """Handle website browsing logic"""
        if not self.connected_antenna:
            self.current_website = None
            self.website_start_time = None
            return

        # If not currently browsing, decide whether to start
        if not self.current_website:
            if random.random() < 0.3:  # 30% chance to start browsing
                await self._start_browsing()
        else:
            # Update browsing duration
            self.browsing_duration += duration
            
            # Check if we should stop browsing
            if self.browsing_duration >= self.expected_duration:
                await self._stop_browsing()

    async def _start_browsing(self):
        """
        Start browsing a new website using the antenna's surf_internet method
        """
        if not self.connected_antenna:
            return

        website, duration = self.connected_antenna.surf_internet(
            agent_id=self.id,
            agent_name=self.name,
            interests=self.interests,
            known_websites=self.known_websites
        )

        if website:
            self.current_website = website
            self.website_start_time = datetime.datetime.now()
            self.browsing_duration = 0
            self.expected_duration = duration
            print(f"$ANTENA$ - {self.name} started browsing {website}")

            # Log the device usage for browsing
            self.log_device_action(
                task_type="browse",
                action_description=f"Browse {website}",
                task_target="Access information online",
                metadata={"website": website, "expected_duration": duration}
            )

    async def _stop_browsing(self):
        """
        Stop browsing current website
        """
        if self.current_website:
            print(f"$ANTENA$ - {self.name} stopped browsing {self.current_website} after {self.browsing_duration} ticks")
            self.current_website = None
            self.website_start_time = None
            self.browsing_duration = 0
            self.expected_duration = 0

    def _is_at_home(self, position: dict) -> bool:
        if self.home_xy is None or self.home_router is None:
            return False
        dx = position["x"] - self.home_xy["x"]
        dy = position["y"] - self.home_xy["y"]
        return (dx * dx + dy * dy) ** 0.5 < HOME_AT_DISTANCE

    async def connect_to_nearest_antenna(self, position: dict):
        # Capture home position on first call (agents start at home)
        if self.home_xy is None:
            self.home_xy = {"x": position["x"], "y": position["y"]}

        at_home = self._is_at_home(position)

        if at_home:
            # Disconnect from antenna if was connected
            if self.connected_antenna:
                self.connected_antenna.disconnect_agent(self.id)
                self.connected_antenna = None

            # Connect to home router if not already connected
            if self.home_router and not self.home_leased_ips:
                self.home_leased_ips = self.home_router.connect_devices(
                    agent_id=self.id,
                    agent_name=self.name,
                    devices=self.ict_devices,
                )
                print(f"$ANTENA$ - {self.name} connected to home WiFi ({self.home_router.subnet_prefix})")
        else:
            # Disconnect from home router if was connected
            if self.home_router and self.home_leased_ips:
                self.home_router.disconnect_devices(
                    agent_id=self.id,
                    agent_name=self.name,
                    devices=self.ict_devices,
                    leased_ips=self.home_leased_ips,
                )
                self.home_leased_ips = {}
                print(f"$ANTENA$ - {self.name} disconnected from home WiFi")

            # Disconnect from previous antenna
            if self.connected_antenna:
                self.connected_antenna.disconnect_agent(self.id)
                self.connected_antenna = None

            nearest_antenna = await self.get_nearest_antenna(position, 10000.0)
            if nearest_antenna:
                self.connected_antenna = nearest_antenna
                nearest_antenna.connect_agent(
                    agent_id=self.id,
                    agent_name=self.name,
                    devices=self.ict_devices,
                )
                print(f"$ANTENA$ - {self.name} connected to antenna {nearest_antenna.id} at position {position}")
                logger.info(f"{self.name} connected to antenna {nearest_antenna.id} - {position}")
            else:
                print(f"$ANTENA$ - {self.name} is out of range of any antenna at position {position}")
                logger.warning(f"{self.name} is out of range of any antenna - {position}")

    async def get_nearest_antenna(self, agent_position: dict, range_meters: float):
        nearest = min(ANTENNAS, key=lambda a: self._distance(agent_position, a.position))
        return nearest if nearest.is_within_range(agent_position) else None

    def _distance(self, pos1: dict, pos2: dict) -> float:
        pos = math.sqrt(
            (pos1["x"] - pos2["x"]) ** 2 + (pos1["y"] - pos2["y"]) ** 2
        )
        return pos

    def _assign_interests(self):
        """
        Assigns the agent 3 to 5 main interests with a score from 0 to 10.
        """
        all_interests = list(WEBSITE_DATABASE.keys())
        num_interests = random.randint(3, 5)
        selected_interests = random.sample(all_interests, num_interests)
        
        interests_with_scores = {}
        for interest in selected_interests:
            interests_with_scores[interest] = random.randint(0, 10)
        return interests_with_scores
    
    def _generate_initial_websites(self):
        """
        Generates a base set of websites based on the agent's main interests.
        """
        initial_websites = []
        for interest, score in self.interests.items():
            num_sites_to_add = max(1, min(5, int(score / 2) + 1))

            available_sites = WEBSITE_DATABASE.get(interest, [])
            if available_sites:
                selected_sites = random.sample(
                    available_sites, 
                    min(len(available_sites), num_sites_to_add)
                )

                for site in selected_sites:
                    website_score = random.randint(0, 10) 
                    initial_websites.append({
                        "website": site,
                        "score": website_score,
                        "count": 1,
                        "timestamp": datetime.datetime.now().isoformat()
                    })
        return initial_websites
        return initial_websites
