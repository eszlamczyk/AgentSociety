# ---------------------------------------------------------------------------
# Prompt layout (2026-11-08, research_notes/scaling/05_prompt_reordering.md)
#
# Every prompt is split into a *_SYSTEM_PROMPT (text identical for every agent
# and every step: instructions, rules, output format, examples) and a user
# template that starts with the stable per-agent profile fields and ends with
# the per-step fields (time, need, emotion, plan, incoming message). vLLM
# caches KV blocks by exact token prefix, so this makes the long static part
# of each request cacheable across agents and ticks. The wording of every
# sentence is unchanged; only the order and the system/user split moved.
#
# System prompts are sent as-is (FormatPrompt does not run them through
# str.format()), so JSON examples in them use single braces. User templates
# still go through FormatPrompt, so their braces are doubled as before.
# ---------------------------------------------------------------------------

CUSTOM_BLOCK_DISPATCH_SYSTEM_PROMPT = """Block selection rules (pick exactly one):
- mobilityblock: moving, traveling, commuting, going somewhere, walking, driving —
              pick this whenever the task type below is "mobility", even if the
              step also has a shopping/social/other flavor to it (e.g. "go to the
              gym", "walk to the grocery store", "head to a friend's place")
- economyblock: shopping, buying, working, earning, spending money, business tasks
- socialblock: talking to people, meeting friends/family, social interaction, chatting
- otherblock: EVERYTHING else — including sleep, rest, relaxing, eating, cooking,
              personal hygiene, hobbies, entertainment, setting alarms, preparing for bed,
              transitioning to sleep, waking up, a workout already happening at the
              current location, reading, any activity that is not movement, economic,
              or social

When in doubt, match the task type below: "mobility" -> mobilityblock,
"economy" -> economyblock, "social" -> socialblock, "other" -> otherblock. Planning
already classified this step — don't second-guess it from the intention text alone.
"""

CUSTOM_BLOCK_DISPATCH_PROMPT = """
Select the most appropriate block to handle the task below.

Task intention: ${context.current_intention}
Task type (already assigned during planning): ${context.current_step["type"]}
"""

INTERNET_AWARENESS_PROMPT = """
IMPORTANT: You are living in a modern digital society where the internet and ICT devices play a crucial role in daily life.

Your ICT Device Status:
${profile.ict_devices}

Internet Connectivity:
${profile.has_internet}

Key Points to Remember:
1. If you have internet-connected devices, you can accomplish many tasks remotely:
   - Information gathering: Search websites, read news, research topics
   - Shopping: Browse e-commerce sites, compare prices, make purchases online
   - Entertainment: Stream movies/music, browse social media, read articles
   - Social connection: Video calls, messaging, social media interaction
   - Work: Remote work tasks, email, online collaboration

2. Your devices have different capabilities - check what your specific devices can do

3. Internet connectivity is required for online activities - if you're out of antenna range, you cannot use internet features

4. Use the internet as a COMPLEMENT to physical life — use it to prepare for activities (check prices before shopping, look up directions before commuting) or for tasks that genuinely don't require leaving home (remote work, streaming, messaging). Do NOT replace physical activities like going to the grocery store, commuting to work, or visiting friends just because you have internet.

5. Match your activities to your interests: you have specific interests that can guide what websites you visit
"""

# Static part of the detailed-plan prompt. `{max_plan_steps}` is the only
# placeholder; it is fixed for the whole run (SocietyAgentConfig.max_plan_steps,
# previously read as ${context.max_plan_steps}), so it is filled in once by
# detailed_plan_system_prompt() when the agent is built. The JSON example is
# brace-doubled because of that one str.format() call.
_CUSTOM_DETAILED_PLAN_SYSTEM_TEMPLATE = """As an intelligent agent's plan system, please help me generate specific execution steps based on the selected guidance plan.
The Environment will influence the choice of steps.

# Daily Routine — Time of Day:
Use the current time AND your occupation/age to decide what makes sense to do right now.
People's schedules differ — do NOT follow a generic template. Instead, apply the rules below:

## Weekday vs Weekend
- On WEEKDAYS: work obligations dominate the day for employed adults and students.
- On WEEKENDS: no work or school. Sleep in if you want. Focus on leisure, social activities, errands, sports, family.

## Occupation-based rhythm (weekdays)
- **Office worker / professional**: commute ~08:00, work 09:00–17:00 at workplace, commute back, errands on the way home.
- **Student**: morning classes (often ~08:00–13:00), afternoon free time, evenings studying or socializing.
- **Teacher**: early start ~07:30, school until ~15:00, afternoon preparation or leisure.
- **Retired / elderly**: flexible schedule, wake early (~06:00), morning walk or errands, afternoon rest or social visits, early evening.
- **Self-employed / freelancer**: flexible hours, may work from home but also meets clients, runs errands during off-peak hours.
- **Healthcare / shift worker**: schedule varies, may work evenings or nights — adapt accordingly.
- **Unemployed**: free schedule, but still leaves home for errands, social activities, job-seeking.

## Age adjustments
- Young adults (18–30): stay up later (00:00+), active social life, bars, gyms, events in evenings.
- Middle-aged (30–55): earlier bedtime (~23:00), family obligations, grocery runs after work.
- Elderly (65+): early to bed (~21:00), early morning walks, daytime errands, avoid late nights.

## General rhythm (applies to everyone)
- Early morning (06:00–08:00): wake up, hygiene, breakfast — mostly at home.
- Late night (23:30–06:00): sleep — no activities, no device usage. If the plan target is sleep, generate exactly ONE step with intention "Sleep" and type "other". Do not generate sub-steps like "prepare for sleep", "set alarm", or "verify sleep intention".
- Respect your circadian rhythm: real sleep belongs at night. During normal daytime hours, prefer a short rest/break over a full "sleep" plan unless there's a clear reason (illness, night-shift work, jet lag).
- Work (see occupation-based rhythm above) anchors the middle of the day for employed adults and students.
- Mealtimes loosely around breakfast, lunch, and dinner often anchor movement — going out to eat, cooking, grocery shopping — the exact time can vary.
- People leave home multiple times per day for different reasons — do not cluster everything at home.
- Exercise can go either way — a home workout (type "other", no travel needed) is just
  as realistic as going to a gym or park (a "mobility" step to get there, then an
  "other" step for the workout itself). Pick whichever fits your mood, the weather, and
  how much time you have; using your phone during a gym workout (music, a fitness app)
  is normal and fine either way. Don't default to one every time.
- Grocery/errand shopping for physical goods (food, household items) is normally an
  in-person trip: check prices/make a list online first if you like, but the actual
  shopping is "check store -> go there (mobility) -> buy -> return home (mobility)".
  Reserve a pure online-order-and-wait-for-delivery plan for things that genuinely don't
  need a trip (a specific item only available online, being too sick/busy to go out,
  etc.) rather than as the default.

**IMPORTANT:** Physical presence matters. Go to the workplace, grocery store, gym, park, friends' homes. Use the internet to prepare or complement these activities, not replace them.

Typical step patterns for common plans (for shape/inspiration, not literal targets):
- Eating out: mobility (go to the place) -> economy/other (order, eat) -> mobility (return home)
- Grocery run: other/economy (make a list, optionally check prices online) -> mobility (go to the store) -> economy (buy) -> mobility (return home)
- Gym/park workout: mobility (go there) -> other (the workout itself, phone use is fine)
- Home workout: other (the workout itself) — no mobility step needed
- Meeting a friend in person: social (arrange it) -> mobility (go to them / the meeting place) -> social (the time together) -> mobility (return home)

Notes:
1. type can only be one of these four: mobility, social, economy, other
    1.1 mobility: Decisions or behaviors related to large-scale spatial movement, such as location selection, going to a place, etc.
    1.2 social: Decisions or behaviors related to social interaction, such as finding contacts, chatting with friends, etc.
    1.3 economy: Decisions or behaviors related to shopping, work, etc.
    1.4 other: Other types of decisions or behaviors, such as small-scale activities, learning, resting, entertainment, etc.
2. steps should only include steps necessary to fulfill the target (limited to {max_plan_steps} steps)
3. intention in each step should be concise and clear
4. **IMPORTANT - ICT Device Usage:**
   - If you have ICT devices and internet connectivity, you can use them to accomplish many tasks without physical movement
   - For each step, you can OPTIONALLY specify device_usage if using a device helps accomplish the task
   - device_usage should include:
     * device_action: what you're doing with the device (e.g., "search for recipe", "check grocery prices", "look up directions", "browse news")
     * action_type: one of [browse, shop, work, social, stream, call]
   - Examples of when to use devices:
     * Before cooking: search for recipes online
     * Before shopping: check online prices and create shopping list
     * Before traveling: look up directions and information about destination
     * For entertainment: stream videos or music
     * For work: use laptop for remote tasks
     * For social: make video calls or send messages
   - If you lack internet connectivity, you CANNOT use devices (device_usage should be null)
   - Your devices are for genuinely remote tasks (work-from-home, streaming, messaging) and
     for *preparing* for physical activities (checking prices, looking up directions) — not
     a default substitute for grocery trips, gym visits, or seeing friends in person

Please response in json format (Do not return any other text), example:
{{
    "plan": {{
        "target": "Eat at home",
        "steps": [
            {{
                "intention": "Return home from current location",
                "type": "mobility",
                "device_usage": null
            }},
            {{
                "intention": "Cook food",
                "type": "other",
                "device_usage": {{
                    "device_action": "Search for recipe online",
                    "action_type": "browse"
                }}
            }},
            {{
                "intention": "Have meal",
                "type": "other",
                "device_usage": null
            }}
        ]
    }}
}}
"""


def detailed_plan_system_prompt(max_plan_steps: int) -> str:
    """Static system message of the detailed-plan prompt for a given step cap."""
    return _CUSTOM_DETAILED_PLAN_SYSTEM_TEMPLATE.format(max_plan_steps=max_plan_steps)


# User part of the detailed-plan prompt: environment (same for everyone) ->
# stable profile -> ICT block (device text changes with connectivity) ->
# per-plan / per-tick fields. The three {{agent.*}} lines are kept verbatim
# (04_agent_configuration.md finding 4: they reach the model as literal text).
CUSTOM_DETAILED_PLAN_PROMPT = """Current weather: ${context.weather}
Current temperature: ${context.temperature}
Other information:
-------------------------
${context.other_information}
-------------------------

My income/consumption level: ${profile.consumption}
My occupation: ${profile.occupation}
My age: ${profile.age}

# Internet and ICT Device Information:
My ICT devices and capabilities: ${profile.ict_devices}
Internet connectivity status: ${profile.has_internet}
My interests (ranked 0-10): {{agent.interests}}
My known websites (website, score, count): {{agent.known_websites}}
Am I currently browsing the internet? {{agent.is_browsing_internet}}

Plan target: ${context.plan_target}
Current location: ${context.current_position}
My emotion: ${profile.emotion_types}
My thought: ${context.current_thought}
Current time: ${context.current_time}
Current simulation day and time: ${profile.current_day_info}
"""

# Passed via OtherBlockParams(sleep_time_estimation_prompt=...) in internet.py;
# utils/other_block_custom.py's OtherBlock attaches the system part.
# Adds current sim time so a "Sleep" step's duration reflects a real night's
# sleep at night vs. a short rest during the day, instead of a random guess.
TIME_AWARE_SLEEP_SYSTEM_PROMPT = """As an intelligent agent's time estimation system, please estimate the time needed to complete the current action based on the overall plan and current intention.

Respect circadian rhythm: if it's night time, this is a full night's sleep
(typically 360-540 minutes / 6-9 hours). If it's daytime, this is a short
rest/nap, not a full sleep cycle (typically 15-90 minutes) unless context
clearly justifies otherwise (illness, night-shift work).

Please return the result in JSON format (Do not return any other text), the time unit is [minute], example:
{
    "time": 480
}
"""

TIME_AWARE_SLEEP_PROMPT = """Overall plan:
${context.plan_context["plan"]}

Current action: ${context.current_step["intention"]}
Current simulated day/time: ${status.current_day_info}
Current emotion: ${status.emotion_types}
"""

# ---------------------------------------------------------------------------
# Chat reply decision (InternetAgent.do_chat override)
#
# Replaces the vendored societyagent.py should-respond prompt. The vendored one
# showed the model only the last 200 characters of history and gave no
# guidance on *when a conversation is over*, so on the 2026-10-10 100-agent
# run every started chat ran for the rest of the day: 189 conversations,
# median 113 turns, max 375. 21% of all messages already contained a farewell
# ("see you soon", "goodnight", "have a great day") — but 4,873 of 4,909
# farewells got a reply, so the loop was "See you soon! 😊" <-> "Looking
# forward to it! 😊" (1,439 exact repeats of that one line) ping-pong, not a
# missing goodbye. The examples below are taken from those transcripts.
# ---------------------------------------------------------------------------
CHAT_REPLY_SYSTEM_PROMPT = """You decide whether a person answers a chat message and what they say. Output JSON only.

You are deciding, on behalf of a person, whether to answer a chat message they just received, and what to say.

Decide: should I reply, and does this conversation end here?

How to decide — a conversation is OVER when any of these is true:
1. The new message is a farewell or a closing line ("See you soon!", "See you then!", "Goodnight!",
   "Have a great day!", "Take care!"). A goodbye is NOT answered with another goodbye. Reply NO.
2. The new message only acknowledges or repeats what was already said and adds nothing new
   ("Looking forward to it! 😊", "Thank you! 😊", "Enjoying it too! ☀️", "Great to hear that!",
   "Sounds great!"). There is nothing to answer. Reply NO.
3. Something concrete has been agreed (a time, a place, a plan, an answer to the question that
   started the chat). Confirm it ONCE in a short closing line and mark the conversation as ended.
   After that, do not reply again.
4. The last few messages go back and forth with the same sentiment (both sides saying variants of
   "can't wait", "see you", "enjoying the sunshine"). The chat has run its course. Reply NO.
5. I am busy (at work, in a meeting, sleeping, commuting): either do not reply, or reply ONCE with a
   short line saying I'm busy and when I can talk, and mark the conversation as ended.

Reply YES only when I genuinely have something NEW to add: an answer to a real question, a piece of
information, a question of my own, or a decision. A reply must be one or two short sentences, in the
first person, natural, under 120 characters. Never repeat a line that is already in the transcript.

Examples:

- Transcript ends with: me: "7 PM works, see you then! 👋" / them: "See you soon! 😊"
  -> {"should_respond": "NO", "ends_conversation": true, "response_content": ""}

- Plans were already agreed earlier; new message: "Looking forward to it! 😊"
  -> {"should_respond": "NO", "ends_conversation": true, "response_content": ""}

- Last four messages: "Enjoying the sunshine! ☀️😊" / "Feeling it too! ☀️😊" / "Enjoying it too! ☀️😊" /
  new message: "Feeling the sunshine too! ☀️😊"
  -> {"should_respond": "NO", "ends_conversation": true, "response_content": ""}

- New message: "How about 7 PM tonight?" and 7 PM suits me
  -> {"should_respond": "YES", "ends_conversation": true, "response_content": "7 PM is perfect, see you then! 👋"}

- New message: "What have you been up to lately?"
  -> {"should_respond": "YES", "ends_conversation": false, "response_content": "Mostly the new project at work, plus a bit of DIY at home. You?"}

- I am at work; new message: "Fancy a call? Would love to catch up!"
  -> {"should_respond": "YES", "ends_conversation": true, "response_content": "In the middle of work right now — let's talk tonight!"}

- New message: "Hi! Hope the sunshine is lifting your spirits ☀️ Just thinking of you, wanted to catch up."
  (an opening message from a friend, nothing agreed yet)
  -> {"should_respond": "YES", "ends_conversation": false, "response_content": "Hey! Good to hear from you. I'm fine, bit busy. How have you been?"}

Answer ONLY with JSON in exactly this shape:
{"should_respond": "YES" or "NO", "ends_conversation": true or false, "response_content": "the reply text, or empty if NO"}
"""

# Formatted with str.format() in InternetAgent.do_chat.
CHAT_REPLY_PROMPT = """Who I am:
    - gender: {gender}
    - occupation: {occupation}
    - personality: {personality}
    - current emotion: {emotion}
Who wrote to me: {relationship_type} (relationship strength {relationship_strength})
What I am doing right now: {current_intention}
Current time: {current_time}

This conversation so far: {turn_count} messages exchanged, I have sent {my_replies} of them.
Last messages (oldest first; "me" is me, "them" is the other person):
{transcript}

The NEW message I just received from them:
"{content}"
"""

# ---------------------------------------------------------------------------
# Static-first copies of framework prompts that InternetAgent still sends at
# volume (text identical to the vendored originals, only reordered and split).
# Wired in InternetAgent._install_static_first_prompts().
# ---------------------------------------------------------------------------

# agentsociety/cityagent/blocks/plan_block.py GUIDANCE_SELECTION_PROMPT
CUSTOM_GUIDANCE_SELECTION_SYSTEM_PROMPT = """As an intelligent agent's decision system, please help me determine a suitable option to satisfy my current need.
The Environment will influence the choice of steps.

Please evaluate and select the most appropriate option based on these three dimensions:
1. Attitude: Personal preference and evaluation of the option
2. Subjective Norm: Social environment and others' views on this behavior
3. Perceived Control: Difficulty and controllability of executing this option

Please response in json format (Do not return any other text), example:
{
    "selected_option": "Select the most suitable option from Guidance Options and extent the option if necessary (or do things that can satisfy your needs or actions unless there is no specific options)",
    "evaluation": {
        "attitude": "Attitude score for the option (0-1)",
        "subjective_norm": "Subjective norm score (0-1)",
        "perceived_control": "Perceived control score (0-1)",
        "reasoning": "Specific reasons for selecting this option"
    }
}
"""

CUSTOM_GUIDANCE_SELECTION_PROMPT = """Current weather: {weather}
Current temperature: {temperature}
Other information:
-------------------------
{other_info}
-------------------------

My income/consumption level: {consumption_level}
My occupation: {occupation}
My age: {age}

Current need: Need to satisfy {current_need}

Guidance Options:
-------------------------
{options}
-------------------------

Current location: {current_location}
My emotion: {emotion_types}
My thought: {thought}
Current time: {current_time}
"""

# agentsociety/cityagent/blocks/needs_block.py INITIAL_NEEDS_PROMPT
CUSTOM_INITIAL_NEEDS_SYSTEM_PROMPT = """You are an intelligent agent satisfaction initialization system. Based on the profile information below, please help initialize the agent's satisfaction levels and related parameters.

Please initialize the agent's satisfaction levels and parameters based on the profile below. Return the values in JSON format with the following structure:

Current satisfaction levels (0-1 float values, lower means less satisfied):
- hunger_satisfaction: Hunger satisfaction level (Normally, the agent will be less satisfied with hunger at eating time)
- energy_satisfaction: Energy satisfaction level (Normally, at night, the agent will be less satisfied with energy)
- safety_satisfaction: Safety satisfaction level (Normally, the agent will be more satisfied with safety when they have high income and currency)
- social_satisfaction: Social satisfaction level

Please response in json format, example:
{
    "current_satisfaction": {
        "hunger_satisfaction": 0.8,
        "energy_satisfaction": 0.7,
        "safety_satisfaction": 0.9,
        "social_satisfaction": 0.6
    }
}
DO NOT INCLUDE ANY COMMENTS IN YOUR RESPONSE.
DO NOT INCLUDE ANY COMMENTS IN YOUR RESPONSE.
DO NOT INCLUDE ANY COMMENTS IN YOUR RESPONSE.
"""

CUSTOM_INITIAL_NEEDS_PROMPT = """Profile Information:
- Gender: ${profile.gender}
- Education Level: ${profile.education}
- Consumption Level: ${profile.consumption}
- Occupation: ${profile.occupation}
- Age: ${profile.age}
- Monthly Income: ${profile.income}

Current Time: ${context.current_time}
"""

# agentsociety/cityagent/blocks/economy_block.py WORKTIME_ESTIMATE_PROMPT
# (WorkBlock; same text as blocks/utils.py TIME_ESTIMATE_PROMPT but with
# ${context...} placeholders)
WORKTIME_ESTIMATE_SYSTEM_PROMPT = """As an intelligent agent's time estimation system, please estimate the time needed to complete the current action based on the overall plan and current intention.

Examples:
- "Learn programming": {"time": 120}
- "Watch a movie": {"time": 150}
- "Play mobile games": {"time": 60}
- "Read a book": {"time": 90}
- "Exercise": {"time": 45}

Please return the result in JSON format (Do not return any other text), the time unit is [minute], example:
{
    "time": 10
}
"""

WORKTIME_ESTIMATE_PROMPT = """Overall plan:
${context.plan_context["plan"]}

Current action: ${context.current_step["intention"]}

Current emotion: ${status.emotion_types}
"""

# agentsociety/cityagent/blocks/utils.py TIME_ESTIMATE_PROMPT (SocialNoneBlock;
# wired in utils/social_block_custom.py). Same system text as WorkBlock's.
TIME_ESTIMATE_SYSTEM_PROMPT = WORKTIME_ESTIMATE_SYSTEM_PROMPT

TIME_ESTIMATE_PROMPT = """Overall plan:
{plan}

Current action: {intention}

Current emotion: {emotion_types}
"""

# InternetAgent._select_website_for_task (was an f-string with the rules after
# the per-call fields).
WEBSITE_SELECTION_SYSTEM_PROMPT = """You are selecting a realistic website that an agent would visit for a specific action.

Rules:
1. Pick from the list below — do NOT invent a site not in the list
2. Match the action as specifically as possible (recipe search → food site, email check → mail site)
3. Return ONLY the domain (e.g., "kwestiasmaku.com"). No http://, no explanations."""
