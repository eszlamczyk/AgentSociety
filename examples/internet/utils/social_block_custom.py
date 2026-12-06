"""
Network-aware social messaging.

The vendored MessageBlock (agentsociety.cityagent.blocks.social_block) sends
a real chat message via self.agent.send_message_to_agent(), but never touches
this example's antenna/device logging system (utils/antennas.py,
utils/device_logger.py) — that only fires from InternetAgent.step_execution()
when a plan step's LLM-generated JSON happens to carry a device_usage field.
Measured on a 100-agent partial run: 17,810 real do_chat message deliveries
vs. only 408 "social"-tagged device_usage_logs.jsonl entries — ~98% of actual
messaging traffic left no IP/antenna trace at all.

MessageBlock here logs a real network event (own device/IP/antenna, peer_id,
no message content) on every successful outgoing send, independent of
whatever the planner attached to the step. SocialBlock swaps the vendored
MessageBlock instance for this one; SocialBlock.forward() itself is
unchanged (it already calls self.message_block.set_agent(self.agent) each
call, so agent access "just works" via inheritance).

The inbound half of this (do_chat) is handled directly in InternetAgent
(internetagent.py's do_chat override), since do_chat lives on the agent
class, not a block.
"""

from agentsociety.agent import FormatPrompt
from agentsociety.cityagent.blocks.social_block import (
    MessageBlock as _VendoredMessageBlock,
    SocialBlock as _VendoredSocialBlock,
)

from utils.prompts import TIME_ESTIMATE_PROMPT, TIME_ESTIMATE_SYSTEM_PROMPT

# Static-first copies of the vendored FindPersonBlock.prompt and
# MessageBlock.default_message_template (research_notes/scaling/
# 05_prompt_reordering.md). Both are wrapped in a FormatPrompt per call inside
# the vendored code with no system prompt, so the reorder is within the user
# message: instructions and output format first, then the stable per-agent
# profile, then the per-step fields (intention, emotion, thought, chat
# history). Text identical to the vendored templates.
FIND_PERSON_PROMPT = """
Based on the following information, help me select the most suitable target to interact with:

Please analyze and select:
1. The most appropriate target based on relationship strength and my current intention
2. Whether we should meet online or offline (online: chat, offline: meet in person)

Please output in JSON format, a dictionary:
{{
    "mode": "online" or "offline",
    "target_id": int
}}

1. Your Profile:
    - Gender: {gender}
    - Education: {education}
    - Personality: {personality}
    - Occupation: {occupation}
    - Background story: {background_story}

2. Your Current Intention: {intention}

3. Your Current Emotion: {emotion_types}

4. Your Current Thought: {thought}

5. Your social network (shown as id-to-relationship pairs):
    {friend_info}
    Note: For each target, the relationship strength (0-1) indicates how close we are
        """

MESSAGE_TEMPLATE = """
Please generate a natural and contextually appropriate message.
Keep it under 100 characters.
The message should reflect my personality and background.

{discussion_constraint}

Please output the message from a first-person perspective, without any other text

Environment Information:
{environment_info}

My name is {name}, I am a {gender}
My occupation is {occupation}. 
My education level is {education}.
My personality is {personality}.
My background story is: {background_story}.
My current emotion is: {emotion_types}.
My current thought is: {thought}.

Now, I want to generate a social message to a target, my relationship with him/her:
Our relationship type is: {relationship_type}
Our relationship strength: {relationship_strength} (0-1, higher is stronger)
My intention is: {intention}.
My previous chat history with him/her is:
{chat_history}
"""


class MessageBlock(_VendoredMessageBlock):
    def __init__(self, toolbox, agent_memory):
        super().__init__(toolbox, agent_memory)
        self.default_message_template = MESSAGE_TEMPLATE
        self.find_person_block.prompt = FIND_PERSON_PROMPT

    async def forward(self, context):
        target = context.get("target") if context else None
        if not target:
            find_result = await self.find_person_block.forward(context)
            if not find_result["success"]:
                return find_result
            target = find_result["target"]
            context["target"] = target

        result = await super().forward(context)
        if result.get("success"):
            await self.agent.log_message_event(
                event="message_sent",
                peer_id=target,
                action_description="Sent a chat message",
            )
        return result


class SocialBlock(_VendoredSocialBlock):
    def __init__(self, toolbox, agent_memory, block_params=None):
        super().__init__(
            toolbox=toolbox, agent_memory=agent_memory, block_params=block_params
        )
        self.message_block = MessageBlock(toolbox, agent_memory)
        self.dispatcher.register_blocks([self.message_block])
        # Static-first layout for the two other sub-blocks' prompts as well.
        self.find_person_block.prompt = FIND_PERSON_PROMPT
        self.noneblock.guidance_prompt = FormatPrompt(
            template=TIME_ESTIMATE_PROMPT,
            system_prompt=TIME_ESTIMATE_SYSTEM_PROMPT,
        )
