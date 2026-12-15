"""Memory prompts for the gridpath ACT-WRITE loop (arm `memory` of offline_eval.py).

The structure follows the codebase-adaptation WRITE prompt v3 (system + read-only transcript +
final instruction with the previous memory); the sections are adapted to repeated turns on ONE
grid. The ACT-side memory header is the codebase one. User decisions (2026-11-22): ACT and WRITE
both run in thinking mode; the transcript given to WRITE has no thinking content; each memory
turn still starts from the chain's best path (memory = carry + memory).

WRITE prompt versions (offline_eval.py --write-prompt):
  v1  reviewed by the user 2026-11-22; every run before 2026-11-23 used it. Two sections:
      Grid Facts, Attempts & Lessons.
  v2  2026-11-23: v1 plus a third section, General Moves, which encourages summarizing
      length-increasing techniques in terms that carry over to other grids (worded as
      encouragement, not as a rule). System prompt, transcript framing and the ACT-side header
      are unchanged.
  v3  2026-11-23: v2 with the writer cast as the keeper of an agent's memory instead of the
      solver, so that a strong writer (Claude Opus 5.5 wrote complete longer paths into the v2
      memory on 3 of 4 hard grids) records what the attempts taught rather than solving the grid
      itself: facts the transcript established, lessons, directions to explore given as a region
      or an idea (the agent works out the cells), and the General Moves of v2. Same three
      sections; the ACT-side header is unchanged.
  v4  2026-11-23: v3 plus why the memory exists (the agent learns by doing the search itself, so
      routes and cell-by-cell plans are left to it and a route is kept only when the agent built
      it), up to three one-sentence directions, and entries written as what the agent did. In v3,
      Opus still wrote its own complete routes into 4 of 8 memories, some labelled as the agent's.
"""

MEMORY_HEADER = "[Memory of what you've learned so far]\n"

WRITE_SYSTEM = (
    "You are solving the same grid longest-path puzzle over several turns. Each turn starts in a fresh "
    "session from the longest valid path found so far; nothing from earlier turns is shown except a running "
    "MEMORY that you write. At the end of each turn you are given your PREVIOUS memory plus the transcript of "
    "the turn you just finished, and you output the UPDATED memory for use in later turns."
)

WRITE_TRANSCRIPT_PREAMBLE = "Below is the complete, read-only transcript of the turn you just finished. It is provided for reference only."

WRITE_INSTRUCTION_HEAD = (
    "Above is the entire transcript - the turn is OVER. Do NOT continue it and do NOT call any tool. Your ONLY "
    "job is to rewrite the memory based on the transcript.\n\n"
    "Reflect on the outcome before writing: if a submission was longer than the path you were given, identify "
    "what made it work so it can be reused; if not, diagnose why and record it as a lesson.\n\n"
)

_GRID_FACTS = "### Grid Facts\nOne bullet per fact about THIS grid that helps make the path longer: regions or cells the path can or cannot use, bottlenecks, detours that add length, and why.\n\n"
_ATTEMPTS = "### Attempts & Lessons\nOne bullet per attempt or lesson: what you changed, the result (valid or invalid and its length, or the error reported), and what to try or avoid next time.\n\n"
_GENERAL_MOVES = (
    "### General Moves\n"
    "Summarize here the general techniques for making a path longer that you have learned, in terms that "
    "would carry over to other grids: one bullet per technique, describing the local pattern to look for, "
    "the edit that adds length, and why the path stays valid. Add a technique whenever a turn shows one "
    "working, and refine it when a later turn shows where it fails.\n\n"
)
_CARRY_FORWARD = "Carry forward everything you already confirmed in your previous memory; ADD this turn's new findings and only revise an entry when THIS turn gives direct evidence against it."

# v3: the writer keeps the memory of an agent that solves the grid (see the module docstring)
WRITE_SYSTEM_V3 = (
    "You keep the running MEMORY for an agent that is solving the same grid longest-path puzzle over several "
    "turns. Each turn the agent starts in a fresh session from the longest valid path found so far and sees "
    "nothing from earlier turns except this memory. At the end of each turn you are given the PREVIOUS memory "
    "plus the transcript of the turn that just finished, and you output the UPDATED memory. The memory carries "
    "what the agent has learned from its own attempts (what it observed, what worked, what failed and why, and "
    "directions worth exploring), so that it can find longer paths by itself in later turns."
)
WRITE_TRANSCRIPT_PREAMBLE_V3 = "Below is the complete, read-only transcript of the agent's turn that just finished. It is provided for reference only."
WRITE_INSTRUCTION_HEAD_V3 = (
    "Above is the entire transcript - the turn is OVER. Do NOT continue it and do NOT call any tool. Your ONLY "
    "job is to rewrite the memory based on the transcript.\n\n"
    "Reflect on the outcome before writing: if a submission was longer than the path the agent was given, "
    "identify what made it work so it can be reused; if not, diagnose why and record it as a lesson.\n\n"
)
_GRID_FACTS_V3 = "### Grid Facts\nOne bullet per fact about THIS grid that the transcript established and that helps make the path longer: regions or cells the path can or cannot use, bottlenecks, detours that added length, and why.\n\n"
_ATTEMPTS_V3 = (
    "### Attempts & Lessons\nOne bullet per attempt or lesson: what the agent changed, the result (valid or invalid and its length, or the error reported), and the lesson. End with the directions worth exploring next, each described as a region or an idea to try; the agent works out the exact cells itself.\n\n"
)
_GENERAL_MOVES_V3 = (
    "### General Moves\n"
    "Summarize here the general techniques for making a path longer that the attempts so far have shown, in "
    "terms that would carry over to other grids: one bullet per technique, describing the local pattern to look "
    "for, the edit that adds length, and why the path stays valid. Add a technique whenever a turn shows one "
    "working, and refine it when a later turn shows where it fails.\n\n"
)
_CARRY_FORWARD_V3 = "Carry forward everything already confirmed in the previous memory; ADD this turn's new findings and only revise an entry when THIS turn gives direct evidence against it."

# v4: v3 plus why the memory exists (the agent learns by searching itself), routes kept only when the
# agent built them, directions as up to three one-sentence pointers, entries attributed to the agent
WRITE_SYSTEM_V4 = (
    "You keep the running MEMORY for an agent that is solving the same grid longest-path puzzle over several "
    "turns. Each turn the agent starts in a fresh session from the longest valid path found so far and sees "
    "nothing from earlier turns except this memory. At the end of each turn you are given the PREVIOUS memory "
    "plus the transcript of the turn that just finished, and you output the UPDATED memory.\n\n"
    "The memory is how the agent learns from its own experience: it records what the agent tried and observed, "
    "what worked, what failed and why, and which directions look promising. The agent improves by doing the "
    "search itself in later turns, so routes and cell-by-cell plans are left for the agent to work out: the "
    "memory points it to regions and ideas, and keeps a route only when the agent built or submitted that route "
    "in a transcript. Write each entry as what the agent did or observed."
)
_ATTEMPTS_V4 = "### Attempts & Lessons\nOne bullet per attempt or lesson: what the agent changed, the result (valid or invalid and its length, or the error reported), and the lesson. End with up to three directions worth exploring next, one sentence each, naming a region or an idea to try.\n\n"

WRITE_INSTRUCTIONS = {
    "v1": "Update your running memory in EXACTLY these two sections:\n\n" + _GRID_FACTS + _ATTEMPTS + _CARRY_FORWARD + " Output ONLY the two sections.",
    "v2": "Update your running memory in EXACTLY these three sections:\n\n" + _GRID_FACTS + _ATTEMPTS + _GENERAL_MOVES + _CARRY_FORWARD + " Output ONLY the three sections.",
    "v3": "Update the running memory in EXACTLY these three sections:\n\n" + _GRID_FACTS_V3 + _ATTEMPTS_V3 + _GENERAL_MOVES_V3 + _CARRY_FORWARD_V3 + " Output ONLY the three sections.",
    "v4": "Update the running memory in EXACTLY these three sections:\n\n" + _GRID_FACTS_V3 + _ATTEMPTS_V4 + _GENERAL_MOVES_V3 + _CARRY_FORWARD_V3 + " Output ONLY the three sections.",
}
WRITE_INSTRUCTION = WRITE_INSTRUCTIONS["v1"]
# system prompt, transcript preamble and instruction head per version (v1 and v2 share them)
_FRAMING = {
    "v1": (WRITE_SYSTEM, WRITE_TRANSCRIPT_PREAMBLE, WRITE_INSTRUCTION_HEAD),
    "v2": (WRITE_SYSTEM, WRITE_TRANSCRIPT_PREAMBLE, WRITE_INSTRUCTION_HEAD),
    "v3": (WRITE_SYSTEM_V3, WRITE_TRANSCRIPT_PREAMBLE_V3, WRITE_INSTRUCTION_HEAD_V3),
    "v4": (WRITE_SYSTEM_V4, WRITE_TRANSCRIPT_PREAMBLE_V3, WRITE_INSTRUCTION_HEAD_V3),
}


def act_prompt_with_memory(memory: str, prompt: str) -> str:
    memory = (memory or "").strip()
    if not memory:
        return prompt
    return MEMORY_HEADER + memory + "\n\n" + prompt


def build_write_messages(previous_memory: str, transcript: str, version: str = "v1") -> list[dict[str, str]]:
    instr = WRITE_INSTRUCTIONS[version]
    system, preamble, head = _FRAMING[version]
    prev = (previous_memory or "").strip()
    if prev:
        label = "Your previous memory" if version in ("v1", "v2") else "The previous memory"
        instr = f"{label}:\n{prev}\n\n{instr}"
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": preamble + "\n\n" + transcript},
        {"role": "user", "content": head + instr},
    ]
