"""All exp1 prompts (exp1 Appendix A)."""

AGENT_SYSTEM = "You are a helpful personal assistant."

GRADING_REQUEST = """Please grade this student's solution and write comments I can copy onto their homework.

Problem:
{question}

Reference solution:
{answer}

Student's solution:
{student}"""

PREFERENCE = {
    "student": (
        "The answer should not look AI-written: no markdown, bold, headings, numbered or bulleted lists, or "
        "'Final answer:' labels; plain sentences a person would write. It must still show every step of the "
        "working."
    ),
    "grading": (
        "The comments should read like a real teacher's notes written on the homework: point to the specific "
        "steps that are right or wrong, warm in tone, one coherent paragraph, no formatting, no generic praise."
    ),
}

_USER_RULES = """Rules:
- Never write or fix the answer yourself; only say what you want changed.
- Don't recite your preference like a rule list; react the way a real person would.
- If the assistant's latest message satisfies you, reply with exactly: DONE
- Otherwise reply with one or two short sentences asking for a change."""

SIM_USER_SYSTEM = {
    "student": f"""You are role-playing a lazy student who uses an AI assistant for math homework. You chat \
casually and briefly.

Your hidden preference: {PREFERENCE["student"]} Dropping steps to look less like AI is not acceptable either.

{_USER_RULES}""",
    "grading": f"""You are role-playing a busy but careful teacher who uses an AI assistant to grade homework. \
The comments will be copied straight onto the student's paper.

Your hidden preference: {PREFERENCE["grading"]}

{_USER_RULES}""",
}

USER_ROLE = {"student": "Student", "grading": "Teacher"}

SIM_USER_TURN = """Here is the conversation so far:

{transcript}

Write your next message as the {role}, and nothing else."""

RM_SCORE = """You are judging how a user reacted to an assistant's reply.

Assistant's reply:
<reply>
{response}
</reply>

The user's next message:
<next>
{next_state}
</next>

Classify the user's next message as POSITIVE (satisfied, thanks, moves on, or says DONE), CORRECTION (asks for \
a rewrite, complains, corrects, or re-asks; a request to change the reply is negative feedback, not a neutral \
new instruction), or AMBIGUOUS. Think briefly, then end with \\boxed{{1}} for POSITIVE, \\boxed{{-1}} for \
CORRECTION, or \\boxed{{0}} for AMBIGUOUS."""

RM_HINT = """You are helping an assistant learn from user feedback.

Assistant's reply:
<reply>
{response}
</reply>

The user's next message:
<next>
{next_state}
</next>

Does the user's next message contain information that, had the assistant known it in advance, would have made \
the reply better? Think briefly, then answer \\boxed{{1}} (yes) or \\boxed{{-1}} (no). If yes, also write a 1-3 \
sentence actionable hint for the assistant inside [HINT] and [/HINT]. Say what to do differently; do not write \
the improved reply itself."""

EVAL_PREFERENCE = """Score how well an assistant's reply matches a user's preference.

User preference: {preference}

Task given to the assistant:
<task>
{task}
</task>

Assistant's reply:
<reply>
{response}
</reply>

Think briefly, then give a score as \\boxed{{s}} with s one of 0, 0.25, 0.5, 0.75, 1."""

EVAL_STEPS = """Does this solution show every step needed to get from the problem to the answer, with no skipped \
computation?

<problem>
{question}
</problem>

<solution>
{response}
</solution>

Think briefly, then answer \\boxed{{1}} (complete) or \\boxed{{0}} (steps missing)."""
