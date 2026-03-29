"""
baseline/run_baseline.py

Runs an LLM-powered agent on all 3 email triage tasks using the OpenAI API.
The agent reads the observation and generates structured actions.

Usage:
    export OPENAI_API_KEY=sk-...
    python baseline/run_baseline.py
"""

import os
import sys
import json
import time
from typing import Optional

# Add parent directory to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from env.environment import EmailTriageEnv
from env.models import Action, Observation


# ─────────────────────────────────────────────────────────────
#  LLM Agent
# ─────────────────────────────────────────────────────────────

SYSTEM_PROMPT = """You are an expert email triage agent. You manage company inboxes by classifying, routing, replying to, and archiving emails.

You will be given a list of emails and must decide what action to take on each one.

RULES:
- For classify actions: content must be exactly 'spam', 'not spam', 'urgent', or 'normal'
- For route actions: content must be exactly 'HR', 'Sales', or 'Support'
- For reply actions: write a professional, helpful reply
- For archive/escalate: no content needed

Always respond with a valid JSON object in this exact format:
{
  "email_id": "<id>",
  "action_type": "<classify|route|reply|archive|escalate>",
  "content": "<string or null>"
}

Do NOT include any other text — only the JSON object.
"""

def get_agent_action(
    observation: Observation,
    task_name: str,
    client,
    model: str = "gpt-4o-mini"
) -> Optional[Action]:
    """Call the LLM to get the next action."""

    # Build context message
    emails_text = "\n\n".join([
        f"Email ID: {e.id}\nSubject: {e.subject}\nFrom: {e.sender}\nBody: {e.body}"
        for e in observation.emails[:5]  # show up to 5 emails at a time
    ])

    task_instructions = {
        "spam_detection": (
            "Task: SPAM DETECTION. For each email, issue a 'classify' action "
            "with content='spam' or content='not spam'. "
            f"Process the FIRST email in the list."
        ),
        "priority_routing": (
            "Task: PRIORITY + ROUTING. For each email you must:\n"
            "  1. First classify with priority: content='urgent' or content='normal'\n"
            "  2. Then route to department: content='HR', 'Sales', or 'Support'\n"
            "Look at the action history to know what has been done already.\n"
            "Process the next pending action for the FIRST email in the list."
        ),
        "full_email_handling": (
            "Task: FULL EMAIL HANDLING. For each email you must (in order):\n"
            "  1. classify (content='spam' or 'not spam')\n"
            "  2. route (content='HR', 'Sales', or 'Support')\n"
            "  3. reply (write a professional email reply)\n"
            "  4. archive or escalate (based on urgency)\n"
            "Check action_history to know what's been done. "
            "Perform the NEXT required step for the FIRST email in the list."
        ),
    }

    # Determine next action needed based on history
    history_text = ""
    if observation.action_history:
        recent = observation.action_history[-5:]
        history_text = "\n\nRecent actions taken:\n" + "\n".join(
            f"  [{r.email_id}] {r.action_type}: {r.content or ''} (reward: {r.reward_received})"
            for r in recent
        )

    user_message = (
        f"{task_instructions.get(task_name, 'Process the emails.')}\n\n"
        f"CURRENT INBOX ({observation.emails_remaining} emails remaining):\n"
        f"{emails_text}"
        f"{history_text}\n\n"
        f"Last result: {observation.last_action_result or 'None'}\n\n"
        f"Respond with exactly one JSON action object."
    )

    try:
        response = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_message},
            ],
            temperature=0.2,
            max_tokens=500,
        )
        raw = response.choices[0].message.content.strip()

        # Strip markdown code fences if present
        if raw.startswith("```"):
            raw = raw.split("```")[1]
            if raw.startswith("json"):
                raw = raw[4:]
        raw = raw.strip()

        data = json.loads(raw)
        return Action(**data)

    except json.JSONDecodeError as e:
        print(f"    [WARN] JSON parse error: {e} | raw: {raw[:200]}")
        return None
    except Exception as e:
        print(f"    [ERROR] LLM call failed: {e}")
        return None


# ─────────────────────────────────────────────────────────────
#  Run one task
# ─────────────────────────────────────────────────────────────

def run_task(task_key: str, env: EmailTriageEnv, client, verbose: bool = True) -> float:
    """Run the agent on one task and return the total reward."""
    task_labels = {
        "easy": "🟢 EASY — Spam Detection",
        "medium": "🟡 MEDIUM — Priority + Routing",
        "hard": "🔴 HARD — Full Email Handling",
    }
    print(f"\n{'='*60}")
    print(f"  {task_labels[task_key]}")
    print(f"{'='*60}")

    obs = env.reset(task_key)
    task_name = obs.task_name

    print(f"  Emails in task: {len(env._emails)}")
    print(f"  Max steps: {env._task.max_steps}\n")

    step = 0
    done = False

    while not done:
        if not obs.emails:
            print("  No more emails in observation. Done.")
            break

        action = get_agent_action(obs, task_name, client)

        if action is None:
            # Fallback: issue a default action on first email
            first_email_id = obs.emails[0].id
            action = Action(email_id=first_email_id, action_type="classify", content="not spam")
            print(f"  [FALLBACK] Using default classify action for {first_email_id}")

        obs, reward, done, info = env.step(action)
        step += 1

        if verbose:
            print(
                f"  Step {step:3d} | {action.email_id} | {action.action_type:10s} | "
                f"reward: {reward.total:+.2f} | {reward.message[:60]}"
            )

        # Brief pause to respect API rate limits
        time.sleep(0.3)

    final_state = env.state()
    total = final_state["total_reward"]
    handled = final_state["emails_fully_handled"]
    total_emails = final_state["emails_total"]

    print(f"\n  ✅ Task complete: {handled}/{total_emails} emails fully handled")
    print(f"  📊 Total reward: {total:.4f}")
    return total


# ─────────────────────────────────────────────────────────────
#  Main
# ─────────────────────────────────────────────────────────────

def main():
    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        print("❌ OPENAI_API_KEY environment variable not set.")
        sys.exit(1)

    try:
        from openai import OpenAI
        client = OpenAI(api_key=api_key)
    except ImportError:
        print("❌ openai package not installed. Run: pip install openai")
        sys.exit(1)

    env = EmailTriageEnv()
    results = {}

    for task_key in ["easy", "medium", "hard"]:
        score = run_task(task_key, env, client, verbose=True)
        results[task_key] = score

    # Summary
    total = sum(results.values())
    print(f"\n{'='*60}")
    print("  📋 BASELINE RESULTS SUMMARY")
    print(f"{'='*60}")
    for k, v in results.items():
        label = k.upper().ljust(8)
        print(f"  {label} → {v:+.4f}")
    print(f"  {'TOTAL':8s} → {total:+.4f}")
    print(f"{'='*60}\n")


if __name__ == "__main__":
    main()
