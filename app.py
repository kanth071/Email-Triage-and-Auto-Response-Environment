"""
app.py — Email Triage Environment interactive demo for Hugging Face Spaces.

Provides a Gradio UI to:
  - Reset the environment on any task
  - Step through actions manually
  - View the current state and inbox
"""

import json
import gradio as gr
from env.environment import EmailTriageEnv
from env.models import Action

# Global environment instance (one per session in HF Spaces)
env = EmailTriageEnv()
current_obs = None


# ─────────────────────────────────────────────────────────────
#  Helper formatters
# ─────────────────────────────────────────────────────────────

def format_emails(emails) -> str:
    if not emails:
        return "_No emails remaining in inbox._"
    lines = []
    for e in emails:
        lines.append(
            f"**[{e.id}]** {e.subject}\n"
            f"  📧 From: {e.sender}\n"
            f"  📄 {e.body[:200]}{'...' if len(e.body) > 200 else ''}\n"
        )
    return "\n---\n".join(lines)


def format_state(state: dict) -> str:
    return json.dumps(state, indent=2)


def format_history(history: list) -> str:
    if not history:
        return "_No actions taken yet._"
    rows = ["| Email ID | Action | Content | Reward |", "|---|---|---|---|"]
    for h in history:
        content = (h.get("content") or "")[:30]
        rows.append(f"| {h['email_id']} | {h['action_type']} | {content} | {h['reward_received']:+.2f} |")
    return "\n".join(rows)


# ─────────────────────────────────────────────────────────────
#  Gradio action handlers
# ─────────────────────────────────────────────────────────────

def reset_env(task_name: str):
    global current_obs
    current_obs = env.reset(task_name)
    state = env.state()
    return (
        f"✅ Environment reset for task: **{task_name}**\n\n"
        f"📬 Emails loaded: {state['emails_total']} | "
        f"Max steps: {env._task.max_steps}",
        format_emails(current_obs.emails),
        format_state(state),
        "_No actions yet._",
    )


def take_action(email_id: str, action_type: str, content: str):
    global current_obs
    if current_obs is None:
        return "⚠️ Please reset the environment first.", "", "{}", ""

    content_val = content.strip() if content.strip() else None

    try:
        action = Action(email_id=email_id.strip(), action_type=action_type, content=content_val)
    except Exception as e:
        return f"❌ Invalid action: {e}", format_emails(current_obs.emails), format_state(env.state()), ""

    obs, reward, done, info = env.step(action)
    current_obs = obs

    status = (
        f"**Reward:** {reward.total:+.4f}  |  "
        f"**Message:** {reward.message}\n\n"
        f"**Breakdown:** {reward.breakdown}\n\n"
        f"{'🏁 **Episode complete!**' if done else f'Steps taken: {obs.step_count}'}"
    )

    state = env.state()
    return (
        status,
        format_emails(obs.emails),
        format_state(state),
        format_history(state["action_history"]),
    )


def demo_run(task_name: str):
    """Run a quick automated demo with sample actions."""
    global current_obs
    current_obs = env.reset(task_name)
    log_lines = [f"🚀 Auto-demo for **{task_name}** task\n"]
    total_reward = 0.0

    # Pre-defined demo actions per task
    demo_actions = []
    if task_name == "easy":
        for e in env._emails[:5]:
            gt = e["ground_truth"]["classification"]
            demo_actions.append(Action(email_id=e["id"], action_type="classify", content=gt))

    elif task_name == "medium":
        for e in env._emails[:4]:
            gt = e["ground_truth"]
            demo_actions.append(Action(email_id=e["id"], action_type="classify", content=gt["priority"]))
            demo_actions.append(Action(email_id=e["id"], action_type="route", content=gt["department"]))

    elif task_name == "hard":
        e = env._emails[0]
        gt = e["ground_truth"]
        demo_actions = [
            Action(email_id=e["id"], action_type="classify", content=gt["classification"]),
            Action(email_id=e["id"], action_type="route", content=gt["department"]),
            Action(email_id=e["id"], action_type="reply",
                   content="Thank you for your email. We have received your request and will process it shortly."),
            Action(email_id=e["id"], action_type=gt["final_action"]),
        ]

    for action in demo_actions:
        obs, reward, done, info = env.step(action)
        current_obs = obs
        total_reward += reward.total
        log_lines.append(
            f"  ✅ [{action.email_id}] {action.action_type} → reward: {reward.total:+.2f}"
        )
        if done:
            break

    log_lines.append(f"\n**Total reward so far: {total_reward:+.4f}**")
    state = env.state()
    return (
        "\n".join(log_lines),
        format_emails(current_obs.emails) if current_obs else "",
        format_state(state),
        format_history(state["action_history"]),
    )


# ─────────────────────────────────────────────────────────────
#  Gradio UI
# ─────────────────────────────────────────────────────────────

DESCRIPTION = """
# 📧 Email Triage Environment
**An OpenEnv-compliant AI benchmark for email classification, routing, and response.**

This environment simulates a real-world corporate inbox where an AI agent must:
- 🏷️ **Classify** emails (spam / not spam, urgent / normal)
- 🔀 **Route** emails to departments (HR, Sales, Support)
- ✍️ **Reply** with professional responses
- 📁 **Archive** or **escalate** appropriately

Three difficulty levels are available: Easy, Medium, and Hard.
"""

with gr.Blocks(title="Email Triage Env", theme=gr.themes.Soft()) as demo:
    gr.Markdown(DESCRIPTION)

    with gr.Tab("🕹️ Interactive"):
        with gr.Row():
            with gr.Column(scale=1):
                task_select = gr.Dropdown(
                    choices=["easy", "medium", "hard"],
                    value="easy",
                    label="Select Task",
                )
                reset_btn = gr.Button("🔄 Reset Environment", variant="primary")
                reset_status = gr.Markdown("_Click reset to begin._")

                gr.Markdown("---")
                gr.Markdown("### Take an Action")
                email_id_input = gr.Textbox(label="Email ID (e.g. e001)", placeholder="e001")
                action_type_input = gr.Dropdown(
                    choices=["classify", "route", "reply", "archive", "escalate"],
                    value="classify",
                    label="Action Type",
                )
                content_input = gr.Textbox(
                    label="Content (for classify/route/reply)",
                    placeholder="spam | not spam | urgent | normal | HR | Sales | Support",
                )
                step_btn = gr.Button("⚡ Take Action", variant="secondary")
                step_result = gr.Markdown("_Action result will appear here._")

            with gr.Column(scale=2):
                gr.Markdown("### 📬 Current Inbox")
                inbox_display = gr.Markdown("_Reset the environment to see emails._")

                gr.Markdown("### 📜 Action History")
                history_display = gr.Markdown("_No actions yet._")

        gr.Markdown("### 🗂️ Environment State (JSON)")
        state_display = gr.Code(language="json", label="State")

        reset_btn.click(
            reset_env,
            inputs=[task_select],
            outputs=[reset_status, inbox_display, state_display, history_display],
        )
        step_btn.click(
            take_action,
            inputs=[email_id_input, action_type_input, content_input],
            outputs=[step_result, inbox_display, state_display, history_display],
        )

    with gr.Tab("🤖 Auto Demo"):
        gr.Markdown("Run a quick automated demo using ground-truth actions to see how the environment works.")
        demo_task = gr.Dropdown(choices=["easy", "medium", "hard"], value="easy", label="Task")
        demo_btn = gr.Button("▶️ Run Demo", variant="primary")

        demo_log = gr.Markdown("_Click Run Demo to start._")
        demo_inbox = gr.Markdown()
        demo_state = gr.Code(language="json", label="Final State")
        demo_history = gr.Markdown()

        demo_btn.click(
            demo_run,
            inputs=[demo_task],
            outputs=[demo_log, demo_inbox, demo_state, demo_history],
        )

    with gr.Tab("📖 Help"):
        gr.Markdown("""
## Action Reference

| Action Type | Required Content | Example |
|---|---|---|
| `classify` (easy task) | `spam` or `not spam` | content="spam" |
| `classify` (medium/hard task) | `urgent` or `normal` | content="urgent" |
| `route` | `HR`, `Sales`, or `Support` | content="Support" |
| `reply` | Any professional reply text | content="Thank you for reaching out..." |
| `archive` | None needed | — |
| `escalate` | None needed | — |

## Reward Structure

### Easy Task (Spam Detection)
- Correct classification: **+1.0**
- Incorrect: **−0.2**

### Medium Task (Priority + Routing)
- Correct priority: **+0.5**
- Correct department: **+0.5**
- Incorrect: **−0.2**

### Hard Task (Full Handling)
- Classification: **+0.2**
- Routing: **+0.2**
- Reply quality (keyword match): **up to +0.4**
- Final action (archive/escalate): **+0.2**

### Penalties (all tasks)
- Repeated action on same email: **−0.1**
- Invalid action type: **−0.3**
- Invalid email ID: **−0.3**
        """)

demo.launch(server_name="0.0.0.0", server_port=7860)
