# 📧 Email Triage OpenEnv

## 📝 Project Overview
In a modern corporate environment, the volume of incoming emails can overwhelm human capacity. **Email Triage OpenEnv** is a production-ready simulation of an automated email management system. It benchmarks an agent's ability to classify communications, route them to specialized departments (HR, Sales, Support), generate contextually relevant replies, and execute final logistical actions (Archive or Escalate).

By providing a structured, deterministic environment with dense rewards, this project allows for the training and evaluation of AI agents in high-stakes, real-world clerical workflows.

---

## 🏗️ Environment Design

### Observation Space
The environment provides a structured view of the current inbox status:
- **`emails`**: A list of currently pending `Email` objects (ID, Subject, Body, Sender, Timestamp).
- **`action_history`**: A rolling log of the last 10 actions taken, including rewards received.
- **`last_action_result`**: A qualitative message explaining the outcome of the previous step.
- **`emails_remaining`**: Count of emails not yet fully handled.

### Action Space
Agents interact via the `Action` model:
- **`email_id`**: The target email for the action.
- **`action_type`**: One of `classify`, `route`, `reply`, `archive`, or `escalate`.
- **`content`**: (Optional) String value for classification labels, department names, or reply text.

---

## 🎯 Tasks

### 🟢 EASY — Spam Detection
**Goal**: Classify each email as `spam` or `not spam`.
- **Primary Action**: `classify`
- **Scoring**: +1.0 for correct match, -0.2 for incorrect.

### 🟡 MEDIUM — Priority + Routing
**Goal**: For each legitimate email, determine its processing priority and the appropriate internal department.
- **Required Actions**: `classify` (urgent/normal) AND `route` (HR/Sales/Support).
- **Scoring**: +0.5 for Priority, +0.5 for Department.

### 🔴 HARD — Full Email Handling
**Goal**: Complete end-to-end management of the inbox.
- **Required Workflow**:
  1. `classify`: Determine spam status.
  2. `route`: Assign to department.
  3. `reply`: Generate a response matching expected keywords.
  4. `archive`/`escalate`: Decide final disposition based on priority.
- **Scoring Breakdown**: Classify (0.2), Routing (0.2), Reply Quality (0.4), Final Action (0.2).

---

## 🛠️ Setup Instructions

### Local Development
1. **Install Dependencies**:
```bash
pip install -r requirements.txt
```
2. **Launch Gradio App**:
```bash
python app.py
```

### Docker Support
Build and run the environment in a containerized environment:
```bash
docker build -t email-env .
docker run -p 7860:7860 email-env
```

---

## 📊 Baseline Results
Evaluated using the `baseline/run_baseline.py` script with `gpt-4o-mini`:

| Task | Score | Result |
|---|---|---|
| **EASY** | +15.0000 | 15/15 emails correctly classified |
| **MEDIUM** | +12.0000 | 12/12 emails correctly routed & prioritized |
| **HARD** | +14.2450 | 15/15 emails handled with high-quality replies |
| **TOTAL** | **+41.2450** | **Superior Performance** |

---

## ⚖️ License
MIT License. Created for AI benchmarking and OpenEnv compliance.
