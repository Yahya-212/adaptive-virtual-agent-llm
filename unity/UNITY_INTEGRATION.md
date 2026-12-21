# Unity Integration Contract (`UnityAgentClient.cs`)

> **Important Status Notice:** `unity/UnityAgentClient.cs` is a **reference implementation only**
> and has **NOT yet been compiled or tested inside a Unity scene**. A minimal working Unity scene
> (`unity/MinimalScene/`) is planned for **Phase 2C**.

---

## 1. Prerequisites & Package Setup

1. Unity **2021.3 LTS** or newer.
2. Install **NativeWebSocket** via Unity Package Manager → *Add package from git URL*:
   ```text
   https://github.com/endel/NativeWebSocket.git#upm
   ```
3. Start the Python FastAPI backend:
   ```powershell
   $env:LLM_BACKEND="ollama"   # or "mock" for deterministic UI testing
   .\.venv\Scripts\python.exe -m uvicorn src.server:app --host 0.0.0.0 --port 8000
   ```
4. Attach `UnityAgentClient.cs` to a GameObject, assign `avatarAnimator` and `faceMesh`, and set `scenarioId` (`bad_news_diagnosis`, `er_waiting_relative`, or `treatment_refusal`).

---

## 2. REST + WebSocket Protocol

### Step A — Create Isolated Session (REST)
```http
POST /sessions
Content-Type: application/json

{ "scenario_id": "bad_news_diagnosis" }
```
Response (`201 Created`) contains `session_id` (UUID4), `state`, `phase`, `non_verbal`, and `disclaimer`.

### Step B — Real-Time Turn Loop (WebSocket `/ws/session/{session_id}`)

**Client → Server:**
- User turn:
  ```json
  { "type": "user_message", "text": "Bonjour madame, je suis à votre écoute.", "client_ts": 1734700000000 }
  ```
- Reset session:
  ```json
  { "type": "reset" }
  ```

**Server → Client:**
- `session_info` (sent on connect and after `reset`)
- `agent_turn`:
  ```json
  {
    "type": "agent_turn",
    "turn": 1,
    "utterance": "Merci de prendre le temps de m'écouter...",
    "non_verbal": {
      "facial_expression": "anxious",
      "gaze": "direct",
      "posture": "closed",
      "gesture": "fidgeting",
      "voice_tone": "hesitant",
      "intensity": 0.55
    },
    "state": { "stress": 0.44, "trust": 0.62, "agitation": 0.18 },
    "phase": "calm",
    "phase_changed": false,
    "guardrail_flags": [],
    "fallback_used": false,
    "latency_ms": { "analyzer": 1.2, "engine": 0.2, "llm": 5100.0, "guardrails": 0.3, "total": 5101.7 }
  }
  ```
- `error`:
  ```json
  { "type": "error", "code": "empty_message", "message": "Field 'text' must not be empty." }
  ```

---

## 3. Closed Enum → Unity Animator & Blendshape Mapping

### Continuous Parameters (Animator `Float`)
| Backend Field | Animator Parameter | Range |
|---|---|---|
| `state.stress` | `Stress` | `[0.0, 1.0]` |
| `state.trust` | `Trust` | `[0.0, 1.0]` |
| `state.agitation` | `Agitation` | `[0.0, 1.0]` |
| `non_verbal.intensity` | `NonVerbalIntensity` | `[0.0, 1.0]` |

### Discrete Parameters (Animator `Int`)
| Enum | Values → Integer |
|---|---|
| `phase` → `Phase` | `calm=0`, `stabilized=1`, `de_escalating=2`, `defensive=3`, `distress=4`, `escalating=5` |
| `posture` → `Posture` | `open=0`, `closed=1`, `tense=2`, `slumped=3`, `leaning_forward=4`, `withdrawn=5` |
| `gaze` → `Gaze` | `direct=0`, `averted=1`, `down=2`, `wandering=3` |
| `gesture` → `Gesture` | `none=0`, `nodding=1`, `head_shake=2`, `arms_crossed=3`, `hands_on_face=4`, `fidgeting=5`, `pointing=6`, `hand_raised_stop=7` |
| `voice_tone` → `VoiceTone` | `soft=0`, `hesitant=1`, `trembling=2`, `flat=3`, `raised=4`, `sharp=5` |

### Facial Expression Blendshapes (`SkinnedMeshRenderer`)
| `facial_expression` | Default Blendshape Index | Weight |
|---|---|---|
| `neutral` | `-1` (all reset to `0`) | `0%` |
| `sad` | `0` | `intensity * 100%` |
| `anxious` | `1` | `intensity * 100%` |
| `fearful` | `2` | `intensity * 100%` |
| `angry` | `3` | `intensity * 100%` |
| `frustrated` | `4` | `intensity * 100%` |
| `confused` | `5` | `intensity * 100%` |
| `tearful` | `6` | `intensity * 100%` |
| `relieved` | `7` | `intensity * 100%` |

*(Remap `ExpressionBlendshapeIndex` inside `UnityAgentClient.cs` to match your avatar rig, e.g. Ready Player Me / ARKit blendshapes.)*
