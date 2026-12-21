// ============================================================================
// Adaptive Virtual Agent LLM — Unity WebSocket Reference Client
// ----------------------------------------------------------------------------
// STATUS: Reference implementation ONLY — NOT YET TESTED IN A UNITY SCENE.
// Full scene integration and blendshape tuning are planned for Phase 2C.
//
// Dependency: NativeWebSocket (https://github.com/endel/NativeWebSocket)
// Install via Unity Package Manager -> Add package from git URL:
//   https://github.com/endel/NativeWebSocket.git#upm
// ============================================================================

using System;
using System.Collections;
using System.Collections.Generic;
using System.Text;
using UnityEngine;
using UnityEngine.Networking;
using NativeWebSocket;

namespace AdaptiveVirtualAgent
{
    [Serializable]
    public class EmotionalStateDto
    {
        public float stress;
        public float trust;
        public float agitation;
    }

    [Serializable]
    public class NonVerbalCuesDto
    {
        public string facial_expression;
        public string gaze;
        public string posture;
        public string gesture;
        public string voice_tone;
        public float intensity;
    }

    [Serializable]
    public class LatencyDto
    {
        public float analyzer;
        public float engine;
        public float llm;
        public float guardrails;
        public float total;
    }

    [Serializable]
    public class WsIncomingMessage
    {
        public string type;
        public string session_id;
        public string scenario_id;
        public string agent_name;
        public int turn;
        public string utterance;
        public NonVerbalCuesDto non_verbal;
        public EmotionalStateDto state;
        public string phase;
        public bool phase_changed;
        public string[] guardrail_flags;
        public bool fallback_used;
        public LatencyDto latency_ms;
        public string code;
        public string message;
    }

    [Serializable]
    public class CreateSessionBody
    {
        public string scenario_id;
    }

    [Serializable]
    public class CreateSessionResponse
    {
        public string session_id;
    }

    [Serializable]
    public class WsUserMessage
    {
        public string type = "user_message";
        public string text;
        public long client_ts;
    }

    [Serializable]
    public class WsResetMessage
    {
        public string type = "reset";
    }

    /// <summary>
    /// Connects a Unity embodied avatar to the FastAPI WebSocket backend.
    /// NOT YET TESTED IN A UNITY SCENE (reference client for Phase 2C).
    /// </summary>
    public class UnityAgentClient : MonoBehaviour
    {
        [Header("Server Configuration")]
        [SerializeField] private string serverHttpBaseUrl = "http://localhost:8000";
        [SerializeField] private string serverWsBaseUrl = "ws://localhost:8000";
        [SerializeField] private string scenarioId = "bad_news_diagnosis";

        [Header("Avatar References (Optional)")]
        [SerializeField] private Animator avatarAnimator;
        [SerializeField] private SkinnedMeshRenderer faceMesh;

        public event Action<WsIncomingMessage> OnSessionInfo;
        public event Action<WsIncomingMessage> OnAgentTurn;
        public event Action<string, string> OnServerError;

        private WebSocket _websocket;
        private string _sessionId;

        private static readonly Dictionary<string, int> ExpressionBlendshapeIndex = new()
        {
            { "neutral", -1 },
            { "sad", 0 },
            { "anxious", 1 },
            { "fearful", 2 },
            { "angry", 3 },
            { "frustrated", 4 },
            { "confused", 5 },
            { "tearful", 6 },
            { "relieved", 7 },
        };

        private static readonly Dictionary<string, int> PostureToInt = new()
        {
            { "open", 0 },
            { "closed", 1 },
            { "tense", 2 },
            { "slumped", 3 },
            { "leaning_forward", 4 },
            { "withdrawn", 5 },
        };

        private static readonly Dictionary<string, int> GazeToInt = new()
        {
            { "direct", 0 },
            { "averted", 1 },
            { "down", 2 },
            { "wandering", 3 },
        };

        private static readonly Dictionary<string, int> GestureToInt = new()
        {
            { "none", 0 },
            { "nodding", 1 },
            { "head_shake", 2 },
            { "arms_crossed", 3 },
            { "hands_on_face", 4 },
            { "fidgeting", 5 },
            { "pointing", 6 },
            { "hand_raised_stop", 7 },
        };

        private static readonly Dictionary<string, int> VoiceToneToInt = new()
        {
            { "soft", 0 },
            { "hesitant", 1 },
            { "trembling", 2 },
            { "flat", 3 },
            { "raised", 4 },
            { "sharp", 5 },
        };

        private static readonly Dictionary<string, int> PhaseToInt = new()
        {
            { "calm", 0 },
            { "stabilized", 1 },
            { "de_escalating", 2 },
            { "defensive", 3 },
            { "distress", 4 },
            { "escalating", 5 },
        };

        private void Start()
        {
            StartCoroutine(CreateSessionAndConnect());
        }

        private void Update()
        {
#if !UNITY_WEBGL || UNITY_EDITOR
            _websocket?.DispatchMessageQueue();
#endif
        }

        private IEnumerator CreateSessionAndConnect()
        {
            string jsonBody = JsonUtility.ToJson(new CreateSessionBody { scenario_id = scenarioId });
            byte[] bodyRaw = Encoding.UTF8.GetBytes(jsonBody);

            using UnityWebRequest req = new UnityWebRequest($"{serverHttpBaseUrl}/sessions", "POST");
            req.uploadHandler = new UploadHandlerRaw(bodyRaw);
            req.downloadHandler = new DownloadHandlerBuffer();
            req.SetRequestHeader("Content-Type", "application/json");

            yield return req.SendWebRequest();

            if (req.result != UnityWebRequest.Result.Success)
            {
                Debug.LogError($"[UnityAgentClient] Session creation failed: {req.error}");
                OnServerError?.Invoke("http_error", req.error);
                yield break;
            }

            CreateSessionResponse resp = JsonUtility.FromJson<CreateSessionResponse>(req.downloadHandler.text);
            _sessionId = resp.session_id;
            ConnectWebSocket(_sessionId);
        }

        private async void ConnectWebSocket(string sessionId)
        {
            string wsUrl = $"{serverWsBaseUrl}/ws/session/{sessionId}";
            _websocket = new WebSocket(wsUrl);

            _websocket.OnOpen += () => Debug.Log($"[UnityAgentClient] Connected to {wsUrl}");
            _websocket.OnError += (err) => Debug.LogError($"[UnityAgentClient] WS error: {err}");
            _websocket.OnClose += (code) => Debug.Log($"[UnityAgentClient] WS closed: {code}");
            _websocket.OnMessage += HandleRawMessage;

            await _websocket.Connect();
        }

        private void HandleRawMessage(byte[] bytes)
        {
            string json = Encoding.UTF8.GetString(bytes);
            WsIncomingMessage msg = JsonUtility.FromJson<WsIncomingMessage>(json);

            switch (msg.type)
            {
                case "session_info":
                    ApplyAffectiveState(msg.state, msg.phase);
                    ApplyNonVerbalCues(msg.non_verbal);
                    OnSessionInfo?.Invoke(msg);
                    break;
                case "agent_turn":
                    ApplyAffectiveState(msg.state, msg.phase);
                    ApplyNonVerbalCues(msg.non_verbal);
                    OnAgentTurn?.Invoke(msg);
                    break;
                case "error":
                    Debug.LogWarning($"[UnityAgentClient] Server error ({msg.code}): {msg.message}");
                    OnServerError?.Invoke(msg.code, msg.message);
                    break;
                default:
                    Debug.LogWarning($"[UnityAgentClient] Unknown message type: {msg.type}");
                    break;
            }
        }

        public async void SendUserMessage(string learnerText)
        {
            if (_websocket == null || _websocket.State != WebSocketState.Open) return;
            if (string.IsNullOrWhiteSpace(learnerText)) return;

            WsUserMessage payload = new WsUserMessage
            {
                type = "user_message",
                text = learnerText.Trim(),
                client_ts = DateTimeOffset.UtcNow.ToUnixTimeMilliseconds(),
            };
            await _websocket.SendText(JsonUtility.ToJson(payload));
        }

        public async void SendReset()
        {
            if (_websocket == null || _websocket.State != WebSocketState.Open) return;
            await _websocket.SendText(JsonUtility.ToJson(new WsResetMessage()));
        }

        private void ApplyAffectiveState(EmotionalStateDto state, string phase)
        {
            if (avatarAnimator == null || state == null) return;
            avatarAnimator.SetFloat("Stress", Mathf.Clamp01(state.stress));
            avatarAnimator.SetFloat("Trust", Mathf.Clamp01(state.trust));
            avatarAnimator.SetFloat("Agitation", Mathf.Clamp01(state.agitation));

            if (!string.IsNullOrEmpty(phase) && PhaseToInt.TryGetValue(phase, out int phaseIdx))
            {
                avatarAnimator.SetInteger("Phase", phaseIdx);
            }
        }

        private void ApplyNonVerbalCues(NonVerbalCuesDto cues)
        {
            if (cues == null) return;
            float intensity = Mathf.Clamp01(cues.intensity);

            if (avatarAnimator != null)
            {
                avatarAnimator.SetFloat("NonVerbalIntensity", intensity);
                if (PostureToInt.TryGetValue(cues.posture ?? "", out int postureIdx))
                    avatarAnimator.SetInteger("Posture", postureIdx);
                if (GazeToInt.TryGetValue(cues.gaze ?? "", out int gazeIdx))
                    avatarAnimator.SetInteger("Gaze", gazeIdx);
                if (GestureToInt.TryGetValue(cues.gesture ?? "", out int gestureIdx))
                    avatarAnimator.SetInteger("Gesture", gestureIdx);
                if (VoiceToneToInt.TryGetValue(cues.voice_tone ?? "", out int toneIdx))
                    avatarAnimator.SetInteger("VoiceTone", toneIdx);
            }

            if (faceMesh != null && faceMesh.sharedMesh != null)
            {
                // Reset expression blendshapes before activating the current cue.
                foreach (var kv in ExpressionBlendshapeIndex)
                {
                    if (kv.Value >= 0 && kv.Value < faceMesh.sharedMesh.blendShapeCount)
                        faceMesh.SetBlendShapeWeight(kv.Value, 0f);
                }

                if (!string.IsNullOrEmpty(cues.facial_expression) &&
                    ExpressionBlendshapeIndex.TryGetValue(cues.facial_expression, out int idx) &&
                    idx >= 0 && idx < faceMesh.sharedMesh.blendShapeCount)
                {
                    faceMesh.SetBlendShapeWeight(idx, intensity * 100f);
                }
            }
        }

        private async void OnApplicationQuit()
        {
            if (_websocket != null && _websocket.State == WebSocketState.Open)
                await _websocket.Close();
        }
    }
}
