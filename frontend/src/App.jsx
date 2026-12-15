import { useEffect, useRef, useState } from "react";

const PROVIDERS = ["NVIDIA NIM (Cloud)", "Ollama (Local)"];
const API_BASE = "http://localhost:8000";
const PIPELINE_STAGES = ["architect", "plan_review", "developer", "reviewer", "tester", "debrief"];

const TEST_PRESETS = [
  { label: "Vitest", cmd: "npx vitest run" },
  { label: "Pytest", cmd: "pytest" },
  { label: "Maven", cmd: "mvn test" },
];

const toEditableTasks = (tasks = []) =>
  tasks.map((t) => ({
    path: t.path || "",
    instructions: t.instructions || "",
    depsText: (t.dependencies || []).join(", "),
  }));

const serializeTasks = (editableTasks = []) =>
  editableTasks
    .filter((t) => t.path.trim())
    .map((t) => ({
      path: t.path.trim(),
      instructions: t.instructions.trim(),
      dependencies: t.depsText
        .split(",")
        .map((s) => s.trim())
        .filter(Boolean),
    }));

export default function App() {
  // Workspace & Model Settings (synced with /api/defaults on mount)
  const [projectDir, setProjectDir] = useState("L:\\Documents\\VS Code\\my-new-app");
  const [testCmd, setTestCmd] = useState("npx vitest run");
  const [maxRetries, setMaxRetries] = useState(3);

  const [archProvider, setArchProvider] = useState(PROVIDERS[0]);
  const [archModel, setArchModel] = useState("moonshotai/kimi-k3.1-pro");
  const [devProvider, setDevProvider] = useState(PROVIDERS[0]);
  const [devModel, setDevModel] = useState("nvidia/nemotron-3.5-lightning-30b-a3b");
  const [revProvider, setRevProvider] = useState(PROVIDERS[0]);
  const [revModel, setRevModel] = useState("nvidia/nemotron-3.5-super-vl-120b-a12b");

  // Run & Plan State
  const [task, setTask] = useState("");
  const [threadId, setThreadId] = useState(null);
  const [architecture, setArchitecture] = useState("");
  const [assumptions, setAssumptions] = useState([]);
  const [risks, setRisks] = useState([]);
  const [planTasks, setPlanTasks] = useState([]);
  const [planFeedback, setPlanFeedback] = useState("");
  const [logs, setLogs] = useState([]);
  const [activeNode, setActiveNode] = useState("");
  // idle | planning | revising | awaiting_approval | building | done
  const [status, setStatus] = useState("idle");

  const abortRef = useRef(null);
  const logEndRef = useRef(null);

  // Sync defaults from FastAPI single source of truth
  useEffect(() => {
    const controller = new AbortController();
    fetch(`${API_BASE}/api/defaults`, { signal: controller.signal })
      .then((r) => (r.ok ? r.json() : null))
      .then((d) => {
        if (!d) return;
        setArchProvider(d.arch_provider);
        setArchModel(d.arch_model);
        setDevProvider(d.dev_provider);
        setDevModel(d.dev_model);
        setRevProvider(d.rev_provider);
        setRevModel(d.rev_model);
        setTestCmd(d.test_command);
        setMaxRetries(d.max_retries);
      })
      .catch((err) => {
        if (err.name !== "AbortError") {
          console.warn("Could not load /api/defaults:", err);
        }
      });

    return () => {
      controller.abort();
      if (abortRef.current && !abortRef.current.signal.aborted) {
        abortRef.current.abort();
      }
    };
  }, []);

  // Auto-scroll live log console
  useEffect(() => {
    logEndRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [logs]);

  const buildPayload = () => ({
    task,
    project_dir: projectDir,
    test_command: testCmd,
    max_retries: Number(maxRetries),
    arch_provider: archProvider,
    arch_model: archModel,
    dev_provider: devProvider,
    dev_model: devModel,
    rev_provider: revProvider,
    rev_model: revModel,
  });

  const applyPlanResponse = (data) => {
    setThreadId(data.thread_id);
    setArchitecture(data.architecture || "");
    setAssumptions(data.assumptions || []);
    setRisks(data.risks || []);
    setPlanTasks(toEditableTasks(data.tasks || []));
  };

  // Shared SSE reader for both /api/build and /api/resume
  const consumeEventStream = async (res) => {
    const reader = res.body.getReader();
    const decoder = new TextDecoder();
    let buffer = "";

    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });

      const parts = buffer.split("\n\n");
      buffer = parts.pop() || "";

      for (const part of parts) {
        if (!part.startsWith("data: ")) continue;
        let evt;
        try {
          evt = JSON.parse(part.slice(6));
        } catch {
          continue;
        }

        if (evt.node === "stream") {
          setActiveNode(evt.active_node || "");
          const statusLine = `[${(evt.active_node || "agent").toUpperCase()}] Generating... (${evt.chunks} chunks)`;
          setLogs((prev) => {
            if (prev.length > 0 && prev[prev.length - 1].includes("Generating...")) {
              return [...prev.slice(0, -1), statusLine];
            }
            return [...prev, statusLine];
          });
          continue;
        }

        if (evt.node === "done") {
          setActiveNode("");
          setLogs((prev) => [...prev, `[SYSTEM] Build complete in ${projectDir}`]);
          setStatus("done");
        } else if (evt.node === "error") {
          setActiveNode("");
          setLogs((prev) => [...prev, `[ERROR] ${evt.error}`]);
          setStatus("idle");
        } else {
          if (evt.node !== "system") setActiveNode(evt.node);
          const lines = [];
          lines.push(
            evt.last_log
              ? `[${evt.node.toUpperCase()}] ${evt.last_log}`
              : `[${evt.node.toUpperCase()}] completed`
          );
          if (evt.target_fix_file) lines.push(`  [TRIAGE] Target file: ${evt.target_fix_file}`);
          if (evt.completed_files?.length) lines.push(`  Files: ${evt.completed_files.join(", ")}`);
          if (evt.feedback) lines.push(`  [DETAILS]\n${evt.feedback}`);
          if (evt.tests_passed) lines.push(`  Tests: PASSED`);
          if (evt.debrief?.length) lines.push(`  [HANDOFF]\n${evt.debrief[0]}`);

          setLogs((prev) => {
            const cleaned =
              prev.length > 0 && prev[prev.length - 1].includes("Generating...")
                ? prev.slice(0, -1)
                : prev;
            return [...cleaned, ...lines];
          });
        }
      }
    }
  };

  const handlePlan = async () => {
    if (!task.trim()) return;
    setStatus("planning");
    setActiveNode("architect");
    setLogs(["[Architect] Indexing repo and designing file plan..."]);
    setArchitecture("");
    setAssumptions([]);
    setRisks([]);
    setPlanTasks([]);
    setPlanFeedback("");
    setThreadId(null);

    try {
      const res = await fetch(`${API_BASE}/api/plan`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(buildPayload()),
      });
      if (!res.ok) throw new Error(`HTTP ${res.status}: ${await res.text()}`);
      const data = await res.json();
      applyPlanResponse(data);
      setActiveNode("plan_review");
      setLogs((prev) => [
        ...prev,
        `[Architect] Ready. Queued ${data.tasks?.length || 0} files. Review assumptions/tasks before building.`,
      ]);
      setStatus("awaiting_approval");
    } catch (err) {
      setActiveNode("");
      setLogs((prev) => [...prev, `[Error] ${err.message}`]);
      setStatus("idle");
    }
  };

  const handleRevisePlan = async () => {
    if (!threadId) return;
    setStatus("revising");
    setActiveNode("architect");
    setLogs((prev) => [...prev, "[Architect] Re-evaluating plan with your edits/feedback..."]);

    try {
      const res = await fetch(`${API_BASE}/api/plan/${threadId}/revise`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          feedback: planFeedback,
          tasks: serializeTasks(planTasks),
          architecture,
        }),
      });
      if (!res.ok) throw new Error(`HTTP ${res.status}: ${await res.text()}`);
      const data = await res.json();
      applyPlanResponse(data);
      setPlanFeedback("");
      setActiveNode("plan_review");
      setLogs((prev) => [
        ...prev,
        `[Architect] Plan revised (${data.tasks?.length || 0} files). Review again or approve.`,
      ]);
      setStatus("awaiting_approval");
    } catch (err) {
      setActiveNode("plan_review");
      setLogs((prev) => [...prev, `[Revise Error] ${err.message}`]);
      setStatus("awaiting_approval");
    }
  };

  const handleBuild = async () => {
    if (!threadId) return;
    const controller = new AbortController();
    abortRef.current = controller;

    setStatus("building");
    setActiveNode("developer");
    setLogs((prev) => [
      ...prev,
      "[System] Plan approved. Starting Developer -> Reviewer -> Tester...",
    ]);

    try {
      const res = await fetch(`${API_BASE}/api/build/${threadId}`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          tasks: serializeTasks(planTasks),
          architecture,
        }),
        signal: controller.signal,
      });
      if (!res.ok) throw new Error(`HTTP ${res.status}: ${await res.text()}`);
      await consumeEventStream(res);
    } catch (err) {
      if (err.name === "AbortError") {
        setLogs((prev) => [...prev, "[System] Build stream disconnected by user."]);
      } else {
        setLogs((prev) => [...prev, `[Stream Error] ${err.message}`]);
      }
      setActiveNode("");
      setStatus("idle");
    } finally {
      abortRef.current = null;
    }
  };

  const handleResume = async () => {
    const controller = new AbortController();
    abortRef.current = controller;

    setStatus("building");
    setLogs((prev) => [...prev, `[System] Resuming from checkpoint in ${projectDir}...`]);

    try {
      const res = await fetch(`${API_BASE}/api/resume`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(buildPayload()),
        signal: controller.signal,
      });
      if (!res.ok) throw new Error(`HTTP ${res.status}: ${await res.text()}`);
      await consumeEventStream(res);
    } catch (err) {
      if (err.name === "AbortError") {
        setLogs((prev) => [...prev, "[System] Resume stream disconnected by user."]);
      } else {
        setLogs((prev) => [...prev, `[Resume Error] ${err.message}`]);
      }
      setActiveNode("");
      setStatus("idle");
    } finally {
      abortRef.current = null;
    }
  };

  const handleStop = () => {
    if (abortRef.current && !abortRef.current.signal.aborted) {
      abortRef.current.abort();
    }
  };

  // Inline Task List Helpers
  const updateTaskField = (index, field, value) => {
    setPlanTasks((prev) => prev.map((t, i) => (i === index ? { ...t, [field]: value } : t)));
  };

  const removeTask = (index) => {
    setPlanTasks((prev) => prev.filter((_, i) => i !== index));
  };

  const addEmptyTask = () => {
    setPlanTasks((prev) => [...prev, { path: "", instructions: "", depsText: "" }]);
  };

  const isBusy = status === "planning" || status === "revising" || status === "building";
  const canEditPlan = status === "awaiting_approval";

  return (
    <div style={layoutStyle}>
      {/* Sidebar */}
      <aside style={sidebarStyle}>
        <h2 style={{ marginTop: 0, fontSize: 18 }}>Hybrid Code Forge</h2>

        <label style={labelStyle}>Target Project Folder</label>
        <input
          style={inputStyle}
          value={projectDir}
          onChange={(e) => setProjectDir(e.target.value)}
        />

        <label style={labelStyle}>Test Command</label>
        <input
          style={inputStyle}
          value={testCmd}
          onChange={(e) => setTestCmd(e.target.value)}
        />
        <div style={{ display: "flex", gap: 6, marginBottom: 12 }}>
          {TEST_PRESETS.map((preset) => (
            <button
              key={preset.label}
              type="button"
              onClick={() => setTestCmd(preset.cmd)}
              style={chipBtnStyle}
            >
              {preset.label}
            </button>
          ))}
        </div>

        <label style={labelStyle}>Max Fix Retries: {maxRetries}</label>
        <input
          type="range"
          min="1"
          max="5"
          value={maxRetries}
          onChange={(e) => setMaxRetries(e.target.value)}
          style={{ width: "100%", marginBottom: 16 }}
        />

        <hr style={{ borderColor: "#1e293b", margin: "16px 0" }} />
        <h3 style={{ fontSize: 14, color: "#94a3b8" }}>Model Routing</h3>

        <ModelPicker
          label="Architect"
          provider={archProvider}
          setProvider={setArchProvider}
          model={archModel}
          setModel={setArchModel}
        />
        <ModelPicker
          label="Developer"
          provider={devProvider}
          setProvider={setDevProvider}
          model={devModel}
          setModel={setDevModel}
        />
        <ModelPicker
          label="Reviewer"
          provider={revProvider}
          setProvider={setRevProvider}
          model={revModel}
          setModel={setRevModel}
        />
      </aside>

      {/* Main Workspace */}
      <main style={mainStyle}>
        {/* Pipeline Stage Bar */}
        <div style={{ display: "flex", gap: 8, flexWrap: "wrap", alignItems: "center" }}>
          {PIPELINE_STAGES.map((stage) => {
            const isActive = activeNode === stage;
            return (
              <span
                key={stage}
                style={{
                  fontSize: 11,
                  padding: "4px 10px",
                  borderRadius: 999,
                  textTransform: "uppercase",
                  letterSpacing: 0.5,
                  fontWeight: 600,
                  background: isActive ? "#2563eb" : "#1e293b",
                  color: isActive ? "#fff" : "#94a3b8",
                  border: `1px solid ${isActive ? "#60a5fa" : "#334155"}`,
                }}
              >
                {stage.replace("_", " ")}
              </span>
            );
          })}
        </div>

        <textarea
          rows={4}
          placeholder="Describe what you want to build or modify (name existing files for targeted refactors)..."
          value={task}
          onChange={(e) => setTask(e.target.value)}
          style={{ ...inputStyle, width: "100%", resize: "vertical", fontSize: 14, marginBottom: 0 }}
        />

        <div style={{ display: "flex", gap: 10, flexWrap: "wrap" }}>
          <button onClick={handlePlan} disabled={isBusy} style={btnPrimary}>
            {status === "planning" ? "Planning..." : "1. Run Architect (Plan)"}
          </button>

          {canEditPlan && (
            <button onClick={handleBuild} style={btnSuccess}>
              2. Approve & Build As-Is ({planTasks.length} files)
            </button>
          )}

          <button onClick={handleResume} disabled={isBusy} style={btnSecondary}>
            Resume Checkpoint
          </button>

          {status === "building" && (
            <button onClick={handleStop} style={btnDanger}>
              Stop Stream
            </button>
          )}
        </div>

        {/* Plan Review, Assumptions/Risks & Inline Task Editor */}
        {(architecture || planTasks.length > 0) && (
          <section style={{ ...panelStyle, maxHeight: 520 }}>
            <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: 10 }}>
              <h3 style={{ margin: 0, fontSize: 15 }}>
                Architecture & Plan ({planTasks.length} files)
              </h3>
              {canEditPlan && (
                <button type="button" onClick={addEmptyTask} style={chipBtnStyle}>
                  + Add File Task
                </button>
              )}
            </div>

            {/* Assumptions & Risks */}
            {(assumptions.length > 0 || risks.length > 0) && (
              <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 12, marginBottom: 12 }}>
                <div style={calloutBlue}>
                  <strong style={{ fontSize: 12, color: "#93c5fd" }}>Assumptions</strong>
                  <ul style={listStyle}>
                    {assumptions.map((a, i) => (
                      <li key={i}>{a}</li>
                    ))}
                  </ul>
                </div>
                <div style={calloutAmber}>
                  <strong style={{ fontSize: 12, color: "#fcd34d" }}>Risks / Watchouts</strong>
                  <ul style={listStyle}>
                    {risks.map((r, i) => (
                      <li key={i}>{r}</li>
                    ))}
                  </ul>
                </div>
              </div>
            )}

            {/* Editable Architecture Markdown */}
            <label style={labelStyle}>ARCHITECTURE.md</label>
            <textarea
              rows={5}
              readOnly={!canEditPlan}
              value={architecture}
              onChange={(e) => setArchitecture(e.target.value)}
              style={{ ...inputStyle, fontFamily: "Consolas, monospace", fontSize: 12, resize: "vertical" }}
            />

            {/* Editable File Tasks */}
            <label style={labelStyle}>Queued File Tasks (executed in order)</label>
            <div style={{ display: "flex", flexDirection: "column", gap: 10, marginBottom: 12 }}>
              {planTasks.map((t, idx) => (
                <div key={idx} style={taskCardStyle}>
                  <div style={{ display: "flex", gap: 8, marginBottom: 6 }}>
                    <input
                      readOnly={!canEditPlan}
                      placeholder="Relative path (e.g., src/limiter.java)"
                      value={t.path}
                      onChange={(e) => updateTaskField(idx, "path", e.target.value)}
                      style={{ ...inputStyle, marginBottom: 0, flex: 2, fontFamily: "Consolas, monospace", fontSize: 12 }}
                    />
                    <input
                      readOnly={!canEditPlan}
                      placeholder="Dependencies (comma-separated)"
                      value={t.depsText}
                      onChange={(e) => updateTaskField(idx, "depsText", e.target.value)}
                      style={{ ...inputStyle, marginBottom: 0, flex: 2, fontSize: 12 }}
                    />
                    {canEditPlan && (
                      <button
                        type="button"
                        onClick={() => removeTask(idx)}
                        style={{ ...chipBtnStyle, background: "#7f1d1d", color: "#fecaca" }}
                      >
                        Remove
                      </button>
                    )}
                  </div>
                  <textarea
                    rows={2}
                    readOnly={!canEditPlan}
                    placeholder="Instructions for this file..."
                    value={t.instructions}
                    onChange={(e) => updateTaskField(idx, "instructions", e.target.value)}
                    style={{ ...inputStyle, marginBottom: 0, fontSize: 12, resize: "vertical" }}
                  />
                </div>
              ))}
            </div>

            {/* Revision Feedback Box */}
            {canEditPlan && (
              <div style={{ borderTop: "1px solid #334155", paddingTop: 12 }}>
                <label style={labelStyle}>
                  Request Changes & Re-evaluate (user edits above are locked as hard constraints)
                </label>
                <div style={{ display: "flex", gap: 8 }}>
                  <input
                    placeholder="e.g., Use Java 21 records, drop H2, or sync dependencies after my edits..."
                    value={planFeedback}
                    onChange={(e) => setPlanFeedback(e.target.value)}
                    style={{ ...inputStyle, marginBottom: 0, flex: 1 }}
                  />
                  <button
                    type="button"
                    onClick={handleRevisePlan}
                    disabled={isBusy}
                    style={btnWarning}
                  >
                    {status === "revising" ? "Re-evaluating..." : "Re-evaluate Plan"}
                  </button>
                </div>
              </div>
            )}
          </section>
        )}

        {/* Live Logs */}
        <section style={{ ...panelStyle, flex: 1, background: "#020617", maxHeight: "none", minHeight: 220 }}>
          <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: 8 }}>
            <h3 style={{ margin: 0, fontSize: 14, color: "#94a3b8" }}>Live Agent Logs</h3>
            <button type="button" onClick={() => setLogs([])} style={chipBtnStyle}>
              Clear
            </button>
          </div>
          <pre
            style={{
              whiteSpace: "pre-wrap",
              fontFamily: "Consolas, monospace",
              fontSize: 13,
              color: "#38bdf8",
              margin: 0,
            }}
          >
            {logs.length ? logs.join("\n") : "Waiting for prompt..."}
          </pre>
          <div ref={logEndRef} />
        </section>
      </main>
    </div>
  );
}

function ModelPicker({ label, provider, setProvider, model, setModel }) {
  return (
    <div style={{ marginBottom: 14 }}>
      <label style={labelStyle}>{label}</label>
      <select
        style={inputStyle}
        value={provider}
        onChange={(e) => setProvider(e.target.value)}
      >
        {PROVIDERS.map((p) => (
          <option key={p} value={p}>
            {p}
          </option>
        ))}
      </select>
      <input
        style={inputStyle}
        value={model}
        onChange={(e) => setModel(e.target.value)}
      />
    </div>
  );
}

const layoutStyle = {
  display: "flex",
  height: "100vh",
  background: "#0f172a",
  color: "#e2e8f0",
  fontFamily: "system-ui, sans-serif",
};
const sidebarStyle = {
  width: 320,
  padding: 20,
  borderRight: "1px solid #1e293b",
  overflowY: "auto",
};
const mainStyle = {
  flex: 1,
  padding: 24,
  display: "flex",
  flexDirection: "column",
  gap: 14,
  overflowY: "auto",
};
const labelStyle = { display: "block", fontSize: 12, color: "#94a3b8", marginBottom: 4 };
const inputStyle = {
  width: "100%",
  boxSizing: "border-box",
  padding: "8px 10px",
  marginBottom: 8,
  background: "#1e293b",
  color: "#f8fafc",
  border: "1px solid #334155",
  borderRadius: 6,
};
const btnPrimary = {
  padding: "10px 18px",
  background: "#2563eb",
  color: "#fff",
  border: "none",
  borderRadius: 6,
  cursor: "pointer",
  fontWeight: 600,
};
const btnSuccess = {
  padding: "10px 18px",
  background: "#16a34a",
  color: "#fff",
  border: "none",
  borderRadius: 6,
  cursor: "pointer",
  fontWeight: 600,
};
const btnWarning = {
  padding: "10px 16px",
  background: "#d97706",
  color: "#fff",
  border: "none",
  borderRadius: 6,
  cursor: "pointer",
  fontWeight: 600,
  whiteSpace: "nowrap",
};
const btnSecondary = {
  padding: "10px 18px",
  background: "#475569",
  color: "#fff",
  border: "none",
  borderRadius: 6,
  cursor: "pointer",
  fontWeight: 600,
};
const btnDanger = {
  padding: "10px 16px",
  background: "#dc2626",
  color: "#fff",
  border: "none",
  borderRadius: 6,
  cursor: "pointer",
  fontWeight: 600,
};
const chipBtnStyle = {
  padding: "4px 10px",
  fontSize: 11,
  background: "#334155",
  color: "#e2e8f0",
  border: "none",
  borderRadius: 4,
  cursor: "pointer",
  fontWeight: 600,
};
const panelStyle = {
  padding: 16,
  background: "#1e293b",
  borderRadius: 8,
  border: "1px solid #334155",
  overflowY: "auto",
};
const taskCardStyle = {
  padding: 10,
  background: "#0f172a",
  borderRadius: 6,
  border: "1px solid #334155",
};
const calloutBlue = {
  padding: 10,
  background: "#0f172a",
  borderRadius: 6,
  borderLeft: "3px solid #3b82f6",
};
const calloutAmber = {
  padding: 10,
  background: "#0f172a",
  borderRadius: 6,
  borderLeft: "3px solid #f59e0b",
};
const listStyle = {
  margin: "6px 0 0 0",
  paddingLeft: 18,
  fontSize: 12,
  lineHeight: 1.5,
  color: "#cbd5e1",
};