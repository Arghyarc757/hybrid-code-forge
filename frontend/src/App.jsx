import { useState } from "react";

const PROVIDERS = ["NVIDIA NIM (Cloud)", "Ollama (Local)"];
const API_BASE = "http://localhost:8000";

export default function App() {
  // Workspace & Model Settings
  const [projectDir, setProjectDir] = useState("L:\\Documents\\VS Code\\my-new-app");
  const [testCmd, setTestCmd] = useState("npx vitest run");
  const [maxRetries, setMaxRetries] = useState(3);

  const [archProvider, setArchProvider] = useState(PROVIDERS[0]);
  const [archModel, setArchModel] = useState("nvidia/nemotron-3-nano-omni-30b-a3b-reasoning");
  const [devProvider, setDevProvider] = useState(PROVIDERS[1]);
  const [devModel, setDevModel] = useState("qwen2.5-coder:7b");
  const [revProvider, setRevProvider] = useState(PROVIDERS[0]);
  const [revModel, setRevModel] = useState("meta/llama-3.3-70b-instruct");

  // Run State
  const [task, setTask] = useState("");
  const [threadId, setThreadId] = useState(null);
  const [architecture, setArchitecture] = useState("");
  const [pendingFiles, setPendingFiles] = useState([]);
  const [logs, setLogs] = useState([]);
  const [status, setStatus] = useState("idle"); // idle | planning | awaiting_approval | building | done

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
        const evt = JSON.parse(part.slice(6));

        // Live token heartbeat (updates last line in-place)
        if (evt.node === "stream") {
          const statusLine = `[${evt.active_node.toUpperCase()}] Generating... (${evt.chunks} chunks)`;
          setLogs((prev) => {
            if (prev.length > 0 && prev[prev.length - 1].includes("Generating...")) {
              return [...prev.slice(0, -1), statusLine];
            }
            return [...prev, statusLine];
          });
          continue;
        }

        if (evt.node === "done") {
          setLogs((prev) => [...prev, `[SYSTEM] Build complete in ${projectDir}`]);
          setStatus("done");
        } else if (evt.node === "error") {
          setLogs((prev) => [...prev, `[ERROR] ${evt.error}`]);
          setStatus("idle");
        } else {
          const lines = [];
          if (evt.last_log) {
            lines.push(`[${evt.node.toUpperCase()}] ${evt.last_log}`);
          } else {
            lines.push(`[${evt.node.toUpperCase()}] completed`);
          }
          if (evt.target_fix_file) {
            lines.push(`  [TRIAGE] Target file: ${evt.target_fix_file}`);
          }
          if (evt.completed_files?.length) {
            lines.push(`  Files: ${evt.completed_files.join(", ")}`);
          }
          if (evt.feedback) {
            lines.push(`  [DETAILS]\n${evt.feedback}`);
          }
          if (evt.tests_passed) {
            lines.push(`  Tests: PASSED`);
          }
          if (evt.debrief?.length) {
            lines.push(`  [HANDOFF]\n${evt.debrief[0]}`);
          }

          setLogs((prev) => {
            // Clear the temporary "Generating..." line when the node finishes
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
    setLogs(["[Architect] Indexing repo and designing file plan..."]);
    setArchitecture("");
    setThreadId(null);

    try {
      const res = await fetch(`${API_BASE}/api/plan`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(buildPayload()),
      });
      if (!res.ok) throw new Error(`HTTP ${res.status}: ${await res.text()}`);
      const data = await res.json();
      setThreadId(data.thread_id);
      setArchitecture(data.architecture);
      setPendingFiles(data.pending_files || []);
      setLogs((prev) => [
        ...prev,
        `[Architect] Ready. Queued ${data.pending_files?.length || 0} files.`,
      ]);
      setStatus("awaiting_approval");
    } catch (err) {
      setLogs((prev) => [...prev, `[Error] ${err.message}`]);
      setStatus("idle");
    }
  };

  const handleBuild = async () => {
    if (!threadId) return;
    setStatus("building");
    setLogs((prev) => [
      ...prev,
      "[System] Plan approved. Starting Developer -> Reviewer -> Tester...",
    ]);

    try {
      const res = await fetch(`${API_BASE}/api/build/${threadId}`, {
        method: "POST",
      });
      if (!res.ok) throw new Error(`HTTP ${res.status}: ${await res.text()}`);
      await consumeEventStream(res);
    } catch (err) {
      setLogs((prev) => [...prev, `[Stream Error] ${err.message}`]);
      setStatus("idle");
    }
  };

  const handleResume = async () => {
    setStatus("building");
    setLogs((prev) => [...prev, `[System] Resuming from checkpoint in ${projectDir}...`]);

    try {
      const res = await fetch(`${API_BASE}/api/resume`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(buildPayload()),
      });
      if (!res.ok) throw new Error(`HTTP ${res.status}: ${await res.text()}`);
      await consumeEventStream(res);
    } catch (err) {
      setLogs((prev) => [...prev, `[Resume Error] ${err.message}`]);
      setStatus("idle");
    }
  };

  const isBusy = status === "planning" || status === "building";

  return (
    <div style={layoutStyle}>
      {/* Sidebar */}
      <aside style={sidebarStyle}>
        <h2 style={{ marginTop: 0, fontSize: 18 }}>Multi-Agent Studio</h2>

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
        <textarea
          rows={4}
          placeholder="Describe what you want to build (React, Python, Spring Boot, etc.)..."
          value={task}
          onChange={(e) => setTask(e.target.value)}
          style={{ ...inputStyle, width: "100%", resize: "vertical", fontSize: 14 }}
        />

        <div style={{ display: "flex", gap: 12, flexWrap: "wrap" }}>
          <button onClick={handlePlan} disabled={isBusy} style={btnPrimary}>
            {status === "planning" ? "Planning..." : "1. Run Architect (Plan)"}
          </button>

          {status === "awaiting_approval" && (
            <button onClick={handleBuild} style={btnSuccess}>
              2. Approve & Build Project
            </button>
          )}

          <button onClick={handleResume} disabled={isBusy} style={btnSecondary}>
            Resume Checkpoint
          </button>
        </div>

        {architecture && (
          <section style={panelStyle}>
            <h3 style={{ marginTop: 0 }}>
              Architecture Plan ({pendingFiles.length} files)
            </h3>
            <pre style={{ whiteSpace: "pre-wrap", fontSize: 13, margin: 0 }}>
              {architecture}
            </pre>
          </section>
        )}

        <section style={{ ...panelStyle, flex: 1, background: "#020617", maxHeight: "none" }}>
          <h3 style={{ marginTop: 0, fontSize: 14, color: "#94a3b8" }}>
            Live Agent Logs
          </h3>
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
  gap: 16,
  overflowY: "auto",
};
const labelStyle = { display: "block", fontSize: 12, color: "#94a3b8", marginBottom: 4 };
const inputStyle = {
  width: "100%",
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
const btnSecondary = {
  padding: "10px 18px",
  background: "#475569",
  color: "#fff",
  border: "none",
  borderRadius: 6,
  cursor: "pointer",
  fontWeight: 600,
};
const panelStyle = {
  padding: 16,
  background: "#1e293b",
  borderRadius: 8,
  border: "1px solid #334155",
  overflowY: "auto",
  maxHeight: 340,
};