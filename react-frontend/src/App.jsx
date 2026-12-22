import React, { useState, useEffect, useRef } from "react";

/**
 * Upgraded RAGFrontend
 * - Tailwind CSS required
 * - API_BASE_URL points to your FastAPI backend
 *
 * Key features:
 *  - Multi-stage progress bar with stage indicators
 *  - Query History persisted in localStorage + merged with API history
 *  - Re-ask previous questions
 *  - Light/Dark mode toggle
 *  - Toast notifications
 */


const API_BASE_URL = import.meta.env.VITE_API_URL || "http://localhost:8001" ;
const LOCAL_HISTORY_KEY = "rag_query_history_v1";

const STAGES = [
  { key: "scraping", label: "Scraping" },
  { key: "splitting", label: "Splitting" },
  { key: "embedding", label: "Embedding" },
  { key: "indexing", label: "Indexing" },
];

function formatDate(iso) {
  try {
    return new Date(iso).toLocaleString();
  } catch {
    return iso;
  }
}

function shorten(id = "") {
  return id.slice ? id.slice(0, 12) : id;
}

export default function RAGFrontend() {
  const [urls, setUrls] = useState([""]);
  const [embeddingModel, setEmbeddingModel] = useState(
    "models/gemini-embedding-001"
  );
  const [sessionId, setSessionId] = useState(null);
  const [sessionStatus, setSessionStatus] = useState(null);
  const [sessionInfo, setSessionInfo] = useState(null);

  const [question, setQuestion] = useState("");
  const [answer, setAnswer] = useState(null);

  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);

  const [localHistory, setLocalHistory] = useState([]); // persisted queries
  const [filterText, setFilterText] = useState("");
  const [darkMode, setDarkMode] = useState(true);

  const pollingRef = useRef(null);
  const toastTimer = useRef(null);
  const [toast, setToast] = useState(null);

  // load local history on mount
  useEffect(() => {
    const raw = localStorage.getItem(LOCAL_HISTORY_KEY);
    if (raw) {
      try {
        setLocalHistory(JSON.parse(raw));
      } catch {
        setLocalHistory([]);
      }
    }
    // theme from localStorage
    const theme = localStorage.getItem("rag_theme");
    if (theme) setDarkMode(theme === "dark");
  }, []);

  // save theme preference
  useEffect(() => {
    localStorage.setItem("rag_theme", darkMode ? "dark" : "light");
  }, [darkMode]);

  // poll status when sessionId exists and status is loading
  useEffect(() => {
    if (!sessionId) return;
    if (pollingRef.current) clearInterval(pollingRef.current);

    // frequent short poll for status/info
    pollingRef.current = setInterval(async () => {
      try {
        const res = await fetch(`${API_BASE_URL}/sessions/${sessionId}/status`);
        if (!res.ok) return;
        const data = await res.json();
        setSessionStatus(data.status);
        // if loading, fetch more detailed info to estimate progress
        if (data.status === "loading") {
          fetchSessionInfo(); // will update sessionInfo
        } else if (data.status === "ready") {
          fetchSessionInfo(); // final info
          clearInterval(pollingRef.current);
          pollingRef.current = null;
          showToast("Documents ready ✅");
        } else if (data.status === "error") {
          clearInterval(pollingRef.current);
          pollingRef.current = null;
          showToast("Error processing documents", "error");
        }
      } catch (err) {
        // ignore transient network errors
      }
    }, 2000);

    return () => {
      if (pollingRef.current) {
        clearInterval(pollingRef.current);
        pollingRef.current = null;
      }
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [sessionId]);

  // fetch and merge session info + history
  const fetchSessionInfo = async () => {
    if (!sessionId) return;
    try {
      const res = await fetch(`${API_BASE_URL}/sessions/${sessionId}/info`);
      if (!res.ok) return;
      const data = await res.json();
      setSessionInfo(data);
      // merge API query_history into localHistory (without duplicates)
      if (Array.isArray(data.query_history)) {
        // API returns QueryHistoryItem objects with timestamp; convert to local shape
        const apiItems = data.query_history.map((qi) => ({
          question: qi.question,
          answer: qi.answer,
          timestamp: qi.timestamp,
          session_id: data.session_id,
          from_api: true,
        }));
        // merge - prefer local copies if identical question & timestamp
        const merged = mergeHistories(localHistory, apiItems);
        setLocalHistory(merged);
        localStorage.setItem(LOCAL_HISTORY_KEY, JSON.stringify(merged));
      }
    } catch (err) {
      // ignore
    }
  };

  // merge helper - unique by question+timestamp
  function mergeHistories(local, remote) {
    const map = new Map();
    (remote || []).forEach((r) => {
      map.set(`${r.question}::${r.timestamp}`, r);
    });
    (local || []).forEach((l) => {
      map.set(`${l.question}::${l.timestamp}`, l);
    });
    // sort by timestamp desc
    const arr = Array.from(map.values()).sort((a, b) => {
      return new Date(b.timestamp) - new Date(a.timestamp);
    });
    return arr;
  }

  const addUrlField = () => setUrls((u) => [...u, ""]);
  const removeUrlField = (i) => setUrls((u) => u.filter((_, idx) => idx !== i));
  const updateUrl = (i, v) => setUrls((u) => u.map((val, idx) => (idx === i ? v : val)));

  const showToast = (msg, type = "info", ttl = 4500) => {
    setToast({ msg, type });
    if (toastTimer.current) clearTimeout(toastTimer.current);
    toastTimer.current = setTimeout(() => setToast(null), ttl);
  };

  const loadDocuments = async () => {
    setError(null);
    const validUrls = urls.map((u) => u.trim()).filter(Boolean);
    if (validUrls.length === 0) {
      setError("Please provide at least one URL.");
      return;
    }
    setLoading(true);
    try {
      const res = await fetch(`${API_BASE_URL}/sessions/create`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          urls: validUrls,
          embedding_model: embeddingModel,
        }),
      });
      const data = await res.json();
      if (!res.ok) {
        throw new Error(data.detail || JSON.stringify(data));
      }
      setSessionId(data.session_id);
      setSessionStatus(data.status);
      setAnswer(null);
      setSessionInfo(null);
      showToast("Session created — processing started");
    } catch (err) {
      setError(err.message || String(err));
      showToast("Failed to create session", "error");
    } finally {
      setLoading(false);
    }
  };

  const askQuestion = async (triggerQuestion = null) => {
    const q = (triggerQuestion ?? question).trim();
    if (!q) {
      setError("Please enter a question.");
      return;
    }
    if (!sessionId) {
      setError("No active session. Load documents first.");
      return;
    }
    setLoading(true);
    setError(null);
    try {
      const res = await fetch(`${API_BASE_URL}/sessions/${sessionId}/ask`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          session_id: sessionId,
          question: q,
        }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || JSON.stringify(data));
      setAnswer(data);
      // persist to local history
      const item = {
        question: data.question,
        answer: data.answer,
        timestamp: data.timestamp || new Date().toISOString(),
        session_id: data.session_id,
      };
      const next = [item, ...localHistory].slice(0, 200); // cap
      setLocalHistory(next);
      localStorage.setItem(LOCAL_HISTORY_KEY, JSON.stringify(next));
      showToast("Answer received");
      // fetch sessionInfo to update stats
      fetchSessionInfo();
      setQuestion("");
    } catch (err) {
      setError(err.message || String(err));
      showToast("Failed to obtain answer", "error");
    } finally {
      setLoading(false);
    }
  };

  const resetSession = async () => {
    if (!sessionId) {
      // just clear local state
      setUrls([""]);
      setSessionInfo(null);
      setSessionId(null);
      setSessionStatus(null);
      setAnswer(null);
      return;
    }
    try {
      await fetch(`${API_BASE_URL}/sessions/${sessionId}`, { method: "DELETE" });
      showToast("Session deleted");
    } catch (err) {
      // ignore deletion errors
    } finally {
      setSessionId(null);
      setSessionStatus(null);
      setSessionInfo(null);
      setAnswer(null);
      setUrls([""]);
    }
  };

  // Calculate progress based on available metrics from sessionInfo
  function computeStageProgress() {
    // returns {pct: number, stageCompleted: {scraping:true,..}}
    if (!sessionId) {
      return { pct: 0, completed: {} };
    }
    const completed = { scraping: false, splitting: false, embedding: false, indexing: false };

    if (sessionInfo) {
      // scraping: loaded_urls exists
      if (Array.isArray(sessionInfo.loaded_urls) && sessionInfo.loaded_urls.length > 0) {
        completed.scraping = true;
      }
      // splitting: chunks_count > 0
      if ((sessionInfo.chunks_count || 0) > 0) completed.splitting = true;
      // embedding: docs_count > 0
      if ((sessionInfo.docs_count || 0) > 0) completed.embedding = true;
      // indexing: status ready
      if (sessionStatus === "ready") completed.indexing = true;
    } else {
      // if status is loading but no sessionInfo yet, mark scraping as in-progress
      if (sessionStatus === "loading") {
        // assume scraping has started
        completed.scraping = false;
      }
    }

    // compute percent as fraction of stages finished + fractional for splitting/embedding
    const totalStages = STAGES.length;
    let doneCount = 0;
    STAGES.forEach((s) => {
      if (completed[s.key]) doneCount += 1;
    });

    // add small fractional progress when status is loading and not yet marked
    let fractional = 0;
    if (sessionStatus === "loading" && sessionInfo) {
      // fractional based on chunks_count / (chunks_count + docs_count) heuristic
      const cc = sessionInfo.chunks_count || 0;
      const dc = sessionInfo.docs_count || 0;
      if (cc > 0 && dc === 0) fractional = 0.5;
      if (dc > 0 && sessionStatus !== "ready") fractional = 0.8;
    }

    const pct = Math.min(100, Math.round(((doneCount + fractional) / totalStages) * 100));
    return { pct, completed };
  }

  const { pct: progressPct, completed: completedStages } = computeStageProgress();

  // UI helpers
  const filteredHistory = localHistory.filter((h) =>
    (!filterText ||
      h.question.toLowerCase().includes(filterText.toLowerCase()) ||
      (h.answer && h.answer.toLowerCase().includes(filterText.toLowerCase())))
  );

  // small UX: re-ask a previous question
  const handleReAsk = (item) => {
    setQuestion(item.question);
    // Immediately trigger ask (optional: confirm)
    askQuestion(item.question);
  };

  // limited history clear
  const clearLocalHistory = () => {
    if (!confirm("Clear local query history? This only clears local cached history.")) return;
    localStorage.removeItem(LOCAL_HISTORY_KEY);
    setLocalHistory([]);
    showToast("Local history cleared");
  };

  return (
    <div className={darkMode ? "dark" : ""}>
      <div className="min-h-screen bg-slate-50 dark:bg-slate-900 text-slate-900 dark:text-slate-100 transition-colors">
        {/* Topbar */}
        <div className="max-w-7xl mx-auto px-4 py-5 flex items-center justify-between">
          <div className="flex items-center gap-4">
            <div className="rounded-lg bg-gradient-to-r from-purple-600 to-blue-600 p-2 shadow-lg">
              <h1 className="text-xl font-bold text-white">AI News Researcher</h1>
            </div>
            <div className="text-sm text-slate-500 dark:text-slate-300">
              Professional Intelligence Briefings — RAG Powered
            </div>
          </div>

          <div className="flex items-center gap-3">
            <div className="text-sm px-3 py-1 rounded-md bg-slate-100 dark:bg-slate-800 border">
              <strong>API:</strong> {new URL(API_BASE_URL).host}
            </div>

            <button
              onClick={() => setDarkMode((d) => !d)}
              className="px-3 py-2 rounded-md border dark:border-slate-700 bg-white dark:bg-slate-800"
              title="Toggle theme"
            >
              {darkMode ? "🌙 Dark" : "☀️ Light"}
            </button>
          </div>
        </div>

        <main className="max-w-7xl mx-auto px-4 pb-16">
          <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
            {/* Left: Source Loader & Progress */}
            <section className="lg:col-span-2 space-y-6">
              <div className="bg-white dark:bg-slate-800 rounded-2xl p-6 shadow">
                {/* Header */}
                <div className="flex items-center justify-between">
                  <div>
                    <h2 className="text-2xl font-semibold">Load News Sources</h2>
                    <p className="text-sm text-slate-500 dark:text-slate-300 mt-1">
                      Add article/report URLs and build a knowledge base for research.
                    </p>
                  </div>
                  <div className="text-sm text-slate-400">
                    <span className="font-mono text-xs">{sessionId ? `Session: ${shorten(sessionId)}` : "No session"}</span>
                  </div>
                </div>

                <div className="mt-4 grid grid-cols-1 md:grid-cols-3 gap-4">
                  <div className="md:col-span-2">
                    <label className="text-sm font-medium block mb-2">Embedding Model</label>
                    <select
                      value={embeddingModel}
                      onChange={(e) => setEmbeddingModel(e.target.value)}
                      className="w-full rounded-lg border p-2 bg-white dark:bg-slate-700"
                    >
                      <option value="models/gemini-embedding-001">Google Gemini</option>
                      <option value="sentence-transformers/all-mpnet-base-v2">Hugging Face MPNet</option>
                    </select>
                  </div>

                  <div className="md:col-span-1">
                    <label className="text-sm font-medium block mb-2">Actions</label>
                    <div className="flex gap-2">
                      <button
                        onClick={loadDocuments}
                        disabled={loading}
                        className="flex-1 px-3 py-2 rounded-lg bg-gradient-to-r from-purple-600 to-blue-600 text-white font-semibold disabled:opacity-50"
                      >
                        {loading ? "⏳ Starting..." : "📥 Load Documents"}
                      </button>
                      <button
                        onClick={resetSession}
                        className="px-3 py-2 rounded-lg border"
                      >
                        🔄 Reset
                      </button>
                    </div>
                  </div>
                </div>

                {/* URL inputs */}
                <div className="mt-4 space-y-3">
                  {urls.map((u, idx) => (
                    <div key={idx} className="flex gap-2 items-start">
                      <input
                        value={u}
                        onChange={(e) => updateUrl(idx, e.target.value)}
                        placeholder={`https://example.com/article-${idx + 1}`}
                        className="flex-1 rounded-lg border p-3 bg-white dark:bg-slate-700"
                      />
                      <div className="flex flex-col gap-2">
                        <button
                          onClick={() => removeUrlField(idx)}
                          disabled={urls.length === 1}
                          className="px-3 py-2 rounded-lg bg-red-600 text-white disabled:opacity-50"
                        >
                          ✕
                        </button>
                        {idx === urls.length - 1 && (
                          <button onClick={addUrlField} className="px-3 py-2 rounded-lg border">
                            ➕
                          </button>
                        )}
                      </div>
                    </div>
                  ))}
                </div>

                {/* Progress / Stages */}
                <div className="mt-6">
                  <div className="flex items-center justify-between mb-2">
                    <div className="text-sm font-medium">Processing Progress</div>
                    <div className="text-xs text-slate-500">{progressPct}%</div>
                  </div>

                  <div className="w-full bg-slate-200 dark:bg-slate-700 h-3 rounded-full overflow-hidden">
                    <div
                      className="h-full bg-gradient-to-r from-purple-600 to-blue-600 transition-all"
                      style={{ width: `${progressPct}%` }}
                    />
                  </div>

                  <div className="mt-3 grid grid-cols-2 md:grid-cols-4 gap-3">
                    {STAGES.map((s) => {
                      const done = completedStages[s.key];
                      return (
                        <div key={s.key} className="flex items-center gap-2 p-2 rounded-lg border bg-white dark:bg-slate-800">
                          <div className={`w-8 h-8 flex items-center justify-center rounded-full ${done ? "bg-green-600 text-white" : "bg-slate-200 dark:bg-slate-700 text-slate-500"}`}>
                            {done ? "✓" : s.label[0]}
                          </div>
                          <div className="text-sm">
                            <div className="font-semibold">{s.label}</div>
                            <div className="text-xs text-slate-400">{
                              s.key === "scraping" ? (sessionInfo?.loaded_urls?.length ? `${sessionInfo.loaded_urls.length} sources` : (sessionStatus === "loading" ? "in progress" : "pending")) :
                              s.key === "splitting" ? (sessionInfo?.chunks_count ? `${sessionInfo.chunks_count} chunks` : "pending") :
                              s.key === "embedding" ? (sessionInfo?.docs_count ? `${sessionInfo.docs_count} docs` : "pending") :
                              s.key === "indexing" ? (sessionStatus === "ready" ? "ready" : "pending") : ""
                            }</div>
                          </div>
                        </div>
                      );
                    })}
                  </div>
                </div>

              </div>

              {/* Q/A Panel */}
              <div className="bg-white dark:bg-slate-800 rounded-2xl p-6 shadow">
                <div className="flex items-center justify-between">
                  <h3 className="text-2xl font-semibold">Ask a Research Question</h3>
                  <div className="text-sm text-slate-400">Session: {sessionId ? shorten(sessionId) : "—"}</div>
                </div>

                <div className="mt-4 flex gap-3">
                  <input
                    value={question}
                    onChange={(e) => setQuestion(e.target.value)}
                    onKeyDown={(e) => { if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); askQuestion(); } }}
                    placeholder="e.g., What are the latest developments in X?"
                    className="flex-1 p-3 rounded-lg border bg-white dark:bg-slate-700"
                  />
                  <button
                    onClick={() => askQuestion()}
                    disabled={loading || !sessionId}
                    className="px-5 py-3 rounded-lg bg-gradient-to-r from-green-600 to-emerald-500 text-white font-semibold disabled:opacity-50"
                  >
                    {loading ? "⏳" : "🚀 Ask"}
                  </button>
                </div>

                {error && (
                  <div className="mt-3 text-sm text-red-600">
                    {error}
                  </div>
                )}
              </div>

              {/* Answer Card */}
              {answer && (
                <div className="bg-white dark:bg-slate-800 rounded-2xl p-6 shadow">
                  <div className="flex items-start justify-between gap-4">
                    <div>
                      <div className="inline-block bg-green-600 text-white px-3 py-1 rounded-full text-sm font-semibold mb-2">INTELLIGENCE BRIEFING</div>
                      <h4 className="text-lg font-semibold">Research Query</h4>
                      <div className="text-slate-600 dark:text-slate-300 mt-2 whitespace-pre-wrap">{answer.question}</div>
                    </div>
                    <div className="text-sm text-slate-400">
                      <div>{formatDate(answer.timestamp)}</div>
                      <div className="mt-2 text-xs">Sources used: {answer.sources_used ?? (sessionInfo?.loaded_urls?.length ?? "—")}</div>
                    </div>
                  </div>

                  <div className="mt-4 p-4 rounded-lg bg-slate-50 dark:bg-slate-900 text-slate-800 dark:text-slate-100 leading-relaxed whitespace-pre-wrap">
                    {answer.answer}
                  </div>
                </div>
              )}

              {/* History (merged view - newest first) */}
              <div className="bg-white dark:bg-slate-800 rounded-2xl p-6 shadow">
                <div className="flex items-center justify-between">
                  <h3 className="text-2xl font-semibold">Query History</h3>
                  <div className="flex items-center gap-2">
                    <input
                      value={filterText}
                      onChange={(e) => setFilterText(e.target.value)}
                      placeholder="Search history..."
                      className="px-3 py-2 rounded-lg border bg-white dark:bg-slate-700"
                    />
                    <button onClick={clearLocalHistory} className="px-3 py-2 rounded-lg border">Clear</button>
                  </div>
                </div>

                <div className="mt-4 space-y-3 max-h-72 overflow-auto">
                  {filteredHistory.length === 0 && (
                    <div className="text-slate-500">No history yet.</div>
                  )}

                  {filteredHistory.map((h, idx) => (
                    <HistoryItem
                      key={`${h.question}-${h.timestamp}-${idx}`}
                      item={h}
                      onReAsk={() => handleReAsk(h)}
                    />
                  ))}
                </div>
              </div>

            </section>

            {/* Right Sidebar: System Status & Stats */}
            <aside className="space-y-6">
              <div className="bg-white dark:bg-slate-800 rounded-2xl p-6 shadow sticky top-6">
                <h4 className="text-xl font-semibold mb-3">System Status</h4>

                <div className={`text-center rounded-md py-2 mb-4 ${sessionStatus === "ready" ? "bg-green-50 text-green-700" : sessionStatus === "loading" ? "bg-blue-50 text-blue-700" : "bg-yellow-50 text-yellow-700"}`}>
                  {sessionStatus === "ready" ? "✅ Documents Loaded" : sessionStatus === "loading" ? "⏳ Processing..." : "⚪ Idle"}
                </div>

                <div className="grid grid-cols-2 gap-3">
                  <StatCard title="Sources" value={sessionInfo?.loaded_urls?.length ?? (sessionId ? "—" : "0")} />
                  <StatCard title="Chunks" value={sessionInfo?.chunks_count ?? "—"} />
                  <StatCard title="Docs" value={sessionInfo?.docs_count ?? "—"} />
                  <StatCard title="Questions" value={localHistory.length} />
                </div>

                <div className="mt-4">
                  <button onClick={() => fetchSessionInfo()} className="w-full px-3 py-2 rounded-lg border">Refresh Info</button>
                </div>
              </div>

              <div className="bg-white dark:bg-slate-800 rounded-2xl p-6 shadow">
                <h4 className="text-lg font-semibold mb-2">About</h4>
                <p className="text-sm text-slate-500">RAG + vector store pipeline: scrape → split → embed → index → retrieve → synthesize. Use quality sources for best results.</p>
              </div>
            </aside>
          </div>

          {/* Footer */}
          <div className="mt-10 text-center text-sm text-slate-400">
            Built with FastAPI & React • Keep your API endpoint secure in production.
          </div>
        </main>

        {/* Toast */}
        {toast && (
          <div className={`fixed right-6 bottom-6 z-50 px-4 py-3 rounded-lg shadow-lg ${toast.type === "error" ? "bg-red-600 text-white" : "bg-slate-800 text-white"}`}>
            {toast.msg}
          </div>
        )}
      </div>
    </div>
  );
}

/* ---------- Helper Subcomponents ---------- */

function StatCard({ title, value }) {
  return (
    <div className="bg-slate-50 dark:bg-slate-900 rounded-lg p-3 text-center border">
      <div className="text-2xl font-bold">{value}</div>
      <div className="text-xs text-slate-500 mt-1">{title}</div>
    </div>
  );
}

function HistoryItem({ item, onReAsk }) {
  const [open, setOpen] = useState(false);
  return (
    <div className="border rounded-lg p-3 bg-white dark:bg-slate-800">
      <div className="flex items-start justify-between gap-3">
        <div className="flex-1">
          <div className="text-sm font-semibold">{item.question}</div>
          <div className="text-xs text-slate-400 mt-1">{formatDate(item.timestamp)}</div>
          {open && <div className="mt-3 text-slate-700 dark:text-slate-200 whitespace-pre-wrap">{item.answer}</div>}
        </div>

        <div className="flex flex-col gap-2">
          <button onClick={() => setOpen((o) => !o)} className="px-3 py-1 rounded border text-sm">{open ? "Hide" : "View"}</button>
          <button onClick={onReAsk} className="px-3 py-1 rounded bg-green-600 text-white text-sm">Re-Ask</button>
        </div>
      </div>
    </div>
  );
}
