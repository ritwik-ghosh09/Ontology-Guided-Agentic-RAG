// DTA RAG Frontend — WebSocket client + DOM logic
(function () {
    "use strict";

    const WS_URL = `ws://${location.host}/ws/`;
    let ws = null;
    let sessionId = crypto.randomUUID();

    // DOM elements
    const chatForm = document.getElementById("chat-form");
    const chatInput = document.getElementById("chat-input");
    const chatMessages = document.getElementById("chat-messages");
    const todoList = document.getElementById("todo-list");
    const reflectionSection = document.getElementById("reflection-section");
    const reflectionList = document.getElementById("reflection-list");
    const configBtn = document.getElementById("config-btn");
    const configModal = document.getElementById("config-modal");
    const cfgCancel = document.getElementById("cfg-cancel");
    const cfgSave = document.getElementById("cfg-save");

    // ── WebSocket ─────────────────────────────────────────────────────

    function connect() {
        ws = new WebSocket(WS_URL + sessionId);

        ws.onopen = () => console.log("WS connected");

        ws.onmessage = (event) => {
            const msg = JSON.parse(event.data);
            handleMessage(msg);
        };

        ws.onclose = () => {
            console.log("WS closed, reconnecting in 2s...");
            setTimeout(connect, 2000);
        };

        ws.onerror = (err) => console.error("WS error:", err);
    }

    function sendQuery(query) {
        if (ws && ws.readyState === WebSocket.OPEN) {
            ws.send(JSON.stringify({ type: "query", query }));
        }
    }

    // ── Message handlers ──────────────────────────────────────────────

    function handleMessage(msg) {
        switch (msg.type) {
            case "todos_created":
                renderTodos(msg.todos);
                break;
            case "todo_update":
                updateTodo(msg);
                break;
            case "reflection":
                addReflection(msg);
                break;
            case "generation_start":
                addAssistantMessage("");
                break;
            case "generation_token":
                appendToken(msg.token);
                break;
            case "generation_complete":
                setAssistantMessage(msg.response, msg.references);
                break;
            case "error":
                addErrorMessage(msg.message);
                break;
        }
    }

    // ── Todo panel ────────────────────────────────────────────────────

    const STATUS_ICONS = {
        pending: "○",
        in_progress: "⏳",
        completed: "✓",
        failed: "✗",
        retry: "↺",
    };

    const STATUS_COLORS = {
        pending: "text-gray-400",
        in_progress: "text-yellow-400 animate-pulse-slow",
        completed: "text-green-400",
        failed: "text-red-400",
        retry: "text-orange-400",
    };

    function renderTodos(todos) {
        todoList.innerHTML = "";
        todos.forEach((todo) => {
            const el = document.createElement("div");
            el.id = `todo-${todo.id}`;
            el.className = "flex items-start gap-2 p-2 rounded bg-gray-800";
            el.innerHTML = `
                <span class="todo-icon ${STATUS_COLORS[todo.status]} font-mono text-sm">${STATUS_ICONS[todo.status]}</span>
                <div class="flex-1">
                    <p class="text-sm">${escapeHtml(todo.description)}</p>
                    <p class="todo-agent text-xs text-gray-500 mt-0.5">${todo.agent}</p>
                    <p class="todo-summary text-xs text-gray-400 mt-0.5 hidden"></p>
                </div>
            `;
            todoList.appendChild(el);
        });
    }

    function updateTodo(msg) {
        const el = document.getElementById(`todo-${msg.id}`);
        if (!el) return;

        const icon = el.querySelector(".todo-icon");
        const status = msg.status;
        icon.textContent = STATUS_ICONS[status] || "○";
        icon.className = `todo-icon ${STATUS_COLORS[status] || "text-gray-400"} font-mono text-sm`;

        if (msg.result_summary) {
            const summary = el.querySelector(".todo-summary");
            summary.textContent = msg.result_summary;
            summary.classList.remove("hidden");
        }
    }

    // ── Reflections ───────────────────────────────────────────────────

    function addReflection(msg) {
        reflectionSection.classList.remove("hidden");
        const el = document.createElement("div");
        const color = msg.status === "pass" ? "text-green-400"
            : msg.status === "retry" ? "text-orange-400"
            : "text-yellow-400";
        const icon = msg.status === "pass" ? "✓"
            : msg.status === "retry" ? "↺"
            : "⚠";
        el.className = `text-xs flex items-center gap-2 ${color}`;
        el.innerHTML = `<span>${icon}</span><span>Todo ${msg.todo_id}: ${msg.confidence.toFixed(2)}</span>`;
        reflectionList.appendChild(el);
    }

    // ── Chat messages ─────────────────────────────────────────────────

    function addUserMessage(text) {
        const el = document.createElement("div");
        el.className = "flex justify-end";
        el.innerHTML = `<div class="bg-blue-600 rounded-lg px-4 py-2 max-w-[70%]"><p class="text-sm">${escapeHtml(text)}</p></div>`;
        chatMessages.appendChild(el);
        chatMessages.scrollTop = chatMessages.scrollHeight;
    }

    function addAssistantMessage(text) {
        const el = document.createElement("div");
        el.className = "flex justify-start";
        el.id = "assistant-msg-current";
        el.innerHTML = `<div class="bg-gray-700 rounded-lg px-4 py-2 max-w-[80%]"><div class="text-sm whitespace-pre-wrap assistant-text">${text || '<span class="animate-pulse-slow text-gray-400">Generating...</span>'}</div><div class="references hidden mt-3 pt-2 border-t border-gray-600"></div></div>`;
        chatMessages.appendChild(el);
        chatMessages.scrollTop = chatMessages.scrollHeight;
    }

    function appendToken(token) {
        const el = document.querySelector("#assistant-msg-current .assistant-text");
        if (el) {
            // Remove the "Generating..." placeholder
            const placeholder = el.querySelector(".animate-pulse-slow");
            if (placeholder) placeholder.remove();
            el.textContent += token;
            chatMessages.scrollTop = chatMessages.scrollHeight;
        }
    }

    function setAssistantMessage(text, references) {
        const wrapper = document.getElementById("assistant-msg-current");
        if (!wrapper) {
            addAssistantMessage(text);
            return;
        }

        const textEl = wrapper.querySelector(".assistant-text");
        textEl.innerHTML = formatMarkdown(text);

        if (references && references.length > 0) {
            const refEl = wrapper.querySelector(".references");
            refEl.classList.remove("hidden");
            refEl.innerHTML = `<p class="text-xs text-gray-400 font-semibold mb-1">Quellen:</p>` +
                references.map((r, i) => `<p class="text-xs text-blue-300">[${i + 1}] ${escapeHtml(r)}</p>`).join("");
        }

        wrapper.removeAttribute("id");
        chatMessages.scrollTop = chatMessages.scrollHeight;
    }

    function addErrorMessage(text) {
        const el = document.createElement("div");
        el.className = "flex justify-start";
        el.innerHTML = `<div class="bg-red-900/50 border border-red-700 rounded-lg px-4 py-2"><p class="text-sm text-red-300">Fehler: ${escapeHtml(text)}</p></div>`;
        chatMessages.appendChild(el);
        chatMessages.scrollTop = chatMessages.scrollHeight;
    }

    // ── Config modal ──────────────────────────────────────────────────

    configBtn.addEventListener("click", async () => {
        const res = await fetch("/api/config");
        const cfg = await res.json();
        document.getElementById("cfg-model").value = cfg.llm_model;
        document.getElementById("cfg-host").value = cfg.ollama_host;
        document.getElementById("cfg-temp").value = cfg.temperature;
        configModal.classList.remove("hidden");
        configModal.classList.add("flex");
    });

    cfgCancel.addEventListener("click", () => {
        configModal.classList.add("hidden");
        configModal.classList.remove("flex");
    });

    cfgSave.addEventListener("click", async () => {
        await fetch("/api/config", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({
                llm_model: document.getElementById("cfg-model").value,
                ollama_host: document.getElementById("cfg-host").value,
                temperature: parseFloat(document.getElementById("cfg-temp").value),
            }),
        });
        configModal.classList.add("hidden");
        configModal.classList.remove("flex");
    });

    // ── Form submission ───────────────────────────────────────────────

    chatForm.addEventListener("submit", (e) => {
        e.preventDefault();
        const query = chatInput.value.trim();
        if (!query) return;

        addUserMessage(query);
        sendQuery(query);
        chatInput.value = "";

        // Clear todo panel for new query
        todoList.innerHTML = '<p class="text-gray-500 text-sm italic animate-pulse-slow">Processing...</p>';
        reflectionSection.classList.add("hidden");
        reflectionList.innerHTML = "";
    });

    // ── Utilities ─────────────────────────────────────────────────────

    function escapeHtml(str) {
        const div = document.createElement("div");
        div.textContent = str;
        return div.innerHTML;
    }

    function formatMarkdown(text) {
        // Basic markdown: bold, inline code, line breaks
        return escapeHtml(text)
            .replace(/\*\*(.*?)\*\*/g, "<strong>$1</strong>")
            .replace(/`(.*?)`/g, '<code class="bg-gray-600 px-1 rounded text-xs">$1</code>')
            .replace(/\n/g, "<br>");
    }

    // ── Init ──────────────────────────────────────────────────────────

    connect();
})();
