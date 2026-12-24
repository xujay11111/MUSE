/**
 * MUSE Studio — Main Application Logic
 *
 * Paths:
 * - Mock mode: iterative playback / selected mock case playback
 * - Real mode: background run, then import
 * - Saved sessions: browse past multi-round requests and preview each round's final result
 */

(() => {
  'use strict';

  const API_BASE = window.location.origin;

  const state = {
    sessionId: null,
    runId: null,
    isProcessing: false,
    mode: 'mock',
    presentationMode: 'iterative',
    capabilities: {
      mockAvailable: false,
      realAvailable: false,
      realReady: false,
      defaultMode: 'mock',
    },
    turns: [],
    sessionRounds: [],
    currentRoundIndex: 0,
    currentTurnIndex: 0,
    currentViewMode: 'merged',
    activeTab: 'render',
    currentScene: null,
    currentRequirements: [],
    finalGlbUrl: null,
    selectedObjectUid: null,
    mockSuggestion: '',
    mockSuggestionCaseName: '',
    savedSessions: [],
    mockCases: [],
    selectedSessionId: null,
    selectedMockCaseId: null,
    realRunSettings: null,
    realRunDefaults: null,
    realRunOptions: {
      asset_source: ['3d-future', 'unified'],
      create_initial_scene_source: ['llm', 'empty'],
    },
  };

  const defaultRealRunSettings = () => ({
    max_turns: 15,
    base_url: '',
    api_key: '',
    model: '',
    future_assets_path: '',
    asset_source: '3d-future',
    create_initial_scene_source: 'llm',
    request_timeout: 300,
    request_retries: 0,
    feedback_request_retries: 2,
    retry_backoff_sec: 5,
    enable_physics: false,
    disable_physics_optimizer: false,
    enable_long_term_memory: false,
    enable_preference_memory: false,
    enable_scene_graph_memory: false,
    enable_skill_retrieval_from_graph: false,
    physics_models_base_path: '',
    physics_collision_tolerance: 0,
    physics_max_issue_count: 3,
    physics_optimizer_max_steps: 5,
    physics_optimizer_shift_step: 0.2,
    export_final_scene_glb: true,
  });

  const $ = (sel) => document.querySelector(sel);
  const chatMessages = $('#chat-messages');
  const initialChatHtml = chatMessages?.innerHTML || '';
  const chatInput = $('#chat-input');
  const defaultChatPlaceholder = chatInput?.getAttribute('placeholder') || '';
  const sendBtn = $('#send-btn');
  const renderContainer = $('#render-container');
  const renderEmpty = $('#render-empty');
  const renderViewSelector = $('#render-view-selector');
  const turnTimeline = $('#turn-timeline');
  const timelineSlider = $('#timeline-slider');
  const timelineInfo = $('#timeline-info');
  const layoutTurnTimeline = $('#layout-turn-timeline');
  const layoutTimelineSlider = $('#layout-timeline-slider');
  const layoutTimelineInfo = $('#layout-timeline-info');
  const memoryTurnTimeline = $('#memory-turn-timeline');
  const memoryTimelineSlider = $('#memory-timeline-slider');
  const memoryTimelineInfo = $('#memory-timeline-info');
  const floorplanCanvas = $('#floorplan-canvas');
  const canvasTooltip = $('#canvas-tooltip');
  const objectsList = $('#objects-list');
  const objectsEmpty = $('#objects-empty');
  const memoryContent = $('#memory-content');
  const memoryEmpty = $('#memory-empty');
  const modeHint = $('#mode-hint');
  const modeButtons = Array.from(document.querySelectorAll('.mode-chip'));
  const realSettingsBtn = $('#real-settings-btn');
  const libraryTitle = $('#library-title');
  const libraryList = $('#library-list');
  const newSessionBtn = $('#new-session-btn');
  const settingsModalBackdrop = $('#settings-modal-backdrop');
  const settingsCloseBtn = $('#settings-close-btn');
  const settingsSaveBtn = $('#settings-save-btn');
  const settingsResetBtn = $('#settings-reset-btn');
  const realSettingsFields = {
    max_turns: $('#settings-max-turns'),
    base_url: $('#settings-base-url'),
    api_key: $('#settings-api-key'),
    model: $('#settings-model'),
    future_assets_path: $('#settings-future-assets-path'),
    asset_source: $('#settings-asset-source'),
    create_initial_scene_source: $('#settings-create-initial-scene-source'),
    request_timeout: $('#settings-request-timeout'),
    request_retries: $('#settings-request-retries'),
    feedback_request_retries: $('#settings-feedback-request-retries'),
    retry_backoff_sec: $('#settings-retry-backoff-sec'),
    enable_physics: $('#settings-enable-physics'),
    disable_physics_optimizer: $('#settings-disable-physics-optimizer'),
    enable_long_term_memory: $('#settings-enable-long-term-memory'),
    enable_preference_memory: $('#settings-enable-preference-memory'),
    enable_scene_graph_memory: $('#settings-enable-scene-graph-memory'),
    enable_skill_retrieval_from_graph: $('#settings-enable-skill-retrieval-from-graph'),
    physics_models_base_path: $('#settings-physics-models-base-path'),
    physics_collision_tolerance: $('#settings-physics-collision-tolerance'),
    physics_max_issue_count: $('#settings-physics-max-issue-count'),
    physics_optimizer_max_steps: $('#settings-physics-optimizer-max-steps'),
    physics_optimizer_shift_step: $('#settings-physics-optimizer-shift-step'),
    export_final_scene_glb: $('#settings-export-final-scene-glb'),
  };

  let progressEl = null;

  function init() {
    chatInput.addEventListener('input', () => {
      chatInput.style.height = 'auto';
      chatInput.style.height = `${Math.min(chatInput.scrollHeight, 120)}px`;
    });

    chatInput.addEventListener('keydown', (e) => {
      if (
        e.key === 'Tab' &&
        !e.shiftKey &&
        !state.isProcessing &&
        !chatInput.value.trim() &&
        state.mode === 'mock' &&
        state.mockSuggestion
      ) {
        e.preventDefault();
        chatInput.value = state.mockSuggestion;
        chatInput.dispatchEvent(new Event('input'));
        chatInput.focus();
        chatInput.setSelectionRange(chatInput.value.length, chatInput.value.length);
        return;
      }

      if (e.key === 'Enter' && !e.shiftKey) {
        e.preventDefault();
        handleSend();
      }
    });

    sendBtn.addEventListener('click', handleSend);

    modeButtons.forEach((btn) => {
      btn.addEventListener('click', () => {
        if (btn.disabled || state.isProcessing) return;
        selectMode(btn.dataset.mode);
      });
    });

    if (realSettingsBtn) {
      realSettingsBtn.addEventListener('click', () => {
        if (realSettingsBtn.disabled) return;
        openRealSettingsModal();
      });
    }

    if (newSessionBtn) {
      newSessionBtn.addEventListener('click', handleNewSession);
    }

    if (settingsCloseBtn) {
      settingsCloseBtn.addEventListener('click', closeRealSettingsModal);
    }

    if (settingsSaveBtn) {
      settingsSaveBtn.addEventListener('click', saveRealSettingsFromModal);
    }

    if (settingsResetBtn) {
      settingsResetBtn.addEventListener('click', resetRealSettingsToDefaults);
    }

    if (settingsModalBackdrop) {
      settingsModalBackdrop.addEventListener('click', (event) => {
        if (event.target === settingsModalBackdrop) {
          closeRealSettingsModal();
        }
      });
    }

    chatMessages.addEventListener('click', (event) => {
      const button = event.target.closest('[data-round-index]');
      if (!button || state.presentationMode !== 'session-summary') return;
      const index = parseInt(button.dataset.roundIndex, 10);
      if (!Number.isNaN(index)) {
        showSessionRound(index);
      }
    });

    document.querySelectorAll('.preview-tab').forEach((tab) => {
      tab.addEventListener('click', () => switchTab(tab.dataset.tab));
    });

    renderViewSelector.querySelectorAll('.view-mode-btn').forEach((btn) => {
      btn.addEventListener('click', () => switchViewMode(btn.dataset.mode));
    });

    setupTurnScrubber(turnTimeline, timelineSlider);
    setupTurnScrubber(layoutTurnTimeline, layoutTimelineSlider);
    setupTurnScrubber(memoryTurnTimeline, memoryTimelineSlider);

    floorplanCanvas.addEventListener('click', handleFloorplanClick);
    objectsList.addEventListener('click', handleObjectsListClick);

    document.addEventListener('keydown', (event) => {
      if (event.key === 'Escape' && settingsModalBackdrop?.style.display !== 'none') {
        closeRealSettingsModal();
      }
    });

    FloorPlanRenderer.setupHover(floorplanCanvas, canvasTooltip);
    window.addEventListener('resize', resizeCanvas);
    resizeCanvas();

    loadCapabilities();
    refreshLibraryData();
    refreshMockSuggestion();
    updateChatInputPlaceholder();
    syncRealSettingsControls();
  }

  function getTurnControls() {
    return [
      { root: turnTimeline, slider: timelineSlider, info: timelineInfo },
      { root: layoutTurnTimeline, slider: layoutTimelineSlider, info: layoutTimelineInfo },
      { root: memoryTurnTimeline, slider: memoryTimelineSlider, info: memoryTimelineInfo },
    ].filter((control) => control.root && control.slider && control.info);
  }

  function setupTurnScrubber(root, slider) {
    if (!root || !slider) return;
    slider.addEventListener('input', () => {
      const nextIndex = parseInt(slider.value, 10);
      if (!Number.isNaN(nextIndex)) {
        displayTurn(nextIndex);
      }
    });
    root.querySelectorAll('[data-turn-step]').forEach((button) => {
      button.addEventListener('click', () => {
        const delta = parseInt(button.dataset.turnStep, 10);
        if (!Number.isNaN(delta)) {
          stepTurn(delta);
        }
      });
    });
  }

  function stepTurn(delta) {
    if (state.presentationMode === 'session-summary' || state.turns.length === 0) return;
    const nextIndex = Math.max(0, Math.min(state.turns.length - 1, state.currentTurnIndex + delta));
    if (nextIndex !== state.currentTurnIndex) {
      displayTurn(nextIndex);
    }
  }

  function syncTurnScrubbers() {
    const showIterativeTurns = state.presentationMode !== 'session-summary' && state.turns.length > 0;
    const currentLabel = showIterativeTurns ? state.currentTurnIndex + 1 : 0;
    const totalLabel = showIterativeTurns ? state.turns.length : 0;

    getTurnControls().forEach(({ root, slider, info }) => {
      root.style.display = showIterativeTurns ? '' : 'none';
      slider.max = Math.max(state.turns.length - 1, 0);
      slider.value = showIterativeTurns ? String(state.currentTurnIndex) : '0';
      info.textContent = `Turn ${currentLabel} / ${totalLabel}`;

      root.querySelectorAll('[data-turn-step]').forEach((button) => {
        const delta = parseInt(button.dataset.turnStep, 10);
        if (Number.isNaN(delta)) return;
        if (!showIterativeTurns) {
          button.disabled = true;
        } else if (delta < 0) {
          button.disabled = state.currentTurnIndex <= 0;
        } else {
          button.disabled = state.currentTurnIndex >= state.turns.length - 1;
        }
      });
    });
  }

  async function loadCapabilities() {
    try {
      const response = await fetch(`${API_BASE}/api/config`);
      if (!response.ok) throw new Error(`Failed to load config: ${response.status}`);
      const config = await response.json();
      state.capabilities = {
        mockAvailable: !!config.mock_available,
        realAvailable: !!config.real_available,
        realReady: !!config.real_ready,
        defaultMode: config.default_mode || 'mock',
      };
      applyRealRunConfig(config.real_run_config);
      let preferredMode = state.capabilities.defaultMode === 'real' ? 'real' : 'mock';
      if (preferredMode === 'mock' && !state.capabilities.mockAvailable && state.capabilities.realAvailable) {
        preferredMode = 'real';
      }
      if (preferredMode === 'real' && !state.capabilities.realAvailable && state.capabilities.mockAvailable) {
        preferredMode = 'mock';
      }
      selectMode(preferredMode, { silent: true });
    } catch (_err) {
      state.capabilities = {
        mockAvailable: true,
        realAvailable: false,
        realReady: false,
        defaultMode: 'mock',
      };
      applyRealRunConfig(null);
      selectMode('mock', { silent: true });
    }
  }

  async function refreshLibraryData() {
    await Promise.all([refreshSavedSessions(), refreshMockCases()]);
    renderLibraryList();
  }

  async function refreshSavedSessions() {
    try {
      const response = await fetch(`${API_BASE}/api/sessions`);
      if (!response.ok) return;
      state.savedSessions = await response.json();
      renderLibraryList();
    } catch (_err) {
      state.savedSessions = [];
      renderLibraryList();
    }
  }

  async function refreshMockCases() {
    try {
      const response = await fetch(`${API_BASE}/api/mock/cases`);
      if (!response.ok) return;
      state.mockCases = await response.json();
      renderLibraryList();
    } catch (_err) {
      state.mockCases = [];
      renderLibraryList();
    }
  }

  async function refreshMockSuggestion() {
    if (!state.capabilities.mockAvailable && state.capabilities.realAvailable) {
      state.mockSuggestion = '';
      state.mockSuggestionCaseName = '';
      updateChatInputPlaceholder();
      return;
    }

    try {
      const params = new URLSearchParams();
      if (state.mode === 'mock' && state.sessionId) {
        params.set('session_id', state.sessionId);
      }
      const suffix = params.toString() ? `?${params.toString()}` : '';
      const response = await fetch(`${API_BASE}/api/mock/suggestion${suffix}`);
      if (!response.ok) return;
      const data = await response.json();
      state.mockSuggestion = data.available ? (data.prompt || '') : '';
      state.mockSuggestionCaseName = data.case_name || '';
      updateChatInputPlaceholder();
    } catch (_err) {
      state.mockSuggestion = '';
      state.mockSuggestionCaseName = '';
      updateChatInputPlaceholder();
    }
  }

  function applyRealRunConfig(realRunConfig) {
    const fallback = defaultRealRunSettings();
    const defaults = {
      ...fallback,
      ...(realRunConfig?.defaults || {}),
      max_turns: realRunConfig?.max_turns_default || fallback.max_turns,
    };
    state.realRunDefaults = defaults;
    state.realRunSettings = state.realRunSettings
      ? { ...defaults, ...state.realRunSettings }
      : { ...defaults };
    state.realRunOptions = {
      asset_source: realRunConfig?.options?.asset_source || ['3d-future', 'unified'],
      create_initial_scene_source: realRunConfig?.options?.create_initial_scene_source || ['llm', 'empty'],
    };
    syncRealSettingsControls();
    updateRealSettingsButton();
  }

  function syncRealSettingsControls() {
    populateRealSettingsSelect(realSettingsFields.asset_source, state.realRunOptions.asset_source, state.realRunSettings?.asset_source);
    populateRealSettingsSelect(
      realSettingsFields.create_initial_scene_source,
      state.realRunOptions.create_initial_scene_source,
      state.realRunSettings?.create_initial_scene_source,
    );
    if (settingsModalBackdrop && settingsModalBackdrop.style.display !== 'none') {
      fillRealSettingsForm();
    }
  }

  function populateRealSettingsSelect(selectEl, options, currentValue) {
    if (!selectEl) return;
    const values = Array.isArray(options) && options.length ? options : [''];
    selectEl.innerHTML = values.map((value) => `<option value="${escapeHtml(value)}">${escapeHtml(value)}</option>`).join('');
    if (currentValue != null && values.includes(currentValue)) {
      selectEl.value = currentValue;
    } else {
      selectEl.value = values[0];
    }
  }

  function openRealSettingsModal() {
    if (!settingsModalBackdrop) return;
    if (!state.realRunSettings) {
      applyRealRunConfig(null);
    }
    fillRealSettingsForm();
    settingsModalBackdrop.style.display = 'flex';
  }

  function closeRealSettingsModal() {
    if (!settingsModalBackdrop) return;
    settingsModalBackdrop.style.display = 'none';
  }

  function fillRealSettingsForm() {
    if (!state.realRunSettings) return;
    const settings = state.realRunSettings;
    Object.entries(realSettingsFields).forEach(([key, field]) => {
      if (!field || settings[key] === undefined) return;
      if (field.type === 'checkbox') {
        field.checked = !!settings[key];
      } else {
        field.value = settings[key];
      }
    });
  }

  function saveRealSettingsFromModal() {
    state.realRunSettings = readRealSettingsForm();
    updateRealSettingsButton();
    closeRealSettingsModal();
    if (state.mode === 'real') {
      updateChatInputPlaceholder();
    }
  }

  function resetRealSettingsToDefaults() {
    state.realRunSettings = { ...(state.realRunDefaults || defaultRealRunSettings()) };
    updateRealSettingsButton();
    fillRealSettingsForm();
  }

  function readRealSettingsForm() {
    const defaults = state.realRunDefaults || defaultRealRunSettings();
    const settings = { ...defaults };
    Object.entries(realSettingsFields).forEach(([key, field]) => {
      if (!field) return;
      if (field.type === 'checkbox') {
        settings[key] = !!field.checked;
        return;
      }
      if (field.type === 'number') {
        settings[key] = parseNumericInput(field.value, defaults[key]);
        return;
      }
      settings[key] = field.value.trim();
    });
    settings.max_turns = Math.max(1, Math.round(Number(settings.max_turns) || defaults.max_turns || 15));
    return settings;
  }

  function parseNumericInput(rawValue, fallbackValue) {
    const value = String(rawValue ?? '').trim();
    if (value === '') return fallbackValue;
    const parsed = Number(value);
    return Number.isFinite(parsed) ? parsed : fallbackValue;
  }

  function buildRealRunPayload(prompt, extra = {}) {
    const settings = { ...(state.realRunSettings || state.realRunDefaults || defaultRealRunSettings()) };
    return {
      ...extra,
      prompt,
      max_turns: Math.max(1, Math.round(Number(settings.max_turns) || 15)),
      settings: {
        base_url: settings.base_url,
        api_key: settings.api_key,
        model: settings.model,
        future_assets_path: settings.future_assets_path,
        asset_source: settings.asset_source,
        create_initial_scene_source: settings.create_initial_scene_source,
        request_timeout: settings.request_timeout,
        request_retries: settings.request_retries,
        feedback_request_retries: settings.feedback_request_retries,
        retry_backoff_sec: settings.retry_backoff_sec,
        enable_physics: settings.enable_physics,
        disable_physics_optimizer: settings.disable_physics_optimizer,
        enable_long_term_memory: settings.enable_long_term_memory,
        enable_preference_memory: settings.enable_preference_memory,
        enable_scene_graph_memory: settings.enable_scene_graph_memory,
        enable_skill_retrieval_from_graph: settings.enable_skill_retrieval_from_graph,
        physics_models_base_path: settings.physics_models_base_path,
        physics_collision_tolerance: settings.physics_collision_tolerance,
        physics_max_issue_count: settings.physics_max_issue_count,
        physics_optimizer_max_steps: settings.physics_optimizer_max_steps,
        physics_optimizer_shift_step: settings.physics_optimizer_shift_step,
        export_final_scene_glb: settings.export_final_scene_glb,
      },
    };
  }

  function updateRealSettingsButton() {
    if (!realSettingsBtn) return;
    const settings = state.realRunSettings || state.realRunDefaults || defaultRealRunSettings();
    const modelLabel = settings.model || 'model?';
    realSettingsBtn.textContent = 'Run Settings';
    realSettingsBtn.title = [
      `model=${modelLabel}`,
      `max_turns=${settings.max_turns}`,
      `physics=${settings.enable_physics ? 'on' : 'off'}`,
      `ltm=${settings.enable_long_term_memory ? 'on' : 'off'}`,
      `asset_source=${settings.asset_source}`,
    ].join(' | ');
  }

  function selectMode(mode, options = {}) {
    const silent = !!options.silent;
    const canUseMock = state.capabilities.mockAvailable;
    const canUseReal = state.capabilities.realAvailable;

    if (mode === 'real' && !canUseReal) return;
    if (mode === 'mock' && !canUseMock) return;

    state.mode = mode;
    modeButtons.forEach((btn) => {
      const active = btn.dataset.mode === mode;
      btn.classList.toggle('active', active);
      if (btn.dataset.mode === 'mock') {
        btn.disabled = !state.capabilities.mockAvailable || state.isProcessing;
      } else {
        btn.disabled = !state.capabilities.realAvailable || state.isProcessing;
      }
    });
    if (realSettingsBtn) {
      realSettingsBtn.style.display = mode === 'real' ? 'inline-flex' : 'none';
      realSettingsBtn.disabled = state.isProcessing || !state.capabilities.realAvailable;
    }

    if (modeHint) {
      modeHint.textContent = mode === 'real'
        ? (state.capabilities.realReady
          ? 'Live background run mode active. Configure parameters in Run Settings before submitting.'
          : 'Live background run mode active, but the server may be missing full model configuration.')
        : 'Offline case mode active. Select a case below to load Stage 1, then send follow-up edits.';
    }

    if (mode !== 'real') {
      closeRealSettingsModal();
    }
    renderLibraryList();
    updateChatInputPlaceholder();
    if (!silent) {
      refreshMockSuggestion();
    }
  }

  function updateChatInputPlaceholder() {
    if (!chatInput) return;
    if (state.mode === 'real') {
      const maxTurns = state.realRunSettings?.max_turns || state.realRunDefaults?.max_turns || 15;
      chatInput.placeholder = 'Enter a scene prompt — results will import automatically when the background run finishes...';
      chatInput.title = `Real mode submits a background run and imports results on completion (max_turns=${maxTurns})`;
      return;
    }
    chatInput.placeholder = state.mockSuggestion || defaultChatPlaceholder;
    if (state.mockSuggestion) {
      const suffix = state.mockSuggestionCaseName ? ` (${state.mockSuggestionCaseName})` : '';
      chatInput.title = `Suggested replay prompt${suffix} — press Tab to accept`;
    } else {
      chatInput.title = '';
    }
  }

  function renderLibraryList() {
    if (!libraryList) return;
    if (libraryTitle) {
      libraryTitle.textContent = state.mode === 'real' ? 'Sessions' : 'Offline Cases';
    }

    if (state.mode === 'real') {
      renderSessionList();
    } else {
      renderMockCaseList();
    }
  }

  function renderSessionList() {
    const sessions = state.savedSessions.filter((session) => session.source === 'real');
    if (!sessions.length) {
      libraryList.innerHTML = '<div class="library-empty">No saved live run sessions yet.</div>';
      return;
    }

    libraryList.innerHTML = sessions.map((session) => `
      <div class="library-item ${session.id === state.selectedSessionId ? 'active' : ''}" data-session-id="${escapeHtml(session.id)}">
        <div class="library-item-title">Session ${escapeHtml(session.id)}</div>
        <div class="library-item-meta">${escapeHtml(session.source || 'unknown')} · ${session.rounds || 0} rounds</div>
        <div class="library-item-desc">${escapeHtml(session.last_prompt || 'No recent prompt')}</div>
      </div>
    `).join('');

    libraryList.querySelectorAll('[data-session-id]').forEach((item) => {
      item.addEventListener('click', () => openSavedSession(item.dataset.sessionId));
    });
  }

  function renderMockCaseList() {
    if (!state.mockCases.length) {
      libraryList.innerHTML = '<div class="library-empty">No offline replay cases available.</div>';
      return;
    }

    libraryList.innerHTML = state.mockCases.map((item) => `
      <div class="library-item ${item.id === state.selectedMockCaseId ? 'active' : ''}" data-case-id="${escapeHtml(item.id)}">
        <div class="library-item-title">${escapeHtml(item.name || item.id)}</div>
        <div class="library-item-meta">${item.turn_count || 0} turns</div>
        <div class="library-item-desc">${escapeHtml(item.prompt || 'No prompt')}</div>
      </div>
    `).join('');

    libraryList.querySelectorAll('[data-case-id]').forEach((item) => {
      item.addEventListener('click', () => openMockCase(item.dataset.caseId));
    });
  }

  function handleNewSession() {
    state.sessionId = null;
    state.selectedSessionId = null;
    state.selectedMockCaseId = null;
    state.presentationMode = 'iterative';
    state.sessionRounds = [];
    resetPreviewState();
    chatMessages.innerHTML = initialChatHtml;
    renderLibraryList();
    refreshMockSuggestion();
    updateChatInputPlaceholder();
  }

  async function openSavedSession(sessionId) {
    try {
      const response = await fetch(`${API_BASE}/api/sessions/${sessionId}`);
      const session = await parseJsonResponse(response);
      state.selectedSessionId = session.id;
      state.selectedMockCaseId = null;
      state.sessionId = session.id;
      state.sessionRounds = session.rounds || [];
      state.presentationMode = 'session-summary';

      if (session.source === 'real' && state.capabilities.realAvailable) {
        selectMode('real', { silent: true });
      } else if (session.source === 'mock' && state.capabilities.mockAvailable) {
        selectMode('mock', { silent: true });
      }

      renderSessionChat(session);
      showSessionRound(Math.max(state.sessionRounds.length - 1, 0));
      renderLibraryList();
    } catch (err) {
      addSystemHtml(`❌ Failed to open session: ${escapeHtml(err.message)}`);
    }
  }

  async function openMockCase(caseId) {
    try {
      const response = await fetch(`${API_BASE}/api/mock/cases/${caseId}/load`, {
        method: 'POST',
      });
      const mockCase = await parseJsonResponse(response);
      state.selectedMockCaseId = caseId;
      state.selectedSessionId = null;
      state.sessionId = mockCase.id;
      state.presentationMode = 'iterative';
      state.sessionRounds = [];
      if (state.capabilities.mockAvailable) {
        selectMode('mock', { silent: true });
      }

      chatMessages.innerHTML = '';
      addMessage('user', mockCase.latest_round?.prompt || 'Mock case');
      addSystemHtml(`
        Loaded offline case: <strong>${escapeHtml(mockCase.latest_round?.case_name || mockCase.id)}</strong><br>
        <small style="color:var(--text-muted)">Showing Stage 1 results. Enter a follow-up instruction below (press Tab to accept the suggested next step).</small>
      `);

      applyIterativeTurns(mockCase.turns || [], mockCase.final_glb || null, mockCase.requirements || []);
      if (mockCase.final_feedback && state.turns.length > 0) {
        const finalTurn = state.turns[state.turns.length - 1];
        finalTurn.feedback = mockCase.final_feedback;
        finalTurn.memoryAfter = mockCase.final_memory || finalTurn.memoryAfter;
        finalTurn.scene = mockCase.current_scene || finalTurn.scene;
      }
      state.currentScene = mockCase.current_scene || state.currentScene;
      updateFloorPlan(state.currentScene);
      updateObjectsList(state.currentScene);
      renderMemoryPanelFromState();
      if (mockCase.final_glb) {
        show3DTab();
      } else {
        hide3DTab();
      }
      refreshMockSuggestion();
      renderLibraryList();
    } catch (err) {
      addSystemHtml(`❌ Failed to open offline case: ${escapeHtml(err.message)}`);
    }
  }

  function renderSessionChat(session) {
    chatMessages.innerHTML = '';
    if (!session.rounds || session.rounds.length === 0) {
      addSystemHtml('This session has no completed rounds yet.');
      return;
    }

    session.rounds.forEach((round, index) => {
      addMessage('user', round.prompt || `Round ${index + 1}`);
      addSystemHtml(buildSessionRoundHtml(round, index));
    });
  }

  function buildSessionRoundHtml(round, index) {
    const statusIcon = round.status === 'completed' ? '✅' : '⚠️';
    const statusLabel = round.status === 'completed' ? 'Completed' : (round.status || 'Unknown');
    let html = `${statusIcon} Round ${index + 1} · ${statusLabel}`;
    html += `<br><small style="color:var(--text-muted)">${round.turn_count || 0} turns</small>`;
    if (round.stop_reason) {
      html += `<br><small style="color:var(--text-muted)">${escapeHtml(round.stop_reason)}</small>`;
    }
    html += `<div style="margin-top:10px;"><button class="inline-round-btn" data-round-index="${index}">Inspect Round Result</button></div>`;
    return html;
  }

  function showSessionRound(index) {
    if (!state.sessionRounds.length || index < 0 || index >= state.sessionRounds.length) return;
    state.currentRoundIndex = index;
    const round = state.sessionRounds[index];
    state.currentScene = round.final_scene || {};
    state.finalGlbUrl = round.final_glb || null;
    state.currentRequirements = normalizeRequirements(round.requirements);

    renderViewSelector.style.display = 'flex';
    showRenderImage(round.final_render?.[state.currentViewMode] || round.final_render?.merged || round.final_render?.top || round.final_render?.diag);

    if (round.final_glb) {
      show3DTab();
    } else {
      hide3DTab();
    }

    updateFloorPlan(state.currentScene);
    updateObjectsList(state.currentScene);
    renderMemoryPanelFromState();
    renderLibraryList();
  }

  function handleSend() {
    const text = chatInput.value.trim();
    if (!text || state.isProcessing) return;

    addMessage('user', text);
    chatInput.value = '';
    chatInput.style.height = 'auto';
    updateChatInputPlaceholder();

    if (state.sessionId) {
      startEdit(text);
    } else {
      startCreate(text);
    }
  }

  function addMessage(role, content) {
    const div = document.createElement('div');
    div.className = `message ${role}`;
    const time = new Date().toLocaleTimeString('en-US', { hour: '2-digit', minute: '2-digit', hour12: false });
    div.innerHTML = `
      <div class="message-bubble">${escapeHtml(content)}</div>
      <div class="message-time">${time}</div>
    `;
    chatMessages.appendChild(div);
    scrollChatBottom();
    return div;
  }

  function addSystemHtml(html) {
    const div = document.createElement('div');
    div.className = 'message system';
    div.innerHTML = `<div class="message-bubble">${html}</div>`;
    chatMessages.appendChild(div);
    scrollChatBottom();
    return div;
  }

  function showProgress(text, turnIndex, totalTurns) {
    if (progressEl) {
      const label = progressEl.querySelector('.progress-label');
      const bar = progressEl.querySelector('.progress-bar-fill');
      if (label) label.textContent = text;
      if (bar && totalTurns > 0) {
        bar.style.width = `${Math.round(((turnIndex + 1) / totalTurns) * 100)}%`;
      } else if (bar) {
        bar.style.width = '20%';
      }
      return;
    }

    progressEl = document.createElement('div');
    progressEl.className = 'message system';
    const pct = totalTurns > 0 ? Math.round(((turnIndex + 1) / totalTurns) * 100) : 20;
    progressEl.innerHTML = `
      <div class="progress-indicator">
        <div class="progress-spinner"></div>
        <div style="flex:1">
          <div class="progress-label">${escapeHtml(text)}</div>
          <div class="progress-bar-container" style="margin-top:6px;">
            <div class="progress-bar-fill" style="width:${pct}%"></div>
          </div>
        </div>
      </div>
    `;
    chatMessages.appendChild(progressEl);
    scrollChatBottom();
  }

  function hideProgress() {
    if (progressEl) {
      progressEl.remove();
      progressEl = null;
    }
  }

  function scrollChatBottom() {
    chatMessages.scrollTop = chatMessages.scrollHeight;
  }

  function normalizeRequirements(requirements) {
    return Array.isArray(requirements) ? requirements.filter(Boolean) : [];
  }

  function getRequirementLookup(requirements) {
    const lookup = new Map();
    normalizeRequirements(requirements).forEach((item) => {
      const id = String(item.id || '').trim();
      if (id) lookup.set(id, item);
    });
    return lookup;
  }

  function getActiveRound() {
    if (state.presentationMode !== 'session-summary') return null;
    return state.sessionRounds[state.currentRoundIndex] || null;
  }

  function getDisplayedRequirements() {
    const round = getActiveRound();
    if (round) {
      return normalizeRequirements(round.requirements);
    }
    return normalizeRequirements(state.currentRequirements);
  }

  function getDisplayedFeedback() {
    const round = getActiveRound();
    if (round) {
      return round.final_feedback || {};
    }
    if (!state.turns.length) return {};
    return state.turns[state.currentTurnIndex]?.feedback || {};
  }

  function getDisplayedMemory() {
    const round = getActiveRound();
    if (round) {
      return round.final_memory || {};
    }
    if (!state.turns.length) return {};
    const turn = state.turns[state.currentTurnIndex] || {};
    return turn.memoryAfter || turn.memoryBefore || {};
  }

  function summarizeIssueSource(issue) {
    const requirementId = String(issue?.requirement_id || '').trim();
    if (requirementId) {
      return requirementId;
    }
    const category = String(issue?.category || '').trim();
    return category || 'issue';
  }

  function severityClass(severity) {
    const value = String(severity || '').toLowerCase();
    if (value === 'high') return 'is-high';
    if (value === 'low') return 'is-low';
    return 'is-medium';
  }

  function resultClass(result) {
    const value = String(result || '').toLowerCase();
    if (value === 'failed') return 'is-failed';
    if (value === 'partial') return 'is-partial';
    return 'is-success';
  }

  function renderMemoryPanelFromState() {
    renderMemoryPanel(getDisplayedMemory(), getDisplayedFeedback(), getDisplayedRequirements());
    syncTurnScrubbers();
  }

  function renderMemoryPanel(memory, feedback, requirements) {
    if (!memoryContent || !memoryEmpty) return;

    const completedIds = Array.isArray(memory?.completed_requirement_ids) ? memory.completed_requirement_ids : [];
    const pendingIds = Array.isArray(memory?.pending_requirement_ids) ? memory.pending_requirement_ids : [];
    const totalRequirements = completedIds.length + pendingIds.length;
    const focusRequirementId = String(memory?.current_focus_requirement_id || '').trim();
    const activeIssues = Array.isArray(memory?.active_issues) && memory.active_issues.length
      ? memory.active_issues
      : (Array.isArray(feedback?.issues) ? feedback.issues : []);
    const recentActions = Array.isArray(memory?.recent_actions) ? memory.recent_actions.slice(-3).reverse() : [];
    const sceneSummary = Array.isArray(memory?.scene_summary?.summary) ? memory.scene_summary.summary.slice(0, 3) : [];
    const lookup = getRequirementLookup(requirements);
    const focusRequirement = lookup.get(focusRequirementId);

    const hasContent = totalRequirements > 0 || focusRequirementId || activeIssues.length > 0 || recentActions.length > 0;
    if (!hasContent) {
      memoryContent.innerHTML = '';
      memoryEmpty.style.display = 'flex';
      return;
    }

    memoryEmpty.style.display = 'none';

    const completedSet = new Set(completedIds);
    const progressPct = totalRequirements > 0 ? Math.round((completedIds.length / totalRequirements) * 100) : 0;
    const requirementItems = normalizeRequirements(requirements);
    const issueItems = activeIssues.slice(0, 3);

    const requirementsHtml = requirementItems.length
      ? requirementItems.map((requirement) => {
        const requirementId = String(requirement.id || '').trim();
        let statusClass = 'is-pending';
        let statusLabel = 'Pending';
        if (completedSet.has(requirementId)) {
          statusClass = 'is-done';
          statusLabel = 'Done';
        } else if (requirementId && requirementId === focusRequirementId) {
          statusClass = 'is-focus';
          statusLabel = 'In Focus';
        }
        return `
          <div class="memory-requirement-chip ${statusClass}">
            <div class="memory-chip-main">
              <div class="memory-chip-label">${escapeHtml(requirement.text || requirementId || 'Unnamed requirement')}</div>
              <div class="memory-chip-meta">${escapeHtml(requirement.type || 'requirement')} · ${escapeHtml(requirementId || 'untracked')}</div>
            </div>
            <span class="memory-count-badge ${statusClass}">${escapeHtml(statusLabel)}</span>
          </div>
        `;
      }).join('')
      : `
        <div class="memory-muted-copy">
          ${completedIds.length} completed, ${pendingIds.length} pending.
        </div>
      `;

    const issuesHtml = issueItems.length
      ? issueItems.map((issue) => `
        <div class="memory-issue-item">
          <div class="memory-issue-top">
            <span class="memory-severity ${severityClass(issue.severity)}">${escapeHtml((issue.severity || 'medium').toUpperCase())}</span>
            <span class="memory-issue-badge">${escapeHtml(summarizeIssueSource(issue))}</span>
          </div>
          <div class="memory-issue-text">${escapeHtml(issue.message || issue.reason || 'No issue details available')}</div>
          ${issue.repair_hint ? `<div class="memory-action-note">Hint: ${escapeHtml(issue.repair_hint)}</div>` : ''}
        </div>
      `).join('')
      : `
        <div class="memory-muted-copy">
          No blocking issues detected in the current turn.
        </div>
      `;

    const actionsHtml = recentActions.length
      ? recentActions.map((action) => {
        const changedCount = Array.isArray(action.changed_ids) ? action.changed_ids.length : 0;
        const toolNames = Array.isArray(action.tool_names) ? action.tool_names.filter(Boolean) : [];
        return `
          <div class="memory-action-item">
            <div class="memory-action-top">
              <span class="memory-result-badge ${resultClass(action.result)}">${escapeHtml((action.result || 'success').toUpperCase())}</span>
              <span class="memory-issue-badge">Turn ${escapeHtml(String(action.turn_index ?? ''))}</span>
            </div>
            <div class="memory-action-text">${escapeHtml(action.action || 'No action recorded')}</div>
            <div class="memory-action-meta">
              ${escapeHtml(toolNames.length ? toolNames.join(', ') : 'No tool calls')} · ${changedCount} object change${changedCount === 1 ? '' : 's'}
            </div>
          </div>
        `;
      }).join('')
      : `
        <div class="memory-muted-copy">
          No recent actions recorded for this turn yet.
        </div>
      `;

    memoryContent.innerHTML = `
      <div class="memory-grid">
        <section class="memory-card">
          <div class="memory-card-title">Current Target</div>
          <div class="memory-focus-line">
            <span class="memory-focus-badge">${escapeHtml(focusRequirementId || 'No Focus')}</span>
          </div>
          <div class="memory-focus-text">${escapeHtml(focusRequirement?.text || 'No active focus requirement')}</div>
          <div class="memory-focus-subtext">${escapeHtml(focusRequirement?.type || 'requirement')} · Turn ${escapeHtml(String(memory?.turn_index ?? 0))}</div>
        </section>
        <section class="memory-card">
          <div class="memory-card-title">Progress</div>
          <div class="memory-progress-line">
            <div class="memory-progress-value">${escapeHtml(String(progressPct))}%</div>
            <div class="memory-progress-subtext">${escapeHtml(String(completedIds.length))} / ${escapeHtml(String(totalRequirements || completedIds.length + pendingIds.length))} requirements done</div>
          </div>
          <div class="memory-progress-track">
            <div class="memory-progress-fill" style="width:${progressPct}%"></div>
          </div>
          <div class="memory-focus-subtext">Pending: ${escapeHtml(String(pendingIds.length))}</div>
        </section>
        <section class="memory-card memory-card-full">
          <div class="memory-card-title">Requirement Progress</div>
          <div class="memory-requirement-list">${requirementsHtml}</div>
        </section>
        <section class="memory-card">
          <div class="memory-card-title">Current Issues</div>
          <div class="memory-issue-list">${issuesHtml}</div>
        </section>
        <section class="memory-card">
          <div class="memory-card-title">Recent Actions</div>
          <div class="memory-action-list">${actionsHtml}</div>
        </section>
        ${sceneSummary.length ? `
          <section class="memory-card memory-card-full">
            <div class="memory-card-title">Scene Notes</div>
            <div class="memory-action-list">
              ${sceneSummary.map((item) => `<div class="memory-action-item"><div class="memory-action-text">${escapeHtml(item)}</div></div>`).join('')}
            </div>
          </section>
        ` : ''}
      </div>
    `;
  }

  function resetPreviewState() {
    state.turns = [];
    state.currentTurnIndex = 0;
    state.currentScene = null;
    state.currentRequirements = [];
    state.finalGlbUrl = null;
    state.selectedObjectUid = null;
    const img = renderContainer.querySelector('img');
    if (img) img.remove();
    renderEmpty.style.display = 'flex';
    renderViewSelector.style.display = 'none';
    objectsList.innerHTML = '';
    objectsEmpty.style.display = 'flex';
    renderMemoryPanel({}, {}, []);
    syncTurnScrubbers();
    hide3DTab();
    updateFloorPlan({});
  }

  async function startCreate(prompt) {
    state.presentationMode = 'iterative';
    state.selectedMockCaseId = null;
    if (state.mode === 'real') {
      return startRealCreate(prompt);
    }
    return startMockCreate(prompt);
  }

  async function startEdit(prompt) {
    state.presentationMode = 'iterative';
    if (state.mode === 'real') {
      return startRealEdit(prompt);
    }
    return startMockEdit(prompt);
  }

  async function startMockCreate(prompt) {
    state.isProcessing = true;
    state.runId = null;
    resetPreviewState();
    setInputEnabled(false);
    showProgress('Generating scene...', 0, 0);

    try {
      const response = await fetch(`${API_BASE}/api/create`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ prompt, max_turns: 15 }),
      });
      await processSSEStream(response);
    } catch (err) {
      hideProgress();
      addSystemHtml(`❌ Error: ${escapeHtml(err.message)}`);
    } finally {
      state.isProcessing = false;
      setInputEnabled(true);
    }
  }

  async function startMockEdit(prompt) {
    state.isProcessing = true;
    state.runId = null;
    resetPreviewState();
    setInputEnabled(false);
    showProgress('Editing scene...', 0, 0);

    try {
      const response = await fetch(`${API_BASE}/api/edit`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          session_id: state.sessionId,
          prompt,
          max_turns: 15,
        }),
      });
      await processSSEStream(response);
    } catch (err) {
      hideProgress();
      addSystemHtml(`❌ Error: ${escapeHtml(err.message)}`);
    } finally {
      state.isProcessing = false;
      setInputEnabled(true);
    }
  }

  async function startRealCreate(prompt) {
    state.isProcessing = true;
    state.runId = null;
    resetPreviewState();
    setInputEnabled(false);
    showProgress('Submitting live authoring run...', 0, 0);

    try {
      const response = await fetch(`${API_BASE}/api/runs/create`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(buildRealRunPayload(prompt)),
      });
      const run = await parseJsonResponse(response);
      state.runId = run.run_id;
      await pollRunUntilFinished(run.run_id);
    } catch (err) {
      hideProgress();
      addSystemHtml(`❌ Error: ${escapeHtml(err.message)}`);
    } finally {
      state.isProcessing = false;
      setInputEnabled(true);
    }
  }

  async function startRealEdit(prompt) {
    state.isProcessing = true;
    state.runId = null;
    resetPreviewState();
    setInputEnabled(false);
    showProgress('Submitting live editing run...', 0, 0);

    try {
      const response = await fetch(`${API_BASE}/api/runs/edit`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(buildRealRunPayload(prompt, { session_id: state.sessionId })),
      });
      const run = await parseJsonResponse(response);
      state.runId = run.run_id;
      await pollRunUntilFinished(run.run_id);
    } catch (err) {
      hideProgress();
      addSystemHtml(`❌ Error: ${escapeHtml(err.message)}`);
    } finally {
      state.isProcessing = false;
      setInputEnabled(true);
    }
  }

  async function pollRunUntilFinished(runId) {
    while (true) {
      const response = await fetch(`${API_BASE}/api/runs/${runId}`);
      const run = await parseJsonResponse(response);
      updateRunProgress(run);

      if (run.status === 'completed') {
        if (!run.imported_session) {
          throw new Error('Background run completed without an importable session result.');
        }
        handleImportedRun(run);
        return;
      }

      if (run.status === 'failed' || run.status === 'cancelled') {
        throw new Error(run.error_message || run.status_message || `Background run ${run.status}`);
      }

      await sleep(2000);
    }
  }

  function updateRunProgress(run) {
    const messages = {
      queued: 'Run queued...',
      running: 'Closed-loop run in progress — results will import automatically...',
      completed: 'Run completed — importing results...',
      failed: 'Closed-loop run failed',
      cancelled: 'Closed-loop run cancelled',
    };
    showProgress(messages[run.status] || run.status_message || `Run status: ${run.status}`, 0, 0);
  }

  function handleImportedRun(run) {
    const session = run.imported_session;
    state.presentationMode = 'iterative';
    state.selectedSessionId = session.id;
    state.selectedMockCaseId = null;
    applyIterativeTurns(session.turns || [], session.final_glb || null, session.requirements || session.current_requirements || []);
    state.sessionId = session.id || state.sessionId;
    finalizeCompletedSession({
      session_id: session.id,
      final_scene: session.current_scene,
      final_feedback: session.final_feedback,
      final_memory: session.final_memory,
      status: session.status,
      stop_reason: session.stop_reason,
      turn_count: session.turn_count,
      final_glb: session.final_glb,
    });
  }

  async function processSSEStream(response) {
    if (!response.ok) throw new Error(await parseErrorResponse(response));
    if (!response.body) throw new Error('SSE response body is empty');

    const reader = response.body.getReader();
    const decoder = new TextDecoder();
    let buffer = '';

    while (true) {
      const { done, value } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });

      const lines = buffer.split('\n');
      buffer = lines.pop() || '';

      let eventType = 'message';
      let dataBuffer = '';

      for (const line of lines) {
        if (line.startsWith('event: ')) {
          eventType = line.slice(7).trim();
        } else if (line.startsWith('data: ')) {
          dataBuffer += line.slice(6);
        } else if (line === '' && dataBuffer) {
          try {
            const data = JSON.parse(dataBuffer);
            handleSSEEvent(eventType, data);
          } catch (err) {
            console.warn('SSE parse error:', err, dataBuffer);
          }
          dataBuffer = '';
          eventType = 'message';
        }
      }
    }
  }

  function handleSSEEvent(_eventType, data) {
    switch (data.type) {
      case 'session_created':
        state.sessionId = data.session_id;
        break;
      case 'turn_update':
        handleTurnUpdate(data);
        break;
      case 'done':
        finalizeCompletedSession(data);
        break;
      case 'error':
        hideProgress();
        addSystemHtml(`❌ ${escapeHtml(data.message || 'Unknown error')}`);
        break;
      default:
        break;
    }
  }

  function handleTurnUpdate(data) {
    if (Array.isArray(data.requirements) && data.requirements.length > 0) {
      state.currentRequirements = normalizeRequirements(data.requirements);
    }
    const turn = {
      turnIndex: data.turn_index,
      render: data.render || {},
      scene: data.scene || {},
      feedback: data.feedback || {},
      toolCalls: data.tool_calls || [],
      memoryBefore: data.memory_before || {},
      memoryAfter: data.memory_after || {},
    };

    state.turns.push(turn);
    state.currentTurnIndex = state.turns.length - 1;
    state.currentScene = turn.scene;
    state.presentationMode = 'iterative';

    showProgress(`Iterating... Turn ${data.turn_index + 1} / ${data.total_turns}`, data.turn_index, data.total_turns);

    renderEmpty.style.display = 'none';
    renderViewSelector.style.display = 'flex';
    displayTurn(state.currentTurnIndex);
  }

  function applyIterativeTurns(turns, finalGlbUrl, requirements = []) {
    state.turns = Array.isArray(turns) ? turns : [];
    state.currentTurnIndex = Math.max(state.turns.length - 1, 0);
    state.currentScene = state.turns.length ? state.turns[state.currentTurnIndex].scene : null;
    state.currentRequirements = normalizeRequirements(requirements);
    state.finalGlbUrl = finalGlbUrl || null;
    state.presentationMode = 'iterative';

    if (state.turns.length > 0) {
      renderEmpty.style.display = 'none';
      renderViewSelector.style.display = 'flex';
      displayTurn(state.currentTurnIndex);
    } else {
      renderViewSelector.style.display = 'none';
      renderMemoryPanelFromState();
    }

    if (state.finalGlbUrl) {
      show3DTab();
    } else {
      hide3DTab();
    }
  }

  function finalizeCompletedSession(data) {
    hideProgress();
    state.sessionId = data.session_id || state.sessionId;
    state.currentScene = data.final_scene || state.currentScene;
    state.selectedSessionId = state.sessionId;
    if (Array.isArray(data.requirements) && data.requirements.length > 0) {
      state.currentRequirements = normalizeRequirements(data.requirements);
    }
    if (data.final_glb) {
      state.finalGlbUrl = data.final_glb;
      show3DTab();
      if (window.initThreeRenderer) {
        window.initThreeRenderer();
      }
    }

    if (state.turns.length > 0) {
      const finalTurn = state.turns[state.turns.length - 1];
      finalTurn.scene = data.final_scene || finalTurn.scene;
      finalTurn.feedback = data.final_feedback || finalTurn.feedback;
      finalTurn.memoryAfter = data.final_memory || finalTurn.memoryAfter;
    }

    addSystemHtml(buildCompletionHtml(data));

    if (state.currentScene) {
      updateFloorPlan(state.currentScene);
      updateObjectsList(state.currentScene);
    }
    renderMemoryPanelFromState();

    refreshMockSuggestion();
    refreshSavedSessions();
    renderLibraryList();
  }

  function buildCompletionHtml(data) {
    const statusIcon = data.status === 'completed' ? '✅' : '⚠️';
    const statusText = data.status === 'completed' ? 'Completed' : 'Stopped';
    let msg = `${statusIcon} Scene authoring ${statusText}`;
    msg += ` · ${data.turn_count || state.turns.length} turns`;

    if (data.stop_reason) {
      const reasonMap = {
        initial_scene_already_satisfies_requirements: 'Initial scene already satisfies all requirements',
        feedback_should_terminate: 'All requirements verified',
        stalled_with_ineffective_scene_changes: 'Stopped: diminishing scene changes',
        stalled_without_scene_changes: 'Stopped: no scene changes detected',
        max_turns_reached: 'Maximum turn budget reached',
      };
      msg += `<br><small style="color:var(--text-muted)">${reasonMap[data.stop_reason] || escapeHtml(data.stop_reason)}</small>`;
    }

    let totalToolCalls = 0;
    for (const turn of state.turns) {
      totalToolCalls += (turn.toolCalls || []).length;
    }
    if (totalToolCalls > 0) {
      msg += `<br><small style="color:var(--text-muted)">${totalToolCalls} tool calls executed</small>`;
    }

    const reqStatus = data.final_feedback?.requirement_status;
    if (reqStatus && reqStatus.length > 0) {
      msg += '<div style="margin-top:8px">';
      for (const requirement of reqStatus) {
        const icon = requirement.status === 'satisfied' ? '✓' : '✗';
        const cls = requirement.status === 'satisfied' ? 'satisfied' : 'unsatisfied';
        msg += `<span class="feedback-status ${cls}" style="margin:2px 4px">${icon} ${escapeHtml(requirement.id)}</span>`;
      }
      msg += '</div>';
    }

    msg += '<br><small style="color:var(--text-accent)">💡 Enter a new instruction to continue editing the current scene</small>';
    return msg;
  }

  function show3DTab() {
    const tab3d = $('#tab-3d');
    if (tab3d) tab3d.style.display = 'inline-block';
    setTimeout(() => switchTab('3d'), 500);
  }

  function hide3DTab() {
    const tab3d = $('#tab-3d');
    if (tab3d) tab3d.style.display = 'none';
    if (state.activeTab === '3d') switchTab('render');
  }

  function displayTurn(index) {
    if (index < 0 || index >= state.turns.length) return;
    const turn = state.turns[index];
    state.currentTurnIndex = index;
    showRenderImage(turn.render[state.currentViewMode] || turn.render.merged || turn.render.top || turn.render.diag);
    if (turn.scene) {
      state.currentScene = turn.scene;
      updateFloorPlan(turn.scene);
      updateObjectsList(turn.scene);
    }
    renderMemoryPanelFromState();
  }

  function showRenderImage(url) {
    if (!url) return;
    let img = renderContainer.querySelector('img');
    if (!img) {
      img = document.createElement('img');
      img.alt = 'Scene render';
      renderContainer.appendChild(img);
    }
    img.src = url;
    renderEmpty.style.display = 'none';
  }

  function switchViewMode(mode) {
    state.currentViewMode = mode;
    renderViewSelector.querySelectorAll('.view-mode-btn').forEach((btn) => {
      btn.classList.toggle('active', btn.dataset.mode === mode);
    });

    if (state.presentationMode === 'session-summary') {
      showSessionRound(state.currentRoundIndex);
    } else if (state.turns.length > 0) {
      displayTurn(state.currentTurnIndex);
    }
  }

  function switchTab(tab) {
    state.activeTab = tab;
    const view3d = $('#view-3d');
    document.querySelectorAll('.preview-tab').forEach((button) => {
      button.classList.toggle('active', button.dataset.tab === tab);
    });
    document.querySelectorAll('.preview-content > div').forEach((panel) => {
      panel.classList.remove('active');
    });

    const panel = $(`#view-${tab}`);
    if (panel) panel.classList.add('active');
    if (view3d) view3d.style.display = 'none';

    if (tab === 'layout') {
      resizeCanvas();
      if (state.currentScene) {
        updateFloorPlan(state.currentScene);
        updateObjectsList(state.currentScene);
      }
    } else if (tab === 'memory') {
      renderMemoryPanelFromState();
    } else if (tab === '3d') {
      if (view3d) view3d.style.display = 'block';
      if (window.initThreeRenderer && state.finalGlbUrl) {
        window.initThreeRenderer();
        window.loadThreeModel(state.finalGlbUrl);
      }
    }
  }

  function updateFloorPlan(scene) {
    syncSelectedObject(scene || {});
    FloorPlanRenderer.render(floorplanCanvas, scene || {}, { selectedUid: state.selectedObjectUid });
  }

  function resizeCanvas() {
    const container = floorplanCanvas.parentElement;
    if (!container) return;
    const rect = container.getBoundingClientRect();
    const size = Math.min(rect.width - 40, rect.height - 40, 800);
    floorplanCanvas.width = Math.max(size, 300);
    floorplanCanvas.height = Math.max(size * 0.85, 250);
    if (state.currentScene) updateFloorPlan(state.currentScene);
  }

  function updateObjectsList(scene) {
    const objects = scene?.objects || [];
    if (objects.length === 0) {
      state.selectedObjectUid = null;
      objectsList.innerHTML = '';
      objectsEmpty.style.display = 'flex';
      return;
    }
    syncSelectedObject(scene);
    objectsEmpty.style.display = 'none';
    objectsList.innerHTML = objects.map((obj) => `
      <div class="object-card ${obj.uid === state.selectedObjectUid ? 'active' : ''}" data-object-uid="${escapeHtml(obj.uid || '')}">
        <div class="object-card-header">
          <span class="object-uid">${escapeHtml(obj.uid || '')}</span>
        </div>
        <div class="object-desc">${escapeHtml(obj.desc || 'Unknown')}</div>
        <div class="object-meta">
          <span>📍 [${(obj.pos || []).map((v) => typeof v === 'number' ? v.toFixed(2) : v).join(', ')}]</span>
          <span>📐 [${(obj.size || []).map((v) => typeof v === 'number' ? v.toFixed(2) : v).join(', ')}]</span>
        </div>
      </div>
    `).join('');
  }

  function syncSelectedObject(scene) {
    const objects = scene?.objects || [];
    if (!state.selectedObjectUid) return;
    if (!objects.some((obj) => obj.uid === state.selectedObjectUid)) {
      state.selectedObjectUid = objects[0]?.uid || null;
    }
  }

  function handleObjectsListClick(event) {
    const card = event.target.closest('[data-object-uid]');
    if (!card) return;
    const uid = card.dataset.objectUid;
    if (!uid) return;
    selectObject(uid, { scrollList: false, switchToLayout: true });
  }

  function handleFloorplanClick(event) {
    const rect = floorplanCanvas.getBoundingClientRect();
    const mx = event.clientX - rect.left;
    const my = event.clientY - rect.top;
    const objectRects = floorplanCanvas._objectRects || [];
    const hit = objectRects.find((item) => mx >= item.x && mx <= item.x + item.w && my >= item.y && my <= item.y + item.h);
    if (!hit?.obj?.uid) return;
    selectObject(hit.obj.uid, { scrollList: true, switchToLayout: true });
  }

  function selectObject(uid, options = {}) {
    if (!uid || !state.currentScene) return;
    state.selectedObjectUid = uid;
    if (options.switchToLayout && state.activeTab !== 'layout') {
      switchTab('layout');
    } else {
      updateFloorPlan(state.currentScene);
      updateObjectsList(state.currentScene);
    }

    if (options.scrollList) {
      const card = objectsList.querySelector(`[data-object-uid="${cssEscape(uid)}"]`);
      if (card) {
        card.scrollIntoView({ block: 'nearest', behavior: 'smooth' });
      }
    }
  }

  function setInputEnabled(enabled) {
    chatInput.disabled = !enabled;
    sendBtn.disabled = !enabled;
    modeButtons.forEach((btn) => {
      if (btn.dataset.mode === 'mock') {
        btn.disabled = !enabled || !state.capabilities.mockAvailable;
      } else {
        btn.disabled = !enabled || !state.capabilities.realAvailable;
      }
    });
    if (realSettingsBtn) {
      realSettingsBtn.disabled = !enabled || !state.capabilities.realAvailable;
    }
    if (enabled) chatInput.focus();
  }

  async function parseJsonResponse(response) {
    if (!response.ok) throw new Error(await parseErrorResponse(response));
    return response.json();
  }

  async function parseErrorResponse(response) {
    try {
      const data = await response.json();
      return data.detail || data.message || `HTTP ${response.status}`;
    } catch (_err) {
      return `HTTP ${response.status}`;
    }
  }

  function escapeHtml(text) {
    const div = document.createElement('div');
    div.textContent = text == null ? '' : String(text);
    return div.innerHTML;
  }

  function cssEscape(value) {
    if (window.CSS && typeof window.CSS.escape === 'function') {
      return window.CSS.escape(value);
    }
    return String(value).replace(/["\\]/g, '\\$&');
  }

  function sleep(ms) {
    return new Promise((resolve) => window.setTimeout(resolve, ms));
  }

  init();
})();
