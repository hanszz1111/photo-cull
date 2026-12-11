// ====== AI Photo Culling Tool v2.0 — Multi-View Workspace ======

let state = {
    view: 'import',
    folder: '',
    photos: [],
    results: [],
    grades: {A:0,B:0,C:0,D:0},
    currentFilter: 'all',
    analyzing: false,
    cancelRequested: false,
    strictness: 'normal',
    profile: 'general',
    cullOptions: {
        blur_sensitivity: 'normal',
        duplicate_sensitivity: 'normal',
        detect_closed_eyes: true,
    },
    reviewIndex: -1,       // index into filtered results
    reviewResults: [],     // current filtered results for review nav
    selectedIndex: -1,     // selected filmstrip item index
    totalSize: 0,          // total bytes of all photos
    manualOverrides: {},   // {file: {grade, action}} — human changes
    primaryFaces: new Map(),
    groupFavorites: new Set(),
    preferenceSettings: null,
    preferenceRecommendations: {},
    preferenceDiagnostics: {},
    reviewedFiles: new Set(),
    llmConfigured: false,  // whether cloud LLM API key is set
    previewOpen: false,    // fullscreen preview overlay active
    undoHistory: [],
};

// ====== Security Utilities ======
const HTML_ESCAPE_MAP = {
    '&': '&amp;', '<': '&lt;', '>': '&gt;',
    '"': '&quot;', "'": '&#39;', '`': '&#96;',
};
function escapeHtml(str) {
    return String(str).replace(/[&<>"'`]/g, c => HTML_ESCAPE_MAP[c] || c);
}
function escapeAttr(str) {
    return String(str).replace(/"/g, '&quot;').replace(/'/g, '&#39;');
}

// ====== View Management ======
function switchView(name) {
    const target = document.getElementById('view' + name.charAt(0).toUpperCase() + name.slice(1));
    if (!target) return;
    if (name === 'export') state.exportFromWorkbench = state.view === 'workbench';
    document.querySelectorAll('.view').forEach(v => v.classList.remove('active'));
    target.classList.add('active');
    state.view = name;

    const btnBack = document.getElementById('btnBack');
    const btnExport = document.getElementById('btnGoExport');
    const headerTitle = document.getElementById('headerTitle');
    btnBack.style.display = 'none';
    btnExport.style.display = 'none';
    headerTitle.textContent = '';

    document.body.style.overflow = 'hidden';

    if (name === 'workbench') {
        headerTitle.textContent = '工作台';
        document.getElementById('reviewTimings').hidden = true;
        updateWorkbenchView();
    }
    if (name === 'review') {
        btnBack.style.display = '';
        btnBack.onclick = () => switchView('workbench');
        btnExport.style.display = '';
        headerTitle.textContent = '复核照片';
        toggleReviewFilters(false);
        updateStats();
        renderGrid();
        initPreviewButtons();
    }
    if (name === 'export') {
        btnBack.style.display = '';
        btnBack.onclick = () => switchView(state.exportFromWorkbench ? 'workbench' : 'review');
        headerTitle.textContent = '导出结果';
        updateExportView();
    }
    if (name === 'analyzing') {
        headerTitle.textContent = 'AI 分析中...';
    }
}

function updateWorkbenchView() {
    const hasResults = state.results.length > 0;
    const hasPhotos = state.photos.length > 0;
    const folderPath = state.folder || '';

    document.getElementById('wbProjectName').textContent = folderPath
        ? (folderPath.split(/[\\/]/).pop() || folderPath)
        : '导入照片';
    const projectPath = document.getElementById('wbProjectPath');
    projectPath.textContent = folderPath || '选择文件夹或多个文件，也可以将照片拖到窗口。';
    projectPath.title = folderPath;
    document.getElementById('wbCurrentProject').classList.toggle('has-source', !!folderPath);
    const sourceNote = document.getElementById('wbSourceNote');
    sourceNote.hidden = hasResults;
    sourceNote.textContent = hasPhotos ? `已导入 ${state.photos.length} 张照片` : '支持 JPEG、PNG、TIFF、HEIC 和主流相机 RAW';
    const folderButton = document.getElementById('wbBtnFolder');
    folderButton.classList.toggle('btn-primary', !hasResults && !hasPhotos);
    folderButton.classList.toggle('btn-ghost', hasResults || hasPhotos);

    const statsDiv = document.getElementById('wbProjectStats');
    const btnStart = document.getElementById('wbBtnStart');
    const btnContinue = document.getElementById('wbBtnContinue');
    const btnReanalyze = document.getElementById('wbBtnReanalyze');
    const btnSave = document.getElementById('wbBtnSave');
    const actionExport = document.getElementById('wbActionExport');
    const actionReport = document.getElementById('wbActionReport');

    if (hasResults) {
        statsDiv.style.display = '';
        btnStart.style.display = 'none';
        btnContinue.style.display = '';
        btnReanalyze.style.display = '';
        btnSave.style.display = '';
        actionExport.style.display = '';
        actionReport.style.display = '';

        let grades = {A:0, B:0, C:0, D:0};
        for (const r of state.results) {
            const grade = getEffectiveGrade(r);
            grades[grade] = (grades[grade] || 0) + 1;
        }
        document.getElementById('wbStatA').textContent = grades.A || 0;
        document.getElementById('wbStatB').textContent = grades.B || 0;
        document.getElementById('wbStatC').textContent = grades.C || 0;
        document.getElementById('wbStatD').textContent = grades.D || 0;
        document.getElementById('wbStatTotal').textContent = state.results.length;
    } else {
        statsDiv.style.display = 'none';
        btnStart.style.display = hasPhotos ? '' : 'none';
        btnContinue.style.display = 'none';
        btnReanalyze.style.display = 'none';
        btnSave.style.display = 'none';
        actionExport.style.display = 'none';
        actionReport.style.display = 'none';
    }

    // Load project history
    _loadProjectHistory();
    fetch('/api/job').then(resp => resp.json()).then(data => {
        document.getElementById('wbBtnResume').hidden = !data.resumable;
    }).catch(() => {
        document.getElementById('wbBtnResume').hidden = false;
    });
}

async function _loadProjectHistory() {
    const list = document.getElementById('wbHistoryList');
    try {
        const resp = await fetch('/api/project/list');
        if (!resp.ok) throw new Error('无法读取最近项目');
        const data = await resp.json();
        const projects = data.projects || [];
        if (!projects.length) {
            list.innerHTML = '<p class="history-message">保存项目后，可以从这里继续复核。</p>';
            return;
        }
        list.innerHTML = projects.slice(0, 10).map(p =>
            `<button class="wb-history-item" type="button" data-project="${escapeHtml(p.filename)}">
              <svg class="icon" aria-hidden="true"><use href="#icon-folder"/></svg>
              <span class="wb-history-info"><span class="wb-history-name">${escapeHtml(p.name)}</span>
              <span class="wb-history-meta">${Number(p.total) || 0} 张 · ${escapeHtml((p.saved_at || '').slice(0, 10))}</span></span>
              <svg class="icon history-arrow" aria-hidden="true"><use href="#icon-arrow"/></svg>
            </button>`
        ).join('');
        list.querySelectorAll('[data-project]').forEach(button => {
            button.addEventListener('click', () => projectLoad(button.dataset.project));
        });
    } catch (e) {
        list.innerHTML = '<p class="history-message">无法读取最近项目。</p><button type="button" class="btn btn-ghost btn-sm">重试</button>';
        list.querySelector('button').addEventListener('click', _loadProjectHistory);
    }
}

function showProjectReport() {
    if (!state.results.length) { showToast('暂无分析结果'); return; }
    const grades = {A:0, B:0, C:0, D:0};
    const categories = {};
    for (const r of state.results) {
        grades[r.grade] = (grades[r.grade] || 0) + 1;
        const cat = r.category || 'selected';
        categories[cat] = (categories[cat] || 0) + 1;
    }
    const total = state.results.length;
    let msg = `📊 筛图报告\n\n📁 ${state.folder || '未知'}\n📷 ${total} 张\n\n等级:\n`;
    for (const [g, n] of Object.entries(grades)) {
        msg += `  ${g}: ${n} (${(n/total*100).toFixed(0)}%)\n`;
    }
    msg += '\n分类:\n';
    for (const [c, n] of Object.entries(categories)) {
        msg += `  ${c}: ${n}\n`;
    }
    alert(msg);
}

async function projectSave({quiet = false} = {}) {
    if (!state.results.length) { showToast('暂无分析结果可保存'); return; }
    try {
        const resp = await fetch('/api/project/save', {
            method: 'POST',
            headers: {'Content-Type': 'application/json'},
            body: JSON.stringify({
                results: state.results,
                folder: state.folder,
                manual_overrides: state.manualOverrides,
                primary_faces: Object.fromEntries(state.primaryFaces),
                group_favorites: [...state.groupFavorites],
                reviewed_files: Array.from(state.reviewedFiles),
            }),
        });
        const data = await resp.json();
        if (data.saved) {
            if (!quiet) showToast('项目已保存');
        } else showToast('保存失败: ' + (data.error || ''));
    } catch (e) { showToast('保存失败: ' + e.message); }
}

async function projectLoad(filename) {
    try {
        await preferenceWrites;
        const resp = await fetch(`/api/project/load/${encodeURIComponent(filename)}`);
        const data = await resp.json();
        if (data.error) { showToast('加载失败: ' + data.error); return; }
        state.results = data.results || [];
        if (data.profile) {
            state.profile = data.profile;
            document.getElementById('shootProfile').value = data.profile;
            updatePreferenceControls();
        }
        state.preferenceRecommendations = {};
        state.preferenceDiagnostics = {};
        skippedPairs.clear();
        await refreshPreferenceRecommendations();
        state.folder = data.folder || '';
        const overrides = data.manual_overrides || {};
        const reviewed = new Set(data.reviewed_files || []);
        const filenameCounts = new Map();
        for (const r of state.results) {
            filenameCounts.set(r.filename, (filenameCounts.get(r.filename) || 0) + 1);
        }
        state.manualOverrides = {};
        state.primaryFaces = new Map(Object.entries(data.primary_faces || {}));
        state.groupFavorites = new Set(data.group_favorites || []);
        state.reviewedFiles = new Set();
        state.undoHistory = [];
        for (const r of state.results) {
            const uniqueName = filenameCounts.get(r.filename) === 1;
            const edit = overrides[r.file] || (uniqueName && overrides[r.filename]);
            if (edit) state.manualOverrides[r.file] = edit;
            if (reviewed.has(r.file) || (uniqueName && reviewed.has(r.filename))) {
                state.reviewedFiles.add(r.file);
            }
        }
        state.grades = {A:0, B:0, C:0, D:0};
        for (const r of state.results) {
            state.grades[r.grade] = (state.grades[r.grade] || 0) + 1;
        }
        state.selectedIndex = -1;
        updateWorkbenchView();
        showToast(`已加载: ${data.name} (${data.total} 张)`);
    } catch (e) { showToast('加载失败: ' + e.message); }
}

// ====== Folder Selection ======
async function selectFolder() {
    try {
        const resp = await fetch('/api/native_select_folder', {
            method: 'POST',
            headers: {'Content-Type': 'application/json'},
        });
        const data = await resp.json();
        if (data.path) { await loadFolder(data.path); return; }
    } catch (e) {}

    if (window.showDirectoryPicker) {
        try {
            const dirHandle = await window.showDirectoryPicker({mode: 'read'});
            const files = [];
            for await (const [, entry] of dirHandle.entries()) {
                if (entry.kind === 'file') {
                    const file = await entry.getFile();
                    files.push(file);
                }
            }
            if (files.length === 0) { showToast('文件夹中没有文件'); return; }
            const p = files[0].path || '';
            const dir = p.substring(0, p.lastIndexOf('\\'));
            if (dir) { await loadFolder(dir); return; }
        } catch (e) {
            if (e.name === 'AbortError' || e.name === 'DOMException') return;
        }
    }

    const input = document.createElement('input');
    input.type = 'file';
    input.webkitdirectory = true;
    input.directory = true;
    input.onchange = (e) => {
        const files = e.target.files;
        if (files.length > 0) {
            const f = files[0];
            const dir = f.path ? f.path.substring(0, f.path.lastIndexOf('\\'))
                              : f.webkitRelativePath.split('/')[0];
            loadFolder(dir);
        }
        input.remove();
    };
    input.click();
}

async function selectFiles() {
    try {
        const resp = await fetch('/api/native_select_files', {
            method: 'POST',
            headers: {'Content-Type': 'application/json'},
        });
        const data = await resp.json();
        if (data.files && data.files.length > 0) { await loadFiles(data.files); return; }
    } catch (e) {}

    const input = document.createElement('input');
    input.type = 'file';
    input.multiple = true;
    input.accept = 'image/*,.arw,.cr2,.cr3,.dng,.nef,.orf,.pef,.raf,.rw2,.srw,.heic,.heif,.avif';
    input.onchange = (e) => {
        const paths = [...e.target.files].map(f => f.path).filter(Boolean);
        if (paths.length > 0) loadFiles(paths);
        input.remove();
    };
    input.click();
}

async function loadFolder(folderPath) {
    state.folder = folderPath;
    state.results = [];
    state.preferenceRecommendations = {};
    state.preferenceDiagnostics = {};
    skippedPairs.clear();
    state.photos = [];
    state.totalSize = 0;
    state.manualOverrides = {};
    state.primaryFaces.clear();
    state.groupFavorites.clear();
    state.undoHistory = [];
    state.reviewedFiles = new Set();
    state.reviewIndex = -1;
    state.selectedIndex = -1;

    try {
        const resp = await fetch('/api/scan', {
            method: 'POST',
            headers: {'Content-Type': 'application/json'},
            body: JSON.stringify({folder: folderPath}),
        });
        const data = await resp.json();
        if (data.error) {
            showToast('扫描失败: ' + data.error);
            return;
        }
        state.photos = data.photos;
        state.totalSize = data.photos.reduce((s, p) => s + (p.size || 0), 0);
        if (data.dropped_duplicates > 0) {
            showToast(`跳过 ${data.dropped_duplicates} 张同名 JPEG，已导入 ${data.count} 张`);
        } else {
            showToast(`已加载 ${data.count} 张照片`);
        }
        // Go to workbench first, let user choose to analyze
        switchView('workbench');
        updateWorkbenchView();
    } catch (e) {
        showToast('加载失败: ' + e.message);
    }
}

async function loadFiles(filePaths) {
    state.results = [];
    state.preferenceRecommendations = {};
    state.preferenceDiagnostics = {};
    skippedPairs.clear();
    state.photos = [];
    state.totalSize = 0;
    state.manualOverrides = {};
    state.primaryFaces.clear();
    state.groupFavorites.clear();
    state.undoHistory = [];
    state.reviewedFiles = new Set();
    state.reviewIndex = -1;
    state.selectedIndex = -1;

    try {
        const resp = await fetch('/api/scan_files', {
            method: 'POST',
            headers: {'Content-Type': 'application/json'},
            body: JSON.stringify({files: filePaths}),
        });
        const data = await resp.json();
        if (data.error) {
            showToast('扫描失败: ' + data.error);
            return;
        }
        state.folder = data.folder;
        state.photos = data.photos;
        state.totalSize = data.photos.reduce((s, p) => s + (p.size || 0), 0);
        showToast(`已加载 ${data.count} 张照片`);
        switchView('workbench');
    } catch (e) {
        showToast('加载失败: ' + e.message);
    }
}

// ====== Directory helper ======
async function readDirEntry(dirEntry) {
    const files = [];
    const reader = dirEntry.createReader();
    const readAll = () => new Promise((resolve) => {
        const all = [];
        const read = () => reader.readEntries((entries) => {
            if (entries.length === 0) { resolve(all); return; }
            all.push(...entries);
            read();
        });
        read();
    });
    const entries = await readAll();
    for (const entry of entries) {
        if (entry.isFile) {
            const file = await new Promise((resolve) => entry.file(resolve));
            files.push(file);
        } else if (entry.isDirectory) {
            const sub = await readDirEntry(entry);
            files.push(...sub);
        }
    }
    return files;
}

// ====== Analysis ======
async function resumeLastJob() {
    try {
        const response = await fetch('/api/job');
        const data = await response.json();
        if (!data.resumable) return showToast('没有未完成的任务');
        state.folder = data.job.folder;
        state.strictness = data.job.strictness;
        state.profile = data.job.profile;
        state.cullOptions = {...state.cullOptions, ...data.job.options};
        const strictness = document.querySelector(`input[name="strictness"][value="${CSS.escape(state.strictness)}"]`);
        if (strictness) strictness.checked = true;
        document.getElementById('shootProfile').value = state.profile;
        document.getElementById('blurSensitivity').value = state.cullOptions.blur_sensitivity;
        document.getElementById('duplicateSensitivity').value = state.cullOptions.duplicate_sensitivity;
        document.getElementById('detectClosedEyes').checked = state.cullOptions.detect_closed_eyes;
        await startAnalyze(true);
    } catch (error) { showToast('恢复失败: ' + error.message); }
}

async function startAnalyze(resume = false) {
    if (!resume && !state.folder && !state.results.length) {
        showToast('请先选择文件夹');
        return;
    }
    if (state.analyzing) return;

    state.analyzing = true;
    await preferenceWrites;
    state.cancelRequested = false;
    state.results = [];
    state.preferenceRecommendations = {};
    state.preferenceDiagnostics = {};
    skippedPairs.clear();
    state.grades = {A:0,B:0,C:0,D:0};
    state.manualOverrides = {};
    state.primaryFaces.clear();
    state.groupFavorites.clear();
    state.undoHistory = [];
    state.reviewedFiles = new Set();

    switchView('analyzing');
    document.getElementById('btnCancelAnalyze').style.display = '';
    document.getElementById('reviewTimings').hidden = true;
    document.getElementById('progressPct').textContent = '0%';
    document.getElementById('progressCount').textContent = '0 / 0';
    document.getElementById('analysisProgress').value = 0;
    document.getElementById('analyzeFilename').textContent = '准备分析...';
    ['liveA','liveB','liveC','liveD'].forEach(id => document.getElementById(id).textContent = '0');

    // Step 1: 启动后台分析（立即返回，不阻塞）
    let totalFiles = 0;
    try {
        const resp = await fetch('/api/analyze', {
            method: 'POST',
            headers: {'Content-Type': 'application/json'},
            body: JSON.stringify({
                folder: state.folder,
                strictness: state.strictness,
                profile: state.profile,
                options: state.cullOptions,
                resume,
            }),
        });
        const data = await resp.json();
        if (data.error) {
            showToast('分析启动失败: ' + data.error);
            state.analyzing = false;
            switchView('workbench');
            return;
        }
        // 已有分析在运行 → 直接进入轮询模式
        if (!data.started) {
            showToast('检测到已有分析在运行，恢复进度...');
            totalFiles = data.total || 0;
        } else {
            totalFiles = data.total;
        }
        document.getElementById('progressCount').textContent = `0 / ${totalFiles}`;
    } catch (e) {
        showToast('分析启动失败: ' + e.message);
        state.analyzing = false;
        switchView('workbench');
        return;
    }

    // Step 2: 轮询进度 + 增量结果
    let resultsOffset = 0;
    let liveCounts = {A:0,B:0,C:0,D:0};
    let polling = false;

    const pollInterval = setInterval(async () => {
        if (state.cancelRequested) { clearInterval(pollInterval); return; }
        if (polling) return;
        polling = true;

        try {
            // 获取增量结果（筛图魔方风格）
            const rr = await fetch(`/api/results?offset=${resultsOffset}`);
            const rd = await rr.json();
            if (state.cancelRequested || state._pollInterval !== pollInterval) return;

            if (rd.results && rd.results.length > 0) {
                state.results.push(...rd.results);
                resultsOffset = rd.total;

                // 实时统计
                for (const r of rd.results) {
                    const g = r.grade || 'C';
                    liveCounts[g] = (liveCounts[g] || 0) + 1;
                }
                document.getElementById('liveA').textContent = liveCounts.A || 0;
                document.getElementById('liveB').textContent = liveCounts.B || 0;
                document.getElementById('liveC').textContent = liveCounts.C || 0;
                document.getElementById('liveD').textContent = liveCounts.D || 0;
            }

            // 更新进度环
            const p = rd.progress || {};
            if (p.total > 0) {
                const pct = Math.round((p.current || 0) / p.total * 100);
                document.getElementById('analysisProgress').value = pct;
                document.getElementById('progressPct').textContent = pct + '%';
                document.getElementById('progressCount').textContent = `${p.current || 0} / ${p.total}`;
                document.getElementById('analyzeFilename').textContent = p.filename || '';
            }

            // 分析完成 — 重新拉取完整结果（含后处理后的最终等级）
            if (!rd.running) {
                clearInterval(pollInterval);
                if (state.cancelRequested) return;

                // 从 offset=0 重新拉取完整后处理结果
                try {
                    const fr = await fetch('/api/results?offset=0');
                    const fd = await fr.json();
                    if (fd.results && fd.results.length > 0) {
                        state.results = fd.results;
                    }
                } catch (e) {}

                // 重新统计最终等级
                const finalGrades = {A:0, B:0, C:0, D:0};
                for (const r of state.results) {
                    finalGrades[r.grade] = (finalGrades[r.grade] || 0) + 1;
                }
                state.grades = finalGrades;
                updateStats();
                document.getElementById('totalCount').textContent = state.results.length;
                document.getElementById('reviewedCount').textContent = '0';
                state.reviewedFiles = new Set();
                state.selectedIndex = -1;
                const timingLine = document.getElementById('reviewTimings');
                const timings = rd.progress?.timings;
                timingLine.hidden = !timings?.total_ms;
                if (timings?.total_ms) {
                    const stages = [['单张总耗时', 'total_ms'], ['解码', 'decode_ms'],
                        ['检测', 'detect_ms'], ['评分', 'score_ms']];
                    timingLine.textContent = stages.filter(([, key]) => timings[key])
                        .map(([name, key]) => `${name} P50 ${timings[key].p50} ms / P95 ${timings[key].p95} ms`)
                        .join(' · ');
                }
                const cacheHits = (rd.progress && rd.progress.cache_hits) || 0;
                const cacheText = cacheHits ? ` · 缓存加速 ${cacheHits} 张` : '';
                const errorCount = (rd.progress && rd.progress.error_count) || 0;
                const errorText = errorCount ? ` · ${errorCount} 项失败，可从工作台续跑` : '';
                showToast(`分析完成：${finalGrades.A}A ${finalGrades.B}B ${finalGrades.C}C ${finalGrades.D}D${cacheText}${errorText}`);
                state.analyzing = false;
                document.getElementById('btnCancelAnalyze').style.display = 'none';
                await refreshPreferenceRecommendations();
                updatePreferenceControls();
                // Auto-save project
                if (state.results.length) projectSave({quiet: true});
                switchView('review');
            }
        } catch (e) {
            document.getElementById('analyzeFilename').textContent = '连接中断，正在重试…';
        } finally {
            polling = false;
        }
    }, 500);

    // 存储 interval ID 以便取消
    state._pollInterval = pollInterval;
}

function setStrictness(level) {
    state.strictness = level;
    const labels = {strict:'严格', normal:'正常', lenient:'宽松'};
    showToast('已切换为「' + (labels[level] || level) + '」模式');
}

function setProfile(profile) {
    state.profile = profile;
    updatePreferenceControls();
    const labels = {general:'通用', portrait:'人像', event:'活动 / 婚礼', bird:'飞鸟 / 鸟类', wildlife:'野生动物'};
    showToast('拍摄类型已设为「' + (labels[profile] || profile) + '」');
}

function setCullOption(name, value) {
    state.cullOptions[name] = value;
}

async function cancelAnalyze() {
    state.cancelRequested = true;
    if (state._pollInterval) { clearInterval(state._pollInterval); state._pollInterval = null; }
    try { await fetch('/api/cancel_analyze', { method: 'POST' }); } catch (e) {}
    state.analyzing = false;
    document.getElementById('btnCancelAnalyze').style.display = 'none';
    showToast('已停止排队，正在完成当前推理；可稍后继续上次分析');
    if (state.results.length > 0) {
        // 有部分结果，进入审核视图
        updateStats();
        document.getElementById('totalCount').textContent = state.results.length;
        switchView('review');
    } else {
        switchView('workbench');
    }
}

// ====== Stats Update ======
function updateStats() {
    const grades = {A:0, B:0, C:0, D:0};
    for (const r of state.results) {
        const g = getEffectiveGrade(r);
        grades[g] = (grades[g] || 0) + 1;
    }
    state.grades = grades;
    // Update sidebar stat elements
    const els = {A:'sideStatA', B:'sideStatB', C:'sideStatC', D:'sideStatD'};
    for (const [g, id] of Object.entries(els)) {
        const el = document.getElementById(id);
        if (el) el.textContent = grades[g];
    }
    updateReviewProgress();
    updateTopbarStats();
}

function updateReviewProgress() {
    document.getElementById('reviewedCount').textContent = state.reviewedFiles.size;
    document.getElementById('totalCount').textContent = state.results.length;
}

function updateTopbarStats() {
    // Folder
    const folderShort = (state.folder || '未选择').split(/[\\/]/).pop() || '未选择';
    const tf = document.getElementById('topbarFolder');
    if (tf) { tf.textContent = folderShort; tf.title = state.folder || ''; }
    // Count + size
    const sc = document.getElementById('statCount');
    if (sc) sc.textContent = state.results.length;
    const ts = document.getElementById('topbarSize');
    if (ts) ts.textContent = (state.totalSize / (1024 * 1024)).toFixed(1) + ' MB';
    // Already handled by updateStats
    updateReviewProgress();
}

function getEffectiveGrade(r) {
    const override = state.manualOverrides[r.file];
    return override ? override.grade : r.grade;
}

function getEffectiveAction(r) {
    const override = state.manualOverrides[r.file];
    if (override) return override.action;
    return r.action || (r.grade === 'A' || r.grade === 'B' ? 'keep' : 'discard');
}

const gradeRatings = JSON.parse(document.body.dataset.photoRatings);

function effectiveRating(row) {
    return getEffectiveAction(row) === 'discard' ? -1 : gradeRatings[getEffectiveGrade(row)] || 0;
}

// ====== Shared Filter Logic ======
function hasClosedEye(r) {
    if (r.faces?.some(f => f.portrait_eye_state)) return (r.technical_category || r.category) === 'closed_eyes';
    const faces = r.faces || [];
    for (const f of faces) {
        if (f.ocec_is_closed) return true;
    }
    return r.ai_detail && r.ai_detail.eye_state === 'closed';
}

function getFocusStatus(r) {
    if (r.subject_focus?.status) return r.subject_focus.status;
    const category = r.technical_category || r.category;
    if (category === 'blurred') return 'blurred';
    if (category === 'focus_review') return 'review';
    return '';
}

function hasWildlifeFocus(r) {
    return ['bird', 'animal_pose', 'wildlife'].includes(r.subject_focus?.source);
}

function getFilteredResults() {
    let filtered = state.results;
    const f = state.currentFilter;
    if (f === 'A' || f === 'B' || f === 'C' || f === 'D') {
        filtered = filtered.filter(r => getEffectiveGrade(r) === f);
    } else if (f === 'blur' || f === 'cat_blurred') {
        filtered = filtered.filter(r => getFocusStatus(r) === 'blurred');
    } else if (f === 'focus_review') {
        filtered = filtered.filter(r => {
            const status = getFocusStatus(r);
            return r.category === 'focus_review' || status === 'review'
                || (status === 'unknown' && r.subject_focus.source !== 'none');
        });
    } else if (f === 'eye_sharp') {
        filtered = filtered.filter(r => r.subject_focus?.evidence === 'eye' && getFocusStatus(r) === 'sharp');
    } else if (f === 'closed_eye') {
        filtered = filtered.filter(hasClosedEye);
    } else if (f === 'eyes_review') {
        filtered = filtered.filter(r => (r.technical_category || r.category) === 'closed_eyes_review');
    } else if (f === 'exposure_review') {
        filtered = filtered.filter(r => Boolean(r.raw_exposure)
            || (r.technical_category || r.category) === 'exposure_review');
    } else if (f === 'needs_review') {
        filtered = filtered.filter(r => ['focus_review', 'closed_eyes_review', 'exposure_review']
            .includes(r.technical_category || r.category));
    } else if (f === 'dark') {
        filtered = filtered.filter(r => (r.brightness || 128) < 15 || (r.brightness || 128) > 245);
    } else if (f === 'underexposed') {
        filtered = filtered.filter(r => r.exposure_analysis?.verdict === 'underexposed'
            || ['shadow', 'mixed'].includes(r.raw_exposure?.direction));
    } else if (f === 'overexposed') {
        filtered = filtered.filter(r => r.exposure_analysis?.verdict === 'overexposed'
            || ['highlight', 'mixed'].includes(r.raw_exposure?.direction));
    } else if (f === 'empty') {
        filtered = filtered.filter(r => r.empty_scene && r.empty_scene.is_empty);
    } else if (f === 'burst') {
        filtered = filtered.filter(r => r.burst_group_id);
    } else if (f === 'burst_c') {
        filtered = filtered.filter(r => r.category === 'duplicates' && getEffectiveAction(r) === 'discard');
    } else if (f === 'other_c') {
        filtered = filtered.filter(r => getEffectiveGrade(r) === 'C' && !r.burst_group_id);
    } else if (f === 'face') {
        filtered = filtered.filter(r => (r.face_count || 0) > 0);
    } else if (f === 'portrait') {
        filtered = filtered.filter(r => (r.content_type || '') === 'portrait');
    } else if (f === 'landscape') {
        filtered = filtered.filter(r => (r.content_type || '') === 'landscape');
    } else if (f === 'architecture') {
        filtered = filtered.filter(r => (r.content_type || '') === 'architecture');
    } else if (f === 'manual') {
        filtered = filtered.filter(r => state.manualOverrides[r.file]);
    } else if (f && f.startsWith('cat_')) {
        const cat = f.substring(4);
        filtered = filtered.filter(r => (r.category || 'selected') === cat);
    }
    return filtered;
}

function refreshReviewUI() {
    renderGrid();
    updateTopbarStats();
    updateReviewProgress();
}

const GRID_BATCH_SIZE = 40;

function thumbnailUrl(file, large = false) {
    return `/api/${large ? 'thumbnail_full' : 'thumbnail'}?format=jpeg&file=${encodeURIComponent(file)}`;
}

function setThumbnail(img, file) {
    img.loading = 'lazy';
    img.decoding = 'async';
    img.onerror = () => {
        img.removeAttribute('src');
        img.onerror = null;
    };
    img.src = thumbnailUrl(file);
}

function renderGrid() {
    const grid = document.getElementById('reviewGrid');
    grid.innerHTML = '';
    const eyeFilter = document.querySelector('[data-filter="eye_sharp"]');
    eyeFilter.hidden = !state.results.some(hasWildlifeFocus);

    const filtered = getFilteredResults();
    // 每次渲染使用独立列表，旧的动画帧不能继续追加过期卡片。
    state.reviewResults = filtered.slice();
    document.getElementById('openSelectedPreview').disabled = !filtered[state.selectedIndex];
    const filter = [...document.querySelectorAll('[data-filter], [data-grade].sidebar-stat')]
        .find(control => (control.dataset.filter || control.dataset.grade) === state.currentFilter);
    document.getElementById('reviewGridTitle').textContent = state.currentFilter === 'all'
        ? '全部照片' : (filter?.textContent.replace(/\s+\d+\s*$/, '').trim() || '筛选结果');
    document.getElementById('reviewGridCount').textContent = `${filtered.length} 张`;

    if (filtered.length === 0) {
        grid.innerHTML = '<div class="grid-empty"><p>没有符合条件的照片</p><button class="btn btn-ghost" onclick="applyReviewFilter(\'all\')">显示全部照片</button></div>';
        return;
    }

    // 分批渲染避免卡顿：每帧渲染 GRID_BATCH_SIZE 张
    _renderGridChunked(grid, state.reviewResults, 0);
}

function _renderGridChunked(grid, filtered, startIdx) {
    if (state.reviewResults !== filtered) return;
    const endIdx = Math.min(startIdx + GRID_BATCH_SIZE, filtered.length);
    const frag = document.createDocumentFragment();
    for (let i = startIdx; i < endIdx; i++) {
        frag.appendChild(createGridCard(filtered[i], i));
    }
    grid.appendChild(frag);

    if (endIdx < filtered.length) {
        requestAnimationFrame(() => _renderGridChunked(grid, filtered, endIdx));
    }
}

function createGridCard(r, idx) {
    const div = document.createElement('button');
    div.type = 'button';
    const effGrade = getEffectiveGrade(r);
    const override = state.manualOverrides[r.file];
    const overridden = !!override;
    const isBurstBest = r.burst_group_best && r.burst_group_kind !== 'exposure_bracket';

    div.className = `rgrid-item grade-${effGrade}${overridden ? ' manual-override' : ''}${isBurstBest ? ' burst-best' : ''}`;
    if (state.selectedIndex === idx) div.classList.add('active');
    div.setAttribute('data-idx', idx);
    div.setAttribute('aria-pressed', String(state.selectedIndex === idx));
    div.title = r.filename;

    // Thumbnail
    const img = document.createElement('img');
    img.className = 'rgrid-thumb';
    img.alt = '';
    setThumbnail(img, r.file);
    div.appendChild(img);

    // Overlay at bottom
    const overlay = document.createElement('div');
    overlay.className = 'rgrid-overlay';

    const fname = document.createElement('div');
    fname.className = 'rgrid-filename';
    fname.textContent = r.filename;
    overlay.appendChild(fname);

    const meta = document.createElement('div');
    meta.className = 'rgrid-meta';

    const gradeSpan = document.createElement('span');
    gradeSpan.className = `rgrid-grade ${effGrade}`;
    gradeSpan.textContent = effGrade + (overridden ? '*' : '');
    meta.appendChild(gradeSpan);

    if (r.burst_group_id) {
        const burst = document.createElement('span');
        burst.className = 'rgrid-group-size';
        burst.textContent = r.burst_group_kind === 'exposure_bracket'
            ? `${r.burst_group_size} 张疑似包围曝光` : `${r.burst_group_size} 张同组`;
        meta.appendChild(burst);
    }

    const rating = effectiveRating(r);
    if (rating !== 0) {
        const starsSpan = document.createElement('span');
        starsSpan.className = 'rgrid-stars';
        starsSpan.textContent = rating < 0 ? '拒绝' : '★'.repeat(rating);
        starsSpan.title = rating < 0 ? '导出为拒绝' : `导出为 ${rating} 星`;
        meta.appendChild(starsSpan);
    }

    overlay.appendChild(meta);
    div.appendChild(overlay);

    if (r.burst_group_id && isBurstBest) {
        const bestBadge = document.createElement('span');
        bestBadge.className = 'rgrid-burst-best-badge';
        bestBadge.textContent = '组内推荐';
        div.appendChild(bestBadge);
    }
    div.addEventListener('click', () => selectGridItem(idx));
    div.addEventListener('focus', () => selectGridItem(idx, false));
    div.addEventListener('dblclick', (e) => {
        e.preventDefault();
        state.selectedIndex = idx;
        state.reviewIndex = idx;
        openPreviewOverlay(idx);
    });

    return div;
}


// ====== Fullscreen Preview Overlay ======

function openPreviewOverlay(idx) {
    if (!state.reviewResults.length) return;
    document.querySelector('.toast')?.remove();
    state.previewOpen = true;
    state.previewResults = state.reviewResults.slice();
    state.previewIndex = Math.max(0, Math.min(idx, state.previewResults.length - 1));
    const r = state.previewResults[state.previewIndex];
    state.reviewedFiles.add(r.file);
    state.selectedIndex = state.previewIndex;

    document.getElementById('previewOverlay').style.display = 'flex';
    document.getElementById('viewReview').inert = true;
    document.querySelector('.header').inert = true;
    document.body.style.overflow = 'hidden';
    loadPreviewImage(r);
    updatePreviewUI(r);
    updateBurstPanel(r);
    document.getElementById('previewBtnClose').focus();
}

function closePreviewOverlay() {
    const file = state.previewResults[state.previewIndex]?.file;
    state.previewOpen = false;
    state.previewResults = [];
    clearPreviewRequests();
    ++_previewLoadId;
    const image = document.getElementById('previewMainImage');
    image.onload = image.onerror = null;
    image.removeAttribute('src');
    setFocusReview(false);
    document.getElementById('previewOverlay').style.display = 'none';
    document.getElementById('viewReview').inert = false;
    document.querySelector('.header').inert = false;
    document.body.style.overflow = '';
    state.selectedIndex = getFilteredResults().findIndex(photo => photo.file === file);
    state.reviewIndex = state.selectedIndex;
    renderGrid();
    const focusTarget = document.querySelector('.rgrid-item.active') || document.querySelector('.rgrid-item');
    focusTarget?.focus({preventScroll: true});
    updateTopbarStats();
    updateReviewProgress();
}

let _previewLoadId = 0;
let _previewOriginal;
let _previewPrefetch;
let _previewPrefetchTimer;
let _focusReviewRequest;

const validFocusBox = box => Array.isArray(box) && box.length === 4 && box.every(Number.isFinite)
    && box[0] >= 0 && box[1] >= 0 && box[2] > 0 && box[3] > 0
    && box[0] + box[2] <= 1.00001 && box[1] + box[3] <= 1.00001;

function reviewFaces(row) {
    return (row?.faces || []).filter(face => validFocusBox(face.box) && Array.isArray(face.review_eyes))
        .sort((a, b) => a.box[0] - b.box[0] || a.box[1] - b.box[1]);
}

function faceOverlap(a, b) {
    const width = Math.max(0, Math.min(a[0] + a[2], b[0] + b[2]) - Math.max(a[0], b[0]));
    const height = Math.max(0, Math.min(a[1] + a[3], b[1] + b[3]) - Math.max(a[1], b[1]));
    const common = width * height;
    return common / (a[2] * a[3] + b[2] * b[3] - common);
}

function matchReviewFace(box, faces, strict = true) {
    if (!validFocusBox(box)) return -1;
    const matches = faces.map((face, index) => ({index, overlap: faceOverlap(box, face.box)}))
        .sort((a, b) => b.overlap - a.overlap);
    if (!matches.length || matches[0].overlap < (strict ? .45 : .25)
        || (matches[1] && matches[0].overlap - matches[1].overlap < .15)) return -1;
    return matches[0].index;
}

function preferredReviewFace(row, faces) {
    const chosen = matchReviewFace(state.primaryFaces.get(row.file), faces, false);
    if (chosen >= 0) return chosen;
    return faces.reduce((best, face, index) =>
        best < 0 || face.box[2] * face.box[3] > faces[best].box[2] * faces[best].box[3] ? index : best, -1);
}

function focusRegions(row, faceIndex = -1) {
    const face = reviewFaces(row)[faceIndex];
    if (face) {
        const regions = face.review_eyes.flatMap((box, slot) => validFocusBox(box)
            ? [{label: slot === 0 ? '画面左眼' : '画面右眼', box, target: 'eye', slot, face}] : []);
        regions.push({label: '面部', box: face.box, target: 'face', slot: 0, face});
        return regions;
    }
    const focus = row?.subject_focus;
    const options = [];
    (focus?.regions || []).forEach((region, index) => {
        const prefix = focus.source === 'face' ? `人脸 ${index + 1} · ` : '';
        const label = {eye:'眼区', head:'头部', beak:'喙或鼻部', face:'面部',
                       eyes:'面部', animal:'主体', person:'人物'}[region.measured_on] || '主体';
        for (const [i, box] of (region.eye_boxes || []).entries()) {
            if (validFocusBox(box)) options.push({label: `${prefix}眼区 ${i + 1}`, box, target: 'eye', slot: index * 2 + i});
        }
        if (validFocusBox(region.box)) {
            options.push({label: prefix + label, box: region.box, target: region.measured_on, slot: index, measurement: region});
        }
    });
    return options;
}

function setSelectOptions(select, items) {
    select.replaceChildren(...items.map(([label, value]) => new Option(label, value)));
}

function setFocusReview(open, preservePeer = false) {
    const panel = document.getElementById('focusReviewPanel');
    const trigger = document.getElementById('previewFocusDetail');
    const row = state.previewResults[state.previewIndex];
    const faces = reviewFaces(row);
    const regions = focusRegions(row, row ? preferredReviewFace(row, faces) : -1);
    panel.hidden = !open || !regions.length;
    trigger.setAttribute('aria-pressed', String(!panel.hidden));
    document.getElementById('previewImageContainer').hidden = !panel.hidden;
    if (open) clearPreviewPrefetch();
    _focusReviewRequest?.abort();
    if (panel.hidden) {
        setBlindFocus(false);
        activeFocusPair = null;
        renderFocusPreference();
        return;
    }
    const faceSelect = document.getElementById('focusReviewFace');
    setSelectOptions(faceSelect, faces.map((_, index) => [`人脸 ${index + 1}`, index]));
    faceSelect.value = preferredReviewFace(row, faces);
    document.getElementById('focusReviewFaceLabel').hidden = faces.length < 2;
    document.getElementById('focusReviewSaveFace').hidden = faces.length < 2;
    document.getElementById('focusReviewResetFace').hidden = !state.primaryFaces.has(row.file);
    const peers = state.results.filter(other => row.burst_group_id && other.file !== row.file
        && row.burst_group_id === other.burst_group_id && (focusRegions(other).length || reviewFaces(other).length));
    const select = document.getElementById('focusReviewPeer');
    const previousPeer = select.value;
    const previousFace = document.getElementById('focusReviewPeerFace').value;
    setSelectOptions(select, [['单张查看', ''], ...peers.map(other => [other.filename, other.file])]);
    document.getElementById('focusReviewPeerLabel').hidden = !peers.length;
    const preferredFile = preferenceCandidate(state.results.filter(photo => photo.burst_group_id === row.burst_group_id));
    select.value = (peers.find(peer => state.groupFavorites.has(peer.file))
        || peers.find(peer => peer.file === preferredFile)
        || peers.find(peer => peer.burst_group_best) || peers[0])?.file || '';
    if (preservePeer && (previousPeer === '' || peers.some(peer => peer.file === previousPeer))) {
        select.value = previousPeer;
    }
    updateFocusReviewRegions(preservePeer && previousPeer === select.value ? previousFace : null);
}

function updateFocusReviewRegions(confirmedPeer = null) {
    const row = state.previewResults[state.previewIndex];
    const select = document.getElementById('focusReviewRegion');
    const regions = focusRegions(row, document.getElementById('focusReviewFace').selectedIndex);
    const selected = reviewFaces(row)[document.getElementById('focusReviewFace').selectedIndex];
    const saved = state.primaryFaces.get(row.file);
    document.getElementById('focusReviewSaveFace').textContent = saved && selected
        && faceOverlap(saved, selected.box) >= .95 ? '已设为主要人物' : '设为主要人物';
    document.getElementById('focusReviewSaveFace').disabled = Boolean(saved && selected
        && faceOverlap(saved, selected.box) >= .95);
    const previous = select.selectedOptions[0]?.text;
    setSelectOptions(select, regions.map((r, index) => [r.label, index]));
    const same = regions.findIndex(region => region.label === previous);
    if (same >= 0) select.selectedIndex = same;
    updatePeerFace(confirmedPeer);
}

function updatePeerFace(confirmedPeer = null) {
    const peer = state.results.find(row => row.file === document.getElementById('focusReviewPeer').value);
    const faces = reviewFaces(peer);
    const row = state.previewResults[state.previewIndex];
    const selected = reviewFaces(row)[document.getElementById('focusReviewFace').selectedIndex];
    const exact = state.primaryFaces.has(peer?.file) ? matchReviewFace(state.primaryFaces.get(peer.file), faces, false) : -1;
    // A similar photo from another scene has no position-based association.
    const suggested = exact >= 0 ? exact : row?.burst_group_kind !== 'similar'
        ? matchReviewFace(selected?.box, faces) : -1;
    const peerSelect = document.getElementById('focusReviewPeerFace');
    setSelectOptions(peerSelect, [['请选择', ''], ...faces.map((_, index) => [`人脸 ${index + 1}`, index])]);
    peerSelect.value = suggested < 0 ? '' : String(suggested);
    const restored = confirmedPeer !== null && confirmedPeer !== '' && Boolean(faces[Number(confirmedPeer)]);
    if (restored) peerSelect.value = confirmedPeer;
    document.getElementById('focusReviewPeerFaceLabel').hidden = !faces.length;
    document.getElementById('focusReviewMatchStatus').textContent = !faces.length ? '' : restored
        ? '已手动选择对比人物' : exact >= 0
        ? '使用对比照片已保存的人物'
        : suggested >= 0 ? '按位置推荐，请核对人物' : '请确认对比照片中的人物';
    loadFocusReview();
}

function changePrimaryFace(box) {
    const row = state.previewResults[state.previewIndex];
    const before = state.primaryFaces.get(row.file);
    if (JSON.stringify(box) === JSON.stringify(before)) return;
    state.undoHistory.push({file: row.file, primaryFace: before});
    if (box) state.primaryFaces.set(row.file, box);
    else state.primaryFaces.delete(row.file);
    setFocusReview(true, true);
    document.getElementById('focusReviewFace').focus({preventScroll: true});
    showToast(box ? '已设为此照片的主要人物' : '已恢复自动选择人物');
}

function applyFocusReviewScale() {
    const scale = Number(document.getElementById('focusReviewScale').value);
    document.querySelectorAll('.focus-review-crop img').forEach(img => {
        img.style.width = `${Number(img.dataset.pixels) * scale}px`;
    });
}

function formatFocusEvidence(photo, target) {
    const status = {sharp: '对焦清晰', blurred: '主体模糊', review: '对焦待复核',
        unknown: '对焦证据不足'}[getFocusStatus(photo)];
    const evidence = [status ? `整张判定：${status}` : ''];
    if (target?.face) {
        const eyes = {open: '此人睁眼', closed: '此人闭眼', review: '此人开合待复核',
            unknown: '此人开合未知'}[target.face.portrait_eye_state];
        const source = {crop: '裁切回补定位', full_frame: '整图定位'}[target.face.detection_source];
        evidence.push(eyes, source);
    }
    const measurement = target?.measurement;
    if (measurement) {
        if (Number.isFinite(measurement.confidence)) {
            evidence.push(`定位置信度 ${Math.round(measurement.confidence * 100)}%`);
        }
        if (measurement.stable === true) evidence.push('镜像位置一致');
        if (measurement.stable === false) evidence.push('镜像位置有分歧');
    }
    return evidence.filter(Boolean).join(' · ');
}

function updateFocusEvidence(which, photo, target) {
    const evidence = document.getElementById(`focusReview${which}Evidence`);
    evidence.textContent = photo ? formatFocusEvidence(photo, target) : '';
    evidence.hidden = !evidence.textContent;
}

function loadFocusReview() {
    _focusReviewRequest?.abort();
    const request = new AbortController();
    _focusReviewRequest = request;
    const row = state.previewResults[state.previewIndex];
    const region = focusRegions(row, document.getElementById('focusReviewFace').selectedIndex)
        [Number(document.getElementById('focusReviewRegion').value)];
    const file = document.getElementById('focusReviewPeer').value;
    const peer = state.results.find(other => other.file === file);
    const peerFace = document.getElementById('focusReviewPeerFace').value;
    const peerRegion = reviewFaces(peer).length && !peerFace ? undefined
        : focusRegions(peer, peerFace === '' ? -1 : Number(peerFace))
            .find(r => r.target === region?.target && r.slot === region?.slot);
    const sameBurst = row?.burst_group_kind === 'burst' && peer?.burst_group_kind === 'burst'
        && row.burst_group_id === peer.burst_group_id;
    const key = sameBurst ? JSON.stringify([row.file, peer.file].sort()) : null;
    if (blindFocus && blindFocus.key !== key) setBlindFocus(false);
    const swapped = blindFocus && row.file !== blindFocus.shownA;
    document.getElementById('focusReviewPeerPane').hidden = !peer;
    focusBlindToggle.hidden = !sameBurst || !state.preferenceSettings?.enabled;
    activeFocusPair = null;
    renderFocusPreference();

    async function paint(which, photo, target) {
        const crop = document.getElementById(`focusReview${which}Crop`);
        const caption = document.getElementById(`focusReview${which}Caption`);
        crop.replaceChildren();
        updateFocusEvidence(which, blindFocus ? null : photo, target);
        if (!photo) return;
        const blindLabel = which === 'Main' ? '图 A' : '图 B';
        caption.textContent = blindFocus ? blindLabel : photo.filename;
        if (!target) {
            crop.textContent = which === 'Peer' && reviewFaces(photo).length && !peerFace
                ? '选择对比人物后显示局部' : '没有对应测量区域';
            return;
        }
        crop.textContent = '正在加载原图局部…';
        try {
            const [x, y, w, h] = target.box;
            const params = new URLSearchParams({file: photo.file, x, y, w, h});
            const response = await fetch(`/api/focus_crop?${params}`, {signal: request.signal});
            if (!response.ok) throw new Error('局部图无法读取');
            const data = await response.json();
            if (request.signal.aborted) return;
            const img = new Image();
            img.alt = blindFocus ? blindLabel : target.label;
            img.dataset.pixels = data.pixels;
            img.src = 'data:image/jpeg;base64,' + data.base64;
            await img.decode();
            if (request.signal.aborted) return;
            if (!blindFocus) caption.textContent = `${photo.filename} · ${data.source === 'raw_render' ? 'RAW 显影' : '原图'}${data.source_pixels > data.pixels ? '缩小' : ''}`;
            crop.replaceChildren(img);
            applyFocusReviewScale();
            return true;
        } catch {
            if (!request.signal.aborted) crop.textContent = '局部图无法读取';
        }
    }

    const panels = swapped ? [[peer, peerRegion], [row, region]] : [[row, region], [peer, peerRegion]];
    Promise.all([paint('Main', ...panels[0]), paint('Peer', ...panels[1])]).then(loaded => {
        if (request.signal.aborted || !loaded.every(Boolean) || !sameBurst) return;
        activeFocusPair = {left: panels[0][0].file, right: panels[1][0].file, blind: Boolean(blindFocus)};
        renderFocusPreference();
    });
}

document.getElementById('previewFocusDetail').addEventListener('click', () =>
    setFocusReview(document.getElementById('focusReviewPanel').hidden));
document.getElementById('focusReviewRegion').addEventListener('change', loadFocusReview);
document.getElementById('focusReviewFace').addEventListener('change', () => updateFocusReviewRegions());
document.getElementById('focusReviewPeer').addEventListener('change', () => updatePeerFace());
document.getElementById('focusReviewPeerFace').addEventListener('change', () => {
    document.getElementById('focusReviewMatchStatus').textContent = '已手动选择对比人物';
    loadFocusReview();
});
document.getElementById('focusReviewScale').addEventListener('change', applyFocusReviewScale);
document.getElementById('focusReviewSaveFace').addEventListener('click', () => {
    const row = state.previewResults[state.previewIndex];
    const face = reviewFaces(row)[document.getElementById('focusReviewFace').selectedIndex];
    if (face) changePrimaryFace(face.box);
});
document.getElementById('focusReviewResetFace').addEventListener('click', () => changePrimaryFace(undefined));

function clearPreviewPrefetch(keepUrl) {
    clearTimeout(_previewPrefetchTimer);
    if (_previewPrefetch && _previewPrefetch.getAttribute('src') !== keepUrl) {
        _previewPrefetch.removeAttribute('src');
        _previewPrefetch = null;
    }
}

function clearPreviewRequests(keepUrl) {
    clearPreviewPrefetch(keepUrl);
    if (_previewOriginal) {
        _previewOriginal.onload = _previewOriginal.onerror = null;
        _previewOriginal.removeAttribute('src');
        _previewOriginal = null;
    }
}

function prefetchPreviewNeighbor(id, direction) {
    if (state.previewResults.length < 2 || !document.getElementById('focusReviewPanel').hidden) return;
    _previewPrefetchTimer = setTimeout(() => {
        if (!state.previewOpen || id !== _previewLoadId || _previewOriginal ||
            !document.getElementById('focusReviewPanel').hidden) return;
        const size = state.previewResults.length;
        const next = state.previewResults[(state.previewIndex + direction + size) % size];
        clearPreviewPrefetch();
        _previewPrefetch = new Image();
        _previewPrefetch.fetchPriority = 'low';
        _previewPrefetch.src = thumbnailUrl(next.file, true);
    }, 200);
}

function loadPreviewImage(r, direction = 1) {
    const img = document.getElementById('previewMainImage');
    const loading = document.getElementById('previewLoading');
    const myId = ++_previewLoadId;
    const url = thumbnailUrl(r.file, true);
    clearPreviewRequests(url);
    _resetZoom();
    loading.style.display = '';
    loading.textContent = '加载中…';
    img.style.opacity = '0';
    img.onload = () => {
        if (myId !== _previewLoadId) return;
        loading.style.display = 'none';
        img.style.opacity = '1';
        drawFaceOverlays(r);
        if (!_previewOriginal) prefetchPreviewNeighbor(myId, direction);
    };
    img.onerror = () => {
        if (myId === _previewLoadId) requestFullPreview(r, myId);
    };
    img.src = url;
}

function requestFullPreview(r = state.previewResults?.[state.previewIndex], id = _previewLoadId) {
    if (!r || _previewOriginal) return;
    clearPreviewPrefetch();
    const full = _previewOriginal = new Image();
    full.onload = () => {
        if (id === _previewLoadId) {
            const img = document.getElementById('previewMainImage');
            img.onerror = null;
            img.src = full.src;
        }
    };
    full.onerror = () => {
        if (id !== _previewLoadId) return;
        _previewOriginal = null;
        const loading = document.getElementById('previewLoading');
        if (loading.style.display !== 'none') loading.textContent = '加载失败';
    };
    full.src = `/api/image_full?file=${encodeURIComponent(r.file)}`;
}

function drawFaceOverlays(r) {
    const canvas = document.getElementById('previewFaceCanvas');
    const ctx = canvas.getContext('2d');
    const faces = r.faces || [];
    const focus = r.subject_focus;
    const regions = hasWildlifeFocus(r) ? (focus.regions || []).filter(region => region.box) : [];
    if (!faces.length && !regions.length) { canvas.width = 0; canvas.height = 0; return; }

    const img = document.getElementById('previewMainImage');
    function redraw() {
        const container = document.getElementById('previewImageContainer');
        const cw = container.clientWidth, ch = container.clientHeight;
        canvas.width = cw; canvas.height = ch;
        canvas.style.width = cw + 'px'; canvas.style.height = ch + 'px';

        const iw = img.naturalWidth, ih = img.naturalHeight;
        if (!iw || !ih) return;

        const scale = Math.min(cw / iw, ch / ih);
        const dw = iw * scale, dh = ih * scale;
        const ox = (cw - dw) / 2, oy = (ch - dh) / 2;
        canvas.style.transformOrigin = `${ox}px ${oy}px`;

        ctx.clearRect(0, 0, cw, ch);
        for (const region of regions) {
            const [x, y, w, h] = region.box;
            ctx.strokeStyle = '#172631';
            ctx.lineWidth = 4;
            ctx.strokeRect(ox + x * dw, oy + y * dh, w * dw, h * dh);
            ctx.strokeStyle = {sharp: '#6de1ac', blurred: '#ff8889'}[focus.status] || '#ffcd82';
            ctx.lineWidth = 2;
            ctx.strokeRect(ox + x * dw, oy + y * dh, w * dw, h * dh);
        }
        for (const f of faces) {
            if (!f.box) continue;
            const [x, y, w, h] = f.box;
            const fx = ox + x * dw, fy = oy + y * dh;
            const fw = w * dw, fh = h * dh;
            if (fw < 2 || fh < 2) continue;
            const isClosed = f.ocec_is_closed;
            ctx.strokeStyle = isClosed ? '#f87171' : '#34d399';
            ctx.lineWidth = 2;
            ctx.strokeRect(fx, fy, fw, fh);
            if (isClosed) {
                ctx.fillStyle = 'rgba(248,113,113,0.15)';
                ctx.fillRect(fx, fy, fw, fh);
            }
        }
    }
    redraw();
}

window.addEventListener('resize', () => {
    const r = state.previewResults?.[state.previewIndex];
    if (state.previewOpen && r) drawFaceOverlays(r);
});

// ====== Preview Zoom & Pan ======
let _zoomState = { scale: 1, tx: 0, ty: 0, fit: true };

function _resetZoom() {
    _zoomState = { scale: 1, tx: 0, ty: 0, fit: true };
    _applyZoom();
}

function _applyZoom() {
    const img = document.getElementById('previewMainImage');
    const canvas = document.getElementById('previewFaceCanvas');
    if (!img) return;
    const z = _zoomState;
    if (z.fit) {
        img.style.transform = '';
        img.style.cursor = 'zoom-in';
        if (canvas) canvas.style.transform = '';
    } else {
        img.style.transform = `translate(${z.tx}px, ${z.ty}px) scale(${z.scale})`;
        img.style.cursor = 'grab';
        if (canvas) canvas.style.transform = `translate(${z.tx}px, ${z.ty}px) scale(${z.scale})`;
    }
}

// Click to toggle fit ↔ 100%
document.addEventListener('DOMContentLoaded', () => {
    const img = document.getElementById('previewMainImage');
    if (!img) return;
    const container = document.getElementById('previewImageContainer');

    img.addEventListener('click', (e) => {
        if (_zoomState._dragging) return;
        if (_zoomState.fit) {
            requestFullPreview();
            // Zoom to 100% centered on click point
            const rect = img.getBoundingClientRect();
            const cx = e.clientX - rect.left;
            const cy = e.clientY - rect.top;
            const scale = 1;
            _zoomState.scale = scale;
            _zoomState.tx = (rect.width / 2 - cx) * scale;
            _zoomState.ty = (rect.height / 2 - cy) * scale;
            _zoomState.fit = false;
        } else {
            _resetZoom();
        }
        _applyZoom();
    });

    // Mouse wheel zoom
    img.addEventListener('wheel', (e) => {
        e.preventDefault();
        if (e.deltaY < 0) requestFullPreview();
        const rect = img.getBoundingClientRect();
        const mx = e.clientX - rect.left;
        const my = e.clientY - rect.top;

        const oldScale = _zoomState.fit ? 1 : _zoomState.scale;
        const delta = e.deltaY > 0 ? 0.85 : 1.15;
        const newScale = Math.max(0.3, Math.min(5, oldScale * delta));

        if (_zoomState.fit) {
            _zoomState.fit = false;
            _zoomState.scale = 1;
            _zoomState.tx = 0;
            _zoomState.ty = 0;
        }

        // Zoom toward cursor
        const ratio = newScale / oldScale;
        _zoomState.tx = mx - ratio * (mx - _zoomState.tx);
        _zoomState.ty = my - ratio * (my - _zoomState.ty);
        _zoomState.scale = newScale;

        // Snap to fit if zoomed out below 0.9
        if (_zoomState.scale < 0.9) {
            _resetZoom();
        }

        _applyZoom();
    }, { passive: false });

    // Drag to pan
    let dragStart = null;
    img.addEventListener('mousedown', (e) => {
        if (_zoomState.fit || e.button !== 0) return;
        dragStart = { x: e.clientX - _zoomState.tx, y: e.clientY - _zoomState.ty };
        img.style.cursor = 'grabbing';
        _zoomState._dragging = false;
        e.preventDefault();
    });
    window.addEventListener('mousemove', (e) => {
        if (!dragStart) return;
        const dx = e.clientX - dragStart.x;
        const dy = e.clientY - dragStart.y;
        if (Math.abs(dx) > 2 || Math.abs(dy) > 2) _zoomState._dragging = true;
        _zoomState.tx = dx;
        _zoomState.ty = dy;
        _applyZoom();
    });
    window.addEventListener('mouseup', () => {
        if (dragStart) {
            img.style.cursor = _zoomState.fit ? 'zoom-in' : 'grab';
            dragStart = null;
        }
        // Reset dragging flag after a tick so click event can check it
        setTimeout(() => { _zoomState._dragging = false; }, 50);
    });
});

function renderRatingExplanation(row) {
    const detail = row.ai_detail || {};
    const folded = document.getElementById('previewRating');
    if (folded.dataset.file !== row.file) {
        folded.open = false;
        folded.dataset.file = row.file;
        document.getElementById('llmResult').hidden = true;
    }
    const lines = [];
    if (Number.isFinite(row.ai_score)) lines.push(`规则质量分 ${row.ai_score} / 100`);
    if (Number.isFinite(detail.nima_score)) lines.push(`独立美学分 ${detail.nima_score} / 100`);
    if (Number.isFinite(row.batch_percentile)) lines.push(`同题材批内百分位 ${Math.round(row.batch_percentile * 100)}%`);
    if (row.grouping_reason === 'invalid_hash') lines.push('缺少有效的图像指纹，无法参与连拍分组');
    const fields = [
        ['清晰度', 'sharpness_score', 'sharpness'], ['亮度', 'brightness_score', 'brightness'],
        ['主体', 'face_score', 'face'], ['构图', 'composition_score_sub', 'composition'],
        ['色彩', 'color_score', 'color'], ['对比度', 'contrast_score', 'contrast'],
    ];
    for (const [label, value, weight] of fields) {
        if (!Number.isFinite(detail[value])) continue;
        const max = detail.weights_used?.[weight];
        const contribution = detail.contribution_pct?.[weight];
        lines.push(`${label} ${Number(detail[value].toFixed(2))}${Number.isFinite(max) ? ' / ' + Number(max.toFixed(2)) : ''}`
            + (Number.isFinite(contribution) && max > 0 ? ` · 占六项小计 ${contribution}%` : ''));
    }
    if (detail.tilt_penalty > 0) lines.push(`构图倾斜扣分（构图原始分） ${detail.tilt_penalty}`);
    const bonusLabels = {
        sharp_bonus: '清晰度加分', sharp_penalty: '清晰度扣分', face_bonus: '人脸质量加分',
        face_penalty: '人脸质量扣分', face_size_bonus: '人脸面积加分',
        face_size_penalty: '人脸面积扣分', exposure_penalty: '曝光扣分',
    };
    for (const [key, value] of Object.entries(detail.bonus_detail || {})) {
        if (bonusLabels[key] && Number.isFinite(value)) lines.push(`${bonusLabels[key]} ${value}`);
    }
    if (Number.isFinite(detail.score_adjustment)) lines.push(`实际奖罚调整 ${detail.score_adjustment}`);
    if (Number.isFinite(row.subject_focus?.detail_ratio)) {
        lines.push(`主体细节比 ${row.subject_focus.detail_ratio}`);
    }
    const rawExposure = row.raw_exposure;
    if (rawExposure?.status === 'sampled') {
        const percentages = Object.entries(rawExposure.clipped_channels)
            .map(([channel, fraction]) => `${channel} ${(fraction * 100).toFixed(2)}%`);
        lines.push(`RAW 抽样饱和 ${percentages.join(' · ')}`);
        lines.push(`四个采样点均饱和 ${(rawExposure.all_sites_clipped * 100).toFixed(2)}%`);
        if (['shadow', 'mixed'].includes(rawExposure.direction)) {
            lines.push(`RAW 抽样近黑 ${(rawExposure.near_black_quads * 100).toFixed(2)}%，请确认提亮后的主体细节和噪声`);
        }
        if (Number.isFinite(rawExposure.headroom_p99_ev)) {
            lines.push(`RAW 亮部 P99 至白点约 ${rawExposure.headroom_p99_ev.toFixed(2)} EV`);
        }
    } else if (rawExposure) {
        lines.push('RAW 传感器统计不可用，请在后期检查。');
    }
    if (row.reasons?.length) lines.push(...row.reasons);
    if (!lines.length) lines.push('此项目没有保存评分细节。');
    document.getElementById('previewCloudReview').hidden = !state.llmConfigured;
    const content = document.getElementById('previewRatingContent');
    content.replaceChildren(...lines.map(text => {
        const line = document.createElement('div');
        line.textContent = text;
        return line;
    }));
}

function updatePreviewUI(r) {
    renderRatingExplanation(r);
    const effGrade = getEffectiveGrade(r);
    const effAction = getEffectiveAction(r);
    const idx = state.previewIndex;
    const total = state.previewResults.length;

    document.getElementById('previewCounter').textContent = `${idx + 1} / ${total}`;
    document.getElementById('previewFilename').textContent = r.filename;
    document.getElementById('previewPos').textContent = `${idx + 1} / ${total}`;
    const tag = document.getElementById('previewFocusStatus');
    document.getElementById('previewFocusDetail').hidden = !(focusRegions(r).length || reviewFaces(r).length);
    const focus = r.subject_focus;
    const status = getFocusStatus(r);
    const wildlifeLabel = {
        sharp: focus?.source === 'bird' ? '鸟眼清晰' : '动物眼部清晰',
        blurred: focus?.source === 'bird' ? '鸟眼与头部模糊' : '眼部与头部模糊',
        review: focus?.evidence === 'eye' ? '眼部对焦待复核' : '头部可见 · 眼部待复核',
        unknown: {no_subject: '未定位动物', model_missing: '缺少对焦模型',
                  small_subject: '主体过小', no_landmarks: '眼部证据不足'}[focus?.reason] || '眼部证据不足',
    };
    const subjectLabel = status === 'blurred' ? '主体模糊'
        : status === 'review' ? '对焦待复核'
        : status === 'unknown' ? (focus.source === 'none' ? '未定位主体' : '对焦证据不足')
        : status === 'sharp' ? '主体清晰' : '';
    const eyesReview = (r.technical_category || r.category) === 'closed_eyes_review';
    const exposureReview = (r.technical_category || r.category) === 'exposure_review';
    const label = eyesReview ? '眼睛开合待复核' : exposureReview ? (r.raw_exposure ? 'RAW 曝光待复核' : '曝光待复核')
        : hasWildlifeFocus(r) ? wildlifeLabel[status] : subjectLabel;
    tag.hidden = !label;
    tag.textContent = label;
    tag.dataset.status = eyesReview || exposureReview ? 'review' : status;
    const region = focus?.regions?.[0]?.measured_on;
    tag.title = exposureReview ? '可在评分说明查看 RAW 抽样证据' : {eyes: '基于主脸眼区', face: '基于主脸区域', animal: '基于动物主体区域',
                 person: '基于人物主体区域', eye: '方框标出眼部检测区域',
                 head: '基于头部附近的局部细节', beak: '基于喙或鼻部附近的局部细节'}[region] || '';

    document.querySelectorAll('.preview-grade-btn').forEach(b => b.classList.remove('active'));
    const gb = document.getElementById('previewGrade' + effGrade);
    if (gb) gb.classList.add('active');

    document.getElementById('previewBtnKeep').classList.toggle('active', effAction === 'keep');
    document.getElementById('previewBtnDiscard').classList.toggle('active', effAction === 'discard');
    document.getElementById('previewResetDecision').hidden = !state.manualOverrides[r.file];
    document.getElementById('previewPrevGroup').disabled = !adjacentReviewGroup(r, -1);
    document.getElementById('previewNextGroup').disabled = !adjacentReviewGroup(r, 1);

    updateReviewProgress();
}

function updateBurstPanel(r) {
    const panel = document.getElementById('previewBurstPanel');
    const list = document.getElementById('previewBurstList');
    const favoriteButton = document.getElementById('previewGroupFavorite');
    const hasGroup = Boolean(r.burst_group_id && r.burst_group_size >= 2);
    favoriteButton.hidden = !hasGroup;
    favoriteButton.setAttribute('aria-pressed', state.groupFavorites.has(r.file));
    if (!hasGroup) {
        panel.style.display = 'none';
        return;
    }
    panel.style.display = '';
    const bracket = r.burst_group_kind === 'exposure_bracket';
    const heading = bracket ? '疑似包围曝光 · 保留互补帧'
        : r.burst_group_kind === 'similar' ? '相似照片 · 人工比较' : '连拍组对比';
    const reason = {
        insufficient_samples: '学习样本不足', overlap: '已排除重复样本', incomparable: '暂无可比对焦证据',
        missing_features: '共同可用的偏好特征不足',
        conflicting_signals: '偏好信号不一致', small_margin: '推荐差距较小', old_version: '重新分析后可用',
    }[state.preferenceDiagnostics[r.burst_group_id]];

    const members = state.results.filter(sr => sr.burst_group_id === r.burst_group_id);
    const preferredFile = preferenceCandidate(members);
    panel.querySelector('.burst-panel-header').textContent = !preferredFile && reason && state.preferenceSettings?.enabled
        && !members.some(photo => state.groupFavorites.has(photo.file)) ? `${heading} · ${reason}` : heading;
    members.sort((a, b) => Number(state.groupFavorites.has(b.file)) - Number(state.groupFavorites.has(a.file))
            || Number(b.file === preferredFile) - Number(a.file === preferredFile)
            || Number(Boolean(b.burst_group_best)) - Number(Boolean(a.burst_group_best)));

    list.innerHTML = members.map(m => {
        const g = getEffectiveGrade(m);
        const isCurrent = m.file === r.file;
        const isBest = m.burst_group_best && !bracket;
        const favorite = state.groupFavorites.has(m.file);
        return `<button type="button" class="burst-panel-item${isCurrent ? ' active' : ''}${isBest ? ' best' : ''}" aria-pressed="${isCurrent}"
            data-burst-file="${escapeHtml(m.file)}">
            <img class="burst-panel-thumb" alt="" />
            <div class="burst-panel-info">
              <div class="burst-panel-fname">${escapeHtml(m.filename)}</div>
              <span class="burst-panel-grade ${escapeHtml(g)}">${escapeHtml(g)}${isBest ? ' · AI 推荐' : ''}${favorite ? ' · 人工首选' : ''}${m.file === preferredFile ? ' · 偏好推荐' : ''}</span>
            </div>
          </button>`;
    }).join('');

    list.querySelectorAll('.burst-panel-item').forEach(item => {
        const file = item.dataset.burstFile;
        item.addEventListener('click', () => switchBurstMember(file));
        setThumbnail(item.querySelector('img'), file);
    });
}

function switchBurstMember(file) {
    let idx = state.previewResults.findIndex(r => r.file === file);
    if (idx < 0) {
        const member = state.results.find(r => r.file === file);
        if (!member) return;
        idx = state.previewResults.push(member) - 1;
    }
    previewNavigate(idx - state.previewIndex);
}

function previewNavigate(dir) {
    if (!state.previewResults.length) return;
    let ni = state.previewIndex + dir;
    if (ni < 0) ni = state.previewResults.length - 1;
    if (ni >= state.previewResults.length) ni = 0;
    state.previewIndex = ni;
    const r = state.previewResults[ni];
    state.selectedIndex = state.reviewResults.findIndex(item => item.file === r.file);
    state.reviewedFiles.add(r.file);
    loadPreviewImage(r, dir < 0 ? -1 : 1);
    updatePreviewUI(r);
    updateBurstPanel(r);
    if (!document.getElementById('focusReviewPanel').hidden) setFocusReview(true);
}

function adjacentReviewGroup(row, direction) {
    const groups = new Map();
    const groupKey = photo => photo.burst_group_id ? `group:${photo.burst_group_id}` : `file:${photo.file}`;
    for (const photo of state.reviewResults) {
        const key = groupKey(photo);
        const representative = groups.get(key);
        if (!representative || state.groupFavorites.has(photo.file)
            || (!state.groupFavorites.has(representative.file) && photo.burst_group_best)) {
            groups.set(key, photo);
        }
    }
    const keys = [...groups.keys()];
    const index = keys.indexOf(groupKey(row));
    return index < 0 ? null : groups.get(keys[index + direction]);
}

function previewNavigateGroup(direction) {
    const row = state.previewResults[state.previewIndex];
    const target = row && adjacentReviewGroup(row, direction);
    if (target) switchBurstMember(target.file);
}

function previewToggleGroupFavorite() {
    const row = state.previewResults[state.previewIndex];
    if (!row?.burst_group_id || row.burst_group_size < 2) return;
    const members = state.results.filter(photo => photo.burst_group_id === row.burst_group_id);
    const previous = members.find(photo => state.groupFavorites.has(photo.file));
    state.undoHistory.push({file: row.file, previousFavorite: previous?.file});
    if (previous) state.groupFavorites.delete(previous.file);
    if (previous?.file !== row.file) state.groupFavorites.add(row.file);
    recordPreference(row.file, 'favorite', previous?.file === row.file ? null : true);
    updateBurstPanel(row);
}

function previewResetDecision() {
    const row = state.previewResults[state.previewIndex];
    const previous = row && state.manualOverrides[row.file];
    if (!previous) return;
    state.undoHistory.push({file: row.file, prevOverride: previous});
    delete state.manualOverrides[row.file];
    recordPreference(row.file, 'decision', null);
    updateStats();
    updatePreviewUI(row);
    updateBurstPanel(row);
    document.getElementById(getEffectiveAction(row) === 'keep' ? 'previewBtnKeep' : 'previewBtnDiscard')
        .focus({preventScroll: true});
    showToast('已恢复 AI 建议');
}

function previewOverrideGrade(grade) {
    if (!state.previewOpen) return;
    const r = state.previewResults[state.previewIndex];
    if (!r) return;
    const prevOverride = state.manualOverrides[r.file]
        ? {...state.manualOverrides[r.file]}
        : null;
    state.undoHistory.push({file: r.file, prevOverride});
    state.manualOverrides[r.file] = {
        grade, action: (grade === 'A' || grade === 'B') ? 'keep' : 'discard'
    };
    recordPreference(r.file, 'decision', explicitDecision(state.manualOverrides[r.file]));
    state.reviewedFiles.add(r.file);
    updateStats();
    updatePreviewUI(r);
    updateBurstPanel(r);
}

function previewToggleKeep(action) {
    if (!state.previewOpen) return;
    const r = state.previewResults[state.previewIndex];
    if (!r) return;
    const prevOverride = state.manualOverrides[r.file]
        ? {...state.manualOverrides[r.file]}
        : null;
    state.undoHistory.push({file: r.file, prevOverride});
    const existing = state.manualOverrides[r.file] || {};
    state.manualOverrides[r.file] = { grade: existing.grade || r.grade, action };
    recordPreference(r.file, 'decision', explicitDecision(state.manualOverrides[r.file]));
    state.reviewedFiles.add(r.file);
    updateStats();
    updatePreviewUI(r);
    updateBurstPanel(r);
}

function previewUndo() {
    if (!state.undoHistory.length) return;
    const entry = state.undoHistory.at(-1);
    if (entry.pair) {
        queuePairFeedback(entry.pair, entry.undo);
        return;
    }
    state.undoHistory.pop();
    if (Object.hasOwn(entry, 'previousFavorite')) {
        state.groupFavorites.delete(entry.file);
        if (entry.previousFavorite) state.groupFavorites.add(entry.previousFavorite);
        recordPreference(entry.previousFavorite || entry.file, 'favorite', entry.previousFavorite ? true : null);
        if (state.previewOpen) updateBurstPanel(state.previewResults[state.previewIndex]);
        showToast('已撤销组内首选');
        return;
    } else if (Object.hasOwn(entry, 'primaryFace')) {
        if (entry.primaryFace) state.primaryFaces.set(entry.file, entry.primaryFace);
        else state.primaryFaces.delete(entry.file);
        if (state.previewOpen && !document.getElementById('focusReviewPanel').hidden) setFocusReview(true, true);
        showToast('已撤销人物选择');
        return;
    } else if (entry.prevOverride) {
        state.manualOverrides[entry.file] = entry.prevOverride;
    } else {
        delete state.manualOverrides[entry.file];
    }
    recordPreference(entry.file, 'decision', explicitDecision(entry.prevOverride));
    updateStats();
    if (state.previewOpen) {
        const r = state.previewResults[state.previewIndex];
        if (r) {
            updatePreviewUI(r);
            updateBurstPanel(r);
        }
    } else {
        renderGrid();
    }
    showToast('已撤销');
}

function previewTagDefect(defect) {
    if (!state.previewOpen) return;
    const r = state.previewResults[state.previewIndex];
    if (!r) return;
    const prevOverride = state.manualOverrides[r.file]
        ? {...state.manualOverrides[r.file]}
        : null;
    state.undoHistory.push({file: r.file, prevOverride});
    const grade = defect === 'empty' ? 'D' : 'C';
    state.manualOverrides[r.file] = { grade, action: 'discard', reason: defect };
    recordPreference(r.file, 'decision', explicitDecision(state.manualOverrides[r.file]));
    state.reviewedFiles.add(r.file);
    updateStats();
    updatePreviewUI(r);
    updateBurstPanel(r);
    showToast(`已标记: ${defect}`);
}

// ---- Init Preview Buttons ----
function initPreviewButtons() {
    document.getElementById('previewBtnClose').onclick = closePreviewOverlay;
    document.getElementById('previewBtnPrev').onclick = () => previewNavigate(-1);
    document.getElementById('previewBtnNext').onclick = () => previewNavigate(1);
    document.getElementById('previewPrevGroup').onclick = () => previewNavigateGroup(-1);
    document.getElementById('previewNextGroup').onclick = () => previewNavigateGroup(1);
    document.getElementById('previewGroupFavorite').onclick = previewToggleGroupFavorite;
    document.getElementById('previewResetDecision').onclick = previewResetDecision;
    document.getElementById('previewGradeA').onclick = () => previewOverrideGrade('A');
    document.getElementById('previewGradeB').onclick = () => previewOverrideGrade('B');
    document.getElementById('previewGradeC').onclick = () => previewOverrideGrade('C');
    document.getElementById('previewGradeD').onclick = () => previewOverrideGrade('D');
    document.getElementById('previewBtnKeep').onclick = () => previewToggleKeep('keep');
    document.getElementById('previewBtnDiscard').onclick = () => previewToggleKeep('discard');
    document.getElementById('previewTagBlink').onclick = () => previewTagDefect('闭眼');
    document.getElementById('previewTagOver').onclick = () => previewTagDefect('过曝');
    document.getElementById('previewTagBlur').onclick = () => previewTagDefect('模糊');
    document.getElementById('previewTagEmpty').onclick = () => previewTagDefect('空镜');
}

function selectGridItem(idx, scroll = true) {
    state.selectedIndex = idx;
    state.reviewIndex = idx;
    const r = state.reviewResults[idx];
    if (!r) return;
    document.getElementById('openSelectedPreview').disabled = false;
    state.reviewedFiles.add(r.file);

    document.querySelectorAll('.rgrid-item.active').forEach(el => {
        el.classList.remove('active');
        el.setAttribute('aria-pressed', 'false');
    });
    const card = document.querySelector(`.rgrid-item[data-idx="${idx}"]`);
    if (card) {
        card.classList.add('active');
        card.setAttribute('aria-pressed', 'true');
        if (scroll) {
            card.focus({preventScroll: true});
            card.scrollIntoView({block: 'nearest'});
        }
    }
    updateReviewProgress();
}

function overrideGrade(grade) {
    if (state.reviewIndex < 0) return;
    const r = state.reviewResults[state.reviewIndex];
    if (!r) return;
    const prevOverride = state.manualOverrides[r.file]
        ? {...state.manualOverrides[r.file]}
        : null;
    state.undoHistory.push({file: r.file, prevOverride});
    state.manualOverrides[r.file] = {
        grade: grade,
        action: grade === 'A' || grade === 'B' ? 'keep' : 'discard',
    };
    recordPreference(r.file, 'decision', explicitDecision(state.manualOverrides[r.file]));
    state.reviewedFiles.add(r.file);
    updateStats();
    refreshReviewUI();
    if (state.previewOpen) updatePreviewUI(r);
    showToast(`已修改为 ${grade} 级`);
}

function toggleKeep(action) {
    if (state.reviewIndex < 0) return;
    const r = state.reviewResults[state.reviewIndex];
    if (!r) return;
    const prevOverride = state.manualOverrides[r.file]
        ? {...state.manualOverrides[r.file]}
        : null;
    state.undoHistory.push({file: r.file, prevOverride});
    const existing = state.manualOverrides[r.file] || {};
    const grade = existing.grade || r.grade;
    state.manualOverrides[r.file] = { grade: grade, action: action };
    recordPreference(r.file, 'decision', explicitDecision(state.manualOverrides[r.file]));
    state.reviewedFiles.add(r.file);
    updateStats();
    refreshReviewUI();
    if (state.previewOpen) updatePreviewUI(r);
    showToast(action === 'keep' ? '已标记为保留' : '已标记为丢弃');
}

// ====== LLM Review ======
document.getElementById('btnLLMReview').addEventListener('click', async () => {
    const row = state.previewResults[state.previewIndex];
    if (!row || !state.llmConfigured) return;
    if (!window.confirm('将把当前照片的 JPEG 预览和评分摘要发送到已配置的云端服务。继续复核？')) return;
    const button = document.getElementById('btnLLMReview');
    const output = document.getElementById('llmResult');
    button.disabled = true;
    output.hidden = false;
    output.textContent = '正在请求云端复核…';
    try {
        const response = await fetch('/api/llm_review', {
            method: 'POST', headers: {'Content-Type': 'application/json'},
            body: JSON.stringify({filepath: row.file, result: row}),
        });
        const data = await response.json();
        if (state.previewResults[state.previewIndex]?.file !== row.file) return;
        const review = data.llm_review;
        output.textContent = review
            ? [review.grade && `${review.grade} 级`, review.reasoning || review.raw, review.suggestion]
                .filter(Boolean).join(' · ')
            : data.error || '没有收到复核结果。';
    } catch {
        if (state.previewResults[state.previewIndex]?.file === row.file) {
            output.textContent = '云端服务连接失败，请重试。';
        }
    } finally {
        button.disabled = false;
    }
});

// ====== Keyboard Shortcuts ======
document.addEventListener('keydown', (e) => {
    if (state.view !== 'review' || document.getElementById('feedbackDialog').open) return;
    if (e.target.tagName === 'INPUT' || e.target.tagName === 'TEXTAREA') return;

    const hasSelection = state.selectedIndex >= 0 && state.reviewResults.length > 0;
    const inPreview = state.previewOpen;
    if (inPreview && blindFocus && !['Escape', 'Tab', 'Enter', ' ', 'u', 'U'].includes(e.key)
        && !((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'z')) {
        if (!e.target.matches('select')) e.preventDefault();
        return;
    }
    if (inPreview && e.key === 'Tab') {
        const buttons = [...document.querySelectorAll('#previewOverlay button, #previewOverlay select, #previewOverlay summary')]
            .filter(control => control.offsetWidth);
        const boundary = e.shiftKey ? buttons[0] : buttons.at(-1);
        if (document.activeElement === boundary) {
            e.preventDefault();
            (e.shiftKey ? buttons.at(-1) : buttons[0]).focus();
        }
        return;
    }
    // Ctrl+Z — undo (works in both modes)
    if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'z' && !e.shiftKey) {
        e.preventDefault();
        previewUndo();
        return;
    }
    if (inPreview && e.target instanceof HTMLSelectElement && e.key !== 'Escape') return;
    if (inPreview && e.key === 'Enter' && e.target.matches('button, summary')) return;
    if (!inPreview && e.target instanceof HTMLButtonElement && !e.target.closest('.rgrid-item')
        && (e.key === 'Enter' || e.key === ' ')) return;

    // Grid mode shortcuts
    if (!inPreview) {
        switch (e.key) {
            case 'ArrowLeft':
                if (hasSelection) {
                    e.preventDefault();
                    let ni = state.selectedIndex - 1;
                    if (ni < 0) ni = state.reviewResults.length - 1;
                    selectGridItem(ni);
                }
                break;
            case 'ArrowRight':
                if (hasSelection) {
                    e.preventDefault();
                    let ni = state.selectedIndex + 1;
                    if (ni >= state.reviewResults.length) ni = 0;
                    selectGridItem(ni);
                }
                break;
            case 'ArrowUp':
                if (hasSelection) {
                    e.preventDefault();
                    const cols = getGridCols();
                    let ni = state.selectedIndex - cols;
                    if (ni < 0) {
                        const total = state.reviewResults.length;
                        const col = state.selectedIndex % cols;
                        ni = total - 1 - ((total - 1 - col) % cols);
                        if (ni >= total) ni = total - 1;
                    }
                    selectGridItem(ni);
                }
                break;
            case 'ArrowDown':
                if (hasSelection) {
                    e.preventDefault();
                    const cols = getGridCols();
                    let ni = state.selectedIndex + cols;
                    if (ni >= state.reviewResults.length) ni = state.selectedIndex % cols;
                    selectGridItem(ni);
                }
                break;
            case 'Enter':
                if (hasSelection) {
                    e.preventDefault();
                    openPreviewOverlay(state.selectedIndex);
                }
                break;
            case 'k': case 'K':
                if (hasSelection) { e.preventDefault(); toggleKeep('keep'); }
                break;
            case 'd': case 'D':
                if (hasSelection) { e.preventDefault(); toggleKeep('discard'); }
                break;
            case '1': if (hasSelection) { e.preventDefault(); overrideGrade('A'); } break;
            case '2': if (hasSelection) { e.preventDefault(); overrideGrade('B'); } break;
            case '3': if (hasSelection) { e.preventDefault(); overrideGrade('C'); } break;
            case '4': if (hasSelection) { e.preventDefault(); overrideGrade('D'); } break;
        }
        return;
    }

    // Preview overlay shortcuts
    if (inPreview) {
        switch (e.key) {
            case 'Escape':
                e.preventDefault();
                if (blindFocus) focusBlindToggle.click();
                else closePreviewOverlay();
                break;
            case 'ArrowLeft':
                e.preventDefault();
                previewNavigate(-1);
                break;
            case 'ArrowRight':
                e.preventDefault();
                previewNavigate(1);
                break;
            case '[':
                e.preventDefault();
                previewNavigateGroup(-1);
                break;
            case ']':
                e.preventDefault();
                previewNavigateGroup(1);
                break;
            case 'p': case 'P':
                e.preventDefault();
                previewToggleKeep('keep');
                break;
            case 'x': case 'X':
                e.preventDefault();
                previewToggleKeep('discard');
                break;
            case 'u': case 'U':
                e.preventDefault();
                previewUndo();
                break;
            case '1': e.preventDefault(); previewOverrideGrade('A'); break;
            case '2': e.preventDefault(); previewOverrideGrade('B'); break;
            case '3': e.preventDefault(); previewOverrideGrade('C'); break;
            case '4': e.preventDefault(); previewOverrideGrade('D'); break;
            case '6': e.preventDefault(); previewTagDefect('闭眼'); break;
            case '7': e.preventDefault(); previewTagDefect('过曝'); break;
            case '8': e.preventDefault(); previewTagDefect('模糊'); break;
            case '9': e.preventDefault(); previewTagDefect('空镜'); break;
        }
    }
});

function getGridCols() {
    const grid = document.getElementById('reviewGrid');
    const items = grid.querySelectorAll('.rgrid-item');
    if (items.length < 2) return 1;
    const firstTop = items[0].getBoundingClientRect().top;
    let cols = 0;
    for (const item of items) {
        if (item.getBoundingClientRect().top === firstTop) cols++;
        else break;
    }
    return cols || 1;
}

// ====== Export ======
function updateExportView() {
    let kept = 0, discarded = 0, manual = Object.keys(state.manualOverrides).length;
    const countsByAction = {keep: {A:0, B:0, C:0, D:0}, discard: {A:0, B:0, C:0, D:0}};

    for (const r of state.results) {
        const action = getEffectiveAction(r);
        const grade = getEffectiveGrade(r);
        if (action === 'keep') kept++;
        else discarded++;
        const grades = countsByAction[action === 'keep' ? 'keep' : 'discard'];
        grades[grade] = (grades[grade] || 0) + 1;
    }

    document.getElementById('exportKept').textContent = kept;
    document.getElementById('exportDiscarded').textContent = discarded;
    document.getElementById('exportManual').textContent = manual;
    const formattedGrades = grades => Object.entries(grades).filter(([, count]) => count)
        .map(([grade, count]) => `${grade} 级 ${count} 张`).join(' / ');
    document.getElementById('exportKeptDetail').textContent = formattedGrades(countsByAction.keep);
    document.getElementById('exportDiscardedDetail').textContent = formattedGrades(countsByAction.discard);
}

function autoSelectBurstBest() {
    if (!state.results.length) return showToast('请先分析照片');
    let applied = 0;
    for (const r of state.results) {
        const review = r.action === 'keep' && ['focus_review', 'closed_eyes_review', 'exposure_review'].includes(r.category);
        if (r.burst_group_id && !r.burst_group_best && (r.burst_group_kind || 'burst') === 'burst'
            && !state.manualOverrides[r.file] && !review) {
            state.manualOverrides[r.file] = { grade: r.grade, action: 'discard', reason: '同组相似' };
            applied++;
        }
    }
    updateStats();
    refreshReviewUI();
    if (applied > 0) {
        showToast(`已标记 ${applied} 张同组相似照片为丢弃`);
    } else {
        showToast('没有可批量标记的连拍照片');
    }
}

async function executeAction(mode, trigger) {
    const dialog = document.getElementById('exportDialog');
    if (!state.results.length || dialog.open) return;

    const labels = {
        xmp: '导出 RAW 评分', copy: '复制照片', move: '移动照片',
        organize_copy: '按等级复制', organize_move: '按等级移动',
    };
    const action = labels[mode];
    const isMove = mode.endsWith('move');
    const title = document.getElementById('exportDialogTitle');
    const status = document.getElementById('exportDialogStatus');
    const counts = document.getElementById('exportDialogCounts');
    const details = document.getElementById('exportDialogIssues');
    const list = document.getElementById('exportDialogIssueList');
    const close = document.getElementById('exportDialogClose');
    const confirm = document.getElementById('exportDialogConfirm');
    const results = state.results.map(row => ({
        file: row.file, grade: getEffectiveGrade(row), action: getEffectiveAction(row),
    }));
    let writing = false;
    const controller = new AbortController();
    const requestExport = async (preview, selection = results) => {
        const response = await fetch('/api/execute', {
            method: 'POST',
            headers: {'Content-Type': 'application/json'},
            body: JSON.stringify({mode, results: selection, preview}),
            signal: controller.signal,
        });
        const data = await response.json();
        if (!response.ok) throw new Error(data.error || '服务未能处理导出');
        return data;
    };
    const renderReport = (data, preview, plan = null) => {
        const count = preview ? data.planned : (data.written ?? data.total);
        const skipped = [...(plan?.skipped || []), ...data.skipped];
        const errors = [...(plan?.errors || []), ...data.errors];
        status.textContent = (preview ? '预计处理 ' : '已完成 ') + count
            + ' 张，跳过 ' + skipped.length + ' 张，失败 ' + errors.length + ' 项。';
        counts.textContent = Object.entries(data.counts).filter(([, n]) => n > 0)
            .map(([group, n]) => group + ' ' + n + ' 张').join(' · ');
        const issues = [...skipped, ...errors];
        details.hidden = !issues.length;
        const entries = document.createDocumentFragment();
        for (const item of issues) {
            const row = document.createElement('li');
            row.textContent = item.file + ' · ' + (item.reason || item.error);
            entries.append(row);
        }
        list.replaceChildren(entries);
    };

    title.textContent = action + ' · 写入前检查';
    status.textContent = '正在检查源文件和目标位置…';
    counts.textContent = '';
    close.textContent = '取消';
    close.disabled = false;
    close.onclick = () => dialog.close();
    details.open = false;
    details.hidden = true;
    list.replaceChildren();
    confirm.hidden = true;
    confirm.disabled = false;
    confirm.classList.toggle('btn-warning', isMove);
    confirm.classList.toggle('btn-primary', !isMove);
    dialog.oncancel = event => {
        if (writing) event.preventDefault();
    };
    dialog.addEventListener('close', () => {
        controller.abort();
        if (!dialog.open) trigger?.focus();
    }, {once: true});
    dialog.showModal();

    try {
        const plan = await requestExport(true);
        if (!dialog.open || controller.signal.aborted) return;
        renderReport(plan, true);
        if (!plan.planned) {
            close.textContent = '关闭';
            return;
        }
        confirm.textContent = '确认' + action;
        confirm.hidden = false;
        const approved = new Set(plan.files);
        confirm.onclick = async () => {
            if (writing) return;
            writing = true;
            confirm.disabled = true;
            close.disabled = true;
            status.textContent = '正在处理照片…';
            try {
                const report = await requestExport(false, results.filter(row => approved.has(row.file)));
                title.textContent = action + ' · 处理结果';
                renderReport(report, false, plan);
            } catch (error) {
                title.textContent = action + ' · 无法获取结果';
                status.textContent = '请检查目标位置后重新预检。' + error.message;
            } finally {
                writing = false;
                close.disabled = false;
                close.textContent = '关闭';
                close.focus();
                confirm.hidden = true;
            }
        };
    } catch (error) {
        if (!dialog.open || controller.signal.aborted) return;
        status.textContent = '预检失败。' + error.message;
        close.textContent = '关闭';
    }
}

// ====== Filter ======
function toggleReviewFilters(open) {
    const sidebar = document.getElementById('reviewSidebar');
    const next = open ?? !sidebar.classList.contains('is-open');
    sidebar.classList.toggle('is-open', next);
    document.getElementById('reviewFiltersToggle').setAttribute('aria-expanded', String(next));
}

function applyReviewFilter(filter) {
    state.currentFilter = filter;
    document.querySelectorAll('.filter-chip, .sidebar-stat').forEach(control => {
        const active = (control.dataset.filter || control.dataset.grade) === filter;
        control.classList.toggle('active', active);
        control.setAttribute('aria-pressed', String(active));
    });
    state.selectedIndex = -1;
    state.reviewIndex = -1;
    if (state.previewOpen) closePreviewOverlay();
    updateTopbarStats();
    renderGrid();
}

document.getElementById('reviewSidebar').addEventListener('click', event => {
    const control = event.target.closest('.filter-chip, .sidebar-stat');
    if (control) applyReviewFilter(control.dataset.filter || control.dataset.grade);
});

// ====== Drag & Drop ======
const dragOverlay = document.getElementById('dragOverlay');
let dragCounter = 0;

['dragenter', 'dragover', 'dragleave', 'drop'].forEach(evt => {
    document.addEventListener(evt, (e) => {
        e.preventDefault();
        e.stopPropagation();
    });
});

document.addEventListener('dragenter', (e) => {
    dragCounter++;
    if (dragCounter === 1 && hasFiles(e.dataTransfer)) {
        dragOverlay.style.display = 'flex';
    }
});

document.addEventListener('dragleave', (e) => {
    dragCounter--;
    if (dragCounter === 0) {
        dragOverlay.style.display = 'none';
    }
});

document.addEventListener('drop', async (e) => {
    dragCounter = 0;
    dragOverlay.style.display = 'none';
    await handleDrop(e);
});

function hasFiles(dt) {
    if (!dt || !dt.types) return false;
    return [...dt.types].some(t => t === 'Files' || t === 'application/x-moz-file');
}

async function handleDrop(e) {
    const items = [...e.dataTransfer.items].filter(i => i.kind === 'file');
    if (items.length === 0) return;

    // Detect directory drops — these can't provide absolute paths in modern Chrome
    let isDirectory = false;
    let dirName = '';

    for (const item of items) {
        if (item.webkitGetAsEntry) {
            const entry = item.webkitGetAsEntry();
            if (entry && entry.isDirectory) {
                isDirectory = true;
                dirName = entry.name;
                // Count files in the directory
                try {
                    const dirFiles = await readDirEntry(entry);
                    showToast(`检测到文件夹「${dirName}」，包含 ${dirFiles.length} 个文件。请在弹出的对话框中选择同一文件夹。`);
                } catch(e) {
                    showToast(`检测到文件夹「${dirName}」。请在弹出的对话框中选择该文件夹。`);
                }
                break;
            }
        } else if (item.getAsFileSystemHandle) {
            try {
                const handle = await item.getAsFileSystemHandle();
                if (handle.kind === 'directory') {
                    isDirectory = true;
                    dirName = handle.name;
                    showToast(`检测到文件夹「${dirName}」。请在弹出的对话框中选择该文件夹。`);
                    break;
                }
            } catch(e) {}
        }
    }

    if (isDirectory) {
        // Can't reliably get absolute paths from drag-drop folders.
        // Open native folder picker — user confirms the folder.
        setTimeout(() => selectFolder(), 400);
        return;
    }

    // Individual file drop — extract common parent folder and load all images
    const files = [...e.dataTransfer.files];
    const paths = files.map(f => f.path).filter(Boolean);

    if (paths.length > 0) {
        // Find common parent folder from all dropped files
        const sep = paths[0].includes('\\') ? '\\' : '/';
        const parts = paths.map(p => p.split(sep));
        const minLen = Math.min(...parts.map(p => p.length));
        let commonIdx = 0;
        for (let i = 0; i < minLen; i++) {
            const seg = parts[0][i];
            if (parts.every(p => p[i] === seg)) commonIdx = i + 1;
            else break;
        }
        const commonFolder = parts[0].slice(0, commonIdx).join(sep) || sep;
        await loadFolder(commonFolder);
    } else {
        // Try items.getAsFile() as fallback
        const fallbackFiles = [];
        for (const item of items) {
            const file = item.getAsFile();
            if (file && file.path) fallbackFiles.push(file.path);
        }
        if (fallbackFiles.length > 0) {
            const sep = fallbackFiles[0].includes('\\') ? '\\' : '/';
            const parts = fallbackFiles.map(p => p.split(sep));
            const minLen = Math.min(...parts.map(p => p.length));
            let commonIdx = 0;
            for (let i = 0; i < minLen; i++) {
                const seg = parts[0][i];
                if (parts.every(p => p[i] === seg)) commonIdx = i + 1;
                else break;
            }
            const commonFolder = parts[0].slice(0, commonIdx).join(sep) || sep;
            await loadFolder(commonFolder);
        } else {
            showToast(`检测到 ${files.length} 个文件但无法获取路径。请使用"选择文件"按钮。`);
        }
    }
}

// ====== Toast ======
let toastTimer;
function showToast(msg) {
    const existing = document.querySelector('.toast');
    if (existing) existing.remove();
    clearTimeout(toastTimer);
    const toast = document.createElement('div');
    toast.className = 'toast';
    toast.setAttribute('role', 'status');
    toast.textContent = msg;
    document.body.appendChild(toast);
    toastTimer = setTimeout(() => toast.remove(), 2500);
}

// ====== Local selection preferences ======
let preferenceWrites = Promise.resolve();
let activeFocusPair = null;
let blindFocus = null;
const focusBlindToggle = document.getElementById('focusBlindToggle');

function setBlindFocus(active) {
    blindFocus = active;
    const overlay = document.getElementById('previewOverlay');
    overlay.classList.toggle('blind-focus', Boolean(active));
    overlay.setAttribute('aria-labelledby', active ? 'focusBlindToggle' : 'previewFilename');
    focusBlindToggle.textContent = active ? '退出盲选' : '盲选';
}

focusBlindToggle.addEventListener('click', () => {
    if (blindFocus) {
        setBlindFocus(false);
    } else {
        if (!activeFocusPair) return;
        const members = [activeFocusPair.left, activeFocusPair.right].sort();
        const draw = crypto.getRandomValues(new Uint8Array(1))[0] & 1;
        setBlindFocus({key: JSON.stringify(members), shownA: members[draw]});
    }
    loadFocusReview();
});
let pairFeedbackPending = false;
const skippedPairs = new Set();
const focusPreference = document.getElementById('focusPreference');

function renderFocusPreference() {
    const key = activeFocusPair && JSON.stringify([activeFocusPair.left, activeFocusPair.right].sort());
    focusPreference.hidden = !key || (!blindFocus && skippedPairs.has(key)) || !state.preferenceSettings?.enabled;
    focusBlindToggle.disabled = !activeFocusPair && !blindFocus;
    focusPreference.querySelector('[data-pair-choice="left"]').textContent = blindFocus ? '图 A 更好' : '当前更好';
    focusPreference.querySelector('[data-pair-choice="right"]').textContent = blindFocus ? '图 B 更好' : '对比图更好';
    focusPreference.querySelectorAll('button').forEach(button => {
        button.setAttribute('aria-disabled', String(pairFeedbackPending));
    });
    if (!pairFeedbackPending) document.getElementById('focusPreferenceStatus').textContent = '';
}

function queuePairFeedback(pair, undo = null) {
    if (pairFeedbackPending) return;
    pairFeedbackPending = true;
    renderFocusPreference();
    const output = document.getElementById('focusPreferenceStatus');
    output.textContent = '正在保存比较…';
    const historyIndex = state.undoHistory.length;
    const undoEntry = undo && state.undoHistory.at(-1);
    preferenceWrites = preferenceWrites.then(async () => {
        const result = await preferenceRequest('/pair', undo ? {...pair, undo} : pair);
        state.preferenceSettings = result.status;
        updatePreferenceControls();
        if (!result.recorded) {
            if (undo) state.undoHistory = state.undoHistory.filter(entry => entry !== undoEntry);
            throw new Error(undo ? '比较已变更或学习已暂停' : '偏好学习已暂停');
        }
        if (!undo && pair.value === 'skip') {
            setBlindFocus(false);
            loadFocusReview();
            showToast('已跳过本次盲选');
            return;
        }
        if (undo) state.undoHistory = state.undoHistory.filter(entry => entry !== undoEntry);
        else state.undoHistory.splice(historyIndex, 0, {pair, undo: result.undo});
        await refreshPreferenceRecommendations();
        showToast(undo ? '已撤销双图偏好' : '已记录双图偏好');
    }).catch(error => showToast(error.message || '无法保存双图比较')).finally(() => {
        pairFeedbackPending = false;
        renderFocusPreference();
    });
}

focusPreference.addEventListener('click', event => {
    const choice = event.target.closest('[data-pair-choice]')?.dataset.pairChoice;
    if (!choice || !activeFocusPair || pairFeedbackPending) return;
    if (choice === 'skip') {
        if (blindFocus) {
            queuePairFeedback({...activeFocusPair, value: choice});
            return;
        }
        skippedPairs.add(JSON.stringify([activeFocusPair.left, activeFocusPair.right].sort()));
        renderFocusPreference();
        return;
    }
    queuePairFeedback({...activeFocusPair, value: choice});
});
const learnPreferences = document.getElementById('learnPreferences');
const resetPreferences = document.getElementById('resetPreferences');

function explicitDecision(override) {
    if (!override || override.reason === '同组相似') return null;
    if (override.reason && override.action === 'discard') return 'technical_discard';
    return override.action;
}

function preferenceCandidate(members) {
    if (members.some(row => state.groupFavorites.has(row.file))) return null;
    const baseline = members.find(row => row.burst_group_best);
    const file = baseline && state.preferenceRecommendations[baseline.file];
    const decision = typeof file === 'string' && explicitDecision(state.manualOverrides[file]);
    return typeof file === 'string' && decision !== 'discard' && decision !== 'technical_discard'
        ? file : null;
}

function updatePreferenceControls() {
    const status = state.preferenceSettings;
    if (!status) return;
    learnPreferences.checked = status.enabled;
    learnPreferences.disabled = false;
    resetPreferences.disabled = !(status.decisions || status.favorites || status.pairs || status.blind_feedback);
    const count = status.groups[state.profile] || 0;
    const message = status.enabled
        ? `当前拍摄类型已学习 ${count} 个连拍组${count < status.minimum_groups ? `，还需 ${status.minimum_groups - count} 个有效组` : ''}。仅参考同题材最近 200 个有效组。`
        : '已暂停记录和推荐，已有学习记录保留。';
    document.getElementById('preferenceStatus').textContent = message;
}

async function preferenceRequest(path = '', payload = null) {
    const response = await fetch('/api/preferences' + path, payload === null ? undefined : {
        method: 'POST',
        headers: {'Content-Type': 'application/json'},
        body: JSON.stringify(payload),
        keepalive: path === '/choice',
    });
    const result = await response.json();
    if (!response.ok) throw new Error(result.error);
    return result;
}

async function refreshPreferenceRecommendations() {
    try {
        const result = await preferenceRequest('/recommendations');
        state.preferenceRecommendations = result.recommendations || {};
        state.preferenceDiagnostics = result.diagnostics || {};
    } catch {
        state.preferenceRecommendations = {};
        state.preferenceDiagnostics = {};
    }
}

function recordPreference(file, kind, value) {
    preferenceWrites = preferenceWrites.then(async () => {
        state.preferenceSettings = await preferenceRequest('/choice', {file, kind, value});
        updatePreferenceControls();
        if (Object.values(state.preferenceSettings.groups).some(count => count >= state.preferenceSettings.minimum_groups)
            || Object.keys(state.preferenceRecommendations).length) {
            await refreshPreferenceRecommendations();
            const row = state.previewOpen && state.previewResults[state.previewIndex];
            if (row) updateBurstPanel(row);
        }
    }).catch(() => showToast('本次选择未写入偏好记录'));
}

async function changePreferences(payload) {
    learnPreferences.disabled = true;
    resetPreferences.disabled = true;
    try {
        await preferenceWrites;
        state.preferenceSettings = await preferenceRequest('', payload);
        await refreshPreferenceRecommendations();
        renderFocusPreference();
        if (payload.reset) showToast('已清空学习记录');
    } catch {
        showToast('无法更新本地偏好设置');
    } finally {
        updatePreferenceControls();
    }
}
learnPreferences.addEventListener('change', () => changePreferences({enabled: learnPreferences.checked}));
resetPreferences.addEventListener('click', () => {
    if (window.confirm('清空本地学习记录？项目里的人工标记和组内首选会保留。')) {
        changePreferences({reset: true});
    }
});
preferenceRequest().then(status => {
    state.preferenceSettings = status;
    updatePreferenceControls();
}).catch(() => {
    document.getElementById('preferenceStatus').textContent = '暂时无法读取本地偏好。';
});

// ====== Init ======
async function loadModelStatus() {
    const summary = document.getElementById('modelStatusSummary');
    const list = document.getElementById('modelStatusList');
    const names = {face: '人脸关键点', yunet: '人像小脸', aesthetic: '美学评分',
        animal: '动物检测', eye: '眼睛开合', bird_detector: '鸟类检测',
        bird_pose: '鸟眼定位', animal_pose: '动物眼位'};
    try {
        const response = await fetch('/api/models');
        if (!response.ok) throw new Error('Model status unavailable');
        const models = await response.json();
        const missing = Object.values(models).filter(model => !model.available).length;
        summary.textContent = missing ? `模型（${missing} 项不可用）` : '模型可用';
        list.replaceChildren(...Object.entries(names).map(([key, label]) => {
            const model = models[key];
            const li = document.createElement('li');
            li.textContent = `${label} · ${model?.loaded ? '已加载' : model?.available ? '已安装' : '不可用'}`;
            if (model?.path) li.title = model.path;
            return li;
        }));
    } catch {
        list.firstElementChild.textContent = '暂时无法读取模型状态';
    }
}
document.getElementById('modelStatus').addEventListener('toggle', event => {
    if (event.currentTarget.open) loadModelStatus();
});
loadModelStatus();
(async function checkLLM() {
    try {
        const resp = await fetch('/api/check_llm');
        const data = await resp.json();
        state.llmConfigured = data.configured;
    } catch(e) {}
})();
switchView('workbench');
