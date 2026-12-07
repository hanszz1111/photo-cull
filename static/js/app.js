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
    reviewMode: 'grid',   // 'grid' (主页面) or 'detail' (精筛)
    totalSize: 0,          // total bytes of all photos
    manualOverrides: {},   // {file: {grade, action}} — human changes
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
    const rv = document.getElementById('viewReview');
    if (rv) rv.classList.remove('mode-grid', 'mode-detail');

    if (name === 'workbench') {
        headerTitle.textContent = '工作台';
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
        const resp = await fetch(`/api/project/load/${encodeURIComponent(filename)}`);
        const data = await resp.json();
        if (data.error) { showToast('加载失败: ' + data.error); return; }
        state.results = data.results || [];
        state.folder = data.folder || '';
        const overrides = data.manual_overrides || {};
        const reviewed = new Set(data.reviewed_files || []);
        const filenameCounts = new Map();
        for (const r of state.results) {
            filenameCounts.set(r.filename, (filenameCounts.get(r.filename) || 0) + 1);
        }
        state.manualOverrides = {};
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
    input.accept = 'image/*,.arw,.cr2,.cr3,.dng,.nef,.orf,.pef,.raf,.rw2,.srw,.heic,.heif';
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
    state.photos = [];
    state.totalSize = 0;
    state.manualOverrides = {};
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
    state.photos = [];
    state.totalSize = 0;
    state.manualOverrides = {};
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
    state.cancelRequested = false;
    state.results = [];
    state.grades = {A:0,B:0,C:0,D:0};
    state.manualOverrides = {};
    state.undoHistory = [];
    state.reviewedFiles = new Set();

    switchView('analyzing');
    document.getElementById('btnCancelAnalyze').style.display = '';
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
                const cacheHits = (rd.progress && rd.progress.cache_hits) || 0;
                const cacheText = cacheHits ? ` · 缓存加速 ${cacheHits} 张` : '';
                const errorCount = (rd.progress && rd.progress.error_count) || 0;
                const errorText = errorCount ? ` · ${errorCount} 项失败，可从工作台续跑` : '';
                showToast(`分析完成：${finalGrades.A}A ${finalGrades.B}B ${finalGrades.C}C ${finalGrades.D}D${cacheText}${errorText}`);
                state.analyzing = false;
                document.getElementById('btnCancelAnalyze').style.display = 'none';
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
    } else if (f === 'dark') {
        filtered = filtered.filter(r => (r.brightness || 128) < 15 || (r.brightness || 128) > 245);
    } else if (f === 'underexposed') {
        filtered = filtered.filter(r => r.exposure_analysis && r.exposure_analysis.verdict === 'underexposed');
    } else if (f === 'overexposed') {
        filtered = filtered.filter(r => r.exposure_analysis && r.exposure_analysis.verdict === 'overexposed');
    } else if (f === 'empty') {
        filtered = filtered.filter(r => r.empty_scene && r.empty_scene.is_empty);
    } else if (f === 'burst') {
        filtered = filtered.filter(r => r.burst_group_id);
    } else if (f === 'burst_c') {
        filtered = filtered.filter(r => r.burst_group_id && !r.burst_group_best
            && r.burst_group_kind !== 'similar' && getEffectiveGrade(r) === 'C');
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

// ====== Filmstrip Rendering ======
function renderFilmstrip() {
    const strip = document.getElementById('reviewFilmstrip');
    strip.innerHTML = '';

    const filtered = getFilteredResults();
    state.reviewResults = filtered;

    if (filtered.length === 0) {
        strip.innerHTML = '<div class="filmstrip-empty">无匹配照片</div>';
        return;
    }

    // 断开旧 film observer
    if (_filmObserver) { _filmObserver.disconnect(); _filmObserver = null; }

    // 胶片条缩略图懒加载
    _filmObserver = new IntersectionObserver((entries) => {
        for (const entry of entries) {
            if (entry.isIntersecting) {
                const img = entry.target;
                const file = img.getAttribute('data-film-src');
                if (file && img.src.startsWith('data:image/svg')) {
                    _filmObserver.unobserve(img);
                    _loadSingleThumb(img, file);
                }
            }
        }
    }, { rootMargin: '100px' });

    for (let i = 0; i < filtered.length; i++) {
        const r = filtered[i];
        const item = createFilmstripItem(r, state.reviewResults.indexOf(r));
        if (r.burst_group_id) {
            const badge = document.createElement('span');
            badge.className = 'filmstrip-group-badge';
            badge.textContent = r.burst_group_size;
            item.appendChild(badge);
        }
        const img = item.querySelector('img');
        if (img && img.getAttribute('data-film-src')) {
            _filmObserver.observe(img);
        }
        strip.appendChild(item);
    }
}

function createFilmstripItem(r, idx) {
    const div = document.createElement('div');
    const effGrade = getEffectiveGrade(r);
    const override = state.manualOverrides[r.file];
    const overridden = !!override;
    const isSimilar = override && override.reason === '同组相似';

    div.className = `filmstrip-item grade-${effGrade}${overridden ? ' manual-override' : ''}${isSimilar ? ' similar-photo' : ''}`;
    if (state.selectedIndex === idx) div.classList.add('active');
    div.setAttribute('data-file', r.file);
    div.setAttribute('data-idx', idx);
    div.title = r.filename;
    div.onclick = (e) => {
        e.stopPropagation();
        selectFilmstripItem(idx);
    };

    const img = document.createElement('img');
    img.src = 'data:image/svg+xml,<svg xmlns="http://www.w3.org/2000/svg" width="52" height="78" fill="%232a2a38"><rect width="52" height="78"/></svg>';
    img.setAttribute('data-film-src', r.file);
    div.appendChild(img);

    // Mini indicator dots
    const blurred = getFocusStatus(r) === 'blurred';
    if ((r.face_count || 0) > 0) {
        const dot = document.createElement('div');
        dot.className = 'filmstrip-dot face';
        div.appendChild(dot);
    }
    if (blurred) {
        const dot = document.createElement('div');
        dot.className = 'filmstrip-dot blur';
        if ((r.face_count || 0) > 0) dot.style.right = '10px';
        div.appendChild(dot);
    }
    if (r.exposure_analysis && r.exposure_analysis.verdict !== 'normal') {
        const dot = document.createElement('div');
        dot.className = 'filmstrip-dot exposure';
        dot.style.right = ((r.face_count || 0) > 0 ? 10 : 3) + (blurred ? 7 : 0) + 'px';
        div.appendChild(dot);
    }
    if (r.empty_scene && r.empty_scene.is_empty) {
        const dot = document.createElement('div');
        dot.className = 'filmstrip-dot empty';
        dot.style.right = '10px';
        dot.style.top = '10px';
        div.appendChild(dot);
    }
    // Eye closed indicator
    if (hasClosedEye(r)) {
        const dot = document.createElement('div');
        dot.className = 'filmstrip-dot eye-closed';
        dot.style.right = '10px';
        dot.style.bottom = '10px';
        dot.title = '闭眼';
        div.appendChild(dot);
    }

    return div;
}

function createFilmstripStack(group, startIdx) {
    const stack = document.createElement('div');
    const count = group.length;
    // Stack container: first photo full width, rest peek 5px each from right
    const itemW = 52;
    const offsetPer = 5;
    const totalW = itemW + (count - 1) * offsetPer + 14;
    stack.className = 'filmstrip-stack';
    stack.style.width = totalW + 'px';
    stack.title = `同组 ${group[0].burst_group_id}: ${count} 张照片`;
    stack.setAttribute('data-idx', startIdx);
    stack.onclick = (e) => {
        e.stopPropagation();
        selectFilmstripItem(startIdx);
    };

    if (state.selectedIndex >= startIdx && state.selectedIndex < startIdx + count) {
        stack.classList.add('active');
    }

    for (let i = 0; i < Math.min(count, 4); i++) {
        const r = group[i];
        const effGrade = getEffectiveGrade(r);
        const div = document.createElement('div');
        div.className = `filmstrip-item grade-${effGrade}`;
        const img = document.createElement('img');
        img.src = 'data:image/svg+xml,<svg xmlns="http://www.w3.org/2000/svg" width="52" height="78" fill="%232a2a38"><rect width="52" height="78"/></svg>';
        img.setAttribute('data-film-src', r.file);
        div.appendChild(img);
        stack.appendChild(div);
    }

    const label = document.createElement('div');
    label.className = 'filmstrip-stack-label';
    label.textContent = count;
    stack.appendChild(label);

    return stack;
}

function selectFilmstripItem(idx) {
    if (!state.previewOpen) {
        selectGridItem(idx);
        return;
    }
    // In preview overlay: navigate
    state.previewIndex = idx;
    state.selectedIndex = idx;
    const r = state.reviewResults[idx];
    if (!r) return;
    state.reviewedFiles.add(r.file);
    loadPreviewImage(r);
    updatePreviewUI(r);
    updateBurstPanel(r);
    updateReviewProgress();
}

function updateSidebar(r, idx) {
    // Show detail section
    document.getElementById('sidebarDetail').style.display = '';
    document.getElementById('detailName').textContent = r.filename;
    document.getElementById('detailNavPos').textContent = `${idx + 1} / ${state.reviewResults.length}`;

    const effGrade = getEffectiveGrade(r);
    const effAction = getEffectiveAction(r);
    const override = state.manualOverrides[r.file];
    const overridden = !!override;

    // Metrics
    const reasons = (r.reasons && r.reasons[0] !== '正常') ? r.reasons : [];
    const metricsHtml = [
        `<span class="detail-metric">⭐ AI: ${r.ai_score}</span>`,
        `<span class="detail-metric">📐 全图清晰: ${r.sharpness}</span>`,
        `<span class="detail-metric">💡 亮度: ${r.brightness}</span>`,
        `<span class="detail-metric">🏷️ ${effGrade}${overridden ? '*' : ''}</span>`,
        `<span class="detail-metric">👤 ${r.face_count || 0}</span>`,
        `<span class="detail-metric">📏 ${r.width}x${r.height}</span>`,
    ];
    if (r.exposure_analysis) {
        const e = r.exposure_analysis;
        if (e.verdict === 'underexposed') {
            const sevMap = {mild:'轻微', moderate:'中度', severe:'严重'};
            metricsHtml.push(`<span class="detail-metric warn">⚠️ ${sevMap[e.severity]||''}欠曝</span>`);
        } else if (e.verdict === 'overexposed') {
            const sevMap = {mild:'轻微', moderate:'中度', severe:'严重'};
            metricsHtml.push(`<span class="detail-metric warn">⚠️ ${sevMap[e.severity]||''}过曝</span>`);
        }
    }
    if (r.empty_scene && r.empty_scene.is_empty) {
        metricsHtml.push(`<span class="detail-metric warn">🏜️ 空镜</span>`);
    }
    if (r.burst_group_id) {
        metricsHtml.push(`<span class="detail-metric">📸 同组${r.burst_group_size}张(#${r.burst_group_rank})</span>`);
        if (r.burst_group_best) {
            metricsHtml.push(`<span class="detail-metric" style="color:var(--green)">🏆 最佳</span>`);
        }
    }
    if ((r.animals || []).some(a => a.class_name === 'bird' && a.focus_assessable === false)) {
        metricsHtml.push('<span class="detail-metric warn">鸟体太小，清晰度需查看原图复核</span>');
    }
    if (override && override.reason === '同组相似') {
        metricsHtml.push(`<span class="detail-metric warn">🔗 同组相似</span>`);
    }
    if (reasons.length) {
        metricsHtml.push(`<span class="detail-metric warn">⚠️ ${reasons.join(', ')}</span>`);
    }
    // Content type chip
    if (r.content_type) {
        const ctIcons = {portrait:'👤 人像', group_photo:'👥 合影', casual_portrait:'🧑 生活',
                         landscape:'🏔️ 风景', architecture:'🏛️ 建筑', night:'🌙 夜景',
                         macro:'🔍 微距', document:'📄 文档', flat_empty:'⬜ 空镜', general:'📷 通用'};
        const ctLabel = ctIcons[r.content_type] || r.content_type;
        metricsHtml.push(`<span class="detail-metric ct-chip">${ctLabel}</span>`);
    }
    // Category chip
    const catLabels = {
        'selected':'⭐ 精选', 'poor':'🟡 较差', 'blurred':'🔴 主体模糊', 'focus_review':'🟡 对焦待复核',
        'closed_eyes':'🔴 闭眼', 'overexposed':'🟠 过曝', 'underexposed':'🟣 欠曝',
        'duplicates':'🔵 重复', 'empty':'🔷 空镜', 'waste':'⛔ 废片'
    };
    const cat = r.category || 'selected';
    if (r.category && r.category !== 'selected') {
        metricsHtml.push(`<span class="detail-metric warn">${catLabels[cat] || cat}</span>`);
    }
    if (r.is_batch_adjusted) {
        metricsHtml.push(`<span class="detail-metric" style="color:var(--accent)" title="来自批次百分位调整">📊 批次调整</span>`);
    }
    // Per-face eye state detail (v5.3)
    const faces = r.faces || [];
    for (let fi = 0; fi < faces.length; fi++) {
        const f = faces[fi];
        const lbl = faces.length > 1 ? `人脸${fi + 1}` : '人脸';
        let eyeStatus = '';
        if (f.ocec_is_closed) {
            eyeStatus = '🔴 闭眼';
        } else if (f.ocec_consensus === 'high') {
            eyeStatus = '🟢 睁眼';
        } else if (f.ocec_open_score !== undefined) {
            const score = f.ocec_open_score;
            if (score >= 70) eyeStatus = '🟢 睁眼';
            else if (score >= 40) eyeStatus = '🟡 半睁';
            else eyeStatus = '🔴 闭眼';
        } else {
            const es = f.eye_score || 0;
            if (es >= 70) eyeStatus = '🟢 睁眼';
            else if (es >= 40) eyeStatus = '🟡 半睁';
            else if (es > 0) eyeStatus = '🔴 闭眼';
        }
        if (eyeStatus) {
            metricsHtml.push(`<span class="detail-metric">👁️ ${lbl}: ${eyeStatus}</span>`);
        }
    }
    document.getElementById('detailMetrics').innerHTML = metricsHtml.join('');

    // Grade buttons
    document.querySelectorAll('.grade-btn').forEach(b => b.classList.remove('active'));
    const activeGrade = document.querySelector(`.grade-btn.${effGrade}`);
    if (activeGrade) activeGrade.classList.add('active');

    // Keep/Discard buttons
    const btnKeep = document.getElementById('btnKeep');
    const btnDiscard = document.getElementById('btnDiscard');
    if (effAction === 'keep') {
        btnKeep.style.background = 'var(--green)'; btnKeep.style.color = '#000';
        btnDiscard.style.background = 'var(--bg-card)'; btnDiscard.style.color = 'var(--text-secondary)';
    } else {
        btnKeep.style.background = 'var(--bg-card)'; btnKeep.style.color = 'var(--text-secondary)';
        btnDiscard.style.background = 'var(--red)'; btnDiscard.style.color = '#fff';
    }

    // LLM review button: show if key configured and not empty/flat content
    const ct = r.content_type || '';
    const llmBtn = document.getElementById('btnLLMReview');
    const llmResult = document.getElementById('llmResult');
    if (state.llmConfigured && ct !== 'flat_empty' && ct !== 'document') {
        llmBtn.style.display = '';
    } else {
        llmBtn.style.display = 'none';
    }
    llmResult.style.display = 'none';
    llmResult.innerHTML = '';
}

// ====== Image Viewer (zoom/pan) ======
const viewerState = {
    scale: 1,
    fitScale: 1,
    translateX: 0,
    translateY: 0,
    naturalW: 0,
    naturalH: 0,
    isDragging: false,
    dragStartX: 0,
    dragStartY: 0,
    lastTX: 0,
    lastTY: 0,
    loaded: false,
};

function getViewer() { return document.getElementById('imageViewer'); }
function getViewerImg() { return document.getElementById('reviewMainImage'); }

function viewerUpdateTransform() {
    const img = getViewerImg();
    img.style.transform = `translate(${viewerState.translateX}px, ${viewerState.translateY}px) scale(${viewerState.scale})`;
    document.getElementById('viewerZoomPct').textContent = Math.round(viewerState.scale * 100) + '%';
}

function viewerFit() {
    const viewer = getViewer();
    if (!viewer || !viewerState.loaded) return;
    const vw = viewer.clientWidth, vh = viewer.clientHeight;
    if (!vw || !vh) { requestAnimationFrame(viewerFit); return; }
    const iw = viewerState.naturalW, ih = viewerState.naturalH;
    if (!iw || !ih) return;
    viewerState.fitScale = Math.min(vw / iw, vh / ih, 1);
    viewerState.scale = viewerState.fitScale;
    viewerState.translateX = (vw - iw * viewerState.scale) / 2;
    viewerState.translateY = (vh - ih * viewerState.scale) / 2;
    viewerUpdateTransform();

    // Preload adjacent images in background for instant navigation
    setTimeout(() => preloadAdjacent(state.reviewIndex), 100);
}

function viewerActual() {
    const viewer = getViewer();
    if (!viewer || !viewerState.loaded) return;
    const iw = viewerState.naturalW, ih = viewerState.naturalH;
    viewerState.scale = 1;
    viewerState.translateX = (viewer.clientWidth - iw) / 2;
    viewerState.translateY = (viewer.clientHeight - ih) / 2;
    viewerUpdateTransform();
}

function viewerZoomAt(cx, cy, delta) {
    if (!viewerState.loaded) return;
    const oldScale = viewerState.scale;
    if (oldScale <= 0) return;
    const newScale = Math.min(5, Math.max(0.1, oldScale * (1 + delta)));
    if (newScale === oldScale) return;
    const sc = newScale / oldScale;
    viewerState.translateX = cx - (cx - viewerState.translateX) * sc;
    viewerState.translateY = cy - (cy - viewerState.translateY) * sc;
    viewerState.scale = newScale;
    viewerUpdateTransform();
}

function viewerZoomIn() {
    const v = getViewer();
    if (v) viewerZoomAt(v.clientWidth / 2, v.clientHeight / 2, 0.25);
}
function viewerZoomOut() {
    const v = getViewer();
    if (v) viewerZoomAt(v.clientWidth / 2, v.clientHeight / 2, -0.2);
}

let _viewerLoadId = 0;

function viewerLoadImage(r) {
    const viewer = getViewer();
    const img = getViewerImg();
    const emptyEl = document.getElementById('reviewImageEmpty');

    _viewerLoadId++;
    const myLoadId = _viewerLoadId;
    let fullLoaded = false;

    // Reset state
    viewerState.loaded = false;
    viewerState.scale = 1;
    viewerState.fitScale = 1;
    viewerState.translateX = 0;
    viewerState.translateY = 0;
    viewerState.isDragging = false;
    viewerState.naturalW = 0;
    viewerState.naturalH = 0;

    emptyEl.style.display = 'none';
    viewer.style.display = '';
    img.style.display = '';
    img.style.transform = '';

    const onReady = function() {
        if (myLoadId !== _viewerLoadId) return;
        viewerState.naturalW = img.naturalWidth;
        viewerState.naturalH = img.naturalHeight;
        viewerState.loaded = true;
        viewerFit();
        // Schedule adjacent preloads after this image is settled
        setTimeout(() => preloadAdjacent(state.reviewIndex), 200);
    };

    // Phase 1: load thumbnail instantly for immediate interaction
    img.onload = null;
    img.onerror = null;
    fetch(`/api/thumbnail_full?file=${encodeURIComponent(r.file)}`)
        .then(resp => resp.json())
        .then(data => {
            if (myLoadId !== _viewerLoadId) return;
            if (data.base64) {
                img.src = 'data:image/jpeg;base64,' + data.base64;
                // thumbnail is small — wait for it to decode, then fit
                const onThumb = function() {
                    if (myLoadId !== _viewerLoadId || fullLoaded) return;
                    onReady();
                };
                if (img.decode) img.decode().then(onThumb, onThumb);
                else onThumb();
            }
            // Phase 2: upgrade to full resolution in background
            const full = new Image();
            full.onload = function() {
                if (myLoadId !== _viewerLoadId) return;
                fullLoaded = true;
                img.src = full.src;
                if (img.decode) {
                    img.decode().then(onReady, onReady);
                } else {
                    onReady();
                }
            };
            full.src = `/api/image?file=${encodeURIComponent(r.file)}`;
        })
        .catch(() => {
            if (myLoadId !== _viewerLoadId) return;
            // Thumbnail failed — try full image directly
            img.onload = function() {
                if (myLoadId !== _viewerLoadId) return;
                if (img.decode) img.decode().then(onReady, onReady);
                else onReady();
            };
            img.onerror = function() {
                if (myLoadId !== _viewerLoadId) return;
                emptyEl.textContent = '图片加载失败';
                emptyEl.style.display = '';
                viewer.style.display = 'none';
            };
            img.src = `/api/image?file=${encodeURIComponent(r.file)}`;
        });
}

function preloadAdjacent(idx) {
    const results = state.reviewResults;
    if (!results || results.length <= 1) return;
    const nextIdx = (idx + 1) % results.length;
    const prevIdx = (idx - 1 + results.length) % results.length;
    [nextIdx, prevIdx].forEach(i => {
        if (i !== idx) {
            const r = results[i];
            if (r && !r._preloaded) {
                r._preloaded = true;
                const pre = new Image();
                pre.src = `/api/image?file=${encodeURIComponent(r.file)}`;
            }
        }
    });
}

function viewerReset() {
    _viewerLoadId++;
    viewerState.loaded = false;
    viewerState.scale = 1;
    viewerState.fitScale = 1;
    viewerState.translateX = 0;
    viewerState.translateY = 0;
    viewerState.isDragging = false;
    const img = getViewerImg();
    img.onload = null;
    img.onerror = null;
    img.src = '';
    img.style.transform = '';
    img.style.display = 'none';
    const viewer = getViewer();
    if (viewer) viewer.style.display = 'none';
    document.getElementById('reviewImageEmpty').style.display = '';
    document.getElementById('reviewImageEmpty').textContent = '点击下方缩略图查看照片';
}

// Viewer mouse/touch events
function initViewer() {
    const viewer = getViewer();
    if (!viewer || viewer._viewerInited) return;
    viewer._viewerInited = true;

    // Mouse wheel zoom
    viewer.addEventListener('wheel', (e) => {
        if (!viewerState.loaded || viewerState.fitScale === 0) return;
        e.preventDefault();
        const rect = viewer.getBoundingClientRect();
        const cx = e.clientX - rect.left, cy = e.clientY - rect.top;
        viewerZoomAt(cx, cy, e.deltaY > 0 ? -0.15 : 0.15);
    }, { passive: false });

    // Drag to pan
    viewer.addEventListener('mousedown', (e) => {
        if (e.button !== 0 || !viewerState.loaded) return;
        viewerState.isDragging = true;
        viewerState.dragStartX = e.clientX;
        viewerState.dragStartY = e.clientY;
        viewerState.lastTX = viewerState.translateX;
        viewerState.lastTY = viewerState.translateY;
        viewer.classList.add('dragging');
        e.preventDefault();
    });
    document.addEventListener('mousemove', (e) => {
        if (!viewerState.isDragging) return;
        viewerState.translateX = viewerState.lastTX + (e.clientX - viewerState.dragStartX);
        viewerState.translateY = viewerState.lastTY + (e.clientY - viewerState.dragStartY);
        viewerUpdateTransform();
    });
    document.addEventListener('mouseup', () => {
        if (viewerState.isDragging) {
            viewerState.isDragging = false;
            viewer.classList.remove('dragging');
        }
    });

    // Double-click toggle fit/actual
    viewer.addEventListener('dblclick', (e) => {
        if (!viewerState.loaded || viewerState.fitScale === 0) return;
        if (Math.abs(viewerState.scale - viewerState.fitScale) < 0.01) {
            viewerActual();
        } else {
            viewerFit();
        }
    });

    // Resize → re-fit
    window.addEventListener('resize', () => {
        if (viewerState.loaded && viewerState.fitScale > 0
            && document.getElementById('viewReview').classList.contains('mode-detail')) {
            viewerFit();
        }
    });
}

// ====== Mode Toggle ======
function updateModeUI() {
    const icon = document.getElementById('btnToggleModeIcon');
    const label = document.getElementById('btnToggleModeLabel');
    if (state.reviewMode === 'grid') {
        icon.textContent = '⊞';
        label.textContent = '网格';
    } else {
        icon.textContent = '▣';
        label.textContent = '精筛';
    }
}

function refreshReviewUI() {
    renderGrid();
    updateTopbarStats();
    updateReviewProgress();
}

function toggleReviewMode() {
    const rv = document.getElementById('viewReview');
    if (state.reviewMode === 'grid') {
        state.reviewMode = 'detail';
        updateModeUI();
        rv.classList.remove('mode-grid');
        rv.classList.add('mode-detail');
        document.body.style.overflow = 'hidden';
        const gridEl = document.getElementById('reviewGrid');
        if (gridEl) gridEl.style.display = 'none';
        renderFilmstrip();
        if (state.selectedIndex >= 0 && state.reviewResults.length > 0) {
            selectFilmstripItem(state.selectedIndex);
        }
    } else {
        state.reviewMode = 'grid';
        updateModeUI();
        rv.classList.remove('mode-detail');
        rv.classList.add('mode-grid');
        document.body.style.overflow = 'auto';
        const gridEl2 = document.getElementById('reviewGrid');
        if (gridEl2) gridEl2.style.display = '';
        viewerReset();
        renderGrid();
        renderFilmstrip();
        if (state.selectedIndex >= 0 && state.reviewResults.length > 0) {
            const r = state.reviewResults[state.selectedIndex];
            if (r) updateSidebar(r, state.selectedIndex);
        }
    }
}

// ====== Grid Rendering (Flat Grid + Lazy Thumbnails — 筛图魔方风格) ======
const GRID_BATCH_SIZE = 40;        // 每帧渲染卡片数（不阻塞主线程）
let _thumbObserver = null;         // IntersectionObserver for thumbnails
let _filmObserver = null;          // IntersectionObserver for filmstrip
const THUMB_FETCH_LIMIT = 6;
let _thumbFetchActive = 0;
const _thumbFetchQueue = [];
const _thumbDataCache = new Map();
const _thumbPending = new Map();

function _pumpThumbQueue() {
    while (_thumbFetchActive < THUMB_FETCH_LIMIT && _thumbFetchQueue.length) {
        const job = _thumbFetchQueue.shift();
        _thumbFetchActive++;
        job().finally(() => {
            _thumbFetchActive--;
            _pumpThumbQueue();
        });
    }
}

function _getThumbSrc(file) {
    if (_thumbDataCache.has(file)) return Promise.resolve(_thumbDataCache.get(file));
    if (_thumbPending.has(file)) return _thumbPending.get(file);

    const pending = new Promise((resolve) => {
        _thumbFetchQueue.push(async () => {
            try {
                const resp = await fetch(`/api/thumbnail?file=${encodeURIComponent(file)}`);
                if (!resp.ok) return resolve('');
                const data = await resp.json();
                const src = data.base64 ? 'data:image/jpeg;base64,' + data.base64 : '';
                if (src) {
                    _thumbDataCache.set(file, src);
                    // 限制浏览器内存；Map 按插入顺序淘汰旧项。
                    if (_thumbDataCache.size > 240) {
                        _thumbDataCache.delete(_thumbDataCache.keys().next().value);
                    }
                }
                resolve(src);
            } catch (e) {
                resolve('');
            }
        });
        _pumpThumbQueue();
    }).finally(() => _thumbPending.delete(file));
    _thumbPending.set(file, pending);
    return pending;
}

function renderGrid() {
    const grid = document.getElementById('reviewGrid');
    grid.innerHTML = '';
    const eyeFilter = document.querySelector('[data-filter="eye_sharp"]');
    eyeFilter.hidden = !state.results.some(hasWildlifeFocus);

    if (_thumbObserver) { _thumbObserver.disconnect(); _thumbObserver = null; }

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

    // 缩略图懒加载：卡片进入视口时才加载
    _thumbObserver = new IntersectionObserver((entries) => {
        for (const entry of entries) {
            if (entry.isIntersecting) {
                const img = entry.target;
                const file = img.getAttribute('data-grid-src');
                if (file && img.src.startsWith('data:image/svg')) {
                    _thumbObserver.unobserve(img);
                    _loadSingleThumb(img, file);
                }
            }
        }
    }, { rootMargin: '400px' });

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

async function _loadSingleThumb(img, file) {
    const src = await _getThumbSrc(file);
    if (src && img.isConnected) img.src = src;
}

function _observeThumb(img) {
    if (_thumbObserver) _thumbObserver.observe(img);
}

function createGridCard(r, idx) {
    const div = document.createElement('button');
    div.type = 'button';
    const effGrade = getEffectiveGrade(r);
    const override = state.manualOverrides[r.file];
    const overridden = !!override;
    const isBurstBest = r.burst_group_best;

    div.className = `rgrid-item grade-${effGrade}${overridden ? ' manual-override' : ''}${isBurstBest ? ' burst-best' : ''}`;
    if (state.selectedIndex === idx) div.classList.add('active');
    div.setAttribute('data-idx', idx);
    div.setAttribute('aria-pressed', String(state.selectedIndex === idx));
    div.title = r.filename;

    // Thumbnail
    const img = document.createElement('img');
    img.className = 'rgrid-thumb';
    img.alt = '';
    img.src = 'data:image/svg+xml,<svg xmlns="http://www.w3.org/2000/svg" width="170" height="227" fill="%232a2a38"><rect width="170" height="227"/></svg>';
    img.setAttribute('data-grid-src', r.file);
    img.loading = 'lazy';
    div.appendChild(img);
    _observeThumb(img);  // 进入视口时才加载缩略图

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
        burst.textContent = `${r.burst_group_size} 张同组`;
        meta.appendChild(burst);
    }

    // Star rating for selected photos
    if (r.category === 'selected' && r.stars) {
        const starsSpan = document.createElement('span');
        starsSpan.className = 'rgrid-stars';
        starsSpan.textContent = '★'.repeat(r.stars);
        starsSpan.title = r.stars + '/5 星';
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
    state.previewOpen = false;
    state.previewResults = [];
    if (_previewRequest) _previewRequest.abort();
    ++_previewLoadId;
    document.getElementById('previewOverlay').style.display = 'none';
    document.getElementById('viewReview').inert = false;
    document.querySelector('.header').inert = false;
    document.body.style.overflow = '';
    renderGrid();
    const focusTarget = document.querySelector('.rgrid-item.active') || document.querySelector('.rgrid-item');
    focusTarget?.focus({preventScroll: true});
    updateTopbarStats();
    updateReviewProgress();
}

let _previewLoadId = 0;
let _previewRequest;
let _previewFullRequested = false;

function loadPreviewImage(r) {
    const img = document.getElementById('previewMainImage');
    const loading = document.getElementById('previewLoading');
    const myId = ++_previewLoadId;
    if (_previewRequest) _previewRequest.abort();
    _previewRequest = new AbortController();
    _previewFullRequested = false;
    _resetZoom();
    loading.style.display = '';
    loading.textContent = '加载中…';
    img.style.opacity = '0';
    img.onload = () => {
        if (myId !== _previewLoadId) return;
        loading.style.display = 'none';
        img.style.opacity = '1';
        drawFaceOverlays(r);
    };

    fetch(`/api/thumbnail_full?file=${encodeURIComponent(r.file)}`, {signal: _previewRequest.signal})
        .then(resp => resp.json())
        .then(data => {
            if (myId !== _previewLoadId || _previewRequest.signal.aborted) return;
            if (data.base64) img.src = 'data:image/jpeg;base64,' + data.base64;
            else requestFullPreview(r, myId);
        })
        .catch(() => {
            if (myId === _previewLoadId) requestFullPreview(r, myId);
        });
}

function requestFullPreview(r = state.previewResults?.[state.previewIndex], id = _previewLoadId) {
    if (!r || _previewFullRequested) return;
    _previewFullRequested = true;
    const full = new Image();
    full.onload = () => {
        if (id === _previewLoadId) {
            _previewRequest.abort();
            document.getElementById('previewMainImage').src = full.src;
        }
    };
    full.onerror = () => {
        if (id !== _previewLoadId) return;
        _previewFullRequested = false;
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
            const fx = ox + (f.x || 0) * scale, fy = oy + (f.y || 0) * scale;
            const fw = (f.w || 0) * scale, fh = (f.h || 0) * scale;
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

function updatePreviewUI(r) {
    const effGrade = getEffectiveGrade(r);
    const effAction = getEffectiveAction(r);
    const idx = state.previewIndex;
    const total = state.previewResults.length;

    document.getElementById('previewCounter').textContent = `${idx + 1} / ${total}`;
    document.getElementById('previewFilename').textContent = r.filename;
    document.getElementById('previewPos').textContent = `${idx + 1} / ${total}`;
    const tag = document.getElementById('previewFocusStatus');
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
    const label = eyesReview ? '眼睛开合待复核' : hasWildlifeFocus(r) ? wildlifeLabel[status] : subjectLabel;
    tag.hidden = !label;
    tag.textContent = label;
    tag.dataset.status = eyesReview ? 'review' : status;
    const region = focus?.regions?.[0]?.measured_on;
    tag.title = {eyes: '基于主脸眼区', face: '基于主脸区域', animal: '基于动物主体区域',
                 person: '基于人物主体区域', eye: '方框标出眼部检测区域',
                 head: '基于头部附近的局部细节', beak: '基于喙或鼻部附近的局部细节'}[region] || '';

    document.querySelectorAll('.preview-grade-btn').forEach(b => b.classList.remove('active'));
    const gb = document.getElementById('previewGrade' + effGrade);
    if (gb) gb.classList.add('active');

    document.getElementById('previewBtnKeep').classList.toggle('active', effAction === 'keep');
    document.getElementById('previewBtnDiscard').classList.toggle('active', effAction === 'discard');

    updateReviewProgress();
}

function updateBurstPanel(r) {
    const panel = document.getElementById('previewBurstPanel');
    const list = document.getElementById('previewBurstList');
    if (!r.burst_group_id || r.burst_group_size < 2) {
        panel.style.display = 'none';
        return;
    }
    panel.style.display = '';
    panel.querySelector('.burst-panel-header').textContent = r.burst_group_kind === 'similar'
        ? '相似照片 · 人工比较' : '连拍组对比';

    const members = state.results
        .filter(sr => sr.burst_group_id === r.burst_group_id)
        .sort((a, b) => (b.burst_group_best ? 1 : 0) - (a.burst_group_best ? 1 : 0));

    list.innerHTML = members.map(m => {
        const g = getEffectiveGrade(m);
        const isCurrent = m.file === r.file;
        const isBest = m.burst_group_best;
        return `<button type="button" class="burst-panel-item${isCurrent ? ' active' : ''}${isBest ? ' best' : ''}" aria-pressed="${isCurrent}"
            data-burst-file="${escapeHtml(m.file)}">
            <img class="burst-panel-thumb" alt="" />
            <div class="burst-panel-info">
              <div class="burst-panel-fname">${escapeHtml(m.filename)}</div>
              <span class="burst-panel-grade ${escapeHtml(g)}">${escapeHtml(g)} ${isBest ? '· 推荐' : ''}</span>
            </div>
          </button>`;
    }).join('');

    list.querySelectorAll('.burst-panel-item').forEach(async item => {
        const file = item.dataset.burstFile;
        item.addEventListener('click', () => switchBurstMember(file));
        const src = await _getThumbSrc(file);
        if (src && item.isConnected) item.querySelector('img').src = src;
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
    loadPreviewImage(r);
    updatePreviewUI(r);
    updateBurstPanel(r);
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
    state.reviewedFiles.add(r.file);
    updateStats();
    updatePreviewUI(r);
    refreshGridAndFilmstrip();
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
    state.reviewedFiles.add(r.file);
    updateStats();
    updatePreviewUI(r);
    refreshGridAndFilmstrip();
}

function previewUndo() {
    if (!state.undoHistory.length) return;
    const entry = state.undoHistory.pop();
    if (entry.prevOverride) {
        state.manualOverrides[entry.file] = entry.prevOverride;
    } else {
        delete state.manualOverrides[entry.file];
    }
    updateStats();
    if (state.previewOpen) {
        const r = state.previewResults[state.previewIndex];
        if (r) updatePreviewUI(r);
    }
    refreshGridAndFilmstrip();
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
    state.reviewedFiles.add(r.file);
    updateStats();
    updatePreviewUI(r);
    refreshGridAndFilmstrip();
    showToast(`已标记: ${defect}`);
}

function refreshGridAndFilmstrip() {
    renderGrid();
}

// ---- Init Preview Buttons ----
function initPreviewButtons() {
    document.getElementById('previewBtnClose').onclick = closePreviewOverlay;
    document.getElementById('previewBtnPrev').onclick = () => previewNavigate(-1);
    document.getElementById('previewBtnNext').onclick = () => previewNavigate(1);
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

// ====== Navigation ======
function navigateReview(direction) {
    if (state.reviewResults.length === 0) return;
    let newIdx = state.reviewIndex + direction;
    if (newIdx < 0) newIdx = state.reviewResults.length - 1;
    if (newIdx >= state.reviewResults.length) newIdx = 0;
    selectFilmstripItem(newIdx);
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
    state.reviewedFiles.add(r.file);
    updateStats();
    refreshReviewUI();
    if (state.previewOpen) updatePreviewUI(r);
    showToast(action === 'keep' ? '已标记为保留' : '已标记为丢弃');
}

// ====== LLM Review ======
async function triggerLLMReview() {
    if (state.reviewIndex < 0) return;
    const r = state.reviewResults[state.reviewIndex];
    if (!r) return;

    const btn = document.getElementById('btnLLMReview');
    const resultDiv = document.getElementById('llmResult');
    btn.disabled = true;
    btn.textContent = '🤖 AI复审中...';
    resultDiv.style.display = '';
    resultDiv.innerHTML = '<div class="llm-loading">正在请求云端AI复审...</div>';

    try {
        const resp = await fetch('/api/llm_review', {
            method: 'POST',
            headers: {'Content-Type': 'application/json'},
            body: JSON.stringify({filepath: r.file, result: r}),
        });
        const data = await resp.json();
        if (data.error) {
            resultDiv.innerHTML = `<div class="llm-error">❌ ${escapeHtml(data.error)}</div>`;
        } else if (data.llm_review) {
            const rev = data.llm_review;
            const gc = {A: 'var(--grade-a)', B: 'var(--grade-b)', C: 'var(--grade-c)', D: 'var(--grade-d)'}[rev.grade] || 'var(--text-secondary)';
            resultDiv.innerHTML = `
                <div class="llm-review-card">
                    <div class="llm-review-grade" style="color:${escapeAttr(String(gc))}">${escapeHtml(String(rev.grade))} 级</div>
                    <div class="llm-review-reason">${escapeHtml(rev.reasoning || rev.raw || '')}</div>
                    ${rev.suggestion ? `<div class="llm-review-suggestion">💡 ${escapeHtml(rev.suggestion)}</div>` : ''}
                    ${rev.agreement ? `<div class="llm-review-agreement">${rev.agreement === 'agree' ? '✅ 同意AI' : '⚠️ 与AI不同'}</div>` : ''}
                </div>`;
        }
    } catch (e) {
        resultDiv.innerHTML = `<div class="llm-error">❌ 请求失败: ${escapeHtml(e.message)}</div>`;
    }
    btn.disabled = false;
    btn.textContent = '🤖 AI 复审';
}

// ====== Keyboard Shortcuts ======
document.addEventListener('keydown', (e) => {
    if (state.view !== 'review') return;
    if (e.target.tagName === 'INPUT' || e.target.tagName === 'TEXTAREA') return;

    const hasSelection = state.selectedIndex >= 0 && state.reviewResults.length > 0;
    const inPreview = state.previewOpen;
    if (inPreview && e.key === 'Tab') {
        const buttons = [...document.querySelectorAll('#previewOverlay button')].filter(button => button.offsetWidth);
        const boundary = e.shiftKey ? buttons[0] : buttons.at(-1);
        if (document.activeElement === boundary) {
            e.preventDefault();
            (e.shiftKey ? buttons.at(-1) : buttons[0]).focus();
        }
        return;
    }
    if (inPreview && e.key === 'Enter' && e.target instanceof HTMLButtonElement) return;
    if (!inPreview && e.target instanceof HTMLButtonElement && !e.target.closest('.rgrid-item')
        && (e.key === 'Enter' || e.key === ' ')) return;
    const isGrid = !inPreview;

    // Ctrl+Z — undo (works in both modes)
    if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'z' && !e.shiftKey) {
        e.preventDefault();
        previewUndo();
        return;
    }

    // Grid mode shortcuts
    if (isGrid) {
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
                closePreviewOverlay();
                break;
            case 'ArrowLeft':
                e.preventDefault();
                previewNavigate(-1);
                break;
            case 'ArrowRight':
                e.preventDefault();
                previewNavigate(1);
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
        const review = r.action === 'keep' && ['focus_review', 'closed_eyes_review'].includes(r.category);
        if (r.burst_group_id && !r.burst_group_best && r.burst_group_kind !== 'similar'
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

async function executeAction(mode) {
    if (!state.results.length) return;

    const isOrganize = mode.startsWith('organize_');
    const isMove = mode.includes('move');
    const actionText = isMove ? '移动' : '拷贝';

    let confirmMsg;
    if (mode === 'xmp') {
        confirmMsg = '导出 RAW 的 XMP 评分？A=5星、B=4星，拒绝=-1。已有 XMP 会跳过，原片不修改。';
    } else if (isOrganize) {
        confirmMsg = `确认按等级${actionText}？\n\n照片将被${actionText}到:\n  A/ B/ C/ D/ 四个子文件夹`;
    } else {
        confirmMsg = `确认${actionText}分类？\n\n保留的照片放入「精选」，废弃的照片放入「废片」。`;
    }
    if (!confirm(confirmMsg)) return;

    const exportResults = state.results.map(r => {
        const override = state.manualOverrides[r.file];
        if (!override) return r;
        return { ...r, grade: override.grade, action: override.action };
    });

    try {
        const resp = await fetch('/api/execute', {
            method: 'POST',
            headers: {'Content-Type': 'application/json'},
            body: JSON.stringify({mode: mode, results: exportResults}),
        });
        const data = await resp.json();
        if (data.error) throw new Error(data.error);
        if (mode === 'xmp') {
            showToast(`XMP 写入 ${data.written} 张，跳过 ${data.skipped.length} 张，失败 ${data.errors.length} 张`);
        } else if (isOrganize) {
            const c = data.counts || {};
            showToast(`${actionText}完成！A:${c.A||0} B:${c.B||0} C:${c.C||0} D:${c.D||0}`);
        } else {
            showToast(`${actionText}完成！保留 ${data.kept} 张，废弃 ${data.discarded} 张`);
        }
    } catch (e) {
        showToast('操作失败: ' + e.message);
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

// ====== Init ======
(async function checkLLM() {
    try {
        const resp = await fetch('/api/check_llm');
        const data = await resp.json();
        state.llmConfigured = data.configured;
    } catch(e) {}
})();
switchView('workbench');
