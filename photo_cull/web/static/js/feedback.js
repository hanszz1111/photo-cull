const feedbackDialog = document.getElementById('feedbackDialog');

{
    const form = document.getElementById('feedbackForm');
    const preview = document.getElementById('feedbackPreview');
    const type = document.getElementById('feedbackType');
    const subject = document.getElementById('feedbackSubject');
    const description = document.getElementById('feedbackDescription');
    const hint = document.getElementById('feedbackHint');
    const contextRow = document.getElementById('feedbackContextRow');
    const includeContext = document.getElementById('feedbackIncludeContext');
    const draft = document.getElementById('feedbackDraft');
    const status = document.getElementById('feedbackStatus');
    const submit = document.getElementById('feedbackSubmit');
    const issueUrl = 'https://github.com/hanszz1111/photo-cull/issues/new';
    const descriptions = {
        feature: ['功能建议', '描述使用场景、遇到的困难和希望支持的操作。'],
        bug: ['使用问题', '写下复现步骤、实际结果和预期结果。'],
        recognition: ['识别错例', '说明软件如何判定、你认为应该如何判定，以及判断依据。'],
    };
    const profiles = { general: '通用', portrait: '人像', event: '活动', bird: '飞鸟', wildlife: '野生动物' };
    const focusStates = { sharp: '清晰', blurred: '模糊', review: '待复核', unknown: '证据不足' };
    const categories = {
        selected: '精选', blurred: '模糊', focus_review: '对焦待复核',
        closed_eyes: '闭眼', closed_eyes_review: '眼睛开合待复核',
        exposure_review: '曝光待复核', overexposed: '过曝', underexposed: '欠曝',
        severe_overexposed: '严重过曝', severe_underexposed: '严重欠曝',
        empty: '空镜', poor: '质量较低', duplicates: '同组相似',
    };
    const draftFields = new Map();
    let currentType = type.value;
    let opener;
    let photoContext;

    function updateFields() {
        hint.textContent = descriptions[type.value][1];
        contextRow.hidden = type.value !== 'recognition' || !photoContext;
    }

    function changeType(nextType) {
        if (nextType !== currentType) {
            draftFields.set(currentType, {subject: subject.value, description: description.value});
            currentType = nextType;
            type.value = nextType;
            const saved = draftFields.get(nextType);
            subject.value = saved?.subject ?? '';
            description.value = saved?.description ?? '';
            subject.setCustomValidity('');
            description.setCustomValidity('');
            includeContext.checked = false;
        }
        updateFields();
    }

    function editDraft() {
        preview.hidden = true;
        form.hidden = false;
        subject.focus();
    }

    function openFeedback(button, row) {
        opener = button;
        photoContext = row && {
            '拍摄模式': profiles[state.profile],
            '分析等级': /^[ABCD]$/.test(row.grade) ? row.grade : null,
            '技术判定': categories[row.technical_category || row.category],
            '主体对焦': focusStates[row.subject_focus?.status],
        };
        includeContext.checked = false;
        changeType(row ? 'recognition' : currentType);
        feedbackDialog.showModal();
        editDraft();
    }

    for (const id of ['openFeedback', 'reportRecognition']) {
        document.getElementById(id).addEventListener('click', event => {
            const row = id === 'reportRecognition' && state.previewResults?.[state.previewIndex];
            openFeedback(event.currentTarget, row);
        });
    }
    type.addEventListener('change', () => changeType(type.value));
    for (const field of [subject, description]) {
        field.addEventListener('input', () => field.setCustomValidity(''));
    }
    document.getElementById('feedbackClose').addEventListener('click', () => feedbackDialog.close());
    feedbackDialog.addEventListener('close', () => opener?.focus());
    document.getElementById('feedbackEdit').addEventListener('click', editDraft);

    form.addEventListener('submit', event => {
        event.preventDefault();
        for (const field of [subject, description]) {
            if (!field.value.trim()) {
                field.setCustomValidity('请输入非空内容。');
                field.reportValidity();
                return;
            }
        }
        const title = `[${descriptions[type.value][0]}] ${subject.value.trim()}`;
        let body = description.value.trim();
        if (!contextRow.hidden && includeContext.checked) {
            const summary = Object.entries(photoContext).filter(([, value]) => value)
                .map(([key, value]) => `- ${key}：${value}`);
            if (summary.length) body += `\n\n## 判定摘要\n\n${summary.join('\n')}`;
        }
        draft.value = `${title}\n\n${body}`;
        const url = new URL(issueUrl);
        url.search = new URLSearchParams({title, body});
        const fits = url.href.length < 6500;
        submit.href = fits ? url.href : issueUrl;
        status.textContent = fits ? '' : '内容较长。请复制草稿，在 GitHub 粘贴标题和正文。';
        form.hidden = true;
        preview.hidden = false;
        draft.focus();
        draft.setSelectionRange(0, 0);
    });

    document.getElementById('feedbackCopy').addEventListener('click', async () => {
        try {
            await navigator.clipboard.writeText(draft.value);
            status.textContent = '已复制标题和正文。';
        } catch {
            draft.focus();
            draft.select();
            status.textContent = '草稿已选中，请使用系统复制快捷键。';
        }
    });
}
