async function predict() {
    const word1 = document.getElementById('word1').value.trim();
    const word2 = document.getElementById('word2').value.trim();

    hideResult();
    hideError();

    if (!word1 || !word2) {
        showError('Vui lòng nhập cả hai từ để phân tích.');
        return;
    }

    const btn = document.querySelector('.btn-analyze');
    btn.classList.add('loading');
    btn.querySelector('.btn-text').textContent = 'Đang phân tích...';

    try {
        const response = await fetch('/predict', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ word1, word2 })
        });

        const data = await response.json();

        if (data.error) {
            showError(data.error);
            return;
        }

        showResult(data, word1, word2);

    } catch (err) {
        showError('Lỗi kết nối đến server. Vui lòng thử lại.');
        console.error(err);
    } finally {
        btn.classList.remove('loading');
        btn.querySelector('.btn-text').textContent = 'Phân tích';
    }
}

function showResult(data, word1, word2) {
    const section     = document.getElementById('result-section');
    const card        = document.getElementById('result-card');
    const badge       = document.getElementById('result-badge');
    const words       = document.getElementById('result-words');
    const probAntonym = document.getElementById('prob-antonym');
    const probSynonym = document.getElementById('prob-synonym');
    const valAntonym  = document.getElementById('prob-val-antonym');
    const valSynonym  = document.getElementById('prob-val-synonym');
    const simScore    = document.getElementById('sim-score');
    const simBar      = document.getElementById('sim-bar');
    const antTag      = document.getElementById('antonym-tag');

    const isSynonym  = data.prediction === 1;
    const probArr    = data.probability;
    const antonymPct = Math.round(probArr[0] * 100);
    const synonymPct = Math.round(probArr[1] * 100);
    const wupPct     = Math.round((data.wup_similarity || 0) * 100);

    badge.textContent = isSynonym ? '⟶ ĐỒNG NGHĨA' : '⟵ TRÁI NGHĨA';
    badge.className   = 'result-badge ' + (isSynonym ? 'synonym' : 'antonym');
    card.className    = 'result-card '  + (isSynonym ? 'synonym-result' : 'antonym-result');
    words.textContent = '"' + word1 + '" ↔ "' + word2 + '"';

    probAntonym.style.width = antonymPct + '%';
    probSynonym.style.width = synonymPct + '%';
    valAntonym.textContent  = antonymPct + '%';
    valSynonym.textContent  = synonymPct + '%';

    if (simScore) simScore.textContent = wupPct + '%';
    if (simBar)   simBar.style.width   = wupPct + '%';

    if (antTag) {
        antTag.style.display = data.is_direct_antonym ? 'flex' : 'none';
    }

    section.classList.remove('hidden');
}

function hideResult() {
    document.getElementById('result-section').classList.add('hidden');
}

function showError(msg) {
    document.getElementById('error-msg').textContent = msg;
    document.getElementById('error-box').classList.remove('hidden');
}

function hideError() {
    document.getElementById('error-box').classList.add('hidden');
}

function fillPair(w1, w2) {
    document.getElementById('word1').value = w1;
    document.getElementById('word2').value = w2;
    hideResult();
    hideError();
    document.querySelector('.card').scrollIntoView({ behavior: 'smooth', block: 'center' });
}

document.addEventListener('keydown', (e) => {
    if (e.key === 'Enter') predict();
});