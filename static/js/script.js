let sessionId = null;
let practiceId = null;
let questions = [];
let evaluationMetrics = null;
let currentQuestionIndex = 0;
let isProcessing = false;

const detailedAnalysisCheckbox = document.getElementById('detailed-analysis');
const showFormulasCheckbox = document.getElementById('show-formulas');
const uploadArea = document.getElementById('upload-area');
const documentFile = document.getElementById('document-file');
const generateBtn = document.getElementById('generate-btn');
const fileInfo = document.getElementById('file-info');
const fileName = document.getElementById('file-name');
const wordCount = document.getElementById('word-count');
const charCount = document.getElementById('char-count');
const textPreview = document.getElementById('text-preview');
const questionsContainer = document.getElementById('questions-container');
const analyticsEmpty = document.getElementById('analytics-empty');
const analyticsContent = document.getElementById('analytics-content');
const practiceEmpty = document.getElementById('practice-empty');
const practiceContent = document.getElementById('practice-content');
const loadingModal = document.getElementById('loading-modal');
const loadingMessage = document.getElementById('loading-message');
const errorModal = document.getElementById('error-modal');
const errorMessage = document.getElementById('error-message');
const closeModalButtons = document.querySelectorAll('.modal-close, .modal-close-btn');

document.querySelectorAll('.tab-button').forEach(button => {
    button.addEventListener('click', () => {
        document.querySelectorAll('.tab-button').forEach(btn => {
            btn.classList.remove('active');
        });
        button.classList.add('active');

        const tabId = button.getAttribute('data-tab');
        document.querySelectorAll('.tab-content').forEach(content => {
            content.classList.remove('active');
        });
        document.getElementById(tabId).classList.add('active');

        if (tabId === 'research-analytics' && evaluationMetrics) {
            renderAnalyticsCharts();
        }

        if (tabId === 'practice-mode' && questions.length > 0) {
            setupPracticeMode();
        }
    });
});

// Close modal buttons
closeModalButtons.forEach(button => {
    button.addEventListener('click', () => {
        errorModal.classList.add('hidden');
    });
});

// File upload handling
uploadArea.addEventListener('click', () => {
    documentFile.click();
});

documentFile.addEventListener('change', async (e) => {
    if (e.target.files.length === 0) return;

    const file = e.target.files[0];
    if (!['application/pdf', 'application/vnd.openxmlformats-officedocument.wordprocessingml.document', 'text/plain'].includes(file.type)) {
        showError('Jenis file tidak didukung. Silakan unggah file PDF, DOCX, atau TXT.');
        return;
    }

    showLoading('Mengunggah file...');

    const formData = new FormData();
    formData.append('file', file);

    try {
        const response = await fetch('/upload', {
            method: 'POST',
            body: formData
        });

        const data = await response.json();

        if (response.ok) {
            sessionId = data.session_id;
            fileName.textContent = file.name;
            wordCount.textContent = data.word_count.toLocaleString();
            charCount.textContent = data.char_count.toLocaleString();
            textPreview.textContent = data.preview;

            fileInfo.classList.remove('hidden');
            generateBtn.disabled = false;
        } else {
            throw new Error(data.detail || 'Gagal memproses file');
        }
    } catch (error) {
        showError(error.message);
    } finally {
        hideLoading();
    }
});

// Drag and drop file handling
['dragenter', 'dragover', 'dragleave', 'drop'].forEach(eventName => {
    uploadArea.addEventListener(eventName, preventDefaults, false);
});

function preventDefaults(e) {
    e.preventDefault();
    e.stopPropagation();
}

['dragenter', 'dragover'].forEach(eventName => {
    uploadArea.addEventListener(eventName, highlight, false);
});

['dragleave', 'drop'].forEach(eventName => {
    uploadArea.addEventListener(eventName, unhighlight, false);
});

function highlight() {
    uploadArea.style.borderColor = '#4361ee';
    uploadArea.style.backgroundColor = 'rgba(67, 97, 238, 0.05)';
}

function unhighlight() {
    uploadArea.style.borderColor = '#e9ecef';
    uploadArea.style.backgroundColor = '#f8f9fa';
}

uploadArea.addEventListener('drop', handleDrop, false);

function handleDrop(e) {
    const dt = e.dataTransfer;
    const files = dt.files;

    if (files.length) {
        documentFile.files = files;
        const event = new Event('change');
        documentFile.dispatchEvent(event);
    }
}

// Generate questions button
generateBtn.addEventListener('click', async () => {
    if (!sessionId) return;

    showLoading('Memproses dokumen...');

    try {
        const response = await fetch('/process', {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json'
            },
            body: JSON.stringify({ session_id: sessionId })
        });

        const data = await response.json();

        if (data.status === 'success') {
            questions = data.questions;
            evaluationMetrics = data.evaluation_metrics;

            updateSessionStats();
            renderQuestions();

            if (document.querySelector('.tab-button.active').getAttribute('data-tab') === 'research-analytics') {
                renderAnalyticsCharts();
            }

            practiceEmpty.classList.add('hidden');
            practiceContent.classList.remove('hidden');
        } else {
            throw new Error(data.message || 'Gagal menghasilkan soal');
        }
    } catch (error) {
        showError(error.message);
    } finally {
        hideLoading();
    }
});

// Export functionality
document.addEventListener('click', function(event) {
    if (event.target.classList.contains('export-json')) {
        exportJSON();
    } else if (event.target.classList.contains('export-csv')) {
        exportCSV();
    } else if (event.target.classList.contains('practice-mode')) {
        startPracticeMode();
    }
});

function exportJSON() {
    if (!sessionId || questions.length === 0) return;

    showLoading('Mempersiapkan ekspor JSON...');

    fetch('/export/json', {
        method: 'POST',
        headers: {
            'Content-Type': 'application/json'
        },
        body: JSON.stringify({ session_id: sessionId })
    })
    .then(response => response.json())
    .then(data => {
        const blob = new Blob([data.content], { type: 'application/json' });
        const url = URL.createObjectURL(blob);
        const a = document.createElement('a');
        a.href = url;
        a.download = data.filename;
        document.body.appendChild(a);
        a.click();
        setTimeout(() => {
            document.body.removeChild(a);
            URL.revokeObjectURL(url);
        }, 0);
    })
    .catch(error => {
        showError('Gagal mengekspor JSON: ' + error.message);
    })
    .finally(() => {
        hideLoading();
    });
}

function exportCSV() {
    if (!sessionId || questions.length === 0) return;

    showLoading('Mempersiapkan ekspor CSV...');

    fetch('/export/csv', {
        method: 'POST',
        headers: {
            'Content-Type': 'application/json'
        },
        body: JSON.stringify({ session_id: sessionId })
    })
    .then(response => response.json())
    .then(data => {
        const blob = new Blob([data.content], { type: 'text/csv' });
        const url = URL.createObjectURL(blob);
        const a = document.createElement('a');
        a.href = url;
        a.download = data.filename;
        document.body.appendChild(a);
        a.click();
        setTimeout(() => {
            document.body.removeChild(a);
            URL.revokeObjectURL(url);
        }, 0);
    })
    .catch(error => {
        showError('Gagal mengekspor CSV: ' + error.message);
    })
    .finally(() => {
        hideLoading();
    });
}

function startPracticeMode() {
    if (questions.length === 0) return;

    document.querySelectorAll('.tab-button').forEach(btn => {
        btn.classList.remove('active');
    });
    document.querySelector('[data-tab="practice-mode"]').classList.add('active');

    document.querySelectorAll('.tab-content').forEach(content => {
        content.classList.remove('active');
    });
    document.getElementById('practice-mode').classList.add('active');

    setupPracticeMode();
}

// Practice mode functionality
function setupPracticeMode() {
    if (questions.length === 0) return;

    currentQuestionIndex = 0;

    fetch('/practice/start', {
        method: 'POST',
        headers: {
            'Content-Type': 'application/json'
        },
        body: JSON.stringify({ session_id: sessionId })
    })
    .then(response => response.json())
    .then(data => {
        practiceId = data.practice_id;
        displayCurrentQuestion();
    })
    .catch(error => {
        showError('Gagal memulai mode latihan: ' + error.message);
    });
}

function displayCurrentQuestion() {
    if (currentQuestionIndex >= questions.length) {
        showResultsSummary();
        return;
    }

    const question = questions[currentQuestionIndex];

    // Update progress
    const progress = ((currentQuestionIndex + 1) / questions.length) * 100;
    document.getElementById('practice-progress').style.width = `${progress}%`;
    document.getElementById('question-counter').textContent = `Soal ${currentQuestionIndex + 1} dari ${questions.length}`;

    // Update metrics
    if (question.research_metrics) {
        document.getElementById('practice-quality').textContent = question.research_metrics.quality_index.toFixed(3);
        document.getElementById('practice-complexity').textContent = question.research_metrics.question_complexity.toFixed(3);
    }
    document.getElementById('practice-difficulty').textContent = question.difficulty || 'Tidak Diketahui';

    // Render question
    let questionHTML = `
        <div class="question-text">${question.question}</div>
        <div class="options-grid">
    `;

    question.options.forEach((option, index) => {
        const letter = option[0];
        const optionText = option.split('. ')[1] || option.substring(3);

        questionHTML += `
            <div class="option-card" data-option="${letter}">
                <div class="option-letter">${letter}</div>
                <div class="option-text">${optionText}</div>
            </div>
        `;
    });

    questionHTML += `
        </div>
        <div class="explanation hidden" id="explanation-container">
            <strong>Penjelasan:</strong> ${question.explanation}
        </div>
    `;

    document.getElementById('question-container').innerHTML = questionHTML;

    // Reset submit button
    const submitBtn = document.getElementById('submit-answer');
    submitBtn.textContent = 'Kirim Jawaban';
    submitBtn.onclick = null; // Remove previous handlers
    
    // Add click handlers to options
    document.querySelectorAll('.option-card').forEach(option => {
        option.addEventListener('click', () => {
            document.querySelectorAll('.option-card').forEach(opt => {
                opt.classList.remove('selected');
            });
            option.classList.add('selected');
        });
    });

    // Show practice content
    practiceEmpty.classList.add('hidden');
    practiceContent.classList.remove('hidden');

    // Hide results summary
    document.getElementById('results-summary').classList.add('hidden');
}

// Fixed submit answer function
document.getElementById('submit-answer').addEventListener('click', function() {
    const selectedOption = document.querySelector('.option-card.selected');

    if (!selectedOption) {
        showError('Silakan pilih jawaban');
        return;
    }

    if (isProcessing) return; // Prevent double submission

    const optionLetter = selectedOption.getAttribute('data-option');
    isProcessing = true;

    showLoading('Mengevaluasi jawaban...');

    fetch('/practice/submit', {
        method: 'POST',
        headers: {
            'Content-Type': 'application/json'
        },
        body: JSON.stringify({
            practice_id: practiceId,
            selected_option: optionLetter
        })
    })
    .then(response => response.json())
    .then(data => {
        // Highlight correct/incorrect answer
        document.querySelectorAll('.option-card').forEach(option => {
            const letter = option.getAttribute('data-option');
            if (letter === data.correct_answer) {
                option.classList.add('correct');
            }
            if (letter === optionLetter) {
                if (data.is_correct) {
                    option.classList.add('correct');
                } else {
                    option.classList.add('incorrect');
                }
            }
        });

        // Show explanation
        const explanationContainer = document.getElementById('explanation-container');
        explanationContainer.classList.remove('hidden');

        // Update UI based on result
        if (data.is_correct) {
            showToast('Benar! Kerja bagus!', 'success');
        } else {
            showToast(`Salah. Jawaban yang benar adalah ${data.correct_answer}.`, 'error');
        }

        // Disable further selection
        document.querySelectorAll('.option-card').forEach(option => {
            option.style.pointerEvents = 'none';
        });

        // Update submit button for next question
        const submitBtn = document.getElementById('submit-answer');
        if (currentQuestionIndex + 1 < questions.length) {
            submitBtn.textContent = 'Soal Berikutnya';
            submitBtn.onclick = function() {
                currentQuestionIndex++;
                displayCurrentQuestion();
                isProcessing = false;
            };
        } else {
            submitBtn.textContent = 'Lihat Hasil';
            submitBtn.onclick = function() {
                showResultsSummary();
                isProcessing = false;
            };
        }
    })
    .catch(error => {
        showError('Gagal mengirim jawaban: ' + error.message);
        isProcessing = false;
    })
    .finally(() => {
        hideLoading();
    });
});

document.getElementById('reset-practice').addEventListener('click', () => {
    if (!practiceId) return;

    fetch('/practice/reset', {
        method: 'POST',
        headers: {
            'Content-Type': 'application/json'
        },
        body: JSON.stringify({ practice_id: practiceId })
    })
    .then(() => {
        practiceId = null;
        isProcessing = false;
        setupPracticeMode();
    })
    .catch(error => {
        showError('Gagal mereset latihan: ' + error.message);
    });
});

function showResultsSummary() {
    // First try to get practice results from the practice session
    if (practiceId) {
        fetch(`/practice/${practiceId}/results`)
            .then(response => {
                if (!response.ok) {
                    throw new Error(`HTTP ${response.status}: ${response.statusText}`);
                }
                return response.json();
            })
            .then(data => {
                displayPracticeResults(data);
            })
            .catch(error => {
                console.error('Gagal mendapatkan hasil latihan:', error);
                // Fallback to session data
                getSessionResults();
            });
    } else {
        getSessionResults();
    }
}

function getSessionResults() {
    fetch(`/session/${sessionId}`)
        .then(response => {
            if (!response.ok) {
                throw new Error(`HTTP ${response.status}: ${response.statusText}`);
            }
            return response.json();
        })
        .then(data => {
            console.log('Data sesi diterima:', data);
            
            // Calculate results from available data
            let score = 0;
            let total = questions.length;
            let answers = [];
            
            // If we have answers data, use it
            if (data.answers && Array.isArray(data.answers)) {
                answers = data.answers;
                score = answers.filter(answer => answer.is_correct).length;
            } else {
                // Create placeholder results based on current practice session
                console.log('Tidak ada data jawaban ditemukan, membuat hasil placeholder');
                answers = questions.map((q, index) => ({
                    question: q.question,
                    selected: 'N/A',
                    correct: q.correct_answer,
                    is_correct: false,
                    difficulty: q.difficulty || 'Tidak Diketahui'
                }));
            }

            const resultData = {
                score: score,
                total: total,
                percentage: total > 0 ? (score / total) * 100 : 0,
                answers: answers
            };

            displayPracticeResults(resultData);
        })
        .catch(error => {
            console.error('Error pengambilan sesi:', error);
            showError('Gagal mendapatkan hasil. Silakan coba lagi atau periksa koneksi Anda.');
        });
}

function displayPracticeResults(data) {
    const { score, total, percentage, answers } = data;

    // Update results display
    document.getElementById('result-score').textContent = `${score}/${total}`;
    document.getElementById('result-percentage').textContent = `${percentage.toFixed(1)}%`;

    // Determine grade and feedback
    let grade, feedbackClass;
    if (percentage >= 80) {
        grade = 'A';
        feedbackClass = 'feedback-excellent';
    } else if (percentage >= 70) {
        grade = 'B';
        feedbackClass = 'feedback-good';
    } else if (percentage >= 60) {
        grade = 'C';
        feedbackClass = 'feedback-average';
    } else {
        grade = 'D';
        feedbackClass = 'feedback-poor';
    }

    document.getElementById('result-grade').textContent = grade;

    // Update feedback
    const feedback = document.getElementById('result-feedback');
    feedback.className = 'result-feedback ' + feedbackClass;

    if (percentage >= 80) {
        feedback.innerHTML = '<i class="fas fa-star"></i> Kerja yang sangat baik! Anda memiliki pemahaman yang kuat terhadap materi.';
    } else if (percentage >= 70) {
        feedback.innerHTML = '<i class="fas fa-thumbs-up"></i> Kerja yang baik! Anda memahami sebagian besar konsep.';
    } else if (percentage >= 60) {
        feedback.innerHTML = '<i class="fas fa-exclamation-circle"></i> Tidak buruk, tapi pertimbangkan untuk meninjau materi lagi.';
    } else {
        feedback.innerHTML = '<i class="fas fa-exclamation-triangle"></i> Anda mungkin perlu mempelajari materi dengan lebih teliti.';
    }

    // Populate detailed results accordion
    const accordion = document.getElementById('detailed-results-accordion');
    accordion.innerHTML = '';

    if (answers && answers.length > 0) {
        answers.forEach((answer, index) => {
            const question = questions[index];
            if (!question) return;

            const item = document.createElement('div');
            item.className = 'accordion-item';

            const header = document.createElement('div');
            header.className = 'accordion-header';
            
            const questionPreview = answer.question ? 
                answer.question.substring(0, 50) + '...' : 
                question.question.substring(0, 50) + '...';
            
            header.innerHTML = `
                <i class="fas ${answer.is_correct ? 'fa-check-circle' : 'fa-times-circle'}" style="color: ${answer.is_correct ? '#10b981' : '#ef4444'}"></i>
                <span>S${index + 1}: ${questionPreview}</span>
                ${!answer.is_correct ? `<span class="incorrect-badge">Anda: ${answer.selected || 'N/A'}, Benar: ${answer.correct || question.correct_answer}</span>` : ''}
            `;

            const content = document.createElement('div');
            content.className = 'accordion-content';
            
            const displayQuestion = answer.question || question.question;
            const displayExplanation = question.explanation || 'Tidak ada penjelasan tersedia';
            
            content.innerHTML = `
                <div style="padding: 15px;">
                    <p><strong>Soal:</strong> ${displayQuestion}</p>
                    <p><strong>Jawaban Anda:</strong> ${answer.selected || 'Tidak dijawab'}</p>
                    <p><strong>Jawaban Benar:</strong> ${answer.correct || question.correct_answer}</p>
                    <p><strong>Penjelasan:</strong> ${displayExplanation}</p>
                    <div class="metric-badges" style="margin-top: 15px;">
                        <span class="metric-badge"><i class="fas fa-star"></i> Kualitas: ${question.research_metrics ? question.research_metrics.quality_index.toFixed(3) : 'N/A'}</span>
                        <span class="metric-badge"><i class="fas fa-cube"></i> Kompleksitas: ${question.research_metrics ? question.research_metrics.question_complexity.toFixed(3) : 'N/A'}</span>
                        <span class="metric-badge"><i class="fas fa-bolt"></i> Kesulitan: ${question.difficulty || 'Tidak Diketahui'}</span>
                    </div>
                </div>
            `;

            item.appendChild(header);
            item.appendChild(content);
            accordion.appendChild(item);

            // Add click handler for accordion
            header.addEventListener('click', () => {
                const isActive = content.classList.contains('active');
                
                // Close all accordion items
                document.querySelectorAll('.accordion-content.active').forEach(acc => {
                    acc.classList.remove('active');
                });
                
                // Open clicked item if it wasn't active
                if (!isActive) {
                    content.classList.add('active');
                }
            });
        });
    } else {
        // No detailed answers available
        accordion.innerHTML = `
            <div style="padding: 20px; text-align: center; color: #6c757d;">
                <i class="fas fa-info-circle"></i>
                <p>Tidak ada data jawaban detail tersedia untuk sesi latihan ini.</p>
            </div>
        `;
    }

    // Show results summary
    document.getElementById('results-summary').classList.remove('hidden');
    
    // Scroll to results
    document.getElementById('results-summary').scrollIntoView({ 
        behavior: 'smooth', 
        block: 'start' 
    });
}

document.getElementById('practice-again').addEventListener('click', () => {
    setupPracticeMode();
});

// Helper functions
function showLoading(message) {
    loadingMessage.textContent = message;
    loadingModal.classList.remove('hidden');
}

function hideLoading() {
    loadingModal.classList.add('hidden');
}

function showError(message) {
    errorMessage.textContent = message;
    errorModal.classList.remove('hidden');
}

function showToast(message, type = 'info') {
    const existingToast = document.querySelector('.toast');
    if (existingToast) {
        existingToast.remove();
    }

    const toast = document.createElement('div');
    toast.className = `toast ${type}`;
    toast.textContent = message;

    if (type === 'success') {
        toast.style.backgroundColor = '#4ade80';
    } else if (type === 'error') {
        toast.style.backgroundColor = '#f87171';
    } else {
        toast.style.backgroundColor = '#60a5fa';
    }

    document.body.appendChild(toast);

    setTimeout(() => {
        toast.style.opacity = '0';
        setTimeout(() => {
            toast.remove();
        }, 300);
    }, 3000);
}

function updateSessionStats() {
    if (!evaluationMetrics) return;

    document.getElementById('stat-questions').textContent = evaluationMetrics.total_questions;
    document.getElementById('stat-quality').textContent = evaluationMetrics.mean_quality_index.toFixed(3);
    document.getElementById('stat-performance').textContent = `${(evaluationMetrics.overall_system_performance * 100).toFixed(1)}%`;
    document.getElementById('stat-reliability').textContent = evaluationMetrics.system_reliability.toFixed(3);

    document.getElementById('overview-quality').textContent = evaluationMetrics.mean_quality_index.toFixed(3);
    document.getElementById('overview-quality-std').textContent = `±${evaluationMetrics.std_quality_index.toFixed(3)}`;

    document.getElementById('overview-performance').textContent = `${(evaluationMetrics.overall_system_performance * 100).toFixed(1)}%`;

    document.getElementById('overview-reliability').textContent = evaluationMetrics.system_reliability.toFixed(3);

    document.getElementById('overview-similarity').textContent = evaluationMetrics.mean_semantic_similarity.toFixed(3);
    document.getElementById('overview-similarity-std').textContent = `±${evaluationMetrics.std_semantic_similarity.toFixed(3)}`;

    document.getElementById('overview-coverage').textContent = evaluationMetrics.mean_content_coverage.toFixed(3);
    document.getElementById('overview-coverage-std').textContent = `±${evaluationMetrics.std_content_coverage.toFixed(3)}`;
}

function renderQuestions() {
    if (questions.length === 0) {
        questionsContainer.innerHTML = `
            <div class="empty-state">
                <i class="fas fa-question"></i>
                <p>Belum ada soal yang dihasilkan. Unggah dokumen terlebih dahulu!</p>
            </div>
        `;
        return;
    }

    const difficulties = questions.map(q => q.difficulty || 'Sedang');
    const difficultyStats = { 'Mudah': 0, 'Sedang': 0, 'Sulit': 0 };

    difficulties.forEach(diff => {
        if (difficultyStats.hasOwnProperty(diff)) {
            difficultyStats[diff]++;
        }
    });

    let statsHTML = `<p><strong>Ringkasan: ${questions.length} soal telah dihasilkan</strong></p>
                     <div class="grid" style="margin-bottom: 15px;">`;

    Object.entries(difficultyStats).forEach(([diff, count], index) => {
        if (count > 0) {
            statsHTML += `
                <div class="stat-item" style="text-align: center;">
                    <div class="metric-value">${count}</div>
                    <div class="metric-label">${diff}</div>
                </div>
            `;
        }
    });

    statsHTML += `</div><hr style="margin: 15px 0;">`;
    questionsContainer.innerHTML = statsHTML;

    questions.forEach((question, index) => {
        const difficultyClass = question.difficulty === 'Mudah' ? 'easy' :
            question.difficulty === 'Sedang' ? 'medium' : 'hard';
        const difficultyEmoji = question.difficulty === 'Mudah' ? '🟢' :
            question.difficulty === 'Sedang' ? '🟡' : '🔴';

        let questionHTML = `
            <div class="question-card">
                <div class="question-header">
                    <span class="question-difficulty difficulty-${difficultyClass.toLowerCase()}">
                        ${difficultyEmoji} ${question.difficulty}
                    </span>
                </div>
                <div class="question-text">${question.question}</div>
                <ul class="options-list">
        `;

        question.options.forEach(option => {
            const optionText = option.split('. ')[1] || option.substring(3);
            questionHTML += `<li><strong>${option[0]}.</strong> ${optionText}</li>`;
        });

        questionHTML += `
                </ul>
                <div class="explanation">
                    <strong>Jawaban Benar:</strong> ${question.correct_answer}<br>
                    <strong>Penjelasan:</strong> ${question.explanation}
                </div>
        `;

        if (question.research_metrics) {
            questionHTML += `
                <div class="metrics-grid">
                    <div class="metric-item"><strong>Kualitas:</strong> ${question.research_metrics.quality_index.toFixed(3)}</div>
                    <div class="metric-item"><strong>Kompleksitas:</strong> ${question.research_metrics.question_complexity.toFixed(3)}</div>
                    <div class="metric-item"><strong>Kesamaan:</strong> ${question.research_metrics.semantic_similarity.toFixed(3)}</div>
                </div>
            `;
        }

        questionHTML += `</div>`;

        const questionDiv = document.createElement('div');
        questionDiv.innerHTML = questionHTML;
        questionsContainer.appendChild(questionDiv);
    });

    // Add export buttons
    const exportButtons = document.createElement('div');
    exportButtons.className = 'grid actions-grid';
    exportButtons.style = "margin-top: 20px; gap: 15px;";
    exportButtons.innerHTML = `
        <button class="primary-btn export-json">
            <i class="fas fa-download"></i> Ekspor sebagai JSON
        </button>
        <button class="primary-btn export-csv">
            <i class="fas fa-download"></i> Ekspor Data Riset
        </button>
        <button class="primary-btn practice-mode">
            <i class="fas fa-chalkboard-teacher"></i> Mode Latihan
        </button>
    `;
    questionsContainer.appendChild(exportButtons);
}

function renderAnalyticsCharts() {
    if (!evaluationMetrics || !questions) {
        analyticsEmpty.classList.remove('hidden');
        analyticsContent.classList.add('hidden');
        return;
    }

    analyticsEmpty.classList.add('hidden');
    analyticsContent.classList.remove('hidden');

    renderRadarChart();
    renderTrendChart();
    renderDistributionChart();
    renderCorrelationChart();
    renderMetricsTable();
}

function renderRadarChart() {
    if (!evaluationMetrics) return;

    const metrics = [
        'Kesamaan Semantik',
        'Kompleksitas Soal',
        'Koherensi Jawaban',
        'Cakupan Konten',
        'Keterbacaan',
        'Kualitas Keseluruhan'
    ];

    const values = [
        evaluationMetrics.mean_semantic_similarity * 100,
        evaluationMetrics.mean_question_complexity * 100,
        evaluationMetrics.mean_answer_coherence * 100,
        evaluationMetrics.mean_content_coverage * 100,
        evaluationMetrics.mean_readability * 100,
        evaluationMetrics.mean_quality_index * 100
    ];

    const data = [{
        type: 'scatterpolar',
        r: [...values, values[0]],
        theta: [...metrics, metrics[0]],
        fill: 'toself',
        name: 'Performa Sistem',
        line: {
            color: 'rgb(0,100,200)'
        }
    }];

    const layout = {
        polar: {
            radialaxis: {
                visible: true,
                range: [0, 100]
            }
        },
        showlegend: true,
        title: 'Grafik Radar Performa Sistem (%)',
        margin: { t: 50, b: 50, l: 50, r: 50 }
    };

    Plotly.newPlot('radar-chart', data, layout, { responsive: true });
}

function renderTrendChart() {
    if (!evaluationMetrics || !questions) return;

    const questionNumbers = Array.from({ length: questions.length }, (_, i) => i + 1);
    const qualityScores = questions.map(q =>
        q.research_metrics ? q.research_metrics.quality_index : 0
    );

    const movingAverage = [];
    const windowSize = Math.min(3, qualityScores.length);

    for (let i = 0; i < qualityScores.length; i++) {
        const start = Math.max(0, i - windowSize + 1);
        const values = qualityScores.slice(start, i + 1);
        movingAverage.push(values.reduce((a, b) => a + b, 0) / values.length);
    }

    const data = [
        {
            x: questionNumbers,
            y: qualityScores,
            type: 'scatter',
            mode: 'lines+markers',
            name: 'Skor Kualitas',
            line: {
                color: 'lightblue',
                width: 2
            },
            marker: {
                size: 6
            }
        },
        {
            x: questionNumbers,
            y: movingAverage,
            type: 'scatter',
            mode: 'lines',
            name: 'Rata-rata Bergerak',
            line: {
                color: 'red',
                width: 3,
                dash: 'dash'
            }
        }
    ];

    const layout = {
        title: 'Analisis Tren Kualitas Soal',
        xaxis: {
            title: 'Nomor Soal'
        },
        yaxis: {
            title: 'Indeks Kualitas',
            range: [0, 1]
        },
        hovermode: 'x',
        margin: { t: 50, b: 50, l: 50, r: 50 }
    };

    Plotly.newPlot('trend-chart', data, layout, { responsive: true });
}

function renderDistributionChart() {
    if (!evaluationMetrics || !evaluationMetrics.raw_metrics) return;

    const rawMetrics = evaluationMetrics.raw_metrics;
    const metricsData = [
        { name: 'Kesamaan Semantik', data: rawMetrics.semantic_similarities || [] },
        { name: 'Kompleksitas Soal', data: rawMetrics.question_complexities || [] },
        { name: 'Koherensi Jawaban', data: rawMetrics.answer_coherences || [] },
        { name: 'Cakupan Konten', data: rawMetrics.content_coverages || [] },
        { name: 'Keterbacaan', data: rawMetrics.readability_scores || [] },
        { name: 'Indeks Kualitas', data: rawMetrics.quality_indices || [] }
    ];

    const traces = metricsData.map((metric, index) => {
        return {
            x: metric.data,
            type: 'histogram',
            name: metric.name,
            nbinsx: 10,
            marker: {
                color: `rgba(${(index * 40) % 255}, ${100 + (index * 30) % 155}, 200, 0.7)`
            }
        };
    });

    const layout = {
        title: 'Analisis Distribusi Metrik Kualitas',
        height: 500,
        showlegend: true,
        margin: { t: 50, b: 50, l: 50, r: 50 },
        grid: {
            rows: 2,
            columns: 3,
            pattern: 'independent'
        }
    };

    Plotly.newPlot('distribution-chart', traces, layout, { responsive: true });
}

function renderCorrelationChart() {
    if (!evaluationMetrics || !evaluationMetrics.raw_metrics) return;

    const rawMetrics = evaluationMetrics.raw_metrics;
    const metricNames = [
        'Kesamaan Semantik',
        'Kompleksitas',
        'Koherensi',
        'Cakupan',
        'Keterbacaan'
    ];

    const metricKeys = [
        'semantic_similarities',
        'question_complexities',
        'answer_coherences',
        'content_coverages',
        'readability_scores'
    ];

    const data = [];
    for (let i = 0; i < metricNames.length; i++) {
        const row = [];
        for (let j = 0; j < metricNames.length; j++) {
            const valuesI = rawMetrics[metricKeys[i]] || [];
            const valuesJ = rawMetrics[metricKeys[j]] || [];

            if (valuesI.length === 0 || valuesJ.length === 0) {
                row.push(0);
                continue;
            }

            const n = Math.min(valuesI.length, valuesJ.length);
            let sumX = 0, sumY = 0, sumXY = 0, sumX2 = 0, sumY2 = 0;

            for (let k = 0; k < n; k++) {
                const x = valuesI[k];
                const y = valuesJ[k];
                sumX += x;
                sumY += y;
                sumXY += x * y;
                sumX2 += x * x;
                sumY2 += y * y;
            }

            const numerator = n * sumXY - sumX * sumY;
            const denominator = Math.sqrt((n * sumX2 - sumX * sumX) * (n * sumY2 - sumY * sumY));

            row.push(denominator === 0 ? 0 : numerator / denominator);
        }
        data.push(row);
    }

    const trace = {
        z: data,
        x: metricNames,
        y: metricNames,
        type: 'heatmap',
        colorscale: 'RdBu',
        zmid: 0,
        text: data.map(row => row.map(val => val.toFixed(2))),
        texttemplate: '%{text}',
        textfont: { size: 10 }
    };

    const layout = {
        title: 'Matriks Korelasi Metrik',
        width: 500,
        height: 450,
        margin: { t: 50, b: 50, l: 50, r: 50 }
    };

    Plotly.newPlot('correlation-chart', [trace], layout, { responsive: true });
}

function renderMetricsTable() {
    const tableBody = document.querySelector('#metrics-table tbody');
    tableBody.innerHTML = '';

    if (!questions) return;

    questions.forEach((q, i) => {
        if (!q.research_metrics) return;

        const rm = q.research_metrics;
        const row = document.createElement('tr');

        row.innerHTML = `
            <td>S${i + 1}</td>
            <td>${rm.semantic_similarity.toFixed(3)}</td>
            <td>${rm.question_complexity.toFixed(3)}</td>
            <td>${rm.answer_coherence.toFixed(3)}</td>
            <td>${rm.content_coverage.toFixed(3)}</td>
            <td>${rm.readability.toFixed(3)}</td>
            <td>${rm.quality_index.toFixed(3)}</td>
            <td>${q.difficulty || 'Tidak Diketahui'}</td>
        `;

        tableBody.appendChild(row);
    });
}

// Initialize app
document.addEventListener('DOMContentLoaded', () => {
    // Set initial tab
    document.querySelector('.tab-button').click();
});