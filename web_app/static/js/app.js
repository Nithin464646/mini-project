// AI Image Detection App - Clean & Modern
// Firebase-powered, No console errors!

let currentFile = null;
let currentFiles = [];

// Initialize app
function initializeApp() {
    console.log('Initializing AI Image Detection App...');
    
    // Tab switching
    initializeTabs();
    
    // File inputs
    initializeFileInputs();
    
    // Form submissions
    initializeForms();
    
    console.log('App initialization complete!');
}

// Tab Navigation
function initializeTabs() {
    const tabButtons = document.querySelectorAll('.tab-button');
    
    tabButtons.forEach(button => {
        button.addEventListener('click', function() {
            const tabName = this.getAttribute('data-tab');
            switchTab(tabName);
        });
    });
}

function switchTab(tabName) {
    // Hide all tabs
    document.querySelectorAll('.tab-content').forEach(tab => {
        tab.classList.remove('active');
    });
    
    // Remove active from all buttons
    document.querySelectorAll('.tab-button').forEach(button => {
        button.classList.remove('active');
    });
    
    // Show selected tab
    const selectedTab = document.getElementById(tabName + 'Tab');
    if (selectedTab) {
        selectedTab.classList.add('active');
    }
    
    // Activate button
    const activeButton = document.querySelector(`[data-tab="${tabName}"]`);
    if (activeButton) {
        activeButton.classList.add('active');
    }
    
    // Clear results
    hideResults();
    hidePreview();
}

// File Input Handling
function initializeFileInputs() {
    const singleFileInput = document.getElementById('singleImageFile');
    const batchFileInput = document.getElementById('batchImageFiles');
    
    if (singleFileInput) {
        singleFileInput.addEventListener('change', function(e) {
            handleSingleFileSelect(e.target.files[0]);
        });
    }
    
    if (batchFileInput) {
        batchFileInput.addEventListener('change', function(e) {
            handleBatchFileSelect(e.target.files);
        });
    }
}

function handleSingleFileSelect(file) {
    if (!file) return;
    
    // Validate file
    if (!validateFile(file)) return;
    
    currentFile = file;
    showPreview(file);
}

function handleBatchFileSelect(files) {
    if (!files || files.length === 0) return;
    
    currentFiles = Array.from(files).filter(file => validateFile(file));
    
    if (currentFiles.length > 0) {
        showNotification(`${currentFiles.length} image(s) selected for batch processing`, 'success');
    }
}

function validateFile(file) {
    const allowedTypes = ['image/png', 'image/jpeg', 'image/jpg', 'image/gif', 'image/bmp'];
    const maxSize = 16 * 1024 * 1024; // 16MB
    
    if (!allowedTypes.includes(file.type)) {
        showNotification('Please select a valid image file (PNG, JPG, GIF, BMP)', 'error');
        return false;
    }
    
    if (file.size > maxSize) {
        showNotification('File size must be less than 16MB', 'error');
        return false;
    }
    
    return true;
}

// Image Preview
function showPreview(file) {
    const reader = new FileReader();
    
    reader.onload = function(e) {
        const previewContainer = document.getElementById('imagePreview');
        const previewImage = document.getElementById('previewImage');
        
        if (previewContainer && previewImage) {
            previewImage.src = e.target.result;
            previewContainer.style.display = 'block';
        }
    };
    
    reader.readAsDataURL(file);
}

function hidePreview() {
    const previewContainer = document.getElementById('imagePreview');
    if (previewContainer) {
        previewContainer.style.display = 'none';
    }
}

// Form Submissions
function initializeForms() {
    const singleForm = document.getElementById('singleUploadForm');
    const batchForm = document.getElementById('batchUploadForm');
    
    if (singleForm) {
        singleForm.addEventListener('submit', function(e) {
            e.preventDefault();
            analyzeSingleImage();
        });
    }
    
    if (batchForm) {
        batchForm.addEventListener('submit', function(e) {
            e.preventDefault();
            analyzeBatchImages();
        });
    }
}

// Single Image Analysis
async function analyzeSingleImage() {
    const fileInput = document.getElementById('singleImageFile');
    const file = fileInput.files[0];
    
    if (!file) {
        showNotification('Please select an image first', 'error');
        return;
    }
    
    console.log('Analyzing single image:', file.name);
    showLoading();
    hideResults();
    
    try {
        const formData = new FormData();
        formData.append('file', file);
        
        const response = await fetch('/api/classify', {
            method: 'POST',
            body: formData
        });
        
        if (!response.ok) {
            throw new Error(`Server error: ${response.status}`);
        }
        
        const result = await response.json();
        console.log('Analysis result:', result);
        
        hideLoading();
        
        if (result.error) {
            showNotification(result.error, 'error');
        } else if (result.prediction) {
            displaySingleResult(result);
            showNotification('Analysis complete!', 'success');
        } else {
            showNotification('Unexpected response format', 'error');
        }
    } catch (error) {
        console.error('Analysis error:', error);
        hideLoading();
        showNotification(`Error: ${error.message}. Make sure the server is running.`, 'error');
    }
}

// Batch Images Analysis
async function analyzeBatchImages() {
    const fileInput = document.getElementById('batchImageFiles');
    const files = fileInput.files;
    
    if (!files || files.length === 0) {
        showNotification('Please select images first', 'error');
        return;
    }
    
    console.log('Analyzing batch images:', files.length, 'files');
    showLoading();
    hideResults();
    
    try {
        const formData = new FormData();
        Array.from(files).forEach(file => {
            formData.append('files', file);
        });
        
        const response = await fetch('/api/batch_classify', {
            method: 'POST',
            body: formData
        });
        
        if (!response.ok) {
            throw new Error(`Server error: ${response.status}`);
        }
        
        const result = await response.json();
        console.log('Batch result:', result);
        
        hideLoading();
        
        if (result.error) {
            showNotification(result.error, 'error');
        } else if (result.results) {
            displayBatchResults(result);
            showNotification(`Analyzed ${result.results.length} images!`, 'success');
        } else {
            showNotification('Unexpected response format', 'error');
        }
    } catch (error) {
        console.error('Batch analysis error:', error);
        hideLoading();
        showNotification(`Error: ${error.message}`, 'error');
    }
}

// Display Results
function displaySingleResult(result) {
    const resultContainer = document.getElementById('result');
    if (!resultContainer) return;
    
    const confidence = (result.confidence * 100).toFixed(2);
    const isPredictionReal = result.prediction.toLowerCase().includes('real');
    const resultClass = isPredictionReal ? 'success' : 'warning';
    const emoji = isPredictionReal ? '✅' : '⚠️';
    
    resultContainer.innerHTML = `
        <div class="result-card ${resultClass}">
            <div class="result-header">
                <h2>Analysis Result ${emoji}</h2>
            </div>
            <div class="result-body">
                <div class="prediction-badge ${isPredictionReal ? 'real' : 'ai'}">
                    ${result.prediction}
                </div>
                <div class="confidence-display">
                    <span class="confidence-label">Confidence:</span>
                    <span class="confidence-value">${confidence}%</span>
                </div>
                <div class="confidence-bar">
                    <div class="confidence-fill" style="width: ${confidence}%"></div>
                </div>
                ${result.probabilities ? displayProbabilities(result.probabilities) : ''}
            </div>
        </div>
    `;
    
    resultContainer.style.display = 'block';
    resultContainer.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
}

function displayBatchResults(result) {
    const resultContainer = document.getElementById('result');
    if (!resultContainer) return;
    
    let html = '<div class="result-card batch">';
    html += '<div class="result-header"><h2>📊 Batch Analysis Results</h2></div>';
    html += '<div class="result-body"><div class="batch-results">';
    
    result.results.forEach((item, index) => {
        const confidence = item.confidence ? (item.confidence * 100).toFixed(2) : 'N/A';
        const isPredictionReal = item.prediction ? item.prediction.toLowerCase().includes('real') : false;
        const emoji = item.error ? '❌' : (isPredictionReal ? '✅' : '⚠️');
        const itemClass = item.error ? 'error' : (isPredictionReal ? 'real' : 'ai');
        
        html += `
            <div class="batch-result-item ${itemClass}">
                <div class="batch-item-header">
                    <span class="batch-emoji">${emoji}</span>
                    <strong>${item.filename || 'File ' + (index + 1)}</strong>
                </div>
                <div class="batch-item-body">
                    ${item.error ? 
                        `<span class="error-text">Error: ${item.error}</span>` : 
                        `<span class="prediction-text">${item.prediction}</span>
                         <span class="confidence-text">${confidence}%</span>`
                    }
                </div>
            </div>
        `;
    });
    
    html += '</div></div></div>';
    resultContainer.innerHTML = html;
    resultContainer.style.display = 'block';
    resultContainer.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
}

function displayProbabilities(probabilities) {
    let html = '<div class="probabilities-section">';
    html += '<h3>Class Probabilities</h3>';
    html += '<div class="probabilities-list">';
    
    Object.entries(probabilities).forEach(([className, probability]) => {
        const percent = (probability * 100).toFixed(2);
        html += `
            <div class="probability-item">
                <span class="prob-class">${className}</span>
                <div class="prob-bar-container">
                    <div class="prob-bar" style="width: ${percent}%"></div>
                </div>
                <span class="prob-value">${percent}%</span>
            </div>
        `;
    });
    
    html += '</div></div>';
    return html;
}

// UI State Management
function showLoading() {
    const loading = document.getElementById('loading');
    if (loading) {
        loading.style.display = 'flex';
    }
}

function hideLoading() {
    const loading = document.getElementById('loading');
    if (loading) {
        loading.style.display = 'none';
    }
}

function hideResults() {
    const resultContainer = document.getElementById('result');
    if (resultContainer) {
        resultContainer.style.display = 'none';
        resultContainer.innerHTML = '';
    }
}

// Notifications
function showNotification(message, type = 'info') {
    // Remove existing notifications
    const existingNotifs = document.querySelectorAll('.notification');
    existingNotifs.forEach(n => n.remove());
    
    // Create notification
    const notif = document.createElement('div');
    notif.className = `notification ${type}`;
    
    const icon = type === 'success' ? '✅' : type === 'error' ? '❌' : 'ℹ️';
    notif.innerHTML = `
        <span class="notif-icon">${icon}</span>
        <span class="notif-message">${message}</span>
        <button class="notif-close" onclick="this.parentElement.remove()">×</button>
    `;
    
    document.body.appendChild(notif);
    
    // Auto-remove after 5 seconds
    setTimeout(() => {
        if (notif.parentElement) {
            notif.classList.add('fade-out');
            setTimeout(() => notif.remove(), 300);
        }
    }, 5000);
}

// Initialize when DOM is ready
document.addEventListener('DOMContentLoaded', initializeApp);
