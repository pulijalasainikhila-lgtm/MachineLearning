// Global variables
let uploadedFile = null;
const selectedAlgos = new Set();
let selectedNoise = null; // Only one noise type allowed
const API_BASE_URL = 'http://localhost:3000/api';

// Upload area functionality
const uploadArea = document.getElementById('uploadArea');
const fileInput = document.getElementById('fileInput');
const fileInfo = document.getElementById('fileInfo');

uploadArea.addEventListener('click', () => fileInput.click());

uploadArea.addEventListener('dragover', (e) => {
    e.preventDefault();
    uploadArea.classList.add('dragover');
});

uploadArea.addEventListener('dragleave', () => {
    uploadArea.classList.remove('dragover');
});

uploadArea.addEventListener('drop', (e) => {
    e.preventDefault();
    uploadArea.classList.remove('dragover');
    const file = e.dataTransfer.files[0];
    if (file && file.name.endsWith('.csv')) {
        handleFile(file);
    } else {
        alert('Please upload a CSV file');
    }
});

fileInput.addEventListener('change', (e) => {
    const file = e.target.files[0];
    if (file) handleFile(file);
});

function handleFile(file) {
    uploadedFile = file;
    document.getElementById('fileName').textContent = file.name;
    document.getElementById('fileSize').textContent = (file.size / 1024).toFixed(2) + ' KB';
    fileInfo.style.display = 'block';
}

// Algorithm selection
document.querySelectorAll('.algorithm-card').forEach(card => {
    const checkbox = card.querySelector('input[type="checkbox"]');
    const config = card.querySelector('.subset-config');
    
    card.addEventListener('click', (e) => {
        if (e.target !== checkbox && e.target.tagName !== 'INPUT') {
            checkbox.checked = !checkbox.checked;
            checkbox.dispatchEvent(new Event('change'));
        }
    });

    checkbox.addEventListener('change', () => {
        if (checkbox.checked) {
            card.classList.add('selected');
            config.classList.add('active');
            selectedAlgos.add(checkbox.value);
        } else {
            card.classList.remove('selected');
            config.classList.remove('active');
            selectedAlgos.delete(checkbox.value);
        }
    });
});

// Noise selection - only allow one noise type
document.querySelectorAll('.noise-card').forEach(card => {
    const checkbox = card.querySelector('input[type="checkbox"]');
    const params = card.querySelector('.noise-params');
    const noiseType = card.getAttribute('data-noise');
    
    card.addEventListener('click', (e) => {
        if (e.target !== checkbox && e.target.tagName !== 'INPUT') {
            checkbox.checked = !checkbox.checked;
            checkbox.dispatchEvent(new Event('change'));
        }
    });

    checkbox.addEventListener('change', () => {
        if (checkbox.checked) {
            // Uncheck all other noise options
            document.querySelectorAll('.noise-card').forEach(otherCard => {
                if (otherCard !== card) {
                    const otherCheckbox = otherCard.querySelector('input[type="checkbox"]');
                    const otherParams = otherCard.querySelector('.noise-params');
                    otherCheckbox.checked = false;
                    otherCard.classList.remove('selected');
                    otherParams.classList.remove('active');
                }
            });
            
            card.classList.add('selected');
            params.classList.add('active');
            selectedNoise = noiseType;
        } else {
            card.classList.remove('selected');
            params.classList.remove('active');
            selectedNoise = null;
        }
    });
});

// Train button
document.getElementById('trainBtn').addEventListener('click', async () => {
    if (!uploadedFile) {
        alert('Please upload a CSV file first');
        return;
    }

    if (selectedAlgos.size === 0) {
        alert('Please select at least one algorithm');
        return;
    }

    // Collect configuration
    const config = {
        algorithms: {},
        noise: null
    };

    selectedAlgos.forEach(algo => {
        const subset = document.getElementById(`subset-${algo}`).value;
        config.algorithms[algo] = { subset: subset || 'all' };
    });

    // Collect noise configuration (only one type)
    if (selectedNoise) {
        const numRows = parseInt(document.getElementById(`rows-${selectedNoise}`).value) || 0;
        const level = parseFloat(document.getElementById(`level-${selectedNoise}`).value) || 0.5;
        
        config.noise = {
            type: selectedNoise,
            num_rows: numRows,
            level: level
        };
    }

    // Show progress
    document.getElementById('progressContainer').classList.add('active');
    document.getElementById('results').classList.remove('active');
    document.getElementById('trainBtn').disabled = true;

    // Call API
    await trainModels(config);
});

async function trainModels(config) {
    const progressFill = document.getElementById('progressFill');
    const progressText = document.getElementById('progressText');

    try {
        // Create FormData
        const formData = new FormData();
        formData.append('dataset', uploadedFile);
        formData.append('config', JSON.stringify(config));

        console.log('Starting training with config:', config);

        // Update progress
        progressText.textContent = 'Uploading dataset...';
        progressFill.style.width = '20%';
        progressFill.textContent = '20%';

        // Make API call
        console.log('Fetching:', `${API_BASE_URL}/train`);
        const response = await fetch(`${API_BASE_URL}/train`, {
            method: 'POST',
            body: formData
        }).catch(err => {
            console.error('Fetch error:', err);
            throw new Error('Network error: Could not connect to server. Make sure the server is running on port 3000.');
        });

        console.log('Response status:', response.status);

        if (!response.ok) {
            let errorMessage = 'Training failed';
            try {
                const errorData = await response.json();
                console.error('Error response:', errorData);
                errorMessage = errorData.error || errorData.details || errorMessage;
            } catch (e) {
                const textError = await response.text();
                console.error('Error text:', textError);
                errorMessage = textError || errorMessage;
            }
            throw new Error(errorMessage);
        }

        progressText.textContent = 'Processing results...';
        progressFill.style.width = '80%';
        progressFill.textContent = '80%';

        const results = await response.json();
        console.log('Results received:', results);

        if (results.error) {
            throw new Error(results.error);
        }

        progressFill.style.width = '100%';
        progressFill.textContent = '100%';

        // Display results
        setTimeout(() => displayResults(results), 500);

    } catch (error) {
        console.error('Training error:', error);
        let errorMsg = error.message;
        
        // Make error message more user-friendly
        if (errorMsg.includes('Failed to fetch')) {
            errorMsg = 'Cannot connect to server. Please ensure:\n' +
                      '1. Server is running (node server.js)\n' +
                      '2. Server is on port 3000\n' +
                      '3. Check browser console (F12) for details';
        }
        
        alert('Training failed:\n\n' + errorMsg);
        document.getElementById('progressContainer').classList.remove('active');
        document.getElementById('trainBtn').disabled = false;
    }
}

function displayResults(results) {
    document.getElementById('progressContainer').classList.remove('active');
    document.getElementById('results').classList.add('active');
    document.getElementById('trainBtn').disabled = false;

    const resultsContent = document.getElementById('resultsContent');
    
    // Find best model
    let bestModel = results.best_model;
    let bestAccuracy = results.models[bestModel].accuracy;

    // Create results HTML
    let html = `
        <div class="result-card">
            <h3>🏆 Best Performing Model: ${formatModelName(bestModel)}</h3>
            <div class="metrics-grid">
                <div class="metric-box">
                    <div class="metric-value">${(bestAccuracy * 100).toFixed(2)}%</div>
                    <div class="metric-label">Accuracy</div>
                </div>
                <div class="metric-box">
                    <div class="metric-value">${(results.models[bestModel].precision * 100).toFixed(2)}%</div>
                    <div class="metric-label">Precision</div>
                </div>
                <div class="metric-box">
                    <div class="metric-value">${(results.models[bestModel].recall * 100).toFixed(2)}%</div>
                    <div class="metric-label">Recall</div>
                </div>
                <div class="metric-box">
                    <div class="metric-value">${(results.models[bestModel].f1_score * 100).toFixed(2)}%</div>
                    <div class="metric-label">F1-Score</div>
                </div>
            </div>
        </div>
    `;

    // Add PCA information
    html += `
        <div class="info-box" style="background: #e8f5e9; border-left: 4px solid #4caf50;">
            <strong>🔬 PCA Dimensionality Reduction Applied:</strong><br>
            Original Features: ${results.dataset_info.original_features} → 
            PCA Components: ${results.dataset_info.pca_components}
            ${results.dataset_info.noise_rows_added > 0 ? 
                `<br><strong>🎲 Noise Rows Added:</strong> ${results.dataset_info.noise_rows_added} rows` : ''}
        </div>
    `;

    // Add comparison for each model
    Object.keys(results.models).forEach(model => {
        const cleanMetrics = results.models[model];
        const noisyMetrics = results.models_noisy[model];

        html += `
            <div class="result-card">
                <h3>📈 ${formatModelName(model)} Performance</h3>
                <table style="width:100%; border-collapse: collapse; margin-top: 15px;">
                    <thead>
                        <tr style="background: #f8f9fa;">
                            <th style="padding: 12px; text-align: left; border: 1px solid #ddd;">Metric</th>
                            <th style="padding: 12px; text-align: center; border: 1px solid #ddd;">Clean Data</th>
                            <th style="padding: 12px; text-align: center; border: 1px solid #ddd;">With Noisy Rows</th>
                            <th style="padding: 12px; text-align: center; border: 1px solid #ddd;">Difference</th>
                        </tr>
                    </thead>
                    <tbody>
                        <tr>
                            <td style="padding: 10px; border: 1px solid #ddd;">Accuracy</td>
                            <td style="padding: 10px; text-align: center; border: 1px solid #ddd;">${(cleanMetrics.accuracy * 100).toFixed(2)}%</td>
                            <td style="padding: 10px; text-align: center; border: 1px solid #ddd;">${(noisyMetrics.accuracy * 100).toFixed(2)}%</td>
                            <td style="padding: 10px; text-align: center; border: 1px solid #ddd; color: ${getColorForDiff(cleanMetrics.accuracy - noisyMetrics.accuracy)}">${((cleanMetrics.accuracy - noisyMetrics.accuracy) * 100).toFixed(2)}%</td>
                        </tr>
                        <tr>
                            <td style="padding: 10px; border: 1px solid #ddd;">Precision</td>
                            <td style="padding: 10px; text-align: center; border: 1px solid #ddd;">${(cleanMetrics.precision * 100).toFixed(2)}%</td>
                            <td style="padding: 10px; text-align: center; border: 1px solid #ddd;">${(noisyMetrics.precision * 100).toFixed(2)}%</td>
                            <td style="padding: 10px; text-align: center; border: 1px solid #ddd; color: ${getColorForDiff(cleanMetrics.precision - noisyMetrics.precision)}">${((cleanMetrics.precision - noisyMetrics.precision) * 100).toFixed(2)}%</td>
                        </tr>
                        <tr>
                            <td style="padding: 10px; border: 1px solid #ddd;">Recall</td>
                            <td style="padding: 10px; text-align: center; border: 1px solid #ddd;">${(cleanMetrics.recall * 100).toFixed(2)}%</td>
                            <td style="padding: 10px; text-align: center; border: 1px solid #ddd;">${(noisyMetrics.recall * 100).toFixed(2)}%</td>
                            <td style="padding: 10px; text-align: center; border: 1px solid #ddd; color: ${getColorForDiff(cleanMetrics.recall - noisyMetrics.recall)}">${((cleanMetrics.recall - noisyMetrics.recall) * 100).toFixed(2)}%</td>
                        </tr>
                        <tr>
                            <td style="padding: 10px; border: 1px solid #ddd;">F1-Score</td>
                            <td style="padding: 10px; text-align: center; border: 1px solid #ddd;">${(cleanMetrics.f1_score * 100).toFixed(2)}%</td>
                            <td style="padding: 10px; text-align: center; border: 1px solid #ddd;">${(noisyMetrics.f1_score * 100).toFixed(2)}%</td>
                            <td style="padding: 10px; text-align: center; border: 1px solid #ddd; color: ${getColorForDiff(cleanMetrics.f1_score - noisyMetrics.f1_score)}">${((cleanMetrics.f1_score - noisyMetrics.f1_score) * 100).toFixed(2)}%</td>
                        </tr>
                    </tbody>
                </table>
            </div>
        `;
    });

    // Add dataset info
    html += `
        <div class="info-box">
            <strong>📋 Dataset Information:</strong><br>
            Total Samples: ${results.dataset_info.total_samples} | 
            Original Features: ${results.dataset_info.original_features} | 
            PCA Components: ${results.dataset_info.pca_components} | 
            Classes: ${results.dataset_info.classes}
            ${results.dataset_info.noise_rows_added > 0 ? 
                ` | Noisy Rows Added: ${results.dataset_info.noise_rows_added}` : ''}
        </div>
    `;

    resultsContent.innerHTML = html;

    // Store results for download
    window.trainingResults = results;
}

function formatModelName(model) {
    const names = {
        'knn': 'K-Nearest Neighbors',
        'svm': 'Support Vector Machine',
        'dt': 'Decision Tree',
        'ensemble': 'Random Forest Ensemble'
    };
    return names[model] || model;
}

function getColorForDiff(diff) {
    if (diff > 0.02) return '#dc3545'; // Red for significant performance drop
    if (diff < -0.02) return '#28a745'; // Green for improvement
    return '#666'; // Gray for minimal change
}

// Download button
document.getElementById('downloadBtn').addEventListener('click', async () => {
    if (!window.trainingResults) {
        alert('No results to download');
        return;
    }

    try {
        const response = await fetch(`${API_BASE_URL}/download-report`, {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json',
            },
            body: JSON.stringify(window.trainingResults)
        });

        if (!response.ok) {
            throw new Error('Download failed');
        }

        const blob = await response.blob();
        const url = window.URL.createObjectURL(blob);
        const a = document.createElement('a');
        a.href = url;
        a.download = 'ml-training-report.txt';
        document.body.appendChild(a);
        a.click();
        window.URL.revokeObjectURL(url);
        document.body.removeChild(a);

    } catch (error) {
        console.error('Download error:', error);
        alert('Failed to download report: ' + error.message);
    }
});