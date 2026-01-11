const express = require('express');
const multer = require('multer');
const cors = require('cors');
const path = require('path');
const fs = require('fs');
const { spawn } = require('child_process');

const app = express();
const PORT = 3000;

// Middleware
app.use(cors({
    origin: '*',
    methods: ['GET', 'POST'],
    allowedHeaders: ['Content-Type']
}));
app.use(express.json());

// Serve static files from 'public' directory
app.use(express.static('public'));

// Also try serving from current directory as fallback
app.use(express.static('.'));

// Health check endpoint
app.get('/api/health', (req, res) => {
    res.json({ status: 'ok', message: 'Server is running' });
});

// Configure multer for file uploads
const storage = multer.diskStorage({
    destination: (req, file, cb) => {
        const uploadDir = './uploads';
        if (!fs.existsSync(uploadDir)) {
            fs.mkdirSync(uploadDir);
        }
        cb(null, uploadDir);
    },
    filename: (req, file, cb) => {
        cb(null, Date.now() + '-' + file.originalname);
    }
});

const upload = multer({ 
    storage: storage,
    fileFilter: (req, file, cb) => {
        if (path.extname(file.originalname) === '.csv') {
            cb(null, true);
        } else {
            cb(new Error('Only CSV files are allowed'));
        }
    }
});

// Routes
app.post('/api/train', upload.single('dataset'), async (req, res) => {
    console.log('\n=== New Training Request ===');
    console.log('Time:', new Date().toISOString());
    
    try {
        if (!req.file) {
            console.error('Error: No file uploaded');
            return res.status(400).json({ error: 'No file uploaded' });
        }

        console.log('File received:', req.file.originalname, `(${req.file.size} bytes)`);

        const config = JSON.parse(req.body.config);
        const filePath = req.file.path;

        console.log('Config:', JSON.stringify(config, null, 2));

        // Call Python ML engine
        const pythonProcess = spawn('python', [
            'ml_engine.py',
            filePath,
            JSON.stringify(config)
        ]);

        let output = '';
        let errorOutput = '';

        pythonProcess.stdout.on('data', (data) => {
            output += data.toString();
            console.log('Python output:', data.toString());
        });

        pythonProcess.stderr.on('data', (data) => {
            errorOutput += data.toString();
            console.error('Python error:', data.toString());
        });

        pythonProcess.on('close', (code) => {
            // Clean up uploaded file first
            try {
                if (fs.existsSync(filePath)) {
                    fs.unlinkSync(filePath);
                }
            } catch (cleanupError) {
                console.error('Cleanup error:', cleanupError);
            }

            if (code !== 0) {
                console.error('Python process exited with code:', code);
                console.error('Error output:', errorOutput);
                return res.status(500).json({ 
                    error: 'Training failed', 
                    details: errorOutput || 'Unknown error occurred'
                });
            }

            try {
                // Parse the last valid JSON from output (in case of multiple outputs)
                const lines = output.trim().split('\n');
                let results = null;
                
                // Try to find valid JSON, starting from the last line
                for (let i = lines.length - 1; i >= 0; i--) {
                    try {
                        const parsed = JSON.parse(lines[i]);
                        if (parsed.success || parsed.error) {
                            results = parsed;
                            break;
                        }
                    } catch (e) {
                        continue;
                    }
                }
                
                if (!results) {
                    throw new Error('No valid JSON output found');
                }
                
                if (results.error) {
                    return res.status(500).json(results);
                }
                
                res.json(results);
            } catch (parseError) {
                console.error('Parse error:', parseError);
                console.error('Output was:', output);
                res.status(500).json({ 
                    error: 'Failed to parse results',
                    details: parseError.message,
                    output: output.substring(0, 500) // Send first 500 chars for debugging
                });
            }
        });

    } catch (error) {
        console.error('Server error:', error);
        res.status(500).json({ error: error.message });
    }
});

app.post('/api/download-report', (req, res) => {
    try {
        const results = req.body;
        
        // Generate report
        const reportContent = generateReport(results);
        const reportPath = `./reports/report-${Date.now()}.txt`;
        
        if (!fs.existsSync('./reports')) {
            fs.mkdirSync('./reports');
        }
        
        fs.writeFileSync(reportPath, reportContent);
        
        res.download(reportPath, 'ml-training-report.txt', (err) => {
            if (err) {
                console.error('Download error:', err);
            }
            // Clean up report file
            fs.unlinkSync(reportPath);
        });
    } catch (error) {
        res.status(500).json({ error: error.message });
    }
});

function generateReport(results) {
    let report = '='.repeat(70) + '\n';
    report += 'AI MODEL TRAINING REPORT WITH PCA\n';
    report += '='.repeat(70) + '\n\n';
    
    report += `Generated: ${new Date().toLocaleString()}\n\n`;
    
    // Dataset info
    report += 'DATASET INFORMATION:\n';
    report += '-'.repeat(70) + '\n';
    report += `Total Samples: ${results.dataset_info.total_samples}\n`;
    report += `Original Features: ${results.dataset_info.original_features}\n`;
    report += `PCA Components: ${results.dataset_info.pca_components}\n`;
    report += `Number of Classes: ${results.dataset_info.classes}\n`;
    if (results.dataset_info.noise_rows_added > 0) {
        report += `Noisy Rows Added: ${results.dataset_info.noise_rows_added}\n`;
    }
    report += '\n';
    
    report += 'MODELS TRAINED (CLEAN DATA):\n';
    report += '-'.repeat(70) + '\n';
    
    for (const [model, metrics] of Object.entries(results.models)) {
        report += `\n${model.toUpperCase()}\n`;
        report += `  Accuracy:  ${(metrics.accuracy * 100).toFixed(2)}%\n`;
        report += `  Precision: ${(metrics.precision * 100).toFixed(2)}%\n`;
        report += `  Recall:    ${(metrics.recall * 100).toFixed(2)}%\n`;
        report += `  F1-Score:  ${(metrics.f1_score * 100).toFixed(2)}%\n`;
    }
    
    if (results.dataset_info.noise_rows_added > 0) {
        report += '\n\nMODELS TRAINED (WITH NOISY ROWS):\n';
        report += '-'.repeat(70) + '\n';
        
        for (const [model, metrics] of Object.entries(results.models_noisy)) {
            report += `\n${model.toUpperCase()}\n`;
            report += `  Accuracy:  ${(metrics.accuracy * 100).toFixed(2)}%\n`;
            report += `  Precision: ${(metrics.precision * 100).toFixed(2)}%\n`;
            report += `  Recall:    ${(metrics.recall * 100).toFixed(2)}%\n`;
            report += `  F1-Score:  ${(metrics.f1_score * 100).toFixed(2)}%\n`;
        }
        
        report += '\n\nPERFORMANCE DEGRADATION DUE TO NOISE:\n';
        report += '-'.repeat(70) + '\n';
        
        for (const model of Object.keys(results.models)) {
            const cleanAcc = results.models[model].accuracy;
            const noisyAcc = results.models_noisy[model].accuracy;
            const degradation = ((cleanAcc - noisyAcc) * 100).toFixed(2);
            
            report += `\n${model.toUpperCase()}: ${degradation}% accuracy loss\n`;
        }
    }
    
    report += '\n\n' + '='.repeat(70) + '\n';
    report += `BEST MODEL: ${results.best_model.toUpperCase()}\n`;
    report += `BEST ACCURACY: ${(results.models[results.best_model].accuracy * 100).toFixed(2)}%\n`;
    report += '='.repeat(70) + '\n';
    
    return report;
}

app.listen(PORT, () => {
    console.log(`Server running on http://localhost:${PORT}`);
});