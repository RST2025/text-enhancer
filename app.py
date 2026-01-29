from flask import Flask, request, send_file, render_template_string
import cv2
import numpy as np
import io
from pypdf import PdfReader, PdfWriter
from pdf2image import convert_from_bytes
from PIL import Image
import img2pdf
from datetime import datetime

app = Flask(__name__)

def enhance_text_image_v2(image_bytes):
    """
    Improved enhancement - preserves quality better
    Multiple methods applied gently
    """
    nparr = np.frombuffer(image_bytes, np.uint8)
    img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    
    if img is None:
        return None
    
    # Original size preserve karo
    original_height, original_width = img.shape[:2]
    
    # Grayscale
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    
    # Step 1: Very gentle bilateral filter (edges preserve hoti hain)
    bilateral = cv2.bilateralFilter(gray, d=9, sigmaColor=75, sigmaSpace=75)
    
    # Step 2: Gentle contrast with CLAHE
    clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8,8))
    contrast = clahe.apply(bilateral)
    
    # Step 3: Unsharp masking (professional technique)
    gaussian = cv2.GaussianBlur(contrast, (0, 0), 2.0)
    unsharp_image = cv2.addWeighted(contrast, 1.5, gaussian, -0.5, 0)
    
    # Step 4: Adaptive threshold with larger block size
    adaptive = cv2.adaptiveThreshold(
        unsharp_image,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        blockSize=21,  # Larger block for smoother results
        C=10
    )
    
    # Step 5: Optional - very light noise removal
    denoised = cv2.medianBlur(adaptive, 3)
    
    return denoised

def enhance_text_image_v3(image_bytes):
    """
    Alternative method - even more gentle
    Focus on clarity without harsh processing
    """
    nparr = np.frombuffer(image_bytes, np.uint8)
    img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    
    if img is None:
        return None
    
    # Grayscale
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    
    # Increase resolution temporarily for better processing
    scale_factor = 1.5
    height, width = gray.shape
    new_size = (int(width * scale_factor), int(height * scale_factor))
    upscaled = cv2.resize(gray, new_size, interpolation=cv2.INTER_CUBIC)
    
    # Gentle denoising on upscaled image
    denoised = cv2.fastNlMeansDenoising(upscaled, None, h=5, templateWindowSize=7, searchWindowSize=21)
    
    # Contrast enhancement
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
    contrast = clahe.apply(denoised)
    
    # Gentle sharpening
    kernel = np.array([[0, -0.5, 0],
                       [-0.5, 3, -0.5],
                       [0, -0.5, 0]])
    sharpened = cv2.filter2D(contrast, -1, kernel)
    
    # Otsu threshold (automatic optimal threshold)
    _, binary = cv2.threshold(sharpened, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    
    # Scale back to original size
    final = cv2.resize(binary, (width, height), interpolation=cv2.INTER_AREA)
    
    return final

def process_pdf_pages(pdf_bytes):
    """PDF ke sare pages ko enhance karta hai"""
    images = convert_from_bytes(pdf_bytes, dpi=300)
    enhanced_images = []
    
    for img in images:
        img_byte_arr = io.BytesIO()
        img.save(img_byte_arr, format='PNG')
        img_bytes = img_byte_arr.getvalue()
        
        enhanced = enhance_text_image_v3(img_bytes)
        if enhanced is not None:
            enhanced_images.append(enhanced)
    
    return enhanced_images

def create_pdf_from_images(image_arrays):
    """Enhanced images se PDF banata hai"""
    pdf_bytes_list = []
    
    for img_array in image_arrays:
        pil_img = Image.fromarray(img_array)
        
        if pil_img.mode != 'RGB':
            pil_img = pil_img.convert('RGB')
        
        img_byte_arr = io.BytesIO()
        pil_img.save(img_byte_arr, format='PNG')
        pdf_bytes_list.append(img_byte_arr.getvalue())
    
    pdf_bytes = img2pdf.convert(pdf_bytes_list)
    return pdf_bytes

HTML_TEMPLATE = '''
<!DOCTYPE html>
<html lang="hi">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Text Enhancer Pro</title>
    <style>
        * { margin: 0; padding: 0; box-sizing: border-box; }
        body {
            font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            min-height: 100vh;
            padding: 20px;
        }
        .container {
            background: white;
            border-radius: 20px;
            padding: 40px;
            box-shadow: 0 20px 60px rgba(0,0,0,0.3);
            max-width: 900px;
            margin: 0 auto;
        }
        h1 {
            text-align: center;
            color: #333;
            margin-bottom: 10px;
            font-size: 28px;
        }
        .subtitle {
            text-align: center;
            color: #666;
            margin-bottom: 30px;
            font-size: 14px;
        }
        .tabs {
            display: flex;
            gap: 10px;
            margin-bottom: 30px;
            border-bottom: 2px solid #eee;
        }
        .tab {
            padding: 15px 25px;
            cursor: pointer;
            border: none;
            background: none;
            font-size: 16px;
            color: #666;
            transition: all 0.3s;
            border-bottom: 3px solid transparent;
        }
        .tab.active {
            color: #667eea;
            border-bottom-color: #667eea;
            font-weight: bold;
        }
        .tab:hover { color: #667eea; }
        .tab-content { display: none; }
        .tab-content.active { display: block; }
        .upload-area {
            border: 3px dashed #667eea;
            border-radius: 15px;
            padding: 40px;
            text-align: center;
            cursor: pointer;
            transition: all 0.3s;
            margin-bottom: 20px;
        }
        .upload-area:hover {
            border-color: #764ba2;
            background: #f8f9ff;
        }
        .upload-area.dragover {
            background: #e8eaff;
            border-color: #764ba2;
        }
        .upload-icon { font-size: 50px; margin-bottom: 10px; }
        input[type="file"] { display: none; }
        .btn {
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            color: white;
            border: none;
            padding: 15px 30px;
            border-radius: 10px;
            cursor: pointer;
            font-size: 16px;
            width: 100%;
            transition: transform 0.2s;
            margin-top: 10px;
        }
        .btn:hover {
            transform: translateY(-2px);
            box-shadow: 0 5px 15px rgba(102, 126, 234, 0.4);
        }
        .btn:disabled { opacity: 0.5; cursor: not-allowed; }
        .preview-grid {
            display: grid;
            grid-template-columns: repeat(auto-fill, minmax(150px, 1fr));
            gap: 15px;
            margin-top: 20px;
        }
        .preview-item {
            position: relative;
            border: 2px solid #eee;
            border-radius: 10px;
            overflow: hidden;
            cursor: move;
        }
        .preview-item img {
            width: 100%;
            height: 150px;
            object-fit: cover;
        }
        .preview-item .number {
            position: absolute;
            top: 5px;
            left: 5px;
            background: #667eea;
            color: white;
            width: 30px;
            height: 30px;
            border-radius: 50%;
            display: flex;
            align-items: center;
            justify-content: center;
            font-weight: bold;
        }
        .preview-item .remove {
            position: absolute;
            top: 5px;
            right: 5px;
            background: #f5576c;
            color: white;
            width: 25px;
            height: 25px;
            border-radius: 50%;
            display: flex;
            align-items: center;
            justify-content: center;
            cursor: pointer;
            font-size: 16px;
        }
        .loading {
            display: none;
            text-align: center;
            margin-top: 20px;
        }
        .spinner {
            border: 4px solid #f3f3f3;
            border-top: 4px solid #667eea;
            border-radius: 50%;
            width: 40px;
            height: 40px;
            animation: spin 1s linear infinite;
            margin: 0 auto;
        }
        @keyframes spin {
            0% { transform: rotate(0deg); }
            100% { transform: rotate(360deg); }
        }
        .result {
            margin-top: 20px;
            display: none;
            text-align: center;
        }
        .result img {
            max-width: 100%;
            border-radius: 10px;
            margin-top: 10px;
            box-shadow: 0 5px 15px rgba(0,0,0,0.1);
        }
        .info {
            background: #e8eaff;
            padding: 15px;
            border-radius: 10px;
            margin-top: 20px;
            font-size: 13px;
            color: #555;
        }
        .success-message {
            background: #d4edda;
            color: #155724;
            padding: 15px;
            border-radius: 10px;
            margin-top: 15px;
            display: none;
        }
        .quality-badge {
            display: inline-block;
            background: #28a745;
            color: white;
            padding: 5px 15px;
            border-radius: 20px;
            font-size: 12px;
            margin-left: 10px;
        }
    </style>
</head>
<body>
    <div class="container">
        <h1>🚀 Text Enhancer Pro <span class="quality-badge">v3.0 - High Quality</span></h1>
        <p class="subtitle">Professional quality text enhancement with better clarity</p>
        
        <div class="tabs">
            <button class="tab active" onclick="switchTab('single')">📄 Single Image</button>
            <button class="tab" onclick="switchTab('multiple')">📚 Multiple Images → PDF</button>
            <button class="tab" onclick="switchTab('pdf')">📑 PDF Enhancement</button>
        </div>
        
        <!-- Single Image Tab -->
        <div id="single" class="tab-content active">
            <form id="singleForm" enctype="multipart/form-data">
                <div class="upload-area" onclick="document.getElementById('singleFile').click()">
                    <div class="upload-icon">📁</div>
                    <p><strong>Single Image Upload करें</strong></p>
                    <p style="font-size: 12px; color: #999; margin-top: 10px;">JPG, PNG - High quality output</p>
                    <input type="file" id="singleFile" name="file" accept=".jpg,.jpeg,.png">
                </div>
                <button type="submit" class="btn" id="singleBtn" disabled>✨ Enhance करें (High Quality)</button>
            </form>
            <div class="loading" id="singleLoading">
                <div class="spinner"></div>
                <p style="margin-top: 10px;">Processing with advanced algorithm...</p>
            </div>
            <div class="result" id="singleResult">
                <img id="singleResultImg" alt="Result">
                <button class="btn" id="singleDownloadBtn">⬇️ Download Enhanced Image</button>
            </div>
        </div>
        
        <!-- Multiple Images Tab -->
        <div id="multiple" class="tab-content">
            <div class="upload-area" id="multipleUploadArea">
                <div class="upload-icon">📁</div>
                <p><strong>Multiple Images Upload करें</strong></p>
                <p style="font-size: 12px; color: #999; margin-top: 10px;">
                    Drag & drop या click करें (JPG, PNG)
                </p>
                <input type="file" id="multipleFiles" multiple accept=".jpg,.jpeg,.png">
            </div>
            <div id="previewGrid" class="preview-grid"></div>
            <div class="success-message" id="multipleSuccess">
                ✅ Images sequence में arrange हो गई हैं। Drag करके reorder कर सकते हैं।
            </div>
            <button class="btn" id="multipleBtn" disabled>🔄 Process & Create PDF</button>
            <div class="loading" id="multipleLoading">
                <div class="spinner"></div>
                <p style="margin-top: 10px;">Processing all images...</p>
            </div>
            <div class="result" id="multipleResult">
                <p style="font-size: 18px; margin-bottom: 10px;">✅ PDF Successfully Created!</p>
                <button class="btn" id="multiplePdfDownloadBtn">⬇️ Download PDF</button>
            </div>
        </div>
        
        <!-- PDF Enhancement Tab -->
        <div id="pdf" class="tab-content">
            <form id="pdfForm" enctype="multipart/form-data">
                <div class="upload-area" onclick="document.getElementById('pdfFile').click()">
                    <div class="upload-icon">📑</div>
                    <p><strong>PDF File Upload करें</strong></p>
                    <p style="font-size: 12px; color: #999; margin-top: 10px;">
                        सभी pages को enhance कर देगा
                    </p>
                    <input type="file" id="pdfFile" name="file" accept=".pdf">
                </div>
                <button type="submit" class="btn" id="pdfBtn" disabled>🔄 Process PDF (High Quality)</button>
            </form>
            <div class="loading" id="pdfLoading">
                <div class="spinner"></div>
                <p style="margin-top: 10px;">Processing PDF pages...</p>
            </div>
            <div class="result" id="pdfResult">
                <p style="font-size: 18px; margin-bottom: 10px;">✅ PDF Successfully Enhanced!</p>
                <button class="btn" id="pdfDownloadBtn">⬇️ Download Enhanced PDF</button>
            </div>
        </div>
    </div>

    <script>
        let multipleImageFiles = [];
        let singleImageData = null;
        let pdfData = null;
        
        function switchTab(tabName) {
            document.querySelectorAll('.tab').forEach(t => t.classList.remove('active'));
            document.querySelectorAll('.tab-content').forEach(c => c.classList.remove('active'));
            event.target.classList.add('active');
            document.getElementById(tabName).classList.add('active');
        }
        
        // Single Image
        document.getElementById('singleFile').addEventListener('change', (e) => {
            if (e.target.files.length > 0) {
                document.getElementById('singleBtn').disabled = false;
            }
        });
        
        document.getElementById('singleForm').addEventListener('submit', async (e) => {
            e.preventDefault();
            const formData = new FormData(e.target);
            document.getElementById('singleLoading').style.display = 'block';
            document.getElementById('singleResult').style.display = 'none';
            
            const response = await fetch('/enhance', { method: 'POST', body: formData });
            const blob = await response.blob();
            singleImageData = blob;
            
            document.getElementById('singleResultImg').src = URL.createObjectURL(blob);
            document.getElementById('singleLoading').style.display = 'none';
            document.getElementById('singleResult').style.display = 'block';
        });
        
        document.getElementById('singleDownloadBtn').addEventListener('click', () => {
            const link = document.createElement('a');
            link.href = URL.createObjectURL(singleImageData);
            link.download = 'enhanced_hq_image.png';
            link.click();
        });
        
        // Multiple Images
        const multipleUploadArea = document.getElementById('multipleUploadArea');
        const multipleFilesInput = document.getElementById('multipleFiles');
        const previewGrid = document.getElementById('previewGrid');
        
        multipleUploadArea.addEventListener('click', () => multipleFilesInput.click());
        
        multipleUploadArea.addEventListener('dragover', (e) => {
            e.preventDefault();
            multipleUploadArea.classList.add('dragover');
        });
        
        multipleUploadArea.addEventListener('dragleave', () => {
            multipleUploadArea.classList.remove('dragover');
        });
        
        multipleUploadArea.addEventListener('drop', (e) => {
            e.preventDefault();
            multipleUploadArea.classList.remove('dragover');
            handleMultipleFiles(Array.from(e.dataTransfer.files));
        });
        
        multipleFilesInput.addEventListener('change', (e) => {
            handleMultipleFiles(Array.from(e.target.files));
        });
        
        function handleMultipleFiles(files) {
            multipleImageFiles = files;
            renderPreviewGrid();
            document.getElementById('multipleBtn').disabled = false;
            document.getElementById('multipleSuccess').style.display = 'block';
        }
        
        function renderPreviewGrid() {
            previewGrid.innerHTML = '';
            multipleImageFiles.forEach((file, index) => {
                const reader = new FileReader();
                reader.onload = (e) => {
                    const div = document.createElement('div');
                    div.className = 'preview-item';
                    div.draggable = true;
                    div.dataset.index = index;
                    div.innerHTML = `
                        <img src="${e.target.result}" alt="Preview">
                        <div class="number">${index + 1}</div>
                        <div class="remove" onclick="removeImage(${index})">×</div>
                    `;
                    
                    div.addEventListener('dragstart', handleDragStart);
                    div.addEventListener('dragover', handleDragOver);
                    div.addEventListener('drop', handleDrop);
                    
                    previewGrid.appendChild(div);
                };
                reader.readAsDataURL(file);
            });
        }
        
        let draggedIndex = null;
        
        function handleDragStart(e) {
            draggedIndex = parseInt(e.target.closest('.preview-item').dataset.index);
        }
        
        function handleDragOver(e) {
            e.preventDefault();
        }
        
        function handleDrop(e) {
            e.preventDefault();
            const dropIndex = parseInt(e.target.closest('.preview-item').dataset.index);
            
            if (draggedIndex !== dropIndex) {
                const temp = multipleImageFiles[draggedIndex];
                multipleImageFiles[draggedIndex] = multipleImageFiles[dropIndex];
                multipleImageFiles[dropIndex] = temp;
                renderPreviewGrid();
            }
        }
        
        function removeImage(index) {
            multipleImageFiles.splice(index, 1);
            renderPreviewGrid();
            if (multipleImageFiles.length === 0) {
                document.getElementById('multipleBtn').disabled = true;
                document.getElementById('multipleSuccess').style.display = 'none';
            }
        }
        
        document.getElementById('multipleBtn').addEventListener('click', async () => {
            const formData = new FormData();
            multipleImageFiles.forEach((file, index) => {
                formData.append('files', file);
            });
            
            document.getElementById('multipleLoading').style.display = 'block';
            document.getElementById('multipleResult').style.display = 'none';
            
            const response = await fetch('/enhance-multiple', { method: 'POST', body: formData });
            pdfData = await response.blob();
            
            document.getElementById('multipleLoading').style.display = 'none';
            document.getElementById('multipleResult').style.display = 'block';
        });
        
        document.getElementById('multiplePdfDownloadBtn').addEventListener('click', () => {
            const link = document.createElement('a');
            link.href = URL.createObjectURL(pdfData);
            link.download = 'enhanced_hq_document.pdf';
            link.click();
        });
        
        // PDF Enhancement
        document.getElementById('pdfFile').addEventListener('change', (e) => {
            if (e.target.files.length > 0) {
                document.getElementById('pdfBtn').disabled = false;
            }
        });
        
        document.getElementById('pdfForm').addEventListener('submit', async (e) => {
            e.preventDefault();
            const formData = new FormData(e.target);
            
            document.getElementById('pdfLoading').style.display = 'block';
            document.getElementById('pdfResult').style.display = 'none';
            
            const response = await fetch('/enhance-pdf', { method: 'POST', body: formData });
            pdfData = await response.blob();
            
            document.getElementById('pdfLoading').style.display = 'none';
            document.getElementById('pdfResult').style.display = 'block';
        });
        
        document.getElementById('pdfDownloadBtn').addEventListener('click', () => {
            const link = document.createElement('a');
            link.href = URL.createObjectURL(pdfData);
            link.download = 'enhanced_hq_pdf.pdf';
            link.click();
        });
    </script>
</body>
</html>
'''

@app.route('/')
def index():
    return render_template_string(HTML_TEMPLATE)

@app.route('/enhance', methods=['POST'])
def enhance_single():
    """Single image enhancement - High Quality v3"""
    if 'file' not in request.files:
        return 'No file uploaded', 400
    
    file = request.files['file']
    try:
        image_bytes = file.read()
        enhanced = enhance_text_image_v3(image_bytes)
        
        if enhanced is None:
            return 'Error processing image', 500
        
        _, buffer = cv2.imencode('.png', enhanced)
        
        return send_file(
            io.BytesIO(buffer.tobytes()),
            mimetype='image/png',
            as_attachment=True,
            download_name='enhanced_hq.png'
        )
    except Exception as e:
        return f'Error: {str(e)}', 500

@app.route('/enhance-multiple', methods=['POST'])
def enhance_multiple():
    """Multiple images ko enhance karke ek PDF banata hai"""
    try:
        files = request.files.getlist('files')
        
        if not files:
            return 'No files uploaded', 400
        
        enhanced_images = []
        
        for file in files:
            image_bytes = file.read()
            enhanced = enhance_text_image_v3(image_bytes)
            
            if enhanced is not None:
                enhanced_images.append(enhanced)
        
        if not enhanced_images:
            return 'No images could be processed', 500
        
        pdf_bytes = create_pdf_from_images(enhanced_images)
        
        return send_file(
            io.BytesIO(pdf_bytes),
            mimetype='application/pdf',
            as_attachment=True,
            download_name=f'enhanced_hq_doc_{datetime.now().strftime("%Y%m%d_%H%M%S")}.pdf'
        )
    except Exception as e:
        return f'Error: {str(e)}', 500

@app.route('/enhance-pdf', methods=['POST'])
def enhance_pdf():
    """PDF ke sare pages ko enhance karta hai"""
    if 'file' not in request.files:
        return 'No file uploaded', 400
    
    file = request.files['file']
    try:
        pdf_bytes = file.read()
        enhanced_images = process_pdf_pages(pdf_bytes)
        
        if not enhanced_images:
            return 'No pages could be processed', 500
        
        pdf_bytes = create_pdf_from_images(enhanced_images)
        
        return send_file(
            io.BytesIO(pdf_bytes),
            mimetype='application/pdf',
            as_attachment=True,
            download_name=f'enhanced_hq_pdf_{datetime.now().strftime("%Y%m%d_%H%M%S")}.pdf'
        )
    except Exception as e:
        return f'Error: {str(e)}', 500

if __name__ == '__main__':
    print("="*70)
    print("🚀 Text Enhancer Pro v3.0 - High Quality Edition")
    print("="*70)
    print("\n✨ Server Starting...")
    print("="*70)
    
    # Production mode for Render deployment
    import os
    port = int(os.environ.get('PORT', 5000))
    app.run(host='0.0.0.0', port=port)
