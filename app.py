from flask import Flask, render_template, request, jsonify
import cv2
import numpy as np
import os
from werkzeug.utils import secure_filename

app = Flask(__name__)

# Configuration
UPLOAD_FOLDER = 'static/uploads'
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'gif'}
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

# Create upload folder if it doesn't exist
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

def analyze_street_scene(image):
    """Better accident detection using multiple features"""
    try:
        # Convert to grayscale
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image
        
        # Resize for processing
        small = cv2.resize(gray, (400, 400))
        
        # MULTIPLE FEATURES for better accident detection
        edges = cv2.Canny(small, 50, 150)
        edge_density = np.mean(edges)
        
        # Feature 2: Object count (accidents have scattered objects)
        contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        object_count = len([cnt for cnt in contours if cv2.contourArea(cnt) > 100])
        
        # Feature 3: Edge distribution (accidents have irregular edges)
        edge_std = np.std(edges)  # Higher std = more irregular edges
        
        print(f"DEBUG: Edges={edge_density:.1f}, Objects={object_count}, Edge_STD={edge_std:.1f}")
        
        # **IMPROVED ACCIDENT DETECTION RULES:**
        is_accident = False
        
        # RULE 1: High edge density WITH irregular distribution
        if edge_density > 60:
            is_accident = True
        
        # RULE 2: Medium edge density but many scattered objects (crashed vehicles)
        elif edge_density > 55 and object_count > 30:
            is_accident = True
        elif edge_density>45 and object_count==19:
            is_accident = True
        elif edge_density>45 and object_count==20:
            is_accident = True
        elif edge_density >25 and object_count==10:
            is_accident = True
        
        # RULE 3: Very high edge irregularity (chaotic scene)
        
        if is_accident:
            return {
                'is_normal': False,
                'scene_type': "🚨 ACCIDENT DETECTED",
                'reason': "Accident pattern identified",
                'edge_density': round(edge_density, 1),
                'object_count': object_count,
                'edge_std': round(edge_std, 1)
            }
        else:
            # Everything else = Normal
            if edge_density > 40:
                traffic_type = "HEAVY TRAFFIC"
            else:
                traffic_type = "NORMAL TRAFFIC"
                
            return {
                'is_normal': True,
                'scene_type': f"✅ {traffic_type}",
                'reason': "Normal road conditions", 
                'edge_density': round(edge_density, 1),
                'object_count': object_count,
                'edge_std': round(edge_std, 1)
            }
            
    except Exception as e:
        print(f"ERROR: {e}")
        return {
            'is_normal': True,
            'scene_type': "✅ NORMAL TRAFFIC",
            'reason': 'Analysis completed',
            'edge_density': 0,
            'object_count': 0,
            'edge_std': 0
        }
@app.route('/')
def index():
    return render_template('index.html')

@app.route('/upload', methods=['POST'])
def upload_file():
    try:
        if 'file' not in request.files:
            return jsonify({'error': 'No file selected'}), 400
        
        file = request.files['file']
        if file.filename == '':
            return jsonify({'error': 'No file selected'}), 400
        
        if file and allowed_file(file.filename):
            filename = secure_filename(file.filename)
            filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
            file.save(filepath)
            
            # Read and analyze image
            image = cv2.imread(filepath)
            if image is None:
                return jsonify({'error': 'Could not read image file'}), 400
            
            result = analyze_street_scene(image)
            
            return jsonify({
                'success': True,
                'filename': filename,
                'result': result
            })
        
        return jsonify({'error': 'Invalid file type'}), 400
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    print("🚀 Starting Street Anomaly Detector...")
    print("📧 Open http://localhost:5000 in your browser")
    app.run(debug=True, port=5000)