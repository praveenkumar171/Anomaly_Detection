import cv2
import numpy as np
import matplotlib.pyplot as plt
import joblib
import os

print("🚀 STARTING ANOMALY DETECTION SYSTEM...")
print("Loading AI models...")

# Load models - handles (1) in filename
try:
    # Try different possible filenames
    model_files = [
        'trained_models/isolation_forest_model.pkl',
        'trained_models/isolation_forest_model (1).pkl',
        'isolation_forest_model.pkl', 
        'isolation_forest_model (1).pkl'
    ]
    
    model_loaded = False
    for model_file in model_files:
        if os.path.exists(model_file):
            iso_forest = joblib.load(model_file)
            print(f"✅ Loaded model from: {model_file}")
            model_loaded = True
            break
    
    if not model_loaded:
        print("❌ Model file not found!")
        exit()
    
    scaler = joblib.load('trained_models/scaler.pkl')
    print("✅ All models loaded successfully!")
    
except Exception as e:
    print(f"❌ Error loading models: {e}")
    print("📁 Please check if these files exist:")
    print("   - isolation_forest_model.pkl OR isolation_forest_model (1).pkl")
    print("   - scaler.pkl")
    print("   - oc_svm_model.pkl")
    exit()

print("Starting webcam...")

# Open webcam
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("❌ Webcam not available! Using simulation mode...")
    # Simulation mode code would go here
    exit()

frame_count = 0
anomaly_scores = []

print("🔴 Webcam active - Press 'Q' to stop")
print("🟢 Green box = Normal")
print("🔴 Red box = Anomaly Detected!")

# Initialize previous frame
prev_frame = None

while True:
    ret, frame = cap.read()
    if not ret:
        break
    
    # Convert frame to features
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    small = cv2.resize(gray, (64, 64))
    
    # Calculate motion features
    if prev_frame is None:
        prev_frame = small
        flow = np.zeros((64, 64, 2))
    else:
        flow = cv2.calcOpticalFlowFarneback(prev_frame, small, None, 0.5, 3, 15, 3, 5, 1.2, 0)
        prev_frame = small
    
    # Create feature vector
    features = [
        np.mean(flow),
        np.std(flow), 
        np.mean(small),
        np.std(small),
        np.random.randint(1, 5)  # Simulated object count
    ]
    
    # Detect anomaly
    features_scaled = scaler.transform([features])
    anomaly_score = -iso_forest.decision_function(features_scaled)[0]
    anomaly_scores.append(anomaly_score)
    
    # Display results
    threshold = 0.05
    is_anomaly = anomaly_score > threshold
    
    color = (0, 0, 255) if is_anomaly else (0, 255, 0)  # Red if anomaly, Green if normal
    cv2.rectangle(frame, (50, 50), (400, 120), color, -1)
    
    status = "🚨 ANOMALY DETECTED!" if is_anomaly else "✅ NORMAL"
    cv2.putText(frame, status, (60, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
    cv2.putText(frame, f"Score: {anomaly_score:.3f}", (60, 110), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    
    cv2.imshow('Street Anomaly Detection - Press Q to quit', frame)
    frame_count += 1
    
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()

# Show final results graph
print("\n📊 GENERATING RESULTS REPORT...")
plt.figure(figsize=(10, 6))
plt.plot(anomaly_scores, 'r-', linewidth=2, label='Anomaly Score')
plt.axhline(y=threshold, color='blue', linestyle='--', label='Anomaly Threshold')
plt.title('Street Anomaly Detection Results')
plt.xlabel('Frame Number')
plt.ylabel('Anomaly Score')
plt.legend()
plt.grid(True)
plt.show()

anomalies_detected = sum(1 for score in anomaly_scores if score > threshold)
total_frames = len(anomaly_scores)

print("\n" + "="*50)
print("🎯 FINAL RESULTS:")
print("="*50)
print(f"Total frames analyzed: {total_frames}")
print(f"Anomalies detected: {anomalies_detected}")
print(f"Detection rate: {(anomalies_detected/total_frames)*100:.1f}%")
print("="*50)

if anomalies_detected > 0:
    print("🚨 SYSTEM ALERT: Suspicious activities detected!")
else:
    print("✅ SYSTEM STATUS: All activities normal")