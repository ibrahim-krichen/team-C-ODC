import streamlit as st
import cv2
import numpy as np
import mediapipe as mp
# --- MOCK FUNCTIONS ---
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms, models
from PIL import Image


from mediapipe.tasks import python
from mediapipe.tasks.python import vision

# 1. INITIALIZE THE DETECTOR GLOBALLY
# Do this once when your script starts, not inside the function.
base_options = python.BaseOptions(model_asset_path='hand_landmarker.task')
options = vision.HandLandmarkerOptions(
    base_options=base_options,
    running_mode=vision.RunningMode.IMAGE, # Use IMAGE for individual frames
    num_hands=1,
    min_hand_detection_confidence=0.5
)
detector = vision.HandLandmarker.create_from_options(options)

def extract_hand_crop_with_landmarks(frame, detector, margin=40):
    """
    Extracts a cropped image of a hand, its bounding box, label, and a visualized crop.
    Requires a pre-initialized mediapipe vision.HandLandmarker object.
    """
    HAND_CONNECTIONS = frozenset([
        (0, 1), (1, 2), (2, 3), (3, 4),
        (0, 5), (5, 6), (6, 7), (7, 8),
        (0, 9), (9, 10), (10, 11), (11, 12),
        (0, 13), (13, 14), (14, 15), (15, 16),
        (0, 17), (17, 18), (18, 19), (19, 20),
        (5, 9), (9, 13), (13, 17),
    ])

    if frame is None:
        raise ValueError("frame est None : image non chargée")

    h, w, _ = frame.shape

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

    results = detector.detect(mp_image)

    if not results.hand_landmarks:
        return None, None, None, None

    hand_landmarks = results.hand_landmarks[0]
    handedness = results.handedness[0]

    xs = []
    ys = []

    for lm in hand_landmarks:
        x = int(lm.x * w)
        y = int(lm.y * h)
        xs.append(x)
        ys.append(y)

    x_min = max(min(xs) - margin, 0)
    y_min = max(min(ys) - margin, 0)
    x_max = min(max(xs) + margin, w)
    y_max = min(max(ys) + margin, h)

    hand_crop = frame[y_min:y_max, x_min:x_max].copy()
    hand_crop_landmarks = hand_crop.copy()

    crop_points = [(x - x_min, y - y_min) for x, y in zip(xs, ys)]

    for connection in HAND_CONNECTIONS:
        start_idx, end_idx = connection
        x1, y1 = crop_points[start_idx]
        x2, y2 = crop_points[end_idx]
        cv2.line(hand_crop_landmarks, (x1, y1), (x2, y2), (0, 255, 0), 2)

    for x, y in crop_points:
        cv2.circle(hand_crop_landmarks, (x, y), 4, (0, 0, 255), -1)

    hand_label = handedness[0].category_name

    return hand_crop, (x_min, y_min, x_max, y_max), hand_label, hand_crop_landmarks
def mock_model_predict(cropped_image):
    """
    Empty model function that receives the crop and always returns 'A'.
    """
    return 'A'




def setup_model(checkpoint_path: str, device: str = None):
    """
    Loads the saved checkpoint and returns the model, class names, and device.

    Args:
        checkpoint_path: Path to the .pth checkpoint file.
        device: "cuda", "cpu", or None (auto-detect).

    Returns:
        (model, class_names, device)
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device)

    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    class_names = checkpoint["class_names"]
    num_classes = len(class_names)

    model = models.resnet18(weights=None)
    model.fc = nn.Sequential(
        nn.Dropout(0.3),
        nn.Linear(model.fc.in_features, num_classes),
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()

    print(f"Model loaded on {device} — {num_classes} classes")
    return model, class_names, device


def predict(frame, model, class_names, device):
    """
    Predicts the ASL label for a single image.

    Args:
        image_path: Path to the image file.
        model: The loaded ResNet model.
        class_names: List of class label strings.
        device: torch.device to run inference on.

    Returns:
        (label, confidence_percent)
    """
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ])
    img = Image.fromarray(frame)
    tensor = transform(img).unsqueeze(0).to(device)

    with torch.no_grad():
        output = model(tensor)
        probs = F.softmax(output, dim=1)
        confidence, predicted = probs.max(1)

    label = class_names[predicted.item()]
    conf = confidence.item() * 100
    print(f"Prediction: {label}  (confidence: {conf:.1f}%)")
    return label, conf


# ── Usage ─────────────────────────────────────────────────────────────


# --- STREAMLIT UI ---

st.title("Webcam Processing App")
st.write("This app captures your webcam, crops a random section, passes it to a mock model, and displays the prediction.")

# A checkbox to turn the webcam on and off
run_webcam = st.checkbox('Start Webcam')

# An empty placeholder in Streamlit to hold our video frames
frame_placeholder = st.empty()

# --- MAIN WEBCAM LOOP ---
cap = None  # Initialize cap variable
# --- MAIN WEBCAM LOOP ---
model, class_names, device = setup_model("asl_resnet18.pth")

if run_webcam:
    # 0 is usually the default ID for your primary webcam
    cap = cv2.VideoCapture(0)
    
    try:
        while run_webcam:
            ret, frame = cap.read()
            
            if not ret:
                st.error("Failed to capture video from webcam.")
                break
                
            # OpenCV captures in BGR format, but Streamlit expects RGB
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frame_rgb = cv2.flip(frame_rgb, 1)  # Mirror the image for a more natural webcam feel
            
            # 1. Pass the frame AND the global detector to our Mediapipe function
            extracted_data = extract_hand_crop_with_landmarks(frame_rgb, detector)
            
            # 2. Check if a hand was actually detected before trying to process it
            if extracted_data[0] is not None:
                cropped_img, bbox, _, _ = extracted_data
                
                # Unpack the absolute coordinates (x_min, y_min, x_max, y_max)
                x_min, y_min, x_max, y_max = bbox
                
                # 3. Pass the cropped image to our mock Model
                prediction , _= predict(cropped_img, model, class_names, device)
                # 4. Draw the results on the original full frame
                cv2.rectangle(frame_rgb, (x_min, y_min), (x_max, y_max), (0, 255, 0), 2)
                cv2.putText(frame_rgb, f"Pred: {prediction}", (x_min + 10, y_min + 40), 
                            cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 3, cv2.LINE_AA)
            
            # 5. Display the whole modified image in the Streamlit placeholder
            frame_placeholder.image(frame_rgb, channels="RGB")
            
    finally:
        # GUARANTEED CLEANUP: 
        # When you uncheck the box, Streamlit interrupts the 'while' loop. 
        # The 'finally' block ensures the camera is forced to turn off during that interruption.
        if cap is not None:
            cap.release()

else:
    st.write("Check the box above to start the camera feed.")