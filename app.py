from flask import Flask, render_template, Response, request, jsonify,send_file
import cv2
import mediapipe as mp
import numpy as np
from PIL import Image, ImageOps
from keras.models import load_model
from gtts import gTTS
import tempfile
from googletrans import Translator
import requests
import google.generativeai as genai
# import tensorflow as tf
# from tensorflow.keras.models import load_model




# # Check if CUDA GPU is available
# if tf.test.is_gpu_available():
#     # If available, set the device to GPU
#     physical_devices = tf.config.experimental.list_physical_devices('GPU')
#     tf.config.experimental.set_memory_growth(physical_devices[0], True)
#     print("Using GPU")
# else:
#     print("GPU not available, falling back to CPU.")


app = Flask(__name__)

model = load_model("keras_model.h5", compile=False)
class_names = [line.strip() for line in open("labels.txt", "r").readlines()]

mp_hands = mp.solutions.hands
hands = mp_hands.Hands(static_image_mode=False, max_num_hands=1, min_detection_confidence=0.5)
mp_drawing = mp.solutions.drawing_utils

global_last_frame = None
stored_class_names = ["A","P","P","L","E"]


def predict(image):
    size = (224, 224)
    image_pil = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    image_resized = ImageOps.fit(image_pil, size, Image.LANCZOS)
    image_array = np.asarray(image_resized)
    normalized_image_array = (image_array.astype(np.float32) / 127.5) - 1
    data = np.ndarray(shape=(1, 224, 224, 3), dtype=np.float32)
    data[0] = normalized_image_array
    prediction = model.predict(data)
    index = np.argmax(prediction)
    class_name = class_names[index]
    confidence_score = prediction[0][index]
    return class_name, confidence_score


def save_word_sound(word, file_name):
    word_str = ''.join(word)
    tts = gTTS(text=word_str, lang='en')
    tts.save(file_name)


cap = cv2.VideoCapture(0)  

def generate_frames_normal():
    while True:
        success, frame = cap.read()
        frame=cv2.flip(frame,1)

        if not success:
            break
        else:
            ret, buffer = cv2.imencode('.jpg', frame)
            frame = buffer.tobytes()
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')

def generate_frames_mediapipe():
    global global_last_frame
    ret, test_frame = cap.read()
    if not ret:
        raise Exception("Failed to capture video frame.")

    white_bg = np.full((test_frame.shape[0], test_frame.shape[1], 3), 255, dtype=np.uint8)
    
    while True:
        success, frame = cap.read()
        if not success:
            break
        frame=cv2.flip(frame,1)
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = hands.process(frame_rgb)

        output_frame = white_bg.copy()

        if results.multi_hand_landmarks:
            for hand_landmarks in results.multi_hand_landmarks:
                mp_drawing.draw_landmarks(
                    output_frame,
                    hand_landmarks,
                    mp_hands.HAND_CONNECTIONS,
                    mp_drawing.DrawingSpec(color=(0, 0, 255), thickness=2, circle_radius=2),
                    mp_drawing.DrawingSpec(color=(0, 255, 0), thickness=2))
            
            class_name, confidence = predict(output_frame)
            cv2.putText(output_frame, f'{class_name}: {confidence:.2f}', (10, 30), 
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2, cv2.LINE_AA)

        global_last_frame = output_frame
        ret, buffer = cv2.imencode('.jpg', output_frame)
        frame = buffer.tobytes()
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')
        


def translate_array_to_tamil(word,lang):
    translator = Translator()
    print(word)
    translated = translator.translate(word, dest=lang)
    return translated.text

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/translate', methods=['POST'])
def translate_text():   
    word = ''.join(stored_class_names)
    lang = 'ta'  # Tamil
    print(word)
    # translator = Translator()
    translated = translate_array_to_tamil(word,lang)
    print(translated)
    return jsonify(translated=translated)

@app.route('/video_normal')
def video_normal():
    return Response(generate_frames_normal(), mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/video_mediapipe')
def video_mediapipe():
    return Response(generate_frames_mediapipe(), mimetype='multipart/x-mixed-replace; boundary=frame')



@app.route('/store_class_name', methods=['POST'])
def store_class_name():
    global stored_class_names
    if global_last_frame is not None:
        class_name, _ = predict(global_last_frame)
        stored_class_names.append(class_name)
        print(f"Stored class name: {class_name}")
        return jsonify({"message": "Class name stored", "class_name": class_name})
    return jsonify({"error": "No frame available"}), 400

@app.route('/get_stored_class_names', methods=['GET'])
def get_stored_class_names():
    return jsonify(stored_class_names)

@app.route('/clear_stored_class_names', methods=['POST'])
def clear_stored_class_names():
    global stored_class_names
    stored_class_names = []
    return jsonify({"message": "Stored class names cleared"})

@app.route('/backspace', methods=['POST'])
def backspace():
    global stored_class_names
    stored_class_names = stored_class_names[:-1]
    return jsonify({"message": "letter cleared"})


@app.route('/play_word', methods=['POST'])
def play_word():
    word=stored_class_names
    print(word)
    save_word_sound(word, "word_sound.mp3")
    return send_file("word_sound.mp3", as_attachment=True)



def get_report(word,api_key):
    genai.configure(api_key="AIzaSyB2LBlU1icel_vqXvVgbzb2wGMpSWXaKBU")
    model = genai.GenerativeModel('gemini-pro')
    data= f"Describe the word in 2 points {word}"
    response = model.generate_content(data)
    answer = response.text
    print(answer)
    return answer

@app.route('/describe', methods=['GET', 'POST'])
def home():
        search_query = stored_class_names
        word_str = ''.join(search_query)
        image_url = fetch_image(word_str)
        print(word_str)
        report=get_report(word_str,api_key="AIzaSyB2LBlU1icel_vqXvVgbzb2wGMpSWXaKBU")
        return jsonify({"image_urls": image_url, "reports": report})
        

def fetch_image(query):
    client_id = '1nGeZVb8pXx3E2mRrZqyGiAsKfsH-oyJ_1dAprhvOWw'  
    url = "https://api.unsplash.com/search/photos"
    params = {
        'query': query,
        'client_id': client_id,
        'page': 1,
        'per_page': 1
    }
    try:
        response = requests.get(url, params=params)
        data = response.json()
        return data['results'][0]['urls']['regular']
    except:
        return None



if __name__ == "__main__":
    app.run(debug=True,host="0.0.0.0",port=5000)
