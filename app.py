import cv2
import gradio as gr
import os

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
os.environ["GLOG_minloglevel"] = "3"
os.environ["ABSL_MIN_LOG_LEVEL"] = "3"

from detector import detect_face
from video_model import classify_face
from audio_model import classify_audio
from fusion import fuse_predictions


# ----------------------------------------------------------
# Configuration
# ----------------------------------------------------------

FRAME_SKIP = 5          # Process every 5th frame
CONF_THRESHOLD = 0.45   # Ignore low-confidence predictions


# ----------------------------------------------------------
# Video Emotion Prediction
# ----------------------------------------------------------

def predict_clip_emotion(video_path, audio_path):
    """
    Predict emotion from a recorded video clip.
    """

    if video_path is None:
        return {"No video": 1.0}, {"No video": 1.0}

    cap = cv2.VideoCapture(video_path)

    if not cap.isOpened():
        return {"Video Error": 1.0}, {"Video Error": 1.0}

    collected_probs = []

    frame_count = 0
    sample_every = FRAME_SKIP

    while True:

        ret, frame = cap.read()

        if not ret:
            break

        if frame_count % sample_every == 0:

            face, _ = detect_face(frame)

            if face is not None:

                try:

                    emotion, probs, _ = classify_face(face)

                    
                    collected_probs.append(probs)

                except Exception as e:
                    print(e)

        frame_count += 1

    cap.release()

    if len(collected_probs) == 0:
        return {"No face detected": 1.0}, {"No face detected": 1.0}

    labels = collected_probs[0].keys()

    avg_probs = {}

    for label in labels:

        avg_probs[label] = sum(
            p[label] for p in collected_probs
        ) / len(collected_probs)

    top_emotion = max(avg_probs, key=avg_probs.get)

    # ----------------------------------------------------------
    # Audio Prediction
    # ----------------------------------------------------------

    if audio_path is not None:

        try:

            audio_emotion, audio_probs, _ = classify_audio(audio_path)

        except Exception as e:

            print(e)

            audio_emotion = "Audio Error"

            audio_probs = {
                emotion: 0.0
                for emotion in avg_probs.keys()
        }

    else:

        audio_emotion = "No Audio"

        audio_probs = {
            emotion: 0.0
            for emotion in avg_probs.keys()
    }

    # ----------------------------------------------------------
    # Multimodal Fusion
    # ----------------------------------------------------------

    final_emotion, fusion_probs, fusion_info = fuse_predictions(
        avg_probs,
        audio_probs
    )

    # ----------------------------------------------------------
    # Print predictions
    # ----------------------------------------------------------

    
    print("------------------------------")
    print("FINAL :", final_emotion)
    print("==============================\n")

    return (
        {final_emotion: fusion_probs[final_emotion]},
        fusion_probs
    )


# ----------------------------------------------------------
# Gradio UI
# ----------------------------------------------------------

with gr.Blocks(title="Multimodal Emotion Recognition") as demo:

    gr.Markdown("# 🎭 Multimodal Emotion Recognition")

    gr.Markdown(
        """
Record a **3–5 second** clip using your webcam and microphone.
"""
    )

    with gr.Row():

        with gr.Column():

            video_input = gr.Video(
                sources=["webcam"],
                label="🎥 Webcam",
                height=360
            )

        with gr.Column():

            audio_input = gr.Audio(
                sources=["microphone"],
                type="filepath",
                label="🎤 Microphone (Phase 2)"
            )

    predict_button = gr.Button(
        "🔍 Predict Emotion",
        variant="primary",
        size="lg"
    )

    with gr.Row():

        emotion_output = gr.Label(
            label="Predicted Emotion",
            num_top_classes=1
        )

        probability_output = gr.Label(
            label="Confidence Scores",
            num_top_classes=8
        )

    predict_button.click(
        fn=predict_clip_emotion,
        inputs=[
            video_input,
            audio_input
        ],
        outputs=[
            emotion_output,
            probability_output
        ]
    )


if __name__ == "__main__":
    demo.queue().launch()