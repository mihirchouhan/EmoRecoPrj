import logging
import os
import io
import contextlib
from pathlib import Path

logging.getLogger("modelscope").setLevel(logging.ERROR)
logging.getLogger("modelscope_hub").setLevel(logging.ERROR)
logging.getLogger("modelscope_hub.download").setLevel(logging.ERROR)
logging.basicConfig(level=logging.ERROR) 
logging.getLogger("funasr").setLevel(logging.ERROR)

from funasr import AutoModel

MODEL_PATH = (
    Path(__file__).parent
    / "models"
    / "wavlm"
)

class SpeechEmotionRecognizer:

    # -----------------------------------------------------------------

    EMOTIONS = [
        "Angry",
        "Contempt",
        "Disgust",
        "Fear",
        "Happy",
        "Neutral",
        "Sad",
        "Surprise"
    ]

    # -----------------------------------------------------------------

    LABEL_MAPPING = {
        "angry": "Angry",
        "disgusted": "Disgust",
        "fearful": "Fear",
        "happy": "Happy",
        "neutral": "Neutral",
        "sad": "Sad",
        "surprised": "Surprise",
    }

    # -----------------------------------------------------------------

    def __init__(
        self,
        model_name=str(MODEL_PATH)
    ):

        

        with open(os.devnull, "w") as fnull:
            with contextlib.redirect_stdout(fnull):
                with contextlib.redirect_stderr(fnull):
                    self.model = AutoModel(
                        model=model_name,
                        disable_update=True
                    )

        

    # -----------------------------------------------------------------

    def predict(self, audio_path):

        result = self.model.generate(input=audio_path)

        raw = result[0]

        labels = raw.get("labels", [])
        scores = raw.get("scores", [])
        embedding = raw.get("feats", None)

        # -------------------------------------------------------------
        # Initialize probabilities using FER ordering
        # -------------------------------------------------------------

        probs = {
            emotion: 0.0
            for emotion in self.EMOTIONS
        }

        # -------------------------------------------------------------
        # Fill probabilities
        # -------------------------------------------------------------

        for label, score in zip(labels, scores):

            if "/" in label:
                english = label.split("/")[-1].lower()
            else:
                english = label.lower()

            if english in self.LABEL_MAPPING:

                mapped = self.LABEL_MAPPING[english]

                probs[mapped] = float(score)

        # -------------------------------------------------------------
        # Normalize probabilities
        # (Other and <unk> are ignored)
        # -------------------------------------------------------------

        total = sum(probs.values())

        if total > 0:

            probs = {
                emotion: value / total
                for emotion, value in probs.items()
            }

        emotion = max(probs, key=probs.get)
        
        raw["embedding"] = embedding

        print(probs)
        print("-" * 60)

        return emotion, probs, raw

    # -----------------------------------------------------------------

    def predict_label(self, audio_path):

        emotion, _, _ = self.predict(audio_path)

        return emotion


# ----------------------------------------------------------------------

_model = SpeechEmotionRecognizer()


def classify_audio(audio_path):
    """
    Convenience function.

    Example
    -------
    emotion, probs, raw = classify_audio(audio_path)
    """

    return _model.predict(audio_path)