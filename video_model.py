import cv2
import numpy as np
import onnxruntime as ort


class EmotionRecognizer:
    """
    """

    # ------------------------------------------------------------------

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

    # ------------------------------------------------------------------

    def __init__(
        self,
        model_path="models/videomae_fer.onnx",
        normalize=False
    ):

        self.normalize = normalize

        self.session = ort.InferenceSession(
            model_path,
            providers=["CPUExecutionProvider"]
        )

        self.input_name = self.session.get_inputs()[0].name
        self.output_name = self.session.get_outputs()[0].name

    # ------------------------------------------------------------------

    def preprocess(self, face):

        gray = cv2.cvtColor(face, cv2.COLOR_BGR2GRAY)

        gray = cv2.resize(gray, (96, 96))

        image = gray.astype(np.float32)

        if self.normalize:
            image = image / 255.0

        image = np.expand_dims(image, axis=-1)

        image = np.expand_dims(image, axis=0)

        return image

    # ------------------------------------------------------------------

    def predict(self, face):

        image = self.preprocess(face)

        output = self.session.run(
            [self.output_name],
            {
                self.input_name: image
            }
        )[0][0]

        probs = {
            emotion: float(prob)
            for emotion, prob in zip(self.EMOTIONS, output)
        }

        emotion = max(probs, key=probs.get)

        print(probs)
        print("--------------------------------")

        return emotion, probs, output

    # ------------------------------------------------------------------

    def predict_label(self, face):

        emotion, _, _ = self.predict(face)

        return emotion


# ----------------------------------------------------------------------

_model = EmotionRecognizer()


def classify_face(face):
    """
    Convenience function.

    Example
    -------
    emotion, probs, raw = classify_face(face)
    """

    return _model.predict(face)