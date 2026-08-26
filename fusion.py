FER_PRIOR = 0.35
SER_PRIOR = 0.65


def fuse_predictions(video_probs, audio_probs):
    video_conf = max(video_probs.values())
    audio_conf = max(audio_probs.values())

    video_weight = FER_PRIOR * video_conf
    audio_weight = SER_PRIOR * audio_conf

    total = video_weight + audio_weight

    if total == 0:

        video_weight = 0.5
        audio_weight = 0.5

    else:

        video_weight /= total
        audio_weight /= total


    fusion_probs = {}

    for emotion in video_probs:

        fusion_probs[emotion] = (
            video_weight * video_probs[emotion]
            + audio_weight * audio_probs[emotion]
        )

    final_emotion = max(
        fusion_probs,
        key=fusion_probs.get
    )

    return (
        final_emotion,
        fusion_probs,
        {
            "video_weight": video_weight,
            "audio_weight": audio_weight,
            "video_confidence": video_conf,
            "audio_confidence": audio_conf,
        }
    )