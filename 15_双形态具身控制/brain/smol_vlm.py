"""SmolVLM-256M on CPU. One-token visual question answering, no network or model code."""
from pathlib import Path
import time

import numpy as np

WEIGHTS = Path(__file__).resolve().with_name("smol")
ASSETS = ("vision_encoder_q4.onnx", "embed_tokens_int8.onnx", "decoder_model_merged_q4.onnx")

# Fixed question, generated from the accompanying tokenizer.json at the pinned revision.
# No tokenizer or transformers packages are needed at runtime.
QUESTION = ("<|im_start|>User:<fake_token_around_image><global-img>" + "<image>" * 64
            + "<fake_token_around_image>What color is this circle?<end_of_utterance>\n"
              "Assistant:The circle is")
TOKEN_IDS = ([1, 11126, 42, 49189, 49152] + [49190] * 64 +
             [49189, 1780, 2380, 314, 451, 7842, 47, 49279, 198, 9519, 9531, 42, 504, 7842, 314])
COLOURS = {"red": 2382, "green": 2654, "blue": 4461, "gray": 11013, "white": 2537,
           "black": 2632, "orange": 10245, "yellow": 5724, "brown": 6354, "purple": 14230}


class LocalSmol:
    def __init__(self):
        import onnxruntime as ort
        options = ort.SessionOptions()
        options.intra_op_num_threads = 4
        options.inter_op_num_threads = 1
        options.add_session_config_entry("session.intra_op.allow_spinning", "0")
        providers = ["CPUExecutionProvider"]
        self.vision, embedding, self.decoder = [
            ort.InferenceSession(str(WEIGHTS / name), options, providers=providers) for name in ASSETS
        ]
        self.ids = np.array([TOKEN_IDS], dtype=np.int64)
        self.text = embedding.run(None, {"input_ids": self.ids})[0]
        self.blank = {item.name: np.empty((1, 3, 0, 64), dtype=np.float32)
                      for item in self.decoder.get_inputs() if item.name.startswith("past_key_values.")}
        self.blank["attention_mask"] = np.ones_like(self.ids)
        self.blank["position_ids"] = np.cumsum(self.blank["attention_mask"], axis=1)
        self.mask = np.ones((1, 1, 512, 512), dtype=np.bool_)

    def classify(self, crop):
        """Answer a fixed colour question about the candidate patch with one decoder pass."""
        import cv2
        start = time.monotonic()
        pixels = cv2.resize(crop, (512, 512), interpolation=cv2.INTER_LINEAR).astype(np.float32)
        pixels = np.ascontiguousarray((pixels.transpose(2, 0, 1) / 127.5 - 1.)[None, None])
        features, = self.vision.run(["image_features"],
                                    {"pixel_values": pixels, "pixel_attention_mask": self.mask})
        joint = self.text.copy()
        joint[self.ids == 49190] = features.reshape(64, -1)
        output, = self.decoder.run(["logits"], dict(self.blank, inputs_embeds=joint))
        logits = output[0, -1]
        scores = logits[list(COLOURS.values())].astype(np.float64)
        if not np.isfinite(logits).all():
            raise ValueError("Non-finite VLM logits")
        prob = np.exp(scores - scores.max())
        answer = list(COLOURS)[int(scores.argmax())]
        return dict(answer=answer, score=round(float(prob.max() / prob.sum()), 5),
                    greedy_token=int(logits.argmax()), answer_token=COLOURS[answer],
                    inference_ms=round(1000 * (time.monotonic() - start), 1))
