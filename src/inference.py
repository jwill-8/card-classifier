from fastai.vision.all import *

learn = load_learner("../models/card_model.pkl")

def predict_card(img_path):
    pred, pred_idx, probs = learn.predict(img_path)
    return {
        "prediction": str(pred),
        "confidence": float(probs[pred_idx])
    }

if __name__ == "__main__":
    print(predict_card("example.jpg"))
