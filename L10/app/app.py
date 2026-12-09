#------------------------------------------------------------------------------
# To run your web server, open up your terminal / command prompt
# and type:
#    cd <path to this file>
#    python practical-03c-deployment.py
#
# Then open http://localhost:5000/ in the browser on the same machine
# (the webcam only works on localhost or https).
#------------------------------------------------------------------------------

from flask import Flask, request, Response, jsonify
import os
import torch
import numpy as np

# Configure our application
#
model_dir = 'model'
model_name = "activity_model_ts.pt"

# Must be in the SAME order as the class indexes used in training
# (check how y_train was encoded before trusting this list).
#
labels = ["JUMPING", "JUMPING_JACKS", "BOXING", "WAVING_2HANDS", "WAVING_1HAND", "CLAPPING_HANDS"]

# Minimum softmax probability to report an activity.
# 0.97 was very strict: most live predictions fall below it and show nothing.
#
CONFIDENCE_THRESHOLD = 0.7

app = Flask(__name__,
            static_url_path='',
            static_folder='static',
            template_folder='templates')

if torch.cuda.is_available():
    device = 'cuda'
elif torch.backends.mps.is_available():
    device = 'mps'
else:
    device = 'cpu'
print("Using device:", device)

model = torch.jit.load(os.path.join(model_dir, model_name), map_location=device)
model.eval()


@app.route('/predict', methods=['POST'])
def predict():
    json_data = request.get_json(silent=True)
    if json_data is None or 'instances' not in json_data:
        return Response("bad request: expected JSON with 'instances'", status=400)

    X = np.array(json_data['instances'], dtype=np.float32)
    if X.shape != (1, 32, 36):
        return Response(f"bad request: expected shape (1, 32, 36), got {X.shape}", status=400)

    with torch.inference_mode():
        logits = model(torch.from_numpy(X).to(device))
        probs = torch.softmax(logits, dim=1)[0].cpu().numpy()

    index = int(np.argmax(probs))
    confidence = float(probs[index])

    # Debug: see what the model actually thinks, even when nothing is shown
    print(f"{labels[index]:15s} {confidence:.2f}  |  " +
          "  ".join(f"{l[:6]}={p:.2f}" for l, p in zip(labels, probs)))

    if confidence < CONFIDENCE_THRESHOLD:
        activity = ""
    else:
        activity = f"{labels[index]} ({confidence:.0%})"
    return Response(activity)


#------------------------------------------------------------------------------
# This starts our web server.
#------------------------------------------------------------------------------
if __name__ == "__main__":
    # debug=True is for development only. With host="0.0.0.0" it also exposes
    # Flask's interactive debugger to your network, so keep it on localhost.
    app.run(host="127.0.0.1", port=5000, debug=True)
