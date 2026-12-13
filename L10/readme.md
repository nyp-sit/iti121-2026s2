# Deploy Activity Recognition Model 

We will use flask server to host the activity recognition model that we train. The camera.html running in the browser will capture the video of the person using a webcam on the laptop (computer)  and use the Posenet (running using Tensorflow.js) to extract keypoints from the video frames.  The keypoints are then send to the predict() REST API of the flask server to get the predicted activity. The predicted activity is then displayed on the camera.html page. 

![lab_setup](lab_setup.png)

## Create a Virtual Environment 

If you already have Anaconda or Miniconda installed, create a conda environment by typing the following at the Anaconda prompt:

```python
conda create -n dlenv python=3.12
conda activate dlenv 
# in the virtual environment
conda install pip
```

## Install the Required packages

Install the necessary packages using the requirements.txt file. 

```python
# inside the git repo iti121-2026s2/L10 directory 
pip install -r requirements.txt 
```

## Run the Flask application

You can download the model you trained earlier (activity_model_ts.pt) or use the copy from the github (inside /app/model foledr).  
Copy the activity_model_ts.pt into the `app/model` folder of your flask app. While inside the `app` folder, run the flask using the following: 

```
flask run
```

and you should see the following after a while: 

```
Running on http://127.0.0.1:5000/ (Press CTRL+C to quit)
```

Open your browser and type the following to access the camera.html: 

```
http://localhost:5000/camera.html
```

You will see a warning asking permission to use your built-in camera, just click 'Allow'.   Now you can try doing any of the following actions to see if the application can detect correctly:

JUMPING", "JUMPING_JACKS", "BOXING", "WAVING_2HANDS", "WAVING_1HAND", "CLAPPING_HANDS"





