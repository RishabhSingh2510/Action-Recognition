# Action Recognition with CNN + YOLOv7 Pose Estimation

This project combines a **Convolutional Neural Network (CNN)** for action classification with **YOLOv7 Pose Estimation** for extracting human pose keypoints from video.  
It supports:
- Training a CNN on custom datasets.
- Running YOLOv7 pose estimation on video or webcam.
- Predicting actions on extracted frames using the trained model.

---

## Project Structure

```
.
├── cnn.py                     # Train CNN model
├── prediction.py              # Run predictions on test frames
├── pose_estimation_program.py # YOLOv7-based pose estimation on video
├── models/                    # YOLOv7 model definitions
├── utils/                     # YOLOv7 helper functions
├── saved_model/
│   └── my_model.h5            # Pre-trained CNN model
└── requirements.txt
```

---

## Installation

1. Clone the repo:
   ```bash
   git clone https://github.com/RishabhSingh2510/Action-Recognition.git
   cd your-repo
   ```

2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

---

## Dataset

⚠️ **Dataset not included** in this repository due to copyright concerns.  

To train your own model, prepare your dataset with the following structure:

```
data/
├── train_1/
│   ├── kick/
│   ├── punch/
│   └── ...
└── test_1/
    ├── kick/
    ├── punch/
    └── ...
```

- Each folder contains images (or extracted frames) for that class.  
- Update paths in `cnn.py` to point to your dataset.  

---

## Usage

### 1. Train CNN
```bash
python cnn.py
```
- Trains the CNN on your dataset.  
- Saves model as `saved_model/my_model.h5`.  
- Saves training accuracy/loss plot as `accuracy_cnn.png`.

## 🔽 Download Pretrained Model

The trained CNN model (`my_model.h5`) is **not included in this repository** because GitHub does not allow files larger than 100 MB.

You can download it from this link:

➡️ [Download my_model.h5](https://drive.google.com/file/d/1qGvjJMFIYCyGboFzDDFrOjFJsLfw0-EO/view?usp=sharing)

After downloading, place the file inside the `./saved_model/` folder:



---

### 2. Pose Estimation with YOLOv7
```bash
python pose_estimation_program.py --source path/to/video.mp4 --poseweights yolov7-w6-pose.pt
```
- Processes the input video.  
- Saves an annotated video as `video_keypoint.mp4`.  
- Saves FPS vs Time plot as `FPS_and_Time_Comparision_pose_estimate.png`.

⚠️ **Note**: The YOLOv7 weights file (`yolov7-w6-pose.pt`) is not included due to size.  
You can [download it here](https://github.com/WongKinYiu/yolov7/releases) and place it in the project folder.

---

### 3. Run Predictions
```bash
python prediction.py
```
- Loads `saved_model/my_model.h5`.  
- Runs predictions on test images.  
- Displays results with confidence scores.

---

## Notes
- Requires Python 3.8+  
- GPU recommended for YOLOv7 inference.  
- Training set is not included; users must prepare their own dataset.  

---

## 📜 License
This project is for research and educational purposes only.  
Please respect dataset licenses when training models.
