"""PredictCamera.py｜从本地摄像头进行有限帧数预测。入口复用 Predict.Run。"""
from Predict.Run import run

if __name__ == "__main__":
    run("camera")
