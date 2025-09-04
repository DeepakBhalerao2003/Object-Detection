import cv2
import matplotlib.pyplot as plt

config_file = "ssd_mobilenet_v3_large_coco_2020_01_14.pbtxt"
frozen_model = "frozen_inference_graph.pb"

#load model
model = cv2.dnn_DetectionModel(frozen_model, config_file)

#Load Labels
class_Labels = []
with open("Labels.txt", "rt") as f:
    class_Labels = f.read().rstrip("\n").split("\n")

# print(len(class_Labels))

img = cv2.imread("man-bmw.jpeg")
plt.imshow(img)