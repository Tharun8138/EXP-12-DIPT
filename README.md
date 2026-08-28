# Face Detection using Haar Cascades with OpenCV and Matplotlib
## Name: THARUN V
## Reg no: 212224230290
## Aim

To write a Python program using OpenCV to perform the following image manipulations:  
i) Extract ROI from an image.  
ii) Perform face detection using Haar Cascades in static images.  
iii) Perform eye detection in images.  
iv) Perform face detection with label in real-time video from webcam.

## Software Required

- Anaconda - Python 3.7 or above  
- OpenCV library (`opencv-python`)  
- Matplotlib library (`matplotlib`)  
- Jupyter Notebook or any Python IDE (e.g., VS Code, PyCharm)

## Algorithm

```
 import cv2
import numpy as np
import matplotlib.pyplot as plt
import os

# =========================
# PART 1: ROI SEGMENTATION
# =========================

image = cv2.imread('spider.png')

if image is None:
   print("Error: spider.png not found")
   exit()

image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

plt.imshow(image_rgb)
plt.title("Original Image")
plt.axis('off')
plt.show()

# ROI
roi = image[100:420, 200:550]

mask = np.zeros_like(image)
mask[100:420, 200:550] = roi

segmented = cv2.bitwise_and(image, mask)

plt.imshow(cv2.cvtColor(segmented, cv2.COLOR_BGR2RGB))
plt.title("Segmented ROI")
plt.axis('off')
plt.show()


# =========================
# PART 2: EDGE DETECTION
# =========================

image = cv2.imread('spider.png')

if image is None:
   print("Error: spider.png not found")
   exit()

gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
blur = cv2.GaussianBlur(gray, (5, 5), 0)
edges = cv2.Canny(blur, 50, 150)

plt.imshow(edges, cmap='gray')
plt.title("Canny Edge Detection")
plt.axis('off')
plt.show()

contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

result = image.copy()

for c in contours:
   if cv2.contourArea(c) > 50:
       x, y, w, h = cv2.boundingRect(c)
       cv2.rectangle(result, (x, y), (x+w, y+h), (0, 255, 0), 2)

plt.imshow(cv2.cvtColor(result, cv2.COLOR_BGR2RGB))
plt.title("Contour Detection")
plt.axis('off')
plt.show()


# =========================
# PART 3: OBJECT DETECTION (SAFE VERSION)
# =========================

config_file = 'deploy.prototxt'
weights_file = 'mobilenet_iter_73000.caffemodel'

# If model files NOT found → skip safely
if not os.path.exists(config_file) or not os.path.exists(weights_file):
   print("⚠️ Model files not found → Skipping Object Detection part")
else:
   net = cv2.dnn.readNetFromCaffe(config_file, weights_file)

   class_labels = {
       0:'background',1:'aeroplane',2:'bicycle',3:'bird',4:'boat',
       5:'bottle',6:'bus',7:'car',8:'cat',9:'chair',10:'cow',
       11:'diningtable',12:'dog',13:'horse',14:'motorbike',
       15:'person',16:'pottedplant',17:'sheep',18:'sofa',
       19:'train',20:'tvmonitor'
   }

   image = cv2.imread('spider.png')

   if image is None:
       print("Error: spider.png not found")
       exit()

   (h, w) = image.shape[:2]

   blob = cv2.dnn.blobFromImage(image, 0.007843, (300, 300), 127.5)
   net.setInput(blob)
   detections = net.forward()

   for i in range(detections.shape[2]):
       confidence = detections[0, 0, i, 2]

       if confidence > 0.5:
           idx = int(detections[0, 0, i, 1])
           label = class_labels.get(idx, "Unknown")

           box = detections[0, 0, i, 3:7] * np.array([w, h, w, h])
           (startX, startY, endX, endY) = box.astype("int")

           cv2.rectangle(image, (startX, startY), (endX, endY), (0, 255, 0), 2)
           cv2.putText(image, label, (startX, startY - 10),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 2)

   plt.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
   plt.title("Object Detection (MobileNet-SSD)")
   plt.axis('off')
   plt.show()
```
## Output
<img width="757" height="518" alt="image" src="https://github.com/user-attachments/assets/5a4d2766-f9f4-41c0-9633-ff7d71831141" />
<img width="740" height="488" alt="image" src="https://github.com/user-attachments/assets/c9f77106-e775-4d30-9af6-e6b55203edfe" />
<img width="426" height="561" alt="image" src="https://github.com/user-attachments/assets/e05fe45a-146f-47b0-a9bb-72457e7d281d" />
<img width="442" height="568" alt="image" src="https://github.com/user-attachments/assets/ab747143-06f6-4373-b225-5c48b18921cb" />
<img width="451" height="566" alt="image" src="https://github.com/user-attachments/assets/d40e5363-0b9b-4cf9-8419-9d420eedb682" />
<img width="471" height="551" alt="image" src="https://github.com/user-attachments/assets/42f285f8-8f96-4dc4-81b4-6a5c5005ec35" />



## Result :
Thus, to write a Python program using OpenCV to perform image manipulations for the given objectives is executed sucessfully.
