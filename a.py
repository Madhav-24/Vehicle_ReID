# import cv2
# import os
# import torch
# import numpy as np

# from ultralytics import YOLO
# from PIL import Image
# from scipy.spatial.distance import cosine

# import torchreid



# # -----------------------------
# # Configuration
# # -----------------------------

# YOLO_MODEL = "models/vehicle.pt"

# IMAGE1 = "images/image1.jpg"
# IMAGE2 = "images/image2.jpg"

# OUTPUT = "output/compare_result.jpg"


# THRESHOLD = 0.75



# # -----------------------------
# # Load Vehicle Detector
# # -----------------------------

# vehicle_model = YOLO(YOLO_MODEL)



# # -----------------------------
# # Load ReID Model
# # -----------------------------

# reid = torchreid.models.build_model(
#     name="osnet_x1_0",
#     num_classes=1000,
#     pretrained=True
# )


# reid.eval()



# transform = torchreid.data.transforms.build_transforms(
#     height=256,
#     width=128,
#     is_train=False
# )[1]



# # -----------------------------
# # Detect Vehicle Crop
# # -----------------------------

# def get_vehicle_crop(path):

#     img = cv2.imread(path)

#     result = vehicle_model(img)


#     boxes = result[0].boxes.xyxy.cpu().numpy()


#     if len(boxes)==0:
#         print("Vehicle not detected:",path)
#         return None,None



#     x1,y1,x2,y2 = boxes[0].astype(int)


#     crop = img[y1:y2,x1:x2]


#     return crop,(x1,y1,x2,y2)



# # -----------------------------
# # Extract 512 Feature
# # -----------------------------

# def extract_feature(crop):


#     rgb=cv2.cvtColor(
#         crop,
#         cv2.COLOR_BGR2RGB
#     )


#     img=Image.fromarray(rgb)


#     tensor=transform(img)

#     tensor=tensor.unsqueeze(0)



#     with torch.no_grad():

#         feature=reid(tensor)



#     feature=feature.cpu().numpy()[0]


#     # normalize

#     feature = feature / np.linalg.norm(feature)



#     return feature



# # -----------------------------
# # Draw Result Image
# # -----------------------------

# def create_output(img1,img2,
#                   box1,box2,
#                   similarity,result):


#     a=cv2.imread(img1)
#     b=cv2.imread(img2)


#     if box1:

#         x1,y1,x2,y2=box1

#         cv2.rectangle(
#             a,
#             (x1,y1),
#             (x2,y2),
#             (0,255,0),
#             3
#         )


#     if box2:

#         x1,y1,x2,y2=box2

#         cv2.rectangle(
#             b,
#             (x1,y1),
#             (x2,y2),
#             (0,255,0),
#             3
#         )


#     h=max(a.shape[0],b.shape[0])

#     a=cv2.resize(
#         a,
#         (640,480)
#     )

#     b=cv2.resize(
#         b,
#         (640,480)
#     )


#     combined=np.hstack(
#         (a,b)
#     )


#     text=f"{result} Similarity:{similarity:.3f}"


#     cv2.putText(
#         combined,
#         text,
#         (20,40),
#         cv2.FONT_HERSHEY_SIMPLEX,
#         1,
#         (0,255,0),
#         2
#     )


#     cv2.imwrite(
#         OUTPUT,
#         combined
#     )




# # -----------------------------
# # MAIN
# # -----------------------------


# crop1,box1=get_vehicle_crop(IMAGE1)

# crop2,box2=get_vehicle_crop(IMAGE2)



# if crop1 is not None and crop2 is not None:


#     feature1=extract_feature(crop1)

#     feature2=extract_feature(crop2)



#     similarity=1-cosine(
#         feature1,
#         feature2
#     )


#     if similarity >= THRESHOLD:

#         result="SAME VEHICLE"

#     else:

#         result="DIFFERENT VEHICLE"



#     print("===================")

#     print("512 Feature Vector 1:")
#     print(feature1)


#     print("\n512 Feature Vector 2:")
#     print(feature2)


#     print("\nSimilarity:")
#     print(round(similarity,4))


#     print("\nResult:")
#     print(result)



#     create_output(
#         IMAGE1,
#         IMAGE2,
#         box1,
#         box2,
#         similarity,
#         result
#     )


#     print("\nSaved:")
#     print(OUTPUT)


#------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
#non_dataset
#------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------

import cv2
import torch
import numpy as np

from PIL import Image
from scipy.spatial.distance import cosine

import torchreid



IMAGE1 = "images/image1.jpg"
IMAGE2 = "images/image2.jpg"

OUTPUT = "output/compare_result.jpg"

THRESHOLD = 0.70



# -------------------------
# Load Vehicle ReID Model
# -------------------------

model = torchreid.models.build_model(
    name="osnet_x1_0",
    num_classes=1000,
    pretrained=True
)

model.eval()



transform = torchreid.data.transforms.build_transforms(
    height=256,
    width=128,
    is_train=False
)[1]



# -------------------------
# Feature Extraction
# -------------------------

def get_feature(image_path):

    img = Image.open(image_path).convert("RGB")

    img = transform(img)

    img = img.unsqueeze(0)


    with torch.no_grad():

        feature = model(img)


    feature = feature.cpu().numpy()[0]


    feature = feature / np.linalg.norm(feature)


    return feature



# -------------------------
# Compare
# -------------------------

feature1 = get_feature(IMAGE1)

feature2 = get_feature(IMAGE2)



similarity = 1 - cosine(
    feature1,
    feature2
)


if similarity >= THRESHOLD:
    result = "SAME VEHICLE"
else:
    result = "DIFFERENT VEHICLE"



print("======================")
print("512 Feature Vector 1")
print(feature1)

print("\n512 Feature Vector 2")
print(feature2)

print("\nSimilarity:")
print(round(similarity,4))

print("\nResult:")
print(result)



# -------------------------
# Create Result Image
# -------------------------

img1=cv2.imread(IMAGE1)
img2=cv2.imread(IMAGE2)


img1=cv2.resize(img1,(640,480))
img2=cv2.resize(img2,(640,480))


combined=np.hstack(
    (img1,img2)
)


cv2.putText(
    combined,
    f"{result}  Score:{similarity:.3f}",
    (20,40),
    cv2.FONT_HERSHEY_SIMPLEX,
    1,
    (0,255,0),
    2
)


cv2.imwrite(
    OUTPUT,
    combined
)


print("\nSaved:",OUTPUT)