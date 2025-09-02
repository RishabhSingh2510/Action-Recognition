from keras.models import load_model
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.image as mpimg
from keras.preprocessing import image
model = load_model('./saved_model/my_model.h5')

labels = ['kick','kiss','punch']
for i in range(5):
    img = f"./testing/0_keypoint_frame{i}.jpg"
    # img = "C:\\Users\\ASUS\\Desktop\\Machine learning\\yolov7-python\\RCNN\\train_1\\kick\\55.avi_keypoint_frame1.jpg"
    test_image = image.load_img(img,target_size=(256,256))
    test_image = image.img_to_array(test_image)
    test_image = np.expand_dims(test_image, axis=0)
    img = mpimg.imread(img)
    imgplot = plt.imshow(img)
    plt.show()
    prediction = model.predict(test_image)
    result = [(labels[i],prediction[0][i]) for i in range(0,len(prediction[0]))]
    print(result)