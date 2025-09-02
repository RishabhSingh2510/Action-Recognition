import tensorflow as tf
from keras.src.legacy.preprocessing.image import ImageDataGenerator
import pickle
import matplotlib.pyplot as plt


train_datagen = ImageDataGenerator(rescale = 1./255,
                                   shear_range = 0.2,
                                   zoom_range = 0.2,
                                   horizontal_flip = True)
training_set = train_datagen.flow_from_directory('./data/train_1',
                                                 target_size = (256, 256),
                                                 batch_size = 20,
                                                 class_mode = 'categorical')


test_datagen = ImageDataGenerator(rescale = 1./255)
test_set = test_datagen.flow_from_directory('./data/test_1',
                                            target_size = (256, 256),
                                            batch_size = 20,
                                            class_mode = 'categorical')



cnn = tf.keras.models.Sequential()
cnn.add(tf.keras.layers.Conv2D(filters=32, kernel_size=3, activation='relu', input_shape=[256, 256, 3]))  
cnn.add(tf.keras.layers.MaxPool2D(pool_size=2, strides=1))
cnn.add(tf.keras.layers.Conv2D(filters=32, kernel_size=3, activation='relu'))
cnn.add(tf.keras.layers.MaxPool2D(pool_size=2, strides=1))
cnn.add(tf.keras.layers.Flatten())
cnn.add(tf.keras.layers.Dense(units=128, activation='relu'))
cnn.add(tf.keras.layers.Dense(units=3, activation='softmax'))
cnn.compile(optimizer = 'adam', loss = 'binary_crossentropy', metrics = ['accuracy'])
history = cnn.fit(x = training_set, validation_data = test_set, epochs = 10,shuffle = True)




cnn.save('saved_model/my_model.h5')
plt.plot(history.history['accuracy'],color = 'red', label = 'accuracy')

plt.plot(history.history['loss'],color = 'blue', label = 'loss')
plt.title('model accuracy')
plt.ylabel('accuracy')
plt.xlabel('epoch')
plt.legend()
plt.show()
plt.savefig("accuracy_cnn.png")