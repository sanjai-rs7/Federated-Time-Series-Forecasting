import tensorflow as tf

print("Num GPUs Available:", len(tf.config.list_physical_devices('GPU')))


# import tensorflow as tf
print(tf.__version__)
print(tf.test.is_built_with_cuda())
print(tf.config.list_physical_devices('GPU'))
