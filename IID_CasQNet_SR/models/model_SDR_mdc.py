from __future__ import print_function
import os
import time
import random
import datetime
import scipy.misc
import numpy as np
import tensorflow as tf
import tensorflow.contrib.slim as slim
import tensorflow.contrib.metrics as metrics
from datetime import datetime
from util.util import *
from util.BasicConvLSTMCell import *


# 网络结构：Sha + Refl
# 损失函数：mse + cos + fm
# R-CNN结构： U-Net(5 levels)
# S-CNN结构： U-Net(5 levels) + dilated conv
# 增加feature map的loss，R-CNN和S-CNN的feature maps的互斥损失，即用相关性计算，越小越好
# S-CNN结构：增加了 多尺度的 Dilated Conv 分支
# 输入增加深度信息


class DEBLUR(object):
    def __init__(self, args):
        self.args = args
        self.n_levels = 3
        self.scale = 0.5
        self.chns = 3 if self.args.model == 'color' else 1  # input / output channels

        # if args.phase == 'train':
        self.crop_size = 256
        self.data_list = open(args.datalist, 'rt').read().splitlines()
        self.data_list = list(map(lambda x: x.split(' '), self.data_list))
        random.shuffle(self.data_list)
        self.train_dir = os.path.join('./checkpoints', args.model)
        if not os.path.exists(self.train_dir):
            os.makedirs(self.train_dir)

        self.batch_size = args.batch_size
        self.epoch = args.epoch
        self.data_size = (len(self.data_list)) // self.batch_size
        self.max_steps = int(self.epoch * self.data_size)
        self.learning_rate = args.learning_rate
        self.loss_all = 0.


    def input_producer(self, batch_size=10):
        def read_data():
            #img_a = tf.image.decode_image(tf.read_file(tf.string_join(['./training_set/', self.data_queue[0]])),
            #                              channels=3)
            #img_b = tf.image.decode_image(tf.read_file(tf.string_join(['./training_set/', self.data_queue[1]])),
            #                              channels=3)
            # a: refl  b:sha  c:orig  d:mask  f:depth
            img_a = tf.image.decode_image(tf.read_file(tf.string_join(['', self.data_queue[0]])), channels=3)
            img_b = tf.image.decode_image(tf.read_file(tf.string_join(['', self.data_queue[1]])), channels=3)
            img_c = tf.image.decode_image(tf.read_file(tf.string_join(['', self.data_queue[2]])), channels=3)
            img_d = tf.image.decode_image(tf.read_file(tf.string_join(['', self.data_queue[3]])), channels=3)
            img_e = tf.image.decode_image(tf.read_file(tf.string_join(['', self.data_queue[4]])), channels=3)
            img_a, img_b, img_c, img_d, img_e = preprocessing([img_a, img_b, img_c, img_d, img_e])
            return img_a, img_b, img_c, img_d, img_e

        def preprocessing(imgs):
            imgs = [tf.cast(img, tf.float32) / 255.0 for img in imgs]
            if self.args.model != 'color':
                imgs = [tf.image.rgb_to_grayscale(img) for img in imgs]
            img_crop = tf.unstack(tf.random_crop(tf.stack(imgs, axis=0), [5, self.crop_size, self.crop_size, self.chns]), axis=0)
            return img_crop

        with tf.variable_scope('input'):
            List_all = tf.convert_to_tensor(self.data_list, dtype=tf.string)
            gt_r_list = List_all[:, 0]
            gt_s_list = List_all[:, 1]
            in_list = List_all[:, 2]
            gt_d_list = List_all[:, 3]
            gt_m_list = List_all[:, 4]

            self.data_queue = tf.train.slice_input_producer([in_list, gt_r_list, gt_s_list, gt_m_list, gt_d_list], capacity=20)
            image_in, image_gt_r, img_gt_s, img_gt_m, img_gt_d = read_data()
            batch_in, batch_gt_r, batch_gt_s, batch_gt_m, batch_gt_d = tf.train.batch([image_in, image_gt_r, img_gt_s, img_gt_m, img_gt_d], batch_size=batch_size, num_threads=8, capacity=20)

        return batch_in, batch_gt_r, batch_gt_s, batch_gt_m, batch_gt_d

    #PyNet
    def generator_r(self, inputs, reuse=False, scope='g_r_net'):
        n, h, w, c = inputs.get_shape().as_list()

        if self.args.model == 'lstm':
            with tf.variable_scope('LSTM'):
                cell = BasicConvLSTMCell([h / 4, w / 4], [3, 3], 128)
                rnn_state = cell.zero_state(batch_size=self.batch_size, dtype=tf.float32)

        x_unwrap = []
        r_fm = []
        with tf.variable_scope(scope, reuse=reuse):
            with slim.arg_scope([slim.conv2d, slim.conv2d_transpose],
                                activation_fn=tf.nn.relu, padding='SAME', normalizer_fn=None,
                                weights_initializer=tf.contrib.layers.xavier_initializer(uniform=True),
                                biases_initializer=tf.constant_initializer(0.0)):

                inp_pred = inputs
                for i in xrange(self.n_levels):
                    scale = self.scale ** (self.n_levels - i - 1)
                    hi = int(round(h * scale))
                    wi = int(round(w * scale))
                    inp_blur = tf.image.resize_images(inputs, [hi, wi], method=0)
                    inp_pred = tf.stop_gradient(tf.image.resize_images(inp_pred, [hi, wi], method=0))
                    inp_all = tf.concat([inp_blur, inp_pred], axis=3, name='inp')
                    #inp_all = inp_blur a
                    if self.args.model == 'lstm':
                        rnn_state = tf.image.resize_images(rnn_state, [hi // 4, wi // 4], method=0)

                    # encoder
                    conv1_1 = slim.conv2d(inp_all, 32, [3, 3], scope='enc1_1')
                    conv1_2 = ResnetBlock(conv1_1, 32, 3, scope='enc1_2')
                    conv1_3 = ResnetBlock(conv1_2, 32, 3, scope='enc1_3')
                    # conv1_4 = ResnetBlock(conv1_3, 32, 3, scope='enc1_4')

                    conv2_1 = slim.conv2d(conv1_3, 64, [3, 3], stride=2, scope='enc2_1')
                    conv2_2 = ResnetBlock(conv2_1, 64, 3, scope='enc2_2')
                    conv2_3 = ResnetBlock(conv2_2, 64, 3, scope='enc2_3')
                    # conv2_4 = ResnetBlock(conv2_3, 64, 3, scope='enc2_4')

                    conv3_1 = slim.conv2d(conv2_3, 128, [3, 3], stride=2, scope='enc3_1')
                    conv3_2 = ResnetBlock(conv3_1, 128, 3, scope='enc3_2')
                    conv3_3 = ResnetBlock(conv3_2, 128, 3, scope='enc3_3')
                    conv3_4 = ResnetBlock(conv3_3, 128, 3, scope='enc3_4')

                    if self.args.model == 'lstm':
                        deconv3_4, rnn_state = cell(conv3_4, rnn_state)
                    else:
                        deconv3_4 = conv3_4

                    # decoder
                    deconv3_3 = ResnetBlock(deconv3_4, 128, 3, scope='dec3_3')
                    deconv3_2 = ResnetBlock(deconv3_3, 128, 3, scope='dec3_2')
                    deconv3_1 = ResnetBlock(deconv3_2, 128, 3, scope='dec3_1')

                    shape3_1 = deconv3_1.get_shape().as_list()
                    shape3_1_w = 2 * shape3_1[1]
                    shape3_1_h = 2 * shape3_1[2]
                    deconv2_resize = tf.image.resize_images(deconv3_1, [shape3_1_w, shape3_1_h])
                    cat2 = tf.concat([deconv2_resize, conv2_3], axis=3, name='decat2')

                    deconv2_3 = slim.conv2d(cat2, 64, [3, 3], stride=1, scope='dec2_4')
                    deconv2_2 = ResnetBlock(deconv2_3, 64, 3, scope='dec2_2')
                    deconv2_1 = ResnetBlock(deconv2_2, 64, 3, scope='dec2_1')

                    shape2_1 = deconv2_1.get_shape().as_list()
                    shape2_1_w = 2 * shape2_1[1]
                    shape2_1_h = 2 * shape2_1[2]
                    deconv1_resize = tf.image.resize_images(deconv2_1, [shape2_1_w, shape2_1_h])
                    cat1 = tf.concat([deconv1_resize, conv1_3], axis=3, name='decat1')

                    deconv1_3 = slim.conv2d(cat1, 32, [3, 3], stride=1, scope='dec1_4')
                    deconv1_2 = ResnetBlock(deconv1_3, 32, 3, scope='dec1_2')
                    deconv1_1 = ResnetBlock(deconv1_2, 32, 3, scope='dec1_1')
                    inp_pred = slim.conv2d(deconv1_1, self.chns, [3, 3], activation_fn=None, scope='dec1_0')

                    if i >= 0:
                        x_unwrap.append(inp_pred)
                    if i == 0:
                        tf.get_variable_scope().reuse_variables()

                    if i == 2:
                        r_fm.append(conv1_3)
                        r_fm.append(conv2_3)
                        r_fm.append(conv3_4)


            return x_unwrap, r_fm

    #refl-CNN
    def generator_r_Unet(self, inputs, reuse=False, scope='g_r_net'):
        n, h, w, c = inputs.get_shape().as_list()

        x_unwrap = []
        r_fm = []
        with tf.variable_scope(scope, reuse=reuse):
            with slim.arg_scope([slim.conv2d, slim.conv2d_transpose],
                                activation_fn=tf.nn.relu, padding='SAME', normalizer_fn=None,
                                weights_initializer=tf.contrib.layers.xavier_initializer(uniform=True),
                                biases_initializer=tf.constant_initializer(0.0)):

                # encoder
                conv1_1 = slim.conv2d(inputs, 32, [3, 3], scope='enc1_1')
                conv1_2 = ResnetBlock(conv1_1, 32, 3, scope='enc1_2')
                conv1_3 = ResnetBlock(conv1_2, 32, 3, scope='enc1_3')

                conv2_1 = slim.conv2d(conv1_3, 32, [3, 3], stride=2, scope='enc2_1')
                conv2_2 = ResnetBlock(conv2_1, 32, 3, scope='enc2_2')
                conv2_3 = ResnetBlock(conv2_2, 32, 3, scope='enc2_3')

                conv3_1 = slim.conv2d(conv2_3, 64, [3, 3], stride=2, scope='enc3_1')
                conv3_2 = ResnetBlock(conv3_1, 64, 3, scope='enc3_2')
                conv3_3 = ResnetBlock(conv3_2, 64, 3, scope='enc3_3')
                conv3_4 = ResnetBlock(conv3_3, 64, 3, scope='enc3_4')

                conv4_1 = slim.conv2d(conv3_4, 128, [3, 3], stride=2, scope='enc4_1')
                conv4_2 = ResnetBlock(conv4_1, 128, 3, scope='enc4_2')
                conv4_3 = ResnetBlock(conv4_2, 128, 3, scope='enc4_3')
                conv4_4 = ResnetBlock(conv4_3, 128, 3, scope='enc4_4')

                conv5_1 = slim.conv2d(conv4_4, 256, [3, 3], stride=2, scope='enc5_1')
                conv5_2 = ResnetBlock(conv5_1, 256, 3, scope='enc5_2')
                conv5_3 = ResnetBlock(conv5_2, 256, 3, scope='enc5_3')
                conv5_4 = ResnetBlock(conv5_3, 256, 3, scope='enc5_4')

                # decoder
                deconv5_3 = ResnetBlock(conv5_4, 256, 3, scope='dec5_3')
                deconv5_2 = ResnetBlock(deconv5_3, 256, 3, scope='dec5_2')
                deconv5_1 = ResnetBlock(deconv5_2, 256, 3, scope='dec5_1')

                shape5_1 = deconv5_1.get_shape().as_list()
                shape5_1_w = 2 * shape5_1[1]
                shape5_1_h = 2 * shape5_1[2]
                deconv4_resize = tf.image.resize_images(deconv5_1, [shape5_1_w, shape5_1_h])
                cat4 = tf.concat([deconv4_resize, conv4_4], axis=3, name='decat4')

                deconv4_4 = slim.conv2d(cat4, 128, [3, 3], stride=1, scope='dec4_4')
                deconv4_3 = ResnetBlock(deconv4_4, 128, 3, scope='dec4_3')
                deconv4_2 = ResnetBlock(deconv4_3, 128, 3, scope='dec4_2')
                deconv4_1 = ResnetBlock(deconv4_2, 128, 3, scope='dec4_1')

                shape4_1 = deconv4_1.get_shape().as_list()
                shape4_1_w = 2 * shape4_1[1]
                shape4_1_h = 2 * shape4_1[2]
                deconv3_resize = tf.image.resize_images(deconv4_1, [shape4_1_w, shape4_1_h])
                cat3 = tf.concat([deconv3_resize, conv3_4], axis=3, name='decat3')

                deconv3_4 = slim.conv2d(cat3, 64, [3, 3], stride=1, scope='dec3_4')
                deconv3_3 = ResnetBlock(deconv3_4, 64, 3, scope='dec3_3')
                deconv3_2 = ResnetBlock(deconv3_3, 64, 3, scope='dec3_2')
                deconv3_1 = ResnetBlock(deconv3_2, 64, 3, scope='dec3_1')

                shape3_1 = deconv3_1.get_shape().as_list()
                shape3_1_w = 2 * shape3_1[1]
                shape3_1_h = 2 * shape3_1[2]
                deconv2_resize = tf.image.resize_images(deconv3_1, [shape3_1_w, shape3_1_h])
                cat2 = tf.concat([deconv2_resize, conv2_3], axis=3, name='decat2')

                deconv2_3 = slim.conv2d(cat2, 32, [3, 3], stride=1, scope='dec2_3')
                deconv2_2 = ResnetBlock(deconv2_3, 32, 3, scope='dec2_2')
                deconv2_1 = ResnetBlock(deconv2_2, 32, 3, scope='dec2_1')

                shape2_1 = deconv2_1.get_shape().as_list()
                shape2_1_w = 2 * shape2_1[1]
                shape2_1_h = 2 * shape2_1[2]
                deconv1_resize = tf.image.resize_images(deconv2_1, [shape2_1_w, shape2_1_h])
                cat1 = tf.concat([deconv1_resize, conv1_3], axis=3, name='decat1')

                deconv1_3 = slim.conv2d(cat1, 32, [3, 3], stride=1, scope='dec1_3')
                deconv1_2 = ResnetBlock(deconv1_3, 32, 3, scope='dec1_2')
                deconv1_1 = ResnetBlock(deconv1_2, 32, 3, scope='dec1_1')
                inp_pred = slim.conv2d(deconv1_1, self.chns, [3, 3], activation_fn=None, scope='dec1_0')

                x_unwrap.append(inp_pred)
                r_fm.append(conv1_3)
                r_fm.append(conv2_3)
                r_fm.append(conv3_4)
                r_fm.append(conv4_4)
                r_fm.append(conv5_4)

            return x_unwrap, r_fm

    def generator_s_Unet(self, inputs, reuse=False, scope='g_s_net'):
        n, h, w, c = inputs.get_shape().as_list()

        x_unwrap = []
        s_fm = []
        with tf.variable_scope(scope, reuse=reuse):
            with slim.arg_scope([slim.conv2d, slim.conv2d_transpose],
                                activation_fn=tf.nn.relu, padding='SAME', normalizer_fn=None,
                                weights_initializer=tf.contrib.layers.xavier_initializer(uniform=True),
                                biases_initializer=tf.constant_initializer(0.0)):

                # encoder
                conv1_1 = slim.conv2d(inputs, 32, [3, 3], scope='enc1_1')
                conv1_2 = ResnetBlock(conv1_1, 32, 3, scope='enc1_2')
                conv1_3 = ResnetBlock(conv1_2, 32, 3, scope='enc1_3')

                conv2_1 = slim.conv2d(conv1_3, 64, [3, 3], stride=2, scope='enc2_1')
                conv2_2 = ResnetBlock(conv2_1, 64, 3, scope='enc2_2')
                conv2_3 = ResnetBlock(conv2_2, 64, 3, scope='enc2_3')

                conv3_1 = slim.conv2d(conv2_3, 128, [3, 3], stride=2, scope='enc3_1')
                conv3_2 = ResnetBlock(conv3_1, 128, 3, scope='enc3_2')
                conv3_3 = ResnetBlock(conv3_2, 128, 3, scope='enc3_3')
                conv3_4 = ResnetBlock(conv3_3, 128, 3, scope='enc3_4')

                conv4_1 = slim.conv2d(conv3_4, 256, [3, 3], stride=2, scope='enc4_1')
                conv4_2 = ResnetBlock(conv4_1, 256, 3, scope='enc4_2')
                conv4_3 = ResnetBlock(conv4_2, 256, 3, scope='enc4_3')
                conv4_4 = ResnetBlock(conv4_3, 256, 3, scope='enc4_4')

                conv5_1 = slim.conv2d(conv4_4, 512, [3, 3], stride=2, scope='enc5_1')
                conv5_2 = ResnetBlock(conv5_1, 512, 3, scope='enc5_2')
                conv5_3 = ResnetBlock(conv5_2, 512, 3, scope='enc5_3')
                conv5_4 = ResnetBlock(conv5_3, 512, 3, scope='enc5_4')

                # decoder
                deconv5_3 = ResnetBlock(conv5_4, 512, 3, scope='dec5_3')
                deconv5_2 = ResnetBlock(deconv5_3, 512, 3, scope='dec5_2')
                deconv5_1 = ResnetBlock(deconv5_2, 512, 3, scope='dec5_1')

                shape5_1 = deconv5_1.get_shape().as_list()
                shape5_1_w = 2 * shape5_1[1]
                shape5_1_h = 2 * shape5_1[2]
                deconv4_resize = tf.image.resize_images(deconv5_1, [shape5_1_w, shape5_1_h])
                cat4 = tf.concat([deconv4_resize, conv4_4], axis=3, name='decat4')

                deconv4_4 = slim.conv2d(cat4, 256, [3, 3], stride=1, scope='dec4_4')
                deconv4_3 = ResnetBlock(deconv4_4, 256, 3, scope='dec4_3')
                deconv4_2 = ResnetBlock(deconv4_3, 256, 3, scope='dec4_2')
                deconv4_1 = ResnetBlock(deconv4_2, 256, 3, scope='dec4_1')

                shape4_1 = deconv4_1.get_shape().as_list()
                shape4_1_w = 2 * shape4_1[1]
                shape4_1_h = 2 * shape4_1[2]
                deconv3_resize = tf.image.resize_images(deconv4_1, [shape4_1_w, shape4_1_h])
                cat3 = tf.concat([deconv3_resize, conv3_4], axis=3, name='decat3')

                deconv3_4 = slim.conv2d(cat3, 128, [3, 3], stride=1, scope='dec3_4')
                deconv3_3 = ResnetBlock(deconv3_4, 128, 3, scope='dec3_3')
                deconv3_2 = ResnetBlock(deconv3_3, 128, 3, scope='dec3_2')
                deconv3_1 = ResnetBlock(deconv3_2, 128, 3, scope='dec3_1')

                shape3_1 = deconv3_1.get_shape().as_list()
                shape3_1_w = 2 * shape3_1[1]
                shape3_1_h = 2 * shape3_1[2]
                deconv2_resize = tf.image.resize_images(deconv3_1, [shape3_1_w, shape3_1_h])
                cat2 = tf.concat([deconv2_resize, conv2_3], axis=3, name='decat2')

                deconv2_3 = slim.conv2d(cat2, 64, [3, 3], stride=1, scope='dec2_3')
                deconv2_2 = ResnetBlock(deconv2_3, 64, 3, scope='dec2_2')
                deconv2_1 = ResnetBlock(deconv2_2, 64, 3, scope='dec2_1')

                shape2_1 = deconv2_1.get_shape().as_list()
                shape2_1_w = 2 * shape2_1[1]
                shape2_1_h = 2 * shape2_1[2]
                deconv1_resize = tf.image.resize_images(deconv2_1, [shape2_1_w, shape2_1_h])
                cat1 = tf.concat([deconv1_resize, conv1_3], axis=3, name='decat1')

                deconv1_3 = slim.conv2d(cat1, 32, [3, 3], stride=1, scope='dec1_3')
                deconv1_2 = ResnetBlock(deconv1_3, 32, 3, scope='dec1_2')
                deconv1_1 = ResnetBlock(deconv1_2, 32, 3, scope='dec1_1')
                inp_pred = slim.conv2d(deconv1_1, self.chns, [3, 3], activation_fn=None, scope='dec1_0')

                x_unwrap.append(inp_pred)
                s_fm.append(conv1_3)
                s_fm.append(conv2_3)
                s_fm.append(conv3_4)
                s_fm.append(conv4_4)
                s_fm.append(conv5_4)

            return x_unwrap, s_fm

    def generator_s_dc(self, inputs, reuse=False, scope='g_s_net'):
        n, h, w, c = inputs.get_shape().as_list()

        x_unwrap = []
        s_fm = []
        with tf.variable_scope(scope, reuse=reuse):
            with slim.arg_scope([slim.conv2d, slim.conv2d_transpose],
                                activation_fn=tf.nn.relu, padding='SAME', normalizer_fn=None,
                                weights_initializer=tf.contrib.layers.xavier_initializer(uniform=True),
                                biases_initializer=tf.constant_initializer(0.0)):

                # encoder
                conv1_1 = slim.conv2d(inputs, 32, [3, 3], scope='enc1_1')
                conv1_2 = ResnetBlock(conv1_1, 32, 3, scope='enc1_2')
                conv1_3 = ResnetBlock(conv1_2, 32, 3, scope='enc1_3')

                conv2_1 = slim.conv2d(conv1_3, 32, [3, 3], stride=2, scope='enc2_1')
                conv2_2 = ResnetBlock(conv2_1, 32, 3, scope='enc2_2')
                conv2_3 = ResnetBlock(conv2_2, 32, 3, scope='enc2_3')

                conv3_1 = slim.conv2d(conv2_3, 64, [3, 3], stride=2, scope='enc3_1')
                conv3_2 = ResnetBlock(conv3_1, 64, 3, scope='enc3_2')
                conv3_3 = ResnetBlock(conv3_2, 64, 3, scope='enc3_3')
                conv3_4 = ResnetBlock(conv3_3, 64, 3, scope='enc3_4')

                conv4_1 = slim.conv2d(conv3_4, 128, [3, 3], stride=2, scope='enc4_1')
                conv4_2 = ResnetBlock(conv4_1, 128, 3, scope='enc4_2')
                conv4_3 = ResnetBlock(conv4_2, 128, 3, scope='enc4_3')
                conv4_4 = ResnetBlock(conv4_3, 128, 3, scope='enc4_4')

                conv5_1 = slim.conv2d(conv4_4, 256, [3, 3], stride=2, scope='enc5_1')
                conv5_2 = ResnetBlock(conv5_1, 256, 3, scope='enc5_2')
                conv5_3 = ResnetBlock(conv5_2, 256, 3, scope='enc5_3')
                conv5_4 = ResnetBlock(conv5_3, 256, 3, scope='enc5_4')

                conv1_2_d = ResnetBlock_r(conv1_1, 32, 3, 1, scope='enc1_2_d')
                conv1_3_d = ResnetBlock_r(conv1_2_d, 32, 3, 1, scope='enc1_3_d')

                conv2_1_d = ResnetBlock_r(conv1_3_d, 32, 3, 2, scope='enc2_1_d')
                conv2_2_d = ResnetBlock_r(conv2_1_d, 32, 3, 2, scope='enc2_2_d')

                conv3_1_d = ResnetBlock_r(conv2_2_d, 32, 3, 4, scope='enc3_1_d')
                conv3_2_d = ResnetBlock_r(conv3_1_d, 32, 3, 4, scope='enc3_2_d')

                conv4_1_d = ResnetBlock_r(conv3_2_d, 32, 3, 8, scope='enc4_1_d')
                conv4_2_d = ResnetBlock_r(conv4_1_d, 32, 3, 8, scope='enc4_2_d')

                conv5_1_d = ResnetBlock_r(conv4_2_d, 32, 3, 16, scope='enc5_1_d')
                conv5_2_d = ResnetBlock_r(conv5_1_d, 32, 3, 16, scope='enc5_2_d')

                shape_input = inputs.get_shape().as_list()
                inputs_d1 = tf.image.resize_images(inputs, [shape_input[1] // 2, shape_input[2] // 2])
                conv1_1_d1 = slim.conv2d(inputs_d1, 32, [3, 3], scope='enc1_1_d1')
                conv1_2_d1 = ResnetBlock_r(conv1_1_d1, 32, 3, 1, scope='enc1_2_d1')
                conv1_3_d1 = ResnetBlock_r(conv1_2_d1, 32, 3, 1, scope='enc1_3_d1')

                conv2_1_d1 = ResnetBlock_r(conv1_3_d1, 32, 3, 2, scope='enc2_1_d1')
                conv2_2_d1 = ResnetBlock_r(conv2_1_d1, 32, 3, 2, scope='enc2_2_d1')

                conv3_1_d1 = ResnetBlock_r(conv2_2_d1, 32, 3, 4, scope='enc3_1_d1')
                conv3_2_d1 = ResnetBlock_r(conv3_1_d1, 32, 3, 4, scope='enc3_2_d1')

                conv4_1_d1 = ResnetBlock_r(conv3_2_d1, 32, 3, 8, scope='enc4_1_d1')
                conv4_2_d1 = ResnetBlock_r(conv4_1_d1, 32, 3, 8, scope='enc4_2_d1')

                shape_input = inputs.get_shape().as_list()
                inputs_d2 = tf.image.resize_images(inputs, [shape_input[1] // 4, shape_input[2] // 4])
                conv1_1_d2 = slim.conv2d(inputs_d2, 32, [3, 3], scope='enc1_1_d2')
                conv1_2_d2 = ResnetBlock_r(conv1_1_d2, 32, 3, 1, scope='enc1_2_d2')
                conv1_3_d2 = ResnetBlock_r(conv1_2_d2, 32, 3, 1, scope='enc1_3_d2')

                conv2_1_d2 = ResnetBlock_r(conv1_3_d2, 32, 3, 2, scope='enc2_1_d2')
                conv2_2_d2 = ResnetBlock_r(conv2_1_d2, 32, 3, 2, scope='enc2_2_d2')

                conv3_1_d2 = ResnetBlock_r(conv2_2_d2, 32, 3, 4, scope='enc3_1_d2')
                conv3_2_d2 = ResnetBlock_r(conv3_1_d2, 32, 3, 4, scope='enc3_2_d2')


                # decoder

                deconv5_3 = ResnetBlock(conv5_4, 256, 3, scope='dec5_3')
                deconv5_2 = ResnetBlock(deconv5_3, 256, 3, scope='dec5_2')
                deconv5_1 = ResnetBlock(deconv5_2, 256, 3, scope='dec5_1')

                shape5_1 = deconv5_1.get_shape().as_list()
                shape5_1_w = 2 * shape5_1[1]
                shape5_1_h = 2 * shape5_1[2]
                deconv4_resize = tf.image.resize_images(deconv5_1, [shape5_1_w, shape5_1_h])
                cat4 = tf.concat([deconv4_resize, conv4_4], axis=3, name='decat4')

                deconv4_4 = slim.conv2d(cat4, 128, [3, 3], stride=1, scope='dec4_4')
                deconv4_3 = ResnetBlock(deconv4_4, 128, 3, scope='dec4_3')
                deconv4_2 = ResnetBlock(deconv4_3, 128, 3, scope='dec4_2')
                deconv4_1 = ResnetBlock(deconv4_2, 128, 3, scope='dec4_1')

                shape4_1 = deconv4_1.get_shape().as_list()
                shape4_1_w = 2 * shape4_1[1]
                shape4_1_h = 2 * shape4_1[2]
                deconv3_resize = tf.image.resize_images(deconv4_1, [shape4_1_w, shape4_1_h])
                cat3 = tf.concat([deconv3_resize, conv3_4, conv3_2_d2], axis=3, name='decat3')

                deconv3_4 = slim.conv2d(cat3, 64, [3, 3], stride=1, scope='dec3_4')
                deconv3_3 = ResnetBlock(deconv3_4, 64, 3, scope='dec3_3')
                deconv3_2 = ResnetBlock(deconv3_3, 64, 3, scope='dec3_2')
                deconv3_1 = ResnetBlock(deconv3_2, 64, 3, scope='dec3_1')

                shape3_1 = deconv3_1.get_shape().as_list()
                shape3_1_w = 2 * shape3_1[1]
                shape3_1_h = 2 * shape3_1[2]
                deconv2_resize = tf.image.resize_images(deconv3_1, [shape3_1_w, shape3_1_h])
                cat2 = tf.concat([deconv2_resize, conv2_3, conv4_2_d1], axis=3, name='decat2')

                deconv2_3 = slim.conv2d(cat2, 32, [3, 3], stride=1, scope='dec2_3')
                deconv2_2 = ResnetBlock(deconv2_3, 32, 3, scope='dec2_2')
                deconv2_1 = ResnetBlock(deconv2_2, 32, 3, scope='dec2_1')

                shape2_1 = deconv2_1.get_shape().as_list()
                shape2_1_w = 2 * shape2_1[1]
                shape2_1_h = 2 * shape2_1[2]
                deconv1_resize = tf.image.resize_images(deconv2_1, [shape2_1_w, shape2_1_h])
                cat1 = tf.concat([deconv1_resize, conv1_3, conv5_2_d], axis=3, name='decat1')

                deconv1_3 = slim.conv2d(cat1, 32, [3, 3], stride=1, scope='dec1_3')
                deconv1_2 = ResnetBlock(deconv1_3, 32, 3, scope='dec1_2')
                deconv1_1 = ResnetBlock(deconv1_2, 32, 3, scope='dec1_1')
                inp_pred = slim.conv2d(deconv1_1, self.chns, [3, 3], activation_fn=None, scope='dec1_0')

                x_unwrap.append(inp_pred)
                s_fm.append(conv1_3)
                s_fm.append(conv2_3)
                s_fm.append(conv3_4)
                s_fm.append(conv4_4)
                s_fm.append(conv5_4)

            return x_unwrap, s_fm

    def build_model(self):
        img_in, img_gt_r, img_gt_s, img_gt_m, img_gt_d = self.input_producer(self.batch_size)

        tf.summary.image('img_in', im2uint8(img_in))
        tf.summary.image('img_gt_r', im2uint8(img_gt_r))
        tf.summary.image('img_gt_s', im2uint8(img_gt_s))
        tf.summary.image('img_gt_d', im2uint8(img_gt_d))
        tf.summary.image('img_gt_m', im2uint8(img_gt_m))
        print('img_in, img_gt_r, img_gt_s, img_gt_m, img_gt_d', img_in.get_shape(), img_gt_r.get_shape(), img_gt_s.get_shape(), img_gt_m.get_shape(), img_gt_d.get_shape())

        input_s = tf.concat([img_in, img_gt_d], axis=3, name='input_s')
        # generator
        s_unwrap, s_fm = self.generator_s_dc(input_s, reuse=False, scope='g_s_net')
        sha_es = s_unwrap[-1]
        sha_es = tf.multiply(s_unwrap[-1], img_gt_m)
        sha_es = tf.clip_by_value(sha_es, 1e-6, 1.0)
        refl_dr = tf.multiply(tf.divide(img_in, sha_es), img_gt_m)
        #refl_dr = tf.divide(img_in, sha_es)
        refl_dr = tf.clip_by_value(refl_dr, 1e-6, 1.0)
        r_unwrap, r_fm = self.generator_r_Unet(refl_dr, reuse=False, scope='g_r_net')
        refl_es = r_unwrap[-1]
        refl_es = tf.multiply(r_unwrap[-1], img_gt_m)


        # calculate multi-scale loss
        self.loss_total = 0
        self.loss_refl = 0
        self.loss_refl_mse = 0
        self.loss_refl_cos = 0
        self.loss_sha = 0
        self.loss_sha_mse = 0
        self.loss_sha_cos = 0
        self.loss_fm_corr = 0

        # refl的loss：三个尺度的mse、cos
        # for i in xrange(self.n_levels):
        #     _, hi, wi, _ = r_unwrap[i].get_shape().as_list()
        #     gt_r_i = tf.image.resize_images(img_gt_r, [hi, wi], method=0)
        #     loss_mse_r = tf.reduce_mean((gt_r_i - r_unwrap[i]) ** 2)
        #     self.loss_refl_mse += loss_mse_r
        #
        #     loss_cos_r = self.loss_cos(gt_r_i, r_unwrap[i], 1)
        #     loss_cos_r = 1.0 - (loss_cos_r + 1.0)/2.0
        #     self.loss_refl_cos += loss_cos_r
        #
        #     tf.summary.image('out_r_' + str(i), im2uint8(r_unwrap[i]))
        #     tf.summary.scalar('loss_mse_r_' + str(i), self.loss_refl_mse)
        #     tf.summary.scalar('loss_cos_r_' + str(i), self.loss_refl_cos)
        #refl的loss：一个尺度的 mse和cos
        for i in xrange(len(r_fm)):
            corr_temp = 1.0 - self.loss_corr(s_fm[i], r_fm[i])
            self.loss_fm_corr += corr_temp

        _, hi, wi, _ = refl_es.get_shape().as_list()
        gt_r_i = tf.image.resize_images(img_gt_r, [hi, wi], method=0)
        self.loss_refl_mse = tf.reduce_mean((gt_r_i - refl_es) ** 2)

        loss_cos_r = self.loss_cos(gt_r_i, refl_es, 1)
        self.loss_refl_cos = 1.0 - (loss_cos_r + 1.0) / 2.0

        #sha的loss：一个尺度的 mse和cos
        _, hi, wi, _ = sha_es.get_shape().as_list()
        gt_s_i = tf.image.resize_images(img_gt_s, [hi, wi], method=0)
        self.loss_sha_mse = tf.reduce_mean((gt_s_i - sha_es) ** 2)

        loss_cos_s = self.loss_cos(gt_s_i, sha_es, 1)
        self.loss_sha_cos = 1.0 - (loss_cos_s + 1.0) / 2.0

        ###################################################################
        #####  loss:  mse, cos, recon的组合 loss_total
        ###################################################################
        self.loss_refl = self.loss_refl_mse + self.loss_refl_cos
        self.loss_sha = self.loss_sha_mse + self.loss_sha_cos
        self.loss_fm_corr = self.loss_fm_corr / len(r_fm)
        self.loss_total = self.loss_refl + self.loss_sha + self.loss_fm_corr

        tf.summary.image('out_s', im2uint8(sha_es))
        tf.summary.image('out_dr', im2uint8(refl_dr))
        tf.summary.image('out_r', im2uint8(refl_es))
        tf.summary.scalar('loss_refl', self.loss_refl)
        tf.summary.scalar('loss_sha', self.loss_sha)
        tf.summary.scalar('loss_fm_corr', self.loss_fm_corr)
        tf.summary.scalar('loss_total', self.loss_total)

        # training vars
        all_vars = tf.trainable_variables()
        self.all_vars = all_vars
        self.g_r_vars = [var for var in all_vars if 'g_r_net' in var.name]
        self.g_s_vars = [var for var in all_vars if 'g_s_net' in var.name]
        for var in all_vars:
            print(var.name)

    def loss_corr(self, fm1, fm2):
        loss_corr = 0.0
        x = tf.reshape(fm1, [-1])
        y = tf.reshape(fm2, [-1])
        x_mean = tf.reduce_mean(x)
        y_mean = tf.reduce_mean(y)
        xm = x - x_mean
        ym = y - y_mean
        xy = tf.reduce_sum(tf.multiply(xm, ym))
        x_sqrt = tf.sqrt(tf.reduce_sum(tf.square(xm)))
        y_sqrt = tf.sqrt(tf.reduce_sum(tf.square(ym)))
        loss_corr = xy / (x_sqrt * y_sqrt)
        loss_corr = (loss_corr + 1) / 2.0
        return loss_corr

    def loss_cos(self, x, y, z, scope='calcu_cos'):
        n, h, w, c = x.get_shape().as_list()
        cos = 0.0
        cos_sub = 0.0
        cos_temp = 0.0
        sub_count = 0
        for i in xrange(n):
            x_temp = tf.slice(x, [i, 0, 0, 0], [1, h, w, c])
            y_temp = tf.slice(y, [i, 0, 0, 0], [1, h, w, c])
            j = z
            n_t, h_t, w_t, c_t = x_temp.get_shape().as_list()
            for p in xrange(j):
                for q in xrange(j):
                    x_temp_sub = tf.slice(x_temp, [0, p * (h_t // j), q * (w_t // j), 0], [n_t, h_t // j, w_t // j, c_t])
                    y_temp_sub = tf.slice(y_temp, [0, p * (h_t // j), q * (w_t // j), 0], [n_t, h_t // j, w_t // j, c_t])
                    x_temp_sub_norm = tf.sqrt(tf.reduce_sum(tf.square(x_temp_sub)))
                    y_temp_sub_norm = tf.sqrt(tf.reduce_sum(tf.square(y_temp_sub)))
                    x_y_temp = tf.reduce_sum(tf.multiply(x_temp_sub, y_temp_sub))
                    cos_temp_sub = x_y_temp / (x_temp_sub_norm * y_temp_sub_norm)
                    cos_sub += cos_temp_sub
                    sub_count += 1
            cos_temp += (cos_sub / sub_count)
        cos = cos_temp / n
        return cos

    def train(self):
        def get_optimizer(loss, global_step=None, var_list=None, is_gradient_clip=False):
            train_op = tf.train.AdamOptimizer(self.lr)
            if is_gradient_clip:
                grads_and_vars = train_op.compute_gradients(loss, var_list=var_list)
                unchanged_gvs = [(grad, var) for grad, var in grads_and_vars if not 'LSTM' in var.name]
                rnn_grad = [grad for grad, var in grads_and_vars if 'LSTM' in var.name]
                rnn_var = [var for grad, var in grads_and_vars if 'LSTM' in var.name]
                capped_grad, _ = tf.clip_by_global_norm(rnn_grad, clip_norm=3)
                capped_gvs = list(zip(capped_grad, rnn_var))
                train_op = train_op.apply_gradients(grads_and_vars=capped_gvs + unchanged_gvs, global_step=global_step)
            else:
                train_op = train_op.minimize(loss, global_step, var_list)
            return train_op

        global_step = tf.Variable(initial_value=0, dtype=tf.int32, trainable=False)
        self.global_step = global_step

        # build model
        self.build_model()

        # learning rate decay
        self.lr = tf.train.polynomial_decay(self.learning_rate, global_step, self.max_steps, end_learning_rate=0.0, power=0.3)
        tf.summary.scalar('learning_rate', self.lr)


        # training operators
        train_g_r_net = get_optimizer(self.loss_refl, global_step, self.g_r_vars)
        train_g_s_net = get_optimizer(self.loss_sha, global_step, self.g_s_vars)
        train_all_net = get_optimizer(self.loss_total, global_step, self.all_vars)

        # session and thread
        gpu_options = tf.GPUOptions(allow_growth=True)
        sess = tf.Session(config=tf.ConfigProto(gpu_options=gpu_options))
        self.sess = sess
        sess.run(tf.global_variables_initializer())
        self.saver = tf.train.Saver(max_to_keep=50, keep_checkpoint_every_n_hours=1)
        coord = tf.train.Coordinator()
        threads = tf.train.start_queue_runners(sess=sess, coord=coord)

        if self.args.is_continue == 1:
            checkpoint_path = os.path.join(self.train_dir, 'checkpoints')
            ckpt = tf.train.get_checkpoint_state(checkpoint_path)
            if ckpt and ckpt.model_checkpoint_path:
                self.saver.restore(sess, ckpt.model_checkpoint_path)
                ckpt_name = os.path.basename(ckpt.model_checkpoint_path)
                step = ckpt_name.split('-')[1]

        #self.loss_all = tf.global_variables_initializer()
        # training summary
        summary_op = tf.summary.merge_all()
        summary_writer = tf.summary.FileWriter(self.train_dir, sess.graph, flush_secs=30)

        train_vars = ''
        for step in xrange(sess.run(global_step), self.max_steps + 1):
            if step < (0.3 * self.max_steps):
                # update g_s_net
                train_gnet = train_g_s_net
                #train_gnet = train_all_net
                train_vars = 'sha'
            elif step >= (0.3 * self.max_steps) and step < (0.6 * self.max_steps):
                # update g_r_net
                train_gnet = train_g_r_net
                train_vars = 'refl'
            else:
                # update all
                train_gnet = train_all_net
                train_vars = 'all'

            # if step < (0.5 * self.max_steps):
            # # update g_s_net
            #     train_gnet = train_g_s_net
            #     train_vars = 'sha'
            # else:
            # # update g_r_net
            #     train_gnet = train_g_r_net
            #     train_vars = 'refl'

            start_time = time.time()

            # update G network
            #_, loss_total_val, loss_refl, loss_sha = sess.run([train_gnet, self.loss_total, self.loss_refl, self.loss_sha])
            _, loss_total_val, loss_r, loss_r_mse, loss_r_cos, loss_s, loss_s_mse, loss_s_cos, loss_all_corr = sess.run(
                [train_gnet, self.loss_total, self.loss_refl, self.loss_refl_mse, self.loss_refl_cos, self.loss_sha, self.loss_sha_mse, self.loss_sha_cos, self.loss_fm_corr])

            #_, loss_total_val, loss_refl = sess.run([train_gnet, self.loss_total, self.loss_refl])

            duration = time.time() - start_time
            # print loss_value
            if np.isnan(loss_total_val):
                assert not np.isnan(loss_total_val), 'Model diverged with loss = NaN'

            if step % 10 == 0:
                num_examples_per_step = self.batch_size
                examples_per_sec = num_examples_per_step / duration
                sec_per_batch = float(duration)
                cur_epoch = step // self.data_size

                format_str = ('%s, %s: %d/%d, %d/%d loss = (%.5f) (%.5f, %.5f, %.5f) (%.5f, %.5f, %.5f) (%.5f) (%.1f data/s; %.3f s/bch) \n')
                print(format_str % (
                train_vars, datetime.now().strftime('%Y-%m-%d %H:%M:%S'), step, self.max_steps, cur_epoch, self.epoch, loss_total_val, loss_r, loss_r_mse, loss_r_cos, loss_s, loss_s_mse, loss_s_cos,
                loss_all_corr, examples_per_sec, sec_per_batch))
            if step % 10 == 0:
                # summary_str = sess.run(summary_op, feed_dict={inputs:batch_input, gt:batch_gt})
                summary_str = sess.run(summary_op)
                summary_writer.add_summary(summary_str, global_step=step)

            # Save the model checkpoint periodically.
            if step % 5000 == 0 or step == self.max_steps:
                checkpoint_path = os.path.join(self.train_dir, 'checkpoints')
                self.save(sess, checkpoint_path, step, var_type=train_vars)

    def save(self, sess, checkpoint_dir, step, var_type):
        model_name = var_type + ".model"
        if not os.path.exists(checkpoint_dir):
            os.makedirs(checkpoint_dir)
        self.saver.save(sess, os.path.join(checkpoint_dir, model_name), global_step=step)

    def load(self, sess, checkpoint_dir, var_type, step=None):
        print(" [*] Reading checkpoints...")
        model_name = var_type + ".model"
        checkpoint_dir = checkpoint_dir + '/checkpoints'
        ckpt = tf.train.get_checkpoint_state(checkpoint_dir)

        if step is not None:
            ckpt_name = model_name + '-' + str(step)
            self.saver.restore(sess, os.path.join(checkpoint_dir, ckpt_name))
            print(" [*] Reading intermediate checkpoints... Success")
            return str(step)
        elif ckpt and ckpt.model_checkpoint_path:
            ckpt_name = os.path.basename(ckpt.model_checkpoint_path)
            ckpt_iter = ckpt_name.split('-')[1]
            self.saver.restore(sess, os.path.join(checkpoint_dir, ckpt_name))
            print(" [*] Reading updated checkpoints... Success")
            return ckpt_iter
        else:
            print(" [*] Reading checkpoints... ERROR")
            return False

    def test(self, height, width, input_path, mask_path, depth_path, output_path, step_num):
        if not os.path.exists(output_path):
            os.makedirs(output_path)
        imgsName = sorted(os.listdir(input_path))

        # s_unwrap, s_fm = self.generator_s_Unet(img_in, reuse=False, scope='g_s_net')
        # sha_es = tf.multiply(s_unwrap[-1], img_gt_m)
        # sha_es = tf.clip_by_value(sha_es, 1e-6, 1.0)
        # refl_dr = tf.multiply(tf.divide(img_in, sha_es), img_gt_m)
        # refl_dr = tf.clip_by_value(refl_dr, 1e-6, 1.0)
        # refl_input = tf.add(img_in, refl_dr, name='refl_input') / 2.0
        # r_unwrap, r_fm = self.generator_r(refl_input, reuse=False, scope='g_r_net')
        # refl_es = tf.multiply(r_unwrap[-1], img_gt_m)

        H, W = height, width
        inp_chns = 3 if self.args.model == 'color' else 1
        self.batch_size = 1 if self.args.model == 'color' else 3
        inputs = tf.placeholder(shape=[self.batch_size, H, W, inp_chns], dtype=tf.float32)
        masks = tf.placeholder(shape=[self.batch_size, H, W, inp_chns], dtype=tf.float32)
        depths = tf.placeholder(shape=[self.batch_size, H, W, inp_chns], dtype=tf.float32)
        img_input = tf.concat([inputs, depths], axis=3)
        outputs_sha, s_fm = self.generator_s_dc(img_input, reuse=False)
        sha_temp = outputs_sha[-1]
        #sha_temp = tf.multiply(sha_temp, masks)
        sha = tf.clip_by_value(sha_temp, 1e-6, 1.0)
        #refl_dr = tf.multiply(tf.divide(inputs, sha), masks)
        refl_dr = tf.divide(inputs, sha)
        refl_dr = tf.clip_by_value(refl_dr, 1e-6, 1.0)
        # 控制sha的值域范围[1e-6, 1.0]
        # refl_input = tf.add(inputs, refl_dr) / 2.0
        outputs_refl, r_fm = self.generator_r_Unet(refl_dr, reuse=False)
        refl = tf.multiply(outputs_refl[-1], masks)
        sha = tf.multiply(sha, masks)
        sess = tf.Session(config=tf.ConfigProto(gpu_options=tf.GPUOptions(allow_growth=True)))

        self.saver = tf.train.Saver()
        self.load(sess, self.train_dir, step=step_num, var_type='all')

        for imgName in imgsName:
            blur = scipy.misc.imread(os.path.join(input_path, imgName))
            img_mask = scipy.misc.imread(os.path.join(mask_path, imgName))
            img_depth = scipy.misc.imread(os.path.join(depth_path, imgName))
            h, w, c = blur.shape
            # make sure the width is larger than the height
            rot = False
            if h > w:
                blur = np.transpose(blur, [1, 0, 2])
                img_mask = np.transpose(img_mask, [1, 0, 2])
                img_depth = np.transpose(img_depth, [1, 0, 2])
                rot = True
            h = int(blur.shape[0])
            w = int(blur.shape[1])
            resize = False
            if h > H or w > W:
                scale = min(1.0 * H / h, 1.0 * W / w)
                new_h = int(h * scale)
                new_w = int(w * scale)
                blur = scipy.misc.imresize(blur, [new_h, new_w], 'bicubic')
                resize = True
                blurPad = np.pad(blur, ((0, H - new_h), (0, W - new_w), (0, 0)), 'edge')
                img_mask_Pad = np.pad(img_mask, ((0, H - new_h), (0, W - new_w), (0, 0)), 'edge')
                img_depth_Pad = np.pad(img_depth, ((0, H - new_h), (0, W - new_w), (0, 0)), 'edge')
            else:
                blurPad = np.pad(blur, ((0, H - h), (0, W - w), (0, 0)), 'edge')
                img_mask_Pad = np.pad(img_mask, ((0, H - h), (0, W - w), (0, 0)), 'edge')
                img_depth_Pad = np.pad(img_depth, ((0, H - h), (0, W - w), (0, 0)), 'edge')
            blurPad = np.expand_dims(blurPad, 0)
            img_mask_Pad = np.expand_dims(img_mask_Pad, 0)
            img_depth_Pad = np.expand_dims(img_depth_Pad, 0)
            if self.args.model != 'color':
                blurPad = np.transpose(blurPad, (3, 1, 2, 0))
                img_mask_Pad = np.transpose(img_mask_Pad, (3, 1, 2, 0))
                img_depth_Pad = np.transpose(img_depth_Pad, (3, 1, 2, 0))

            #blurPad = tf.concat([blurPad, depth], axis=3, name='input_s')

            start = time.time()
            deblur_r, divide_r, deblur_s = sess.run([refl, refl_dr, sha], feed_dict={inputs: blurPad / 255.0, masks: img_mask_Pad /255.0, depths: img_depth_Pad /255.0})
            duration = time.time() - start
            print('Saving results: %s ... %4.3fs' % (os.path.join(output_path, imgName), duration))
            res_r = deblur_r
            res_dr = divide_r
            res_s = deblur_s
            if self.args.model != 'color':
                res_r = np.transpose(res_r, (3, 1, 2, 0))
                res_dr = np.transpose(divide_r, (3, 1, 2, 0))
                res_s = np.transpose(res_s, (3, 1, 2, 0))
            res_r = im2uint8(res_r[0, :, :, :])
            res_dr = im2uint8(res_dr[0, :, :, :])
            res_s = im2uint8(res_s[0, :, :, :])
            # crop the image into original size
            if resize:
                res_r = res_r[:new_h, :new_w, :]
                res_r = scipy.misc.imresize(res_r, [h, w], 'bicubic')
                res_dr = res_dr[:new_h, :new_w, :]
                res_dr = scipy.misc.imresize(res_dr, [h, w], 'bicubic')
                res_s = res_s[:new_h, :new_w, :]
                res_s = scipy.misc.imresize(res_s, [h, w], 'bicubic')
            else:
                res_r = res_r[:h, :w, :]
                res_dr = res_dr[:h, :w, :]
                res_s = res_s[:h, :w, :]

            if rot:
                res_r = np.transpose(res_r, [1, 0, 2])
                res_dr = np.transpose(res_dr, [1, 0, 2])
                res_s = np.transpose(res_s, [1, 0, 2])
            imgName_r = imgName.replace('.png', '_refl.png')
            imgName_dr = imgName.replace('.png', '_dr.png')
            imgName_s = imgName.replace('.png', '_sha.png')
            scipy.misc.imsave(os.path.join(output_path, imgName_r), res_r)
            scipy.misc.imsave(os.path.join(output_path, imgName_dr), res_dr)
            scipy.misc.imsave(os.path.join(output_path, imgName_s), res_s)

    def test_level3(self, height, width, input_path, output_path, step_num):
        if not os.path.exists(output_path):
            os.makedirs(output_path)
        imgsName = sorted(os.listdir(input_path))

        H, W = height, width
        inp_chns = 3 if self.args.model == 'color' else 1
        self.batch_size = 1 if self.args.model == 'color' else 3
        inputs = tf.placeholder(shape=[self.batch_size, H, W, inp_chns], dtype=tf.float32)
        #outputs = self.generator(inputs, reuse=False)
        outputs_refl = self.generator_r(inputs, reuse=False)
        refl_temp = outputs_refl[-1]
        refl_temp = tf.clip_by_value(refl_temp, 1e-6, 1.0)
        sha_temp = tf.divide(inputs, refl_temp)
        # 控制sha的值域范围[1e-6, 1.0]
        sha = tf.clip_by_value(sha_temp, 1e-6, 1.0)
        outputs_sha = self.generator_s(sha, reuse=False)

        sess = tf.Session(config=tf.ConfigProto(gpu_options=tf.GPUOptions(allow_growth=True)))

        self.saver = tf.train.Saver()
        self.load(sess, self.train_dir, step=step_num, var_type='all')

        for imgName in imgsName:
            blur = scipy.misc.imread(os.path.join(input_path, imgName))
            h, w, c = blur.shape
            # make sure the width is larger than the height
            rot = False
            if h > w:
                blur = np.transpose(blur, [1, 0, 2])
                rot = True
            h = int(blur.shape[0])
            w = int(blur.shape[1])
            resize = False
            if h > H or w > W:
                scale = min(1.0 * H / h, 1.0 * W / w)
                new_h = int(h * scale)
                new_w = int(w * scale)
                blur = scipy.misc.imresize(blur, [new_h, new_w], 'bicubic')
                resize = True
                blurPad = np.pad(blur, ((0, H - new_h), (0, W - new_w), (0, 0)), 'edge')
            else:
                blurPad = np.pad(blur, ((0, H - h), (0, W - w), (0, 0)), 'edge')
            blurPad = np.expand_dims(blurPad, 0)
            if self.args.model != 'color':
                blurPad = np.transpose(blurPad, (3, 1, 2, 0))

            start = time.time()
            deblur_r, divide_s, deblur_s = sess.run([outputs_refl, sha, outputs_sha], feed_dict={inputs: blurPad / 255.0})
            duration = time.time() - start
            print('Saving results: %s ... %4.3fs' % (os.path.join(output_path, imgName), duration))
            res_r0 = deblur_r[0]
            res_r1 = deblur_r[1]
            res_r2 = deblur_r[2]
            res_r = deblur_r[-1]
            res_ds = divide_s
            res_s = deblur_s[-1]
            if self.args.model != 'color':
                res_r0 = np.transpose(res_r0, (3, 1, 2, 0))
                res_r1 = np.transpose(res_r1, (3, 1, 2, 0))
                res_r2 = np.transpose(res_r2, (3, 1, 2, 0))
                res_r = np.transpose(res_r, (3, 1, 2, 0))
                res_ds = np.transpose(divide_s, (3, 1, 2, 0))
                res_s = np.transpose(res_s, (3, 1, 2, 0))
            res_r0 = im2uint8(res_r0[0, :, :, :])
            res_r1 = im2uint8(res_r1[0, :, :, :])
            res_r2 = im2uint8(res_r2[0, :, :, :])
            res_r = im2uint8(res_r[0, :, :, :])
            res_ds = im2uint8(res_ds[0, :, :, :])
            res_s = im2uint8(res_s[0, :, :, :])
            # crop the image into original size
            if resize:
                res_r = res_r[:new_h, :new_w, :]
                res_r = scipy.misc.imresize(res_r, [h, w], 'bicubic')
                res_ds = res_ds[:new_h, :new_w, :]
                res_ds = scipy.misc.imresize(res_ds, [h, w], 'bicubic')
                res_s = res_s[:new_h, :new_w, :]
                res_s = scipy.misc.imresize(res_s, [h, w], 'bicubic')
            else:
                res_r0 = res_r0[:h, :w, :]
                res_r1 = res_r1[:h, :w, :]
                res_r2 = res_r2[:h, :w, :]
                res_r = res_r[:h, :w, :]
                res_ds = res_ds[:h, :w, :]
                res_s = res_s[:h, :w, :]

            if rot:
                res_r = np.transpose(res_r, [1, 0, 2])
                res_ds = np.transpose(res_ds, [1, 0, 2])
                res_s = np.transpose(res_s, [1, 0, 2])
            imgName_r0 = imgName.replace('.png', '_r0.png')
            imgName_r1 = imgName.replace('.png', '_r1.png')
            imgName_r2 = imgName.replace('.png', '_r2.png')
            imgName_ds = imgName.replace('.png', '_ds.png')
            imgName_s = imgName.replace('.png', '_sha.png')
            scipy.misc.imsave(os.path.join(output_path, imgName_r0), res_r0)
            scipy.misc.imsave(os.path.join(output_path, imgName_r1), res_r1)
            scipy.misc.imsave(os.path.join(output_path, imgName_r2), res_r2)
            scipy.misc.imsave(os.path.join(output_path, imgName_ds), res_ds)
            scipy.misc.imsave(os.path.join(output_path, imgName_s), res_s)
